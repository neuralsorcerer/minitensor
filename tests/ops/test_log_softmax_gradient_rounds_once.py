# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""log_softmax's gradient against exact values.

For `log p = log_softmax(z)` along a slice and an incoming gradient `g`, the
gradient in `z` is `g_c - p_c G` with `G = sum_j g_j`, which is
`(g_c S - e_c G) / S` for `e_j = exp(z_j - max z)` and `S` their sum. It was
formed in float64 from its probabilities and rounded: up to 31 ulps out in
float64, a fifth to a half of the gradients not the nearest, and an ulp in
float32 among spread logits. Each is now the float nearest its exact value.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

    value = Fraction(value)
    if value == 0:
        return 0.0
    digits, least, top = _FORMATS[dtype]
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - digits + 1, least)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** top else float(rounded))


def _slopes(z, g, prec=400) -> list[Fraction]:
    """A slice's gradient, `g_c - e_c G / S`, to some 10^-(prec - 20) of
    itself: enough to tell which side of a halfway point a `g_c` less a tiny
    `p_c G` lies."""

    z = [float(v) for v in z]
    g = [float(v) for v in g]
    with decimal.localcontext(prec=prec):
        top = max(z)
        e = [
            Decimal(0) if v == -math.inf else (Decimal(v) - Decimal(top)).exp()
            for v in z
        ]
        total = sum(e, Decimal(0))
        whole = sum((Decimal(w) for w in g), Decimal(0))
        return [Fraction(Decimal(w) - own * whole / total) for w, own in zip(g, e)]


def _gradient(z, g, dtype, dim=-1):
    zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
    F.log_softmax(zi, dim=dim).backward(
        mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype)
    )
    return zi.grad.numpy()


def _check(z, g, dtype, dim=-1, prec=400):
    z = np.asarray(z, dtype=dtype)
    g = np.asarray(g, dtype=dtype)
    got = np.moveaxis(_gradient(z, g, dtype, dim), dim, -1)
    rows_z, rows_g = np.moveaxis(z, dim, -1), np.moveaxis(g, dim, -1)
    for index in np.ndindex(rows_z.shape[:-1]):
        for c, slope in enumerate(_slopes(rows_z[index], rows_g[index], prec)):
            want = _nearest(slope, dtype)
            have = float(got[index][c])
            assert have == want, (index, c, rows_z[index].tolist(), have, want)
            if want == 0.0 and slope != 0:
                assert math.copysign(1.0, have) == (1.0 if slope > 0 else -1.0)


def _signs(values):
    return [math.copysign(1.0, float(v)) for v in np.ravel(values)]


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(43)
    z = rng.standard_normal((30, 9)) * 3
    _check(z, rng.standard_normal((30, 9)), dtype)
    _check(z, 1e5 + rng.standard_normal((30, 9)), dtype)
    # Spread logits: the largest entry's `p` is one less a part in 2^300, and
    # `g_c - G` can be a halfway point that this moves off.
    _check(rng.standard_normal((20, 7)) * 300, rng.standard_normal((20, 7)), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_confident_one_hot_rows(dtype):
    # `nll_loss` after `log_softmax`: `g = -1` at the target, and a confident,
    # correct row's gradient there `-(1 - p_t)`, the sum of the others' `p`.
    rng = np.random.default_rng(47)
    z = rng.standard_normal((20, 6)) * 2
    target = rng.integers(0, 6, 20)
    z[np.arange(20), target] += 25
    g = np.zeros((20, 6))
    g[np.arange(20), target] = -1.0
    _check(z, g, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_entries_where_the_gradient_cancels(dtype):
    # An entry whose `g_c` is its `p_c G`, rounded: the gradient is all that
    # rounding, and cancels to it.
    rng = np.random.default_rng(53)
    z = (rng.standard_normal((30, 6)) * 2).astype(dtype)
    g = rng.standard_normal((30, 6)).astype(dtype)
    p = np.exp(z.astype(np.float64) - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    g[:, 0] = (p[:, 0] * g.astype(np.float64).sum(1)).astype(dtype)
    _check(z, g, dtype)


@pytest.mark.parametrize("dtype, gap", [("float32", 2.0**-60), ("float64", 2.0**-100)])
def test_cancellation_far_past_a_pair_of_floats(dtype, gap):
    # `1 - 2 / (1 + e^gap)`, about `gap / 2`: past what pairs of floats
    # settle, and taken in whole numbers.
    z = [[0.0, gap], [gap, 0.0], [0.5, 0.5 + gap]]
    g = [[1.0, 1.0], [3.0, 3.0], [-2.0, -2.0]]
    _check(z, g, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_reduced_axis_other_than_the_last(dtype):
    rng = np.random.default_rng(59)
    z, g = rng.standard_normal((3, 5, 4)), rng.standard_normal((3, 5, 4))
    _check(z, g, dtype, dim=1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_entries_ties_and_equal_shares(dtype):
    inf = math.inf
    _check(
        [[0.5, -inf, 2.0, -inf], [1.0, 1.0, 0.0, 0.0]],
        [[1.0, -2.0, 3.0, 0.5], [0.0, 2.0, 1.0, 1.0]],
        dtype,
    )
    # An entry without a share has `g_c` itself; equal shares `(k g_c - G) / k`,
    # here `g_c - 29 / 12`.
    got = _gradient(
        [[0.0, -inf, 1.0], [2.0, 2.0, 2.0]], [[1.0, -2.0, 3.0], [1.0, 2.0, 4.25]], dtype
    )
    assert got[0, 1] == -2.0
    want = [_nearest(Fraction(w) - Fraction(29, 12), dtype) for w in (1.0, 2.0, 4.25)]
    assert got[1].tolist() == want
    # The `+inf`s share the mass: `p = [1/2, 1/2, 0]`.
    assert _gradient([[inf, inf, 0.0]], [[1.0, 3.0, 5.0]], dtype).tolist() == [
        [-3.5, -1.5, 5.0]
    ]
    assert _gradient([[-inf, -inf]], [[1.0, -1.0]], dtype).tolist() == [[1.0, -1.0]]


@pytest.mark.parametrize("dtype", DTYPES)
def test_zeros_infinities_and_nans(dtype):
    inf = math.inf
    # `G = 0` leaves `g` as it is; a zero there `+0`, where another product
    # is not one.
    got = _gradient([[0.0, 1.0, 2.0]], [[1.0, -1.0, 0.0]], dtype)
    assert got.tolist() == [[1.0, -1.0, 0.0]] and _signs(got)[2] == 1.0
    # Where every product is a zero, `-0` only where each is.
    assert _signs(_gradient([[1.0, 2.0, 3.0]], [[-0.0, 0.0, 0.0]], dtype)) == [
        -1.0,
        1.0,
        1.0,
    ]
    assert _signs(_gradient([[3.0]], [[-2.0]], dtype)) == [-1.0]
    zi = mt.Tensor(np.array(1.5, dtype=dtype), dtype=dtype, requires_grad=True)
    F.log_softmax(zi).backward(mt.Tensor(np.array(-4.0, dtype=dtype), dtype=dtype))
    assert _signs(zi.grad.numpy()) == [-1.0]
    # An infinite incoming gradient: `J_cc = 1 - p_c` and `J_jc = -p_c`.
    assert _gradient([[0.0, 1.0, 2.0]], [[inf, 1.0, 2.0]], dtype).tolist() == [
        [inf, -inf, -inf]
    ]
    assert _gradient([[0.0, -inf]], [[1.0, inf]], dtype).tolist() == [[-inf, inf]]
    assert np.isnan(_gradient([[math.nan, 1.0]], [[1.0, 2.0]], dtype)).all()
    assert np.isnan(_gradient([[0.0, 1.0]], [[math.nan, 2.0]], dtype)).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_log_softmax_is_the_log_softmax_of_what_it_keeps(dtype):
    rng = np.random.default_rng(61)
    z = rng.standard_normal((5, 6)).astype(dtype)
    g = rng.standard_normal((5, 6)).astype(dtype)
    for mask in (rng.random((5, 6)) < 0.4, rng.random(6) < 0.4):
        zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
        F.masked_log_softmax(zi, mt.Tensor(mask), dim=-1).backward(
            mt.Tensor(g, dtype=dtype)
        )
        got = zi.grad.numpy()
        full = np.broadcast_to(mask, z.shape)
        for row in range(5):
            keep = ~full[row]
            if keep.any():
                want = _gradient(z[row][keep][None], g[row][keep][None], dtype)[0]
                assert got[row][keep].tolist() == want.tolist()
            masked = got[row][full[row]]
            assert masked.tolist() == [0.0] * masked.size
            assert _signs(masked) == [1.0] * masked.size
