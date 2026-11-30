# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""softmax's gradient against exact values.

For `p = softmax(z)` along a slice and an incoming gradient `g`, the gradient
in `z` is `p_c (g_c - D)` with `D = sum_j p_j g_j`, which is
`e_c sum_j (g_c - g_j) e_j / S^2` for `e_j = exp(z_j - max z)` and `S` their
sum. It was formed from the forward's rounded probabilities, and `g_c - D`
cancels about the slice's mean gradient: up to 12.6 ulps out in float32 and
182 in float64. Each is now the float nearest its exact value.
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


def _slopes(z, g, prec=120) -> list[Fraction]:
    """A slice's gradient, `e_c N_c / S^2`, to some 10^-(prec - 20) of it."""

    z = [float(v) for v in z]
    g = [float(v) for v in g]
    with decimal.localcontext(prec=prec):
        top = max(z)
        e = [
            Decimal(0) if v == -math.inf else (Decimal(v) - Decimal(top)).exp()
            for v in z
        ]
        total = sum(e, Decimal(0))
        out = []
        for c, own in enumerate(e):
            numerator = sum(
                ((Decimal(g[c]) - Decimal(w)) * term for w, term in zip(g, e)),
                Decimal(0),
            )
            out.append(Fraction(own * numerator / (total * total)))
        return out


def _gradient(z, g, dtype, dim=-1):
    zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
    F.softmax(zi, dim=dim).backward(mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype))
    return zi.grad.numpy()


def _check(z, g, dtype, dim=-1, prec=120):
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
                # A value too small for the dtype is a zero signed as it is.
                assert math.copysign(1.0, have) == (1.0 if slope > 0 else -1.0)


def _signs(values):
    return [math.copysign(1.0, float(v)) for v in np.ravel(values)]


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(29)
    z = rng.standard_normal((40, 9)) * 3
    _check(z, rng.standard_normal((40, 9)), dtype)
    # Incoming gradients clustered about a large value.
    _check(z, 1e5 + rng.standard_normal((40, 9)), dtype)
    # Spread logits, past where float64's pairs hold an exponential.
    _check(rng.standard_normal((20, 7)) * 300, rng.standard_normal((20, 7)), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_entries_at_the_mean_gradient(dtype):
    # An entry whose gradient is the probability-weighted mean of the slice,
    # rounded: `g_c - D` is all that rounding, and cancels to it.
    rng = np.random.default_rng(31)
    z = (rng.standard_normal((30, 6)) * 2).astype(dtype)
    g = rng.standard_normal((30, 6)).astype(dtype)
    p = np.exp(z.astype(np.float64) - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    g[:, 0] = (p * g).sum(1).astype(dtype)
    _check(z, g, dtype)


@pytest.mark.parametrize("dtype, gap", [("float32", 2.0**-60), ("float64", 2.0**-100)])
def test_cancellation_far_past_a_pair_of_floats(dtype, gap):
    # `N_0 = e^-gap - e^gap`, a part in 2^99 of its terms for float64: past
    # what pairs of floats settle, and taken in whole numbers.
    z = [[0.0, gap, -gap], [0.5, 0.5 + gap, 0.5 - gap]]
    g = [[0.0, 1.0, -1.0], [3.0, 4.0, 2.0]]
    _check(z, g, dtype, prec=100)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_reduced_axis_other_than_the_last(dtype):
    rng = np.random.default_rng(37)
    _check(rng.standard_normal((3, 5, 4)), rng.standard_normal((3, 5, 4)), dtype, dim=1)
    _check(rng.standard_normal((6, 2)), rng.standard_normal((6, 2)), dtype, dim=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_entries_and_ties(dtype):
    z = [[0.5, -math.inf, 2.0, -math.inf], [1.0, 1.0, 0.0, 0.0]]
    g = [[1.0, -2.0, 3.0, 0.5], [0.0, 2.0, 1.0, 1.0]]
    _check(z, g, dtype)
    # Ties whose gradients have the same mean in each group make `N_c`
    # vanish exactly where `g_c` is that mean: an exact zero, `+0`.
    z = [[1.0, 1.0, 0.0, 0.0, -2.0]]
    g = [[0.0, 2.0, 1.0, 1.0, 1.0]]
    got = _gradient(z, g, dtype)
    assert got[0, 2:].tolist() == [0.0, 0.0, 0.0]
    assert _signs(got[0, 2:]) == [1.0, 1.0, 1.0]
    _check(z, g, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_exact_zeros_take_the_sign_of_their_products(dtype):
    # Equal gradients make `D` theirs: nonzero products that cancel, `+0`.
    assert _signs(_gradient([[0.0, 1.0, 2.0]], [[2.0, 2.0, 2.0]], dtype)) == [1.0] * 3
    # Where every product `J_jc g_j` is a zero, `-0` only where each is:
    # `g_c` signed below zero and every other gradient above.
    zeros = _gradient([[1.0, 2.0, 3.0]], [[-0.0, 0.0, 0.0]], dtype)
    assert _signs(zeros) == [-1.0, 1.0, 1.0]
    assert (
        _signs(_gradient([[1.0, 2.0, 3.0]], [[-0.0, -0.0, -0.0]], dtype)) == [1.0] * 3
    )
    # An entry with no share, and a slice of one.
    masked = _gradient([[0.0, -math.inf, 1.0]], [[1.0, -2.0, 3.0]], dtype)
    assert _signs(masked)[1] == -1.0 and masked[0, 1] == 0.0
    assert _signs(_gradient([[3.0]], [[-2.0]], dtype)) == [-1.0]
    zi = mt.Tensor(np.array(1.5, dtype=dtype), dtype=dtype, requires_grad=True)
    F.softmax(zi).backward(mt.Tensor(np.array(-4.0, dtype=dtype), dtype=dtype))
    assert _signs(zi.grad.numpy()) == [-1.0]


@pytest.mark.parametrize("dtype", DTYPES)
def test_infinite_logits_and_gradients(dtype):
    inf = math.inf
    # The `+inf`s share the mass: `p = [1/2, 1/2, 0]` and `D = 2`.
    got = _gradient([[inf, inf, 0.0]], [[1.0, 3.0, 5.0]], dtype)
    assert got.tolist() == [[-0.5, 0.5, 0.0]]
    got = _gradient([[-inf, -inf]], [[1.0, -1.0]], dtype)
    assert got.tolist() == [[0.0, 0.0]] and _signs(got) == [1.0, -1.0]
    # An infinite incoming gradient: `J_cc g_c` and `-p_j p_c g_j` in sign.
    got = _gradient([[0.0, 1.0, 2.0]], [[inf, 1.0, 2.0]], dtype)
    assert got.tolist() == [[inf, -inf, -inf]]
    got = _gradient([[0.0, 1.0, 2.0]], [[inf, -inf, 0.0]], dtype)
    assert got[0, :2].tolist() == [inf, -inf] and math.isnan(got[0, 2])
    assert np.isnan(_gradient([[0.0, -inf]], [[1.0, inf]], dtype)).all()
    assert np.isnan(_gradient([[math.nan, 1.0]], [[1.0, 2.0]], dtype)).all()
    assert np.isnan(_gradient([[0.0, 1.0]], [[math.nan, 2.0]], dtype)).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_softmax_is_the_softmax_of_what_it_keeps(dtype):
    rng = np.random.default_rng(41)
    z = rng.standard_normal((5, 6)).astype(dtype)
    g = rng.standard_normal((5, 6)).astype(dtype)
    for mask in (rng.random((5, 6)) < 0.4, rng.random(6) < 0.4):
        zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
        F.masked_softmax(zi, mt.Tensor(mask), dim=-1).backward(
            mt.Tensor(g, dtype=dtype)
        )
        got = zi.grad.numpy()
        full = np.broadcast_to(mask, z.shape)
        for row in range(5):
            keep = ~full[row]
            if keep.any():
                want = _gradient(z[row][keep][None], g[row][keep][None], dtype)[0]
                assert got[row][keep].tolist() == want.tolist()
            assert got[row][full[row]].tolist() == [0.0] * int(full[row].sum())
            assert _signs(got[row][full[row]]) == [1.0] * int(full[row].sum())
