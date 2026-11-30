# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""cross_entropy's gradient in its logits, against class indices, against
exact values.

A row's term `-log softmax(z)_t` has the slope `p_c` in each logit but the
target's and `p_t - 1 = -(sum of the others) / S` in the target's, times the
incoming gradient and over the batch for a mean. It was taken from the
forward's probabilities, rounded to the logits' dtype, and an incoming
gradient over the batch itself rounded: up to 1.2 ulps out in float32 and 3 in
float64, a third to a half of the slopes not the nearest. Each is now the
float nearest its exact value.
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
REDUCTIONS = ("mean", "sum", "none")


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


def _slopes(row, target: int) -> list[Fraction]:
    """A row's slopes, `e_c / S` and `-(S - e_t) / S`, to some 10^-90 of
    themselves, or exactly where its exponentials are."""

    with decimal.localcontext(prec=100):
        values = [float(v) for v in row]
        top = max(values)
        e = [
            Decimal(0) if v == -math.inf else (Decimal(v) - Decimal(top)).exp()
            for v in values
        ]
        total = sum(e, Decimal(0))
        rest = sum((term for j, term in enumerate(e) if j != target), Decimal(0))
        out = []
        for c, term in enumerate(e):
            out.append(Fraction(-rest / total if c == target else term / total))
        return out


def _check(z, idx, dtype, reduction, g=None):
    zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
    out = F.cross_entropy(zi, mt.Tensor(idx), reduction=reduction)
    rows = z.shape[0]
    if g is None and reduction == "none":
        g = np.linspace(-1.5, 2.0, rows).astype(dtype)
    if g is None:
        out.backward()
        flows = np.ones(rows)
    else:
        out.backward(mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype))
        flows = np.broadcast_to(np.asarray(g, dtype=dtype), (rows,))
    got = zi.grad.numpy()
    n = rows if reduction == "mean" else 1
    for i in range(rows):
        G = Fraction(float(flows[i]))
        for c, slope in enumerate(_slopes(z[i], int(idx[i]))):
            want = _nearest(slope * G / n, dtype)
            assert got[i, c] == want, (i, c, z[i].tolist(), idx[i], got[i, c], want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_gradients_are_the_nearest_floats(dtype, reduction):
    rng = np.random.default_rng(97)
    z = (rng.standard_normal((47, 9)) * 3).astype(dtype)
    idx = rng.integers(0, 9, 47)
    _check(z, idx, dtype, reduction)
    # Confident rows, right and wrong.
    sure = z.copy()
    sure[np.arange(47), idx] += 25
    _check(sure, idx, dtype, reduction)
    sure = z.copy()
    sure[np.arange(47), (idx + 1) % 9] += 25
    _check(sure, idx, dtype, reduction)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_many_classes(dtype):
    rng = np.random.default_rng(5)
    z = (rng.standard_normal((3, 2000)) * 2).astype(dtype)
    _check(z, rng.integers(0, 2000, 3), dtype, "mean")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_spreads_far_past_the_exponential(dtype):
    # Logits whose exponentials, against the row's largest, fall below what a
    # pair of floats holds, below float64's subnormals, and past 2^-4299; and
    # an incoming gradient that brings them back.
    gaps = [0.0, -30.0, -650.0, -740.0, -800.0, -3000.0]
    z = np.array([gaps, gaps[::-1], [g / 2 for g in gaps]], dtype=dtype)
    for idx in ([0, 5, 2], [3, 0, 4]):
        _check(z, np.array(idx), dtype, "sum")
        if dtype == "float64":
            _check(z, np.array(idx), dtype, "none", g=np.full(3, 1e300))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_masked_and_uniform_rows(dtype):
    # `-inf` logits take no part; a row of equal logits has rational slopes,
    # here halfway points at `3/4 (1 + 2^-52)`, which go to the even float.
    tiny = 2.0**-52 if dtype == "float64" else 2.0**-23
    z = np.array(
        [
            [0.5, -np.inf, 2.0, -np.inf],
            [1.0, 1.0, 1.0, 1.0],
            [-np.inf, 3.0, -np.inf, -np.inf],
        ],
        dtype=dtype,
    )
    idx = np.array([2, 1, 1])
    _check(z, idx, dtype, "none", g=np.array([1.0, 1.0 + tiny, -2.0]))
    exact = Fraction(3, 4) * (1 + Fraction(tiny))
    assert Fraction(_nearest(exact, dtype)) != exact


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_one_class(dtype):
    z = np.array([[3.0], [-1e30]], dtype=dtype)
    zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
    F.cross_entropy(zi, mt.Tensor(np.array([0, 0])), reduction="sum").backward()
    # `p = 1` exactly: a slope of exactly zero, positive.
    assert [math.copysign(1.0, v) for v in zi.grad.numpy().ravel()] == [1.0, 1.0]
    assert zi.grad.numpy().tolist() == [[0.0], [0.0]]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_infinite_and_nan_rows(dtype):
    # As softmax takes them: `+inf` shares all of the mass, a row of `-inf`
    # has none, and a NaN makes the row NaN.
    z = np.array(
        [
            [np.inf, 1.0, 2.0],
            [np.inf, np.inf, 0.0],
            [-np.inf, -np.inf, -np.inf],
            [np.nan, 1.0, 2.0],
        ],
        dtype=dtype,
    )
    zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
    F.cross_entropy(zi, mt.Tensor(np.array([1, 1, 1, 0])), reduction="sum").backward()
    got = zi.grad.numpy()
    assert got[:3].tolist() == [[1.0, -1.0, 0.0], [0.5, -0.5, 0.0], [0.0, -1.0, 0.0]]
    assert np.isnan(got[3]).all()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_zero_incoming_gradients_keep_the_slopes_sign(dtype):
    z = np.array([[1.0, 2.0, 3.0], [0.0, -np.inf, 5.0]], dtype=dtype)
    zi = mt.Tensor(z, dtype=dtype, requires_grad=True)
    out = F.cross_entropy(zi, mt.Tensor(np.array([0, 2])), reduction="none")
    out.backward(mt.Tensor(np.array([0.0, -0.0], dtype=dtype)))
    signs = [[math.copysign(1.0, v) for v in row] for row in zi.grad.numpy()]
    # The target's slope is negative and the others' positive, an exact zero
    # at a `-inf` logit positive, each times the zero.
    assert signs == [[-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]]


def test_a_class_axis_other_than_the_last():
    rng = np.random.default_rng(13)
    z = rng.standard_normal((4, 5, 3))
    idx = rng.integers(0, 5, (4, 3))
    zi = mt.Tensor(z, requires_grad=True)
    F.cross_entropy(zi, mt.Tensor(idx), reduction="mean").backward()
    got = zi.grad.numpy()
    for i in range(4):
        for j in range(3):
            slopes = _slopes(z[i, :, j], int(idx[i, j]))
            for c in range(5):
                assert got[i, c, j] == _nearest(slopes[c] / 12, "float64")
