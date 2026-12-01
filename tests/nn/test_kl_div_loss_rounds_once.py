# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`kl_div`'s loss against exact values.

Each term `t log(t / p)` was formed in float64 with three roundings, and a
sum or a mean was taken of the terms so rounded: for predictions near their
targets a third of the float64 terms were not the float nearest the exact
one, and half of the sums and means, whose terms all but cancel; a float32
sum of two thousand such terms missed in three cases of eight. Each term,
and each sum, mean and `batchmean`, is now the float nearest its exact
value.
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
REDUCTIONS = ("none", "sum", "mean", "batchmean")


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


def _terms(t, p):
    """Each `t log(t / p)` to ninety digits, zero for a zero target."""

    with decimal.localcontext(prec=90, Emax=10**6, Emin=-(10**6)):
        return [
            Decimal(0) if a == 0 else Decimal(a) * (Decimal(a) / Decimal(b)).ln()
            for a, b in zip(map(float, t.ravel()), map(float, p.ravel()))
        ]


def _expected(t, p, dtype, reduction):
    terms = _terms(t, p)
    if reduction == "none":
        return np.array([_nearest(term, dtype) for term in terms]).reshape(t.shape)
    with decimal.localcontext(prec=90, Emax=10**6, Emin=-(10**6)):
        total = Fraction(sum(terms, Decimal(0)))
    # `batchmean` divides by the leading dimension; a one-dimensional input is
    # a single sample.
    batch = t.shape[0] if t.ndim > 1 else 1
    divisor = {"sum": 1, "mean": t.size, "batchmean": batch}[reduction]
    return np.array(_nearest(total / divisor, dtype))


def _loss(t, p, dtype, reduction):
    out = F.kl_div(
        mt.Tensor(p, dtype=dtype), mt.Tensor(t, dtype=dtype), reduction=reduction
    )
    return out.numpy().astype(np.float64)


def _check(t, p, dtype):
    t, p = t.astype(dtype), p.astype(dtype)
    for reduction in REDUCTIONS:
        got = _loss(t, p, dtype, reduction)
        want = _expected(t, p, dtype, reduction)
        np.testing.assert_array_equal(got, want, err_msg=reduction)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


def _distribution(rng, shape):
    t = rng.random(shape) + 0.01
    return t / t.sum(-1, keepdims=True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("closeness", [0.3, 1e-4, 1e-9, 1e-14, None])
def test_predictions_near_and_far_from_their_targets(dtype, closeness):
    rng = np.random.default_rng(1307)
    for _ in range(6):
        shape = (int(rng.integers(1, 9)), int(rng.integers(2, 12)))
        t = _distribution(rng, shape)
        if closeness is None:
            p = _distribution(rng, shape)
        else:
            p = np.abs(t * (1 + rng.standard_normal(shape) * closeness))
        _check(t, p, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_neighbouring_floats(dtype):
    # Each prediction a float away from its target: the terms of a sum cancel
    # to some `w^2` of themselves.
    rng = np.random.default_rng(1319)
    t = (rng.random((12, 10)) + 0.01).astype(dtype)
    toward = np.where(rng.random(t.shape) < 0.5, 0, 2).astype(dtype)
    p = np.nextafter(t, toward)
    _check(t, p, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_many_terms_across_the_pool(dtype):
    rng = np.random.default_rng(1321)
    t = _distribution(rng, (40, 300))
    p = np.abs(t * (1 + rng.standard_normal(t.shape) * 1e-6))
    t, p = t.astype(dtype), p.astype(dtype)
    for reduction in ("sum", "mean", "batchmean"):
        got = _loss(t, p, dtype, reduction)
        np.testing.assert_array_equal(got, _expected(t, p, dtype, reduction))


@pytest.mark.parametrize("dtype", DTYPES)
def test_zeros_and_values_that_are_not_finite(dtype):
    inf, nan = math.inf, math.nan
    # A zero target's term is zero whatever the prediction, and so is one
    # equal to its prediction; a zero prediction gives an infinity, as does an
    # infinite target, an infinite prediction its negative, and a NaN NaN.
    t = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.5, inf, 1.0, nan])
    p = np.array([0.5, 0.0, nan, inf, 0.25, 0.0, 1.0, inf, 0.3])
    got = _loss(t, p, dtype, "none")
    want = [0.0, 0.0, 0.0, 0.0, 0.0, inf, inf, -inf, nan]
    np.testing.assert_array_equal(got, want)
    assert not np.signbit(got[:5]).any()
    assert _loss(t[:6], p[:6], dtype, "sum") == inf
    assert math.isnan(_loss(t, p, dtype, "sum"))
    assert math.isnan(_loss(t[6:8], p[6:8], dtype, "mean"))


@pytest.mark.parametrize("dtype", DTYPES)
def test_terms_that_cancel_exactly_sum_to_zero(dtype):
    # `log(1 / 2) + log 2` and `log 8 + 3 log(1 / 2)`: exactly zero.
    for t, p in (([1.0, 1.0], [2.0, 0.5]), ([1.0, 3.0], [0.125, 6.0])):
        for reduction in ("sum", "mean"):
            got = _loss(np.array(t), np.array(p), dtype, reduction)
            assert got == 0.0 and not np.signbit(got)


def test_float64_extremes():
    # Subnormal terms, operands near the ends of the range, and a term past
    # it: each in whole numbers where a pair of floats cannot carry it.
    t = np.array([1e-320, 3e-320, 1e-300, 2.0**1000, 2.0**995, 1e-308, 5e-324, 0.3])
    p = np.array(
        [3e-320, 1e-320, 1.0000001e-300, 1.5 * 2.0**1000, 1.0, 1e308, 1e-323, 0.7]
    )
    _check(t, p, "float64")
    big = np.array([1e308, 0.5])
    assert _loss(big, np.array([1e-300, 0.5]), "float64", "sum") == math.inf


@pytest.mark.parametrize("dtype", DTYPES)
def test_nothing_to_reduce(dtype):
    # A sum of no terms is zero, and a mean over none NaN, as for every loss.
    empty = np.zeros((0, 3))
    assert _loss(empty, empty, dtype, "sum") == 0.0
    assert math.isnan(_loss(empty, empty, dtype, "mean"))
    assert math.isnan(_loss(empty, empty, dtype, "batchmean"))
