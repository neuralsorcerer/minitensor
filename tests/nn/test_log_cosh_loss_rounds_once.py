# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`log_cosh_loss`'s loss against exact values.

Each term was formed in float64 with each piece's rounding carried to one at
the end, within an ulp or two, and a sum or a mean was of the terms so
rounded: a sixth of the float64 terms were not the float nearest the exact
one, and a sum in ten in either width. Each term, and each sum and mean, is
now the float nearest its exact value, an integer target's difference
included.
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


def _log_cosh(d: Decimal) -> Decimal:
    """`log(cosh(d))` to the context's precision, which must hold `d^2`
    beside one: from one up `|d| - log 2 + log(1 + e^(-2|d|))`, which no
    exponential overflows."""

    if abs(d) < 1:
        return ((d.exp() + (-d).exp()) / 2).ln()
    return abs(d) - Decimal(2).ln() + (1 + (-2 * abs(d)).exp()).ln()


def _expected(p, t, dtype, reduction, prec=120):
    with decimal.localcontext(prec=prec, Emax=10**6, Emin=-(10**6)):
        terms = [_log_cosh(Decimal(float(a)) - Decimal(b)) for a, b in zip(p, t)]
        if reduction == "none":
            return np.array([_nearest(term, dtype) for term in terms])
        total = Fraction(sum(terms, Decimal(0)))
    divisor = len(terms) if reduction == "mean" else 1
    return np.array(_nearest(total / divisor, dtype))


def _loss(p, t, dtype, reduction, target_dtype=None):
    target = mt.Tensor(t, dtype=target_dtype or dtype)
    out = F.log_cosh_loss(mt.Tensor(p, dtype=dtype), target, reduction=reduction)
    return out.numpy().astype(np.float64)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_terms_sums_and_means(dtype, reduction):
    rng = np.random.default_rng(1361)
    for _ in range(10):
        n = int(rng.integers(1, 80))
        p = rng.standard_normal(n) * rng.choice([1e-6, 1e-2, 1.0, 30.0])
        t = p + rng.standard_normal(n) * rng.choice([1e-8, 1e-3, 0.5, 3.0])
        p, t = p.astype(dtype), t.astype(dtype)
        got = _loss(p, t, dtype, reduction)
        want = _expected(p, [float(v) for v in t], dtype, reduction)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_integer_targets_past_two_to_the_fifty_third(dtype):
    # The difference from the integer itself, not from its nearest float.
    p = np.array([0.5, 2.5, -3.0, 7.25])
    t = np.array([2**60 + 1, 2**60, 2**53 + 1, 10**10 + 3], dtype=np.int64)
    for reduction in ("none", "sum", "mean"):
        got = _loss(p.astype(dtype), t, dtype, reduction, "int64")
        want = _expected(p.astype(dtype), [int(v) for v in t], dtype, reduction)
        np.testing.assert_array_equal(got, want)


def test_float64_extremes():
    # Differences from subnormal to past `log(cosh)`'s far form, on either
    # side of one, where the two forms meet.
    p = np.array([1e-300, 5e-324, 1e-200, 3000.0, -2000.0, 1.0, -1.0, 330.5])
    p = np.concatenate([p, [0.9999999999999999, 1.0000000000000002, 1e-140]])
    t = np.zeros(p.size)
    t[2] = 2e-200
    got = _loss(p, t, "float64", "none")
    want = _expected(p, [float(v) for v in t], "float64", "none", prec=700)
    np.testing.assert_array_equal(got, want)
    for reduction in ("sum", "mean"):
        got = _loss(p[:3], t[:3], "float64", reduction)
        want = _expected(p[:3], [float(v) for v in t[:3]], "float64", reduction, 700)
        assert got == want


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_that_are_not_finite(dtype):
    inf, nan = math.inf, math.nan
    got = _loss(
        np.array([nan, inf, inf, 1.0, 0.0, -inf]),
        np.array([1.0, 1.0, inf, nan, 0.0, 5.0]),
        dtype,
        "none",
    )
    np.testing.assert_array_equal(got, [nan, inf, nan, nan, 0.0, inf])
    assert not np.signbit(got[4])
    # An infinite prediction against an integer past 2^53 is infinite too.
    got = _loss(np.array([inf, -inf]), np.array([2**60 + 1, 5]), dtype, "none", "int64")
    np.testing.assert_array_equal(got, [inf, inf])


@pytest.mark.parametrize("dtype", DTYPES)
def test_nothing_to_reduce(dtype):
    empty = np.zeros(0)
    assert _loss(empty, empty, dtype, "sum") == 0.0
    assert math.isnan(_loss(empty, empty, dtype, "mean"))
