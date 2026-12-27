# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`binary_cross_entropy`'s loss against exact values.

Each term `t (-log p) + (1 - t) (-log(1 - p))`, each logarithm floored at
-100, was formed in float64 with some five roundings, and a sum or a mean
was of the terms so rounded: a fifth of the float64 terms were not the float
nearest the exact one, and a mean in ten. Each term, and each sum and mean,
is now the float nearest its exact value.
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
# The least float64 whose logarithm is -100 or more.
_EDGE = 3.720075976020836e-44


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


def _term(p: float, t: float) -> Decimal:
    """The exact term, to the context's precision, which must hold `p`
    beside one."""

    P, T = Decimal(p), Decimal(t)
    log_p = Decimal(-100) if p < _EDGE else P.ln()
    log_q = Decimal(-100) if p >= 1 else (1 - P).ln()
    return -(T * log_p + (1 - T) * log_q)


def _expected(p, t, dtype, reduction, prec=120):
    with decimal.localcontext(prec=prec, Emax=10**6, Emin=-(10**6)):
        terms = [_term(float(a), float(b)) for a, b in zip(p, t)]
        if reduction == "none":
            return np.array([_nearest(term, dtype) for term in terms])
        total = Fraction(sum(terms, Decimal(0)))
    divisor = len(terms) if reduction == "mean" else 1
    return np.array(_nearest(total / divisor, dtype))


def _loss(p, t, dtype, reduction):
    out = F.binary_cross_entropy(
        mt.Tensor(p, dtype=dtype), mt.Tensor(t, dtype=dtype), reduction=reduction
    )
    return out.numpy().astype(np.float64)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("labels", ["soft", "hard", "near"])
def test_terms_sums_and_means(dtype, reduction, labels):
    rng = np.random.default_rng(1373)
    for _ in range(8):
        n = int(rng.integers(1, 80))
        p = rng.random(n) ** rng.choice([1.0, 4.0, 0.25])
        if labels == "soft":
            t = rng.random(n)
        elif labels == "hard":
            t = np.round(rng.random(n))
        else:
            t = np.clip(p + rng.standard_normal(n) * 0.01, 0, 1)
        p, t = p.astype(dtype), t.astype(dtype)
        got = _loss(p, t, dtype, reduction)
        np.testing.assert_array_equal(got, _expected(p, t, dtype, reduction))


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_floors_and_the_ends(dtype):
    # Predictions of zero and one, on either side of `e^-100`, subnormal,
    # and a float short of one; targets of zero, one and between.
    p = [0.0, 1.0, _EDGE, 3.7200759760208356e-44, 5e-324, 1e-300, 1 - 2.0**-53]
    t = [0.3, 0.3, 1.0, 1.0, 1.0, 0.0, 0.0]
    p, t = np.array(p).astype(dtype), np.array(t).astype(dtype)
    for reduction in ("none", "mean"):
        got = _loss(p, t, dtype, reduction)
        want = _expected(p, t, dtype, reduction, prec=700)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_small_prediction_beside_a_smaller_target(dtype):
    # Two terms of like size, `-t log p` and `-log(1 - p)`, of which the
    # whole numbers that settle them took the second for another power of
    # two's: up to a hundredth out for a `p` that is none itself.
    k = np.arange(-102, -20, dtype=np.float64)
    p = np.concatenate([m * 2.0**k for m in (1.0, 1.5, 1.25, 1.9375)])
    t = np.concatenate([np.full(p.size // 4, v) for v in (1.99e-17, 3e-12, 1e-25, 0.0)])
    p, t = p.astype(dtype), t.astype(dtype)
    for reduction in ("none", "sum"):
        got = _loss(p, t, dtype, reduction)
        np.testing.assert_array_equal(got, _expected(p, t, dtype, reduction, prec=200))


@pytest.mark.parametrize("dtype", DTYPES)
def test_nan_and_nothing_to_reduce(dtype):
    got = _loss(np.array([math.nan, 0.5]), np.array([0.5, math.nan]), dtype, "none")
    assert np.isnan(got).all()
    empty = np.zeros(0)
    assert _loss(empty, empty, dtype, "sum") == 0.0
    assert math.isnan(_loss(empty, empty, dtype, "mean"))
