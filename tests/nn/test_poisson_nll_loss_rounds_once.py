# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`poisson_nll_loss`'s loss against exact values.

A term is `exp(x) - t x` for a log-rate and `x - t log(x + eps)` for a rate,
and `full` adds Stirling's `t log t - t + log(2 pi t) / 2` for a count above
one. Each was formed in float64 within three ulps, Stirling's term from six
tensor operations in the operands' dtype and added as one more rounding, and
a sum or a mean was of the terms so rounded: a fifth to a third of the
float64 terms were not the float nearest the exact one, over half with
`full`, as were half the float32 ones with `full`, and up to seven means in
ten. Each term, and each sum and mean, is now the float nearest its exact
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
_EPS = 1e-8


def _context(prec=100):
    return decimal.localcontext(prec=prec, Emax=10**6, Emin=-(10**6))


def _pi() -> Decimal:
    """Pi to the context's precision, by the series the decimal module's
    documentation gives."""

    decimal.getcontext().prec += 2
    three = Decimal(3)
    last, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
    while s != last:
        last = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t
    decimal.getcontext().prec -= 2
    return +s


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


def _term(x, t, log_input, full, eps=_EPS):
    """The exact term, to the context's precision."""

    X, T = Decimal(float(x)), Decimal(float(t))
    value = X.exp() - T * X if log_input else X - T * (X + Decimal(eps)).ln()
    if full and T > 1:
        value += T * T.ln() - T + (2 * _pi() * T).ln() / 2
    return value


def _loss(x, t, dtype, log_input, full, reduction, eps=_EPS):
    out = F.poisson_nll_loss(
        mt.Tensor(x, dtype=dtype),
        mt.Tensor(t, dtype=dtype),
        log_input,
        full,
        eps,
        reduction,
    )
    return out.numpy().astype(np.float64)


def _cases(rng, n, log_input):
    t = rng.poisson(rng.choice([0.5, 3.0, 40.0]), n).astype(float)
    spread = rng.choice([1e-9, 1e-4, 0.3, 2.0])
    if log_input:
        return np.log(np.maximum(t, 0.5)) + rng.standard_normal(n) * spread, t
    return np.maximum(t, 0.5) * np.exp(rng.standard_normal(n) * min(spread, 1.0)), t


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log_input", [True, False])
@pytest.mark.parametrize("full", [False, True])
def test_terms_sums_and_means(dtype, log_input, full):
    rng = np.random.default_rng(1327)
    for _ in range(6):
        n = int(rng.integers(1, 60))
        x, t = (part.astype(dtype) for part in _cases(rng, n, log_input))
        with _context():
            terms = [_term(a, b, log_input, full) for a, b in zip(x, t)]
            total = Fraction(sum(terms, Decimal(0)))
        want = [_nearest(term, dtype) for term in terms]
        got = _loss(x, t, dtype, log_input, full, "none")
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(want))
        assert _loss(x, t, dtype, log_input, full, "sum") == _nearest(total, dtype)
        assert _loss(x, t, dtype, log_input, full, "mean") == _nearest(total / n, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_that_are_not_finite(dtype):
    inf, nan = math.inf, math.nan
    # A NaN, `inf - inf`, `0 * inf`: NaN. An exponential past every count, or
    # an infinite count against a finite log-rate: an infinity.
    x = [nan, 1.0, inf, inf, -inf, -inf, 800.0, 1.0]
    t = [1.0, nan, 2.0, 0.0, 2.0, 0.0, 3.0, inf]
    got = _loss(np.array(x), np.array(t), dtype, True, False, "none")
    np.testing.assert_array_equal(got, [nan, nan, nan, nan, inf, nan, inf, -inf])
    # A rate whose shifted value is not positive has no logarithm.
    got = _loss(
        np.array([0.0, -1.0]), np.array([0.0, 1.0]), dtype, False, False, "none", 0.0
    )
    assert np.isnan(got).all()
    assert math.isnan(_loss(np.array(x), np.array(t), dtype, True, False, "sum"))


@pytest.mark.parametrize("dtype", DTYPES)
def test_nothing_to_reduce(dtype):
    empty = np.zeros(0)
    assert _loss(empty, empty, dtype, True, True, "sum") == 0.0
    assert math.isnan(_loss(empty, empty, dtype, True, True, "mean"))


def test_float64_extremes():
    # An exponential past float64's range less a product as large, ones
    # below the normal range and below every subnormal, and a count's
    # Stirling term against a rate's product: each in whole numbers where a
    # pair of floats cannot carry it.
    cases = [
        (
            [710.0, -700.0, -745.5, -3000.0, -3000.0, 0.0],
            [3.14e305, 0.0, 0.0, 0.0, 2.5, 0.0],
            True,
            False,
        ),
        ([710.0, -700.0, 5.0, 1e-300], [3.14e305, 2.0, 1e10, 1.5], True, True),
        ([1e-300, 3.0, 5e-324], [2.0, 1.0000001, 7.0], False, True),
    ]
    for x, t, log_input, full in cases:
        x, t = np.array(x), np.array(t)
        with _context(400):
            want = [
                _nearest(_term(a, b, log_input, full), "float64") for a, b in zip(x, t)
            ]
        got = _loss(x, t, "float64", log_input, full, "none")
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


def test_stirling_terms_that_cancel():
    # `x - t log(x + eps)` and `t log t - t` cancel to all but `log(2 pi t)
    # / 2`, some three hundred digits below them.
    x = t = np.array([1e300])
    with _context(700):
        want = _nearest(_term(1e300, 1e300, False, True), "float64")
    assert _loss(x, t, "float64", False, True, "none")[0] == want


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_a_tie_the_exponential_breaks(dtype, reduction):
    # `t x` lies on a halfway point, 4.5 units above 3072; the exponential,
    # below 2^-4300 but above zero, lifts the term past it.
    eps = float(np.finfo(dtype).eps)
    x, t = np.array([-3072.0]), np.array([1 + 3 * eps])
    got = _loss(x, t, dtype, True, False, reduction)
    assert got.reshape(-1).tolist() == [3072 + 5 * 2048 * eps]
    if reduction == "none":
        return
    # So it does beside a rate of exactly one, which is as large as half a
    # unit: 1.5 units past a power of two, and only the far one above it.
    x, t = np.array([0.0, -4096.0]), np.array([0.0, 1 / eps / 2048])
    want = 2 / eps + 2
    got = _loss(x, t, dtype, True, False, reduction)
    assert got.item() == (want if reduction == "sum" else want / 2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log_input", [True, False])
def test_the_count_gradient_with_stirling_term(dtype, log_input):
    # In the count, `-x` or `-log(x + eps)`, and beside it for a count above
    # one `log t + 1 / (2 t)`, Stirling's slope: within an ulp of the exact
    # slope over the count for a mean.
    rng = np.random.default_rng(1331)
    x, t = (part.astype(dtype) for part in _cases(rng, 40, log_input))
    xi = mt.Tensor(x, dtype=dtype)
    ti = mt.Tensor(t, dtype=dtype, requires_grad=True)
    F.poisson_nll_loss(xi, ti, log_input, True, _EPS, "mean").backward()
    got = ti.grad.numpy().astype(np.float64)
    with _context():
        for value, a, b in zip(got, x, t):
            X, T = Decimal(float(a)), Decimal(float(b))
            slope = -X if log_input else -(X + Decimal(_EPS)).ln()
            if T > 1:
                slope += T.ln() + 1 / (2 * T)
            want = _nearest(slope / len(x), dtype)
            unit = float(np.spacing(np.array(abs(want), dtype=dtype)))
            assert abs(value - want) <= unit, (value, want)
