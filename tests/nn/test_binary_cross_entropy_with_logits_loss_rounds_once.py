# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`binary_cross_entropy_with_logits`'s loss against exact values.

Each term `k |x| + c log(1 + e^-|x|)` -- `k = 1 - t` for a logit not below
zero and `w t` below it, `c = 1 - t + w t` -- was formed in float64 and
rounded, and a sum or a mean was of the terms so rounded: a fifth of the
float64 terms were not the float nearest the exact one, and more with a
weight. Each term, and each sum and mean, is now the float nearest its exact
value, a target outside `[0, 1]` included, where the two parts cancel.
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


def _log1p(e: Decimal) -> Decimal:
    """`log(1 + e)` for `e` from 0 to 1, to the context's precision: below
    `10^-40` as `e - e^2 / 2 + e^3 / 3`, within `e^4` of it."""

    if e < Decimal("1e-40"):
        return e - e * e / 2 + e * e * e / 3
    return (1 + e).ln()


def _term(x: float, t: float, w: float | None) -> Decimal:
    """The exact term, to the context's precision; `c` is one without a
    weight."""

    X, T = Decimal(x), Decimal(t)
    a = abs(X)
    W = Decimal(1) if w is None else Decimal(w)
    k = (1 - T) if x >= 0 else W * T
    c = Decimal(1) if w is None else (1 - T) + W * T
    # Below e^-100000 the tail is below any float's rounding of what is left.
    tail = Decimal(0) if a > 100000 else _log1p((-a).exp())
    return k * a + c * tail


def _exact_terms(x, t, w, prec=120):
    """Each exact term, to `prec` digits."""

    with decimal.localcontext(prec=prec, Emax=10**6, Emin=-(10**6)):
        weights = [None] * len(x) if w is None else [float(v) for v in w]
        return [_term(float(a), float(b), c) for a, b, c in zip(x, t, weights)]


def _expected(terms, dtype, reduction):
    if reduction == "none":
        return np.array([_nearest(term, dtype) for term in terms])
    total = sum((Fraction(term) for term in terms), Fraction(0))
    divisor = len(terms) if reduction == "mean" else 1
    return np.array(_nearest(total / divisor, dtype))


def _loss(x, t, w, dtype, reduction):
    weight = None if w is None else mt.Tensor(w, dtype=dtype)
    out = F.binary_cross_entropy_with_logits(
        mt.Tensor(x, dtype=dtype),
        mt.Tensor(t, dtype=dtype),
        pos_weight=weight,
        reduction=reduction,
    )
    return out.numpy().astype(np.float64)


def _check(x, t, w, dtype, reductions=("none", "sum", "mean"), prec=120):
    x = np.asarray(x, dtype=np.float64).astype(dtype)
    t = np.asarray(t, dtype=np.float64).astype(dtype)
    if w is not None:
        w = np.asarray(w, dtype=np.float64).astype(dtype)
    terms = _exact_terms(x, t, w, prec)
    for reduction in reductions:
        got = _loss(x, t, w, dtype, reduction)
        want = _expected(terms, dtype, reduction)
        np.testing.assert_array_equal(got, want, err_msg=reduction)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("labels", ["soft", "hard", "confident", "outside"])
def test_terms_sums_and_means(dtype, weighted, labels):
    rng = np.random.default_rng(1409 + 7 * weighted)
    for _ in range(8):
        n = int(rng.integers(1, 80))
        x = rng.standard_normal(n) * rng.choice([0.01, 1.0, 5.0, 40.0])
        if labels == "soft":
            t = rng.random(n)
        elif labels == "hard":
            t = np.round(rng.random(n))
        elif labels == "confident":
            # The label each logit predicts: small losses.
            t = (x > 0).astype(np.float64)
        else:
            # Beyond `[0, 1]`, where `k |x|` and `c log(1 + e^-|x|)` cancel.
            t = rng.standard_normal(n) * 2
        w = rng.random(n) * 3 if weighted else None
        _check(x, t, w, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weighted", [False, True])
def test_logits_far_out(dtype, weighted):
    # Logits from subnormal to past where `e^-|x|` leaves every float, on
    # either side of zero, against targets that leave either part alone.
    sizes = [0.0, 1e-45, 20.0, 89.0, 104.0, 300.5, 600.0, 600.5, 745.0, 3000.5]
    sizes += [1e10, 3e38]
    if dtype == "float64":
        sizes += [5e-324, 1e-300, 1e300]
    x = [sign * size for size in sizes for sign in (1.0, -1.0)]
    for target in (0.0, 1.0, 0.5, 1e-30):
        t = [target] * len(x)
        w = [2.5] * len(x) if weighted else None
        _check(x, t, w, dtype, prec=700)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_a_tie_that_only_a_far_logit_breaks(dtype, reduction):
    # The parts `k |x|` come to a halfway point between two floats, 4.5 or
    # 1.5 units above 3072, and what is left, each `c log(1 + e^-|x|)`, lies
    # below 2^-4300: the largest of those says which float is the nearest.
    eps = float(np.finfo(dtype).eps)
    high, low = 1 + 3 * eps, 1 + eps
    for x, t, w, units in [
        ([-3072.0], [high], None, 5),
        # A factor `c` of `-eps`.
        ([-3072.0], [2 * low], [0.5], 1),
        # Beside a term that is that and no more, of the other sign: of a
        # logit further out, then of one less far.
        ([-3072.0, 4096.0], [high, 1.0], [1.0, -1.0], 5),
        ([-3072.0, 3000.0], [low, 1.0], [1.0, -1.0], 1),
        # And of one as far, which leaves the halfway point.
        ([-3072.0, 3072.0], [high, 1.0], [1.0, -1.0], 4),
        ([-3072.0, 3072.0], [low, 1.0], [1.0, -1.0], 2),
    ]:
        if reduction == "none" and len(x) > 1:
            continue
        want = 3072 + units * 2048 * eps
        got = _loss(x, t, w, dtype, reduction)
        assert got.item() == (want if reduction != "mean" else want / len(x)), x


@pytest.mark.parametrize("dtype", DTYPES)
def test_targets_and_weights_beyond_the_unit_range(dtype):
    x = [0.5, -0.5, 3.0, -3.0, 1e-8, -40.0, 0.0, 2.0]
    for t in (-1.0, 2.0, 1e20, -3.5):
        for w in (None, 0.0, 2.5, -1.0):
            weights = None if w is None else [w] * len(x)
            _check(x, [t] * len(x), weights, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_many_terms(dtype):
    # Many blocks of terms, and a float32 count past what one block holds.
    rng = np.random.default_rng(1423)
    n = 10000
    x = rng.standard_normal(n) * 4
    t = rng.random(n)
    _check(x, t, None, dtype, reductions=("sum", "mean"), prec=60)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weighted", [False, True])
def test_values_that_are_not_finite(dtype, weighted):
    inf, nan = math.inf, math.nan
    x = np.array([inf, inf, -inf, -inf, nan, 1.0, 0.0])
    t = np.array([1.0, 0.25, 0.0, 0.5, 0.5, nan, 0.0])
    w = np.ones(x.size) if weighted else None
    with decimal.localcontext(prec=120):
        log_2 = Fraction(Decimal(2).ln())
    got = _loss(x.astype(dtype), t.astype(dtype), w, dtype, "none")
    # At an infinite logit `k |x|`, and nothing where `k` is.
    want = [0.0, inf, 0.0, inf, nan, nan, _nearest(log_2, dtype)]
    np.testing.assert_array_equal(got, want)
    assert not np.signbit(got[0]) and not np.signbit(got[2])
    for reduction in ("sum", "mean"):
        assert _loss(x[:4], t[:4], None, dtype, reduction) == inf
        assert math.isnan(_loss(x[4:], t[4:], None, dtype, reduction))
        # Zeros at infinite logits beside a finite term, `log 2`.
        got = _loss(x[[0, 2, 6]], t[[0, 2, 6]], None, dtype, reduction)
        assert got == _nearest(log_2 / (3 if reduction == "mean" else 1), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_an_infinite_target(dtype):
    # The formula's value: with no weight, or a weight of one, `c` is one.
    x = np.array([2.0, -2.0, 0.0])
    t = np.array([math.inf, math.inf, math.inf])
    want = [-math.inf, math.inf, math.nan]
    for w in (None, np.ones(3)):
        got = _loss(x.astype(dtype), t.astype(dtype), w, dtype, "none")
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_nothing_to_reduce(dtype):
    empty = np.zeros(0)
    assert _loss(empty, empty, None, dtype, "sum") == 0.0
    assert math.isnan(_loss(empty, empty, None, dtype, "mean"))
