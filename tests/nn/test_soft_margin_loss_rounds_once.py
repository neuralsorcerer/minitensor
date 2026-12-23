# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`soft_margin_loss`'s loss and gradients against exact values.

Each term `log(1 + e^-s)`, `s = y x`, was a softplus of the rounded product,
and its slopes `-y σ(-s)` and `-x σ(-s)` came through autograd's roundings:
a seventh of the float64 terms were not the float nearest the exact one, a sum
or a mean one in ten, and two gradients in five. Each term, each sum and
mean, and each gradient is now the float nearest its exact value, for any
target, not only one of `+1` and `-1`.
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


def _exact(x: float, y: float):
    """The term `log(1 + e^-s)` and `σ(-s)`, `s = y x`: the parts of each
    that are exact as fractions, and the rest to the context's precision,
    so that a tail too small to see beside the rest is still kept."""

    s = Fraction(y) * Fraction(x)
    size = abs(s)
    # Below e^-100000 the exponential is below any float's rounding.
    if size > 100000:
        u = Decimal(0)
    else:
        u = (-(Decimal(size.numerator) / Decimal(size.denominator))).exp()
    term = Fraction(_log1p(u)) + (-s if s < 0 else 0)
    small = Fraction(u / (1 + u))
    return term, small if s >= 0 else 1 - small


def _check(x, y, dtype, reduction, upstream=None, prec=120):
    x = np.asarray(x, dtype=np.float64).astype(dtype)
    y = np.asarray(y, dtype=np.float64).astype(dtype)
    xi = mt.Tensor(x, dtype=dtype, requires_grad=True)
    yi = mt.Tensor(y, dtype=dtype, requires_grad=True)
    loss = F.soft_margin_loss(xi, yi, reduction=reduction)
    with decimal.localcontext(prec=prec, Emax=10**6, Emin=-(10**6)):
        exact = [_exact(float(a), float(b)) for a, b in zip(x, y)]
    terms = [term for term, _ in exact]
    if reduction == "none":
        want = [_nearest(term, dtype) for term in terms]
        g = np.asarray(upstream, dtype=np.float64).astype(dtype)
        loss.backward(mt.Tensor(g, dtype=dtype))
        shares = [Fraction(float(v)) for v in g]
    else:
        total = sum(terms, Fraction(0))
        want = [_nearest(total / (x.size if reduction == "mean" else 1), dtype)]
        loss.backward()
        shares = [Fraction(1, x.size if reduction == "mean" else 1)] * x.size
    np.testing.assert_array_equal(loss.numpy().astype(np.float64).reshape(-1), want)
    for tensor, factors in ((xi, y), (yi, x)):
        want = [
            _nearest(-Fraction(float(f)) * sigma * g, dtype)
            for f, (_, sigma), g in zip(factors, exact, shares)
        ]
        np.testing.assert_array_equal(tensor.grad.numpy().astype(np.float64), want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("labels", ["signs", "any"])
def test_terms_sums_means_and_gradients(dtype, reduction, labels):
    rng = np.random.default_rng(1493 + (labels == "any"))
    for _ in range(8):
        n = int(rng.integers(1, 60))
        x = rng.standard_normal(n) * rng.choice([0.01, 1.0, 5.0, 40.0])
        if labels == "signs":
            y = rng.choice([-1.0, 1.0], n)
        else:
            y = rng.standard_normal(n) * 2
        _check(x, y, dtype, reduction, rng.standard_normal(n))


@pytest.mark.parametrize("dtype", DTYPES)
def test_margins_far_out(dtype):
    # Margins from nothing to past where `e^-|s|` leaves every float, either
    # way, against targets of either sign, zero and below one.
    sizes = [0.0, 1e-30, 1e-8, 1.0, 20.0, 104.0, 300.0, 600.5, 750.0, 3000.0, 1e10]
    x = [sign * size for size in sizes for sign in (1.0, -1.0)]
    for target in (1.0, -1.0, 0.0, 0.5, -2.0):
        y = [target] * len(x)
        upstream = np.linspace(-2.0, 2.0, len(x))
        _check(x, y, dtype, "none", upstream)
        _check(x, y, dtype, "sum")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_a_tie_that_only_a_far_margin_breaks(dtype, reduction):
    # `|s|` on a halfway point between two floats, and `log(1 + e^-|s|)`,
    # below 2^-4300, on the side of the one above it.
    eps = float(np.finfo(dtype).eps)
    for x, y in [
        ([-3072.0], [1 + 3 * eps]),
        ([3072.0], [-1 - eps]),
        ([-3072.0, 4096.0], [1 + 3 * eps, 1.0]),
        ([-3072.0, 6144.0], [0.5 + 3 * eps, -0.25]),
    ]:
        _check(x, y, dtype, reduction, [3.0] * len(x))


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_that_are_not_finite(dtype):
    inf, nan = math.inf, math.nan
    got = F.soft_margin_loss(
        mt.Tensor([nan, inf, -inf, 1.0, inf], dtype=dtype),
        mt.Tensor([1.0, 1.0, 1.0, nan, -1.0], dtype=dtype),
        reduction="none",
    )
    np.testing.assert_array_equal(got.numpy(), [nan, 0.0, inf, nan, inf])


@pytest.mark.parametrize("dtype", DTYPES)
def test_nothing_to_reduce(dtype):
    empty = mt.Tensor(np.zeros(0), dtype=dtype)
    assert F.soft_margin_loss(empty, empty, reduction="sum").item() == 0.0
    assert math.isnan(F.soft_margin_loss(empty, empty, reduction="mean").item())
