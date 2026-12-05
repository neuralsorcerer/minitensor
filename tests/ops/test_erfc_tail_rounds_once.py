# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float32 `erfc` and GELU's tail, against exact values.

Past 2, `erfc(x)` is `e^-x^2` times a fitted factor, and the exponential was a
seventh-degree series good to a relative 2^-28: one float32 `erfc` in two
hundred there was an ulp from the float nearest the exact value, and so was
GELU, `x erfc(-x / sqrt 2) / 2`, for one negative `x` in two hundred below
-2.8. The exponential is now float64's own, and each is the nearest float.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_DIGITS = 170


def _pi() -> Decimal:
    """`pi` to the context's precision, by its arcsine series."""

    with localcontext() as context:
        context.prec += 4
        lasts, t, s, n, na, d, da = 0, Decimal(3), Decimal(3), 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
    return +s


def _erfc(x: Decimal) -> Decimal:
    """`erfc(x)` for `x` above zero, from `erf(x) = 2x e^-x^2 / sqrt(pi) *
    sum (2x^2)^n / (2n + 1)!!`, whose terms are all positive: the digits
    the subtraction from one cancels are carried beyond the ones kept."""

    with localcontext() as context:
        context.prec = _DIGITS
        square = x * x
        term = total = Decimal(1)
        n = 0
        while term > total * Decimal(10) ** (-_DIGITS):
            n += 1
            term = term * 2 * square / (2 * n + 1)
            total += term
        return 1 - 2 * x * (-square).exp() / _pi().sqrt() * total


def _float32(value: Decimal) -> float:
    """The float32 nearest `value`, ties to even, subnormals included."""

    value = Fraction(value)
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 23, -149)
    rounded = round(magnitude / unit) * unit
    return sign * float(np.float32(float(rounded)))


def test_erfc_past_two_is_the_nearest_float32():
    rng = np.random.default_rng(31)
    x = rng.uniform(2.0, 10.1, 2000).astype(np.float32)
    got = mt.erfc(mt.Tensor(x, dtype="float32")).numpy().astype(np.float64)
    want = [_float32(_erfc(Decimal(float(a)))) for a in x]
    np.testing.assert_array_equal(got, want)


def test_gelu_in_its_negative_tail_is_the_nearest_float32():
    rng = np.random.default_rng(37)
    x = rng.uniform(-14.5, -2.8, 2000).astype(np.float32)
    got = F.gelu(mt.Tensor(x, dtype="float32")).numpy().astype(np.float64)
    with localcontext() as context:
        context.prec = _DIGITS
        half = Decimal(2).sqrt() / 2
        want = [
            _float32(Decimal(float(a)) * _erfc(-Decimal(float(a)) * half) / 2)
            for a in x
        ]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("x", [2.0, 3.5, 6.0, 9.0, 10.0])
def test_erfc_at_whole_and_half_points(x):
    got = float(mt.erfc(mt.Tensor([x], dtype="float32")).numpy()[0])
    assert got == _float32(_erfc(Decimal(x)))
