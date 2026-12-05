# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float64 `sigmoid`, `tanh` and `silu`, against exact values.

Through the platform's `tanh` and a float64 formula, a quarter of `tanh`'s
values and four in ten of `sigmoid`'s and `silu`'s were an ulp or two from the
float nearest the exact one. Each is now that float, out to the subnormals
and the ends where it is one, zero or `x` itself.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F


def _nearest(value) -> float:
    """The float64 nearest `value`, ties to even, subnormals included."""

    value = Fraction(value)
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 52, -1074)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 1024 else float(rounded))


def _expm1(y: Decimal) -> Decimal:
    """`e^y - 1`, by its series below one in size, where the subtraction
    would cancel the digits kept."""

    if abs(y) >= 1:
        return y.exp() - 1
    term = total = y
    n = 1
    while term != 0 and abs(term) > abs(total) * Decimal(10) ** -90:
        n += 1
        term = term * y / n
        total += term
    return total


def _tanh_of(d: Decimal) -> Fraction:
    e = Fraction(_expm1(2 * d))
    return e / (e + 2)


def _tanh(x: float) -> Fraction:
    return _tanh_of(Decimal(x))


def _sigmoid(x: float) -> Fraction:
    # `(1 + tanh(x / 2)) / 2` near zero, exactly in fractions, so that what
    # a small `x` moves it by is not rounded away beside a half.
    d = Decimal(x)
    if abs(x) < 1:
        return (1 + _tanh_of(d / 2)) / 2
    return Fraction(1 / (1 + (-d).exp()))


def _silu(x: float) -> Fraction:
    return Fraction(x) * _sigmoid(x)


_EXACT = {"sigmoid": _sigmoid, "tanh": _tanh, "silu": _silu}
_OURS = {
    "sigmoid": lambda t: t.sigmoid(),
    "tanh": lambda t: t.tanh(),
    "silu": F.silu,
}


def _check(name: str, values) -> None:
    x = np.asarray(values, dtype=np.float64)
    got = _OURS[name](mt.Tensor(x, dtype="float64")).numpy()
    with localcontext() as context:
        context.prec = 80
        want = [_nearest(_EXACT[name](float(a))) for a in x]
    for a, g, w in zip(x, got, want):
        assert g == w and math.copysign(1, g) == math.copysign(1, w), (name, a, g, w)


@pytest.mark.parametrize("name", ["sigmoid", "tanh", "silu"])
def test_random_values_are_the_nearest_floats(name):
    rng = np.random.default_rng(len(name))
    _check(name, rng.uniform(-40, 40, 3000))
    _check(name, rng.standard_normal(2000) * 3)


@pytest.mark.parametrize("name", ["sigmoid", "tanh", "silu"])
def test_small_values(name):
    rng = np.random.default_rng(7)
    _check(name, rng.choice([-1.0, 1.0], 400) * 2.0 ** rng.uniform(-60, -1, 400))
    _check(name, [2.0**-27, -(2.0**-27), 2.0**-28, 1e-300, -1e-300, 5e-324, -5e-324])


def test_sigmoid_and_silu_into_the_subnormals():
    rng = np.random.default_rng(11)
    tail = rng.uniform(-765, -690, 600)
    _check("sigmoid", tail)
    _check("silu", tail)
    _check("sigmoid", [-708.0, -708.5, -744.0, -745.0, -745.1, -745.2, -746.0])
    _check("silu", [-700.0, -740.0, -745.0, -750.0, -752.0, -755.0, -760.0])


@pytest.mark.parametrize(
    "name,points",
    [
        ("sigmoid", [37.4, 37.43, 37.5, 38.0, 700.0, -36.7, -37.5]),
        ("tanh", [19.0, 19.06, 19.07, 19.5, 30.0, -19.06, -19.5]),
        ("silu", [38.0, 38.12, 38.2, 39.0, 600.0, -38.0, -39.0]),
    ],
)
def test_where_the_value_meets_its_limit(name, points):
    _check(name, points)


def test_ends_and_signed_zeros():
    x = mt.Tensor([math.inf, -math.inf, math.nan, 0.0, -0.0], dtype="float64")
    s = x.sigmoid().numpy()
    assert s[0] == 1.0 and s[1] == 0.0 and math.isnan(s[2]) and s[3] == s[4] == 0.5
    t = x.tanh().numpy()
    assert t[0] == 1.0 and t[1] == -1.0 and math.isnan(t[2])
    assert math.copysign(1, t[3]) == 1 and math.copysign(1, t[4]) == -1
    u = F.silu(x).numpy()
    assert u[0] == math.inf and u[1] == 0.0 and math.copysign(1, u[1]) == -1
    assert math.isnan(u[2])
    assert math.copysign(1, u[3]) == 1 and math.copysign(1, u[4]) == -1
