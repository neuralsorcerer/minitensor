# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""GELU's tanh form, `x / (1 + e^-2u)` for `u = sqrt(2/pi) (x + 0.044715
x^3)`, and its gradient, against exact values.

Above one the value is `x / (1 + e^-2u)` and below minus one `x e^2u / (1 +
e^2u)`, neither of which cancels; between them it is `x / 2 + x tanh(u) / 2`,
`tanh(u) = E / (E + 2)` for `E = e^2u - 1` from its series, so that a tiny `x`
keeps the side of `x / 2` its value lies on. The slope is `1/2 + D`, `D` its
distance from one half the same way. Each value must be the float nearest
the exact one.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_DIGITS = 80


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


def _root() -> Decimal:
    with localcontext() as context:
        context.prec = _DIGITS + 20
        return (2 / _pi()).sqrt()


_ROOT = _root()
_CUBIC = Decimal("0.044715")


def _expm1(z: Decimal) -> Decimal:
    """`e^z - 1` for `|z|` up to a few, by its series."""

    term = total = z
    k = 1
    limit = Decimal(10) ** -(getcontext().prec + 2)
    while True:
        k += 1
        term = term * z / k
        total += term
        if abs(term) <= abs(total) * limit:
            return total


def _value(x: float) -> Fraction:
    with localcontext() as context:
        context.prec = _DIGITS
        d = Decimal(x)
        u = _ROOT * (d + _CUBIC * d * d * d)
        if x > 1:
            return Fraction(d / (1 + (-2 * u).exp()))
        if x < -1:
            e = (2 * u).exp()
            return Fraction(d * e / (1 + e))
        e = _expm1(2 * u)
        # `x / 2` stays exact: where it is halfway between two floats, the
        # rest decides the side.
        return Fraction(x) / 2 + Fraction(d * e / (e + 2) / 2)


_SLOPES: dict[float, Fraction] = {}


def _slope(x: float) -> Fraction:
    """`s + 2x u' r / (1 + r)^2` for `r = e^-2|u|` and `s` its logistic, as
    one half and the rest."""

    if x not in _SLOPES:
        with localcontext() as context:
            context.prec = _DIGITS
            d = Decimal(x)
            u = _ROOT * (d + _CUBIC * d * d * d)
            rise = _ROOT * (1 + 3 * _CUBIC * d * d)
            if abs(u) >= 2:
                r = (-2 * abs(u)).exp()
                s = 1 / (1 + r) if x > 0 else r / (1 + r)
                _SLOPES[x] = Fraction(s + 2 * d * rise * r / ((1 + r) * (1 + r)))
            else:
                e = _expm1(-2 * abs(u))
                r = 1 + e
                # `s - 1/2` is `-e / 2(1 + r)` above zero and `e / 2(1 + r)`
                # below.
                half = -e / (2 * (1 + r)) if x > 0 else e / (2 * (1 + r))
                _SLOPES[x] = Fraction(1, 2) + Fraction(
                    half + 2 * d * rise * r / ((1 + r) * (1 + r))
                )
    return _SLOPES[x]


def _nearest(
    value: Fraction, digits: int = 53, least: int = -1074, top: int = 1024
) -> float:
    """The float nearest `value` with `digits` significant bits, ties to even,
    subnormals down to `2^least` included."""

    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude == 0:
        return sign * 0.0
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - digits + 1, least)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** top else float(rounded))


def _same(got: float, want: float) -> bool:
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


_POINTS = [
    5e-324,
    1.5e-323,
    2.2250738585072014e-308,
    1e-300,
    3e-151,
    3.1e-151,
    1e-20,
    1e-8,
    0.001,
    0.1,
    0.5,
    0.7524614220710163,
    1.0,
    2.0,
    3.0,
    5.0,
    7.0,
    7.2,
    7.5,
    8.0,
    10.0,
    20.0,
    21.0,
    21.54,
    21.55,
    21.6,
    24.0,
    27.09,
    27.1,
    27.2,
]


def _inputs() -> list[float]:
    rng = random.Random(20261207)
    spread = [rng.uniform(0.0, 8.5) for _ in range(40)]
    spread += [rng.uniform(8.5, 28.0) for _ in range(12)]
    points = _POINTS + spread
    return points + [-x for x in points]


def test_float64_values_are_the_nearest_floats():
    xs = _inputs()
    t = mt.Tensor(np.array(xs, dtype=np.float64), dtype="float64")
    got = t.gelu(approximate="tanh").numpy()
    for x, g in zip(xs, got):
        want = _nearest(_value(x))
        assert _same(float(g), want), (x, float(g), want)


def test_float64_specials():
    t = mt.Tensor(np.array([0.0, -0.0, np.inf, -np.inf, np.nan]), dtype="float64")
    got = t.gelu(approximate="tanh").numpy()
    assert _same(got[0], 0.0) and _same(got[1], -0.0)
    assert got[2] == np.inf and _same(got[3], -0.0) and np.isnan(got[4])


@pytest.mark.parametrize(
    "scale", [1.0, -3.0, 1e300, 1e-300, 1.7976931348623157e308, -5e-324]
)
def test_float64_slopes_are_the_nearest_floats(scale):
    xs = _inputs() + [0.0, -0.0]
    t = mt.Tensor(np.array(xs, dtype=np.float64), dtype="float64", requires_grad=True)
    y = t.gelu(approximate="tanh")
    y.backward(mt.Tensor(np.full(len(xs), scale), dtype="float64"))
    got = t.grad.numpy()
    for x, g in zip(xs, got):
        want = _nearest(Fraction(scale) * _slope(x))
        assert _same(float(g), want), (x, scale, float(g), want)


# float32 inputs whose float64, in the float32 kernel, lies near enough a
# float32 halfway point that the kernel takes them again from the exact value.
_HARD = [
    0x334AA74C,
    0x34D6F267,
    0x372F0BB8,
    0x39A07A4C,
    0x3C041666,
    0x3EA54830,
    0xB34AA762,
    0xB5280821,
    0xB789E0B3,
    0xB9F0440B,
    0xBC7B393B,
    0xBED6CA44,
]


def test_float32_values_are_the_nearest_floats():
    bits = np.array(_HARD, dtype=np.uint32)
    x = np.concatenate([bits.view(np.float32), -bits.view(np.float32)])
    rng = np.random.default_rng(7)
    x = np.concatenate([x, rng.uniform(-15.0, 9.0, 300).astype(np.float32)])
    got = mt.Tensor(x, dtype="float32").gelu(approximate="tanh").numpy()
    for a, g in zip(x, got):
        want = _nearest(_value(float(a)), 24, -149, 128)
        assert _same(float(g), want), (float(a), float(g), want)
