# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float64 `atan`, `asin` and `acos`, and their gradients, against exact values.

Each is an angle `atan(t)`, `t` at most one, or `pi / 2` less one: `t` is `x`
or `1 / x` for `atan`, and `x / s` or `s / x` for `s = sqrt((1 - x)(1 + x))`
for the others. `atan(t)` is Euler's series, `t / (1 + t^2)` times the sum of
`(2n)!! / (2n + 1)!!` times `(t^2 / (1 + t^2))^n`, every term positive. Each
value must be the float nearest the exact one.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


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


def _atan(t: Decimal) -> Decimal:
    """`atan(t)` for `t` from zero to one, by Euler's series."""

    q = 1 + t * t
    y = t * t / q
    term = total = Decimal(1)
    n = 0
    limit = Decimal(10) ** -(getcontext().prec + 2)
    while term > limit:
        n += 1
        term = term * y * (2 * n) / (2 * n + 1)
        total += term
    return t / q * total


def _exact(name: str, x: float) -> Fraction:
    with localcontext() as context:
        context.prec = 80
        m = abs(Decimal(x))
        half = _pi() / 2
        if name == "atan":
            value = _atan(m) if m <= 1 else half - _atan(1 / m)
            return Fraction(value) if x >= 0 else -Fraction(value)
        s = ((1 - m) * (1 + m)).sqrt()
        near = m <= s
        if name == "asin":
            value = _atan(m / s) if near else half - _atan(s / m)
            return Fraction(value) if x >= 0 else -Fraction(value)
        value = half - _atan(m / s) if near else _atan(s / m)
        return Fraction(value) if x >= 0 else Fraction(2 * half - value)


def _nearest(value: Fraction) -> float:
    """The float64 nearest `value`, ties to even, subnormals included."""

    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude == 0:
        return sign * 0.0
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 52, -1074)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 1024 else float(rounded))


def _same(got: float, want: float) -> bool:
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


_TANGENTS = [
    5e-324,
    1e-300,
    2.0**-28,
    2.0**-27,
    1e-5,
    0.03125,
    0.5,
    0.7071067811865476,
    1.0 - 2.0**-53,
    1.0,
    1.0 + 2.0**-52,
    2.0,
    15.96875,
    16.0,
    1e10,
    2.0**52,
    2.0**53 - 1,
    2.0**53,
    1e300,
    1.7976931348623157e308,
]

_SINES = [
    5e-324,
    1e-300,
    2.0**-28,
    2.0**-27,
    1e-5,
    0.03125,
    0.5,
    0.7071067811865475,
    0.7071067811865476,
    0.99,
    1.0 - 2.0**-30,
    1.0 - 2.0**-53,
]


def _inputs(name: str) -> list[float]:
    rng = random.Random(20261209)
    if name == "atan":
        spread = [rng.uniform(0.0, 2.0) for _ in range(30)]
        spread += [math.exp(rng.uniform(-40.0, 40.0)) for _ in range(15)]
        points = _TANGENTS + spread
    else:
        spread = [rng.uniform(0.0, 1.0) for _ in range(40)]
        spread += [1.0 - math.exp(-rng.uniform(1.0, 36.0)) for _ in range(10)]
        points = _SINES + spread
    return points + [-x for x in points]


@pytest.mark.parametrize("name", ["atan", "asin", "acos"])
def test_float64_values_are_the_nearest_floats(name):
    xs = _inputs(name) + ([] if name == "atan" else [1.0, -1.0])
    got = getattr(mt.Tensor(np.array(xs), dtype="float64"), name)().numpy()
    for x, g in zip(xs, got):
        want = _nearest(_exact(name, x))
        assert _same(float(g), want), (name, x, float(g), want)


def test_float64_specials():
    t = mt.Tensor(np.array([0.0, -0.0, np.inf, -np.inf, np.nan]), dtype="float64")
    atan = t.atan().numpy()
    assert _same(atan[0], 0.0) and _same(atan[1], -0.0)
    assert atan[2] == math.pi / 2 and atan[3] == -math.pi / 2 and np.isnan(atan[4])
    t = mt.Tensor(
        np.array([0.0, -0.0, 1.5, -1.5, np.inf, -np.inf, np.nan]), dtype="float64"
    )
    asin, acos = t.asin().numpy(), t.acos().numpy()
    assert _same(asin[0], 0.0) and _same(asin[1], -0.0)
    assert acos[0] == math.pi / 2 and acos[1] == math.pi / 2
    assert all(np.isnan(v) for v in (*asin[2:], *acos[2:]))


def _slope(name: str, x: float) -> Fraction:
    if name == "atan":
        return 1 / (1 + Fraction(x) ** 2)
    with localcontext() as context:
        context.prec = 80
        d = Decimal(x)
        slope = Fraction(1 / ((1 - d) * (1 + d)).sqrt())
    return slope if name == "asin" else -slope


@pytest.mark.parametrize("name", ["atan", "asin", "acos"])
@pytest.mark.parametrize("scale", [1.0, -3.0, 1e300, 1e-300, 1.7976931348623157e308])
def test_float64_slopes_are_the_nearest_floats(name, scale):
    xs = _inputs(name) + [0.0, -0.0]
    t = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
    getattr(t, name)().backward(mt.Tensor(np.full(len(xs), scale), dtype="float64"))
    got = t.grad.numpy()
    for x, g in zip(xs, got):
        want = _nearest(Fraction(scale) * _slope(name, x))
        assert _same(float(g), want), (name, x, scale, float(g), want)


def test_float64_slopes_at_the_ends():
    # `asin` and `acos` are vertical at `±1`: an infinite gradient of the
    # incoming one's sign, against it for `acos`; `atan`'s at `±1` is exactly
    # half the incoming one, here halfway between zero and the least
    # subnormal, and rounds to the even zero.
    t = mt.Tensor(np.array([1.0, -1.0]), dtype="float64", requires_grad=True)
    t.asin().backward(mt.Tensor(np.array([2.0, -2.0]), dtype="float64"))
    assert t.grad.numpy().tolist() == [math.inf, -math.inf]
    t = mt.Tensor(np.array([1.0, -1.0]), dtype="float64", requires_grad=True)
    t.acos().backward(mt.Tensor(np.array([2.0, -2.0]), dtype="float64"))
    assert t.grad.numpy().tolist() == [-math.inf, math.inf]
    t = mt.Tensor(np.array([1.0, -1.0, 1.0]), dtype="float64", requires_grad=True)
    t.atan().backward(mt.Tensor(np.array([5e-324, -5e-324, 3.0]), dtype="float64"))
    got = t.grad.numpy()
    assert _same(got[0], 0.0) and _same(got[1], -0.0) and got[2] == 1.5
