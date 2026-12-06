# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`gelu`, its exact form, and its gradient against exact values.

`gelu(x) = x Phi(x) = x / 2 + x^2 R` and `gelu'(x) = 1/2 + x R'`, for `R =
e^(-x^2 / 2) sum x^2n / (2n + 1)!! / sqrt(2 pi)` and `R'` the same with one
more added to the sum. Every term of the sums is positive; below zero the
results cancel by as many digits as `e^(-x^2 / 2)` lies below one, and the
sums are carried that many digits further. Each value must be the float
nearest the exact one.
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


def _root_two_pi() -> Decimal:
    with localcontext() as context:
        context.prec = 800
        return (2 * _pi()).sqrt()


_ROOT_TWO_PI = _root_two_pi()


def _digits(x: float) -> int:
    """Digits enough for `x`: below zero, `e^(-x^2 / 2)`'s more."""

    return 60 + (int(x * x * 0.2172) if x < 0 else 0)


def _ratio(d: Decimal, more: int) -> Decimal:
    """`e^(-x^2 / 2) (sum x^2n / (2n + 1)!! + more) / sqrt(2 pi)` for `x = d`,
    in the context's precision."""

    q = d * d
    term = total = Decimal(1)
    k = 1
    limit = Decimal(10) ** -getcontext().prec
    while True:
        k += 2
        term = term * q / k
        total += term
        if k > 2 * q and term < total * limit:
            break
    return (-q / 2).exp() * (total + more) / _ROOT_TWO_PI


def _gelu_exact(x: float) -> Fraction:
    # `x / 2` stays exact: where it is halfway between two floats, the tail
    # decides the side.
    with localcontext() as context:
        context.prec = _digits(x)
        d = Decimal(x)
        return Fraction(x) / 2 + Fraction(d * d * _ratio(d, 0))


_SLOPES: dict[float, Fraction] = {}


def _slope_exact(x: float) -> Fraction:
    if x not in _SLOPES:
        with localcontext() as context:
            context.prec = _digits(x)
            d = Decimal(x)
            _SLOPES[x] = Fraction(1, 2) + Fraction(d * _ratio(d, 1))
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
    0.7517915246935645,
    1.0,
    2.0,
    3.0,
    4.242640687119285,
    4.242640687119286,
    5.0,
    7.0,
    8.29,
    8.3,
    8.7,
    8.72,
    9.0,
    10.0,
    20.0,
    37.6,
    38.0,
    38.58,
    38.6,
    44.7,
    45.0,
    50.0,
    53.99,
    54.0,
]


def _inputs() -> list[float]:
    rng = random.Random(20261206)
    spread = [rng.uniform(0.0, 9.5) for _ in range(40)]
    spread += [rng.uniform(9.5, 55.0) for _ in range(12)]
    points = _POINTS + spread
    return points + [-x for x in points]


def test_float64_values_are_the_nearest_floats():
    xs = _inputs()
    t = mt.Tensor(np.array(xs, dtype=np.float64), dtype="float64")
    got = t.gelu(approximate="none").numpy()
    for x, g in zip(xs, got):
        want = _nearest(_gelu_exact(x))
        assert _same(float(g), want), (x, float(g), want)


def test_float64_specials():
    t = mt.Tensor(np.array([0.0, -0.0, np.inf, -np.inf, np.nan]), dtype="float64")
    got = t.gelu(approximate="none").numpy()
    assert _same(got[0], 0.0) and _same(got[1], -0.0)
    assert got[2] == np.inf and _same(got[3], -0.0) and np.isnan(got[4])


@pytest.mark.parametrize(
    "scale", [1.0, -3.0, 1e300, 1e-300, 1.7976931348623157e308, -5e-324]
)
def test_float64_slopes_are_the_nearest_floats(scale):
    xs = _inputs() + [0.0, -0.0]
    t = mt.Tensor(np.array(xs, dtype=np.float64), dtype="float64", requires_grad=True)
    y = t.gelu(approximate="none")
    y.backward(mt.Tensor(np.full(len(xs), scale), dtype="float64"))
    got = t.grad.numpy()
    for x, g in zip(xs, got):
        want = _nearest(Fraction(scale) * _slope_exact(x))
        assert _same(float(g), want), (x, scale, float(g), want)


# float32 inputs whose `gelu` the float32 kernel, narrowing its float64 as it
# came, rounded the other way from the exact value: each lies within the
# float64's error of a float32 halfway point -- up to some 3900 ulps, from
# the `erfc` it is formed from.
_HARD = [
    0x37B0A46F,
    0xBFEFF58D,
    0xC0186373,
    0xC044861C,
    0xC05BF0E6,
    0xC0863C82,
    0xC0925885,
    0xC09F7C81,
    0xC0B58B04,
    0xC0D76985,
    0xC0F95BDE,
    0xC1092947,
    0xC13CED3A,
]


def test_float32_values_are_the_nearest_floats():
    bits = np.array(_HARD, dtype=np.uint32)
    x = np.concatenate([bits.view(np.float32), -bits.view(np.float32)])
    rng = np.random.default_rng(6)
    x = np.concatenate([x, rng.uniform(-12.0, 12.0, 200).astype(np.float32)])
    got = mt.Tensor(x, dtype="float32").gelu(approximate="none").numpy()
    for a, g in zip(x, got):
        want = _nearest(_gelu_exact(float(a)), 24, -149, 128)
        assert _same(float(g), want), (float(a), float(g), want)


@pytest.mark.parametrize("scale", [1e30, 3.4028234663852886e38, -2.5e35])
def test_float32_slopes_in_the_tail_under_a_large_gradient(scale):
    # The slope `Phi(x) + x phi(x)` falls below float32's range near -14,
    # but an incoming gradient past 1e30 brings it back down to about -20,
    # where `Phi(x)` is still a relative `1 / x^2` of it: taken as zero there,
    # or from an `erfc` fit past its range, the gradient was not the nearest
    # float32.
    rng = np.random.default_rng(9)
    x = np.concatenate(
        [np.linspace(-20.25, -13.5, 28), rng.uniform(-20.25, -13.5, 20)]
    ).astype(np.float32)
    g = np.full(len(x), scale, dtype=np.float32)
    t = mt.Tensor(x, dtype="float32", requires_grad=True)
    t.gelu(approximate="none").backward(mt.Tensor(g, dtype="float32"))
    for a, v in zip(x, t.grad.numpy()):
        want = _nearest(Fraction(float(g[0])) * _slope_exact(float(a)), 24, -149, 128)
        assert _same(float(v), want), (float(a), float(v), want)
