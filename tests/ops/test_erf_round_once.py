# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`erf` and `erfc`, and their gradients, against exact values.

Each value is the float nearest the exact one: `erf(x) = 2/sqrt(pi) x e^-x^2
sum (2x^2)^n / (2n + 1)!!`, whose terms are all positive, and `erfc` is one
less it, carried to enough digits that the subtraction keeps the tail's.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

# `erfc(27.4)` is near 1e-328: the subtraction from one keeps its digits only
# with these many more.
_DIGITS = 420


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


def _root_pi() -> Decimal:
    with localcontext() as context:
        context.prec = _DIGITS + 10
        return _pi().sqrt()


_ROOT_PI = _root_pi()


def _erf(x: Decimal) -> Decimal:
    """`erf(x)` for `x` at or above zero."""

    with localcontext() as context:
        context.prec = _DIGITS
        q = 2 * x * x
        term = total = Decimal(1)
        k = 1
        while True:
            k += 2
            term = term * q / k
            total += term
            if k > 2 * q and term < total * Decimal(10) ** (-_DIGITS):
                break
        return 2 * x * (-x * x).exp() / _ROOT_PI * total


def _nearest(value: Decimal) -> float:
    """The float64 nearest `value`, ties to even, subnormals included."""

    value = Fraction(value)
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


def _erf_exact(x: float) -> Decimal:
    d = Decimal(x)
    return _erf(d) if x >= 0 else -_erf(-d)


def _erfc_exact(x: float) -> Decimal:
    with localcontext() as context:
        context.prec = _DIGITS
        return 1 - _erf_exact(x)


def _same(got: float, want: float) -> bool:
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


_POINTS = [
    5e-324,
    2.2250738585072014e-308,
    1e-300,
    1e-150,
    1e-20,
    1e-8,
    0.001,
    0.1,
    0.5,
    0.8862269254527579,
    1.0,
    1.5,
    2.0,
    2.5,
    2.9999999999999996,
    3.0,
    3.0000000000000004,
    3.5,
    4.0,
    5.0,
    5.86,
    5.92,
    6.0,
    10.0,
    26.0,
    27.0,
    27.2,
    27.3,
    27.38,
    27.4,
    30.0,
]


def _inputs() -> list[float]:
    rng = random.Random(20261205)
    spread = [rng.uniform(0.0, 6.5) for _ in range(40)]
    spread += [rng.uniform(6.5, 28.0) for _ in range(20)]
    points = _POINTS + spread
    return points + [-x for x in points]


@pytest.mark.parametrize("name", ["erf", "erfc"])
def test_float64_values_are_the_nearest_floats(name):
    xs = _inputs()
    t = mt.Tensor(np.array(xs, dtype=np.float64), dtype="float64")
    got = (t.erf() if name == "erf" else t.erfc()).numpy()
    exact = _erf_exact if name == "erf" else _erfc_exact
    for x, g in zip(xs, got):
        want = _nearest(exact(x))
        assert _same(float(g), want), (name, x, float(g), want)


def test_float64_specials():
    t = mt.Tensor(np.array([0.0, -0.0, np.inf, -np.inf, np.nan]), dtype="float64")
    erf = t.erf().numpy()
    erfc = t.erfc().numpy()
    assert _same(erf[0], 0.0) and _same(erf[1], -0.0)
    assert erf[2] == 1.0 and erf[3] == -1.0 and np.isnan(erf[4])
    assert erfc[0] == 1.0 and erfc[1] == 1.0
    assert _same(erfc[2], 0.0) and erfc[3] == 2.0 and np.isnan(erfc[4])


@pytest.mark.parametrize("name", ["erf", "erfc"])
@pytest.mark.parametrize(
    "scale", [1.0, -3.0, 1e300, 1e-300, 1.7976931348623157e308, -5e-324]
)
def test_float64_slopes_are_the_nearest_floats(name, scale):
    xs = [x for x in _inputs() if abs(x) < 39]
    t = mt.Tensor(np.array(xs, dtype=np.float64), dtype="float64", requires_grad=True)
    y = t.erf() if name == "erf" else t.erfc()
    y.backward(mt.Tensor(np.full(len(xs), scale), dtype="float64"))
    got = t.grad.numpy()
    sign = 1 if name == "erf" else -1
    with localcontext() as context:
        context.prec = 60
        for x, g in zip(xs, got):
            d = Decimal(x)
            want = _nearest(sign * Decimal(scale) * 2 * (-d * d).exp() / _ROOT_PI)
            assert _same(float(g), want), (name, x, scale, float(g), want)


def _nearest32(value: Decimal) -> float:
    """The float32 nearest `value`, ties to even, subnormals included."""

    value = Fraction(value)
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude == 0:
        return sign * 0.0
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 23, -149)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 128 else float(rounded))


# float32 inputs whose `erfc` the float32 kernel, narrowing its float64 as it
# came, rounded the other way from the exact value: the exact value lies
# within the float64's error of a float32 halfway point -- up to some 8000
# ulps below 2, where the kernel forms `1 - erf`, and fewer past it, where it
# reads a fitted `erfc` directly.
_ERFC_HARD = [
    0x3FAC815A,
    0x3FDFCE8E,
    0x3FE7573F,
    0x3FFAB509,
    0x3FFC1C2D,
    0x40004328,
    0x4020E558,
    0x4038C50B,
    0x403E3FD2,
    0x40522E59,
    0x4078C9A0,
    0x40AD03F6,
]


@pytest.mark.parametrize("name", ["erf", "erfc"])
def test_float32_values_are_the_nearest_floats(name):
    bits = np.array(_ERFC_HARD, dtype=np.uint32)
    x = np.concatenate([bits.view(np.float32), -bits.view(np.float32)])
    rng = np.random.default_rng(5)
    x = np.concatenate([x, rng.uniform(-10.5, 10.5, 200).astype(np.float32)])
    t = mt.Tensor(x, dtype="float32")
    got = (t.erf() if name == "erf" else t.erfc()).numpy()
    exact = _erf_exact if name == "erf" else _erfc_exact
    for a, g in zip(x, got):
        want = _nearest32(exact(float(a)))
        assert _same(float(g), want), (name, float(a), float(g), want)
