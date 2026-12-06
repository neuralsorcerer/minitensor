# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float64 `atan2` and its gradients against exact values.

The angle of `(x, y)` is `atan(t)` for `t = |y| / |x|`, or `pi / 2` less
`atan(1 / t)`, then `pi` less that behind the y-axis, with the sign of `y`;
`atan` is Euler's series, every term positive, and for a tiny `t` its own
series `t - t^3 / 3 + t^5 / 5` in fractions, which keeps the side of a
halfway point the quotient may lie on. The gradients `g x / (x^2 + y^2)` and
`-g y / (x^2 + y^2)` are fractions. Each value must be the float nearest the
exact one.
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


def _angle(y: float, x: float) -> Fraction:
    """The exact `atan2(y, x)` for finite, nonzero operands, as a fraction
    near enough to decide its rounding."""

    t = Fraction(abs(y)) / Fraction(abs(x))
    if t < Fraction(1, 10**20):
        near = t - t**3 / 3 + t**5 / 5
        with localcontext() as context:
            context.prec = 80
            half = Fraction(_pi()) / 2
        value = near if x > 0 else 2 * half - near
        return value if y > 0 else -value
    with localcontext() as context:
        context.prec = 80
        half = _pi() / 2
        d = Decimal(t.numerator) / Decimal(t.denominator)
        value = _atan(d) if d <= 1 else half - _atan(1 / d)
        if x < 0:
            value = 2 * half - value
        return Fraction(value) if y > 0 else -Fraction(value)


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


def _pairs() -> list[tuple[float, float]]:
    rng = random.Random(20261211)
    pairs = [
        (1.0, 1.0),
        (1.0, -1.0),
        (3.0, 4.0),
        (1e-300, 1e300),
        (1e300, 1e-300),
        (5e-324, 1.0),
        # Quotients exactly halfway between two subnormals: the angle lies
        # just below, towards zero, whatever the even neighbour.
        (3 * 5e-324, 2.0),
        (5 * 5e-324, 2.0),
        (1.7976931348623157e308, 1.7976931348623157e308),
        (2.2250738585072014e-308, 1.0),
        (1.0, 2.0**-30),
        (0.5, 0.5000000000000001),
    ]
    for _ in range(60):
        pairs.append(
            (
                math.ldexp(rng.random(), rng.randint(-1000, 1000)),
                math.ldexp(rng.random(), rng.randint(-1000, 1000)),
            )
        )
    for _ in range(40):
        pairs.append((rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0)))
    signed = []
    for y, x in pairs:
        signed += [(y, x), (-y, x), (y, -x), (-y, -x)]
    return signed


def test_float64_values_are_the_nearest_floats():
    pairs = _pairs()
    ys = mt.Tensor(np.array([p[0] for p in pairs]), dtype="float64")
    xs = mt.Tensor(np.array([p[1] for p in pairs]), dtype="float64")
    got = mt.atan2(ys, xs).numpy()
    for (y, x), g in zip(pairs, got):
        want = _nearest(_angle(y, x))
        assert _same(float(g), want), (y, x, float(g), want)


def test_float64_axes_and_infinities():
    inf, pi = math.inf, math.pi
    cases = [
        (0.0, 1.0, 0.0),
        (-0.0, 1.0, -0.0),
        (0.0, 0.0, 0.0),
        (-0.0, 0.0, -0.0),
        (0.0, -0.0, pi),
        (-0.0, -0.0, -pi),
        (0.0, -1.0, pi),
        (-0.0, -1.0, -pi),
        (1.0, 0.0, pi / 2),
        (-1.0, -0.0, -pi / 2),
        (inf, inf, pi / 4),
        (-inf, inf, -pi / 4),
        (inf, -inf, 3 * pi / 4),
        (-inf, -inf, -3 * pi / 4),
        (inf, 1.0, pi / 2),
        (-inf, -1.0, -pi / 2),
        (1.0, inf, 0.0),
        (-1.0, inf, -0.0),
        (1.0, -inf, pi),
        (-1.0, -inf, -pi),
    ]
    ys = mt.Tensor(np.array([c[0] for c in cases]), dtype="float64")
    xs = mt.Tensor(np.array([c[1] for c in cases]), dtype="float64")
    got = mt.atan2(ys, xs).numpy()
    for (y, x, want), g in zip(cases, got):
        assert _same(float(g), want), (y, x, float(g), want)
    nan = mt.atan2(
        mt.Tensor(np.array([np.nan, 1.0]), dtype="float64"),
        mt.Tensor(np.array([1.0, np.nan]), dtype="float64"),
    ).numpy()
    assert np.isnan(nan).all()


@pytest.mark.parametrize("scale", [1.0, -3.0, 1e300, 5e-324, 1.7976931348623157e308])
def test_float64_gradients_are_the_nearest_floats(scale):
    pairs = _pairs()
    y = mt.Tensor(np.array([p[0] for p in pairs]), dtype="float64", requires_grad=True)
    x = mt.Tensor(np.array([p[1] for p in pairs]), dtype="float64", requires_grad=True)
    mt.atan2(y, x).backward(mt.Tensor(np.full(len(pairs), scale), dtype="float64"))
    gy, gx = y.grad.numpy(), x.grad.numpy()
    for (a, b), got_y, got_x in zip(pairs, gy, gx):
        square = Fraction(a) ** 2 + Fraction(b) ** 2
        want_y = _nearest(Fraction(scale) * Fraction(b) / square)
        want_x = _nearest(-Fraction(scale) * Fraction(a) / square)
        assert _same(float(got_y), want_y), (a, b, scale, float(got_y), want_y)
        assert _same(float(got_x), want_x), (a, b, scale, float(got_x), want_x)
