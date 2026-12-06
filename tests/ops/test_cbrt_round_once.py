# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float64 `cbrt` and its gradient against exact values.

The float nearest `cbrt(x)` is the one whose neighbouring halfway points have
cubes either side of `|x|`, compared as fractions. The gradient `g / (3
cbrt(x)^2)` is a fraction where the root is a float, and otherwise `g
|x|^(-2/3) / 3` to eighty digits. Each value must be the float nearest the
exact one.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


def _root(x: float) -> float:
    """The float nearest the real cube root of `x`."""

    m = abs(x)
    if m == 0 or not math.isfinite(m):
        return x
    with localcontext() as context:
        context.prec = 60
        y = float((Decimal(m).ln() / 3).exp())
    exact = Fraction(m)
    while True:
        down, up = math.nextafter(y, 0.0), math.nextafter(y, math.inf)
        if exact < ((Fraction(y) + Fraction(down)) / 2) ** 3:
            y = down
        elif exact > ((Fraction(y) + Fraction(up)) / 2) ** 3:
            y = up
        else:
            return math.copysign(y, x)


def _slope(x: float) -> Fraction:
    """`1 / (3 cbrt(x)^2)`: exact at a float root, else to eighty digits."""

    y = Fraction(_root(x))
    if y**3 == Fraction(x):
        return 1 / (3 * y * y)
    with localcontext() as context:
        context.prec = 80
        return Fraction((Decimal(abs(x)).ln() * -2 / 3).exp()) / 3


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


_POINTS = [
    5e-324,
    1e-310,
    1e-300,
    0.001,
    0.1,
    0.125,
    0.5,
    1.0,
    1.0 + 2.0**-52,
    2.0,
    3.0,
    8.0,
    27.0,
    1000.0,
    1e10,
    2.0**901,
    1e300,
    1.7976931348623157e308,
]


def _inputs() -> list[float]:
    rng = random.Random(20261210)
    spread = [math.exp(rng.uniform(-700.0, 700.0)) for _ in range(60)]
    points = _POINTS + spread
    return points + [-x for x in points]


def test_float64_values_are_the_nearest_floats():
    xs = _inputs()
    got = mt.Tensor(np.array(xs), dtype="float64").cbrt().numpy()
    for x, g in zip(xs, got):
        assert _same(float(g), _root(x)), (x, float(g), _root(x))


def test_float64_specials():
    t = mt.Tensor(np.array([0.0, -0.0, np.inf, -np.inf, np.nan]), dtype="float64")
    got = t.cbrt().numpy()
    assert _same(got[0], 0.0) and _same(got[1], -0.0)
    assert got[2] == np.inf and got[3] == -np.inf and np.isnan(got[4])


@pytest.mark.parametrize(
    "scale", [1.0, -3.0, 1e300, 1e-300, 1.7976931348623157e308, -5e-324]
)
def test_float64_slopes_are_the_nearest_floats(scale):
    xs = _inputs()
    t = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
    t.cbrt().backward(mt.Tensor(np.full(len(xs), scale), dtype="float64"))
    got = t.grad.numpy()
    for x, g in zip(xs, got):
        want = _nearest(Fraction(scale) * _slope(x))
        assert _same(float(g), want), (x, scale, float(g), want)


def test_float64_slopes_at_the_ends():
    # Vertical at zero: an infinity of the incoming gradient's sign. Flat at
    # the infinities: a zero of it. At 8, `3 * 2**-1073 / 12` is exactly half
    # the least subnormal, and rounds to the even zero.
    xs = [0.0, -0.0, np.inf, -np.inf, 8.0, -8.0]
    gs = [2.0, -2.0, 2.0, -2.0, 3 * 2.0**-1073, 3 * 2.0**-1073]
    t = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
    t.cbrt().backward(mt.Tensor(np.array(gs), dtype="float64"))
    got = t.grad.numpy().tolist()
    assert got[:2] == [math.inf, -math.inf]
    assert _same(got[2], 0.0) and _same(got[3], -0.0)
    assert _same(got[4], 0.0) and _same(got[5], 0.0)
