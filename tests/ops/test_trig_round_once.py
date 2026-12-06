# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float64 `sin`, `cos` and `tan`, and their gradients, against exact values.

`x` is reduced by `pi / 2` taken to as many digits as `x` has before its
point and sixty more, the quarter turns counted, and the rest put through
the series for `sin` and `cos`. Each value must be the float nearest the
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


def _series(r: Decimal, first: Decimal, step: int) -> Decimal:
    """`sin(r)` from `first = r, step = 1`, `cos(r)` from `1, 0`."""

    term = total = first
    square = r * r
    n = 0
    limit = Decimal(10) ** -(getcontext().prec + 2)
    while True:
        n += 1
        term = -term * square / ((2 * n + step - 1) * (2 * n + step))
        total += term
        if abs(term) <= limit:
            return total


def _sine_cosine(x: float) -> tuple[Fraction, Fraction]:
    with localcontext() as context:
        context.prec = 80 + max(0, math.frexp(x)[1]) * 31 // 100
        half = _pi() / 2
        d = Decimal(x)
        k = (d / half).to_integral_value()
        r = d - k * half
        s, c = _series(r, r, 1), _series(r, Decimal(1), 0)
        quarter = int(k % 4)
        sine, cosine = [(s, c), (c, -s), (-s, -c), (-c, s)][quarter]
        return Fraction(sine), Fraction(cosine)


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
    1e-300,
    2.0**-28,
    2.0**-27,
    1e-5,
    0.5,
    0.7853981633974483,
    1.0,
    1.5707963267948966,
    3.141592653589793,
    4.71238898038469,
    6.283185307179586,
    355.0,
    103993.0,
    2.0**30 - 1,
    2.0**30,
    1e22,
    # The float nearest a multiple of pi / 2 that any float is.
    6381956970095103 * 2.0**797,
    1e300,
    1.7976931348623157e308,
]


def _inputs() -> list[float]:
    rng = random.Random(20261208)
    spread = [rng.uniform(0.0, 10.0) for _ in range(40)]
    spread += [rng.uniform(10.0, 1e6) for _ in range(10)]
    spread += [math.exp(rng.uniform(14.0, 690.0)) for _ in range(10)]
    spread += [k * math.pi / 2 for k in range(1, 9)]
    points = _POINTS + spread
    return points + [-x for x in points]


_EXACT = {
    "sin": lambda s, c: s,
    "cos": lambda s, c: c,
    "tan": lambda s, c: s / c,
}


@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
def test_float64_values_are_the_nearest_floats(name):
    xs = _inputs()
    got = getattr(mt.Tensor(np.array(xs), dtype="float64"), name)().numpy()
    for x, g in zip(xs, got):
        want = _nearest(_EXACT[name](*_sine_cosine(x)))
        assert _same(float(g), want), (name, x, float(g), want)


def test_float64_specials():
    t = mt.Tensor(np.array([0.0, -0.0, np.inf, -np.inf, np.nan]), dtype="float64")
    sin, cos, tan = t.sin().numpy(), t.cos().numpy(), t.tan().numpy()
    assert _same(sin[0], 0.0) and _same(sin[1], -0.0)
    assert _same(tan[0], 0.0) and _same(tan[1], -0.0)
    assert cos[0] == 1.0 and cos[1] == 1.0
    assert all(np.isnan(v) for v in (*sin[2:], *cos[2:], *tan[2:]))


_SLOPES = {
    "sin": lambda s, c: c,
    "cos": lambda s, c: -s,
    "tan": lambda s, c: 1 / (c * c),
}


@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
@pytest.mark.parametrize("scale", [1.0, -3.0, 1e300, 1e-300, 1.7976931348623157e308])
def test_float64_slopes_are_the_nearest_floats(name, scale):
    xs = _inputs() + [0.0, -0.0]
    t = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
    getattr(t, name)().backward(mt.Tensor(np.full(len(xs), scale), dtype="float64"))
    got = t.grad.numpy()
    for x, g in zip(xs, got):
        want = _nearest(Fraction(scale) * _SLOPES[name](*_sine_cosine(x)))
        if name == "cos" and x == 0:
            # `-sin` is odd: at a zero, a zero of the other sign, times `g`.
            want = -x * scale
        assert _same(float(g), want), (name, x, scale, float(g), want)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
def test_slopes_at_infinities_are_nan(name, dtype):
    # As the values are: the whole numbers, handed an infinity, had no
    # answer and raised.
    t = mt.Tensor(np.array([np.inf, -np.inf, np.nan]), dtype=dtype, requires_grad=True)
    getattr(t, name)().backward(mt.Tensor(np.array([1.0, -2.0, 1.0]), dtype=dtype))
    assert np.isnan(t.grad.numpy()).all()
