# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`sqrt`'s and `rsqrt`'s gradients, `g / (2 sqrt(x))` and `-g / (2 x sqrt(x))`.

Each is the float nearest the exact product, taken of the input. Formed from
the rounded output, as `g / (2 y)` and `-y^3 g / 2`, they rounded two and
four times more and were often an ulp out. The references square the slope:
`g^2 / (4 x)` and `g^2 / (4 x^3)` are exact fractions, and a float is the
nearest root of one where the squares of its rounding interval's ends lie
either side of it.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _nearest_root(square: Fraction, dtype: str) -> float:
    """The `dtype` float nearest `sqrt(square)`, for a positive `square`
    whose root lies in the dtype's finite range."""

    t = np.dtype(dtype).type
    big = float(np.finfo(dtype).max)
    # Halfway from the largest float to the next power of two, a tie that
    # goes to the infinity.
    edge = (
        Fraction(big)
        + (Fraction(big) - Fraction(float(np.nextafter(t(big), t(0))))) / 2
    )
    if square >= edge * edge:
        return math.inf
    with localcontext() as context:
        context.prec = 60
        guess = (Decimal(square.numerator) / Decimal(square.denominator)).sqrt()
    c = min(float(t(float(guess))), big)
    while True:
        down = float(np.nextafter(t(c), t(0.0)))
        up = float(np.nextafter(t(c), t(np.inf)))
        if c > 0 and square < ((Fraction(down) + Fraction(c)) / 2) ** 2:
            c = down
        elif c < big and square > ((Fraction(c) + Fraction(up)) / 2) ** 2:
            c = up
        else:
            return c


def _want(x: float, g: float, cube: bool, dtype: str) -> float:
    fx, fg = Fraction(x), Fraction(g)
    square = fg * fg / (4 * fx ** (3 if cube else 1))
    root = _nearest_root(square, dtype)
    negative = (g < 0) != cube
    return -root if negative else root


def _grads(x, g, cube: bool, dtype: str) -> np.ndarray:
    t = mt.Tensor(np.array(x), dtype=dtype, requires_grad=True)
    (t.rsqrt() if cube else t.sqrt()).backward(mt.Tensor(np.array(g), dtype=dtype))
    return t.grad.numpy()


def _inputs(cube: bool, dtype: str, count: int = 400):
    rng = np.random.default_rng(13 + cube + (dtype == "float32"))
    span = 300.0 if dtype == "float64" else 36.0
    power = 1.5 if cube else 0.5
    x = 10.0 ** rng.uniform(-span, span, count)
    # `g` placed so that the slope stays well inside the range.
    target = rng.uniform(-span * 0.9, span * 0.9, count)
    with np.errstate(over="ignore", under="ignore"):
        g = 10.0 ** (target + power * np.log10(x)) * rng.choice([-1.0, 1.0], count)
        x, g = x.astype(dtype), g.astype(dtype)
    keep = (x > 0) & np.isfinite(x) & (g != 0) & np.isfinite(g)
    return [float(v) for v in x[keep]], [float(v) for v in g[keep]]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("cube", [False, True], ids=["sqrt", "rsqrt"])
def test_slopes_are_the_nearest_floats(cube, dtype):
    x, g = _inputs(cube, dtype)
    got = _grads(x, g, cube, dtype)
    for a, w, v in zip(x, g, got):
        want = _want(a, w, cube, dtype)
        assert _same(float(v), want), (a, w, float(v), want)


def test_float64_slopes_below_the_normal_range():
    # Products far below 2^-1022 round to the subnormals' grid.
    x = [1e300, 4.0e300, 9.88131291682493e-324, 1e-300]
    g = [3e-160, -7e-170, 1e-170, 2e-200]
    for cube in [False, True]:
        got = _grads(x, g, cube, "float64")
        for a, w, v in zip(x, g, got):
            want = _want(a, w, cube, "float64")
            assert _same(float(v), want), (cube, a, w, float(v), want)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_slopes_at_the_ends(dtype):
    inf, nan = math.inf, math.nan
    x = [0.0, -0.0, inf, -1.0, nan, 4.0, 4.0, 0.0]
    g = [2.0, 2.0, 2.0, 2.0, 2.0, 0.0, inf, 0.0]
    # `g / (2 sqrt(x))` and `-g (1 / sqrt(x))^3 / 2` from the root's IEEE
    # values: infinite at a zero, signed by it; zero at infinity; NaN below
    # zero, at NaN, and for a zero `g` at a zero `x`.
    sqrt = [inf, -inf, 0.0, nan, nan, 0.0, inf, nan]
    rsqrt = [-inf, inf, -0.0, nan, nan, -0.0, -inf, nan]
    for cube, expected in [(False, sqrt), (True, rsqrt)]:
        got = _grads(x, g, cube, dtype)
        for a, w, v, want in zip(x, g, got, expected):
            assert _same(float(v), want), (cube, dtype, a, w, float(v), want)
