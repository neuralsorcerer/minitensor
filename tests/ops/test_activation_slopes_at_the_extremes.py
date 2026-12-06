# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Activation gradients at the ends of the line, against infinite incoming
gradients, and where the product leaves float64's range.

The conventions hold alike in float64 and float32: an infinite `x` takes the
slope's limit, a zero signed as the slope approaches it, and an infinite `g`
takes the slope's sign -- NaN against a slope of exactly zero, as at an
infinite `x` whose limit is zero. Where `g` times a slope of `e^x` lies far
outside float64's range, the product is its infinity or its zero without the
whole numbers, which took some 10 microseconds an element to say so; between,
it is still the float nearest the exact product.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_INF = math.inf


def _grad(name: str, x: list[float], g: list[float], dtype: str) -> np.ndarray:
    t = mt.Tensor(np.array(x), dtype=dtype, requires_grad=True)
    y = (
        t.gelu(approximate=name[5:] or "none")
        if name.startswith("gelu")
        else getattr(t, name)()
    )
    y.backward(mt.Tensor(np.array(g), dtype=dtype))
    return t.grad.numpy()


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


_ALL = ["silu", "mish", "gelu", "gelu_tanh"]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", _ALL)
def test_slopes_that_tend_to_zero_from_below(name, dtype):
    # Below about -1.28, -1.19 and -0.75 these slopes are negative.
    got = _grad(name, [-_INF, -_INF, -_INF], [1.0, -2.0, 0.0], dtype)
    for v, want in zip(got, [-0.0, 0.0, -0.0]):
        assert _same(float(v), want), (name, dtype, list(got))


_SIGNS = {
    # Gradients against `g = inf` at -400, -30, -15, 400, inf and -inf.
    "tanh": [_INF, _INF, _INF, _INF, math.nan, math.nan],
    "sigmoid": [_INF, _INF, _INF, _INF, math.nan, math.nan],
    "silu": [-_INF, -_INF, -_INF, _INF, _INF, math.nan],
    "mish": [-_INF, -_INF, -_INF, _INF, _INF, math.nan],
    "gelu": [-_INF, -_INF, -_INF, _INF, _INF, math.nan],
    "gelu_tanh": [-_INF, -_INF, -_INF, _INF, _INF, math.nan],
}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", sorted(_SIGNS))
def test_an_infinite_gradient_takes_the_slope_s_sign(name, dtype):
    x = [-400.0, -30.0, -15.0, 400.0, _INF, -_INF]
    got = _grad(name, x, [_INF] * len(x), dtype)
    for a, v, want in zip(x, got, _SIGNS[name]):
        assert _same(float(v), want), (name, dtype, a, float(v), want)
    negated = _grad(name, x, [-_INF] * len(x), dtype)
    for a, v, want in zip(x, negated, _SIGNS[name]):
        assert _same(float(v), -want), (name, dtype, a, float(v), -want)


def test_asinh_slope_at_zero_against_a_zero_gradient():
    # `asinh'(0)` is one, so the product is `g`: `g / |x|` made it `0 / 0`.
    for dtype in ["float64", "float32"]:
        got = _grad("asinh", [0.0, -0.0, 0.0], [0.0, -0.0, -0.0], dtype)
        for v, want in zip(got, [0.0, -0.0, -0.0]):
            assert _same(float(v), want), (dtype, list(got))


def _nearest(value: Fraction) -> float:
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


def _exp(x: float) -> Fraction:
    with localcontext() as context:
        context.prec = 80
        return Fraction(Decimal(x).exp())


def _root_pi() -> Fraction:
    with localcontext() as context:
        context.prec = 80

        # `pi` by Machin's formula.
        def arctan_inverse(n: int) -> Decimal:
            x = Decimal(1) / n
            term, total, k = x, x, 1
            while abs(term) > Decimal(10) ** -85:
                term *= -x * x
                k += 2
                total += term / k
            return total

        pi = 16 * arctan_inverse(5) - 4 * arctan_inverse(239)
        return Fraction(pi.sqrt())


_FAR = [
    # (name, x, g, exact slope times g)
    ("exp", 1e300, 1.0, None),
    ("exp", 1e300, 0.0, None),
    ("exp", -1e300, 2.0, None),
    ("exp", -1e300, -2.0, None),
    ("exp", 1100.0, 2.0**-1000, lambda: Fraction(2) ** -1000 * _exp(1100.0)),
    ("exp", -1100.0, 2.0**1000, lambda: Fraction(2) ** 1000 * _exp(-1100.0)),
    ("sinh", -1e300, 1.0, None),
    ("cosh", -1e300, 1.0, None),
    (
        "cosh",
        1200.0,
        -(2.0**-1000),
        lambda: -Fraction(2) ** -1000 * (_exp(1200.0) - _exp(-1200.0)) / 2,
    ),
    ("sigmoid", -1e300, 1.0, None),
    ("tanh", 1e300, -3.0, None),
    ("silu", -1e300, 1.0, None),
    ("softplus", -1e300, 1.0, None),
    ("softplus", -1100.0, 2.0**1000, lambda: Fraction(2) ** 1000 / (1 + _exp(1100.0))),
    ("erf", 35.0, 1e300, lambda: Fraction(1e300) * 2 * _exp(-1225.0) / _root_pi()),
]

_LIMITS = {
    ("exp", 1e300, 1.0): _INF,
    ("exp", 1e300, 0.0): 0.0,
    ("exp", -1e300, 2.0): 0.0,
    ("exp", -1e300, -2.0): -0.0,
    ("sinh", -1e300, 1.0): _INF,
    ("cosh", -1e300, 1.0): -_INF,
    ("sigmoid", -1e300, 1.0): 0.0,
    ("tanh", 1e300, -3.0): -0.0,
    ("silu", -1e300, 1.0): -0.0,
    ("softplus", -1e300, 1.0): 0.0,
}


@pytest.mark.parametrize("name, x, g, exact", _FAR)
def test_float64_slopes_far_out(name, x, g, exact):
    got = float(_grad(name, [x], [g], "float64")[0])
    want = _nearest(exact()) if exact is not None else _LIMITS[(name, x, g)]
    assert _same(got, want), (name, x, g, got, want)
