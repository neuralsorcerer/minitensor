# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`erfcx` and its gradient, each the float nearest its exact value.

`erfcx(x) = exp(x**2) erfc(x)` was the product of a float exponential and a
float `erfc` below eight and a fixed twenty terms of the asymptotic series
past it: a sixth of the float64 values were an ulp out, and the gradient,
`2 x erfcx(x) - 2/sqrt(pi)`, nearly half.
"""

from __future__ import annotations

import functools
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_PRECISION = 60


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _nearest(value: Fraction, dtype: str) -> float:
    bits, least, top = (52, -1074, 1024) if dtype == "float64" else (23, -149, 128)
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - bits, least)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** top else float(rounded))


@functools.lru_cache(maxsize=None)
def _root_pi(digits: int) -> Decimal:
    """`sqrt(pi)`, pi by Machin's formula, to more digits than kept."""

    with localcontext() as context:
        context.prec = digits + 10
        tiny = Decimal(10) ** -(digits + 10)

        def atan_inverse(n: int) -> Decimal:
            total, power, k = Decimal(0), Decimal(1) / n, 0
            while power > tiny:
                term = power / (2 * k + 1)
                total += -term if k % 2 else term
                power /= n * n
                k += 1
            return total

        return (16 * atan_inverse(5) - 4 * atan_inverse(239)).sqrt()


def _exact(x: float) -> tuple[Fraction, Fraction]:
    """`(erfcx(x), erfcx'(x))` for a finite `x`.

    From 16 on the asymptotic series, alternating, to where its terms fall
    under the digits kept, which they reach before they turn near `k = x²`
    -- what it leaves out is under the first term it leaves out -- and its
    slope the series without its first term. Below it
    `e^x² ∓ 2/√π |x| Σ (2x²)^n / (2n + 1)!!`, every term positive, with as many
    more digits as the difference cancels: `x²` of them and a few.
    """

    if x >= 16:
        with localcontext() as context:
            context.prec = _PRECISION
            y = Decimal(x)
            inverse = 1 / (2 * y * y)
            term, tail, k = Decimal(1), Decimal(0), 1
            while True:
                term = term * (2 * k - 1) * inverse
                if term < inverse * Decimal(10) ** -(_PRECISION + 5):
                    break
                tail += -term if k % 2 else term
                k += 1
            root = _root_pi(_PRECISION)
            return Fraction((1 + tail) / (y * root)), Fraction(2 * tail / root)
    m = abs(x)
    digits = _PRECISION + int(m * m / 2.3) + 10
    with localcontext() as context:
        context.prec = digits
        y = Decimal(m)
        twice = 2 * y * y
        term, total, k = Decimal(1), Decimal(1), 1
        while True:
            term = term * twice / (2 * k + 1)
            total += term
            k += 1
            if k > twice and term < total * Decimal(10) ** -(digits + 5):
                break
        root = _root_pi(digits)
        rise = (y * y).exp()
        part = 2 * y * total / root
        value = rise - part if x >= 0 else rise + part
        slope = 2 * Decimal(x) * value - 2 / root
    return Fraction(value), Fraction(slope)


def _draw(dtype: str, rng) -> np.ndarray:
    sign = lambda n: rng.choice([-1.0, 1.0], n)  # noqa: E731
    reach = 26.0 if dtype == "float64" else 9.0
    parts = [
        rng.uniform(-reach, reach, 150),
        rng.uniform(-3, 3, 60),
        sign(20) * 10.0 ** rng.uniform(-300, -4, 20),
        # Either side of 3, where the series gives way to the fraction, and of
        # 27.5, where the fraction gives way to the asymptotic series.
        3.0 + rng.uniform(-1e-6, 1e-6, 6),
        10.0 ** rng.uniform(1.2, 300 if dtype == "float64" else 38, 40),
    ]
    if dtype == "float64":
        parts.append(27.5 + rng.uniform(-1e-6, 1e-6, 6))
    x = np.concatenate(parts).astype(dtype)
    return x[np.isfinite(x)]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_values_are_the_nearest_floats(dtype):
    x = _draw(dtype, np.random.default_rng(23 + (dtype == "float32")))
    got = mt.erfcx(mt.Tensor(x, dtype=dtype)).numpy().tolist()
    want = [_nearest(_exact(v)[0], dtype) for v in x.tolist()]
    bad = [(v, a, b) for v, a, b in zip(x.tolist(), got, want) if not _same(a, b)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(29 + (dtype == "float32"))
    x = _draw(dtype, rng)
    g = (rng.standard_normal(x.size) * 10.0 ** rng.uniform(-3, 3, x.size)).astype(dtype)
    tensor = mt.Tensor(x, dtype=dtype, requires_grad=True)
    mt.erfcx(tensor).backward(mt.Tensor(g, dtype=dtype))
    got = tensor.grad.numpy().tolist()
    want = [
        _nearest(Fraction(w) * _exact(v)[1], dtype)
        for v, w in zip(x.tolist(), g.tolist())
    ]
    bad = [
        (v, w, a, b)
        for v, w, a, b in zip(x.tolist(), g.tolist(), got, want)
        if not _same(a, b)
    ]
    assert not bad, bad[:5]


def test_past_where_the_value_overflows():
    # `erfcx(-26.7)` is past the largest float, but its slope times a small
    # enough gradient is a float again, out to about -38; and times zero, zero.
    xs = [-26.6, -26.7, -30.0, -38.0, -27.0, -38.6]
    g = [1.0, 1e-300, 2.0**-1074, 2.0**-1074, 0.0, 2.0**-1074]
    tensor = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
    values = mt.erfcx(tensor)
    values.backward(mt.Tensor(np.array(g), dtype="float64"))
    for v, w, a, b in zip(xs, g, values.numpy().tolist(), tensor.grad.numpy().tolist()):
        value, slope = _exact(v)
        assert _same(a, _nearest(value, "float64")), (v, a)
        want = _nearest(Fraction(w) * slope, "float64")
        if w == 0:
            want = -0.0
        assert _same(b, want), (v, w, b, want)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_special_inputs(dtype):
    xs = np.array([0.0, -0.0, math.inf, -math.inf, math.nan], dtype=dtype)
    got = mt.erfcx(mt.Tensor(xs, dtype=dtype)).numpy().tolist()
    assert all(map(_same, got, [1.0, 1.0, 0.0, math.inf, math.nan]))
