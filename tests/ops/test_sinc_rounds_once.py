# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`sinc` and its gradient, each the float nearest its exact value.

`sinc(x) = sin(pi x) / (pi x)`, one at zero, and its gradient
`g (cos(pi x) - sinc(x)) / x`. The sine and the quotient each rounded, and a
third of the float64 values were an ulp out; the gradient lost digits where
its two terms cancel.
"""

from __future__ import annotations

import functools
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_PRECISION = 90
_TINY = Decimal(10) ** -(_PRECISION + 5)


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
def _pi() -> Decimal:
    """Machin's formula, `16 atan(1/5) - 4 atan(1/239)`, to more digits than
    the references keep."""

    with localcontext() as context:
        context.prec = _PRECISION + 10
        tiny = Decimal(10) ** -(_PRECISION + 10)

        def atan_inverse(n: int) -> Decimal:
            total, power, k = Decimal(0), Decimal(1) / n, 0
            while power > tiny:
                term = power / (2 * k + 1)
                total += -term if k % 2 else term
                power /= n * n
                k += 1
            return total

        return 16 * atan_inverse(5) - 4 * atan_inverse(239)


def _sine_cosine(x: float) -> tuple[Decimal, Decimal]:
    """`sin(pi x)` and `cos(pi x)`, from `x` reduced mod 2 exactly."""

    r = Fraction(x) % 2
    t = Decimal(r.numerator) / Decimal(r.denominator) * _pi()
    sine, cosine, term, n = Decimal(0), Decimal(0), Decimal(1), 0
    while True:
        # `term` is `t^n / n!`.
        if n % 2 == 0:
            cosine += -term if n % 4 == 2 else term
        else:
            sine += -term if n % 4 == 3 else term
        n += 1
        term = term * t / n
        if abs(term) < _TINY:
            return sine, cosine


def _sinc(x: float, dtype: str) -> float:
    if math.isnan(x):
        return math.nan
    if math.isinf(x):
        return 0.0
    if x == 0:
        return 1.0
    if x == int(x):
        return 0.0
    with localcontext() as context:
        context.prec = _PRECISION
        sine, _ = _sine_cosine(x)
        value = sine / (_pi() * Decimal(x))
    return _nearest(Fraction(value), dtype)


def _slope(x: float, g: float, dtype: str) -> float:
    """The float nearest `g (cos(pi x) - sinc(x)) / x`, for a finite `x`
    that is not zero and a finite `g` that is not zero."""

    with localcontext() as context:
        context.prec = _PRECISION
        sine, cosine = _sine_cosine(x)
        exact = Decimal(x)
        value = Decimal(g) * (cosine - sine / (_pi() * exact)) / exact
    return _nearest(Fraction(value), dtype)


def _draw(rng, dtype: str) -> np.ndarray:
    parts = [
        rng.uniform(-20, 20, 150),
        rng.uniform(-0.05, 0.05, 30),
        10.0 ** rng.uniform(-9, 12, 30) * rng.choice([-1, 1], 30),
        np.round(rng.uniform(-40, 40, 30)) + rng.uniform(-1e-6, 1e-6, 30),
        np.round(rng.uniform(-40, 40, 20)) + 0.5 + rng.uniform(-1e-6, 1e-6, 20),
    ]
    return np.concatenate(parts).astype(dtype)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_values_are_the_nearest_floats(dtype):
    x = _draw(np.random.default_rng(5 + (dtype == "float32")), dtype)
    got = mt.sinc(mt.Tensor(x, dtype=dtype)).numpy().tolist()
    want = [_sinc(v, dtype) for v in x.tolist()]
    bad = [(v, a, b) for v, a, b in zip(x.tolist(), got, want) if not _same(a, b)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_special_inputs(dtype):
    xs = [0.0, -0.0, 1.0, -3.0, 50.0, 1e30, math.inf, -math.inf, math.nan, 1e-12]
    got = mt.sinc(mt.Tensor(np.array(xs, dtype=dtype), dtype=dtype)).numpy().tolist()
    want = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.nan, 1.0]
    assert all(map(_same, got, want)), got


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(13 + (dtype == "float32"))
    x = _draw(rng, dtype)
    # Next to the slope's first zeros, where its two terms cancel, and to
    # where its series near the origin meets the quotient.
    t = np.dtype(dtype).type
    near = [1.4302966531242027, 2.4590240237151744, -3.4708906, 0.1 / math.pi]
    x = np.concatenate([x, np.array(near, dtype=dtype)])
    x = np.concatenate([x, np.nextafter(x[-4:], t(10)), np.nextafter(x[-4:], t(-10))])
    x = x[(x != 0) & (x != np.round(x))]
    g = (rng.standard_normal(x.size) * 10.0 ** rng.uniform(-3, 3, x.size)).astype(dtype)
    tensor = mt.Tensor(x, dtype=dtype, requires_grad=True)
    mt.sinc(tensor).backward(mt.Tensor(g, dtype=dtype))
    got = tensor.grad.numpy().tolist()
    want = [_slope(v, w, dtype) for v, w in zip(x.tolist(), g.tolist())]
    bad = [
        (v, w, a, b)
        for v, w, a, b in zip(x.tolist(), g.tolist(), got, want)
        if not _same(a, b)
    ]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_at_the_origin_and_the_whole_numbers(dtype):
    xs = np.array([0.0, -0.0, 1.0, -2.0, 3.0], dtype=dtype)
    tensor = mt.Tensor(xs, dtype=dtype, requires_grad=True)
    mt.sinc(tensor).backward(mt.Tensor(np.ones(5, dtype=dtype), dtype=dtype))
    got = tensor.grad.numpy().tolist()
    # Zero at the origin, signed as the slope beside it; `cos(pi x) / x` at a
    # whole number, where the sine is zero.
    third = -1.0 / 3.0 if dtype == "float64" else float(np.float32(-1.0 / 3.0))
    want = [-0.0, 0.0, -1.0, -0.5, third]
    assert all(map(_same, got, want)), got
