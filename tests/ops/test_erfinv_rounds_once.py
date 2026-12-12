# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`erfinv` and its gradient, each the float nearest its exact value.

The inverse was AS241's estimate and one Newton step in float64, about an
ulp: a sixth of the float64 values were an ulp out, and half the gradients,
`g sqrt(pi)/2 exp(y^2)`, which multiplied the inverse's error by `2 y^2`.
"""

from __future__ import annotations

import functools
import math
import statistics
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_PRECISION = 90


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
def _root_pi() -> Decimal:
    """`sqrt(pi)`, pi by Machin's formula, to more digits than kept."""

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

        return (16 * atan_inverse(5) - 4 * atan_inverse(239)).sqrt()


def _erf(y: Decimal) -> Decimal:
    """`erf(y)` for `y >= 0`: `2/sqrt(pi) y e^-y^2 sum (2y^2)^n / (2n+1)!!`,
    every term positive."""

    twice = 2 * y * y
    term, total, k = Decimal(1), Decimal(1), 1
    while True:
        term = term * twice / (2 * k + 1)
        total += term
        k += 1
        if k > twice and term < total * Decimal(10) ** -(_PRECISION + 5):
            return 2 * y * (-y * y).exp() * total / _root_pi()


def _inverse(x: float) -> Decimal:
    """`erfinv(|x|)` for `0 < |x| < 1`, by Newton's iteration on `erf`."""

    m = abs(x)
    with localcontext() as context:
        context.prec = _PRECISION
        target = Decimal(m)
        if m < 0.5:
            start = statistics.NormalDist().inv_cdf(0.5 + m / 2) / math.sqrt(2)
        else:
            start = -statistics.NormalDist().inv_cdf((1 - m) / 2) / math.sqrt(2)
        y = Decimal(start) if start > 0 else target * _root_pi() / 2
        for _ in range(60):
            step = (_erf(y) - target) * _root_pi() / 2 * (y * y).exp()
            y -= step
            if abs(step) <= y * Decimal(10) ** -(_PRECISION - 5):
                break
        return y


def _value(x: float, dtype: str) -> float:
    if math.isnan(x) or abs(x) > 1:
        return math.nan
    if abs(x) == 1:
        return math.copysign(math.inf, x)
    if x == 0:
        return x
    y = Fraction(_inverse(x))
    return _nearest(y if x > 0 else -y, dtype)


def _slope(x: float, g: float, dtype: str) -> float:
    """The float nearest `g sqrt(pi)/2 exp(erfinv(x)^2)`, for `|x| < 1`."""

    with localcontext() as context:
        context.prec = _PRECISION
        y = _inverse(x) if x != 0 else Decimal(0)
        value = Decimal(g) * _root_pi() / 2 * (y * y).exp()
    return _nearest(Fraction(value), dtype)


def _draw(rng, dtype: str) -> np.ndarray:
    sign = lambda n: rng.choice([-1.0, 1.0], n)  # noqa: E731
    parts = [
        rng.uniform(-1, 1, 120),
        sign(40) * (1 - 10.0 ** rng.uniform(-16, -1, 40)),
        sign(20) * 10.0 ** rng.uniform(-300, -4, 20),
        # Either side of erf(3), where the residual turns to erfc's.
        0.9999779095030014 + rng.uniform(-1e-9, 1e-9, 10),
    ]
    x = np.concatenate(parts).astype(dtype)
    return x[(np.abs(x) < 1) & (x != 0)]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_values_are_the_nearest_floats(dtype):
    x = _draw(np.random.default_rng(3 + (dtype == "float32")), dtype)
    got = mt.erfinv(mt.Tensor(x, dtype=dtype)).numpy().tolist()
    want = [_value(v, dtype) for v in x.tolist()]
    bad = [(v, a, b) for v, a, b in zip(x.tolist(), got, want) if not _same(a, b)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_special_inputs(dtype):
    xs = [0.0, -0.0, 1.0, -1.0, 1.5, -2.0, math.nan]
    got = mt.erfinv(mt.Tensor(np.array(xs, dtype=dtype), dtype=dtype))
    want = [0.0, -0.0, math.inf, -math.inf, math.nan, math.nan, math.nan]
    assert all(map(_same, got.numpy().tolist(), want))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(11 + (dtype == "float32"))
    x = _draw(rng, dtype)
    x = np.concatenate([x, np.zeros(1, dtype=dtype)])
    g = (rng.standard_normal(x.size) * 10.0 ** rng.uniform(-3, 3, x.size)).astype(dtype)
    tensor = mt.Tensor(x, dtype=dtype, requires_grad=True)
    mt.erfinv(tensor).backward(mt.Tensor(g, dtype=dtype))
    got = tensor.grad.numpy().tolist()
    want = [_slope(v, w, dtype) for v, w in zip(x.tolist(), g.tolist())]
    bad = [
        (v, w, a, b)
        for v, w, a, b in zip(x.tolist(), g.tolist(), got, want)
        if not _same(a, b)
    ]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_at_the_ends_are_infinite(dtype):
    xs = np.array([1.0, -1.0], dtype=dtype)
    tensor = mt.Tensor(xs, dtype=dtype, requires_grad=True)
    mt.erfinv(tensor).backward(
        mt.Tensor(np.array([2.0, -3.0], dtype=dtype), dtype=dtype)
    )
    assert tensor.grad.numpy().tolist() == [math.inf, -math.inf]
