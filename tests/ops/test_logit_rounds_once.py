# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`logit` and its gradient, each the float nearest its exact value.

`logit(x) = log(x / (1 - x))` of the input clamped into `[eps, 1 - eps]`
when `eps` is given, and its gradient `g / (x (1 - x))`, zero where the
clamp took over. Taken as `log(x / (1 - x))`, or through `log1p` near a
half, the quotient and the logarithm each rounded, and a quarter of the
float64 values were an ulp out; the float64 gradient's three roundings put
a third of its values out too.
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


def _logit(x: float, dtype: str) -> float:
    """The float nearest `log(x / (1 - x))`, from 90 digits: far past any
    value's distance from a halfway point."""

    if math.isnan(x) or not 0.0 <= x <= 1.0:
        return math.nan
    if x in (0.0, 1.0):
        return -math.inf if x == 0.0 else math.inf
    if x == 0.5:
        return 0.0
    with localcontext() as context:
        context.prec = 90
        exact = Decimal(x)
        value = (exact / (1 - exact)).ln()
    return _nearest(Fraction(value), dtype)


def _logit_of(p: Fraction, dtype: str) -> float:
    """The float nearest `log(p / (1 - p))` for a fraction `p` inside `(0, 1)`."""

    with localcontext() as context:
        context.prec = 90
        value = (Decimal(p.numerator) / Decimal(p.denominator - p.numerator)).ln()
    return _nearest(Fraction(value), dtype)


def _slope(x: float, g: float, dtype: str) -> float:
    """The float nearest `g / (x (1 - x))`, for `x` inside `(0, 1)` and a
    finite `g` that is not zero."""

    return _nearest(Fraction(g) / (Fraction(x) * (1 - Fraction(x))), dtype)


def _draw(rng, dtype: str) -> np.ndarray:
    parts = [
        rng.uniform(0.0, 1.0, 120),
        10.0 ** -rng.uniform(1, 30, 40),
        1.0 - 10.0 ** -rng.uniform(1, 7, 40),
        0.5 + rng.uniform(-1e-6, 1e-6, 30),
        0.25 + rng.uniform(-1e-9, 1e-9, 15),
        0.75 + rng.uniform(-1e-9, 1e-9, 15),
    ]
    values = np.concatenate(parts).astype(dtype)
    return values[(values > 0) & (values < 1)]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_values_are_the_nearest_floats(dtype):
    x = _draw(np.random.default_rng(3 + (dtype == "float32")), dtype)
    got = mt.logit(mt.Tensor(x, dtype=dtype)).numpy().tolist()
    want = [_logit(v, dtype) for v in x.tolist()]
    bad = [(v, g, w) for v, g, w in zip(x.tolist(), got, want) if not _same(g, w)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_values_next_to_the_seams_and_the_ends(dtype):
    t = np.dtype(dtype).type
    xs = []
    for mark in [0.25, 0.5, 0.75]:
        v = t(mark)
        xs += [float(v), float(np.nextafter(v, t(0))), float(np.nextafter(v, t(1)))]
    tiny = float(np.finfo(dtype).smallest_subnormal)
    xs += [tiny, 2 * tiny, float(np.nextafter(t(1), t(0))), float(np.finfo(dtype).tiny)]
    got = mt.logit(mt.Tensor(np.array(xs, dtype=dtype), dtype=dtype)).numpy().tolist()
    want = [_logit(v, dtype) for v in xs]
    assert all(map(_same, got, want)), list(zip(xs, got, want))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_special_inputs(dtype):
    xs = [0.0, -0.0, 1.0, 1.5, -0.5, math.nan, math.inf, -math.inf, 0.5]
    got = mt.logit(mt.Tensor(np.array(xs, dtype=dtype), dtype=dtype)).numpy().tolist()
    want = [-math.inf, -math.inf, math.inf] + [math.nan] * 5 + [0.0]
    assert all(map(_same, got, want)), got


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_the_clamp(dtype):
    eps = 1e-6
    xs = np.array([0.0, 1e-9, 0.3, 1.0 - 1e-9, 1.0, 2.0, -1.0], dtype=dtype)
    got = mt.logit(mt.Tensor(xs, dtype=dtype), eps=eps).numpy().tolist()
    # The bounds exact: `eps` as given, and `1 - eps` itself, which no float
    # holds -- rounded to the input's width it moved the logit there by its
    # slope, `1 / eps` and more.
    e = Fraction(eps)
    want = []
    for v in xs.tolist():
        if Fraction(v) < e:
            want.append(_logit_of(e, dtype))
        elif 1 - Fraction(v) < e:
            want.append(_logit_of(1 - e, dtype))
        else:
            want.append(_logit(v, dtype))
    assert all(map(_same, got, want)), (got, want)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(11 + (dtype == "float32"))
    x = _draw(rng, dtype)
    g = (rng.standard_normal(x.size) * 10.0 ** rng.uniform(-5, 5, x.size)).astype(dtype)
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    mt.logit(t).backward(mt.Tensor(g, dtype=dtype))
    got = t.grad.numpy().tolist()
    want = [_slope(v, w, dtype) for v, w in zip(x.tolist(), g.tolist())]
    bad = [
        (v, w, a, b)
        for v, w, a, b in zip(x.tolist(), g.tolist(), got, want)
        if not _same(a, b)
    ]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_under_the_clamp_and_at_the_ends(dtype):
    eps = 0.01
    xs = np.array([0.001, 0.3, 0.999, 0.01, 0.99], dtype=dtype)
    g = np.array([2.0, -3.0, math.inf, 1.0, 1.0], dtype=dtype)
    t = mt.Tensor(xs, dtype=dtype, requires_grad=True)
    mt.logit(t, eps=eps).backward(mt.Tensor(g, dtype=dtype))
    got = t.grad.numpy().tolist()
    # Zero where the clamp took over, whatever the incoming gradient, the
    # bounds taken exactly: a bound is inside, but a float32 `0.01` lies
    # below `0.01` itself and a float32 `0.99` past `1 - 0.01`, so both are
    # under the clamp where their float64s are not.
    e = Fraction(eps)

    def clamped(x: float) -> bool:
        return Fraction(x) < e or 1 - Fraction(x) < e

    want = [
        0.0 if clamped(x) else _slope(x, w, dtype)
        for x, w in zip(xs.tolist(), g.tolist())
    ]
    assert all(map(_same, got, want)), (got, want)
    ends = [float(xs[3]), float(xs[4])]
    assert [clamped(x) for x in ends] == [dtype == "float32"] * 2
    # Without a clamp the ends' slopes are infinite, signed as the gradient.
    t = mt.Tensor(np.array([0.0, 1.0], dtype=dtype), dtype=dtype, requires_grad=True)
    mt.logit(t).backward(mt.Tensor(np.array([-1.0, 2.0], dtype=dtype), dtype=dtype))
    assert t.grad.numpy().tolist() == [-math.inf, math.inf]
