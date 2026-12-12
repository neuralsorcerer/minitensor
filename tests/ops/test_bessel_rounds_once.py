# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`i0`, `i1`, `i0e` and `i1e` and their gradients, each the float nearest its
exact value.

In float64 the power series' float, times a float exponential for the scaled
ones, and a fixed sixteen terms of the asymptotic series past thirty, left a
tenth of `i0`'s and `i1`'s values an ulp out and a quarter of the scaled ones';
and the gradients, built from those values, a quarter to a half of theirs.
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
_NAMES = ["i0", "i1", "i0e", "i1e"]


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
def _two_pi() -> Decimal:
    """`2 pi`, by Machin's formula, to more digits than kept."""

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

        return 2 * (16 * atan_inverse(5) - 4 * atan_inverse(239))


def _series(t: Decimal) -> tuple[Decimal, Decimal, Decimal]:
    """`(I_0, I_1, I_1')` at `t` by their power series, every term positive:
    `I_v = sum (t/2)^(2k+v) / (k! (k+v)!)` and `I_1' = 1/2 sum (2k+1)
    (t/2)^(2k) / (k! (k+1)!)`."""

    half = t / 2
    quarter = half * half
    zero, one = Decimal(1), Decimal(1)
    sums = [Decimal(1), Decimal(1), Decimal(1)]
    k = 1
    while True:
        zero = zero * quarter / (k * k)
        one = one * quarter / (k * (k + 1))
        sums[0] += zero
        sums[1] += one
        sums[2] += (2 * k + 1) * one
        if k > half and zero < sums[0] * Decimal(10) ** -(_PRECISION + 5):
            return sums[0], half * sums[1], sums[2] / 2
        k += 1


def _asymptotic(t: Decimal) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """`(A_0, A_1, D, E)` at `t`, for `e^-t I_v(t) = A_v / sqrt(2 pi t)`:
    `A_v = sum c_k(v) / t^k`, `c_k = c_(k-1) ((2k-1)^2 - 4 v^2) / (8k)`, and
    term by term `D = A_1 - A_0` and `E = A_0 - A_1 - A_1 / t`, so that
    nothing cancels however large `t` is."""

    zero, one = Decimal(1), Decimal(1)
    sums = [Decimal(1), Decimal(1), Decimal(0), Decimal(0)]
    k = 1
    while True:
        before = one
        odd = 2 * k - 1
        zero = zero * odd * odd / (8 * k * t)
        one = one * (odd * odd - 4) / (8 * k * t)
        if max(abs(zero), abs(one)) < Decimal(10) ** -(_PRECISION + 5) / t:
            return tuple(sums)
        sums[0] += zero
        sums[1] += one
        sums[2] += one - zero
        sums[3] += zero - one - before / t
        k += 1


def _tiny(name: str, x: float) -> tuple[Fraction, Fraction]:
    """The value and slope at an `x` below 1e-30 in size, in exact rationals:
    the series' first terms, the rest under `x^6` of them, which decides
    even where half of `x` lies halfway between two subnormals."""

    t = Fraction(abs(x))
    sign = 1 if x > 0 else -1
    quarter = t * t / 4
    zero = 1 + quarter + quarter * quarter / 4
    one = t / 2 * (1 + quarter / 2 + quarter * quarter / 12)
    slope = (1 + 3 * quarter / 2 + 5 * quarter * quarter / 12) / 2
    decay = sum(Fraction((-t) ** j, math.factorial(j)) for j in range(8))
    return {
        "i0": (zero, sign * one),
        "i1": (sign * one, slope),
        "i0e": (decay * zero, sign * decay * (one - zero)),
        "i1e": (sign * decay * one, decay * (slope - one)),
    }[name]


def _exact(name: str, x: float) -> tuple[Fraction, Fraction]:
    """The value and slope of `name` at a finite `x` other than zero."""

    if abs(x) < 1e-30:
        return _tiny(name, x)
    sign = 1 if x > 0 else -1
    with localcontext() as context:
        context.prec = _PRECISION
        t = Decimal(abs(x))
        scaled = name.endswith("e")
        if t < 2000:
            zero, one, slope = _series(t)
            decay = (-t).exp() if scaled else Decimal(1)
            value, rate = {
                "i0": (zero, sign * one),
                "i1": (sign * one, slope),
                "i0e": (decay * zero, sign * decay * (one - zero)),
                "i1e": (sign * decay * one, decay * (slope - one)),
            }[name]
        else:
            # Only the scaled ones come here; the others are infinite.
            root = (_two_pi() * t).sqrt()
            a0, a1, d, e = _asymptotic(t)
            value, rate = {
                "i0e": (a0 / root, sign * d / root),
                "i1e": (sign * a1 / root, e / root),
            }[name]
    return Fraction(value), Fraction(rate)


def _draw(name: str, dtype: str, rng) -> np.ndarray:
    sign = lambda n: rng.choice([-1.0, 1.0], n)  # noqa: E731
    reach = (
        10.0 ** rng.uniform(1.6, 5, 40)
        if name.endswith("e")
        else (rng.uniform(-720, 720, 40))
    )
    parts = [
        rng.uniform(-45, 45, 120),
        sign(40) * reach,
        sign(20) * 10.0 ** rng.uniform(-300, -4, 20),
        # Either side of where the power series gives way to the asymptotic
        # one, and of `i1e`'s slope's zero near 1.5451.
        45.0 + rng.uniform(-1e-6, 1e-6, 6),
        1.5451 + rng.uniform(-1e-4, 1e-4, 6),
    ]
    x = np.concatenate(parts).astype(dtype)
    return x[x != 0]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", _NAMES)
def test_values_are_the_nearest_floats(name, dtype):
    x = _draw(name, dtype, np.random.default_rng(5 + _NAMES.index(name)))
    got = getattr(mt, name)(mt.Tensor(x, dtype=dtype)).numpy().tolist()
    want = [_nearest(_exact(name, v)[0], dtype) for v in x.tolist()]
    bad = [(v, a, b) for v, a, b in zip(x.tolist(), got, want) if not _same(a, b)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", _NAMES)
def test_gradients_are_the_nearest_floats(name, dtype):
    rng = np.random.default_rng(17 + _NAMES.index(name))
    x = _draw(name, dtype, rng)
    g = (rng.standard_normal(x.size) * 10.0 ** rng.uniform(-3, 3, x.size)).astype(dtype)
    tensor = mt.Tensor(x, dtype=dtype, requires_grad=True)
    getattr(mt, name)(tensor).backward(mt.Tensor(g, dtype=dtype))
    got = tensor.grad.numpy().tolist()
    want = [
        _nearest(Fraction(w) * _exact(name, v)[1], dtype)
        for v, w in zip(x.tolist(), g.tolist())
    ]
    bad = [
        (v, w, a, b)
        for v, w, a, b in zip(x.tolist(), g.tolist(), got, want)
        if not _same(a, b)
    ]
    assert not bad, bad[:5]


def test_far_out_and_among_the_subnormals():
    xs = [1e300, -1e20, 3e5, 5e-324, -5e-324, 1e-310, -3e-320, 2.5e-308]
    g = [1e300, -(2.0**-1074), 1e-300, 1e300, 3.0, -1e308, 0.5, 7.0]
    for name in _NAMES:
        tensor = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
        values = getattr(mt, name)(tensor)
        values.backward(mt.Tensor(np.array(g), dtype="float64"))
        for v, w, a, b in zip(
            xs, g, values.numpy().tolist(), tensor.grad.numpy().tolist()
        ):
            if not name.endswith("e") and abs(v) > 714:
                continue
            value, slope = _exact(name, v)
            assert _same(a, _nearest(value, "float64")), (name, v, a)
            assert _same(b, _nearest(Fraction(w) * slope, "float64")), (name, v, w, b)


def test_plain_slopes_past_their_overflow_times_a_small_gradient():
    # Past 714 `i0` and `i1` are infinite, but their slopes times a small
    # enough gradient are floats again, out to about 1458; and times zero,
    # zero.
    xs = [1200.0, -1200.0, 1400.0, 900.0, 1200.0, 1460.0]
    g = [1e-300, 1e-300, 2.0**-1074, 1e-100, 0.0, 2.0**-1074]
    for name in ["i0", "i1"]:
        tensor = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
        getattr(mt, name)(tensor).backward(mt.Tensor(np.array(g), dtype="float64"))
        got = tensor.grad.numpy().tolist()
        for v, w, b in zip(xs, g, got):
            want = _nearest(Fraction(w) * _exact(name, v)[1], "float64")
            assert _same(b, want), (name, v, w, b, want)


def test_halfway_between_zero_and_the_least_subnormal():
    # `I_1(x)` lies just above `x / 2`, and `e^-|x| I_1(x)` just below it.
    xs = mt.Tensor(np.array([5e-324, -5e-324]), dtype="float64")
    assert mt.i1(xs).numpy().tolist() == [5e-324, -5e-324]
    assert all(map(_same, mt.i1e(xs).numpy().tolist(), [0.0, -0.0]))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_special_inputs(dtype):
    xs = np.array([0.0, -0.0, math.inf, -math.inf, math.nan], dtype=dtype)
    want = {
        "i0": [1.0, 1.0, math.inf, math.inf, math.nan],
        "i1": [0.0, -0.0, math.inf, -math.inf, math.nan],
        "i0e": [1.0, 1.0, 0.0, 0.0, math.nan],
        "i1e": [0.0, -0.0, 0.0, -0.0, math.nan],
    }
    for name in _NAMES:
        got = getattr(mt, name)(mt.Tensor(xs, dtype=dtype)).numpy().tolist()
        assert all(map(_same, got, want[name])), (name, got)
