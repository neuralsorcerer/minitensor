# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`pow` against exact values, float64 and float32.

`x^y` for `y = n / 2^k` is rational where `x` is a `2^k`-th power, and is
then a fraction, which may lie halfway between two floats; any other power
of a positive `x` is `e^(y log x)` to sixty digits and again to a hundred
and twenty, where the two ends of what that may lack round alike. IEEE's
table answers at the zeros, infinities and NaNs. Each power must be the
float nearest the exact one.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


def _nearest(value: Fraction, digits: int = 53, least: int = -1074) -> float:
    """The float nearest `value` with `digits` bits, ties to even, the
    subnormals down to `2^least` included."""

    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude == 0:
        return sign * 0.0
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - digits + 1, least)
    rounded = round(magnitude / unit) * unit
    limit = Fraction(2) ** (1024 if digits == 53 else 128)
    return sign * (math.inf if rounded >= limit else float(rounded))


def _nearest32(value: Fraction) -> float:
    return _nearest(value, 24, -149)


def _odd(y: float) -> bool:
    return (
        math.isfinite(y) and y == math.floor(y) and abs(y) < 2**53 and int(y) % 2 == 1
    )


def _table(x: float, y: float) -> float | None:
    if y == 0 or x == 1:
        return 1.0
    if math.isnan(x) or math.isnan(y):
        return math.nan
    if math.isinf(y):
        if abs(x) == 1:
            return 1.0
        return math.inf if (abs(x) > 1) == (y > 0) else 0.0
    if x == 0:
        if _odd(y):
            return x if y > 0 else math.copysign(math.inf, x)
        return 0.0 if y > 0 else math.inf
    if math.isinf(x):
        if _odd(y):
            return x if y > 0 else math.copysign(0.0, x)
        return math.inf if y > 0 else 0.0
    if x < 0 and y != math.floor(y):
        return math.nan
    return None


def _root(n: int, k: int) -> int | None:
    """The whole `k`-th root of `n`, where `n` is a whole `k`-th power."""

    low, high = 0, 1 << (n.bit_length() // k + 1)
    while low < high:
        middle = (low + high + 1) // 2
        if middle**k <= n:
            low = middle
        else:
            high = middle - 1
    return low if low**k == n else None


def _rational(x: float, y: float) -> Fraction | None:
    """`|x|^y` as a fraction where it is rational and its parts stay small."""

    m, e = abs(Fraction(x)), Fraction(y)
    k = e.denominator
    if k & (k - 1) or k > 1024 or abs(e.numerator) > 4096:
        return None
    top, bottom = _root(m.numerator, k), _root(m.denominator, k)
    if top is None or bottom is None:
        return None
    root = Fraction(top, bottom)
    n = e.numerator
    return root**n if n >= 0 else 1 / root ** (-n)


def _power(x: float, y: float, rounder=_nearest) -> float:
    special = _table(x, y)
    if special is not None:
        return special
    sign = -1.0 if (x < 0 and _odd(y)) else 1.0
    m = abs(x)
    size = y * math.log2(m)
    if size > 1100:
        return sign * math.inf
    if size < -1200:
        return sign * 0.0
    exact = _rational(x, y)
    if exact is not None:
        return sign * rounder(exact)
    for digits in (60, 120):
        with localcontext() as context:
            context.prec = digits
            context.Emax, context.Emin = 10**6, -(10**6)
            value = Fraction((Decimal(y) * Decimal(m).ln()).exp())
        slack = value / 10 ** (digits - 5)
        low, high = rounder(value - slack), rounder(value + slack)
        if low == high:
            return sign * low
    raise AssertionError(f"undecided: {x!r} ** {y!r}")


def _same(got: float, want: float) -> bool:
    if math.isnan(got) and math.isnan(want):
        return True
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _pairs() -> list[tuple[float, float]]:
    rng = random.Random(20261212)
    pairs = []
    for _ in range(60):
        pairs.append((rng.uniform(0.0, 10.0), rng.uniform(-20.0, 20.0)))
    for _ in range(60):
        x = math.exp(rng.uniform(-700.0, 700.0))
        pairs.append((x, rng.uniform(-740.0, 705.0) / math.log(x)))
    for _ in range(30):
        x = 1.0 + rng.uniform(-1e-6, 1e-6)
        pairs.append((x, rng.uniform(-700.0, 700.0) / math.log(x)))
    for ulps in (-3, -1, 1, 4):
        x = 1.0 + ulps * 2.0**-52
        pairs += [(x, 2.0**60), (x, -(2.0**61) * 1.5), (-x, 2.0**64)]
    for _ in range(30):
        x = rng.uniform(0.1, 0.9)
        pairs.append((x, rng.uniform(-746.0, -708.0) / math.log(x)))
        x = rng.uniform(1.1, 9.0)
        pairs.append((x, rng.uniform(709.0, 710.5) / math.log(x)))
    # Squares of odd 18-bit numbers to the power 3/2: cubes of 54 bits,
    # halfway between two floats, and their reciprocals.
    for _ in range(15):
        r = rng.randrange(1 << 17, 1 << 18) | 1
        scale = 4.0 ** rng.randint(-100, 100)
        pairs += [(r * r * scale, 1.5), (r * r * scale, -1.5)]
    # Powers of two to fractional powers, rational and not; 2^-1075 is
    # halfway to the least subnormal and goes to zero.
    pairs += [
        (2.0**-1024, 1075 / 1024),
        (2.0**-1024, 1074 / 1024),
        (2.0**-1074, 0.5),
        (2.0**-1074, 1.5),
        (2.0**1020, 0.75),
        (2.0**3, 1 / 3),
        (2.0**-6, -2.5),
        (81.0, 0.25),
        (81.0, -0.75),
        (2.0, 0.5),
        (9.0, 1.5),
    ]
    for _ in range(20):
        exponent = rng.randrange(-1074, 1024)
        pairs.append(
            (2.0**exponent, rng.randrange(-4000, 4000) / 2 ** rng.randrange(0, 11))
        )
    pairs += [
        (3.0, -1.7976931348623157e308),
        (0.1, 1.7976931348623157e308),
        (5e-324, 1.7976931348623157e308),
        (1.7976931348623157e308, -1.7976931348623157e308),
        (-3.0, 2.0**64),
        (-0.5, -(2.0**70)),
    ]
    return pairs


def test_float64_powers_are_the_nearest_floats():
    pairs = _pairs()
    xs = mt.Tensor(np.array([p[0] for p in pairs]), dtype="float64")
    ys = mt.Tensor(np.array([p[1] for p in pairs]), dtype="float64")
    got = mt.pow(xs, ys).numpy()
    for (x, y), g in zip(pairs, got):
        want = _power(x, y)
        assert _same(float(g), want), (x, y, float(g), want)


@pytest.mark.parametrize("y", [0.3, 1.5, -2.5, 1 / 3, 2.2, -40.5, 1e-5, 1e5])
def test_float64_one_exponent(y):
    rng = random.Random(7)
    xs = [rng.uniform(0.0, 4.0) for _ in range(40)]
    # Bases whose powers span the range, as far as the exponent lets them.
    xs += [
        math.exp(max(-744.0, min(709.0, rng.uniform(-745.0, 709.0) / y)))
        for _ in range(40)
    ]
    got = (mt.Tensor(np.array(xs), dtype="float64") ** y).numpy()
    for x, g in zip(xs, got):
        want = _power(x, y)
        assert _same(float(g), want), (x, y, float(g), want)


@pytest.mark.parametrize("x", [2.0, 0.5, 10.0, 1.0 + 2.0**-52, 5e-324, 1e300])
def test_float64_one_base(x):
    rng = random.Random(8)
    ys = [rng.uniform(-30.0, 30.0) for _ in range(40)]
    ys += [rng.uniform(-745.0, 709.0) / math.log(x) for _ in range(40)]
    got = mt.pow(
        mt.Tensor(x, dtype="float64"), mt.Tensor(np.array(ys), dtype="float64")
    )
    for y, g in zip(ys, got.numpy()):
        want = _power(x, y)
        assert _same(float(g), want), (x, y, float(g), want)


def test_float64_table():
    inf, nan = math.inf, math.nan
    cases = [
        (-1.0, 1.5, nan),
        (-1.0, -0.5, nan),
        (-1.0, inf, 1.0),
        (-1.0, -inf, 1.0),
        (-1.0, 2.0**64, 1.0),
        (1.0, nan, 1.0),
        (nan, 0.0, 1.0),
        (nan, 1.5, nan),
        (2.0, nan, nan),
        (0.0, -1.5, inf),
        (-0.0, -1.5, inf),
        (-0.0, -3.0, -inf),
        (-0.0, 3.0, -0.0),
        (-0.0, 2.5, 0.0),
        (0.0, inf, 0.0),
        (0.0, -inf, inf),
        (-inf, 3.0, -inf),
        (-inf, 2.5, inf),
        (-inf, -3.0, -0.0),
        (-inf, -2.5, 0.0),
        (inf, -0.5, 0.0),
        (0.5, inf, 0.0),
        (0.5, -inf, inf),
        (2.0, inf, inf),
        (2.0, -inf, 0.0),
        (-8.0, 1 / 3, nan),
        (-2.0, 3.0, -8.0),
    ]
    xs = mt.Tensor(np.array([c[0] for c in cases]), dtype="float64")
    ys = mt.Tensor(np.array([c[1] for c in cases]), dtype="float64")
    got = mt.pow(xs, ys).numpy()
    for (x, y, want), g in zip(cases, got):
        assert _same(float(g), want), (x, y, float(g), want)
        assert _same(_power(x, y), want), (x, y)


def _f32(value: float) -> float:
    return float(np.float32(value))


def _pairs32() -> list[tuple[float, float]]:
    rng = random.Random(20261213)
    pairs = []
    for _ in range(80):
        pairs.append((_f32(rng.uniform(0.0, 10.0)), _f32(rng.uniform(-20.0, 20.0))))
    for _ in range(80):
        x = _f32(math.exp(rng.uniform(-100.0, 88.0)))
        pairs.append((x, _f32(rng.uniform(-104.0, 89.0) / math.log(x))))
    # Squares of odd 9-bit numbers to the power 3/2: cubes of 25 bits, halfway
    # between two float32s.
    for r in range(257, 322, 2):
        pairs.append((float(r * r), 1.5))
    pairs += [
        (2.0**-100, 1.5),
        (2.0**-100, _f32(1.495)),
        (_f32(1.0 + 2.0**-23), 2.0**30),
    ]
    return pairs


def test_float32_powers_are_the_nearest_float32s():
    pairs = _pairs32()
    xs = mt.Tensor(np.array([p[0] for p in pairs], dtype=np.float32), dtype="float32")
    ys = mt.Tensor(np.array([p[1] for p in pairs], dtype=np.float32), dtype="float32")
    got = mt.pow(xs, ys).numpy()
    for (x, y), g in zip(pairs, got):
        want = _power(x, y, _nearest32)
        assert _same(float(g), want), (x, y, float(g), want)


@pytest.mark.parametrize("y", [1.5, -2.5, 0.3, 2.2])
def test_float32_one_exponent_and_one_base(y):
    xs = [float(r * r) for r in range(257, 322, 2)] + [0.1, 3.0, 7.5, 1e-30, 1e30]
    xs = [_f32(x) for x in xs]
    y = _f32(y)
    got = (mt.Tensor(np.array(xs, dtype=np.float32), dtype="float32") ** y).numpy()
    for x, g in zip(xs, got):
        want = _power(x, y, _nearest32)
        assert _same(float(g), want), (x, y, float(g), want)
    ys = [_f32(v) for v in (0.5, 1.5, -3.3, 10.25, 1e-3, 64.7)]
    base = mt.Tensor(np.float32(y if y > 0 else -y), dtype="float32")
    got = mt.pow(
        base, mt.Tensor(np.array(ys, dtype=np.float32), dtype="float32")
    ).numpy()
    for e, g in zip(ys, got):
        want = _power(abs(y), e, _nearest32)
        assert _same(float(g), want), (abs(y), e, float(g), want)


def test_integer_base_beside_float32_exponent():
    # Rounded once, to float32: the cubes are 25 bits, halfway points.
    rs = list(range(257, 322, 2))
    base = mt.Tensor(np.array([r * r for r in rs], dtype=np.int32), dtype="int32")
    exponent = mt.Tensor(np.array([1.5], dtype=np.float32), dtype="float32")
    got = mt.pow(base, exponent)
    assert str(got.dtype) == "float32"
    for r, g in zip(rs, got.numpy()):
        want = _nearest32(Fraction(r) ** 3)
        assert _same(float(g), want), (r, float(g), want)
