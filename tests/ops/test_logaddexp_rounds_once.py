# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``logaddexp`` and ``logaddexp2``: each value is the float nearest the
exact ``log_b(b^a + b^c)``. The float64 arithmetic alone was within an ulp
or two, and one value in twelve was not the nearest.

An integer beside a float32 is read exactly in float64 and each value, and
each gradient, rounded once to float32 -- for ``atan2`` too. Rounded to
float64 first and then to float32, a value just past a float32 halfway point
could land on it and go to the even side: ``logaddexp(16777217, 16777187)``
is a hair above ``16777217``, halfway between two float32s, and came out
``16777216``.

The references are 80-digit decimals, and exact fractions where the value
is rational.
"""

from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

PREC = 80
INF = float("inf")


def _nearest(value, dtype):
    """The float of ``dtype`` nearest a decimal or a fraction, a tie to the
    even one."""
    exact = Fraction(value)
    try:
        wide = float(exact)
    except OverflowError:
        wide = INF if exact > 0 else -INF
    if dtype == "float64" or not np.isfinite(wide):
        return wide
    with np.errstate(over="ignore"):
        a = np.float32(wide)
    if not np.isfinite(a):
        return float(a)
    toward = np.float32(INF) if exact > Fraction(float(a)) else np.float32(-INF)
    b = np.nextafter(a, toward)
    ea, eb = abs(exact - Fraction(float(a))), abs(exact - Fraction(float(b)))
    if ea != eb:
        return float(a if ea < eb else b)
    return float(a if int(a.view(np.uint32)) % 2 == 0 else b)


def _log1p(u):
    """`log(1 + u)` for `u` from zero to one, its series where `1 + u` would
    lose `u` to the context's precision."""
    if u > Decimal(10) ** -(getcontext().prec // 3):
        return (1 + u).ln()
    return u - u * u / 2 + u * u * u / 3


def _logaddexp(a, b, natural):
    """The exact `log_b(b^a + b^c)` to the context's precision."""
    x, y = Decimal(float(a)), Decimal(float(b))
    high, gap = max(x, y), -abs(x - y)
    if natural:
        return high + _log1p(gap.exp())
    return high + _log1p(Decimal(2) ** gap) / Decimal(2).ln()


def _share(a, b, natural):
    """`b^a / (b^a + b^c)`, the slope of `logaddexp` in `a`."""
    d = Decimal(float(a)) - Decimal(float(b))
    if not natural:
        d *= Decimal(2).ln()
    u = (-abs(d)).exp()
    return 1 / (1 + u) if d >= 0 else u / (1 + u)


def _pi():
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


def _atan(t):
    """`atan(t)` for `t` from zero to one, by Euler's series."""
    q = 1 + t * t
    y = t * t / q
    term = total = Decimal(1)
    n = 0
    limit = Decimal(10) ** -(getcontext().prec + 2)
    while term > limit:
        n += 1
        term = term * y * (2 * n) / (2 * n + 1)
        total += term
    return t / q * total


def _angle(y, x):
    """The exact `atan2(y, x)` for finite, nonzero operands."""
    half = _pi() / 2
    t = abs(Decimal(float(y)) / Decimal(float(x)))
    value = _atan(t) if t <= 1 else half - _atan(1 / t)
    if x < 0:
        value = 2 * half - value
    return value if y > 0 else -value


def _values(op, a, b, dtype):
    x = mt.tensor(np.asarray(a).tolist(), dtype=dtype)
    y = mt.tensor(np.asarray(b).tolist(), dtype=dtype)
    return np.asarray(op(x, y).tolist())


def _check(got, want, what):
    bad = [
        (i, g, w)
        for i, (g, w) in enumerate(zip(np.ravel(got), want))
        if not (g == w or (np.isnan(g) and np.isnan(w)))
    ]
    assert not bad, f"{what}: {len(bad)} of {len(want)} off, first {bad[:3]}"


def _pairs(rng, n):
    """Operands over the regimes: apart by a little or a lot, near where the
    sum cancels to nothing, and far out."""
    a = rng.standard_normal(n) * 10.0 ** rng.uniform(-2, 2, n)
    near = a + rng.normal(0, 1, n) * 10.0 ** rng.uniform(-8, 1, n)
    b = np.where(
        rng.random(n) < 0.4,
        near,
        rng.standard_normal(n) * 10.0 ** rng.uniform(-2, 3, n),
    )
    # Equal operands near `-log b 2`, where the sum is near zero.
    k = rng.random(n) < 0.1
    a[k] = -np.log(2.0) + rng.normal(0, 1e-3, k.sum())
    b[k] = a[k] + rng.normal(0, 1e-6, k.sum())
    return a, b


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("natural", [True, False])
def test_values_are_the_nearest_floats(dtype, natural):
    rng = np.random.default_rng(1 + natural)
    a, b = _pairs(rng, 1500)
    a, b = a.astype(dtype), b.astype(dtype)
    op = mt.logaddexp if natural else mt.logaddexp2
    got = _values(op, a, b, dtype)
    with localcontext() as context:
        context.prec = PREC
        want = [_nearest(_logaddexp(x, y, natural), dtype) for x, y in zip(a, b)]
    _check(got, want, f"{op.__name__} {dtype}")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_base_two_of_equal_operands_rounds_once(dtype):
    # `a + 1`: where that lies halfway between two floats it goes to the
    # even one, above or below.
    top = 2.0**53 if dtype == "float64" else 2.0**24
    a = np.array([top, top + 2, -top - 2, 0.5, -1.0], dtype=dtype)
    got = _values(mt.logaddexp2, a, a, dtype)
    want = [_nearest(Fraction(float(v)) + 1, dtype) for v in a]
    assert got.tolist() == want
    assert got[0] == top and got[1] == top + 4


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("natural", [True, False])
def test_far_apart_and_far_out(dtype, natural):
    big = 1e300 if dtype == "float64" else 1e37
    a = np.array([0.0, 0.0, -700.0, 3.0, big, -big, 1e-300, -0.7], dtype=dtype)
    b = np.array(
        [-800.0, -2000.0, -745.0, -1500.0, big / 2, -big, -1e-300, -0.69], dtype=dtype
    )
    op = mt.logaddexp if natural else mt.logaddexp2
    got = _values(op, a, b, dtype)
    with localcontext() as context:
        context.prec = 2 * PREC
        want = [_nearest(_logaddexp(x, y, natural), dtype) for x, y in zip(a, b)]
    _check(got, want, f"{op.__name__} {dtype}")


@pytest.mark.parametrize("natural", [True, False])
@pytest.mark.parametrize("apart", [1001, 5000, 10**7, 2**30])
def test_a_far_smaller_operand_moves_the_sum_off_a_halfway_point(natural, apart):
    op = mt.logaddexp if natural else mt.logaddexp2
    # Halfway between two float32s, the even one below and then above: the
    # sum is past the point whatever is added.
    n = [2**24 + 1, 2**24 + 3, -(2**24) - 1, -(2**24) - 3, 2**30 + 64]
    want = [2.0**24 + 2, 2.0**24 + 4, -(2.0**24), -(2.0**24) - 2, 2.0**30 + 128]
    x = mt.tensor(n, dtype="int32")
    y = mt.tensor([value - apart for value in n], dtype="int32")
    assert op(x, y).tolist() == want
    assert op(y, x).tolist() == want
    # So a zero is above zero.
    for dtype in ("float32", "float64"):
        far = mt.tensor([-3.0 * apart], dtype=dtype)
        zero = op(mt.tensor([-0.0], dtype=dtype), far)
        assert zero.tolist() == [0.0] and not np.signbit(zero.tolist()[0])


@pytest.mark.parametrize("natural", [True, False])
def test_integer_beside_float32_rounds_once(natural):
    # Just past a float32 halfway point: the float64 value lands on it.
    op = mt.logaddexp if natural else mt.logaddexp2
    i = 2**24 + 1
    got = op(mt.tensor([i], dtype="int32"), mt.tensor([i - 40.0], dtype="float32"))
    assert got.tolist() == [2.0**24 + 2]
    rng = np.random.default_rng(7)
    ints = rng.integers(-(2**31), 2**31 - 1, 400).astype(np.int32)
    floats = (ints + rng.normal(0, 30, 400)).astype(np.float32)
    x = mt.tensor(ints.tolist(), dtype="int32")
    y = mt.tensor(floats.tolist(), dtype="float32", requires_grad=True)
    g = rng.standard_normal(400).astype(np.float32)
    out = op(x, y)
    assert out.dtype == "float32"
    out.backward(mt.tensor(g.tolist(), dtype="float32"))
    with localcontext() as context:
        context.prec = PREC
        want = [
            _nearest(_logaddexp(a, b, natural), "float32") for a, b in zip(ints, floats)
        ]
        slopes = [
            _nearest(Decimal(float(w)) * _share(b, a, natural), "float32")
            for a, b, w in zip(ints, floats, g)
        ]
    _check(out.tolist(), want, f"{op.__name__} values")
    _check(y.grad.tolist(), slopes, f"{op.__name__} slopes")
    mt.clear_autograd_graph()


def test_atan2_of_an_integer_beside_float32_rounds_once():
    rng = np.random.default_rng(8)
    ints = rng.integers(-(2**31), 2**31 - 1, 300).astype(np.int32)
    ints[ints == 0] = 1
    floats = (rng.standard_normal(300) * 10.0 ** rng.uniform(0, 9, 300)).astype(
        np.float32
    )
    x = mt.tensor(floats.tolist(), dtype="float32", requires_grad=True)
    y = mt.tensor(ints.tolist(), dtype="int32")
    g = rng.standard_normal(300).astype(np.float32)
    out = mt.atan2(y, x)
    out.backward(mt.tensor(g.tolist(), dtype="float32"))
    with localcontext() as context:
        context.prec = PREC
        want = [_nearest(_angle(a, b), "float32") for a, b in zip(ints, floats)]
    slopes = [
        _nearest(
            -Fraction(float(w)) * int(a) / (Fraction(float(b)) ** 2 + int(a) ** 2),
            "float32",
        )
        for a, b, w in zip(ints, floats, g)
    ]
    _check(out.tolist(), want, "atan2 values")
    _check(x.grad.tolist(), slopes, "atan2 slopes")
    mt.clear_autograd_graph()
