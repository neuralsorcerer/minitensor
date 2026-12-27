# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Norms, distances and normalized slices of integers are those of the integers.

An int32 tensor was cast to float32 before its distances and its normalized
slices were taken, and an int64 one to float64: `dist(16777217, 16777216)` was
0. A norm of an int32 tensor was rounded to float64 and then to float32, which
is an ulp off where the first lands on a point halfway between two float32s.
Each is now taken from the exact integers and rounded once, for every order,
beside a float operand too, whose gradient sees the exact integers as well.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

ORDERS = [0.0, 0.5, 1.0, 2.0, 3.0, math.inf, -math.inf]
ANSWERS = {"int32": "float32", "int64": "float64"}


def _nearest(value: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

    if value == 0:
        return 0.0
    if dtype == "float64":
        return float(value)
    size = abs(value)
    exponent = size.numerator.bit_length() - size.denominator.bit_length()
    if Fraction(2) ** exponent > size:
        exponent -= 1
    unit = Fraction(2) ** (exponent - 23)
    return float(round(value / unit) * unit)


def _whole_root(number: int, p: int) -> int:
    """The greatest whole number whose `p`-th power is not above `number`."""

    guess = 1 << -(-number.bit_length() // p)
    while True:
        closer = ((p - 1) * guess + number // guess ** (p - 1)) // p
        if closer >= guess:
            return guess
        guess = closer


def _root(power: Fraction, p: int, dtype: str) -> float:
    """The float nearest `power ** (1 / p)`: far more bits than a float keeps,
    and what is left over marked strictly inside the last of them."""

    if power == 0:
        return 0.0
    if p == 1:
        return _nearest(power, dtype)
    places = 300
    whole = (power.numerator * power.denominator ** (p - 1)) << (p * places)
    root = _whole_root(whole, p)
    scale = power.denominator << places
    left_over = Fraction(0 if root**p == whole else 1, 2 * scale)
    return _nearest(Fraction(root, scale) + left_over, dtype)


def _norm(row, p: float) -> tuple[Fraction, int]:
    """The `p`-norm of the exact `row`, as a number and which root of it."""

    sizes = [abs(Fraction(value)) for value in row]
    if p == 0:
        return Fraction(sum(size != 0 for size in sizes)), 1
    if math.isinf(p):
        return (max if p > 0 else min)(sizes), 1
    if p == 0.5:
        with localcontext() as context:
            context.prec = 120
            whole = [Decimal(s.numerator) / Decimal(s.denominator) for s in sizes]
            return Fraction(sum(size.sqrt() for size in whole) ** 2), 1
    return sum(size ** int(p) for size in sizes), int(p)


def _draw(rng, dtype: str, kind: str, shape):
    """Integers that no float holds beside one another, or of every size."""

    info = np.iinfo(dtype)
    digits = 24 if dtype == "int32" else 53
    if kind == "close":
        start = int(rng.integers(2**digits, 2 ** (digits + 1)))
        return (start + rng.integers(-3, 4, size=shape)).astype(dtype)
    if kind == "small":
        return rng.integers(-9, 10, size=shape).astype(dtype)
    if kind == "full":
        return rng.integers(info.min, info.max, size=shape, dtype=dtype, endpoint=True)
    bits = rng.integers(1, digits + 6, size=shape)
    signs = rng.choice([-1, 1], size=shape)
    return (signs * rng.integers(0, 2**bits)).astype(dtype)


KINDS = ["close", "small", "full", "spread"]


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("p", ORDERS)
def test_norms(dtype, p):
    rng = np.random.default_rng(311)
    for kind in KINDS:
        values = _draw(rng, dtype, kind, (24, 5))
        want = [_root(*_norm(row, p), ANSWERS[dtype]) for row in values.tolist()]
        got = mt.norm(mt.Tensor(values, dtype=dtype), p, 1)
        assert got.dtype == ANSWERS[dtype]
        assert got.tolist() == want, kind
        columns = mt.Tensor(values.T.copy(), dtype=dtype)
        assert mt.norm(columns, p, 0).tolist() == want, kind
        whole = _root(*_norm(values.ravel().tolist(), p), ANSWERS[dtype])
        assert mt.norm(columns, p).item() == whole, kind


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("p", ORDERS)
def test_distances(dtype, p):
    rng = np.random.default_rng(313)
    answer = ANSWERS[dtype]

    def want(first, second, shift=0.0):
        shift = Fraction(float(np.dtype(answer).type(shift)))
        row = [Fraction(x) - Fraction(y) + shift for x, y in zip(first, second)]
        return _root(*_norm(row, p), answer)

    for kind in KINDS:
        a, b = _draw(rng, dtype, kind, (7, 4)), _draw(rng, dtype, kind, (5, 4))
        x, y = (mt.Tensor(v, dtype=dtype) for v in (a, b))
        rows, others = a.tolist(), b.tolist()
        got = mt.cdist(x, y, p)
        assert got.dtype == answer
        assert got.tolist() == [[want(u, v) for v in others] for u in rows], kind
        pairs = [want(rows[i], rows[j]) for i in range(7) for j in range(i + 1, 7)]
        assert mt.pdist(x, p).tolist() == pairs, kind
        for shift in (0.0, 1e-6, 0.3):
            got = mt.pairwise_distance(x[:5], y, p, eps=shift).tolist()
            assert got == [want(u, v, shift) for u, v in zip(rows, others)], kind
        flat = want(sum(rows[:5], []), sum(others, []))
        assert mt.dist(x[:5], y, p).item() == flat, kind


@pytest.mark.parametrize(
    "integers,floats,answer",
    [
        ("int32", "float32", "float32"),
        ("int32", "float64", "float64"),
        ("int64", "float32", "float64"),
        ("int64", "float64", "float64"),
    ],
)
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, math.inf])
def test_an_integer_beside_a_float(integers, floats, answer, p):
    rng = np.random.default_rng(317)
    a = _draw(rng, integers, "close", (12, 4))
    steps = rng.integers(-4, 5, size=(12, 4)) + rng.normal(size=(12, 4)) * 1e-3
    b = (a.astype("float64") + steps).astype(floats)
    grad = rng.normal(size=12).astype(answer)
    x, y = mt.Tensor(a, dtype=integers), mt.Tensor(b, dtype=floats, requires_grad=True)
    distances = mt.pairwise_distance(x, y, p, eps=0.0)
    assert distances.dtype == answer
    distances.backward(mt.Tensor(grad, dtype=answer))
    slopes = y.grad.tolist()
    mt.clear_autograd_graph()
    for i in range(12):
        row = [Fraction(u) - Fraction(v) for u, v in zip(a[i].tolist(), b[i].tolist())]
        power, root = _norm(row, p)
        assert distances.tolist()[i] == _root(power, root, answer), i
        g = Fraction(float(grad[i]))
        for d, got in zip(row, slopes[i]):
            # The slope in the integers is `g sign(d) (|d| / N) ** (p - 1)`,
            # and the floats' the negative of it.
            if d == 0:
                size = 0.0
            elif math.isinf(p):
                ties = sum(abs(other) == power for other in row)
                size = _nearest(abs(g) / ties, floats) if abs(d) == power else 0.0
            else:
                size = _root(
                    (abs(g) * abs(d) ** (root - 1)) ** root / power ** (root - 1),
                    root,
                    floats,
                )
            assert abs(got) == size, (i, d)
            if size:
                assert (got > 0) == ((g > 0) != (d > 0)), (i, d)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("p", ORDERS)
def test_normalize_and_renorm(dtype, p):
    rng = np.random.default_rng(331)
    answer = ANSWERS[dtype]

    def over(value, factor, power, root):
        """`value * factor` over the norm, rounded once."""

        size = _root((abs(Fraction(value)) * factor) ** root / power, root, answer)
        return math.copysign(size, value)

    for kind in KINDS:
        values = _draw(rng, dtype, kind, (14, 5))
        values[3] = 0
        rows = values.tolist()
        norms = [_norm(row, p) for row in rows]
        middle = sorted(float(power) ** (1 / root) for power, root in norms)[7]
        for eps in (1e-12, middle):
            floor = Fraction(float(np.dtype(answer).type(eps)))
            want = [
                [
                    (
                        _nearest(Fraction(value) / floor, answer)
                        if power < floor**root
                        else over(value, 1, power, root)
                    )
                    for value in row
                ]
                for row, (power, root) in zip(rows, norms)
            ]
            got = mt.normalize(mt.Tensor(values, dtype=dtype), p, 1, eps)
            assert got.dtype == answer
            assert got.tolist() == want, (kind, eps)
            columns = mt.Tensor(values.T.copy(), dtype=dtype)
            got = mt.normalize(columns, p, 0, eps).numpy().T.tolist()
            assert got == want, (kind, eps)
        cap = Fraction(float(np.dtype(answer).type(middle)))
        want = [
            [
                (
                    over(value, cap, power, root)
                    if power > cap**root
                    else _nearest(Fraction(value), answer)
                )
                for value in row
            ]
            for row, (power, root) in zip(rows, norms)
        ]
        assert mt.renorm(mt.Tensor(values, dtype=dtype), p, 0, middle).tolist() == want
        got = mt.renorm(columns, p, 1, middle).numpy().T.tolist()
        assert got == want, kind


@pytest.mark.parametrize("dtype,digits", [("int32", 24), ("int64", 53)])
def test_halfway_points(dtype, digits):
    # The two entries of each row add up to a power of two, and the first over
    # it lies halfway between two floats: the even one is taken.
    whole = 2 ** (digits + 1)
    rows = [[whole // 2 + step, whole // 2 - step] for step in (1, 3, 5, 7)]
    got = mt.normalize(mt.Tensor(rows, dtype=dtype), 1.0, 1).tolist()
    ulp = 2.0**-digits
    assert [row[0] for row in got] == [0.5, 0.5 + 2 * ulp, 0.5 + 2 * ulp, 0.5 + 4 * ulp]
    # A sum halfway between two floats goes to the even one, and one entry
    # more, however far below, to the one above.
    halves = [[2**digits, 1, 0], [2**digits + 2, 1, 0]]
    even = [float(2**digits), float(2**digits + 4)]
    assert mt.norm(mt.Tensor(halves, dtype=dtype), 1.0, 1).tolist() == even
    assert mt.norm(mt.Tensor([[2**digits + 1, 1]], dtype=dtype), 2.0, 1).tolist() == [
        2.0**digits + 2
    ]
    # One apart, and nothing apart.
    first = mt.Tensor([[2**digits + 1, 2**digits]], dtype=dtype)
    second = mt.Tensor([[2**digits, 2**digits]], dtype=dtype)
    for p in ORDERS[:-1]:
        assert mt.dist(first, second, p).item() == 1.0
        assert mt.cdist(first, second, p).tolist() == [[1.0]]
        assert mt.dist(first, first, p).item() == 0.0


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("p", ORDERS)
def test_rows_without_an_entry_and_the_least_integer(dtype, p):
    empty = mt.Tensor(np.zeros((3, 0), dtype=dtype), dtype=dtype)
    assert mt.normalize(empty, p, 1).shape == (3, 0)
    assert mt.normalize(empty, p, 0).shape == (3, 0)
    if p >= 0 and not math.isinf(p):
        assert mt.norm(empty, p, 1).tolist() == [0.0] * 3
        assert mt.cdist(empty, empty, p).tolist() == [[0.0] * 3] * 3
    # The least integer has no positive of its dtype.
    least = int(np.iinfo(dtype).min)
    row = mt.Tensor([[least, 0]], dtype=dtype)
    top = {0.0: 1.0, -math.inf: 0.0}.get(p, -float(least))
    assert mt.norm(row, p, 1).tolist() == [top]
    if top:
        assert mt.normalize(row, p, 1).tolist() == [[least / top, 0.0]]


def test_booleans_are_refused_by_name():
    flags = mt.Tensor([[True, False], [False, True]], dtype="bool")
    points = mt.Tensor([[1, 2], [3, 4]])
    calls = {
        "dist": lambda: mt.dist(flags, points),
        "cdist": lambda: mt.cdist(points, flags),
        "pdist": lambda: mt.pdist(flags),
        "pairwise_distance": lambda: mt.pairwise_distance(points, flags),
        "normalize": lambda: mt.normalize(flags),
        "renorm": lambda: mt.renorm(flags, 2.0, 0, 1.0),
        "norm": lambda: mt.norm(flags),
        "cov": lambda: mt.cov(flags),
        "corrcoef": lambda: mt.corrcoef(flags),
        "trapezoid": lambda: mt.trapezoid(flags),
        "histogramdd": lambda: mt.histogramdd(flags, 2),
    }
    for name, call in calls.items():
        with pytest.raises(
            ValueError, match=rf"\b{name}\(\) takes a tensor of numbers, got one of"
        ):
            call()
