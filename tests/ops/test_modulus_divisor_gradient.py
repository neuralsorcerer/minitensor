# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""The gradient of ``fmod`` and ``remainder`` in the divisor is minus the
incoming gradient times the whole quotient each takes -- truncated for
``fmod``, floored for ``remainder`` -- and over a divisor that broadcasts,
the sum of those, each the float nearest its exact value.

The truncated quotient was the rounded division's: ``1 / 0.1`` is ``10`` in
float64, where ``fmod(1, 0.1)`` takes nine tenths and leaves the tenth, so
the slope came back as ``-10`` in place of ``-9``. And over a broadcast
divisor the terms were rounded and then added. Beside an int64 dividend past
what a float64 holds they still were, each quotient rounded to a float first.
"""

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

DTYPES = ["float32", "float64"]


def _nearest(value, dtype):
    exact = Fraction(value)
    if dtype == "float64":
        return float(exact)
    a = np.float32(float(exact))
    toward = np.float32(np.inf) if exact > Fraction(float(a)) else np.float32(-np.inf)
    b = np.nextafter(a, toward)
    ea, eb = abs(exact - Fraction(float(a))), abs(exact - Fraction(float(b)))
    if ea != eb:
        return float(a if ea < eb else b)
    return float(a if int(a.view(np.uint32)) % 2 == 0 else b)


def _quotient(x, y, floored):
    # An integer as itself: past 2^53 its float is another number.
    exact = Fraction(x if isinstance(x, int) else float(x)) / Fraction(float(y))
    return math.floor(exact) if floored else int(exact)


OPS = [(mt.fmod, False), (mt.remainder, True)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op, floored", OPS)
def test_quotients_that_the_division_rounds_onto_a_whole_number(dtype, op, floored):
    # Each of these divisions rounds to a whole number its exact quotient
    # lies just below or just above.
    cases = [(1.0, 0.1), (-1.0, 0.1), (1.0, -0.1), (0.7, 0.1), (3.0, 0.3), (5.0, 0.7)]
    for x, y in cases:
        x, y = float(np.dtype(dtype).type(x)), float(np.dtype(dtype).type(y))
        a = mt.tensor([x], dtype=dtype, requires_grad=True)
        b = mt.tensor([y], dtype=dtype, requires_grad=True)
        op(a, b).sum().backward()
        want = _nearest(-_quotient(x, y, floored), dtype)
        assert b.grad.tolist() == [want], (x, y, b.grad.tolist())
        assert a.grad.tolist() == [1.0]
        mt.clear_autograd_graph()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op, floored", OPS)
@pytest.mark.parametrize("shape", [(1, 7), (5, 1), (1, 1), ()])
def test_a_broadcast_divisor_takes_its_sum_rounded_once(dtype, op, floored, shape):
    rng = np.random.default_rng(61)
    for trial in range(6):
        x = (rng.standard_normal((5, 7)) * 40).astype(dtype)
        y = (rng.uniform(0.05, 3.0, shape) * rng.choice([-1, 1], shape)).astype(dtype)
        g = rng.standard_normal((5, 7)).astype(dtype)
        a = mt.tensor(x.tolist(), dtype=dtype, requires_grad=True)
        b = mt.tensor(np.asarray(y).tolist(), dtype=dtype, requires_grad=True)
        op(a, b).backward(mt.tensor(g.tolist(), dtype=dtype))
        got = np.asarray(b.grad.tolist(), dtype=np.float64)
        mt.clear_autograd_graph()
        full = np.broadcast_to(y, x.shape)
        sums = {}
        for index in np.ndindex(*x.shape):
            # The divisor's element this position reads.
            key = tuple(0 if n == 1 else i for i, n in zip(index, shape))
            term = Fraction(float(g[index])) * _quotient(x[index], full[index], floored)
            sums[key] = sums.get(key, 0) - term
        want = np.zeros(np.shape(y))
        for key, total in sums.items():
            want[key] = _nearest(total, dtype)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("op, floored", OPS)
def test_quotients_past_the_floats_whole_numbers(op, floored):
    # Quotients past 2^53, which a float may not hold: the slope is formed
    # from the exact remainder, as minus the incoming gradient times
    # `(x - r) / y`.
    x = np.array([1e300, -3.7e200, 2.0**80 + 2.0**28, 9.0e15], dtype=np.float64)
    y = np.array([3.0], dtype=np.float64)
    g = np.array([0.5, 1.25, -2.0, 3.0], dtype=np.float64)
    a = mt.tensor(x.tolist(), dtype="float64", requires_grad=True)
    b = mt.tensor(y.tolist(), dtype="float64", requires_grad=True)
    op(a, b).backward(mt.tensor(g.tolist(), dtype="float64"))
    total = -sum(
        Fraction(float(gi)) * _quotient(xi, 3.0, floored) for gi, xi in zip(g, x)
    )
    assert b.grad.tolist() == [_nearest(total, "float64")]


@pytest.mark.parametrize("op, floored", OPS)
def test_special_divisors_and_dividends(op, floored):
    # A zero divisor or an infinite dividend leaves the remainder NaN and so
    # the slope; an infinite divisor takes no whole quotient but for the
    # floored remainder of a negative dividend, which takes minus one.
    a = mt.tensor([1.0, 2.0, -3.0, float("inf")], dtype="float64", requires_grad=True)
    b = mt.tensor(
        [0.0, float("inf"), float("inf"), 2.0], dtype="float64", requires_grad=True
    )
    op(a, b).sum().backward()
    got = b.grad.tolist()
    assert math.isnan(got[0]) and math.isnan(got[3])
    assert got[1] == 0.0
    assert got[2] == (1.0 if floored else 0.0)


@pytest.mark.parametrize("op, floored", OPS)
def test_an_integer_dividend_beside_a_float_divisor(op, floored):
    a = mt.tensor([10, -10, 7, 1], dtype="int32")
    b = mt.tensor([0.1, 0.1, -0.7, 3.0], dtype="float64", requires_grad=True)
    op(a, b).sum().backward()
    want = [
        -_quotient(x, y, floored)
        for x, y in zip([10, -10, 7, 1], [0.1, 0.1, -0.7, 3.0])
    ]
    assert b.grad.tolist() == [float(w) for w in want]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dividend", ["int32", "int64", "bool"])
@pytest.mark.parametrize("op, floored", OPS)
def test_integer_dividends_beside_a_broadcast_divisor(dtype, dividend, op, floored):
    # Dividends across int32's range and int64's to 2^53, read exactly,
    # their quotients past 2^50 formed from the exact remainder.
    rng = np.random.default_rng(67)
    top = {"int32": 2**31, "int64": 2**53, "bool": 2}[dividend]
    low = 0 if dividend == "bool" else -top
    x = rng.integers(low, top, (5, 7), dtype=np.int64).astype(dividend)
    y = (rng.uniform(0.05, 3.0, (1, 7)) * rng.choice([-1, 1], (1, 7))).astype(dtype)
    g = rng.standard_normal((5, 7)).astype(dtype)
    a = mt.tensor(x.tolist(), dtype=dividend)
    b = mt.tensor(y.tolist(), dtype=dtype, requires_grad=True)
    op(a, b).backward(mt.tensor(g.tolist(), dtype=dtype))
    got = b.grad.tolist()[0]
    for j in range(7):
        terms = (
            Fraction(float(g[i, j])) * _quotient(int(x[i, j]), y[0, j], floored)
            for i in range(5)
        )
        assert got[j] == _nearest(-sum(terms), dtype), j


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bits", [53, 55, 61, 63])
@pytest.mark.parametrize("shape", [(1, 6), (5, 1), (5, 6), (1, 1)])
@pytest.mark.parametrize("op, floored", OPS)
def test_int64_dividends_past_the_floats_are_read_exactly(
    dtype, bits, shape, op, floored
):
    rng = np.random.default_rng([71, bits, *shape])
    x = rng.integers(2 ** (bits - 1), 2**bits, (5, 6), dtype=np.uint64).astype(np.int64)
    # Some small ones among them, whose floats lack nothing.
    x[rng.random(x.shape) < 0.2] = 7
    x = np.where(rng.random(x.shape) < 0.5, x, -x)
    # Divisors that leave quotients on either side of 2^50.
    y = rng.uniform(1.0, 2.0, shape) * 2.0 ** rng.integers(-6, 14, shape)
    y = (y * rng.choice([-1, 1], shape)).astype(dtype)
    g = rng.standard_normal(x.shape).astype(dtype)
    a = mt.tensor(x, dtype="int64")
    b = mt.tensor(y, dtype=dtype, requires_grad=True)
    op(a, b).backward(mt.tensor(g, dtype=dtype))
    got = np.asarray(b.grad.tolist(), dtype=np.float64)
    sums = {}
    for i, j in np.ndindex(*x.shape):
        key = (i % shape[0], j % shape[1])
        term = Fraction(float(g[i, j])) * _quotient(int(x[i, j]), y[key], floored)
        sums[key] = sums.get(key, 0) - term
    for key, total in sums.items():
        assert got[key] == _nearest(total, dtype), key


@pytest.mark.parametrize("op, floored", OPS)
def test_an_int64_dividends_quotient_is_its_own(op, floored):
    # The float nearest each dividend is a multiple of the divisor the
    # dividend itself falls short of, so that its quotient, which a float
    # holds, is not the float's.
    for x in (2**62 - 1, -(2**62) + 1, 2**62 + 513, -(2**62) - 513):
        for y in (1024.0, -1024.0):
            a = mt.tensor(np.array([x], dtype=np.int64), dtype="int64")
            b = mt.tensor([y], dtype="float64", requires_grad=True)
            op(a, b).backward(mt.tensor([1.0], dtype="float64"))
            assert b.grad.tolist() == [-float(_quotient(x, y, floored))], (x, y)


@pytest.mark.parametrize("op, floored", OPS)
def test_a_finite_term_past_the_floats_beside_an_infinity(op, floored):
    # 1e300 / 1e-20 is past the floats, and finite: it does not turn the
    # infinity beside it into NaN.
    a = mt.tensor([7.0, 1e300], dtype="float64")
    b = mt.tensor([1e-20], dtype="float64", requires_grad=True)
    op(a, b).backward(mt.tensor([float("inf"), -1.0], dtype="float64"))
    assert b.grad.tolist() == [-math.inf]
