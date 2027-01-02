# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`vecdot` is the float nearest the exact dot product whichever axis it runs
along and however its operands broadcast.

Only operands of one shape along the last axis, or a shared vector, were
contracted in one pass. Every other shape multiplied the operands, each product
rounded, and summed what came out: a third of ordinary float64 dots were not the
nearest float, products past the range that cancel gave NaN, and int32 operands
answered in int64 where the same dot along the last axis answers in int32.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

MAX = 1.7976931348623157e308

# The operands' shapes and the axis, of which the first three were exact before.
SHAPES = [
    ((3, 5), (3, 5), -1),
    ((3, 5), (5,), -1),
    ((5,), (3, 5), 1),
    ((3, 5), (3, 5), 0),
    ((3, 5), (5,), 0),
    ((3, 5), (1,), -1),
    ((3, 5), (), -1),
    ((3, 5), (), 0),
    ((3, 5), (3, 1), 1),
    ((3, 5), (3, 1), 0),
    ((3, 5), (1, 5), -1),
    ((1, 5), (3, 5), 0),
    ((3, 1), (1, 5), 0),
    ((3, 1), (1, 5), 1),
    ((2, 3, 4), (3, 4), 1),
    ((2, 1, 4), (3, 1), 0),
    ((2, 1, 4), (3, 1), 2),
    ((4,), (1,), 0),
    ((1,), (4,), 0),
]
NAMES = [f"{a}.{b} along {dim}" for a, b, dim in SHAPES]


def nearest(value: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

    if dtype == "float64":
        try:
            return float(value)
        except OverflowError:
            return float("inf") if value > 0 else float("-inf")
    if value == 0:
        return 0.0
    size = abs(value)
    exponent = max(
        size.numerator.bit_length() - size.denominator.bit_length() - 24, -149
    )
    while size / Fraction(2) ** exponent >= 2**24:
        exponent += 1
    while exponent > -149 and size / Fraction(2) ** exponent < 2**23:
        exponent -= 1
    whole = round(size / Fraction(2) ** exponent)
    return float(whole * Fraction(2) ** exponent) * (1 if value > 0 else -1)


def exact(array: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda v: Fraction(float(v)), otypes=[object])(array)


def draw(rng, shape, dtype):
    values = rng.normal(size=shape) * 2.0 ** rng.integers(-20, 21, size=shape)
    return np.asarray(values, dtype=dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(("first", "second", "dim"), SHAPES, ids=NAMES)
def test_every_shape_and_axis_rounds_once(first, second, dim, dtype):
    rng = np.random.default_rng(421)
    for _ in range(8):
        a, b = draw(rng, first, dtype), draw(rng, second, dtype)
        got = mt.vecdot(mt.tensor(a, dtype=dtype), mt.tensor(b, dtype=dtype), dim)
        products = np.asarray(exact(a) * exact(b), dtype=object)
        want = np.asarray(products.sum(axis=dim), dtype=object)
        assert got.dtype == dtype
        assert tuple(got.shape) == want.shape
        nearest_sums = np.array(
            [nearest(value, dtype) for value in want.reshape(-1)], dtype=dtype
        )
        np.testing.assert_array_equal(
            got.numpy().reshape(-1), nearest_sums, strict=True
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(("first", "second", "dim"), SHAPES, ids=NAMES)
def test_each_gradient_rounds_once_over_all_it_was_read_at(first, second, dim, dtype):
    rng = np.random.default_rng(431)
    a, b = draw(rng, first, dtype), draw(rng, second, dtype)
    left = mt.tensor(a, dtype=dtype, requires_grad=True)
    right = mt.tensor(b, dtype=dtype, requires_grad=True)
    out = mt.vecdot(left, right, dim)
    flow = draw(rng, tuple(out.shape), dtype)
    out.backward(mt.tensor(flow, dtype=dtype))

    read = np.broadcast_shapes(a.shape, b.shape)
    axis = dim % len(read)
    spread = np.broadcast_to(np.expand_dims(exact(flow), axis), read)
    for tensor, own, other in ((left, a, b), (right, b, a)):
        terms = spread * np.broadcast_to(exact(other), read)
        extra = len(read) - own.ndim
        over = tuple(
            k for k in range(len(read)) if k < extra or own.shape[k - extra] == 1
        )
        want = np.asarray(terms.sum(axis=over), dtype=object)
        nearest_sums = np.array(
            [nearest(value, dtype) for value in want.reshape(-1)], dtype=dtype
        )
        assert tuple(tensor.grad.shape) == own.shape
        np.testing.assert_array_equal(
            tensor.grad.numpy().reshape(-1), nearest_sums, strict=True
        )


def test_products_past_the_range_that_cancel_leave_their_sum():
    row = mt.tensor([MAX, MAX, -MAX, -MAX, 1.0], dtype="float64")
    assert mt.vecdot(row, mt.tensor([3.0], dtype="float64")).item() == 3.0
    # Past the range for good, and so its infinity.
    assert mt.vecdot(row[:2], mt.tensor([3.0], dtype="float64")).item() == float("inf")
    columns = mt.tensor([[MAX, -MAX], [-MAX, MAX], [1.0, 2.0]], dtype="float64")
    scale = mt.tensor([[2.0], [2.0], [5.0]], dtype="float64")
    assert mt.vecdot(columns, scale, 0).tolist() == [5.0, 10.0]


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_integers_keep_their_dtype_and_wrap_in_it(dtype):
    top = np.iinfo(dtype).max
    rows = np.array([[top, 1, 2], [3, top, 5]], dtype=dtype)
    for other, dim in (
        (rows[::-1].copy(), -1),
        (rows[::-1].copy(), 0),
        (np.array([7], dtype=dtype), -1),
        (np.array([[2], [3]], dtype=dtype), 0),
        (np.array([[2], [3]], dtype=dtype), 1),
    ):
        got = mt.vecdot(mt.tensor(rows), mt.tensor(other), dim)
        with np.errstate(over="ignore"):
            want = (rows * other).sum(axis=dim, dtype=dtype)
        assert got.dtype == dtype
        np.testing.assert_array_equal(got.numpy(), want, strict=True)


def test_booleans_are_counted_where_both_are_true():
    rows = np.array([[True, False, True], [True, True, True]])
    for other, dim in ((rows, -1), (rows, 0), (np.array([True]), 1)):
        got = mt.vecdot(mt.tensor(rows), mt.tensor(other), dim)
        assert got.dtype == "int64"
        np.testing.assert_array_equal(got.numpy(), (rows & other).sum(axis=dim))


def test_an_empty_run_sums_to_zero_and_an_empty_batch_to_nothing():
    for first, second, dim, want in (
        ((3, 0), (3, 0), -1, [0.0] * 3),
        ((3, 0), (1,), -1, [0.0] * 3),
        ((3, 0), (1,), 0, []),
        ((0, 3), (3,), 0, [0.0] * 3),
        ((0, 3), (), 0, [0.0] * 3),
        ((0, 3), (), 1, []),
    ):
        left = mt.zeros(first, requires_grad=True)
        right = mt.ones(second, requires_grad=True)
        out = mt.vecdot(left, right, dim)
        assert out.tolist() == want
        out.sum().backward()
        assert tuple(left.grad.shape) == first
        assert tuple(right.grad.shape) == second
        assert not np.any(right.grad.numpy())


def test_operands_that_do_not_broadcast_are_refused():
    with pytest.raises(ValueError, match="do not broadcast"):
        mt.vecdot(mt.zeros((3, 4)), mt.zeros((3, 5)))
    with pytest.raises(ValueError, match="at least one dimension"):
        mt.vecdot(mt.zeros(()), mt.zeros(()))
    with pytest.raises(IndexError):
        mt.vecdot(mt.zeros((3, 4)), mt.zeros((3, 4)), 2)
