# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""The gradient of a matrix that `matmul` shares over batch axes, against exact sums.

Such a matrix was copied for every batch and its gradient summed back over the
copies, each batch's product rounded before the sum rounded again: three in ten
entries were not the float nearest their exact value, and products past the
range that cancel between two batches gave NaN. It is one product of every
batch's rows at once.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

MAX = 1.7976931348623157e308

# The operands' shapes: a matrix beside a batch, batch axes of one, two axes of
# which each operand has one, and vectors, which stand for matrices of one row
# or column.
SHAPES = [
    ((2, 3), (4, 3, 2)),
    ((4, 2, 3), (3, 2)),
    ((1, 2, 3), (4, 3, 2)),
    ((5, 2, 3), (1, 3, 2)),
    ((2, 3), (2, 2, 3, 2)),
    ((3, 1, 2, 3), (2, 3, 2)),
    ((2, 1, 2, 3), (1, 3, 3, 2)),
    ((3,), (4, 3, 2)),
    ((4, 2, 3), (3,)),
    ((2, 1, 2, 3), (3,)),
]


def nearest(value: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

    if dtype == "float64" or value == 0:
        return float(value)
    size = abs(value)
    exponent = size.numerator.bit_length() - size.denominator.bit_length() - 25
    while size >= 2 ** Fraction(exponent + 24):
        exponent += 1
    exponent = max(exponent, -149)
    return float(round(value / Fraction(2) ** exponent) * Fraction(2) ** exponent)


def exact(array: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda v: Fraction(float(v)), otypes=[object])(array)


def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`a @ b` of matrices of fractions, their batch axes broadcast."""

    terms = a[..., :, :, None] * b[..., None, :, :]
    return np.asarray(terms.sum(axis=-2), dtype=object)


def gathered(terms: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """`terms` summed over the axes along which an operand of `shape` was read
    more than once."""

    extra = terms.ndim - len(shape)
    over = tuple(
        axis
        for axis in range(terms.ndim)
        if axis < extra or shape[axis - extra] == 1 != terms.shape[axis]
    )
    return np.asarray(terms.sum(axis=over, keepdims=False), dtype=object)


def draw(rng, shape, dtype):
    values = rng.normal(size=shape) * 2.0 ** rng.integers(-12, 13, size=shape)
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("first", "second"), SHAPES, ids=[f"{a} @ {b}" for a, b in SHAPES]
)
def test_values_and_both_gradients_are_the_nearest_floats(first, second, dtype):
    rng = np.random.default_rng(503)
    for _ in range(6):
        a, b = draw(rng, first, dtype), draw(rng, second, dtype)
        left = mt.tensor(a, dtype=dtype, requires_grad=True)
        right = mt.tensor(b, dtype=dtype, requires_grad=True)
        out = mt.matmul(left, right)
        flow = draw(rng, tuple(out.shape), dtype)
        out.backward(mt.tensor(flow, dtype=dtype))

        # Vectors as the matrices they stand for.
        rows = exact(a if a.ndim > 1 else a[None, :])
        columns = exact(b if b.ndim > 1 else b[:, None])
        flows = exact(flow)
        flows = flows if a.ndim > 1 else np.expand_dims(flows, -2)
        flows = flows if b.ndim > 1 else np.expand_dims(flows, -1)
        for got, want in (
            (out, product(rows, columns)),
            (left.grad, gathered(product(flows, columns.swapaxes(-1, -2)), rows.shape)),
            (
                right.grad,
                gathered(product(rows.swapaxes(-1, -2), flows), columns.shape),
            ),
        ):
            floats = [nearest(value, dtype) for value in want.reshape(-1)]
            np.testing.assert_array_equal(
                got.numpy().reshape(-1), np.array(floats, dtype=dtype), strict=True
            )
        assert left.grad.shape == left.shape
        assert right.grad.shape == right.shape


def test_products_past_the_range_that_cancel_between_batches():
    shared = mt.ones((1, 1), dtype="float64", requires_grad=True)
    batch = mt.tensor([[[3.0]], [[2.0]], [[1.0]]], dtype="float64")
    flow = mt.tensor([[[MAX]], [[-MAX]], [[-MAX]]], dtype="float64")
    mt.matmul(shared, batch).backward(flow)
    assert shared.grad.item() == 0.0
    shared.zero_grad()
    flow = mt.tensor([[[MAX]], [[-MAX]], [[-MAX / 2]]], dtype="float64")
    mt.matmul(shared, batch).backward(flow)
    assert shared.grad.item() == MAX / 2


def test_a_matrix_shared_over_no_batch_at_all_has_a_zero_gradient():
    for dtype in ("float32", "float64"):
        shared = mt.ones((2, 3), dtype=dtype, requires_grad=True)
        none = mt.zeros((0, 3, 4), dtype=dtype, requires_grad=True)
        out = mt.matmul(shared, none)
        assert tuple(out.shape) == (0, 2, 4)
        out.sum().backward()
        assert shared.grad.tolist() == [[0.0] * 3] * 2
        assert tuple(none.grad.shape) == (0, 3, 4)


def test_the_functions_that_take_it_over_batches():
    """`matvec` and `vecmat` are `matmul` with a vector's axis added."""

    rng = np.random.default_rng(509)
    matrix, vectors = rng.normal(size=(2, 3)), rng.normal(size=(5, 3))
    flow = rng.normal(size=(5, 2))
    want = gathered(exact(flow)[..., :, None] * exact(vectors)[..., None, :], (2, 3))
    floats = [[float(value) for value in row] for row in want]
    shared = mt.tensor(matrix, dtype="float64", requires_grad=True)
    mt.matvec(shared, mt.tensor(vectors, dtype="float64")).backward(
        mt.tensor(flow, dtype="float64")
    )
    assert shared.grad.tolist() == floats
    turned = mt.tensor(matrix.T.copy(), dtype="float64", requires_grad=True)
    mt.vecmat(mt.tensor(vectors, dtype="float64"), turned).backward(
        mt.tensor(flow, dtype="float64")
    )
    assert turned.grad.tolist() == np.array(floats).T.tolist()
