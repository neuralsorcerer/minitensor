# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`alpha * (A @ B) + beta * C` is rounded once whatever broadcasts in it, and so
is each gradient.

A dense layer added a bias of one value per output feature before its one
rounding, and a bias of any other shape or of the other float dtype after it: one
entry in ten was not the float nearest its exact value. `addmm` cast its three
operands to one width first, so that a float32's gradient was rounded to float64
and then again, and composed the product, the scalings and the sum where `input`
had rows or columns that the product has one of.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F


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
    values = [Fraction(float(v)) for v in np.asarray(array).reshape(-1)]
    return np.array(values + [None], dtype=object)[:-1].reshape(np.shape(array))


def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`a @ b` of matrices of fractions, their batch axes broadcast."""

    return np.asarray((a[..., :, :, None] * b[..., None, :, :]).sum(axis=-2))


def gathered(terms: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """`terms` summed over the axes an operand of `shape` was broadcast along."""

    extra = terms.ndim - len(shape)
    for axis in reversed(range(terms.ndim)):
        if axis < extra or shape[axis - extra] == 1 != terms.shape[axis]:
            terms = np.asarray(terms.sum(axis=axis), dtype=object)
    return terms.reshape(shape)


def draw(rng, shape, dtype):
    """Values of several sizes and few bits, whose sums often lie halfway between
    two float32s."""

    bits = rng.integers(-4095, 4096, size=shape)
    return (bits * 2.0 ** rng.integers(-16, 9, size=shape)).astype(dtype)


def check(a, b, c, flow, scales, got, grads):
    """`got` and the three `grads` against the definition."""

    alpha, beta = (Fraction(scale) for scale in scales)
    dtype = str(got.dtype)
    left, right, added, flows = (exact(v) for v in (a, b, c, flow))
    shape = tuple(got.shape)
    want = alpha * product(left, right) + beta * added
    assert want.shape == shape
    # An operand's rows and columns may be read more than once as well.
    row, column = flows[..., :, None, :], flows[..., None, :, :]
    of_left = alpha * (row * right[..., None, :, :]).sum(axis=-1)
    of_right = alpha * (left[..., :, :, None] * np.swapaxes(column, -2, -3)).sum(
        axis=-3
    )
    for tensor, terms, operand in (
        (got, want, None),
        (grads[0], gathered(np.asarray(of_left), np.shape(a)), a),
        (grads[1], gathered(np.asarray(of_right), np.shape(b)), b),
        (grads[2], gathered(np.asarray(beta * flows), np.shape(c)), c),
    ):
        width = dtype if operand is None else str(operand.dtype)
        assert str(tensor.dtype) == width
        floats = [nearest(value, width) for value in np.ravel(terms)]
        assert np.ravel(tensor.numpy()).tolist() == floats


WIDTHS = [
    ("float32", "float32"),
    ("float32", "float64"),
    ("float64", "float32"),
    ("float64", "float64"),
]


@pytest.mark.parametrize(("width", "bias_width"), WIDTHS)
@pytest.mark.parametrize(
    ("rows", "features", "bias_shape"),
    [
        ((4, 3), 2, (2,)),
        ((4, 3), 2, (4, 2)),
        ((4, 3), 2, (4, 1)),
        ((4, 3), 2, ()),
        ((5, 4, 3), 2, (5, 1, 2)),
        ((5, 4, 3), 2, (5, 1, 1)),
        ((4, 3), 2, (5, 1, 2)),
        ((1, 3), 2, (6, 2)),
        ((4, 3), 1, (7,)),
        ((2, 1, 3), 1, (3, 5)),
    ],
)
def test_a_dense_layer_with_a_bias_of_any_shape(
    rows, features, bias_shape, width, bias_width
):
    rng = np.random.default_rng(521)
    for _ in range(4):
        x, w = draw(rng, rows, width), draw(rng, (features, 3), width)
        b = draw(rng, bias_shape, bias_width)
        inputs, weight, bias = (
            mt.tensor(v, dtype=str(v.dtype), requires_grad=True) for v in (x, w, b)
        )
        out = F.dense_layer(inputs, weight, bias)
        assert str(out.dtype) == max(width, bias_width)
        flow = draw(rng, tuple(out.shape), str(out.dtype))
        out.backward(mt.tensor(flow, dtype=str(out.dtype)))
        turned = mt.tensor(weight.grad.numpy().T.copy(), dtype=width)
        check(x, w.T, b, flow, (1, 1), out, (inputs.grad, turned, bias.grad))


@pytest.mark.parametrize(("width", "base_width"), WIDTHS)
@pytest.mark.parametrize(
    ("left", "right", "base"),
    [
        ((4, 3), (3, 2), (4, 2)),
        ((4, 3), (3, 2), (1, 2)),
        ((4, 3), (3, 2), ()),
        ((1, 3), (3, 2), (5, 2)),
        ((4, 3), (3, 1), (4, 6)),
        ((1, 3), (3, 1), (2, 5, 4)),
        ((4, 3), (3, 2), (3, 1, 1)),
    ],
)
def test_addmm_with_an_input_of_any_shape(left, right, base, width, base_width):
    rng = np.random.default_rng(523)
    for scales in ((1, 1), (-0.75, 2**24 + 1), (2.5, 0)):
        a, b = draw(rng, left, width), draw(rng, right, width)
        c = draw(rng, base, base_width)
        first, second, added = (
            mt.tensor(v, dtype=str(v.dtype), requires_grad=True) for v in (a, b, c)
        )
        out = mt.addmm(added, first, second, beta=scales[1], alpha=scales[0])
        flow = draw(rng, tuple(out.shape), str(out.dtype))
        out.backward(mt.tensor(flow, dtype=str(out.dtype)))
        check(a, b, c, flow, scales, out, (first.grad, second.grad, added.grad))


def test_a_narrow_matrix_under_a_wide_input_is_rounded_once_at_a_halfway_point():
    """The gradient's float64 is halfway between two float32s, and its exact value
    a hair to either side."""

    step = 2.0**-23
    for hair, want in ((2.0**-90, 1 + step), (-(2.0**-90), 1.0), (0.0, 1.0)):
        matrix = mt.ones((1, 1), dtype="float32", requires_grad=True)
        row = mt.ones((1, 2), dtype="float32")
        base = mt.zeros((1, 2), dtype="float64")
        flow = mt.tensor([[1 + step / 2, hair]], dtype="float64")
        mt.addmm(base, matrix, row).backward(flow)
        assert str(matrix.grad.dtype) == "float32"
        assert matrix.grad.item() == want
        weight = mt.ones((1, 1), dtype="float32", requires_grad=True)
        inputs = mt.ones((2, 1), dtype="float32")
        bias = mt.zeros((1,), dtype="float64")
        F.dense_layer(inputs, weight, bias).backward(flow.reshape(2, 1))
        assert weight.grad.item() == want


def test_a_scale_is_what_arithmetic_makes_of_it():
    a, b = mt.tensor([[1.0, 2.0]]), mt.tensor([[3.0], [5.0]])
    c = mt.tensor([[1.0]])
    tenth = float(np.float32(0.1))
    # A float is read at the tensors' width, and a typed number has its own.
    want = nearest(13 * Fraction(tenth) + 1, "float32")
    for scale in (0.1, np.float32(0.1)):
        out = mt.addmm(c, a, b, alpha=scale)
        assert str(out.dtype) == "float32" and out.item() == want
    out = mt.addmm(c, a, b, alpha=np.float64(0.1))
    assert str(out.dtype) == str((a * np.float64(0.1)).dtype) == "float64"
    assert out.item() == float(13 * Fraction(0.1)) + 1
    # One that asks for a gradient gets it.
    scale = mt.tensor(2.0, requires_grad=True)
    mt.addmm(c, a, b, alpha=scale).sum().backward()
    assert scale.grad.item() == 13.0
    # Whole numbers stay whole, and floats scale them as they do elsewhere.
    whole = [mt.tensor(v) for v in ([[1]], [[1, 2]], [[3], [5]])]
    assert mt.addmm(*whole, beta=3, alpha=2).tolist() == [[29]]
    assert mt.addmm(*whole, beta=3, alpha=2).dtype == whole[0].dtype
    assert mt.addmm(*whole, beta=0.5, alpha=2).tolist() == [[26.5]]


def test_plain_lists_take_the_width_of_what_is_beside_them():
    a = mt.tensor([[1.0]], dtype="float64")
    assert mt.addmm(0.1, a, [[0.3]]).item() == float(Fraction(0.1) + Fraction(0.3))
    assert str(mt.addmm([[0.1]], [[0.3]], a).dtype) == "float64"


def test_shapes_that_do_not_fit_are_refused():
    ones = mt.ones
    with pytest.raises(ValueError):
        mt.addmm(ones((2, 2)), ones((2, 3)), ones((2, 2)))
    with pytest.raises(ValueError):
        mt.addmm(ones((3, 2)), ones((2, 3)), ones((3, 2)))
    with pytest.raises(ValueError, match="2-dimensional"):
        mt.addmm(ones((2, 2)), ones((2,)), ones((2, 2)))
    with pytest.raises(ValueError, match="3-dimensional"):
        mt.baddbmm(ones((2, 2)), ones((2, 2)), ones((2, 2)))
    with pytest.raises(ValueError):
        mt.baddbmm(ones((2, 2)), ones((1, 2, 2)), ones((3, 2, 2)))
    with pytest.raises(TypeError, match="astype"):
        mt.addmm(ones((1, 1)), ones((1, 1)), ones((1, 1), dtype="float64"))
