# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gradients where a float32 meets a float64.

What such an operation answers is a float64, and so is the gradient that comes
back to it; the float32's own is a float32, the one nearest its exact value.
It came back as the float64 it was taken in, which an optimizer refused or
panicked on, and every operation before the one where the two met -- `exp(x)`
in `exp(x) * w` -- raised a mismatch of dtypes instead of passing it on.

Narrowing the float64 gradient would round twice. Where it lies halfway between
two float32s, what it rounded away says which of them is the nearest: such
values are built here, beside ordinary ones.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

WIDTHS = [("float32", "float64"), ("float64", "float32")]


def _tensor(values, dtype, requires_grad=False):
    return mt.Tensor(
        np.asarray(values, dtype=dtype), dtype=dtype, requires_grad=requires_grad
    )


def _float32(value: Fraction) -> float:
    """The float32 nearest `value`, ties to even."""

    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 23, -149)
    return sign * float(round(magnitude / unit) * unit)


# Every operation of two tensors with a gradient in each, but for the matrix
# products and convolutions, which refuse two widths.
OPERATIONS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "scaled add": lambda a, b: mt.add(a, b, alpha=0.3),
    "scaled sub": lambda a, b: mt.sub(a, b, alpha=3),
    "pow": mt.pow,
    "fmod": mt.fmod,
    "remainder": mt.remainder,
    "maximum": mt.maximum,
    "minimum": mt.minimum,
    "fmax": mt.fmax,
    "fmin": mt.fmin,
    "hypot": mt.hypot,
    "atan2": mt.atan2,
    "logaddexp": mt.logaddexp,
    "logaddexp2": mt.logaddexp2,
    "copysign": mt.copysign,
    "xlogy": mt.xlogy,
    "where": lambda a, b: mt.where(a < 1.0, a, b),
    "cat": lambda a, b: mt.cat([a, b], 0),
    "stack": lambda a, b: mt.stack([a, b], 1),
    "lerp": lambda a, b: mt.lerp(a, b, 0.25),
    "vecdot": mt.vecdot,
    "dot": lambda a, b: mt.dot(a.reshape(-1), b.reshape(-1)),
    "outer": lambda a, b: mt.outer(a.reshape(-1), b.reshape(-1)),
    "kron": mt.kron,
    "cosine_similarity": lambda a, b: mt.cosine_similarity(a, b, 1),
    "pairwise_distance": mt.pairwise_distance,
    "dist": mt.dist,
    "cdist": mt.cdist,
    "prelu": lambda a, b: F.prelu(-a, b[0]),
    "mse_loss": F.mse_loss,
    "l1_loss": F.l1_loss,
    "smooth_l1_loss": F.smooth_l1_loss,
    "huber_loss": F.huber_loss,
    "log_cosh_loss": F.log_cosh_loss,
    "poisson_nll_loss": F.poisson_nll_loss,
    "binary_cross_entropy": lambda a, b: F.binary_cross_entropy(a / 2.0, b / 2.0),
    "binary_cross_entropy_with_logits": F.binary_cross_entropy_with_logits,
    "kl_div": F.kl_div,
    "cross_entropy": F.cross_entropy,
    "focal_loss": F.focal_loss,
    "margin_ranking_loss": lambda a, b: F.margin_ranking_loss(
        a, b, [[1, -1, 1, -1]] * 3
    ),
    "cosine_embedding_loss": lambda a, b: F.cosine_embedding_loss(a, b, [1, -1, 1]),
}


def _operands(seed, shapes=((3, 4), (3, 4))):
    rng = np.random.default_rng(seed)
    return [rng.uniform(0.1, 1.9, shape).astype(np.float32) for shape in shapes]


@pytest.mark.parametrize("dtypes", WIDTHS, ids="-".join)
@pytest.mark.parametrize("name", OPERATIONS)
def test_each_operand_takes_the_gradient_of_its_own_dtype(name, dtypes):
    values = _operands(len(name))
    flow = np.random.default_rng(7).standard_normal(64)
    taken = {}
    for widths in (dtypes, ("float64", "float64")):
        leaves = [_tensor(v, w, True) for v, w in zip(values, widths)]
        out = OPERATIONS[name](*leaves)
        assert out.dtype == "float64"
        shape = tuple(out.shape)
        out.backward(_tensor(np.resize(flow, shape), "float64"))
        for leaf, width in zip(leaves, widths):
            assert leaf.grad.dtype == width
            assert leaf.grad.shape == leaf.shape
        taken[widths] = [leaf.grad.numpy() for leaf in leaves]
    # The values are floats of either width, so the gradients of the two runs
    # are one number, rounded to each operand's dtype.
    for grad, wide, width in zip(*taken.values(), dtypes):
        np.testing.assert_array_equal(grad, wide.astype(width))


@pytest.mark.parametrize("dtypes", WIDTHS, ids="-".join)
@pytest.mark.parametrize("shapes", [((3, 1), (1, 4)), ((4,), (3, 4)), ((), (3, 4))])
@pytest.mark.parametrize(
    "name",
    ["add", "sub", "mul", "div", "pow", "hypot", "atan2", "logaddexp", "maximum"],
)
def test_a_broadcast_operand_sums_its_terms_before_the_rounding(name, shapes, dtypes):
    values = _operands(11, shapes)
    flow = np.random.default_rng(13).standard_normal((3, 4))
    taken = {}
    for widths in (dtypes, ("float64", "float64")):
        leaves = [_tensor(v, w, True) for v, w in zip(values, widths)]
        OPERATIONS[name](*leaves).backward(_tensor(flow, "float64"))
        assert [leaf.grad.dtype for leaf in leaves] == list(widths)
        taken[widths] = [leaf.grad.numpy() for leaf in leaves]
    for grad, wide, width in zip(*taken.values(), dtypes):
        np.testing.assert_array_equal(grad, wide.astype(width))


# --- halfway between two float32s ---------------------------------------------

HALF = 2.0**-24  # half the step from one to the float32 above it
ONE_UP = 1 + 2.0**-23
# Each pair's product as a float64 is `1 + 2^-24` or `1 + 3 2^-24`, which goes
# to one and to `1 + 2^-22`; the exact products lie above the first and below
# the second, and `1 + 2^-23` is the nearest float32 to both.
FACTORS = [
    (1 + HALF + 2.0**-52, 1 - 2.0**-53),
    ((1 + 3 * HALF) * (1 + 2.0**-27), 1 - 2.0**-27),
]


def test_the_factors_are_the_case_they_are_meant_to_be():
    for g, x in FACTORS:
        exact = Fraction(g) * Fraction(x)
        assert _float32(exact) == ONE_UP != float(np.float32(g * x))


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("read", ["once", "twice"])
def test_a_product_halfway_between_two_float32s(read, swapped):
    flows, factors = (np.array(column) for column in zip(*FACTORS))
    if read == "twice":
        # A second row, of which each element adds nothing.
        flows, factors = np.stack([flows, [0.0, 0.0]]), np.stack([factors] * 2)
    x = _tensor([3.0, 5.0], "float32", True)
    w = _tensor(factors, "float64")
    (w * x if swapped else x * w).backward(_tensor(flows, "float64"))
    assert x.grad.dtype == "float32"
    assert x.grad.tolist() == [ONE_UP, ONE_UP]


def test_a_quotient_halfway_between_two_float32s():
    # `(1 + 2^-24) y + 2^-76` over `y`: a hair above the halfway point, which
    # is what its float64 is.
    nudge = 2.0**-27
    y = 1.5 + nudge / 2 - 2.0**-52
    g = 1.5 + 1.5 * HALF + nudge / 2
    assert g / y == 1 + HALF and _float32(Fraction(g) / Fraction(y)) == ONE_UP
    x = _tensor([3.0], "float32", True)
    (x / _tensor([y], "float64")).backward(_tensor([g], "float64"))
    assert x.grad.tolist() == [ONE_UP]
    # And as a divisor, whose slope is `-g x / y²`: here `y` is one.
    divisor = _tensor([1.0, 1.0], "float32", True)
    flows, numerators = (_tensor(column, "float64") for column in zip(*FACTORS))
    (numerators / divisor).backward(flows)
    assert divisor.grad.tolist() == [-ONE_UP, -ONE_UP]


# Functions of a float32 `x` and a float64 `w` below it that pass the gradient
# on to `x` as it comes.
PASSED_ON = {
    "add": lambda x, w: x + w,
    "add from the right": lambda x, w: w + x,
    "sub": lambda x, w: x - w,
    "np.add": lambda x, w: np.add(x, w),
    "np.subtract": lambda x, w: np.subtract(x, w),
    "maximum": lambda x, w: x.maximum(w),
    "np.maximum": lambda x, w: np.maximum(w, x),
    "minimum": lambda x, w: mt.minimum(-w, -x) * -1.0,
    "fmax": lambda x, w: mt.fmax(w, x),
    "nextafter": lambda x, w: x.nextafter(w),
    "where": lambda x, w: mt.where(mt.Tensor([True] * 3), x, w),
    "where, method": lambda x, w: x.where(mt.Tensor([True] * 3), w),
    "masked_fill": lambda x, w: x.masked_fill(mt.Tensor([False] * 3), w[0]),
    "masked_fill's value": lambda x, w: w.masked_fill(mt.Tensor([True] * 3), x),
}


@pytest.mark.parametrize("name", PASSED_ON)
@pytest.mark.parametrize(
    "last, want", [(2.0**-96, ONE_UP), (-(2.0**-96), 1.0), (0.0, 1.0)]
)
def test_a_sum_halfway_between_two_float32s(name, last, want):
    # The float64 of each sum is `1 + 2^-24`.
    flow = _tensor([1.0, HALF, last], "float64")
    x = _tensor(4.0, "float32", True)
    out = PASSED_ON[name](x, _tensor([1.0, 2.0, 3.0], "float64"))
    assert out.dtype == "float64"
    out.backward(flow)
    assert x.grad.dtype == "float32"
    assert x.grad.item() == want


def test_a_dot_product_passes_on_a_factor_of_its_own_dtype():
    flow = _tensor([1.0, HALF, 2.0**-96], "float64")
    x = _tensor([1.0, 2.0, 3.0], "float32", True)
    mt.dot(x, flow).backward(_tensor(1.0, "float64"))
    assert x.grad.tolist() == flow.numpy().astype(np.float32).tolist()


# --- the graph around the meeting ---------------------------------------------

BEFORE = {
    "exp": mt.exp,
    "relu": F.relu,
    "sum": lambda t: t.sum(1, True),
    "softmax": lambda t: F.softmax(t, 1),
    "matmul": lambda t: t @ t.T @ t,
    "dense_layer": lambda t: F.dense_layer(t, mt.ones((4, 4), dtype="float32")),
    "layer_norm": lambda t: F.layer_norm(t, [4]),
    "cumsum": lambda t: t.cumsum(1),
    "sort": lambda t: mt.sort(t, 1)[0],
    "index": lambda t: t[:, [2, 0, 1, 1]],
    "clone": lambda t: t.clone(),
}


@pytest.mark.parametrize("name", BEFORE)
def test_what_comes_before_the_meeting_takes_a_gradient_of_its_dtype(name):
    values, _ = _operands(17)
    x = _tensor(values, "float32", True)
    met = BEFORE[name](x)
    assert met.dtype == "float32"
    w = _tensor(np.random.default_rng(19).standard_normal((3, 4)), "float64")
    (met * w).sum().backward()
    # One step at a time: the gradient the result takes, passed on.
    y = _tensor(met.numpy(), "float32", True)
    (y * w).sum().backward()
    z = _tensor(values, "float32", True)
    BEFORE[name](z).backward(y.grad)
    assert x.grad.dtype == "float32"
    np.testing.assert_array_equal(x.grad.numpy(), z.grad.numpy())


def test_uses_of_a_tensor_at_both_widths_add_up():
    values, narrow = _operands(23)
    wide = np.random.default_rng(29).standard_normal((3, 4))
    x = _tensor(values, "float32", True)
    total = (x * _tensor(wide, "float64")).sum() + (
        x * _tensor(narrow, "float32")
    ).sum()
    assert total.dtype == "float64"
    total.backward()
    assert x.grad.dtype == "float32"
    np.testing.assert_array_equal(x.grad.numpy(), wide.astype(np.float32) + narrow)


@pytest.mark.parametrize(
    "name",
    ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad", "Adadelta", "Adamax", "NAdam"]
    + ["RAdam", "Lion", "Rprop"],
)
def test_a_float32_parameter_learns_from_a_float64_loss(name):
    start, _ = _operands(31)
    target = np.random.default_rng(37).standard_normal((3, 4))
    stepped = []
    for wide in (True, False):
        p = _tensor(start, "float32", True)
        optimizer = getattr(mt.optim, name)([p], lr=0.125)
        if wide:
            (p * _tensor(target, "float64")).sum().backward()
        else:
            p.backward(_tensor(target, "float32"))
        assert p.grad.dtype == "float32"
        optimizer.step()
        assert p.dtype == "float32"
        stepped.append(p.numpy())
    np.testing.assert_array_equal(*stepped)


def test_the_gradient_s_norm_is_clipped_across_the_widths():
    start, _ = _operands(41)
    p, q = _tensor(start, "float32", True), _tensor(start, "float64", True)
    (p * q).sum().backward()
    norm = mt.nn.clip_grad_norm_([p, q], 1.0)
    assert [p.grad.dtype, q.grad.dtype] == ["float32", "float64"]
    assert math.isclose(
        float(norm), math.sqrt(2.0 * float((start.astype(float) ** 2).sum()))
    )
