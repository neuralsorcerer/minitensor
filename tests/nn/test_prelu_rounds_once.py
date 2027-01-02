# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`prelu` and `rrelu` against exact values.

`x` where it is positive and `w x` elsewhere, each element rounded once; the
gradient `g` or `g w` in `x`, and in a weight the sum of `g x` over the
elements it scaled, rounded once. Formed as `relu(x) + w (x - relu(x))`, a
weight's gradient was a sum of rounded terms, a negative zero lost its sign,
an infinite weight made every positive element NaN, and a float32 input
beside a float64 weight could not be differentiated.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")
INF, NAN = math.inf, math.nan


def _nearest(value: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

    if value == 0:
        return 0.0
    digits, least, top = _FORMATS[dtype]
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - digits + 1, least)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** top else float(rounded))


def _same(got, want) -> bool:
    got, want = float(got), float(want)
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _check(got, want):
    got, want = np.ravel(got), np.ravel(want)
    assert got.size == want.size
    for i, (a, b) in enumerate(zip(got, want)):
        assert _same(a, b), (i, float(a).hex(), float(b).hex())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape, channels", [((40, 3), 3), ((4, 3, 5, 2), 3), ((90,), 1)]
)
def test_values_and_slopes_are_the_nearest_floats(dtype, shape, channels):
    rng = np.random.default_rng(41)
    x = rng.standard_normal(shape).astype(dtype)
    x[rng.random(shape) < 0.05] = 0.0
    w = rng.uniform(-0.5, 1.5, channels).astype(dtype)
    g = rng.standard_normal(shape).astype(dtype)
    xi = mt.Tensor(x, dtype=dtype, requires_grad=True)
    wi = mt.Tensor(w, dtype=dtype, requires_grad=True)
    out = F.prelu(xi, wi)
    assert out.dtype == dtype
    out.backward(mt.Tensor(g, dtype=dtype))
    lined = (1, channels) + (1,) * (len(shape) - 2) if len(shape) > 1 else (1,)
    spread = np.broadcast_to(w.reshape(lined), shape)
    # A product of two floats of one dtype is rounded once as it stands.
    _check(out.numpy(), np.where(x > 0, x, spread * x))
    _check(xi.grad.numpy(), np.where(x > 0, g, spread * g))
    channel = np.broadcast_to(np.arange(channels).reshape(lined), shape)
    for k in range(channels):
        scaled = [
            Fraction(float(a)) * Fraction(float(b))
            for a, b in zip(x[(channel == k) & (x <= 0)], g[(channel == k) & (x <= 0)])
        ]
        assert _same(wi.grad.numpy()[k], _nearest(sum(scaled), dtype)), k


@pytest.mark.parametrize("dtype", DTYPES)
def test_zeros_infinities_and_nan(dtype):
    x = np.array([-INF, INF, NAN, -0.0, 0.0, -2.0, 2.0])
    for w in (0.25, 0.0, -0.5, INF, -INF, NAN):
        xi = mt.Tensor(x, dtype=dtype, requires_grad=True)
        out = F.prelu(xi, mt.Tensor([w], dtype=dtype))
        with np.errstate(invalid="ignore"):
            _check(out.numpy(), np.where(x > 0, x, w * x))
        out.backward(mt.Tensor(np.ones(x.size), dtype=dtype))
        _check(xi.grad.numpy(), np.where(x > 0, 1.0, w))
        if math.isfinite(w):
            # One rectifier under two names, its zeros' signs included.
            xj = mt.Tensor(x, dtype=dtype, requires_grad=True)
            fixed = F.leaky_relu(xj, w)
            _check(out.numpy(), fixed.numpy())
            fixed.backward(mt.Tensor(np.ones(x.size), dtype=dtype))
            _check(xi.grad.numpy(), xj.grad.numpy())


@pytest.mark.parametrize("dtype", DTYPES)
def test_an_infinite_incoming_gradient(dtype):
    x = mt.Tensor([-2.0, 0.0, 2.0], dtype=dtype, requires_grad=True)
    w = mt.Tensor([0.25], dtype=dtype, requires_grad=True)
    F.prelu(x, w).backward(mt.Tensor([INF, 1.0, INF], dtype=dtype))
    _check(x.grad.numpy(), [INF, 0.25, INF])
    # The positive elements take no part in the weight's gradient.
    _check(w.grad.numpy(), [-INF])


@pytest.mark.parametrize(
    "x_dtype, w_dtype, result",
    [
        ("int32", "float32", "float32"),
        ("int64", "float32", "float32"),
        ("int64", "float64", "float64"),
        ("float32", "int32", "float32"),
        ("float32", "float64", "float64"),
        ("float64", "float32", "float64"),
    ],
)
def test_operands_of_two_dtypes(x_dtype, w_dtype, result):
    x = np.array([-3, 0, 2, -1, 5, -7])
    w = np.array([2]) if w_dtype == "int32" else np.array([0.1]).astype(w_dtype)
    leaves = {}
    for name, values, dtype in (("x", x, x_dtype), ("w", w, w_dtype)):
        real = dtype.startswith("float")
        leaves[name] = mt.Tensor(values, dtype=dtype, requires_grad=real)
    out = F.prelu(leaves["x"], leaves["w"])
    assert out.dtype == result
    slope = Fraction(float(w[0]))
    want = [_nearest(v * (1 if v > 0 else slope), result) for v in map(int, x)]
    _check(out.numpy(), [-0.0 if v == 0 and w[0] < 0 else a for v, a in zip(x, want)])
    g = np.arange(1.0, 7.0) / 7
    out.backward(mt.Tensor(g, dtype=result))
    flows = [Fraction(float(v)) for v in g.astype(result)]
    if x_dtype.startswith("float"):
        assert leaves["x"].grad.dtype == x_dtype
        want = [f * (1 if v > 0 else slope) for f, v in zip(flows, x)]
        _check(leaves["x"].grad.numpy(), [_nearest(v, x_dtype) for v in want])
    if w_dtype.startswith("float"):
        assert leaves["w"].grad.dtype == w_dtype
        dot = sum(f * int(v) for f, v in zip(flows, x) if v <= 0)
        _check(leaves["w"].grad.numpy(), [_nearest(dot, w_dtype)])


def test_an_int64_input_past_two_to_the_53_is_read_exactly():
    x = np.array([-(2**53) - 1, -(2**60) - 3, 2**53 + 1, 5])
    w = mt.Tensor([0.75], dtype="float64", requires_grad=True)
    out = F.prelu(mt.Tensor(x, dtype="int64"), w)
    slope = Fraction(3, 4)
    want = [_nearest(Fraction(int(v)) * (1 if v > 0 else slope), "float64") for v in x]
    _check(out.numpy(), want)
    g = np.array([1.0, 2.0**-7, 3.0, 4.0])
    out.backward(mt.Tensor(g, dtype="float64"))
    dot = sum(Fraction(float(a)) * int(v) for a, v in zip(g, x) if v <= 0)
    _check(w.grad.numpy(), [_nearest(dot, "float64")])


def test_a_weight_that_is_a_number_is_read_at_the_input_s_width():
    x = mt.Tensor([-3.0, 2.0], dtype="float32")
    out = F.prelu(x, 0.1)
    assert out.dtype == "float32"
    _check(out.numpy(), [np.float32(0.1) * np.float32(-3.0), 2.0])


def test_booleans():
    # An input of them is refused; as a weight they are 0 and 1, as in any
    # other product.
    flags, numbers = mt.tensor([True, False]), mt.tensor([1.0, -1.0])
    for call in (
        lambda: F.prelu(flags, numbers),
        lambda: F.rrelu(flags),
        lambda: F.rrelu(flags, training=False),
    ):
        with pytest.raises(ValueError, match="takes a tensor of numbers"):
            call()
    _check(F.prelu(numbers, mt.tensor([True])).numpy(), [1.0, -1.0])
    _check(F.prelu(numbers, mt.tensor([False])).numpy(), [1.0, -0.0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_rrelu_is_prelu_with_the_slopes_it_drew(dtype):
    mt.manual_seed(43)
    rng = np.random.default_rng(43)
    x = rng.standard_normal(500).astype(dtype)
    g = rng.standard_normal(500).astype(dtype)
    xi = mt.Tensor(x, dtype=dtype, requires_grad=True)
    out = F.rrelu(xi, 0.125, 0.375)
    out.backward(mt.Tensor(np.ones(500), dtype=dtype))
    drawn = xi.grad.numpy()
    assert np.all(drawn[x > 0] == 1)
    assert np.all((drawn[x <= 0] >= 0.125) & (drawn[x <= 0] <= 0.375))
    _check(out.numpy(), np.where(x > 0, x, drawn * x))
    # In evaluation it is the rectifier of the middle slope, whose slope at
    # `g` is one product.
    xj = mt.Tensor(x, dtype=dtype, requires_grad=True)
    F.rrelu(xj, 0.125, 0.375, training=False).backward(mt.Tensor(g, dtype=dtype))
    _check(xj.grad.numpy(), np.where(x > 0, g, np.asarray(0.25, dtype) * g))


@pytest.mark.parametrize(
    "x_dtype, result", [("int32", "float32"), ("int64", "float64")]
)
def test_rrelu_of_integers_has_one_dtype_in_training_and_evaluation(x_dtype, result):
    x = mt.Tensor([-2, 0, 3], dtype=x_dtype)
    assert F.rrelu(x).dtype == F.rrelu(x, training=False).dtype == result
