# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`binary_cross_entropy_with_logits` with a `weight`, against exact values.

The weight multiplied each term after it was rounded, `losses * weight`, and
a sum or a mean was of those products, rounded again: some weighted terms in
four were not the float nearest the exact one. Each weighted term, each sum
and mean, and each gradient -- in the logit, the target and the weight, over
every term a broadcast weight scales -- is now the float nearest its exact
value, `pos_weight` beside it or not, at the wider float of the logit and the
target, where both weights are read too, and each gradient in the dtype of what it
is for.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

    value = Fraction(value)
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


def _softplus(z: Fraction) -> Fraction:
    """`log(1 + e^z)` to the context's precision."""

    exact = Decimal(z.numerator) / Decimal(z.denominator)
    if exact > 0:
        # `z + log(1 + e^-z)`, which keeps its digits far out.
        return z + Fraction((1 + (-exact).exp()).ln())
    return Fraction((1 + exact.exp()).ln())


def _sigmoid(z: Fraction) -> Fraction:
    exact = Decimal(z.numerator) / Decimal(z.denominator)
    return Fraction(1 / (1 + (-exact).exp()))


def _term(x, t, w) -> Fraction:
    x, t, w = Fraction(x), Fraction(t), Fraction(w)
    return (1 - t) * x + (1 + (w - 1) * t) * _softplus(-x)


def _slopes(x, t, w):
    """The term's slopes in the logit and in the target."""

    x, t, w = Fraction(x), Fraction(t), Fraction(w)
    by_x = (1 - t) * _sigmoid(x) - w * t * _sigmoid(-x)
    by_t = -x + (w - 1) * _softplus(-x)
    return by_x, by_t


def _check(x, t, v, reduction, dtypes, pos_weight=None, grad=None):
    """The loss and its gradients against their exact values, for a logit, a
    target and a weight of `dtypes`, or all of one."""

    if isinstance(dtypes, str):
        dtypes = (dtypes,) * 3
    dtype = "float64" if "float64" in dtypes[:2] else "float32"
    X, T, V = (
        mt.Tensor(a, dtype=d, requires_grad=True) for a, d in zip((x, t, v), dtypes)
    )
    P = None
    if pos_weight is not None:
        P = mt.Tensor(pos_weight, dtype=str(pos_weight.dtype))
        pos_weight = pos_weight.astype(dtype)
    loss = F.binary_cross_entropy_with_logits(
        X, T, pos_weight=P, reduction=reduction, weight=V
    )
    assert loss.dtype == dtype
    v = v.astype(dtype)
    spread = np.broadcast_to(v, x.shape).reshape(-1)
    positive = (
        np.ones(x.size)
        if pos_weight is None
        else np.broadcast_to(pos_weight, x.shape).reshape(-1)
    )
    with decimal.localcontext(prec=60):
        terms = [
            _term(float(a), float(b), float(w))
            for a, b, w in zip(x.reshape(-1), t.reshape(-1), positive)
        ]
        slopes = [
            _slopes(float(a), float(b), float(w))
            for a, b, w in zip(x.reshape(-1), t.reshape(-1), positive)
        ]
    weights = [Fraction(float(w)) for w in spread]
    count = Fraction(x.size if reduction == "mean" else 1)
    if reduction == "none":
        want = [_nearest(term * w, dtype) for term, w in zip(terms, weights)]
        np.testing.assert_array_equal(loss.numpy().astype(np.float64).reshape(-1), want)
        flows = [Fraction(float(g)) for g in np.asarray(grad, dtype=dtype).reshape(-1)]
        loss.backward(mt.Tensor(np.asarray(grad, dtype=dtype), dtype=dtype))
    else:
        total = sum((term * w for term, w in zip(terms, weights)), Fraction(0)) / count
        assert float(loss.item()) == _nearest(total, dtype)
        flows = [Fraction(1)] * x.size
        loss.backward()
    shares = [f * w / count for f, w in zip(flows, weights)]
    assert (X.grad.dtype, T.grad.dtype, V.grad.dtype) == tuple(dtypes)
    want_x = [_nearest(s * by_x, dtypes[0]) for s, (by_x, _) in zip(shares, slopes)]
    want_t = [_nearest(s * by_t, dtypes[1]) for s, (_, by_t) in zip(shares, slopes)]
    np.testing.assert_array_equal(X.grad.numpy().astype(np.float64).reshape(-1), want_x)
    np.testing.assert_array_equal(T.grad.numpy().astype(np.float64).reshape(-1), want_t)
    # The weight's: each value's terms, times their incoming gradients.
    by_v = np.zeros(v.size, dtype=object)
    by_v[...] = Fraction(0)
    index = np.broadcast_to(np.arange(v.size).reshape(v.shape), x.shape).reshape(-1)
    for i, at in enumerate(index):
        by_v[at] += terms[i] * flows[i] / count
    want_v = np.array([_nearest(a, dtypes[2]) for a in by_v]).reshape(v.shape)
    np.testing.assert_array_equal(V.grad.numpy().astype(np.float64), want_v)


def _case(rng, shape, weight_shape, dtype):
    x = (rng.standard_normal(shape) * 4).astype(dtype)
    t = rng.uniform(0, 1, shape).astype(dtype)
    v = (
        rng.uniform(0.1, 3.0, weight_shape) * rng.choice([1.0, -1.0], weight_shape)
    ).astype(dtype)
    return x, t, v


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize(
    "weight_shape", [(4, 5), (5,), (4, 1), (1,)], ids=lambda s: "x".join(map(str, s))
)
def test_weighted_terms_totals_and_gradients(dtype, reduction, weight_shape):
    rng = np.random.default_rng(len(weight_shape) * 7 + len(reduction))
    for _ in range(3):
        x, t, v = _case(rng, (4, 5), weight_shape, dtype)
        _check(x, t, v, reduction, dtype, grad=rng.standard_normal((4, 5)))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_weighted_with_a_positive_weight(dtype, reduction):
    rng = np.random.default_rng(11)
    x, t, v = _case(rng, (3, 4), (3, 1), dtype)
    pos_weight = rng.uniform(0.5, 4.0, (4,)).astype(dtype)
    _check(x, t, v, reduction, dtype, pos_weight, grad=rng.standard_normal((3, 4)))


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize(
    "dtypes",
    [
        ("float32", "float32", "float64", "float64"),
        ("float64", "float64", "float32", "float32"),
        ("float32", "float64", "float32", "float64"),
        ("float64", "float32", "float64", "float32"),
        ("float32", "float64", "float64", "float32"),
        ("float64", "float32", "float32", "float64"),
    ],
    ids="-".join,
)
def test_operands_of_two_dtypes(dtypes, reduction):
    rng = np.random.default_rng(47)
    for weight_shape in ((4, 5), (4, 1), (1,)):
        case = _case(rng, (4, 5), weight_shape, "float64")
        x, t, v = (values.astype(dtype) for values, dtype in zip(case, dtypes))
        grad = rng.standard_normal((4, 5))
        _check(x, t, v, reduction, dtypes[:3], grad=grad)
        positive = rng.uniform(0.5, 4.0, (5,)).astype(dtypes[3])
        _check(x, t, v, reduction, dtypes[:3], positive, grad=grad)


@pytest.mark.parametrize("target", DTYPES)
def test_weights_of_integers_or_booleans(target):
    x = mt.Tensor([0.3, -0.6, 2.0], dtype="float32")
    t = mt.Tensor([1.0, 0.25, 0.0], dtype=target)
    for given in (mt.Tensor([3, 0, 2], dtype="int64"), mt.Tensor([True, False, True])):
        for name in ("weight", "pos_weight"):
            got, want = (
                F.binary_cross_entropy_with_logits(x, t, reduction="none", **{name: w})
                for w in (given, given.astype(target))
            )
            assert got.dtype == target and got.tolist() == want.tolist()


@pytest.mark.parametrize("dtype", DTYPES)
def test_weighted_far_logits_and_hard_labels(dtype):
    x = np.array([0.0, 40.0, -40.0, 700.0, -700.0, 3.5], dtype=dtype)
    t = np.array([0.5, 1.0, 0.0, 0.0, 1.0, 0.25], dtype=dtype)
    v = np.array([2.0, 0.5, 3.0, 1e-3, 0.0, -1.5], dtype=dtype)
    _check(x, t, v, "none", dtype, grad=np.linspace(-1.0, 2.0, 6))
    _check(x, t, v, "sum", dtype)


def test_weighted_gradients_among_the_subnormals():
    # The incoming gradient times the weight below 2^-960, where the error of
    # that product lies past the least subnormal: it is taken at a power of
    # two that holds it whole, and each slope is the nearest float -- those
    # among the subnormals, and those a target far past one or a weight far
    # out lifts back into the normal range.
    rng = np.random.default_rng(29)
    x = rng.standard_normal((3, 4)) * 4
    t = rng.uniform(0, 1, (3, 4))
    t[0] = [1e250, -3e200, 0.5, 2.0]
    v = rng.uniform(0.1, 3.0, (3, 4))
    v[1] = [1e-200, 3e-250, 0.77, 1e-310]
    grad = rng.uniform(0.5, 2.0, (3, 4)) * np.array([[1e-310], [1e-100], [5e-324]])
    _check(x, t, v, "none", "float64", grad=grad)
    _check(x, t, v, "none", "float64", rng.uniform(0.5, 4.0, (4,)), grad=grad)


def test_weighted_mean_of_a_subnormal_gradient():
    # The same through a mean, whose count divides the product exactly.
    rng = np.random.default_rng(31)
    x = rng.standard_normal(6) * 4
    t = np.array([0.25, 1e200, 0.5, 0.75, -2e180, 0.125])
    v = rng.uniform(0.1, 3.0, 6)
    X = mt.Tensor(x, dtype="float64", requires_grad=True)
    T = mt.Tensor(t, dtype="float64", requires_grad=True)
    loss = F.binary_cross_entropy_with_logits(
        X, T, reduction="mean", weight=mt.Tensor(v, dtype="float64")
    )
    flow = 3e-310
    loss.backward(mt.Tensor(flow, dtype="float64"))
    with decimal.localcontext(prec=60):
        slopes = [_slopes(float(a), float(b), 1.0) for a, b in zip(x, t)]
    shares = [Fraction(flow) * Fraction(float(w)) / 6 for w in v]
    want_x = [_nearest(s * by_x, "float64") for s, (by_x, _) in zip(shares, slopes)]
    want_t = [_nearest(s * by_t, "float64") for s, (_, by_t) in zip(shares, slopes)]
    np.testing.assert_array_equal(X.grad.numpy(), want_x)
    np.testing.assert_array_equal(T.grad.numpy(), want_t)


@pytest.mark.parametrize("dtype", DTYPES)
def test_weights_that_are_not_finite(dtype):
    x = mt.Tensor([0.3, 0.3, -2.0], dtype=dtype)
    t = mt.Tensor([1.0, 0.0, 0.5], dtype=dtype)
    v = mt.Tensor([math.inf, math.nan, -math.inf], dtype=dtype)
    got = F.binary_cross_entropy_with_logits(x, t, reduction="none", weight=v).numpy()
    assert got[0] == math.inf and math.isnan(got[1]) and got[2] == -math.inf


def test_a_weight_that_does_not_broadcast_raises():
    x = mt.Tensor(np.zeros((2, 3)), dtype="float32")
    narrow = mt.Tensor(np.ones(2), dtype="float32")
    with pytest.raises(ValueError, match="a weight that broadcasts to the predictions"):
        F.binary_cross_entropy_with_logits(x, x, weight=narrow)
    with pytest.raises(ValueError, match="a pos_weight that broadcasts to the predict"):
        F.binary_cross_entropy_with_logits(x, x, pos_weight=narrow)
    with pytest.raises(ValueError):
        F.binary_cross_entropy_with_logits(
            x, x, reduction="avg", weight=mt.Tensor([1.0])
        )
