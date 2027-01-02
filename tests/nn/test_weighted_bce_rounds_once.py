# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`binary_cross_entropy` with a `weight`, against exact values.

The weight was applied to each term after it was rounded, `losses * weight`,
and a sum or a mean was of those products: some three weighted terms in ten
were not the float nearest the exact one. Each weighted term, each sum and
mean, and each gradient -- in the prediction, the target and the weight, over
every term a broadcast weight scales -- is now the float nearest its exact
value, at the wider float of the prediction and the target, where the weight is
read too, and each gradient in the dtype of what it is for.
"""

from __future__ import annotations

import decimal
import itertools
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


def _log(value: Fraction) -> Fraction:
    """`log(value)`, floored at -100, to the context's precision."""

    if value == 0:
        return Fraction(-100)
    exact = Decimal(value.numerator) / Decimal(value.denominator)
    return max(Fraction(exact.ln()), Fraction(-100))


def _term(p: float, t: float) -> Fraction:
    p, t = Fraction(p), Fraction(t)
    return -(t * _log(p) + (1 - t) * _log(1 - p))


def _slopes(p: float, t: float):
    """The prediction's and the target's slopes, as the forward takes them."""

    P, T = Fraction(p), Fraction(t)
    floored = (_log(P) == -100, _log(1 - P) == -100)
    if floored == (False, False):
        by_p = (P - T) / (P * (1 - P))
    elif floored == (False, True):
        by_p = -T / P
    else:
        by_p = (1 - T) / (1 - P)
    by_t = _log(1 - P) - _log(P)
    return by_p, by_t


def _case(rng, shape, weight_shape, dtype):
    p = rng.uniform(0.001, 0.999, shape).astype(dtype)
    t = rng.uniform(0, 1, shape).astype(dtype)
    w = (
        rng.uniform(0.1, 3.0, weight_shape) * rng.choice([1.0, -1.0], weight_shape)
    ).astype(dtype)
    return p, t, w


def _check(p, t, w, reduction, dtypes, grad=None):
    """The loss and its gradients against their exact values, for a prediction,
    a target and a weight of `dtypes`, or all of one."""

    if isinstance(dtypes, str):
        dtypes = (dtypes,) * 3
    dtype = "float64" if "float64" in dtypes[:2] else "float32"
    P, T, W = (
        mt.Tensor(v, dtype=d, requires_grad=True) for v, d in zip((p, t, w), dtypes)
    )
    loss = F.binary_cross_entropy(P, T, reduction=reduction, weight=W)
    assert loss.dtype == dtype
    w = w.astype(dtype)
    spread = np.broadcast_to(w, p.shape)
    with decimal.localcontext(prec=60):
        terms = np.array(
            [[_term(float(a), float(b))] for a, b in zip(p.reshape(-1), t.reshape(-1))],
            dtype=object,
        ).reshape(p.shape)
        slopes = [
            _slopes(float(a), float(b)) for a, b in zip(p.reshape(-1), t.reshape(-1))
        ]
    weights = np.vectorize(lambda v: Fraction(float(v)), otypes=[object])(spread)
    weighted = terms * weights
    count = Fraction(p.size if reduction == "mean" else 1)
    if reduction == "none":
        want = np.vectorize(lambda v: _nearest(v, dtype))(weighted)
        np.testing.assert_array_equal(loss.numpy().astype(np.float64), want)
        flows = np.vectorize(lambda v: Fraction(float(v)), otypes=[object])(
            np.asarray(grad, dtype=dtype)
        )
        loss.backward(mt.Tensor(np.asarray(grad, dtype=dtype), dtype=dtype))
    else:
        total = sum(weighted.reshape(-1), Fraction(0)) / count
        assert float(loss.item()) == _nearest(total, dtype)
        flows = np.full(p.shape, Fraction(1), dtype=object)
        loss.backward()
    flat = flows.reshape(-1)
    shares = [f * Fraction(float(v)) / count for f, v in zip(flat, spread.reshape(-1))]
    assert (P.grad.dtype, T.grad.dtype, W.grad.dtype) == tuple(dtypes)
    want_p = [_nearest(s * by_p, dtypes[0]) for s, (by_p, _) in zip(shares, slopes)]
    want_t = [_nearest(s * by_t, dtypes[1]) for s, (_, by_t) in zip(shares, slopes)]
    np.testing.assert_array_equal(P.grad.numpy().astype(np.float64).reshape(-1), want_p)
    np.testing.assert_array_equal(T.grad.numpy().astype(np.float64).reshape(-1), want_t)
    # The weight's: each value's terms, times their incoming gradients.
    by_w = np.zeros(w.shape, dtype=object)
    by_w[...] = Fraction(0)
    index = np.broadcast_to(np.arange(w.size).reshape(w.shape), p.shape).reshape(-1)
    flat_terms = terms.reshape(-1)
    for i, at in enumerate(index):
        by_w.reshape(-1)[at] += flat_terms[i] * flat[i] / count
    want_w = np.vectorize(lambda v: _nearest(v, dtypes[2]))(by_w)
    np.testing.assert_array_equal(W.grad.numpy().astype(np.float64), want_w)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize(
    "weight_shape", [(4, 5), (5,), (4, 1), (1,)], ids=lambda s: "x".join(map(str, s))
)
def test_weighted_terms_totals_and_gradients(dtype, reduction, weight_shape):
    rng = np.random.default_rng(len(weight_shape) * 7 + len(reduction))
    for _ in range(3):
        p, t, w = _case(rng, (4, 5), weight_shape, dtype)
        _check(p, t, w, reduction, dtype, rng.standard_normal((4, 5)))


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize(
    "dtypes",
    [
        ("float32", "float32", "float64"),
        ("float64", "float64", "float32"),
        ("float32", "float64", "float32"),
        ("float64", "float32", "float64"),
        ("float32", "float64", "float64"),
        ("float64", "float32", "float32"),
    ],
    ids="-".join,
)
def test_operands_of_two_dtypes(dtypes, reduction):
    rng = np.random.default_rng(43)
    for weight_shape in ((4, 5), (4, 1), (1,)):
        case = _case(rng, (4, 5), weight_shape, "float64")
        p, t, w = (values.astype(dtype) for values, dtype in zip(case, dtypes))
        _check(p, t, w, reduction, dtypes, rng.standard_normal((4, 5)))


@pytest.mark.parametrize("target", DTYPES)
def test_a_weight_of_integers_or_booleans(target):
    p = mt.Tensor([0.3, 0.6, 0.9], dtype="float32")
    t = mt.Tensor([1.0, 0.25, 0.0], dtype=target)
    for given in (mt.Tensor([3, 0, 2], dtype="int64"), mt.Tensor([True, False, True])):
        got = F.binary_cross_entropy(p, t, reduction="none", weight=given)
        want = F.binary_cross_entropy(
            p, t, reduction="none", weight=given.astype(target)
        )
        assert got.dtype == target and got.tolist() == want.tolist()


@pytest.mark.parametrize("dtype", DTYPES)
def test_weighted_hard_labels_and_saturated_predictions(dtype):
    p = np.array([0.0, 1.0, 1e-30, 1 - 2.0**-24, 0.5, 0.25], dtype=dtype)
    t = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.75], dtype=dtype)
    w = np.array([2.0, 0.5, 3.0, 1e-3, 0.0, -1.5], dtype=dtype)
    _check(p, t, w, "none", dtype, np.linspace(-1.0, 2.0, 6))
    _check(p, t, w, "sum", dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_weights_that_are_not_finite(dtype):
    p = mt.Tensor([0.3, 0.3, 0.0], dtype=dtype)
    t = mt.Tensor([1.0, 0.0, 0.0], dtype=dtype)
    w = mt.Tensor([math.inf, math.nan, math.inf], dtype=dtype)
    got = F.binary_cross_entropy(p, t, reduction="none", weight=w).numpy()
    np.testing.assert_array_equal(got, [math.inf, math.nan, math.nan])


def _at_the_ends(slope: Fraction, g: float, w: float, dtype: str) -> float:
    """`slope g w` beside factors that are zero or infinite: a zero or an
    infinity with the signs of all three, and NaN where both meet."""

    sizes = [0 if x == 0 else abs(x) for x in (slope, g, w)]
    sign = math.copysign(1.0, g) * math.copysign(1.0, w) * (-1 if slope < 0 else 1)
    if 0 in sizes:
        return sign * 0.0 if math.inf not in sizes else math.nan
    if math.inf in sizes:
        return sign * math.inf
    return math.copysign(_nearest(slope * Fraction(g) * Fraction(w), dtype), sign)


@pytest.mark.parametrize("dtype", DTYPES)
def test_weights_and_gradients_at_the_ends_of_the_floats(dtype):
    """The slope, its weight and the incoming gradient may pass the range two at
    a time where the three do not: a weight of zero makes a zero of them."""

    limits = np.finfo(dtype)
    least, top = float(limits.smallest_subnormal), float(limits.max)
    p = [0.0, least, float(limits.tiny), 1e-3, 0.5, 1 - float(limits.epsneg), 1.0]
    sizes = [0.0, 1.0, top, least, math.inf]
    grid = itertools.product(p, [0.0, 0.25, 1.0], sizes, [1, -1], sizes[:-1], [1, -1])
    p, t, g, flip, w, side = np.array(list(grid)).T
    g, w = np.copysign(g, flip), np.copysign(w, side)
    P, T = (mt.Tensor(v, dtype=dtype, requires_grad=True) for v in (p, t))
    loss = F.binary_cross_entropy(P, T, "none", weight=mt.Tensor(w, dtype=dtype))
    loss.backward(mt.Tensor(g, dtype=dtype))
    p, t, g, w = (v.astype(dtype).tolist() for v in (p, t, g, w))
    with decimal.localcontext(prec=60):
        slopes = {pair: _slopes(*pair) for pair in set(zip(p, t))}
    for side, grad in enumerate((P.grad.numpy(), T.grad.numpy())):
        want = np.array(
            [
                _at_the_ends(slopes[a, b][side], flow, weight, dtype)
                for a, b, flow, weight in zip(p, t, g, w)
            ]
        )
        np.testing.assert_array_equal(grad, want)
        # A slope that is itself a zero may have either sign.
        told = [slopes[pair][side] != 0 for pair in zip(p, t)] & ~np.isnan(want)
        np.testing.assert_array_equal(np.signbit(grad)[told], np.signbit(want)[told])


def test_a_wider_weight_is_read_at_the_loss_dtype():
    p = mt.Tensor([0.3, 0.6], dtype="float32", requires_grad=True)
    t = mt.Tensor([1.0, 0.0], dtype="float32")
    w = mt.Tensor([0.1, 3.0], dtype="float64", requires_grad=True)
    loss = F.binary_cross_entropy(p, t, reduction="sum", weight=w)
    assert str(loss.dtype) == "float32"
    loss.backward()
    assert str(w.grad.dtype) == "float64"
    narrow = mt.Tensor(np.asarray([0.1, 3.0], dtype=np.float32), dtype="float32")
    assert (
        loss.item()
        == F.binary_cross_entropy(p, t, reduction="sum", weight=narrow).item()
    )


def test_a_weight_that_does_not_broadcast_raises():
    p = mt.Tensor(np.full((2, 3), 0.5), dtype="float32")
    with pytest.raises(ValueError, match="a weight that broadcasts to the predictions"):
        F.binary_cross_entropy(p, p, weight=mt.Tensor(np.ones(2), dtype="float32"))
    with pytest.raises(ValueError):
        F.binary_cross_entropy(p, p, reduction="avg", weight=mt.Tensor([1.0]))
