# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`triplet_margin_loss` against exact values.

A term is `max(0, D(a, p) - D(a, n) + margin)`, each distance of the
differences `x - y + eps`, and with `swap` the negative distance the smaller
of `D(a, n)` and `D(p, n)`. Formed from operations -- the differences, the
distances, the gap, the margin and the hinge each rounded on their own --
half the terms and a third or more of the gradients' entries were not the
float nearest the exact value. Each term, each sum and mean, and each
gradient now is, for the 1-, 2- and largest-difference distances.
"""

from __future__ import annotations

import math
from fractions import Fraction
from math import isqrt

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")
ORDERS = (1.0, 2.0, math.inf)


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


def _root(square: Fraction) -> Fraction:
    """`sqrt(square)` to some 200 bits below its size, from below, and
    exactly where it is the square of a binary fraction."""

    if square == 0:
        return Fraction(0)
    size = square.numerator.bit_length() - square.denominator.bit_length()
    scale = Fraction(2) ** (200 - size // 2)
    scaled = square * scale * scale
    return Fraction(isqrt(scaled.numerator // scaled.denominator)) / scale


def _sign(value: Fraction) -> int:
    return (value > 0) - (value < 0)


def _distance(d, order):
    if order == 1.0:
        return sum((abs(v) for v in d), Fraction(0))
    if order == math.inf:
        return max((abs(v) for v in d), default=Fraction(0))
    return _root(sum((v * v for v in d), Fraction(0)))


def _slope(d, distance, order):
    """How the distance moves with each entry of its first row."""

    if order == 1.0:
        return [Fraction(_sign(v)) for v in d]
    if order == math.inf:
        ties = [k for k, v in enumerate(d) if abs(v) == distance and distance != 0]
        return [
            Fraction(_sign(v), len(ties)) if k in ties else 0 for k, v in enumerate(d)
        ]
    return [v / distance if distance else Fraction(0) for v in d]


def _reference(rows, order, eps, margin, swap):
    """Each row's exact term and its slopes in the three operands, per unit
    of the incoming gradient."""

    terms, slopes = [], []
    for a, p, n in zip(*rows):
        diff = lambda x, y: [
            Fraction(float(u)) - Fraction(float(v)) + Fraction(eps)
            for u, v in zip(x, y)
        ]
        d_ap, d_an, d_pn = diff(a, p), diff(a, n), diff(p, n)
        if order == 2.0:
            # The negative distance by the exact squares.
            squares = [sum((v * v for v in d), Fraction(0)) for d in (d_an, d_pn)]
            swapped = swap and squares[1] < squares[0]
        else:
            swapped = swap and _distance(d_pn, order) < _distance(d_an, order)
        d_neg = d_pn if swapped else d_an
        D_ap, D_neg = _distance(d_ap, order), _distance(d_neg, order)
        gap = D_ap - D_neg + Fraction(margin)
        terms.append(max(gap, Fraction(0)))
        width = len(d_ap)
        if gap <= 0:
            slopes.append([[Fraction(0)] * width for _ in range(3)])
            continue
        s_ap, s_neg = _slope(d_ap, D_ap, order), _slope(d_neg, D_neg, order)
        anchor = [u - (0 if swapped else v) for u, v in zip(s_ap, s_neg)]
        positive = [-u - (v if swapped else 0) for u, v in zip(s_ap, s_neg)]
        slopes.append([anchor, positive, list(s_neg)])
    return terms, slopes


def _check(rows, dtype, order, swap, reduction, eps=1e-6, margin=1.0, grad=None):
    tensors = [
        mt.Tensor(np.asarray(r, dtype=dtype), dtype=dtype, requires_grad=True)
        for r in rows
    ]
    loss = F.triplet_margin_loss(
        *tensors, margin=margin, p=order, eps=eps, swap=swap, reduction=reduction
    )
    terms, slopes = _reference(rows, order, eps, margin, swap)
    count = len(terms) if reduction == "mean" else 1
    if reduction == "none":
        want = [_nearest(t, dtype) for t in terms]
        np.testing.assert_array_equal(loss.numpy().astype(np.float64).reshape(-1), want)
        flows = [Fraction(float(g)) for g in np.asarray(grad, dtype=dtype)]
        loss.backward(mt.Tensor(np.asarray(grad, dtype=dtype), dtype=dtype))
    else:
        assert float(loss.item()) == _nearest(sum(terms, Fraction(0)) / count, dtype)
        flows = [Fraction(1)] * len(terms)
        loss.backward()
    for index, tensor in enumerate(tensors):
        want = [
            [_nearest(flow * s / count, dtype) for s in row[index]]
            for flow, row in zip(flows, slopes)
        ]
        got = tensor.grad.numpy().astype(np.float64).reshape(len(terms), -1)
        np.testing.assert_array_equal(got, np.array(want).reshape(got.shape))


def _rows(rng, shape, dtype):
    a = rng.standard_normal(shape)
    p = a + 0.3 * rng.standard_normal(shape)
    n = a + 0.35 * rng.standard_normal(shape)
    return [v.astype(dtype) for v in (a, p, n)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_terms_totals_and_gradients(dtype, order, swap, reduction):
    rng = np.random.default_rng(int(order if order != math.inf else 9) * 11 + swap)
    for _ in range(2):
        rows = _rows(rng, (16, 7), dtype)
        _check(rows, dtype, order, swap, reduction, grad=rng.standard_normal(16) * 3)


# `D(3, 4)` for each order: the 1-, 2- and largest-difference distances.
_SIDE = {1.0: 7, 2.0: 5, math.inf: 4}


def _scaled_rows(unit: float):
    """An anchor at the origin, a positive at `(9, 12) unit` and a negative
    at `(6, 8) unit`: distances of `3 D(3, 4) unit` and `2 D(3, 4) unit`, each
    exact, and a gap of `D(3, 4) unit` between them."""

    a = np.zeros((1, 2))
    return a, np.array([[9 * unit, 12 * unit]]), np.array([[6 * unit, 8 * unit]])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ORDERS)
def test_gaps_on_halfway_points_round_to_even(dtype, order):
    ulp = 2.0 ** (1 - _FORMATS[dtype][0])
    # The gap `D(3, 4) unit` an odd number of half steps of the dtype.
    unit = ulp / 2 if order != math.inf else ulp / 8
    rows = [v.astype(dtype) for v in _scaled_rows(unit)]
    for margin in (1.0, 1.0 + ulp, 2.0 - 2 * ulp):
        _check(rows, dtype, order, False, "none", eps=0.0, margin=margin, grad=[1.0])
        _check(rows, dtype, order, True, "sum", eps=0.0, margin=margin)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ORDERS)
def test_totals_on_halfway_points_round_to_even(dtype, order):
    ulp = 2.0 ** (1 - _FORMATS[dtype][0])
    # A mean of two terms, one of them counting: `2 + D(3, 4) unit` over
    # two, an odd number of half steps past one.
    unit = ulp if order != math.inf else ulp / 4
    a, p, n = _scaled_rows(unit)
    far = np.array([[600.0, 800.0]])
    rows = [np.concatenate(pair).astype(dtype) for pair in ((a, a), (p, p), (n, far))]
    _check(rows, dtype, order, False, "mean", eps=0.0, margin=2.0)
    # A sum of two terms alike, each `1 + D(3, 4) unit`, `unit` half a step.
    unit = ulp / 2 if order != math.inf else ulp / 8
    rows = [np.concatenate([v, v]).astype(dtype) for v in _scaled_rows(unit)]
    _check(rows, dtype, order, False, "sum", eps=0.0, margin=1.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ORDERS)
def test_a_gap_of_exactly_zero_counts_for_nothing(dtype, order):
    unit = 2.0**-10
    rows = [v.astype(dtype) for v in _scaled_rows(unit)]
    gap = _SIDE[order] * unit
    _check(rows, dtype, order, False, "none", eps=0.0, margin=-gap, grad=[2.0])
    # A margin a step above: a gap of that step, and the whole slopes.
    above = float(np.nextafter(-gap, np.inf))
    _check(rows, dtype, order, False, "none", eps=0.0, margin=above, grad=[2.0])
    _check(rows, dtype, order, False, "mean", eps=0.0, margin=above)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ORDERS)
def test_a_swap_tie_keeps_the_anchors_distance(dtype, order):
    # `D(p, n)` and `D(a, n)` equal exactly: the anchor's distance is kept.
    a = np.array([[0.0, 0.0]])
    p = np.array([[6.0, 0.0]])
    n = np.array([[3.0, 4.0]])
    rows = [v.astype(dtype) for v in (a, p, n)]
    for swap in (False, True):
        _check(rows, dtype, order, swap, "none", eps=0.0, margin=2.0, grad=[1.0])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ORDERS)
def test_the_positive_as_the_negative(dtype, order):
    rng = np.random.default_rng(5)
    a, p, _ = _rows(rng, (3, 5), dtype)
    _check([a, p, p.copy()], dtype, order, False, "none", grad=[1.0, -2.0, 0.5])
    anchor = mt.Tensor(a, dtype=dtype, requires_grad=True)
    F.triplet_margin_loss(
        anchor, mt.Tensor(p, dtype=dtype), mt.Tensor(p, dtype=dtype), p=order
    ).backward()
    assert not np.any(anchor.grad.numpy())


@pytest.mark.parametrize("order", ORDERS)
def test_rows_far_out(order):
    # Differences past float64's range, and among its subnormals.
    big = np.array([[1.7e308, 1.7e308], [1e308, -1e308]])
    rows = [big, -big, np.array([[-1.6e308, -1e308], [-1.5e308, 1.2e308]])]
    for swap in (False, True):
        _check(
            rows, "float64", order, swap, "none", eps=0.0, margin=0.0, grad=[1.0, -1.0]
        )
    tiny = np.array([[5e-324, 0.0], [1e-320, -3e-321]])
    rows = [tiny, np.array([[0.0, 1e-323], [0.0, 0.0]]), np.zeros((2, 2))]
    _check(rows, "float64", order, True, "none", eps=0.0, margin=0.0, grad=[1.0, 3.0])
    _check(rows, "float64", order, False, "sum", eps=5e-324, margin=0.0)


@pytest.mark.parametrize("order", ORDERS)
def test_operands_that_are_not_finite(order):
    inf, nan = math.inf, math.nan

    def run(a, p, n, swap=False):
        t = [mt.Tensor([r], dtype="float64", requires_grad=True) for r in (a, p, n)]
        loss = F.triplet_margin_loss(*t, p=order, swap=swap, reduction="none")
        loss.backward(mt.Tensor([1.0], dtype="float64"))
        return float(loss.item()), [x.grad.numpy()[0] for x in t]

    value, grads = run([nan, 1.0], [0.0, 0.0], [1.0, 1.0])
    assert math.isnan(value) and all(np.isnan(g).all() for g in grads)
    # An infinite distance to the negative: no term, and nothing moves it.
    value, grads = run([1.0, 1.0], [0.0, 0.0], [inf, 1.0])
    assert value == 0.0 and not any(g.any() for g in grads)
    # An infinite distance to the positive: an infinite term, the infinite
    # pair's slopes as the formula has them, and the finite distance's as
    # exact as ever.
    value, grads = run([1.0, 1.0], [inf, 0.0], [2.0, 1.0])
    assert value == math.inf
    formula = {1.0: [1.0, -1.0], 2.0: [math.nan, 0.0], math.inf: [1.0, 0.0]}
    np.testing.assert_array_equal(grads[1], formula[order])
    _, slopes = _reference(
        ([[1.0, 1.0]], [[0.0, 0.0]], [[2.0, 1.0]]), order, 1e-6, 1.0, False
    )
    want = [_nearest(s, "float64") for s in slopes[0][2]]
    np.testing.assert_array_equal(grads[2], want)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_shapes(reduction):
    for shape in [(0, 3), (3, 0), (4,), ()]:
        a = mt.Tensor(np.ones(shape), requires_grad=True)
        loss = F.triplet_margin_loss(
            a,
            mt.Tensor(np.zeros(shape)),
            mt.Tensor(np.full(shape, 2.0)),
            reduction=reduction,
        )
        rows = int(np.prod(shape[:-1])) if shape else 1
        if reduction == "none":
            assert loss.shape == shape[:-1]
        if reduction == "mean" and rows == 0:
            assert math.isnan(loss.item())
            continue
        (loss.sum() if reduction == "none" else loss).backward()
        assert a.grad.shape == shape


def test_other_orders_still_measure():
    rng = np.random.default_rng(3)
    a, p, n = _rows(rng, (6, 4), "float64")
    for order in (3.0, 0.5):
        loss = F.triplet_margin_loss(*(mt.Tensor(v) for v in (a, p, n)), p=order)
        d = lambda x, y: (np.abs(x - y + 1e-6) ** order).sum(-1) ** (1 / order)
        want = np.maximum(d(a, p) - d(a, n) + 1.0, 0.0).mean()
        assert loss.item() == pytest.approx(want, rel=1e-12)
