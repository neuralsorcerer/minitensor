# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`hinge_embedding_loss` and `margin_ranking_loss` against exact values.

A ranking term `max(0, margin - y (x1 - x2))` was formed from a rounded
difference, product and sum, a few in a hundred of them not the float
nearest the exact one, and whether it counted was read off its rounded
value; a sum or a mean of either loss was of its terms so rounded, one in
ten not the nearest float. Each term, each sum and mean, and each gradient
is now the float nearest its exact value, `margin` taken as given.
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


def _equal(got, want):
    np.testing.assert_array_equal(np.asarray(got, dtype=np.float64), np.asarray(want))


def _ranking(x1, x2, y, margin):
    """Each exact term, and whether it counts."""

    m = Fraction(margin)
    values = [
        m - Fraction(float(c)) * (Fraction(float(a)) - Fraction(float(b)))
        for a, b, c in zip(x1, x2, y)
    ]
    return [max(v, Fraction(0)) for v in values], [v > 0 for v in values]


def _hinge(x, y, margin):
    """Each exact term, and its slope."""

    m = Fraction(margin)
    terms, slopes = [], []
    for a, c in zip(x, y):
        a = Fraction(float(a))
        if c == 1:
            terms.append(a)
            slopes.append(1)
        else:
            terms.append(max(m - a, Fraction(0)))
            slopes.append(-1 if m > a else 0)
    return terms, slopes


def _reduce(terms, dtype, reduction):
    if reduction == "none":
        return [_nearest(v, dtype) for v in terms]
    total = sum(terms, Fraction(0))
    return _nearest(total / (len(terms) if reduction == "mean" else 1), dtype)


def _upstream(rng, n, dtype, reduction):
    """The incoming gradient, and each term's share of it as a fraction."""

    if reduction == "none":
        g = rng.standard_normal(n).astype(dtype)
        return mt.Tensor(g, dtype=dtype), [Fraction(float(v)) for v in g]
    share = Fraction(1, n if reduction == "mean" else 1)
    return None, [share] * n


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_margin_ranking(dtype, reduction):
    rng = np.random.default_rng(1471)
    for _ in range(10):
        n = int(rng.integers(1, 60))
        x1 = rng.standard_normal(n).astype(dtype)
        x2 = (x1 + rng.standard_normal(n) * rng.choice([1e-3, 0.3])).astype(dtype)
        y = rng.choice([-1.0, 1.0, 0.5, -2.75], n).astype(dtype)
        margin = float(rng.choice([0.0, 0.1, 1e-3, 0.7]))
        args = [mt.Tensor(v, dtype=dtype, requires_grad=True) for v in (x1, x2, y)]
        loss = F.margin_ranking_loss(*args, margin=margin, reduction=reduction)
        terms, active = _ranking(x1, x2, y, margin)
        _equal(
            loss.numpy().reshape(-1), np.atleast_1d(_reduce(terms, dtype, reduction))
        )
        grad, shares = _upstream(rng, n, dtype, reduction)
        loss.backward(grad)
        slopes = [
            [-Fraction(float(c)) for c in y],
            [Fraction(float(c)) for c in y],
            [Fraction(float(b)) - Fraction(float(a)) for a, b in zip(x1, x2)],
        ]
        for tensor, slope in zip(args, slopes):
            want = [
                _nearest(s * g, dtype) if on else 0.0
                for s, g, on in zip(slope, shares, active)
            ]
            _equal(tensor.grad.numpy(), want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_hinge_embedding(dtype, reduction):
    rng = np.random.default_rng(1481)
    for _ in range(10):
        n = int(rng.integers(1, 60))
        x = (np.abs(rng.standard_normal(n)) * 1.3).astype(dtype)
        y = rng.choice([-1.0, 1.0], n).astype(dtype)
        margin = float(rng.choice([1.0, 0.1, 1.3]))
        xi = mt.Tensor(x, dtype=dtype, requires_grad=True)
        loss = F.hinge_embedding_loss(
            xi, mt.Tensor(y, dtype=dtype), margin=margin, reduction=reduction
        )
        terms, slopes = _hinge(x, y, margin)
        _equal(
            loss.numpy().reshape(-1), np.atleast_1d(_reduce(terms, dtype, reduction))
        )
        grad, shares = _upstream(rng, n, dtype, reduction)
        loss.backward(grad)
        _equal(
            xi.grad.numpy(), [_nearest(s * g, dtype) for s, g in zip(slopes, shares)]
        )


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_term_on_its_margin_does_not_count(dtype):
    # `margin - y (x1 - x2)` exactly zero, though its rounded pieces are
    # not: no loss and no gradient.
    x1 = np.array([0.3, 1.0, 0.1], dtype=dtype)
    x2 = np.array([0.2, 0.0, 0.0], dtype=dtype)
    y = np.array([1.0, 1.0, -1.0], dtype=dtype)
    margins = [float(x1[0]) - float(x2[0]), 1.0, -float(x1[2])]
    for k, margin in enumerate(margins):
        args = [
            mt.Tensor(v[k : k + 1], dtype=dtype, requires_grad=True)
            for v in (x1, x2, y)
        ]
        loss = F.margin_ranking_loss(*args, margin=margin, reduction="sum")
        assert loss.item() == 0.0
        loss.backward()
        for tensor in args:
            assert tensor.grad.numpy()[0] == 0.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_margin_is_taken_as_given(dtype):
    # A float32 input against a margin no float32 holds: the term is the
    # float32 nearest `margin - x`, not that of the margin rounded first.
    x = np.array([0.05, 0.3, 1e-9], dtype=dtype)
    y = np.array([-1.0, -1.0, -1.0], dtype=dtype)
    got = F.hinge_embedding_loss(
        mt.Tensor(x, dtype=dtype),
        mt.Tensor(y, dtype=dtype),
        margin=0.1,
        reduction="none",
    )
    want = [_nearest(max(Fraction(0.1) - Fraction(float(v)), 0), dtype) for v in x]
    _equal(got.numpy(), want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_that_are_not_finite(dtype):
    inf, nan = math.inf, math.nan
    got = F.hinge_embedding_loss(
        mt.Tensor([nan, nan, inf, -inf, inf, 0.5], dtype=dtype),
        mt.Tensor([1.0, -1.0, 1.0, -1.0, -1.0, nan], dtype=dtype),
        margin=1.0,
        reduction="none",
    )
    _equal(got.numpy(), [nan, nan, inf, inf, 0.0, 0.5])
    got = F.margin_ranking_loss(
        mt.Tensor([nan, 1.0, inf, inf, 1.0], dtype=dtype),
        mt.Tensor([0.0, 1.0, 1.0, inf, 2.0], dtype=dtype),
        mt.Tensor([1.0, nan, -1.0, 1.0, 0.0], dtype=dtype),
        margin=0.5,
        reduction="none",
    )
    _equal(got.numpy(), [nan, nan, inf, nan, 0.5])


@pytest.mark.parametrize("dtype", DTYPES)
def test_nothing_to_reduce(dtype):
    empty = mt.Tensor(np.zeros(0), dtype=dtype)
    assert F.hinge_embedding_loss(empty, empty, reduction="sum").item() == 0.0
    assert math.isnan(F.hinge_embedding_loss(empty, empty, reduction="mean").item())
    assert F.margin_ranking_loss(empty, empty, empty, reduction="sum").item() == 0.0
    assert math.isnan(
        F.margin_ranking_loss(empty, empty, empty, reduction="mean").item()
    )
