# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`cross_entropy`'s loss against a score per class, against exact values.

Each row's loss is `Σ_c t_c (log S - d_c)`, `d_c = z_c - max z` exactly and
`S` the sum of the `e^d_c`, a class without a score adding nothing. Formed
from `log_softmax`'s values, each rounded, times the scores and summed, a
fifth of the rows' losses were not the float nearest the exact one, and a
third of the means. Each row's loss, and for a sum or a mean their total,
over the rows for a mean, is now the float nearest its exact value, as it is
against class indices.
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


def _nudged(whole: Fraction, small: Decimal, dtype: str) -> float:
    """The float nearest `whole + small`: exactly where `small` is not below
    1e-400, and otherwise `whole` moved past by `small`'s sign -- by less
    than any `whole` of these tests lies from a halfway point it is not on."""

    if small == 0:
        return _nearest(whole, dtype)
    if abs(small) >= Decimal("1e-400"):
        return _nearest(whole + Fraction(small), dtype)
    if whole == 0:
        return math.copysign(0.0, float(Decimal(1).copy_sign(small)))
    delta = abs(whole) * Fraction(1, 2**300)
    return _nearest(whole + (delta if small > 0 else -delta), dtype)


def _parts(z, t):
    """Each row's loss as `-Σ t_c d_c`, exact, and `T log S`, to eighty
    digits."""

    parts = []
    with decimal.localcontext(prec=80, Emax=10**10, Emin=-(10**10)):
        for zs, ts in zip(z, t):
            exact = [Fraction(float(v)) for v in zs]
            scores = [Fraction(float(v)) for v in ts]
            top = max(exact)
            first = exact.index(top)
            rest = sum(
                (
                    (Decimal(float(v)) - Decimal(float(zs[first]))).exp()
                    for j, v in enumerate(zs)
                    if j != first
                ),
                Decimal(0),
            )
            # `log S = log1p(R)`: below 1e-30 its series, within R^4 of it.
            log_s = rest - rest * rest / 2 + rest**3 / 3
            if rest >= Decimal("1e-30"):
                log_s = (1 + rest).ln()
            whole = -sum(s * (v - top) for s, v in zip(scores, exact) if s != 0)
            total = sum(scores)
            mass = Decimal(total.numerator) / Decimal(total.denominator)
            parts.append((Fraction(whole), mass * log_s))
    return parts


def _expected(z, t, dtype, reduction):
    parts = _parts(z, t)
    if reduction == "none":
        return np.array([_nudged(w, s, dtype) for w, s in parts])
    with decimal.localcontext(prec=80, Emax=10**10, Emin=-(10**10)):
        divisor = len(parts) if reduction == "mean" else 1
        whole = sum(w for w, _ in parts) / divisor
        small = sum((s for _, s in parts), Decimal(0)) / divisor
        return np.array(_nudged(whole, small, dtype))


def _check(z, t, dtype, reduction):
    loss = F.cross_entropy(
        mt.Tensor(z, dtype=dtype), mt.Tensor(t, dtype=dtype), reduction=reduction
    )
    got = loss.numpy().astype(np.float64)
    want = _expected(z, t, dtype, reduction)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


def _scores(rng, n, k, kind, z):
    if kind == "soft":
        t = rng.random((n, k))
        return t / t.sum(1, keepdims=True)
    if kind == "onehot":
        t = np.zeros((n, k))
        t[np.arange(n), rng.integers(0, k, n)] = 1.0
        return t
    if kind == "sparse":
        return rng.random((n, k)) * (rng.random((n, k)) < 0.5) * 3
    if kind == "signed":
        return rng.standard_normal((n, k))
    # Met: the softmax of the logits themselves, rounded.
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("kind", ["soft", "onehot", "sparse", "signed", "met"])
def test_rows_against_scores(dtype, reduction, kind):
    rng = np.random.default_rng(1277)
    for _ in range(12):
        n, k = int(rng.integers(1, 6)), int(rng.integers(2, 9))
        z = rng.standard_normal((n, k)) * rng.choice([1.0, 5.0, 30.0])
        t = _scores(rng, n, k, kind, z)
        _check(z.astype(dtype), t.astype(dtype), dtype, reduction)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_far_apart_rows(dtype, reduction):
    # The largest logit far above the rest, a row masked to -1e9, and all of
    # a row's score on the largest, where its loss is `T log S` alone.
    rng = np.random.default_rng(1279)
    gaps = [30.0, 650.0, 700.0, 745.0, 760.0, 1300.0, 2000.0]
    for _ in range(10):
        n, k = 4, int(rng.integers(2, 8))
        z = rng.standard_normal((n, k))
        hot = rng.integers(0, k, n)
        z[np.arange(n), hot] += rng.choice(gaps, n)
        z[0] = -1e9
        z[0, hot[0]] = 0.5
        t = np.zeros((n, k))
        t[np.arange(n), hot] = rng.choice([1.0, 3.0, 2.5e10], n)
        if rng.random() < 0.5:
            t[1:] += rng.random((n - 1, k)) * 0.1
        _check(z.astype(dtype), t.astype(dtype), dtype, reduction)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_rows_of_no_classes(dtype):
    # Each row's loss is a sum of nothing, and so is their mean.
    nothing = mt.zeros((2, 0), dtype=dtype)
    for reduction, want in (("none", [0.0, 0.0]), ("sum", 0.0), ("mean", 0.0)):
        got = F.cross_entropy(nothing, nothing, reduction=reduction)
        assert got.dtype == dtype and got.tolist() == want


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_special_values(dtype):
    inf, nan = math.inf, math.nan

    def loss(z, t, reduction="none"):
        out = F.cross_entropy(
            mt.Tensor(np.array(z), dtype=dtype),
            mt.Tensor(np.array(t), dtype=dtype),
            reduction=reduction,
        )
        return out.numpy().astype(np.float64)

    # A class with no probability and no score adds nothing; with a score,
    # an infinity of the score's sign.
    got = loss([[0.0, -inf], [0.0, -inf], [0.0, -inf]], [[1, 0], [1, 2], [1, -2]])
    np.testing.assert_array_equal(got, [0.0, inf, -inf])
    assert not np.signbit(got[0])
    # A NaN score or logit makes the loss NaN; an infinite score an infinity,
    # and `inf * 0` on the one class with any probability NaN.
    got = loss(
        [[0.0, 1.0], [nan, 1.0], [0.0, 1.0], [0.0, -inf]],
        [[nan, 0], [1, 0], [inf, 0], [inf, 0]],
    )
    assert math.isnan(got[0]) and math.isnan(got[1]) and math.isnan(got[3])
    assert got[2] == inf
    # A row without a score adds nothing, to the sum and to the mean, over
    # all of the rows.
    assert loss([[1.0, 2.0]], [[0, 0]], "sum") == 0.0
    with decimal.localcontext(prec=80):
        half_log_two = Fraction(Decimal(2).ln()) / 2
    got = loss([[1.0, -inf], [0.0, 0.0]], [[0, 0], [0, 1]], "mean")
    assert got == _nearest(half_log_two, dtype)
