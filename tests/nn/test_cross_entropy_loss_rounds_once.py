# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`cross_entropy`'s loss against class indices, against exact values.

The loss took `log_softmax`'s values, each rounded, and weighed and summed
them, rounding again for a mean: about a third of the losses were not the
float nearest the exact one. Each row's loss is now `Σ_c τ_c (log S - d_c)`
from the logits themselves, `d_c = z_c - m` exactly, `S = Σ_c e^d_c` and `τ`
the row's mass -- its target's weight, or under label smoothing its targets --
and the loss is the float nearest each row's, for `none`, or nearest their
sum, over the weights' total for a mean. A row whose target is ignored, or
that has no mass, adds nothing, though its target has no probability; a row
that is certain of its target has a loss of `+0`.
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
IGNORE = -100


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even; a float that is not
    finite as it is."""

    if isinstance(value, float):
        return value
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


def _minus_log_p(row) -> list:
    """`-log p_c` for each class of a row, exactly to a hundred digits, as
    fractions; `+inf` for a class with no probability."""

    with decimal.localcontext(prec=100, Emax=10**7, Emin=-(10**7)):
        values = [Decimal(float(v)) for v in row]
        top = max(values)
        if top == Decimal("Infinity"):
            shares = sum(1 for v in values if v == top)
            log_k = Fraction(Decimal(shares).ln())
            return [log_k if v == top else math.inf for v in values]
        if top == Decimal("-Infinity"):
            return [math.inf] * len(values)
        first = values.index(top)
        rest = sum(
            (
                (v - top).exp()
                for j, v in enumerate(values)
                if j != first and v.is_finite()
            ),
            Decimal(0),
        )
        # `log1p(rest)`: below 1e-30 its series, within rest^4 of it.
        if rest < Decimal("1e-30"):
            log_s = Fraction(rest) - Fraction(rest) ** 2 / 2 + Fraction(rest) ** 3 / 3
        else:
            log_s = Fraction((1 + rest).ln())
        return [
            math.inf if v.is_infinite() else log_s - Fraction(v - top) for v in values
        ]


def _expected(z, t, w, eps, reduction, dtype):
    n, classes = z.shape
    weight = [Fraction(1)] * classes if w is None else [Fraction(float(v)) for v in w]
    rows, kept = [], Fraction(0)
    for i in range(n):
        if t[i] == IGNORE:
            rows.append(Fraction(0))
            continue
        kept += weight[t[i]]
        if np.isnan(z[i]).any():
            rows.append(math.nan)
            continue
        losses = _minus_log_p(z[i])
        mass = [
            (1 - Fraction(eps)) * weight[t[i]] * (c == t[i])
            + Fraction(eps) / classes * weight[c]
            for c in range(classes)
        ]
        signs = {
            math.copysign(1.0, m) for m, l in zip(mass, losses) if m and l == math.inf
        }
        if signs:
            rows.append(math.nan if len(signs) > 1 else math.inf * signs.pop())
        else:
            rows.append(sum((m * l for m, l in zip(mass, losses) if m), Fraction(0)))
    if reduction == "none":
        return np.array([_nearest(v, dtype) for v in rows])
    special = [v for v in rows if isinstance(v, float)]
    if special:
        return sum(special)
    total = sum(rows, Fraction(0))
    if reduction == "mean":
        if kept == 0:
            return math.nan if total == 0 else math.copysign(math.inf, total)
        total /= kept
    return _nearest(total, dtype)


def _loss(z, t, w, eps, reduction, dtype):
    weight = None if w is None else mt.Tensor(w, dtype=dtype)
    loss = F.cross_entropy(
        mt.Tensor(z, dtype=dtype),
        mt.Tensor(t, dtype="int64"),
        reduction=reduction,
        weight=weight,
        label_smoothing=eps,
    )
    return np.asarray(loss.numpy(), np.float64)


def _assert_nearest(z, t, w, eps, reduction, dtype):
    got = _loss(z, t, w, eps, reduction, dtype)
    want = np.asarray(_expected(z, t, w, eps, reduction, dtype), np.float64)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["plain", "weighted", "ignoring", "smoothed"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_losses_are_the_nearest_floats(dtype, kind, reduction):
    rng = np.random.default_rng(1171)
    for _ in range(25):
        n, classes = int(rng.integers(1, 10)), int(rng.integers(1, 9))
        z = rng.standard_normal((n, classes)) * float(rng.choice([0.1, 1.0, 5.0, 40.0]))
        t = rng.integers(0, classes, n)
        if rng.random() < 0.4:
            z[np.arange(n), t] += rng.uniform(1, 30, n)
        w, eps = None, 0.0
        if kind in ("weighted", "smoothed") and rng.random() < 0.7:
            w = (rng.random(classes) * 2 + 0.05).astype(dtype)
        if kind == "ignoring":
            t[rng.random(n) < 0.3] = IGNORE
        if kind == "smoothed":
            eps = float(rng.choice([0.05, 0.1, 0.5, 1.0]))
        _assert_nearest(z.astype(dtype), t, w, eps, reduction, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_mean_over_many_rows(dtype):
    rng = np.random.default_rng(1181)
    z = (rng.standard_normal((300, 7)) * 4).astype(dtype)
    t = rng.integers(0, 7, 300)
    w = (rng.random(7) + 0.5).astype(dtype)
    for weight in (None, w):
        _assert_nearest(z, t, weight, 0.0, "mean", dtype)
        _assert_nearest(z, t, weight, 0.2, "mean", dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_confident_rows(dtype, reduction):
    # Logits far apart: losses near and below float64's normals, and their
    # sums, from the rest's exponentials themselves.
    rng = np.random.default_rng(1193)
    for gaps in (
        [30.0, 600.0],
        [700.0, 705.0],
        [710.0, 720.0],
        [740.0, 760.0],
        [900.0, 2e4],
    ):
        z = rng.standard_normal((len(gaps) + 1, 5))
        t = np.array([0, 3, 1])
        z[np.arange(len(gaps)), t[: len(gaps)]] += gaps
        z[-1, t[-1]] += 25.0
        for w in (None, np.array([2.0, 0.5, 1.0, 3.0, 1.0])):
            weight = None if w is None else w.astype(dtype)
            _assert_nearest(z.astype(dtype), t, weight, 0.0, reduction, dtype)
            _assert_nearest(z[:-1].astype(dtype), t[:-1], weight, 0.0, reduction, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_rows_without_a_finite_loss(dtype, reduction):
    inf, nan = np.inf, np.nan
    cases = [
        # A target with no probability, and one masked to -inf beside it.
        ([[1.0, -inf, 0.5], [2.0, 0.0, -1.0]], [1, 2], None, 0.0),
        # ...weighed by nothing: it adds nothing.
        ([[1.0, -inf, 0.5], [2.0, 0.0, -1.0]], [1, 2], [1.0, 0.0, 2.0], 0.0),
        # A row of -inf, and rows whose largest logit is +inf.
        ([[-inf, -inf], [0.0, 1.0]], [0, 1], None, 0.0),
        ([[inf, inf, 0.0], [0.0, 1.0, inf]], [0, 2], None, 0.0),
        ([[inf, inf, 0.0], [0.0, 1.0, inf]], [0, 1], None, 0.0),
        # A NaN, kept or ignored.
        ([[nan, 1.0], [0.0, 1.0]], [0, 1], None, 0.0),
        ([[nan, 1.0], [0.0, 1.0]], [IGNORE, 1], None, 0.0),
        # Smoothing mass on a masked class, and on none of them.
        ([[1.0, -inf, 0.5]], [0], None, 0.1),
        ([[1.0, -inf, 0.5]], [0], [1.0, 0.0, 2.0], 0.1),
    ]
    for z, t, w, eps in cases:
        z = np.array(z, dtype=dtype)
        weight = None if w is None else np.array(w, dtype=dtype)
        _assert_nearest(z, np.array(t), weight, eps, reduction, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_certain_row_loses_nothing(dtype):
    z = np.array([[5.0, -np.inf, -np.inf], [0.0, 3.0, -np.inf]], dtype=dtype)
    for weight in (None, mt.Tensor([1.0, 2.0, 3.0], dtype=dtype)):
        loss = F.cross_entropy(
            mt.Tensor(z, dtype=dtype),
            mt.Tensor([0, 1], dtype="int64"),
            reduction="none",
            weight=weight,
        ).numpy()
        assert loss[0] == 0.0 and not np.signbit(loss[0])
    loss = F.cross_entropy(mt.Tensor(z[:1], dtype=dtype), mt.Tensor([0], dtype="int64"))
    assert loss.item() == 0.0 and not np.signbit(loss.numpy())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_class_axis_inside(dtype):
    # The class axis second of three, as an image's per-pixel classes.
    rng = np.random.default_rng(1201)
    z = (rng.standard_normal((2, 4, 3)) * 3).astype(dtype)
    t = rng.integers(0, 4, (2, 3))
    rows = np.moveaxis(z, 1, -1).reshape(-1, 4)
    for reduction in ("mean", "sum", "none"):
        got = F.cross_entropy(
            mt.Tensor(z, dtype=dtype), mt.Tensor(t, dtype="int64"), reduction=reduction
        ).numpy()
        want = np.asarray(_expected(rows, t.reshape(-1), None, 0.0, reduction, dtype))
        np.testing.assert_array_equal(
            np.asarray(got, np.float64).reshape(-1), want.reshape(-1)
        )
