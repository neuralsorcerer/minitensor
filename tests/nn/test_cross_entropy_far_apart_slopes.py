# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`cross_entropy`'s gradients where a row's largest logit stands far above
the rest, against exact values.

Six hundred or more above the rest, a class's slope `p_c g w / count` lies
below float64's ordinary range, and so does the target's `-R g w / (S count)`
where the target is the largest; against a score per class so do `T p_c` for
a class without a target, the largest's `-t R / S` where every other target
is a zero, and the targets' gradient there, `log S`. Each went to the whole
numbers, row by row: 5 ms a row for a thousand classes against class
indices, and 45 against a score per class. Each is the float nearest its
exact value, down to the subnormals, as are those of rows masked to `-1e9`,
and a slope whose `g w` lies on a halfway point rounds to the side its share
moves it. Where the logits lie as far apart as floats go, the target's slope
was a zero of the wrong sign.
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


def _slopes(z, t, w, reduction, g, dtype):
    n, classes = z.shape
    weight = [Fraction(1)] * classes if w is None else [Fraction(float(v)) for v in w]
    total = sum(weight[k] for k in t)
    out = np.zeros(z.shape)
    with decimal.localcontext(prec=80, Emax=10**10, Emin=-(10**10)):
        for i in range(n):
            row = [Decimal(float(v)) for v in z[i]]
            top = max(row)
            first = row.index(top)
            e = [(v - top).exp() for v in row]
            s = sum(e)
            gi = Fraction(float(g if np.ndim(g) == 0 else g[i]))
            scale = gi * weight[t[i]] / (total if reduction == "mean" else 1)
            factor = Decimal(scale.numerator) / Decimal(scale.denominator)
            for c in range(classes):
                # The share `p_c - [c = t]` as a whole part and a small one.
                rest = sum(e[j] for j in range(classes) if j != c) / s
                if c == t[i]:
                    whole, small = (0, -rest) if c == first else (-1, e[c] / s)
                else:
                    whole, small = (1, -rest) if c == first else (0, e[c] / s)
                out[i, c] = _nudged(scale * whole, small * factor, dtype)
    return out


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_far_apart_rows(dtype, reduction):
    rng = np.random.default_rng(1237)
    gaps = [30.0, 590.0, 650.0, 700.0, 745.0, 760.0, 1300.0, 2000.0]
    for _ in range(15):
        n, classes = 4, int(rng.integers(2, 10))
        z = rng.standard_normal((n, classes))
        t = rng.integers(0, classes, n)
        right = rng.random(n) < 0.7
        jump = rng.choice(gaps, n)
        # The largest at the target, or a confident wrong one elsewhere.
        z[np.arange(n), np.where(right, t, (t + 1) % classes)] += jump
        if rng.random() < 0.3:
            z[0], t[0] = -1e9, 0
            z[0, 0] = 0.5
        w = (
            None
            if rng.random() < 0.5
            else (rng.random(classes) * 2 + 0.1).astype(dtype)
        )
        z = z.astype(dtype)
        x = mt.Tensor(z, dtype=dtype, requires_grad=True)
        weight = None if w is None else mt.Tensor(w, dtype=dtype)
        loss = F.cross_entropy(
            x, mt.Tensor(t, dtype="int64"), reduction=reduction, weight=weight
        )
        if reduction == "none":
            g = rng.standard_normal(n).astype(dtype)
            (loss * mt.Tensor(g, dtype=dtype)).sum().backward()
        else:
            g = np.asarray(-1.5, dtype=dtype)
            (loss * -1.5).backward()
        got = x.grad.numpy().astype(np.float64)
        want = _slopes(z, t, w, reduction, g, dtype)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


def _dense_slopes(z, t, reduction, g, dtype):
    """Both gradients against a score per class: `T p_c - t_c` in the logits
    and `-log p_c` in the targets, each as a whole part and a small one."""

    n, classes = z.shape
    divisor = n if reduction == "mean" else 1
    out = [np.zeros(z.shape), np.zeros(z.shape)]
    with decimal.localcontext(prec=80, Emax=10**10, Emin=-(10**10)):
        for i in range(n):
            exact = [Fraction(float(v)) for v in z[i]]
            row = [Decimal(float(v)) for v in z[i]]
            top = max(row)
            first = row.index(top)
            e = [(v - top).exp() for v in row]
            rest = sum((e[j] for j in range(classes) if j != first), Decimal(0))
            s = 1 + rest
            # `log S = log1p(R)`: below 1e-30 its series, within R^4 of it.
            log_s = rest - rest * rest / 2 + rest**3 / 3
            if rest >= Decimal("1e-30"):
                log_s = s.ln()
            weights = [Fraction(float(v)) for v in t[i]]
            total = sum(weights)
            mass = Decimal(total.numerator) / Decimal(total.denominator)
            gi = Fraction(float(g if np.ndim(g) == 0 else g[i]))
            scale = gi / divisor
            factor = Decimal(scale.numerator) / Decimal(scale.denominator)
            for c in range(classes):
                if c == first:
                    logit = (total - weights[c], -mass * rest / s)
                else:
                    logit = (-weights[c], mass * e[c] / s)
                target = (exact[first] - exact[c], log_s)
                for which, (whole, small) in enumerate((logit, target)):
                    out[which][i, c] = _nudged(scale * whole, small * factor, dtype)
    return out


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("kind", ["top", "other", "soft", "sparse"])
def test_far_apart_rows_against_scores(dtype, reduction, kind):
    rng = np.random.default_rng(1249)
    gaps = [30.0, 650.0, 700.0, 745.0, 760.0, 1300.0, 3500.0]
    for _ in range(6):
        n, classes = 4, int(rng.integers(2, 9))
        z = rng.standard_normal((n, classes))
        hot = rng.integers(0, classes, n)
        z[np.arange(n), hot] += rng.choice(gaps, n)
        if rng.random() < 0.4:
            z[0] = -1e9
            z[0, hot[0]] = 0.5
        t = np.zeros((n, classes))
        if kind == "top":
            # All of each row's target on its largest logit, of any size.
            t[np.arange(n), hot] = rng.choice([1.0, 3.0, 1e-30, 2.5e10], n)
        elif kind == "other":
            t[np.arange(n), (hot + 1) % classes] = 1.0
        elif kind == "soft":
            t = rng.random((n, classes))
            t /= t.sum(1, keepdims=True)
        else:
            t = rng.random((n, classes)) * (rng.random((n, classes)) < 0.4)
            t[np.arange(n), hot] += 0.5
        z, t = z.astype(dtype), t.astype(dtype)
        x = mt.Tensor(z, dtype=dtype, requires_grad=True)
        target = mt.Tensor(t, dtype=dtype, requires_grad=True)
        loss = F.cross_entropy(x, target, reduction=reduction)
        if reduction == "none":
            g = rng.standard_normal(n).astype(dtype)
            (loss * mt.Tensor(g, dtype=dtype)).sum().backward()
        else:
            g = np.asarray(-1.5, dtype=dtype)
            (loss * -1.5).backward()
        want = _dense_slopes(z, t, reduction, g, dtype)
        for got, expected in zip((x.grad, target.grad), want):
            got = got.numpy().astype(np.float64)
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_targets_gradient_beside_halfway_points(dtype, reduction):
    # `-d_c = 512 + half`, halfway between two floats of the dtype, beside a
    # `log S` that moves it up: an incoming gradient of one over a count of
    # four keeps it halfway. Below 768 the logit `gap - 512 - half` is a
    # float of the dtype; the rest stand far below.
    half = 2.0**-15 if dtype == "float32" else 2.0**-44
    rng = np.random.default_rng(1259)
    gaps = [600.0, 700.0, 745.0, 760.0]
    for _ in range(4):
        n, classes = 4, 7
        z = rng.standard_normal((n, classes)) - 3.0
        z[:, 0] = rng.choice(gaps, n)
        for i in range(n):
            spots = [2, *rng.choice([1, 3, 4, 5, 6], 2, replace=False)]
            z[i, spots] = z[i, 0] - 512.0 - half
        z[0, 1:] = -1e9
        z[0, 2] = z[0, 0] - 512.0 - half
        t = rng.random((n, classes))
        z, t = z.astype(dtype), t.astype(dtype)
        for row in z:
            assert Fraction(float(row[0])) - Fraction(float(row[2])) == 512 + Fraction(
                half
            )
        x = mt.Tensor(z, dtype=dtype, requires_grad=True)
        target = mt.Tensor(t, dtype=dtype, requires_grad=True)
        F.cross_entropy(x, target, reduction=reduction).backward()
        g = np.asarray(1.0, dtype=dtype)
        want = _dense_slopes(z, t, reduction, g, dtype)
        for got, expected in zip((x.grad, target.grad), want):
            got = got.numpy().astype(np.float64)
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))


# Rows whose first logit has all of the mass but what no float can hold: the
# others' shares are below every one, and above nothing. Their differences from
# the first leave the float64 nearest each a rest of any size, or lie past
# float64 altogether.
_DEEPEST = [
    ("float64", [1e308, -1e308]),
    ("float64", [1e308, -1e308, 5e307]),
    ("float64", [1e300, -1e290, 3.0]),
    ("float32", [5.0, -3.4028234663852886e38]),
    ("float32", [1e10, -3e38]),
    ("float32", [3.4e38, -1e10]),
    ("float32", [3.4e38, 1e25, 1.0]),
    ("float32", [3.4e38, -3.4e38, 0.0]),
]


def _signed(values):
    return [(v, math.copysign(1.0, v)) for v in values]


@pytest.mark.parametrize("dtype,row", _DEEPEST)
@pytest.mark.parametrize("g", [1.0, -1.5])
@pytest.mark.parametrize("smoothing", [0.0, 0.25])
def test_the_deepest_classes_keep_their_signs(dtype, row, g, smoothing):
    # `p_c - τ_c` times `g`, the first class's share just below one.
    tiny = Decimal("1e-9999") * Decimal(g)
    for t in range(len(row)):
        x = mt.Tensor([row], dtype=dtype, requires_grad=True)
        target = mt.Tensor([t], dtype="int64")
        (F.cross_entropy(x, target, label_smoothing=smoothing) * g).backward()
        want = []
        for c in range(len(row)):
            aim = Fraction(smoothing) / len(row) + (1 - Fraction(smoothing)) * (c == t)
            whole, small = (1 - aim, -tiny) if c == 0 else (-aim, tiny)
            want.append(_nudged(Fraction(g) * whole, small, dtype))
        assert _signed(x.grad.tolist()[0]) == _signed(want), t


@pytest.mark.parametrize("dtype,row", _DEEPEST)
@pytest.mark.parametrize("g", [1.0, -1.5])
def test_the_deepest_classes_against_scores_keep_their_signs(dtype, row, g):
    # `T p_c - t_c` and `-log p_c`, times `g`.
    tiny = Decimal("1e-9999") * Decimal(g)
    exact = [Fraction(v) for v in mt.Tensor(row, dtype=dtype).tolist()]
    for t in (*np.eye(len(row)).tolist(), [0.5, 0.375, 0.125][: len(row)]):
        x = mt.Tensor([row], dtype=dtype, requires_grad=True)
        target = mt.Tensor([t], dtype=dtype, requires_grad=True)
        (F.cross_entropy(x, target) * g).backward()
        logits, scores = [], []
        for c, mine in enumerate(Fraction(v) for v in t):
            whole, small = (
                (sum(map(Fraction, t)) - mine, -tiny) if c == 0 else (-mine, tiny)
            )
            logits.append(_nudged(Fraction(g) * whole, small, dtype))
            scores.append(_nudged(Fraction(g) * (exact[0] - exact[c]), tiny, dtype))
        assert _signed(x.grad.tolist()[0]) == _signed(logits), t
        assert _signed(target.grad.tolist()[0]) == _signed(scores), t
