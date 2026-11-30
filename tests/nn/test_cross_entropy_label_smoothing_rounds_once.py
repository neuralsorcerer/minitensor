# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`cross_entropy` with label smoothing against exact values.

Smoothing `ε` of each target over the `C` classes trains row `i` against
`τ_c = (1 - ε) w_t [c = t] + (ε / C) w_c`, `w` the class weights, and its
slopes are `A p_c - τ_c` for `A` their sum. Through `log_softmax`'s values and
`nll_loss`, rounded at each step, half the gradient's entries were not the
nearest float. Each slope, times the incoming gradient and over the weights'
total for a mean, is now the float nearest its exact value; and the loss the
float nearest `Σ_c τ_c l_c`, `l_c = -log p_c` as rounded, summed and over the
total for a mean. A class the smoothing puts no mass on adds nothing.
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
    """The float of `dtype` nearest `value`, ties to even; infinities as they are."""

    if isinstance(value, float) and math.isinf(value):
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


def _targets(t, w, eps, classes):
    """Each kept row's `τ` and their sum `A`, exactly."""

    eps = Fraction(eps)
    weight = [Fraction(1)] * classes if w is None else [Fraction(float(v)) for v in w]
    total = sum(weight)
    rows = {}
    for i, k in enumerate(t):
        if k == IGNORE:
            continue
        tau = [
            (1 - eps) * weight[k] * (1 if c == k else 0) + eps / classes * weight[c]
            for c in range(classes)
        ]
        rows[i] = (tau, (1 - eps) * weight[k] + eps / classes * total)
    kept = sum(weight[k] for k in t if k != IGNORE)
    return rows, kept


def _slopes(z, t, w, eps, reduction, g, dtype):
    rows, kept = _targets(t, w, eps, z.shape[1])
    out = np.zeros(z.shape)
    with decimal.localcontext(prec=80, Emax=10**6, Emin=-(10**6)):
        for i, (tau, whole) in rows.items():
            row = [Decimal(float(v)) for v in z[i]]
            top = max(row)
            e = [Decimal(0) if v.is_infinite() else (v - top).exp() for v in row]
            total = sum(e)
            gi = Fraction(float(g if np.ndim(g) == 0 else g[i]))
            scale = gi / (kept if reduction == "mean" else 1)
            for c in range(len(row)):
                slope = whole * Fraction(e[c] / total) - tau[c]
                out[i, c] = _nearest(slope * scale, dtype)
    return out


def _losses(log_p, t, w, eps, reduction, dtype):
    rows, kept = _targets(t, w, eps, log_p.shape[1])
    each = []
    for i in range(len(t)):
        if i not in rows:
            each.append(Fraction(0))
            continue
        total = Fraction(0)
        for c, tau in enumerate(rows[i][0]):
            if tau == 0:
                continue
            if math.isinf(float(log_p[i, c])):
                total = math.inf
                break
            total += tau * -Fraction(float(log_p[i, c]))
        each.append(total)
    if reduction == "none":
        return [_nearest(v, dtype) for v in each]
    if math.inf in each:
        return math.inf
    total = sum(each)
    return _nearest(total / kept if reduction == "mean" else total, dtype)


def _case(rng, dtype, weighted, ignoring):
    n, c = int(rng.integers(3, 12)), int(rng.integers(2, 9))
    z = rng.standard_normal((n, c)) * float(rng.choice([1.0, 3.0, 20.0]))
    t = rng.integers(0, c, n)
    if rng.random() < 0.5:
        z[np.arange(n), t] += rng.uniform(5, 30, n)
    if ignoring:
        t[rng.random(n) < 0.3] = IGNORE
    w = (rng.random(c) * 2 + 0.05).astype(dtype) if weighted else None
    return z.astype(dtype), t, w


def _run(z, t, w, eps, dtype, reduction, rng):
    x = mt.Tensor(z, dtype=dtype, requires_grad=True)
    weight = None if w is None else mt.Tensor(w, dtype=dtype)
    loss = F.cross_entropy(
        x,
        mt.Tensor(t, dtype="int64"),
        reduction=reduction,
        weight=weight,
        label_smoothing=eps,
    )
    if reduction == "none":
        g = rng.standard_normal(len(t)).astype(dtype)
        (loss * mt.Tensor(g, dtype=dtype)).sum().backward()
    else:
        g = np.asarray(-2.5, dtype=dtype)
        (loss * -2.5).backward()
    return loss.numpy(), x.grad.numpy().astype(np.float64), g


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("ignoring", [False, True], ids=["all", "ignoring"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_slopes_and_losses_are_the_nearest_floats(dtype, weighted, ignoring, reduction):
    rng = np.random.default_rng(901)
    for eps in (0.001, 0.1, 0.3, 1.0):
        z, t, w = _case(rng, dtype, weighted, ignoring)
        if not (t != IGNORE).any():
            continue
        loss, got, g = _run(z, t, w, eps, dtype, reduction, rng)
        np.testing.assert_array_equal(got, _slopes(z, t, w, eps, reduction, g, dtype))
        log_p = F.log_softmax(mt.Tensor(z, dtype=dtype), dim=1).numpy()
        want = _losses(log_p, t, w, eps, reduction, dtype)
        np.testing.assert_array_equal(np.asarray(loss, np.float64), np.asarray(want))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_masked_class(dtype):
    # A class masked to -inf has no probability: smoothing puts mass on it,
    # and the loss is infinite, while its slope stays finite.
    z = np.array([[1.0, -np.inf, 0.5], [2.0, 0.0, -1.0]], dtype=dtype)
    t = np.array([0, 2])
    rng = np.random.default_rng(907)
    loss, got, g = _run(z, t, None, 0.1, dtype, "mean", rng)
    assert float(loss) == math.inf
    np.testing.assert_array_equal(got, _slopes(z, t, None, 0.1, "mean", g, dtype))
    # A weight of zero on that class puts no mass there.
    w = np.array([1.0, 0.0, 2.0], dtype=dtype)
    loss, got, g = _run(z, t, w, 0.1, dtype, "mean", rng)
    log_p = F.log_softmax(mt.Tensor(z, dtype=dtype), dim=1).numpy()
    assert float(loss) == _losses(log_p, t, w, 0.1, "mean", dtype)
    np.testing.assert_array_equal(got, _slopes(z, t, w, 0.1, "mean", g, dtype))
