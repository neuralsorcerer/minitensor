# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`cross_entropy` against a score per class under label smoothing, against
exact values.

Each row trains against `τ_c = (1 - ε) t_c + ε / C`. The scores were
smoothed before the kernel saw them, `t (1 - ε) + ε / C` rounded twice in the
scores' dtype, so that the loss and both gradients were exact only for
targets a rounding or two away. The kernel now smooths them itself: the
loss, the slopes in the logits, `(A p_c - τ_c) g / n` for `A` the sum of the
`τ`, and in the scores, `(1 - ε) (log S - d_c) g / n`, are each the float
nearest its exact value. Class indices given as floats are smoothed as
integer ones are.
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
    1e-400, and otherwise `whole` moved past by `small`'s sign."""

    if small == 0:
        return _nearest(whole, dtype)
    if abs(small) >= Decimal("1e-400"):
        return _nearest(whole + Fraction(small), dtype)
    if whole == 0:
        return math.copysign(0.0, float(Decimal(1).copy_sign(small)))
    delta = abs(whole) * Fraction(1, 2**300)
    return _nearest(whole + (delta if small > 0 else -delta), dtype)


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _expected(z, t, epsilon, reduction, g, dtype):
    """The loss and both gradients, each as an exact part and a small one."""

    n, classes = z.shape
    eps = Fraction(float(epsilon))
    divisor = n if reduction == "mean" else 1
    losses, gz, gt = [], np.zeros(z.shape), np.zeros(z.shape)
    with decimal.localcontext(prec=80, Emax=10**10, Emin=-(10**10)):
        for i in range(n):
            exact = [Fraction(float(v)) for v in z[i]]
            top = max(exact)
            first = exact.index(top)
            e = [(Decimal(float(v)) - Decimal(float(z[i][first]))).exp() for v in z[i]]
            rest = sum((e[j] for j in range(classes) if j != first), Decimal(0))
            s = 1 + rest
            log_s = rest - rest * rest / 2 + rest**3 / 3
            if rest >= Decimal("1e-30"):
                log_s = s.ln()
            tau = [(1 - eps) * Fraction(float(v)) + eps / classes for v in t[i]]
            mass = sum(tau)
            losses.append(
                (
                    -sum(w * (v - top) for w, v in zip(tau, exact)),
                    _decimal(mass) * log_s,
                )
            )
            gi = Fraction(float(g if np.ndim(g) == 0 else g[i]))
            scale = gi / divisor
            factor = _decimal(scale)
            for c in range(classes):
                if c == first:
                    logit = (mass - tau[c], -_decimal(mass) * rest / s)
                else:
                    logit = (-tau[c], _decimal(mass) * e[c] / s)
                gz[i, c] = _nudged(scale * logit[0], logit[1] * factor, dtype)
                keep = 1 - eps
                gt[i, c] = _nudged(
                    scale * keep * (top - exact[c]),
                    _decimal(keep) * log_s * factor,
                    dtype,
                )
                if keep == 0:
                    # An exact zero slope, `+0` times the incoming gradient.
                    gt[i, c] = 0.0 * float(gi)
    if reduction == "none":
        loss = np.array([_nudged(w, s, dtype) for w, s in losses])
    else:
        with decimal.localcontext(prec=80, Emax=10**10, Emin=-(10**10)):
            whole = sum(w for w, _ in losses) / divisor
            small = sum((s for _, s in losses), Decimal(0)) / divisor
            loss = np.array(_nudged(whole, small, dtype))
    return loss, gz, gt


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("epsilon", [0.1, 0.25, 1.0 / 3.0, 1.0])
def test_scores_smoothed_in_the_kernel(dtype, reduction, epsilon):
    rng = np.random.default_rng(1283)
    for trial in range(8):
        n, k = int(rng.integers(1, 5)), int(rng.integers(2, 8))
        z = rng.standard_normal((n, k)) * rng.choice([1.0, 5.0, 30.0])
        if trial % 4 == 0:
            t = np.zeros((n, k))
            t[np.arange(n), rng.integers(0, k, n)] = 1.0
        elif trial % 4 == 1:
            t = rng.random((n, k))
            t /= t.sum(1, keepdims=True)
        elif trial % 4 == 2:
            t = rng.random((n, k)) * (rng.random((n, k)) < 0.5) * 3
        else:
            # Far apart, all of each score on the largest.
            hot = rng.integers(0, k, n)
            z[np.arange(n), hot] += rng.choice([700.0, 760.0, 1300.0], n)
            t = np.zeros((n, k))
            t[np.arange(n), hot] = 1.0
        z, t = z.astype(dtype), t.astype(dtype)
        x = mt.Tensor(z, dtype=dtype, requires_grad=True)
        target = mt.Tensor(t, dtype=dtype, requires_grad=True)
        loss = F.cross_entropy(x, target, reduction=reduction, label_smoothing=epsilon)
        if reduction == "none":
            g = rng.standard_normal(n).astype(dtype)
            (loss * mt.Tensor(g, dtype=dtype)).sum().backward()
        else:
            g = np.asarray(-1.5, dtype=dtype)
            (loss * -1.5).backward()
        want = _expected(z, t, epsilon, reduction, g, dtype)
        got = (loss.numpy(), x.grad.numpy(), target.grad.numpy())
        for value, expected in zip(got, want):
            value = np.asarray(value).astype(np.float64)
            np.testing.assert_array_equal(value, expected)
            np.testing.assert_array_equal(np.signbit(value), np.signbit(expected))


def test_an_incoming_gradient_among_the_subnormals():
    # `(1 - ε) g` below 2^-960, where the error of that product lies past the
    # least subnormal: the slopes in the scores, which logits far apart lift
    # back into the normal range, are taken in whole numbers, and each slope
    # is the nearest float.
    rng = np.random.default_rng(1291)
    z = rng.standard_normal((4, 5)) * np.array([[1e40], [1e100], [3.0], [1e20]])
    z[2, 1] += 760.0
    t = rng.random((4, 5))
    t /= t.sum(1, keepdims=True)
    t[2] = [0.0, 1.0, 0.0, 0.0, 0.0]
    g = np.array([1e-310, 3e-312, 5e-324, 1e-300])
    x = mt.Tensor(z, dtype="float64", requires_grad=True)
    target = mt.Tensor(t, dtype="float64", requires_grad=True)
    loss = F.cross_entropy(x, target, reduction="none", label_smoothing=0.1)
    (loss * mt.Tensor(g, dtype="float64")).sum().backward()
    _, gz, gt = _expected(z, t, 0.1, "none", g, "float64")
    for value, expected in ((x.grad.numpy(), gz), (target.grad.numpy(), gt)):
        np.testing.assert_array_equal(value, expected)
        np.testing.assert_array_equal(np.signbit(value), np.signbit(expected))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_float_indices_smoothed_as_integer_ones(dtype, reduction):
    rng = np.random.default_rng(1289)
    z = rng.standard_normal((6, 5)).astype(dtype)
    labels = rng.integers(0, 5, 6)
    results = []
    for target in (labels.astype("int64"), labels.astype(dtype)):
        x = mt.Tensor(z, dtype=dtype, requires_grad=True)
        loss = F.cross_entropy(
            x, mt.Tensor(target), reduction=reduction, label_smoothing=0.2
        )
        loss.sum().backward()
        results.append((loss.numpy(), x.grad.numpy()))
    for left, right in zip(*results):
        np.testing.assert_array_equal(left, right)
