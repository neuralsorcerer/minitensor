# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`cross_entropy` with class weights or an ignored index, against exact values.

With `weight` or `ignore_index`, the gradient went through `log_softmax`'s
values and `nll_loss`, rounded at each: a fifth of its entries were not the
nearest float. Each row's slopes `w (p_c - [c = t]) g`, over the weights' total
for a mean, are now each the float nearest the exact value, as they are without
either, whatever the weights and their total. An ignored row takes no part, and
the loss is the nearest float to its rows' rounded terms weighed and summed.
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


def _slopes(z, t, w, reduction, g, dtype):
    """Each slope's nearest float: `w_t g (p_c - [c = t])`, over the total
    weight kept for a mean, the target's as minus the others' share."""

    kept = [i for i in range(len(t)) if t[i] != IGNORE]
    weight = [
        (
            Fraction(0)
            if t[i] == IGNORE
            else Fraction(1) if w is None else Fraction(float(w[t[i]]))
        )
        for i in range(len(t))
    ]
    total = sum(weight[i] for i in kept)
    out = np.zeros(z.shape)
    with decimal.localcontext(prec=60, Emax=10**6, Emin=-(10**6)):
        for i in kept:
            row = [Decimal(float(v)) for v in z[i]]
            top = max(row)
            e = [(v - top).exp() for v in row]
            whole = sum(e)
            gi = Fraction(float(g if np.ndim(g) == 0 else g[i]))
            scale = weight[i] * gi / (total if reduction == "mean" else 1)
            for c in range(len(row)):
                if c == t[i]:
                    share = -Fraction(
                        sum(e[j] for j in range(len(row)) if j != c) / whole
                    )
                else:
                    share = Fraction(e[c] / whole)
                out[i, c] = _nearest(scale * share, dtype)
    return out


def _case(rng, dtype, weighted):
    n, c = int(rng.integers(4, 24)), int(rng.integers(2, 9))
    z = (rng.standard_normal((n, c)) * 3).astype(dtype)
    t = rng.integers(0, c, n)
    t[rng.random(n) < 0.3] = IGNORE
    w = (rng.random(c) * 2 + 0.1).astype(dtype) if weighted else None
    return z, t, w


def _run(z, t, w, dtype, reduction, rng):
    x = mt.Tensor(z, dtype=dtype, requires_grad=True)
    weight = None if w is None else mt.Tensor(w, dtype=dtype)
    loss = F.cross_entropy(
        x, mt.Tensor(t, dtype="int64"), reduction=reduction, weight=weight
    )
    if reduction == "none":
        g = rng.standard_normal(len(t)).astype(dtype)
        (loss * mt.Tensor(g, dtype=dtype)).sum().backward()
    else:
        g = np.asarray(0.7, dtype=dtype)
        (loss * 0.7).backward()
    return loss, x.grad.numpy().astype(np.float64), g


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("weighted", [False, True], ids=["ignoring", "weighted"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_slopes_are_the_nearest_floats(dtype, weighted, reduction):
    rng = np.random.default_rng(801)
    for _ in range(10):
        z, t, w = _case(rng, dtype, weighted)
        _, got, g = _run(z, t, w, dtype, reduction, rng)
        np.testing.assert_array_equal(got, _slopes(z, t, w, reduction, g, dtype))
        assert not np.signbit(got[t == IGNORE]).any() or reduction == "none"


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("weighted", [False, True], ids=["ignoring", "weighted"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_the_loss_weighs_the_rows_rounded_terms(dtype, weighted, reduction):
    rng = np.random.default_rng(809)
    for _ in range(10):
        z, t, w = _case(rng, dtype, weighted)
        loss, _, _ = _run(z, t, w, dtype, reduction, rng)
        kept = t != IGNORE
        # Each row's term `-log p_t`, rounded, from the unweighted loss.
        safe = np.where(kept, t, 0)
        terms = F.cross_entropy(
            mt.Tensor(z, dtype=dtype), mt.Tensor(safe, dtype="int64"), reduction="none"
        ).numpy()
        weight = [float(w[k]) if weighted else 1.0 for k in safe]
        if reduction == "none":
            want = [
                _nearest(Fraction(float(v)) * Fraction(wk), dtype) if keep else 0.0
                for v, wk, keep in zip(terms, weight, kept)
            ]
            np.testing.assert_array_equal(loss.numpy(), want)
            continue
        total = sum(Fraction(wk) for wk, keep in zip(weight, kept) if keep)
        exact = sum(
            Fraction(float(v)) * Fraction(wk)
            for v, wk, keep in zip(terms, weight, kept)
            if keep
        )
        want = _nearest(exact / total if reduction == "mean" else exact, dtype)
        assert loss.item() == want


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_no_weight_kept(dtype):
    z = np.array([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0], [2.0, 2.0, 2.0]], dtype=dtype)
    # A class of no weight, and the rest ignored: a mean over nothing.
    w = mt.Tensor([0.0, 1.0, 1.0], dtype=dtype)
    x = mt.Tensor(z, dtype=dtype, requires_grad=True)
    loss = F.cross_entropy(x, mt.Tensor([0, IGNORE, 0], dtype="int64"), weight=w)
    loss.backward()
    assert math.isnan(loss.item())
    grad = x.grad.numpy()
    assert np.isnan(grad[[0, 2]]).all() and (grad[1] == 0).all()
    # Nothing kept at all.
    x = mt.Tensor(z, dtype=dtype, requires_grad=True)
    loss = F.cross_entropy(x, mt.Tensor([IGNORE] * 3, dtype="int64"))
    loss.backward()
    assert math.isnan(loss.item()) and (x.grad.numpy() == 0).all()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_weights_far_from_one_and_totals_past_one_float(dtype):
    # Confident rows, weights from 1e-30 to 1e20, and float64 weights whose
    # total takes two floats to hold.
    rng = np.random.default_rng(821)
    for scale in (1e-30, 1e-3, 7.0, 1e20):
        z, t, w = _case(rng, dtype, True)
        z[np.arange(len(t)), np.abs(t) % z.shape[1]] += 30
        w = (w * scale).astype(dtype)
        for reduction in ("mean", "sum"):
            _, got, g = _run(z, t, w, dtype, reduction, rng)
            np.testing.assert_array_equal(got, _slopes(z, t, w, reduction, g, dtype))
    z = rng.standard_normal((40, 3)).astype(dtype)
    t = np.arange(40) % 3
    w = np.array([0.1, 0.2, 0.7], dtype=dtype)
    _, got, g = _run(z, t, w, dtype, "mean", rng)
    np.testing.assert_array_equal(got, _slopes(z, t, w, "mean", g, dtype))
