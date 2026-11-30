# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""nll_loss's sum and mean against exact values.

Over the positions kept, with `p` the log-probability picked out and `w` its
class's weight (one without `weight`), the sum is `sum(-w p)` and the mean
`sum(-w p) / sum(w)`; their gradients in `p` are `-w g` and `-w g / sum(w)`.
Formed as products, a sum and a quotient each rounded on its own, the mean was
not the nearest float for a quarter to a third of batches, a weighted sum or
mean for a third to a half, and a weighted mean's gradient for a third of its
entries. Each is now the float nearest its exact value.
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


def _loss(x, t, w, dtype, reduction, scale=1.0):
    """The loss of `x` against `t`, its value, and the gradient in `x` of the
    loss times `scale`."""

    xt = mt.Tensor(np.asarray(x, dtype=dtype), dtype=dtype, requires_grad=True)
    weight = None if w is None else mt.Tensor(np.asarray(w, dtype=dtype), dtype=dtype)
    loss = F.nll_loss(
        xt, mt.Tensor(np.asarray(t), dtype="int64"), weight=weight, reduction=reduction
    )
    (loss * scale).backward()
    return float(loss.item()), xt.grad.numpy()


def _check(x, t, w, dtype, reduction, scale=1.0):
    x = np.asarray(x, dtype=dtype)
    t = np.asarray(t)
    value, grad = _loss(x, t, w, dtype, reduction, scale)
    flat_t = t.reshape(-1)
    rows = np.moveaxis(x, 1, -1).reshape(-1, x.shape[1])
    grads = np.moveaxis(grad, 1, -1).reshape(-1, x.shape[1])
    kept = [int(c) != -100 for c in flat_t]
    per_class = None if w is None else np.asarray(w, dtype=dtype)
    shares = [
        (
            Fraction(0)
            if not keep
            else Fraction(1) if per_class is None else Fraction(float(per_class[c]))
        )
        for c, keep in zip(flat_t, kept)
    ]
    total = sum(shares)
    exact = sum(
        -Fraction(float(row[c])) * s
        for row, c, s, keep in zip(rows, flat_t, shares, kept)
        if keep
    )
    mean = reduction == "mean"
    if mean and total == 0:
        assert math.isnan(value)
        return
    want = _nearest(exact / total if mean else exact, dtype)
    assert value == want, (value, want)
    g = Fraction(float(np.asarray(scale, dtype=dtype)))
    for row, c, s, keep in zip(grads, flat_t, shares, kept):
        if not keep:
            continue
        slope = -s * g / total if mean else -s * g
        assert float(row[c]) == _nearest(slope, dtype), (float(row[c]), slope)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("ignore", [False, True], ids=["all", "ignoring"])
def test_values_and_gradients_are_the_nearest_floats(
    dtype, reduction, weighted, ignore
):
    rng = np.random.default_rng(401)
    for scale in (1.0, 0.7, -3.0):
        for n, c in ((12, 5), (40, 7), (3, 300)):
            logits = rng.standard_normal((n, c)) * 3
            x = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            t = rng.integers(0, c, n)
            if ignore:
                t[rng.random(n) < 0.3] = -100
            w = rng.random(c) * 2 if weighted else None
            _check(x, t, w, dtype, reduction, scale)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_targets_over_positions(dtype, reduction):
    rng = np.random.default_rng(409)
    x = rng.standard_normal((2, 4, 3, 5)) * 2
    t = rng.integers(0, 4, (2, 3, 5))
    t[0, 1, 2] = t[1, 2, 0] = -100
    _check(x, t, rng.random(4) * 2, dtype, reduction, 0.3)


@pytest.mark.parametrize(
    "dtype, reduction, x, t, w",
    [
        # A mean, a weighted sum and a weighted mean that rounded twice.
        (
            "float32",
            "mean",
            [[1.38, 3.29, 1.32], [-5.21, 3.62, 1.79], [-2.15, 2.32, 1.46]],
            [0, 0, 2],
            None,
        ),
        (
            "float64",
            "mean",
            [[-2.56, -0.0, 1.78], [1.87, 3.5, 1.03], [-0.38, -1.04, 4.22]],
            [2, 1, 0],
            None,
        ),
        (
            "float32",
            "sum",
            [[0.67, 0.44, -4.91], [-2.73, -0.29, -3.78], [-0.39, 0.38, 0.14]],
            [2, 0, 0],
            [1.64, 1.37, 1.57],
        ),
        (
            "float64",
            "sum",
            [[-2.75, 0.58, -0.77], [3.41, 0.14, 0.05], [-2.86, 1.88, -4.14]],
            [0, 0, 1],
            [1.68, 1.45, 0.73],
        ),
        (
            "float32",
            "mean",
            [[-3.27, 2.93, -2.01], [3.52, -4.29, 3.66], [-0.08, -4.99, -1.26]],
            [2, 0, 2],
            [1.44, 1.67, 0.56],
        ),
        # Weighted means whose gradients rounded twice.
        (
            "float32",
            "mean",
            [[-0.86, -3.13, 0.92], [-9.98, 2.76, 1.97], [-6.56, 0.25, -3.86]],
            [2, 2, 1],
            [1.7, 0.34, 1.93],
        ),
        (
            "float64",
            "mean",
            [[2.47, 10.19, -4.0], [-5.0, 2.36, -3.36], [-2.02, -1.39, 2.13]],
            [2, 2, 0],
            [1.52, 1.19, 1.84],
        ),
    ],
)
def test_batches_that_rounded_twice(dtype, reduction, x, t, w):
    _check(x, t, w, dtype, reduction)


@pytest.mark.parametrize("dtype", DTYPES)
def test_ignored_positions_empty_batches_and_infinities(dtype):
    x = [[-1.0, -2.0], [-0.5, -3.0]]
    # Nothing kept: a sum of nothing, and a mean of nothing over no weight.
    value, grad = _loss(x, [-100, -100], None, dtype, "sum")
    assert value == 0.0 and not math.copysign(1.0, value) < 0
    assert (grad == 0).all() and not np.signbit(grad).any()
    value, grad = _loss(x, [-100, -100], None, dtype, "mean")
    assert math.isnan(value)
    empty = np.zeros((0, 3))
    value, grad = _loss(empty, np.zeros(0, dtype=np.int64), None, dtype, "sum")
    assert value == 0.0 and grad.shape == (0, 3)
    value, _ = _loss(empty, np.zeros(0, dtype=np.int64), None, dtype, "mean")
    assert math.isnan(value)
    # An impossible class costs everything, and its slope stays the weight's.
    x = [[-math.inf, -2.0], [-0.5, 0.0]]
    for reduction, slope in (("sum", -3.0), ("mean", -1.5)):
        value, grad = _loss(x, [0, 1], None, dtype, reduction, 3.0)
        assert value == math.inf
        assert grad.tolist() == [[slope, 0.0], [0.0, slope]]
    # A certain prediction costs nothing, a zero of no sign.
    for reduction in ("sum", "mean"):
        value, _ = _loss([[0.0, -2.0], [-0.5, 0.0]], [0, 1], None, dtype, reduction)
        assert value == 0.0 and math.copysign(1.0, value) == 1.0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_the_weight_still_has_its_gradient(dtype, reduction):
    rng = np.random.default_rng(419)
    x = rng.standard_normal((9, 4)) * 2
    t = np.array([0, 2, 1, -100, 2, 0, 3, 3, 1])
    w = rng.random(4) * 2
    xt = mt.Tensor(x, dtype=dtype, requires_grad=True)
    wt = mt.Tensor(w, dtype=dtype, requires_grad=True)
    F.nll_loss(
        xt, mt.Tensor(t, dtype="int64"), weight=wt, reduction=reduction
    ).backward()
    xs = np.asarray(x, dtype=dtype).astype(np.float64)
    ws = np.asarray(w, dtype=dtype).astype(np.float64)
    picked = np.array([xs[i, c] if c != -100 else 0.0 for i, c in enumerate(t)])
    shares = np.array([ws[c] if c != -100 else 0.0 for c in t])
    loss = -(picked * shares).sum() / (shares.sum() if reduction == "mean" else 1.0)
    want = np.zeros(4)
    for i, c in enumerate(t):
        if c != -100:
            want[c] += (
                (-picked[i] - loss) / shares.sum()
                if reduction == "mean"
                else -picked[i]
            )
    tolerance = 1e-6 if dtype == "float32" else 1e-14
    np.testing.assert_allclose(wt.grad.numpy(), want, rtol=tolerance, atol=tolerance)
