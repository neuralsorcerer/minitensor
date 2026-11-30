# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A position `ignore_index` drops is left out whole.

`nll_loss` and `cross_entropy` read an ignored position's log-probability at
a stand-in class and weighed it by zero. Where that was `-inf` -- a padding
row whose logits are all masked to `-inf` -- or NaN, `0 * inf` and `0 * NaN`
made the whole loss NaN, and its gradient with it. Nothing of an ignored
position now reaches the loss: the same loss and gradient as without it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

DTYPES = ("float32", "float64")
inf, nan = math.inf, math.nan


def _run(fn, x, t, **kwargs):
    xt = mt.Tensor(np.asarray(x), dtype=kwargs.pop("dtype"), requires_grad=True)
    loss = fn(xt, mt.Tensor(np.asarray(t), dtype="int64"), **kwargs)
    loss.sum().backward()
    return loss.numpy(), xt.grad.numpy()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_a_masked_padding_row_changes_nothing(dtype, reduction, smoothing, weighted):
    rng = np.random.default_rng(601)
    kept = rng.standard_normal((4, 5))
    targets = [3, 0, 4, 1]
    weight = mt.Tensor(rng.random(5) + 0.5, dtype=dtype) if weighted else None
    extra = {"weight": weight, "reduction": reduction, "dtype": dtype}
    if smoothing:
        extra["label_smoothing"] = smoothing
    want, want_grad = _run(F.cross_entropy, kept, targets, **extra)
    for padding in ([-inf] * 5, [nan] * 5, [0.0, -inf, 2.0, -inf, nan]):
        x = np.vstack([kept[:2], [padding], kept[2:]])
        t = targets[:2] + [-100] + targets[2:]
        got, grad = _run(F.cross_entropy, x, t, **extra)
        if reduction == "none":
            assert got[2] == 0.0 and not np.signbit(got[2])
            got = np.delete(got, 2)
        np.testing.assert_array_equal(got, want)
        assert (grad[2] == 0).all()
        np.testing.assert_array_equal(np.delete(grad, 2, axis=0), want_grad)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_nll_loss_leaves_an_ignored_position_out(dtype, reduction):
    rng = np.random.default_rng(607)
    kept = -rng.random((3, 4)) * 3
    targets = [2, 0, 3]
    want, want_grad = _run(F.nll_loss, kept, targets, reduction=reduction, dtype=dtype)
    for padding in ([-inf] * 4, [nan] * 4):
        x = np.vstack([kept[:1], [padding], kept[1:]])
        got, grad = _run(
            F.nll_loss,
            x,
            targets[:1] + [-100] + targets[1:],
            reduction=reduction,
            dtype=dtype,
        )
        if reduction == "none":
            assert got[1] == 0.0 and not np.signbit(got[1])
            got = np.delete(got, 1)
        np.testing.assert_array_equal(got, want)
        assert (grad[1] == 0).all()
        np.testing.assert_array_equal(np.delete(grad, 1, axis=0), want_grad)
