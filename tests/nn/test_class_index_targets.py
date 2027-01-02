# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Class-index targets, read by one rule in every loss that takes them.

`cross_entropy` and `focal_loss` read their indices in the engine, and
`nll_loss`, and `cross_entropy` with a class weight that asks for a gradient, in
Python: a fractional class was truncated there, a boolean counted as a class, a
target of the wrong length failed somewhere in an indexing operation, and an
index past the classes named neither the loss nor its classes. Each of them is
now refused alike, whichever way the loss is computed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

CLASSES = 3
LOGITS = np.array(
    [[0.5, -1.0, 2.0], [1.0, 0.25, -0.5], [0.0, 3.0, 1.0], [0.75, 1.5, -2.0]]
)


def _weight(kind):
    if kind is None:
        return {}
    weight = mt.tensor([0.5, 2.0, 1.25], dtype="float32")
    return {"weight": weight.requires_grad_(kind == "learned")}


#: Each loss against class indices, and the class weights it is computed with.
LOSSES = [("focal_loss", None)] + [
    (name, kind)
    for name in ("nll_loss", "cross_entropy")
    for kind in (None, "fixed", "learned")
]

BAD = {
    "too few": ([0, 1, 2], "int64", r"must have shape \[4\], but the target is \[3\]"),
    "too many": ([0, 1, 2, 1, 0], "int64", r"shape \[4\], but the target is \[5\]"),
    "past the classes": ([0, 1, 3, 1], "int64", "class index 3 is out of range"),
    "past the classes, in int32": ([0, 1, 3, 1], "int32", "index 3 is out of range"),
    "past the classes, as a float": ([0, 1, 7, 1], "float32", "index 7 is out of"),
    "negative": ([0, -1, 2, 1], "int64", "class index -1 is negative"),
    "a fraction": ([0, 1, 2, 0.5], "float32", "class index 0.5 is not a whole number"),
    "not a number": ([0, 1, 2, math.nan], "float64", "class index NaN is not a whole"),
    "infinite": ([0, 1, 2, math.inf], "float64", "class index inf is"),
    "boolean": ([True, False, True, True], "bool", "class indices are numbers, got"),
}


@pytest.mark.parametrize(("name", "kind"), LOSSES)
@pytest.mark.parametrize("bad", BAD)
def test_a_bad_class_index_is_refused_by_every_loss_alike(name, kind, bad):
    values, dtype, message = BAD[bad]
    target = mt.tensor(np.array(values), dtype=dtype)
    logits = mt.tensor(LOGITS, dtype="float32")
    with pytest.raises(ValueError, match=message) as raised:
        getattr(F, name)(logits, target, **_weight(kind))
    assert f"{name}: " in str(raised.value)
    if "index" in message:
        assert f"{CLASSES} classes" in str(raised.value)


@pytest.mark.parametrize(("name", "kind"), LOSSES)
@pytest.mark.parametrize("dtype", ["int32", "int64", "bool"])
def test_scores_that_are_no_floats_are_refused(name, kind, dtype):
    scores = mt.tensor(np.ones((2, CLASSES)), dtype=dtype)
    with pytest.raises(ValueError, match="floating point predictions"):
        getattr(F, name)(scores, mt.tensor([0, 1]), **_weight(kind))


def _classes(shape, axis):
    """Scores of `shape`, a class for each position, and two of them left out."""

    rng = np.random.default_rng(len(shape) * 10 + axis % len(shape))
    scores = rng.standard_normal(shape)
    target = rng.integers(0, shape[axis], np.delete(shape, axis % len(shape)))
    if target.size > 3:
        target.reshape(-1)[[1, 3]] = -100
    return scores, target


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("smoothing", [0.0, 0.2])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize(
    ("shape", "axis"),
    [((6, 3), 1), ((3, 6), 0), ((4, 3, 5), 1), ((4, 5, 3), -1), ((3,), 0), ((3,), -1)],
)
def test_a_weight_that_learns_changes_no_answer(
    shape, axis, reduction, smoothing, dtype
):
    """Composed of operations that have its gradient, rather than taken in one:
    the same loss of the same shape, and the same slopes, a few roundings off."""

    scores, target = _classes(shape, axis)
    weights = np.array([0.5, 2.0, 1.25])
    answers = []
    for learned in (False, True):
        x = mt.tensor(scores, dtype=dtype, requires_grad=True)
        w = mt.tensor(weights, dtype=dtype, requires_grad=learned)
        loss = F.cross_entropy(
            x, mt.tensor(target), reduction, axis, weight=w, label_smoothing=smoothing
        )
        assert str(loss.dtype) == dtype
        loss.sum().backward()
        answers.append((loss.numpy(), x.grad.numpy()))
    close = 1e-6 if dtype == "float32" else 1e-14
    for got, want in zip(answers[1], answers[0], strict=True):
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=close, atol=close)

    # And the slope in the weight is its difference quotient, the loss of each
    # class's weight being a line, or for a mean a quotient of two.
    step = 2.0**-20
    for c in range(len(weights)):
        moved = []
        for side in (step, -step):
            at = weights.copy()
            at[c] += side
            loss = F.cross_entropy(
                mt.tensor(scores, dtype="float64"),
                mt.tensor(target),
                reduction,
                axis,
                weight=mt.tensor(at, dtype="float64"),
                label_smoothing=smoothing,
            )
            moved.append(loss.sum().item())
        slope = (moved[0] - moved[1]) / (2 * step)
        np.testing.assert_allclose(w.grad.numpy()[c], slope, rtol=1e-5, atol=1e-6)


def test_a_learned_weight_of_another_width_keeps_the_scores_dtype():
    x = mt.tensor(LOGITS, dtype="float32", requires_grad=True)
    w = mt.tensor([0.5, 2.0, 1.25], dtype="float64", requires_grad=True)
    loss = F.cross_entropy(x, mt.tensor([0, 1, 2, 1]), weight=w)
    loss.backward()
    assert str(loss.dtype) == str(x.grad.dtype) == "float32"
    assert str(w.grad.dtype) == "float64"


def test_a_weight_asks_for_no_gradient_where_none_is_recorded():
    """The loss is then the kernel's own, to the bit."""

    x = mt.tensor(LOGITS, dtype="float32")
    target = mt.tensor([0, 1, 2, 1])
    w = mt.tensor([0.1, 0.7, 0.3], dtype="float32", requires_grad=True)
    with mt.no_grad():
        loss = F.cross_entropy(x, target, weight=w)
    assert not loss.requires_grad
    assert loss.item() == F.cross_entropy(x, target, weight=w.detach()).item()


def test_a_row_of_classes_without_a_batch():
    """One prediction takes one class index, a scalar, along `dim=0`."""

    row = mt.tensor(LOGITS[0], dtype="float64")
    for c in range(CLASSES):
        alone = F.cross_entropy(row, mt.tensor(c), dim=0)
        beside = F.cross_entropy(mt.tensor(LOGITS[:1]), mt.tensor([c]))
        assert tuple(alone.shape) == ()
        assert alone.item() == beside.item()
    with pytest.raises(ValueError, match="at least two dimensions"):
        F.focal_loss(row, mt.tensor(1))
