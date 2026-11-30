# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A loss's mean is its terms' exact sum over their count, rounded once.

`focal_loss`, both binary cross entropies, `kl_div` and `log_cosh_loss` took
the sum of their terms, rounded, and divided it, rounding again: a fifth to
two-fifths of the means were not the nearest float. A float32 count was itself
rounded to float32, so a mean over 2^24 + 1 terms divided by 2^24. Each mean,
and `kl_div`'s `batchmean`, is now the float nearest the exact sum of the terms
`reduction="none"` gives over the count. `cross_entropy`'s mean is the float
nearest the exact mean of its rows' losses from the logits themselves, which
`test_cross_entropy_loss_rounds_once` checks.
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


def _logits(rng, dtype):
    n, c = int(rng.integers(3, 40)), int(rng.integers(2, 9))
    return (
        mt.Tensor(rng.standard_normal((n, c)) * 3, dtype=dtype),
        mt.Tensor(rng.integers(0, c, n), dtype="int64"),
    )


def _probabilities(rng, dtype):
    n = int(rng.integers(3, 300))
    return (
        mt.Tensor(rng.random(n) * 0.98 + 0.01, dtype=dtype),
        mt.Tensor(rng.random(n), dtype=dtype),
    )


def _pairs(rng, dtype):
    n = int(rng.integers(3, 300))
    return (
        mt.Tensor(rng.standard_normal(n) * 2, dtype=dtype),
        mt.Tensor(rng.standard_normal(n) * 2, dtype=dtype),
    )


def _distributions(rng, dtype):
    n, c = int(rng.integers(3, 30)), int(rng.integers(2, 9))
    p, q = rng.random((n, c)) + 0.01, rng.random((n, c)) + 0.01
    return (
        mt.Tensor(p / p.sum(1, keepdims=True), dtype=dtype),
        mt.Tensor(q / q.sum(1, keepdims=True), dtype=dtype),
    )


LOSSES = {
    "focal_loss": (F.focal_loss, _logits),
    "binary_cross_entropy": (F.binary_cross_entropy, _probabilities),
    "binary_cross_entropy_with_logits": (F.binary_cross_entropy_with_logits, _pairs),
    "kl_div": (F.kl_div, _distributions),
    "log_cosh_loss": (F.log_cosh_loss, _pairs),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", list(LOSSES))
def test_the_mean_is_the_nearest_float(name, dtype):
    fn, make = LOSSES[name]
    rng = np.random.default_rng(701)
    reductions = ["mean", "batchmean"] if name == "kl_div" else ["mean"]
    for _ in range(25):
        args = make(rng, dtype)
        terms = fn(*args, reduction="none").numpy().astype(np.float64).reshape(-1)
        total = sum(Fraction(float(v)) for v in terms)
        for reduction in reductions:
            count = args[0].shape[0] if reduction == "batchmean" else terms.size
            got = float(fn(*args, reduction=reduction).item())
            assert got == _nearest(total / count, dtype), (reduction, got)


def test_a_float32_count_past_two_to_the_twenty_fourth_is_exact():
    n = 2**24 + 1
    x = mt.Tensor(np.zeros(n, np.float32), requires_grad=True)
    t = mt.Tensor(np.ones(n, np.float32))
    loss = F.binary_cross_entropy_with_logits(x, t)
    # Every term is the same, log 2 in float32, and so is their mean.
    term = F.binary_cross_entropy_with_logits(x[:1], t[:1], reduction="none")
    assert loss.item() == float(term.numpy()[0])
    loss.backward()
    assert float(x.grad.numpy()[0]) == _nearest(Fraction(-1, 2) / n, "float32")
