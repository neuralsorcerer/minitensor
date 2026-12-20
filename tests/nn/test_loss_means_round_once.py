# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A loss's mean is its exact terms' sum over their count, rounded once.

`focal_loss`, both binary cross entropies, `kl_div` and `log_cosh_loss` took
the sum of their terms, rounded, and divided it, rounding again: a fifth to
two-fifths of the means were not the nearest float. A float32 count was itself
rounded to float32, so a mean over 2^24 + 1 terms divided by 2^24. Each mean
is now the float nearest the exact mean of the exact terms: `cross_entropy`'s
from the logits themselves, which `test_cross_entropy_loss_rounds_once`
checks, `focal_loss`'s, which `test_focal_loss_keeps_its_digits` checks, and
those of `kl_div`, `log_cosh_loss` and both binary cross entropies, which
their own `..._rounds_once` tests check.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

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
