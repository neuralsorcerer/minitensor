# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`nll_loss` where a class weighed by nothing has a log-probability of
`-inf`.

The position adds nothing to the loss, where `0 * inf` made it NaN, the
whole loss with it. Its slope in `input` is `+0` times the incoming gradient;
in `weight` it is `+inf`, the slope of `-w p` at `p = -inf`, as the loss is
infinite for any weight but zero. A NaN log-probability still makes the loss
NaN.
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

# Row 0 weighs its target, class 1, by nothing beside a log-probability of
# -inf; rows 1 and 2 weigh theirs by 1 and 2.
_X = [[-0.5, -math.inf, -1.0], [-0.25, -2.0, -3.0], [-math.inf, -0.75, -0.5]]
_T = [1, 0, 2]
_W = [1.0, 0.0, 2.0]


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


def _run(dtype, reduction, x=_X, weight_grad=False):
    xt = mt.Tensor(np.asarray(x), dtype=dtype, requires_grad=True)
    w = mt.Tensor(np.asarray(_W), dtype=dtype, requires_grad=weight_grad)
    t = mt.Tensor(np.asarray(_T), dtype="int64")
    loss = F.nll_loss(xt, t, weight=w, reduction=reduction)
    (loss.sum() if reduction == "none" else loss).backward()
    return loss.numpy(), xt.grad.numpy(), (w.grad.numpy() if weight_grad else None)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_a_position_weighed_by_nothing_adds_nothing(dtype, reduction):
    loss, grad, _ = _run(dtype, reduction)
    # The other rows lose 1/4 and 2 * 1/2, over the weight kept, 3.
    if reduction == "none":
        np.testing.assert_array_equal(loss, [0.0, 0.25, 1.0])
        assert not np.signbit(loss[0])
    elif reduction == "sum":
        assert float(loss) == 1.25
    else:
        assert float(loss) == _nearest(Fraction(5, 12), dtype)
    divisor = 3 if reduction == "mean" else 1
    want = np.zeros((3, 3))
    want[1, 0] = _nearest(Fraction(-1, divisor), dtype)
    want[2, 2] = _nearest(Fraction(-2, divisor), dtype)
    np.testing.assert_array_equal(grad, want)
    # The position weighed by nothing has a slope of `+0` times the incoming
    # gradient of one.
    assert not np.signbit(grad[0, 1])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_the_weight_gradient_there_is_infinite(dtype, reduction):
    _, _, grad = _run(dtype, reduction, weight_grad=True)
    assert grad[1] == math.inf
    assert np.all(np.isfinite(grad[[0, 2]]))
    if reduction != "mean":
        # `-p` summed over the positions holding each class.
        np.testing.assert_array_equal(grad[[0, 2]], [0.25, 0.5])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_a_nan_still_makes_the_loss_nan(dtype, reduction):
    x = [row[:] for row in _X]
    x[0][1] = math.nan
    loss, _, _ = _run(dtype, reduction, x=x)
    if reduction == "none":
        assert math.isnan(loss[0])
        np.testing.assert_array_equal(loss[1:], [0.25, 1.0])
    else:
        assert math.isnan(float(loss))
