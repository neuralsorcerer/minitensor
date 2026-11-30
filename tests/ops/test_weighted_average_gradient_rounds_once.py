# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A weighted average's gradient in its values against exact values.

The average `sum(a * w) / sum(w)` has `w * g / sum(w)` for its gradient in
`a`. Formed as `g * w`, rounded, then divided by the rounded weight total, it
was not the nearest float for a third of entries; each is now the float
nearest its exact value, over any axes, and a weight of zero gives a slope
of zero, `+0 * g`.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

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


def _check(a, w, dim, keepdim, dtype, seed):
    """The gradient of `average(a, dim, w)` in `a` under a random incoming
    gradient, against each `w * g / sum(w)`."""

    a = np.asarray(a, dtype=dtype)
    w = np.asarray(w, dtype=dtype)
    at = mt.Tensor(a, dtype=dtype, requires_grad=True)
    out = mt.average(at, dim=dim, weights=mt.Tensor(w, dtype=dtype), keepdim=keepdim)
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(tuple(out.shape)).astype(dtype)
    (out * mt.Tensor(g, dtype=dtype)).sum().backward()
    got = at.grad.numpy()
    axes = tuple(range(a.ndim)) if dim is None else (dim,)
    full = np.broadcast_to(
        (
            w
            if w.shape == a.shape
            else w.reshape([-1 if i == dim else 1 for i in range(a.ndim)])
        ),
        a.shape,
    )
    kept_g = g if keepdim else np.expand_dims(g, axes)
    slopes = np.broadcast_to(kept_g, a.shape)
    for index in np.ndindex(a.shape):
        row = tuple(slice(None) if i in axes else index[i] for i in range(a.ndim))
        total = sum(Fraction(float(v)) for v in full[row].reshape(-1))
        weight = Fraction(float(full[index]))
        slope = Fraction(float(slopes[index]))
        have = float(got[index])
        if weight == 0:
            assert have == 0.0 and math.copysign(1.0, have) == math.copysign(1.0, slope)
            continue
        assert have == _nearest(weight * slope / total, dtype), (index, have)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(503)
    a = rng.standard_normal((6, 9))
    w = rng.random((6, 9)) * 3
    _check(a, w, None, False, dtype, 1)
    _check(a, w, 1, False, dtype, 2)
    _check(a, w, 0, True, dtype, 3)
    # One weight per position along the axis, shared by every row.
    _check(a, rng.random(9) * 3, 1, False, dtype, 4)
    _check(rng.standard_normal((3, 5, 4)), rng.random(5), 1, True, dtype, 5)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_zero_weight_has_a_zero_slope(dtype):
    w = np.array([[0.0, 1.5, 0.25], [2.0, 0.0, 0.0]])
    _check(np.ones((2, 3)), w, 1, False, dtype, 7)
