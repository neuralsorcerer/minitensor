# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A weighted mean's gradient in its weights, against exact values.

The slope of `M = sum(w v) / sum(w)` in `w_i` is `(v_i - M) / sum(w)`.
Formed as `g * (values - mean) / total` from the mean and the total each
rounded, and rounded twice more, two slopes in five were not the float
nearest the exact one; so was `nll_loss`'s mean's gradient in its weights.
Each is now the float nearest its exact value, from the exact mean and
total.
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


def _slopes(v, w, g, dtype):
    """`(v_i - M) g / W` over one run, each the nearest float."""

    values = [Fraction(float(x)) for x in v]
    weights = [Fraction(float(x)) for x in w]
    total = sum(weights)
    mean = sum(a * b for a, b in zip(values, weights)) / total
    g = Fraction(float(g))
    return [_nearest((a - mean) * g / total, dtype) for a in values]


@pytest.mark.parametrize("dtype", DTYPES)
def test_whole_averages(dtype):
    rng = np.random.default_rng(1291)
    for _ in range(40):
        n = int(rng.integers(2, 12))
        v = (rng.standard_normal(n) * rng.choice([1.0, 3.0, 1e3])).astype(dtype)
        w = (rng.random(n) * rng.choice([1.0, 2.0, 1e-3])).astype(dtype)
        weights = mt.Tensor(w, dtype=dtype, requires_grad=True)
        out = mt.average(mt.Tensor(v, dtype=dtype), weights=weights)
        (out * -1.5).backward()
        got = weights.grad.numpy().astype(np.float64)
        np.testing.assert_array_equal(got, _slopes(v, w, -1.5, dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_averages_along_an_axis(dtype):
    rng = np.random.default_rng(1297)
    v = rng.standard_normal((3, 5, 4)).astype(dtype)
    w = (rng.random((3, 5, 4)) + 0.1).astype(dtype)
    g = rng.standard_normal((3, 4)).astype(dtype)
    weights = mt.Tensor(w, dtype=dtype, requires_grad=True)
    out = mt.average(mt.Tensor(v, dtype=dtype), dim=1, weights=weights)
    (out * mt.Tensor(g, dtype=dtype)).sum().backward()
    got = weights.grad.numpy().astype(np.float64)
    for i in range(3):
        for k in range(4):
            want = _slopes(v[i, :, k], w[i, :, k], g[i, k], dtype)
            np.testing.assert_array_equal(got[i, :, k], want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_zeros(dtype):
    # A value at the mean has an exact zero slope, `+0` times the incoming
    # gradient; beside a zero incoming gradient each slope is the zero its
    # signs make.
    v = np.array([1.0, 2.0, 3.0], dtype=dtype)
    w = np.array([1.0, 1.0, 1.0], dtype=dtype)
    for g in (-2.0, 0.0, -0.0):
        weights = mt.Tensor(w, dtype=dtype, requires_grad=True)
        out = mt.average(mt.Tensor(v, dtype=dtype), weights=weights)
        (out * g).backward()
        got = weights.grad.numpy().astype(np.float64)
        np.testing.assert_array_equal(got, _slopes(v, w, g, dtype))
        assert np.signbit(got[1]) == np.signbit(0.0 * g)
        assert np.signbit(got[0]) == np.signbit(-1.0 * g)
        assert np.signbit(got[2]) == np.signbit(1.0 * g)


@pytest.mark.parametrize("dtype", DTYPES)
def test_nll_loss_mean_weight_gradient(dtype):
    rng = np.random.default_rng(1301)
    for _ in range(20):
        n, classes = int(rng.integers(2, 8)), 4
        log_p = -(rng.random((n, classes)) * 5).astype(dtype)
        t = rng.integers(0, classes, n)
        w = (rng.random(classes) * 2 + 0.1).astype(dtype)
        weight = mt.Tensor(w, dtype=dtype, requires_grad=True)
        loss = F.nll_loss(
            mt.Tensor(log_p, dtype=dtype), mt.Tensor(t, dtype="int64"), weight=weight
        )
        loss.backward()
        # Each class's slope sums `(-p - L) / W` over the positions holding
        # it, each such sum taken whole.
        picked = [Fraction(float(log_p[i, t[i]])) for i in range(n)]
        scale = [Fraction(float(w[t[i]])) for i in range(n)]
        total = sum(scale)
        mean = sum(-p * s for p, s in zip(picked, scale)) / total
        per_position = [_nearest((-p - mean) / total, dtype) for p in picked]
        want = np.zeros(classes)
        for c in range(classes):
            shares = [per_position[i] for i in range(n) if t[i] == c]
            # One position a class is rounded once; several are added as the
            # gradient of an index selection adds them.
            want[c] = np.sum(np.array(shares, dtype=dtype)) if shares else 0.0
        got = weight.grad.numpy().astype(np.float64)
        single = [c for c in range(classes) if list(t).count(c) <= 1]
        np.testing.assert_array_equal(got[single], want[single])
