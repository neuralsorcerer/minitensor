# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dropout's kept values and their gradients, each the float nearest `x / (1 - p)`.

A kept value was `x` times a mask holding `1 / (1 - p)`: the reciprocal
rounded, and for float32 `1 - p` rounded to float32 before it, then the
product rounded again. Over a quarter of the kept float32 values and over a
third of the float64 ones were an ulp from the exact quotient. Each is now
the float nearest it, and so is each kept gradient, `g / (1 - p)`; a dropped
value is `x * 0` and its gradient `g * 0`.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
import minitensor.functional as F


def _nearest(value: Fraction, dtype: str) -> float:
    bits, least, top = (52, -1074, 1024) if dtype == "float64" else (23, -149, 128)
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude == 0:
        return sign * 0.0
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - bits, least)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** top else float(rounded))


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _check(x, y, g, grad, p: float, dtype: str) -> int:
    """Every element kept or dropped alike in value and gradient; the count
    kept."""

    keep = 1 - Fraction(p)
    kept = 0
    for a, v, w, s in zip(x, y, g, grad):
        if v == 0 and a != 0:
            assert _same(v, a * 0.0) and _same(s, w * 0.0), (a, v, w, s)
            continue
        kept += 1
        assert _same(v, _nearest(Fraction(a) / keep, dtype)), (p, a, v)
        assert _same(s, _nearest(Fraction(w) / keep, dtype)), (p, w, s)
    return kept


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [0.1, 0.2, 0.3, 1 / 3, 0.5, 0.7, 0.9, 1e-3, 0.999])
def test_kept_values_and_gradients(dtype, p):
    rng = np.random.default_rng(int(p * 1000) + (dtype == "float32"))
    x = (rng.standard_normal(2000) * 10.0 ** rng.uniform(-3, 3)).astype(dtype)
    g = rng.standard_normal(2000).astype(dtype)
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    y = F.dropout(t, p, True)
    y.backward(mt.Tensor(g, dtype=dtype))
    kept = _check(
        x.tolist(), y.numpy().tolist(), g.tolist(), t.grad.numpy().tolist(), p, dtype
    )
    assert 0 < kept < 2000 or p in (1e-3, 0.999)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_whole_channels(dtype):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, 4, 5, 6)).astype(dtype)
    g = rng.standard_normal((3, 4, 5, 6)).astype(dtype)
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    y = F.dropout2d(t, 0.3, True)
    y.backward(mt.Tensor(g, dtype=dtype))
    values, grads = y.numpy(), t.grad.numpy()
    for n in range(3):
        for c in range(4):
            channel = values[n, c]
            # A channel is kept or dropped whole.
            assert np.all(channel == 0) or np.all(channel != 0)
            _check(
                x[n, c].ravel().tolist(),
                channel.ravel().tolist(),
                g[n, c].ravel().tolist(),
                grads[n, c].ravel().tolist(),
                0.3,
                dtype,
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_special_values(dtype):
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 3.0], dtype=dtype)
    seen = set()
    for _ in range(64):
        got = F.dropout(mt.Tensor(x, dtype=dtype), 0.5, True).numpy().tolist()
        # A zero keeps its sign kept or dropped; an infinity kept is itself
        # and dropped is NaN; NaN is NaN either way.
        assert _same(got[0], 0.0) and _same(got[1], -0.0)
        assert got[2] in (math.inf,) or math.isnan(got[2])
        assert got[3] in (-math.inf,) or math.isnan(got[3])
        assert math.isnan(got[4])
        assert got[5] in (0.0, 6.0)
        seen.add(got[5])
    assert seen == {0.0, 6.0}


def test_no_dropout_and_full_dropout():
    x = mt.Tensor(np.array([1.5, -2.0, 0.25]), dtype="float64", requires_grad=True)
    assert F.dropout(x, 0.0, True).numpy().tolist() == [1.5, -2.0, 0.25]
    assert F.dropout(x, 0.5, False).numpy().tolist() == [1.5, -2.0, 0.25]
    y = F.dropout(x, 1.0, True)
    assert [math.copysign(1.0, v) for v in y.numpy().tolist()] == [1.0, -1.0, 1.0]
    assert y.numpy().tolist() == [0.0, 0.0, 0.0]
    y.sum().backward()
    assert x.grad.numpy().tolist() == [0.0, 0.0, 0.0]
