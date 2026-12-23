# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A percentile is at the position `q * (n - 1) / 100`, rounded once.

`q` was divided by a hundred first, to a probability, and that multiplied by
`n - 1`. A whole percent is a float64 and its hundredth is not: 0.29 is just
below it, so that the 29th percentile of a hundred and one values lay between
the 29th of them and the 30th, and `interpolation="lower"` gave the wrong one.
A list of percentages was a float32 tensor besides, whose hundredths are half
a billion times as far out: of eleven values, `[10.0]` gave what lies past the
second, and `"higher"` the third.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

MODES = ("linear", "lower", "higher", "midpoint", "nearest")


def _read(position: float, mode: str) -> float:
    """What `mode` reads at `position` of the numbers 0, 1, 2 and on."""

    lower = math.floor(position)
    share = position - lower
    if mode == "linear" or share == 0:
        return position
    if mode == "midpoint":
        return lower + 0.5
    if mode == "lower" or (mode == "nearest" and share < 0.5):
        return float(lower)
    if mode == "nearest" and share == 0.5:
        return float(lower + lower % 2)
    return float(lower + 1)


def _want(q: float, count: int, mode: str) -> float:
    return _read(float(Fraction(q) * (count - 1) / 100), mode)


@pytest.mark.parametrize("name", ("percentile", "nanpercentile"))
@pytest.mark.parametrize("mode", MODES)
def test_a_whole_percent_is_the_element_it_names(name, mode):
    percentile = getattr(mt, name)
    percents = list(range(101))
    want = [float(q) for q in percents]
    values = mt.arange(0, 101, dtype="float64")
    for q in (percents, tuple(percents), np.array(percents), np.array(want)):
        assert percentile(values, q, interpolation=mode).tolist() == want
    for dtype in ("int32", "int64", "float32", "float64"):
        q = mt.tensor(percents, dtype=dtype)
        assert percentile(values, q, interpolation=mode).tolist() == want
    for q in percents:
        assert percentile(values, q, interpolation=mode).item() == q
        assert percentile(values, float(q), interpolation=mode).item() == q


@pytest.mark.parametrize("mode", MODES)
def test_the_position_is_the_float64_nearest_the_exact_one(mode):
    rng = random.Random(29)
    for count in (1, 2, 3, 11, 26, 100, 181, 1001, 4097):
        values = mt.arange(0, count, dtype="float64")
        percents = [k / 2 for k in range(201)] + [
            rng.uniform(0, 100) for _ in range(99)
        ]
        want = [_want(q, count, mode) for q in percents]
        got = mt.percentile(values, percents, interpolation=mode).tolist()
        assert got == want, count
        for q, value in zip(percents[::29], want[::29]):
            got = mt.percentile(values, q, interpolation=mode).item()
            assert got == value, (count, q)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_a_percentile_shares_its_gradient_where_it_is_read(dtype):
    # The 29th of a hundred and one is one element, and 12.5 percent of the
    # way through four is three eighths of the way from the first to the next.
    values = mt.arange(0, 101, dtype=dtype).detach().requires_grad_(True)
    mt.percentile(values, 29).backward()
    assert values.grad.tolist() == [float(place == 29) for place in range(101)]
    values = mt.tensor([3.0, 0.0, 2.0, 1.0], dtype=dtype, requires_grad=True)
    out = mt.percentile(values, [12.5, 100.0])
    assert out.tolist() == [0.375, 3.0]
    out.backward(mt.tensor([8.0, 1.0], dtype=dtype))
    assert values.grad.tolist() == [1.0, 5.0, 0.0, 3.0]


def test_percentiles_of_the_numbers_pass_a_nan_over():
    rows = np.full((2, 120), np.nan)
    rows[0, ::1][:101] = np.arange(101.0)
    rows[1, 7:28] = np.arange(21.0)[::-1]
    x = mt.tensor(rows, dtype="float64")
    # A hundred and one numbers in the first row and 21 in the second.
    got = mt.nanpercentile(x, [29, 35, 57], dim=1, interpolation="lower")
    assert got.tolist() == [[29.0, 5.0], [35.0, 7.0], [57.0, 11.0]]
    assert np.isnan(mt.percentile(x, [29, 35], dim=1).numpy()).all()


def test_axes_and_several_percentages():
    values = np.random.default_rng(5).permutation(303).reshape(3, 101).astype("float64")
    x = mt.tensor(values, dtype="float64")
    ordered = np.sort(values, axis=1)
    got = mt.percentile(x, [7, 58], dim=-1, keepdim=True)
    assert tuple(got.shape) == (2, 3, 1)
    np.testing.assert_array_equal(got.numpy()[0, :, 0], ordered[:, 7])
    np.testing.assert_array_equal(got.numpy()[1, :, 0], ordered[:, 58])
    assert tuple(mt.percentile(x, 58, dim=1).shape) == (3,)
    assert mt.percentile(x, 50).item() == 151.0


@pytest.mark.parametrize("name", ("percentile", "nanpercentile"))
def test_an_error_names_the_function_called(name):
    percentile = getattr(mt, name)
    x = mt.tensor([1.0, 2.0])
    named = rf"\b{name}\(\)"
    for q in ([], mt.tensor(np.empty((0,), dtype="float32"))):
        with pytest.raises(ValueError, match=named + ".* at least one value of q"):
            percentile(x, q)
    for q in (101, -0.5, math.nan, [50.0, math.nan], [math.inf]):
        with pytest.raises(ValueError, match=named + r".* q in \[0, 100\]"):
            percentile(x, q)
    with pytest.raises(ValueError, match=named):
        percentile(mt.tensor(np.empty((0,), dtype="float32")), 50)
    with pytest.raises(ValueError, match=named + ".* booleans"):
        percentile(mt.tensor([True, False]), 50)
    with pytest.raises(TypeError, match="q must be"):
        percentile(x, "50")
