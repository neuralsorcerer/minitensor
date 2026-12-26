# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A sum is a negative zero where every value of it is one, and only there.

Over no axis `sum` gave a negative zero back and along any it gave `+0`,
`nansum` gave `+0` for both, and a running sum of the same values, or a
scattered one, kept the sign. It is one rule for all of them, and for their
means: nothing but negative zeros come to a negative zero, and any other sum
of zero -- of a zero of either sign beside them, or of values that cancel --
is `+0`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

DTYPES = ["float32", "float64"]
SUMS = ["sum", "mean"]
SUMS_OF_NUMBERS = ["nansum", "nanmean"]

# From one value to more than a block of them, about the widths of the lanes.
LENGTHS = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 100, 9000]


def _signs(values) -> list[float]:
    values = np.ravel(values)
    assert not values.any()
    return np.copysign(1.0, values).tolist()


def _runs(length: int, dtype: str):
    """Runs of `length` that come to zero, and the sign each has as a sum."""

    zeros = np.full(length, -0.0)
    runs, signs = [zeros], [-1.0]
    for place in sorted({0, length // 2, length - 1}):
        run = zeros.copy()
        run[place] = 0.0
        runs.append(run)
        signs.append(1.0)
    if length > 1:
        run = zeros.copy()
        run[0], run[-1] = 1.5, -1.5
        runs.append(run)
        signs.append(1.0)
    # Enough of them, in no order that a band of columns has too.
    order = np.random.default_rng(1051).integers(0, len(runs), 77)
    return np.array(runs, dtype)[order], [signs[k] for k in order]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("length", LENGTHS)
def test_along_every_axis(length, dtype):
    runs, signs = _runs(length, dtype)
    rows, columns = mt.Tensor(runs, dtype=dtype), mt.Tensor(runs.T, dtype=dtype)
    middle = mt.Tensor(runs.T[None].repeat(2, axis=0), dtype=dtype)
    apart = mt.Tensor(runs.T[:, :, None], dtype=dtype)
    for name in SUMS + SUMS_OF_NUMBERS:
        reduce = getattr(mt, name)
        assert _signs(reduce(rows, 1).numpy()) == signs, name
        assert _signs(reduce(columns, 0).numpy()) == signs, name
        assert _signs(reduce(middle, 1).numpy()) == signs * 2, name
        assert _signs(reduce(apart, (0, 2)).numpy()) == signs, name
        assert [_signs(reduce(row).numpy())[0] for row in rows[:9]] == signs[:9]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("length", LENGTHS)
def test_of_the_numbers_beside_a_nan(length, dtype):
    runs, signs = _runs(length, dtype)
    holed = np.full((len(runs), 2 * length + 1), np.nan, dtype)
    holed[:, 1::2] = runs
    rows, columns = mt.Tensor(holed, dtype=dtype), mt.Tensor(holed.T, dtype=dtype)
    for name in SUMS_OF_NUMBERS:
        reduce = getattr(mt, name)
        assert _signs(reduce(rows, 1).numpy()) == signs, name
        assert _signs(reduce(columns, 0).numpy()) == signs, name
        assert [_signs(reduce(row).numpy())[0] for row in rows[:9]] == signs[:9]


@pytest.mark.parametrize("dtype", DTYPES)
def test_of_nothing(dtype):
    nothing = mt.Tensor(np.full((3, 4), np.nan), dtype=dtype)
    assert _signs(mt.nansum(nothing, 1).numpy()) == [1.0] * 3
    assert _signs(mt.nansum(nothing, 0).numpy()) == [1.0] * 4
    empty = mt.zeros((3, 0), dtype=dtype)
    assert _signs(mt.sum(empty, 1).numpy()) == [1.0] * 3
    assert np.isnan(mt.mean(empty, 1).numpy()).all()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", SUMS + SUMS_OF_NUMBERS)
def test_a_long_run_shared_out(name, dtype):
    zeros = np.full((2, 700_000), -0.0, dtype)
    zeros[1, 654_321] = 0.0
    reduce = getattr(mt, name)
    tensor = mt.Tensor(zeros, dtype=dtype)
    assert _signs(reduce(tensor, 1).numpy()) == [-1.0, 1.0]
    assert _signs(reduce(tensor[0]).numpy()) == [-1.0]
    assert _signs(reduce(tensor).numpy()) == [1.0]
    columns = mt.Tensor(zeros.T, dtype=dtype)
    assert _signs(reduce(columns, 0).numpy()) == [-1.0, 1.0]


@pytest.mark.parametrize("dtype", DTYPES)
def test_running_and_scattered_sums_of_them(dtype):
    zeros = mt.tensor([-0.0, -0.0, 0.0, -0.0], dtype=dtype)
    assert _signs(zeros.cumsum(0).numpy()) == [-1.0, -1.0, 1.0, 1.0]
    base = mt.tensor([5.0, 5.0], dtype=dtype)
    places = mt.tensor([0, 0, 1, 1], dtype="int64")
    for reduce in ("sum", "mean"):
        got = mt.scatter_reduce(base, 0, places, zeros, reduce, include_self=False)
        assert _signs(got.numpy()) == [-1.0, 1.0], reduce


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_bag_is_the_sum_or_the_mean_of_its_own_rows(dtype):
    table = mt.tensor(
        [[-0.0, 0.0], [-0.0, -0.0], [0.0, -0.0]], dtype=dtype, requires_grad=True
    )
    rows = mt.tensor([0, 1, 1, 2, 1, 1], dtype="int64")
    # The third bag is empty, and an empty bag is `+0`.
    starts = mt.tensor([0, 2, 4, 4], dtype="int64")
    for mode in ("sum", "mean"):
        table.zero_grad()
        bags = F.embedding_bag(rows, table, starts, mode)
        signs = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
        assert _signs(bags.detach().numpy()) == signs, mode
        bags.backward(mt.ones_like(bags) * 2.0)
        share = 1.0 if mode == "mean" else 2.0
        counts = [[share] * 2, [4.0 * share] * 2, [share] * 2]
        assert table.grad.tolist() == counts, mode


def test_the_gradient_of_one_is_not_its_sign():
    x = mt.tensor([[-0.0, -0.0], [0.0, -0.0]], dtype="float64", requires_grad=True)
    out = x.sum(1)
    assert _signs(out.detach().numpy()) == [-1.0, 1.0]
    out.backward(mt.tensor([2.0, -3.0], dtype="float64"))
    assert x.grad.tolist() == [[2.0, 2.0], [-3.0, -3.0]]
    assert math.copysign(1.0, x.mean().item()) == 1.0
