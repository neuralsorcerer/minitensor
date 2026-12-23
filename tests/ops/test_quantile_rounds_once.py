# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`quantile` is the float nearest the exact interpolated value.

The linear interpolation `lower + (upper - lower) * weight` rounded the gap,
the product and the sum -- and a float32 result once more, narrowed from
float64 -- and of random float64 samples about one quantile in four came
out other than the float nearest the exact value. The position is the
float64 nearest `q * (n - 1)`, as it was, and the interpolation at it is
exact and rounded once. So is an integer tensor's, whose elements were
rounded to float64 first and an int32's answer once more to float32, and the
gradient of an element that several quantiles are read from, where each one's
share was rounded and their sum again.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


def _float32(value: Fraction) -> float:
    """The float32 nearest `value`, ties to even."""

    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 23, -149)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 128 else float(rounded))


def _rounded(value: Fraction, dtype: str) -> float:
    if dtype == "float32":
        return _float32(value)
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _want(values, q: float, mode: str, dtype: str) -> float:
    """The exact quantile of finite `values`, rounded once."""

    ordered = sorted(Fraction(np.asarray(value).item()) for value in values)
    # The float64 nearest `q * (n - 1)`, which Python's own product is.
    position = Fraction(min(max(float(q) * (len(ordered) - 1), 0.0), len(ordered) - 1))
    lower = math.floor(position)
    fraction = position - lower
    upper = min(lower + 1, len(ordered) - 1) if fraction else lower
    low, high = ordered[lower], ordered[upper]
    if mode == "linear":
        exact = low + fraction * (high - low)
    elif mode == "lower":
        exact = low
    elif mode == "higher":
        exact = high
    elif mode == "midpoint":
        exact = (low + high) / 2
    elif fraction == Fraction(1, 2):
        exact = ordered[lower + (lower & 1)]
    else:
        exact = low if fraction < Fraction(1, 2) else high
    return _rounded(exact, dtype)


MODES = ["linear", "lower", "higher", "midpoint", "nearest"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("mode", MODES)
def test_random_samples(dtype, mode):
    rng = np.random.default_rng(719)
    for trial in range(200):
        n = int(rng.integers(2, 40))
        values = (rng.normal(size=n) * 10.0 ** rng.uniform(-6, 6, n)).astype(dtype)
        q = float(rng.uniform())
        got = mt.quantile(mt.Tensor(values, dtype=dtype), q, interpolation=mode)
        assert got.item() == _want(values, q, mode, dtype), (trial, n, q)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_wide_gaps(dtype):
    # Neighbours far apart, where the formula's three roundings show most.
    rng = np.random.default_rng(733)
    for trial in range(100):
        n = int(rng.integers(2, 12))
        values = rng.normal(size=n) * 10.0 ** rng.integers(-20, 21, n)
        values = values.astype(dtype)
        q = float(rng.uniform())
        got = mt.quantile(mt.Tensor(values, dtype=dtype), q).item()
        assert got == _want(values, q, "linear", dtype), (trial, list(values), q)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_whole_and_half_positions(dtype):
    values = np.arange(11, dtype=dtype) * 1.5
    tensor = mt.Tensor(values, dtype=dtype)
    # `0.3 * 10` is the float64 3: rank 3 every way.
    for mode in MODES:
        assert mt.quantile(tensor, 0.3, interpolation=mode).item() == 4.5, mode
    # A half goes to the even rank.
    four = mt.Tensor(np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype), dtype=dtype)
    assert mt.quantile(four, 0.5, interpolation="nearest").item() == 3.0
    nine = mt.Tensor(values[:10], dtype=dtype)
    assert mt.quantile(nine, 1 / 6, interpolation="nearest").item() == 3.0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_axes_several_probabilities_and_nan(dtype):
    rng = np.random.default_rng(727)
    matrix = (rng.normal(size=(12, 31)) * 10.0 ** rng.uniform(-3, 3, (12, 31))).astype(
        dtype
    )
    tensor = mt.Tensor(matrix, dtype=dtype)
    probabilities = [0.1, 1 / 3, 0.5, 0.9, 0.999]
    for mode in MODES:
        got = mt.quantile(tensor, 0.3, dim=1, interpolation=mode).tolist()
        assert got == [_want(row, 0.3, mode, dtype) for row in matrix], mode
        got = mt.quantile(tensor, probabilities, dim=1, interpolation=mode).tolist()
        want = [[_want(row, q, mode, dtype) for row in matrix] for q in probabilities]
        assert got == want, mode
        got = mt.quantile(tensor, probabilities, interpolation=mode).tolist()
        assert got == [_want(matrix.ravel(), q, mode, dtype) for q in probabilities]
    # NaNs left out, a different count in each row.
    holes = matrix.copy()
    holes[rng.uniform(size=holes.shape) < 0.3] = np.nan
    holes[:, 0] = 1.0
    got = mt.nanquantile(mt.Tensor(holes, dtype=dtype), 0.3, dim=1).tolist()
    want = [_want(row[~np.isnan(row)], 0.3, "linear", dtype) for row in holes]
    assert got == want


def test_ends_and_specials():
    big = float(np.finfo(np.float64).max)
    pair = mt.tensor([-big, big], dtype="float64")
    assert mt.quantile(pair, 0.75).item() == _want(
        [-big, big], 0.75, "linear", "float64"
    )
    assert mt.quantile(pair, 0.5).item() == 0.0
    inf = math.inf
    values = mt.tensor([-inf, -inf, 1.0, 2.0, inf, inf], dtype="float64")
    assert mt.quantile(values, 0.3).item() == -inf
    assert mt.quantile(values, 0.5).item() == 1.5
    assert mt.quantile(mt.tensor([5.0], dtype="float64"), 0.3).item() == 5.0
    assert mt.quantile(mt.tensor([1.0, 2.0], dtype="float64"), 1.0).item() == 2.0
    assert mt.quantile(mt.tensor([1.0, 2.0], dtype="float64"), 0.0).item() == 1.0
    # A probability so small the position's error is below the subnormals.
    tiny = 5e-324
    pair = mt.tensor([0.0, big], dtype="float64")
    assert mt.quantile(pair, tiny).item() == _want(
        [0.0, big], tiny, "linear", "float64"
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gradients(dtype):
    x = mt.tensor([5.0, 1.0, 4.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
    mt.quantile(x, 0.375).backward()
    # The position 1.5 lies between the values 2 and 3, half to each.
    assert x.grad.tolist() == [0.0, 0.0, 0.0, 0.5, 0.5]
    x = mt.tensor([5.0, 1.0, 4.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
    mt.quantile(x, 0.5, interpolation="nearest").backward()
    assert x.grad.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]


def _shares(values, q: float, mode: str, g: Fraction):
    """The exact share of the gradient `g` each of the distinct `values`
    takes, by its position in `values`: the definition's weights."""

    order = sorted(range(len(values)), key=lambda i: values[i])
    position = Fraction(min(max(float(q) * (len(values) - 1), 0.0), len(values) - 1))
    lower = math.floor(position)
    fraction = position - lower
    shares = {}
    if fraction == 0:
        shares[order[lower]] = g
    elif mode == "linear":
        shares[order[lower]] = g * (1 - fraction)
        shares[order[lower + 1]] = g * fraction
    elif mode == "midpoint":
        shares[order[lower]] = g / 2
        shares[order[lower + 1]] = g / 2
    elif mode == "lower":
        shares[order[lower]] = g
    elif mode == "higher":
        shares[order[lower + 1]] = g
    elif fraction == Fraction(1, 2):
        shares[order[lower + (lower & 1)]] = g
    else:
        shares[order[lower] if fraction < Fraction(1, 2) else order[lower + 1]] = g
    return shares


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("mode", MODES)
def test_gradient_shares_are_rounded_once(dtype, mode):
    # Each share is the gradient times its weight, rounded once. Narrowing
    # the weight to the element type and multiplying rounded twice, and in
    # float64 `1 - weight` was rounded where the position is under one.
    rng = np.random.default_rng(743)
    for trial in range(150):
        n = int(rng.integers(2, 30))
        values = rng.permutation(n).astype(dtype) + rng.uniform(0, 0.5, n).astype(dtype)
        q = float(rng.uniform()) * (0.05 if trial % 3 == 0 else 1.0)
        g = np.array(rng.normal() * 2.0 ** rng.integers(-30, 30), dtype=dtype)
        x = mt.tensor(values, dtype=dtype, requires_grad=True)
        (mt.quantile(x, q, interpolation=mode) * mt.tensor(g)).sum().backward()
        want = [0.0] * n
        for index, share in _shares(values, q, mode, Fraction(float(g))).items():
            want[index] = _rounded(share, dtype)
        assert x.grad.tolist() == want, (trial, n, q, float(g))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("mode", MODES)
def test_an_element_not_read_takes_no_gradient(dtype, mode):
    # The gradient times a weight of zero was NaN for an infinite gradient,
    # sent to the element beside the one read -- or, at a whole position,
    # added to the one read, which made its gradient NaN.
    x = mt.tensor([5.0, 1.0, 4.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
    (
        mt.quantile(x, 0.5, interpolation=mode) * mt.tensor(math.inf, dtype=dtype)
    ).backward()
    assert x.grad.tolist() == [0.0, 0.0, 0.0, 0.0, math.inf]
    x = mt.tensor([5.0, 1.0, 4.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
    pooled = mt.quantile(x, 0.4, interpolation=mode)
    (pooled * mt.tensor(-math.inf, dtype=dtype)).backward()
    read = {"lower": [3], "higher": [4], "nearest": [4]}.get(mode, [3, 4])
    want = [-math.inf if index in read else 0.0 for index in range(5)]
    assert x.grad.tolist() == want


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_rank_read_alone_takes_the_whole_gradient(dtype):
    # At a whole position the midpoint reads one rank. Its two halves of the
    # smallest subnormal each rounded to zero, and so did their sum.
    tiny = float(np.finfo(dtype).smallest_subnormal)
    for g in (tiny, 3 * tiny):
        x = mt.tensor([5.0, 1.0, 4.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
        pooled = mt.quantile(x, 0.5, interpolation="midpoint")
        (pooled * mt.tensor(g, dtype=dtype)).backward()
        assert x.grad.tolist() == [0.0, 0.0, 0.0, 0.0, g]


INTEGERS = [("int32", "float32", 31), ("int64", "float64", 63)]


@pytest.mark.parametrize("dtype, answer, bits", INTEGERS)
@pytest.mark.parametrize("mode", MODES)
def test_integers_are_read_exactly(dtype, answer, bits, mode):
    # Of every size up to the largest there are, neighbours far apart and
    # close together: past 2^53 an element is no float64 of its own.
    rng = np.random.default_rng(751)
    for trial in range(200):
        n = int(rng.integers(1, 12))
        values = rng.integers(-(2**bits), 2**bits, n, dtype=dtype)
        values >>= rng.integers(0, bits) if trial % 2 else 0
        if trial % 3 == 0:
            values = values[0] // 2 + rng.integers(-3, 4, n, dtype=dtype)
        q = float(rng.choice([0.5, 0.25, 1 / 3, rng.uniform()]))
        got = mt.quantile(mt.tensor(values, dtype=dtype), q, interpolation=mode)
        assert got.dtype == answer
        assert got.item() == _want(values, q, mode, answer), (trial, list(values), q)


@pytest.mark.parametrize("dtype, answer, bits", INTEGERS)
def test_integers_over_axes(dtype, answer, bits):
    rng = np.random.default_rng(757)
    cube = rng.integers(-(2**bits), 2**bits, (4, 5, 6), dtype=dtype)
    tensor = mt.tensor(cube, dtype=dtype)
    probabilities = [0.1, 0.5, 0.75]
    for quantile in (mt.quantile, mt.nanquantile):
        got = quantile(tensor, probabilities, dim=1).numpy()
        for index, q in enumerate(probabilities):
            for i, j in np.ndindex(4, 6):
                want = _want(cube[i, :, j], q, "linear", answer)
                assert got[index, i, j] == want, (q, i, j)
        got = quantile(tensor, 0.3, dim=(0, 2), keepdim=True).numpy()
        assert got.shape == (1, 5, 1)
        for i in range(5):
            assert got[0, i, 0] == _want(cube[:, i].ravel(), 0.3, "linear", answer)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("mode", MODES)
def test_shares_of_several_quantiles_are_summed_once(dtype, mode):
    rng = np.random.default_rng(761)
    for trial in range(100):
        n = int(rng.integers(1, 6))
        values = rng.permutation(n).astype(dtype) + rng.uniform(0, 0.5, n).astype(dtype)
        qs = [float(q) for q in rng.uniform(size=int(rng.integers(2, 6)))]
        g = (rng.normal(size=len(qs)) * 2.0 ** rng.integers(-20, 20, len(qs))).astype(
            dtype
        )
        x = mt.tensor(values, dtype=dtype, requires_grad=True)
        mt.quantile(x, qs, interpolation=mode).backward(mt.tensor(g, dtype=dtype))
        exact = [Fraction(0)] * n
        for q, flow in zip(qs, g):
            shares = _shares(values, q, mode, Fraction(float(flow)))
            for index, share in shares.items():
                exact[index] += share
        want = [_rounded(share, dtype) for share in exact]
        assert x.grad.tolist() == want, (trial, n, qs, list(g))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_several_quantiles_over_an_axis_share_their_gradients(dtype):
    rng = np.random.default_rng(769)
    matrix = rng.permutation(35).reshape(5, 7).astype(dtype)
    matrix[2, 3] = np.nan
    qs = [0.2, 0.55, 0.6]
    g = rng.normal(size=(3, 7)).astype(dtype)
    x = mt.tensor(matrix, dtype=dtype, requires_grad=True)
    mt.quantile(x, qs, dim=0).backward(mt.tensor(g, dtype=dtype))
    for j in range(7):
        column = matrix[:, j]
        exact = [Fraction(0)] * 5
        # A NaN is every quantile of its column, which then has no gradient.
        if not np.isnan(column).any():
            for q, flow in zip(qs, g[:, j]):
                shares = _shares(column, q, "linear", Fraction(float(flow)))
                for index, share in shares.items():
                    exact[index] += share
        want = [_rounded(share, dtype) for share in exact]
        assert x.grad.numpy()[:, j].tolist() == want, j


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_runs_of_different_tasks_are_read_as_each_alone(dtype):
    # Two runs of 4096 are a task's work, so the third is another's, whose
    # quantiles, places and gradients begin where the first task's end.
    rows = np.random.default_rng(83).standard_normal((3, 4096)).astype(dtype)
    qs = [0.0, 0.1, 0.5, 0.1001, 1.0]
    flows = np.random.default_rng(89).standard_normal((5, 3)).astype(dtype)
    x = mt.tensor(rows, dtype=dtype, requires_grad=True)
    out = mt.quantile(x, qs, dim=1)
    out.backward(mt.tensor(flows, dtype=dtype))
    for row in range(3):
        alone = mt.tensor(rows[row], dtype=dtype, requires_grad=True)
        value = mt.quantile(alone, qs)
        value.backward(mt.tensor(flows[:, row], dtype=dtype))
        assert out.numpy()[:, row].tolist() == value.tolist(), row
        assert x.grad.numpy()[row].tolist() == alone.grad.tolist(), row


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_equal_elements_are_read_as_they_stand(dtype):
    # The two zeros are equal, so the first of them is read first, and of
    # equal elements the first takes the gradient of the lower rank.
    for values, signs in (([0.0, -0.0], [1, -1]), ([-0.0, 0.0], [-1, 1])):
        x = mt.tensor(values, dtype=dtype, requires_grad=True)
        for q, sign, want in ((0.0, signs[0], [1.0, 0.0]), (1.0, signs[1], [0.0, 1.0])):
            x.grad = None
            read = mt.quantile(x, q)
            assert math.copysign(1.0, read.item()) == sign, (values, q)
            read.backward()
            assert x.grad.tolist() == want, (values, q)
    x = mt.tensor([7.0, 2.0, 7.0, 7.0], dtype=dtype, requires_grad=True)
    mt.quantile(x, 0.5).backward()
    assert x.grad.tolist() == [0.5, 0.0, 0.5, 0.0]


@pytest.mark.parametrize("name", ("quantile", "nanquantile"))
def test_an_error_names_the_function_called(name):
    x = mt.tensor([1.0, 2.0])
    empty = mt.tensor(np.empty((0,), dtype="float32"))
    named = rf"\b{name}\(\)"
    for call in (getattr(mt, name), getattr(mt.Tensor, name)):
        for q in ([], (), empty):
            with pytest.raises(ValueError, match=named + ".* at least one value of q"):
                call(x, q)
        for q in (1.5, [0.5, -0.1], math.nan):
            with pytest.raises(ValueError, match=named + r".* q in \[0, 1\]"):
                call(x, q)
        with pytest.raises(ValueError, match=named):
            call(empty, 0.5)
        with pytest.raises(ValueError, match=named + ".* booleans"):
            call(mt.tensor([True, False]), 0.5)
