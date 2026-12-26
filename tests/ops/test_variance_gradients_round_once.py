# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""The gradients of `var` and `std`, each the float nearest its exact value.

A variance's gradient at an incoming `g` is `2 g (x - mean) / (N - ddof)`,
and a standard deviation's `g (x - mean) / sqrt((N - ddof) Σ (x - mean)²)`.
The first was the deviation rounded, times a factor rounded, rounded again;
the second went through the variance's at `g / (2 s)`, `s` the rounded
standard deviation, and a float32 one was narrowed from float64 besides. Of
short float64 slices a quarter of the variance's gradients and half the
standard deviation's were an ulp or more out. Each is now the float nearest
`2 g (N x - S) / (N (N - ddof))`, or nearest the root of
`g² (N x - S)² / (N (N - ddof) (N Q - S²))` with its sign, for `S` and `Q`
the exact sums of the values and their squares.

A zero takes the sign the formula gives it, `g · (x - mean)` with an exact
deviation of `+0` -- or of `x` itself where `x` and the mean are both zero.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_INF = math.inf


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _limits(dtype: str):
    return (52, -1074, 1024) if dtype == "float64" else (23, -149, 128)


def _nearest(value: Fraction, dtype: str) -> float:
    bits, least, top = _limits(dtype)
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - bits, least)
    rounded = round(magnitude / unit) * unit
    return sign * (_INF if rounded >= Fraction(2) ** top else float(rounded))


def _nearest_root(square: Fraction, dtype: str) -> float:
    """The float nearest `sqrt(square)`: the one whose rounding interval's
    ends square to either side of `square`."""

    t = np.dtype(dtype).type
    big = float(np.finfo(dtype).max)
    below = float(np.nextafter(t(big), t(0)))
    edge = Fraction(big) + (Fraction(big) - Fraction(below)) / 2
    if square >= edge * edge:
        return _INF
    with localcontext() as context:
        context.prec = 80
        guess = (Decimal(square.numerator) / Decimal(square.denominator)).sqrt()
    c = min(float(t(float(guess))), big)
    while True:
        down = float(np.nextafter(t(c), t(0)))
        up = float(np.nextafter(t(c), t(_INF)))
        if c > 0 and square < ((Fraction(down) + Fraction(c)) / 2) ** 2:
            c = down
        elif c < big and square > ((Fraction(c) + Fraction(up)) / 2) ** 2:
            c = up
        else:
            return c


def _slopes(values, g: float, ddof: int, root: bool, dtype: str) -> list[float]:
    exact = [Fraction(v) for v in values]
    n, m = len(exact), len(exact) - ddof
    total = sum(exact)
    spread = n * sum(v * v for v in exact) - total * total
    out = []
    for x, v in zip(values, exact):
        deviation = n * v - total
        if spread == 0:
            out.append(g * 0.0)
        elif deviation == 0:
            out.append((x if x == 0 else 0.0) * g + -0.0)
        elif root:
            square = Fraction(g) ** 2 * deviation**2 / (n * m * spread)
            magnitude = _nearest_root(square, dtype)
            out.append(-magnitude if (g < 0) != (deviation < 0) else magnitude)
        else:
            out.append(_nearest(2 * Fraction(g) * deviation / (n * m), dtype))
    return out


def _backward(values, g, root: bool, unbiased: bool, dtype: str, dim=None):
    x = mt.Tensor(np.asarray(values), dtype=dtype, requires_grad=True)
    y = x.std(dim=dim, unbiased=unbiased) if root else x.var(dim=dim, unbiased=unbiased)
    y.backward(mt.Tensor(np.asarray(g), dtype=dtype))
    return x.grad.numpy()


def _draw(rng, shape, dtype: str, kind: str) -> np.ndarray:
    if kind == "ordinary":
        values = rng.standard_normal(shape) * 10.0 ** rng.uniform(-3, 3)
    elif kind == "offset":
        # A large mean and a small spread: `x - mean` all but cancels.
        values = 10.0 ** rng.uniform(2, 6) + rng.standard_normal(shape)
    else:
        values = rng.integers(-4, 5, shape).astype(float)
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("kind", ["ordinary", "offset", "small integers"])
@pytest.mark.parametrize("root", [False, True], ids=["var", "std"])
def test_rows(dtype, kind, root):
    rng = np.random.default_rng(len(kind) * 7 + root * 3 + (dtype == "float32"))
    for unbiased in (True, False):
        values = _draw(rng, (12, 7), dtype, kind)
        g = rng.standard_normal(12).astype(dtype)
        got = _backward(values, g, root, unbiased, dtype, dim=1)
        for row, w, slopes in zip(values.tolist(), g.tolist(), got.tolist()):
            want = _slopes(row, w, int(unbiased), root, dtype)
            assert all(map(_same, slopes, want)), (row, w, slopes, want)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("root", [False, True], ids=["var", "std"])
def test_columns_and_whole_tensors(dtype, root):
    rng = np.random.default_rng(31 + root)
    values = _draw(rng, (9, 5), dtype, "offset")
    g = rng.standard_normal(5).astype(dtype)
    got = _backward(values, g, root, True, dtype, dim=0)
    for j in range(5):
        want = _slopes(values[:, j].tolist(), float(g[j]), 1, root, dtype)
        assert all(map(_same, got[:, j].tolist(), want))
    g = np.array(-0.75, dtype=dtype)
    got = _backward(values, g, root, False, dtype)
    want = _slopes(values.ravel().tolist(), -0.75, 0, root, dtype)
    assert all(map(_same, got.ravel().tolist(), want))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("root", [False, True], ids=["var", "std"])
def test_values_a_few_units_apart(dtype, root):
    # Slices whose values differ in their last places only: the spread is
    # a sum of tiny deviations, and each slope rests on it entirely.
    t = np.dtype(dtype).type
    base = t(1.2345)
    steps = [0, 1, 1, 3, 0, 2]
    values = []
    for step in steps:
        v = base
        for _ in range(step):
            v = np.nextafter(v, t(2))
        values.append(float(v))
    for g in [1.0, -3.0, 2.0**-70]:
        got = _backward(values, np.array(g), root, True, dtype)
        want = _slopes(values, g, 1, root, dtype)
        assert all(map(_same, got.tolist(), want)), (g, got.tolist(), want)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("root", [False, True], ids=["var", "std"])
def test_any_degrees_of_freedom_may_be_lost(dtype, root):
    # `numpy_compat` takes any number of them.
    def backward(values, g, ddof):
        x = mt.Tensor(np.asarray(values), dtype=dtype, requires_grad=True)
        reduce = mt.numpy_compat.std if root else mt.numpy_compat.var
        reduce(x, 1, ddof=ddof).backward(mt.Tensor(np.asarray(g), dtype=dtype))
        return x.grad.numpy().tolist()

    rng = np.random.default_rng(41 + root)
    for ddof in (0, 1, 2, 3, 6):
        values = _draw(rng, (9, 7), dtype, "ordinary" if ddof % 2 else "offset")
        g = rng.standard_normal(9).astype(dtype)
        got = backward(values, g, ddof)
        for row, w, slopes in zip(values.tolist(), g.tolist(), got):
            want = _slopes(row, w, ddof, root, dtype)
            assert all(map(_same, slopes, want)), (ddof, row, w, slopes, want)
    # Over nothing the slope is infinite, of the sign of `g` times the
    # deviation, and NaN where one of them is zero.
    nan = math.nan
    rows = [[1.0, 2.0, 3.0], [1.0, 2.0, 6.0], [1.0, 2.0, 3.0], [2.0, 2.0, 2.0]]
    want = [[-_INF, nan, _INF], [_INF, _INF, -_INF], [nan] * 3, [nan] * 3]
    for ddof in (3, 4):
        for row, wanted in zip(backward(rows, [1.0, -2.0, 0.0, 1.0], ddof), want):
            assert all(map(_same, row, wanted)), (ddof, row, wanted)


def test_the_ends_of_the_float64_range():
    values = [1e300, -1e300, 5e299]
    got = _backward(values, np.array(1e10), False, True, "float64")
    assert got.tolist() == [_INF, -_INF, _INF]
    got = _backward(values, np.array(1e10), True, True, "float64")
    assert all(map(_same, got.tolist(), _slopes(values, 1e10, 1, True, "float64")))
    tiny = [5e-324, 1e-323, 0.0]
    for root in (False, True):
        got = _backward(tiny, np.array(1.0), root, False, "float64")
        assert all(map(_same, got.tolist(), _slopes(tiny, 1.0, 0, root, "float64")))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("root", [False, True], ids=["var", "std"])
def test_special_slices_and_gradients(dtype, root):
    nan = math.nan

    def slopes(values, g, unbiased=True):
        return _backward(values, np.array(g), root, unbiased, dtype).tolist()

    # No more values than `ddof`, or a value that is not finite: a variance
    # of NaN, and NaN slopes.
    assert all(math.isnan(v) for v in slopes([3.0], 1.0))
    assert all(math.isnan(v) for v in slopes([1.0, nan, 3.0], 1.0))
    assert all(math.isnan(v) for v in slopes([1.0, _INF, 3.0], 1.0))
    # Values all alike have no spread to move: `g · 0` each.
    assert all(map(_same, slopes([2.0, 2.0, 2.0], -1.5), [-0.0] * 3))
    assert all(map(_same, slopes([3.0], 2.0, unbiased=False), [0.0]))
    assert all(math.isnan(v) for v in slopes([2.0, 2.0], _INF))
    # An infinite `g` takes each deviation's sign, NaN at a zero one; a NaN
    # `g` gives NaN; a zero `g` a zero signed as the product.
    assert all(map(_same, slopes([1.0, 2.0, 3.0], _INF), [-_INF, nan, _INF]))
    assert all(map(_same, slopes([1.0, 2.0, 3.0], -_INF), [_INF, nan, -_INF]))
    assert all(math.isnan(v) for v in slopes([1.0, 2.0, 3.0], nan))
    assert all(map(_same, slopes([1.0, 2.0, 3.0], -0.0), [0.0, -0.0, -0.0]))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("root", [False, True], ids=["var", "std"])
def test_the_nan_skipping_forms(dtype, root):
    rng = np.random.default_rng(17 + root)
    values = _draw(rng, (6, 8), dtype, "offset")
    values[rng.random((6, 8)) < 0.3] = np.nan
    values[0, 1:] = np.nan
    g = rng.standard_normal(6).astype(dtype)
    x = mt.Tensor(values, dtype=dtype, requires_grad=True)
    y = mt.nanstd(x, dim=1) if root else mt.nanvar(x, dim=1)
    y.backward(mt.Tensor(g, dtype=dtype))
    got = x.grad.numpy()
    for row, w, slopes in zip(values.tolist(), g.tolist(), got.tolist()):
        kept = [v for v in row if not math.isnan(v)]
        want = iter(
            [math.nan] * len(kept)
            if len(kept) <= 1
            else _slopes(kept, w, 1, root, dtype)
        )
        for v, s in zip(row, slopes):
            # A skipped NaN takes nothing.
            expected = 0.0 if math.isnan(v) else next(want)
            assert _same(s, expected), (row, w, slopes)


def test_a_long_slice():
    # One slice of a quarter million values: the pairs' bounds grow with
    # the depth of the blocks' merges, not the square of the count, and
    # every slope settles without the whole numbers.
    rng = np.random.default_rng(3)
    values = rng.standard_normal(250_000) + 7.0
    # The values as whole numbers of a common power of two, for exact sums.
    parts = [math.frexp(v) for v in values.tolist()]
    least = min(e for _, e in parts) - 53
    whole = [int(m * 2**53) << (e - 53 - least) for m, e in parts]
    n = len(whole)
    total = sum(whole)
    spread = n * sum(w * w for w in whole) - total * total
    unit = Fraction(2) ** least
    for root in (False, True):
        got = _backward(values, np.array(1.0), root, True, "float64")
        for i in rng.integers(0, n, 40).tolist():
            deviation = n * whole[i] - total
            if root:
                square = Fraction(deviation**2, n * (n - 1) * spread)
                magnitude = _nearest_root(square, "float64")
                want = -magnitude if deviation < 0 else magnitude
            else:
                want = _nearest(Fraction(2 * deviation, n * (n - 1)) * unit, "float64")
            assert _same(float(got[i]), want), (root, i)
