# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""logsumexp against exact values.

For a slice `z` with largest entry `m`, `logsumexp(z) = m + log1p(R)`, `R` the
sum of `exp(z_j - m)` over all but the first of the largest. A float64 value
was formed in float64 -- each exponential an ulp out, and the logarithm and
its sum with `m` rounded in turn -- and was an ulp out for one slice in sixty
of spread-out logits. Every value, float32 and float64, along any axes, is now
the float nearest its exact value.
"""

from __future__ import annotations

import decimal
import math
import struct
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")
inf, nan = math.inf, math.nan


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even, signed as `value`."""

    if isinstance(value, float):
        return value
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


def _log1p(x: Decimal) -> Decimal:
    """`log(1 + x)` for `x` from zero up, to the context's precision of
    itself: `1 + x` with as many more digits as `x` lies below one."""

    if x == 0:
        return x
    with decimal.localcontext() as context:
        context.prec += max(0, -x.adjusted()) + 5
        return (1 + x).ln()


def _logsumexp(row, prec: int = 80):
    """A slice's exact `logsumexp`: a Fraction within some 10^-(prec - 10) of
    itself, and a float where it is NaN or infinite."""

    z = [float(v) for v in row]
    if any(math.isnan(v) for v in z):
        return nan
    m = max(z)
    if math.isinf(m):
        return m
    first = z.index(m)
    with decimal.localcontext() as context:
        context.prec = prec
        rest = Decimal(0)
        for j, v in enumerate(z):
            if j == first or v == -inf:
                continue
            d = Decimal(v) - Decimal(m)
            if d > -100000:
                rest += d.exp()
        return Fraction(Decimal(m)) + Fraction(_log1p(rest))


def _bits(value: float) -> bytes:
    return struct.pack("<d", value)


def _check(got: np.ndarray, rows, dtype: str) -> None:
    misses = []
    for index, (value, row) in enumerate(zip(np.ravel(got), rows)):
        want = _nearest(_logsumexp(row), dtype)
        if not (math.isnan(want) and math.isnan(value)) and _bits(
            float(value)
        ) != _bits(want):
            misses.append((index, float(value), want))
    assert not misses, misses[:5]


@pytest.mark.parametrize("dtype", DTYPES)
def test_spread_out_rows_round_once(dtype):
    # Row 58 of these was an ulp out in float64.
    rng = np.random.default_rng(11)
    x = rng.standard_normal((60, 17)) * 10 ** rng.uniform(-3, 3, (60, 1))
    t = mt.Tensor(x.tolist(), dtype=dtype)
    rows = t.numpy().astype(np.float64)
    _check(t.logsumexp(dim=1).numpy(), rows, dtype)
    _check(t.logsumexp(dim=0).numpy(), rows.T, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_normalised_log_probabilities_round_once(dtype):
    # Their exponentials total one, less what rounding them left; the value is
    # the logarithm of that, many times smaller than an ulp of the largest.
    rng = np.random.default_rng(5)
    t = mt.Tensor((rng.standard_normal((40, 30)) * 4).tolist(), dtype=dtype)
    logp = t.log_softmax(dim=1)
    rows = logp.numpy().astype(np.float64)
    _check(logp.logsumexp(dim=1).numpy(), rows, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_other_axes_and_several_round_once(dtype):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((6, 7, 5)) * 30
    t = mt.Tensor(x.tolist(), dtype=dtype)
    v = t.numpy().astype(np.float64)
    _check(t.logsumexp(dim=1).numpy(), v.transpose(0, 2, 1).reshape(-1, 7), dtype)
    _check(t.logsumexp(dim=0).numpy(), v.transpose(1, 2, 0).reshape(-1, 6), dtype)
    kept = t.logsumexp(dim=[0, 2], keepdim=True)
    assert kept.shape == (1, 7, 1)
    _check(kept.numpy(), v.transpose(1, 0, 2).reshape(7, -1), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_long_run_rounds_once(dtype):
    # Longer than one chunk of the run's sum, whose partials fold pairwise.
    rng = np.random.default_rng(7)
    x = rng.standard_normal(12000) * 3
    t = mt.Tensor(x.tolist(), dtype=dtype)
    _check(np.array([t.logsumexp(dim=0).item()]), [t.numpy().astype(np.float64)], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_with_a_gradient_the_value_is_the_same(dtype):
    rng = np.random.default_rng(11)
    x = (rng.standard_normal((60, 17)) * 10 ** rng.uniform(-3, 3, (60, 1))).tolist()
    plain = mt.Tensor(x, dtype=dtype).logsumexp(dim=1).numpy()
    tracked = (
        mt.Tensor(x, dtype=dtype, requires_grad=True).logsumexp(dim=1).detach().numpy()
    )
    assert plain.tobytes() == tracked.tobytes()


ROWS = [
    # One entry, and one beside entries without a share: the entry itself,
    # and `+0` for a zero of either sign.
    [2.5],
    [-0.0],
    [0.0, -inf, -inf],
    [-3.0, -inf],
    # Ties: `m + log(k)`.
    [1.0, 1.0, 1.0],
    # The others far below a largest entry of zero: `log1p(R)` is `R`, a
    # subnormal float64, or below every float and positive.
    [0.0] + [-745.0] * 1000,
    [0.0, -1000.0, -1000.0],
    [0.0, -1300.0],
    # Far below a largest entry of one, and of the least subnormal: the
    # largest entry itself, for float64, the sum moving it less than half an
    # ulp; a cancellation of the least subnormal past half of it.
    [1.0, -800.0, -900.0],
    [-5e-324, -800.0],
    [-5e-324, -744.4400719213812],
    [5e-324, -744.4400719213812],
    # Differences past float64's range.
    [1.7e308, -1.7e308],
    [-1.7e308, 1.7e308, 1.7e308],
    # Non-finite largest entries.
    [inf, 1.0],
    [-inf, -inf],
    [1.0, nan],
    # `log 2` beside its float64.
    [-0.6931471805599453, -0.6931471805599453],
]


def test_edge_slices_round_once():
    for row in ROWS:
        got = mt.Tensor(row, dtype="float64").logsumexp(dim=0).item()
        want = _nearest(_logsumexp(row), "float64")
        if math.isnan(want):
            assert math.isnan(got), row
        else:
            assert _bits(got) == _bits(want), (row, got, want)


def test_float32_edge_slices_round_once():
    for row in ROWS:
        with np.errstate(over="ignore"):
            row32 = [float(np.float32(v)) for v in row]
        got = mt.Tensor(row32, dtype="float32").logsumexp(dim=0).item()
        want = _nearest(_logsumexp(row32), "float32")
        if math.isnan(want):
            assert math.isnan(got), row32
        else:
            assert _bits(float(np.float32(got))) == _bits(want), (row32, got, want)
