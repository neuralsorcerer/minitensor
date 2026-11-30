# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""softmax and log_softmax against exact values.

Along a slice `z` with largest entry `m`, `p_c = e_c / S` for `e_c = exp(z_c -
m)` and `S` their sum, and `log p_c = (z_c - m) - log1p(R)` for `R` the sum of
all but the largest's own term. A float64 probability was up to 2 ulps out, a
third to a half of them not the nearest, and a log-probability up to 2; a float32
log-probability whose `z_c - m` lay on a float32 halfway point lost the tiny
`log1p(R)` beside it to float64's rounding, and was an ulp out for a tenth of
the entries of logits spread over hundreds. Each is now the float nearest its
exact value.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")
inf, nan = math.inf, math.nan


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even, signed as `value`."""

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


def _values(row, log: bool, prec: int = 100) -> list:
    """A slice's exact values: Fractions to some 10^-(prec - 20) of
    themselves, exactly where its shares are equal, and floats where they
    are NaN, infinite or zero."""

    z = [float(v) for v in row]
    if not z or any(math.isnan(v) for v in z):
        return [nan] * len(z)
    m = max(z)
    if m == -inf:
        return [-inf if log else 0.0] * len(z)
    if m == inf:
        kept = [v == inf for v in z]
    else:
        kept = [v > -inf for v in z]
    k = sum(kept)
    with decimal.localcontext(prec=prec, Emin=-(10**6), Emax=10**6):
        if all(v == m for v, keep in zip(z, kept) if keep):
            share = Fraction(1, k)
            log_share = -Fraction((Decimal(k)).ln()) if k > 1 else 0.0
            return [
                (log_share if log else share) if keep else (-inf if log else 0.0)
                for keep in kept
            ]
        e = [
            (Decimal(v) - Decimal(m)).exp() if keep else Decimal(0)
            for v, keep in zip(z, kept)
        ]
        first = z.index(m)
        rest = sum((w for j, w in enumerate(e) if j != first), Decimal(0))
        offset = Fraction(_log1p(rest))
        whole = 1 + rest
        out = []
        for v, w, keep in zip(z, e, kept):
            if not keep:
                out.append(-inf if log else 0.0)
            elif log:
                out.append(Fraction(v) - Fraction(m) - offset)
            else:
                out.append(Fraction(w / whole))
        return out


def _same(have: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(have)
    return have == want and math.copysign(1.0, have) == math.copysign(1.0, want)


def _check(z, dtype, log, dim=-1, mask=None):
    z = np.asarray(z, dtype=dtype)
    zt = mt.Tensor(z, dtype=dtype)
    if mask is None:
        got = (F.log_softmax if log else F.softmax)(zt, dim=dim).numpy()
        mask = np.zeros(z.shape, bool)
    else:
        fn = F.masked_log_softmax if log else F.masked_softmax
        got = fn(zt, mt.Tensor(np.asarray(mask)), dim=dim).numpy()
    rows = np.moveaxis(z, dim, -1)
    have = np.moveaxis(got, dim, -1)
    masks = np.moveaxis(np.broadcast_to(mask, z.shape), dim, -1)
    for index in np.ndindex(rows.shape[:-1]):
        keep = ~masks[index]
        exact = iter(_values(rows[index][keep], log))
        for c, kept in enumerate(keep):
            value = next(exact) if kept else (-inf if log else 0.0)
            want = value if isinstance(value, float) else _nearest(value, dtype)
            assert _same(float(have[index][c]), want), (index, c, rows[index].tolist())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_values_are_the_nearest_floats(dtype, log):
    rng = np.random.default_rng(101)
    _check(rng.standard_normal((40, 9)) * 3, dtype, log)
    _check(rng.standard_normal((6, 160)) * 2, dtype, log)
    # Confident rows, one logit far above the rest.
    z = rng.standard_normal((20, 7)) * 2
    z[np.arange(20), rng.integers(0, 7, 20)] += rng.uniform(15, 45, 20)
    _check(z, dtype, log)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_spread_logits(dtype, log):
    # Exponentials below what a pair of floats holds, below float64's
    # subnormals, and past 2^-4299; and differences that need more bits than
    # the dtype has.
    rng = np.random.default_rng(103)
    for scale in (30, 300):
        _check(rng.standard_normal((25, 7)) * scale, dtype, log)
    gaps = [0.0, -30.0, -650.0, -740.0, -800.0, -3000.0]
    _check([gaps, gaps[::-1], [g / 3 for g in gaps]], dtype, log)


def test_a_log_probability_at_a_float32_halfway_point():
    # `-64 - 2^-18` lies halfway between two float32s, and `log1p(R)`, about
    # `e^-64`, puts the exact value past it: rounded in float64 first, the
    # offset was lost and the tie went to the even one, `-64`.
    got = F.log_softmax(mt.Tensor([2.0**-18, -64.0], dtype="float32"), dim=0).numpy()
    assert float(got[1]) == -(64.0 + 2.0**-17)
    # The same in float64, `-64 - 2^-47` between two float64s.
    got = F.log_softmax(mt.Tensor([2.0**-47, -64.0], dtype="float64"), dim=0).numpy()
    assert float(got[1]) == -(64.0 + 2.0**-46)
    _check([[2.0**-18, -64.0, -70.0], [0.5 + 2.0**-20, -100.0, -99.0]], "float32", True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_axes_other_than_the_last(dtype, log):
    rng = np.random.default_rng(107)
    z = rng.standard_normal((4, 6, 5)) * 4
    for dim in (0, 1):
        _check(z, dtype, log, dim=dim)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_masked_slices(dtype, log):
    rng = np.random.default_rng(109)
    z = rng.standard_normal((8, 7)) * 3
    _check(z, dtype, log, mask=rng.random((8, 7)) < 0.4)
    _check(z, dtype, log, mask=rng.random(7) < 0.4)
    _check(z, dtype, log, dim=0, mask=rng.random((8, 1)) < 0.3)
    # Scores of heads under one causal mask, and masks broadcast other ways.
    scores = rng.standard_normal((2, 3, 5, 6)) * 3
    causal = np.triu(np.ones((5, 6), bool), 1)
    for mask in (causal, rng.random((3, 1, 6)) < 0.4, rng.random((2, 1, 5, 1)) < 0.3):
        _check(scores, dtype, log, mask=mask)
    # Along an axis past which every axis has one entry, under a mask that
    # varies along it and is broadcast over the rest.
    mask = np.array([True, False, False, True]).reshape(4, 1, 1)
    _check(rng.standard_normal((3, 4, 1, 1)) * 2, dtype, log, dim=1, mask=mask)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_ties_infinities_and_nans(dtype, log):
    _check(
        [
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, -inf],
            [0.5, -inf, 2.0, -inf],
            [inf, 1.0, inf, 3.0],
            [inf, inf, inf, -inf],
            [-inf, -inf, -inf, -inf],
            [nan, 1.0, 2.0, 3.0],
            [-inf, 4.0, -inf, -inf],
        ],
        dtype,
        log,
    )
