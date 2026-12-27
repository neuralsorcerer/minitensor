# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shares and log-sums of integers' exponentials are those of the integers.

An int64 tensor was cast to float64 first, which past 2^53 moves an entry by
whole units: `softmax([2**53, 2**53 + 1])` gave each half of the mass. An int32
one was taken exactly, but rounded to float64 and then to float32, which is an
ulp off where the first lands on a point halfway between two float32s. Each is
now taken from the exact integers and rounded once.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

ANSWERS = {"int32": ("float32", 24), "int64": ("float64", 53)}
SHARES = ["softmax", "softmin", "log_softmax", "masked_softmax", "masked_log_softmax"]

# Past this many nats below the largest, only that an entry is there shows.
DEEP = 6000


def _nearest(value: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even; a value too small
    for it is a zero of its own sign."""

    if value == 0:
        return 0.0
    digits, least = (24, -149) if dtype == "float32" else (53, -1074)
    size = abs(value)
    exponent = size.numerator.bit_length() - size.denominator.bit_length()
    if Fraction(2) ** exponent > size:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - (digits - 1), least)
    return math.copysign(float(round(size / unit) * unit), value)


def _exponentials(entries: list[int]) -> tuple[list[Decimal], Decimal]:
    """`e^(x - m)` of each entry, `m` the largest, and the sum of all but one
    of those that are `m`."""

    top = max(entries)
    terms = [Decimal(-min(top - x, DEEP)).exp() for x in entries]
    return terms, sum(sorted(terms)[:-1], Decimal(0))


def _log1p(rest: Decimal) -> Fraction:
    if rest < Decimal("1e-40"):
        return Fraction(rest - rest * rest / 2)
    return Fraction((1 + rest).ln())


def _log_sum(entries: list[int]) -> Fraction:
    return max(entries) + _log1p(_exponentials(entries)[1])


def _shares(entries: list[int], kept: list[bool], name: str, dtype: str) -> list[float]:
    """`name` of one slice of integers, those not `kept` left out."""

    log = "log" in name
    if name == "softmin":
        entries = [-x for x in entries]
    inside = [x for x, keep in zip(entries, kept) if keep]
    if not inside:
        return [-math.inf if log else 0.0] * len(entries)
    terms, rest = _exponentials(inside)
    if log:
        total, top = _log1p(rest), max(inside)
        shares = [_nearest(x - top - total, dtype) for x in inside]
    else:
        shares = [_nearest(Fraction(term / (1 + rest)), dtype) for term in terms]
    shares = iter(shares)
    return [next(shares) if keep else -math.inf if log else 0.0 for keep in kept]


def _rows(dtype: str) -> np.ndarray:
    """Rows of integers past what the answer's floats hold: some near one
    another, some about a halfway point apart, and some all over the dtype."""

    rng = np.random.default_rng(1777)
    bits, digits = (32, 24) if dtype == "int32" else (64, 53)
    least, most = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    rows = [
        [least, least + 1, least + 3, least + 1, least + 40],
        [most, most - 1, most - 1, most - 700, most],
        [least, most, 0, most, least],
        [most, most - 2**digits - 1, most - 2**digits - 3, least, 0],
        [2**digits, 2**digits + 1, 2**digits + 2, 2**digits - 1, 0],
    ]
    for _ in range(20):
        base = int(rng.integers(least, most, dtype=np.int64))
        for spread in (3, 90, 2 ** (digits + 1)):
            row = [base + int(d) for d in rng.integers(-spread, spread + 1, 5)]
            rows.append([min(max(x, least), most) for x in row])
        deep = 2**digits + rng.integers(-2, 5, 4)
        rows.append([max(base, least + 2**60 if bits == 64 else 0)] * 5)
        rows[-1][1:] = [rows[-1][0] - int(d) for d in deep]
    return np.array(rows, dtype=dtype)


def _same(got, want) -> None:
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("name", SHARES)
def test_every_share_is_the_nearest_float_to_the_integers(name, dtype):
    answer, _ = ANSWERS[dtype]
    rows = _rows(dtype)
    out = np.random.default_rng(1783).random(rows.shape) < 0.35
    out &= name.startswith("masked")
    with localcontext(prec=60):
        want = [
            _shares(row, (~left).tolist(), name, answer)
            for row, left in zip(rows.tolist(), out)
        ]
    for dim, turned in ((1, lambda a: a), (0, np.transpose)):
        x = mt.Tensor(turned(rows).copy(), dtype=dtype)
        mask = [mt.Tensor(turned(out).copy(), dtype="bool")] if out.any() else []
        got = getattr(F, name)(x, *mask, dim=dim)
        assert got.dtype == answer
        _same(turned(got.numpy()), want)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("shape", [(4,), (3, 1), (2, 1, 4), (2, 1, 1), (1, 3, 4), (1,)])
def test_a_mask_counts_for_every_place_it_is_broadcast_to(shape, dtype):
    # Some slices all left out, and past the floats' digits so that depths are
    # taken of the integers themselves.
    x = mt.Tensor(_rows(dtype)[:, :4][:6].reshape(2, 3, 4), dtype=dtype)
    out = np.random.default_rng(1787).random(shape) < 0.5
    full = np.broadcast_to(out, x.shape).copy()
    for name in ("masked_softmax", "masked_log_softmax"):
        for dim in range(3):
            under = [
                getattr(F, name)(x, mt.Tensor(mask, dtype="bool"), dim=dim).numpy()
                for mask in (out, full)
            ]
            _same(*under)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_every_log_sum_is_the_nearest_float_to_the_integers(dtype):
    answer, _ = ANSWERS[dtype]
    rows = _rows(dtype)
    with localcontext(prec=60):
        whole = [_nearest(_log_sum(row), answer) for row in rows.tolist()]
        running = [
            [_nearest(_log_sum(row[: k + 1]), answer) for k in range(len(row))]
            for row in rows.tolist()
        ]
    for dim, turned in ((1, lambda a: a), (0, np.transpose)):
        x = mt.Tensor(turned(rows).copy(), dtype=dtype)
        assert mt.logsumexp(x, dim).dtype == answer
        _same(mt.logsumexp(x, dim).numpy(), whole)
        _same(turned(mt.logcumsumexp(x, dim).numpy()), running)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_a_logarithm_moves_an_integer_off_a_halfway_point(dtype):
    # `2^digits + 1` lies halfway between two floats, and rounds to the even
    # one below it alone. An exponential beside it, however small, puts the
    # logarithm above that point.
    answer, digits = ANSWERS[dtype]
    halfway, above = 2**digits + 1, float(2**digits + 2)
    alone = mt.Tensor([halfway], dtype=dtype)
    beside = mt.Tensor([halfway, 0], dtype=dtype)
    assert mt.logsumexp(alone, 0).item() == float(2**digits)
    assert mt.logsumexp(beside, 0).item() == above
    assert mt.logcumsumexp(beside, 0).tolist() == [float(2**digits), above]
    shares = mt.log_softmax(beside, 0).tolist()
    assert shares == [0.0, -above]
    assert math.copysign(1.0, shares[0]) == -1.0
    assert mt.log_softmax(alone, 0).tolist() == [0.0]


def test_the_least_integer_has_a_negative_to_softmin():
    # Its negation is no int64, but its distance from the next is one.
    least = -(2**63)
    got = F.softmin(mt.Tensor([least, least + 1], dtype="int64"), 0)
    want = F.softmax(mt.Tensor([1.0, 0.0], dtype="float64"), 0)
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("name", SHARES)
def test_booleans_have_no_shares(name):
    flags = mt.Tensor([True, False], dtype="bool")
    mask = [flags] if name.startswith("masked") else []
    with pytest.raises(ValueError, match=rf"{name}\(\) takes a tensor of numbers"):
        getattr(F, name)(flags, *mask, dim=0)
