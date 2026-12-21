# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`normalize` and `renorm` over the largest magnitude, the smallest one and
the count of entries that are not zero are the floats nearest the exact
values.

Each slice was divided by its norm as computed: the two magnitudes are
exact, but `renorm` took the cap over the norm rounded and the product
rounded again, and the count was rounded to the dtype, which in float32 is
inexact past 2^24 entries. The gradient took the norm's slope as tensor
operations, the incoming gradient less its share at the extreme entries in
two roundings and more. Each value is now the exact element over the exact
norm, or times the cap over it, rounded once; and each slope of the
gradient -- `c (g_k - w_k D / (K n)) / n` for the `K` entries at the extreme
magnitude `n`, `w_k` their sign and zero at any other, `D` the dot of the
incoming gradient and the slice, or `c g_k / n` over a count, which does not
move -- is rounded once, an exact zero `+0`.

The reference is exact, in fractions, and rounded to the nearest float, ties
to even.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

ORDERS = [math.inf, -math.inf, 0]

# A floor and a cap for each order that some slices fall under and some not.
LIMITS = {math.inf: 1.0, -math.inf: 0.05, 0: 6.5}


def _nearest(value: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest an exact value, ties to even."""
    if value == 0:
        return 0.0
    digits, least, top = (53, -1074, 1024) if dtype == "float64" else (24, -149, 128)
    sign, value = (-1.0 if value < 0 else 1.0), abs(value)
    power = value.numerator.bit_length() - value.denominator.bit_length()
    if Fraction(2) ** power > value:
        power -= 1
    quantum = Fraction(2) ** max(power - digits + 1, least)
    scaled = value / quantum
    whole, rest = divmod(scaled.numerator, scaled.denominator)
    if 2 * rest > scaled.denominator or (
        2 * rest == scaled.denominator and whole % 2 == 1
    ):
        whole += 1
    if whole * quantum >= Fraction(2) ** top:
        return sign * math.inf
    return sign * float(whole * quantum)


def _held(value: float, dtype: str) -> Fraction:
    """A setting as the dtype holds it."""
    return Fraction(float(np.array(value, dtype=dtype)))


def _norm(row, p) -> Fraction:
    """The exact norm of a row of order zero or an infinity."""
    if p == 0:
        return Fraction(sum(1 for v in row if v != 0))
    magnitudes = [abs(Fraction(v)) for v in row]
    return max(magnitudes) if p > 0 else min(magnitudes)


def _slopes(row, g, p, c: Fraction, n: Fraction, dtype):
    """Each exact slope of a row taken over its norm `n`, times `c`, at an
    incoming gradient `g`, rounded; an exact zero `+0`."""
    exact = [Fraction(v) for v in row]
    shares = [Fraction(w) for w in g]
    if p == 0:
        weights = [0] * len(row)
    else:
        weights = [(v > 0) - (v < 0) if abs(v) == n else 0 for v in exact]
    count = sum(1 for w in weights if w != 0) or 1
    dot = sum(v * w for v, w in zip(exact, shares))
    return [
        _nearest(c * (w - k * dot / (count * n)) / n, dtype)
        for w, k in zip(shares, weights)
    ]


def _rows(seed, dtype):
    """Rows of mixed sizes, every third with entries tied at the first one's
    magnitude, and every fourth holding a zero."""
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((40, 7)) * np.exp2(rng.integers(-8, 8, (40, 1)))
    rows = rows.astype(dtype)
    for i in range(0, 40, 3):
        tied = rng.choice(np.arange(1, 7), 2, replace=False)
        rows[i, tied] = abs(rows[i, 0]) * rng.choice([-1.0, 1.0], 2)
    for i in range(1, 40, 4):
        rows[i, rng.integers(0, 7)] = 0.0
    return rows


def _same(got, want) -> bool:
    """Whether two runs agree bit for bit, the signs of zeros with them."""
    return len(got) == len(want) and all(
        (math.isnan(a) and math.isnan(b))
        or (a == b and math.copysign(1.0, a) == math.copysign(1.0, b))
        for a, b in zip(got, want)
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", ORDERS)
def test_values_are_the_nearest_floats(p, dtype):
    rows = _rows(11, dtype)
    limit = LIMITS[p]
    floor, cap = _held(limit, dtype), _held(limit, dtype)
    got = mt.normalize(mt.Tensor(rows, dtype=dtype), p=p, dim=1, eps=limit).tolist()
    capped = mt.renorm(mt.Tensor(rows, dtype=dtype), p, 0, limit).tolist()
    under = over = 0
    for row, out, scaled in zip(rows.tolist(), got, capped):
        n = _norm(row, p)
        divisor = max(n, floor)
        want = [_nearest(Fraction(v) / divisor, dtype) for v in row]
        assert _same(out, want), (p, row, out, want)
        if n > cap:
            over += 1
            want = [_nearest(Fraction(v) * cap / n, dtype) for v in row]
        else:
            under += 1
            want = row
        assert _same(scaled, want), (p, row, scaled, want)
    assert over and under


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", ORDERS)
def test_gradients_are_the_nearest_floats(p, dtype):
    rows = _rows(23, dtype)
    rng = np.random.default_rng(5)
    g = rng.standard_normal(rows.shape).astype(dtype)
    # Every fifth incoming gradient along the signs of the entries at the
    # extreme magnitude, but for a little: what they give up all but
    # cancels.
    for i in range(0, 40, 5):
        if p != 0:
            at = np.abs(rows[i]) == float(_norm(rows[i].tolist(), p))
            g[i] = np.where(at, np.sign(rows[i]) * 3.0, 0.0) + g[i] * 2.0**-20
    limit = LIMITS[p]
    held = _held(limit, dtype)
    x = mt.Tensor(rows, dtype=dtype, requires_grad=True)
    mt.normalize(x, p=p, dim=1, eps=limit).backward(mt.Tensor(g, dtype=dtype))
    y = mt.Tensor(rows, dtype=dtype, requires_grad=True)
    mt.renorm(y, p, 0, limit).backward(mt.Tensor(g, dtype=dtype))
    for row, w, out, capped in zip(
        rows.tolist(), g.tolist(), x.grad.tolist(), y.grad.tolist()
    ):
        n = _norm(row, p)
        if n >= held:
            want = _slopes(row, w, p, Fraction(1), n, dtype)
        else:
            want = [_nearest(Fraction(v) / held, dtype) for v in w]
        assert _same(out, want), (p, row, w, out, want)
        want = _slopes(row, w, p, held, n, dtype) if n > held else w
        assert _same(capped, want), (p, row, w, capped, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_ties_share_the_slope_and_cancel_to_plus_zero(dtype):
    def grad(row, g, p):
        x = mt.Tensor([row], dtype=dtype, requires_grad=True)
        mt.normalize(x, p=p, dim=1).backward(mt.Tensor([g], dtype=dtype))
        return x.grad.tolist()[0]

    # Along the tied entries' signs every slope is exactly zero.
    assert _same(grad([3.0, -3.0, 1.0], [1.0, -1.0, 0.0], math.inf), [0.0] * 3)
    assert _same(grad([2.0, -5.0, -2.0], [-4.0, 0.0, 4.0], -math.inf), [0.0] * 3)
    # Two entries at the largest magnitude take half the share each.
    assert grad([2.0, -2.0, 1.0], [1.0, 0.0, 0.0], math.inf) == [0.25, 0.25, 0.0]
    # Over a count the slice moves by the incoming gradient alone.
    assert grad([0.0, 2.0, -1.0, 0.0], [1.0, 3.0, -0.0, 6.0], 0) == [0.5, 1.5, 0.0, 3.0]
    # Two entries of one: `(a - b) / 2` exactly halfway between two floats
    # goes to the even one.
    digits = 53 if dtype == "float64" else 24
    a, b = 2.0 + 2.0 ** (2 - digits), -(2.0 ** (1 - digits))
    half = Fraction(1) + Fraction(3, 2) * Fraction(2) ** (1 - digits)
    even = 1.0 + 2.0 ** (2 - digits)
    assert (Fraction(a) - Fraction(b)) / 2 == half and _nearest(half, dtype) == even
    assert grad([1.0, 1.0], [a, b], math.inf) == [even, -even]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_cap_over_the_norm_is_rounded_once(dtype):
    # `x cap / n` exactly halfway: `0.75 (1 + 2^(1-d))` between two floats
    # goes to the even one.
    digits = 53 if dtype == "float64" else 24
    x = 1.0 + 2.0 ** (1 - digits)
    got = mt.renorm(mt.Tensor([[x, 2.0]], dtype=dtype), math.inf, 0, 1.5).tolist()[0]
    assert got == [_nearest(Fraction(x) * Fraction(3, 4), dtype), 1.5]
    assert got[0] == 0.75 + 2.0 ** (1 - digits)
    # A cap whose quotient by the norm is not a float: each value is the
    # nearest to `x cap / n`, not `x` times that quotient rounded, which
    # rounds some rows twice.
    rows = _rows(3, dtype)
    got = mt.renorm(mt.Tensor(rows, dtype=dtype), math.inf, 0, 0.1).tolist()
    cap, twice = _held(0.1, dtype), 0
    for row, out in zip(rows.tolist(), got):
        n = _norm(row, math.inf)
        if n <= cap:
            assert out == row
            continue
        want = [_nearest(Fraction(v) * cap / n, dtype) for v in row]
        assert out == want
        factor = Fraction(_nearest(cap / n, dtype))
        twice += want != [_nearest(Fraction(v) * factor, dtype) for v in row]
    assert twice


def test_special_values():
    inf, nan = math.inf, math.nan

    def normalize(row, p, eps=1e-12, dtype="float64"):
        return mt.normalize(
            mt.Tensor([row], dtype=dtype), p=p, dim=1, eps=eps
        ).tolist()[0]

    def renorm(row, p, cap):
        return mt.renorm(mt.Tensor([row], dtype="float64"), p, 0, cap).tolist()[0]

    # An infinite largest magnitude divides each by itself.
    got = normalize([inf, 1.0], inf)
    assert math.isnan(got[0]) and _same(got[1:], [0.0])
    # The smallest magnitude of a slice holding an infinity is finite.
    assert normalize([inf, -2.0], -inf) == [inf, -1.0]
    # The count takes a NaN as an entry that is not zero.
    got = normalize([nan, 2.0, 0.0], 0)
    assert math.isnan(got[0]) and _same(got[1:], [1.0, 0.0])
    got = renorm([nan, -2.0], 0, 1.0)
    assert math.isnan(got[0]) and got[1] == -1.0
    # Any other NaN makes the slice NaN.
    assert all(math.isnan(v) for v in normalize([nan, 1.0], -inf))
    assert all(math.isnan(v) for v in renorm([nan, 1.0], inf, 1.0))
    # A smallest magnitude of zero lies under any floor; with none it divides.
    assert normalize([0.0, 3.0], -inf, 0.5) == [0.0, 6.0]
    got = normalize([0.0, 3.0], -inf, 0.0)
    assert math.isnan(got[0]) and got[1] == inf
    assert renorm([0.0, 3.0], -inf, 0.0) == [0.0, 3.0]
    # A cap of zero leaves `x 0` of a slice over it.
    assert _same(renorm([3.0, -4.0], inf, 0.0), [0.0, -0.0])
    # Nothing is over an infinite cap.
    assert renorm([inf, 1.0], inf, inf) == [inf, 1.0]
    # An infinite floor divides each value to a zero of its sign, for every
    # order and dtype.
    for p in (inf, -inf, 0, 1, 2, 3):
        for dtype in ("float32", "float64"):
            assert _same(normalize([1.0, -2.0], p, inf, dtype), [0.0, -0.0])


def test_infinite_incoming_gradients():
    def grad(row, g, p):
        x = mt.Tensor([row], dtype="float64", requires_grad=True)
        mt.normalize(x, p=p, dim=1).backward(mt.Tensor([g], dtype="float64"))
        return x.grad.tolist()[0]

    inf = math.inf
    # Short of the largest magnitude an entry moves by its own share alone;
    # at it, by what its terms make: here an infinity less an infinity.
    got = grad([3.0, -1.0, 2.0], [inf, 4.0, 1.0], inf)
    assert math.isnan(got[0]) and got[1:] == [4.0 / 3.0, 1.0 / 3.0]
    assert grad([3.0, -1.0, 2.0], [1.0, 4.0, inf], inf) == [-inf, 4.0 / 3.0, inf]
    # Over a count each entry moves alone.
    assert grad([0.0, 2.0, -1.0], [inf, 1.0, -inf], 0) == [inf, 0.5, -inf]
    # A cap of zero takes each finite term to zero and each infinite one to
    # NaN: at the largest magnitude, zero times the infinite dot.
    x = mt.Tensor([[3.0, -1.0, 2.0]], dtype="float64", requires_grad=True)
    mt.renorm(x, inf, 0, 0.0).backward(mt.Tensor([[1.0, 4.0, inf]], dtype="float64"))
    got = x.grad.tolist()[0]
    assert math.isnan(got[0]) and math.isnan(got[2])
    assert got[1] == 0.0 and math.copysign(1.0, got[1]) == 1.0


def test_float32_counts_past_two_to_the_twenty_four():
    # 2^24 + 3 ones: the count is not a float32, and each value -- and each
    # slope -- is the float32 nearest one over the exact count, not over the
    # count rounded.
    count = 2**24 + 3
    want = _nearest(Fraction(1, count), "float32")
    assert want != _nearest(Fraction(1, 2**24 + 4), "float32")
    x = mt.ones((1, count), dtype="float32", requires_grad=True)
    got = mt.normalize(x, p=0, dim=1)
    assert got[0, :2].tolist() == [want] * 2 and got[0, -1:].tolist() == [want]
    got.backward(mt.ones((1, count), dtype="float32"))
    assert x.grad[0, :2].tolist() == [want] * 2 and x.grad[0, -1:].tolist() == [want]


def test_orders_it_refuses():
    row = mt.Tensor([[1.0, 2.0]], dtype="float64")
    for p, match in ((-1.0, "positive, 0, or"), (math.nan, "not be NaN")):
        with pytest.raises(ValueError, match=match):
            mt.normalize(row, p=p, dim=1)
        with pytest.raises(ValueError, match=match):
            mt.renorm(row, p, 0, 1.0)
