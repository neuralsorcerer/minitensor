# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`logcumsumexp` and its gradient are rounded once.

Each prefix folded the next value into the rounded running one, so every
step's rounding stayed in every later prefix: of a thousand float64 prefixes
of standard normals most were an ulp or more out, and of a hundred thousand
some a hundred. The gradient was formed from the rounded outputs as
`exp(x + log(Σ g exp(-y)))`, its sums run as logarithms that drifted the same
way, positive and negative `g` apart and subtracted at the end: float64
slopes were tens to thousands of ulps out, and where the two parts cancelled
float32 slopes thousands.

A prefix is now carried as its largest value and the sum of the others'
`exp(x - max)` as a pair of floats, and a slope as the softmax of each prefix
summed from the end of the run back, both with a bound on what the pairs lost;
where that leaves an answer in doubt -- a prefix whose logarithm cancels its
largest value, a slope whose terms cancel -- it is formed again to as many bits
as settle it.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_DIGITS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}


def _rounded(value: Decimal, dtype: str) -> float:
    """The float nearest a decimal value, ties to even, rounded once."""

    if value == 0:
        return 0.0
    exact = Fraction(abs(value))
    digits, least, top = _DIGITS[dtype]
    e = exact.numerator.bit_length() - exact.denominator.bit_length()
    if Fraction(2) ** e > exact:
        e -= 1
    unit = Fraction(2) ** max(e - (digits - 1), least)
    near = round(exact / unit) * unit
    out = math.inf if near >= Fraction(2) ** top else float(near)
    return -out if value < 0 else out


@lru_cache(maxsize=None)
def _exp(value: float, digits: int) -> Decimal:
    """`e^value` to `digits` places, kept for values that come again."""

    with decimal.localcontext(prec=digits):
        return Decimal(value).exp()


def _totals(x):
    """The running sums of `e^x`, each to the context's precision."""

    digits, total, out = decimal.getcontext().prec, Decimal(0), []
    for v in x:
        total += _exp(float(v), digits)
        out.append(total)
    return out


def _prefixes(x):
    return [total.ln() for total in _totals(x)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_every_prefix_is_the_nearest_float(dtype):
    rng = np.random.default_rng(1701)
    with decimal.localcontext(prec=50):
        for scale in (0.01, 3.0, 300.0):
            x = (rng.standard_normal(1500) * scale).astype(dtype)
            got = F.logcumsumexp(mt.Tensor(x, dtype=dtype), 0).tolist()
            assert got == [_rounded(y, dtype) for y in _prefixes(x)], scale


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_long_run_does_not_drift(dtype):
    # A rounding at every step put a hundred float64 ulps into the prefixes
    # of a hundred thousand values.
    rng = np.random.default_rng(1709)
    x = (rng.standard_normal(100_000) * 3).astype(dtype)
    got = F.logcumsumexp(mt.Tensor(x, dtype=dtype), 0).numpy()
    with decimal.localcontext(prec=40):
        totals = _totals(x)
        for at in range(0, len(x), 997):
            assert float(got[at]) == _rounded(totals[at].ln(), dtype), at


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_along_every_axis(dtype):
    rng = np.random.default_rng(1721)
    x = (rng.standard_normal((4, 5, 6)) * 4).astype(dtype)
    with decimal.localcontext(prec=50):
        for dim in range(3):
            got = np.moveaxis(
                F.logcumsumexp(mt.Tensor(x, dtype=dtype), dim).numpy(), dim, -1
            )
            runs = np.moveaxis(x, dim, -1).reshape(-1, x.shape[dim])
            for row, run in zip(got.reshape(-1, x.shape[dim]), runs):
                assert row.tolist() == [_rounded(y, dtype) for y in _prefixes(run)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_prefixes_at_the_ends(dtype):
    inf, nan = math.inf, math.nan
    got = F.logcumsumexp(mt.Tensor([-inf, -inf, 0.0, -inf], dtype=dtype), 0).tolist()
    assert got == [-inf, -inf, 0.0, 0.0]
    got = F.logcumsumexp(mt.Tensor([1.0, inf, 2.0, -inf], dtype=dtype), 0).tolist()
    assert got == [1.0, inf, inf, inf]
    got = F.logcumsumexp(mt.Tensor([1.0, nan, inf], dtype=dtype), 0).tolist()
    assert got[0] == 1.0 and math.isnan(got[1]) and math.isnan(got[2])
    # A value far below the largest is far below anything the sum holds.
    got = F.logcumsumexp(mt.Tensor([5.0, -1000.0], dtype=dtype), 0).tolist()
    assert got == [5.0, 5.0]


def _slopes(x, g, dtype, dim=0):
    t = mt.Tensor(np.asarray(x, dtype=dtype), dtype=dtype, requires_grad=True)
    F.logcumsumexp(t, dim).backward(mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype))
    got = t.grad.tolist()
    mt.clear_autograd_graph()
    return got


def _softmax(prefix):
    """The slope `logsumexp` gives each entry of a slice, as (kind, value)."""

    inf = math.inf
    if any(math.isnan(v) for v in prefix):
        return [("nan",)] * len(prefix)
    count = sum(v == inf for v in prefix)
    if count:
        return [("pos", Decimal(1) / count) if v == inf else ("zero",) for v in prefix]
    if all(v == -inf for v in prefix):
        return [("zero",)] * len(prefix)
    digits = decimal.getcontext().prec
    total = sum((_exp(v, digits) for v in prefix if v != -inf), Decimal(0))
    return [
        ("zero",) if v == -inf else ("pos", _exp(v, digits) / total) for v in prefix
    ]


def _exact_slopes(x, g, dtype):
    """`Σ_{k ≥ i} g[k] s_k(i)` with each term multiplied out as IEEE does:
    NaN for a NaN or an infinite `g` against a zero share, a zero signed as
    the product, and the sum NaN for both infinities, a zero negative only
    where every term is, and otherwise the exact sum rounded once."""

    x, g = [float(v) for v in x], [float(v) for v in g]
    shares = [_softmax(x[: k + 1]) for k in range(len(x))]
    out = []
    for i in range(len(x)):
        terms = []
        for k in range(i, len(x)):
            share, weight = shares[k][i], g[k]
            if share[0] == "nan" or math.isnan(weight):
                terms.append(("nan",))
            elif math.isinf(weight):
                terms.append(("nan",) if share[0] == "zero" else ("inf", weight < 0))
            elif share[0] == "zero" or weight == 0:
                terms.append(("zero", math.copysign(1.0, weight) < 0))
            else:
                terms.append(("pos", Decimal(weight) * share[1]))
        infinities = {t[1] for t in terms if t[0] == "inf"}
        if any(t[0] == "nan" for t in terms) or len(infinities) == 2:
            out.append(math.nan)
        elif infinities:
            out.append(-math.inf if True in infinities else math.inf)
        elif all(t[0] == "zero" for t in terms):
            out.append(-0.0 if all(t[1] for t in terms) else 0.0)
        else:
            total = sum((t[1] for t in terms if t[0] == "pos"), Decimal(0))
            with decimal.localcontext() as context:
                # Without the last digits, which hold the roundings of
                # the shares: a halfway point is a halfway point.
                context.prec -= 5
                out.append(_rounded(+total, dtype))
    return out


def _same(got, want):
    for a, b in zip(got, want):
        if math.isnan(b):
            assert math.isnan(a), (got, want)
        else:
            assert a == b and math.copysign(1.0, a) == math.copysign(1.0, b), (
                got,
                want,
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_every_slope_is_the_nearest_float(dtype):
    rng = np.random.default_rng(1723)
    with decimal.localcontext(prec=80):
        for scale, mixed in ((3.0, False), (3.0, True), (30.0, False), (300.0, True)):
            x = (rng.standard_normal(60) * scale).astype(dtype)
            g = rng.standard_normal(60) if mixed else np.abs(rng.standard_normal(60))
            g = g.astype(dtype)
            _same(_slopes(x, g, dtype), _exact_slopes(x, g, dtype))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_slopes_along_every_axis(dtype):
    rng = np.random.default_rng(1733)
    x = (rng.standard_normal((3, 4, 5)) * 5).astype(dtype)
    g = rng.standard_normal((3, 4, 5)).astype(dtype)
    with decimal.localcontext(prec=80):
        for dim in range(3):
            got = np.moveaxis(np.array(_slopes(x, g, dtype, dim)), dim, -1)
            runs = np.moveaxis(x, dim, -1).reshape(-1, x.shape[dim])
            grads = np.moveaxis(g, dim, -1).reshape(-1, x.shape[dim])
            for row, run, grad in zip(got.reshape(-1, x.shape[dim]), runs, grads):
                _same(row.tolist(), _exact_slopes(run, grad, dtype))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_slopes_at_the_ends(dtype):
    # Each prefix's slopes are softmax's: shared among its infinities, none
    # to its `-inf` entries, and NaN throughout one that holds a NaN.
    rng = np.random.default_rng(1741)
    inf, nan = math.inf, math.nan
    values = [0.0, 1.0, -2.0, 3.5, inf, -inf, nan, 700.0, -700.0]
    weights = [0.0, -0.0, 1.0, -1.0, 2.5, inf, -inf, nan]
    with decimal.localcontext(prec=1210):
        for _ in range(250):
            n = int(rng.integers(1, 6))
            x = [values[j] for j in rng.integers(0, len(values), n)]
            g = (
                [weights[j] for j in rng.integers(0, len(weights), n)]
                if rng.uniform() < 0.5
                else rng.standard_normal(n).tolist()
            )
            x = np.array(x, dtype=dtype).tolist()
            g = np.array(g, dtype=dtype).tolist()
            _same(_slopes(x, g, dtype), _exact_slopes(x, g, dtype))


def test_a_logarithm_that_cancels_the_largest_value():
    # Log-probabilities: their exponentials add up to one but for what
    # rounding them left, and the last prefix's logarithm is that alone.
    rng = np.random.default_rng(1747)
    for dtype in ("float32", "float64"):
        for _ in range(20):
            x = rng.standard_normal(9) * 3
            x = (x - np.log(np.exp(x).sum())).astype(dtype)
            with decimal.localcontext(prec=80):
                want = [_rounded(y, dtype) for y in _prefixes(x)]
            assert F.logcumsumexp(mt.Tensor(x, dtype=dtype), 0).tolist() == want


def test_a_logarithm_far_below_the_values():
    # `log(1 + e^-800)` is no float64, but one of `e^-740` is; beside a value
    # as small, it counts with it.
    got = F.logcumsumexp(mt.Tensor([0.0, -740.0], dtype="float64"), 0).tolist()
    assert got == [0.0, math.exp(-740.0)]
    got = F.logcumsumexp(mt.Tensor([0.0, -800.0], dtype="float64"), 0).tolist()
    assert got == [0.0, 0.0] and math.copysign(1.0, got[1]) == 1.0
    tiny = 5e-324
    got = F.logcumsumexp(mt.Tensor([-tiny, -744.0], dtype="float64"), 0).tolist()
    with decimal.localcontext(prec=400):
        assert got == [-tiny, _rounded(Decimal(-744).exp() - Decimal(tiny), "float64")]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_slopes_that_cancel_exactly_are_a_positive_zero(dtype):
    # Of six equal entries the first is a third of the first three's sum and a
    # sixth of all six's: `1/3 - 2/6`, neither of them a float.
    _same(
        _slopes([0.0] * 6, [0.0, 0.0, 1.0, 0.0, 0.0, -2.0], dtype),
        [_rounded(Decimal(v), dtype) for v in (0, 0, 0)]
        + [-_rounded(Decimal(1) / 3, dtype)] * 3,
    )
    # An entry of `-inf` leaves its prefix the one before it.
    inf = math.inf
    _same(
        _slopes([0.0, -0.3, -inf, -inf], [0.0, 1.0, -3.0, 2.0], dtype),
        [0.0, 0.0, 0.0, 0.0],
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "x, g, at, sign",
    [
        # Half of the first two, less half of them all but for an entry of
        # `e^-1100` of theirs, which the sums of either dtype cannot hold.
        ([1100.0, 1100.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0], 1, -1.0),
        ([1100.0, 1100.0, 0.0, 1.0], [1.0, 1.0, 0.0, -1.0], 1, 1.0),
        # Entries that a mask of a large negative number leaves.
        ([0.0, 0.0, -1e9, -1e9], [0.0, 1.0, 0.0, -1.0], 0, 1.0),
        ([0.0, 0.0, -1e9, -1e9], [0.0, -1.0, 2.0, -1.0], 0, -1.0),
        ([0.3, 0.1, -1e30, -2e30], [0.0, 1.0, -2.0, 1.0], 1, 1.0),
        # Where all that is left takes the products of two such entries.
        (
            [1.0, 1.0, 1.0, -1099.0, -2199.0, -2199.0, -2199.0],
            [0.5, 0.5, 0.5, -1.0, 1.0, 1.0, -1.0],
            3,
            -1.0,
        ),
        (
            [456.0, -540.7, -735.1, -231.6, 1061.79, -803.35, 4619.8, 124.9, 39.3],
            [2.0, 0.5, 1.0, 2.0, -1.0, 1.0, 0.5, -1.0, 2.0],
            4,
            -1.0,
        ),
    ],
)
def test_a_slope_too_small_is_a_zero_of_its_own_sign(x, g, at, sign, dtype):
    slope = _slopes(x, g, dtype)[at]
    assert slope == 0.0 and math.copysign(1.0, slope) == sign


def _expanded(x, g, at, orders=6):
    """The slope of `x[at]` where every two entries are equal or far apart, as
    `{d: c}` for the sum of `c e^d`: each prefix's reciprocal a series in the
    exponentials of its gaps, the coefficients whole numbers' quotients."""

    out = {}

    def add(terms, d, c):
        terms[d] = terms.get(d, 0) + c

    for k in range(at, len(x)):
        seen = [Fraction(v) for v in x[: k + 1] if v != -math.inf]
        top = max(seen, default=Fraction(0))
        like = sum(v == top for v in seen)
        rest = {}
        for v in seen:
            if v != top:
                add(rest, v - top, Fraction(-1, like))
        terms = {Fraction(0): Fraction(g[k]) / max(like, 1)}
        for _ in range(orders):
            following = {}
            for d, c in terms.items():
                add(out, d + Fraction(x[at]) - top, c)
                for a, b in rest.items():
                    add(following, a + d, b * c)
            terms = following
    return {d: c for d, c in out.items() if c}


def _nearest_beside(whole: Fraction, side: int, dtype: str) -> float:
    """The float nearest `whole` and something far smaller of the sign `side`."""

    digits, least, _ = _DIGITS[dtype]
    size = abs(whole)
    e = size.numerator.bit_length() - size.denominator.bit_length()
    if Fraction(2) ** e > size:
        e -= 1
    unit = Fraction(2) ** max(e - (digits - 1), least)
    low, rest = divmod(size / unit, 1)
    up = rest > Fraction(1, 2)
    if rest == Fraction(1, 2):
        up = low % 2 == 1 if side == 0 else (side > 0) == (whole > 0)
    out = float((low + up) * unit)
    return -out if whole < 0 else out


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_masks_of_every_depth(dtype):
    # Masked entries take what is left of a slope over whole numbers off a
    # halfway point, or leave it a zero of one sign or the other, by as little
    # as `e^-(3e38)` of it.
    rng = np.random.default_rng(1759)
    half = 2.0 ** (-24 if dtype == "float32" else -53)
    depths = [75.0, 100.0, 300.0, 500.0, 720.0, 1e4, 3.5e4, 1e9, 2.5e9, 5e9, 1e30, 3e38]
    halfway = zeros = 0
    for trial in range(400):
        n, count = int(rng.integers(2, 9)), int(rng.integers(1, 4))
        masks = rng.choice(depths, count, replace=False)
        x = rng.choice([0.0, *-masks], n, p=[0.55] + [0.45 / count] * count)
        if trial % 5 == 0:
            x[rng.random(n) < 0.2] = -math.inf
        x = x.astype(dtype).tolist()
        if trial % 2:
            g = rng.integers(-3, 4, n)
        else:
            # Shares of whole numbers of half units in the last place, about
            # one and a half: every second sum of them ends halfway.
            g = rng.integers(-6, 7, n) * half
            g[rng.integers(n)] = rng.choice([1.5, -1.5])
            g *= np.maximum(np.cumsum(np.equal(x, 0.0)), 1)
        g = g.astype(dtype)
        got = _slopes(x, g, dtype)
        for at in range(n):
            if x[at] == -math.inf or not any(g[at:]):
                want = -0.0 if (np.signbit(g[at:])).all() else 0.0
                _same([got[at]], [want])
                continue
            terms = _expanded(x, g.tolist(), at)
            whole = terms.pop(Fraction(0), Fraction(0))
            lead = max(terms, default=None)
            size = Decimal(0)
            with decimal.localcontext(prec=80):
                for d, c in terms.items():
                    if d - lead > -200:
                        gap = Decimal((d - lead).numerator) / (d - lead).denominator
                        size += Decimal(c.numerator) / c.denominator * gap.exp()
                side = int(size.compare(0))
                if lead is not None and lead > -90:
                    size *= (Decimal(lead.numerator) / lead.denominator).exp()
                    want = _rounded(
                        Decimal(whole.numerator) / whole.denominator + size, dtype
                    )
                elif whole:
                    want = _nearest_beside(whole, side, dtype)
                elif side and lead > -2000:
                    size *= (Decimal(lead.numerator) / lead.denominator).exp()
                    want = math.copysign(_rounded(size, dtype), side)
                else:
                    want = math.copysign(0.0, side) if side else 0.0
            _same([got[at]], [want])
            zeros += whole == 0 and side != 0 and want == 0
            halfway += bool(whole) and want != _nearest_beside(whole, 0, dtype)
    assert halfway > 50 and zeros > 300


def test_a_halfway_point_broken_by_entries_far_below():
    # With `x = [0, 0, -80]` the largest entry's slope is
    # `g[0] + g[1] / 2 + g[2] / (2 + e^-80)`: here `1 + 1.5 * 2^-52` less a part
    # 2^-117 of it -- halfway between two floats but for that part, which a
    # pair's sum drops and a crumb beside it keeps. Ties to even would round
    # it up.
    for dtype, place in (("float64", 2.0**-52), ("float32", 2.0**-23)):
        got = _slopes([0.0, 0.0, -80.0], [1.0 + place, 0.0, place], dtype)
        assert got[0] == 1.0 + place, (dtype, got)
