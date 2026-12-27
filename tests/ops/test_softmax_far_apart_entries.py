# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`softmax` and `log_softmax` where the largest entry stands far above the
rest, against exact values.

Six hundred or more above the rest, the others' probabilities and the
largest's log-probability `-log1p(R)` lie below float64's ordinary range, and
each was taken in whole numbers, element by element; so was a log-probability
whose `x - max` lay on a halfway point, beside a logarithm too small for a
bound to tell from zero: a confident float32 batch of `[4096, 1000]` took 64 s.
Each is the float nearest its exact value, down to the subnormals.

A gradient further below than any float is a zero of the exact slope's own
sign. Between about 1440 and 1455 below the largest entry it was `+0`
whatever that sign. Entries as far apart as floats go leave the float64
nearest their difference a rest of any size, or no float64 at all: a float32
slice took that rest for a small correction of a share held at its floor, and
turned the share's sign.

A slope of equal largest entries alone is a ratio of whole numbers, and often on
a halfway point between two floats: then every other entry counts, however far
below. Those past a depth were taken to lie as deep as one another, so that the
wrong one of them could decide.
"""

from __future__ import annotations

import decimal
import math
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even; a float as it is."""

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


def _exact(row, log: bool) -> list:
    """Each entry's probability, or log-probability, exactly to a hundred
    digits."""

    with decimal.localcontext(prec=100, Emax=10**7, Emin=-(10**7)):
        values = [Decimal(float(v)) for v in row]
        top = max(values)
        first = values.index(top)
        rest = sum(
            ((v - top).exp() for j, v in enumerate(values) if j != first),
            Decimal(0),
        )
        if not log:
            total = 1 + rest
            return [Fraction((v - top).exp() / total) for v in values]
        # `log1p(rest)`: below 1e-30 its series, within rest^4 of it.
        if rest < Decimal("1e-30"):
            r = Fraction(rest)
            log_s = r - r * r / 2 + r**3 / 3
        else:
            log_s = Fraction((1 + rest).ln())
        return [Fraction(v - top) - log_s for v in values]


def _assert_nearest(z, dtype, log, dim=1):
    fn = F.log_softmax if log else F.softmax
    got = fn(mt.Tensor(z, dtype=dtype), dim=dim).numpy().astype(np.float64)
    rows = np.moveaxis(z, dim, -1).reshape(-1, z.shape[dim])
    got = np.moveaxis(got, dim, -1).reshape(rows.shape)
    for row, values in zip(rows, got):
        want = np.array([_nearest(v, dtype) for v in _exact(row, log)])
        np.testing.assert_array_equal(values, want)
        np.testing.assert_array_equal(np.signbit(values), np.signbit(want))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_far_apart_rows(dtype, log):
    rng = np.random.default_rng(1221)
    gaps = [66.0, 100.0, 590.0, 610.0, 700.0, 710.0, 745.0, 760.0, 2000.0]
    for _ in range(12):
        n, classes = 4, int(rng.integers(2, 12))
        z = rng.standard_normal((n, classes))
        z[np.arange(n), rng.integers(0, classes, n)] += rng.choice(gaps, n)
        _assert_nearest(z.astype(dtype), dtype, log)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_differences_on_halfway_points(dtype, log):
    # `700 - x` halfway between two floats of the dtype, beside a logarithm
    # of more than one by less than 2^-1000.
    half = 2.0**-15 if dtype == "float32" else 2.0**-44
    z = np.array(
        [
            [700.0, half, 2.0 * half + 1.0, -1.0],
            [700.0, half, -half, 3.0 * half],
            [-700.0, -1400.0 + half, -1400.0 - half, -1500.0],
        ],
        dtype=dtype,
    )
    _assert_nearest(z, dtype, log)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_an_axis_inside(dtype, log):
    rng = np.random.default_rng(1229)
    z = rng.standard_normal((2, 5, 3))
    z[:, 2, :] += 720.0
    _assert_nearest(z.astype(dtype), dtype, log, dim=1)


def _zero(sign):
    """The float a value too small for any goes to: a zero of its sign."""

    return math.copysign(0.0, sign)


def _bits(values):
    return [(v, math.copysign(1.0, v)) for v in values]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_vanished_slope_keeps_its_sign(dtype):
    for far in (
        *range(-1600, -1500, 25),
        *range(-1460, -1430),
        *range(-1400, -749, 50),
    ):
        for g in ([1.0, -3.0], [-3.0, 1.0], [2.0, 5.0], [5.0, 2.0]):
            # With `p` the far entry's share, `softmax` moves by `p (g_1 -
            # g_0)` there and by its negative at the largest.
            x = mt.Tensor([0.0, float(far)], dtype=dtype, requires_grad=True)
            F.softmax(x, dim=0).backward(mt.Tensor(g, dtype=dtype))
            want = [_zero(g[0] - g[1]), _zero(g[1] - g[0])]
            assert _bits(x.grad.tolist()) == _bits(want), (far, g)
            # `log_softmax`'s largest alone: `p g_0`, and its negative.
            x = mt.Tensor([0.0, float(far)], dtype=dtype, requires_grad=True)
            F.log_softmax(x, dim=0).backward(mt.Tensor([g[0], 0.0], dtype=dtype))
            want = [_zero(g[0]), _zero(-g[0])]
            assert _bits(x.grad.tolist()) == _bits(want), (far, g)
        x = mt.Tensor([[0.0, float(far)]], dtype=dtype, requires_grad=True)
        F.cross_entropy(x, mt.Tensor([0], dtype="int64")).backward()
        assert _bits(x.grad.tolist()[0]) == _bits([-0.0, 0.0]), far
        x = mt.Tensor([0.0, float(far)], dtype=dtype, requires_grad=True)
        mt.logsumexp(x, 0).backward(mt.Tensor(-2.0, dtype=dtype))
        assert _bits(x.grad.tolist()) == _bits([-2.0, -0.0]), far


# Slices whose first entry has all of the mass but what no float can hold: the
# others' shares are below every one, and above nothing.
_DEEPEST = [
    ("float64", [1e308, -1e308]),
    ("float64", [1e308, -1e308, 5e307]),
    ("float64", [1e300, -1e290, 3.0]),
    ("float32", [5.0, -3.4028234663852886e38]),
    ("float32", [1e10, -3e38]),
    ("float32", [3.4e38, -1e10]),
    ("float32", [3.4e38, 1e25, 1.0]),
    ("float32", [3.4e38, -3.4e38, 0.0]),
]


@pytest.mark.parametrize("dtype,entries", _DEEPEST)
@pytest.mark.parametrize("dim", [0, 1])
def test_the_deepest_entries_keep_their_signs(dtype, entries, dim):
    z = np.array([entries] * 2, dtype=dtype)
    exact = [Fraction(float(v)) for v in z[0]]
    places = range(len(entries))

    def taken(fn, g):
        """The values and the slopes of a slice, two alike side by side."""
        flow = np.array([g] * 2, dtype=dtype)
        x = mt.Tensor(z if dim else z.T, dtype=dtype, requires_grad=True)
        out = fn(x, dim=dim)
        out.backward(mt.Tensor(flow if dim else flow.T, dtype=dtype))
        both = (out.detach().numpy(), x.grad.numpy())
        both = [(v if dim else v.T).tolist() for v in both]
        assert all(_bits(first) == _bits(second) for first, second in both)
        return [_bits(first) for first, _ in both]

    logs = [-0.0, *(_nearest(v - exact[0], dtype) for v in exact[1:])]
    for g in (1.0, -2.0):
        for j in places:
            flow = [g if c == j else 0.0 for c in places]
            values, slopes = taken(F.softmax, flow)
            assert values == _bits([1.0] + [0.0] * (len(entries) - 1))
            # A share grows with its own entry, by `p (1 - p)`, and shrinks
            # with every other.
            assert slopes == _bits([_zero(g if c == j else -g) for c in places])
            values, slopes = taken(F.log_softmax, flow)
            assert values == _bits(logs)
            # `1 - p_c` with its own, and `-p_c` with every other.
            own, others = [_zero(g)] + [g] * len(exact), [-g] + [_zero(-g)] * len(exact)
            assert slopes == _bits([own[c] if c == j else others[c] for c in places])
        x = mt.Tensor(z[0], dtype=dtype, requires_grad=True)
        total = mt.logsumexp(x, 0)
        total.backward(mt.Tensor(g, dtype=dtype))
        assert total.item() == float(z[0, 0])
        assert _bits(x.grad.tolist()) == _bits([g] + [_zero(g)] * (len(entries) - 1))


def _slope(z, g, c):
    """`softmax`'s gradient at entry `c`, exactly to a hundred digits of what the
    entries below the largest add to it, however far below they lie."""

    at = [x - max(z) for x in z]
    top = [j for j, x in enumerate(at) if x == 0]
    below = [j for j, x in enumerate(at) if x != 0]
    # The factors at each exponent, added exactly, and `sum_j e_j`.
    terms, mass = defaultdict(Fraction), defaultdict(Fraction)
    for x in at:
        mass[x] += 1
    limit, n = Fraction(0), len(top)
    if c in top:
        # `(own + sum_j (g_c - g_j) e_j) / S^2` less `own / n^2`, over the others.
        own = sum((g[c] - g[j] for j in top), Fraction(0))
        limit = own / n**2
        for j in below:
            terms[at[j]] += g[c] - g[j] - 2 * own / n
            for k in below:
                terms[at[j] + at[k]] -= own / n**2
    else:
        for x, w in zip(at, g):
            terms[at[c] + x] += g[c] - w
    first = max((x for x, w in terms.items() if w), default=0)
    if first < -(10**9):
        # Past the least decimal, where the first of them alone tells the side.
        return limit + Fraction(1 if terms[first] > 0 else -1, 2**5000)
    with decimal.localcontext(prec=110, Emax=10**9, Emin=-(10**9)):

        def total(parts):
            number = {x: Decimal(x.numerator) / x.denominator for x in parts}
            return sum(
                (Decimal(w.numerator) / w.denominator * number[x].exp())
                for x, w in parts.items()
                if w
            ) + Decimal(0)

        return limit + Fraction(total(terms) / total(mass) ** 2)


def _assert_slopes(z, g, dtype):
    x = mt.Tensor(z, dtype=dtype, requires_grad=True)
    F.softmax(x, dim=0).backward(mt.Tensor(g, dtype=dtype))
    exact = [[Fraction(float(np.dtype(dtype).type(v))) for v in row] for row in (z, g)]
    want = [_nearest(_slope(*exact, c), dtype) for c in range(len(z))]
    assert _bits(x.grad.tolist()) == _bits(want), (z, g)


_ULP = {"float32": 2.0**-23, "float64": 2.0**-52}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_halfway_slope_leans_as_the_entries_below_have_it(dtype):
    ulp = _ULP[dtype]
    # A quarter of `1 + 1.5 ulp` for the first two, but for the rest: each case
    # has the others' gradients, by their depths.
    for far in (80.0, 700.0, 2999.0, 3699.0, 5999.0, 1e5, 1e30):
        for last in (0.0, 3.0, -3.0, 1.0 + ulp, -ulp / 2):
            _assert_slopes([0.0, 0.0, -far], [1.0 + ulp, -ulp / 2, last], dtype)
        # The third's and the fourth's take each other away from the first's
        # slope, `e^-2y` being `(e^-y)^2`, which leaves `e^-3y`, or a fifth's.
        g = [1.0 + 2 * ulp, ulp / 2, ulp / 2, -(1.0 - ulp / 2) / 4]
        z = [0.0, 0.0, -far, -2 * far]
        _assert_slopes(z, g, dtype)
        for last in (0.0, 4.0, -4.0, ulp / 2):
            _assert_slopes([*z, -2.5 * far], [*g, last], dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_slopes_that_hang_on_the_deepest_entries(dtype):
    ulp = _ULP[dtype]
    rows = [
        ([-8999, -11999, 1, -3699, 1, -2999], [2, -5, 1 + ulp, 1, -ulp / 2, -ulp / 2]),
        ([-5999, 1, 1, -2999], [1 + ulp, 1, -ulp / 2, -1]),
        ([-6000, -3700, 0, 0], [3, -1.5 * ulp, ulp / 2, 2]),
        ([-3700, -4400, 0, 0, -3000, -9000], [3, -1, 1, -ulp / 2, 1 + ulp, -ulp / 2]),
        ([-9000, -12000, 0, -2000, -6000.5, -3000], [1, 0.5, ulp, ulp, 1, -1.5 * ulp]),
        ([-5999, -11999, 1, 1, -4399], [ulp / 2, -5, 1 + ulp, -1, 0.5]),
        ([0, -12000, -3700, -4400, -12000], [1, 3, ulp / 2, ulp / 2, 1]),
    ]
    for z, g in rows:
        _assert_slopes([float(x) for x in z], [float(w) for w in g], dtype)
    rng = np.random.default_rng(1231)
    depths = [0.0, 0.0, 700.0, 2000.0, 2999.0, 3700.0, 4400.0, 5999.0, 6000.5, 12000.0]
    flows = [1.0, 1.0 + ulp, -ulp / 2, ulp / 2, -1.0, 0.5, 2.0, 3.0, -5.0, -1.5 * ulp]
    for _ in range(150):
        z = -rng.choice(depths, int(rng.integers(3, 8)))
        _assert_slopes(z.tolist(), rng.choice(flows, len(z)).tolist(), dtype)
