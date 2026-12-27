# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Distances of every order, and their gradients, are the floats nearest the
exact values.

For an order other than 1 and 2 a distance was the norm of a difference that
had been rounded first, and its gradient took that rounded difference too:
between rows that lie close together, or where a shift cancels most of one,
few digits were left. `dist`, `cdist`, `pdist` and `pairwise_distance` now
take the exact differences, and round each distance once and each gradient
once, over every row that a row is taken against.

The references take the powers and the sums in `decimal`, at the digits that
the least of the powers needs: a distance may lie on the halfway point between
two floats but for that one.
"""

from __future__ import annotations

import decimal
import math
import time
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

ORDERS = (0.5, 1.5, 2.5, 3.0, 4.0, 7.25, 40.0)
DTYPES = ("float32", "float64")
inf, nan = math.inf, math.nan


def _nearest(value, dtype):
    """The float of `dtype` nearest `value`, a Fraction or a Decimal of the
    context's digits, ties to even: a zero of its sign where it vanishes, and
    `+0` for nothing.

    A Decimal within `10^-60` of itself of a halfway point, but for the
    digits past ninety, is on it but for its own rounding.
    """
    if value == 0:
        return 0.0
    near = Fraction(0)
    if isinstance(value, Decimal):
        if value.adjusted() < -400:
            return math.copysign(0.0, value)
        near = Fraction(1, 10 ** (decimal.getcontext().prec - 30))
    digits, least, top = (53, -1074, 1024) if dtype == "float64" else (24, -149, 128)
    exact = Fraction(value)
    sign, exact = (-1.0 if exact < 0 else 1.0), abs(exact)
    power = exact.numerator.bit_length() - exact.denominator.bit_length()
    if Fraction(2) ** power > exact:
        power -= 1
    unit = Fraction(2) ** max(power - digits + 1, least)
    whole, rest = divmod(exact / unit, 1)
    if abs(rest - Fraction(1, 2)) * unit <= exact * near:
        rest = Fraction(1, 2)
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2 == 1):
        whole += 1
    return sign * (inf if whole * unit >= Fraction(2) ** top else float(whole * unit))


def _context(rows, p):
    """Digits for the sums of `|d|^p` over each of `rows` and what they
    leave of a halfway point: ninety past the least power of any."""

    apart = 0.0
    for d in rows:
        logs = [_log10(abs(v)) for v in d if v]
        apart = max(apart, p * (max(logs) - min(logs))) if logs else apart
    return localcontext(
        prec=90 + int(apart), Emin=decimal.MIN_EMIN, Emax=decimal.MAX_EMAX
    )


def _log10(value):
    return math.log10(value.numerator) - math.log10(value.denominator)


def _same(got, want):
    """Whether two nested lists hold the same floats, signs of zeros too."""

    if isinstance(want, list):
        return len(got) == len(want) and all(map(_same, got, want))
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _differences(a, b, dtype, shift=0.0):
    """The exact `a - b + shift` of two rows, the shift read at their width."""

    shift = Fraction(float(np.asarray(shift, dtype=dtype)))
    return [Fraction(float(x)) - Fraction(float(y)) + shift for x, y in zip(a, b)]


def _decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _distance(d, p):
    """The exact `p`-norm of a row of differences."""

    total = sum((_decimal(abs(v)) ** Decimal(p) for v in d if v), Decimal(0))
    return total ** (1 / Decimal(p)) if total else Decimal(0)


def _slopes(pairs, p, dtype):
    """The floats nearest `Σ g sign(d) (|d| / D)^(p - 1)` at each entry, over
    `pairs` of a row of differences `d`, `D` long, and its gradient `g`."""

    with _context([d for d, _ in pairs], p):
        sums = [Decimal(0)] * len(pairs[0][0])
        for d, g in pairs:
            length = _distance(d, p)
            for k, v in enumerate(d):
                if v:
                    share = (_decimal(abs(v)) / length) ** (Decimal(p) - 1)
                    sums[k] += Decimal(float(g if v > 0 else -g)) * share
        return [_nearest(total, dtype) for total in sums]


def _distances(rows, others, p, dtype, shift=0.0):
    """The floats nearest the `p`-distances of `rows` from `others`."""

    def nearest(a, b):
        d = _differences(a, b, dtype, shift)
        with _context([d], p):
            return _nearest(_distance(d, p), dtype)

    return [[nearest(a, b) for b in others] for a in rows]


def _shares(d, p):
    """How much a distance of order `p` moves with the magnitude of each of
    its differences `d`: exact, or to the context's digits."""

    if math.isinf(p):
        sizes = [abs(v) for v in d]
        extreme = max(sizes) if p > 0 else min(sizes)
        ties = sizes.count(extreme)
        return [Decimal(v == extreme and v != 0) / ties for v in sizes]
    length = _distance(d, p)
    if not length:
        return [Decimal(0)] * len(d)
    power = Decimal(p) - 1
    return [(_decimal(abs(v)) / length) ** power if v else Decimal(0) for v in d]


def _broadcast_slopes(a, b, g, p, axes, shift=0.0):
    """The floats nearest the gradient at `g` of the `p`-distances between
    rows of `a` and `b`, over their last `axes` axes and broadcast against
    each other, in each of the two at its own dtype: of every entry the sum
    over the places it is put to, taken exactly. A sum of nothing is `+0`,
    and what `b` does not share is the negative of what `a` moves by."""

    whole = np.broadcast_shapes(a.shape, b.shape)
    lead = whole[: len(whole) - axes]
    count, width = math.prod(lead), math.prod(whole[len(lead) :])
    wide = np.result_type(a, b)
    x, y = (np.broadcast_to(v, whole).reshape(count, width) for v in (a, b))
    rows = [_differences(u, v, wide, shift) for u, v in zip(x, y)]
    flows = np.broadcast_to(g, lead).reshape(count).tolist()
    found = []
    with _context(rows, abs(p) if math.isfinite(p) else 1.0):
        slopes = [
            [Decimal(flow if v > 0 else -flow) * share for v, share in zip(d, shares)]
            for flow, d, shares in zip(flows, rows, (_shares(d, p) for d in rows))
        ]
        for operand, sign in (a, 1.0), (b, -1.0):
            entries = np.arange(operand.size).reshape(operand.shape)
            entries = np.broadcast_to(entries, whole).reshape(count, width).tolist()
            sums = [Decimal(0)] * operand.size
            for places, row in zip(entries, slopes):
                for place, slope in zip(places, row):
                    sums[place] += slope
            values = [sign * _nearest(total, str(operand.dtype)) for total in sums]
            if operand.shape != whole:
                values = [value or 0.0 for value in values]
            found.append(np.array(values).reshape(operand.shape).tolist())
    return found


def _points(rng, dtype, shape):
    return (rng.standard_normal(shape) * 10.0 ** rng.uniform(-3, 3, shape)).astype(
        dtype
    )


def _beside(rng, a, dtype):
    """Rows that nearly coincide with those of `a`."""

    return (a * (1 + rng.standard_normal(a.shape) * 1e-6)).astype(dtype)


def _tensor(values, dtype="float64", **options):
    return mt.Tensor(np.asarray(values, dtype=dtype), dtype=dtype, **options)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", ORDERS)
def test_values_are_the_nearest_floats(p, dtype):
    rng = np.random.default_rng(601)
    a = _points(rng, dtype, (6, 4))
    b = np.concatenate([_points(rng, dtype, (3, 4)), _beside(rng, a[:3], dtype)])
    want = _distances(a, b, p, dtype)
    assert _same(mt.cdist(_tensor(a, dtype), _tensor(b, dtype), p).tolist(), want)
    points = np.concatenate([a, b[3:]])
    want = _distances(points, points, p, dtype)
    pairs = [want[i][j] for i in range(9) for j in range(i + 1, 9)]
    assert _same(mt.pdist(_tensor(points, dtype), p).tolist(), pairs)
    for shift in (1e-6, 0.0, 0.3):
        got = mt.pairwise_distance(_tensor(a, dtype), _tensor(b, dtype), p=p, eps=shift)
        want = [_distances([x], [y], p, dtype, shift)[0][0] for x, y in zip(a, b)]
        assert _same(got.tolist(), want), shift
    want = _distances([a.ravel()], [b.ravel()], p, dtype)[0][0]
    assert _same(mt.dist(_tensor(a, dtype), _tensor(b, dtype), p).item(), want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", ORDERS)
def test_gradients_are_the_nearest_floats(p, dtype):
    rng = np.random.default_rng(607)
    a = _points(rng, dtype, (5, 4))
    b = np.concatenate([_points(rng, dtype, (3, 4)), _beside(rng, a[:2], dtype)])
    # An entry that a row shares with one it is taken against.
    b[0, 1] = a[2, 1]
    x, y = (_tensor(v, dtype, requires_grad=True) for v in (a, b))
    g = _points(rng, dtype, (5, 5))
    mt.cdist(x, y, p).backward(_tensor(g, dtype))
    d = [[_differences(u, v, dtype) for v in b] for u in a]
    back = [[_differences(v, u, dtype) for u in a] for v in b]
    want = [_slopes(list(zip(d[i], g[i])), p, dtype) for i in range(5)]
    assert _same(x.grad.tolist(), want)
    want = [_slopes(list(zip(back[j], g[:, j])), p, dtype) for j in range(5)]
    assert _same(y.grad.tolist(), want)

    z = _tensor(a, dtype, requires_grad=True)
    mt.pdist(z, p).backward(_tensor(g[np.triu_indices(5, 1)], dtype))
    both = np.triu(g, 1) + np.triu(g, 1).T
    want = [
        _slopes(
            [(_differences(a[i], a[j], dtype), both[i, j]) for j in range(5) if j != i],
            p,
            dtype,
        )
        for i in range(5)
    ]
    assert _same(z.grad.tolist(), want)

    for shift in (1e-6, 0.3):
        x.grad = y.grad = None
        mt.pairwise_distance(x, y, p=p, eps=shift).backward(_tensor(g[0], dtype))
        want = [
            _slopes([(_differences(a[i], b[i], dtype, shift), g[0, i])], p, dtype)
            for i in range(5)
        ]
        assert _same(x.grad.tolist(), want), shift
        assert _same(y.grad.tolist(), [[-v for v in row] for row in want]), shift


ALL_ORDERS = (0.5, 1.0, 1.5, 2.0, 3.0, 7.25, inf, -inf)
PAIRS_OF_DTYPES = [
    ("float32", "float32"),
    ("float64", "float64"),
    ("float32", "float64"),
    ("float64", "float32"),
]


@pytest.mark.parametrize("dtypes", PAIRS_OF_DTYPES)
@pytest.mark.parametrize("p", ALL_ORDERS)
def test_an_operand_broadcast_moves_by_an_exact_sum(p, dtypes):
    # An entry put to several places has the one slope, their sum rounded
    # once, in its own operand's dtype: over the rows it is in, over the
    # coordinates it stands at, and over both.
    rng = np.random.default_rng(631)
    for shape, other in [
        ((4,), (3, 4)),
        ((1, 4), (3, 4)),
        ((3, 1), (3, 4)),
        ((1, 1), (3, 4)),
        ((), (2, 3)),
        ((2, 1, 4), (3, 1)),
        ((2, 3, 1), (1, 3, 4)),
        ((3, 4), (3, 4)),
    ]:
        a, b = (_points(rng, d, s) for d, s in zip(dtypes, (shape, other)))
        for shift in (1e-6, 0.0):
            x, y = (_tensor(v, str(v.dtype), requires_grad=True) for v in (a, b))
            out = mt.pairwise_distance(x, y, p=p, eps=shift)
            g = _points(rng, out.dtype, tuple(out.shape))
            out.backward(_tensor(g, out.dtype))
            want = _broadcast_slopes(a, b, g, p, 1, shift)
            assert _same([x.grad.tolist(), y.grad.tolist()], want), (shape, shift)


@pytest.mark.parametrize("dtypes", PAIRS_OF_DTYPES[1:3])
@pytest.mark.parametrize("p", ALL_ORDERS)
def test_batches_and_whole_tensors_broadcast_against_each_other(p, dtypes):
    rng = np.random.default_rng(641)
    # `cdist` takes each row of a batch against each of the other's, and
    # `dist` the whole of both.
    a, b = (_points(rng, d, s) for d, s in zip(dtypes, ((2, 1, 2, 3), (3, 2, 3))))
    x, y = (_tensor(v, str(v.dtype), requires_grad=True) for v in (a, b))
    out = mt.cdist(x, y, p)
    assert tuple(out.shape) == (2, 3, 2, 2)
    g = _points(rng, out.dtype, tuple(out.shape))
    out.backward(_tensor(g, out.dtype))
    want = _broadcast_slopes(a[..., :, None, :], b[..., None, :, :], g, p, 1)
    want = [np.array(v).reshape(o.shape).tolist() for v, o in zip(want, (a, b))]
    assert _same([x.grad.tolist(), y.grad.tolist()], want)
    for shape, other in [((2, 1, 3), (4, 1)), ((3,), (2, 3)), ((), (2, 2))]:
        a, b = (_points(rng, d, s) for d, s in zip(dtypes, (shape, other)))
        x, y = (_tensor(v, str(v.dtype), requires_grad=True) for v in (a, b))
        out = mt.dist(x, y, p)
        g = _points(rng, "float32", ())
        out.backward(_tensor(g, out.dtype))
        want = _broadcast_slopes(a, b, g, p, max(a.ndim, b.ndim))
        assert _same([x.grad.tolist(), y.grad.tolist()], want), shape


@pytest.mark.parametrize("p", (*ALL_ORDERS, 0.0))
def test_what_is_put_to_no_place_does_not_move(p):
    # Rows of no entries, of an operand with one to put there; and no rows.
    for shape, other in [((3, 1), (3, 0)), ((1, 4), (0, 4)), ((1, 1), (0, 0))]:
        x, y = (
            mt.Tensor(np.ones(s), dtype="float64", requires_grad=True)
            for s in (shape, other)
        )
        out = mt.pairwise_distance(x, y, p=p)
        assert out.tolist() == [0.0] * other[0]
        assert out.requires_grad == (p != 0.0)
        if p != 0.0:
            out.sum().backward()
            assert _same(x.grad.tolist(), np.zeros(shape).tolist())
            assert tuple(y.grad.shape) == other


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", (*ALL_ORDERS, 40.0))
def test_rows_that_coincide_do_not_move_whatever_reaches_them(p, dtype):
    # A root of a distance has no bound to its slope where the distance is
    # zero, and hands an infinite gradient on.
    points = [[1.0, -2.0, 3.0], [4.0, 0.5, 1.0], [1.0, -2.0, 3.0]]
    for through in (
        lambda x: mt.cdist(x, _tensor([points[0]], dtype), p),
        lambda x: mt.pairwise_distance(x, _tensor([points[0]] * 3, dtype), p=p, eps=0),
        lambda x: mt.pairwise_distance(x, _tensor(points[0], dtype), p=p, eps=0),
        lambda x: mt.pdist(x, p),
        lambda x: mt.dist(x[0], _tensor(points[0], dtype), p),
        lambda x: mt.cdist(x, x, p),
    ):
        x = _tensor(points, dtype, requires_grad=True)
        through(x).sqrt().sum().backward()
        assert np.isfinite(x.grad.numpy()).all()
    level = _tensor([[0.0, 0.0], [3.0, 4.0]], dtype, requires_grad=True)
    level.norm(p, 1).sqrt().sum().backward()
    assert _same(level.grad.tolist()[0], [0.0, 0.0])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", (0.5, 1.0, 2.0, 3.0, 40.0, inf, -inf))
def test_one_column_is_the_difference(p, dtype):
    # Whatever the order, the distance is `|a - b|`, which the dtype's own
    # difference rounds once, and its slope the gradient or its negative.
    rng = np.random.default_rng(613)
    a, b = (_points(rng, dtype, (120, 1)) for _ in range(2))
    x, y = _tensor(a, dtype, requires_grad=True), _tensor(b, dtype)
    out = mt.cdist(x, y, p)
    assert (out.numpy() == np.abs(a - b.T)).all()
    g = _points(rng, dtype, (120, 120))
    out.backward(_tensor(g, dtype))
    signed = np.where(a > b.T, g, -g).astype(np.float64)
    want = [[_nearest(sum(map(Fraction, row.tolist())), dtype)] for row in signed]
    assert _same(x.grad.tolist(), want)


def test_the_extreme_orders_tell_exact_ties():
    # The three differences are one float each, and the first of them is
    # less than the others.
    e = 2.0**-52
    a = _tensor([[1.0, 1.0, -1.0, 0.25]], requires_grad=True)
    b = _tensor([[0.0, -e / 8, e / 8, 0.0]])
    for difference in (mt.cdist(a, b, inf), mt.pairwise_distance(a, b, p=inf, eps=0.0)):
        assert difference.tolist() in ([[1.0]], [1.0])
        a.grad = None
        difference.sum().backward()
        assert a.grad.tolist() == [[0.0, 0.5, -0.5, 0.0]]
    a.grad = None
    least = mt.dist(a, b, -inf)
    least.backward()
    assert least.item() == 0.25 and a.grad.tolist() == [[0.0, 0.0, 0.0, 1.0]]
    # Shared by three each time, and added before they are rounded.
    a = _tensor([[1.0, 1.0, 1.0]], requires_grad=True)
    others = _tensor([[0.0] * 3, [2.0] * 3, [0.0] * 3, [0.0] * 3])
    mt.cdist(a, others, inf).backward(_tensor([[1.0, 7.0, 1.0, 1.0]]))
    assert a.grad.tolist() == [[-4 / 3] * 3]


def test_a_count_takes_what_the_differences_are_exactly():
    # `a - b` is `-eps` as a float, and the shift leaves nothing of it; the
    # exact difference is `-1e-30`.
    a = _tensor([[-1e-6, 1.0, nan]], requires_grad=True)
    b = _tensor([[1e-30, 1.0, 0.0]])
    assert mt.pairwise_distance(a, b, p=0, eps=1e-6).tolist() == [3.0]
    assert mt.cdist(a, b, 0).tolist() == [[2.0]]
    assert mt.dist(a[0, :2], b[0, :2], 0).item() == 1.0
    # A count does not move.
    for out in (mt.cdist(a, b, 0), mt.dist(a, b, 0), mt.pairwise_distance(a, b, p=0)):
        assert not out.requires_grad


FAR = [(3.0, 1000), (7.3, 700), (40.0, 200), (1e6, 1)]


@pytest.mark.parametrize("p, e", FAR)
def test_a_sum_of_slopes_halfway_but_for_an_entry_far_below(p, e):
    # The rows `[1, 0]` and `[1, t]` have the slopes 1 and `(1 + t^p)^(1 / p
    # - 1)` at their first entry: one less by a share of itself that no
    # number of digits written out shows.
    t, up, half = 2.0**-e, 1 + 2.0**-52, 2.0**-53
    alone, row = [-1.0, 0.0], [-1.0, -t]
    for rows, g, want in [
        ([alone, alone], [up, half], 1 + 2.0**-51),
        ([row, alone], [up, half], up),
        ([alone, row], [up, half], up),
        ([alone, alone], [up, -half], 1.0),
        ([row, alone], [up, -half], 1.0),
        ([alone, row], [up, -half], up),
    ]:
        for sign in (1.0, -1.0):
            x = _tensor([[0.0, 0.0]], requires_grad=True)
            mt.cdist(x, _tensor(rows), p).backward(_tensor([[sign * v for v in g]]))
            assert x.grad.tolist()[0][0] == sign * want
            # The same two rows seen from the first of three points.
            points = _tensor([[0.0, 0.0], *rows], requires_grad=True)
            mt.pdist(points, p).backward(_tensor([sign * g[0], sign * g[1], 0.0]))
            assert points.grad.tolist()[0][0] == sign * want


@pytest.mark.parametrize("p, e", FAR + [(17.0, 90), (20.5, 80)])
def test_a_distance_halfway_but_for_an_entry_far_below(p, e):
    half = 2.0**-53
    for t, want in ((0.0, 1.0), (2.0**-e, 1 + 2.0**-52)):
        a, b = _tensor([1.0, t]), _tensor([-half, 0.0])
        assert mt.dist(a, b, p).item() == want
        assert mt.cdist(a[None], b[None], p).tolist() == [[want]]
        # The shift makes the differences what those are.
        a, b = _tensor([[1.0, -half]]), _tensor([[0.0, -t]])
        got = mt.pairwise_distance(a, b, p=p, eps=half)
        assert got.tolist() == [want]


@pytest.mark.parametrize(
    "dtype, least", [("float32", 2.0**-149), ("float64", 2.0**-1074)]
)
@pytest.mark.parametrize("p, count, share", [(3.0, 8, 4), (4.0, 16, 8), (1.5, 8, 2)])
def test_slopes_halfway_between_floats(p, count, share, dtype, least):
    # Level entries, of a norm that is a power of two times each: every
    # slope is the gradient over `share` exactly.
    a = _tensor([[1.0] * count + [0.0]], dtype, requires_grad=True)
    for times, want in ((1, 0), (3, 2), (5, 2)):
        a.grad = None
        g = _tensor([times * share / 2 * least], dtype)
        mt.pairwise_distance(
            a, _tensor([[0.0] * (count + 1)], dtype), p=p, eps=0.0
        ).backward(g)
        assert a.grad.tolist() == [[want * least] * count + [0.0]]
    # A further entry, however small, leaves each short of its halfway point.
    beside = _tensor([[1.0] * count + [least]], dtype, requires_grad=True)
    g = _tensor([3 * share / 2 * least], dtype)
    mt.pairwise_distance(
        beside, _tensor([[0.0] * (count + 1)], dtype), p=p, eps=0.0
    ).backward(g)
    assert beside.grad.tolist()[0][:count] == [least] * count


@pytest.mark.parametrize("k", (2.0, 5.0, 1000.0))
def test_slopes_that_cancel_leave_plus_zero(k):
    # `1^3 + 12^3` is `9^3 + 10^3`, so both rows are as long, and what they
    # share has the one slope.
    x = _tensor([[k, 0.0, 0.0]], requires_grad=True)
    y = _tensor([[0.0, 1.0, 12.0], [0.0, -10.0, 9.0]])
    mt.cdist(x, y, 3).backward(_tensor([[0.7, -0.7]]))
    assert _same(x.grad.tolist()[0][0], 0.0)
    # And of sums that vanish without being nothing, the sign is theirs.
    rows = [[-1.0, 0.0, -(2.0**-200)], [-1.0, 0.0, -(2.0**-201)]]
    for g, want in ([1.0, -1.0], -0.0), ([-1.0, 1.0], 0.0):
        x = _tensor([[0.0] * 3], requires_grad=True)
        mt.cdist(x, _tensor(rows), 40).backward(_tensor([g]))
        assert _same(x.grad.tolist()[0][0], want)
    # The last two rows' slopes in the last entry are one but for what their
    # middle ones move their distances by: some `2^-6400` is left of them, and
    # the first row's is a `2^-9370` of the other sign.
    y = [[-0.875, 1.125, -0.875], [0.75, -1.125, 0.875], [0.75, 0.375, 0.875]]
    for dtype in ("float32", "float64"):
        for side in (1.0, -1.0):
            x = _tensor([[-0.625, -0.25, -1.25]], dtype, requires_grad=True)
            g = _tensor([[side, side, -side]], dtype)
            mt.cdist(x, _tensor(y, dtype), 5000).backward(g)
            assert _same(x.grad.tolist()[0][2], side * 0.0)


def test_a_vanished_slope_keeps_its_sign():
    # Slopes of `(|d| / D)^10`, some 2^-2100 of the gradient.
    for sign in (1.0, -1.0):
        x = _tensor([[0.0, 0.0]], requires_grad=True)
        y = _tensor([[-1.5, sign * 2.0**-210]])
        mt.cdist(x, y, 11).backward(_tensor([[3.4e7]]))
        assert _same(x.grad.tolist()[0][1], -sign * 0.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", [1e20, 1e35, 1e100, 1e308, 1.7976931348623157e308])
def test_orders_whose_exponents_no_float_holds(p, dtype):
    # A share `(|d| / D)^(p - 1)` is `c^(1 / p) / c` at the `c` largest of a
    # row and past every float below any other, where the largest of what
    # is put to a place leaves a zero of its sign. Shares that cancel leave
    # what their rows' other entries make of them.
    rng = np.random.default_rng(int(math.log10(p)))
    with localcontext(prec=60):
        logs = [0] + [
            Fraction(Decimal(count).ln()) / Fraction(p) for count in range(1, 5)
        ]
    for _ in range(12):
        a, b = (rng.integers(-4, 5, (n, 4)).astype(float) for n in (2, 3))
        g = rng.choice([1.0, -1.0, 3.0, -0.75], (2, 3))
        x = mt.tensor(a, dtype=dtype, requires_grad=True)
        y = mt.tensor(b, dtype=dtype, requires_grad=True)
        z = mt.cdist(x, y, p)
        z.backward(mt.tensor(g, dtype=dtype))
        parts = {}
        for i, j in np.ndindex(2, 3):
            d = [Fraction(v) - Fraction(w) for v, w in zip(a[i], b[j])]
            most = max(map(abs, d))
            count = sum(abs(v) == most for v in d)
            grown = 1 + logs[count]
            assert z.numpy()[i, j] == _nearest(most * grown, dtype)
            for k, v in enumerate(d):
                share = Fraction(g[i, j]) * (1 if v > 0 else -1) * grown / count
                if v:
                    parts.setdefault(("a", i, k), []).append((abs(v) / most, share))
                    parts.setdefault(("b", j, k), []).append((abs(v) / most, -share))
        for name, grad in (("a", x.grad.numpy()), ("b", y.grad.numpy())):
            for at, got in np.ndenumerate(grad):
                put = parts.get((name, *at), [])
                most = max((ratio for ratio, _ in put), default=1)
                total = sum(share for ratio, share in put if ratio == most)
                if put and total == 0:
                    continue
                want = _nearest(total, dtype)
                if most < 1:
                    want = math.copysign(0.0, total)
                assert _same(float(got), want), (name, at, got, want)


def test_magnitudes_far_apart():
    # Each term's largest magnitude lies far from one, and the two terms'
    # apart from each other.
    a = [
        float.fromhex(v)
        for v in (
            "0x1.d2b4b1d5fe353p-713",
            "-0x1.20f082c6804a1p-582",
            "0x1.a374cc2d506edp-343",
            "-0x1.962c14bc668f6p-992",
            "0x1.e8f1601071a19p-176",
        )
    ]
    b = [
        [float.fromhex(v) for v in row]
        for row in (
            (
                "-0x1.af67f07271151p+412",
                "-0x1.ec269ac4f556fp-164",
                "0x1.fc23e8a9f81dep-788",
                "0x1.fb1d8b51d23f1p+129",
                "-0x1.848f08f2e2e71p-29",
            ),
            (
                "-0x1.07e0265bcafc9p+985",
                "-0x1.ad0bbb956dc81p-714",
                "-0x1.63df20553d2f2p+199",
                "-0x1.23cd1823c8ed4p-292",
                "-0x1.c5c1db7ada1f0p-965",
            ),
        )
    ]
    g = [float.fromhex("0x1.6ae5d561f05aep-8"), float.fromhex("-0x1.0568053d78ce0p-5")]
    x = _tensor([a], requires_grad=True)
    out = mt.cdist(x, _tensor(b), 4)
    assert _same(out.tolist(), _distances([a], b, 4.0, "float64"))
    out.backward(_tensor([g]))
    pairs = [(_differences(a, row, "float64"), v) for row, v in zip(b, g)]
    assert _same(x.grad.tolist(), [_slopes(pairs, 4.0, "float64")])
    assert x.grad.tolist()[0][0] == float.fromhex("-0x1.b016952275855p-6")


@pytest.mark.parametrize("p", (0.5, 1.0, 2.0, 3.0, inf, -inf))
def test_differences_past_the_range(p):
    largest = float(np.finfo(np.float64).max)
    a = _tensor([[largest, 1.0]], requires_grad=True)
    # Past it on the way, and brought back by the shift.
    b, shift = _tensor([[-largest / 2, 1.0]]), -largest
    if math.isfinite(p):
        want = _distances(a.tolist(), b.tolist(), p, "float64", shift)[0]
    else:
        want = [largest if p > 0 else largest / 2]
    assert mt.pairwise_distance(a, b, p=p, eps=shift).tolist() == want
    # Past it at the end: an infinite distance, and slopes from the exact
    # differences.
    far = mt.cdist(a, _tensor([[-largest, 0.0]]), p)
    assert far.tolist() == [[1.0 if p == -inf else inf]]
    far.sum().backward()
    if math.isfinite(p):
        d = _differences([largest, 1.0], [-largest, 0.0], "float64")
        assert _same(a.grad.tolist(), [_slopes([(d, 1.0)], p, "float64")])
    else:
        assert a.grad.tolist() == [[1.0, 0.0] if p > 0 else [0.0, 1.0]]


@pytest.mark.parametrize("p", (0.5, 1.0, 2.0, 3.0, inf, -inf))
def test_pdist_leaves_a_point_out_of_its_own_gradient(p):
    # The distance of a point from itself is no part of `pdist`, and a point
    # with an infinite entry has none.
    rng = np.random.default_rng(617)
    points = _points(rng, "float64", (4, 3))
    points[1, 2] = inf
    x = _tensor(points, requires_grad=True)
    g = _points(rng, "float64", (4, 4))
    mt.pdist(x, p).backward(_tensor(g[np.triu_indices(4, 1)]))
    both = np.triu(g, 1) + np.triu(g, 1).T
    for i in range(4):
        rest = [j for j in range(4) if j != i]
        row = _tensor(points[i : i + 1], requires_grad=True)
        mt.cdist(row, _tensor(points[rest]), p).backward(_tensor(both[i : i + 1, rest]))
        assert _same(x.grad.tolist()[i], row.grad.tolist()[0]), i
    assert mt.pdist(_tensor(points), 2).tolist()[0] == inf


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", (1.0, 2.0, 3.0, inf))
def test_pdist_of_many_rows_is_each_row_against_the_others(p, dtype):
    # Enough pairs for many runs of them, each named from its place.
    rng = np.random.default_rng(23)
    n = 100
    points, g = rng.standard_normal((n, 4)), rng.standard_normal(n * (n - 1) // 2)
    x = _tensor(points, dtype, requires_grad=True)
    out = mt.pdist(x, p)
    first, second = np.triu_indices(n, 1)
    whole = mt.cdist(x.detach(), x.detach(), p).numpy()
    np.testing.assert_array_equal(out.numpy(), whole[first, second])
    out.backward(_tensor(g, dtype))
    square = np.zeros((n, n))
    square[first, second] = square[second, first] = g
    for i in range(n):
        others = np.arange(n) != i
        row = _tensor(points[i : i + 1], dtype, requires_grad=True)
        mt.cdist(row, _tensor(points[others], dtype), p).backward(
            _tensor(square[i : i + 1, others], dtype)
        )
        assert row.grad.tolist()[0] == x.grad.tolist()[i]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", (0.5, 1.0, 2.0, 3.0, inf, -inf))
def test_a_nan_difference_has_a_nan_slope(p, dtype):
    """For every order, as the norm has it: a zero would hide the entry the
    distance is NaN for. Of the others the order one keeps their signs, and
    an infinite one, which was read from the NaN, nothing."""
    x, y = [1.5, -2.0, 0.25, nan], [0.5, 0.0, 0.25, 0.0]
    want = {1.0: [2.0, -2.0, 0.0, nan], inf: [0.0] * 3 + [nan]}
    want = want.get(abs(p), [nan] * 4)
    taken = {
        "dist": lambda a, b: mt.dist(a[0], b[0], p),
        "cdist": lambda a, b: mt.cdist(a, b, p).sum(),
        "pairwise_distance": lambda a, b: mt.pairwise_distance(a, b, p, 0.0).sum(),
    }
    for name, distance in taken.items():
        a, b = (_tensor([v], dtype, requires_grad=True) for v in (x, y))
        out = distance(a, b)
        out.backward(_tensor(2.0, dtype))
        assert math.isnan(out.item()), name
        np.testing.assert_array_equal(a.grad.tolist(), [want], err_msg=name)
        np.testing.assert_array_equal(
            b.grad.tolist(), [[-v for v in want]], err_msg=name
        )
    # Between a row and several, one of them alone with a NaN in it.
    a = _tensor([[1.0, 2.0]], dtype, requires_grad=True)
    b = _tensor([[0.0, 0.0], [0.0, nan]], dtype)
    mt.cdist(a, b, p).sum().backward()
    first, second = a.grad.tolist()[0]
    assert math.isnan(second)
    assert math.isnan(first) == (p not in (1.0, inf, -inf))


def test_orders_as_they_may_be_given():
    a, b = _tensor([[3.0, 4.0]]), _tensor([[0.0, 0.0]])
    for p in (2, 2.0, None, "fro", np.float32(2), np.int64(2)):
        assert mt.dist(a, b, p).item() == 5.0
        assert mt.pairwise_distance(a, b, p=p, eps=0.0).tolist() == [5.0]
    want = _distances(a.tolist(), b.tolist(), 3.0, "float64")
    assert mt.cdist(a, b, np.int64(3)).tolist() == want
    assert (
        mt.pdist(_tensor([[3.0, 4.0], [0.0, 0.0]]), np.float32(3)).tolist() == want[0]
    )
    # Integers are read as the floats their answers are.
    whole = [mt.tensor(v.tolist(), dtype="int32") for v in (a, b)]
    got = mt.cdist(*whole, 3)
    assert got.dtype == "float32"
    assert got.tolist() == _distances(a.tolist(), b.tolist(), 3.0, "float32")
    for p in (-1.0, nan):
        with pytest.raises((ValueError, RuntimeError)):
            mt.cdist(a, b, p)


@pytest.mark.parametrize("p", (0.0, 0.5, 3.0, inf, -inf))
def test_rows_of_nothing(p):
    empty = mt.Tensor(np.zeros((3, 0)), dtype="float64", requires_grad=True)
    assert mt.pdist(empty, p).tolist() == [0.0] * 3
    assert mt.pairwise_distance(empty, empty, p=p).tolist() == [0.0] * 3
    out = mt.cdist(empty, empty, p)
    assert out.tolist() == [[0.0] * 3] * 3
    # Rows that coincide have no direction to move in.
    x = _tensor([[1.0, 2.0]], requires_grad=True)
    level = mt.cdist(x, _tensor([[1.0, 2.0]]), p)
    assert level.tolist() == [[0.0]]
    if p != 0.0:
        out.sum().backward()
        assert empty.grad.shape == (3, 0)
        level.sum().backward()
        assert x.grad.tolist() == [[0.0, 0.0]]


@pytest.mark.parametrize("p", (3.0, 0.5, 7.3))
def test_many_rows_whose_slopes_cancel_do_not_take_long(p):
    # Points on either side of one at the middle, and gradients that cancel.
    rng = np.random.default_rng(619)
    steps = rng.standard_normal((200, 6))
    x = _tensor([[0.0] * 6], requires_grad=True)
    others = _tensor(np.concatenate([steps, -steps]))
    start = time.perf_counter()
    mt.cdist(x, others, p).sum().backward()
    assert _same(x.grad.tolist(), [[0.0] * 6])
    assert time.perf_counter() - start < 5.0
