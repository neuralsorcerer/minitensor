# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`normalize` and `renorm` of any finite order are the floats nearest the
exact values.

For an order other than 1 and 2 each slice was divided by its norm as
computed -- the norm itself rounded once, and the quotient rounded again --
and the comparison with the floor or the cap was made against that rounded
norm. Each value is now the exact element over the exact norm, or times the
cap over it, rounded once; the norm is set against the floor or the cap
exactly; and the gradient, the incoming one less its part along the norm's
own slopes over the norm, is rounded once at each entry, an exact zero `+0`.

The reference takes the powers, the norm and the quotients in `decimal` at
ninety digits, and every value is checked against the float nearest it,
ties to even.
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

ORDERS = [0.3, 0.5, 1.5, 2.5, 3.0, 4.0, 7.25]


def _context():
    context = decimal.Context(prec=90)
    context.Emin = decimal.MIN_EMIN
    context.Emax = decimal.MAX_EMAX
    return context


def _nearest(value, dtype):
    """The float of `dtype` nearest a Decimal, ties to even.

    A value within `10^-60` of itself of a halfway point is taken as on it:
    ninety digits leave the reference that near a value exactly on one, and
    nothing in these tests comes so near otherwise.
    """
    if value.is_nan():
        return math.nan
    if value.is_infinite():
        return math.copysign(math.inf, value)
    if value == 0:
        return 0.0
    if value.adjusted() < -400:
        return math.copysign(0.0, value)
    digits, least, top = (53, -1022, 1024) if dtype == "float64" else (24, -126, 128)
    exact = Fraction(value)
    sign, exact = (-1 if exact < 0 else 1), abs(exact)
    power = max(exact.numerator.bit_length() - exact.denominator.bit_length(), least)
    while power > least and Fraction(2) ** power > exact:
        power -= 1
    while Fraction(2) ** (power + 1) <= exact:
        power += 1
    quantum = Fraction(2) ** (power - digits + 1)
    scaled = exact / quantum
    whole = scaled.numerator // scaled.denominator
    rest = scaled - whole
    if abs(rest - Fraction(1, 2)) * quantum <= exact / 10**60:
        rest = Fraction(1, 2)
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2 == 1):
        whole += 1
    if whole * quantum >= Fraction(2) ** top:
        return sign * math.inf
    return float(sign * whole * quantum)


def _same(got, want):
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _held(value, dtype):
    """`value` as `dtype` holds it, as an exact Decimal."""
    return Decimal(float(np.asarray(value, dtype=dtype)))


def _norm(row, p):
    """The exact `p`-norm of a row of finite floats, at ninety digits."""
    power = Decimal(p)
    total = sum(abs(Decimal(v)) ** power for v in row if v != 0)
    return total ** (1 / power) if total else Decimal(0)


def _normalized(row, p, eps, dtype):
    """The floats nearest each entry of a finite row over the greater of its
    norm and `eps`, as the dtype holds it."""
    with localcontext(_context()):
        norm, floor = _norm(row, p), _held(eps, dtype)
        divisor = max(norm, floor)
        return [_nearest(Decimal(v) / divisor, dtype) for v in row]


def _renormed(row, p, cap, dtype):
    """The floats of a finite row scaled back to `cap`, as the dtype holds
    it, where its norm exceeds that; and whether it was."""
    with localcontext(_context()):
        norm, limit = _norm(row, p), _held(cap, dtype)
        if norm <= limit:
            return [float(v) for v in row], False
        return [_nearest(Decimal(v) * limit / norm, dtype) for v in row], True


def _slopes(row, g, p, scale, dtype):
    """The floats nearest each slope `c (g_k - d_k S / N) / N` of a row taken
    over its norm, `d_k = sign(x_k) (|x_k| / N)^(p - 1)` and zero at a zero,
    and `S = Σ g x`: `+0` for one within `10^-60` of its terms of zero."""
    with localcontext(_context()):
        norm = _norm(row, p)
        c = _held(scale, dtype)
        total = sum(Decimal(w) * Decimal(v) for v, w in zip(row, g))
        out = []
        for v, w in zip(row, g):
            if v == 0:
                along = Decimal(0)
            else:
                share = (abs(Decimal(v)) / norm) ** (Decimal(p) - 1)
                along = share.copy_sign(Decimal(v)) * total / norm
            difference = Decimal(w) - along
            if abs(difference) <= (abs(Decimal(w)) + abs(along)) / Decimal(10) ** 60:
                out.append(0.0)
            else:
                out.append(_nearest(c * difference / norm, dtype))
        return out


def _rows(rng, count, width, dtype, spread=4):
    """Rows of normal values times powers of two up to `2^spread`, some
    entries zero, as `dtype` holds them."""
    values = rng.standard_normal((count, width)) * 2.0 ** rng.integers(
        -spread, spread + 1, (count, width)
    )
    values[rng.random((count, width)) < 0.15] = 0.0
    values[:, 0] += 0.5
    return np.asarray(values, dtype=dtype)


def _check_rows(got, want, context):
    for row_got, row_want in zip(got, want):
        for a, b in zip(row_got, row_want):
            assert _same(a, b), f"{context}: {row_got} against {row_want}"


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", ORDERS)
def test_normalize_values_are_the_nearest_floats(p, dtype):
    rng = np.random.default_rng(int(p * 100) + (dtype == "float32"))
    for spread in (2, 40):
        rows = _rows(rng, 6, 7, dtype, spread)
        got = mt.normalize(mt.Tensor(rows, dtype=dtype), p=p, dim=1).tolist()
        want = [_normalized(row.tolist(), p, 1e-12, dtype) for row in rows]
        _check_rows(got, want, f"p={p} spread={spread}")


@pytest.mark.parametrize("p", [0.5, 3.0])
def test_columns_and_middle_axes(p):
    rng = np.random.default_rng(31)
    cube = rng.standard_normal((3, 5, 4))
    got = mt.normalize(mt.Tensor(cube), p=p, dim=1).numpy()
    for i in range(3):
        for k in range(4):
            want = _normalized(cube[i, :, k].tolist(), p, 1e-12, "float64")
            assert all(_same(a, b) for a, b in zip(got[i, :, k].tolist(), want))
    got = mt.normalize(mt.Tensor(cube[0]), p=p, dim=0).numpy()
    for k in range(4):
        want = _normalized(cube[0, :, k].tolist(), p, 1e-12, "float64")
        assert all(_same(a, b) for a, b in zip(got[:, k].tolist(), want))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", ORDERS)
def test_renorm_values_are_the_nearest_floats(p, dtype):
    rng = np.random.default_rng(int(p * 1000) + (dtype == "float32"))
    rows = _rows(rng, 8, 5, dtype)
    norms = sorted(float(_norm(row.tolist(), p)) for row in rows)
    for cap in (norms[2], norms[5] * 1.0001, 0.75 * norms[0]):
        got = mt.renorm(mt.Tensor(rows, dtype=dtype), p, 0, cap).tolist()
        want = [_renormed(row.tolist(), p, cap, dtype)[0] for row in rows]
        _check_rows(got, want, f"p={p} cap={cap}")


def test_norms_past_the_range_and_among_the_subnormals():
    huge = mt.normalize(mt.Tensor([[1e308, -1e308]], dtype="float64"), p=3.0)
    assert huge.tolist() == [_normalized([1e308, -1e308], 3.0, 1e-12, "float64")]
    tiny = mt.Tensor([[5e-324, 5e-324, 0.0]], dtype="float64")
    assert mt.normalize(tiny, p=0.5, eps=0.0).tolist() == [[0.25, 0.25, 0.0]]
    wide = mt.normalize(mt.Tensor([[3e38, 3e38]], dtype="float32"), p=1.5)
    want = _normalized([float(np.float32(3e38))] * 2, 1.5, 1e-12, "float32")
    assert wide.tolist() == [want]
    # An order this small takes the norm far past the range: each value is
    # then a zero of its sign.
    many = mt.normalize(mt.Tensor([[1.0] * 64 + [-1.0]], dtype="float64"), p=0.001)
    assert all(
        _same(a, math.copysign(0.0, b))
        for a, b in zip(many.tolist()[0], [1.0] * 64 + [-1.0])
    )


def test_the_floor_and_the_cap_are_set_against_the_exact_norm():
    # The 3-norm of (3, 4, 5) is exactly 6.
    row = [3.0, 4.0, 5.0]
    t = mt.Tensor([row], dtype="float64")
    sixth = [_nearest(Decimal(v) / 6, "float64") for v in row]
    above, below = math.nextafter(6.0, 7.0), math.nextafter(6.0, 5.0)
    assert mt.normalize(t, p=3.0, eps=6.0).tolist() == [sixth]
    assert mt.normalize(t, p=3.0, eps=below).tolist() == [sixth]
    over_floor = [_nearest(Decimal(v) / Decimal(above), "float64") for v in row]
    assert mt.normalize(t, p=3.0, eps=above).tolist() == [over_floor]
    # At the cap the row is left as it is, and passes its gradient on.
    x = mt.Tensor([row], dtype="float64", requires_grad=True)
    out = mt.renorm(x, 3.0, 0, 6.0)
    assert out.tolist() == [row]
    out.backward(mt.Tensor([[1.0, -2.0, 0.5]], dtype="float64"))
    assert x.grad.tolist() == [[1.0, -2.0, 0.5]]
    scaled = mt.renorm(t, 3.0, 0, below).tolist()[0]
    assert scaled == [_nearest(Decimal(v) * Decimal(below) / 6, "float64") for v in row]


@pytest.mark.parametrize(
    ("dtype", "k", "s"),
    [("float64", 2**51 + 1, 2.0**51), ("float32", 2**22 + 1, 2.0**22)],
)
def test_a_scaled_value_on_a_halfway_point_is_rounded_to_even(dtype, k, s):
    # (3, 4, 5) s has the 3-norm 6 s, and a cap of 3 k takes the entries to
    # 3 k / 2 and 2 k, which the dtype holds, and 5 k / 2, which lies halfway
    # between the two whole numbers beside it: the even one.
    rows = mt.Tensor([[3 * s, 4 * s, 5 * s]], dtype=dtype)
    got = mt.renorm(rows, 3.0, 0, float(3 * k)).tolist()[0]
    below = (5 * k - 1) // 2
    even = below if below % 2 == 0 else below + 1
    assert got == [(3 * k) / 2, float(2 * k), float(even)]


def test_specials_zeros_and_caps_out_of_range():
    rows = mt.Tensor(
        [[math.nan, 1.0], [math.inf, 2.0], [0.0, -0.0], [3.0, 4.0]], dtype="float64"
    )
    got = mt.normalize(rows, p=3.0).tolist()
    assert all(math.isnan(v) for v in got[0])
    assert math.isnan(got[1][0]) and _same(got[1][1], 0.0)
    assert _same(got[2][0], 0.0) and _same(got[2][1], -0.0)
    assert got[3] == _normalized([3.0, 4.0], 3.0, 1e-12, "float64")
    assert mt.renorm(rows, 3.0, 0, math.inf).tolist()[3] == [3.0, 4.0]
    nothing = mt.renorm(mt.Tensor([[3.0, -4.0]], dtype="float64"), 0.5, 0, 0.0)
    assert [math.copysign(1.0, v) for v in nothing.tolist()[0]] == [1.0, -1.0]
    assert nothing.tolist() == [[0.0, -0.0]]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", ORDERS)
def test_normalize_gradients_are_the_nearest_floats(p, dtype):
    rng = np.random.default_rng(int(p * 7) + 3 * (dtype == "float32"))
    for spread in (2, 30):
        rows = _rows(rng, 4, 6, dtype, spread)
        g = np.asarray(rng.standard_normal(rows.shape), dtype=dtype)
        x = mt.Tensor(rows, dtype=dtype, requires_grad=True)
        mt.normalize(x, p=p, dim=1).backward(mt.Tensor(g, dtype=dtype))
        want = [_slopes(r.tolist(), w.tolist(), p, 1.0, dtype) for r, w in zip(rows, g)]
        _check_rows(x.grad.tolist(), want, f"p={p} spread={spread}")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [0.5, 2.5, 4.0])
def test_renorm_gradients_are_the_nearest_floats(p, dtype):
    rng = np.random.default_rng(int(p * 11) + 5 * (dtype == "float32"))
    rows = _rows(rng, 6, 4, dtype)
    g = np.asarray(rng.standard_normal(rows.shape), dtype=dtype)
    cap = sorted(float(_norm(row.tolist(), p)) for row in rows)[3]
    x = mt.Tensor(rows, dtype=dtype, requires_grad=True)
    mt.renorm(x, p, 0, cap).backward(mt.Tensor(g, dtype=dtype))
    want = []
    for row, w in zip(rows, g):
        if _renormed(row.tolist(), p, cap, dtype)[1]:
            want.append(_slopes(row.tolist(), w.tolist(), p, cap, dtype))
        else:
            want.append(w.tolist())
    _check_rows(x.grad.tolist(), want, f"p={p}")


@pytest.mark.parametrize(
    ("row", "g", "p"),
    [
        ([1.0] * 5, [1.0] * 5, 3.0),
        ([2.0, -2.0, 0.0, 2.0], [3.0, -3.0, 0.0, 3.0], 0.5),
        ([1.0, 4.0], [1.0, 2.0], 1.5),
        ([1.0, 2.0], [1.0, 4.0], 3.0),
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_gradient_along_the_norms_slopes_gives_exact_zeros(row, g, p, dtype):
    x = mt.Tensor([row], dtype=dtype, requires_grad=True)
    mt.normalize(x, p=p, dim=1).backward(mt.Tensor([g], dtype=dtype))
    got = x.grad.tolist()[0]
    assert all(_same(v, 0.0) for v in got), got


@pytest.mark.parametrize("p", [3.0, 4.0, 5.0])
def test_long_slices_along_the_norms_slopes_are_exact_zeros_without_delay(p):
    # For a whole order `g` along `sign(x) |x|^(p - 1)` makes every slope
    # vanish exactly; each is known to from `P = Σ |x|^p` and `Σ g x` in
    # whole numbers rather than a ladder of ever longer expansions.
    n = 600
    x = np.arange(1.0, n + 1.0) * np.where(np.arange(n) % 3 == 0, -1.0, 1.0)
    g = np.sign(x) * np.abs(x) ** (p - 1)
    t = mt.Tensor([x.tolist()], dtype="float64", requires_grad=True)
    start = time.perf_counter()
    mt.normalize(t, p=p).backward(mt.Tensor([g.tolist()], dtype="float64"))
    elapsed = time.perf_counter() - start
    assert all(_same(v, 0.0) for v in t.grad.tolist()[0])
    assert elapsed < 10.0


@pytest.mark.parametrize("p", [3.0, 4.0, 1.5])
def test_gradients_almost_along_the_norms_slopes(p):
    # A loss of the normalized slice alone, here its `p`-th power summed,
    # passes back a gradient along the norm's slopes but for its rounding:
    # every slope then all but cancels, and is still the nearest float.
    rng = np.random.default_rng(int(p * 13))
    x = rng.standard_normal((2, 40))
    y = mt.normalize(mt.Tensor(x), p=p, dim=1).numpy()
    g = p * np.sign(y) * np.abs(y) ** (p - 1)
    t = mt.Tensor(x, requires_grad=True)
    mt.normalize(t, p=p, dim=1).backward(mt.Tensor(g))
    want = [_slopes(r.tolist(), w.tolist(), p, 1.0, "float64") for r, w in zip(x, g)]
    _check_rows(t.grad.tolist(), want, f"p={p}")


@pytest.mark.parametrize("p", [3.0, 4.0])
def test_many_slopes_almost_along_the_norms_slopes_without_delay(p):
    rng = np.random.default_rng(int(p * 17))
    x = rng.standard_normal((20, 500))
    y = mt.normalize(mt.Tensor(x), p=p, dim=1).numpy()
    g = p * np.sign(y) * np.abs(y) ** (p - 1)
    t = mt.Tensor(x, requires_grad=True)
    start = time.perf_counter()
    mt.normalize(t, p=p, dim=1).backward(mt.Tensor(g))
    assert time.perf_counter() - start < 10.0
    row = 7
    want = _slopes(x[row].tolist(), g[row].tolist(), p, 1.0, "float64")
    assert all(_same(a, b) for a, b in zip(t.grad.tolist()[row], want))


def test_a_cap_equal_to_a_whole_orders_norm_leaves_the_rows():
    # Eight ones have the 3-norm 2 exactly, and (3, 4, 5) the 3-norm 6: at the
    # cap each row is left as it is, and just below it, scaled.
    ones = mt.Tensor([[1.0] * 8], dtype="float64")
    sides = mt.Tensor([[3.0, 4.0, 5.0, 0.0]], dtype="float64")
    start = time.perf_counter()
    assert mt.renorm(ones, 3.0, 0, 2.0).tolist() == [[1.0] * 8]
    assert mt.renorm(sides, 3.0, 0, 6.0).tolist() == [[3.0, 4.0, 5.0, 0.0]]
    assert time.perf_counter() - start < 5.0
    below = math.nextafter(2.0, 0.0)
    scaled = mt.renorm(ones, 3.0, 0, below).tolist()[0]
    assert scaled == [_nearest(Decimal(below) / 2, "float64")] * 8
    assert mt.normalize(ones, p=3.0, dim=1, eps=2.0).tolist() == [[0.5] * 8]


def test_a_cap_equal_to_a_norm_of_perfect_powers_leaves_the_rows():
    # The 0.5-norm of (1, 4) is 9, and of (2, -2, 2, 2) it is 32.
    pair = mt.Tensor([[1.0, 4.0]], dtype="float64")
    assert mt.renorm(pair, 0.5, 0, 9.0).tolist() == [[1.0, 4.0]]
    level = mt.Tensor([[2.0, -2.0, 2.0, 2.0]], dtype="float64")
    assert mt.renorm(level, 0.5, 0, 32.0).tolist() == [[2.0, -2.0, 2.0, 2.0]]
    below = math.nextafter(9.0, 0.0)
    want = [_nearest(Decimal(v) * Decimal(below) / 9, "float64") for v in (1.0, 4.0)]
    assert mt.renorm(pair, 0.5, 0, below).tolist() == [want]


@pytest.mark.parametrize(
    ("dtype", "least"), [("float32", 2.0**-149), ("float64", 2.0**-1074)]
)
def test_values_among_the_subnormals_on_halfway_points(dtype, least):
    # A cap of three least subnormals takes (3, 4, 5), whose 3-norm is 6, to
    # 1.5, 2 and 2.5 of them, and a cap of six takes (1, -1), whose 0.5-norm
    # is 4, to 1.5 and -1.5 of them: but for 2, halfway points, each taken
    # to the even neighbour.
    got = mt.renorm(mt.Tensor([[3.0, 4.0, 5.0]], dtype=dtype), 3.0, 0, 3 * least)
    assert got.tolist() == [[2 * least] * 3]
    got = mt.renorm(mt.Tensor([[1.0, -1.0]], dtype=dtype), 0.5, 0, 6 * least)
    assert got.tolist() == [[2 * least, -2 * least]]


@pytest.mark.parametrize(("dtype", "digits"), [("float32", 24), ("float64", 53)])
def test_gradients_on_halfway_points_are_rounded_to_even(dtype, digits):
    # Over (1, -1) the 0.5-norm is 4 and its slopes are (2, -2): a gradient
    # (1, 3 2^-digits) has the slope (1 + 3 2^-digits) / 8 at both entries.
    # Over (1, 4) the norm is 9, and (13.5, -27 2^-(digits + 2)) has the
    # slopes 1 + 2^-digits and -(1 + 2^-digits) / 4. Each lies halfway
    # between two floats: the even one.
    tiny = 2.0**-digits
    cases = [
        ([1.0, -1.0], [1.0, 3 * tiny], [0.125 * (1 + 4 * tiny)] * 2),
        ([1.0, 4.0], [13.5, -27 * tiny / 4], [1.0, -0.25]),
    ]
    for row, g, want in cases:
        assert want == _slopes(row, g, 0.5, 1.0, dtype)
        x = mt.Tensor([row], dtype=dtype, requires_grad=True)
        mt.normalize(x, p=0.5, dim=1).backward(mt.Tensor([g], dtype=dtype))
        assert x.grad.tolist() == [want]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gradients_under_the_floor_and_beside_zeros(dtype):
    x = mt.Tensor([[1e-3, 0.0, -2e-3]], dtype=dtype, requires_grad=True)
    mt.normalize(x, p=0.5, dim=1, eps=1.0).backward(
        mt.Tensor([[3.0, -1.0, 7.0]], dtype=dtype)
    )
    assert x.grad.tolist() == [[3.0, -1.0, 7.0]]
    row, g = [0.0, 1.5, -0.25, 0.0], [2.0, 1.0, 0.5, -3.0]
    x = mt.Tensor([row], dtype=dtype, requires_grad=True)
    mt.normalize(x, p=0.5, dim=1).backward(mt.Tensor([g], dtype=dtype))
    want = _slopes(row, g, 0.5, 1.0, dtype)
    assert all(_same(a, b) for a, b in zip(x.grad.tolist()[0], want))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("given", "p"),
    [
        (3, 3.0),
        (np.int64(3), 3.0),
        (np.float32(1.5), 1.5),
        (np.int32(1), 1.0),
        (np.int64(0), 0.0),
        (np.float64(-math.inf), -math.inf),
        (None, 2.0),
        ("fro", 2.0),
    ],
)
def test_an_order_is_read_as_the_norm_reads_one(given, p, dtype):
    # However it is given, the answers are those of the float it stands for,
    # and rounded no more often than they are.
    rng = np.random.default_rng(1657)
    rows, g = (_rows(rng, 30, 5, dtype).astype(dtype) for _ in range(2))
    for scaled in (
        lambda x, p: mt.normalize(x, p=p, dim=1),
        lambda x, p: mt.renorm(x, p, 0, 0.75),
    ):
        found = []
        for order in (given, p):
            x = mt.Tensor(rows, dtype=dtype, requires_grad=True)
            out = scaled(x, order)
            out.backward(mt.Tensor(g, dtype=dtype))
            found.append((out.tolist(), x.grad.tolist()))
        assert found[0] == found[1]


@pytest.mark.parametrize("p", [-1.0, math.nan, "nuc", "3"])
def test_what_is_no_order_is_refused(p):
    x = mt.Tensor(np.ones((2, 3)), dtype="float64")
    for scaled in (
        lambda: mt.normalize(x, p=p, dim=1),
        lambda: mt.renorm(x, p, 0, 1.0),
        lambda: mt.dist(x, x, p),
        lambda: mt.cdist(x, x, p),
        lambda: mt.pairwise_distance(x, x, p=p),
        lambda: mt.pdist(x, p),
    ):
        with pytest.raises(ValueError):
            scaled()


@pytest.mark.parametrize("p", [3.0, 5.5, 20.0, 1000.0])
def test_a_value_halfway_but_for_an_entry_far_below(p):
    # The small entry over the large one lies halfway between the least
    # subnormal and twice it, and over the norm just below: what the entry
    # itself adds to the norm, less than any number of digits written out
    # shows.
    least = 2.0**-1074
    rows = mt.Tensor([[2.0**975, 3 * 2.0**-100]], dtype="float64")
    assert mt.normalize(rows, p=p).tolist() == [[1.0, least]]
    rows = mt.Tensor([[8.0, 4 * least], [8.0, -12 * least]], dtype="float64")
    want = [[3.0, least], [3.0, -4 * least]]
    assert mt.renorm(rows, p, 0, 3.0).tolist() == want


@pytest.mark.parametrize("p", [3.0, 5.5, 20.0, 1000.0])
def test_a_norm_past_its_cap_by_less_than_any_digits_show(p):
    # Over the cap, however little, the largest entry no longer moves the
    # row; at the cap, its gradient passes.
    for small, slope in ((2.0**-1000, 0.0), (0.0, 1.0)):
        x = mt.Tensor([[3.0, small]], dtype="float64", requires_grad=True)
        out = mt.renorm(x, p, 0, 3.0)
        assert out.tolist() == [[3.0, small]]
        out.backward(mt.Tensor([[1.0, 0.0]], dtype="float64"))
        assert x.grad.tolist()[0][0] == slope
