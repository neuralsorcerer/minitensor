# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""An operand of ``logaddexp``, ``logaddexp2``, ``hypot``, ``xlogy``,
``atan2`` or ``pow`` that broadcasts gathers, at each of its elements, the incoming
gradient times the slope at every position it was read at: each of those
sums is the float nearest its exact value. Each term was rounded and then
the terms added, and a third to a half of the sums were an ulp or more off.

The references are exact fractions where the slope is rational, and
otherwise 80-digit decimals, far past where either dtype rounds.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

PREC = 80
DTYPES = ["float32", "float64"]
INF = float("inf")
NAN = float("nan")

# The output's shape, and the broadcast operand's shapes beside it.
SHAPE = (5, 7)
BROADCAST = [(1, 7), (5, 1), (1, 1), (7,), ()]


class _Zero:
    """A term that is exactly zero, with the sign IEEE gives the product:
    a sum of them is negative only where all are, and beside any other
    value it is nothing."""

    def __init__(self, negative):
        self.negative = negative

    def __add__(self, other):
        if isinstance(other, _Zero):
            return _Zero(self.negative and other.negative)
        return other

    __radd__ = __add__


def _nearest(value, dtype):
    """The float of ``dtype`` nearest a decimal or a fraction, a tie to the
    even one."""
    if isinstance(value, _Zero):
        return -0.0 if value.negative else 0.0
    exact = Fraction(value)
    try:
        wide = float(exact)
    except OverflowError:
        # Past the largest float64 and its half ulp: an infinity.
        wide = INF if exact > 0 else -INF
    if dtype == "float64" or not np.isfinite(wide):
        return wide
    with np.errstate(over="ignore"):
        a = np.float32(wide)
    if not np.isfinite(a):
        return float(a)
    toward = np.float32(INF) if exact > Fraction(float(a)) else np.float32(-INF)
    b = np.nextafter(a, toward)
    ea, eb = abs(exact - Fraction(float(a))), abs(exact - Fraction(float(b)))
    if ea != eb:
        return float(a if ea < eb else b)
    return float(a if int(a.view(np.uint32)) % 2 == 0 else b)


def _summed(terms, shape):
    """The exact terms, an object array of the output's shape, summed over
    the axes ``shape`` broadcasts along."""
    padded = (1,) * (terms.ndim - len(shape)) + tuple(shape)
    axes = tuple(i for i, n in enumerate(padded) if n == 1 and terms.shape[i] != 1)
    if axes:
        terms = terms.sum(axis=axes, keepdims=True)
    return terms.reshape(shape)


def _d(x):
    return Decimal(float(x))


def _f(x):
    return Fraction(float(x))


def _slopes(name, x, y, w):
    """The exact slope of ``name`` at ``(x, y)`` times ``w``, in each operand."""
    if name in ("logaddexp", "logaddexp2"):
        scale = Decimal(1) if name == "logaddexp" else Decimal(2).ln()
        d = (_d(x) - _d(y)) * scale
        u = (-abs(d)).exp()
        larger, smaller = 1 / (1 + u), u / (1 + u)
        shares = (larger, smaller) if d >= 0 else (smaller, larger)
        return _d(w) * shares[0], _d(w) * shares[1]
    if name == "hypot":
        root = (_d(x) ** 2 + _d(y) ** 2).sqrt()
        return _d(w) * _d(x) / root, _d(w) * _d(y) / root
    if name == "xlogy":
        return _d(w) * _d(y).ln(), _f(w) * _f(x) / _f(y)
    if name == "pow":
        power = _d(x) ** _d(y)
        return _d(w) * _d(y) * power / _d(x), _d(w) * power * _d(x).ln()
    # atan2(y=x, x=y): in the first, g x / (x² + y²) of its own names.
    square = _f(x) ** 2 + _f(y) ** 2
    return _f(w) * _f(y) / square, -_f(w) * _f(x) / square


OPS = {
    "logaddexp": mt.logaddexp,
    "logaddexp2": mt.logaddexp2,
    "hypot": mt.hypot,
    "xlogy": mt.xlogy,
    "atan2": mt.atan2,
    "pow": mt.pow,
}


def _operands(rng, shape, name, second):
    if name == "pow":
        # Positive bases, and exponents that keep the powers in range.
        return (
            rng.uniform(-3.0, 3.0, shape) if second else rng.uniform(0.05, 4.0, shape)
        )
    values = rng.uniform(-4.0, 4.0, shape) * 2.0 ** rng.integers(-5, 6, shape)
    if name == "xlogy" and second:
        values = np.abs(values) + 0.01
    return values


def _check(got, want, dtype, what):
    want = np.asarray([_nearest(w, dtype) for w in np.ravel(want)])
    got = np.ravel(got)
    bad = [
        (i, g, w)
        for i, (g, w) in enumerate(zip(got, want))
        if not (g == w or (np.isnan(g) and np.isnan(w)))
        or (g == 0 and w == 0 and np.signbit(g) != np.signbit(w))
    ]
    assert not bad, f"{what}: {len(bad)} of {len(got)} off, first {bad[:3]}"


def _gradients(op, a, b, g, dtype):
    x = mt.tensor(np.asarray(a).tolist(), dtype=dtype, requires_grad=True)
    y = mt.tensor(np.asarray(b).tolist(), dtype=dtype, requires_grad=True)
    op(x, y).backward(mt.tensor(np.asarray(g).tolist(), dtype=dtype))
    grads = (np.asarray(x.grad.tolist()), np.asarray(y.grad.tolist()))
    mt.clear_autograd_graph()
    return grads


def _reference(name, a, b, g):
    """Both operands' exact gradients, each summed to its own shape."""
    full = np.broadcast_shapes(np.shape(a), np.shape(b))
    xs, ys = np.broadcast_to(a, full), np.broadcast_to(b, full)
    ws = np.broadcast_to(g, full)
    first = np.empty(full, dtype=object)
    second = np.empty(full, dtype=object)
    with localcontext() as context:
        context.prec = PREC
        for index in np.ndindex(full):
            x, y, w = xs[index], ys[index], ws[index]
            terms = _slopes(name, x, y, w)
            if w == 0:
                # `±0` times each slope: signed as the slope and `w` say.
                terms = [
                    _Zero(bool(np.signbit(w)) != (unit < 0))
                    for unit in _slopes(name, x, y, 1.0)
                ]
            first[index], second[index] = terms
        return _summed(first, np.shape(a)), _summed(second, np.shape(b))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", list(OPS))
@pytest.mark.parametrize("shape", BROADCAST)
@pytest.mark.parametrize("second", [False, True])
def test_a_broadcast_operand_takes_its_sum_rounded_once(dtype, name, shape, second):
    rng = np.random.default_rng(len(name) * 31 + len(shape) + 7 * second)
    for _ in range(3):
        shapes = (shape, SHAPE) if not second else (SHAPE, shape)
        a = _operands(rng, shapes[0], name, False).astype(dtype)
        b = _operands(rng, shapes[1], name, True).astype(dtype)
        g = rng.standard_normal(SHAPE).astype(dtype)
        ga, gb = _gradients(OPS[name], a, b, g, dtype)
        want_a, want_b = _reference(name, a, b, g)
        _check(ga, want_a, dtype, f"{name} d/da")
        _check(gb, want_b, dtype, f"{name} d/db")


def _ints(rng, shape, name, second):
    """Whole numbers that an operand of ``name`` takes, in the first place
    or the second: none where the other's slope is zero, whose sign the
    product's own conventions settle."""
    if name == "pow" and not second:
        return rng.integers(2, 9, shape)
    if name == "xlogy" and second:
        return rng.integers(2, 40, shape)
    values = (
        rng.integers(-3, 4, shape) if name == "pow" else rng.integers(-20, 21, shape)
    )
    values[values == 0] = 2
    return values


@pytest.mark.parametrize("name", list(OPS))
@pytest.mark.parametrize("shape", [(1, 7), (5, 1), (), SHAPE])
@pytest.mark.parametrize("second", [False, True])
def test_a_float32_beside_an_integer_is_rounded_once_to_float32(name, shape, second):
    # Both read exactly in float64, and each gradient, broadcast or not, the
    # float32 nearest its exact value -- where the float64 one narrowed was
    # rounded twice.
    rng = np.random.default_rng(len(name) * 17 + len(shape) + 5 * second)
    for _ in range(3):
        f = np.asarray(_operands(rng, shape, name, second)).astype("float32")
        w = _ints(rng, SHAPE, name, not second).astype("int32")
        g = rng.standard_normal(SHAPE).astype("float32")
        x = mt.tensor(f.tolist(), dtype="float32", requires_grad=True)
        y = mt.tensor(w.tolist(), dtype="int32")
        out = OPS[name](y, x) if second else OPS[name](x, y)
        out.backward(mt.tensor(g.tolist(), dtype="float32"))
        got = np.asarray(x.grad.tolist())
        mt.clear_autograd_graph()
        a, b = (w, f) if second else (f, w)
        want = _reference(name, a, b, g)[1 if second else 0]
        _check(got, want, "float32", f"{name} beside int32")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", list(OPS))
def test_both_operands_broadcast(dtype, name):
    rng = np.random.default_rng(len(name) + 101)
    a = _operands(rng, (5, 1), name, False).astype(dtype)
    b = _operands(rng, (1, 7), name, True).astype(dtype)
    g = rng.standard_normal(SHAPE).astype(dtype)
    ga, gb = _gradients(OPS[name], a, b, g, dtype)
    want_a, want_b = _reference(name, a, b, g)
    _check(ga, want_a, dtype, f"{name} d/da")
    _check(gb, want_b, dtype, f"{name} d/db")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", list(OPS))
def test_terms_that_cancel(dtype, name):
    # The incoming gradient's signs alternate along the broadcast axis, at
    # operands that repeat: the sums cancel to nothing, or to a few ulps of
    # their terms.
    rng = np.random.default_rng(len(name) + 202)
    a = _operands(rng, (1, 7), name, False).astype(dtype)
    row = _operands(rng, (1, 7), name, True)
    b = np.concatenate([row, row, row * (1 + 2.0**-20), row, row]).astype(dtype)
    g = rng.standard_normal((1, 7))
    g = np.concatenate([g, -g, g, -g, g * 0]).astype(dtype)
    ga, gb = _gradients(OPS[name], a, b, g, dtype)
    want_a, want_b = _reference(name, a, b, g)
    _check(ga, want_a, dtype, f"{name} d/da")
    _check(gb, want_b, dtype, f"{name} d/db")


@pytest.mark.parametrize("dtype", DTYPES)
def test_xlogy_in_y_settles_a_sum_on_a_halfway_point(dtype):
    # `(3 + 9 2^-53) / 3` is `1 + 3 2^-53`, halfway between two float64s,
    # and it goes to the even one; in float32 the same at its own place.
    step = 2.0**-53 if dtype == "float64" else 2.0**-24
    a = np.array([[3.0], [step]], dtype=dtype)
    b = np.array([3.0], dtype=dtype)
    g = np.array([[1.0], [9.0]], dtype=dtype)
    ga, gb = _gradients(mt.xlogy, a, b, g, dtype)
    _, want_b = _reference("xlogy", a, b, g)
    _check(gb, want_b, dtype, "xlogy d/dy")
    assert gb.tolist() == [1.0 + 4 * step]


@pytest.mark.parametrize("dtype", DTYPES)
def test_pow_rational_slopes_settle_a_sum_on_a_halfway_point(dtype):
    # `4 ** 0.5`'s slope in the base is a quarter, exactly; with these
    # gradients the sum of the two is a quarter of `1 + 3 step / 2`,
    # halfway between two floats, and goes to the even one.
    step = 2.0**-52 if dtype == "float64" else 2.0**-23
    a = np.array([4.0], dtype=dtype)
    b = np.array([0.5, 0.5], dtype=dtype)
    g = np.array([1.0 + step, step / 2], dtype=dtype)
    ga, _ = _gradients(mt.pow, a, b, g, dtype)
    want_a, _ = _reference("pow", a, b, g)
    _check(ga, want_a, dtype, "pow d/da")
    assert ga.tolist() == [0.25 * (1 + 2 * step)]


@pytest.mark.parametrize("dtype", DTYPES)
def test_pow_negative_bases_and_whole_exponents(dtype):
    # A negative base to a whole power, and the small whole powers, over a
    # base broadcast along the exponents and an exponent along the bases.
    rng = np.random.default_rng(404)
    a = (rng.uniform(-3.0, 3.0, (5, 1)) * 2.0 ** rng.integers(-3, 4, (5, 1))).astype(
        dtype
    )
    b = np.array([[-1.0, 1.0, 2.0, 3.0, 4.0, -3.0, 7.0]], dtype=dtype)
    g = rng.standard_normal((5, 7)).astype(dtype)
    ga, _ = _gradients(mt.pow, a, b, g, dtype)
    full = np.broadcast_shapes(a.shape, b.shape)
    terms = np.empty(full, dtype=object)
    for index in np.ndindex(full):
        x, y, w = _f(a[index[0], 0]), int(b[0, index[1]]), _f(g[index])
        terms[index] = w * y * x ** (y - 1)
    _check(ga, _summed(terms, a.shape), dtype, "pow d/da")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_pow_one_element_operands(dtype, shape):
    # A one-element exponent, and a one-element base, each gathering the
    # sum of its terms over every output.
    rng = np.random.default_rng(505)
    x = rng.uniform(0.1, 3.0, (6, 4)).astype(dtype)
    one = np.asarray(rng.uniform(0.5, 2.0, shape), dtype=dtype)
    g = rng.standard_normal((6, 4)).astype(dtype)
    for a, b in ((x, one), (one, rng.uniform(-2.0, 2.0, (6, 4)).astype(dtype))):
        ga, gb = _gradients(mt.pow, a, b, g, dtype)
        want_a, want_b = _reference("pow", a, b, g)
        _check(ga, want_a, dtype, "pow d/da")
        _check(gb, want_b, dtype, "pow d/db")


def _far_shares(x, ys, ws, natural):
    """The sum over a run of ``w`` times the share of ``x`` beside each ``y``,
    however far apart: the distances brought down together until the nearest is
    800, where its exponential is below every float and still in the decimals'
    range. The others' order, and so the side of a halfway point or of zero that
    the sum lies on, stays as it is."""
    with localcontext() as context:
        context.prec = 1200
        scale = Decimal(1) if natural else Decimal(2).ln()
        apart = [(_d(x) - _d(y)) * scale for y in ys]
        drop = max(min(map(abs, apart)) - 800, Decimal(0))
        total = Decimal(0)
        for d, w in zip(apart, ws):
            u = (drop - abs(d)).exp()
            total += _d(w) * (1 if d >= 0 else u) / (1 + u)
        return total


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", list(OPS))
def test_operands_far_out(dtype, name):
    # Operands past where the pairs reach: tiny and huge magnitudes, and
    # shares of the sum far apart.
    big = 1e300 if dtype == "float64" else 1e30
    small = 1e-300 if dtype == "float64" else 1e-30
    a = np.array([[small], [big], [1.0], [-3.0], [700.0]], dtype=dtype)
    b = np.array([[2 * small, -big, 1e-3, 1500.0, -1200.0, 3.0, small]], dtype=dtype)
    if name == "xlogy":
        b = np.abs(b)
    if name == "pow":
        # Positive bases, and exponents whose powers leave the range both
        # ways without leaving the reference's.
        a, b = np.abs(a), np.where(np.abs(b) == big, -1.0, b).astype(dtype)
    g = np.random.default_rng(303).standard_normal((5, 7)).astype(dtype)
    with np.errstate(all="ignore"):
        ga, gb = _gradients(OPS[name], a, b, g, dtype)
        if name in ("logaddexp", "logaddexp2"):
            natural = name == "logaddexp"
            want_a = [_far_shares(x, b[0], w, natural) for x, w in zip(a[:, 0], g)]
            want_b = [_far_shares(y, a[:, 0], w, natural) for y, w in zip(b[0], g.T)]
        else:
            want_a, want_b = _reference(name, a, b, g)
    _check(ga, want_a, dtype, f"{name} d/da")
    _check(gb, want_b, dtype, f"{name} d/db")


@pytest.mark.parametrize("dtype", DTYPES)
def test_special_values_keep_their_conventions(dtype):
    # A NaN or an infinity among a sum's terms makes it the float sum of
    # those; a sum of zeros keeps their sign.
    a = np.array([[1.0], [2.0]], dtype=dtype)
    b = np.array([[INF, 1.0, NAN, 0.0]], dtype=dtype)
    g = np.array([[1.0, 1.0, 1.0, -0.0], [1.0, 1.0, 1.0, -0.0]], dtype=dtype)
    ga, gb = _gradients(mt.logaddexp, a, b, g, dtype)
    assert np.isnan(ga).all()
    gb_finite = gb[0, :2].tolist()
    want = [
        2.0,
        _nearest(
            _reference("logaddexp", a[:, :], b[:, 1:2], g[:, 1:2])[1][0, 0], dtype
        ),
    ]
    assert gb_finite == want
    assert np.isnan(gb[0, 2])
    assert gb[0, 3] == 0.0 and np.signbit(gb[0, 3])
    # `xlogy` in `y` at zero: zero times `g` where `x` is zero, and the
    # plain quotient's infinities elsewhere.
    a = np.array([[0.0], [0.0]], dtype=dtype)
    b = np.array([0.0, 2.0], dtype=dtype)
    g = np.array([[1.0, 1.0], [-2.0, 3.0]], dtype=dtype)
    _, gb = _gradients(mt.xlogy, a, b, g, dtype)
    assert gb.tolist() == [0.0, 0.0]
    # `atan2` at the origin is NaN; past an infinite operand its slope is
    # zero.
    a = np.array([[0.0], [INF]], dtype=dtype)
    b = np.array([0.0, 1.0], dtype=dtype)
    g = np.ones((2, 2), dtype=dtype)
    ga, gb = _gradients(mt.atan2, a, b, g, dtype)
    assert np.isnan(ga[0, 0]) and ga[1, 0] == 0.0
    assert np.isnan(gb[0])


def _summed_over(op, a, b, g, dtype):
    """The gradient of a one-element ``a`` that is read beside each ``b``."""
    x = mt.tensor([a], dtype=dtype, requires_grad=True)
    op(x, mt.tensor(b, dtype=dtype)).backward(mt.tensor(g, dtype=dtype))
    grad = x.grad.tolist()[0]
    mt.clear_autograd_graph()
    return grad


def _tie(dtype):
    """Two floats whose sum is halfway between the next two, the odd one below
    and the even one above; and those."""
    unit = 2.0**-52 if dtype == "float64" else 2.0**-23
    return [1.0 + unit, unit / 2.0], 1.0 + unit, 1.0 + 2.0 * unit


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ["logaddexp", "logaddexp2"])
@pytest.mark.parametrize("far", [5e3, 1e6, 1e10, 1e16, 1e30])
def test_an_operand_however_far_below_moves_a_share_off_a_tie(dtype, name, far):
    op = getattr(mt, name)
    g, below, above = _tie(dtype)

    def share(b, g):
        assert _summed_over(op, 0.0, b, [-w for w in g], dtype) == -value(b, g)
        return value(b, g)

    def value(b, g):
        return _summed_over(op, 0.0, b, g, dtype)

    # The larger operand's share is next to nothing below one.
    assert share([-far, -2.0 * far], g) == below
    # The smaller one's is above nothing: the nearest one says which way.
    assert share([-far, -far, 0.75 * far], g + [1.0]) == above
    assert share([-far, -far, 1.25 * far], g + [1.0]) == below
    assert share([-far, -far, 1.25 * far, 1.5 * far], g + [1.0, -1e6]) == below


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("base", [0.5, 0.75, 0.3])
@pytest.mark.parametrize("far", [1e4, 1e6, 1e9, 1e12, 1e30])
def test_a_power_however_small_moves_a_slope_off_a_tie(dtype, base, far):
    g, below, above = _tie(dtype)

    def slope(base, e, g):
        # `g e b^(e - 1)`, just `g` for an exponent of one.
        return _summed_over(mt.pow, base, [1.0, 1.0] + e, g, dtype)

    assert slope(base, [far], g + [1.0]) == above
    assert slope(base, [far], g + [-1.0]) == below
    # Of two such, the nearer one, however much the further is times.
    assert slope(base, [far, 1.5 * far], g + [1.0, -1e6]) == above
    assert slope(base, [1.5 * far, far], g + [1e6, -1.0]) == below
    # Above one, with a negative exponent: its slope is below zero.
    assert slope(1.0 + base, [-far], g + [1.0]) == below
    assert slope(1.0 + base, [-far], g + [-1.0]) == above
    # Past every float, the larger of two says which infinity.
    assert slope(1.0 + base, [far, 1.5 * far], [0.0, 0.0, 1e6, -1.0]) == -INF
    assert slope(1.0 + base, [1.5 * far, far], [0.0, 0.0, 1.0, -1e6]) == INF
