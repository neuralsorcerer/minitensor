# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""An operand of ``logaddexp``, ``logaddexp2``, ``hypot``, ``xlogy`` or
``atan2`` that broadcasts gathers, at each of its elements, the incoming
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
    # atan2(y=x, x=y): in the first, g x / (x² + y²) of its own names.
    square = _f(x) ** 2 + _f(y) ** 2
    return _f(w) * _f(y) / square, -_f(w) * _f(x) / square


OPS = {
    "logaddexp": mt.logaddexp,
    "logaddexp2": mt.logaddexp2,
    "hypot": mt.hypot,
    "xlogy": mt.xlogy,
    "atan2": mt.atan2,
}


def _operands(rng, shape, name, second):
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
    g = np.random.default_rng(303).standard_normal((5, 7)).astype(dtype)
    with np.errstate(all="ignore"):
        ga, gb = _gradients(OPS[name], a, b, g, dtype)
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
