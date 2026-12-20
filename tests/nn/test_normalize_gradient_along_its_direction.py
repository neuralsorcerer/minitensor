# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`normalize`'s and `renorm`'s gradients against exact values, for incoming
gradients almost along the slice's direction.

A slice taken over its norm moves by `(g - d (x . g) / |x|) / |x|` -- `d` its
direction for the 2-norm and its signs for the 1-norm -- times the cap for
`renorm`. Formed as tensor operations, `g - d (x . g) / |x|` was two terms
that all but cancel for a gradient almost along `d`: up to 1.8e8 ulps out in
float32 and 2.6e8 in float64. Formed whole in float64 it was within two ulps,
and a float32 slope was rounded twice. Each slope is now the float nearest its
exact value, `c (g_k S - x_k D) / S^(3/2)` for the 2-norm and `c (g_k L -
sign(x_k) D) / L²` for the 1-norm, an exact zero `+0`.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_DIGITS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}


def _float(value: Fraction, dtype: str) -> float:
    """The float nearest `value`, ties to even."""

    if value == 0:
        return 0.0
    exact = abs(value)
    digits, least, top = _DIGITS[dtype]
    e = exact.numerator.bit_length() - exact.denominator.bit_length()
    if Fraction(2) ** e > exact:
        e -= 1
    unit = Fraction(2) ** max(e - (digits - 1), least)
    near = round(exact / unit) * unit
    out = math.inf if near >= Fraction(2) ** top else float(near)
    return -out if value < 0 else out


def _root(square: Fraction, dtype: str) -> float:
    """The float nearest the root of `square`, which is not negative."""

    if square == 0:
        return 0.0
    # The root's leading eighty bits or more, and whether anything is left.
    bits = (square.numerator.bit_length() - square.denominator.bit_length()) // 2
    shift = 80 - bits
    scaled = square * Fraction(4) ** shift
    whole = math.isqrt(scaled.numerator // scaled.denominator)
    if Fraction(whole) ** 2 == scaled:
        root = Fraction(whole)
    else:
        # Strictly between `whole` and the next, it rounds as the point
        # halfway between them does: no halfway point of the dtype lies
        # between two whole numbers this far down.
        root = Fraction(2 * whole + 1, 2)
    return _float(root / Fraction(2) ** shift, dtype)


def _moving(x, g, p: float, scale: Fraction, dtype: str):
    """Each slope of one slice over its norm, times `scale`, as the float
    nearest its exact value; and whether its norm exceeds `scale`."""

    xs = [Fraction(float(v)) for v in x]
    gs = [Fraction(float(v)) for v in g]
    dot = sum(a * b for a, b in zip(xs, gs))
    if p == 1:
        length = sum(abs(a) for a in xs)
        slopes = [
            _float(scale * (b * length - ((a > 0) - (a < 0)) * dot) / length**2, dtype)
            for a, b in zip(xs, gs)
        ]
        return slopes, length > scale
    squares = sum(a * a for a in xs)
    slopes = []
    for a, b in zip(xs, gs):
        n = scale * (b * squares - a * dot)
        size = _root(n * n / squares**3, dtype)
        slopes.append(-size if n < 0 else size)
    return slopes, squares > scale * scale


def _same(got, want) -> bool:
    """Whether two runs of floats agree, the signs of zeros with them."""

    return list(map(float, got)) == list(want) and all(
        math.copysign(1.0, a) == math.copysign(1.0, b) for a, b in zip(got, want)
    )


def _along(x: np.ndarray, p: float, spread: float, rng) -> np.ndarray:
    """An incoming gradient for each row of `x` almost along its direction."""

    if p == 2:
        direction = x / np.linalg.norm(x, axis=1, keepdims=True)
    else:
        direction = np.sign(x)
    size = rng.uniform(0.5, 2.0, (x.shape[0], 1))
    return direction * size + spread * rng.standard_normal(x.shape)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [2.0, 1.0])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("spread", [1e-2, 1e-5])
def test_normalize(spread, dim, p, dtype):
    rng = np.random.default_rng(73)
    rows = rng.standard_normal((20, 12))
    upstream = _along(rows, p, spread, rng)
    rows, upstream = rows.astype(dtype), upstream.astype(dtype)
    x, g = (rows, upstream) if dim == 1 else (rows.T.copy(), upstream.T.copy())
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    mt.normalize(t, p, dim).backward(mt.Tensor(g, dtype=dtype))
    got = t.grad.numpy().astype(np.float64)
    got = got if dim == 1 else got.T
    for r in range(rows.shape[0]):
        want, _ = _moving(rows[r], upstream[r], p, Fraction(1), dtype)
        assert _same(got[r], want), (r, got[r].tolist(), want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_normalize_under_its_floor(dtype):
    # A slice whose norm is under the floor is divided by the floor, and so
    # is its gradient.
    eps = 1e-3
    x = np.array([[0.0, 0.0, 0.0], [1e-4, -2e-4, 2e-4], [1.0, 2.0, 2.0]])
    g = np.array([[1.0, -2.0, 3.0], [0.5, 0.5, 0.5], [1.0, 2.0, 2.0]])
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    mt.normalize(t, 2.0, 1, eps).backward(mt.Tensor(g, dtype=dtype))
    got = t.grad.numpy().astype(np.float64)
    floor = Fraction(float(np.array(eps, dtype=dtype)))
    for r in (0, 1):
        want = [_float(Fraction(v) / floor, dtype) for v in g[r]]
        assert _same(got[r], want), (r, got[r].tolist(), want)
    # A gradient exactly along a slice's direction moves it nowhere, exactly.
    assert _same(got[2], [0.0, 0.0, 0.0])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [2.0, 1.0])
def test_a_zero_slice_with_no_floor(p, dtype):
    # Its quotients are zero over zero, and so is its gradient.
    t = mt.Tensor(np.zeros((2, 3)), dtype=dtype, requires_grad=True)
    out = mt.normalize(t, p, 1, 0.0)
    out.backward(mt.Tensor(np.array([[1.0, -2.0, 0.0]] * 2), dtype=dtype))
    assert np.isnan(out.numpy()).all() and np.isnan(t.grad.numpy()).all()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [2.0, 1.0])
def test_an_infinite_incoming_gradient(p, dtype):
    # Each entry is its row of the slope times the incoming gradient, summed
    # as floats sum: off the diagonal the slope is -sign(x_j) sign(x_k) times
    # a positive number, or zero beside a zero of x, and on it positive. An
    # infinity there is its terms' sign, and NaN where they disagree or one
    # meets a zero.
    inf, nan = math.inf, math.nan
    x = [[1.0, 2.0, 2.0], [1.0, 0.0, 2.0], [1.0, 2.0, 2.0], [1.0, -2.0, 2.0]]
    g = [[1.0, inf, 1.0], [inf, 1.0, 1.0], [inf, inf, 1.0], [-inf, 1.0, 1.0]]
    want = [
        [-inf, inf, -inf],
        [inf, nan, -inf],
        [nan, nan, -inf],
        [-inf, -inf, inf],
    ]
    t = mt.Tensor(np.array(x), dtype=dtype, requires_grad=True)
    mt.normalize(t, p, 1).backward(mt.Tensor(np.array(g), dtype=dtype))
    np.testing.assert_array_equal(t.grad.numpy(), np.array(want, dtype=dtype))
    # `renorm` the same, times its cap, where it scales a sub-tensor, and the
    # incoming gradient as it is where it does not.
    t = mt.Tensor(np.array(x + [[0.1, 0.0, 0.1]]), dtype=dtype, requires_grad=True)
    g = g + [[inf, 1.0, -1.0]]
    mt.renorm(t, p, 0, 1.0).backward(mt.Tensor(np.array(g), dtype=dtype))
    want = want + [[inf, 1.0, -1.0]]
    np.testing.assert_array_equal(t.grad.numpy(), np.array(want, dtype=dtype))


@pytest.mark.parametrize("p", [2.0, 1.0])
def test_renorm_with_a_cap_past_the_middle_of_float64(p):
    # The cap over a scaled norm left the range on the way, where the
    # gradient does not.
    rng = np.random.default_rng(89)
    subs = rng.standard_normal((4, 6)) * 1e300
    upstream = rng.standard_normal((4, 6)) * 1e100
    t = mt.Tensor(subs, dtype="float64", requires_grad=True)
    mt.renorm(t, p, 0, 1e300).backward(mt.Tensor(upstream, dtype="float64"))
    got = t.grad.numpy()
    for r in range(4):
        want, over = _moving(subs[r], upstream[r], p, Fraction(1e300), "float64")
        assert over
        assert _same(got[r], want), (r, got[r].tolist(), want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [2.0, 1.0])
@pytest.mark.parametrize("axis", [0, 1])
def test_renorm(axis, p, dtype):
    rng = np.random.default_rng(79)
    subs = rng.standard_normal((12, 10))
    # Every other sub-tensor shrunk under the cap, which passes its gradient
    # on as it is.
    subs[::2] *= 0.01
    upstream = _along(subs, p, 1e-5, rng)
    subs, upstream = subs.astype(dtype), upstream.astype(dtype)
    maxnorm = 0.5 if p == 2 else 2.0
    x, g = (subs, upstream) if axis == 0 else (subs.T.copy(), upstream.T.copy())
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    mt.renorm(t, p, axis, maxnorm).backward(mt.Tensor(g, dtype=dtype))
    got = t.grad.numpy().astype(np.float64)
    got = got if axis == 0 else got.T
    cap = Fraction(float(np.array(maxnorm, dtype=dtype)))
    for r in range(subs.shape[0]):
        want, over = _moving(subs[r], upstream[r], p, cap, dtype)
        if not over:
            want = [float(v) for v in upstream[r]]
        assert _same(got[r], want), (r, got[r].tolist(), want)


@pytest.mark.parametrize("p", [2.0, 1.0])
def test_float32_slopes_round_once(p):
    # The first slope of the 1-norm is exactly `1 + 2^-24 + 2^-60`: a float64
    # on the way to it is the halfway point `1 + 2^-24`, which float32 takes
    # to 1, where the slope itself lies past it, nearest `1 + 2^-23`.
    x = [[1.0, 1.0, 1.0]]
    g = [[4.5, -9 * 2.0**-24, -9 * 2.0**-60]]
    t = mt.Tensor(np.array(x), dtype="float32", requires_grad=True)
    mt.normalize(t, p, 1).backward(mt.Tensor(np.array(g), dtype="float32"))
    got = t.grad.numpy().astype(np.float64)[0]
    want, _ = _moving(x[0], g[0], p, Fraction(1), "float32")
    assert _same(got, want), (got.tolist(), want)
    if p == 1:
        assert got[0] == 1 + 2.0**-23


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("p", [2.0, 1.0])
def test_slopes_out_of_the_middle_of_the_range(p, dtype):
    # Slopes among the subnormals and past the largest float, slices with an
    # entry far below the rest, and a slice of one entry, whose slope is
    # zero whatever moves it.
    big, small = (1e30, 1e-30) if dtype == "float32" else (1e300, 1e-300)
    wide = 1e20 if dtype == "float32" else 1e200
    cases = [
        ([big, -big, 0.3 * big], [1e-10, 3e-10, 0.0]),
        ([small, 3 * small], [5 * wide, -wide]),
        ([2.0, small, -3.0], [1.0, 7.0, 0.5]),
        ([small, 2.0, small], [1.0, -1.0, 2.0]),
        ([-2.5], [3.0]),
    ]
    for x, g in cases:
        x = np.array([x], dtype=dtype).astype(np.float64)
        g = np.array([g], dtype=dtype).astype(np.float64)
        t = mt.Tensor(x, dtype=dtype, requires_grad=True)
        mt.normalize(t, p, 1, 0.0).backward(mt.Tensor(g, dtype=dtype))
        got = t.grad.numpy().astype(np.float64)[0]
        want, _ = _moving(x[0], g[0], p, Fraction(1), dtype)
        assert _same(got, want), (x[0].tolist(), got.tolist(), want)
