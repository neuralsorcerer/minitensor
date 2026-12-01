# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""The 2-norm's gradient and the row distances' against exact values.

A 2-norm `N = sqrt(Σ d²)` moves with an entry by `d_k / N`. Its gradient
was `g x / n` in the dtype, two roundings against the norm itself rounded,
and a distance's took the difference `a - b + eps` rounded first: two
entries in five were not the float nearest `g d_k / N`. Each is now, for
the norm over any axes and for the 1- and 2-distances between rows.
"""

from __future__ import annotations

import math
from fractions import Fraction
from math import isqrt

import numpy as np
import pytest

import minitensor as mt

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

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


def _step(value: float, dtype: str, up: bool) -> float:
    kind = np.float32 if dtype == "float32" else np.float64
    return float(np.nextafter(kind(value), kind(np.inf if up else -np.inf)))


def _nearest_root(square: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest `sqrt(square)`, ties to even: a root to
    some 120 bits, and the halfway points beside its float squared."""

    if square == 0:
        return 0.0
    size = square.numerator.bit_length() - square.denominator.bit_length()
    k = 120 - size // 2
    scaled = square * Fraction(4) ** k
    guess = _nearest(
        Fraction(isqrt(scaled.numerator // scaled.denominator), 2**k), dtype
    )
    while True:
        if guess == 0:
            # Zero against the least float above it, halfway or past.
            least = _step(0.0, dtype, True)
            if square <= (Fraction(least) / 2) ** 2:
                return 0.0
            guess = least
            continue
        below, above = _step(guess, dtype, False), _step(guess, dtype, True)
        low = ((Fraction(guess) + Fraction(below)) / 2) ** 2
        high = ((Fraction(guess) + Fraction(above)) / 2) ** 2
        if square < low:
            guess = below
        elif square > high:
            guess = above
        elif square == high or square == low:
            other = above if square == high else below
            even = np.float32 if dtype == "float32" else np.float64
            bits = np.asarray(guess, dtype=even).view(
                np.uint32 if dtype == "float32" else np.uint64
            )
            return guess if int(bits) % 2 == 0 else other
        else:
            return guess


def _slope(g: Fraction, d: Fraction, total: Fraction, dtype: str) -> float:
    """The float nearest `g d / sqrt(total)`."""

    if d == 0 or g == 0:
        return 0.0
    magnitude = _nearest_root((g * d) ** 2 / total, dtype)
    return -magnitude if (g < 0) != (d < 0) else magnitude


def _norm_gradient(x: np.ndarray, grad: np.ndarray, axes, dtype: str) -> np.ndarray:
    """The exact 2-norm gradient of `x` over `axes` at `grad`, keepdim-shaped."""

    want = np.zeros(x.shape)
    moved = np.moveaxis(x, axes, list(range(x.ndim - len(axes), x.ndim)))
    kept = moved.shape[: x.ndim - len(axes)]
    rows = moved.reshape(int(np.prod(kept, dtype=np.int64)), -1)
    flows = grad.reshape(-1)
    out = np.zeros(rows.shape)
    for r, row in enumerate(rows):
        exact = [Fraction(float(v)) for v in row]
        total = sum(v * v for v in exact)
        if total == 0:
            continue
        g = Fraction(float(flows[r]))
        out[r] = [_slope(g, v, total, dtype) for v in exact]
    restored = out.reshape(moved.shape)
    want = np.moveaxis(restored, list(range(x.ndim - len(axes), x.ndim)), axes)
    return want


def _check_norm(x, dim, keepdim, dtype, rng):
    x = np.asarray(x).astype(dtype)
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    norm = t.norm(2, dim, keepdim)
    grad = (rng.standard_normal(norm.shape) * 2).astype(dtype)
    norm.backward(mt.Tensor(grad, dtype=dtype))
    axes = (
        list(range(x.ndim)) if dim is None else [d % x.ndim for d in np.atleast_1d(dim)]
    )
    kept = np.expand_dims(grad, axes) if not keepdim and dim is not None else grad
    want = _norm_gradient(x, np.asarray(kept), sorted(axes), dtype)
    np.testing.assert_array_equal(t.grad.numpy().astype(np.float64), want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "dim", [None, 0, 1, -1, (0, 2), (2, 0), (1, 2)], ids=lambda d: f"dim{d}"
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_norm_gradient_over_any_axes(dtype, dim, keepdim):
    rng = np.random.default_rng(31 + keepdim)
    for scale in (1.0, 1e-3, 40.0):
        x = rng.standard_normal((3, 4, 5)) * scale
        _check_norm(x, dim, keepdim, dtype, rng)


@pytest.mark.parametrize("dtype", DTYPES)
def test_norm_gradient_far_out(dtype):
    # Squares past either end of the range, and entries far below the
    # largest beside it.
    rng = np.random.default_rng(7)
    sizes = [1e-30, 1e30] if dtype == "float32" else [1e-200, 1e200, 1e-310, 1e300]
    for size in sizes:
        x = rng.standard_normal((4, 6)) * size
        _check_norm(x, 1, False, dtype, rng)
    spread = np.array([[1.0, 1e-20, -3e-25, 2.0, 0.0, -0.0]])
    _check_norm(spread, 1, False, dtype, rng)


@pytest.mark.parametrize("dtype", DTYPES)
def test_norm_gradient_of_zeros_and_special_flows(dtype):
    t = mt.Tensor(np.zeros((2, 3)), dtype=dtype, requires_grad=True)
    t.norm(2, 1, False).backward(mt.Tensor([math.nan, 1.0], dtype=dtype))
    np.testing.assert_array_equal(t.grad.numpy(), np.zeros((2, 3)))
    x = np.array([[3.0, -0.0, 4.0, 0.0], [1.0, -2.0, 0.0, 2.0], [5.0, 0.0, -1.0, 0.0]])
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    t.norm(2, 1, False).backward(mt.Tensor([0.0, math.inf, -math.inf], dtype=dtype))
    got = t.grad.numpy().astype(np.float64)
    np.testing.assert_array_equal(
        got,
        [
            [0.0, -0.0, 0.0, 0.0],
            [math.inf, -math.inf, math.nan, math.inf],
            [-math.inf, math.nan, math.inf, math.nan],
        ],
    )
    assert np.signbit(got[0]).tolist() == [False, True, False, False]


@pytest.mark.parametrize("dtype", DTYPES)
def test_norm_gradient_of_values_that_are_not_finite(dtype):
    x = np.array([[math.inf, 1.0, -2.0], [math.nan, 1.0, 0.0]])
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    t.norm(2, 1, False).backward(mt.Tensor([2.0, 1.0], dtype=dtype))
    got = t.grad.numpy().astype(np.float64)
    np.testing.assert_array_equal(got, [[math.nan, 0.0, -0.0], [math.nan] * 3])


def _row_gradients(a, b, p, eps, grad, dtype):
    eps = Fraction(float(np.asarray(eps, dtype=dtype)))
    out = np.zeros(a.shape)
    for r in range(a.shape[0]):
        d = [Fraction(float(u)) - Fraction(float(v)) + eps for u, v in zip(a[r], b[r])]
        g = Fraction(float(grad[r]))
        if p == 1:
            out[r] = [float(g) * (0.0 if v == 0 else math.copysign(1.0, v)) for v in d]
            continue
        total = sum(v * v for v in d)
        if total != 0:
            out[r] = [_slope(g, v, total, dtype) for v in d]
    return out


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("eps", [1e-6, 0.0, 0.25])
def test_pairwise_distance_gradients(dtype, p, eps):
    rng = np.random.default_rng(101 + p)
    for spread in (1.0, 1e-6, 1e3):
        a = rng.standard_normal((5, 7)).astype(dtype)
        b = (a + rng.standard_normal((5, 7)) * spread).astype(dtype)
        # Differences that the shift all but cancels.
        b[0] = (a[0] + np.asarray(eps, dtype=dtype)).astype(dtype)
        A = mt.Tensor(a, dtype=dtype, requires_grad=True)
        B = mt.Tensor(b, dtype=dtype, requires_grad=True)
        grad = rng.standard_normal(5).astype(dtype)
        mt.pairwise_distance(A, B, p=p, eps=eps).backward(mt.Tensor(grad, dtype=dtype))
        want = _row_gradients(a, b, p, eps, grad, dtype)
        np.testing.assert_array_equal(A.grad.numpy().astype(np.float64), want)
        np.testing.assert_array_equal(B.grad.numpy().astype(np.float64), -want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", [1, 2])
def test_dist_gradient(dtype, p):
    rng = np.random.default_rng(55)
    a = rng.standard_normal((3, 4)).astype(dtype)
    b = rng.standard_normal((3, 4)).astype(dtype)
    A = mt.Tensor(a, dtype=dtype, requires_grad=True)
    B = mt.Tensor(b, dtype=dtype, requires_grad=True)
    mt.dist(A, B, p=p).backward(mt.Tensor(np.asarray(1.5, dtype=dtype), dtype=dtype))
    want = _row_gradients(a.reshape(1, -1), b.reshape(1, -1), p, 0.0, [1.5], dtype)
    np.testing.assert_array_equal(A.grad.numpy().astype(np.float64), want.reshape(3, 4))
    np.testing.assert_array_equal(
        B.grad.numpy().astype(np.float64), -want.reshape(3, 4)
    )


def test_float64_differences_past_the_range():
    # `1e308 - (-1e308)` is past float64, its slope not.
    a = np.array([[1e308, 1.0, -1e308]])
    b = np.array([[-1e308, 0.0, 1e308]])
    A = mt.Tensor(a, dtype="float64", requires_grad=True)
    B = mt.Tensor(b, dtype="float64", requires_grad=True)
    mt.pairwise_distance(A, B, eps=0.0).backward(mt.Tensor([3.0], dtype="float64"))
    want = _row_gradients(a, b, 2, 0.0, [3.0], "float64")
    np.testing.assert_array_equal(A.grad.numpy(), want)


def test_float64_flows_too_small_for_pairs():
    # A subnormal incoming gradient, whose slopes are subnormal too.
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 5))
    t = mt.Tensor(x, dtype="float64", requires_grad=True)
    flows = np.array([5e-324, -3e-310])
    t.norm(2, 1, False).backward(mt.Tensor(flows, dtype="float64"))
    want = _norm_gradient(x, flows.reshape(2, 1), [1], "float64")
    np.testing.assert_array_equal(t.grad.numpy(), want)


def _root(square: Fraction) -> Fraction:
    """`sqrt(square)` to some 200 bits, as a fraction."""

    if square == 0:
        return Fraction(0)
    size = square.numerator.bit_length() - square.denominator.bit_length()
    k = 200 - size // 2
    scaled = square * Fraction(4) ** k
    return Fraction(isqrt(scaled.numerator // scaled.denominator), 2**k)


def _cross_gradients(a, b, grad, p, dtype):
    """The exact `Σ_j g_ij sign(d)` or `Σ_j g_ij d / N_ij` for each row of
    `a` against the rows of `b`, rounded once."""

    out = np.zeros(a.shape)
    for i in range(a.shape[0]):
        rows = []
        for j in range(b.shape[0]):
            d = [Fraction(float(u)) - Fraction(float(v)) for u, v in zip(a[i], b[j])]
            rows.append((d, _root(sum(v * v for v in d))))
        for k in range(a.shape[1]):
            total = Fraction(0)
            for j, (d, norm) in enumerate(rows):
                g = Fraction(float(grad[i, j]))
                if p == 1:
                    total += g * (0 if d[k] == 0 else (1 if d[k] > 0 else -1))
                elif norm != 0:
                    total += g * d[k] / norm
            out[i, k] = _nearest(total, dtype)
    return out


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", [1, 2])
def test_cdist_gradients(dtype, p):
    rng = np.random.default_rng(71 + p)
    for _ in range(4):
        n, m, width = (int(v) for v in rng.integers(1, 6, 3))
        a = rng.standard_normal((n, width)).astype(dtype)
        b = rng.standard_normal((m, width)).astype(dtype)
        if m > 1:
            b[0] = a[0]
        A = mt.Tensor(a, dtype=dtype, requires_grad=True)
        B = mt.Tensor(b, dtype=dtype, requires_grad=True)
        grad = rng.standard_normal((n, m)).astype(dtype)
        mt.cdist(A, B, p=p).backward(mt.Tensor(grad, dtype=dtype))
        want_a = _cross_gradients(a, b, grad, p, dtype)
        want_b = _cross_gradients(b, a, grad.T, p, dtype)
        np.testing.assert_array_equal(A.grad.numpy().astype(np.float64), want_a)
        np.testing.assert_array_equal(B.grad.numpy().astype(np.float64), want_b)


@pytest.mark.parametrize("dtype", DTYPES)
def test_cdist_gradients_that_cancel_or_halve(dtype):
    def gradient(a, b, grad):
        A = mt.Tensor(a, dtype=dtype, requires_grad=True)
        B = mt.Tensor(b, dtype=dtype)
        mt.cdist(A, B).backward(mt.Tensor(grad, dtype=dtype))
        return A.grad.numpy().astype(np.float64)

    # Rows the same way from the first, a root of two either way, and one
    # twice as far: each sum is exactly zero.
    for b in ([[1.0, 1.0], [-1.0, -1.0]], [[1.0, 1.0], [-2.0, -2.0]]):
        got = gradient([[0.0, 0.0]], b, [[1.0, 1.0]])
        np.testing.assert_array_equal(got, [[0.0, 0.0]])
        assert not np.signbit(got).any()
    # `-(1 + 2^-53)` in float64 and `-(1 + 2^-24)` in float32: halfway
    # between two floats, the tie to the even one.
    small = 2.0**-53 if dtype == "float64" else 2.0**-24
    got = gradient([[0.0]], [[2.0], [4.0]], [[1.0, small]])
    np.testing.assert_array_equal(got, [[-1.0]])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", [1, 2])
def test_pdist_gradient(dtype, p):
    rng = np.random.default_rng(13 + p)
    x = rng.standard_normal((5, 3)).astype(dtype)
    x[3] = x[1]
    t = mt.Tensor(x, dtype=dtype, requires_grad=True)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    grad = rng.standard_normal(len(pairs)).astype(dtype)
    mt.pdist(t, p=p).backward(mt.Tensor(grad, dtype=dtype))
    flows = np.zeros((5, 5))
    for (i, j), g in zip(pairs, grad):
        flows[i, j] = flows[j, i] = g
    want = _cross_gradients(x, x, flows, p, dtype)
    np.testing.assert_array_equal(t.grad.numpy().astype(np.float64), want)
