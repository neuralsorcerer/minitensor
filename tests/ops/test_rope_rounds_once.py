# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``rope`` turns each pair of features ``(a, b) = (x_j, x_(j + d/2))`` at
position ``p`` by ``θ = p base^(-2j / d)``: each value is the float nearest
the exact ``a cos θ - b sin θ`` or ``b cos θ + a sin θ``, and each gradient
the float nearest the exact turn of the incoming gradient the other way.
Built from rounded tables, a rounded angle and three rounded tensor ops,
a third to most of the values were not.

The references are taken in 90-digit decimals: ``θ`` from ``exp`` and
``ln``, ``π`` by Machin's formula, and ``cos`` and ``sin`` by their series
past a reduction by ``π / 2``.
"""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

PREC = 90


def _pi(prec=PREC):
    def atan_inv(n):
        x = 1 / Decimal(n)
        x2, term, total, k = x * x, x, x, 1
        eps = Decimal(10) ** -(prec + 20)
        while True:
            term *= -x2
            k += 2
            if abs(term / k) < eps:
                return total
            total += term / k

    return 16 * atan_inv(5) - 4 * atan_inv(239)


def _sin_cos(theta, half_pi):
    k = int((theta / half_pi).to_integral_value())
    r = theta - k * half_pi
    r2 = r * r
    eps = Decimal(10) ** -(PREC + 10) * max(abs(r), Decimal(1) / 10**PREC)
    s, term, n = r, r, 1
    while abs(term) > eps:
        term = -term * r2 / ((2 * n) * (2 * n + 1))
        s += term
        n += 1
    c, term, n = Decimal(1), Decimal(1), 1
    while abs(term) > eps:
        term = -term * r2 / ((2 * n - 1) * (2 * n))
        c += term
        n += 1
    return [(s, c), (c, -s), (-s, -c), (-c, s)][k % 4]


def _nearest_f32(value):
    """The float32 nearest a decimal, a tie to the even one."""
    with np.errstate(over="ignore"):
        a = np.float32(float(value))
    if not np.isfinite(a):
        return a
    below = Decimal(float(a))
    toward = np.float32(np.inf) if value > below else np.float32(-np.inf)
    b = np.nextafter(a, toward)
    ea, eb = abs(value - below), abs(value - Decimal(float(b)))
    if ea != eb:
        return a if ea < eb else b
    return a if int(a.view(np.uint32)) % 2 == 0 else b


def _angles(seq, d, base, offset):
    """``(sin θ, cos θ)`` for each position and frequency, each angle taken
    to 90 digits past its point."""
    out = {}
    for p in range(seq):
        for j in range(d // 2):
            if p + offset == 0:
                out[p, j] = (Decimal(0), Decimal(1))
                continue
            size = math.log10(p + offset) - 2 * j / d * math.log10(base)
            with localcontext() as context:
                context.prec = PREC + max(0, int(size)) + 10
                ln_base = Decimal(float(base)).ln()
                theta = (p + offset) * (Decimal(-2 * j) / d * ln_base).exp()
                out[p, j] = _sin_cos(theta, _pi(context.prec) / 2)
    return out


def _turned(x, base, offset, back, narrow):
    """Each pair of ``x``'s features turned by its angle, rounded once."""
    seq, d = x.shape[-2], x.shape[-1]
    half = d // 2
    rounded = _nearest_f32 if narrow else float
    out = np.empty(x.shape, dtype=np.float32 if narrow else np.float64)
    sign = -1 if back else 1
    angles = _angles(seq, d, base, offset)
    with localcontext() as context:
        context.prec = PREC
        for index in np.ndindex(x.shape[:-1]):
            p = index[-1]
            for j in range(half):
                s, c = angles[p, j]
                a = Decimal(float(x[index + (j,)]))
                b = Decimal(float(x[index + (j + half,)]))
                out[index + (j,)] = rounded(a * c - sign * b * s)
                out[index + (j + half,)] = rounded(b * c + sign * a * s)
    return out


def _bits(array):
    array = np.asarray(array)
    return array.view(np.uint32 if array.dtype == np.float32 else np.uint64)


CASES = [
    (10000.0, 0, 5, 16),
    (10000.0, 997, 3, 8),
    (500000.0, 123456, 2, 12),
    (10.0, 31, 4, 6),
    (0.5, 7, 3, 10),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("base,offset,seq,d", CASES)
def test_values_and_gradients_are_the_nearest_floats(dtype, base, offset, seq, d):
    rng = np.random.default_rng(seq * 1000 + d)
    shape = (2, seq, d)
    x = (rng.standard_normal(shape) * np.exp(rng.uniform(-3, 3, shape))).astype(dtype)
    g = rng.standard_normal(shape).astype(dtype)
    xt = mt.Tensor(x, requires_grad=True)
    out = F.rope(xt, base=base, offset=offset)
    (out * mt.Tensor(g)).sum().backward()
    narrow = dtype == np.float32
    np.testing.assert_array_equal(
        _bits(out.numpy()), _bits(_turned(x, base, offset, False, narrow))
    )
    np.testing.assert_array_equal(
        _bits(xt.grad.numpy()), _bits(_turned(g, base, offset, True, narrow))
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zeros_keep_the_formulas_signs(dtype):
    # Position 0 turns by nothing: `a·1 + (-b)·0` and `b·1 + a·0`. At position 1
    # the angles' cosines and sines are all above zero, and a pair of zeros
    # turns to the signed zeros of the products.
    x = np.array([[-0.0, 0.0, -0.0, -0.0], [0.0, -0.0, 0.0, -0.0]], dtype=dtype)
    got = F.rope(mt.Tensor(x)).numpy()
    c = np.array([[1.0, 1.0], [0.5, 0.5]])
    s = np.array([[0.0, 0.0], [0.5, 0.5]])
    a, b = x[:, :2].astype(np.float64), x[:, 2:].astype(np.float64)
    want = np.concatenate([a * c + (-b) * s, b * c + a * s], axis=1).astype(dtype)
    np.testing.assert_array_equal(_bits(got), _bits(want))


def test_values_that_are_not_finite_take_the_formulas_value():
    # Positions 3 and 4, angles `p` and `p / 100`: `cos 3` and `cos 4` are
    # below zero and the rest above, and every turned value is infinite or NaN.
    x = np.array([[np.inf, 1.0, 2.0, -np.inf], [np.nan, 0.0, 1.0, np.inf]])
    got = F.rope(mt.Tensor(x), offset=3).numpy()
    want = np.array(
        [[-np.inf, np.inf, np.inf, -np.inf], [np.nan, -np.inf, np.nan, np.inf]]
    )
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("base", [0.0, -2.0, float("inf"), float("nan")])
def test_a_base_that_is_not_positive_and_finite_is_refused(base):
    with pytest.raises(Exception, match="base"):
        F.rope(mt.Tensor(np.ones((2, 4))), base=base)
