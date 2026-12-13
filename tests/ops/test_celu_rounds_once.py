# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``celu(x, alpha)`` is the float nearest ``alpha expm1(x / alpha)`` below
zero and ``x`` above it, and its gradient the float nearest ``g e^(x /
alpha)`` and ``g``: ``x / alpha`` taken exactly, for the float64 ``alpha``
given, in float32 as in float64.

The references are taken in 60-digit decimals, ``expm1`` as its series
about zero where the exponential less one would cancel.
"""

from decimal import Decimal, Overflow, localcontext

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F


def _expm1(q):
    if abs(q) >= Decimal("0.5"):
        return q.exp() - 1
    total, term, k = Decimal(0), q, 1
    while term != 0 and abs(term) > abs(q) * Decimal(10) ** -70:
        total += term
        k += 1
        term = term * q / k
    return total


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


def _references(x, g, alpha, narrow):
    """``celu`` of each of ``x`` and its gradient against ``g``."""
    rounded = _nearest_f32 if narrow else float
    dtype = np.float32 if narrow else np.float64
    values = np.empty(x.shape, dtype=dtype)
    grads = np.empty(x.shape, dtype=dtype)
    with localcontext() as context:
        context.prec = 60
        context.traps[Overflow] = False
        a = Decimal(alpha)
        for i, (v, w) in enumerate(zip(x.tolist(), g.tolist())):
            if v > 0:
                values[i], grads[i] = v, w
                continue
            q = Decimal(v) / a
            values[i] = rounded(a * _expm1(q))
            grads[i] = rounded(Decimal(w) * q.exp())
    return values, grads


def _bits_equal(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype
    width = np.uint32 if got.dtype == np.float32 else np.uint64
    mismatched = got.view(width) != want.view(width)
    assert not mismatched.any(), (
        f"{int(mismatched.sum())} of {got.size} differ: got "
        f"{got[mismatched][:5]}, wanted {want[mismatched][:5]}"
    )


ALPHAS = [1.0, 0.1, 1.5, 3e-5, 7.25, 1e3, -0.5, -2.0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("alpha", ALPHAS)
def test_celu_values_and_gradients_are_the_nearest_floats(dtype, alpha):
    rng = np.random.default_rng(41)
    n = 400
    x = -np.abs(rng.standard_normal(n)) * np.exp(rng.uniform(-12, 4, n))
    x[:50] = -x[:50]
    x[50:60] = [-1e-30, -5e-8, -1e-3, -0.5, -1.0, -40.0, -88.0, -700.0, -1e5, -3e38]
    x = x.astype(dtype)
    g = (rng.standard_normal(n) * np.exp(rng.uniform(-3, 3, n))).astype(dtype)
    with np.errstate(over="ignore"):
        values, grads = _references(x, g, alpha, dtype == np.float32)

    xt = mt.from_numpy(x).requires_grad_()
    out = F.celu(xt, alpha)
    _bits_equal(out.numpy(), values)
    (out * mt.from_numpy(g)).sum().backward()
    _bits_equal(xt.grad.numpy(), grads)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_celu_at_zeros_infinities_and_nan(dtype):
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=dtype)
    out = F.celu(mt.from_numpy(x), 0.1).numpy()
    want = np.array([0.0, -0.0, np.inf, -0.1, np.nan], dtype=dtype)
    np.testing.assert_array_equal(out, want)
    np.testing.assert_array_equal(np.signbit(out[:4]), np.signbit(want[:4]))
    below = F.celu(mt.from_numpy(x[3:4]), -0.5).numpy()
    np.testing.assert_array_equal(below, np.array([-np.inf], dtype=dtype))


def test_int32_celu_is_the_nearest_float32():
    """From the exact integers, past where float32 holds them."""
    x = np.array([-1, -3, -16777217, -(2**31), 5, 16777217], dtype=np.int64)
    out = F.celu(mt.from_numpy(x.astype(np.int32)), 2.5e7)
    assert out.dtype == "float32"
    values, _ = _references(x.astype(np.float64), np.zeros(x.size), 2.5e7, True)
    _bits_equal(out.numpy(), values)
