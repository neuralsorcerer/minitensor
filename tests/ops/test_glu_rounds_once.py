# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``glu`` is the float nearest ``a σ(b)`` for each pair of halves ``(a,
b)``, and its gradients the floats nearest ``g σ(b)`` in ``a`` and ``g a
σ'(b)`` in ``b``: each product rounded once, where a rounded ``σ(b)`` times
``a`` rounds twice.

The references are taken in 60-digit decimals from ``u = e^-|b|``:
``σ(b)`` is ``1 / (1 + u)`` or ``u / (1 + u)``, and ``σ'(b) = u / (1 +
u)^2``.
"""

from decimal import Decimal, localcontext

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F


def _gate(b):
    """``σ(b)`` and ``σ'(b)`` of a float, in 60-digit decimals."""
    b = Decimal(float(b))
    u = (-abs(b)).exp()
    share = 1 / (1 + u) if b >= 0 else u / (1 + u)
    return share, u / (1 + u) ** 2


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


def _references(x, g, axis, narrow):
    """glu's values and its gradient for input ``x`` and incoming ``g``."""
    a, b = np.split(x, 2, axis=axis)
    values = np.empty(a.shape, dtype=np.float32 if narrow else np.float64)
    grad_a = np.empty_like(values)
    grad_b = np.empty_like(values)
    rounded = _nearest_f32 if narrow else float
    with localcontext() as context:
        context.prec = 60
        for index in np.ndindex(a.shape):
            share, slope = _gate(b[index])
            av, gv = Decimal(float(a[index])), Decimal(float(g[index]))
            values[index] = rounded(av * share)
            grad_a[index] = rounded(gv * share)
            grad_b[index] = rounded(gv * av * slope)
    return values, np.concatenate([grad_a, grad_b], axis=axis)


def _points(rng, shape, dtype):
    """Values over many sizes, gates through both tails."""
    x = rng.standard_normal(shape) * np.exp(rng.uniform(-4.0, 4.0, shape))
    flat = x.reshape(-1)
    tails = [0.0, -0.0, 0.5, -3.0, 16.5, -16.5, 30.0, -36.7, 41.0, -88.0, 103.0]
    if dtype == np.float64:
        tails += [-500.0, 650.0, -700.0, 745.0, -760.0]
    flat[1 : 2 * len(tails) : 2] = tails
    return x.astype(dtype)


def _bits_equal(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype
    width = np.uint32 if got.dtype == np.float32 else np.uint64
    mismatched = got.view(width) != want.view(width)
    assert not mismatched.any(), (
        f"{int(mismatched.sum())} of {got.size} differ: got "
        f"{got[mismatched][:5]}, wanted {want[mismatched][:5]}"
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shape,dim", [((6, 40), -1), ((8, 5, 6), 0), ((3, 10, 7), 1)])
def test_glu_values_and_gradients_are_the_nearest_floats(dtype, shape, dim):
    rng = np.random.default_rng(31)
    x = _points(rng, shape, dtype)
    out_shape = list(shape)
    out_shape[dim] //= 2
    g = (rng.standard_normal(out_shape) * np.exp(rng.uniform(-3, 3, out_shape))).astype(
        dtype
    )
    values, gradient = _references(x, g, dim, dtype == np.float32)

    xt = mt.from_numpy(x).requires_grad_()
    out = F.glu(xt, dim=dim)
    _bits_equal(out.numpy(), values)
    (out * mt.from_numpy(g)).sum().backward()
    _bits_equal(xt.grad.numpy(), gradient)


def test_glu_takes_the_products_far_out_of_range_and_back():
    """``g a`` past the float64s, or among the subnormals, though ``g a
    σ'(b)`` is not; and a gate far in its tail."""
    a = np.array([[3e300, 1e-10, 2.0]], dtype=np.float64)
    b = np.array([[100.0, -1.5, -800.0]], dtype=np.float64)
    x = np.concatenate([a, b], axis=1)
    g = np.array([[1e40, 1e-300, 1e-300]], dtype=np.float64)
    values, gradient = _references(x, g, -1, False)
    xt = mt.from_numpy(x).requires_grad_()
    out = F.glu(xt)
    _bits_equal(out.numpy(), values)
    (out * mt.from_numpy(g)).sum().backward()
    _bits_equal(xt.grad.numpy(), gradient)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_glu_at_infinities_and_nan(dtype):
    inf, nan = np.inf, np.nan
    a = np.array([inf, inf, 1.0, -1.0, 2.0, nan, -inf], dtype=dtype)
    b = np.array([-1000.0, -inf, -inf, -inf, nan, 1.0, inf], dtype=dtype)
    out = F.glu(mt.from_numpy(np.concatenate([a, b]))).numpy()
    want = np.array([inf, nan, 0.0, -0.0, nan, nan, -inf], dtype=dtype)
    np.testing.assert_array_equal(out, want)
    numbers = ~np.isnan(want)
    np.testing.assert_array_equal(np.signbit(out[numbers]), np.signbit(want[numbers]))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_glu_gradients_at_infinite_gates(dtype):
    """``σ'(±inf)`` is zero, so ``g a σ'(b)`` is a zero of ``g a``'s sign."""
    a = np.array([2.0, -2.0, 3.0], dtype=dtype)
    b = np.array([np.inf, -np.inf, np.inf], dtype=dtype)
    g = np.array([1.0, 1.0, -0.5], dtype=dtype)
    xt = mt.from_numpy(np.concatenate([a, b])).requires_grad_()
    (F.glu(xt) * mt.from_numpy(g)).sum().backward()
    grad = xt.grad.numpy()
    np.testing.assert_array_equal(grad[:3], [1.0, 0.0, -0.5])
    np.testing.assert_array_equal(grad[3:], [0.0, -0.0, -0.0])
    np.testing.assert_array_equal(np.signbit(grad[3:]), [False, True, True])


def test_int32_glu_is_the_nearest_float32():
    """From the exact integers, past where float32 holds them."""
    rng = np.random.default_rng(32)
    a = rng.integers(-(2**31), 2**31 - 1, 200, dtype=np.int64)
    b = rng.integers(-40, 40, 200, dtype=np.int64)
    a[:4] = [2**31 - 1, -(2**31), 16777217, 33554435]
    x = np.concatenate([a, b]).astype(np.int32)
    out = F.glu(mt.from_numpy(x))
    assert out.dtype == "float32"
    values, _ = _references(
        np.concatenate([a, b]).astype(np.float64), np.zeros(200), -1, True
    )
    _bits_equal(out.numpy(), values)
