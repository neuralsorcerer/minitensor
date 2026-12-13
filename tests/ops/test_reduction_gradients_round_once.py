# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``logsumexp``'s gradient is the float nearest ``g p`` for ``p`` the softmax
of its slice, and ``prod``'s the float nearest ``g`` times the exact product
of the others in its slice: each rounded once, where a rounded softmax or
product of the others times ``g`` rounded twice, and a quarter of float32's
were an ulp off.

The references are exact for ``prod``, in fractions, and in 60-digit decimals
for ``logsumexp``.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


def _nearest_f32(value):
    """The float32 nearest an exact number, a tie to the even one."""
    with np.errstate(over="ignore"):
        a = np.float32(float(value))
    if not np.isfinite(a):
        return a
    below = Fraction(float(a))
    toward = np.float32(np.inf) if value > below else np.float32(-np.inf)
    b = np.nextafter(a, toward)
    ea, eb = abs(value - below), abs(value - Fraction(float(b)))
    if ea != eb:
        return a if ea < eb else b
    return a if int(a.view(np.uint32)) % 2 == 0 else b


def _rounded(value, dtype):
    return _nearest_f32(Fraction(value)) if dtype == np.float32 else float(value)


def _bits(array):
    array = np.asarray(array)
    return array.view(np.uint32 if array.dtype == np.float32 else np.uint64)


def _slices(shape, dims):
    """For each slice over ``dims``, the indices of its elements."""
    kept = [d for d in range(len(shape)) if d not in dims]
    groups = {}
    for index in np.ndindex(*shape):
        key = tuple(index[d] for d in kept)
        groups.setdefault(key, []).append(index)
    return groups


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "dims,keepdim", [((1,), False), ((0, 2), True), ((0, 1, 2), False)]
)
def test_logsumexp_gradient_is_the_nearest_float(dtype, dims, keepdim):
    rng = np.random.default_rng(len(dims) * 10 + keepdim)
    x = (rng.standard_normal((3, 4, 5)) * 4).astype(dtype)
    xt = mt.Tensor(x, requires_grad=True)
    out = xt.logsumexp(dim=list(dims), keepdim=keepdim)
    g = rng.standard_normal(out.shape).astype(dtype)
    (out * mt.Tensor(g)).sum().backward()
    want = np.empty_like(x)
    flat_g = g.reshape(-1)
    with localcontext() as context:
        context.prec = 60
        for k, (_, members) in enumerate(sorted(_slices(x.shape, dims).items())):
            terms = [Decimal(float(x[i])).exp() for i in members]
            total = sum(terms)
            gk = Decimal(float(flat_g[k]))
            for i, term in zip(members, terms):
                want[i] = _rounded(gk * term / total, dtype)
    np.testing.assert_array_equal(_bits(xt.grad.numpy()), _bits(want))


def test_logsumexp_gradient_over_slices_of_infinities():
    # A slice of `-inf` throughout has nothing to share, and the `+inf`s of a
    # slice share all of it.
    x = np.array([[-np.inf, -np.inf, -np.inf], [np.inf, 1.0, np.inf]])
    xt = mt.Tensor(x, requires_grad=True)
    (xt.logsumexp(dim=1) * mt.Tensor(np.array([3.0, 2.0]))).sum().backward()
    np.testing.assert_array_equal(xt.grad.numpy(), [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dims", [(1,), (0, 2), None])
def test_prod_gradient_is_the_nearest_float(dtype, dims):
    rng = np.random.default_rng(7 if dims is None else len(dims))
    x = (rng.standard_normal((3, 4, 2)) * np.exp(rng.uniform(-2, 2, (3, 4, 2)))).astype(
        dtype
    )
    xt = mt.Tensor(x, requires_grad=True)
    out = xt.prod() if dims is None else xt.prod(dim=list(dims))
    g = rng.standard_normal(out.shape).astype(dtype)
    (out * mt.Tensor(g)).sum().backward()
    want = np.empty_like(x)
    flat_g = np.atleast_1d(g).reshape(-1)
    groups = _slices(x.shape, range(3) if dims is None else dims)
    for k, (_, members) in enumerate(sorted(groups.items())):
        for i in members:
            product = Fraction(float(flat_g[k]))
            for j in members:
                if j != i:
                    product *= Fraction(float(x[j]))
            want[i] = _rounded(product, dtype)
    np.testing.assert_array_equal(_bits(xt.grad.numpy()), _bits(want))


def test_nanprod_gradient_takes_the_nan_as_one():
    x = np.array([2.0, np.nan, 3.0, 0.1], dtype=np.float32)
    xt = mt.Tensor(x, requires_grad=True)
    (xt.nanprod() * mt.Tensor(np.float32(1.7))).sum().backward()
    others = [Fraction(float(v)) if not np.isnan(v) else Fraction(1) for v in x]
    want = []
    for i in range(4):
        p = Fraction(float(np.float32(1.7)))
        for j in range(4):
            if j != i:
                p *= others[j]
        want.append(_nearest_f32(p) if i != 1 else np.float32(0.0))
    got = xt.grad.numpy()
    np.testing.assert_array_equal(
        _bits(got[[0, 2, 3]]), _bits(np.array(want, dtype=np.float32)[[0, 2, 3]])
    )
