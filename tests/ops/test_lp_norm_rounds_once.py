# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""p-norms of orders other than 0, 1 and 2, and their gradients, against
exact values.

`norm(x, p)` is `(Σ |x|^p)^(1/p)` and its slope `g sign(x) (|x| / N)^(p - 1)`.
Formed as tensor operations -- each magnitude over the largest, its power,
the sum, the root and the product, each rounded -- two float64 norms in five
were not the float nearest the exact one, and the slopes took the rounded
norm. Each is now the nearest float, float32 and float64 alike.
"""

from __future__ import annotations

import math
import struct
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")
ORDERS = (0.5, 1.5, 3.0, 4.0, 0.3, 7.25)
inf, nan = math.inf, math.nan


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even, signed as `value`."""

    if isinstance(value, float):
        return value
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


def _bits(value: float) -> bytes:
    return struct.pack("<d", value)


def _parts(row, p: float) -> tuple:
    """`log m` and `Σ (|x| / m)^p` for a slice with an entry other than
    zero, all finite, `m` its largest magnitude: `log N` is `log m` and the
    sum's logarithm over `p`, each term in range however large `p`."""

    with localcontext() as context:
        context.prec = 90
        q = Decimal(p)
        logs = [Decimal(abs(v)).ln() for v in row if v != 0.0]
        top = max(logs)
        return top, sum(((q * (log - top)).exp() for log in logs), Decimal(0))


def _norm(row, p: float):
    """A slice's exact p-norm: a Fraction within some 10^-80 of itself, and
    a float where it is NaN, infinite or zero."""

    z = [float(v) for v in row]
    if any(math.isnan(v) for v in z):
        return nan
    if any(math.isinf(v) for v in z):
        return inf
    if all(v == 0.0 for v in z):
        return 0.0
    top, total = _parts(z, p)
    with localcontext() as context:
        context.prec = 90
        return Fraction((top + total.ln() / Decimal(p)).exp())


def _slopes(row, g: float, p: float) -> list:
    """Each exact slope `g sign(x) (|x| / N)^(p - 1)` of a slice, with the
    limits and corners `norm`'s gradient documents."""

    z = [float(v) for v in row]
    if any(math.isnan(v) for v in z):
        return [nan] * len(z)
    if all(v == 0.0 for v in z):
        return [0.0] * len(z)
    if any(math.isinf(v) for v in z):
        out = []
        for v in z:
            signed = -g if v < 0 else g
            if math.isinf(v):
                out.append(nan)
            elif v == 0.0:
                out.append(g * 0.0)
            else:
                out.append(signed * (0.0 if p > 1 else inf))
        return out
    top, total = _parts(z, p)
    out = []
    with localcontext() as context:
        context.prec = 90
        q = Decimal(p)
        # `(p - 1)(log |x| - log N)`, its two parts apart.
        shared = (q - 1) / q * total.ln()
        for v in z:
            if v == 0.0:
                out.append(g * 0.0)
                continue
            power = (q - 1) * (Decimal(abs(v)).ln() - top) - shared
            signed = -g if v < 0 else g
            factor = power.exp()
            # Below every decimal: a zero, signed as the slope.
            out.append(Fraction(signed) * Fraction(factor) if factor else signed * 0.0)
    return out


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return _bits(float(got)) == _bits(want)


def _rows(seed: int, shape=(30, 17)):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape) * 10.0 ** rng.uniform(-3, 3, shape)
    x[rng.random(shape) < 0.05] = 0.0
    return x


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", ORDERS)
def test_values_round_once(dtype, p):
    t = mt.Tensor(_rows(1).tolist(), dtype=dtype)
    rows = t.numpy().astype(np.float64)
    got = t.norm(p, 1).numpy()
    misses = [
        (i, float(g), _nearest(_norm(r, p), dtype))
        for i, (g, r) in enumerate(zip(got, rows))
        if not _same(g, _nearest(_norm(r, p), dtype))
    ]
    assert not misses, misses[:5]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", (0.5, 1.5, 3.0, 7.25))
def test_gradients_round_once(dtype, p):
    x = _rows(2, (12, 9))
    g = np.random.default_rng(3).standard_normal(12) * 10.0
    xt = mt.Tensor(x.tolist(), dtype=dtype, requires_grad=True)
    gt = mt.Tensor(g.tolist(), dtype=dtype)
    (xt.norm(p, 1) * gt).sum().backward()
    got = xt.grad.numpy()
    rows = xt.detach().numpy().astype(np.float64)
    flows = gt.numpy().astype(np.float64)
    misses = []
    for i, (row, flow) in enumerate(zip(rows, flows)):
        for j, want in enumerate(_slopes(row, float(flow), p)):
            want = _nearest(want, dtype)
            if not _same(got[i, j], want):
                misses.append((i, j, float(got[i, j]), want))
    assert not misses, misses[:5]


@pytest.mark.parametrize("dtype", DTYPES)
def test_other_axes_and_several(dtype):
    x = _rows(4, (5, 6, 4))
    t = mt.Tensor(x.tolist(), dtype=dtype)
    v = t.numpy().astype(np.float64)
    for dims, rows in (
        (0, v.transpose(1, 2, 0).reshape(-1, 5)),
        (1, v.transpose(0, 2, 1).reshape(-1, 6)),
        ([0, 2], v.transpose(1, 0, 2).reshape(6, -1)),
    ):
        got = np.ravel(t.norm(3.0, dims).numpy())
        for g, r in zip(got, rows):
            assert _same(g, _nearest(_norm(r, 3.0), dtype)), (dims, g)
    kept = t.norm(0.5, [0, 2], keepdim=True)
    assert kept.shape == (1, 6, 1)
    whole = t.norm(1.5).item()
    assert _same(whole, _nearest(_norm(v.ravel(), 1.5), dtype))


def test_gradient_over_another_axis():
    x = _rows(5, (4, 7))
    xt = mt.Tensor(x.tolist(), dtype="float64", requires_grad=True)
    g = [1.5, -2.0, 0.25, 3.0, -1.0, 7.0, 0.5]
    (xt.norm(4.0, 0) * mt.Tensor(g, dtype="float64")).sum().backward()
    got = xt.grad.numpy()
    for j in range(7):
        for i, want in enumerate(_slopes(x[:, j], g[j], 4.0)):
            assert _same(got[i, j], _nearest(want, "float64")), (i, j)


def test_a_long_slice():
    # Longer than one chunk of the slice's sum and of its slopes.
    x = np.random.default_rng(6).standard_normal(10000)
    xt = mt.Tensor(x.tolist(), dtype="float64", requires_grad=True)
    value = xt.norm(3.0)
    assert _same(value.item(), _nearest(_norm(x, 3.0), "float64"))
    (value * mt.Tensor(1.25, dtype="float64")).sum().backward()
    got = xt.grad.numpy()
    want = _slopes(x, 1.25, 3.0)
    for j in range(0, 10000, 97):
        assert _same(got[j], _nearest(want[j], "float64")), j


@pytest.mark.parametrize("dtype", DTYPES)
def test_norms_and_slopes_on_halfway_points_are_rounded_to_even(dtype):
    # (s, 6s, 8s) has the 3-norm 9s, as 1 + 216 + 512 = 729, and three
    # entries of s have the 0.5-norm 9s; three of magnitude one have the
    # 0.5-norm's slopes 3g. For an odd s and an odd g, 9s and 3g each have a
    # bit more than the dtype holds, and lie halfway between two floats: the
    # even one.
    digits = _FORMATS[dtype][0]
    s, g = 2.0 ** (digits - 3) + 1, 2.0 ** (digits - 1) + 1
    for row, p in (([s, 6 * s, 8 * s], 3.0), ([s] * 3, 0.5)):
        assert mt.Tensor(row, dtype=dtype).norm(p).item() == 9 * s - 1
    xt = mt.Tensor([1.0, -1.0, 1.0], dtype=dtype, requires_grad=True)
    (xt.norm(0.5) * mt.Tensor(g, dtype=dtype)).sum().backward()
    assert xt.grad.tolist() == [3 * g + 1, -(3 * g + 1), 3 * g + 1]


EDGES = [
    # Zeros beside other entries, and a slice of zeros.
    ([0.0, 3.0, 0.0, -4.0], 3.0),
    ([0.0, 1.0, 2.0], 0.5),
    ([0.0, -0.0, 0.0], 3.0),
    # Equal entries: `2 c` and slopes of a quarter, exactly.
    ([1.5] * 8, 3.0),
    # One entry other than zero: the entry itself, and `g sign(x)`.
    ([0.0, -2.5, 0.0], 7.25),
    # Far apart, huge and tiny, the subnormals.
    ([1e300, 1e300, 1e299], 3.0),
    ([5e-324, 1e-320, 2e-310], 3.0),
    ([1.0, 1e-200, 1e-300], 0.3),
    # Large and small orders.
    ([3.0, -3.0, 1.0, 2.999], 100.0),
    ([3.0, -3.0, 1.0], 1e6),
    ([3.0, -3.0, 1.0], 1e300),
    ([1.0, 2.0, 3.0], 1e-3),
    # At the largest float: inside it, and past it.
    ([1e308, 1e308], 1.5),
    ([1e308, 1e308], 1.1),
    # NaN and infinities.
    ([1.0, nan, 2.0], 3.0),
    ([1.0, inf, -2.0, 0.0], 3.0),
    ([1.0, inf, -2.0, 0.0], 0.5),
]


@pytest.mark.parametrize("row,p", EDGES)
def test_edge_slices(row, p):
    xt = mt.Tensor(row, dtype="float64", requires_grad=True)
    value = xt.norm(p)
    assert _same(value.item(), _nearest(_norm(row, p), "float64")), value.item()
    (value * mt.Tensor(-1.75, dtype="float64")).sum().backward()
    got = xt.grad.numpy()
    for j, want in enumerate(_slopes(row, -1.75, p)):
        assert _same(got[j], _nearest(want, "float64")), (j, got[j], want)
