# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""An int32 input's float32 results, each the float nearest its exact value.

An int32 argument widens to float64, where it is exact -- float32 would round
it past 2^24 -- and the float64 result was then cast to float32. That rounds
twice: where the float64 lands exactly halfway between two float32s, having
rounded onto that point from one side, the cast takes the even neighbour,
which need not be the nearer. Of the seven int32s whose sine or cosine has a
float64 on a float32 halfway point, three came out a float32 ulp out. Those
points are now settled from the exact value.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

# `(name, n, bits)`: the float32 nearest `name(n)`, from 100-digit arithmetic,
# for each int32 `n` whose float64 `name(n)` lies exactly halfway between two
# float32s.
_HALFWAY = [
    ("sin", 128848729, 0x3F3C36AC),
    ("cos", 557974658, 0x3F6E70D1),
    ("cos", 1125336878, 0x3E2ECB86),
    ("cos", 1444641019, 0x3EFE9DEA),
    ("sin", 1495899232, 0x3F456CEF),
    ("sin", 1579401154, 0xBF7A21AA),
    ("sin", 1971923520, 0xBF1FA5BF),
]

_NAMES = [
    "exp",
    "expm1",
    "exp2",
    "log",
    "log1p",
    "log2",
    "log10",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "asinh",
    "acosh",
    "atanh",
    "tanh",
    "sigmoid",
    "erf",
    "erfc",
    "erfinv",
    "erfcx",
    "cbrt",
    "sinc",
    "i0",
    "i1",
    "i0e",
    "i1e",
    "silu",
    "mish",
    "tanhshrink",
    "logsigmoid",
]


@pytest.mark.parametrize("name, n, bits", _HALFWAY)
def test_halfway_points_are_settled_from_the_exact_value(name, n, bits):
    got = getattr(mt, name)(mt.Tensor(np.array([n], dtype=np.int32), dtype="int32"))
    assert got.dtype == "float32"
    assert int(got.numpy().view(np.uint32)[0]) == bits


@pytest.mark.parametrize("name", _NAMES)
def test_agrees_with_float32_where_the_integers_are_float32s(name):
    # Up to 2^24 every int32 is a float32, and both paths round the same exact
    # value once.
    n = np.concatenate([np.arange(-2000, 2000), np.arange(-(2**24), 2**24, 40961)])
    n = n.astype(np.int32)
    got = getattr(mt, name)(mt.Tensor(n, dtype="int32"))
    want = getattr(mt, name)(mt.Tensor(n.astype(np.float32), dtype="float32"))
    assert got.dtype == "float32"
    a, b = got.numpy(), want.numpy()
    same = (a.view(np.uint32) == b.view(np.uint32)) | (np.isnan(a) & np.isnan(b))
    assert same.all(), [
        (int(k), x, y) for k, x, y in zip(n[~same], a[~same], b[~same])
    ][:5]


def test_parameterized_activations_settle_their_halfway_points_too():
    n = np.arange(-300, 300, dtype=np.int32)
    for op in (
        lambda t: mt.softplus(t, 2.0, 20.0),
        lambda t: mt.gelu(t),
        lambda t: mt.elu(t, 0.5),
        lambda t: mt.selu(t),
    ):
        got = op(mt.Tensor(n, dtype="int32"))
        want = op(mt.Tensor(n.astype(np.float32), dtype="float32"))
        a, b = got.numpy(), want.numpy()
        assert got.dtype == "float32"
        assert all(
            (x == y and math.copysign(1, x) == math.copysign(1, y))
            or (x != x and y != y)
            for x, y in zip(a.tolist(), b.tolist())
        )


# int32 arguments whose float64 result lies exactly halfway between two
# float32s, and the float32 the exact value rounds to: 1/n above or below
# the tie, and `0.01 n`, whose float64 product lands on the tie from the far
# side.
_TIES = [
    ("reciprocal", 846731599, 0x30A25129),
    ("reciprocal", 939524103, 0x30924925),
    ("reciprocal", 1614112203, 0x302A4BF1),
    ("reciprocal", 1879048206, 0x30124925),
    ("leaky_relu", -419430425, 0xCA800001),
    ("leaky_relu", -419430525, 0xCA800003),
    ("softsign", 33554431, 0x3F800000),
]


@pytest.mark.parametrize("name,n,bits", _TIES)
def test_int32_ties_round_to_the_side_of_the_exact_value(name, n, bits):
    got = getattr(mt, name)(mt.Tensor(np.array([n], dtype=np.int32), dtype="int32"))
    assert got.dtype == "float32"
    assert int(got.numpy().view(np.uint32)[0]) == bits


def _nearest_f32(value):
    """The float32 nearest a fraction, a tie to the even one."""
    a = np.float32(float(value))
    below = Fraction(float(a))
    toward = np.float32(np.inf) if value > below else np.float32(-np.inf)
    b = np.nextafter(a, toward)
    ea, eb = abs(value - below), abs(value - Fraction(float(b)))
    if ea != eb:
        return a if ea < eb else b
    return a if int(a.view(np.uint32)) % 2 == 0 else b


def test_float32_leaky_relu_takes_its_slope_exactly():
    rng = np.random.default_rng(3)
    x = (-np.abs(rng.standard_normal(4000)) * 10.0 ** rng.uniform(-3, 3, 4000)).astype(
        np.float32
    )
    x = np.concatenate([x, np.array([-419430425.0, -1e-40, -3.0], dtype=np.float32)])
    for slope in (0.01, 0.3, 0.2):
        t = mt.Tensor(x, dtype="float32", requires_grad=True)
        out = mt.leaky_relu(t, slope)
        g = np.full(len(x), -1.7, dtype=np.float32)
        out.backward(mt.Tensor(g, dtype="float32"))
        got, grad = out.detach().numpy(), t.grad.numpy()
        for v, value, d in zip(x, got, grad):
            want = _nearest_f32(Fraction(float(v)) * Fraction(slope))
            assert value.view(np.uint32) == want.view(np.uint32), (float(v), slope)
            want = _nearest_f32(Fraction(float(np.float32(-1.7))) * Fraction(slope))
            assert d.view(np.uint32) == want.view(np.uint32), (float(v), slope)
