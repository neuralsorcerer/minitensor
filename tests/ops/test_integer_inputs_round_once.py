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
