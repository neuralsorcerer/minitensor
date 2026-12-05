# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float32 kernels at inputs whose exact value lies on or beside a float32
halfway point.

The float32 kernels compute in float64 and narrow the result. Where the
exact value lies within the float64 computation's error of a halfway point
between two float32 values, the float64 may land on the other side of it, or
on the halfway point itself, and narrowing then rounds the wrong way -- even
from the float64 nearest the exact value. Every input here lies within about
one float64 ulp of such a point; each result must still be the float32
nearest the exact value.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F


def _nearest32(value) -> float:
    """The float32 nearest `value`, ties to even, subnormals included."""

    value = Fraction(value)
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude == 0:
        return sign * 0.0
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 23, -149)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 128 else float(rounded))


def _sigmoid(d: Decimal) -> Decimal:
    return 1 / (1 + (-d).exp())


def _tanh(d: Decimal) -> Decimal:
    e = (2 * d).exp()
    return (e - 1) / (e + 1)


def _exp2(d: Decimal):
    # A whole power of two is exact; a decimal approximation of it could
    # round either way where it is a halfway point (`2^-150`).
    if d == d.to_integral_value():
        return Fraction(2) ** int(d)
    return (d * Decimal(2).ln()).exp()


_EXACT = {
    "sigmoid": _sigmoid,
    "silu": lambda d: d * _sigmoid(d),
    "mish": lambda d: d * _tanh((1 + d.exp()).ln()),
    "log": lambda d: d.ln(),
    "log10": lambda d: d.log10(),
    "log1p": lambda d: (1 + d).ln(),
    "exp2": _exp2,
    "sinh": lambda d: (d.exp() - (-d).exp()) / 2,
    "cosh": lambda d: (d.exp() + (-d).exp()) / 2,
    "asinh": lambda d: (abs(d) + (d * d + 1).sqrt()).ln().copy_sign(d),
    "acosh": lambda d: (d + (d * d - 1).sqrt()).ln(),
    "softplus": lambda d: (1 + d.exp()).ln(),
    "logsigmoid": lambda d: -(1 + (-d).exp()).ln(),
}

_OURS = {
    "sigmoid": lambda t: t.sigmoid(),
    "silu": F.silu,
    "mish": F.mish,
    "log": lambda t: t.log(),
    "log10": lambda t: t.log10(),
    "log1p": lambda t: t.log1p(),
    "exp2": lambda t: t.exp2(),
    "sinh": lambda t: t.sinh(),
    "cosh": lambda t: t.cosh(),
    "asinh": lambda t: t.asinh(),
    "acosh": lambda t: t.acosh(),
    "softplus": F.softplus,
    "logsigmoid": F.logsigmoid,
}

# float32 bit patterns. The first four sigmoid inputs, mish's and the first
# two log10 inputs lie about one float64 ulp from a float32 halfway point; the
# rest lie closer still, or exactly on one (`exp2(-150) = 2^-150`, half the
# least subnormal), or a vanishing amount past one: `silu(x) = x / 2 + x^2 / 4
# - ...`, and below `2^-125` `x / 2` is a halfway point wherever `x` is an odd
# multiple of the least subnormal.
_HARD = {
    "sigmoid": [0xB76B0000, 0xB7730000, 0xB7770000, 0xB7818000, 0x34000000, 0x34C00000],
    "silu": [0x00000001, 0x00000003, 0x00000005, 0x8000007F, 0x8000047B, 0x00ABCDEF],
    "mish": [0xB3A00000],
    "log": [0x41178FEB, 0x4C5D65A5, 0x4D604EBE],
    "log10": [0x0A4D4CE8, 0x2F149212, 0x45BDEDC8, 0x610567E4, 0x62A6C1DD],
    "log1p": [0x35400003, 0x3710001B, 0x3EFD81AD],
    "exp2": [0x3B429D37, 0xB52D1F9A, 0xBCF3A937, 0xC3160000],
    "sinh": [0x3A1285FF, 0xBA1285FF],
    "cosh": [0x3A6F7750, 0xBA6F7750],
    "asinh": [0x4BDD65A5, 0x4CE04EBE, 0x655890D3, 0xCBDD65A5],
    "acosh": [0x4BDD65A5, 0x4CE04EBE, 0x655890D3],
    "softplus": [0x39EA41D0],
    "logsigmoid": [0xB9EA41D0],
}


def _same(got: float, want: float) -> bool:
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


@pytest.mark.parametrize("name", sorted(_HARD))
def test_each_is_the_float32_nearest_the_exact_value(name):
    x = np.array(_HARD[name], dtype=np.uint32).view(np.float32)
    got = _OURS[name](mt.Tensor(x, dtype="float32")).numpy()
    for bits, a, g in zip(_HARD[name], x, got):
        with localcontext() as context:
            context.prec = 80
            want = _nearest32(_EXACT[name](Decimal(float(a))))
        assert _same(float(g), want), (name, hex(bits), float(g), want)


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_rounds_its_subnormal_halfway_points_up(approximate):
    # `gelu(x) = x / 2 + x^2 / sqrt(2 pi) + ...` either way: where `x / 2` is
    # halfway between two subnormals, the value lies a vanishing amount above
    # it, so any positive `x^2` term that small rounds the same way.
    units = np.array([1, 3, 5, 7, 255, -1, -3, -5, -255], dtype=np.int64)
    x = (units * 2.0**-149).astype(np.float32)
    got = F.gelu(mt.Tensor(x, dtype="float32"), approximate=approximate).numpy()
    for a, g in zip(x, got):
        f = Fraction(float(a))
        want = _nearest32(f / 2 + f * f / 4)
        assert _same(float(g), want), (float(a), float(g), want)
