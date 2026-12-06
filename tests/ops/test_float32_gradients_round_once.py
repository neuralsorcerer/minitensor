# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float32 gradients at inputs whose exact `g f'(x)` lies on or beside a
float32 halfway point.

A float32 gradient is formed in float64 and narrowed. Where the exact product
lies within the float64's error of a halfway point between two float32
values, or the float64 -- even the float64 nearest the exact product -- lands
on the halfway point itself, narrowing alone may round the wrong way. Every
input here did so before these gradients took the exact product's float32
beside a halfway point; each must now be the float32 nearest the exact
product.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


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


def _same(got: float, want: float) -> bool:
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _f32(bits: int) -> float:
    return float(np.array([bits], dtype=np.uint32).view(np.float32)[0])


def _pi() -> Decimal:
    """`pi` to the context's precision, by its arcsine series."""

    with localcontext() as context:
        context.prec += 4
        lasts, t, s, n, na, d, da = 0, Decimal(3), Decimal(3), 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
    return +s


def _series(r: Decimal, first: Decimal, step: int) -> Decimal:
    """`sin(r)` from `first = r, step = 1`, `cos(r)` from `1, 0`."""

    term = total = first
    square = r * r
    n = 0
    limit = Decimal(10) ** -(getcontext().prec + 2)
    while True:
        n += 1
        term = -term * square / ((2 * n + step - 1) * (2 * n + step))
        total += term
        if abs(term) <= limit:
            return total


def _sine_cosine(x: float) -> tuple[Fraction, Fraction]:
    with localcontext() as context:
        context.prec = 80 + max(0, math.frexp(x)[1]) * 31 // 100
        half = _pi() / 2
        d = Decimal(x)
        k = (d / half).to_integral_value()
        r = d - k * half
        s, c = _series(r, r, 1), _series(r, Decimal(1), 0)
        sine, cosine = [(s, c), (c, -s), (-s, -c), (-c, s)][int(k % 4)]
        return Fraction(sine), Fraction(cosine)


def _exp_parts(x: float) -> tuple[Fraction, Fraction]:
    """`(e^x - e^-x) / 2` and `(e^x + e^-x) / 2`."""

    with localcontext() as context:
        context.prec = 120
        e = Decimal(x).exp()
        return Fraction((e - 1 / e) / 2), Fraction((e + 1 / e) / 2)


def _tanh(x: float) -> Fraction:
    sinh, cosh = _exp_parts(x)
    return sinh / cosh


# The slope of each function at `x`, exactly or to far more digits than a
# float32 needs.
_SLOPES = {
    "log1p": lambda x: 1 / (1 + Fraction(x)),
    "sin": lambda x: _sine_cosine(x)[1],
    "cos": lambda x: -_sine_cosine(x)[0],
    "tan": lambda x: 1 / _sine_cosine(x)[1] ** 2,
    "cosh": lambda x: _exp_parts(x)[0],
    "tanhshrink": lambda x: _tanh(x) ** 2,
    "softsign": lambda x: 1 / (1 + abs(Fraction(x))) ** 2,
}

_OPS = {
    "log1p": lambda t: t.log1p(),
    "sin": lambda t: t.sin(),
    "cos": lambda t: t.cos(),
    "tan": lambda t: t.tan(),
    "cosh": lambda t: t.cosh(),
    "tanhshrink": lambda t: t.tanhshrink(),
    "softsign": lambda t: t.softsign(),
}

# float32 bit patterns, each one at which `g = 1` times the float64 slope,
# narrowed, rounded the other way from the exact slope: `log1p`'s `1 / (1 +
# x)` landing on a halfway point; `sin`, `cos` and `tan` far out, where the
# float64 cosine and sine are an ulp out; `cosh`'s `sinh` near zero; and
# `tanhshrink`'s `tanh(x)^2` at tiny `x`, where the float64 square is `x^2`
# exactly -- a halfway point wherever `x` is `2^k (1 + m 2^-12)` -- and the
# slope lies just below it.
_HARD = {
    "log1p": [0x39F348E3],
    "sin": [0x5F18B878, 0x6115CB11, 0xDF18B878, 0xE115CB11],
    "cos": [0x46199998, 0xC6199998],
    "tan": [0x68E6128D, 0x73DFDB2B, 0x7EF38A80, 0xE8E6128D],
    "cosh": [0x3A1285FF, 0xBA1285FF],
    "tanhshrink": [0x24800800, 0x24801800, 0x24802800, 0x24803800, 0x24804800],
    "softsign": [0x383192E3, 0x3B16AEE2, 0xB83192E3, 0xBB16AEE2],
}


def _gradients(name: str, x: np.ndarray, g: np.ndarray) -> np.ndarray:
    t = mt.Tensor(x, dtype="float32", requires_grad=True)
    _OPS[name](t).backward(mt.Tensor(g, dtype="float32"))
    return t.grad.numpy()


@pytest.mark.parametrize("name", sorted(_HARD))
def test_each_gradient_is_the_float32_nearest_the_exact_product(name):
    x = np.array(_HARD[name], dtype=np.uint32).view(np.float32)
    got = _gradients(name, x, np.ones(len(x), dtype=np.float32))
    for bits, a, v in zip(_HARD[name], x, got):
        want = _nearest32(_SLOPES[name](float(a)))
        assert _same(float(v), want), (name, hex(bits), float(v), want)


@pytest.mark.parametrize("name", sorted(_HARD))
def test_gradients_at_ordinary_points_are_the_nearest_float32s(name):
    rng = np.random.default_rng(sorted(_HARD).index(name))
    bound = 0.99 if name in ("log1p",) else 4.0
    x = rng.uniform(-bound, bound, 64).astype(np.float32)
    g = rng.uniform(-3.0, 3.0, 64).astype(np.float32)
    got = _gradients(name, x, g)
    for a, w, v in zip(x, g, got):
        want = _nearest32(Fraction(float(w)) * _SLOPES[name](float(a)))
        assert _same(float(v), want), (name, float(a), float(w), float(v), want)


def test_softsign_value_is_the_float32_nearest_the_exact_quotient():
    # The one positive float32 whose float64 `x / (1 + |x|)`, narrowed,
    # rounds the other way from the exact quotient, and its negative.
    x = np.array([0x3C0B8116, 0xBC0B8116], dtype=np.uint32).view(np.float32)
    got = mt.Tensor(x, dtype="float32").softsign().numpy()
    for a, v in zip(x, got):
        f = Fraction(float(a))
        assert _same(float(v), _nearest32(f / (1 + abs(f)))), (float(a), float(v))


def _nearest64(value: Fraction) -> float:
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude == 0:
        return sign * 0.0
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 52, -1074)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 1024 else float(rounded))


def test_float64_softsign_gradient_is_the_nearest_float():
    rng = np.random.default_rng(11)
    x = np.concatenate(
        [
            rng.uniform(-8.0, 8.0, 200),
            rng.standard_normal(50) * 1e-9,
            [0.0, -0.0, 1e-300, 5e-324, 1e150, -1e200, 1.7976931348623157e308],
        ]
    )
    g = np.concatenate([rng.uniform(-3.0, 3.0, len(x) - 3), [1e300, -5e-324, 3.0]])
    t = mt.Tensor(x, dtype="float64", requires_grad=True)
    t.softsign().backward(mt.Tensor(g, dtype="float64"))
    for a, w, v in zip(x, g, t.grad.numpy()):
        want = _nearest64(Fraction(float(w)) / (1 + abs(Fraction(float(a)))) ** 2)
        assert _same(float(v), want), (float(a), float(w), float(v), want)


def test_softsign_gradient_edges():
    x = np.array([np.inf, -np.inf, np.nan, 0.0, 1.0], dtype=np.float64)
    for dtype in ["float32", "float64"]:
        t = mt.Tensor(x, dtype=dtype, requires_grad=True)
        g = np.array([2.0, -2.0, 1.0, np.inf, 0.0])
        t.softsign().backward(mt.Tensor(g, dtype=dtype))
        got = t.grad.numpy()
        # The slope's limit at either infinity is zero; NaN stays NaN; at
        # zero the slope is one, so an infinite `g` stays infinite.
        assert _same(float(got[0]), 0.0) and _same(float(got[1]), -0.0)
        assert math.isnan(got[2]) and got[3] == math.inf and _same(float(got[4]), 0.0)


def test_pow_base_gradient_beside_a_halfway_point():
    # `g e b^(e - 1)` for `e = 3`: the float64 nearest the exact product lies
    # exactly on a float32 halfway point, and the product just beyond it.
    b, g = _f32(0x3FA3678F), _f32(0xBFE3CD8D)
    base = mt.Tensor(
        np.array([b], dtype=np.float32), dtype="float32", requires_grad=True
    )
    exponent = mt.Tensor(np.array([3.0], dtype=np.float32), dtype="float32")
    (base**exponent).backward(
        mt.Tensor(np.array([g], dtype=np.float32), dtype="float32")
    )
    want = _nearest32(Fraction(g) * 3 * Fraction(b) ** 2)
    assert _same(float(base.grad.numpy()[0]), want)


def test_atan2_gradient_beside_a_halfway_point():
    # `g x / (x^2 + y^2)`, the slope in `y`: as for `pow` above.
    y, x, g = _f32(0x3FCDC7D2), _f32(0x40E87AB3), _f32(0x3FC7D22B)
    ty = mt.Tensor(np.array([y], dtype=np.float32), dtype="float32", requires_grad=True)
    tx = mt.Tensor(np.array([x], dtype=np.float32), dtype="float32", requires_grad=True)
    mt.atan2(ty, tx).backward(
        mt.Tensor(np.array([g], dtype=np.float32), dtype="float32")
    )
    fx, fy = Fraction(x), Fraction(y)
    assert _same(
        float(ty.grad.numpy()[0]), _nearest32(Fraction(g) * fx / (fx * fx + fy * fy))
    )
    assert _same(
        float(tx.grad.numpy()[0]), _nearest32(-Fraction(g) * fy / (fx * fx + fy * fy))
    )
