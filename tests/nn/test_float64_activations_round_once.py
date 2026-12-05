# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""The float64 activations, against exact values.

Through the platform's `tanh` and float64 formulas, a quarter of `tanh`'s
values and four in ten of `sigmoid`'s and `silu`'s were an ulp or two from
the float nearest the exact one, a third of `mish`'s and half of `selu`'s up
to three, and `tanhshrink` up to eleven. Each is now that float, out to the
subnormals and the ends where it is a limit or `x` itself.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F


def _nearest(value) -> float:
    """The float64 nearest `value`, ties to even, subnormals included."""

    value = Fraction(value)
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 52, -1074)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 1024 else float(rounded))


def _expm1(y: Decimal) -> Decimal:
    """`e^y - 1`, by its series below one in size, where the subtraction
    would cancel the digits kept."""

    if abs(y) >= 1:
        return y.exp() - 1
    term = total = y
    n = 1
    while term != 0 and abs(term) > abs(total) * Decimal(10) ** -90:
        n += 1
        term = term * y / n
        total += term
    return total


def _tanh_of(d: Decimal) -> Fraction:
    e = Fraction(_expm1(2 * d))
    return e / (e + 2)


def _tanh(x: float) -> Fraction:
    return _tanh_of(Decimal(x))


def _sigmoid(x: float) -> Fraction:
    # `(1 + tanh(x / 2)) / 2` near zero, exactly in fractions, so that what
    # a small `x` moves it by is not rounded away beside a half.
    d = Decimal(x)
    if abs(x) < 1:
        return (1 + _tanh_of(d / 2)) / 2
    return Fraction(1 / (1 + (-d).exp()))


def _silu(x: float) -> Fraction:
    return Fraction(x) * _sigmoid(x)


def _log1p(z: Decimal) -> Decimal:
    """`log(1 + z)`, by its series where `z` is small enough that `1 + z`
    would round its digits away."""

    if abs(z) >= Decimal(10) ** -20:
        return (1 + z).ln()
    term, total, n = z, z, 1
    while term != 0 and abs(term) > abs(total) * Decimal(10) ** -90:
        n += 1
        term = -term * z * (n - 1) / n
        total += term
    return total


def _softplus(x: float, beta: float = 1.0, threshold: float = math.inf) -> Fraction:
    if beta * x > threshold:
        return Fraction(x)
    s = Decimal(beta) * Decimal(x)
    if s > 0:
        value = s + _log1p((-s).exp())
    else:
        value = _log1p(s.exp())
    return Fraction(value) / Fraction(beta)


def _logsigmoid(x: float) -> Fraction:
    return -_softplus(-x, 1.0, float("inf"))


# SELU's constants, to the digits that define them.
_SELU = (
    Fraction(Decimal("1.0507009873554804934193349852946")),
    Fraction(Decimal("1.6732632423543772848170429916717")),
)


def _elu(x: float, alpha: float = 1.0, scale: float = 1.0) -> Fraction:
    if x > 0:
        return Fraction(scale) * Fraction(x)
    return Fraction(scale) * Fraction(alpha) * Fraction(_expm1(Decimal(x)))


def _mish(x: float) -> Fraction:
    w = Fraction(Decimal(x).exp())
    n = w * (w + 2)
    return Fraction(x) * n / (n + 2)


def _tanhshrink(x: float) -> Fraction:
    if abs(x) > 400:
        # `x - 1 + 2 / (e^2x + 1)`: a positive part far below any gap, which
        # breaks a tie at `x - 1` upwards.
        sign = 1 if x > 0 else -1
        return sign * (Fraction(abs(x)) - 1 + Fraction(1, 10**400))
    if abs(x) < 1e-5:
        # The series, exactly: the subtraction would leave the terms' error.
        t = Fraction(x)
        return t**3 / 3 - 2 * t**5 / 15 + 17 * t**7 / 315 - 62 * t**9 / 2835
    return Fraction(x) - _tanh(x)


_EXACT = {
    "sigmoid": _sigmoid,
    "tanh": _tanh,
    "silu": _silu,
    "softplus": _softplus,
    "softplus_half": lambda x: _softplus(x, 0.5, 10.0),
    "softplus_three": lambda x: _softplus(x, 3.0, 20.0),
    "logsigmoid": _logsigmoid,
    "elu": _elu,
    "elu_third": lambda x: _elu(x, 0.3),
    "selu": lambda x: _elu(x, _SELU[1], _SELU[0]),
    "mish": _mish,
    "tanhshrink": _tanhshrink,
}
_OURS = {
    "sigmoid": lambda t: t.sigmoid(),
    "tanh": lambda t: t.tanh(),
    "silu": F.silu,
    "softplus": F.softplus,
    "softplus_half": lambda t: F.softplus(t, beta=0.5, threshold=10.0),
    "softplus_three": lambda t: F.softplus(t, beta=3.0, threshold=20.0),
    "logsigmoid": F.logsigmoid,
    "elu": F.elu,
    "elu_third": lambda t: F.elu(t, alpha=0.3),
    "selu": F.selu,
    "mish": F.mish,
    "tanhshrink": F.tanhshrink,
}
_ALL = list(_EXACT)


def _sech_squared(x: float) -> Fraction:
    # `4v / (1 + v)^2` for `v = e^-2|x|`, which does not cancel as `1 - tanh^2`.
    v = Fraction((-2 * abs(Decimal(x))).exp())
    return 4 * v / (1 + v) ** 2


def _softplus_slope(x: float, beta: float = 1.0, threshold: float = math.inf):
    if beta * x > threshold:
        return Fraction(1)
    s = Decimal(beta) * Decimal(x)
    return Fraction(1 / (1 + (-s).exp()))


def _elu_slope(x: float, alpha=1.0, scale=1.0) -> Fraction:
    if x > 0:
        return Fraction(scale)
    return Fraction(scale) * Fraction(alpha) * Fraction(Decimal(x).exp())


def _mish_slope(x: float) -> Fraction:
    w = Fraction(Decimal(x).exp())
    t = Fraction(x)
    top = w**4 + 4 * w**3 + (6 + 4 * t) * w**2 + (4 + 4 * t) * w
    return top / (w**2 + 2 * w + 2) ** 2


# Each activation's slope, exactly.
_SLOPE = {
    "sigmoid": lambda x: _sigmoid(x) * _sigmoid(-x),
    "tanh": _sech_squared,
    "silu": lambda x: _sigmoid(x) * (1 + Fraction(x) * _sigmoid(-x)),
    "softplus": _softplus_slope,
    "softplus_half": lambda x: _softplus_slope(x, 0.5, 10.0),
    "softplus_three": lambda x: _softplus_slope(x, 3.0, 20.0),
    "logsigmoid": lambda x: _sigmoid(-x),
    "elu": _elu_slope,
    "elu_third": lambda x: _elu_slope(x, 0.3),
    "selu": lambda x: _elu_slope(x, _SELU[1], _SELU[0]),
    "mish": _mish_slope,
    "tanhshrink": lambda x: _tanh(x) ** 2,
}


def _check(name: str, values) -> None:
    x = np.asarray(values, dtype=np.float64)
    got = _OURS[name](mt.Tensor(x, dtype="float64")).numpy()
    with localcontext() as context:
        context.prec = 80
        want = [_nearest(_EXACT[name](float(a))) for a in x]
    for a, g, w in zip(x, got, want):
        assert g == w and math.copysign(1, g) == math.copysign(1, w), (name, a, g, w)


@pytest.mark.parametrize("name", _ALL)
def test_random_values_are_the_nearest_floats(name):
    rng = np.random.default_rng(len(name))
    _check(name, rng.uniform(-40, 40, 3000))
    _check(name, rng.standard_normal(2000) * 3)


@pytest.mark.parametrize("name", _ALL)
def test_small_values(name):
    rng = np.random.default_rng(7)
    _check(name, rng.choice([-1.0, 1.0], 400) * 2.0 ** rng.uniform(-60, -1, 400))
    _check(name, [2.0**-27, -(2.0**-27), 2.0**-28, 1e-300, -1e-300, 5e-324, -5e-324])


def test_sigmoid_and_silu_into_the_subnormals():
    rng = np.random.default_rng(11)
    tail = rng.uniform(-765, -690, 600)
    for name in ["sigmoid", "silu", "mish", "softplus", "elu_third", "selu"]:
        _check(name, tail)
    _check("sigmoid", [-708.0, -708.5, -744.0, -745.0, -745.1, -745.2, -746.0])
    _check("silu", [-700.0, -740.0, -745.0, -750.0, -752.0, -755.0, -760.0])
    _check("logsigmoid", rng.uniform(690, 760, 300))
    _check("softplus_half", rng.uniform(-1500, -1380, 200))


@pytest.mark.parametrize(
    "name,points",
    [
        ("sigmoid", [37.4, 37.43, 37.5, 38.0, 700.0, -36.7, -37.5]),
        ("tanh", [19.0, 19.06, 19.07, 19.5, 30.0, -19.06, -19.5]),
        ("silu", [38.0, 38.12, 38.2, 39.0, 600.0, -38.0, -39.0]),
        ("softplus", [19.9, 20.0, 20.1, -36.0, -700.0, -709.0, -2980.0, -3000.0]),
        ("softplus_three", [6.6, 6.67, 6.7, 236.0, 237.0, -240.0, -993.0]),
        ("logsigmoid", [-36.0, -708.9, -709.0, -800.0, 36.0, 745.0, 745.3]),
        ("elu", [-36.0, -37.5, -708.0, -709.5, -800.0, 1e300]),
        ("selu", [-36.0, -37.5, -708.0, -709.5, -800.0, 1e300, 1.0]),
        ("mish", [19.0, 19.9, 20.0, -700.0, -760.0, -36.0]),
        ("tanhshrink", [19.0, 19.5, 2.0**53, 2.0**53 + 2, 2.0**54, -19.5, 1e-110]),
    ],
)
def test_where_the_value_meets_its_limit(name, points):
    _check(name, points)


def test_ends_and_signed_zeros():
    x = mt.Tensor([math.inf, -math.inf, math.nan, 0.0, -0.0], dtype="float64")
    s = x.sigmoid().numpy()
    assert s[0] == 1.0 and s[1] == 0.0 and math.isnan(s[2]) and s[3] == s[4] == 0.5
    t = x.tanh().numpy()
    assert t[0] == 1.0 and t[1] == -1.0 and math.isnan(t[2])
    assert math.copysign(1, t[3]) == 1 and math.copysign(1, t[4]) == -1
    u = F.silu(x).numpy()
    assert u[0] == math.inf and u[1] == 0.0 and math.copysign(1, u[1]) == -1
    assert math.isnan(u[2])
    assert math.copysign(1, u[3]) == 1 and math.copysign(1, u[4]) == -1


@pytest.mark.parametrize("name", _ALL)
def test_gradients_are_the_nearest_floats(name):
    # `g f'(x)` rounded once: the slope rounded and then its product left a
    # third to two thirds of them an ulp or so off. About the zeros of
    # `silu`'s and `mish`'s slopes too, where their terms cancel.
    rng = np.random.default_rng(len(name) + 100)
    near = np.array([-1.2784645427610738, -1.1923685239318882, -1.5, -1.0])
    near = (near[:, None] + np.arange(-8, 9) * 2.0**-52).ravel()
    x = np.concatenate(
        [
            rng.uniform(-40, 40, 500),
            rng.standard_normal(300) * 3,
            near,
            [1e-300, -1e-300, 5e-324, -710.0, 710.0, -750.0, 30.0, -30.0],
        ]
    )
    g = rng.standard_normal(x.size) * np.exp(rng.uniform(-20, 20, x.size))
    X = mt.Tensor(x, dtype="float64", requires_grad=True)
    _OURS[name](X).backward(mt.Tensor(g, dtype="float64"))
    got = X.grad.numpy()
    with localcontext() as context:
        context.prec = 80
        exact = [Fraction(float(b)) * _SLOPE[name](float(a)) for a, b in zip(x, g)]
    for a, b, h, e in zip(x, g, got, exact):
        w = _nearest(e)
        assert h == w, (name, a, b, h, w)
        if e != 0:
            assert math.copysign(1, h) == math.copysign(1, w), (name, a, b, h)


@pytest.mark.parametrize("name", ["sigmoid", "tanh", "silu", "mish", "tanhshrink"])
def test_gradients_at_the_ends(name):
    x = mt.Tensor([math.inf, -math.inf, 0.0, 2.0], dtype="float64", requires_grad=True)
    g = mt.Tensor([1.0, 1.0, math.inf, -math.inf], dtype="float64")
    _OURS[name](x).backward(g)
    got = x.grad.numpy()
    limits = {"sigmoid": (0, 0), "tanh": (0, 0), "silu": (1, 0)}
    limits.update({"mish": (1, 0), "tanhshrink": (1, 1)})
    assert (got[0], got[1]) == limits[name]
    # An infinite incoming gradient takes the slope's sign, and is NaN
    # against a slope of exactly zero: `tanhshrink`'s at zero.
    if name == "tanhshrink":
        assert math.isnan(got[2])
    else:
        assert got[2] == math.inf
    # Every slope at 2 is positive.
    assert got[3] == -math.inf
