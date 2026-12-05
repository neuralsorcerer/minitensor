# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""float64 `exp`, `expm1`, `exp2`, `log`, `log1p`, `log2`, `log10`, `sinh`,
`cosh`, `asinh`, `acosh` and `atanh`, and their gradients, against exact
values.

Each value is the float nearest the exact one, out to the subnormals, past
the points where a value overflows, and at the inputs where it is exact; each
gradient is the float nearest `g f'(x)`, however far `g` carries the product
from where `f'(x)` itself is a float.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


def _nearest(value) -> float:
    """The float64 nearest `value`, ties to even, subnormals included; a NaN
    or an infinity is itself."""

    if isinstance(value, float) and not math.isfinite(value):
        return value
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


def _exp(x: float) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        return Decimal(x).exp()


def _expm1(x: float):
    if abs(x) < 1e-20:
        f = Fraction(x)
        return f + f * f / 2 + f**3 / 6
    with localcontext() as context:
        context.prec = 120
        return Decimal(x).exp() - 1


def _ln(x: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        return x.ln()


def _log1p(x: float):
    if abs(x) < 1e-20:
        f = Fraction(x)
        return f - f * f / 2 + f**3 / 3
    with localcontext() as context:
        # `1 + x` exactly, its digits all kept.
        context.prec = 800
        whole = 1 + Decimal(x)
    return _ln(whole)


def _log2(x: float) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        return Decimal(x).ln() / Decimal(2).ln()


def _log10(x: float) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        return Decimal(x).log10()


def _exp2(x: float) -> Decimal:
    with localcontext() as context:
        context.prec = 90
        return (Decimal(x) * Decimal(2).ln()).exp()


def _sinh(x: float):
    if abs(x) < 1e-5:
        f = Fraction(x)
        return f + f**3 / 6 + f**5 / 120 + f**7 / 5040
    with localcontext() as context:
        context.prec = 90
        e = Decimal(x).exp()
        return (e - 1 / e) / 2


def _cosh(x: float) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        e = Decimal(x).exp()
        return (e + 1 / e) / 2


def _asinh(x: float):
    if abs(x) < 1e-5:
        f = Fraction(x)
        return f - f**3 / 6 + 3 * f**5 / 40 - 15 * f**7 / 336
    with localcontext() as context:
        context.prec = 90
        m = abs(Decimal(x))
        value = (m + (m * m + 1).sqrt()).ln()
        return value if x > 0 else -value


def _acosh(x: float):
    if not x >= 1:
        return math.nan
    with localcontext() as context:
        context.prec = 90
        d = Decimal(x)
        return (d + ((d - 1) * (d + 1)).sqrt()).ln()


def _atanh(x: float):
    if abs(x) < 1e-5:
        f = Fraction(x)
        return f + f**3 / 3 + f**5 / 5 + f**7 / 7
    if abs(x) >= 1:
        return math.nan if abs(x) > 1 else math.copysign(math.inf, x)
    with localcontext() as context:
        context.prec = 90
        d = Decimal(x)
        return ((1 + d) / (1 - d)).ln() / 2


_EXACT = {
    "exp": _exp,
    "expm1": _expm1,
    "exp2": _exp2,
    "log": lambda x: _ln(Decimal(x)),
    "log1p": _log1p,
    "log2": _log2,
    "log10": _log10,
    "sinh": _sinh,
    "cosh": _cosh,
    "asinh": _asinh,
    "acosh": _acosh,
    "atanh": _atanh,
}


def _slope(name: str, x: float):
    """`f'(x)` exactly, or to eighty digits."""

    with localcontext() as context:
        context.prec = 80
        d = Decimal(x)
        if name in ("exp", "expm1"):
            return d.exp()
        if name == "exp2":
            ln2 = Decimal(2).ln()
            return (d * ln2).exp() * ln2
        if name == "log":
            return 1 / Fraction(x)
        if name == "log1p":
            return 1 / (1 + Fraction(x))
        if name == "log2":
            return 1 / (d * Decimal(2).ln())
        if name == "log10":
            return 1 / (d * Decimal(10).ln())
        if name == "asinh":
            return 1 / (d * d + 1).sqrt()
        if name == "acosh":
            return 1 / ((d - 1) * (d + 1)).sqrt()
        if name == "atanh":
            f = Fraction(x)
            return 1 / ((1 - f) * (1 + f))
        e = d.exp()
        return (e + 1 / e) / 2 if name == "sinh" else (e - 1 / e) / 2


def _domain(name: str, rng) -> np.ndarray:
    n = 600
    if name in ("exp", "expm1", "sinh", "cosh"):
        parts = [
            rng.uniform(-746, 711, n),
            rng.standard_normal(n) * 4,
            rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-70, 0, n),
            rng.uniform(-746, -700, n // 3),
            rng.uniform(705, 711, n // 3),
        ]
    elif name == "exp2":
        parts = [
            rng.uniform(-1078, 1025, n),
            rng.uniform(-1, 1, n),
            rng.uniform(-1076, -1018, n // 3),
            rng.uniform(1020, 1024, n // 3),
        ]
    elif name == "asinh":
        parts = [
            rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-1074, 1024, n),
            rng.standard_normal(n) * 4,
            rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-40, 40, n),
        ]
    elif name == "acosh":
        parts = [
            1 + 2.0 ** rng.uniform(-52, 0, n),
            rng.uniform(1, 10, n),
            2.0 ** rng.uniform(0, 1024, n),
        ]
    elif name == "atanh":
        parts = [
            rng.uniform(-1, 1, n),
            rng.choice([-1.0, 1.0], n) * (1 - 2.0 ** rng.uniform(-53, -1, n)),
            rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-80, 0, n),
        ]
    elif name == "log1p":
        parts = [
            rng.uniform(-1, 4, n),
            rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-70, -1, n),
            2.0 ** rng.uniform(0, 1020, n // 2),
            -1 + 2.0 ** rng.uniform(-53, -1, n // 3),
        ]
    else:
        parts = [
            2.0 ** rng.uniform(-1074, 1024, n),
            rng.uniform(0.25, 4, n),
            1 + rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-52, -2, n),
        ]
    return np.concatenate(parts)


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1, got) == math.copysign(1, want)


def _check(name: str, values) -> None:
    x = np.asarray(values, dtype=np.float64)
    got = getattr(mt.Tensor(x, dtype="float64"), name)().numpy()
    for a, g in zip(x, got):
        want = _nearest(_EXACT[name](float(a)))
        assert _same(float(g), want), (name, float(a), float(g), want)


_NAMES = sorted(_EXACT)


@pytest.mark.parametrize("name", _NAMES)
def test_random_values_are_the_nearest_floats(name):
    _check(name, _domain(name, np.random.default_rng(len(name))))


def test_exp_where_it_overflows_and_where_it_underflows():
    _check(
        "exp",
        [709.78, 709.782712893384, 709.7827128933841, 709.79, -708.39, -708.4]
        + [-720.0, -744.44, -745.13, -745.1332191019411, -745.1332191019412]
        + [-745.14, 0.5, 1.0, -1.0, 2.0**-60, -(2.0**-60)],
    )
    x = mt.Tensor(
        [0.0, -0.0, math.inf, -math.inf, math.nan, 710.0, -746.0], dtype="float64"
    )
    v = x.exp().numpy()
    assert v[0] == v[1] == 1.0 and v[2] == math.inf and v[3] == 0.0
    assert math.isnan(v[4]) and v[5] == math.inf and v[6] == 0.0


def test_expm1_near_zero_and_at_its_ends():
    _check("expm1", [2.0**-54, -(2.0**-54), 2.0**-53, 1e-300, 5e-324, -5e-324])
    _check("expm1", [math.log(2) / 128, 0.0054, -0.0054, 0.0064, -40.0, -708.5, 709.7])
    x = mt.Tensor([0.0, -0.0, -math.inf, math.inf, 710.0], dtype="float64")
    v = x.expm1().numpy()
    assert v[0] == 0.0 and math.copysign(1, v[1]) == -1 and v[2] == -1.0
    assert v[3] == math.inf and v[4] == math.inf


def test_exp2_at_whole_numbers_and_through_the_subnormals():
    whole = [-1074.0, -1073.0, -1050.0, -1023.0, -1022.0, -1.0, 0.0, 1.0, 52.0, 1023.0]
    got = mt.Tensor(whole, dtype="float64").exp2().numpy()
    assert [float(v) for v in got] == [math.ldexp(1.0, int(n)) for n in whole]
    _check("exp2", [-1074.5, -1074.4, -1075.0, -1074.9, -1022.5, -1023.5, -0.25, -0.4])
    _check("exp2", [1023.5, 1023.9999999, -0.5, -(2.0**-30), 2.0**-30])
    x = mt.Tensor([-1076.0, 1024.0, -math.inf, math.inf, math.nan], dtype="float64")
    v = x.exp2().numpy()
    assert v[0] == 0.0 and v[1] == math.inf and v[2] == 0.0 and v[3] == math.inf
    assert math.isnan(v[4])


def test_logarithms_where_they_are_exact():
    powers = [math.ldexp(1.0, k) for k in range(-1074, 1024, 37)]
    got = mt.Tensor(powers, dtype="float64").log2().numpy()
    assert [float(v) for v in got] == [float(k) for k in range(-1074, 1024, 37)]
    tens = [10.0**k for k in range(23)]
    got = mt.Tensor(tens, dtype="float64").log10().numpy()
    assert [float(v) for v in got] == [float(k) for k in range(23)]
    for name in ("log", "log2", "log10"):
        _check(name, powers[::5] + [1.0, 5e-324, 1e-310, 1.7976931348623157e308])
        _check(name, [1 + 2.0**-52, 1 - 2.0**-53, 0.75, 1.5, 10.0, 1e23])


def test_logarithms_at_their_ends():
    x = mt.Tensor([0.0, -0.0, -1.0, math.inf, math.nan, 1.0], dtype="float64")
    for name in ("log", "log2", "log10"):
        v = getattr(x, name)().numpy()
        assert v[0] == v[1] == -math.inf and math.isnan(v[2])
        assert v[3] == math.inf and math.isnan(v[4]) and v[5] == 0.0
    v = (
        mt.Tensor([-1.0, -2.0, math.inf, -0.0, math.nan], dtype="float64")
        .log1p()
        .numpy()
    )
    assert v[0] == -math.inf and math.isnan(v[1]) and v[2] == math.inf
    assert math.copysign(1, v[3]) == -1 and math.isnan(v[4])


def test_log1p_where_one_plus_x_rounds():
    _check("log1p", [-1 + 2.0**-53, -0.5, -0.49999999999999994, 2.0**-54, -(2.0**-54)])
    _check("log1p", [2.0**-60, 1e-300, 5e-324, 2.0**53, 2.0**53 + 2, 1e300, 2.0**1000])
    _check("log1p", [2.0**1001, 1.7976931348623157e308])


def test_sinh_and_cosh_near_zero_and_where_they_overflow():
    small = [2.0**-27, 2.0**-26, 2.0**-28, 1e-300, 5e-324, 0.0054, 40.0, 40.000001]
    large = [708.5, 710.4758600739439, 710.475860073944, 710.4758600739441, 710.48]
    for name in ("sinh", "cosh"):
        _check(name, small + [-v for v in small] + large + [-v for v in large])
    x = mt.Tensor([0.0, -0.0, math.inf, -math.inf, 711.0], dtype="float64")
    s, c = x.sinh().numpy(), x.cosh().numpy()
    assert math.copysign(1, s[0]) == 1 and math.copysign(1, s[1]) == -1
    assert s[2] == math.inf and s[3] == -math.inf and s[4] == math.inf
    assert c[0] == c[1] == 1.0 and c[2] == c[3] == c[4] == math.inf


def test_inverse_hyperbolics_at_their_ends_and_exact_points():
    _check("asinh", [2.0**-27, -(2.0**-27), 2.0**-26, 5e-324, 2.0**28, 2.0**29, 1e300])
    _check("asinh", [-1.7976931348623157e308, 0.75, -0.75, 4 / 3])
    _check("acosh", [1 + 2.0**-52, 1 + 2.0**-51, 1.25, 2.0**28, 2.0**29, 1e300])
    _check("acosh", [1.7976931348623157e308, 5 / 4, 5 / 3, 17 / 8])
    _check("atanh", [2.0**-27, -(2.0**-27), 0.5, -0.6, 1 - 2.0**-53, -(1 - 2.0**-53)])
    x = mt.Tensor([0.0, -0.0, math.inf, -math.inf, math.nan], dtype="float64")
    v = x.asinh().numpy()
    assert math.copysign(1, v[0]) == 1 and math.copysign(1, v[1]) == -1
    assert v[2] == math.inf and v[3] == -math.inf and math.isnan(v[4])
    v = mt.Tensor([1.0, 0.5, -1.0, math.inf, math.nan], dtype="float64").acosh().numpy()
    assert v[0] == 0.0 and math.isnan(v[1]) and math.isnan(v[2])
    assert v[3] == math.inf and math.isnan(v[4])
    v = mt.Tensor([1.0, -1.0, 1.5, -0.0, math.inf], dtype="float64").atanh().numpy()
    assert v[0] == math.inf and v[1] == -math.inf and math.isnan(v[2])
    assert math.copysign(1, v[3]) == -1 and math.isnan(v[4])


@pytest.mark.parametrize("name", _NAMES)
def test_gradients_are_the_nearest_floats(name):
    rng = np.random.default_rng(100 + len(name))
    x = _domain(name, rng)
    if name in ("exp", "expm1"):
        # `e^x` far below the normal range, brought back by `g`.
        x = np.concatenate([x, rng.uniform(-1000, -700, 300)])
    g = rng.choice([-1.0, 1.0], len(x)) * 2.0 ** rng.uniform(-100, 300, len(x))
    t = mt.Tensor(x, dtype="float64", requires_grad=True)
    getattr(t, name)().backward(mt.Tensor(g, dtype="float64"))
    got = t.grad.numpy()
    for a, b, d in zip(x, g, got):
        want = _nearest(Fraction(float(b)) * Fraction(_slope(name, float(a))))
        assert _same(float(d), want), (name, float(a), float(b), float(d), want)


def test_gradients_at_their_ends():
    def grad(name, x, g):
        t = mt.Tensor(x, dtype="float64", requires_grad=True)
        getattr(t, name)().backward(mt.Tensor(g, dtype="float64"))
        return t.grad.numpy()

    # `cosh`'s slope is zero at zero, `g` times it a zero of their signs, and
    # NaN against an infinite `g`.
    v = grad("cosh", [0.0, -0.0, 0.0], [2.0, 2.0, math.inf])
    assert v[0] == 0.0 and math.copysign(1, v[0]) == 1
    assert math.copysign(1, v[1]) == -1 and math.isnan(v[2])
    # `g / x`, one division, for `log` on either side of zero.
    v = grad("log", [0.0, -2.0, 3.0], [1.0, 1.0, 1.0])
    assert v[0] == math.inf and v[1] == -0.5 and v[2] == 1 / 3
    v = grad("log1p", [-1.0, -3.0], [1.0, 1.0])
    assert v[0] == math.inf and v[1] == -0.5
    v = grad("exp", [-math.inf, math.inf, 0.0], [1.0, 1.0, -0.0])
    assert v[0] == 0.0 and v[1] == math.inf
    assert v[2] == 0.0 and math.copysign(1, v[2]) == -1
    # `acosh`'s slope is infinite at one and NaN below it; `atanh`'s infinite
    # at one, and `g / (1 - x^2)` past it.
    v = grad("acosh", [1.0, 0.5, -2.0], [1.0, 1.0, 1.0])
    assert v[0] == math.inf and math.isnan(v[1]) and math.isnan(v[2])
    v = grad("atanh", [1.0, -1.0, 2.0], [1.0, -1.0, 3.0])
    assert v[0] == math.inf and v[1] == -math.inf and v[2] == -1.0
