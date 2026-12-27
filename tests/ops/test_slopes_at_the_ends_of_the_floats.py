# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Values and slopes of which a factor, a product or a square lies at an end
of the floats, though they themselves are ordinary numbers.

`x - tanh(x)` of a small `x` is a third of its cube, which was taken of a
cube that had lost its lower half below the least normal float; so were its
slope `tanh(x)^2`, `elu`'s below a small `alpha`, and `atan2`'s at a far
point beside the axis. A divisor's slope `-g x / y^2` came out zero, or NaN,
where `g x` underflows on its own, and `ldexp`'s `g 2^n` infinite or zero
where `2^n` is past the floats. The slope of `x * x` was two halves, each
rounded among the subnormals and then added. Each is the float nearest its
exact value.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ("float32", "float64")


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even; a value too small
    for it is a zero of its sign."""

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


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _floats(rng, low: int, high: int, count: int, dtype: str) -> np.ndarray:
    """`count` numbers of either sign and of sizes from `2^low` to `2^high`."""

    places = rng.integers(low, high, count)
    values = np.ldexp(rng.uniform(1.0, 2.0, count), places) * rng.choice(
        [-1.0, 1.0], count
    )
    return values.astype(dtype)


def _check(got, want, dtype, note=""):
    got = np.ravel(got)
    assert got.dtype == dtype and got.size == len(want)
    for i, (value, exact) in enumerate(zip(got, want)):
        near = exact if isinstance(exact, float) else _nearest(exact, dtype)
        assert _same(float(value), near), (note, i, float(value).hex(), near.hex())


def _slopes(function, inputs, g, dtype):
    """`function`'s value at `inputs` and the gradient of each for `g`."""

    leaves = [mt.Tensor(v, dtype=dtype, requires_grad=True) for v in inputs]
    out = function(*leaves)
    out.backward(mt.Tensor(g, dtype=dtype))
    return out.numpy(), [leaf.grad.numpy() for leaf in leaves]


@pytest.mark.parametrize("dtype", DTYPES)
def test_tanhshrink_of_a_small_number(dtype):
    rng = np.random.default_rng(1)
    deep, near = (-358, -21) if dtype == "float64" else (-49, -21)
    x = np.concatenate(
        [
            _floats(rng, deep, near, 300, dtype),
            _floats(rng, deep, deep + 40, 100, dtype),
        ]
    )
    exact = [Fraction(float(v)) for v in x]
    # `g` brings a square far below the floats back among them.
    g = _floats(rng, 0, 1 if dtype == "float32" else 600, x.size, dtype)
    value, (slope,) = _slopes(lambda t: t.tanhshrink(), [x], g, dtype)
    third, fifth = Fraction(1, 3), Fraction(2, 15)
    seventh, ninth = Fraction(17, 315), Fraction(62, 2835)
    lost = [
        v**3 * (third - v**2 * (fifth - v**2 * (seventh - v**2 * ninth))) for v in exact
    ]
    _check(value, lost, dtype, "value")
    want = [Fraction(float(h)) * (v - u) ** 2 for h, v, u in zip(g, exact, lost)]
    _check(slope, want, dtype, "slope")


@pytest.mark.parametrize("scale", [-320, -900])
def test_elu_of_a_small_alpha(scale):
    # `alpha e^x` among the subnormals and below them, beside a large `g`.
    rng = np.random.default_rng(-scale)
    alpha = math.ldexp(1.2345, scale)
    x = -rng.uniform(1.0, 740.0, 400)
    g = _floats(rng, 300, 1000, x.size, "float64")
    value, (slope,) = _slopes(lambda t: F.elu(t, alpha), [x], g, "float64")
    with localcontext(prec=60, Emin=-(10**6), Emax=10**6):
        powers = [Fraction(Decimal(float(v)).exp()) for v in x]
    first = Fraction(alpha)
    _check(value, [first * (p - 1) for p in powers], "float64", "value")
    want = [Fraction(float(h)) * first * p for h, p in zip(g, powers)]
    _check(slope, want, "float64", "slope")


@pytest.mark.parametrize("unit", ["elu", "selu"])
def test_float32_exponential_units_beside_halfway_points(unit):
    # `alpha (e^x - 1)` of the least floats is `alpha x` and a little: at a
    # halfway point of float32's few last digits there, that decides.
    x = -np.ldexp(np.arange(1.0, 200.0), -149).astype(np.float32)
    if unit == "elu":
        got = [(alpha, F.elu(mt.tensor(x), alpha)) for alpha in (0.5, 0.7, 1.5, 2.25)]
    else:
        got = [(None, mt.tensor(x).selu())]
    with localcontext(prec=200):
        alpha, scale = map(
            Decimal,
            (
                "1.67326324235437728481704296109994",
                "1.05070098735548049341933498529462",
            ),
        )
        lost = [Fraction(Decimal(float(v)).exp() - 1) for v in x]
    for given, values in got:
        first = Fraction(alpha * scale) if given is None else Fraction(given)
        _check(values.numpy(), [first * v for v in lost], "float32", given)


# A point far out along the axis whose slope lies next to a halfway point.
_BESIDE_THE_AXIS = [
    ("0x1.390eff63f23d0p+0", "0x1.117a38182f68dp-1000"),
    ("0x1.1ae5ef68ed036p+0", "0x1.214e02e00de8fp-1000"),
    ("0x1.272525f768331p+0", "0x1.07a07634504fep-1000"),
    ("0x1.168b95b269106p+0", "0x1.17acdab3e1047p-1000"),
    ("0x1.2a2a4ae5c812fp+0", "0x1.02296bdf0f5c7p-1000"),
    ("0x1.39f0486571ddbp+0", "0x1.105dc2662ee52p-1000"),
    ("0x1.58d0ba2c64f75p+0", "0x1.2fad33653af84p-1000"),
    ("0x1.15dd2b17bfddbp+0", "0x1.02d6c089e2e89p-1000"),
]


def test_atan2_beside_the_axis():
    y, x = (np.array([float.fromhex(v[k]) for v in _BESIDE_THE_AXIS]) for k in (0, 1))
    g = np.full(y.size, 2.0**960)
    _, slopes = _slopes(mt.atan2, [y, x], g, "float64")
    exact = [(Fraction(float(b)), Fraction(float(a))) for b, a in zip(y, x)]
    scale = Fraction(2) ** 960
    _check(slopes[0], [scale * a / (a * a + b * b) for b, a in exact], "float64", "y")
    _check(slopes[1], [-scale * b / (a * a + b * b) for b, a in exact], "float64", "x")


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_square_has_one_slope(dtype):
    # Twice `x g`, rounded once: among the subnormals not twice the rounded
    # product, and past half the greatest float still in range beside a
    # small factor.
    rng = np.random.default_rng(3)
    _, least, top = _FORMATS[dtype]
    x = np.concatenate(
        [_floats(rng, least // 2 - 8, least // 2 + 8, 300, dtype)]
        + [_floats(rng, top - 1, top, 50, dtype), _floats(rng, -20, 20, 50, dtype)]
    )
    g = np.concatenate(
        [_floats(rng, least // 2 - 8, least // 2 + 8, 300, dtype)]
        + [
            _floats(rng, -40, -1, 50, dtype),
            _floats(rng, top - 24, top - 18, 50, dtype),
        ]
    )
    for square in (lambda t: t * t, mt.square):
        _, (slope,) = _slopes(square, [x], g, dtype)
        want = [2 * Fraction(float(v)) * Fraction(float(h)) for v, h in zip(x, g)]
        _check(slope, want, dtype)


@pytest.mark.parametrize("run", [1, 3, 40])
@pytest.mark.parametrize("dtype", DTYPES)
def test_a_divisor_where_the_product_above_it_underflows(dtype, run):
    # `-g x / y^2`, with `g x` and `y^2` each past the floats' range, and
    # for a divisor broadcast over `run` rows the sum of them.
    rng = np.random.default_rng(run)
    _, least, top = _FORMATS[dtype]
    half = least // 2
    y = np.concatenate(
        [_floats(rng, half - 20, half + 10, 60, dtype)]
        + [_floats(rng, 0, top // 2, 60, dtype), _floats(rng, -8, 8, 20, dtype)]
    )
    x, g = (
        np.concatenate(
            [_floats(rng, half - 20, half + 10, 60 * run, dtype).reshape(run, 60)]
            + [_floats(rng, 0, top // 2, 60 * run, dtype).reshape(run, 60)]
            + [_floats(rng, half - 20, top // 2, 20 * run, dtype).reshape(run, 20)],
            axis=1,
        )
        for _ in range(2)
    )
    _, (_, slope) = _slopes(lambda a, b: a / b, [x, y], g, dtype)
    want = []
    for j, divisor in enumerate(y):
        dot = sum(
            Fraction(float(a)) * Fraction(float(b)) for a, b in zip(g[:, j], x[:, j])
        )
        want.append(-dot / Fraction(float(divisor)) ** 2)
    _check(slope, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_divisor_at_zero_and_the_infinities(dtype):
    inf, nan = math.inf, math.nan
    cases = [
        # x, y, g and `-g x / y^2` by the limits.
        (1.0, 0.0, 1.0, -inf),
        (-1.0, -0.0, 1.0, inf),
        (0.0, 0.0, 1.0, nan),
        (inf, 2.0, 1.0, -inf),
        (1.0, inf, 1.0, -0.0),
        (-1.0, -inf, 1.0, 0.0),
        (inf, inf, 1.0, nan),
        (0.0, 2.0, 1.0, -0.0),
        (0.0, 2.0, -1.0, 0.0),
        (nan, 1.0, 1.0, nan),
        (1.0, 2.0, inf, -inf),
        (0.0, 2.0, inf, nan),
    ]
    x, y, g, want = (np.array(column) for column in zip(*cases))
    _, (_, slope) = _slopes(lambda a, b: a / b, [x, y], g, dtype)
    _check(slope, [float(v) for v in want], dtype)


@pytest.mark.parametrize("places", ["int32", "int64"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_ldexp_scales_its_gradient_by_the_power(dtype, places):
    # `g 2^n` with `2^n` itself past the floats at either end.
    rng = np.random.default_rng(5)
    _, least, top = _FORMATS[dtype]
    n = rng.integers(2 * least, 2 * top, (8, 50))
    lean = rng.integers(-top // 2, 1, n.shape)
    size = np.clip(np.where(n > 0, lean - n // 2, -lean - n // 2), least, top - 2)
    g = np.ldexp(rng.uniform(1.0, 2.0, n.shape), size).astype(dtype)
    exact = [
        [Fraction(float(h)) * Fraction(2) ** int(k) for h, k in zip(*rows)]
        for rows in zip(g, n)
    ]
    for shape in (n.shape, (1, 50)):
        x = mt.Tensor(np.ones(shape), dtype=dtype, requires_grad=True)
        mt.ldexp(x, mt.Tensor(n, dtype=places)).backward(mt.Tensor(g, dtype=dtype))
        if shape[0] == 1:
            want = [sum(column) for column in zip(*exact)]
        else:
            want = [v for row in exact for v in row]
        _check(x.grad.numpy(), want, dtype, shape)
