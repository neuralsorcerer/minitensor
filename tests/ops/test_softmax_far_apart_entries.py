# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`softmax` and `log_softmax` where the largest entry stands far above the
rest, against exact values.

Six hundred or more above the rest, the others' probabilities and the
largest's log-probability `-log1p(R)` lie below float64's ordinary range, and
each was taken in whole numbers, element by element; so was a log-probability
whose `x - max` lay on a halfway point, beside a logarithm too small for a
bound to tell from zero: a confident float32 batch of `[4096, 1000]` took 64 s.
Each is the float nearest its exact value, down to the subnormals.

A gradient further below than any float is a zero of the exact slope's own
sign. Between about 1440 and 1455 below the largest entry it was `+0`
whatever that sign.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even; a float as it is."""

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


def _exact(row, log: bool) -> list:
    """Each entry's probability, or log-probability, exactly to a hundred
    digits."""

    with decimal.localcontext(prec=100, Emax=10**7, Emin=-(10**7)):
        values = [Decimal(float(v)) for v in row]
        top = max(values)
        first = values.index(top)
        rest = sum(
            ((v - top).exp() for j, v in enumerate(values) if j != first),
            Decimal(0),
        )
        if not log:
            total = 1 + rest
            return [Fraction((v - top).exp() / total) for v in values]
        # `log1p(rest)`: below 1e-30 its series, within rest^4 of it.
        if rest < Decimal("1e-30"):
            r = Fraction(rest)
            log_s = r - r * r / 2 + r**3 / 3
        else:
            log_s = Fraction((1 + rest).ln())
        return [Fraction(v - top) - log_s for v in values]


def _assert_nearest(z, dtype, log, dim=1):
    fn = F.log_softmax if log else F.softmax
    got = fn(mt.Tensor(z, dtype=dtype), dim=dim).numpy().astype(np.float64)
    rows = np.moveaxis(z, dim, -1).reshape(-1, z.shape[dim])
    got = np.moveaxis(got, dim, -1).reshape(rows.shape)
    for row, values in zip(rows, got):
        want = np.array([_nearest(v, dtype) for v in _exact(row, log)])
        np.testing.assert_array_equal(values, want)
        np.testing.assert_array_equal(np.signbit(values), np.signbit(want))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_far_apart_rows(dtype, log):
    rng = np.random.default_rng(1221)
    gaps = [66.0, 100.0, 590.0, 610.0, 700.0, 710.0, 745.0, 760.0, 2000.0]
    for _ in range(12):
        n, classes = 4, int(rng.integers(2, 12))
        z = rng.standard_normal((n, classes))
        z[np.arange(n), rng.integers(0, classes, n)] += rng.choice(gaps, n)
        _assert_nearest(z.astype(dtype), dtype, log)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_differences_on_halfway_points(dtype, log):
    # `700 - x` halfway between two floats of the dtype, beside a logarithm
    # of more than one by less than 2^-1000.
    half = 2.0**-15 if dtype == "float32" else 2.0**-44
    z = np.array(
        [
            [700.0, half, 2.0 * half + 1.0, -1.0],
            [700.0, half, -half, 3.0 * half],
            [-700.0, -1400.0 + half, -1400.0 - half, -1500.0],
        ],
        dtype=dtype,
    )
    _assert_nearest(z, dtype, log)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("log", [False, True], ids=["softmax", "log_softmax"])
def test_an_axis_inside(dtype, log):
    rng = np.random.default_rng(1229)
    z = rng.standard_normal((2, 5, 3))
    z[:, 2, :] += 720.0
    _assert_nearest(z.astype(dtype), dtype, log, dim=1)


def _zero(sign):
    """The float a value too small for any goes to: a zero of its sign."""

    return math.copysign(0.0, sign)


def _bits(values):
    return [(v, math.copysign(1.0, v)) for v in values]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_vanished_slope_keeps_its_sign(dtype):
    for far in (
        *range(-1600, -1500, 25),
        *range(-1460, -1430),
        *range(-1400, -749, 50),
    ):
        for g in ([1.0, -3.0], [-3.0, 1.0], [2.0, 5.0], [5.0, 2.0]):
            # With `p` the far entry's share, `softmax` moves by `p (g_1 -
            # g_0)` there and by its negative at the largest.
            x = mt.Tensor([0.0, float(far)], dtype=dtype, requires_grad=True)
            F.softmax(x, dim=0).backward(mt.Tensor(g, dtype=dtype))
            want = [_zero(g[0] - g[1]), _zero(g[1] - g[0])]
            assert _bits(x.grad.tolist()) == _bits(want), (far, g)
            # `log_softmax`'s largest alone: `p g_0`, and its negative.
            x = mt.Tensor([0.0, float(far)], dtype=dtype, requires_grad=True)
            F.log_softmax(x, dim=0).backward(mt.Tensor([g[0], 0.0], dtype=dtype))
            want = [_zero(g[0]), _zero(-g[0])]
            assert _bits(x.grad.tolist()) == _bits(want), (far, g)
        x = mt.Tensor([[0.0, float(far)]], dtype=dtype, requires_grad=True)
        F.cross_entropy(x, mt.Tensor([0], dtype="int64")).backward()
        assert _bits(x.grad.tolist()[0]) == _bits([-0.0, 0.0]), far
        x = mt.Tensor([0.0, float(far)], dtype=dtype, requires_grad=True)
        mt.logsumexp(x, 0).backward(mt.Tensor(-2.0, dtype=dtype))
        assert _bits(x.grad.tolist()) == _bits([-2.0, -0.0]), far
