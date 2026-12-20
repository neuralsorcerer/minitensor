# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gradient clipping by norm, each value the float nearest its exact
formula: the norm returned the float64 nearest the exact root of the sum of
every gradient's squares, whether to clip decided on that exact norm, and
each clipped value the float nearest

    g * max_norm / (norm + 1e-6)

for the exact norm, `1e-6` the float64 nearest it. Summed in float64 the
norm lost its digits, overflowed for values past 1e154 and vanished for
values under 1e-162; and scaled by a coefficient rounded first, to float32
for a float32 gradient, each value rounded twice.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _nearest(value: Fraction, dtype: str) -> float:
    """The float nearest `value`; `+0` for an exact zero."""

    if not value:
        return 0.0
    bits, least, top = (52, -1074, 1024) if dtype == "float64" else (23, -149, 128)
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - bits, least)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** top else float(rounded))


def _root(value: Fraction) -> Fraction:
    with localcontext() as context:
        context.prec = 90
        return Fraction((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


def _parameters(arrays):
    params = []
    for values in arrays:
        dtype = str(values.dtype)
        param = mt.Tensor(np.zeros_like(values), dtype=dtype, requires_grad=True)
        (param * mt.Tensor(values, dtype=dtype)).sum().backward()
        params.append(param)
    return params


def _reference(arrays, max_norm):
    """The norm and each clipped gradient, from the exact sum of squares."""

    squares = sum(Fraction(float(v)) ** 2 for a in arrays for v in a.ravel())
    norm = _root(squares)
    exceeds = squares > Fraction(max_norm) ** 2
    scale = Fraction(max_norm) / (norm + Fraction(1e-6)) if exceeds else None
    clipped = [
        [
            (
                _nearest(Fraction(float(v)) * scale, str(a.dtype))
                if scale is not None and v != 0
                else float(v)
            )
            for v in a.ravel()
        ]
        for a in arrays
    ]
    return _nearest(norm, "float64"), clipped


def _check(arrays, max_norm):
    params = _parameters(arrays)
    want_norm, want = _reference(arrays, max_norm)
    assert _same(mt.nn.grad_norm(params), want_norm)
    got_norm = mt.nn.clip_grad_norm_(params, max_norm)
    assert _same(got_norm, want_norm), (got_norm, want_norm)
    for param, expected in zip(params, want):
        got = param.grad.numpy().ravel().tolist()
        bad = [i for i, (x, y) in enumerate(zip(got, expected)) if not _same(x, y)]
        assert not bad, [(i, got[i], expected[i]) for i in bad[:5]]


def _arrays(seed, dtypes, n=40):
    rng = np.random.default_rng(seed)
    return [
        (rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3, n)).astype(dtype)
        for dtype in dtypes
    ]


@pytest.mark.parametrize(
    "dtypes",
    [("float32",), ("float64",), ("float32", "float64", "float32")],
)
@pytest.mark.parametrize("max_norm", [1e-3, 0.5, 7.25])
def test_each_clipped_value_rounds_once(dtypes, max_norm):
    _check(_arrays(len(dtypes) + int(max_norm * 100), dtypes), max_norm)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_norm_within_the_cap_leaves_every_value(dtype):
    arrays = _arrays(3, (dtype,))
    norm = mt.nn.grad_norm(_parameters(arrays))
    _check(arrays, norm * 2)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_a_norm_whose_squares_leave_float64(scale):
    # Squares past the largest float64, or below the least: summed in
    # float64 the norm was infinite or zero.
    arrays = [np.array([3.0, -4.0, 12.0]) * scale]
    _check(arrays, 1.0 if scale > 1 else 1e-205)


@pytest.mark.parametrize("above", [False, True])
def test_whether_to_clip_is_decided_on_the_exact_norm(above):
    # `1` and a value a hair under or over `2^-25.5` beside it: the norm
    # rounds to the cap `1 + 2^-52` either way, and is above it only where
    # the exact squares say so.
    cap = 1 + 2.0**-52
    small = math.sqrt(2.0**-51) * (1.0 + (2.0**-20 if above else -(2.0**-20)))
    arrays = [np.array([1.0, small])]
    squares = 1 + Fraction(small) ** 2
    assert _nearest(_root(squares), "float64") == cap
    assert (squares > Fraction(cap) ** 2) == above
    params = _parameters(arrays)
    assert mt.nn.clip_grad_norm_(params, cap) == cap
    assert (params[0].grad.numpy().tolist() != [1.0, small]) == above
    _check(arrays, cap)
