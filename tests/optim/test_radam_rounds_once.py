# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""RAdam's steps, each stored value the float nearest its exact formula in
the values stored before it, the hyperparameters read as given, `g' = g +
wd p`:

    m' = b1 m + (1 - b1) g'
    v' = b2 v + (1 - b2) g'^2
    p' = p - lr r / (1 - b1^t) m' / (sqrt(v' / (1 - b2^t)) + eps)   rho > 5
    p' = p - lr / (1 - b1^t) m'                                      otherwise

for `rho_inf = 2 / (1 - b2) - 1`, `rho = rho_inf - 2 t b2^t / (1 - b2^t)` and
`r^2 = (rho - 4)(rho - 2) rho_inf / ((rho_inf - 4)(rho_inf - 2) rho)`, which
step is rectified decided on the exact `rho`. Written out in the dtype, a
float32 parameter took every coefficient at float32 and each operation
rounded, and a `rho` from `b2 ** t` in float64 lost the digits that decide
it near five.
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
    """The float nearest `value`; `+0` for an exact zero, and a zero signed
    as `value` is where it rounds to one."""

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
        context.prec = 80
        return Fraction((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


def _rho(b2: Fraction, t: int) -> Fraction:
    rho_inf = 2 / (1 - b2) - 1
    return rho_inf - 2 * t * b2**t / (1 - b2**t)


def _reference(values, grads, dtype, lr, betas, eps, wd):
    """The parameters after each step, each value from the stored ones."""

    b1, b2 = (Fraction(b) for b in betas)
    lr, eps, wd = Fraction(lr), Fraction(eps), Fraction(wd)
    rho_inf = 2 / (1 - b2) - 1
    p, m, v = list(values), [0.0] * len(values), [0.0] * len(values)
    out = []
    for t, g in enumerate(grads, start=1):
        rho = _rho(b2, t)
        for i, x in enumerate(p):
            d = Fraction(g[i]) + wd * Fraction(x)
            m[i] = _nearest(b1 * Fraction(m[i]) + (1 - b1) * d, dtype)
            v[i] = _nearest(b2 * Fraction(v[i]) + (1 - b2) * d * d, dtype)
            moment = Fraction(m[i]) / (1 - b1**t)
            if rho > 5:
                square = (rho - 4) * (rho - 2) * rho_inf
                square /= (rho_inf - 4) * (rho_inf - 2) * rho
                below = _root(Fraction(v[i]) / (1 - b2**t)) + eps
                step = lr * _root(square) * moment / below
            else:
                step = lr * moment
            p[i] = _nearest(Fraction(x) - step, dtype)
        out.append(list(p))
    return out


def _run(values, grads, dtype, **settings):
    p = mt.Tensor(np.asarray(values, dtype=dtype), dtype=dtype, requires_grad=True)
    step = mt.optim.RAdam([p], **settings)
    out = []
    for g in grads:
        p.grad = mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype)
        step.step()
        out.append(p.detach().numpy().tolist())
    return out


def _data(dtype, seed, steps, n=24):
    rng = np.random.default_rng(seed)
    values = (rng.standard_normal(n) * 10.0 ** rng.uniform(-2, 2, n)).astype(dtype)
    grads = [
        (rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3, n)).astype(dtype)
        for _ in range(steps)
    ]
    grads[2][::5] = 0.0
    return values.tolist(), [g.tolist() for g in grads]


def _agree(got, want):
    for step, (a, b) in enumerate(zip(got, want)):
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if not _same(x, y)]
        assert not bad, (step, [(i, a[i], b[i]) for i in bad[:5]])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "steps, settings",
    [
        # Five plain steps, then rectified ones.
        (8, dict(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)),
        (8, dict(lr=1e-2, betas=(0.8, 0.999), eps=1e-6, weight_decay=0.01)),
        # A second moment of at most 5.67 effective samples, past five from
        # the tenth step.
        (12, dict(lr=0.05, betas=(0.9, 0.7), eps=1e-8, weight_decay=0.0)),
        # `rho` a few units in the last place below five at the fifth step,
        # where float64's `b2 ** t` keeps none of its digits.
        (6, dict(lr=1e-3, betas=(0.9, 1 - 2.0**-52), eps=1e-8, weight_decay=0.0)),
    ],
)
def test_each_step_rounds_once(dtype, steps, settings):
    values, grads = _data(dtype, 7 + steps, steps)
    got = _run(values, grads, dtype, **settings)
    keys = ("lr", "betas", "eps", "weight_decay")
    want = _reference(values, grads, dtype, *(settings[k] for k in keys))
    _agree(got, want)


@pytest.mark.parametrize("t, rectified", [(5, False), (6, True)])
def test_rectification_turns_on_where_the_exact_rho_passes_five(t, rectified):
    # `b2 = 1 - 2^-52` has `rho` within a few units in the last place of
    # `t` for small `t`: just below five at the fifth step.
    b2 = 1 - 2.0**-52
    assert (_rho(Fraction(b2), t) > 5) == rectified
    grads = [[1.0]] * t
    got = _run([0.0], grads, "float64", lr=1.0, betas=(0.0, b2), eps=1.0)
    want = _reference([0.0], grads, "float64", 1.0, (0.0, b2), 1.0, 0.0)
    assert _same(got[-1][0], want[-1][0]), (got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("units", [3, 5])
def test_a_plain_step_halfway_between_floats_rounds_to_even(dtype, units):
    # The first step is plain, `lr g`, an odd number of half units in the
    # last place below one: it goes to the even float.
    unit = 2.0**-24 if dtype == "float32" else 2.0**-53
    grad = units * unit / 2 * 2.0**10
    got = _run([1.0], [[grad]], dtype, lr=2.0**-10, betas=(0.5, 0.999))
    want = _nearest(1 - Fraction(units * unit) / 2, dtype)
    assert _same(got[0][0], want), (got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_plain_step_that_cancels_its_parameter_leaves_positive_zero(dtype, sign):
    lr = 2.0**-10
    got = _run([sign * 3 * lr], [[sign * 3.0]], dtype, lr=lr, betas=(0.5, 0.999))
    assert _same(got[0][0], 0.0), got
