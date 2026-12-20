# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adadelta's steps, each stored value the float nearest its exact formula
in the values stored before it, the hyperparameters read as given, `g' = g +
wd p`:

    v' = rho v + (1 - rho) g'^2
    p' = p - lr g' sqrt((u + eps) / (v' + eps))
    u' = rho u + (1 - rho) g'^2 (u + eps) / (v' + eps)

Written out in the dtype, a float32 parameter took every coefficient at
float32 and each operation rounded.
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
    """The float nearest `value`, ties to even; `+0` for an exact zero."""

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


def _reference(values, grads, dtype, lr, rho, eps, wd):
    """The parameters after each step, each value from the stored ones."""

    r, lr, eps, wd = Fraction(rho), Fraction(lr), Fraction(eps), Fraction(wd)
    n = len(values)
    p, v, u, out = list(values), [0.0] * n, [0.0] * n, []
    for g in grads:
        for i, d in enumerate(g):
            gd = Fraction(d) + wd * Fraction(p[i])
            v[i] = _nearest(r * Fraction(v[i]) + (1 - r) * gd * gd, dtype)
            ratio = (Fraction(u[i]) + eps) / (Fraction(v[i]) + eps)
            p[i] = _nearest(Fraction(p[i]) - lr * gd * _root(ratio), dtype)
            u[i] = _nearest(r * Fraction(u[i]) + (1 - r) * gd * gd * ratio, dtype)
        out.append(list(p))
    return out


def _run(values, grads, dtype, **settings):
    p = mt.Tensor(np.asarray(values, dtype=dtype), dtype=dtype, requires_grad=True)
    step = mt.optim.Adadelta([p], **settings)
    out = []
    for g in grads:
        p.grad = mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype)
        step.step()
        out.append(p.detach().numpy().tolist())
    return out


def _agree(got, want):
    for step, (a, b) in enumerate(zip(got, want)):
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if not _same(x, y)]
        assert not bad, (step, [(i, a[i], b[i]) for i in bad[:5]])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "settings",
    [
        dict(),
        dict(lr=0.5, rho=0.95, eps=1e-8, weight_decay=0.01),
        # Below one half, `1 - rho` is not a float.
        dict(lr=2.0, rho=0.3, eps=1e-3, weight_decay=0.5),
    ],
)
def test_each_step_rounds_once(dtype, settings):
    rng = np.random.default_rng(503)
    n = 40
    values = (rng.standard_normal(n) * 10.0 ** rng.uniform(-2, 2, n)).astype(dtype)
    grads = [
        (rng.standard_normal(n) * 10.0 ** rng.uniform(-4, 2, n)).astype(dtype)
        for _ in range(6)
    ]
    grads[2][::5] = 0.0
    values, grads = values.tolist(), [g.tolist() for g in grads]
    got = _run(values, grads, dtype, **settings)
    want = _reference(
        values,
        grads,
        dtype,
        settings.get("lr", 1.0),
        settings.get("rho", 0.9),
        settings.get("eps", 1e-6),
        settings.get("weight_decay", 0.0),
    )
    _agree(got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_step_halfway_between_floats_rounds_to_even(dtype):
    # With `rho = 1/4`, `eps = 2^-20` and `g = -2^-9` the first average is
    # `v' = 3/4 g^2 = 3 eps`, so the ratio is `eps / 4 eps` and its root a
    # half: the step adds `lr 2^-10`, half a unit in the last place of a
    # parameter a unit above one. The exact step lands on the halfway point
    # and settles on the even neighbour, two units above one.
    bits = 23 if dtype == "float32" else 52
    lr, value = 2.0 ** (10 - bits - 1), 1 + 2.0**-bits
    settings = dict(lr=lr, rho=0.25, eps=2.0**-20)
    got = _run([value], [[-(2.0**-9)]], dtype, **settings)
    assert _same(got[0][0], 1 + 2.0 ** (1 - bits)), got


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_step_that_cancels_its_parameter_leaves_positive_zero(dtype, sign):
    # The same half-root ratio makes the step `lr g / 2`, exactly the
    # parameter: the difference is an exact zero, `+0` for either sign.
    lr = 2.0**-14
    settings = dict(lr=lr, rho=0.25, eps=2.0**-20)
    got = _run([sign * lr * 2.0**-10], [[sign * 2.0**-9]], dtype, **settings)
    assert _same(got[0][0], 0.0), got


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_decay_that_all_but_cancels_the_gradient(dtype):
    # Each gradient is `-wd p` rounded to the dtype, so `g' = g + wd p` is
    # that rounding's error, which `wd p` rounded first would swamp. With
    # `eps` far above `g'^2` the step is about `lr g'`, ten times the
    # parameter.
    rng = np.random.default_rng(509)
    values = (1.0 + rng.integers(1, 2**20, 100) * 2.0**-23).astype(dtype)
    wd = 0.1 + 2.0**-44
    grads = [(-wd * values.astype(np.float64)).astype(dtype).tolist()]
    values = values.tolist()
    lr = 1e10 if dtype == "float32" else 1e19
    settings = dict(lr=lr, rho=0.9, eps=1e-10, weight_decay=wd)
    got = _run(values, grads, dtype, **settings)
    want = _reference(values, grads, dtype, lr, 0.9, 1e-10, wd)
    _agree(got, want)
