# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""NAdam's steps, each stored value the float nearest its exact formula in
the values stored before it, the hyperparameters read as given, `g' = g +
wd p`:

    mu_k = b1 (1 - 0.96^(k psi) / 2)
    P'   = P mu_t                          (float64, `P` starting at one)
    m'   = b1 m + (1 - b1) g'
    v'   = b2 v + (1 - b2) g'^2
    p'   = p - lr (a g' + b m') / (sqrt(v' / (1 - b2^t)) + eps)

for `a = (1 - mu_t) / (1 - P')` and `b = mu_(t+1) / (1 - P' mu_(t+1))`, with
`0.96` the float64 nearest it and `0.96^(k psi)` taken exactly. Written out
in the dtype, a float32 parameter took every coefficient at float32 and
each operation rounded, and the running product took each `mu` rounded
before multiplying it in.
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


def _rounded(terms, dtype: str) -> float:
    """The float nearest the exact sum of the products of `terms`; a sum
    that is exactly zero is negative only where every product is a negative
    zero."""

    exact = sum((math.prod(Fraction(f) for f in t) for t in terms), Fraction(0))
    if exact:
        return _nearest(exact, dtype)
    zeros = all(any(f == 0 for f in t) for t in terms)
    negative = all(
        math.prod(-1 if math.copysign(1.0, float(f)) < 0 else 1 for f in t) < 0
        for t in terms
    )
    return -0.0 if zeros and negative else 0.0


def _root(value: Fraction) -> Fraction:
    with localcontext() as context:
        context.prec = 80
        return Fraction((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


def _power(k: int, decay: float) -> Fraction:
    """`0.96^(k psi)` for the float64 0.96: exactly where `k psi` is a whole
    number, and to eighty digits where it is not, and the power irrational."""

    base, exponent = Fraction(0.96), k * Fraction(decay)
    if exponent.denominator == 1:
        return base ** int(exponent)
    with localcontext() as context:
        context.prec = 80
        log = (Decimal(base.numerator) / Decimal(base.denominator)).ln()
        power = Decimal(exponent.numerator) / Decimal(exponent.denominator)
        return Fraction((log * power).exp())


def _reference(values, grads, dtype, lr, betas, eps, wd, decay):
    """The parameters after each step, each value from the stored ones."""

    b1, b2 = (Fraction(b) for b in betas)
    lr, eps = Fraction(lr), Fraction(eps)
    n = len(values)
    p, m, v, product = list(values), [0.0] * n, [0.0] * n, 1.0
    out = []
    for t, g in enumerate(grads, start=1):
        mu, after = (b1 * (1 - _power(k, decay) / 2) for k in (t, t + 1))
        product = _nearest(Fraction(product) * mu, "float64")
        a = (1 - mu) / (1 - Fraction(product))
        b = after / (1 - Fraction(product) * after)
        for i, x in enumerate(p):
            terms = [(g[i],), (wd, x)] if wd else [(g[i],)]
            m[i] = _rounded([(b1, m[i])] + [(1 - b1,) + t for t in terms], dtype)
            squares = [(1 - b2,) + s + r for s in terms for r in terms]
            v[i] = _rounded([(b2, v[i])] + squares, dtype)
            d = sum((math.prod(Fraction(f) for f in t) for t in terms), Fraction(0))
            below = _root(Fraction(v[i]) / (1 - b2**t)) + eps
            step = lr * (a * d + b * Fraction(m[i])) / below
            p[i] = _nearest(Fraction(x) - step, dtype)
        out.append(list(p))
    return out


def _run(values, grads, dtype, **settings):
    p = mt.Tensor(np.asarray(values, dtype=dtype), dtype=dtype, requires_grad=True)
    step = mt.optim.NAdam([p], **settings)
    out = []
    for g in grads:
        p.grad = mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype)
        step.step()
        out.append(p.detach().numpy().tolist())
    return out


def _data(dtype, seed, steps=6, n=24, scale=True):
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(n) * 10.0 ** rng.uniform(-2, 2, n)
    values = (values if scale else np.zeros(n)).astype(dtype)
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


_KEYS = ("lr", "betas", "eps", "weight_decay", "momentum_decay")


def _check(values, grads, dtype, settings):
    got = _run(values, grads, dtype, **settings)
    want = _reference(values, grads, dtype, *(settings[k] for k in _KEYS))
    _agree(got, want)


_SETTINGS = {
    "defaults": dict(
        lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, momentum_decay=4e-3
    ),
    "decayed": dict(
        lr=1e-2, betas=(0.8, 0.99), eps=1e-6, weight_decay=1e-2, momentum_decay=4e-3
    ),
    # `0.96^0` every step: the schedule a constant `b1 / 2`.
    "constant schedule": dict(
        lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, momentum_decay=0.0
    ),
    # Whole powers of 0.96, every coefficient rational.
    "whole powers": dict(
        lr=5e-3, betas=(0.95, 0.9995), eps=1e-8, weight_decay=1e-2, momentum_decay=1.0
    ),
    # Whole powers every other step, irrational ones between.
    "half powers": dict(
        lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, momentum_decay=0.5
    ),
    # No momentum: `a = 1`, `b = 0`, whatever the powers.
    "no momentum": dict(
        lr=1e-2, betas=(0.0, 0.9), eps=1e-8, weight_decay=0.0, momentum_decay=4e-3
    ),
    # A schedule within some 2^-59 of `b1` from the first step, and
    # further each step after.
    "steep schedule": dict(
        lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, momentum_decay=1000.1
    ),
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", sorted(_SETTINGS))
def test_each_step_rounds_once(dtype, name):
    values, grads = _data(dtype, 11 + len(name))
    _check(values, grads, dtype, _SETTINGS[name])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", ["defaults", "constant schedule", "whole powers"])
def test_steps_as_large_as_their_parameters(dtype, name):
    # From zero with a unit rate each parameter is its steps: every digit of
    # the running product and the coefficients reaches it.
    values, grads = _data(dtype, 5 + len(name), scale=False)
    _check(values, grads, dtype, dict(_SETTINGS[name], lr=1.0))


_TIES = {
    # `a = 1`, `b = 4 / 15`, `m' = g' / 2` for `g' = 2`: `34 / 15` over the
    # denominator `sqrt(v' / (1 - b2)) + eps = 3`, a third no number of
    # binary digits holds.
    "constant schedule": (
        dict(betas=(0.5, 0.75), momentum_decay=0.0),
        Fraction(34, 45),
    ),
    # `a = 1`, `b = 0` whatever the power of 0.96, here irrational: `2 / 3`.
    "no momentum": (dict(betas=(0.0, 0.75), momentum_decay=4e-3), Fraction(2, 3)),
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", sorted(_TIES))
@pytest.mark.parametrize("below", [0, 1])
def test_a_step_halfway_between_floats_rounds_to_even(dtype, name, below):
    # A first step of 8.5 units in the last place below one, from one or
    # from a unit below it: halfway between two floats, it goes to the even
    # one -- toward the parameter from one, away from it a unit below.
    settings, share = _TIES[name]
    unit = 2.0**-24 if dtype == "float32" else 2.0**-53
    lr = float(Fraction(17, 2) * Fraction(unit) / share)
    x = 1.0 - below * unit
    got = _run([x], [[2.0]], dtype, lr=lr, eps=1.0, **settings)
    exact = Fraction(x) - Fraction(17, 2) * Fraction(unit)
    assert (exact / Fraction(unit)).denominator == 2
    keys = dict(settings, lr=lr, eps=1.0, weight_decay=0.0)
    want = _reference([x], [[2.0]], dtype, *(keys[k] for k in _KEYS))
    assert _same(got[0][0], want[0][0]), (got, want)
    assert _same(want[0][0], 1.0 - (8 + 2 * below) * unit), want


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", sorted(_TIES))
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_step_that_cancels_its_parameter_leaves_positive_zero(dtype, name, sign):
    settings, share = _TIES[name]
    x = sign * 17 * 2.0**-11
    lr = float(Fraction(abs(x)) / share)
    got = _run([x], [[2 * sign]], dtype, lr=lr, eps=1.0, **settings)
    assert _same(got[0][0], 0.0), got


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_no_gradient_leaves_the_parameter(dtype):
    values = [1.5, -0.25, 3 * 2.0**-9]
    got = _run(values, [[0.0] * 3] * 3, dtype, lr=0.1, momentum_decay=0.0)
    assert all(_same(a, b) for a, b in zip(got[-1], values)), got
