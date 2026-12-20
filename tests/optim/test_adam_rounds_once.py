# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adam's and AdamW's steps, each stored value the float nearest its exact
formula.

A step reads the stored parameter `p`, its gradient `g` and its moments `m`
and `v`, takes the hyperparameters as they were given -- a float32
parameter's `beta1=0.9` is the float64 `0.9` -- and stores, for step `t`,

    m' = b1 m + (1 - b1) g'                 g' = g + wd p (Adam's decay)
    v' = b2 v + (1 - b2) g'^2
    p' = p - lr wd p - lr c1 m' / (sqrt(c2 v'') + eps)    (AdamW's decay)

each rounded once, `c = 1 / (1 - b^t)` and `v''` the larger of `v'` and the
largest so far for AMSGrad, from the moments as stored. Written out in the
dtype, every operation rounded, after a float32 parameter's hyperparameters
had rounded to float32, and AdamW's decay and step were two roundings.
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
    """The float nearest `value`, which is not zero; a zero where it rounds
    to one, signed as `value` is."""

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
        context.prec = 60
        return Fraction((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


def _reference(values, grads, dtype, lr, betas, eps, weight_decay, amsgrad, decoupled):
    """The parameters after each step, each value from the stored ones."""

    b1, b2 = (Fraction(b) for b in betas)
    n = len(values)
    p, m, v, top = list(values), [0.0] * n, [0.0] * n, [0.0] * n
    out = []
    for t, g in enumerate(grads, start=1):
        c1, c2 = 1 / (1 - b1**t), 1 / (1 - b2**t)
        for i in range(n):
            x, d = p[i], g[i]
            terms = [(d,)]
            if weight_decay and not decoupled:
                terms.append((weight_decay, x))
            m[i] = _rounded([(b1, m[i])] + [(1 - b1,) + t for t in terms], dtype)
            squares = [(1 - b2,) + a + b for a in terms for b in terms]
            v[i] = _rounded([(b2, v[i])] + squares, dtype)
            top[i] = max(top[i], v[i]) if amsgrad else v[i]
            step = (
                Fraction(lr)
                * c1
                * Fraction(m[i])
                / (_root(c2 * Fraction(top[i])) + Fraction(eps))
            )
            exact = Fraction(x) - step
            if weight_decay and decoupled:
                exact -= Fraction(lr) * Fraction(weight_decay) * Fraction(x)
            p[i] = _nearest(exact, dtype) if exact else 0.0
        out.append(list(p))
    return out


def _run(values, grads, dtype, optimizer, **settings):
    p = mt.Tensor(np.asarray(values, dtype=dtype), dtype=dtype, requires_grad=True)
    step = optimizer([p], **settings)
    out = []
    for g in grads:
        p.grad = mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype)
        step.step()
        out.append(p.detach().numpy().tolist())
    return out


_SETTINGS = {
    "adam": (mt.optim.Adam, dict(lr=1e-3)),
    "adam large step": (mt.optim.Adam, dict(lr=0.1, betas=(0.8, 0.99), eps=1e-6)),
    "adam decayed": (mt.optim.Adam, dict(lr=1e-2, weight_decay=1e-2)),
    "amsgrad": (mt.optim.Adam, dict(lr=1e-2, amsgrad=True)),
    "adamw": (mt.optim.AdamW, dict(lr=1e-3, weight_decay=1e-2)),
    "adamw large decay": (mt.optim.AdamW, dict(lr=0.05, weight_decay=0.3)),
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", sorted(_SETTINGS))
def test_each_step_rounds_once(dtype, name):
    optimizer, settings = _SETTINGS[name]
    rng = np.random.default_rng(len(name))
    values = (rng.standard_normal(40) * 10.0 ** rng.uniform(-2, 2, 40)).astype(dtype)
    grads = [
        (rng.standard_normal(40) * 10.0 ** rng.uniform(-3, 3, 40)).astype(dtype)
        for _ in range(6)
    ]
    grads[2][::5] = 0.0
    got = _run(
        values.tolist(), [g.tolist() for g in grads], dtype, optimizer, **settings
    )
    want = _reference(
        values.tolist(),
        [g.tolist() for g in grads],
        dtype,
        settings["lr"],
        settings.get("betas", (0.9, 0.999)),
        settings.get("eps", 1e-8),
        settings.get("weight_decay", 0.0 if optimizer is mt.optim.Adam else 1e-2),
        settings.get("amsgrad", False),
        optimizer is mt.optim.AdamW,
    )
    for step, (a, b) in enumerate(zip(got, want)):
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if not _same(x, y)]
        assert not bad, (step, [(i, a[i], b[i]) for i in bad[:5]])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "optimizer, decayed", [("Adam", 0), ("AdamW", 0), ("AdamW", 1)]
)
def test_a_step_halfway_between_floats_rounds_to_even(dtype, optimizer, decayed):
    # With `g = 1 - eps` the first step is `1 - lr g / (|g| + eps)`, which is
    # `1 - lr + lr eps`, and `lr eps` is half a unit in the last place below
    # one: only the exact step can settle the tie, through a second moment's
    # bias correction of `1 / eps`, and it settles on the even `1 - lr`.
    # AdamW's decay `lr wd`, a whole unit, keeps the tie and its neighbour.
    j, k, bits = (10, 15, 24) if dtype == "float32" else (20, 34, 53)
    eps, lr = 2.0**-j, 2.0**-k
    settings = dict(lr=lr, betas=(0.5, 1 - eps), eps=eps, weight_decay=0.0)
    if decayed:
        settings["weight_decay"] = 2.0 ** (k - bits)
    got = _run([1.0], [[1 - eps]], dtype, getattr(mt.optim, optimizer), **settings)
    assert _same(got[0][0], 1 - lr), (got, 1 - lr)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("optimizer", ["Adam", "AdamW"])
@pytest.mark.parametrize(
    "grad", [3 * 2.0**-30, 5 * 2.0**-20, 7 * 2.0**-12, 9 * 2.0**-8]
)
@pytest.mark.parametrize("units", [3, 5, 7, 9])
def test_a_step_halfway_through_a_root_rounds_to_even(dtype, optimizer, grad, units):
    # With `eps = g` the first step is `lr g / (sqrt(g^2) + g)`, half the
    # rate, and an odd number of units in the last place below one as the
    # rate puts `1 - lr / 2` halfway between two floats. The root of `g^2`
    # and the reciprocal of `|g| + eps` are no powers of two, so no
    # truncated digits of theirs say which way the tie goes: the total is
    # compared with the halfway point exactly, and goes to the even float.
    unit = 2.0**-24 if dtype == "float32" else 2.0**-53
    settings = dict(
        lr=units * unit, betas=(0.5, 1 - 2.0**-10), eps=grad, weight_decay=0.0
    )
    got = _run([1.0], [[grad]], dtype, getattr(mt.optim, optimizer), **settings)
    want = _nearest(1 - Fraction(units * unit) / 2, dtype)
    assert _same(got[0][0], want), (got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("optimizer", ["Adam", "AdamW"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_step_that_cancels_its_parameter_leaves_positive_zero(dtype, optimizer, sign):
    # The first step `lr g / (sqrt(g^2) + eps)` is three quarters of the
    # rate for `g = 3` and `eps = 1`, exactly the parameter: the difference
    # is an exact zero, `+0` for either sign.
    lr = 2.0**-10
    settings = dict(lr=lr, betas=(0.5, 0.75), eps=1.0, weight_decay=0.0)
    values, grads = [sign * 0.75 * lr], [[sign * 3.0]]
    got = _run(values, grads, dtype, getattr(mt.optim, optimizer), **settings)
    assert _same(got[0][0], 0.0), got


@pytest.mark.parametrize(
    "grad, beta2, eps",
    [
        # The second moment rounds to zero and the first does not: the
        # denominator is `eps` alone, whose reciprocal is past float64's.
        (1e-200, 0.999, 5e-324),
        # The second moment one subnormal unit, its bias-corrected value a
        # unit and a half or more, which float64 holds only to its units.
        (2.7e-162, 1 / 3, 1e-300),
        (2.9e-162, 0.3, 1e-300),
        (3.3e-162, 0.4, 1e-300),
        (4.1e-162, 0.6, 1e-300),
    ],
)
def test_a_second_moment_among_the_subnormals(grad, beta2, eps):
    betas = (0.9, beta2)
    got = _run([1.0], [[grad]], "float64", mt.optim.Adam, lr=1e-3, betas=betas, eps=eps)
    want = _reference([1.0], [[grad]], "float64", 1e-3, betas, eps, 0.0, False, False)
    assert _same(got[0][0], want[0][0]), (got, want)
