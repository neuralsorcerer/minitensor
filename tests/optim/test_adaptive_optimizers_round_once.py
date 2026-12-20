# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adagrad's, Adamax's and RMSprop's steps, each stored value the float
nearest its exact formula in the values stored before it, the
hyperparameters read as given, `g' = g + wd p`:

    Adagrad   s' = s + g'^2
              p' = p - lr / (1 + (t - 1) lr_decay) g' / (sqrt(s') + eps)
    Adamax    m' = b1 m + (1 - b1) g'
              u' = max(b2 u, |g'|)          each rounded once
              p' = p - lr / (1 - b1^t) m' / (u' + eps)
    RMSprop   v' = a v + (1 - a) g'^2
              c' = a c + (1 - a) g'         (centered)
              b' = mu b + g' / (sqrt(v' - c'^2) + eps)
              p' = p - lr b'                (with momentum)
              p' = p - lr g' / (sqrt(v' - c'^2) + eps)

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
    bits, least, top = (52, -1074, 1024) if dtype == "float64" else (23, -149, 128)
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - bits, least)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** top else float(rounded))


def _round(value: Fraction, dtype: str) -> float:
    return _nearest(value, dtype) if value else 0.0


def _root(value: Fraction) -> Fraction:
    with localcontext() as context:
        context.prec = 60
        return Fraction((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


def _gradient(d, wd, x) -> Fraction:
    return Fraction(d) + Fraction(wd) * Fraction(x)


def _adagrad(values, grads, dtype, lr, lr_decay, wd, initial, eps):
    p = list(values)
    s = [_round(Fraction(initial), dtype)] * len(p)
    out = []
    for t, g in enumerate(grads, start=1):
        rate = Fraction(lr) / (1 + (t - 1) * Fraction(lr_decay))
        for i, d in enumerate(g):
            gd = _gradient(d, wd, p[i])
            s[i] = _round(Fraction(s[i]) + gd * gd, dtype)
            step = rate * gd / (_root(Fraction(s[i])) + Fraction(eps))
            p[i] = _round(Fraction(p[i]) - step, dtype)
        out.append(list(p))
    return out


def _adamax(values, grads, dtype, lr, betas, eps, wd):
    b1, b2 = (Fraction(b) for b in betas)
    p, m, u, out = list(values), [0.0] * len(values), [0.0] * len(values), []
    for t, g in enumerate(grads, start=1):
        for i, d in enumerate(g):
            gd = _gradient(d, wd, p[i])
            m[i] = _round(b1 * Fraction(m[i]) + (1 - b1) * gd, dtype)
            u[i] = max(_round(b2 * Fraction(u[i]), dtype), abs(_round(gd, dtype)))
            step = (
                Fraction(lr)
                / (1 - b1**t)
                * Fraction(m[i])
                / (Fraction(u[i]) + Fraction(eps))
            )
            p[i] = _round(Fraction(p[i]) - step, dtype)
        out.append(list(p))
    return out


def _rmsprop(values, grads, dtype, lr, alpha, eps, wd, momentum, centered):
    a = Fraction(alpha)
    n = len(values)
    p, v, c, b, out = list(values), [0.0] * n, [0.0] * n, [0.0] * n, []
    for g in grads:
        for i, d in enumerate(g):
            gd = _gradient(d, wd, p[i])
            v[i] = _round(a * Fraction(v[i]) + (1 - a) * gd * gd, dtype)
            if centered:
                c[i] = _round(a * Fraction(c[i]) + (1 - a) * gd, dtype)
            below = _root(Fraction(v[i]) - Fraction(c[i]) ** 2) + Fraction(eps)
            if momentum:
                b[i] = _round(Fraction(momentum) * Fraction(b[i]) + gd / below, dtype)
                p[i] = _round(Fraction(p[i]) - Fraction(lr) * Fraction(b[i]), dtype)
            else:
                p[i] = _round(Fraction(p[i]) - Fraction(lr) * gd / below, dtype)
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


def _data(dtype, seed, steps=6, n=40):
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
    "settings",
    [
        dict(lr=0.01),
        dict(lr=0.1, lr_decay=0.01, weight_decay=1e-2, initial_accumulator_value=0.1),
    ],
)
def test_adagrad_steps_round_once(dtype, settings):
    values, grads = _data(dtype, 7)
    got = _run(values, grads, dtype, mt.optim.Adagrad, **settings)
    want = _adagrad(
        values,
        grads,
        dtype,
        settings["lr"],
        settings.get("lr_decay", 0.0),
        settings.get("weight_decay", 0.0),
        settings.get("initial_accumulator_value", 0.0),
        1e-10,
    )
    _agree(got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "settings",
    [dict(lr=0.002), dict(lr=0.01, betas=(0.8, 0.99), eps=1e-6, weight_decay=0.05)],
)
def test_adamax_steps_round_once(dtype, settings):
    values, grads = _data(dtype, 8)
    got = _run(values, grads, dtype, mt.optim.Adamax, **settings)
    want = _adamax(
        values,
        grads,
        dtype,
        settings["lr"],
        settings.get("betas", (0.9, 0.999)),
        settings.get("eps", 1e-8),
        settings.get("weight_decay", 0.0),
    )
    _agree(got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "settings",
    [
        dict(lr=0.01),
        dict(lr=0.01, alpha=0.9, weight_decay=1e-2),
        dict(lr=0.01, centered=True),
        dict(lr=0.005, momentum=0.9),
        dict(lr=0.005, momentum=0.5, centered=True, weight_decay=1e-3, eps=1e-6),
    ],
)
def test_rmsprop_steps_round_once(dtype, settings):
    values, grads = _data(dtype, 9)
    got = _run(values, grads, dtype, mt.optim.RMSprop, **settings)
    want = _rmsprop(
        values,
        grads,
        dtype,
        settings["lr"],
        settings.get("alpha", 0.99),
        settings.get("eps", 1e-8),
        settings.get("weight_decay", 0.0),
        settings.get("momentum", 0.0),
        settings.get("centered", False),
    )
    _agree(got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("optimizer", ["Adagrad", "Adamax"])
def test_a_step_halfway_between_floats_rounds_to_even(dtype, optimizer):
    # With `g = 1 - eps` the step is `1 - lr g / (|g| + eps)`, which is
    # `1 - lr + lr eps`, and `lr eps` is half a unit in the last place below
    # one: only the exact step can settle the tie, and it settles on the even
    # `1 - lr`.  Adagrad's rate is halved by its decay on the second step,
    # after a zero gradient; Adamax's first moment is corrected by `1 / eps`.
    j, k = (10, 15) if dtype == "float32" else (20, 34)
    eps, lr = 2.0**-j, 2.0**-k
    if optimizer == "Adagrad":
        grads, settings = [[0.0], [1 - eps]], dict(lr=2 * lr, lr_decay=1.0, eps=eps)
    else:
        grads, settings = [[1 - eps]], dict(lr=lr, betas=(1 - eps, 0.999), eps=eps)
    got = _run([1.0], grads, dtype, getattr(mt.optim, optimizer), **settings)
    assert _same(got[-1][0], 1 - lr), (got, 1 - lr)
