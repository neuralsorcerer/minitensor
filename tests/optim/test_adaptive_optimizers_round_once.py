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


def _halfway_settings(optimizer: str, grad: float, lr: float) -> dict:
    """Settings whose first step for `grad` is half the rate `lr`: `lr g /
    (|g| + eps)` with `eps = g`."""

    if optimizer == "Adagrad":
        return dict(lr=lr, eps=grad)
    if optimizer == "Adamax":
        return dict(lr=lr, betas=(0.5, 0.999), eps=grad)
    return dict(lr=lr, alpha=0.0, eps=grad)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("optimizer", ["Adagrad", "Adamax", "RMSprop"])
@pytest.mark.parametrize("grad", [3 * 2.0**-30, 7 * 2.0**-12])
@pytest.mark.parametrize("units", [3, 5, 7, 9])
def test_a_step_halfway_through_a_root_rounds_to_even(dtype, optimizer, grad, units):
    # Half the rate, an odd number of units in the last place below one,
    # puts `1 - lr / 2` halfway between two floats, through a root of `g^2`
    # -- Adamax's infinity norm `|g|` -- and a reciprocal of `|g| + eps`
    # that are no powers of two: the total is compared with the halfway
    # point exactly, and goes to the even float.
    unit = 2.0**-24 if dtype == "float32" else 2.0**-53
    settings = _halfway_settings(optimizer, grad, units * unit)
    got = _run([1.0], [[grad]], dtype, getattr(mt.optim, optimizer), **settings)
    want = _nearest(1 - Fraction(units * unit) / 2, dtype)
    assert _same(got[0][0], want), (got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("optimizer", ["Adagrad", "Adamax", "RMSprop"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_step_that_cancels_its_parameter_leaves_positive_zero(dtype, optimizer, sign):
    # The first step `lr g / (|g| + eps)` is three quarters of the rate for
    # `g = 3` and `eps = 1`, exactly the parameter: the difference is an
    # exact zero, `+0` for either sign.
    lr = 2.0**-10
    settings = _halfway_settings(optimizer, 1.0, lr)
    values, grads = [sign * 0.75 * lr], [[sign * 3.0]]
    got = _run(values, grads, dtype, getattr(mt.optim, optimizer), **settings)
    assert _same(got[0][0], 0.0), got


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "optimizer, settings",
    [
        ("Adagrad", dict(lr=1.0, eps=1e-30)),
        ("RMSprop", dict(lr=1.0, eps=1e-30)),
        ("RMSprop", dict(lr=1.0, eps=1e-30, centered=True)),
        ("RMSprop", dict(lr=0.5, eps=1e-30, momentum=0.9)),
    ],
)
def test_a_decay_that_all_but_cancels_the_gradient(dtype, optimizer, settings):
    # Each gradient is `-wd p` rounded to the dtype, so `g' = g + wd p` is
    # that rounding's error, a unit in the last place of `wd p` or less, and
    # the step divides it by the root of its own square. `wd p` rounded to
    # float64 is off by up to 2^-53 of itself, which is no small share of
    # `g'`: a step with `wd p` rounded first lands thousands of units in
    # the last place from the exact one.
    rng = np.random.default_rng(12)
    values = (1.0 + rng.integers(1, 2**20, 200) * 2.0**-23).astype(dtype)
    wd = 0.1 + 2.0**-44
    grads = [(-wd * values.astype(np.float64)).astype(dtype).tolist()]
    values = values.tolist()
    kind = getattr(mt.optim, optimizer)
    got = _run(values, grads, dtype, kind, weight_decay=wd, **settings)
    if optimizer == "Adagrad":
        want = _adagrad(values, grads, dtype, 1.0, 0.0, wd, 0.0, 1e-30)
    else:
        momentum = settings.get("momentum", 0.0)
        centered = settings.get("centered", False)
        lr = settings["lr"]
        want = _rmsprop(values, grads, dtype, lr, 0.99, 1e-30, wd, momentum, centered)
    _agree(got, want)


@pytest.mark.parametrize(
    "dtype, value, wd, eps",
    [
        ("float32", 2.0**-140, 2.0**-940, 2.0**-42),
        ("float64", 2.0**-600, 2.0**-600, 2.0**-100),
    ],
)
@pytest.mark.parametrize("optimizer", ["Adagrad", "RMSprop"])
def test_a_decay_whose_product_underflows(dtype, value, wd, eps, optimizer):
    # With no gradient `g' = wd p` lies below the least float64, which
    # takes it as zero, and its square below that again; the step
    # `lr g' / (sqrt(s) + eps)` does not, and moves the parameter by more
    # than it holds.
    lr = 2.0**899
    settings = dict(lr=lr, eps=eps, weight_decay=wd)
    kind = getattr(mt.optim, optimizer)
    got = _run([value], [[0.0]], dtype, kind, **settings)
    if optimizer == "Adagrad":
        want = _adagrad([value], [[0.0]], dtype, lr, 0.0, wd, 0.0, eps)
    else:
        want = _rmsprop([value], [[0.0]], dtype, lr, 0.99, eps, wd, 0.0, False)
    assert want[0][0] < 0, want
    _agree(got, want)


@pytest.mark.parametrize(
    "dtype, value, wd, grad, lr",
    [
        ("float32", 2.0**-140, 2.0**-940, 4097 * 2.0**-12, 1 + 2474 * 2.0**-36),
        ("float64", 2.0**-600, 2.0**-600, 94906267 * 2.0**-26, 1 + 2.0**-12),
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_square_halfway_between_floats_but_for_its_decay(
    dtype, value, wd, grad, lr, sign
):
    # `grad^2` lies exactly halfway between two floats, and `g'^2` past it
    # by about `2 grad wd p`, which lies below the least float64: its sign
    # alone says which of the two floats the accumulator is, and a step at
    # this rate tells them apart.
    eps = 2.0**-42
    settings = dict(lr=lr, eps=eps, weight_decay=wd)
    got = _run([sign * value], [[grad]], dtype, mt.optim.Adagrad, **settings)
    want = _adagrad([sign * value], [[grad]], dtype, lr, 0.0, wd, 0.0, eps)
    _agree(got, want)


def _squares_rounded_up(start: float, count: int) -> list:
    """The first `count` floats from `start` up whose squares rounded up."""

    picks, g = [], start
    while len(picks) < count:
        if Fraction(g * g) > Fraction(g) ** 2:
            picks.append(g)
        g = float(np.nextafter(g, 1.0))
    return picks


@pytest.mark.parametrize("eps", [1e-8, 1e-300])
def test_a_centered_variance_far_below_its_terms(eps):
    # With `alpha` zero the centered variance `v - c^2` of a gradient `g` is
    # `g^2`'s own rounding error: some units in the last place of `g^2`,
    # which float64 takes as zero, and below 2^-900, where pairs of floats
    # stop, so whole numbers take each step.
    grads = [_squares_rounded_up(1.2345e-140, 6)]
    values = [1.0] * len(grads[0])
    settings = dict(lr=0.01, alpha=0.0, eps=eps, centered=True)
    got = _run(values, grads, "float64", mt.optim.RMSprop, **settings)
    want = _rmsprop(values, grads, "float64", 0.01, 0.0, eps, 0.0, 0.0, True)
    _agree(got, want)
