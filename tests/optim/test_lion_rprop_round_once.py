# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lion's and Rprop's steps, each stored value the float nearest its exact
formula in the values stored before it, the hyperparameters read as given.

Lion stores `p' = p - lr (sign(b1 m + (1 - b1) g) + wd p)` and
`m' = b2 m + (1 - b2) g`, the sign that of the exact sum; Rprop each step
size `min(size eta_plus, step_max)` or `max(size eta_minus, step_min)` and
`p -+ size`. Written out in the dtype, a float32 parameter took every
coefficient at float32 -- `eta_plus=1.2` as `1.2000000477` -- the sign was
that of a rounded sum, and each operation rounded.
"""

from __future__ import annotations

import math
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


def _lion_reference(values, grads, dtype, lr, betas, weight_decay):
    b1, b2 = (Fraction(b) for b in betas)
    p, m, out = list(values), [0.0] * len(values), []
    for g in grads:
        for i, (x, d) in enumerate(zip(p, g)):
            c = b1 * Fraction(m[i]) + (1 - b1) * Fraction(d)
            sign = (c > 0) - (c < 0)
            terms = [(x,), (-lr, sign)]
            if weight_decay:
                terms.append((-lr, weight_decay, x))
            p[i] = _rounded(terms, dtype)
            m[i] = _rounded([(b2, m[i]), (1 - b2, d)], dtype)
        out.append(list(p))
    return out


def _rprop_reference(values, grads, dtype, lr, etas, step_sizes):
    shrink, grow = etas
    low, high = (_nearest(Fraction(b), dtype) for b in step_sizes)
    p = list(values)
    size = [_nearest(Fraction(lr), dtype)] * len(values)
    previous = [0.0] * len(values)
    out = []
    for g in grads:
        for i, d in enumerate(g):
            agreement = d * previous[i]
            if agreement > 0:
                size[i] = min(_nearest(Fraction(size[i]) * Fraction(grow), dtype), high)
                step = d
            elif agreement < 0:
                size[i] = max(
                    _nearest(Fraction(size[i]) * Fraction(shrink), dtype), low
                )
                step = 0.0
            else:
                step = d
            if step > 0:
                p[i] = _rounded([(p[i],), (-1, size[i])], dtype)
            elif step < 0:
                p[i] = _rounded([(p[i],), (size[i],)], dtype)
            previous[i] = step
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


def _agree(got, want):
    for step, (a, b) in enumerate(zip(got, want)):
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if not _same(x, y)]
        assert not bad, (step, [(i, a[i], b[i]) for i in bad[:5]])


def _data(dtype, seed, steps=6, n=40):
    rng = np.random.default_rng(seed)
    values = (rng.standard_normal(n) * 10.0 ** rng.uniform(-2, 2, n)).astype(dtype)
    grads = [
        (rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3, n)).astype(dtype)
        for _ in range(steps)
    ]
    grads[2][::5] = 0.0
    return values.tolist(), [g.tolist() for g in grads]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "settings",
    [
        dict(lr=1e-4),
        dict(lr=3e-3, betas=(0.8, 0.95), weight_decay=0.1),
    ],
)
def test_lion_steps_round_once(dtype, settings):
    values, grads = _data(dtype, 3)
    got = _run(values, grads, dtype, mt.optim.Lion, **settings)
    want = _lion_reference(
        values,
        grads,
        dtype,
        settings["lr"],
        settings.get("betas", (0.9, 0.99)),
        settings.get("weight_decay", 0.0),
    )
    _agree(got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "settings",
    [
        dict(lr=0.01),
        dict(lr=0.1, etas=(0.3, 1.7), step_sizes=(1e-3, 0.7)),
    ],
)
def test_rprop_steps_round_once(dtype, settings):
    values, grads = _data(dtype, 5, steps=8)
    # Steps that agree and reverse in turn, each sign taken from the data.
    for k, g in enumerate(grads):
        grads[k] = [v if (k + i) % 3 else -v for i, v in enumerate(g)]
    got = _run(values, grads, dtype, mt.optim.Rprop, **settings)
    want = _rprop_reference(
        values,
        grads,
        dtype,
        settings["lr"],
        settings.get("etas", (0.5, 1.2)),
        settings.get("step_sizes", (1e-6, 50.0)),
    )
    _agree(got, want)
