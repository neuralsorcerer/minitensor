# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""SGD's steps, each stored value the float nearest its exact formula.

A step reads the stored parameter `p`, its gradient `g` and its velocity
`v`, takes the hyperparameters as they were given -- a float32 parameter's
`lr=0.1` is the float64 `0.1`, not the float32 nearest it -- and stores

    v' = mu v + (1 - dampening) (g + wd p)     (g + wd p on the first step)
    p' = p - lr v'                             (with momentum)
    p' = p - lr (g + wd p) - lr mu v'          (with Nesterov's)
    p' = p - lr (g + wd p)                     (without momentum)

each rounded once. Written out in the dtype, the decayed gradient, each
product, each sum and the step had rounded on their own, after a float32
parameter's hyperparameters had rounded to float32.

A weight decay of zero has no term at all, so an infinite parameter stays
infinite rather than meeting `0 · inf`. A sum that is exactly zero is
negative only where every product in it, the parentheses above multiplied
out, is a negative zero; one that rounds to zero keeps the exact sum's sign.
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


def _sign(factor) -> int:
    if isinstance(factor, Fraction):
        return -1 if factor < 0 else 1
    return -1 if math.copysign(1.0, factor) < 0 else 1


def _rounded(terms, dtype: str) -> float:
    """The float nearest the exact sum of the products of `terms`; a sum
    that is exactly zero is negative only where every product is a negative
    zero."""

    exact = sum((math.prod(Fraction(f) for f in t) for t in terms), Fraction(0))
    if exact:
        return _nearest(exact, dtype)
    zeros = all(any(f == 0 for f in t) for t in terms)
    negative = all(math.prod(_sign(f) for f in t) < 0 for t in terms)
    return -0.0 if zeros and negative else 0.0


def _reference(
    values,
    grads,
    dtype,
    lr,
    momentum=0.0,
    dampening=0.0,
    weight_decay=0.0,
    nesterov=False,
):
    """The parameters after each step, each value from the stored ones."""

    undamped = 1 - Fraction(dampening)
    p, v, out = list(values), None, []
    for g in grads:
        new_p, new_v = [], []
        for i, (x, d) in enumerate(zip(p, g)):
            decays = bool(weight_decay)
            if momentum:
                if v is None:
                    u = _rounded([(d,)] + [(weight_decay, x)] * decays, dtype)
                else:
                    terms = [(momentum, v[i]), (undamped, d)]
                    terms += [(undamped, weight_decay, x)] * decays
                    u = _rounded(terms, dtype)
                new_v.append(u)
            if momentum and not nesterov:
                terms = [(x,), (-lr, u)]
            else:
                terms = [(x,), (-lr, d)] + [(-lr, weight_decay, x)] * decays
                if momentum:
                    terms.append((-lr, momentum, u))
            new_p.append(_rounded(terms, dtype))
        p, v = new_p, (new_v if momentum else None)
        out.append(p)
    return out


def _run(values, grads, dtype, **settings):
    p = mt.Tensor(np.asarray(values, dtype=dtype), dtype=dtype, requires_grad=True)
    optimizer = mt.optim.SGD([p], **settings)
    out = []
    for g in grads:
        p.grad = mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype)
        optimizer.step()
        out.append(p.detach().numpy().tolist())
    return out


def _agree(got, want):
    for step, (a, b) in enumerate(zip(got, want)):
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if not _same(x, y)]
        assert not bad, (step, [(i, a[i], b[i]) for i in bad[:5]])


_SETTINGS = {
    "plain": dict(lr=0.1),
    "decayed": dict(lr=0.01, weight_decay=1e-4),
    "momentum": dict(lr=0.1, momentum=0.9),
    "dampened": dict(lr=0.05, momentum=0.9, dampening=0.1, weight_decay=5e-4),
    "nesterov": dict(lr=0.1, momentum=0.9, weight_decay=1e-2, nesterov=True),
    "nesterov undecayed": dict(lr=0.3, momentum=0.5, nesterov=True),
}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", list(_SETTINGS))
def test_steps(dtype, name):
    settings = _SETTINGS[name]
    rng = np.random.default_rng(len(name) + (dtype == "float32"))

    def draw():
        scale = 10.0 ** rng.uniform(-3, 3, 300)
        return (rng.standard_normal(300) * scale).astype(dtype)

    values, grads = draw(), [draw() for _ in range(3)]
    got = _run(values, grads, dtype, **settings)
    want = _reference(values.tolist(), [g.tolist() for g in grads], dtype, **settings)
    _agree(got, want)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("lr", [0.1, 0.01, 0.2, 0.05, 0.001])
def test_steps_a_hair_from_halfway(dtype, lr):
    # `g` is an odd number of half units over the decimal `lr`, so that
    # `1 - lr g` would be halfway between two floats below one; the float64
    # `lr` is a hair above that decimal, and every step lands a hair below
    # halfway and rounds down. Rounding `lr g` first lands on the halfway
    # point itself, where a tie goes to the even float, down half the time;
    # and the float32 nearest 0.01 lies below it.
    bits = 24 if dtype == "float32" else 53
    unit = Fraction(1, 2**bits)
    k = range(40)
    grads = [[float((j + Fraction(1, 2)) * unit / Fraction(str(lr))) for j in k]]
    got = _run([1.0] * 40, grads, dtype, lr=lr)
    assert got[0] == [float(1 - (j + 1) * unit) for j in k]
    _agree(got, _reference([1.0] * 40, grads, dtype, lr=lr))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize(
    "settings",
    [
        dict(lr=0.1),
        dict(lr=0.1, weight_decay=0.5),
        dict(lr=0.1, momentum=0.9),
        dict(lr=0.1, momentum=0.9, dampening=0.25, weight_decay=0.5),
        dict(lr=0.1, momentum=0.9, weight_decay=0.5, nesterov=True),
    ],
)
def test_zeros(dtype, settings):
    # Every pairing of signed zeros, through two steps: each new zero is
    # negative only where every product of its sum is a negative zero.
    values = [0.0, 0.0, -0.0, -0.0]
    grads = [[0.0, -0.0, 0.0, -0.0], [-0.0, 0.0, 0.0, -0.0]]
    got = _run(values, grads, dtype, **settings)
    _agree(got, _reference(values, grads, dtype, **settings))
    # `-0 - lr · 0`: both products negative zeros.
    assert _same(_run([-0.0], [[0.0]], dtype, lr=0.1)[0][0], -0.0)


def test_a_step_that_rounds_to_zero_keeps_the_exact_sign():
    # The float64 `0.01` is a hair above 1/100, and the step from the least
    # positive float overshoots it by some 2e-17 of it: a negative number
    # far too small for any float, which rounds to a negative zero.
    for dtype, least in [("float32", 2.0**-149), ("float64", 5e-324)]:
        got = _run([least, -least], [[100 * least, -100 * least]], dtype, lr=0.01)
        assert all(map(_same, got[0], [-0.0, 0.0])), (dtype, got)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_values_that_are_not_finite(dtype):
    inf, nan = math.inf, math.nan
    # A zero weight decay has no term: an infinite parameter stays infinite.
    assert _run([inf, -inf], [[1.0, 1.0]], dtype, lr=0.1)[0] == [inf, -inf]
    momentum = _run([inf, 1.0], [[1.0, 2.0], [1.0, 2.0]], dtype, lr=0.1, momentum=0.9)
    assert momentum[1][0] == inf
    assert momentum[1][1] == _reference([1.0], [[2.0], [2.0]], dtype, 0.1, 0.9)[1][0]
    # With one, `inf - lr wd inf` is NaN.
    assert math.isnan(_run([inf], [[1.0]], dtype, lr=0.1, weight_decay=0.5)[0][0])
    # An infinite gradient steps to an infinity, and a NaN one to NaN.
    got = _run([1.0, 1.0, nan], [[inf, nan, 1.0]], dtype, lr=0.1)[0]
    assert got[0] == -inf and math.isnan(got[1]) and math.isnan(got[2])
    # A step past the largest float is an infinity.
    top = float(np.finfo(dtype).max)
    assert _run([top, -top], [[-top, top]], dtype, lr=1.0)[0] == [inf, -inf]


def test_a_parameter_past_the_parallel_threshold():
    # Above 2^17 elements a parameter steps in chunks across the pool: the
    # same values as smaller ones stepped on the calling thread, and each
    # the float nearest its formula.
    rng = np.random.default_rng(5)
    n, part = 200_000, 50_000
    values = rng.standard_normal(n).astype(np.float32)
    grads = [rng.standard_normal(n).astype(np.float32) for _ in range(2)]
    settings = dict(lr=0.01, momentum=0.9, weight_decay=1e-4)
    whole = _run(values, grads, "float32", **settings)[-1]
    parts = []
    for start in range(0, n, part):
        piece = slice(start, start + part)
        parts += _run(values[piece], [g[piece] for g in grads], "float32", **settings)[
            -1
        ]
    assert whole == parts
    for i in rng.integers(0, n, 100).tolist():
        want = _reference(
            [float(values[i])], [[float(g[i])] for g in grads], "float32", **settings
        )
        assert _same(whole[i], want[-1][0]), i
