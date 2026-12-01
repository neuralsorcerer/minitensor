# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`poisson_nll_loss`'s gradients against exact values.

In the input the slope is `exp(x) - t` for a log-rate and `1 - t / (x + eps)`
for a rate; in the count `-x` or `-log(x + eps)`, with Stirling's
`log t + 1 / (2 t)` beside it for a count above one where `full` asks for
it. Each was formed in float64 within some three ulps, times the incoming
gradient over a rounded divisor and rounded again: a fifth to a third of the
float64 gradients were not the float nearest the exact ones. Each is now the
float nearest the exact slope times the incoming gradient over the count.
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
DTYPES = ("float32", "float64")


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even."""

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


def _slopes(x: float, t: float, log_input: bool, full: bool, eps: float):
    """The exact slopes in the input and in the count, to the context's
    precision; the rate's in the input as a fraction."""

    X, T = Decimal(x), Decimal(t)
    if log_input:
        if abs(x) < 1e-20:
            # `e^x - 1` from its series, exactly to within `x^5`, which no
            # rounding of these values can see.
            u = Fraction(x)
            of_x = u + u**2 / 2 + u**3 / 6 + u**4 / 24 - (Fraction(t) - 1)
        else:
            of_x = Fraction(X.exp() - T)
        of_t = -X
    else:
        of_x = 1 - Fraction(t) / (Fraction(x) + Fraction(eps))
        of_t = -(X + Decimal(eps)).ln()
    if full and t > 1:
        of_t += T.ln() + 1 / (2 * T)
    return of_x, Fraction(of_t)


def _check(x, t, dtype, log_input, full, eps, reduction, upstream=None):
    x = np.asarray(x, dtype=np.float64).astype(dtype)
    t = np.asarray(t, dtype=np.float64).astype(dtype)
    xi = mt.Tensor(x, dtype=dtype, requires_grad=True)
    ti = mt.Tensor(t, dtype=dtype, requires_grad=True)
    loss = F.poisson_nll_loss(xi, ti, log_input, full, eps, reduction)
    if reduction == "none":
        g = np.asarray(upstream, dtype=np.float64).astype(dtype)
        loss.backward(mt.Tensor(g, dtype=dtype))
        scales = [Fraction(float(v)) for v in g]
    else:
        loss.backward()
        scales = [Fraction(1, x.size if reduction == "mean" else 1)] * x.size
    got = (xi.grad.numpy().astype(np.float64), ti.grad.numpy().astype(np.float64))
    with decimal.localcontext(prec=80, Emax=10**6, Emin=-(10**6)):
        for k in range(x.size):
            exact = _slopes(float(x[k]), float(t[k]), log_input, full, eps)
            for which in (0, 1):
                product = exact[which] * scales[k]
                # A slope of exactly zero gives a zero signed as the
                # incoming gradient.
                want = (
                    0.0 * float(scales[k]) if product == 0 else _nearest(product, dtype)
                )
                value = got[which][k]
                assert value == want and math.copysign(1, value) == math.copysign(
                    1, want
                ), (which, float(x[k]), float(t[k]), value, want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log_input", [True, False])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_gradients(dtype, log_input, full, reduction):
    rng = np.random.default_rng(1451 + 2 * log_input + full)
    for _ in range(6):
        n = int(rng.integers(1, 60))
        t = np.round(rng.random(n) * rng.choice([2.0, 8.0, 50.0]))
        if log_input:
            x = rng.standard_normal(n) * rng.choice([0.5, 3.0])
        else:
            x = rng.random(n) * rng.choice([1.0, 10.0]) + 1e-3
        _check(x, t, dtype, log_input, full, 1e-8, reduction, rng.standard_normal(n))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("full", [False, True])
def test_log_rates_near_and_far(dtype, full):
    # Just either side of each count's logarithm, where `exp(x) - t` all but
    # cancels; exactly at the fit of a count of one; and far out on either
    # side, with incoming gradients small enough to keep a far slope finite.
    xs, ts = [], []
    for count in (1.0, 2.0, 3.0, 7.0, 100.0):
        at = np.array(math.log(count), dtype=dtype)
        for steps in (-2, -1, 0, 1, 2):
            v = at
            for _ in range(abs(steps)):
                v = np.nextafter(v, np.array(math.copysign(np.inf, steps), dtype=dtype))
            xs.append(float(v))
            ts.append(count)
    g = [1.0, -0.5, 3.0, 1e-3, -2.0] * 5
    _check(xs, ts, dtype, True, full, 1e-8, "none", g)
    if dtype == "float64":
        x = [0.0, 0.0, 709.5, 1000.0, -700.0, -3000.0, 1e-300]
        g = [2.0, -1.0, 1e-300, 1e-310, 1.0, -1.0, 1.0]
    else:
        x = [0.0, 0.0, 80.0, 100.0, -80.0, -105.0, 1e-38]
        g = [2.0, -1.0, 1e-30, 1e-40, 1.0, -1.0, 1.0]
    t = [1.0, 1.0, 3.0, 2.0, 0.0, 0.0, 1.0]
    _check(x, t, dtype, True, full, 1e-8, "none", g)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("eps", [1e-8, 0.25, 0.0])
def test_rates_at_their_edges(dtype, full, eps):
    # A rate whose shifted value is one, whose slope is zero, tiny and far.
    x = [3.0, 1.0 - eps, 0.75, 1e-3, 5.0, 0.5, 2.0, 1e-30 + eps]
    t = [3.0, 4.0, 0.0, 2.0, 5.0, 7.0, 2.0, 1.0]
    tiny = 1e-200 if dtype == "float64" else 1e-30
    g = [1.0, -1.0, 2.0, 0.5, -3.0, 1.0, tiny, 1.0]
    _check(x, t, dtype, False, full, eps, "none", g)
