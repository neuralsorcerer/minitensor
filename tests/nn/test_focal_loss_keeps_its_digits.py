# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`focal_loss` and its gradients, each the float nearest its exact value.

The loss of a row is `alpha sum_c t_c (1 - p_c)^gamma (-ln p_c)`, `p` the
softmax of its logits. Taking `1 - p` as one less `exp(log_softmax(z))` made a
confident row's loss and gradient all rounding, 1.7e7 ulps out in float32 and
3e13 in float64; forming each class's `1 - p` from the others' probabilities
brought a float64 value to within `4 + 2 gamma` ulps. Now every value -- a
row's loss, the sum or mean of the rows' losses, and the gradients in the
logits and in the targets times the incoming gradient, over the count for a
mean -- is the float nearest the exact one, ties to even, in float32 and
float64 alike: for class-index and soft targets, targets of either sign, tied
logits, logits of `-inf`, and rows whose probabilities fall far below the
smallest float. An exact zero is `+0` times the incoming gradient; a value too
small for the format keeps the sign of the exact one.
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

_DIGITS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
_GAMMAS = [0.0, 0.5, 2.0, 3.7]
_REDUCTIONS = ["none", "sum", "mean"]
inf, nan = math.inf, math.nan


def _context():
    return decimal.localcontext(prec=100, Emin=-(10**7), Emax=10**7)


def _rounded(value, dtype: str, sign: float = 1.0) -> float:
    """The float nearest an exact value, ties to even; an exact zero is `+0`
    times `sign`, and a value that rounds to zero keeps its own sign."""

    if isinstance(value, float):
        return value
    if value == 0:
        return 0.0 * sign
    exact = abs(Fraction(value))
    digits, least, top = _DIGITS[dtype]
    e = exact.numerator.bit_length() - exact.denominator.bit_length()
    if Fraction(2) ** e > exact:
        e -= 1
    unit = Fraction(2) ** max(e - (digits - 1), least)
    near = round(exact / unit) * unit
    out = math.inf if near >= Fraction(2) ** top else float(near)
    return -out if value < 0 else out


def _same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _log1p(r: Decimal) -> Decimal:
    """`ln(1 + r)` to the working digits of itself, however small `r`."""

    with decimal.localcontext() as ctx:
        ctx.prec += max(0, -r.adjusted())
        return (1 + r).ln()


def _exact_row(z, t, alpha, gamma):
    """A row's loss and its gradients in the logits and in the targets, to the
    working digits. A logit of `-inf` is a class of probability zero, whose
    gradient in its target is `inf`, as is its loss if that target is not."""

    n = len(z)
    present = [c for c in range(n) if z[c] != -inf]
    top = max(z[c] for c in present)
    d = {c: Decimal(z[c]) - Decimal(top) for c in present}
    e = {c: d[c].exp() for c in present}
    first = next(c for c in present if z[c] == top)
    rest = sum((e[c] for c in present if c != first), Decimal(0))
    log_total = _log1p(rest)
    total = 1 + rest
    g, a = Decimal(gamma), Decimal(alpha)
    p, q, b, losses = {}, {}, {}, {}
    for c in range(n):
        if c not in e:
            p[c], q[c], b[c], losses[c] = Decimal(0), Decimal(1), Decimal(1), inf
            continue
        others = sum((e[k] for k in present if k != c), Decimal(0))
        p[c], q[c] = e[c] / total, others / total
        if others == 0:
            # The only class: `p = 1`, and `(1 + gamma)(1 - p)^gamma` its factor.
            losses[c], b[c] = Decimal(0), Decimal(1 if gamma == 0 else 0)
            continue
        minus_log = log_total - d[c]
        power = Decimal(1) if gamma == 0 else (g * q[c].ln()).exp()
        losses[c] = power * minus_log
        b[c] = power * (1 + g * e[c] / others * minus_log)
    infinite = [math.copysign(inf, t[c]) for c in range(n) if t[c] and c not in e]
    terms = (Decimal(t[c]) * losses[c] for c in present if t[c] != 0)
    loss = sum(infinite) if infinite else a * sum(terms, Decimal(0))
    # `p_j sum_{c != j} t_c b_c - t_j b_j (1 - p_j)`: no `1 - p` from one.
    logits = [
        a
        * (
            p[j] * sum((Decimal(t[c]) * b[c] for c in range(n) if c != j), Decimal(0))
            - Decimal(t[j]) * b[j] * q[j]
        )
        for j in range(n)
    ]
    targets = [x if isinstance(x, float) else a * x for x in losses.values()]
    return loss, logits, targets


def _run(z, t, alpha, gamma, dtype, reduction, up):
    x = mt.Tensor(z, dtype=dtype, requires_grad=True)
    soft = t.dtype != np.int64
    target = mt.Tensor(t, dtype=dtype if soft else "int64", requires_grad=soft)
    loss = F.focal_loss(x, target, alpha, gamma, reduction)
    loss.backward(mt.Tensor(up, dtype=dtype))
    values = np.atleast_1d(loss.numpy()).astype(np.float64)
    slopes = x.grad.numpy().astype(np.float64)
    target_slopes = target.grad.numpy().astype(np.float64) if soft else None
    mt.clear_autograd_graph()
    return values, slopes, target_slopes


def _check(z, t, alpha, gamma, dtype, rng, scale=1.0):
    """Every reduction of the rows `z` against targets `t` (class indices, or
    a value per class), with the incoming gradients drawn from `rng`, from a
    half to twice `scale` in size."""

    z = np.asarray(z, dtype=dtype)
    hard = np.asarray(t).dtype.kind == "i"
    t = np.asarray(t, dtype=np.int64 if hard else dtype)
    rows, n = z.shape
    dense = np.eye(n)[t] if hard else t.astype(np.float64)
    with _context():
        exact = [
            _exact_row(
                z[r].astype(np.float64).tolist(), dense[r].tolist(), alpha, gamma
            )
            for r in range(rows)
        ]
    for reduction in _REDUCTIONS:
        shape = (rows,) if reduction == "none" else ()
        sign = rng.choice([-1.0, 1.0], shape)
        up = (rng.uniform(0.5, 2.0, shape) * sign * scale).astype(dtype)
        values, slopes, target_slopes = _run(z, t, alpha, gamma, dtype, reduction, up)
        weights = up.astype(np.float64).reshape(-1)
        if reduction != "none":
            weights = np.repeat(weights, rows)
        divisor = rows if reduction == "mean" else 1
        with _context():
            if reduction == "none":
                wants = [_rounded(row[0], dtype) for row in exact]
            else:
                losses = [row[0] for row in exact]
                infinite = [x for x in losses if isinstance(x, float)]
                total = sum(infinite) if infinite else sum(losses) / divisor
                wants = [_rounded(total, dtype)]
            for k, want in enumerate(wants):
                assert _same(values[k], want), (reduction, k, values[k], want)
            for r in range(rows):
                w = float(weights[r])
                factor = Decimal(w) / divisor
                for c in range(n):
                    want = _rounded(exact[r][1][c] * factor, dtype, w)
                    assert _same(slopes[r, c], want), (
                        reduction,
                        r,
                        c,
                        slopes[r, c],
                        want,
                    )
                    if target_slopes is None:
                        continue
                    slope = exact[r][2][c]
                    want = slope * w if isinstance(slope, float) else slope * factor
                    want = _rounded(want, dtype, w)
                    assert _same(target_slopes[r, c], want), (reduction, r, c)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("gamma", _GAMMAS)
def test_class_index_targets(gamma, dtype):
    rng = np.random.default_rng(41)
    z = rng.standard_normal((24, 6)) * 3.0
    k = rng.integers(0, 6, 24)
    # Half the rows confident in their class, by up to thirty.
    z[:12][np.arange(12), k[:12]] = z[:12].max(axis=1) + rng.uniform(3.0, 30.0, 12)
    _check(z, k, 0.25, gamma, dtype, rng)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("gamma", _GAMMAS)
def test_soft_targets(gamma, dtype):
    # A soft target's gradient in a logit is two terms of opposite signs,
    # which cancel where they meet; the value is still the nearest.
    rng = np.random.default_rng(43)
    z = rng.standard_normal((24, 6)) * 4.0
    t = rng.dirichlet(np.ones(6), 24)
    t[:6] *= rng.choice([-1.0, 1.0], (6, 6))
    _check(z, t, 0.3, gamma, dtype, rng)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("gamma", _GAMMAS)
def test_ties_and_cancellation(gamma, dtype):
    rng = np.random.default_rng(47)
    z = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [3.0, -1.0, 3.0, -1.0, 3.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, -2.0, 0.5, 0.5],
        [2.0, 0.0, 0.0, 1.0, 2.0],
    ]
    t = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [0.5, -0.25, 0.25, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, -1.0, 0.5, 0.0, 0.0],
        [0.0, 1.0, -1.0, 0.0, 0.0],
    ]
    _check(z, t, 0.5, gamma, dtype, rng)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("gamma", _GAMMAS)
def test_far_logits(gamma, dtype):
    # Probabilities below the smallest float, a row certain of its class to
    # the last bit, and classes of probability zero, with and without a target.
    rng = np.random.default_rng(53)
    z = [
        [0.0, -700.0, -30.0, 5.0],
        [0.0, -650.0, -800.0, -900.0],
        [10.0, -3000.0, 0.0, 1.0],
        [0.0, -800.0, 800.0, -inf],
        [0.0, -inf, 1.0, -inf],
        [-inf, 2.0, 2.0, -inf],
        [-inf, 3.0, -inf, -inf],
        [0.0, -inf, 1.0, 2.0],
    ]
    t = [
        [0.1, 0.0, 0.4, 0.5],
        [1.0, 0.0, 0.0, 0.0],
        [0.3, 0.0, 0.3, 0.4],
        [0.0, 0.0, 1.0, 0.0],
        [0.5, 0.0, 0.5, 0.0],
        [0.0, 0.3, 0.7, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
    ]
    _check(z, t, 0.25, gamma, dtype, rng)


@pytest.mark.parametrize("gamma", [1.1, 1.3, 1.7])
def test_a_vanishing_term_times_a_huge_factor(gamma):
    # A class certain to within 2^-490 has `(1 - p)^gamma (-ln p)` below
    # float64's normals, and a huge target or incoming gradient brings the
    # loss and its slopes back among them, every bit of them.
    rng = np.random.default_rng(59)
    z = [[0.0, -320.0], [0.0, -330.0], [0.0, -340.0], [0.0, -345.0]]
    t = [[2.0**600, 0.0], [2.0**300, 0.0], [1.0, 0.0], [0.5, 0.0]]
    _check(z, t, 0.25, gamma, "float64", rng, scale=2.0**600)


def test_a_confident_float32_row_loses_nothing():
    # Every other probability is below float64's smallest, and the loss in
    # the target class is zero; the others' are `800 alpha` and `1600 alpha`.
    x = mt.Tensor(np.array([[0.0, -800.0, 800.0]]), dtype="float32")
    t = mt.Tensor(np.array([[0.0, 0.0, 1.0]]), dtype="float32", requires_grad=True)
    loss = F.focal_loss(x, t, 0.25, 2.0, "none")
    loss.backward(mt.Tensor(np.ones(1), dtype="float32"))
    assert loss.tolist() == [0.0]
    assert t.grad.tolist() == [[200.0, 400.0, 0.0]]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_ends(dtype):
    # A logit of `+inf` takes all of the mass, and its class's loss is zero,
    # two of them share it; a NaN makes its row NaN; a row of `-inf` has no
    # class of any probability.
    z = np.array(
        [[inf, 0.0, 1.0], [inf, inf, 0.0], [nan, 0.0, 1.0], [-inf, -inf, -inf]]
    )
    target = mt.Tensor(np.array([0, 1, 2, 0]), dtype="int64")
    x = mt.Tensor(z, dtype=dtype, requires_grad=True)
    loss = F.focal_loss(x, target, 0.25, 2.0, "none")
    loss.backward(mt.Tensor(np.ones(4), dtype=dtype))
    got = loss.tolist()
    half = _rounded(Decimal("0.0625") * Decimal(2).ln(), dtype)
    assert got[0] == 0.0 and got[1] == half and math.isnan(got[2]) and got[3] == inf
    grad = x.grad.tolist()
    assert grad[0] == [0.0, 0.0, 0.0]
    assert all(math.isnan(v) for v in grad[2])
    assert grad[3] == [-0.25, 0.0, 0.0]
    mt.clear_autograd_graph()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_empty_and_non_finite_incoming_gradients(dtype):
    empty = mt.Tensor(np.zeros((0, 3)), dtype=dtype)
    none = mt.Tensor(np.zeros(0), dtype="int64")
    assert math.isnan(F.focal_loss(empty, none, 0.25, 2.0, "mean").item())
    assert F.focal_loss(empty, none, 0.25, 2.0, "sum").item() == 0.0
    assert F.focal_loss(empty, none, 0.25, 2.0, "none").shape == (0,)
    for up in (0.0, -0.0, inf, -inf, nan):
        x = mt.Tensor(np.array([[0.0, 1.0]]), dtype=dtype, requires_grad=True)
        target = mt.Tensor(np.array([0]), dtype="int64")
        F.focal_loss(x, target, 0.25, 2.0, "none").backward(
            mt.Tensor(np.array([up]), dtype=dtype)
        )
        # The exact gradients are `-s` and `s`, times the incoming one.
        want = [-1.0 * up, 1.0 * up] if not math.isnan(up) else None
        got = x.grad.tolist()[0]
        if want is None:
            assert all(math.isnan(v) for v in got)
        else:
            assert all(_same(g, w) for g, w in zip(got, want)), (up, got)
        mt.clear_autograd_graph()
