# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""CTC's loss and slopes are each the value of their dtype nearest the exact one.

The reference runs the forward and backward recursions in `decimal` at sixty
digits, in the linear domain with each step's largest log probability taken
out, so that nothing underflows: every loss, every reduction of them, and
every slope under any incoming gradient is checked against the float nearest
it, ties to even, not against a tolerance.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

PRECISION = 60
FLOOR = Decimal(-(10**15))


def _context():
    context = decimal.Context(prec=PRECISION)
    context.Emin = decimal.MIN_EMIN
    context.Emax = decimal.MAX_EMAX
    return context


def _reference(rows, target, blank=0):
    """The exact loss of one sample and its slopes, `(loss, slopes)`: `+inf`
    and `None` where no path spells the target."""
    with localcontext(_context()):
        extended = [blank]
        for symbol in target:
            extended += [symbol, blank]
        width, steps = len(extended), len(rows)
        if steps == 0:
            return (Decimal(0) if width == 1 else Decimal("Infinity")), None
        used = sorted(set(extended))
        shift, factors = [], []
        for row in rows:
            top = max(row[c] for c in used)
            if top == -math.inf:
                return Decimal("Infinity"), None
            shift.append(Decimal(top))
            # A difference past -10^15, whose exponential is past decimal's
            # range, as -10^15: still above zero, and far below the rest.
            factors.append(
                {
                    c: (
                        Decimal(0)
                        if row[c] == -math.inf
                        else max(Decimal(row[c]) - Decimal(top), FLOOR).exp()
                    )
                    for c in used
                }
            )
        skip = [s >= 2 and extended[s] != extended[s - 2] for s in range(width)]
        alpha = [[Decimal(0)] * width for _ in range(steps)]
        alpha[0][0] = factors[0][extended[0]]
        if width > 1:
            alpha[0][1] = factors[0][extended[1]]
        for t in range(1, steps):
            for s in range(width):
                total = alpha[t - 1][s]
                if s >= 1:
                    total += alpha[t - 1][s - 1]
                if skip[s]:
                    total += alpha[t - 1][s - 2]
                alpha[t][s] = total * factors[t][extended[s]]
        p = alpha[-1][-1] + (alpha[-1][-2] if width > 1 else 0)
        if p == 0:
            return Decimal("Infinity"), None
        loss = -(sum(shift) + p.ln())
        beta = [[Decimal(0)] * width for _ in range(steps)]
        beta[-1][-1] = Decimal(1)
        if width > 1:
            beta[-1][-2] = Decimal(1)
        for t in range(steps - 2, -1, -1):
            for s in range(width):
                total = beta[t + 1][s] * factors[t + 1][extended[s]]
                if s + 1 < width:
                    total += beta[t + 1][s + 1] * factors[t + 1][extended[s + 1]]
                if s + 2 < width and skip[s + 2]:
                    total += beta[t + 1][s + 2] * factors[t + 1][extended[s + 2]]
                beta[t][s] = total
        slopes = [[Decimal(0)] * len(rows[0]) for _ in range(steps)]
        for t in range(steps):
            for s in range(width):
                slopes[t][extended[s]] -= alpha[t][s] * beta[t][s] / p
        return loss, slopes


def _nearest(value, dtype):
    """The float of `dtype` nearest a Decimal, ties to even, as a float.

    A value within `10^-45` of itself of a halfway point is taken as on it:
    sixty digits leave the reference that near a value exactly on one, as
    where a slope's paths split evenly, and nothing else comes so near.
    """
    if value.is_infinite():
        return math.copysign(math.inf, value)
    if value == 0:
        return 0.0
    if value.adjusted() < -400:
        return math.copysign(0.0, value)
    digits, least, top = (53, -1022, 1024) if dtype == np.float64 else (24, -126, 128)
    exact = Fraction(value)
    sign, exact = (-1 if exact < 0 else 1), abs(exact)
    power = max(exact.numerator.bit_length() - exact.denominator.bit_length(), least)
    while power > least and Fraction(2) ** power > exact:
        power -= 1
    while Fraction(2) ** (power + 1) <= exact:
        power += 1
    quantum = Fraction(2) ** (power - digits + 1)
    scaled = exact / quantum
    whole = scaled.numerator // scaled.denominator
    rest = scaled - whole
    if abs(rest - Fraction(1, 2)) * quantum <= exact / 10**45:
        rest = Fraction(1, 2)
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2 == 1):
        whole += 1
    if whole * quantum >= Fraction(2) ** top:
        return sign * math.inf
    return float(sign * whole * quantum)


def _same(got, want):
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _run(logs, targets, input_lengths, reduction, dtype, upstream, **kwargs):
    width = max([len(row) for row in targets] + [1])
    padded = np.zeros((len(targets), width), dtype=np.int64)
    for b, row in enumerate(targets):
        padded[b, : len(row)] = row
    x = mt.Tensor(logs.astype(dtype), requires_grad=True)
    loss = mt.nn.ctc_loss(
        x,
        mt.Tensor(padded),
        mt.Tensor(np.asarray(input_lengths, dtype=np.int64)),
        mt.Tensor(np.asarray([len(row) for row in targets], dtype=np.int64)),
        reduction=reduction,
        **kwargs,
    )
    loss.backward(mt.Tensor(np.asarray(upstream, dtype=dtype)))
    values = np.atleast_1d(loss.numpy()).astype(np.float64).tolist()
    return values, x.grad.numpy().astype(np.float64)


def _check(logs, targets, input_lengths, reduction, dtype, upstream, **kwargs):
    """Every loss and slope against the nearest float to the exact one."""
    values, slopes = _run(
        logs, targets, input_lengths, reduction, dtype, upstream, **kwargs
    )
    zero_infinity = kwargs.get("zero_infinity", False)
    found = []
    for b, row in enumerate(targets):
        rows = [[float(v) for v in logs[t, b]] for t in range(input_lengths[b])]
        loss, each = _reference(rows, row)
        if zero_infinity and loss.is_infinite():
            loss, each = Decimal(0), None
        found.append((loss, each))
    per = [max(len(row), 1) if reduction == "mean" else 1 for row in targets]
    whole = len(targets) if reduction == "mean" else 1
    if reduction == "none":
        wanted = [_nearest(loss, dtype) for loss, _ in found]
    elif any(loss.is_infinite() for loss, _ in found):
        wanted = [math.inf]
    else:
        with localcontext(_context()):
            total = sum(loss / n for (loss, _), n in zip(found, per)) / whole
        wanted = [_nearest(total, dtype)]
    for got, want in zip(values, wanted):
        assert _same(got, want), (reduction, dtype, got, want)
    steps, batch, classes = logs.shape
    # The incoming gradient as the backward pass reads it, in the dtype.
    upstream = np.asarray(upstream, dtype=dtype).astype(np.float64).reshape(-1)
    for b in range(batch):
        g = float(upstream[b if reduction == "none" else 0])
        plain = g != 0 and math.isfinite(g)
        _, each = found[b]
        for t in range(steps):
            for c in range(classes):
                if each is None or t >= input_lengths[b]:
                    want = 0.0 * g
                else:
                    with localcontext(_context()):
                        exact = each[t][c] * Decimal(g if plain else 1.0)
                        exact /= per[b] * whole
                    if exact == 0:
                        want = 0.0 * g
                    elif plain:
                        want = math.copysign(_nearest(exact, dtype), exact)
                    else:
                        at_one = math.copysign(_nearest(exact, np.float64), exact)
                        want = float(np.asarray(at_one * g).astype(dtype))
                assert _same(slopes[t, b, c], want), (t, b, c, slopes[t, b, c], want)


def _log_softmax(z):
    top = z.max(axis=-1, keepdims=True)
    return z - top - np.log(np.exp(z - top).sum(axis=-1, keepdims=True))


def _case(seed, dtype):
    rng = np.random.default_rng(seed)
    batch, steps, classes = (int(v) for v in rng.integers((1, 1, 2), (4, 10, 6)))
    scale = float(rng.choice([1.0, 4.0, 30.0]))
    logs = _log_softmax(rng.standard_normal((steps, batch, classes)) * scale)
    logs = logs.astype(dtype).astype(np.float64)
    lengths = [steps] + [int(rng.integers(1, steps + 1)) for _ in range(batch - 1)]
    targets = [
        [int(v) for v in rng.integers(1, classes, int(rng.integers(0, n // 2 + 1)))]
        for n in lengths
    ]
    return rng, logs, targets, lengths


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("seed", range(6))
def test_every_loss_and_slope_is_the_nearest_float(seed, reduction, dtype):
    rng, logs, targets, lengths = _case(seed, dtype)
    if reduction == "none":
        upstream = [
            float(np.asarray(v, dtype=dtype)) for v in rng.normal(0, 3, len(targets))
        ]
    else:
        upstream = float(np.asarray(rng.normal(0, 3), dtype=dtype))
    _check(logs, targets, lengths, reduction, dtype, upstream)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("steps", [4, 13, 40])
def test_counts_of_paths_round_exactly(steps, dtype):
    # Every factor one: the shares are counts of paths, whole numbers, and a
    # slope a ratio of two of them.
    logs = np.full((steps, 1, 3), -math.log(3.0)).astype(dtype).astype(np.float64)
    _check(logs, [[1, 2]], [steps], "none", dtype, [1.0])
    _check(logs, [[1, 1]], [steps], "mean", dtype, -2.5)


def test_a_loss_just_past_a_float32_halfway_point_rounds_up():
    # One path: class 1, then the blank twice, every other class impossible.
    # The loss is 1 + 2^-24 + 2^-60 exactly, which float64 would round to
    # the float32 halfway point 1 + 2^-24 and float32 then down to 1.
    logs = np.full((3, 1, 3), -np.inf)
    logs[0, 0, 1], logs[1, 0, 0], logs[2, 0, 0] = -1.0, -(2.0**-24), -(2.0**-60)
    values, _ = _run(logs, [[1]], [3], "none", np.float32, [1.0])
    assert values == [1.0 + 2.0**-23]
    _check(logs, [[1]], [3], "none", np.float32, [1.0])


def _tiny(dtype):
    """Three of the dtype's least subnormal: halved, a halfway point."""
    return 3 * 2.0 ** (-149 if dtype == np.float32 else -1074)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_target_one_path_spells_is_a_sum_of_log_probabilities(dtype):
    # No path holds the larger classes at their steps, so each step's factor
    # is one and the loss minus the path's log probabilities, rounded once:
    # 1 + 3 2^-24 is a float32 halfway point and goes to the even 1 + 2^-22.
    # Its slopes are -g / n outright, -g / 2 halfway between two subnormals.
    logs = np.zeros((2, 2, 3))
    logs[0, 0], logs[1, 0] = [0.0, -1.0, 0.0], [0.0, 2.0, -3 * 2.0**-24]
    logs[0, 1] = [0.5, -2.0, 0.25]
    targets = [[1, 2], [1]]
    values, _ = _run(logs, targets, [2, 1], "none", dtype, [1.0, 1.0])
    assert values == [1.0 + (2.0**-22 if dtype == np.float32 else 3 * 2.0**-24), 2.0]
    _check(logs, targets, [2, 1], "none", dtype, [1.0, -2.0])
    _check(logs, targets, [2, 1], "mean", dtype, _tiny(dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_step_every_path_crosses_on_one_class(dtype):
    # The blank is impossible at step 1, which leaves the target's symbol:
    # its slope there is -g / n however the steps around it weigh the paths.
    rng = np.random.default_rng(7)
    logs = _log_softmax(rng.standard_normal((3, 2, 3)) * 2)
    logs[1, :, 0] = -np.inf
    logs = logs.astype(dtype).astype(np.float64)
    _check(logs, [[1], [2]], [3, 3], "mean", dtype, _tiny(dtype))
    _check(logs, [[1], [2]], [3, 3], "none", dtype, [1.0, -0.75])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_paths_that_split_evenly_give_an_exact_half(dtype):
    # Target [1, 2] over three steps, the blank impossible at the middle one:
    # four paths, two through each class there, weighed alike by the mirror
    # between the first step and the last. Each of those slopes is exactly
    # -g / 2, here halfway between two subnormals, and goes to the even one.
    logs = np.zeros((3, 1, 3))
    logs[0, 0], logs[1, 0], logs[2, 0] = (
        [-1.0, 0.0, 0.0],
        [-np.inf, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
    )
    _, slopes = _run(logs, [[1, 2]], [3], "none", dtype, [_tiny(dtype)])
    even = -2 * _tiny(dtype) / 3
    assert slopes[1, 0, 1] == slopes[1, 0, 2] == even
    _check(logs, [[1, 2]], [3], "none", dtype, [_tiny(dtype)])


def test_a_loss_of_exactly_zero_is_positive_zero():
    logs = np.full((2, 1, 2), -np.inf)
    logs[0, 0, 1], logs[1, 0, 0] = 0.0, 0.0
    values, slopes = _run(logs, [[1]], [2], "none", np.float64, [1.0])
    assert values == [0.0] and math.copysign(1.0, values[0]) == 1.0
    _check(logs, [[1]], [2], "sum", np.float64, 1.0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mask", [-1e4, -3e3, -1e9, -1e30])
def test_masked_classes_keep_every_digit(mask, dtype):
    # A class masked at every step, and another at one step. Past -2^34 a
    # factor is dropped where the other paths leave it 1200 bits below them.
    rng = np.random.default_rng(3)
    logs = _log_softmax(rng.standard_normal((7, 2, 5)))
    logs[:, :, 3] = mask
    logs[2, 0, 1] = mask
    logs = logs.astype(dtype).astype(np.float64)
    targets = [[1, 2], [2, 4] if abs(mask) > 2.0**34 else [3, 1]]
    _check(logs, targets, [7, 7], "none", dtype, [1.0, -0.5])
    _check(logs, targets, [7, 7], "mean", dtype, 1.0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_and_infinite_upstream_gradients(dtype):
    # The slope at one, rounded to float64, times the gradient: a signed
    # zero, an infinity, or NaN against an exact zero.
    rng = np.random.default_rng(11)
    logs = _log_softmax(rng.standard_normal((5, 4, 4)) * 3)
    logs = logs.astype(dtype).astype(np.float64)
    targets = [[1, 2], [3], [1, 1], [2]]
    _check(logs, targets, [5, 5, 5, 5], "none", dtype, [0.0, -0.0, math.inf, -math.inf])
    _check(logs, targets, [5, 5, 5, 5], "none", dtype, [math.nan, 1e-30, 3e30, -7.0])


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("zero_infinity", [False, True])
def test_unreachable_and_empty_targets(reduction, zero_infinity):
    rng = np.random.default_rng(5)
    logs = _log_softmax(rng.standard_normal((3, 4, 4)))
    targets = [[1, 1, 1], [2], [], []]
    upstream = [1.0, -2.0, 0.5, 3.0] if reduction == "none" else 0.75
    _check(
        logs,
        targets,
        [3, 3, 3, 0],
        reduction,
        np.float64,
        upstream,
        zero_infinity=zero_infinity,
    )
