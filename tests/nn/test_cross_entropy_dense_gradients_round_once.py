# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""cross_entropy's gradients against dense targets, against exact values.

For logits `z` and targets `t` along a row, the loss `-sum_c t_c log p_c`,
`p = softmax(z)`, has the slope `T p_c - t_c` in each logit, `T` the row's sum
of targets, and `-log p_c` in each target, each times the incoming gradient
and over the batch for a mean. Both were formed from the forward's rounded
probabilities and logarithms, and the incoming gradient over the batch itself
rounded: the logits' gradients up to 1960 ulps out in float64 and 1140 in
float32, a third to a half of them not the nearest, and where a soft target is
met, its two terms cancelling, all rounding, 2e18 ulps out in float64 and 9e8
in float32; the targets' up to 2 ulps. Each is now the float nearest its exact
value.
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
REDUCTIONS = ("mean", "sum", "none")
inf, nan = math.inf, math.nan


def _nearest(value, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even, signed as `value`."""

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


def _log1p(x: Decimal) -> Decimal:
    """`log(1 + x)` for `x` from zero up, to the context's precision."""

    if x < Decimal(10) ** -100:
        return x - x * x / 2 + x * x * x / 3
    return (1 + x).ln()


def _slopes(z, t, prec: int = 400):
    """A row's slopes in its logits, `T p_c - t_c`, and in its targets,
    `-log p_c`: exactly where its shares are equal, and otherwise to some
    10^-(prec - 20) of themselves, `-log p_c` as `log1p` of the others' share
    of the largest logit's less `z_c - max z`. An entry with no share has
    `-t_c` and `+inf`."""

    z = [float(v) for v in z]
    t = [Fraction(float(v)) for v in t]
    total = sum(t, Fraction(0))
    kept = [c for c, v in enumerate(z) if v > -math.inf]
    with decimal.localcontext(prec=prec, Emin=-(10**6), Emax=10**6):
        if all(z[c] == z[kept[0]] for c in kept):
            k = len(kept)
            logits = [
                total * Fraction(1, k) - w if c in kept else -w for c, w in enumerate(t)
            ]
            share = Fraction(Decimal(k).ln()) if k > 1 else Fraction(0)
            targets = [share if c in kept else math.inf for c in range(len(z))]
            return logits, targets
        top = max(z)
        e = [
            Decimal(0) if v == -math.inf else (Decimal(v) - Decimal(top)).exp()
            for v in z
        ]
        first = z.index(top)
        rest = sum((w for j, w in enumerate(e) if j != first), Decimal(0))
        whole = 1 + rest
        log_whole = _log1p(rest)
        logits = [total * Fraction(w / whole) - t[c] for c, w in enumerate(e)]
        targets = [
            (
                Fraction(log_whole - (Decimal(z[c]) - Decimal(top)))
                if c in kept
                else math.inf
            )
            for c in range(len(z))
        ]
        return logits, targets


def _gradients(z, t, dtype, reduction="sum", g=None, wanted=(True, True)):
    zi = mt.Tensor(np.asarray(z, dtype=dtype), dtype=dtype, requires_grad=wanted[0])
    ti = mt.Tensor(np.asarray(t, dtype=dtype), dtype=dtype, requires_grad=wanted[1])
    out = F.cross_entropy(zi, ti, reduction=reduction)
    if g is None:
        out.backward()
    else:
        out.backward(mt.Tensor(np.asarray(g, dtype=dtype), dtype=dtype))
    return [x.grad.numpy() if want else None for x, want in zip((zi, ti), wanted)]


def _want(slope, flow: float, n: int, dtype: str) -> float:
    """The gradient a slope gives: an exact zero `+0` times the incoming
    gradient, `+inf` that infinity times it, and otherwise the float nearest
    the slope times it over the count."""

    if slope == 0:
        return 0.0 * flow
    if slope == math.inf:
        return slope * flow
    return _nearest(slope * Fraction(flow) / n, dtype)


def _same(have: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(have)
    return have == want and math.copysign(1.0, have) == math.copysign(1.0, want)


def _check(z, t, dtype, reduction="sum", g=None):
    z = np.asarray(z, dtype=dtype)
    t = np.asarray(t, dtype=dtype)
    rows = z.shape[0]
    if g is None and reduction == "none":
        g = np.linspace(-1.5, 2.0, rows)
    gz, gt = _gradients(z, t, dtype, reduction, g)
    flows = np.ones(rows) if g is None else np.broadcast_to(np.asarray(g, dtype), rows)
    n = rows if reduction == "mean" else 1
    for i in range(rows):
        flow = float(flows[i])
        logits, targets = _slopes(z[i], t[i])
        for c in range(z.shape[1]):
            for which, slope, got in ((0, logits[c], gz), (1, targets[c], gt)):
                want = _want(slope, flow, n, dtype)
                have = float(got[i, c])
                assert _same(have, want), (which, i, c, z[i].tolist(), have, want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_gradients_are_the_nearest_floats(dtype, reduction):
    rng = np.random.default_rng(71)
    z = rng.standard_normal((30, 7)) * 3
    # Soft labels, unnormalized scores, and confident one-hot rows.
    _check(z, rng.dirichlet(np.ones(7), 30), dtype, reduction)
    _check(z, rng.random((30, 7)) * 5, dtype, reduction)
    hot = np.zeros((30, 7))
    k = rng.integers(0, 7, 30)
    hot[np.arange(30), k] = 1.0
    sure = z.copy()
    sure[np.arange(30), k] += 25
    _check(sure, hot, dtype, reduction)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_met_targets_leave_only_their_rounding(dtype, reduction):
    # Targets that are the row's own probabilities, rounded: `T p_c - t_c` is
    # what that rounding left, far below either term.
    rng = np.random.default_rng(73)
    z = (rng.standard_normal((30, 7)) * 3).astype(dtype)
    p = np.exp(z.astype(np.float64) - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    _check(z, p.astype(dtype), dtype, reduction)


@pytest.mark.parametrize("dtype", DTYPES)
def test_targets_of_any_size(dtype):
    rng = np.random.default_rng(79)
    z = rng.standard_normal((12, 6)) * 3
    for scale in (1e-30, 1e20):
        _check(z, rng.random((12, 6)) * scale, dtype, "sum")
    # Sizes far apart within a row, and rows of zeros.
    t = rng.random((12, 6)) * np.array([1e20, 1.0, 1e-30, 1e-5, 3.0, 1e10])
    t[::4] = 0.0
    _check(z, t, dtype, "mean")
    # Targets of both signs, some summing to zero, where `T p_c` vanishes and
    # leaves `-t_c` exactly.
    t = rng.standard_normal((12, 6))
    t[::3] = [1.0, -1.0, 0.25, -0.25, 0.0, 0.0]
    t[1::3] = [0.5, -0.5, 1e20, -1e20, 3.0, -3.0]
    _check(z, t, dtype, "none")


@pytest.mark.parametrize("dtype", DTYPES)
def test_spreads_far_past_the_exponential(dtype):
    # Logits whose exponentials, against the row's largest, fall below what a
    # pair of floats holds, below float64's subnormals, and past 2^-4299; and
    # an incoming gradient that brings them back.
    gaps = [0.0, -30.0, -650.0, -740.0, -800.0, -3000.0]
    z = [gaps, gaps[::-1], [g / 2 for g in gaps]]
    t = [[0.5, 0.25, 0.125, 0.0625, 0.03125, 0.03125]] * 3
    _check(z, t, dtype, "sum")
    _check(z, [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 3, dtype, "sum")
    if dtype == "float64":
        _check(z, t, dtype, "none", g=np.full(3, 1e300))
    rng = np.random.default_rng(83)
    _check(rng.standard_normal((10, 6)) * 300, rng.random((10, 6)), dtype, "sum")


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_class_past_the_exponential_without_a_target(dtype):
    # `T p_c` alone, below every float: a zero signed as `T g`, however little
    # of the targets' sum is left, and an exact zero where nothing is.
    z = [[0.0, -1.0, 2.0, -30.0, -2.5e4, -3000.0]] * 6
    few = 2.0**-40
    t = [
        [0.5, 0.25, 0.0, 0.0, 0.0, 0.0],
        [-0.5, 0.25, 0.0, 0.0, 0.0, 0.0],
        [1e20, -1e20, few, 0.0, 0.0, 0.0],
        [1e20, -1e20, -few, 0.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [1e20, 1.0, -1e20, -1.0, 0.0, 0.0],
    ]
    top = 1e300 if dtype == "float64" else 1e37
    for flow in (1.0, -1.5, top, -top, 1.0 / top):
        _check(z, t, dtype, "none", g=np.full(6, flow))


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_entries_ties_and_equal_shares(dtype):
    _check(
        [[0.5, -inf, 2.0, -inf], [1.0, 1.0, 0.0, 0.0], [-inf, 3.0, -inf, -inf]],
        [[0.25, 0.5, 2.0, 0.0], [0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.0, 1.0]],
        dtype,
    )
    # Equal shares give rational slopes, `(T - k t_c) / k`; here, times
    # `1 + 2^-52`, halfway points at `-3/4 (1 + 2^-52)`, which go to the even
    # float.
    tiny = 2.0**-52 if dtype == "float64" else 2.0**-23
    _check([[1.0] * 4], [[1.0, 0.0, 0.0, 0.0]], dtype, "none", g=[1.0 + tiny])
    exact = Fraction(3, 4) * (1 + Fraction(tiny))
    assert Fraction(_nearest(exact, dtype)) != exact
    # An entry without a share: `-t_c` in its logit, `+inf` in its target.
    gz, gt = _gradients([[0.0, -inf, 1.0]], [[0.2, 0.3, 0.5]], dtype)
    assert gz[0, 1] == _nearest(Fraction(-0.3), dtype)
    assert gt[0, 1] == inf
    # The `+inf`s share the mass, `p = [1/2, 1/2, 0]`; a row of `-inf` has none.
    gz, gt = _gradients([[inf, inf, 0.0]], [[0.25, 0.5, 0.25]], dtype)
    assert gz.tolist() == [[0.25, 0.0, -0.25]]
    assert gt[0, :2].tolist() == [_nearest(Fraction(Decimal(2).ln()), dtype)] * 2
    assert gt[0, 2] == inf
    gz, gt = _gradients([[-inf, -inf]], [[0.5, 0.25]], dtype)
    assert gz.tolist() == [[-0.5, -0.25]] and gt.tolist() == [[inf, inf]]


@pytest.mark.parametrize("dtype", DTYPES)
def test_zeros_infinities_and_nans(dtype):
    def signs(values):
        return [math.copysign(1.0, float(v)) for v in np.ravel(values)]

    # One class: `p = 1`, both slopes exact zeros, `+0` times the gradient.
    gz, gt = _gradients([[3.0], [-1e30]], [[0.7], [-2.0]], dtype, "none", [1.0, -1.0])
    assert gz.tolist() == [[0.0], [0.0]] and gt.tolist() == [[0.0], [0.0]]
    assert signs(gz) == [1.0, -1.0] and signs(gt) == [1.0, -1.0]
    # An incoming gradient of zero: each slope's sign, times it; an exact zero
    # slope, here `T / 3 - t_c` for equal shares, `+0` times it.
    z, t = [[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]], [[0.2, 0.3, 0.5], [1.0, 1.0, 1.0]]
    gz, gt = _gradients(z, t, dtype, "none", [-0.0, -0.0])
    assert signs(gz) == [1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    assert signs(gt) == [-1.0] * 6
    # An infinite one: the slopes' signs; NaN where a slope is an exact zero.
    gz, gt = _gradients(z, t, dtype, "none", [inf, inf])
    assert gz[0].tolist() == [-inf, -inf, inf] and np.isnan(gz[1]).all()
    assert gt.tolist() == [[inf] * 3] * 2
    gz, gt = _gradients(z, t, dtype, "none", [nan, 1.0])
    assert np.isnan(gz[0]).all() and np.isnan(gt[0]).all()
    # A NaN logit makes its row's gradients NaN; a NaN target its logits'.
    gz, gt = _gradients([[nan, 1.0], [0.0, 1.0]], [[0.5, 0.5], [nan, 0.5]], dtype)
    assert np.isnan(gz).all() and np.isnan(gt[0]).all() and np.isfinite(gt[1]).all()
    # An infinite target: the limit of `t_j (p_c - [j = c])` summed.
    gz, gt = _gradients([[0.0, 1.0, 2.0]], [[inf, 0.5, 0.25]], dtype)
    assert gz.tolist() == [[-inf, inf, inf]] and np.isfinite(gt).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_either_gradient_alone(dtype):
    rng = np.random.default_rng(89)
    z = rng.standard_normal((6, 5)) * 3
    t = rng.dirichlet(np.ones(5), 6)
    both = _gradients(z, t, dtype, "mean")
    alone = [
        _gradients(z, t, dtype, "mean", wanted=(True, False))[0],
        _gradients(z, t, dtype, "mean", wanted=(False, True))[1],
    ]
    for have, want in zip(alone, both):
        assert have.tolist() == want.tolist()


def test_a_class_axis_other_than_the_last():
    rng = np.random.default_rng(97)
    z = rng.standard_normal((4, 5, 3))
    t = rng.random((4, 5, 3))
    zi = mt.Tensor(z, requires_grad=True)
    ti = mt.Tensor(t, requires_grad=True)
    F.cross_entropy(zi, ti, reduction="mean").backward()
    gz, gt = zi.grad.numpy(), ti.grad.numpy()
    for i in range(4):
        for j in range(3):
            logits, targets = _slopes(z[i, :, j], t[i, :, j])
            for c in range(5):
                assert gz[i, c, j] == _nearest(logits[c] / 12, "float64")
                assert gt[i, c, j] == _nearest(targets[c] / 12, "float64")
