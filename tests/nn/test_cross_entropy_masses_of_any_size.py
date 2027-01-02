# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""`cross_entropy` over class weights, and scores a class, of any size.

A weighted mean is over the exact total of the weights kept, whatever that
takes to hold: weights thirty powers of ten apart, weights that all but cancel,
and weights whose total passes every float though the mean does not. Those fell
back to `log_softmax` and `nll_loss`, each rounded on its own; with smoothing,
some gave NaN for a mean that is an ordinary float, and some raised.

A slope too small for any float is not a zero, and one past every float is not
an infinity: an incoming gradient that is infinite, or zero, meets the exact
sign and size of each.
"""

from __future__ import annotations

import decimal
import functools
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

_FORMATS = {"float32": (24, -149, 128), "float64": (53, -1074, 1024)}
DTYPES = ["float32", "float64"]
IGNORE = -100
INF, NAN = math.inf, math.nan

LOGITS = [[0.5, -1.0, 2.0], [1.0, 0.25, -0.5], [0.0, 3.0, 1.0], [0.75, 0.75, 0.75]]
TARGETS = [[0, 1, 2, 1], [0, 0, 0, 0], [0, 1, 2, IGNORE]]


def _largest(dtype: str) -> float:
    return float(np.finfo(dtype).max)


def _weights(dtype: str) -> dict[str, list[float]]:
    """Class weights that two floats do not add up to, or that no float does."""

    top, least = _largest(dtype), float(np.finfo(dtype).smallest_subnormal)
    digits, _, past = _FORMATS[dtype]
    far, step = past - 24, 2.0 ** (past - digits)
    return {
        "far apart": [1e30, 1.0, 1e-30],
        "at both ends": [2.0**far, 1.0, 2.0**-far],
        "the largest": [top, top, top],
        "all but the largest": [top, top / 2, 1.0],
        "large and negative": [-step / 2, step - top, -1.25 * step],
        "cancelling": [1.0, -1.0, 2.0**-far],
        "subnormal": [least, 1001 * least, 3 * least],
    }


NAMES = list(_weights("float64"))


def _nearest(value: Fraction, dtype: str) -> float:
    """The float of `dtype` nearest `value`, ties to even; one that is too
    small for any is a zero of its own sign, and an exact zero a positive one."""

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
    return sign * (INF if rounded >= Fraction(2) ** top else float(rounded))


@functools.lru_cache(maxsize=None)
def _shares(z, digits):
    """Each `d_c = z_c - max(z)` exactly, and `exp(d_c)` and the logarithm of
    their sum to so many digits."""

    top = max(Fraction(v) for v in z)
    depths = [Fraction(v) - top for v in z]
    with decimal.localcontext(prec=digits, Emax=10**6, Emin=-(10**6)):
        shares = [Decimal(d.numerator) / Decimal(d.denominator) for d in depths]
        shares = [d.exp() for d in shares]
        log = sum(shares).ln()
    return depths, [Fraction(share) for share in shares], Fraction(log)


def _row(z, masses, digits):
    """A row's `sum_c m_c (log S - d_c)`, and each `sum(m) p_c - m_c` formed from
    the other classes, where nothing cancels."""

    depths, shares, log = _shares(tuple(z), digits)
    whole = sum(shares)
    loss = sum(m * (log - d) for m, d in zip(masses, depths, strict=True))
    slopes = []
    for c, m in enumerate(masses):
        rest = sum(other for j, other in enumerate(masses) if j != c)
        away = sum(share for j, share in enumerate(shares) if j != c)
        slopes.append((rest * shares[c] - m * away) / whole)
    return loss, slopes


def _smoothed(masses, smoothing, spread):
    """`masses` less `smoothing` of them, and that much over the classes, of
    `spread` where that is the classes' weights."""

    e, n = Fraction(smoothing), len(masses)
    return [(1 - e) * m + e * s / n for m, s in zip(masses, spread, strict=True)]


def _same(got, want):
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want)
    np.testing.assert_array_equal(got, want)
    told = ~np.isnan(want)
    np.testing.assert_array_equal(np.signbit(got[told]), np.signbit(want[told]))


def _answer(loss, logits, dtype, flow=None):
    """The loss and the slopes in the logits under the incoming gradient."""

    if flow is None:
        loss.backward()
    else:
        loss.backward(mt.tensor(np.asarray(flow, dtype=dtype)))
    assert str(loss.dtype) == str(logits.grad.dtype) == dtype
    return loss.numpy(), logits.grad.numpy()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("smoothing", [0.0, 0.1, 1.0])
@pytest.mark.parametrize("name", NAMES)
def test_every_weighted_answer_is_the_nearest_float(dtype, smoothing, name):
    weights = [float(np.dtype(dtype).type(w)) for w in _weights(dtype)[name]]
    exact = [Fraction(w) for w in weights]
    flow = [1.0, -0.75, 3.0, 0.1]
    flow = [float(np.dtype(dtype).type(g)) for g in flow]
    for targets in TARGETS:
        rows = []
        for z, t in zip(LOGITS, targets, strict=True):
            if t == IGNORE:
                rows.append((Fraction(0), [Fraction(0)] * 3))
                continue
            masses = [exact[c] if c == t else Fraction(0) for c in range(3)]
            rows.append(_row(z, _smoothed(masses, smoothing, exact), 900))
        total = sum(exact[t] for t in targets if t != IGNORE)
        for reduction in ("none", "sum", "mean"):
            x = mt.tensor(np.array(LOGITS, dtype=dtype), requires_grad=True)
            loss = F.cross_entropy(
                x,
                mt.tensor(np.array(targets)),
                reduction,
                weight=mt.tensor(np.array(weights, dtype=dtype)),
                label_smoothing=smoothing,
            )
            over = total if reduction == "mean" else Fraction(1)
            if reduction == "none":
                got = _answer(loss, x, dtype, flow)
                want = [_nearest(row, dtype) for row, _ in rows]
                scales = [Fraction(g) for g in flow]
            else:
                got = _answer(loss, x, dtype)
                want = _nearest(sum(row for row, _ in rows) / over, dtype)
                scales = [1 / over] * len(rows)
            _same(got[0], want)
            _same(
                got[1],
                [
                    [_nearest(slope * scale, dtype) for slope in slopes]
                    for (_, slopes), scale in zip(rows, scales, strict=True)
                ],
            )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", NAMES)
def test_alike_logits_lose_the_logarithm_of_their_count(dtype, name):
    """Whatever the weights: a mean of equal losses is that loss."""

    weight = mt.tensor(np.array(_weights(dtype)[name], dtype=dtype))
    want = float(np.dtype(dtype).type(math.log(3.0)))
    for targets in TARGETS:
        loss = F.cross_entropy(
            mt.tensor(np.full((4, 3), 7.25, dtype=dtype)),
            mt.tensor(np.array(targets)),
            weight=weight,
        )
        assert loss.item() == want


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_a_mean_over_weights_that_add_up_to_nothing(dtype, smoothing):
    """An infinity of the losses' sign, and slopes that are no number at all."""

    for weights, want in (
        ([1.0, -1.0, 5.0], INF),
        ([-1.0, 1.0, 5.0], -INF),
        ([0.0, 0.0, 0.0], NAN),
    ):
        # The first row loses more than the second, and the third is left out.
        x = mt.tensor(
            np.array([[0.0, 9.0, 0.0], [0.0, 9.0, 0.0], [1.0, 2.0, 3.0]], dtype=dtype),
            requires_grad=True,
        )
        loss = F.cross_entropy(
            x,
            mt.tensor([0, 1, IGNORE]),
            weight=mt.tensor(np.array(weights, dtype=dtype)),
            label_smoothing=smoothing,
        )
        value, slopes = _answer(loss, x, dtype)
        _same(value, want)
        _same(slopes, [[NAN] * 3, [NAN] * 3, [0.0] * 3])


@pytest.mark.parametrize("dtype", DTYPES)
def test_an_infinite_or_missing_weight_reaches_its_own_class(dtype):
    def run(weights, reduction, smoothing=0.0):
        x = mt.tensor(np.array(LOGITS, dtype=dtype), requires_grad=True)
        loss = F.cross_entropy(
            x,
            mt.tensor([0, 1, IGNORE, 2]),
            reduction,
            weight=mt.tensor(np.array(weights, dtype=dtype)),
            label_smoothing=smoothing,
        )
        return _answer(loss, x, dtype, np.ones(4) if reduction == "none" else None)

    for big in (INF, -INF):
        plain = run([1.0, 1.0, 2.0], "none")
        loss, slopes = run([1.0, big, 2.0], "none")
        assert loss.tolist() == [plain[0][0], big, 0.0, plain[0][3]]
        _same(slopes[[0, 2, 3]], plain[1][[0, 2, 3]])
        assert slopes[1].tolist() == [big, -big, big]
        # Over an infinite total every other row's share is nothing.
        loss, slopes = run([1.0, big, 2.0], "mean")
        assert math.isnan(loss)
        assert np.isnan(slopes[1]).all() and not np.any(slopes[[0, 2, 3]])
        # Smoothed, it has a share of every row kept.
        loss, slopes = run([1.0, big, 2.0], "none", 0.1)
        assert loss.tolist() == [big, big, 0.0, big]
        assert slopes[[0, 1, 3]].tolist() == [[big, -big, big]] * 3
        assert not np.any(slopes[2])
    loss, slopes = run([1.0, NAN, 2.0], "none")
    assert np.isnan(loss).tolist() == [False, True, False, False]
    assert np.isnan(slopes).all(axis=1).tolist() == [False, True, False, False]
    loss, slopes = run([1.0, NAN, 2.0], "none", 0.1)
    assert np.isnan(loss).tolist() == [True, True, False, True]
    assert loss[2] == 0.0 and not np.any(slopes[2])


# Rows whose slopes are ordinary, below every float, and exactly zero.
ROWS = [
    [0.0, -800.0, 3.0],
    [700.0, -800.0, -50.0],
    [0.25, 0.25, 0.25],
    [1.0, -INF, 0.5],
    [0.0, 1.0, -1.0],
]
WAYS = {
    "class": ([1, 1, 1], None, 0.0),
    "weighted": ([2, -3, Fraction(1, 2)], True, 0.0),
    "smoothed": ([1, 1, 1], None, 0.25),
    "weighted and smoothed": ([2, -3, Fraction(1, 2)], True, 0.25),
    "scores": ([Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)], False, 0.0),
    "even scores": ([2, 2, 2], False, 0.0),
    "smoothed scores": ([-3, 0, 4], False, 0.5),
    "only smoothing": ([-3, 0, 4], False, 1.0),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("way", WAYS)
def test_infinite_and_zero_gradients_meet_the_exact_slopes(dtype, way):
    weights, by_class, smoothing = WAYS[way]
    weights = [Fraction(w) for w in weights]
    for z in ROWS:
        # A class without a share moves nothing, and its own slope is its
        # mass's.
        kept = [v != -INF for v in z]
        for t in range(3) if by_class is not False else [None]:
            masses = [
                w if t is None or c == t else Fraction(0) for c, w in enumerate(weights)
            ]
            spread = weights if t is not None else [Fraction(1)] * 3
            masses = _smoothed(masses, smoothing, spread)
            finite = [v if keep else -5000.0 for v, keep in zip(z, kept)]
            _, slopes = _row(finite, masses, 1700)
            slopes = [
                slope if keep else -mass
                for slope, mass, keep in zip(slopes, masses, kept)
            ]
            # What is below 1e-1600 stands for that class alone.
            sizes = [0 if abs(s) < Fraction(1, 10**1600) else s for s in slopes]
            for flow in (INF, -INF, 0.0, -0.0):
                x = mt.tensor(np.array([z], dtype=dtype), requires_grad=True)
                given = np.array([[float(w) for w in weights]], dtype=dtype)
                loss = F.cross_entropy(
                    x,
                    mt.tensor(given if t is None else np.array([t])),
                    "none",
                    weight=mt.tensor(given[0]) if by_class else None,
                    label_smoothing=smoothing,
                )
                _, got = _answer(loss, x, dtype, [flow])
                for slope, value in zip(sizes, got[0].tolist(), strict=True):
                    if slope == 0:
                        want = flow * 0.0
                        assert value == want or math.isnan(value + want)
                    else:
                        want = -flow if slope < 0 else flow
                        _same(value, want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "scores",
    [
        ["top", "top", 0.3],
        ["top", "top", "-top"],
        ["top", 0.1, 0.3],
        ["top", "top", "-half"],
        ["-top", "half", 1.0],
    ],
)
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_scores_as_large_as_floats_are(dtype, scores, smoothing):
    """Their sum passes the range, where the loss and the slopes may not."""

    top = _largest(dtype)
    sizes = {"top": top, "-top": -top, "half": top / 2, "-half": -top / 2}
    scores = [float(np.dtype(dtype).type(sizes.get(v, v))) for v in scores]
    logits = [float(np.dtype(dtype).type(v)) for v in (0.3, -0.1, 0.2)]
    masses = _smoothed([Fraction(v) for v in scores], smoothing, [Fraction(1)] * 3)
    loss, slopes = _row(logits, masses, 700)
    for flow in (1.0, 2.0**-20):
        x = mt.tensor(np.array([logits], dtype=dtype), requires_grad=True)
        t = mt.tensor(np.array([scores], dtype=dtype), requires_grad=True)
        got = F.cross_entropy(x, t, "none", label_smoothing=smoothing)
        value, grad = _answer(got, x, dtype, [flow])
        _same(value, [_nearest(loss, dtype)])
        _same(grad, [[_nearest(s * Fraction(flow), dtype) for s in slopes]])
        # A score's own slope is the class's `-log p`, whatever the scores.
        e = 1 - Fraction(smoothing)
        each = [
            _row(logits, [Fraction(int(j == c)) for j in range(3)], 700)[0]
            for c in range(3)
        ]
        want = [[_nearest(e * v * Fraction(flow), dtype) for v in each]]
        _same(t.grad.numpy(), want)
