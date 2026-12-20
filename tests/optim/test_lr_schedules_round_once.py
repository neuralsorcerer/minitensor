# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Learning-rate schedules, each rate the float64 nearest its formula's exact
value, ties to even:

    StepLR, ExponentialLR, MultiStepLR   b * gamma^n
    CosineAnnealingLR                   eta + (b - eta) * (1 + cos(pi t / T)) / 2
    LinearWarmupLR                      b * t / W
    PolynomialDecayLR                   end + (b - end) * (1 - t / T)^p

Taken in float64, each rate was rounded several times: once for each
multiplication of a power, `pi t / T` before its cosine, `t / W` before its
product, and `1 - t / T` before its power.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

import minitensor as mt

_PRECISION = 90
_TINY = 2.0**-1074


def _same(got: float, want: float) -> bool:
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _nearest(value: Fraction) -> float:
    """The float64 nearest `value`, ties to even; `+0` for an exact zero."""

    if not value:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    unit = Fraction(2) ** max(exponent - 52, -1074)
    rounded = round(magnitude / unit) * unit
    return sign * (math.inf if rounded >= Fraction(2) ** 1024 else float(rounded))


def _pi() -> Decimal:
    """`pi` to the context's precision, by its arcsine series at a half."""

    total, term, n = Decimal(3), Decimal(3), 0
    while True:
        n += 1
        term = term * (2 * n - 1) ** 2 / (8 * n * (2 * n + 1))
        if total + term == total:
            return total
        total += term


def _cos(x: Decimal) -> Decimal:
    total, term, n = Decimal(1), Decimal(1), 0
    while True:
        n += 1
        term = -term * x * x / ((2 * n - 1) * (2 * n))
        if total + term == total:
            return total
        total += term


def _root(n: int, j: int) -> int | None:
    """The `2^j`-th root of `n` where it is a whole number."""

    for _ in range(j):
        r = math.isqrt(n)
        if r * r != n:
            return None
        n = r
    return n


def _power(q: Fraction, p: float) -> Fraction | Decimal:
    """`q^p`: exactly where it is rational, else to `_PRECISION` digits."""

    exponent = Fraction(p)
    j = exponent.denominator.bit_length() - 1
    top, bottom = _root(q.numerator, j), _root(q.denominator, j)
    if top is not None and bottom is not None:
        return Fraction(top, bottom) ** exponent.numerator
    with localcontext() as context:
        context.prec = _PRECISION
        return (Decimal(p) * (Decimal(q.numerator) / q.denominator).ln()).exp()


def _optimizer(lr: float):
    return mt.optim.SGD([mt.zeros((1,), requires_grad=True)], lr)


def _decayed(base: float, gamma: float, n: int) -> float:
    return _nearest(Fraction(base) * Fraction(gamma) ** n)


@pytest.mark.parametrize("base", [1.0, 0.1, 3e-4])
@pytest.mark.parametrize("gamma", [0.9, 0.1, 0.95, 1 / 3, 0.999])
def test_exponential_rates_round_once(base, gamma):
    scheduler = mt.optim.ExponentialLR(_optimizer(base), gamma)
    for n in [1, 2, 3, 7, 10, 50, 100, 1000]:
        assert _same(scheduler.get_lr(n), _decayed(base, gamma, n)), n


@pytest.mark.parametrize("gamma", [0.9, 0.7, 1 / 3])
def test_step_and_milestone_rates_round_once(gamma):
    base = 0.3
    step = mt.optim.StepLR(_optimizer(base), 3, gamma)
    milestones = [2, 5, 9, 10, 14, 15, 21]
    multi = mt.optim.MultiStepLR(_optimizer(base), milestones, gamma)
    for t in range(30):
        assert _same(step.get_lr(t), _decayed(base, gamma, t // 3)), t
        count = sum(t >= m for m in milestones)
        assert _same(multi.get_lr(t), _decayed(base, gamma, count)), t


def test_a_decay_onto_a_halfway_point_rounds_to_even():
    # `3 * 2^-1075` lies halfway between the two least subnormals; the even
    # one is `2^-1073`. Rounded first, `0.5^1075` was already zero.
    scheduler = mt.optim.ExponentialLR(_optimizer(3.0), 0.5)
    assert _same(scheduler.get_lr(1075), 2.0**-1073)
    assert _same(scheduler.get_lr(1076), _TINY)
    assert _same(scheduler.get_lr(1077), 0.0)


def test_a_growing_rate_reaches_past_float64():
    scheduler = mt.optim.ExponentialLR(_optimizer(_TINY), 2.0)
    assert _same(scheduler.get_lr(2000), 2.0**926)
    assert scheduler.get_lr(2100) == math.inf


def _annealed(base: float, eta: float, t: int, period: int) -> float:
    t = min(t, period)
    with localcontext() as context:
        context.prec = _PRECISION
        cosine = Fraction(_cos(_pi() * t / period))
    # Exactly, where `t / T` is a whole number of sixths with a rational
    # cosine: 0, 1/3, 1/2, 2/3 and 1.
    rational = {0: 1, 2: Fraction(1, 2), 3: 0, 4: Fraction(-1, 2), 6: -1}
    sixths, rest = divmod(6 * t, period)
    if not rest and sixths in rational:
        cosine = Fraction(rational[sixths])
    return _nearest(Fraction(eta) + (Fraction(base) - Fraction(eta)) * (1 + cosine) / 2)


@pytest.mark.parametrize(
    "base, eta", [(1.0, 0.0), (0.1, 1e-3), (3e-4, 1e-5), (0.5, 2.0)]
)
@pytest.mark.parametrize("period", [6, 7, 10, 100])
def test_cosine_annealed_rates_round_once(base, eta, period):
    scheduler = mt.optim.CosineAnnealingLR(_optimizer(base), period, eta)
    for t in range(period + 3):
        assert _same(scheduler.get_lr(t), _annealed(base, eta, t, period)), t


def test_the_rational_cosines_are_exact():
    # At a third of the way the cosine is exactly a half: three quarters of
    # `1 + 2^-52` lies halfway between two floats, and rounds to the even
    # one. Through `cos(pi / 3)` rounded first it took the other.
    base = 1.0 + 2.0**-52
    scheduler = mt.optim.CosineAnnealingLR(_optimizer(base), 6, 0.0)
    assert _same(scheduler.get_lr(2), 0.75 + 2.0**-52)
    assert _same(scheduler.get_lr(3), 0.5 + 2.0**-53)
    assert _same(scheduler.get_lr(4), 0.25 + 2.0**-54)
    assert _same(scheduler.get_lr(6), 0.0)


@pytest.mark.parametrize("base", [1.0, 0.1, 3e-4, 0.7])
@pytest.mark.parametrize("steps", [3, 7, 10, 1000])
def test_warmed_up_rates_round_once(base, steps):
    scheduler = mt.optim.LinearWarmupLR(_optimizer(base), steps)
    for t in list(range(min(steps, 40))) + [steps - 1, steps, steps + 5]:
        want = _nearest(Fraction(base) * min(t, steps) / steps)
        assert _same(scheduler.get_lr(t), want), t


def test_a_warm_up_onto_a_halfway_point_rounds_to_even():
    # `9 * 2^-1074 / 6` is halfway between the least two subnormals. With
    # `1 / 6` rounded down first, the product fell short of it.
    scheduler = mt.optim.LinearWarmupLR(_optimizer(9 * _TINY), 6)
    assert _same(scheduler.get_lr(1), 2 * _TINY)


def _polynomial(base, end, t, steps, power):
    if t >= steps:
        return end
    scale = _power(Fraction(steps - t, steps), power)
    if isinstance(scale, Decimal):
        scale = Fraction(scale)
    return _nearest(Fraction(end) + (Fraction(base) - Fraction(end)) * scale)


@pytest.mark.parametrize("power", [1.0, 2.0, 0.5, 3.7, 0.25, 1.5])
@pytest.mark.parametrize("steps", [7, 10, 16, 100])
@pytest.mark.parametrize("base, end", [(1.0, 0.0), (0.1, 1e-4), (3e-4, 0.3)])
def test_polynomially_decayed_rates_round_once(power, steps, base, end):
    scheduler = mt.optim.PolynomialDecayLR(_optimizer(base), steps, end, power)
    for t in range(steps + 2):
        want = _polynomial(base, end, t, steps, power)
        assert _same(scheduler.get_lr(t), want), t


def test_a_rational_power_onto_a_halfway_point_rounds_to_even():
    # `(1/4)^(1/2)` is exactly a half, which puts the rate halfway between
    # 1 and the float after it.
    scheduler = mt.optim.PolynomialDecayLR(_optimizer(2.0), 4, 2.0**-52, 0.5)
    assert _same(scheduler.get_lr(3), 1.0)
    # Half of three times the least subnormal is a halfway point too, whose
    # even neighbour is twice it.
    scheduler = mt.optim.PolynomialDecayLR(_optimizer(3 * _TINY), 2, 0.0, 1.0)
    assert _same(scheduler.get_lr(1), 2 * _TINY)
    # `(9/16)^(3/2) = 27/64`.
    scheduler = mt.optim.PolynomialDecayLR(_optimizer(0.75), 16, 0.0, 1.5)
    assert _same(scheduler.get_lr(7), _nearest(Fraction(0.75) * Fraction(27, 64)))


def test_a_steep_power_leaves_the_end_rate():
    scheduler = mt.optim.PolynomialDecayLR(_optimizer(1.0), 10, 0.25, 1e300)
    assert _same(scheduler.get_lr(0), 1.0)
    assert _same(scheduler.get_lr(1), 0.25)
    scheduler = mt.optim.PolynomialDecayLR(_optimizer(1.0), 10, 0.0, 1e300)
    assert _same(scheduler.get_lr(1), 0.0)
