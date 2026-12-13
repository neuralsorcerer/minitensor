# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``hypot``, ``xlogy``, ``logaddexp`` and ``logaddexp2``: each gradient is
the float nearest its exact value, the incoming gradient times the partial
rounded once, and so is each value of ``xlogy``. Formed as a rounded partial
times a rounded gradient, a fifth to a third of float32's were an ulp off.

The references are exact fractions where the value is rational, and
otherwise 60-digit decimals, far past where either dtype rounds.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

PREC = 60
DTYPES = ["float32", "float64"]
INF = float("inf")


def _nearest(value, dtype):
    """The float of ``dtype`` nearest a decimal or a fraction, a tie to the
    even one."""
    exact = Fraction(value)
    if dtype == "float64":
        return float(exact)
    with np.errstate(over="ignore"):
        a = np.float32(float(exact))
    if not np.isfinite(a):
        return float(a)
    toward = np.float32(INF) if exact > Fraction(float(a)) else np.float32(-INF)
    b = np.nextafter(a, toward)
    ea, eb = abs(exact - Fraction(float(a))), abs(exact - Fraction(float(b)))
    if ea != eb:
        return float(a if ea < eb else b)
    return float(a if int(a.view(np.uint32)) % 2 == 0 else b)


def _operands(rng, dtype, n, low=-4.0, high=4.0):
    """Floats of ``dtype`` spread over magnitudes, with their exact values."""
    values = rng.uniform(low, high, n) * 2.0 ** rng.integers(-6, 7, n)
    return values.astype(dtype)


def _grads(op, a, b, g, dtype):
    x = mt.tensor(a.tolist(), dtype=dtype, requires_grad=True)
    y = mt.tensor(b.tolist(), dtype=dtype, requires_grad=True)
    out = op(x, y)
    out.backward(mt.tensor(g.tolist(), dtype=dtype))
    values = np.asarray(out.tolist(), dtype=np.float64)
    return values, np.asarray(x.grad.tolist()), np.asarray(y.grad.tolist())


def _check(name, got, want):
    bad = [
        (i, g, w)
        for i, (g, w) in enumerate(zip(got, want))
        if not (g == w or (np.isnan(g) and np.isnan(w)))
        or (g == 0 and w == 0 and np.signbit(g) != np.signbit(w))
    ]
    assert not bad, f"{name}: {len(bad)} of {len(got)} off, first {bad[:3]}"


def _decimal(x):
    return Decimal(float(x))


@pytest.mark.parametrize("dtype", DTYPES)
def test_hypot_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(11)
    a, b = _operands(rng, dtype, 300), _operands(rng, dtype, 300)
    g = _operands(rng, dtype, 300)
    _, ga, gb = _grads(mt.hypot, a, b, g, dtype)
    want_a, want_b = [], []
    with localcontext() as context:
        context.prec = PREC
        for x, y, w in zip(a, b, g):
            root = (_decimal(x) ** 2 + _decimal(y) ** 2).sqrt()
            want_a.append(_nearest(_decimal(w) * _decimal(x) / root, dtype))
            want_b.append(_nearest(_decimal(w) * _decimal(y) / root, dtype))
    _check("d/da", ga, want_a)
    _check("d/db", gb, want_b)


@pytest.mark.parametrize("dtype", DTYPES)
def test_hypot_gradient_at_the_origin_is_zero(dtype):
    _, ga, gb = _grads(
        mt.hypot,
        np.zeros(2, dtype=dtype),
        np.zeros(2, dtype=dtype),
        np.array([3.0, -2.0], dtype=dtype),
        dtype,
    )
    assert ga.tolist() == [0.0, 0.0] and gb.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("dtype", DTYPES)
def test_xlogy_values_and_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(12)
    a = _operands(rng, dtype, 300)
    b = np.abs(_operands(rng, dtype, 300)) + np.asarray(0.01, dtype=dtype)
    g = _operands(rng, dtype, 300)
    values, ga, gb = _grads(mt.xlogy, a, b, g, dtype)
    want, want_a, want_b = [], [], []
    with localcontext() as context:
        context.prec = PREC
        for x, y, w in zip(a, b, g):
            log = _decimal(y).ln()
            want.append(_nearest(_decimal(x) * log, dtype))
            want_a.append(_nearest(_decimal(w) * log, dtype))
            want_b.append(
                _nearest(
                    Fraction(float(w)) * Fraction(float(x)) / Fraction(float(y)), dtype
                )
            )
    _check("values", values, want)
    _check("d/dx", ga, want_a)
    _check("d/dy", gb, want_b)


@pytest.mark.parametrize("dtype", DTYPES)
def test_xlogy_near_one_and_far_out(dtype):
    # `log y` small beside one, and products near the ends of the range.
    tiny = np.finfo(dtype).eps
    big = 1e300 if dtype == "float64" else 1e37
    a = np.array([3.0, -7.0, big, 1e-30, 5.0], dtype=dtype)
    b = np.array([1 + tiny, 1 - tiny / 2, 3.0, 0.5, 1e30], dtype=dtype)
    g = np.array([1.0, 2.0, -1.5, 1e20, 0.25], dtype=dtype)
    values, ga, gb = _grads(mt.xlogy, a, b, g, dtype)
    want, want_a, want_b = [], [], []
    with localcontext() as context:
        context.prec = PREC
        for x, y, w in zip(a, b, g):
            log = _decimal(y).ln()
            want.append(_nearest(_decimal(x) * log, dtype))
            want_a.append(_nearest(_decimal(w) * log, dtype))
            want_b.append(
                _nearest(
                    Fraction(float(w)) * Fraction(float(x)) / Fraction(float(y)), dtype
                )
            )
    _check("values", values, want)
    _check("d/dx", ga, want_a)
    _check("d/dy", gb, want_b)


@pytest.mark.parametrize("dtype", DTYPES)
def test_xlogy_keeps_its_conventions(dtype):
    a = np.array([0.0, 0.0, 2.0, 2.0, 3.0], dtype=dtype)
    b = np.array([0.0, 5.0, 1.0, 0.0, -1.0], dtype=dtype)
    g = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=dtype)
    values, ga, gb = _grads(mt.xlogy, a, b, g, dtype)
    assert values[:3].tolist() == [0.0, 0.0, 0.0]
    assert values[3] == -INF and np.isnan(values[4])
    # Zero wherever `x` is: the value does not move along `y` there.
    assert gb[:2].tolist() == [0.0, 0.0]
    assert ga[0] == -INF and ga[2] == 0.0
    assert gb[2] == 2.0 and gb[3] == INF


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("base", ["e", "2"])
def test_logaddexp_gradients_are_the_nearest_floats(dtype, base):
    rng = np.random.default_rng(13)
    a = _operands(rng, dtype, 300, -6.0, 6.0)
    # Some pairs close together, where the shares are near a half.
    b = np.where(
        rng.random(300) < 0.3, a + rng.normal(0, 1e-3, 300), _operands(rng, dtype, 300)
    )
    b = b.astype(dtype)
    g = _operands(rng, dtype, 300)
    op = mt.logaddexp if base == "e" else mt.logaddexp2
    _, ga, gb = _grads(op, a, b, g, dtype)
    want_a, want_b = [], []
    with localcontext() as context:
        context.prec = PREC
        scale = Decimal(1) if base == "e" else Decimal(2).ln()
        for x, y, w in zip(a, b, g):
            d = (_decimal(x) - _decimal(y)) * scale
            share = 1 / (1 + (-d).exp())
            other = 1 / (1 + d.exp())
            want_a.append(_nearest(_decimal(w) * share, dtype))
            want_b.append(_nearest(_decimal(w) * other, dtype))
    _check("d/da", ga, want_a)
    _check("d/db", gb, want_b)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", [mt.logaddexp, mt.logaddexp2])
def test_logaddexp_gradients_take_the_limits_at_the_infinities(dtype, op):
    a = np.array([INF, INF, -INF, -INF, 1.0, float("nan")], dtype=dtype)
    b = np.array([INF, 1.0, -INF, 1.0, -INF, 1.0], dtype=dtype)
    g = np.full(6, 3.0, dtype=dtype)
    _, ga, gb = _grads(op, a, b, g, dtype)
    assert ga[:5].tolist() == [1.5, 3.0, 0.0, 0.0, 3.0]
    assert gb[:5].tolist() == [1.5, 0.0, 0.0, 3.0, 0.0]
    assert np.isnan(ga[5]) and np.isnan(gb[5])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", [mt.logaddexp, mt.logaddexp2])
def test_equal_operands_round_half_the_gradient_once(dtype, op):
    # `g / 2` is a halfway point for an odd multiple of the least subnormal.
    least = float(np.finfo(dtype).smallest_subnormal)
    g = np.array([least, 3 * least, 5 * least, 1.0], dtype=dtype)
    a = np.array([0.5, -2.0, 7.0, 1.0], dtype=dtype)
    _, ga, gb = _grads(op, a, a.copy(), g, dtype)
    want = [0.0, 2 * least, 2 * least, 0.5]
    assert ga.tolist() == want and gb.tolist() == want


@pytest.mark.parametrize("dtype", DTYPES)
def test_logaddexp2_gradients_far_apart(dtype):
    # The smaller operand's share far below the normal range, carried by a
    # large incoming gradient back into it, and past it to zero.
    big = 1e300 if dtype == "float64" else 1e38
    far = [1100.0, 2000.0, 3000.0] if dtype == "float64" else [100.0, 200.0, 300.0]
    a = np.zeros(3, dtype=dtype)
    b = np.array(far, dtype=dtype)
    g = np.full(3, big, dtype=dtype)
    _, ga, gb = _grads(mt.logaddexp2, a, b, g, dtype)
    want_a, want_b = [], []
    for y, w in zip(b, g):
        # `w 2^-y / (1 + 2^-y)` and `w / (1 + 2^-y)`, exactly.
        power = Fraction(1, 2 ** int(y))
        want_a.append(_nearest(Fraction(float(w)) * power / (1 + power), dtype))
        want_b.append(_nearest(Fraction(float(w)) / (1 + power), dtype))
    _check("d/da", ga, want_a)
    _check("d/db", gb, want_b)


@pytest.mark.parametrize("dtype", DTYPES)
def test_logaddexp_gradients_far_apart(dtype):
    # `e^-800` and `e^-1200` past the normal range, `g` bringing the
    # smaller operand's slope back into it -- the second in whole numbers --
    # and `e^-1600` past every float.
    big = 1e300 if dtype == "float64" else 1e38
    far = [800.0, 1200.0, 1600.0] if dtype == "float64" else [60.0, 100.0, 200.0]
    a = np.zeros(3, dtype=dtype)
    b = np.array(far, dtype=dtype)
    g = np.full(3, big, dtype=dtype)
    _, ga, gb = _grads(mt.logaddexp, a, b, g, dtype)
    want_a, want_b = [], []
    with localcontext() as context:
        context.prec = PREC
        for y, w in zip(b, g):
            power = (-_decimal(y)).exp()
            want_a.append(_nearest(_decimal(w) * power / (1 + power), dtype))
            want_b.append(_nearest(_decimal(w) / (1 + power), dtype))
    _check("d/da", ga, want_a)
    _check("d/db", gb, want_b)
