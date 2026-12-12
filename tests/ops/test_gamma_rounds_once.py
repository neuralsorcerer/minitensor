# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``lgamma``, ``digamma`` and ``trigamma`` are each the float nearest the
exact value, and so are their gradients, ``g digamma(x)`` and ``g
trigamma(x)``.

The references are taken in 80-digit decimals: Stirling's series and its
derivatives at ``w = x + n`` past forty, the Bernoulli numbers from the
tangent numbers as fractions, less the steps the recurrence takes, and left
of zero the reflection formulas, with the sine and cosine as their series.
"""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt

PI = Decimal(
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679"
)


def _bernoulli(count):
    """``B_2k`` for ``k`` from one, from the tangent numbers."""
    t = [0] * (count + 1)
    t[1] = 1
    for k in range(2, count + 1):
        t[k] = (k - 1) * t[k - 1]
    for k in range(2, count + 1):
        for j in range(k, count + 1):
            t[j] = (j - k) * t[j - 1] + (j - k + 2) * t[j]
    return [None] + [
        Fraction((-1) ** (k - 1) * 2 * k * t[k], 4**k * (4**k - 1))
        for k in range(1, count + 1)
    ]


B = _bernoulli(32)


def _dec(fraction):
    return Decimal(fraction.numerator) / Decimal(fraction.denominator)


def _sin_cos_pi(f):
    """``sin(πf)`` and ``cos(πf)`` for ``|f|`` at most a half."""
    t = PI * f
    sums = []
    for first, start in ((t, 1), (Decimal(1), 0)):
        total, term, k = Decimal(0), first, start
        while term != 0 and abs(term) > abs(first) * Decimal(10) ** -90:
            total += term
            term = -term * t * t / ((k + 1) * (k + 2))
            k += 2
        sums.append(total)
    return sums


def _shifted(x):
    n = max(0, math.ceil(40 - float(x)))
    return n, x + n


def _reference(kind, x):
    """``kind`` of the float ``x`` in 80-digit decimals."""
    with localcontext() as context:
        context.prec = 80
        x = Decimal(x)
        if x < 0:
            f = x - x.to_integral_value()
            sine, cosine = _sin_cos_pi(f)
            rest = _reference(kind, -x)
            if kind == "lgamma":
                return PI.ln() - abs(x * sine).ln() - rest
            if kind == "digamma":
                return rest - 1 / x - PI * cosine / sine
            return PI * PI / (sine * sine) + 1 / (x * x) - rest
        n, w = _shifted(x)
        steps = [x + i for i in range(n)]
        if kind == "lgamma":
            total = (w - Decimal("0.5")) * w.ln() - w + (2 * PI).ln() / 2
            for k in range(1, 30):
                total += _dec(B[k]) / (2 * k * (2 * k - 1)) / w ** (2 * k - 1)
            product = Decimal(1)
            for s in steps:
                product *= s
            return total - product.ln()
        if kind == "digamma":
            total = w.ln() - 1 / (2 * w)
            for k in range(1, 30):
                total -= _dec(B[k]) / (2 * k) / w ** (2 * k)
            return total - sum(1 / s for s in steps)
        total = 1 / w + 1 / (2 * w * w)
        for k in range(1, 30):
            total += _dec(B[k]) / w ** (2 * k + 1)
        return total + sum(1 / (s * s) for s in steps)


def _zeta(s, x):
    """``zeta(s, x)`` of a positive float in 80-digit decimals: the sum to
    past ``2s + 60``, and the Euler-Maclaurin series there."""
    with localcontext() as context:
        context.prec = 80
        x = Decimal(x)
        n = max(0, math.ceil(2 * s + 60 - float(x)))
        w = x + n
        total = sum(1 / (x + k) ** s for k in range(n))
        total += 1 / (w ** (s - 1) * (s - 1)) + 1 / (2 * w**s)
        rising = Decimal(s)
        for j in range(1, 30):
            total += _dec(B[j] / math.factorial(2 * j)) * rising / w ** (s + 2 * j - 1)
            rising *= (s + 2 * j - 1) * (s + 2 * j)
        return total


def _polygamma(n, x):
    """``polygamma(n, x) = (-1)^(n+1) n! zeta(n + 1, x)`` in decimals."""
    with localcontext() as context:
        context.prec = 80
        return (-1) ** (n + 1) * math.factorial(n) * _zeta(n + 1, x)


def _nearest_f32(value):
    """The float32 nearest a decimal, a tie to the even one."""
    with np.errstate(over="ignore"):
        a = np.float32(float(value))
    if not np.isfinite(a):
        return a
    below = Decimal(float(a))
    toward = np.float32(np.inf) if value > below else np.float32(-np.inf)
    b = np.nextafter(a, toward)
    ea, eb = abs(value - below), abs(value - Decimal(float(b)))
    if ea != eb:
        return a if ea < eb else b
    return a if int(a.view(np.uint32)) % 2 == 0 else b


LGAMMA_ZEROS = [
    -2.4570247382208006,
    -2.7476826467274127,
    -3.14358088834998,
    -3.955294284858598,
    -4.039361839740537,
]
DIGAMMA_ZEROS = [
    -0.5040830082644554,
    -1.5734984731623904,
    -2.6107208684441447,
    -3.635293366436901,
    -10.708740838254144,
]
ROOT = 1.4616321449683622

POINTS = (
    [1e-300, 1e-12, 2.0**-30, 3e-9, 0.001, 0.1, 0.5, 0.9, 0.999, 2.5, 3.7]
    + [7.25, 15.9, 16.0, 16.1, 33.0, 100.5, 1e5, 1.25e10, 4e15, 1e100]
    + [math.nextafter(1.0, 0.0), math.nextafter(1.0, 2.0), 1.0 + 2.0**-40]
    + [math.nextafter(2.0, 0.0), math.nextafter(2.0, 3.0), 2.0 - 3e-12]
    + [ROOT, math.nextafter(ROOT, 0.0), math.nextafter(ROOT, 2.0), ROOT + 1e-9]
    + [-1e-300, -1e-12, -0.3, -0.5, -0.999, -1.5, -2.5, -3.3, -10.1, -100.25]
    + [-1e10 - 0.5, -4503599627370495.5]
    + LGAMMA_ZEROS
    + [math.nextafter(z, 0.0) for z in LGAMMA_ZEROS]
    + DIGAMMA_ZEROS
    + [math.nextafter(z, -20.0) for z in DIGAMMA_ZEROS]
)


def _float32_points():
    """The points float32 holds, rounded to it, less the poles they land on."""
    xs = np.array([x for x in POINTS if abs(x) < 3e38], dtype=np.float32)
    return xs[[not (x <= 0 and float(x).is_integer()) for x in xs]]


def _values(op, x, dtype):
    return op(mt.Tensor(np.asarray(x, dtype=dtype), dtype=dtype)).numpy()


@pytest.mark.parametrize("name", ["lgamma", "digamma", "trigamma"])
def test_float64_values_are_the_nearest_floats(name):
    op = (lambda t: mt.polygamma(1, t)) if name == "trigamma" else getattr(mt, name)
    got = _values(op, POINTS, "float64")
    for x, value in zip(POINTS, got):
        want = float(_reference(name, x))
        assert value == want, f"{name}({x!r}) = {value!r}, wanted {want!r}"


@pytest.mark.parametrize("name", ["lgamma", "digamma"])
def test_float64_gradients_are_the_nearest_floats(name):
    slope = "digamma" if name == "lgamma" else "trigamma"
    gs = [1.0, -3.7, 1e-200, 2.5e150, -0.3]
    xs = [x for x in POINTS if abs(x) < 1e100]
    t = mt.Tensor(np.array(xs), dtype="float64", requires_grad=True)
    getattr(mt, name)(t).backward(
        mt.Tensor(np.array([gs[i % len(gs)] for i in range(len(xs))]), dtype="float64")
    )
    got = t.grad.numpy()
    for i, (x, value) in enumerate(zip(xs, got)):
        g = gs[i % len(gs)]
        want = float(Decimal(g) * _reference(slope, x))
        assert value == want, f"d{name}({x!r}) * {g} = {value!r}, wanted {want!r}"


@pytest.mark.parametrize("name", ["lgamma", "digamma", "trigamma"])
def test_float32_values_are_the_nearest_floats(name):
    op = (lambda t: mt.polygamma(1, t)) if name == "trigamma" else getattr(mt, name)
    xs = _float32_points()
    got = _values(op, xs, "float32")
    for x, value in zip(xs, got):
        want = _nearest_f32(_reference(name, float(x)))
        assert value.view(np.uint32) == want.view(
            np.uint32
        ), f"{name}({float(x)!r}) = {value!r}, wanted {want!r}"


@pytest.mark.parametrize("name", ["lgamma", "digamma"])
def test_float32_gradients_are_the_nearest_floats(name):
    slope = "digamma" if name == "lgamma" else "trigamma"
    xs = _float32_points()
    gs = np.resize(
        np.array([1.0, -3.7, 1e-20, 2.5e15, -0.3], dtype=np.float32), len(xs)
    )
    t = mt.Tensor(xs, dtype="float32", requires_grad=True)
    getattr(mt, name)(t).backward(mt.Tensor(gs, dtype="float32"))
    got = t.grad.numpy()
    for x, g, value in zip(xs, gs, got):
        want = _nearest_f32(Decimal(float(g)) * _reference(slope, float(x)))
        assert value.view(np.uint32) == want.view(
            np.uint32
        ), f"d{name}({float(x)!r}) * {g} = {value!r}, wanted {want!r}"


def test_lgamma_is_zero_at_one_and_two_and_infinite_at_the_poles():
    got = _values(mt.lgamma, [1.0, 2.0, 0.0, -0.0, -3.0, np.inf, -np.inf], "float64")
    assert got[0] == 0.0 and got[1] == 0.0
    assert math.copysign(1.0, got[0]) == 1.0
    assert all(v == np.inf for v in got[2:])


def test_digamma_and_trigamma_at_their_poles_and_ends():
    x = [0.0, -0.0, -2.0, np.inf, -np.inf]
    psi = _values(mt.digamma, x, "float64")
    assert psi[0] == -np.inf and psi[1] == np.inf
    assert np.isnan(psi[2]) and psi[3] == np.inf and np.isnan(psi[4])
    psi1 = _values(lambda t: mt.polygamma(1, t), x, "float64")
    assert psi1[0] == np.inf and psi1[1] == np.inf and psi1[2] == np.inf
    assert psi1[3] == 0.0 and np.isnan(psi1[4])


def test_values_past_the_floats_range():
    # `lgamma` overflows from about 2.55e305; `digamma` of the least
    # subnormal is `-1/x`, past the largest float; `trigamma(1e-300)` is
    # 1e600.
    assert _values(mt.lgamma, [2.6e305], "float64")[0] == np.inf
    assert _values(mt.lgamma, [2.5e305], "float64")[0] == float(
        _reference("lgamma", 2.5e305)
    )
    assert _values(mt.digamma, [5e-324], "float64")[0] == -np.inf
    tiny = _values(lambda t: mt.polygamma(1, t), [1e-300, 1.7e308], "float64")
    assert tiny[0] == np.inf
    assert tiny[1] == float(_reference("trigamma", 1.7e308))


def test_int32_arguments_round_once():
    n = np.array([1, 2, 3, 7, 30, 1000, 123456, 2**31 - 1], dtype=np.int32)
    got = mt.lgamma(mt.Tensor(n, dtype="int32"))
    assert got.dtype == "float32"
    for k, value in zip(n, got.numpy()):
        want = _nearest_f32(_reference("lgamma", float(k)))
        assert value.view(np.uint32) == want.view(np.uint32), (int(k), value, want)


POLYGAMMA_POINTS = [1e-5, 0.3, 1.0, 2.5, 7.75, 55.9, 56.1, 140.0, 1e6, 3.5e10]


@pytest.mark.parametrize("order", [2, 3, 6, 17, 60, 169])
def test_polygamma_values_and_gradients_are_the_nearest_floats(order):
    t = mt.Tensor(np.array(POLYGAMMA_POINTS), dtype="float64", requires_grad=True)
    out = mt.polygamma(order, t)
    gs = [1.0, -2.5, 3e-100, 7e99, -0.75]
    g = [gs[i % len(gs)] for i in range(len(POLYGAMMA_POINTS))]
    out.backward(mt.Tensor(np.array(g), dtype="float64"))
    values, grads = out.detach().numpy(), t.grad.numpy()
    for x, gi, value, grad in zip(POLYGAMMA_POINTS, g, values, grads):
        want = float(_polygamma(order, x))
        assert value == want, f"polygamma({order}, {x!r}) = {value!r}, wanted {want!r}"
        want = float(Decimal(gi) * _polygamma(order + 1, x))
        assert (
            grad == want
        ), f"d polygamma({order}, {x!r}) * {gi} = {grad!r}, wanted {want!r}"


@pytest.mark.parametrize("order", [2, 5, 30])
def test_float32_polygamma_is_the_nearest_float32(order):
    xs = np.array(POLYGAMMA_POINTS, dtype=np.float32)
    got = mt.polygamma(order, mt.Tensor(xs, dtype="float32")).numpy()
    for x, value in zip(xs, got):
        want = _nearest_f32(_polygamma(order, float(x)))
        assert value.view(np.uint32) == want.view(
            np.uint32
        ), f"polygamma({order}, {float(x)!r}) = {value!r}, wanted {want!r}"
