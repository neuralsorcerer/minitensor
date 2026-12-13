# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A float32 activation answers for the float64 parameter given, not for
its float32: ``softshrink`` subtracts the exact ``lambd`` and rounds once,
``threshold``, ``hardshrink`` and ``hardtanh``'s gradient compare against
the parameters themselves, ``softplus`` takes the float64 ``beta``, and
``logit``'s clamp puts ``1 - eps`` exactly, in either width.

The references are exact: fractions for the comparisons and differences,
and 60-digit decimals for the logarithms.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F


def _nearest_f32(value):
    """The float32 nearest a fraction or decimal, a tie to the even one."""
    value = Fraction(value)
    with np.errstate(over="ignore"):
        a = np.float32(float(value))
    if not np.isfinite(a):
        return a
    below = Fraction(float(a))
    toward = np.float32(np.inf) if value > below else np.float32(-np.inf)
    b = np.nextafter(a, toward)
    ea, eb = abs(value - below), abs(value - Fraction(float(b)))
    if ea != eb:
        return a if ea < eb else b
    return a if int(a.view(np.uint32)) % 2 == 0 else b


def _bits(a):
    a = np.asarray(a)
    return a.view(np.uint32 if a.dtype == np.float32 else np.uint64)


def test_float32_softshrink_subtracts_the_float64_lambd_once():
    rng = np.random.default_rng(51)
    x = (rng.standard_normal(2000) * np.exp(rng.uniform(-6, 6, 2000))).astype(
        np.float32
    )
    lambd = 0.1
    got = F.softshrink(mt.from_numpy(x), lambd).numpy()
    t = Fraction(lambd)
    want = np.array(
        [
            (
                0.0
                if abs(Fraction(float(v))) <= t
                else _nearest_f32(
                    Fraction(float(v)) - t if v > 0 else Fraction(float(v)) + t
                )
            )
            for v in x
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(_bits(got), _bits(want))


def test_float32_comparisons_take_the_parameter_itself():
    # 0.1 rounds up to its float32, so that float32 lies past 0.1 itself.
    above = np.float32(0.1)
    assert Fraction(float(above)) > Fraction(0.1)
    x = mt.from_numpy(np.array([above, -above], dtype=np.float32))
    np.testing.assert_array_equal(
        F.threshold(x, 0.1, -5.0).numpy(), np.array([above, -5.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        F.hardshrink(x, 0.1).numpy(), np.array([above, -above], dtype=np.float32)
    )
    xt = mt.from_numpy(np.array([above], dtype=np.float32)).requires_grad_()
    F.hardtanh(xt, 0.1, 1.0).sum().backward()
    np.testing.assert_array_equal(xt.grad.numpy(), np.array([1.0], dtype=np.float32))
    xt = mt.from_numpy(np.array([above, -above], dtype=np.float32)).requires_grad_()
    F.softshrink(xt, 0.1).sum().backward()
    np.testing.assert_array_equal(
        xt.grad.numpy(), np.array([1.0, 1.0], dtype=np.float32)
    )


def test_float32_softplus_takes_the_float64_beta():
    rng = np.random.default_rng(52)
    x = (rng.standard_normal(300) * 8).astype(np.float32)
    beta = 0.1
    got = F.softplus(mt.from_numpy(x), beta=beta).numpy()
    want = []
    with localcontext() as context:
        context.prec = 60
        b = Decimal(beta)
        for v in x.tolist():
            s = b * Decimal(v)
            want.append(_nearest_f32((1 + s.exp()).ln() / b))
    np.testing.assert_array_equal(_bits(got), _bits(np.array(want, dtype=np.float32)))


def _logit(p):
    """``log(p / (1 - p))`` of a fraction, in 80-digit decimals."""
    with localcontext() as context:
        context.prec = 80
        n, d = p.numerator, p.denominator
        return (Decimal(n) / Decimal(d - n)).ln()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_logit_clamps_to_one_less_eps_exactly(dtype):
    eps = 1e-6
    x = np.array([1.0, 0.9999995, 2.0, 0.0, -3.0, 1e-7, 0.5], dtype=dtype)
    got = F.logit(mt.from_numpy(x), eps=eps).numpy()
    rounded = _nearest_f32 if dtype == np.float32 else float
    want = []
    for v in x.tolist():
        if v < eps:
            want.append(rounded(_logit(Fraction(eps))))
        elif Fraction(1) - Fraction(v) < Fraction(eps):
            want.append(rounded(_logit(1 - Fraction(eps))))
        else:
            want.append(rounded(_logit(Fraction(v))))
    np.testing.assert_array_equal(_bits(got), _bits(np.array(want, dtype=dtype)))


def test_logit_gradient_is_zero_exactly_where_the_clamp_holds():
    eps = 1e-5
    # The float64 nearest 1 - eps lies above it: inside the clamp, and flat.
    near = 1.0 - eps
    assert Fraction(1) - Fraction(near) < Fraction(eps)
    xt = mt.from_numpy(np.array([near, 0.75], dtype=np.float64)).requires_grad_()
    F.logit(xt, eps=eps).sum().backward()
    grad = xt.grad.numpy()
    assert grad[0] == 0.0
    assert grad[1] == float(Fraction(1) / (Fraction(0.75) * Fraction(0.25)))


def test_int32_logit_clamps_exactly():
    eps = 1e-6
    x = mt.from_numpy(np.array([0, 1, 5, -3], dtype=np.int32))
    got = F.logit(x, eps=eps).numpy()
    assert got.dtype == np.float32
    low = _nearest_f32(_logit(Fraction(eps)))
    high = _nearest_f32(_logit(1 - Fraction(eps)))
    np.testing.assert_array_equal(
        _bits(got), _bits(np.array([low, high, high, low], dtype=np.float32))
    )
