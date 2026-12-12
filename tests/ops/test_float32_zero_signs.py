# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""A float32 result that rounds to a zero keeps its exact value's sign.

A product of two float32s is exact in float64, so a float32 dot product is a
sum of float64s, settled against a bound on its rounding. Where the sum and
the bound both lie within half the least subnormal of zero, every number
within the bound rounds to a zero, but not every one to the same zero: the
answer took the plain sum's sign, which a cancellation the sum rounded makes
positive, where the exact value was negative.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
import minitensor.functional as F

TINY = 2.0**-53
FAINT = 2.0**-90


def _exact_zero(a, b) -> float:
    total = sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a, b))
    return -0.0 if total < 0 else 0.0


def _same(got: float, want: float) -> bool:
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


def _vectors(order, pad, sign):
    # `TINY^2 + sign FAINT^2 - TINY^2`: the plain sum loses `FAINT^2`, some
    # 2^-74 of the products, and cancels to a positive zero.
    a = [TINY, FAINT, TINY]
    b = [TINY, sign * FAINT, -TINY]
    a = [a[i] for i in order] + [0.0] * pad
    b = [b[i] for i in order] + [0.0] * pad
    return np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_dot_products_keep_the_exact_sign(sign):
    for order in itertools.permutations(range(3)):
        for pad in [0, 1, 5, 13, 40]:
            a, b = _vectors(order, pad, sign)
            want = _exact_zero(a, b)
            x = mt.Tensor(a, dtype="float32")
            y = mt.Tensor(b, dtype="float32")
            got = {
                "dot": float(mt.dot(x, y).numpy()),
                "matmul": float(
                    (x.reshape([1, -1]) @ y.reshape([-1, 1])).numpy()[0, 0]
                ),
                "mv": float((x.reshape([1, -1]) @ y).numpy()[0]),
            }
            for name, value in got.items():
                assert _same(value, want), (name, order, pad, value, want)


def test_matrix_products_keep_the_exact_sign():
    rng = np.random.default_rng(3)
    for _ in range(20):
        k = int(rng.integers(3, 70))
        a = np.zeros(k, dtype=np.float32)
        b = np.zeros(k, dtype=np.float32)
        places = rng.choice(k, 3, replace=False)
        sign = float(rng.choice([-1.0, 1.0]))
        a[places] = [TINY, FAINT, TINY]
        b[places] = [TINY, sign * FAINT, -TINY]
        left = np.tile(a, (5, 1))
        right = np.tile(b[:, None], (1, 6))
        got = (
            mt.Tensor(left, dtype="float32") @ mt.Tensor(right, dtype="float32")
        ).numpy()
        assert np.all(got == 0) and np.all(np.signbit(got) == (sign < 0)), (k, got)


def test_convolutions_keep_the_exact_sign():
    for sign in [-1.0, 1.0]:
        x = np.zeros((1, 1, 8), dtype=np.float32)
        w = np.zeros((1, 1, 3), dtype=np.float32)
        x[0, 0, :3] = [TINY, FAINT, TINY]
        w[0, 0] = [TINY, sign * FAINT, -TINY]
        got = F.conv1d(mt.Tensor(x, dtype="float32"), mt.Tensor(w, dtype="float32"))
        assert _same(float(got.numpy()[0, 0, 0]), math.copysign(0.0, sign))


def test_exact_cancellations_are_positive_zeros():
    # No rounding to lose a sign: the sum is a zero exactly, positive as
    # every sum of zeros is.
    x = mt.Tensor(np.array([1.0, 1.0], dtype=np.float32), dtype="float32")
    y = mt.Tensor(np.array([1.0, -1.0], dtype=np.float32), dtype="float32")
    assert _same(float(mt.dot(x, y).numpy()), 0.0)
    tiny = np.array([TINY, TINY], dtype=np.float32)
    x = mt.Tensor(tiny, dtype="float32")
    y = mt.Tensor(np.array([TINY, -TINY], dtype=np.float32), dtype="float32")
    assert _same(float(mt.dot(x, y).numpy()), 0.0)
