# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Normalizations whose weight or bias is not finite, or whose statistics lie
at the ends of the floats.

An output is `w y + b` for a standardized value `y`. Beside an infinite `w` only
the sign of `y` tells it, and a `y` within a rounding of zero was asked for its
exact value, which raised where a weight or a bias was no finite number. Each
such output is now that sign's infinity plus the bias, and what reads only other
weights, and every gradient that the odd one has no part in, stays as it is.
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

DTYPES = ["float32", "float64"]
INF, NAN = math.inf, math.nan
SAMPLES, CHANNELS, POSITIONS = 2, 4, 3
ODD = 2
EPS = 1e-5

#: One less the mean of these is a third of -1e-30: no float64 mean tells it.
CLOSE = [1.0, 2.0, 1e-30]
#: One of these is their mean.
EVEN = [1.0, 2.0, 3.0]


def _inputs(row):
    """A value of `row` at each place, each run of them in another order, so
    that every row a normalization takes holds each as often as the others."""

    x = np.empty((SAMPLES, CHANNELS, POSITIONS))
    for sample in range(SAMPLES):
        for channel in range(CHANNELS):
            x[sample, channel] = np.roll(row, sample + channel)
    return x


class _Norm:
    """A normalization, with the axes its rows and its weights lie along."""

    def __init__(self, call, rows, by_channel, *, centred=True, given=None):
        self.call, self.rows = call, rows
        self.by_channel, self.centred, self.given = by_channel, centred, given

    @property
    def weights(self):
        return CHANNELS if self.by_channel else POSITIONS

    def reads_odd(self):
        """Which outputs are scaled and shifted by the odd parameters."""

        shape = (SAMPLES, CHANNELS, POSITIONS)
        sample, channel, position = np.indices(shape)
        return (channel if self.by_channel else position) == ODD

    def sides(self, x):
        """The sign of each value less its row's mean, or the one given."""

        if not self.centred:
            return np.sign(x)
        row_of = self.rows(*np.indices(x.shape))
        out = np.empty(x.shape)
        for row in np.unique(row_of):
            at = row_of == row
            values = [Fraction(float(v)) for v in x[at]]
            mean = sum(values) / len(values) if self.given is None else self.given
            out[at] = [(v > mean) - (v < mean) for v in values]
        return out

    def run(self, x, weight, bias, dtype):
        """The outputs, and the gradients of the input and both parameters."""

        x = mt.tensor(x.astype(dtype), requires_grad=True)
        weight = mt.tensor(np.array(weight, dtype=dtype), requires_grad=True)
        bias = mt.tensor(np.array(bias, dtype=dtype), requires_grad=True)
        out = self.call(x, weight, bias)
        flow = np.linspace(-1.0, 2.0, x.numpy().size).reshape(tuple(x.shape))
        out.backward(mt.tensor(flow.astype(dtype)))
        grads = [t.grad for t in (x, weight, bias)]
        return out.numpy(), *(None if g is None else g.numpy() for g in grads)


def _statistics(x):
    ones = np.ones(CHANNELS, dtype=str(x.dtype))
    return mt.tensor(ones), mt.tensor(ones * 0.25)


NORMS = {
    "layer_norm": _Norm(
        lambda x, w, b: F.layer_norm(x, [POSITIONS], w, b, EPS),
        lambda s, c, p: s * CHANNELS + c,
        False,
    ),
    "rms_norm": _Norm(
        lambda x, w, b: F.rms_norm(x, [POSITIONS], w, EPS),
        lambda s, c, p: s * CHANNELS + c,
        False,
        centred=False,
    ),
    "group_norm": _Norm(
        lambda x, w, b: F.group_norm(x, 2, w, b, EPS),
        lambda s, c, p: s * CHANNELS + c // 2,
        True,
    ),
    "instance_norm": _Norm(
        lambda x, w, b: F.instance_norm(x, weight=w, bias=b, eps=EPS),
        lambda s, c, p: s * CHANNELS + c,
        True,
    ),
    "batch_norm": _Norm(
        lambda x, w, b: F.batch_norm(x, weight=w, bias=b, eps=EPS),
        lambda s, c, p: c,
        True,
    ),
    "instance_norm in evaluation": _Norm(
        lambda x, w, b: F.instance_norm(x, *_statistics(x), w, b, False, 0.1, EPS),
        lambda s, c, p: c,
        True,
        given=1,
    ),
    "batch_norm in evaluation": _Norm(
        lambda x, w, b: F.batch_norm(x, *_statistics(x), w, b, False, 0.1, EPS),
        lambda s, c, p: c,
        True,
        given=1,
    ),
}


def _same(got, want):
    """Equal to the bit, but that one NaN is as good as another."""

    np.testing.assert_array_equal(got, want)
    told = ~np.isnan(want)
    np.testing.assert_array_equal(np.signbit(got)[told], np.signbit(want)[told])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("row", [CLOSE, EVEN], ids=["close", "even"])
@pytest.mark.parametrize(
    ("weight", "bias"),
    [
        (INF, 0.5),
        (-INF, 0.5),
        (NAN, 0.5),
        (1.5, INF),
        (-1.5, -INF),
        (1.5, NAN),
        (0.0, INF),
        (INF, INF),
        (INF, -INF),
        ("largest", -INF),
    ],
)
@pytest.mark.parametrize("name", NORMS)
def test_an_odd_weight_or_bias_reaches_its_own_outputs(name, weight, bias, row, dtype):
    norm, x = NORMS[name], _inputs(row)
    if weight == "largest":
        weight = float(np.finfo(dtype).max)
    weights, biases = np.full(norm.weights, 1.25), np.full(norm.weights, -0.5)
    plain = norm.run(x, weights, biases, dtype)
    weights[ODD], biases[ODD] = weight, bias
    odd = norm.run(x, weights, biases, dtype)
    has_bias = plain[3] is not None
    shift = bias if has_bias else 0.0

    reads = norm.reads_odd()
    _same(odd[0][~reads], plain[0][~reads])
    with np.errstate(invalid="ignore"):
        want = norm.sides(x.astype(dtype)) * weight + shift
    if not (math.isfinite(weight) and math.isfinite(shift)):
        _same(odd[0][reads], want[reads].astype(dtype))

    # Neither parameter's gradient reads either of them, and the input's reads
    # the weight alone.
    _same(odd[2], plain[2])
    if has_bias:
        _same(odd[3], plain[3])
    if weight == 1.5:
        weights[ODD], biases[ODD] = weight, 0.0
        _same(odd[1], norm.run(x, weights, biases, dtype)[1])
    elif not math.isfinite(weight):
        rows = norm.rows(*np.indices(x.shape))
        beside = np.isin(rows, rows[reads])
        if norm.given is not None:
            beside = reads
        _same(odd[1][~beside], plain[1][~beside])
        assert not np.isfinite(odd[1][beside]).any()


@pytest.mark.parametrize("weight", [0.0, -0.0, 1e-300, -2.5e-308, 1.0])
@pytest.mark.parametrize("bias", [0.5, 0.0, -1e300])
def test_evaluation_beside_statistics_at_the_ends_of_the_floats(weight, bias):
    """A value less the mean may pass every float where the output does not."""

    top = math.ldexp(2.0 - 2.0**-52, 1023)
    with decimal.localcontext(prec=1200, Emax=10**6, Emin=-(10**6)):
        for mean in (top, -top, top / 2):
            for var in (0.0, 1.0, top, 5e-324):
                values = [-top, top, 0.0, mean, math.nextafter(mean, 0.0), 1.0]
                x = mt.tensor(np.array(values)[:, None], requires_grad=True)
                out = F.batch_norm(
                    x,
                    mt.tensor(np.array([mean])),
                    mt.tensor(np.array([var])),
                    mt.tensor(np.array([weight])),
                    mt.tensor(np.array([bias])),
                    False,
                    0.1,
                    EPS,
                )
                out.sum().backward()
                under = Decimal(float(var)) + Decimal(EPS)
                inverse = 1 / under.sqrt()
                for value, got in zip(values, out.numpy()[:, 0].tolist()):
                    apart = Decimal(value) - Decimal(mean)
                    exact = Decimal(weight) * apart * inverse + Decimal(bias)
                    want = float(exact)
                    if apart == 0 or weight == 0.0:
                        want = math.copysign(0.0, weight) * float(apart) + bias
                        want = bias if math.isnan(want) else want
                    assert got == want, (value, mean, var)
                want = float(Decimal(weight) * inverse)
                assert x.grad.numpy()[:, 0].tolist() == [want] * len(values)
