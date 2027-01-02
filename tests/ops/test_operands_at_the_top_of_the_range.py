# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Operands at the ends of float64's range are answered like any others.

What a difference with the largest float leaves of itself was lost where it lies
halfway between two floats: the kernels that take it as an exact pair panicked
over the NaN in its place, or gave it on. And a slope past every float became an
infinity before it met the incoming gradient, which at zero then gave NaN, where
a zero gradient beside any slope that is finite at all is a zero.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

MAX = math.ldexp(2.0 - 2.0**-52, 1023)
STEP = 2.0**971
#: Less the largest float, each of these lies halfway between two floats, and
#: every other of them leaves the larger of the two.
TIES = [count * 2.0**970 for count in (1, 3, 5, 7, 11, 1001, 2**51 + 3)]


def float64(values, requires_grad=False):
    return mt.tensor(
        np.asarray(values, dtype=np.float64),
        dtype="float64",
        requires_grad=requires_grad,
    )


def nearest(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


#: Far less than any two floats here are apart, for an exact value that lies
#: just beside a halfway point.
HAIR = Fraction(1, 1 << 200)


def gradients(function, operands, flow):
    tensors = [float64(operand, requires_grad=True) for operand in operands]
    function(*tensors).backward(flow)
    return [tensor.grad.numpy() for tensor in tensors]


@pytest.mark.parametrize("tie", TIES)
def test_log_softmax_and_the_losses_of_two_scores(tie):
    apart = Fraction(MAX) - Fraction(tie)
    row = [[tie, MAX]]
    logs = F.log_softmax(float64(row), 1).tolist()[0]
    assert logs[0] == nearest(-apart - HAIR)
    assert logs[1] == 0.0
    assert F.softmax(float64(row), 1).tolist() == [[0.0, 1.0]]
    target = mt.tensor([0])
    loss = nearest(apart + HAIR)
    assert F.cross_entropy(float64(row), target).item() == loss
    # `(1 - p)^2` of it, which moves the loss to below the halfway point.
    focal = F.focal_loss(float64(row), target, 1.0, 2.0, "sum").item()
    assert focal == nearest(apart - HAIR)
    for function in (
        lambda z: F.cross_entropy(z, target),
        lambda z: F.focal_loss(z, target, 1.0, 0.0, "sum"),
        lambda z: F.focal_loss(z, target, 1.0, 2.0, "sum"),
    ):
        (grad,) = gradients(function, [row], None)
        assert grad.tolist() == [[-1.0, 1.0]]
    (grad,) = gradients(lambda z: F.log_softmax(z, 1), [row], float64([[1.0, 0.0]]))
    assert grad.tolist() == [[1.0, -1.0]]


@pytest.mark.parametrize("tie", TIES)
def test_one_step_of_a_labelling(tie):
    """The blank, the label and a third class at one step: the loss is minus the
    label's score, whatever the largest beside it."""

    scores = [[[MAX, tie, 0.0]]]
    lengths = mt.tensor([1])
    loss = F.ctc_loss(float64(scores), mt.tensor([[1]]), lengths, lengths, 0, "sum")
    assert loss.item() == -tie


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("tie", TIES)
def test_distances(tie, sign):
    a, b = sign * tie, sign * MAX
    apart = Fraction(MAX) - Fraction(tie)
    for p in (0.5, 1.0, 1.5, 2.0, 3.0, math.inf, -math.inf):
        assert mt.cdist(float64([[a]]), float64([[b]]), p).item() == nearest(apart)
        assert mt.dist(float64([a]), float64([b]), p).item() == nearest(apart)
        assert mt.pdist(float64([[a], [b]]), p).item() == nearest(apart)
    # Beside a second difference, which moves the distance off the halfway
    # point, or for the largest and the least does not.
    for p, want in (
        (1.0, apart + 1),
        (1.5, apart + HAIR),
        (2.0, apart + HAIR),
        (3.0, apart + HAIR),
        (math.inf, apart),
        (-math.inf, Fraction(1)),
    ):
        got = mt.cdist(float64([[a, 2.0]]), float64([[b, 1.0]]), p).item()
        assert got == nearest(want), p
        assert mt.dist(float64([a, 2.0]), float64([b, 1.0]), p).item() == nearest(want)


@pytest.mark.parametrize("tie", TIES)
def test_regression_losses(tie):
    apart = Fraction(MAX) - Fraction(tie)
    for a, b in ((tie, MAX), (MAX, tie), (-tie, -MAX)):
        x, t = float64([a]), float64([b])
        assert F.l1_loss(x, t).item() == nearest(apart)
        # `|d| - δ / 2` and `|d| - log 2`, each just below the halfway point.
        assert F.smooth_l1_loss(x, t).item() == nearest(apart - Fraction(1, 2))
        assert F.huber_loss(x, t).item() == nearest(apart - Fraction(1, 2))
        assert F.log_cosh_loss(x, t).item() == nearest(apart - HAIR)
        assert F.mse_loss(x, t).item() == math.inf
        for loss, slope in (
            (F.smooth_l1_loss, 1.0),
            (F.huber_loss, 1.0),
            (F.log_cosh_loss, 1.0),
            (F.l1_loss, 1.0),
        ):
            grad, other = gradients(loss, [[a], [b]], None)
            want = math.copysign(slope, a - b)
            assert (grad.item(), other.item()) == (want, -want), loss


@pytest.mark.parametrize("tie", TIES)
def test_logaddexp_and_its_shares(tie):
    for name, beside in (("logaddexp", MAX), ("logaddexp2", MAX), ("maximum", MAX)):
        function = getattr(mt, name)
        assert function(float64([tie]), float64([beside])).item() == MAX
        assert function(float64([-tie]), float64([-beside])).item() == -tie
        for flow in (1.0, -1e-300, 0.0):
            # Alone, and with one operand shared by several positions.
            for positions in (1, 3):
                grads = gradients(
                    function,
                    [[tie] * positions, [beside]],
                    float64([flow] * positions),
                )
                assert grads[0].tolist() == [0.0] * positions
                total = nearest(positions * Fraction(flow))
                assert grads[1].tolist() == [total]


@pytest.mark.parametrize("function", ["i0", "i1"])
def test_the_bessel_slopes_at_the_largest_float(function):
    for x in (MAX, MAX - STEP, MAX / 2, 1e300):
        for side in (x, -x):
            # `I_0` is even and `I_1` odd, and so are their slopes the other way.
            sign = math.copysign(1.0, side) if function == "i0" else 1.0
            for flow, size in ((1.0, math.inf), (-5e-324, math.inf), (0.0, 0.0)):
                (grad,) = gradients(getattr(mt, function), [[side]], float64([flow]))
                want = math.copysign(size, flow) * sign
                assert grad.item() == want
                assert math.copysign(1.0, grad.item()) == math.copysign(1.0, want)


def _dense(reduction, smoothing=0.0):
    return lambda z, t: F.cross_entropy(z, t, reduction, label_smoothing=smoothing)


TARGET = mt.tensor([1.0, -1.0], dtype="float64")

# Operands at which a slope is finite but past every float: for each of them its
# sign, or 0 where the slope itself is zero or a float.
PAST_THE_RANGE = {
    "cross_entropy of a score per class": (
        _dense("sum"),
        [[[0.5, MAX, 1.0]], [[MAX, MAX, 1.0]]],
    ),
    "smoothed": (_dense("sum", 0.1), [[[0.5, MAX, 1.0]], [[MAX, MAX, 1.0]]]),
    "its scores' own": (_dense("sum"), [[[-MAX, MAX, 0.0]], [[0.5, 0.25, 0.25]]]),
    "poisson_nll_loss": (
        lambda x, t: F.poisson_nll_loss(x, t, True, False, 1e-8, "sum"),
        [[800.0, 1400.0, -3.0], [1.0, MAX, MAX]],
    ),
    "var": (lambda x: mt.var(x, 0), [[MAX, -MAX, MAX]]),
    "nanvar": (lambda x: mt.nanvar(x, 0), [[MAX, math.nan, -MAX, MAX]]),
    "margin_ranking_loss": (
        lambda a, b: F.margin_ranking_loss(
            a, b, TARGET.detach().requires_grad_(True), 0.0, "sum"
        ),
        [[-MAX, MAX], [MAX, -MAX]],
    ),
    "square": (lambda x: x * x, [[MAX, -MAX]]),
    "a product": (lambda x, y: (x * y), [[MAX, -MAX], [MAX, MAX]]),
    "exp": (mt.exp, [[800.0, MAX]]),
    "sinh": (mt.sinh, [[800.0, -MAX]]),
    "cosh": (mt.cosh, [[800.0, -MAX]]),
    "pow": (lambda x: x**5.0, [[1e100, -1e100]]),
    "reciprocal": (mt.reciprocal, [[1e-200, -1e-200]]),
    "division": (lambda x, y: x / y, [[MAX, -MAX], [1e-200, 1e-200]]),
    "log": (mt.log, [[5e-324, 1e-310]]),
    "sqrt": (mt.sqrt, [[5e-324, 1e-310]]),
    "rsqrt": (mt.rsqrt, [[5e-324, 1e-310]]),
}


@pytest.mark.parametrize("name", PAST_THE_RANGE)
def test_a_zero_gradient_gives_zeros_beside_slopes_past_every_float(name):
    function, operands = PAST_THE_RANGE[name]
    shape = tuple(function(*map(float64, operands)).shape)
    # The sign of each slope, from the least incoming gradient there is.
    signs = gradients(function, operands, float64(np.full(shape, 5e-324)))
    for zero in (0.0, -0.0):
        grads = gradients(function, operands, float64(np.full(shape, zero)))
        for operand, grad, slope in zip(operands, grads, signs, strict=True):
            finite = np.isfinite(np.asarray(operand))
            assert not np.any(grad[finite]), name
            # Where the least gradient leaves a slope, its sign is the zero's.
            told = finite & (slope != 0.0) & ~np.isnan(slope)
            np.testing.assert_array_equal(
                np.signbit(grad[told]), np.signbit(slope[told]) ^ np.signbit(zero)
            )


def test_the_target_of_a_ranking_past_the_range():
    """Its slope is `x2 - x1`, which two floats may take past the range."""

    target = float64([1.0, -1.0], requires_grad=True)
    loss = F.margin_ranking_loss(
        float64([-MAX, MAX]), float64([MAX, -MAX]), target, 0.0, "none"
    )
    loss.backward(float64([0.0, -0.0]))
    grads = target.grad.numpy()
    assert not np.any(grads)
    assert np.signbit(grads).tolist() == [False, False]
    target.zero_grad()
    loss = F.margin_ranking_loss(
        float64([-MAX, MAX]), float64([MAX, -MAX]), target, 0.0, "none"
    )
    loss.backward(float64([2.0**-10, 2.0**-10]))
    assert target.grad.tolist() == [MAX * 2.0**-9, -MAX * 2.0**-9]


@pytest.mark.parametrize(
    ("function", "x", "sign"),
    [
        (mt.rsqrt, 1e300, -1.0),
        (mt.rsqrt, MAX, -1.0),
        (mt.exp, -1e5, 1.0),
        (mt.reciprocal, 1e300, -1.0),
        (mt.erf, 100.0, 1.0),
        (mt.erfc, 100.0, -1.0),
        (mt.tanh, 1e5, 1.0),
        (lambda x: x**-3.0, 1e200, -1.0),
    ],
)
def test_an_infinite_gradient_beside_a_slope_below_every_float(function, x, sign):
    """Such a slope is not a zero, and an infinite gradient keeps its size."""

    for flow in (math.inf, -math.inf):
        (grad,) = gradients(function, [[x]], float64([flow]))
        assert grad.item() == sign * flow
