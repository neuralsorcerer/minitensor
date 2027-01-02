# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Normalizations whose operands differ in dtype, against exact values.

An input, a weight, a bias and running buffers may each be a float32 or a
float64. Every one is read as it is: an output is the value nearest its exact
one of the widest dtype among the operands it is formed from, each gradient the
one nearest of its own operand's, and a training step leaves in each buffer the
one nearest of the buffer's. They were formed step by step, each rounded at the
input's dtype, and a buffer took the wider dtype of the step that moved it.
"""

from __future__ import annotations

import decimal
import itertools
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

BOTH = ("float32", "float64")
TWO, THREE, FIVE = (list(itertools.product(BOTH, repeat=n)) for n in (2, 3, 5))

#: Digits the references carry, and how near a halfway point one that lies on
#: it is known to be.
DIGITS, HALFWAY = 260, Decimal("1e-240")


@pytest.fixture(autouse=True)
def _digits():
    with decimal.localcontext(prec=DIGITS):
        yield


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _nearest(value: Decimal, dtype: str) -> float:
    """The float of `dtype` nearest `value`, of two as near the even one."""

    scalar = np.dtype(dtype).type
    near = scalar(float(value))
    floats = [np.nextafter(near, scalar(side)) for side in (-np.inf, np.inf)]
    floats = sorted(
        (abs(Decimal(float(each)) - value), each) for each in [near, *floats]
    )
    (first, nearest), (second, other) = floats[:2]
    if second - first <= HALFWAY * max(second, Decimal("1e-1000")):
        bits = np.array([nearest, other]).view(f"u{near.itemsize}")
        nearest = nearest if bits[0] % 2 == 0 else other
    return float(nearest)


def _exact(array) -> list[Fraction]:
    return [Fraction(float(value)) for value in np.asarray(array).ravel()]


class _Row:
    """Values standardized together: less their mean, over the root of their
    variance plus `eps` -- or of the mean and variance `given`."""

    def __init__(self, x, eps, given=None):
        self.x = _exact(x)
        self.own = given is None
        count = len(self.x)
        self.mean = sum(self.x) / count if self.own else Fraction(float(given[0]))
        self.apart = [x - self.mean for x in self.x]
        spread = (
            sum(d * d for d in self.apart) / count
            if self.own
            else Fraction(float(given[1]))
        )
        self.divisor = spread + Fraction(eps)
        self.root = _decimal(self.divisor).sqrt()

    def outputs(self, w, b) -> list[Decimal]:
        return [
            _decimal(w * d) / self.root + _decimal(b)
            for d, w, b in zip(self.apart, w, b)
        ]

    def of_weight(self, g) -> Decimal:
        return _decimal(sum(g * d for g, d in zip(g, self.apart))) / self.root

    def of_input(self, g, w) -> list[Decimal]:
        h = [g * w for g, w in zip(g, w)]
        if not self.own:
            return [_decimal(h) / self.root for h in h]
        mean = sum(h) / len(h)
        along = sum(h * d for h, d in zip(h, self.apart)) / len(h) / self.divisor
        return [
            _decimal(h - mean - along * d) / self.root for h, d in zip(h, self.apart)
        ]


def _norm(kind: str, x, w, b, buffers, training: bool, eps: float):
    mean, var = buffers
    if kind == "batch":
        return F.batch_norm(x, mean, var, w, b, training, 0.3, eps)
    if kind == "instance":
        return F.instance_norm(x, mean, var, w, b, training, 0.3, eps)
    return F.group_norm(x, int(kind[-1]), w, b, eps)


def _rows(kind: str, shape: tuple[int, ...]) -> list[np.ndarray]:
    """The places of each of the rows a normalization takes together."""

    places = np.arange(np.prod(shape)).reshape(shape)
    if kind == "batch":
        return [places[:, c].ravel() for c in range(shape[1])]
    groups = shape[1] if kind == "instance" else int(kind[-1])
    return list(places.reshape(shape[0] * groups, -1))


def _draw(rng, shape, dtype, scale=1.0, offset=0.0):
    return (offset + scale * rng.standard_normal(shape)).astype(dtype)


def _tensor(array, requires_grad=False):
    if array is None:
        return None
    return mt.Tensor(array.copy(), dtype=str(array.dtype), requires_grad=requires_grad)


def _check(kind, x, w, b, buffers, training, eps, rng):
    """The outputs and the gradients of `x`, `w` and `b`, each against its
    exact value in the dtype it is to have."""

    channels = x.shape[1]
    given = kind != "group" and not training
    formed = [x, w, b, *(buffers if given else ())]
    # An int64 input is answered in float64, and an int32 in float32.
    whole = x.dtype.kind == "i"
    wide = x.dtype == np.int64 or any(
        each is not None and each.dtype == np.float64 for each in formed
    )
    dtype = BOTH[wide]
    tensors = [_tensor(x, not whole), _tensor(w, True), _tensor(b, True)]
    out = _norm(kind, *tensors, [_tensor(b) for b in buffers], training, eps)
    g = _draw(rng, x.shape, dtype)
    out.backward(mt.Tensor(g, dtype=dtype))
    assert out.dtype == dtype

    channel = np.broadcast_to(
        np.arange(channels).reshape(1, channels, *[1] * (x.ndim - 2)), x.shape
    ).ravel()
    weights = _exact(np.ones(channels) if w is None else w)
    biases = _exact(np.zeros(channels) if b is None else b)
    upstream = _exact(g)
    want_out, want_x = [None] * x.size, [None] * x.size
    want_w = [Decimal(0)] * channels
    if given:
        groups = [_rows("batch", x.shape)[c] for c in range(channels)]
    else:
        groups = _rows(kind, x.shape)
    for number, places in enumerate(groups):
        stats = (buffers[0][number], buffers[1][number]) if given else None
        row = _Row(x.ravel()[places], eps, stats)
        ws = [weights[channel[place]] for place in places]
        bs = [biases[channel[place]] for place in places]
        gs = [upstream[place] for place in places]
        for place, y in zip(places, row.outputs(ws, bs)):
            want_out[place] = _nearest(y, dtype)
        for place, slope in zip(places, [] if whole else row.of_input(gs, ws)):
            want_x[place] = _nearest(slope, str(x.dtype))
        for c in sorted(set(channel[places])):
            part = [g if channel[p] == c else Fraction(0) for p, g in zip(places, gs)]
            want_w[c] += row.of_weight(part)
    assert out.numpy().ravel().tolist() == want_out
    if whole:
        assert tensors[0].grad is None
    else:
        assert tensors[0].grad.dtype == str(x.dtype)
        assert tensors[0].grad.numpy().ravel().tolist() == want_x
    if w is not None:
        assert tensors[1].grad.dtype == str(w.dtype)
        assert tensors[1].grad.numpy().tolist() == [
            _nearest(slope, str(w.dtype)) for slope in want_w
        ]
    if b is not None:
        want_b = [Fraction(0)] * channels
        for c, value in zip(channel, upstream):
            want_b[c] += value
        assert tensors[2].grad.dtype == str(b.dtype)
        assert tensors[2].grad.numpy().tolist() == [
            _nearest(_decimal(slope), str(b.dtype)) for slope in want_b
        ]


@pytest.mark.parametrize("kind", ["batch", "instance", "group1", "group2"])
@pytest.mark.parametrize("dtypes", THREE)
def test_a_training_step_rounds_once_in_each_dtype(kind, dtypes):
    rng = np.random.default_rng(len(kind) + 7 * BOTH.index(dtypes[0]))
    for shape in [(3, 2, 4), (4, 2, 1), (2, 4, 2, 3)]:
        # A value on its own is its mean, which leaves nothing.
        if shape[2:] == (1,) and kind in ("instance", "group2"):
            continue
        for offset, eps in [(0.0, 1e-5), (100.0, 0.0)]:
            x = _draw(rng, shape, dtypes[0], offset=offset)
            w, b = (_draw(rng, shape[1], dtype) for dtype in dtypes[1:])
            _check(kind, x, w, b, (None, None), True, eps, rng)
    _check(kind, x, w, None, (None, None), True, eps, rng)
    _check(kind, x, None, b, (None, None), True, eps, rng)


@pytest.mark.parametrize("kind", ["batch", "instance"])
@pytest.mark.parametrize("dtypes", FIVE)
def test_an_evaluation_rounds_once_in_each_dtype(kind, dtypes):
    rng = np.random.default_rng(len(kind) + 7 * BOTH.index(dtypes[0]))
    of_x, of_w, of_b, of_mean, of_var = dtypes
    for shape in [(3, 2, 4), (4, 3, 1)]:
        buffers = (
            _draw(rng, shape[1], of_mean),
            np.abs(_draw(rng, shape[1], of_var)),
        )
        w, b = _draw(rng, shape[1], of_w), _draw(rng, shape[1], of_b)
        _check(kind, _draw(rng, shape, of_x), w, b, buffers, False, 1e-3, rng)
    _check(kind, _draw(rng, shape, of_x), None, None, buffers, False, 0.0, rng)


@pytest.mark.parametrize("least", [0, 2**24, 2**31 - 100])
@pytest.mark.parametrize("of_x", ["int32", "int64"])
@pytest.mark.parametrize("kind", ["instance", "group1", "group2"])
def test_integers_are_taken_as_they_are(kind, of_x, least):
    # An int32 was rounded to the float32 nearest it before its mean was taken
    # from it: 2^24 and 2^24 + 1 were the same number, and standardized to zeros.
    rng = np.random.default_rng(41)
    x = (least + rng.integers(-9, 10, (3, 2, 5))).astype(of_x)
    for of_w, of_b in TWO:
        w, b = _draw(rng, 2, of_w), _draw(rng, 2, of_b)
        _check(kind, x, w, b, (None, None), True, 1e-5, rng)
    if kind == "instance":
        for of_mean, of_var in TWO:
            mean = _draw(rng, 2, of_mean, offset=float(least))
            var = np.abs(_draw(rng, 2, of_var))
            w, b = _draw(rng, 2, "float32"), _draw(rng, 2, "float32")
            _check(kind, x, w, b, (mean, var), False, 1e-3, rng)


def test_neighbouring_integers_standardize_to_ones():
    for dtype, least in [("int32", 2**24), ("int64", 2**53 - 1)]:
        x = mt.tensor([[[least + 1, least]]], dtype=dtype)
        for got in (
            F.group_norm(x, 1, eps=0.0),
            F.instance_norm(x, eps=0.0),
            F.instance_norm(x, [least], [0.25], use_input_stats=False, eps=0.0) - 1.0,
        ):
            assert got.tolist() == [[[1.0, -1.0]]]


@pytest.mark.parametrize("of_w", BOTH)
def test_a_huge_weight_lifts_no_value_lost_to_the_subnormals(of_w):
    # `g / sqrt(var)` lies below every normal float64, and the weight brings it
    # back: what the quotient lost there was the float32 gradient's to keep.
    rng = np.random.default_rng(43)
    x = _draw(rng, (4, 2, 3), "float32")
    w = np.array([1.1, -1.7]) * (2.0**1000 if of_w == "float64" else 2.0**100)
    mean, var = np.zeros(2), np.array([2.0**200, 3.0 * 2.0**300])
    for least in (-900, -960, -985):
        g = rng.standard_normal(x.shape) * 2.0**least
        xs, ws = _tensor(x, True), _tensor(w.astype(of_w), True)
        out = F.batch_norm(xs, _tensor(mean), _tensor(var), ws, None, False, 0.1, 0.0)
        out.backward(mt.Tensor(g, dtype="float64"))
        for c in range(2):
            row = _Row(x[:, c], 0.0, (mean[c], var[c]))
            scale = [Fraction(float(w.astype(of_w)[c]))] * 12
            want = row.of_input(_exact(g[:, c]), scale)
            got = xs.grad.numpy()[:, c].ravel().tolist()
            assert got == [_nearest(each, "float32") for each in want]


def _moved(x, old_mean, old_var, momentum, runs):
    """What a step leaves in the two buffers of the channel with values `x`."""

    values, rate = _exact(x), Fraction(momentum)
    count = len(values) // runs
    spreads = []
    for run in range(runs):
        part = values[run * count : (run + 1) * count]
        mean = sum(part) / count
        spreads.append(sum((v - mean) ** 2 for v in part) / max(count - 1, 1))
    mean, var = sum(values) / len(values), sum(spreads) / runs
    old_mean, old_var = Fraction(float(old_mean)), Fraction(float(old_var))
    return (
        _decimal((1 - rate) * old_mean + rate * mean),
        _decimal((1 - rate) * old_var + rate * var),
    )


@pytest.mark.parametrize(
    ("kind", "dtypes"),
    [
        *((kind, dtypes) for kind in ("batch", "instance") for dtypes in THREE),
        *(("instance", (of_x, *of)) for of_x in ("int32", "int64") for of in TWO),
    ],
)
def test_a_buffer_is_moved_in_its_own_dtype(kind, dtypes):
    rng = np.random.default_rng(17)
    of_x, of_mean, of_var = dtypes
    x = _draw(rng, (5, 3, 4), "float64", offset=3.0)
    if of_x.startswith("int"):
        x = 2**24 + 7.0 * x
    x = x.astype(of_x)
    old = _draw(rng, 3, of_mean), np.abs(_draw(rng, 3, of_var))
    want = [
        _moved(x[:, c], old[0][c], old[1][c], 0.3, 5 if kind == "instance" else 1)
        for c in range(3)
    ]
    # Both, and either on its own.
    for given in [(True, True), (True, False), (False, True)]:
        buffers = [_tensor(b) if g else None for b, g in zip(old, given)]
        out = _norm(kind, _tensor(x), None, None, buffers, True, 1e-5)
        assert out.dtype == of_x.replace("int", "float")
        for nth, buffer in enumerate(buffers):
            if buffer is None:
                continue
            dtype = dtypes[1 + nth]
            assert buffer.dtype == dtype
            assert buffer.numpy().tolist() == [
                _nearest(moved[nth], dtype) for moved in want
            ]


def test_an_integer_buffer_takes_the_input_dtype():
    x = np.array([[1.0, 2.0], [3.0, 7.0]], dtype="float32")
    mean = mt.tensor([4, 4], dtype="int64")
    var = mt.tensor([2, 4], dtype="int32")
    F.batch_norm(mt.Tensor(x), mean, var, momentum=0.5)
    assert (mean.dtype, mean.tolist()) == ("float32", [3.0, 4.25])
    assert (var.dtype, var.tolist()) == ("float32", [2.0, 8.25])
    # `instance_norm` kept the integers, and cut off what they cannot hold.
    for of_x, want in [
        ("float32", "float32"),
        ("int32", "float32"),
        ("int64", "float64"),
    ]:
        mean = mt.tensor([4, 4], dtype="int64")
        var = mt.tensor([2, 4], dtype="int32")
        stacked = mt.Tensor(x.reshape(1, 2, 2).astype(of_x))
        F.instance_norm(stacked, mean, var, momentum=0.5)
        assert (mean.dtype, mean.tolist()) == (want, [2.75, 4.5])
        assert (var.dtype, var.tolist()) == (want, [1.25, 6.0])


@pytest.mark.parametrize("dtype", BOTH)
def test_a_buffer_that_is_not_finite_leaves_the_other_alone(dtype):
    rng = np.random.default_rng(23)
    x = _draw(rng, (6, 1, 3), dtype)
    mean, var = _moved(x[:, 0], 0.1, 0.0, 0.3, 1)
    for odd in (np.inf, np.nan):
        buffers = _tensor(np.array([0.1], dtype="float64")), _tensor(np.array([odd]))
        F.batch_norm(_tensor(x), *buffers, momentum=0.3)
        assert buffers[0].tolist() == [_nearest(mean, "float64")]
        assert np.array_equal(buffers[1].numpy(), [odd], equal_nan=True)
        buffers = _tensor(np.array([odd])), _tensor(np.array([0.0], dtype="float32"))
        F.batch_norm(_tensor(x), *buffers, momentum=0.3)
        assert np.array_equal(buffers[0].numpy(), [odd], equal_nan=True)
        assert buffers[1].tolist() == [_nearest(var, "float32")]


@pytest.mark.parametrize("dtype", BOTH)
def test_the_mean_of_one_position_moves_its_buffer(dtype):
    # Of a position alone there is no spread, which only `running_var` takes.
    rng = np.random.default_rng(29)
    x = _draw(rng, (7, 2, 1), dtype)
    old = _draw(rng, 2, dtype)
    mean = _tensor(old)
    F.instance_norm(_tensor(x), running_mean=mean, momentum=0.3)
    want = [_moved(x[:, c], old[c], 0.0, 0.3, 7)[0] for c in range(2)]
    assert mean.tolist() == [_nearest(each, dtype) for each in want]
    with pytest.raises(ValueError, match="more than one position"):
        F.instance_norm(_tensor(x), running_var=mean)


@pytest.mark.parametrize("dtype", BOTH)
@pytest.mark.parametrize("kind", ["batch", "instance", "group5"])
def test_an_upstream_gradient_that_is_the_same_everywhere_leaves_nothing(kind, dtype):
    # Each channel's standardized values add up to nothing. Their sum used to be
    # what the roundings left, near 1e-15 in float32 and 1e-31 in float64.
    rng = np.random.default_rng(3)
    for scale in (1.0, 1.0 / 3.0):
        x = _tensor(_draw(rng, (6, 5, 7), dtype), True)
        w, b = (_tensor(_draw(rng, 5, dtype), True) for _ in range(2))
        out = _norm(kind, x, w, b, (None, None), True, 1e-5)
        out.backward(mt.full(out.shape, scale, dtype=dtype))
        assert w.grad.tolist() == [0.0] * 5
        assert not x.grad.numpy().any()


@pytest.mark.parametrize("dtype", BOTH)
@pytest.mark.parametrize("kind", ["batch", "instance", "layer", "rms"])
def test_a_weight_gradient_halfway_between_floats_goes_to_the_even_one(kind, dtype):
    # Of two values either side of zero each standardizes to a one, so the
    # weight's gradient is a sum of upstream gradients.
    half = 2.0 ** (-24 if dtype == "float32" else -53)
    for least, want in [
        (0.0, 1.0),
        (half * 2.0**-60, 1.0 + 2.0 * half),
        (-half * 2.0**-60, 1.0),
        (2.0 * half, 1.0 + 4.0 * half),
    ]:
        # Of each pair the first standardizes to minus one.
        pairs = [[-1.0, 1.0], [-3.0, 3.0], [-0.5, 0.5]]
        g = [[0.0, 1.0], [-half, 0.0], [0.0, least]]
        x, g = (mt.tensor(rows, dtype=dtype) for rows in (pairs, g))
        w = mt.ones((1,), dtype=dtype, requires_grad=True)
        if kind == "layer":
            w = mt.ones((2,), dtype=dtype, requires_grad=True)
            F.layer_norm(x, [2], w, eps=0.0).backward(g)
            assert w.grad.tolist() == [_nearest(Decimal(half), dtype), 1.0 + least]
            continue
        if kind == "rms":
            # Three rows of one value, each of which is over itself.
            x, g = mt.tensor([[1.0], [3.0], [0.5]], dtype=dtype), g.sum(1, True)
            g = g * mt.tensor([[1.0], [-1.0], [1.0]], dtype=dtype)
            F.rms_norm(x, [1], w, eps=0.0).backward(g)
        elif kind == "instance":
            F.instance_norm(x.unsqueeze(1), weight=w, eps=0.0).backward(g.unsqueeze(1))
        else:
            # One pair of values far more often than the others are.
            x = mt.tensor([[-1.0], [1.0], [1.0], [-1.0]], dtype=dtype)
            g = mt.tensor([[0.0], [1.0], [half], [-least]], dtype=dtype)
            F.batch_norm(x, weight=w, eps=0.0).backward(g)
        assert w.grad.tolist() == [want], (least, want)


@pytest.mark.parametrize("dtype", BOTH)
def test_a_constant_channel_is_nothing_but_its_bias(dtype):
    x = np.full((3, 2, 4), 0.1, dtype=dtype)
    x[:, 1] = np.arange(12.0).reshape(3, 4)
    w = np.array([1.7, -0.3], dtype=dtype)
    b = np.array([-0.3, 0.7], dtype="float32")
    for kind in ("batch", "instance"):
        xs, ws, bs = (_tensor(each, True) for each in (x, w, b))
        out = _norm(kind, xs, ws, bs, (None, None), True, 1e-5)
        assert (out.numpy()[:, 0] == b[0]).all()
        out.backward(mt.Tensor(np.arange(24.0).reshape(3, 2, 4), dtype=out.dtype))
        assert ws.grad.tolist()[0] == 0.0
        # `u / sqrt(eps)`, for there is no spread to divide by.
        row = _Row(x[:, 0] if kind == "batch" else x[0, 0], 1e-5)
        g = [Fraction(i + 8 * k) for k in range(3) for i in range(4)]
        g = g if kind == "batch" else g[:4]
        want = row.of_input(g, [Fraction(float(w[0]))] * len(g))
        got = xs.grad.numpy()[:, 0].ravel()[: len(g)].tolist()
        assert got == [_nearest(each, dtype) for each in want]


@pytest.mark.parametrize("dtype", BOTH)
@pytest.mark.parametrize("other", BOTH)
def test_a_value_that_is_not_finite_keeps_to_its_own_channel(dtype, other):
    rng = np.random.default_rng(31)
    x, g = _draw(rng, (4, 3, 5), dtype), _draw(rng, (4, 3, 5), "float64")
    w, b = _draw(rng, 3, other), _draw(rng, 3, other)

    def run(x, kind):
        xs, ws, bs = (_tensor(each, True) for each in (x, w, b))
        out = _norm(kind, xs, ws, bs, (None, None), True, 1e-5)
        out.backward(mt.Tensor(g, dtype="float64").astype(out.dtype))
        return [each.numpy() for each in (out, xs.grad, ws.grad, bs.grad)]

    for kind, odd in [(k, o) for k in ("batch", "instance") for o in (np.nan, np.inf)]:
        spoilt = x.copy()
        spoilt[2, 1, 3] = odd
        plain, found = run(x, kind), run(spoilt, kind)
        lost = np.zeros(x.shape, dtype=bool)
        lost[(slice(None), 1) if kind == "batch" else (2, 1)] = True
        for want, got in zip(plain[:2], found[:2]):
            assert np.isnan(got[lost]).all()
            assert np.array_equal(got[~lost], want[~lost])
        assert np.isnan(found[2][1])
        assert found[2][[0, 2]].tolist() == plain[2][[0, 2]].tolist()
        assert found[3].tolist() == plain[3].tolist()


@pytest.mark.parametrize("dtype", BOTH)
@pytest.mark.parametrize("kind", ["batch", "instance", "group5"])
def test_an_infinite_gradient_that_is_the_same_everywhere_is_no_number(kind, dtype):
    # Infinitely much either way: the finite one leaves exactly nothing.
    rng = np.random.default_rng(37)
    x = _tensor(_draw(rng, (6, 5, 7), dtype), True)
    w, b = (_tensor(_draw(rng, 5, dtype), True) for _ in range(2))
    out = _norm(kind, x, w, b, (None, None), True, 1e-5)
    out.backward(mt.full(out.shape, np.inf, dtype=dtype))
    assert np.isnan(x.grad.numpy()).all() and np.isnan(w.grad.numpy()).all()
    assert (b.grad.numpy() == np.inf).all()


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("kind", ["batch", "instance", "group2"])
def test_an_empty_batch_has_empty_outputs_and_gradients_of_nothing(kind, training):
    x = mt.zeros((0, 2, 3), dtype="float32", requires_grad=True)
    w = mt.ones((2,), dtype="float64", requires_grad=True)
    b = mt.ones((2,), dtype="float32", requires_grad=True)
    buffers = [mt.tensor(v, dtype="float32") for v in ([1.5, 2.5], [3.5, 4.5])]
    out = _norm(kind, x, w, b, buffers, training, 1e-5)
    assert (out.dtype, tuple(out.shape)) == ("float64", (0, 2, 3))
    out.sum().backward()
    for operand in (x, w, b):
        assert operand.grad.dtype == operand.dtype
        assert tuple(operand.grad.shape) == tuple(operand.shape)
        assert not operand.grad.numpy().any()
    assert [buffer.tolist() for buffer in buffers] == [[1.5, 2.5], [3.5, 4.5]]


def test_only_floats_are_normalized():
    whole = mt.tensor([[1, 2, 4], [3, 5, 9]], dtype="int64")
    with pytest.raises(ValueError, match="batch_norm only supports floating point"):
        F.batch_norm(whole)
    # The other two take integers as the floats they are, in either mode.
    stacked = whole.reshape(1, 2, 3)
    floats = stacked.astype("float64")
    assert (
        F.group_norm(whole, 3).tolist()
        == F.group_norm(whole.astype("float64"), 3).tolist()
    )
    assert F.instance_norm(stacked).tolist() == F.instance_norm(floats).tolist()
    buffers = mt.tensor([1.0, 2.0]), mt.tensor([4.0, 3.0])
    given = [
        F.instance_norm(each, *buffers, use_input_stats=False)
        for each in (stacked, floats)
    ]
    assert given[0].dtype == "float64" and given[0].tolist() == given[1].tolist()
    # An integer or boolean weight counts as the numbers it holds.
    x = mt.tensor([[1.0, 2.0], [3.0, 7.0], [0.5, 0.25]], dtype="float32")
    for of, held in (("int64", [2, 0]), ("bool", [True, False])):
        weight = mt.tensor(held, dtype=of)
        for op in (
            lambda w: F.batch_norm(x, weight=w),
            lambda w: F.group_norm(x, 1, weight=w),
            lambda w: F.batch_norm(x, *buffers, weight=w, training=False),
        ):
            got = op(weight)
            assert got.dtype == "float32"
            assert got.tolist() == op(weight.astype("float32")).tolist()
