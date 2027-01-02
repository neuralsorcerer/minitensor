# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""How the normalizations take what they are given.

Which shapes and dtypes each operand may have, and how a refusal names the one
it is about; what a Python list is read as; and the running buffers, which a
training step writes in place, both or, where one is refused, neither.
"""

from __future__ import annotations

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

RUNNING = ("batch_norm", "instance_norm")
BOTH = ("float32", "float64")
PARAMETERS = ("weight", "bias")
BUFFERS = ("running_mean", "running_var")
PER_CHANNEL = [
    *(("group_norm", name) for name in PARAMETERS),
    *((op, name) for op in RUNNING for name in PARAMETERS + BUFFERS),
]
ALIKE = [("layer_norm", "weight"), ("layer_norm", "bias"), ("rms_norm", "weight")]


def _values(shape, dtype="float64", seed=7):
    drawn = np.random.default_rng(seed).standard_normal(shape)
    return mt.Tensor(drawn, dtype=dtype)


def _call(op, x, **given):
    """`op` over the last axis of `x`, or over its channels."""

    if op in ("layer_norm", "rms_norm"):
        return getattr(F, op)(x, [x.shape[-1]], **given)
    if op == "group_norm":
        return F.group_norm(x, x.shape[1], **given)
    return getattr(F, op)(x, **given)


# --- what is refused, and by which name ----------------------------------------


@pytest.mark.parametrize(("op", "name"), PER_CHANNEL)
def test_an_operand_without_one_value_a_channel_is_named(op, name):
    with pytest.raises(
        ValueError, match=rf"{op} expects one {name} per channel \(3\), got 4"
    ):
        _call(op, _values((2, 3, 5)), **{name: mt.ones(4)})


@pytest.mark.parametrize(("op", "name"), ALIKE)
def test_an_operand_unlike_the_normalized_shape_is_named(op, name):
    with pytest.raises(ValueError, match=rf"(?s)\[5\].*\[4\].*the {name} of {op}"):
        _call(op, _values((2, 3, 5)), **{name: mt.ones(4, dtype="float64")})
    with pytest.raises(
        TypeError, match=rf"(?s)float64.*float32.*astype.*the {name} of {op}"
    ):
        _call(op, _values((2, 3, 5)), **{name: mt.ones(5, dtype="float32")})


@pytest.mark.parametrize("op", ["layer_norm", "rms_norm"])
def test_a_normalized_shape_that_is_not_the_input_s_is_refused(op):
    x = _values((2, 3, 5))
    for shape, match in [
        ([4, 5], rf"(?s)\[4, 5\].*\[3, 5\].*the last dimensions of the input of {op}"),
        ([1, 2, 3, 5], rf"{op} takes .* at most the input's 3 dimensions, got 4"),
        ([], rf"{op} requires normalized_shape to contain at least one dimension"),
    ]:
        for norm in (getattr(F, op), lambda x, of: getattr(x, op)(of)):
            with pytest.raises(ValueError, match=match):
                norm(x, shape)


@pytest.mark.parametrize("op", ["batch_norm", "layer_norm", "rms_norm"])
@pytest.mark.parametrize("dtype", ["int32", "int64", "bool"])
def test_an_input_that_is_no_float_is_refused_with_its_dtype(op, dtype):
    x = mt.ones((2, 3, 5), dtype=dtype)
    match = f"{op} only supports floating point tensors, got one of {dtype}"
    with pytest.raises(ValueError, match=match):
        _call(op, x)


@pytest.mark.parametrize("op", ["group_norm", "instance_norm"])
def test_an_input_of_booleans_is_refused(op):
    with pytest.raises(ValueError, match=rf"{op}\(\) takes a tensor of numbers"):
        _call(op, mt.ones((2, 3, 5), dtype="bool"))


@pytest.mark.parametrize("op", ["batch_norm", "group_norm"])
def test_an_input_without_a_channel_axis_is_refused(op):
    match = f"{op} expects a batch and a channel axis, got {{}} dimensions"
    for x in (_values((4,)), mt.tensor(1.5)):
        with pytest.raises(ValueError, match=match.format(x.ndim())):
            getattr(F, op)(x, *([1] if op == "group_norm" else []))


def test_a_number_of_groups_below_one_is_refused():
    with pytest.raises(ValueError, match="at least one group, got 0"):
        F.group_norm(_values((2, 4, 3)), 0)
    with pytest.raises(ValueError, match="non-negative integer, got -2"):
        F.group_norm(_values((2, 4, 3)), -2)


# --- shapes ----------------------------------------------------------------------


@pytest.mark.parametrize("op", ["batch_norm", "group_norm", "instance_norm"])
@pytest.mark.parametrize("training", [True, False])
def test_a_value_a_channel_is_taken_in_any_shape(op, training):
    x, flat = _values((4, 3, 5), "float32"), _values((4, 3))
    w, b = flat[0].detach(), flat[1].detach()
    mean, var = flat[2].detach(), flat[3].detach() ** 2
    mode = {
        "batch_norm": {"training": training},
        "instance_norm": {"use_input_stats": training},
    }.get(op, {})

    def run(shape):
        given = [each.reshape(shape).clone() for each in (w, b, mean, var)]
        weight, bias = (each.requires_grad_(True) for each in given[:2])
        buffers = dict(zip(BUFFERS, given[2:])) if op in RUNNING else {}
        out = _call(op, x, weight=weight, bias=bias, **buffers, **mode)
        out.backward(_values(x.shape, seed=8))
        for each in (weight, bias):
            assert tuple(each.grad.shape) == shape
        found = [out, weight.grad, bias.grad, *given[2:]]
        return [each.reshape(-1).tolist() for each in found]

    assert run((1, 3, 1)) == run((3, 1)) == run((3,))


@pytest.mark.parametrize("op", ["batch_norm", "group_norm", "instance_norm"])
def test_an_input_without_channels_has_an_output_without_values(op):
    given = [mt.zeros((0,), requires_grad=number < 2) for number in range(4)]
    x = mt.zeros((2, 0, 5), dtype="float64", requires_grad=True)
    parameters = dict(zip(PARAMETERS, given))
    if op == "group_norm":
        outs = [F.group_norm(x, 3, **parameters)]
    else:
        buffers = dict(zip(BUFFERS, given[2:]))
        flag = "training" if op == "batch_norm" else "use_input_stats"
        outs = [
            _call(op, x, **parameters, **buffers, **{flag: training})
            for training in (True, False)
        ]
    for out in outs:
        assert (out.dtype, tuple(out.shape)) == ("float64", (2, 0, 5))
        out.sum().backward()
    for each in (x, *given[:2]):
        assert tuple(each.grad.shape) == tuple(each.shape)


# --- Python values ---------------------------------------------------------------


def test_a_list_is_read_at_the_width_of_what_it_stands_beside():
    # It was typed on its own, and `0.1` read as the float32 near it.
    x, listed = _values((3, 2, 4)), [0.1, 0.7]
    typed = mt.tensor(listed, dtype="float64")
    want = F.group_norm(x, 1, typed, typed).tolist()
    assert F.group_norm(x, 1, listed, listed).tolist() == want
    assert F.group_norm(x.tolist(), 1, typed, listed).tolist() == want
    for stats in (True, False):
        want = F.instance_norm(x, typed.clone(), typed.clone(), typed, typed, stats)
        got = F.instance_norm(x, listed, listed, listed, listed, stats)
        assert got.dtype == "float64" and got.tolist() == want.tolist()


def test_a_buffer_that_is_no_tensor_is_read_and_not_moved():
    x, held = _values((3, 2, 4), "float32"), np.array([0.5, 1.5], dtype="float32")
    got = F.instance_norm(x, held, [1.0, 2.0])
    assert got.tolist() == F.instance_norm(x).tolist()
    assert held.tolist() == [0.5, 1.5]


# --- the running buffers -----------------------------------------------------------


@pytest.mark.parametrize("op", RUNNING)
def test_one_tensor_may_be_several_operands_of_an_evaluation(op):
    x, one = _values((4, 2, 3)), mt.tensor([2.0, 0.5], dtype="float64")
    flag = "training" if op == "batch_norm" else "use_input_stats"
    names = BUFFERS + PARAMETERS
    got = _call(op, x, **dict.fromkeys(names, one), **{flag: False})
    want = _call(op, x, **{name: one.clone() for name in names}, **{flag: False})
    assert got.tolist() == want.tolist()
    # A training step moves each, which then may be no other operand.
    for shared in (BUFFERS, ("running_mean", "weight"), ("running_var", "bias")):
        with pytest.raises(TypeError, match="each running buffer .* of its own"):
            _call(op, x, **dict.fromkeys(shared, one))
    assert one.tolist() == [2.0, 0.5]


@pytest.mark.parametrize("op", RUNNING)
@pytest.mark.parametrize("asks", BUFFERS)
def test_a_buffer_a_backward_pass_still_reads_keeps_both_as_they_were(op, asks):
    x = _values((4, 3, 2), "float32")
    buffers = {"running_mean": mt.zeros(3), "running_var": mt.ones(3)}
    buffers[asks].requires_grad_(True)
    read = (buffers[asks] * mt.tensor([1.0, 2.0, 3.0])).sum()
    with pytest.raises(ValueError, match=f"{op} would modify a tensor that a pending"):
        _call(op, x, **buffers)
    assert [each.tolist() for each in buffers.values()] == [[0.0] * 3, [1.0] * 3]
    read.backward()
    assert buffers[asks].grad.tolist() == [1.0, 2.0, 3.0]
    # No longer pending, it is moved, and asks for a gradient as it did.
    plain = {"running_mean": mt.zeros(3), "running_var": mt.ones(3)}
    _call(op, x, **plain)
    _call(op, x, **buffers)
    for name, each in buffers.items():
        assert each.tolist() == plain[name].tolist()
        assert each.requires_grad == (name == asks)


@pytest.mark.parametrize("op", RUNNING)
@pytest.mark.parametrize("dtype", BOTH)
def test_a_buffer_of_nothing_is_a_positive_zero(op, dtype):
    # Of values that are all `-0.0`, and so are the buffers.
    x = mt.zeros((2, 3, 4), dtype=dtype) * -1.0
    buffers = {name: mt.zeros(3, dtype=dtype) * -1.0 for name in BUFFERS}
    for momentum in (0.0, 0.25, 1.0):
        _call(op, x, **buffers, momentum=momentum)
        for each in buffers.values():
            assert each.tolist() == [0.0] * 3
            assert not np.signbit(each.numpy()).any()


@pytest.mark.parametrize("op", RUNNING)
def test_another_handle_on_a_buffer_keeps_what_it_held(op):
    mean = mt.zeros(2)
    before = mean.detach()
    _call(op, mt.tensor([[[1.0, 3.0], [4.0, 8.0]]]), running_mean=mean, momentum=0.5)
    assert mean.tolist() == [1.0, 3.0]
    assert before.tolist() == [0.0, 0.0]
