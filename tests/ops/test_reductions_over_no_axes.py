# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""An empty list of axes leaves each element a slice of its own.

It is a reduction like any other, of slices of one element: what it gives has
the dtype the reduction answers in, a NaN is still passed over by the forms
that pass over one, and what a dtype has no answer for is still refused. The
mean of an int64 over no axes came back an int64, its sum over them kept the
dtype of an int32, a boolean had a mean, and `nansum` kept a NaN.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitensor as mt

NONE = [[], ()]


@pytest.mark.parametrize("dims", NONE)
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_integers_answer_in_the_dtype_of_the_reduction(dtype, dims):
    tensor = mt.tensor([[3, -1], [0, 7]], dtype=dtype)
    real = "float32" if dtype == "int32" else "float64"
    values = tensor.tolist()
    for keepdim in (False, True):
        for name in ("sum", "nansum", "prod", "nanprod"):
            got = getattr(mt, name)(tensor, dims, keepdim)
            assert (got.dtype, got.tolist()) == ("int64", values), name
        for name in ("mean", "nanmean"):
            got = getattr(mt, name)(tensor, dims, keepdim)
            assert (got.dtype, got.tolist()) == (real, values), name
        for name in ("amax", "amin", "nanamax", "nanamin"):
            got = getattr(mt, name)(tensor, dims, keepdim)
            assert (got.dtype, got.tolist()) == (dtype, values), name
        count = mt.count_nonzero(tensor, dims, keepdim)
        assert (count.dtype, count.tolist()) == ("int64", [[1, 1], [0, 1]])
        assert mt.any(tensor, dims, keepdim).tolist() == [[True, True], [False, True]]
        assert mt.all(tensor, dims, keepdim).tolist() == [[True, True], [False, True]]
        spread = tensor.var(dims, unbiased=False, keepdim=keepdim)
        assert (spread.dtype, spread.tolist()) == (real, [[0.0, 0.0], [0.0, 0.0]])
        assert np.isnan(tensor.std(dims, keepdim=keepdim).numpy()).all()


def test_an_int64_is_its_own_mean_rounded_once():
    values = [2**53 + 1, 2**53 + 3, -(2**63), 2**63 - 1]
    got = mt.tensor(values, dtype="int64").mean([])
    assert got.tolist() == [float(value) for value in values]


@pytest.mark.parametrize("dims", NONE)
def test_a_boolean_counts_and_has_no_mean(dims):
    tensor = mt.tensor([True, False], dtype="bool")
    for name in ("sum", "prod", "count_nonzero"):
        got = getattr(mt, name)(tensor, dims)
        assert (got.dtype, got.tolist()) == ("int64", [1, 0]), name


_NUMBERS_ONLY = {
    "average": (),
    "mean": (),
    "nanmean": (),
    "var": (),
    "nanvar": (),
    "std": (),
    "nanstd": (),
    "norm": (),
    "logsumexp": (),
    "logcumsumexp": (0,),
    "cummax": (0,),
    "cummin": (0,),
    "quantile": (0.5,),
    "nanquantile": (0.5,),
    "percentile": (50.0,),
    "nanpercentile": (50.0,),
}


@pytest.mark.parametrize("name", _NUMBERS_ONLY)
def test_a_statistic_of_booleans_is_refused_by_its_name(name):
    tensor = mt.tensor([True, False], dtype="bool")
    message = rf"\b{name}\(\) takes a tensor of numbers, got one of booleans"
    with pytest.raises(ValueError, match=message):
        getattr(mt, name)(tensor, *_NUMBERS_ONLY[name])


@pytest.mark.parametrize(
    "name, element",
    [("median", False), ("nanmedian", False), ("amax", True), ("amin", False)],
)
def test_what_returns_an_element_takes_booleans(name, element):
    result = getattr(mt, name)(mt.tensor([True, False], dtype="bool"))
    assert (result.dtype, result.item()) == ("bool", element)


@pytest.mark.parametrize("dims", NONE)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_nan_is_passed_over_where_the_reduction_does(dtype, dims):
    tensor = mt.tensor([1.5, math.nan, -math.inf], dtype=dtype)
    assert tensor.nansum(dims).tolist() == [1.5, 0.0, -math.inf]
    assert mt.nanprod(tensor, dims).tolist() == [1.5, 1.0, -math.inf]
    for name in ("sum", "mean", "nanmean", "prod", "amax", "nanamin", "logsumexp"):
        got = getattr(mt, name)(tensor, dims).tolist()
        assert (got[0], got[2]) == (1.5, -math.inf) and math.isnan(got[1]), name


@pytest.mark.parametrize("dims", NONE)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_zero_keeps_its_sign_but_where_it_is_a_logarithm(dtype, dims):
    tensor = mt.tensor([-0.0, 0.0], dtype=dtype)
    names = "sum nansum mean nanmean prod nanprod amax amin nanamax nanamin".split()
    for name in names:
        got = getattr(mt, name)(tensor, dims).tolist()
        assert [math.copysign(1.0, value) for value in got] == [-1.0, 1.0], name
    # `log(exp(-0))` is `log 1`.
    got = tensor.logsumexp(dims).tolist()
    assert [math.copysign(1.0, value) for value in got] == [1.0, 1.0]


@pytest.mark.parametrize("dims", NONE)
@pytest.mark.parametrize(
    "name", ["sum", "nansum", "mean", "nanmean", "prod", "amax", "nanamin", "logsumexp"]
)
def test_its_gradient_is_the_output_s_own(name, dims):
    tensor = mt.tensor([[1.5, -2.0], [0.25, 3.0]], dtype="float64", requires_grad=True)
    out = getattr(mt, name)(tensor, dims)
    seed = [[1.0, 2.0], [3.0, 4.0]]
    out.backward(mt.tensor(seed, dtype="float64"))
    assert tensor.grad.tolist() == seed
