# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""What `dim` means to a reduction of a tensor without axes.

There is no axis for a sum or an extremum to name, so naming one is an
`IndexError`, and an empty list reduces nothing: the element is a slice of its
own, whose sum or extremum it is, whose norm is its magnitude and which has no
spread. An order statistic takes the scalar for a slice of one element, as
`sort` and `topk` do, whose axis is 0 or -1.
"""

from __future__ import annotations

import math

import pytest

import minitensor as mt

REDUCTIONS = (
    "sum",
    "mean",
    "prod",
    "amax",
    "amin",
    "logsumexp",
    "norm",
    "nansum",
    "nanmean",
    "nanamax",
    "nanamin",
)
ORDERED = ("quantile", "nanquantile", "nanmedian")


def _reduced(name, value, dim, **kwargs):
    x = mt.tensor(value, dtype="float64", requires_grad=True)
    arguments = (0.25,) if name.endswith("quantile") else ()
    return x, getattr(mt, name)(x, *arguments, dim=dim, **kwargs)


@pytest.mark.parametrize("keepdim", (False, True))
@pytest.mark.parametrize("dim", (None, [], ()))
@pytest.mark.parametrize("name", REDUCTIONS + ORDERED)
def test_over_no_axes_the_answer_is_the_element(name, dim, keepdim):
    x, out = _reduced(name, 3.0, dim, keepdim=keepdim)
    assert out.shape == ()
    assert out.item() == 3.0
    out.backward()
    assert x.grad.shape == ()
    assert x.grad.item() == 1.0


@pytest.mark.parametrize("dim", (None, [], ()))
def test_over_no_axes_the_element_is_a_slice_of_its_own(dim):
    x = mt.tensor(-3.0, dtype="float64")
    assert mt.norm(x, dim=dim).item() == 3.0
    for name in ("var", "std", "nanvar", "nanstd"):
        spread = getattr(mt, name)
        assert math.isnan(spread(x, dim=dim).item()), name
        assert spread(x, dim=dim, unbiased=False).item() == 0.0, name
    assert mt.all(x, dim=dim).item() is True
    assert mt.any(x, dim=dim).item() is True


@pytest.mark.parametrize("dim", (0, -1, 1, [0], [0, 0]))
@pytest.mark.parametrize("name", REDUCTIONS)
def test_a_scalar_has_no_axis_to_name(name, dim):
    with pytest.raises(IndexError, match="0-dimensional"):
        _reduced(name, 3.0, dim)


@pytest.mark.parametrize("name", ORDERED)
def test_an_order_statistic_reads_a_slice_of_one(name):
    for dim in (0, -1, [0], [-1]):
        x, out = _reduced(name, 3.0, dim, keepdim=True)
        assert (out.shape, out.item()) == ((), 3.0)
        out.backward()
        assert x.grad.item() == 1.0
    for dim in (1, -2, [0, 1]):
        with pytest.raises(IndexError):
            _reduced(name, 3.0, dim)


@pytest.mark.parametrize("dtype", ("float32", "float64", "int32", "int64"))
@pytest.mark.parametrize("dim", (0, -1))
def test_a_median_along_a_scalars_axis_has_a_place(dim, dtype):
    x = mt.tensor(3, dtype=dtype)
    for values, places in (mt.median(x, dim), x.median(dim, keepdim=True)):
        assert (values.shape, values.item(), str(values.dtype)) == ((), 3, dtype)
        assert (places.shape, places.item(), str(places.dtype)) == ((), 0, "int64")
    for call in (lambda: mt.median(x, 1), lambda: x.median(-2)):
        with pytest.raises(IndexError):
            call()


def test_what_reads_a_scalar_in_order_passes_its_gradient_on():
    for read in (
        lambda x: mt.median(x),
        lambda x: mt.median(x, 0)[0],
        lambda x: x.median(-1, keepdim=True)[0],
        lambda x: mt.sort(x)[0],
        lambda x: x.sort(-1, descending=True)[0],
        lambda x: mt.msort(x),
        lambda x: mt.topk(x, 1)[0],
        lambda x: mt.quantile(x, 0.25),
        lambda x: mt.nanquantile(x, 0.25, 0),
        lambda x: mt.percentile(x, 75.0),
    ):
        x = mt.tensor(3.0, dtype="float64", requires_grad=True)
        (read(x) * 5.0).backward()
        assert x.grad.item() == 5.0


@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize("keepdim", (False, True))
def test_a_weighted_average_of_scalars_has_both_gradients(dtype, keepdim):
    """`x w / w` is `x` itself: its slope in `x` is one, and in `w` nothing."""
    x = mt.tensor(3.0, dtype=dtype, requires_grad=True)
    w = mt.tensor(7.0, dtype=dtype, requires_grad=True)
    out = mt.average(x, weights=w, keepdim=keepdim)
    assert (out.shape, out.item()) == ((), 3.0)
    (out * 0.1).backward()
    factor = mt.tensor(0.1, dtype=dtype).item()
    assert (x.grad.shape, x.grad.item()) == ((), factor)
    assert (w.grad.shape, w.grad.item()) == ((), 0.0)
    assert math.copysign(1.0, w.grad.item()) == 1.0
    with pytest.raises(ValueError, match="out of range for a 0-dimensional tensor"):
        mt.average(x, dim=0, weights=w)
