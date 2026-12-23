# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import warnings

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F
from minitensor.tensor import Tensor


def test_argmax_dim():
    x = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype="float32")
    result = x.argmax(dim=1)
    assert np.array_equal(result.numpy(), np.array([1, 2], dtype=np.int64))


def test_argmax_negative_dim():
    x = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype="float32")
    result = x.argmax(dim=-1)
    assert np.array_equal(result.numpy(), np.array([1, 2], dtype=np.int64))


def test_argmin_dim_keepdim():
    x = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype="float32")
    result = x.argmin(dim=1, keepdim=True)
    assert result.shape == (2, 1)
    assert np.array_equal(result.numpy(), np.array([[0], [1]], dtype=np.int64))


def test_argmax_no_dim_first_index():
    x = Tensor([1.0, 5.0, 5.0, -1.0], dtype="float32")
    result = x.argmax()
    assert result.shape == ()
    assert result.numpy().item() == 1


def test_argmin_all_equal_returns_zero():
    x = Tensor([2.0, 2.0, 2.0], dtype="float32")
    result = x.argmin()
    assert result.numpy().item() == 0


def test_argmin_negative_dim():
    x = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype="float32")
    result = x.argmin(dim=-2)
    assert np.array_equal(result.numpy(), np.array([0, 1, 0], dtype=np.int64))


def test_functional_extrema_return_values_and_indices_like_tensor_methods():
    x_np = np.array([[3.0, 1.0, 2.0], [4.0, 6.0, 5.0]], dtype=np.float32)
    x = Tensor(x_np.tolist())

    max_values, max_indices = F.max(x, dim=1)
    min_values, min_indices = mt.min(x, dim=0)

    np.testing.assert_allclose(max_values.numpy(), np.max(x_np, axis=1))
    assert max_indices.numpy().tolist() == np.argmax(x_np, axis=1).tolist()
    np.testing.assert_allclose(min_values.numpy(), np.min(x_np, axis=0))
    assert min_indices.numpy().tolist() == np.argmin(x_np, axis=0).tolist()
    np.testing.assert_allclose(F.max(x).numpy(), x_np.max())
    np.testing.assert_allclose(mt.min(x).numpy(), x_np.min())


def test_functional_arg_reductions_support_keepdim_and_top_level_exports():
    x_np = np.array([[3.0, 1.0, 2.0], [4.0, 6.0, 5.0]], dtype=np.float32)
    x = Tensor(x_np.tolist())

    assert F.argmax(x, dim=1, keepdim=True).shape == (2, 1)
    assert F.argmax(x, dim=1, keepdim=True).numpy().tolist() == [[0], [1]]
    assert mt.argmin(x, dim=-1).numpy().tolist() == np.argmin(x_np, axis=-1).tolist()


def test_max_min_with_indices():
    x = mt.Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype="float32")
    max_vals, max_idx = x.max(dim=1)
    assert np.array_equal(max_vals.numpy(), np.array([5.0, 6.0], dtype=np.float32))
    assert np.array_equal(max_idx.numpy(), np.array([1, 2], dtype=np.int64))

    min_vals, min_idx = x.min(dim=1)
    assert np.array_equal(min_vals.numpy(), np.array([1.0, 2.0], dtype=np.float32))
    assert np.array_equal(min_idx.numpy(), np.array([0, 1], dtype=np.int64))


def test_max_min_with_nan_propagates():
    t = mt.Tensor([np.nan, 1.0, np.inf, -np.inf], dtype="float32")
    assert np.isnan(t.max().numpy())
    assert np.isnan(t.min().numpy())


def test_max_min_with_inf_no_nan():
    # Without NaN, +/-inf reduce normally.
    t = mt.Tensor([1.0, np.inf, -np.inf], dtype="float32")
    assert np.isposinf(t.max().numpy())
    assert np.isneginf(t.min().numpy())


def test_max_min_all_equal():
    t = mt.Tensor([3.0, 3.0, 3.0], dtype="float32")
    assert t.max().numpy() == 3.0
    assert t.min().numpy() == 3.0


def test_max_min_reject_an_empty_tensor():
    # These used to return the fold identity: -inf for max, +inf for min. That
    # is defensible for floats and indefensible for integers, where the identity
    # is `iinfo.min` -- a value a real tensor can hold, so `max([])` came back
    # bit-identical to `max([INT_MIN])` with no way to tell them apart. This
    # library's own `median`/`quantile` raise instead.
    t = mt.Tensor(np.array([], dtype=np.float32))
    with pytest.raises(Exception, match="does not support empty tensors"):
        t.max()
    with pytest.raises(Exception, match="does not support empty tensors"):
        t.min()


def test_max_min_all_nan_returns_nan():
    t = mt.Tensor([np.nan, np.nan], dtype="float32")
    assert np.isnan(t.max().numpy())
    assert np.isnan(t.min().numpy())


@pytest.mark.parametrize("keepdim", [False, True])
def test_max_min_reject_reducing_an_empty_axis(keepdim):
    # Reducing axis 0 of a (0, 3) tensor has to produce three values out of no
    # elements. The indices were the sharper problem: they came back as zeros,
    # an index into an axis that has no element 0, which reads out of bounds if
    # fed to a later `gather`.
    t = mt.Tensor(np.empty((0, 3), dtype=np.float32))
    for op in ("max", "min", "argmax", "argmin"):
        with pytest.raises(Exception, match="does not support empty tensors"):
            getattr(t, op)(dim=0, keepdim=keepdim)


def test_reducing_a_populated_axis_of_an_empty_tensor_is_still_allowed():
    # Only the reduced axis has to be non-empty. Every slice along axis 1 here
    # has three elements; there simply are not any slices, so an empty result is
    # the honest answer.
    t = mt.Tensor(np.empty((0, 3), dtype=np.float32))
    values, indices = t.max(dim=1)
    assert values.shape == (0,)
    assert indices.shape == (0,)
    np.testing.assert_array_equal(
        values.numpy(), np.max(np.empty((0, 3), dtype=np.float32), axis=1)
    )


def test_max_min_all_nan_with_dim_returns_nan():
    t = mt.Tensor(np.array([[np.nan, np.nan], [np.nan, np.nan]], dtype=np.float32))
    max_vals, max_idx = t.max(dim=1)
    assert np.isnan(max_vals.numpy()).all()
    assert np.array_equal(max_idx.numpy(), np.zeros(2, dtype=np.int64))

    min_vals, min_idx = t.min(dim=1)
    assert np.isnan(min_vals.numpy()).all()
    assert np.array_equal(min_idx.numpy(), np.zeros(2, dtype=np.int64))


def test_max_min_all_nan_with_dim_keepdim():
    t = mt.Tensor(np.array([[np.nan, np.nan], [np.nan, np.nan]], dtype=np.float32))
    max_vals, max_idx = t.max(dim=1, keepdim=True)
    assert max_vals.shape == (2, 1)
    assert np.isnan(max_vals.numpy()).all()
    assert np.array_equal(max_idx.numpy(), np.zeros((2, 1), dtype=np.int64))

    min_vals, min_idx = t.min(dim=1, keepdim=True)
    assert min_vals.shape == (2, 1)
    assert np.isnan(min_vals.numpy()).all()
    assert np.array_equal(min_idx.numpy(), np.zeros((2, 1), dtype=np.int64))


def test_max_min_partial_nan_propagates_along_dim():
    data = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    t = mt.Tensor(data)
    max_vals, max_idx = t.max(dim=1)
    np.testing.assert_array_equal(max_vals.numpy(), np.max(data, axis=1))
    np.testing.assert_array_equal(max_idx.numpy(), np.argmax(data, axis=1))

    min_vals, min_idx = t.min(dim=1)
    np.testing.assert_array_equal(min_vals.numpy(), np.min(data, axis=1))
    np.testing.assert_array_equal(min_idx.numpy(), np.argmin(data, axis=1))


def test_argmax_argmin_propagate_nan_and_match_reduction_indices():
    data = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, 2.0]], dtype=np.float64)
    t = mt.Tensor(data)
    for axis in (0, 1):
        np.testing.assert_array_equal(
            t.argmax(axis).numpy(), np.argmax(data, axis=axis)
        )
        np.testing.assert_array_equal(
            t.argmin(axis).numpy(), np.argmin(data, axis=axis)
        )
        np.testing.assert_array_equal(
            t.argmax(axis).numpy(), t.max(dim=axis)[1].numpy()
        )
        np.testing.assert_array_equal(
            t.argmin(axis).numpy(), t.min(dim=axis)[1].numpy()
        )
    assert t.argmax().numpy() == np.argmax(data)
    assert t.argmin().numpy() == np.argmin(data)


def test_max_min_reject_an_empty_int_axis_rather_than_returning_int_min():
    # The case that forced the change: `iinfo(int32).min` is a legitimate tensor
    # value, so the old result was unfalsifiable.
    t = mt.Tensor(np.empty((0, 2), dtype=np.int32), dtype="int32")
    with pytest.raises(Exception, match="does not support empty tensors"):
        t.max(dim=0)
    with pytest.raises(Exception, match="does not support empty tensors"):
        t.min(dim=0)

    populated = mt.Tensor(
        np.array([[np.iinfo(np.int32).min]], dtype=np.int32), dtype="int32"
    )
    assert populated.max(dim=0)[0].numpy().tolist() == [np.iinfo(np.int32).min]


def test_median_global_even_length():
    x = mt.Tensor([3.0, 1.0, 4.0, 2.0], dtype="float32")
    median = x.median()
    assert median.shape == ()
    assert median.numpy() == pytest.approx(2.0)


def test_median_with_dim_returns_indices():
    x = mt.Tensor([[1.0, 3.0, 2.0], [4.0, 6.0, 5.0]], dtype="float32")
    values, indices = x.median(dim=1)
    np.testing.assert_allclose(values.numpy(), np.array([2.0, 5.0], dtype=np.float32))
    np.testing.assert_array_equal(indices.numpy(), np.array([2, 2], dtype=np.int64))


def test_median_keepdim_keeps_a_unit_axis():
    x = mt.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    values, indices = x.median(dim=1, keepdim=True)
    assert values.shape == (2, 1)
    assert indices.shape == (2, 1)
    np.testing.assert_allclose(
        values.numpy(), np.array([[1.0], [3.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(indices.numpy(), np.zeros((2, 1), dtype=np.int64))


def test_median_empty_tensor_raises():
    # The same error the other reductions with no identity give an empty input.
    x = mt.Tensor(np.empty((0, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="empty"):
        x.median()
    with pytest.raises(ValueError, match="empty"):
        x.max()


@pytest.mark.parametrize("keepdim", [False, True])
def test_median_and_quantile_of_an_empty_result_are_empty(keepdim):
    # Along an axis that has elements, a tensor that is empty elsewhere has no
    # slice to reduce and an empty answer. Both used to be refused, because the
    # check looked at the whole tensor rather than the axis being reduced.
    a = np.zeros((3, 0, 2))
    x = mt.Tensor(a)
    for dim in (0, 2):
        values, indices = x.median(dim=dim, keepdim=keepdim)
        expected = np.median(a, dim, keepdims=keepdim).shape
        assert values.shape == expected and indices.shape == expected
        assert mt.quantile(x, 0.3, dim=dim, keepdim=keepdim).shape == expected
        assert mt.nanquantile(x, 0.3, dim=dim, keepdim=keepdim).shape == expected
        assert mt.percentile(x, 30, dim=dim, keepdim=keepdim).shape == expected
        several = mt.quantile(x, [0.3, 0.6], dim=dim, keepdim=keepdim)
        assert (
            several.shape
            == np.quantile(a, [0.3, 0.6], axis=dim, keepdims=keepdim).shape
        )
        several = mt.nanquantile(x, [0.3, 0.6], dim=dim, keepdim=keepdim)
        assert several.shape == (2, *expected)
    # The empty axis itself still has nothing to choose a median from.
    with pytest.raises(ValueError, match="empty"):
        x.median(dim=1, keepdim=keepdim)
    with pytest.raises(ValueError, match="empty"):
        mt.quantile(x, 0.3, dim=1, keepdim=keepdim)


def test_an_empty_median_still_carries_a_gradient():
    x = mt.Tensor(np.zeros((0, 3)), requires_grad=True)
    values, _ = x.median(dim=1)
    values.sum().backward()
    assert x.grad.shape == (0, 3)


def test_median_nan_propagates_global():
    x = mt.Tensor([1.0, float("nan"), 2.0], dtype="float32")
    median = x.median()
    assert median.shape == ()
    assert np.isnan(median.numpy())


def test_median_nan_propagates_with_dim():
    """A NaN makes the whole median NaN, and the index names *that* NaN.

    This asserted index 0 for the NaN row, where the NaN is at index 1. That
    was not a contract, it was the output buffer: the NaN branch wrote the
    value and returned without writing the index, so the assertion recorded
    the zero the buffer happened to hold. `median` reports an index precisely
    so the caller can identify the element it picked -- that is why it returns
    the lower of two middles rather than their average -- and an index
    pointing at an unrelated element breaks the one property it exists for.
    """
    x = mt.Tensor([[1.0, float("nan"), 3.0], [2.0, 4.0, 6.0]], dtype="float32")
    values, indices = x.median(dim=1)
    assert np.isnan(values.numpy()[0])
    assert values.numpy()[1] == pytest.approx(4.0)
    np.testing.assert_array_equal(indices.numpy(), np.array([1, 1], dtype=np.int64))

    # The property the indices are for: they name the elements returned.
    recovered = np.take_along_axis(
        x.numpy(), indices.numpy().reshape(-1, 1), axis=1
    ).ravel()
    assert recovered.tobytes() == values.numpy().tobytes()


def test_var_std_support_tuple_dims_and_keepdim():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    tensor = mt.Tensor(data)

    var = tensor.var(dim=(1, 2), unbiased=False, keepdim=True)
    std = tensor.std(dim=(1, 2), unbiased=False, keepdim=False)

    np.testing.assert_allclose(
        var.numpy(), data.var(axis=(1, 2), keepdims=True), rtol=1e-6
    )
    np.testing.assert_allclose(std.numpy(), data.std(axis=(1, 2)), rtol=1e-6)


def test_unbiased_var_single_sample_returns_nan_without_warning():
    tensor = mt.Tensor([[1.0], [2.0]], dtype="float32")
    result = tensor.var(dim=1, unbiased=True)

    assert result.shape == (2,)
    assert np.isnan(result.numpy()).all()


def test_var_rejects_duplicate_and_invalid_dims_like_other_reductions():
    tensor = mt.Tensor(np.arange(6, dtype=np.float32).reshape(2, 3))

    np.testing.assert_allclose(
        tensor.var(dim=(1, -1), unbiased=False).numpy(),
        tensor.var(dim=1, unbiased=False).numpy(),
        rtol=1e-6,
    )

    with pytest.raises(IndexError):
        tensor.var(dim=2)


def test_functional_std_var_preserve_unbiased_and_keepdim_semantics():
    x_np = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]], dtype=np.float32)
    x = mt.Tensor(x_np.tolist())

    np.testing.assert_allclose(
        mt.functional.var(x, dim=1, unbiased=False, keepdim=True).numpy(),
        np.var(x_np, axis=1, keepdims=True),
    )
    np.testing.assert_allclose(
        mt.std(x, dim=0, unbiased=True).numpy(), np.std(x_np, axis=0, ddof=1)
    )


def test_quantile_matches_numpy_scalar():
    data = mt.tensor([0.0, 1.0, 2.0, 3.0, 4.0], requires_grad=True)
    quant = data.quantile(0.25)
    expected = np.quantile(data.numpy(), 0.25, method="linear")

    assert quant.shape == ()
    assert quant.requires_grad == data.requires_grad
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_quantile_dim_keepdim_higher():
    data = mt.tensor([[1.0, 5.0, 2.0], [4.0, 3.0, 6.0]], requires_grad=True)
    quant = data.quantile(0.5, dim=1, keepdim=True, interpolation="higher")
    expected = np.quantile(data.numpy(), 0.5, axis=1, keepdims=True, method="higher")

    assert quant.shape == (2, 1)
    assert quant.requires_grad
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_functional_quantile_nearest_matches_numpy():
    data = mt.tensor([[0.0, 10.0, 20.0], [30.0, 40.0, 50.0]])
    values = mt.functional.quantile(data, 0.6, dim=1, interpolation="nearest")
    expected = np.quantile(data.numpy(), 0.6, axis=1, method="nearest")

    np.testing.assert_allclose(values.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_functional_quantile_sequence_matches_numpy():
    data = mt.tensor([[0.0, 10.0, 20.0], [30.0, 40.0, 50.0]])
    probs = [0.2, 0.8]
    values = mt.functional.quantile(data, probs, dim=1, keepdim=False)
    expected = np.quantile(data.numpy(), probs, axis=1, method="linear")

    assert values.shape == (2, 2)
    np.testing.assert_allclose(values.numpy(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_quantile_reads_a_tensor_of_probabilities_as_it_reads_a_list(dtype):
    """A tensor `q` is read straight from its buffer rather than element by
    element; it has to mean exactly what the same probabilities as a list or
    a float mean, down to the output's shape."""

    values = np.random.default_rng(137).standard_normal(301)
    x = mt.from_numpy(values)
    many = np.linspace(0.0, 1.0, 257)
    as_tensor = mt.from_numpy(many.astype(dtype))
    np.testing.assert_allclose(
        F.quantile(x, as_tensor).numpy(),
        F.quantile(x, many.astype(dtype).tolist()).numpy(),
        rtol=0,
        atol=0,
    )
    one = F.quantile(x, mt.from_numpy(np.array(0.3, dtype=dtype)))
    assert tuple(one.shape) == ()
    np.testing.assert_array_equal(
        one.numpy(), F.quantile(x, float(np.array(0.3, dtype=dtype))).numpy()
    )
    with pytest.raises(ValueError, match="at least one"):
        F.quantile(x, mt.from_numpy(np.array([], dtype=dtype)))


def test_quantile_invalid_inputs_raise():
    data = mt.tensor([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        data.quantile(1.1)

    with pytest.raises(ValueError):
        data.quantile(0.5, interpolation="invalid")


def test_quantile_sequence_matches_numpy():
    data = mt.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    probs = [0.25, 0.5, 0.75]
    quant = data.quantile(probs)
    expected = np.quantile(data.numpy(), probs, method="linear")

    assert quant.shape == (3,)
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_quantile_sequence_keepdim_no_dim():
    data = mt.tensor([[1.0, 5.0, 2.0], [4.0, 3.0, 6.0]])
    probs = [0.25, 0.75]
    quant = data.quantile(probs, keepdim=True)
    expected = np.quantile(data.numpy(), probs, keepdims=True, method="linear")

    assert quant.shape == (2, 1, 1)
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_quantile_sequence_with_dim_keepdim():
    data = mt.tensor([[1.0, 5.0, 2.0], [4.0, 3.0, 6.0]])
    probs = [0.25, 0.75]
    quant = data.quantile(probs, dim=1, keepdim=True)
    expected = np.quantile(data.numpy(), probs, axis=1, keepdims=True, method="linear")

    assert quant.shape == (2, 2, 1)
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_quantile_with_nan_propagates():
    data = mt.tensor([1.0, np.nan, 2.0])
    quant = data.quantile(0.5)
    expected = np.quantile(data.numpy(), 0.5, method="linear")

    assert quant.shape == ()
    np.testing.assert_allclose(
        quant.numpy(), expected, rtol=1e-6, atol=1e-6, equal_nan=True
    )


def test_quantile_dim_with_nan_propagates_per_slice():
    data = mt.tensor([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]])
    probs = [0.25, 0.75]
    quant = data.quantile(probs, dim=1, keepdim=False)
    expected = np.quantile(data.numpy(), probs, axis=1, method="linear")

    assert quant.shape == (2, 2)
    np.testing.assert_allclose(
        quant.numpy(), expected, rtol=1e-6, atol=1e-6, equal_nan=True
    )


def test_nanquantile_matches_numpy():
    data = mt.tensor([np.nan, 1.0, 3.0, np.nan, 5.0])
    quant = data.nanquantile(0.5)
    expected = np.nanquantile(data.numpy(), 0.5, method="linear")

    assert quant.shape == ()
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanmedian_matches_numpy_and_top_level_export():
    data = mt.tensor([np.nan, 1.0, 3.0, np.nan, 5.0])
    expected = np.nanmedian(data.numpy())

    method_result = data.nanmedian()
    functional_result = F.nanmedian(data)
    top_level_result = mt.nanmedian(data)

    assert method_result.shape == ()
    np.testing.assert_allclose(method_result.numpy(), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        functional_result.numpy(), expected, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(top_level_result.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanmedian_dim_keepdim_matches_numpy():
    data = mt.tensor([[1.0, np.nan, 5.0, 7.0], [2.0, 4.0, np.nan, 10.0]])
    values = data.nanmedian(dim=1, keepdim=True)
    expected = np.nanmedian(data.numpy(), axis=1, keepdims=True)

    assert values.shape == (2, 1)
    np.testing.assert_allclose(values.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanmedian_all_nan_and_empty_slices_return_nan():
    all_nan = mt.tensor([np.nan, np.nan])
    assert np.isnan(all_nan.nanmedian().numpy())

    data = mt.tensor([[np.nan, np.nan], [1.0, np.nan]])
    values = data.nanmedian(dim=1)

    np.testing.assert_allclose(
        values.numpy(), np.array([np.nan, 1.0], dtype=np.float32), equal_nan=True
    )

    empty = mt.tensor(np.empty((0, 2), dtype=np.float32))
    empty_values = empty.nanmedian(dim=0)
    assert empty_values.shape == (2,)
    assert np.isnan(empty_values.numpy()).all()


def test_nanmedian_of_integers_is_the_median():
    """An integer holds no NaN, so there is nothing to skip: this delegates to
    `median`, the same way `nanmax` and `nanprod` do, and keeps the integer
    dtype rather than refusing the call."""
    data = mt.tensor([3, 1, 2], dtype="int32")
    assert data.nanmedian().item() == data.median().item() == 2
    assert str(data.nanmedian().dtype) == "int32"


def test_nanquantile_sequence_dim_keepdim():
    data = mt.tensor([[1.0, np.nan, 5.0], [2.0, 4.0, np.nan]])
    probs = [0.25, 0.75]
    quant = data.nanquantile(probs, dim=1, keepdim=True)
    expected = np.nanquantile(
        data.numpy(), probs, axis=1, keepdims=True, method="linear"
    )

    assert quant.shape == (2, 2, 1)
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanquantile_sequence_keepdim_no_dim():
    data = mt.tensor([[1.0, np.nan, 5.0], [2.0, 4.0, np.nan]])
    probs = [0.25, 0.75]
    quant = data.nanquantile(probs, keepdim=True)
    expected = np.nanquantile(data.numpy(), probs, keepdims=True, method="linear")

    assert quant.shape == (2, 1, 1)
    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_functional_nanquantile_matches_numpy():
    data = mt.tensor([[0.0, np.nan, 20.0], [30.0, 40.0, np.nan]])
    probs = [0.1, 0.9]
    values = mt.functional.nanquantile(data, probs, dim=1)
    expected = np.nanquantile(data.numpy(), probs, axis=1, method="linear")

    np.testing.assert_allclose(values.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanquantile_all_nan_returns_nan():
    # An all-NaN slice returns NaN rather than raising, as this library's
    # nanmedian does; nanquantile now matches.
    data = mt.tensor([np.nan, np.nan])
    assert np.isnan(data.nanquantile(0.5).numpy())

    # Per-slice: rows that are all-NaN give NaN, valid rows compute normally.
    mixed = mt.tensor([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]])
    out = mixed.nanquantile(0.5, dim=1).numpy()
    assert out[0] == pytest.approx(2.0)
    assert np.isnan(out[1])

    # Multiple quantiles over an all-NaN slice are all NaN.
    multi = mt.tensor([np.nan, np.nan]).nanquantile([0.25, 0.75]).numpy()
    assert np.isnan(multi).all()


def test_quantile_sequence_interpolation_modes_match_numpy():
    data = mt.tensor([[3.0, 7.0, 1.0, 9.0], [4.0, 2.0, 8.0, 6.0]])
    probs = [0.25, 0.5, 0.75]

    for interpolation in ["lower", "higher", "nearest", "linear", "midpoint"]:
        quant = data.quantile(probs, dim=1, interpolation=interpolation)
        expected = np.quantile(data.numpy(), probs, axis=1, method=interpolation)

        np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanquantile_sequence_interpolation_modes_match_numpy():
    data = mt.tensor([[3.0, np.nan, 1.0, 9.0], [4.0, 2.0, np.nan, 6.0]])
    probs = [0.25, 0.5, 0.75]

    for interpolation in ["lower", "higher", "nearest", "linear", "midpoint"]:
        quant = data.nanquantile(probs, dim=1, interpolation=interpolation)
        expected = np.nanquantile(data.numpy(), probs, axis=1, method=interpolation)

        np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_quantile_nearest_tie_breaks_to_even_index():
    data = mt.tensor([1.0, 3.0, 9.0])

    quant = data.quantile(0.25, interpolation="nearest")
    expected = np.quantile(data.numpy(), 0.25, method="nearest")

    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanquantile_nearest_tie_breaks_to_even_index():
    data = mt.tensor([1.0, np.nan, 3.0, 9.0])

    quant = data.nanquantile(0.75, interpolation="nearest")
    expected = np.nanquantile(data.numpy(), 0.75, method="nearest")

    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_quantile_nearest_tie_break_even_with_two_values():
    data = mt.tensor([10.0, 20.0])

    quant = data.quantile(0.5, interpolation="nearest")
    expected = np.quantile(data.numpy(), 0.5, method="nearest")

    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanquantile_nearest_tie_break_even_with_filtered_values():
    data = mt.tensor([10.0, np.nan, 20.0, 30.0, 40.0])

    quant = data.nanquantile(0.5, interpolation="nearest")
    expected = np.nanquantile(data.numpy(), 0.5, method="nearest")

    np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_quantile_nearest_endpoint_probabilities_match_numpy():
    data = mt.tensor([4.0, 1.0, 9.0, 2.0, 7.0])

    for q in (0.0, 1.0):
        quant = data.quantile(q, interpolation="nearest")
        expected = np.quantile(data.numpy(), q, method="nearest")

        np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nanquantile_nearest_endpoint_probabilities_match_numpy():
    data = mt.tensor([4.0, np.nan, 1.0, 9.0, np.nan, 2.0, 7.0])

    for q in (0.0, 1.0):
        quant = data.nanquantile(q, interpolation="nearest")
        expected = np.nanquantile(data.numpy(), q, method="nearest")

        np.testing.assert_allclose(quant.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nearest_quantile_singleton_is_stable_across_probabilities():
    data = mt.tensor([42.0])

    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        quant = data.quantile(q, interpolation="nearest")
        nanquant = data.nanquantile(q, interpolation="nearest")

        np.testing.assert_allclose(quant.numpy(), np.array(42.0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            nanquant.numpy(), np.array(42.0), rtol=1e-6, atol=1e-6
        )


def test_nansum_nanmean_basic():
    data = np.array([[1.0, np.nan, 3.0], [np.nan, 5.0, 6.0]], dtype=np.float32)
    t = mt.Tensor(data)

    assert np.isclose(t.nansum().numpy(), np.nansum(data))
    assert np.isclose(t.nanmean().numpy(), np.nanmean(data))
    assert np.isclose(mt.nansum(t).numpy(), np.nansum(data))
    assert np.isclose(mt.nanmean(t).numpy(), np.nanmean(data))
    assert np.isclose(mt.numpy_compat.nansum(t).numpy(), np.nansum(data))
    assert np.isclose(mt.numpy_compat.nanmean(t).numpy(), np.nanmean(data))

    assert np.allclose(t.nansum(dim=0).numpy(), np.nansum(data, axis=0))
    assert np.allclose(
        t.nansum(dim=1, keepdim=True).numpy(), np.nansum(data, axis=1, keepdims=True)
    )
    assert np.allclose(
        mt.numpy_compat.nansum(t, axis=0).numpy(),
        np.nansum(data, axis=0),
    )

    assert np.allclose(t.nanmean(dim=0).numpy(), np.nanmean(data, axis=0))
    assert np.allclose(
        t.nanmean(dim=1, keepdim=True).numpy(), np.nanmean(data, axis=1, keepdims=True)
    )
    assert np.allclose(
        mt.numpy_compat.nanmean(t, axis=0).numpy(),
        np.nanmean(data, axis=0),
    )


def test_nansum_all_nan_returns_zero():
    t = mt.Tensor([np.nan, np.nan], dtype="float32")
    assert t.nansum().numpy() == 0.0


def test_nanmean_all_nan_returns_nan():
    t = mt.Tensor([np.nan, np.nan], dtype="float32")
    assert np.isnan(t.nanmean().numpy())

    data = np.array([[np.nan, np.nan], [1.0, np.nan]], dtype=np.float32)
    t = mt.Tensor(data)
    result = t.nanmean(dim=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = np.nanmean(data, axis=1)
    assert np.isnan(result.numpy()[0])
    assert np.isclose(result.numpy()[1], expected[1])


def test_nanmax_nanmin_values_and_indices():
    data = np.array([[np.nan, 2.0, 1.0], [4.0, np.nan, -1.0]], dtype=np.float32)
    t = mt.Tensor(data)

    max_vals, max_idx = t.nanmax(dim=1)
    expected_vals = np.nanmax(data, axis=1)
    expected_idx = np.nanargmax(data, axis=1)
    assert np.array_equal(max_vals.numpy(), expected_vals)
    assert np.array_equal(max_idx.numpy(), expected_idx.astype(np.int64))

    min_vals, min_idx = t.nanmin(dim=1)
    expected_vals = np.nanmin(data, axis=1)
    expected_idx = np.nanargmin(data, axis=1)
    assert np.array_equal(min_vals.numpy(), expected_vals)
    assert np.array_equal(min_idx.numpy(), expected_idx.astype(np.int64))

    fn_max_vals, fn_max_idx = mt.nanmax(t, dim=1)
    fn_min_vals, fn_min_idx = mt.nanmin(t, dim=1)
    expected_max_vals = np.nanmax(data, axis=1)
    expected_max_idx = np.nanargmax(data, axis=1)
    assert np.array_equal(fn_max_vals.numpy(), expected_max_vals)
    assert np.array_equal(fn_max_idx.numpy(), expected_max_idx.astype(np.int64))
    assert np.array_equal(fn_min_vals.numpy(), expected_vals)
    assert np.array_equal(fn_min_idx.numpy(), expected_idx.astype(np.int64))

    np_max = mt.numpy_compat.nanmax(t, axis=1).numpy()
    np_min = mt.numpy_compat.nanmin(t, axis=1).numpy()
    assert np.array_equal(np_max, expected_max_vals)
    assert np.array_equal(np_min, expected_vals)


def test_nanmax_nanmin_all_nan_slice():
    data = np.array([[np.nan, np.nan], [1.0, np.nan]], dtype=np.float32)
    t = mt.Tensor(data)

    max_vals, max_idx = t.nanmax(dim=1)
    min_vals, min_idx = t.nanmin(dim=1)

    assert np.isnan(max_vals.numpy()[0])
    assert np.isnan(min_vals.numpy()[0])
    assert max_idx.numpy()[0] == 0
    assert min_idx.numpy()[0] == 0
    assert np.isclose(max_vals.numpy()[1], 1.0)
    assert np.isclose(min_vals.numpy()[1], 1.0)


def test_nanmax_nanmin_all_nan_tensor():
    t = mt.Tensor([np.nan, np.nan], dtype="float32")
    assert np.isnan(t.nanmax().numpy())
    assert np.isnan(t.nanmin().numpy())


def test_cumsum_cumprod():
    t = Tensor.arange(1, 7, dtype="float32").reshape([2, 3])
    c0 = t.cumsum(0)
    np.testing.assert_array_equal(
        c0.numpy(), np.array([[1, 2, 3], [5, 7, 9]], dtype=np.float32)
    )
    c1 = t.cumsum(1)
    np.testing.assert_array_equal(
        c1.numpy(), np.array([[1, 3, 6], [4, 9, 15]], dtype=np.float32)
    )
    p0 = t.cumprod(0)
    np.testing.assert_array_equal(
        p0.numpy(), np.array([[1, 2, 3], [4, 10, 18]], dtype=np.float32)
    )
    p1 = t.cumprod(1)
    np.testing.assert_array_equal(
        p1.numpy(), np.array([[1, 2, 6], [4, 20, 120]], dtype=np.float32)
    )


@pytest.mark.parametrize("shape", [(6,), (2, 3), (2, 3, 4), (1,), (0,), (3, 0)])
@pytest.mark.parametrize("name", ["cumsum", "cumprod", "nancumsum", "nancumprod"])
def test_a_scan_with_no_dim_runs_over_the_flattened_tensor(name, shape):
    # The rule the NaN-skipping pair already followed on their own -- `cumsum`
    # used to be the odd one out and simply refuse.
    values = np.arange(1, int(np.prod(shape)) + 1, dtype=np.float64).reshape(shape)
    tensor = mt.Tensor(values, dtype="float64")
    result = getattr(mt, name)(tensor)
    np.testing.assert_allclose(result.numpy(), getattr(np, name)(values))
    assert tuple(result.shape) == (values.size,)


@pytest.mark.parametrize("name", ["cumsum", "cumprod"])
def test_the_scan_method_takes_the_same_optional_dim(name):
    values = np.arange(1.0, 7.0).reshape(2, 3)
    tensor = mt.Tensor(values, dtype="float64")
    np.testing.assert_allclose(
        getattr(tensor, name)().numpy(), getattr(np, name)(values)
    )
    np.testing.assert_allclose(
        getattr(tensor, name)(1).numpy(), getattr(np, name)(values, axis=1)
    )


def test_a_scan_with_no_dim_still_carries_a_gradient():
    x = mt.Tensor(
        np.arange(1.0, 7.0).reshape(2, 3), dtype="float64", requires_grad=True
    )
    x.cumsum().sum().backward()
    # Element (i, j) of the flattened scan feeds every later prefix, so the
    # gradient counts down from the total.
    np.testing.assert_allclose(
        x.grad.numpy(), np.arange(6, 0, -1, dtype=np.float64).reshape(2, 3)
    )


def test_cumulative_invalid_axis():
    t = Tensor.arange(1, 7, dtype="float32").reshape([2, 3])
    with pytest.raises(IndexError):
        t.cumsum(2)
    with pytest.raises(IndexError):
        t.cumprod(2)


def test_functional_cumulative_reductions_support_negative_dims():
    x_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    x = Tensor(x_np.tolist())

    np.testing.assert_allclose(F.cumsum(x, dim=-1).numpy(), np.cumsum(x_np, axis=-1))
    np.testing.assert_allclose(F.cumprod(x, dim=0).numpy(), np.cumprod(x_np, axis=0))


def test_sort_default_last_dim():
    x = mt.tensor([[3.0, 1.0, 2.0], [0.5, -1.0, 0.0]], dtype="float32")
    values, indices = x.sort()

    assert values.numpy().tolist() == [[1.0, 2.0, 3.0], [-1.0, 0.0, 0.5]]
    assert indices.numpy().tolist() == [[1, 2, 0], [1, 2, 0]]


def test_sort_along_dim_zero_int_tensor():
    x = mt.tensor([[3, 1], [2, 0], [5, -2]], dtype="int32")
    values, indices = x.sort(dim=0)

    assert values.numpy().tolist() == [[2, -2], [3, 0], [5, 1]]
    assert indices.numpy().tolist() == [[1, 2], [0, 1], [2, 0]]


def test_sort_descending_with_nan():
    x = mt.tensor([float("nan"), 3.0, 1.0], dtype="float32")
    values, indices = x.sort(descending=True)

    # NaNs should be placed first.
    assert math.isnan(values.numpy()[0])
    assert indices.numpy().tolist()[1:] == [1, 2]


def test_sort_stable_keeps_duplicate_order():
    x = mt.tensor([1.0, 2.0, 1.0, 1.0], dtype="float64")
    values, indices = x.sort(stable=True)

    assert values.numpy().tolist() == [1.0, 1.0, 1.0, 2.0]
    assert indices.numpy().tolist() == [0, 2, 3, 1]


def test_argsort_matches_sort_indices():
    x = mt.tensor([[3.0, 1.0], [2.5, -4.0]], dtype="float32")
    values, indices = x.sort(dim=1, descending=True)
    argsorted = x.argsort(dim=1, descending=True)

    assert values.numpy().tolist() == [[3.0, 1.0], [2.5, -4.0]]
    assert indices.numpy().tolist() == argsorted.numpy().tolist()


def test_sort_scalar_returns_zero_index():
    x = mt.tensor(5.0)
    values, indices = x.sort()

    assert pytest.approx(values.item()) == 5.0
    assert indices.item() == 0


def test_sort_scalar_invalid_dim_raises():
    x = mt.tensor(1.0)
    with pytest.raises(IndexError):
        x.sort(dim=1)


def test_top_level_sort_and_argsort_dispatch():
    x = mt.tensor([True, False, True], dtype="bool")
    values, indices = mt.sort(x, descending=True)
    args = mt.argsort(x, descending=True)

    assert values.numpy().tolist() == [True, True, False]
    assert indices.numpy().tolist() == args.numpy().tolist()


np = pytest.importorskip("numpy")


def test_topk_default_last_dim():
    x = mt.tensor([[1.0, 3.0, 2.0], [4.0, 0.0, 5.0]], requires_grad=True)
    values, indices = x.topk(2)

    np.testing.assert_allclose(
        values.numpy(),
        np.array([[3.0, 2.0], [5.0, 4.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        indices.numpy(),
        np.array([[1, 2], [2, 0]], dtype=np.int64),
    )
    assert values.requires_grad is True
    assert indices.requires_grad is False
    assert indices.dtype == "int64"


def test_topk_smallest_unsorted():
    x = mt.tensor([1.0, -2.0, 3.5, 0.0], dtype="float32")
    values, indices = x.topk(2, largest=False, sorted=False)

    pairs = sorted(zip(indices.numpy().tolist(), values.numpy().tolist()))
    assert pairs == [(1, -2.0), (3, 0.0)]


def test_topk_with_dim_argument():
    x = mt.tensor([[1, 4, 2], [3, -1, 0]], dtype="float32")
    values, indices = x.topk(1, dim=1, largest=False)

    np.testing.assert_array_equal(
        values.numpy(), np.array([[1.0], [-1.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(indices.numpy(), np.array([[0], [1]], dtype=np.int64))


def test_topk_sorted_partial_tie_indices_are_stable():
    x = mt.tensor([1.0, 5.0, 5.0, 4.0, 3.0, 2.0], dtype="float32")
    values, indices = x.topk(3, largest=True, sorted=True)

    np.testing.assert_array_equal(
        values.numpy(), np.array([5.0, 5.0, 4.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(indices.numpy(), np.array([1, 2, 3], dtype=np.int64))


def test_topk_sorted_partial_nan_ordering():
    x = mt.tensor([1.0, np.nan, 3.0, np.nan, 2.0], dtype="float32")
    values, indices = x.topk(3, largest=True, sorted=True)

    assert np.isnan(values.numpy()[:2]).all()
    assert values.numpy()[2] == pytest.approx(3.0)
    np.testing.assert_array_equal(indices.numpy(), np.array([1, 3, 2], dtype=np.int64))


def test_topk_zero_k():
    x = mt.tensor([1.0, 2.0, 3.0])
    values, indices = x.topk(0)

    assert values.shape == (0,)
    assert indices.shape == (0,)
    assert values.numpy().size == 0
    assert indices.numpy().size == 0


def test_topk_out_of_range():
    x = mt.tensor([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match=r"the 3 elements of dimension 1, got k = 4"):
        x.topk(4, dim=1)


def _norm_ref(a, p, axis, keepdims):
    """p-norm computed in float64, independent of the implementation."""
    a = np.asarray(a, dtype=np.float64)
    if p == math.inf:
        return np.max(np.abs(a), axis=axis, keepdims=keepdims)
    if p == -math.inf:
        return np.min(np.abs(a), axis=axis, keepdims=keepdims)
    if p == 0:
        return np.sum(a != 0, axis=axis, keepdims=keepdims).astype(np.float64)
    return np.sum(np.abs(a) ** p, axis=axis, keepdims=keepdims) ** (1.0 / p)


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 0.5, 0.0, math.inf, -math.inf])
@pytest.mark.parametrize("dim", [None, 0, 1, 2, [0, 2], [1, 2]])
@pytest.mark.parametrize("keepdim", [False, True])
def test_norm_matches_reference(p, dim, keepdim):
    rng = np.random.default_rng(0)
    a = (rng.standard_normal((4, 5, 3)) * 3).astype(np.float32)
    axis = None if dim is None else (tuple(dim) if isinstance(dim, list) else dim)

    got = mt.Tensor(a).norm(p, dim, keepdim).numpy()
    expected = _norm_ref(a, p, axis, keepdim)
    if keepdim and axis is None:
        expected = expected.reshape((1, 1, 1))

    assert np.asarray(got).shape == np.asarray(expected).shape
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=1e-6)


def test_norm_defaults_to_two_and_fro_is_the_same():
    t = mt.Tensor([[3.0, 4.0]])
    assert t.norm().item() == pytest.approx(5.0)
    assert t.norm("fro").item() == pytest.approx(5.0)
    assert F.norm(t).item() == pytest.approx(5.0)


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_norm_gradient_is_zero_at_the_origin(p):
    """The p-norm has a corner at 0, so the least-magnitude subgradient is 0.

    Composing the 2-norm out of `sqrt((x*x).sum())` instead yields 0/0 = NaN,
    which then spreads to every parameter it touches.
    """
    x = mt.Tensor([0.0, 0.0, 0.0], requires_grad=True)
    x.norm(p).backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.zeros(3))
    mt.clear_autograd_graph()


def test_norm_two_avoids_the_overflow_of_squaring_first():
    """`sqrt(sum(x^2))` overflows f32 near 1e20 for a norm that is representable.

    That matters because detecting a blow-up is the main reason to take a norm,
    so returning inf exactly when the values get large defeats the purpose.
    """
    big = mt.Tensor([1e20, 1e20])
    assert not np.isfinite(
        (big * big).sum().sqrt().numpy()
    ), "squaring first no longer overflows; this test needs revisiting"
    np.testing.assert_allclose(big.norm().item(), 1e20 * math.sqrt(2.0), rtol=1e-6)


def test_norm_two_agrees_with_naive_form_when_well_conditioned():
    # Scaling must not change the answer where the direct form is already fine.
    rng = np.random.default_rng(1)
    for scale in (1e-3, 1.0, 1e3):
        a = (rng.standard_normal(6) * scale).astype(np.float32)
        t = mt.Tensor(a)
        np.testing.assert_allclose(
            t.norm().item(), (t * t).sum().sqrt().item(), rtol=1e-5
        )


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 0.5, math.inf, -math.inf])
def test_norm_gradcheck(p):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((3, 4)) * 2

    t = mt.Tensor(a, dtype="float64", requires_grad=True)
    t.norm(p, 1).sum().backward()
    analytic = t.grad.numpy()
    mt.clear_autograd_graph()

    # float64 throughout: in float32 an h this small is pure cancellation noise
    # and the check would compare against garbage.
    h = 1e-6
    for i in range(3):
        for j in range(4):
            plus, minus = a.copy(), a.copy()
            plus[i, j] += h
            minus[i, j] -= h
            central = (
                mt.Tensor(plus, dtype="float64").norm(p, 1).sum().item()
                - mt.Tensor(minus, dtype="float64").norm(p, 1).sum().item()
            ) / (2 * h)
            np.testing.assert_allclose(analytic[i, j], central, atol=1e-7)


def test_norm_inf_splits_gradient_among_ties():
    # |x| peaks at 3 in three places; each gets a third, signed. This matches
    # how min/max reductions in this library share gradient across ties.
    x = mt.Tensor([3.0, -3.0, 1.0, 3.0], requires_grad=True)
    x.norm(math.inf).backward()
    np.testing.assert_allclose(x.grad.numpy(), [1 / 3, -1 / 3, 0.0, 1 / 3], rtol=1e-6)
    mt.clear_autograd_graph()


def test_norm_zero_order_counts_nonzeros_and_has_no_gradient():
    x = mt.Tensor([0.0, 1.0, 0.0, 2.0], requires_grad=True)
    out = x.norm(0.0)
    assert out.item() == pytest.approx(2.0)
    # A step function: zero derivative wherever it exists, so no graph edge.
    assert x.grad is None


def test_norm_of_empty_is_zero():
    empty = mt.Tensor(np.zeros((0, 3), dtype=np.float32))
    np.testing.assert_array_equal(empty.norm(2.0, 0).numpy(), np.zeros(3))


def test_norm_rejects_unsupported_orders():
    with pytest.raises(Exception):
        mt.Tensor([1.0]).norm(-2.0)
    with pytest.raises(Exception):
        mt.Tensor([1.0]).norm(float("nan"))
    with pytest.raises(ValueError):
        mt.Tensor([1.0]).norm("nuc")
    with pytest.raises(Exception):
        mt.Tensor([1.0]).norm(2.0, 5)


def test_norm_of_integers_is_the_norm_of_the_reals():
    """The length of an integer vector is a real number, so an integer input
    widens rather than being refused -- the rule `mean` follows and `norm`
    did not."""
    got = mt.Tensor([3, 4], dtype="int64").norm(2.0)
    assert str(got.dtype) == "float64"
    np.testing.assert_allclose(got.item(), 5.0)


# min/max/argmin/argmax along a dimension all run through one shared reducer,
# so sweep every dtype, rank and axis rather than the single 2-D f32 case the
# individual tests above cover.
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("shape", [(9,), (5, 7), (3, 4, 5)])
def test_extremum_reductions_match_numpy_across_dtypes_and_axes(dtype, shape):
    rng = np.random.default_rng(20240719)
    raw = rng.standard_normal(shape) * 5
    x = raw.astype(dtype) if dtype.startswith("float") else (raw * 4).astype(dtype)
    t = mt.Tensor(x)

    for axis in range(len(shape)):
        np.testing.assert_array_equal(
            t.argmax(dim=axis).numpy(), np.argmax(x, axis=axis)
        )
        np.testing.assert_array_equal(
            t.argmin(dim=axis).numpy(), np.argmin(x, axis=axis)
        )

        values, indices = t.max(dim=axis)
        np.testing.assert_allclose(values.numpy(), x.max(axis=axis))
        np.testing.assert_array_equal(indices.numpy(), np.argmax(x, axis=axis))

        values, indices = t.min(dim=axis)
        np.testing.assert_allclose(values.numpy(), x.min(axis=axis))
        np.testing.assert_array_equal(indices.numpy(), np.argmin(x, axis=axis))


def test_bool_extremum_reductions_short_circuit_like_numpy():
    # Bool has two values, so the reducer stops at the first True (max) or
    # first False (min) instead of comparing the whole slice; the index it
    # reports must still be the first-match index.
    data = np.array([[False, True, True], [False, False, False], [True, False, True]])
    t = mt.Tensor(data).astype("bool")
    np.testing.assert_array_equal(t.argmax(dim=1).numpy(), np.argmax(data, axis=1))
    np.testing.assert_array_equal(t.argmin(dim=1).numpy(), np.argmin(data, axis=1))


def test_nan_wins_plain_extremum_but_not_the_nan_aware_form():
    # The plain extremum propagates NaN; the nan-aware form skips it. Both
    # share one kernel, so pin the difference.
    x = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan]], dtype=np.float32)
    t = mt.Tensor(x)

    values, indices = t.max(dim=1)
    assert np.all(np.isnan(values.numpy()))
    np.testing.assert_array_equal(indices.numpy(), [1, 0])

    values, indices = t.nanmax(dim=1)
    got = values.numpy()
    assert got[0] == pytest.approx(3.0)
    assert np.isnan(got[1])  # an all-NaN slice has no non-NaN value to report
    np.testing.assert_array_equal(indices.numpy(), [2, 0])


# The whole-tensor argmin/argmax and NaN-skipping extremum reducers are one
# generic implementation per family rather than one per dtype.
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("shape", [(11,), (4, 9), (2, 3, 5)])
def test_global_arg_reductions_match_numpy(dtype, shape):
    rng = np.random.default_rng(20240720)
    raw = rng.standard_normal(shape) * 5
    x = raw.astype(dtype) if dtype.startswith("float") else (raw * 4).astype(dtype)
    t = mt.Tensor(x)
    assert t.argmax().item() == int(np.argmax(x))
    assert t.argmin().item() == int(np.argmin(x))


def test_global_arg_reductions_on_bool_including_no_match():
    data = np.array([False, False, True, False, True])
    t = mt.Tensor(data).astype("bool")
    assert t.argmax().item() == int(np.argmax(data))
    assert t.argmin().item() == int(np.argmin(data))
    # No element matches: fall back to index 0.
    assert mt.Tensor(np.ones(4, dtype=bool)).astype("bool").argmin().item() == 0
    assert mt.Tensor(np.zeros(4, dtype=bool)).astype("bool").argmax().item() == 0


def test_global_arg_reductions_when_every_element_is_the_extreme_value():
    # These reducers used to fold against an identity seeded with the type's
    # extreme value, which a real input can equal. There is no identity now;
    # pin the cases that would have collided with it.
    assert (
        mt.Tensor(np.full(6, np.iinfo(np.int32).min, dtype=np.int32)).argmax().item()
        == 0
    )
    assert (
        mt.Tensor(np.full(6, np.iinfo(np.int64).max, dtype=np.int64)).argmin().item()
        == 0
    )
    assert mt.Tensor(np.full(6, -np.inf, dtype=np.float32)).argmax().item() == 0
    assert mt.Tensor(np.full(6, np.inf, dtype=np.float32)).argmin().item() == 0


def test_global_nan_extremum_skips_nan_and_reports_nan_for_all_nan():
    x = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    t = mt.Tensor(x)
    assert t.nanmax().item() == pytest.approx(3.0)
    assert t.nanmin().item() == pytest.approx(1.0)
    # A NaN still wins the plain argmax, unlike the nan-aware reduction.
    assert t.argmax().item() == 1

    all_nan = mt.Tensor(np.full(4, np.nan, dtype=np.float64))
    assert np.isnan(all_nan.nanmax().item())
    assert np.isnan(all_nan.nanmin().item())


# quantile/nanquantile along a dimension share one generic kernel across dtypes
# and NaN modes, so sweep both dtypes, every axis, and all five interpolations.
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(1,), (7,), (4, 9), (2, 3, 5), (3, 1, 4)])
def test_quantile_along_dim_matches_numpy(dtype, shape):
    rng = np.random.default_rng(20240721)
    tol = 1e-5 if dtype == "float32" else 1e-10
    x = rng.standard_normal(shape).astype(dtype)
    t = mt.Tensor(x, dtype=dtype)

    for axis in range(len(shape)):
        for q in (0.0, 0.25, 0.5, 0.73, 1.0):
            for interp in ("linear", "lower", "higher", "midpoint", "nearest"):
                got = t.quantile(q, dim=axis, interpolation=interp).numpy()
                want = np.quantile(x, q, axis=axis, method=interp)
                np.testing.assert_allclose(got, want, rtol=tol, atol=tol)


@pytest.mark.parametrize("shape", [(6,), (4, 7), (2, 3, 5)])
def test_nanquantile_along_dim_matches_numpy_on_nan_laden_data(shape):
    rng = np.random.default_rng(20240722)
    x = rng.standard_normal(shape)
    x[rng.random(shape) < 0.3] = np.nan
    t = mt.Tensor(x, dtype="float64")

    for axis in range(len(shape)):
        for interp in ("linear", "lower", "higher", "midpoint", "nearest"):
            got = t.nanquantile(0.4, dim=axis, interpolation=interp).numpy()
            with np.errstate(all="ignore"):
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    want = np.nanquantile(x, 0.4, axis=axis, method=interp)
            finite = np.isfinite(want)
            np.testing.assert_allclose(
                got[finite], want[finite], rtol=1e-10, atol=1e-10
            )
            assert np.all(np.isnan(got[~finite]))


def test_quantile_nan_column_poisons_but_nanquantile_drops():
    x = np.array(
        [[1.0, np.nan, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [np.nan] * 4], dtype=np.float64
    )
    t = mt.Tensor(x, dtype="float64")

    plain = t.quantile(0.5, dim=1).numpy()
    assert np.isnan(plain[0])  # one NaN makes the whole column NaN
    assert plain[1] == pytest.approx(2.5)
    assert np.isnan(plain[2])

    skipped = t.nanquantile(0.5, dim=1).numpy()
    assert skipped[0] == pytest.approx(3.0)
    assert skipped[1] == pytest.approx(2.5)
    assert np.isnan(skipped[2])  # nothing left to take a quantile of


# The multi-quantile form writes `q_len` results per slot into a `[q_len, ...]`
# output, so it builds a slot-major scratch and transposes; check the layout as
# well as the values.
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(1,), (7,), (4, 9), (2, 3, 5)])
@pytest.mark.parametrize("qs", [[0.5], [0.0, 1.0], [0.1, 0.25, 0.5, 0.75, 0.9]])
def test_multi_quantile_along_dim_matches_numpy(dtype, shape, qs):
    rng = np.random.default_rng(20240723)
    tol = 1e-5 if dtype == "float32" else 1e-10
    x = rng.standard_normal(shape).astype(dtype)
    t = mt.Tensor(x, dtype=dtype)

    for axis in range(len(shape)):
        for interp in ("linear", "lower", "higher", "midpoint", "nearest"):
            got = t.quantile(qs, dim=axis, interpolation=interp).numpy()
            want = np.quantile(x, qs, axis=axis, method=interp)
            assert got.shape == want.shape
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol)


@pytest.mark.parametrize("shape", [(6,), (4, 7), (2, 3, 5)])
@pytest.mark.parametrize("qs", [[0.5], [0.0, 1.0], [0.1, 0.25, 0.5, 0.75, 0.9]])
def test_multi_nanquantile_along_dim_matches_numpy(shape, qs):
    import warnings

    rng = np.random.default_rng(20240724)
    x = rng.standard_normal(shape)
    # Dropping NaNs makes each column a different length, so the quantile
    # positions have to be recomputed per column rather than cached once.
    x[rng.random(shape) < 0.3] = np.nan
    t = mt.Tensor(x, dtype="float64")

    for axis in range(len(shape)):
        for interp in ("linear", "lower", "higher", "midpoint", "nearest"):
            got = t.nanquantile(qs, dim=axis, interpolation=interp).numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = np.nanquantile(x, qs, axis=axis, method=interp)
            finite = np.isfinite(want)
            assert got.shape == want.shape
            np.testing.assert_allclose(
                got[finite], want[finite], rtol=1e-10, atol=1e-10
            )
            assert np.all(np.isnan(got[~finite]))


@pytest.mark.parametrize("shape", [(8,), (5, 6), (2, 3, 4)])
def test_nanmedian_equals_median_when_there_are_no_nans(shape):
    # The contract: nanmedian is identical to median on NaN-free input.
    # nanmedian used to interpolate while median selected
    # the lower middle, so the two disagreed on every even-length reduction.
    rng = np.random.default_rng(20240725)
    x = rng.standard_normal(shape)
    t = mt.Tensor(x, dtype="float64")

    assert t.median().item() == t.nanmedian().item()
    for axis in range(len(shape)):
        np.testing.assert_array_equal(
            t.median(dim=axis)[0].numpy(), t.nanmedian(dim=axis).numpy()
        )


def test_median_and_nanmedian_take_the_lower_middle_for_even_counts():
    x = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float64)
    t = mt.Tensor(x, dtype="float64")
    # 2.0/6.0, not the interpolated 2.5/6.5.
    np.testing.assert_array_equal(t.median(dim=1)[0].numpy(), [2.0, 6.0])
    np.testing.assert_array_equal(t.nanmedian(dim=1).numpy(), [2.0, 6.0])
    assert t.median().item() == 4.0
    assert t.nanmedian().item() == 4.0


def test_nanmedian_gradient_reaches_the_selected_element():
    # The gradient routes to input elements EQUAL to the result, split among
    # ties. An interpolated median equals no input element, so the tie count is
    # zero and the gradient came back NaN for every even-length input.
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    t = mt.Tensor(x, dtype="float64", requires_grad=True)
    t.nanmedian().backward()
    np.testing.assert_array_equal(t.grad.numpy(), [0.0, 1.0, 0.0, 0.0])

    # ...and matches what median does on the same input.
    m = mt.Tensor(x, dtype="float64", requires_grad=True)
    m.median().backward()
    np.testing.assert_array_equal(m.grad.numpy(), t.grad.numpy())


def test_nanmedian_skips_nans_and_still_picks_a_real_element():
    y = np.array([[1.0, np.nan, 3.0, 4.0], [np.nan] * 4], dtype=np.float64)
    t = mt.Tensor(y, dtype="float64")
    got = t.nanmedian(dim=1).numpy()
    assert got[0] == 3.0  # lower middle of the surviving [1, 3, 4]
    assert np.isnan(got[1])  # nothing survives


# Naming every axis is the same request as naming none of them, and the two used
# to take different routes: the whole-tensor reductions are a single pass, where
# reducing one axis at a time is a pass per axis with a full-size intermediate
# between them. `sum([0])` of a four-million-element vector cost 0.86ms against
# 0.33 for `sum()` of the same tensor. The tests below hold the two answers
# together -- exactly, since they are now the same code.


@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4), (1, 5, 1)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("name", ["sum", "mean", "prod", "nansum", "nanmean"])
def test_naming_every_axis_is_the_same_as_naming_none(shape, keepdim, name):
    values = np.random.default_rng(4).standard_normal(shape)
    tensor = mt.Tensor(values, dtype="float64")
    every = getattr(F, name)(tensor, list(range(len(shape))), keepdim)
    none = getattr(F, name)(tensor, None, keepdim)
    assert tuple(every.shape) == tuple(none.shape)
    np.testing.assert_array_equal(every.numpy(), none.numpy())


@pytest.mark.parametrize("keepdim", [False, True])
def test_the_collapsed_reduction_still_matches_numpy(keepdim):
    values = np.random.default_rng(5).standard_normal((3, 4, 5))
    tensor = mt.Tensor(values, dtype="float64")
    np.testing.assert_allclose(
        F.sum(tensor, [0, 1, 2], keepdim).numpy(), values.sum(keepdims=keepdim)
    )
    np.testing.assert_allclose(
        F.mean(tensor, [2, 0, 1], keepdim).numpy(), values.mean(keepdims=keepdim)
    )
    # Out of order and repeated: the same set of axes either way.
    np.testing.assert_array_equal(
        F.sum(tensor, [2, 0, 1, 0], keepdim).numpy(),
        F.sum(tensor, None, keepdim).numpy(),
    )


def test_a_scalar_still_tells_no_axes_from_all_of_them():
    """A rank-zero tensor has no axes, so an empty list means 'reduce nothing'
    rather than 'reduce everything' -- the one place the two differ."""
    scalar = mt.Tensor(np.array(3.0), dtype="float64")
    assert F.sum(scalar, [], False).item() == 3.0
    assert F.sum(scalar, None, False).item() == 3.0


def test_the_gradient_survives_the_collapse():
    values = np.arange(6.0).reshape(2, 3)
    tensor = mt.Tensor(values, dtype="float64", requires_grad=True)
    F.sum(tensor, [0, 1], False).backward()
    np.testing.assert_array_equal(tensor.grad.numpy(), np.ones((2, 3)))
    mt.clear_autograd_graph()

    tensor = mt.Tensor(values, dtype="float64", requires_grad=True)
    F.mean(tensor, [1, 0], True).backward()
    np.testing.assert_allclose(tensor.grad.numpy(), np.full((2, 3), 1 / 6))
    mt.clear_autograd_graph()


# A median along a dimension reports where the middle element came from, so it
# selects over entries rather than over bare values. Those entries used to be
# `(position, value)` pairs -- sixteen bytes an element for a four-byte value --
# compared three ways with a NaN test hanging off the end. They are now the
# order key packed above the position, eight bytes for the four-byte dtypes, and
# the comparison is a plain integer one; the value is read back out of the input
# at the position the selection settled on. Two million float32 went from 35.8ms
# to 9.4, and 512x4096 along its first axis from 15.0 to 4.6 (NumPy 40.0).


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64", "bool"])
@pytest.mark.parametrize(
    "shape,dim", [((9,), 0), ((3, 5), 1), ((5, 3), 0), ((2, 3, 4), 1)]
)
def test_median_names_a_position_that_really_holds_its_value(shape, dim, dtype):
    rng = np.random.default_rng(13)
    if dtype == "bool":
        values = rng.random(shape) > 0.5
    elif dtype.startswith("float"):
        values = np.round(rng.standard_normal(shape) * 3).astype(dtype)
    else:
        values = rng.integers(-9, 9, shape).astype(dtype)
    got, where = F.median(mt.Tensor(values, dtype=dtype), dim)

    lower = np.take(np.sort(values, axis=dim), (shape[dim] - 1) // 2, axis=dim)
    np.testing.assert_array_equal(
        got.numpy().astype(np.float64), lower.astype(np.float64)
    )
    taken = np.take_along_axis(values, np.expand_dims(where.numpy(), dim), axis=dim)
    np.testing.assert_array_equal(
        taken.squeeze(dim).astype(np.float64), got.numpy().astype(np.float64)
    )


def test_median_breaks_a_tie_by_the_earliest_position():
    """Every entry carries its position below its key, so equal values come out
    in the order they went in and the reported index is the first of them."""
    values = np.array([2.0, 1.0, 2.0, 1.0, 2.0])
    got, where = F.median(mt.Tensor(values, dtype="float64"), 0)
    assert got.item() == 2.0
    assert where.item() == 0


def test_median_reports_the_zero_the_input_held():
    """`-0.0` and `0.0` key the same, so the position decides which is named --
    and the value comes back from the input rather than from the key."""
    values = np.array([-0.0, 0.0, 1.0])
    got, where = F.median(mt.Tensor(values, dtype="float64"), 0)
    assert got.item() == 0.0
    assert np.signbit(got.numpy()) == np.signbit(values[int(where.item())])


@pytest.mark.parametrize("length", [4095, 4096, 65535, 65536])
def test_a_long_axis_medians_the_same_as_a_sort_would(length):
    """Lengths spanning the point where an axis stops fitting a position in
    sixteen bits, which is not where the packing splits -- but a length that
    changes the band count is where an off-by-one would show."""
    rng = np.random.default_rng(length)
    values = np.round(rng.standard_normal(length) * 5)
    got, where = F.median(mt.Tensor(values, dtype="float64"), 0)
    assert got.item() == np.sort(values)[(length - 1) // 2]
    assert values[int(where.item())] == got.item()


# A quantile reads one or two order statistics per `q`, so a full sort is the
# obvious way to get at them and usually the wrong one: `percentile` with two
# quantiles sorted a million elements to answer two questions and read 0.12x of
# NumPy. Below a limit on the number of distinct ranks the ranks are
# quickselected instead, and above it the sort runs on the thread pool.
#
# That makes two code paths for one answer, so these pin that they are the same
# answer -- exactly, not approximately.
QUANTILE_MODES = ["linear", "lower", "higher", "nearest", "midpoint"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("size", [2, 3, 17, 1000, 100_000])
@pytest.mark.parametrize("mode", QUANTILE_MODES)
def test_selecting_the_ranks_answers_what_sorting_them_does(dtype, size, mode):
    # Each mode reads a different rank out of each position -- `lower` and
    # `higher` one apiece, `linear` two -- so each asks the selection for a
    # different set and each has to come back with the same numbers.
    rng = np.random.default_rng(size)
    values = (rng.standard_normal(size) * 10).astype(dtype)
    tensor = mt.from_numpy(values)
    quantiles = np.linspace(0.0, 100.0, 8).astype(dtype)

    via_select = mt.percentile(
        tensor, mt.from_numpy(quantiles), interpolation=mode
    ).numpy()
    # The same quantiles repeated past the limit, which forces the sort.
    padded = np.concatenate([quantiles] * 40).astype(dtype)
    via_sort = mt.percentile(tensor, mt.from_numpy(padded), interpolation=mode).numpy()

    np.testing.assert_array_equal(via_select, via_sort[: quantiles.size])


@pytest.mark.parametrize("count", [1, 2, 3, 31, 32, 33, 64, 65, 200])
def test_quantile_matches_numpy_on_either_side_of_the_limit(count):
    # The limit is on distinct ranks rather than on quantiles, and `linear`
    # asks for two ranks per quantile, so the crossover sits near half the
    # counts here. Both sides of it have to match NumPy.
    rng = np.random.default_rng(count)
    values = rng.standard_normal(5_000)
    quantiles = np.linspace(0.0, 100.0, count) if count > 1 else np.array([50.0])
    got = mt.percentile(mt.from_numpy(values), mt.from_numpy(quantiles)).numpy()
    np.testing.assert_allclose(got, np.percentile(values, quantiles), rtol=1e-12)


@pytest.mark.parametrize("count", [2, 3, 64, 65, 300])
def test_per_row_quantiles_match_numpy_on_either_side_of_the_limit(count):
    # The per-row path runs one row per worker and so must not sort in
    # parallel; it takes the same selection, with the ranks cached across rows.
    rng = np.random.default_rng(count)
    rows = rng.standard_normal((37, 811))
    rows[rng.random(rows.shape) < 0.1] = np.nan
    quantiles = np.linspace(0.0, 100.0, count)

    got = mt.nanpercentile(mt.from_numpy(rows), mt.from_numpy(quantiles), dim=1).numpy()
    np.testing.assert_allclose(
        got, np.nanpercentile(rows, quantiles, axis=1), rtol=1e-12
    )


@pytest.mark.parametrize("count", [2, 5, 40])
def test_repeated_and_unsorted_quantiles_are_answered_in_order(count):
    # The ranks are sorted and deduplicated before selection, so a caller
    # asking for them out of order, or twice, must still get its own order
    # back.
    rng = np.random.default_rng(count)
    values = rng.standard_normal(2_000)
    quantiles = rng.permutation(np.repeat(np.linspace(0.0, 100.0, count), 2))
    got = mt.percentile(mt.from_numpy(values), mt.from_numpy(quantiles)).numpy()
    np.testing.assert_allclose(got, np.percentile(values, quantiles), rtol=1e-12)


def test_quantiles_at_the_ends_come_from_the_extremes():
    # Rank 0 and rank n-1 are the ones a partial selection is most likely to
    # leave unplaced, since nothing sits outside them to partition against.
    rng = np.random.default_rng(9)
    values = rng.standard_normal(10_000)
    got = mt.percentile(
        mt.from_numpy(values), mt.from_numpy(np.array([0.0, 100.0]))
    ).numpy()
    np.testing.assert_array_equal(got, [values.min(), values.max()])


def test_median_over_every_axis_keeps_them_with_keepdim():
    """Every reduction keeps each reduced axis at extent one under `keepdim`,
    so its result broadcasts back against its input. `median` over all axes
    ignored the flag and came back 0-d."""
    x = mt.Tensor(
        np.arange(24.0).reshape(2, 3, 4)[::-1].copy(),
        dtype="float64",
        requires_grad=True,
    )
    middle = x.median(keepdim=True)
    assert tuple(middle.shape) == (1, 1, 1) == tuple(x.mean(keepdim=True).shape)
    assert middle.item() == 11.0

    (x - middle).sum().backward()
    expected = np.ones((2, 3, 4))
    expected[1, 2, 3] -= 24.0
    np.testing.assert_array_equal(x.grad.numpy(), expected)


def test_int64_mean_does_not_wrap_when_the_sum_would():
    # The sum of these overflows int64; their mean is well inside it.
    values = [[2**62, 2**62, -3], [2**62, 5, 2**62]]
    t = mt.tensor(values, dtype="int64")
    expected = np.array(values, dtype=np.float64)
    np.testing.assert_allclose(t.mean().item(), expected.mean(), rtol=1e-15)
    np.testing.assert_allclose(t.mean(dim=0).numpy(), expected.mean(0), rtol=1e-15)
    np.testing.assert_allclose(t.mean(dim=1).numpy(), expected.mean(1), rtol=1e-15)
    assert t.mean().dtype == "float64"
