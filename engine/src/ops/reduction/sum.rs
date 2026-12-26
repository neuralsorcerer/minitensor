// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The sum: of floats the exact one, rounded once, and of integers and
//! booleans in int64, where it wraps.

use super::{core_impl::reduced_axes, runs_impl::Runs, whole_impl::WholeFold};
use crate::{
    autograd::{SumBackward, manual_backward_needed, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{Element, Output, Reduction, reduce_axis_exactly},
        floats::with_float_type,
        simd::{simd_count_true, simd_sum_i32_to_i64, simd_sum_i64},
        util::accumulating_dtype,
    },
    tensor::Tensor,
};
use std::sync::Arc;

/// The sum of `tensor` over `dim`, over every axis for `None`.
///
/// Of floats it is the float nearest the exact sum, whatever the axes: a zero
/// is negative where every value is a negative zero, and positive where they
/// cancel or there are none. Of integers it is an int64, whose additions wrap,
/// and of booleans how many are true.
pub fn sum(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    if dim.as_ref().is_some_and(Vec::is_empty) {
        // Over no axis each element is its own sum, a float tensor itself.
        return tensor.astype(accumulating_dtype(tensor.dtype()));
    }
    let axes = reduced_axes(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    if !tensor.dtype().is_float() {
        return WholeSum::over(tensor, &runs, keepdim);
    }
    let total = exact_reduction(tensor, &runs, keepdim, Reduction::Sum)?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(total);
    }
    let grad_fn = Arc::new(SumBackward {
        input_id: tensor.id(),
        input_shape: tensor.shape().dims().to_vec(),
        dims: axes.into_vec(),
    });
    with_grad_fn(total.requires_grad_(true), grad_fn)
}

/// The sum in int64, where it wraps, of integers or of booleans.
pub(super) struct WholeSum;

impl WholeFold for WholeSum {
    const OF_NONE: i64 = 0;
    #[inline(always)]
    fn of_two(total: i64, other: i64) -> i64 {
        total.wrapping_add(other)
    }
    fn of_int32(run: &[i32]) -> i64 {
        simd_sum_i32_to_i64(run)
    }
    fn of_int64(run: &[i64]) -> i64 {
        simd_sum_i64(run)
    }
    fn of_bool(run: &[bool]) -> i64 {
        simd_count_true(run)
    }
}

/// The sum or the mean of each of `runs` of a float `tensor`, the exact one
/// rounded once to the tensor's dtype, each axis reduced staying at extent one
/// where `keepdim`; no gradient.
pub(super) fn exact_reduction(
    tensor: &Tensor,
    runs: &Runs,
    keepdim: bool,
    reduction: Reduction,
) -> Result<Tensor> {
    fn reduced<T: Element + Output>(
        tensor: &Tensor,
        runs: &Runs,
        keepdim: bool,
        reduction: Reduction,
    ) -> Result<Tensor> {
        let (values, after) = runs.columns(tensor)?;
        let mut out = vec![T::narrow(0.0); runs.count];
        let values = values.values::<T>()?;
        reduce_axis_exactly(values, &mut out, runs.len, after, reduction);
        let shape = runs.output_shape(keepdim);
        Ok(Tensor::from_vec(out, shape, tensor.device()))
    }
    with_float_type!(tensor.dtype(), T => reduced::<T>(tensor, runs, keepdim, reduction))
}
