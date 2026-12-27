// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The mean: the exact sum over how many were added, divided once.

use super::{
    core_impl::reduced_axes,
    fold_impl::{ColumnFold, join},
    runs_impl::{LIGHT_TASK, Runs},
    sum_impl::{WholeSum, exact_reduction},
    whole_impl::WholeFold,
};
use crate::{
    autograd::{MeanBackward, manual_backward_needed, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{Output, Reduction, int32_means, int64_sum, whole_mean},
        floats::takes_numbers,
        map::unary_map,
    },
    tensor::{DataType, Tensor},
};
use std::sync::Arc;

/// The mean of `tensor` over `dim`, over every axis for `None`: each the
/// value nearest the exact mean, in the tensor's own dtype for a float, in
/// float32 for int32 and in float64 for int64; a boolean is refused. The mean
/// of nothing is NaN. An exact zero has the sign a sum's has, and a mean too
/// small for its dtype is a zero of its own sign.
///
/// The gradient is the output's over the count.
pub fn mean(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    if tensor.dtype().is_float() && dim.as_ref().is_some_and(Vec::is_empty) {
        // Over no axis each element is its own mean.
        return Ok(tensor.clone());
    }
    let axes = reduced_axes(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    let value = match tensor.dtype() {
        DataType::Float32 | DataType::Float64 => {
            exact_reduction(tensor, &runs, keepdim, Reduction::Mean)?
        }
        // An int64 holds the sum of as many as 2^32 int32s.
        DataType::Int32 if runs.len as u64 <= 1 << 32 => {
            let totals = WholeSum::over(tensor, &runs, keepdim)?;
            let means = int32_means(totals.values()?, runs.len);
            let shape = totals.shape().clone();
            return Ok(Tensor::from_vec(means, shape, tensor.device()));
        }
        DataType::Int32 => return whole_means::<f32>(tensor, &runs, keepdim),
        DataType::Int64 => return whole_means::<f64>(tensor, &runs, keepdim),
        DataType::Bool => return Err(takes_numbers("mean")),
    };
    if !manual_backward_needed(&[tensor]) {
        return Ok(value);
    }
    let grad_fn = Arc::new(MeanBackward {
        input_id: tensor.id(),
        input_shape: tensor.shape().dims().to_vec(),
        dims: axes.into_vec(),
        count: runs.len as u64,
    });
    with_grad_fn(value.requires_grad_(true), grad_fn)
}

/// The mean of each of `runs` of an integer `tensor`, from its whole sum in
/// 128 bits.
///
/// Read as a float64 a value past 2^53 rounds before it is added, and the sum
/// of those rounds again before it is divided; an int64 sum may wrap where
/// the mean it is for is in range.
fn whole_means<T: Output + Default>(tensor: &Tensor, runs: &Runs, keepdim: bool) -> Result<Tensor> {
    let whole = tensor.astype(DataType::Int64)?;
    let (columns, after) = runs.columns(&whole)?;
    let values = columns.values()?;
    let totals = if after == 1 {
        runs.map(LIGHT_TASK, |run, _: &mut ()| {
            int64_sum(&values[runs.span(run)])
        })
    } else {
        let mut totals = vec![0; runs.count];
        let take = |totals: &mut [i128], row: &[i64]| {
            join(totals, row, |total, value| total + i128::from(value))
        };
        let merge = |totals: &mut [i128], other: &[i128]| join(totals, other, |a, b| a + b);
        let fold = ColumnFold {
            of_none: 0,
            take: &take,
            merge: &merge,
            settled: None,
        };
        fold.over(values, &mut totals, [runs.len, after]);
        totals
    };
    let means = unary_map(&totals, |total| whole_mean::<T>(total, runs.len));
    let shape = runs.output_shape(keepdim);
    Ok(Tensor::from_vec(means, shape, tensor.device()))
}
