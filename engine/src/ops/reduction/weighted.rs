// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The mean of values under weights, `Σ values · weights / Σ weights`, and
//! its gradients: what `average` gives.

use super::{
    core_impl::reduced_axes,
    runs_impl::{LIGHT_TASK, Runs},
};
use crate::{
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::{
            Element, Output, int64_weighted_mean, weighted_deviations as deviations_of,
            weighted_mean_row, weighted_shares as shares_of,
        },
        floats::with_float_type,
    },
    tensor::{DataType, Tensor, TensorElement},
};

/// The weighted mean of `values` over `dims`, over every axis for `None`:
/// `Σ values · weights / Σ weights`, the exact quotient rounded once to
/// `dtype`.
///
/// What `average` with weights computes. Read in float32 or float64, which
/// holds every float32, int32 and bool exactly; `dtype` may be float32 over
/// float64 operands, and the quotient is still rounded once. The result
/// carries no gradient, which the caller attaches.
pub fn weighted_mean(
    values: &Tensor,
    weights: &Tensor,
    dims: Option<Vec<isize>>,
    keepdim: bool,
    dtype: DataType,
) -> Result<Tensor> {
    if values.shape() != weights.shape() {
        return Err(MinitensorError::shape_mismatch(
            values.shape().dims().to_vec(),
            weights.shape().dims().to_vec(),
        ));
    }
    let runs = Runs::over(weights.shape(), &reduced_axes(dims, weights.ndim())?);
    let (operands, runs) = ([values, weights], &runs);
    match (values.dtype(), weights.dtype(), dtype) {
        (DataType::Float32, DataType::Float32, DataType::Float32) => {
            means(operands, runs, keepdim, weighted_mean_row::<f32, f32>)
        }
        (DataType::Float64, DataType::Float64, DataType::Float64) => {
            means(operands, runs, keepdim, weighted_mean_row::<f64, f64>)
        }
        (DataType::Float64, DataType::Float64, DataType::Float32) => {
            means(operands, runs, keepdim, weighted_mean_row::<f64, f32>)
        }
        (DataType::Int64, DataType::Int64, DataType::Float64) => {
            means(operands, runs, keepdim, int64_weighted_mean::<f64>)
        }
        (left, right, out) => Err(MinitensorError::invalid_operation(format!(
            "weighted_mean reads two float32s into float32, two float64s into either float, or two int64s into float64; got {left:?} and {right:?} into {out:?}"
        ))),
    }
}

/// [`weighted_mean`] of each of `runs`, as `mean` gives it of a run's values
/// and its weights; a long run spreads its own work across the pool.
fn means<I: TensorElement, T: TensorElement + Default>(
    [values, weights]: [&Tensor; 2],
    runs: &Runs,
    keepdim: bool,
    mean: fn(&[I], &[I]) -> T,
) -> Result<Tensor> {
    let (values, weights) = (runs.rows(values)?, runs.rows(weights)?);
    let (x, w) = (values.values::<I>()?, weights.values::<I>()?);
    let means = runs.map(LIGHT_TASK, |run, _: &mut ()| {
        mean(&x[runs.span(run)], &w[runs.span(run)])
    });
    Ok(Tensor::from_vec(
        means,
        runs.output_shape(keepdim),
        values.device(),
    ))
}

/// The gradient of a weighted mean over `dims` -- every axis for `None` --
/// for its values: each `weights · g / Σ weights`, `g` the gradient of that
/// mean, one per mean in order; or `weights · g` where not `divide`, a
/// weighted sum's. Negated where `negate`. Each is the float nearest its
/// exact value, the total of a mean's weights taken whole; a zero weight
/// has a slope of zero, `+0 · g`.
pub fn weighted_shares(
    weights: &Tensor,
    grad: &Tensor,
    dims: Option<Vec<isize>>,
    divide: bool,
    negate: bool,
) -> Result<Tensor> {
    /// The slopes of each run of `weights` at its own value of `grad`.
    fn slopes<T: Element + Output + Default>(
        [weights, grad]: [&Tensor; 2],
        runs: &Runs,
        (sign, divide): (f64, bool),
    ) -> Result<Tensor> {
        let (rows, grad) = (runs.rows(weights)?, grad.detach().contiguous()?);
        let (w, flows) = (rows.values::<T>()?, grad.values::<T>()?);
        runs.fill(LIGHT_TASK, rows.device(), |run, out, _: &mut ()| {
            shares_of(&w[runs.span(run)], flows[run].wide(), sign, divide, out)
        })
    }
    let runs = Runs::over(weights.shape(), &reduced_axes(dims, weights.ndim())?);
    let dtype = weights.dtype();
    if !dtype.is_float() || grad.dtype() != dtype || grad.numel() != runs.count {
        return Err(MinitensorError::invalid_operation(format!(
            "weighted_shares needs float weights and one gradient of theirs per mean, {}; got {dtype:?} weights and {} of {:?}",
            runs.count,
            grad.numel(),
            grad.dtype()
        )));
    }
    let how = (if negate { -1.0 } else { 1.0 }, divide);
    with_float_type!(dtype, T => slopes::<T>([weights, grad], &runs, how))
}

/// The gradient of a weighted mean over `dims` -- every axis for `None` --
/// for its weights: each `(values - M) g / Σ weights`, `M` the mean and `g`
/// its gradient, one per mean in order. Each is the float nearest its exact
/// value, both totals taken whole; see `exact_sum::weighted_deviations`.
pub fn weighted_deviations(
    values: &Tensor,
    weights: &Tensor,
    grad: &Tensor,
    dims: Option<Vec<isize>>,
) -> Result<Tensor> {
    /// The slopes of each run of `weights` at its own value of `grad`.
    fn slopes<T: Element + Output + Default>(
        [values, weights, grad]: [&Tensor; 3],
        runs: &Runs,
    ) -> Result<Tensor> {
        let grad = grad.detach().astype(DataType::Float64)?.contiguous()?;
        let (values, weights) = (runs.rows(values)?, runs.rows(weights)?);
        let (x, w) = (values.values::<T>()?, weights.values::<T>()?);
        let flows = grad.values::<f64>()?;
        runs.fill(LIGHT_TASK, weights.device(), |run, out, _: &mut ()| {
            deviations_of(&x[runs.span(run)], &w[runs.span(run)], flows[run], out)
        })
    }
    let runs = Runs::over(weights.shape(), &reduced_axes(dims, weights.ndim())?);
    let dtype = weights.dtype();
    if !dtype.is_float()
        || values.dtype() != dtype
        || values.shape() != weights.shape()
        || grad.numel() != runs.count
    {
        return Err(MinitensorError::invalid_operation(format!(
            "weighted_deviations needs float values and weights of one dtype and shape and one \
             gradient per mean, {}; got {:?} values, {dtype:?} weights and {} gradients",
            runs.count,
            values.dtype(),
            grad.numel(),
        )));
    }
    with_float_type!(dtype, T => slopes::<T>([values, weights, grad], &runs))
}
