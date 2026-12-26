// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Products of slices and running products: of floats the exact ones, rounded
//! once, and of integers and booleans in int64, where they wrap.

use super::{
    core_impl::reduced_axes,
    runs_impl::{HEAVY_TASK, Runs},
    scan_impl::{scanned, whole_scan},
    whole_impl::WholeFold,
};
use crate::{
    autograd::{CumprodBackward, ProdBackward, manual_backward_needed, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_product::{
                axis_products, products_of_others as slopes_of, running_product_slopes,
                running_products,
            },
            exact_sum::{Element, Output},
        },
        floats::with_float_type,
        map::{items_per_task, par_out_chunks},
        simd::{simd_prod_i32_to_i64, simd_prod_i64},
        util::{accumulating_dtype, check_dim, normalize_dim},
    },
    tensor::{Shape, Tensor},
};
use std::sync::Arc;

/// The product of `tensor` over `dim`, over every axis for `None`: a float's
/// is the float nearest the exact product, an integer's an int64 whose
/// multiplications wrap, and a boolean's one where all of them are true.
///
/// The gradient at an element is the output's times the product of the
/// others in its slice.
pub fn prod(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    if dim.as_ref().is_some_and(Vec::is_empty) {
        // Over no axis each element is its own product, a float tensor
        // itself.
        return tensor.astype(accumulating_dtype(tensor.dtype()));
    }
    let axes = reduced_axes(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    if !tensor.dtype().is_float() {
        return WholeProduct::over(tensor, &runs, keepdim);
    }
    let shape = runs.output_shape(keepdim);
    let value = with_float_type!(tensor.dtype(), T => exact_products::<T>(tensor, &runs, shape))?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(value);
    }
    let grad_fn = Arc::new(ProdBackward {
        input: tensor.detach(),
        input_id: tensor.id(),
        dims: axes.into_vec(),
    });
    with_grad_fn(value.requires_grad_(true), grad_fn)
}

struct WholeProduct;

impl WholeFold for WholeProduct {
    const OF_NONE: i64 = 1;
    #[inline(always)]
    fn of_two(total: i64, other: i64) -> i64 {
        total.wrapping_mul(other)
    }
    fn of_int32(run: &[i32]) -> i64 {
        simd_prod_i32_to_i64(run)
    }
    fn of_int64(run: &[i64]) -> i64 {
        simd_prod_i64(run)
    }
    fn of_bool(run: &[bool]) -> i64 {
        i64::from(!run.contains(&false))
    }
}

/// The product of each of `runs` of a float `tensor`, the exact one rounded
/// once, in `shape`; no gradient.
fn exact_products<T: Element + Output>(
    tensor: &Tensor,
    runs: &Runs,
    shape: Shape,
) -> Result<Tensor> {
    let (values, after) = runs.columns(tensor)?;
    let mut out = vec![T::narrow(1.0); runs.count];
    axis_products(values.values::<T>()?, &mut out, runs.len, after);
    Ok(Tensor::from_vec(out, shape, tensor.device()))
}

/// For every element of float `tensor`, the product of the others in its
/// slice over `dims` times that slice's value of `grad` -- `prod`'s gradient
/// with respect to it -- each the float nearest the exact product; see
/// `exact_product::products_of_others`, which takes `grad` as one more
/// factor. The product of the others, rounded, times `grad` rounded twice: a
/// quarter of float32's slopes were an ulp off.
pub(crate) fn products_of_others(tensor: &Tensor, dims: &[usize], grad: &Tensor) -> Result<Tensor> {
    /// The slopes of each run of `tensor` at its own value of `grad`.
    fn slopes<T: Element + Output + Default>(
        tensor: &Tensor,
        runs: &Runs,
        grad: &Tensor,
    ) -> Result<Tensor> {
        let rows = runs.rows(tensor)?;
        let grad = grad.astype(T::DTYPE)?.contiguous()?;
        let (values, flows) = (rows.values::<T>()?, grad.values::<T>()?);
        type Scratch<T> = (Vec<T>, Vec<T>);
        let write = |run: usize, out: &mut [T], (factors, slopes): &mut Scratch<T>| {
            factors.clear();
            factors.extend_from_slice(&values[runs.span(run)]);
            factors.push(flows[run]);
            slopes.resize(factors.len(), T::default());
            slopes_of::<T, T>(factors, slopes);
            out.copy_from_slice(&slopes[..out.len()]);
        };
        runs.fill(HEAVY_TASK, tensor.device(), write)
    }
    let runs = Runs::over(tensor.shape(), dims);
    with_float_type!(tensor.dtype(), T => slopes::<T>(tensor, &runs, grad))
}

/// The running products of `tensor` along `dim`: a float's each the float
/// nearest the exact product of the values so far, and an integer's or a
/// boolean's in int64.
pub fn cumprod(tensor: &Tensor, dim: isize) -> Result<Tensor> {
    let axis = normalize_dim(dim, tensor.ndim())?;
    if !tensor.dtype().is_float() {
        return whole_scan(tensor, axis, i64::wrapping_mul);
    }
    let value = with_float_type!(tensor.dtype(), T => {
        scanned::<T>(tensor, axis, |values, products, [len, inner]| {
            running_products(values, products, len, inner);
        })
    })?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(value);
    }
    let grad_fn = Arc::new(CumprodBackward {
        input_id: tensor.id(),
        input: tensor.detach(),
        dim: axis,
    });
    with_grad_fn(value.requires_grad_(true), grad_fn)
}

/// The gradient of `cumprod` along `dim`: each element's slope, the value
/// nearest `Σ_{k ≥ i} g[k] · Π_{j ≤ k, j ≠ i} x[j]` along its run for input
/// `x` and the output's gradient `g`; see
/// `arithmetic::exact_product::running_product_slopes`.
pub fn cumprod_backward(input: &Tensor, grad: &Tensor, dim: usize) -> Result<Tensor> {
    /// The slopes of each run of `input` at the gradients in `grad`.
    fn slopes<T: Element + Output>(input: &Tensor, runs: &Runs, grad: &Tensor) -> Result<Tensor> {
        let rows = runs.rows(input)?;
        let flows = runs.rows(&grad.astype(T::DTYPE)?)?;
        let (x, g) = (rows.values::<T>()?, flows.values::<T>()?);
        let mut out = vec![T::narrow(0.0); x.len()];
        // The runs of a task share the kernel's scratch.
        let task = items_per_task(HEAVY_TASK, runs.len) * runs.len;
        par_out_chunks(&mut out, task, &|start, block| {
            let span = start..start + block.len();
            running_product_slopes::<T, T>(&x[span.clone()], &g[span], runs.len, block)
        });
        runs.restored(&Tensor::from_vec(out, rows.shape().clone(), rows.device()))
    }
    check_dim(dim, input.ndim())?;
    if !input.dtype().is_float() {
        return Err(MinitensorError::invalid_operation(
            "Cumprod backward only supported for floating point tensors",
        ));
    }
    let runs = Runs::over(input.shape(), &[dim]);
    with_float_type!(input.dtype(), T => slopes::<T>(input, &runs, grad))
}
