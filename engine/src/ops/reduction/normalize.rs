// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Slices of a tensor over their norms, and that quotient's gradient, each
//! rounded once: what `normalize` and `renorm` are made of.

use super::{paired_impl::paired_slices, runs_impl::Runs};
use crate::{
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::{
            Element, Entries, Nearest, Output, normalized, order_normalized,
            order_normalized_slopes,
        },
        floats::{
            Numbers, float_tensor, floats_where_exact, in_dtype, nearest_for, real_dtype,
            with_float_type,
        },
        map::{
            MODERATE_PAR_THRESHOLD, outputs_per_task, par_out_chunks_gated, par_out_chunks_mapped,
        },
        norm_order::{Limit, Order},
    },
    tensor::{Tensor, TensorData},
};
use std::sync::Arc;

/// Each slice of `tensor` along `dim` over its `p`-norm, for an order `p` above
/// zero, zero, or an infinity of either sign, as `limit` has it: over a floor
/// where the norm is below that, or for a cap, which is not negative, times it
/// over the norm where the norm exceeds it, and as it is where it does not. The
/// limit is taken as the result's dtype holds it, float32 for an int32 tensor
/// and float64 for an int64 one, whose elements are taken exactly, and each
/// element is the float nearest its exact value. See
/// `arithmetic::exact_sum::normalized` for the 1- and the 2-norm of floats, and
/// `order_normalized` there for any other. With it, whether each slice was taken
/// over its norm, `tensor`'s shape with one place along `dim`. No gradient:
/// `normalize` and `renorm` give it.
pub fn normalized_slices(
    tensor: &Tensor,
    p: f64,
    dim: usize,
    limit: Limit,
) -> Result<(Tensor, Tensor)> {
    let order = Order::of(p)?;
    let refused = matches!(limit, Limit::Cap(cap) if cap.is_nan() || cap < 0.0);
    if dim >= tensor.ndim() || refused {
        return Err(MinitensorError::invalid_operation(format!(
            "normalized_slices takes one of the {} axes, and a cap that is a number not below \
             zero; got axis {dim} and {limit:?}",
            tensor.ndim()
        )));
    }
    let dtype = real_dtype("normalized_slices", tensor.dtype())?;
    let runs = Runs::over(tensor.shape(), &[dim]);
    let rows = runs.rows(&floats_where_exact(tensor, dtype)?)?;
    let (shape, device) = (rows.shape().clone(), rows.device());
    let floats = rows.dtype() == dtype;
    let (quotients, over) = if floats && matches!(order, Order::Taxicab | Order::Euclidean) {
        with_float_type!(dtype, T => {
            let (values, taxicab) = (rows.values::<T>()?, order == Order::Taxicab);
            let (quotients, over) = over_norms(&runs, |run, out: &mut [T], scratch| {
                normalized(&values[runs.span(run)], out, taxicab, limit, scratch)
            });
            Ok((Tensor::from_vec(quotients, shape, device), over))
        })?
    } else {
        let (values, nearest) = (Numbers::of(&rows)?, nearest_for(dtype));
        let (quotients, over) = over_norms(&runs, |run, out, _| {
            let slice = values.span(runs.span(run));
            order_normalized(Entries::of(&slice), out, order, limit, nearest)
        });
        (float_tensor(quotients, shape, (dtype, device))?, over)
    };
    let over = Tensor::from_vec(over, runs.output_shape(true), device);
    Ok((runs.restored(&quotients)?, over))
}

/// A value for each element of the slices `runs` are, one after another, and
/// whether each slice was taken over its norm, `one` giving both for a slice
/// by its number: whole slices to a task, each task with a scratch of its own.
/// A slice without an element has none.
fn over_norms<T: Clone + Default + Send>(
    runs: &Runs,
    one: impl Fn(usize, &mut [T], &mut Vec<f64>) -> bool + Sync,
) -> (Vec<T>, Vec<bool>) {
    let mut out = vec![T::default(); runs.count * runs.len];
    if out.is_empty() {
        return (out, vec![false; runs.count]);
    }
    let task = if out.len() < MODERATE_PAR_THRESHOLD {
        out.len()
    } else {
        outputs_per_task(runs.len) * runs.len
    };
    let over = par_out_chunks_mapped(&mut out, task, &|start, slices| {
        let mut scratch = Vec::new();
        let slices = (start / runs.len..).zip(slices.chunks_exact_mut(runs.len));
        let taken = slices.map(|(run, out)| one(run, out, &mut scratch));
        taken.collect::<Vec<_>>()
    });
    (out, over.concat())
}

/// The gradient of [`normalized_slices`]' quotients in their input `x` at an
/// incoming `grad` of its shape, each slice along `dim` taken by its flag in
/// `over`, laid out as the forward returned them. Of a slice taken over its
/// `p`-norm it is `grad` less its part along the norm's own slopes, over the
/// norm and times a cap, as `arithmetic::exact_sum::order_normalized_slopes` has
/// it; of any other `grad` over the floor, or as it is; the limit as the dtype
/// holds it. Each slope is the value of the dtype nearest its exact value, an
/// exact zero `+0`. Formed in the dtype, one of a slice over its norm was two
/// terms that all but cancel for a `grad` almost along the norm's slopes.
pub fn normalized_gradient_slices(
    x: &Tensor,
    grad: &Tensor,
    over: &Tensor,
    p: f64,
    dim: usize,
    limit: Limit,
) -> Result<Tensor> {
    let order = Order::of(p)?;
    let name = "normalized_gradient_slices";
    let ([x, grad], [len, inner], kept) = paired_slices(x, grad, dim, name)?;
    let over = over.contiguous()?;
    let flags = over.data().as_bool_slice();
    let missing =
        || MinitensorError::internal_error("normalized_gradient_slices: one flag a slice");
    let flags = flags
        .filter(|f| f.len() == kept.numel())
        .ok_or_else(missing)?;
    let mut data = TensorData::uninitialized_on_device(x.numel(), x.dtype(), x.device());
    let limit = limit.rounded(|number| in_dtype(number, x.dtype()));
    with_float_type!(x.dtype(), T => {
        let slices = (x.values::<T>()?, grad.values::<T>()?);
        let out = data.as_slice_mut::<T>().ok_or_else(missing)?;
        normalized_gradient_pairs(slices, flags, out, (len, inner), (order, limit));
        Ok(())
    })?;
    Ok(Tensor::new(
        Arc::new(data),
        x.shape().clone(),
        x.dtype(),
        x.device(),
        false,
    ))
}

/// [`normalized_gradient_slices`] of `x` and `grad` laid out
/// `[outer, len, inner]` into `out`, laid out as they are, `over` laid out
/// `[outer, inner]`.
fn normalized_gradient_pairs<T: Element + Output>(
    (x, grad): (&[T], &[T]),
    over: &[bool],
    out: &mut [T],
    (len, inner): (usize, usize),
    (order, limit): (Order, Limit),
) {
    let (scale, divisor) = (limit.scale(), limit.divisor());
    let nearest = Nearest::of::<T>();
    let block = len * inner;
    if block == 0 {
        return;
    }
    // Whole `[len, inner]` blocks to a task, enough of them to be worth one.
    let task = outputs_per_task(block) * block;
    par_out_chunks_gated(out, task, MODERATE_PAR_THRESHOLD, &|start, o| {
        let mut room = vec![0.0f64; 3 * len];
        let (xs, rest) = room.split_at_mut(len);
        let (gs, slope) = rest.split_at_mut(len);
        let mut scratch = (Vec::new(), Vec::new());
        for (j, o) in o.chunks_mut(block).enumerate() {
            let outer = start / block + j;
            let at = outer * block;
            for i in 0..inner {
                for k in 0..len {
                    xs[k] = x[at + i + k * inner].wide();
                    gs[k] = grad[at + i + k * inner].wide();
                }
                if over[outer * inner + i] {
                    let slice = (&*xs, &*gs);
                    order_normalized_slopes(slice, order, scale, nearest, &mut scratch, slope);
                } else {
                    for (slot, &g) in slope.iter_mut().zip(&*gs) {
                        *slot = g / divisor;
                    }
                }
                for (k, &value) in slope.iter().enumerate() {
                    o[i + k * inner] = T::narrow(value);
                }
            }
        }
    });
}
