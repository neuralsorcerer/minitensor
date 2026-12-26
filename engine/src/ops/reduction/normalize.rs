// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Slices of a tensor over their norms, and that quotient's gradient, each
//! rounded once: what `normalize` and `renorm` are made of.

use super::paired_impl::paired_slices;
use crate::{
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::{
            Element, Entries, Nearest, Norm, Output, count_normalized_slopes, exactly_normalized,
            extreme_normalized_slopes, lp_normalized, lp_normalized_slopes, normalized,
            normalized_slopes, order_norm,
        },
        map::{MODERATE_PAR_THRESHOLD, outputs_per_task, par_out_chunks_gated},
        norm_order::Order,
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

/// Each slice of float `tensor` along `dim` over the greater of its
/// `p`-norm, for an order `p` above zero, zero, or an infinity of either
/// sign, and `eps` -- `eps` as the dtype holds it -- each element the float
/// nearest the exact quotient; or with `capped`, each slice whose norm
/// exceeds `eps`, which is not negative, times `eps` over its norm, and any
/// other as it is. See `arithmetic::exact_sum::normalized` for the 1- and
/// the 2-norm, `exactly_normalized` for zero and the infinities -- the count
/// of entries that are not zero, the largest and the least magnitude -- and
/// `lp_normalized` for any other. With it, whether each slice was taken over
/// its norm, `tensor`'s shape with one place along `dim`. No gradient:
/// `normalize` and `renorm` give it.
pub fn normalized_slices(
    tensor: &Tensor,
    p: f64,
    dim: usize,
    eps: f64,
    capped: bool,
) -> Result<(Tensor, Tensor)> {
    let order = Order::of(p)?;
    if dim >= tensor.ndim() || (capped && (eps.is_nan() || eps < 0.0)) {
        return Err(MinitensorError::invalid_operation(format!(
            "normalized_slices takes one of the {} axes, and a cap that is a number not below \
             zero; got axis {dim} and {eps}",
            tensor.ndim()
        )));
    }
    let tensor = tensor.contiguous()?;
    let dims = tensor.shape().dims();
    let (len, inner) = (dims[dim], dims[dim + 1..].iter().product::<usize>());
    let missing = || MinitensorError::internal_error("normalized_slices: a float slice");
    let mut data =
        TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());
    // One flag a slice, empty slices included.
    let mut kept = dims.to_vec();
    kept[dim] = 1;
    let mut over = vec![false; kept.iter().product()];
    let setting = (len, inner, order, eps, capped);
    match tensor.dtype() {
        DataType::Float32 => {
            let values = tensor.data().as_f32_slice().ok_or_else(missing)?;
            let out = data.as_f32_slice_mut().ok_or_else(missing)?;
            over_norms(values, out, &mut over, setting);
        }
        DataType::Float64 => {
            let values = tensor.data().as_f64_slice().ok_or_else(missing)?;
            let out = data.as_f64_slice_mut().ok_or_else(missing)?;
            over_norms(values, out, &mut over, setting);
        }
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "normalized_slices takes a float32 or float64 tensor, got {other:?}"
            )));
        }
    }
    let over = Tensor::new(
        Arc::new(TensorData::from_vec_bool(over, tensor.device())),
        Shape::new(kept),
        DataType::Bool,
        tensor.device(),
        false,
    );
    let quotients = Tensor::new(
        Arc::new(data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        false,
    );
    Ok((quotients, over))
}

/// [`normalized_slices`] of `values` laid out `[outer, len, inner]`, along
/// the middle axis, into `out`, laid out the same, and whether each slice
/// was taken over its norm into `over`: whole slices to a task, each
/// gathered where it is not side by side.
fn over_norms<T: Element + Output>(
    values: &[T],
    out: &mut [T],
    over: &mut [bool],
    (len, inner, order, eps, capped): (usize, usize, Order, f64, bool),
) {
    if values.is_empty() || len == 0 {
        return;
    }
    let slab = len * inner;
    let slices = values.len() / len;
    let per_task = outputs_per_task(len);
    let (parts, flags) = (
        crate::parallel::Parts::of(out),
        crate::parallel::Parts::of(over),
    );
    let nearest = Nearest::of::<T>();
    // A slice over its norm: a count or a magnitude, exact in float64; of
    // another order, in float64 where it has a largest magnitude to scale by
    // and a cap in range; else as the 1- and 2-norm take it, which is the
    // same for every finite order there.
    let one = |values: &[T], out: &mut [T], scratch: &mut [Vec<f64>; 3]| {
        let [wide, quotients, scratch] = scratch;
        let taken = match order {
            Order::Taxicab | Order::Euclidean => None,
            Order::Count | Order::Power(_) | Order::Extreme(_) => {
                wide.clear();
                wide.extend(values.iter().map(|v| v.wide()));
                quotients.clear();
                quotients.resize(values.len(), 0.0);
                let floor = (eps, capped);
                if let Order::Power(p) = order {
                    lp_normalized(wide, quotients, p, floor, nearest)
                } else {
                    let norm = exact_norm(wide, order);
                    Some(exactly_normalized(wide, quotients, norm, floor, nearest))
                }
            }
        };
        let Some(taken) = taken else {
            let taxicab = order == Order::Taxicab;
            return normalized(values, out, taxicab, eps, capped, scratch);
        };
        for (slot, &value) in out.iter_mut().zip(quotients.iter()) {
            *slot = T::narrow(value);
        }
        taken
    };
    let task = |index: usize| {
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let (mut row, mut normal) = (Vec::new(), Vec::new());
        for slice in index * per_task..((index + 1) * per_task).min(slices) {
            let base = slice / inner * slab + slice % inner;
            let taken = if inner == 1 {
                // SAFETY: the slice's places are its own, inside `out`.
                let out = unsafe { std::slice::from_raw_parts_mut(parts.start().add(base), len) };
                one(&values[base..base + len], out, &mut scratch)
            } else {
                row.clear();
                row.extend((0..len).map(|k| values[base + k * inner]));
                normal.clear();
                normal.resize(len, T::narrow(0.0));
                let taken = one(&row, &mut normal, &mut scratch);
                for (k, &value) in normal.iter().enumerate() {
                    // SAFETY: as above, a place at a time.
                    unsafe { *parts.start().add(base + k * inner) = value };
                }
                taken
            };
            // SAFETY: the slice's flag is its own, inside `over`.
            unsafe { *flags.start().add(slice) = taken };
        }
    };
    let tasks = slices.div_ceil(per_task);
    // A few nanoseconds an element: worth a thread at an eighth of what a
    // plain map waits for.
    if values.len() < MODERATE_PAR_THRESHOLD {
        (0..tasks).for_each(task);
    } else {
        crate::parallel::for_each_task(tasks, &task);
    }
}

/// The norm of a slice for an order that makes it a float itself, a count of
/// the entries or one of their magnitudes.
fn exact_norm(x: &[f64], order: Order) -> f64 {
    order_norm(Entries::of(x), order, Nearest::of::<f64>())
}

/// The gradient of [`normalized_slices`]' quotients in their input `x` at an
/// incoming `grad` of its shape, each slice along `dim` taken by its flag in
/// `over`, laid out as the forward returned them: a slice taken over its
/// `p`-norm moves by `scale (g - d (x . g) / |x|) / |x|`, for `d` the norm's
/// own slopes -- its direction `x / |x|` for the 2-norm, its signs for the
/// 1-norm, `sign(x) (|x| / |x|_p)^(p - 1)` for another finite order above
/// zero, the signs of the entries of the largest or least magnitude over
/// their count, zero at any other, for an infinity, and none for zero --
/// and any other by `g / under`: `scale` one and `under` the floor for
/// `normalize`, and the cap and one for `renorm`, each as the dtype holds
/// it. A zero slice taken over its norm, with no floor, moves by NaN, as its
/// quotients are NaN.
///
/// Each slope of a slice taken over its norm is the value of the dtype
/// nearest its exact value, an exact zero `+0`: see
/// `arithmetic::exact_sum::normalized_slopes`, `extreme_normalized_slopes`,
/// `count_normalized_slopes` and `lp_normalized_slopes`. As `g - d (x . g) /
/// |x|` in the dtype it was two terms that all but cancel for an incoming
/// gradient almost along `d`. `g / under` is rounded once, and an infinite
/// incoming gradient is taken as `unbounded_slope` says, or for zero and the
/// infinities as those two say.
pub fn normalized_gradient_slices(
    x: &Tensor,
    grad: &Tensor,
    over: &Tensor,
    p: f64,
    dim: usize,
    (scale, under): (f64, f64),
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
    let setting = (len, inner, order, scale, under);
    if x.dtype() == DataType::Float32 {
        let (values, g) = (x.data().as_f32_slice(), grad.data().as_f32_slice());
        let out = data.as_f32_slice_mut().ok_or_else(missing)?;
        normalized_gradient_pairs(
            values.ok_or_else(missing)?,
            g.ok_or_else(missing)?,
            flags,
            out,
            setting,
        );
    } else {
        let (values, g) = (x.data().as_f64_slice(), grad.data().as_f64_slice());
        let out = data.as_f64_slice_mut().ok_or_else(missing)?;
        normalized_gradient_pairs(
            values.ok_or_else(missing)?,
            g.ok_or_else(missing)?,
            flags,
            out,
            setting,
        );
    }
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
    x: &[T],
    grad: &[T],
    over: &[bool],
    out: &mut [T],
    (len, inner, order, scale, under): (usize, usize, Order, f64, f64),
) {
    let (scale, under) = (T::narrow(scale).widen(), T::narrow(under).widen());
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
                let slice @ (values, flows) = (&*xs, &*gs);
                if !over[outer * inner + i] {
                    // Divided by the floor, or by one: rounded once.
                    for (slot, &value) in slope.iter_mut().zip(flows) {
                        *slot = value / under;
                    }
                } else {
                    let endless = |v: &f64| !v.is_finite();
                    match order {
                        Order::Count => {
                            let count = exact_norm(values, order);
                            count_normalized_slopes(flows, count, scale, nearest, slope);
                        }
                        Order::Extreme(_) => {
                            let (norm, scratch) = (exact_norm(values, order), &mut scratch);
                            extreme_normalized_slopes(slice, norm, scale, nearest, scratch, slope);
                        }
                        _ if scale.is_nan() || values.iter().chain(flows).any(endless) => {
                            unbounded_slope(values, flows, scale, slope);
                        }
                        // A zero slice with no floor: its quotients are zero
                        // over zero.
                        _ if values.iter().all(|&v| v == 0.0) => slope.fill(f64::NAN),
                        Order::Taxicab => {
                            let (norm, scratch) = (Norm::Taxicab, &mut scratch);
                            normalized_slopes(slice, norm, scale, nearest, scratch, slope);
                        }
                        Order::Euclidean => {
                            let (norm, scratch) = (Norm::Euclidean, &mut scratch);
                            normalized_slopes(slice, norm, scale, nearest, scratch, slope);
                        }
                        Order::Power(p) => {
                            let scratch = &mut scratch;
                            lp_normalized_slopes(slice, p, scale, nearest, scratch, slope);
                        }
                    }
                }
                for (k, &value) in slope.iter().enumerate() {
                    o[i + k * inner] = T::narrow(value);
                }
            }
        }
    });
}

/// The slopes of [`normalized_gradient_slices`] for a slice taken over its
/// norm where `x` or `g` is not finite: NaN where either holds a NaN, `x` an
/// infinity or the cap is zero, and otherwise -- `g` holding infinities --
/// each entry the sum of its row of the slope times `g` as float sums take
/// it: an infinity where the infinite entries' terms share a sign, NaN where
/// they do not or one meets a zero of the slope. For any finite order above
/// zero the slope is `-sign(x_j) sign(x_k)` times a positive number off its
/// diagonal, and positive on it while the slice holds an entry that is not
/// zero beside `x_j`.
#[inline(never)]
fn unbounded_slope(x: &[f64], g: &[f64], scale: f64, out: &mut [f64]) {
    let unknown = scale.is_nan() || scale <= 0.0;
    if unknown || x.iter().any(|v| !v.is_finite()) || g.iter().any(|v| v.is_nan()) {
        out.fill(f64::NAN);
        return;
    }
    let sign = |v: f64| i32::from(v > 0.0) - i32::from(v < 0.0);
    let nonzero = x.iter().filter(|&&v| v != 0.0).count();
    // The infinite entries of `g` by the sign of `x` times theirs: against,
    // beside a zero, along.
    let mut infinite = [0usize; 3];
    for (&v, &w) in x.iter().zip(g) {
        if w.is_infinite() {
            infinite[(sign(v) * sign(w) + 1) as usize] += 1;
        }
    }
    for ((slot, &v), &w) in out.iter_mut().zip(x).zip(g) {
        let s = sign(v);
        let mut others = infinite;
        if w.is_infinite() {
            others[(s * sign(w) + 1) as usize] -= 1;
        }
        let [against, beside, along] = others;
        // Each other infinite entry's term has the sign `-s` along `x` and
        // `s` against it, and meets a zero beside a zero of `x`.
        let mut nan = beside > 0 || (s == 0 && against + along > 0);
        let (mut up, mut down) = (
            (along > 0 && s < 0) || (against > 0 && s > 0),
            (along > 0 && s > 0) || (against > 0 && s < 0),
        );
        if w.is_infinite() {
            if nonzero > usize::from(v != 0.0) {
                up |= w > 0.0;
                down |= w < 0.0;
            } else {
                nan = true;
            }
        }
        *slot = if nan || (up && down) {
            f64::NAN
        } else if up {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
}
