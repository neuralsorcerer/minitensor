// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The cosine between slices of two tensors, the loss on it and its gradient,
//! each rounded once.

use super::core_impl::paired_slices;
use super::norm_impl::TASK;
use crate::{
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::{
            Element, Embedding, Nearest, Output, cosine, cosine_row_slopes, embedding_losses,
        },
        floats::{Floats, float_tensor, held, nearest_for},
        map::{PAR_THRESHOLD, par_out_chunks_gated},
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

/// The cosine of the angle between each pair of corresponding slices of `a`
/// and `b` along `dim`, each norm floored at `eps` -- as the dtype holds it,
/// and no floor where that is not positive -- each the float nearest the
/// exact cosine; see `arithmetic::exact_sum::cosine`. `a` and `b` share a
/// shape and a float dtype; the result drops `dim`. No gradient:
/// `cosine_similarity` gives it.
pub fn cosine_slices(a: &Tensor, b: &Tensor, dim: usize, eps: f64) -> Result<Tensor> {
    let (a, b, len, inner, kept) = paired_slices(a, b, dim, "cosine_slices")?;
    let count = kept.iter().product::<usize>();
    let missing = || MinitensorError::internal_error("cosine_slices: a float slice");
    let mut data = TensorData::uninitialized_on_device(count, a.dtype(), a.device());
    if a.dtype() == DataType::Float32 {
        let (x, y) = (a.data().as_f32_slice(), b.data().as_f32_slice());
        let out = data.as_f32_slice_mut().ok_or_else(missing)?;
        over_pairs(
            x.ok_or_else(missing)?,
            y.ok_or_else(missing)?,
            out,
            len,
            inner,
            eps,
        );
    } else {
        let (x, y) = (a.data().as_f64_slice(), b.data().as_f64_slice());
        let out = data.as_f64_slice_mut().ok_or_else(missing)?;
        over_pairs(
            x.ok_or_else(missing)?,
            y.ok_or_else(missing)?,
            out,
            len,
            inner,
            eps,
        );
    }
    Ok(Tensor::new(
        Arc::new(data),
        Shape::new(kept),
        a.dtype(),
        a.device(),
        false,
    ))
}

/// Each pair's term of `cosine_embedding_loss` along `dim` -- or for a
/// `count` their total over it, a scalar -- and the factor its cosine's
/// gradient takes in it: where its target is one, `1 - cos` and -1;
/// elsewhere `max(0, cos - margin)`, and 1 where that lies above zero
/// exactly -- zero where it does not, NaN where the cosine is. Each norm is
/// floored at `eps` as the dtype holds it, as [`cosine_slices`] floors it.
/// Each term, and a total, is the float nearest its exact value; see
/// `arithmetic::exact_sum::embedding_losses`. `a` and `b` share a shape and
/// a float dtype, and `target` has the terms', which drops `dim`.
pub(crate) fn cosine_embedding_slices(
    a: &Tensor,
    b: &Tensor,
    target: &Tensor,
    dim: usize,
    (eps, margin): (f64, f64),
    count: Option<u64>,
) -> Result<(Tensor, Vec<f64>)> {
    let (a, b, len, inner, kept) = paired_slices(a, b, dim, "cosine_embedding_slices")?;
    let pairs = kept.iter().product::<usize>();
    let target = target.contiguous()?;
    let target = Floats::of(&target)?.all();
    if target.len() != pairs {
        return Err(MinitensorError::internal_error(
            "cosine_embedding_slices: one target a pair of slices",
        ));
    }
    let (x, y) = (Floats::of(&a)?.all(), Floats::of(&b)?.all());
    let (x, y) = (rows_of(&x, (len, inner)), rows_of(&y, (len, inner)));
    let floor = held(eps, a.dtype());
    let embedding = Embedding {
        margin,
        floor: if floor > 0.0 { floor } else { 0.0 },
    };
    let nearest = nearest_for(a.dtype());
    let (values, weights) =
        embedding_losses(embedding, (&x, &y), &target, (pairs, len), count, nearest);
    let shape = if count.is_some() {
        Shape::scalar()
    } else {
        Shape::new(kept)
    };
    let terms = float_tensor(values, shape, (a.dtype(), a.device()))?;
    Ok((terms, weights))
}

/// `values` laid out `[outer, len, inner]` as the rows along `len`, one
/// after another, `[outer, inner, len]`.
fn rows_of(values: &[f64], (len, inner): (usize, usize)) -> Vec<f64> {
    if inner == 1 {
        return values.to_vec();
    }
    let mut rows = Vec::with_capacity(values.len());
    for block in values.chunks(len * inner) {
        for i in 0..inner {
            rows.extend((0..len).map(|k| block[k * inner + i]));
        }
    }
    rows
}

/// The gradient of the cosine of each pair of slices of `a` and `b` along
/// `dim` -- in `a` where `which` is 0 and in `b` where it is 1 -- times
/// `grad`, one value a pair, over `count`, laid out as the cosines are: for
/// `a` it is `F (b - (a . b / |a|^2) a) / (A B)`, `F` the incoming gradient
/// over the count and `A` and `B` the norms floored at `eps`, and `F b /
/// (A B)` where `a`'s norm is under its floor and so does not move the
/// cosine's denominator. Each is the float nearest its exact value, the
/// difference formed whole where as `b / (A B) - c a / A^2` it was two
/// terms that all but cancel for slices that lie almost along each other;
/// see `arithmetic::exact_sum::cosine_row_slopes`. The result has `a`'s
/// shape.
pub(crate) fn cosine_gradient_slices(
    a: &Tensor,
    b: &Tensor,
    (grad, count): (&[f64], u64),
    dim: usize,
    eps: f64,
    which: usize,
) -> Result<Tensor> {
    let (a, b, len, inner, kept) = paired_slices(a, b, dim, "cosine_gradient_slices")?;
    if grad.len() != kept.iter().product::<usize>() {
        return Err(MinitensorError::internal_error(
            "cosine_gradient_slices: one incoming gradient a pair of slices",
        ));
    }
    let missing = || MinitensorError::internal_error("cosine_gradient_slices: a float slice");
    let mut data = TensorData::uninitialized_on_device(a.numel(), a.dtype(), a.device());
    if a.dtype() == DataType::Float32 {
        let (x, y) = (a.data().as_f32_slice(), b.data().as_f32_slice());
        let out = data.as_f32_slice_mut().ok_or_else(missing)?;
        let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
        gradient_pairs(x, y, (grad, count), out, (len, inner), eps, which);
    } else {
        let (x, y) = (a.data().as_f64_slice(), b.data().as_f64_slice());
        let out = data.as_f64_slice_mut().ok_or_else(missing)?;
        let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
        gradient_pairs(x, y, (grad, count), out, (len, inner), eps, which);
    }
    Ok(Tensor::new(
        Arc::new(data),
        a.shape().clone(),
        a.dtype(),
        a.device(),
        false,
    ))
}

/// [`cosine_gradient_slices`] of `a` and `b` laid out `[outer, len, inner]`
/// into `out`, laid out as they are, `grad` laid out `[outer, inner]`.
fn gradient_pairs<T: Element + Output>(
    a: &[T],
    b: &[T],
    (grad, count): (&[f64], u64),
    out: &mut [T],
    (len, inner): (usize, usize),
    eps: f64,
    which: usize,
) {
    let floor = T::narrow(eps).widen();
    let floor = if floor > 0.0 { floor } else { 0.0 };
    let nearest = Nearest::of::<T>();
    let block = len * inner;
    if block == 0 {
        return;
    }
    // Whole `[len, inner]` blocks to a task, enough of them to be worth one.
    let batch = (TASK / block).max(1);
    par_out_chunks_gated(out, batch * block, PAR_THRESHOLD / 8, &|start, o| {
        let mut room = vec![0.0f64; 3 * len];
        let (x, rest) = room.split_at_mut(len);
        let (y, slope) = rest.split_at_mut(len);
        for (j, o) in o.chunks_mut(block).enumerate() {
            let outer = start / block + j;
            let at = outer * block;
            for i in 0..inner {
                let g = grad[outer * inner + i];
                for k in 0..len {
                    x[k] = a[at + i + k * inner].wide();
                    y[k] = b[at + i + k * inner].wide();
                }
                cosine_row_slopes((x, y), floor, (g, count), which, nearest, slope);
                for (k, &value) in slope.iter().enumerate() {
                    o[i + k * inner] = T::narrow(value);
                }
            }
        }
    });
}

/// [`cosine_slices`] of `a` and `b` laid out `[outer, len, inner]`, along
/// the middle axis, into `out`, laid out `[outer, inner]`: whole pairs of
/// slices to a task, each gathered where it is not side by side.
fn over_pairs<T: Element + Output>(
    a: &[T],
    b: &[T],
    out: &mut [T],
    len: usize,
    inner: usize,
    eps: f64,
) {
    if out.is_empty() {
        return;
    }
    let mut scratch = (Vec::new(), Vec::new());
    if len == 0 {
        // Empty slices, every cosine the same one.
        out.fill(cosine::<T, T>(&[], &[], eps, &mut scratch));
        return;
    }
    let slices = out.len();
    let per_task = (TASK / len).max(1);
    let parts = crate::parallel::Parts::of(out);
    let task = |index: usize| {
        let mut scratch = (Vec::new(), Vec::new());
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for slice in index * per_task..((index + 1) * per_task).min(slices) {
            let base = slice / inner * len * inner + slice % inner;
            let value = if inner == 1 {
                let span = base..base + len;
                cosine(&a[span.clone()], &b[span], eps, &mut scratch)
            } else {
                left.clear();
                left.extend((0..len).map(|k| a[base + k * inner]));
                right.clear();
                right.extend((0..len).map(|k| b[base + k * inner]));
                cosine(&left, &right, eps, &mut scratch)
            };
            // SAFETY: each slice's cosine has its own place inside `out`.
            unsafe { *parts.start().add(slice) = value };
        }
    };
    let tasks = slices.div_ceil(per_task);
    // A few nanoseconds an element: worth a thread at an eighth of what a
    // plain map waits for.
    if a.len() < crate::ops::map::PAR_THRESHOLD / 8 {
        (0..tasks).for_each(task);
    } else {
        crate::parallel::for_each_task(tasks, &task);
    }
}
