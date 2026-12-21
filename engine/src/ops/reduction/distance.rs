// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Distances between rows, each rounded once.
//!
//! A distance was the norm of the difference, and the difference was rounded
//! before the norm saw it: between rows of a hundred normal values, one
//! float64 2-distance in five and nearly half the 1-distances were not the
//! float nearest the exact one. Each 1- and 2-distance is now the float
//! nearest the exact value of the exact differences; see
//! `arithmetic::exact_sum::distance`.

use std::sync::Arc;

use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::{
        Element, Norm, Output, cosine, distance, extreme_normalized, extreme_slopes, lp_normalized,
        lp_normalized_slopes, normalized, normalized_slopes,
    },
    ops::map::{PAR_THRESHOLD, par_out_chunks_gated},
    tensor::{DataType, Shape, Tensor, TensorData},
};

/// Elements of work a task takes at least.
const TASK: usize = 1 << 14;

/// The `p`-distance, `p` 1 or 2, between each pair of corresponding rows of
/// `a` and `b` -- their last axis -- with every difference shifted by
/// `shift`, read at the operands' width. `a` and `b` share a shape and a float
/// dtype; the result drops the last axis.
pub fn row_distances(a: &Tensor, b: &Tensor, p: f64, shift: f64) -> Result<Tensor> {
    let euclidean = check(a, b, p, "row_distances")?;
    if a.shape() != b.shape() || a.ndim() == 0 {
        return Err(MinitensorError::invalid_operation(format!(
            "row_distances takes two tensors of one shape with rows, got {:?} and {:?}",
            a.shape().dims(),
            b.shape().dims()
        )));
    }
    let (a, b) = (a.contiguous()?, b.contiguous()?);
    let dims = a.shape().dims();
    let width = dims[dims.len() - 1];
    let shape = Shape::new(dims[..dims.len() - 1].to_vec());
    let rows = shape.numel();
    let data = match a.dtype() {
        DataType::Float32 => {
            let shift = f64::from(shift as f32);
            let read = TensorData::as_f32_slice;
            let out = pairs(read, &a, &b, rows, width, euclidean, shift, same_rows)?;
            TensorData::from_vec_f32(out, a.device())
        }
        _ => {
            let read = TensorData::as_f64_slice;
            let out = pairs(read, &a, &b, rows, width, euclidean, shift, same_rows)?;
            TensorData::from_vec_f64(out, a.device())
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        shape,
        a.dtype(),
        a.device(),
        false,
    ))
}

/// The gradient in `a` of each [`row_distances`] distance at `grad`, a value
/// a row of the same float dtype: each entry the float nearest `g d / |d|`
/// for the 2-distance and `g sign(d)` for the 1-distance, `d` the exact
/// shifted difference, `+0` for the sign of a zero and nothing across a row
/// of zeros; see `arithmetic::exact_sum::row_norm_slopes`. The gradient in
/// `b` is its negative.
pub fn row_distance_slopes(
    a: &Tensor,
    b: &Tensor,
    p: f64,
    shift: f64,
    grad: &Tensor,
) -> Result<Tensor> {
    let euclidean = check(a, b, p, "row_distance_slopes")?;
    let dims = a.shape().dims();
    if a.shape() != b.shape() || a.ndim() == 0 || grad.shape().dims() != &dims[..dims.len() - 1] {
        return Err(MinitensorError::invalid_operation(format!(
            "row_distance_slopes takes two tensors of one shape with rows and a gradient a row, \
             got {:?}, {:?} and {:?}",
            dims,
            b.shape().dims(),
            grad.shape().dims()
        )));
    }
    let (a, b) = (a.contiguous()?, b.contiguous()?);
    norm_slope_rows(&a, Some(&b), shift, grad, dims[dims.len() - 1], !euclidean)
}

/// The gradient in `a` of each [`cross_distances`] distance at `grad`,
/// laid out `[batch, n, m]` as they are: each entry the float nearest
/// `Σ_j g_j d_j / |d_j|` for the 2-distance and `Σ_j g_j sign(d_j)` for the
/// 1-distance, `d_j` its exact difference from row `j` of `b`, a row of `b`
/// that coincides with it adding nothing; see
/// `arithmetic::exact_sum::cross_norm_slopes`. The gradient in `b` is this
/// with the two swapped and `grad` transposed.
pub fn cross_distance_slopes(a: &Tensor, b: &Tensor, p: f64, grad: &Tensor) -> Result<Tensor> {
    let euclidean = check(a, b, p, "cross_distance_slopes")?;
    let (ad, bd, gd) = (a.shape().dims(), b.shape().dims(), grad.shape().dims());
    if ad.len() != 3
        || bd.len() != 3
        || ad[0] != bd[0]
        || ad[2] != bd[2]
        || gd != [ad[0], ad[1], bd[1]]
    {
        return Err(MinitensorError::invalid_operation(format!(
            "cross_distance_slopes takes [batch, n, d], [batch, m, d] and a gradient \
             [batch, n, m], got {ad:?}, {bd:?} and {gd:?}"
        )));
    }
    use crate::ops::arithmetic::exact_sum::{Nearest, cross_norm_slopes};
    // In float64, which holds the operands and the slopes exactly, each
    // slope rounded to the operands' dtype.
    let (dtype, layout) = (a.dtype(), (ad[1], bd[1], ad[2]));
    let nearest = if dtype == DataType::Float32 {
        Nearest::of::<f32>()
    } else {
        Nearest::of::<f64>()
    };
    let wide = |t: &Tensor| t.astype(DataType::Float64)?.contiguous();
    let (a, b, grad) = (wide(a)?, wide(b)?, wide(grad)?);
    let missing = || MinitensorError::internal_error("cross_distance_slopes: a float slice");
    let read = |t: &Tensor| {
        t.data()
            .as_f64_slice()
            .map(<[f64]>::to_vec)
            .ok_or_else(missing)
    };
    let (x, y, g) = (read(&a)?, read(&b)?, read(&grad)?);
    let slopes = cross_norm_slopes((&x, &y), &g, layout, !euclidean, nearest);
    Tensor::new(
        Arc::new(TensorData::from_vec_f64(slopes, a.device())),
        a.shape().clone(),
        DataType::Float64,
        a.device(),
        false,
    )
    .astype(dtype)
}

/// `arithmetic::exact_sum::row_norm_slopes` of the rows of contiguous float
/// `a` -- and of `b`, like it -- `len` long, at `grad`, a value a row, as a
/// tensor of `a`'s shape; `shift` as the dtype holds it.
pub(crate) fn norm_slope_rows(
    a: &Tensor,
    b: Option<&Tensor>,
    shift: f64,
    grad: &Tensor,
    len: usize,
    taxicab: bool,
) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::row_norm_slopes;
    let missing = || MinitensorError::internal_error("norm slopes: a float slice");
    let grad = grad.astype(a.dtype())?.contiguous()?;
    let data = match a.dtype() {
        DataType::Float32 => {
            let read = TensorData::as_f32_slice;
            let x = read(a.data()).ok_or_else(missing)?;
            let y = b.map(|b| read(b.data()).ok_or_else(missing)).transpose()?;
            let g = read(grad.data()).ok_or_else(missing)?;
            let shift = f64::from(shift as f32);
            let slopes = row_norm_slopes::<f32, f32>((x, y), shift, g, len, taxicab);
            TensorData::from_vec_f32(slopes, a.device())
        }
        _ => {
            let read = TensorData::as_f64_slice;
            let x = read(a.data()).ok_or_else(missing)?;
            let y = b.map(|b| read(b.data()).ok_or_else(missing)).transpose()?;
            let g = read(grad.data()).ok_or_else(missing)?;
            let slopes = row_norm_slopes::<f64, f64>((x, y), shift, g, len, taxicab);
            TensorData::from_vec_f64(slopes, a.device())
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        a.shape().clone(),
        a.dtype(),
        a.device(),
        false,
    ))
}

/// Every `p`-distance, `p` 1 or 2, between the rows of `a`, laid out
/// `[batch, n, d]`, and the rows of `b`, `[batch, m, d]`, of one float dtype:
/// `[batch, n, m]`.
pub fn cross_distances(a: &Tensor, b: &Tensor, p: f64) -> Result<Tensor> {
    let euclidean = check(a, b, p, "cross_distances")?;
    let (ad, bd) = (a.shape().dims(), b.shape().dims());
    if ad.len() != 3 || bd.len() != 3 || ad[0] != bd[0] || ad[2] != bd[2] {
        return Err(MinitensorError::invalid_operation(format!(
            "cross_distances takes [batch, n, d] and [batch, m, d], got {ad:?} and {bd:?}"
        )));
    }
    let (batch, n, m, width) = (ad[0], ad[1], bd[1], ad[2]);
    let (a, b) = (a.contiguous()?, b.contiguous()?);
    let shape = Shape::new(vec![batch, n, m]);
    // Output `(k, i, j)` pairs row `k · n + i` of `a` with row `k · m + j`
    // of `b`; the indices are found once a block and then counted on.
    let rows = move |start: usize| {
        let (k, rest) = (start / (n * m).max(1), start % (n * m).max(1));
        let (mut i, mut j) = (k * n + rest / m.max(1), rest % m.max(1));
        let mut k = k;
        std::iter::from_fn(move || {
            let pair = (i, k * m + j);
            j += 1;
            if j == m {
                j = 0;
                i += 1;
                if i == (k + 1) * n {
                    k += 1;
                }
            }
            Some(pair)
        })
    };
    let data = match a.dtype() {
        DataType::Float32 => {
            let read = TensorData::as_f32_slice;
            let out = pairs(read, &a, &b, batch * n * m, width, euclidean, 0.0, rows)?;
            TensorData::from_vec_f32(out, a.device())
        }
        _ => {
            let read = TensorData::as_f64_slice;
            let out = pairs(read, &a, &b, batch * n * m, width, euclidean, 0.0, rows)?;
            TensorData::from_vec_f64(out, a.device())
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        shape,
        a.dtype(),
        a.device(),
        false,
    ))
}

/// Each slice of float `tensor` along `dim` over the greater of its
/// `p`-norm, for an order `p` above zero, zero, or an infinity of either
/// sign, and `eps` -- `eps` as the dtype holds it -- each element the float
/// nearest the exact quotient; or with `capped`, each slice whose norm
/// exceeds `eps`, which is not negative, times `eps` over its norm, and any
/// other as it is. See `arithmetic::exact_sum::normalized` for the 1- and
/// the 2-norm, `extreme_normalized` for zero and the infinities -- the count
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
    if !(p >= 0.0 || p == f64::NEG_INFINITY) {
        return Err(MinitensorError::invalid_operation(format!(
            "normalized_slices takes an order above zero, zero or an infinity, got {p}"
        )));
    }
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
    let setting = (len, inner, p, eps, capped);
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
    (len, inner, p, eps, capped): (usize, usize, f64, f64, bool),
) {
    if values.is_empty() || len == 0 {
        return;
    }
    let slab = len * inner;
    let slices = values.len() / len;
    let per_task = (TASK / len).max(1);
    let (parts, flags) = (
        crate::parallel::Parts::of(out),
        crate::parallel::Parts::of(over),
    );
    // A slice over its norm: of zero or an infinity, in float64; of another
    // order, in float64 where it has a largest magnitude to scale by and a
    // cap in range; else as the 1- and 2-norm take it, which is the same for
    // every finite order there.
    let one = |values: &[T], out: &mut [T], (scratch, wide): &mut (Vec<f64>, Vec<f64>)| {
        if p != 1.0 && p != 2.0 {
            wide.clear();
            wide.extend(values.iter().map(|v| v.wide()));
            if p == 0.0 || p.is_infinite() {
                return extreme_normalized(wide, out, p, eps, capped);
            }
            if let Some(taken) = lp_normalized(wide, out, p, eps, capped) {
                return taken;
            }
        }
        normalized(values, out, p == 1.0, eps, capped, scratch)
    };
    let task = |index: usize| {
        let (mut scratch, mut row, mut normal) = (Default::default(), Vec::new(), Vec::new());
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
    if values.len() < crate::ops::map::PAR_THRESHOLD / 8 {
        (0..tasks).for_each(task);
    } else {
        crate::parallel::for_each_task(tasks, &task);
    }
}

/// The cosine of the angle between each pair of corresponding slices of `a`
/// and `b` along `dim`, each norm floored at `eps` -- as the dtype holds it,
/// and no floor where that is not positive -- each the float nearest the
/// exact cosine; see `arithmetic::exact_sum::cosine`. `a` and `b` share a
/// shape and a float dtype; the result drops `dim`. No gradient:
/// `cosine_similarity` gives it.
pub fn cosine_slices(a: &Tensor, b: &Tensor, dim: usize, eps: f64) -> Result<Tensor> {
    let (a, b, len, inner, kept) = cosine_operands(a, b, dim, "cosine_slices")?;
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
    use crate::ops::arithmetic::exact_sum::{Embedding, Nearest, embedding_losses};
    let (a, b, len, inner, kept) = cosine_operands(a, b, dim, "cosine_embedding_slices")?;
    let pairs = kept.iter().product::<usize>();
    let missing = || MinitensorError::internal_error("cosine_embedding_slices: a float slice");
    let target = target.contiguous()?;
    let target = wide_slice(&target).ok_or_else(missing)?;
    if target.len() != pairs {
        return Err(missing());
    }
    let (x, y) = (
        wide_slice(&a).ok_or_else(missing)?,
        wide_slice(&b).ok_or_else(missing)?,
    );
    let (x, y) = (rows_of(&x, (len, inner)), rows_of(&y, (len, inner)));
    let float32 = a.dtype() == DataType::Float32;
    let floor = if float32 { f64::from(eps as f32) } else { eps };
    let embedding = Embedding {
        margin,
        floor: if floor > 0.0 { floor } else { 0.0 },
    };
    let nearest = if float32 {
        Nearest::of::<f32>()
    } else {
        Nearest::of::<f64>()
    };
    let (values, weights) =
        embedding_losses(embedding, (&x, &y), &target, (pairs, len), count, nearest);
    let shape = if count.is_some() {
        Shape::scalar()
    } else {
        Shape::new(kept)
    };
    let data = if float32 {
        TensorData::from_vec::<f32>(
            values.iter().map(|&v| v as f32).collect(),
            a.dtype(),
            a.device(),
        )
    } else {
        TensorData::from_vec::<f64>(values, a.dtype(), a.device())
    };
    let terms = Tensor::new(Arc::new(data), shape, a.dtype(), a.device(), false);
    Ok((terms, weights))
}

/// A float tensor's values, contiguous, in float64.
fn wide_slice(tensor: &Tensor) -> Option<Vec<f64>> {
    match tensor.dtype() {
        DataType::Float32 => (tensor.data().as_f32_slice())
            .map(|values| values.iter().map(|&v| f64::from(v)).collect()),
        _ => tensor.data().as_f64_slice().map(<[f64]>::to_vec),
    }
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
    let (a, b, len, inner, kept) = cosine_operands(a, b, dim, "cosine_gradient_slices")?;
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
/// `arithmetic::exact_sum::normalized_slopes`, `extreme_slopes` and
/// `lp_normalized_slopes`. As `g - d (x . g) / |x|` in the dtype it was two
/// terms that all but cancel for an incoming gradient almost along `d`. `g /
/// under` is rounded once, and an infinite incoming gradient is taken as
/// `unbounded_slope` says, or for zero and the infinities as
/// `extreme_slopes` says.
pub fn normalized_gradient_slices(
    x: &Tensor,
    grad: &Tensor,
    over: &Tensor,
    p: f64,
    dim: usize,
    (scale, under): (f64, f64),
) -> Result<Tensor> {
    if !(p >= 0.0 || p == f64::NEG_INFINITY) {
        return Err(MinitensorError::invalid_operation(format!(
            "normalized_gradient_slices takes an order above zero, zero or an infinity, got {p}"
        )));
    }
    let (x, grad, len, inner, kept) = cosine_operands(x, grad, dim, "normalized_gradient_slices")?;
    let over = over.contiguous()?;
    let flags = over.data().as_bool_slice();
    let missing =
        || MinitensorError::internal_error("normalized_gradient_slices: one flag a slice");
    let flags = flags
        .filter(|f| f.len() == kept.iter().product::<usize>())
        .ok_or_else(missing)?;
    let mut data = TensorData::uninitialized_on_device(x.numel(), x.dtype(), x.device());
    let setting = (len, inner, p, scale, under);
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
    (len, inner, p, scale, under): (usize, usize, f64, f64, f64),
) {
    let (scale, under) = (T::narrow(scale).widen(), T::narrow(under).widen());
    let block = len * inner;
    if block == 0 {
        return;
    }
    // Whole `[len, inner]` blocks to a task, enough of them to be worth one.
    let batch = (TASK / block).max(1);
    par_out_chunks_gated(out, batch * block, PAR_THRESHOLD / 8, &|start, o| {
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
                let slice = (&*xs, &*gs);
                if !over[outer * inner + i] {
                    // Divided by the floor, or by one: rounded once.
                    for (slot, &value) in slope.iter_mut().zip(slice.1) {
                        *slot = value / under;
                    }
                } else if p == 0.0 || p.is_infinite() {
                    extreme_slopes::<T>(slice, p, scale, &mut scratch, slope);
                } else if scale.is_nan() || slice.0.iter().chain(slice.1).any(|v| !v.is_finite()) {
                    unbounded_slope(slice.0, slice.1, scale, slope);
                } else if slice.0.iter().all(|&v| v == 0.0) {
                    // A zero slice with no floor: its quotients are zero over zero.
                    slope.fill(f64::NAN);
                } else if p == 1.0 || p == 2.0 {
                    let norm = if p == 1.0 {
                        Norm::Taxicab
                    } else {
                        Norm::Euclidean
                    };
                    normalized_slopes::<T>(slice, norm, scale, &mut scratch, slope);
                } else {
                    lp_normalized_slopes::<T>(slice, p, scale, &mut scratch, slope);
                }
                for (k, &value) in slope.iter().enumerate() {
                    o[i + k * inner] = T::narrow(value);
                }
            }
        }
    });
}

/// The slopes of [`normalized_gradient_slices`] for a slice taken over its
/// norm where `x` or `g` is not finite: NaN where either holds a NaN, `x` an infinity or the cap is
/// zero, and otherwise -- `g` holding infinities -- each entry the sum of its
/// row of the slope times `g` as float sums take it: an infinity where the
/// infinite entries' terms share a sign, NaN where they do not or one meets
/// a zero of the slope. For either norm the slope is `-sign(x_j) sign(x_k)`
/// times a positive number off its diagonal, and positive on it while the
/// slice holds an entry that is not zero beside `x_j`.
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

/// Two tensors of one shape and float dtype made contiguous, and the
/// length of `dim`, the extent after it and the shape without it.
fn cosine_operands(
    a: &Tensor,
    b: &Tensor,
    dim: usize,
    name: &str,
) -> Result<(Tensor, Tensor, usize, usize, Vec<usize>)> {
    check(a, b, 2.0, name)?;
    if a.shape() != b.shape() || dim >= a.ndim() {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} takes two tensors of one shape and an axis of it, got {:?}, {:?} and \
             axis {dim}",
            a.shape().dims(),
            b.shape().dims()
        )));
    }
    let (a, b) = (a.contiguous()?, b.contiguous()?);
    let dims = a.shape().dims();
    let (len, inner) = (dims[dim], dims[dim + 1..].iter().product::<usize>());
    let mut kept = dims.to_vec();
    kept.remove(dim);
    Ok((a, b, len, inner, kept))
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
    use crate::ops::arithmetic::exact_sum::{Nearest, cosine_row_slopes};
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

/// Whether `p` asks for the 2-distance, after checking the operands are two
/// tensors of one float dtype and `p` is 1 or 2.
fn check(a: &Tensor, b: &Tensor, p: f64, name: &str) -> Result<bool> {
    if a.dtype() != b.dtype() || !matches!(a.dtype(), DataType::Float32 | DataType::Float64) {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} takes two float32 or two float64 tensors, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        )));
    }
    if a.device() != b.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", a.device()),
            format!("{:?}", b.device()),
        ));
    }
    match p {
        1.0 => Ok(false),
        2.0 => Ok(true),
        _ => Err(MinitensorError::invalid_operation(format!(
            "{name} takes p = 1 or p = 2, got {p}"
        ))),
    }
}

/// The rows `row_distances` pairs from output `start` on: each with itself.
fn same_rows(start: usize) -> impl Iterator<Item = (usize, usize)> {
    (start..).map(|row| (row, row))
}

/// `count` distances, the `index`-th between the rows of `a` and `b` that
/// `rows(start)` names in turn from `start` on, each `width` long and read
/// by `read`, a block of them to a task.
#[allow(clippy::too_many_arguments)]
fn pairs<T: Element + Output, R: Iterator<Item = (usize, usize)>>(
    read: fn(&TensorData) -> Option<&[T]>,
    a: &Tensor,
    b: &Tensor,
    count: usize,
    width: usize,
    euclidean: bool,
    shift: f64,
    rows: impl Fn(usize) -> R + Sync,
) -> Result<Vec<T>> {
    let missing = || MinitensorError::internal_error("a distance operand without its float slice");
    let (x, y) = (
        read(a.data()).ok_or_else(missing)?,
        read(b.data()).ok_or_else(missing)?,
    );
    let mut out = vec![T::narrow(0.0); count];
    let per_task = (TASK / width.max(1)).max(1);
    crate::ops::map::par_out_chunks(&mut out, per_task, &|start, block| {
        for (slot, (i, j)) in block.iter_mut().zip(rows(start)) {
            let (row_x, row_y) = (&x[i * width..][..width], &y[j * width..][..width]);
            *slot = distance(row_x, row_y, euclidean, shift);
        }
    });
    Ok(out)
}
