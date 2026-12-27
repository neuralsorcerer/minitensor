// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Running reductions: sums, the greatest or the least so far with its place,
//! and log-sum-exps, by which probabilities are added up along a long axis
//! without leaving the range. Running products are with the products.
//!
//! Each is a recurrence, a step taking what the last one left, down the rows
//! of a slab for every column of it at once.
//!
//! ## Why `logcumsumexp` is not `cumsum` of `exp`
//!
//! That is what it means, and it is unusable. `exp` of a log-probability
//! underflows to zero after a few hundred steps, so the running total stops
//! moving and the answer becomes `-inf` for every position past that. Carrying
//! the running total beside its largest value -- as `Σ exp(x - max)`, a pair of
//! floats, see `exact_sum::running_log_sums` -- keeps every step representable,
//! which is the whole point of the operation existing separately.

use super::{
    greatest_impl::{Extremum, Ordered},
    runs_impl::{HEAVY_TASK, Runs, slabs_of},
};
use crate::{
    autograd::{CumsumBackward, LogcumsumexpBackward, manual_backward_needed, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_product::{NAN_KIND, kind_of, kind_times, sum_of_kinds},
            exact_sum::{
                Element, Output, Prefixes, running_log_sums, running_slopes, running_sums,
            },
        },
        floats::{Numbers, real_dtype, takes_numbers, with_float_type},
        map::{items_per_task, outputs_per_task, par_out_chunks},
        shape_ops::with_gathered_grad,
        util::{check_dim, normalize_dim},
    },
    tensor::{DataType, Tensor, TensorElement},
};
use std::sync::Arc;

/// A tensor of what `scan` makes of the elements of `tensor`, which are `T`s,
/// along `axis`, given room for as many and the layout of its slabs.
pub(super) fn scanned<T: TensorElement + Default>(
    tensor: &Tensor,
    axis: usize,
    scan: impl FnOnce(&[T], &mut [T], [usize; 2]),
) -> Result<Tensor> {
    let mut out = vec![T::default(); tensor.numel()];
    scan(tensor.values()?, &mut out, slabs_of(tensor, axis));
    Ok(Tensor::from_vec(
        out,
        tensor.shape().clone(),
        tensor.device(),
    ))
}

/// The running sums of `tensor` along `dim`: a float's each the float nearest
/// the exact sum of the values so far, and an integer's or a boolean's in
/// int64.
pub fn cumsum(tensor: &Tensor, dim: isize) -> Result<Tensor> {
    let axis = normalize_dim(dim, tensor.ndim())?;
    if !tensor.dtype().is_float() {
        return whole_scan(tensor, axis, i64::wrapping_add);
    }
    let value = exact_running_sums(tensor, axis, false)?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(value);
    }
    let grad_fn = Arc::new(CumsumBackward {
        input_id: tensor.id(),
        dim: axis,
    });
    with_grad_fn(value.requires_grad_(true), grad_fn)
}

/// The gradient of `cumsum` along `dim`: the running sums of the output's,
/// `grad`, from the end.
pub fn cumsum_backward(grad: &Tensor, dim: usize) -> Result<Tensor> {
    check_dim(dim, grad.ndim())?;
    if !grad.dtype().is_float() {
        return Err(MinitensorError::invalid_operation(
            "Cumsum backward only supported for floating point tensors",
        ));
    }
    exact_running_sums(grad, dim, true)
}

/// The running sums of a float `tensor` along `axis`, from its end where
/// `reverse`, each the float nearest the exact one; see
/// `arithmetic::exact_sum::running_sums`. A running total rounded at every
/// step drifts from the exact one, and a float32 one carried in float64 is
/// rounded again on the way back.
fn exact_running_sums(tensor: &Tensor, axis: usize, reverse: bool) -> Result<Tensor> {
    with_float_type!(tensor.dtype(), T => {
        scanned::<T>(tensor, axis, |values, sums, [len, inner]| {
            running_sums(sums, values, len, inner, reverse);
        })
    })
}

/// The running totals, by `combine`, of an integer or a boolean `tensor` along
/// `axis`, in int64, where its sums and products wrap.
pub(super) fn whole_scan(
    tensor: &Tensor,
    axis: usize,
    combine: impl Fn(i64, i64) -> i64 + Copy + Send + Sync,
) -> Result<Tensor> {
    let layout = slabs_of(tensor, axis);
    let totals = match tensor.dtype() {
        DataType::Int32 => scan_whole::<i32>(tensor.values()?, layout, combine),
        DataType::Int64 => scan_whole::<i64>(tensor.values()?, layout, combine),
        DataType::Bool => scan_whole::<bool>(tensor.values()?, layout, combine),
        dtype @ (DataType::Float32 | DataType::Float64) => {
            return Err(MinitensorError::internal_error(format!(
                "a scan in int64 of a tensor of {dtype}"
            )));
        }
    };
    Ok(Tensor::from_vec(
        totals,
        tensor.shape().clone(),
        tensor.device(),
    ))
}

/// The running totals of `input`, slabs of `len` rows of `inner` elements,
/// down the rows of each slab, whole slabs to a task.
///
/// Along the last axis a slab is one running total, kept in a register;
/// otherwise each step takes a row of `inner` elements into the row before.
fn scan_whole<I: Copy + Send + Sync + Into<i64>>(
    input: &[I],
    [len, inner]: [usize; 2],
    combine: impl Fn(i64, i64) -> i64 + Copy + Send + Sync,
) -> Vec<i64> {
    let mut out = vec![0; input.len()];
    let slab = len * inner;
    par_out_chunks(&mut out, outputs_per_task(slab) * slab, &|start, totals| {
        let slabs = input[start..][..totals.len()].chunks_exact(slab);
        for (slab, totals) in slabs.zip(totals.chunks_exact_mut(slab)) {
            if inner == 1 {
                let mut total = slab[0].into();
                totals[0] = total;
                for (slot, &value) in totals[1..].iter_mut().zip(&slab[1..]) {
                    total = combine(total, value.into());
                    *slot = total;
                }
                continue;
            }
            for (slot, &value) in totals.iter_mut().zip(&slab[..inner]) {
                *slot = value.into();
            }
            for step in 1..len {
                let (before, row) = totals[(step - 1) * inner..][..2 * inner].split_at_mut(inner);
                let values = &slab[step * inner..][..inner];
                for ((slot, &total), &value) in row.iter_mut().zip(&*before).zip(values) {
                    *slot = combine(total, value.into());
                }
            }
        }
    });
    out
}

/// The extremum `sought` of the elements up to each of `tensor`'s along `dim`,
/// and its place: the element there, to which its gradient goes. An error of
/// `name`'s for booleans.
fn cumextreme(
    tensor: &Tensor,
    dim: isize,
    sought: Extremum,
    name: &str,
) -> Result<(Tensor, Tensor)> {
    fn running<T: Ordered>(
        tensor: &Tensor,
        layout: [usize; 2],
        sought: Extremum,
    ) -> Result<(Tensor, Tensor)> {
        let (values, places) = sought.running(tensor.values::<T>()?, layout);
        let (shape, device) = (tensor.shape(), tensor.device());
        Ok((
            Tensor::from_vec(values, shape.clone(), device),
            Tensor::from_vec(places, shape.clone(), device),
        ))
    }
    let layout = slabs_of(tensor, normalize_dim(dim, tensor.ndim())?);
    let (values, places) = match tensor.dtype() {
        DataType::Float32 => running::<f32>(tensor, layout, sought),
        DataType::Float64 => running::<f64>(tensor, layout, sought),
        DataType::Int32 => running::<i32>(tensor, layout, sought),
        DataType::Int64 => running::<i64>(tensor, layout, sought),
        DataType::Bool => Err(takes_numbers(name)),
    }?;
    let values = with_gathered_grad(values, tensor, layout, places.values()?)?;
    Ok((values, places))
}

/// The largest element so far along `dim`, and the place of each: the first
/// where several are equal, and a NaN from the first of them on, as for `max`
/// of the elements up to there. A boolean is refused. The gradient goes to the
/// elements named.
pub fn cummax(tensor: &Tensor, dim: isize) -> Result<(Tensor, Tensor)> {
    cumextreme(tensor, dim, Extremum::MAX, "cummax")
}

/// The smallest element so far along `dim`, and the place of each. See
/// [`cummax`].
pub fn cummin(tensor: &Tensor, dim: isize) -> Result<(Tensor, Tensor)> {
    cumextreme(tensor, dim, Extremum::MIN, "cummin")
}

/// `log(sum(exp(x)))` accumulated along `dim`: the running total of
/// probabilities held as logarithms, each the float nearest the exact one; see
/// `exact_sum::running_log_sums`. Integers are the real numbers they are, the
/// result float32 for an int32 tensor and float64 for an int64 one, and a
/// boolean is refused.
///
/// Folding each value into the rounded running value, as `log_add_exp` does,
/// put a rounding into every step that every later one kept: of a thousand
/// float64 prefixes most were an ulp or more out, and of a hundred thousand
/// some a hundred, where the float32 nearest a prefix could be missed too.
pub fn logcumsumexp(tensor: &Tensor, dim: isize) -> Result<Tensor> {
    let axis = normalize_dim(dim, tensor.ndim())?;
    let dtype = real_dtype("logcumsumexp", tensor.dtype())?;
    let entries = Numbers::of(tensor)?;
    let [len, inner] = slabs_of(tensor, axis);
    let slab = (len * inner).max(1);
    let task = items_per_task(HEAVY_TASK, slab) * slab;
    let result = with_float_type!(dtype, T => {
        let mut out = vec![T::default(); tensor.numel()];
        par_out_chunks(&mut out, task, &|start, chunk| {
            for (first, prefixes) in (start..).step_by(slab).zip(chunk.chunks_mut(slab)) {
                running_log_sums(prefixes, &|at| entries.at(first + at), inner);
            }
        });
        Ok(Tensor::from_vec(out, tensor.shape().clone(), tensor.device()))
    })?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(result);
    }
    let grad_fn = Arc::new(LogcumsumexpBackward {
        input_id: tensor.id(),
        input: tensor.detach(),
        dim: axis,
    });
    with_grad_fn(result.requires_grad_(true), grad_fn)
}

/// The gradient of [`logcumsumexp`]: `x[i]`'s slope `Σ_{k ≥ i} g[k] s_k(i)`,
/// for `g` the output's gradient and `s_k` the softmax of the prefix to `k`
/// -- the slope `logsumexp` gives each of a slice's entries -- the float
/// nearest it; see [`run_slopes`].
///
/// It was `exp(x[i] + log(Σ_{k ≥ i} g[k] exp(-y[k])))`, the sums run as
/// logarithms over the rounded outputs, positive and negative `g` apart and
/// taken from each other at the end: every step's rounding went into the
/// exponent, float64 slopes were tens to thousands of ulps out, and where the
/// two parts cancelled a float32 slope thousands.
pub(crate) fn logcumsumexp_backward(input: &Tensor, grad: &Tensor, dim: usize) -> Result<Tensor> {
    fn slopes<T: Element + Output + Default>(
        x: &Tensor,
        g: &Tensor,
        runs: &Runs,
    ) -> Result<Tensor> {
        let device = x.device();
        let (x, g) = (x.values::<T>()?, g.values::<T>()?);
        runs.fill(HEAVY_TASK, device, |run, out: &mut [T], prefixes| {
            run_slopes(&x[runs.span(run)], &g[runs.span(run)], out, prefixes);
        })
    }
    let runs = Runs::over(input.shape(), &[dim]);
    let (x, g) = (runs.rows(input)?, runs.rows(&grad.astype(input.dtype())?)?);
    with_float_type!(input.dtype(), T => slopes::<T>(&x, &g, &runs))
}

/// The kind of the slope a prefix whose largest entry is `top` gives an entry
/// finite, `-inf` and `+inf` (see `exact_product::kind_of`): softmax's -- a
/// NaN prefix NaN for each, an infinite one a positive share to each `+inf`
/// and nothing to the rest, and a finite one a positive share to each finite
/// entry; entries no prefix of that kind holds are given nothing.
fn slope_kinds(top: f64) -> [u8; 3] {
    if top.is_nan() {
        [NAN_KIND; 3]
    } else if top == f64::INFINITY {
        [0, 0, 2]
    } else if top == f64::NEG_INFINITY {
        [0; 3]
    } else {
        [2, 0, 0]
    }
}

/// The slopes of the entries `x` of one run against `g`, into `out`: of the
/// finite ones those `exact_sum::running_slopes` gives over the prefixes
/// before the first `+inf`; and of the infinite ones those of as many zeros,
/// which share each prefix equally as they do. The kinds of the terms,
/// gathered for each kind of entry, settle every slope that holds a NaN, an
/// infinity or only zeros, as those of the `-inf` do that the kernel leaves.
fn run_slopes<T: Element + Output>(x: &[T], g: &[T], out: &mut [T], prefixes: &mut Prefixes) {
    let x = |at: usize| x[at].wide();
    let len = out.len();
    let first = |is: &dyn Fn(f64) -> bool| (0..len).find(|&at| is(x(at))).unwrap_or(len);
    let [entry, infinite, nan] = [
        first(&|x| x != f64::NEG_INFINITY),
        first(&|x| x == f64::INFINITY),
        first(&f64::is_nan),
    ];
    // An infinite or a NaN gradient settles by its kind every slope it is in.
    let weight = |at: usize| {
        let g = g[at].wide();
        if g.is_finite() { g } else { 0.0 }
    };
    if nan == len {
        running_slopes(&mut out[..infinite], &x, &weight, prefixes);
        if infinite < len {
            let alike = |at: usize| {
                if x(at) == f64::INFINITY {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            };
            running_slopes(out, &alike, &weight, prefixes);
        }
    }
    let mut kinds = [0u8; 3];
    for at in (0..len).rev() {
        let top = if at >= nan {
            f64::NAN
        } else if at >= infinite {
            f64::INFINITY
        } else if at >= entry {
            0.0
        } else {
            f64::NEG_INFINITY
        };
        let term = kind_of(g[at].wide());
        for (kind, slope) in kinds.iter_mut().zip(slope_kinds(top)) {
            *kind |= 1 << kind_times(term, slope);
        }
        let entry = match x(at) {
            f64::NEG_INFINITY => 1,
            f64::INFINITY => 2,
            _ => 0,
        };
        if let Some(special) = sum_of_kinds(kinds[entry]) {
            out[at] = T::narrow(special);
        }
    }
}
