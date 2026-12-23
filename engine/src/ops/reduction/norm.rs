// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::autograd::with_grad_fn;
use crate::{
    autograd::{NormBackward, manual_backward_needed},
    error::{MinitensorError, Result},
    ops::{
        activation, arithmetic,
        arithmetic::exact_sum::{
            Element, Entries, Output, column_norms, norm_f32, norm_f64, order_norm, order_slopes,
            row_norm_slopes,
        },
        floats::{Floats, float_tensor, nearest_for},
        map::{par_out_chunks, unary_map},
        norm_order::{Extreme, Order},
        reduction,
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

/// Elements of work a task takes at least, where a few operations an element
/// are all it does.
pub(super) const TASK: usize = 1 << 14;

/// Normalise `dim` into a sorted, deduplicated list of axes. `None` means every
/// axis, which is what makes `norm(t)` the norm of the flattened tensor.
pub(crate) fn normalize_norm_dims(dim: Option<Vec<isize>>, ndim: usize) -> Result<Vec<usize>> {
    match dim {
        None => Ok((0..ndim).collect()),
        Some(dims) => {
            let n = ndim as isize;
            let mut out = Vec::with_capacity(dims.len());
            for d in dims {
                let normalized = if d < 0 { d + n } else { d };
                if normalized < 0 || normalized >= n {
                    return Err(MinitensorError::dim_out_of_range(d, ndim));
                }
                out.push(normalized as usize);
            }
            out.sort_unstable();
            out.dedup();
            Ok(out)
        }
    }
}

/// The shape a reduction over `dims` produces with `keepdim = true`.
fn keepdim_shape(shape: &Shape, dims: &[usize]) -> Shape {
    let mut out = shape.dims().to_vec();
    for &d in dims {
        out[d] = 1;
    }
    Shape::new(out)
}

/// Reduce `tensor` over every axis in `dims` with `max` (or `min`), keeping the
/// rank. Applying one axis at a time keeps the remaining axis indices valid,
/// which a rank-shrinking reduction would not.
///
/// Covering every axis is the exception: that is the whole-tensor reduction,
/// which reads the buffer once instead of once per axis and has its own
/// lane-folded kernel. Going axis by axis meant the first step was a reduction
/// over dimension 0, the most expensive layout there is -- 1.56 ms against
/// 0.28 ms for the global fold on a 4096x1024 f32 tensor.
fn reduce_extremum(tensor: &Tensor, dims: &[usize], is_max: bool) -> Result<Tensor> {
    if dims.len() == tensor.ndim() {
        return if is_max {
            reduction::max(tensor, None, true)
        } else {
            reduction::min(tensor, None, true)
        };
    }

    let mut acc = tensor.clone();
    for &d in dims {
        acc = if is_max {
            reduction::max(&acc, Some(d as isize), true)?
        } else {
            reduction::min(&acc, Some(d as isize), true)?
        };
    }
    Ok(acc)
}

/// The largest magnitude along `dims`, without materialising `|x|`.
///
/// `max|x|` is `max(max(x), -min(x))`, and both reductions read the input
/// directly where taking the maximum of `abs(x)` needed a full-size copy of it
/// first. The two agree on every input: a NaN anywhere makes both reductions
/// NaN, an infinity of either sign reaches the maximum through one side or the
/// other, and negating an already-reduced tensor is exact.
fn abs_max_over(tensor: &Tensor, dims: &[usize]) -> Result<Tensor> {
    let highest = reduce_extremum(tensor, dims, true)?;
    let lowest = reduce_extremum(tensor, dims, false)?;
    crate::ops::minmax::maximum(&highest, &arithmetic::neg(&lowest)?)
}

/// Count the non-zero entries along `dims`, as a float tensor of the same dtype.
fn count_nonzero_over(tensor: &Tensor, dims: &[usize]) -> Result<Tensor> {
    let data = match tensor.dtype() {
        DataType::Float32 => {
            let src = tensor.data().as_f32_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get f32 slice from tensor")
            })?;
            TensorData::from_vec::<f32>(
                unary_map(src, |v: f32| if v != 0.0 { 1.0 } else { 0.0 }),
                DataType::Float32,
                tensor.device(),
            )
        }
        DataType::Float64 => {
            let src = tensor.data().as_f64_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get f64 slice from tensor")
            })?;
            TensorData::from_vec::<f64>(
                unary_map(src, |v: f64| if v != 0.0 { 1.0 } else { 0.0 }),
                DataType::Float64,
                tensor.device(),
            )
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "norm requires floating point tensors",
            ));
        }
    };

    let indicator = Tensor::new(
        Arc::new(data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        false,
    );
    let dims_isize: Vec<isize> = dims.iter().map(|&d| d as isize).collect();
    reduction::sum(&indicator, Some(dims_isize), true)
}

/// The 2-norm over `dims` of a float tensor, each the float nearest the
/// exact `sqrt(Σ x²)`; see `arithmetic::exact_sum::norm_f32` and `norm_f64`.
///
/// Rounded from float64 sums of the squares, a float64 norm was a few ulps
/// out on ordinary data and a float32 one occasionally an ulp, and a sum of
/// squares that left the range at either end had to be redone scaled by the
/// largest magnitude, rounding at the divide and again at the multiply. The
/// exact root needs no scaling: squares past the range are summed exactly,
/// so a float64 norm of `1e200`s or of `1e-200`s is in range and rounded
/// once.
///
/// The squares are never written down: each run is read in place, where the
/// reduced axes are a trailing block of the tensor, and from a copy with them
/// moved last otherwise.
fn euclidean_norm(input: &Tensor, dims: &[usize]) -> Result<Tensor> {
    let shape = input.shape().dims();
    let product = |axes: &[usize]| axes.iter().product::<usize>();
    // A block of consecutive axes is read in place as `[outer, len, inner]`;
    // any other set is moved last into a copy first, which makes `inner` 1.
    let consecutive = !dims.is_empty() && dims.windows(2).all(|pair| pair[1] == pair[0] + 1);
    let (source, outer, len, inner) = if consecutive {
        let (first, last) = (dims[0], dims[dims.len() - 1]);
        (
            input.contiguous()?,
            product(&shape[..first]),
            product(&shape[first..=last]),
            product(&shape[last + 1..]),
        )
    } else {
        let kept: Vec<usize> = (0..shape.len()).filter(|d| !dims.contains(d)).collect();
        let order: Vec<isize> = kept.iter().chain(dims).map(|&d| d as isize).collect();
        let outputs = kept.iter().map(|&d| shape[d]).product();
        let len = dims.iter().map(|&d| shape[d]).product();
        (input.permute(order)?.contiguous()?, outputs, len, 1)
    };
    // Rows enough to a task for a block's work; one long row spreads its own
    // blocks across the pool instead.
    let rows_per_task = (65_536 / len.max(1)).max(1);
    macro_rules! norms {
        ($accessor:ident, $from_vec:ident, $norm:path, $ty:ty) => {{
            let data = source.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error("norm: tensor data did not match its dtype")
            })?;
            let mut out = vec![<$ty>::default(); outer * inner];
            if inner == 1 {
                par_out_chunks(&mut out, rows_per_task, &|start, block| {
                    for (offset, slot) in block.iter_mut().enumerate() {
                        let first = (start + offset) * len;
                        *slot = $norm(&data[first..first + len]);
                    }
                });
            } else {
                column_norms(data, outer, len, inner, &mut out);
            }
            TensorData::$from_vec(out, input.device())
        }};
    }
    let data = match input.dtype() {
        DataType::Float32 => norms!(as_f32_slice, from_vec_f32, norm_f32, f32),
        _ => norms!(as_f64_slice, from_vec_f64, norm_f64, f64),
    };
    Ok(Tensor::new(
        Arc::new(data),
        keepdim_shape(input.shape(), dims),
        input.dtype(),
        input.device(),
        false,
    ))
}

/// Rows whose norms a gradient is taken of: `width` entries of a contiguous
/// float tensor `a` each, or their exact differences from `b`, which is one of
/// the same dtype, plus `shift`.
pub(super) struct NormRows<'a> {
    pub(super) a: &'a Tensor,
    pub(super) b: Option<&'a Tensor>,
    pub(super) shift: f64,
    pub(super) width: usize,
    /// Which row of either a norm is of, by the norm's index.
    pub(super) at: &'a (dyn Fn(usize) -> [usize; 2] + Sync),
}

/// The gradient of the norm of `order` of each of `rows` at `grad`, a value a
/// norm, as a tensor of `shape` and a float `dtype`: each entry the value
/// nearest its exact slope, and `+0` across a row of zeros, a corner of every
/// norm; see `arithmetic::exact_sum::order_slopes`. The 2-norm's slopes in
/// the operands' own dtype have a kernel of their own, `row_norm_slopes`
/// there.
pub(super) fn norm_slope_tensor(
    rows: &NormRows<'_>,
    grad: &Tensor,
    order: Order,
    (shape, dtype): (Shape, DataType),
) -> Result<Tensor> {
    let NormRows { a, b, width, .. } = *rows;
    let device = a.device();
    let grad = grad.astype(a.dtype())?.contiguous()?;
    if order == Order::Euclidean && dtype == a.dtype() {
        let data = if dtype == DataType::Float32 {
            TensorData::from_vec_f32(euclidean_slopes(rows, &grad, |t| t.as_f32_slice())?, device)
        } else {
            TensorData::from_vec_f64(euclidean_slopes(rows, &grad, |t| t.as_f64_slice())?, device)
        };
        return Ok(Tensor::new(Arc::new(data), shape, dtype, device, false));
    }
    let (x, y) = (Floats::of(a)?, b.map(Floats::of).transpose()?);
    let (flows, nearest) = (Floats::of(&grad)?.all(), nearest_for(dtype));
    let mut slopes = vec![0.0; shape.numel()];
    let chunk = (TASK / width.max(1)).max(1) * width;
    par_out_chunks(&mut slopes, chunk, &|start, block| {
        for (offset, slots) in block.chunks_mut(width).enumerate() {
            let row = start / width + offset;
            let [i, j] = (rows.at)(row);
            let x = x.span(i * width..(i + 1) * width);
            let y = y.map(|y| y.span(j * width..(j + 1) * width));
            let entries = match &y {
                Some(y) => Entries::between(&x, y, rows.shift),
                None => Entries::of(&x),
            };
            order_slopes(entries, flows[row], order, nearest, slots);
        }
    });
    float_tensor(slopes, shape, (dtype, device))
}

/// [`norm_slope_tensor`] of the 2-norm in the operands' own dtype, whose values
/// `read` finds.
fn euclidean_slopes<T: Element + Output>(
    rows: &NormRows<'_>,
    grad: &Tensor,
    read: fn(&TensorData) -> Option<&[T]>,
) -> Result<Vec<T>> {
    let NormRows { a, b, width, .. } = *rows;
    let missing = || MinitensorError::internal_error("a norm's operand without its float slice");
    let x = read(a.data()).ok_or_else(missing)?;
    let y = b.map(|b| read(b.data()).ok_or_else(missing)).transpose()?;
    let g = read(grad.data()).ok_or_else(missing)?;
    let operands = |row: usize| {
        let [i, j] = (rows.at)(row);
        (
            &x[i * width..][..width],
            y.map(|y| &y[j * width..][..width]),
        )
    };
    Ok(row_norm_slopes(&operands, rows.shift, g, width))
}

/// The p-norm's gradient over `dims` of a float tensor for an `order` above
/// zero or an infinity at `grad`, a value a reduced position at the reduced
/// rank: each entry the float nearest its exact slope; see
/// [`norm_slope_tensor`].
/// The slices are read from a copy with the reduced axes moved last where
/// they are not already, and the gradient moved back.
pub(crate) fn norm_gradient(
    input: &Tensor,
    grad: &Tensor,
    dims: &[usize],
    order: Order,
) -> Result<Tensor> {
    let (source, width, axes) = runs_over(input, dims)?;
    let rows = NormRows {
        a: &source,
        b: None,
        shift: 0.0,
        width,
        at: &|row| [row; 2],
    };
    let like = (source.shape().clone(), source.dtype());
    moved_back(norm_slope_tensor(&rows, grad, order, like)?, axes)
}

/// `input` with the axes in `dims` moved behind the rest and contiguous, so
/// that each slice over them is a run; the runs' length; and the order the
/// axes were put in, where that moved any.
fn runs_over(input: &Tensor, dims: &[usize]) -> Result<(Tensor, usize, Option<Vec<usize>>)> {
    let shape = input.shape().dims();
    let order: Vec<usize> = (0..shape.len())
        .filter(|d| !dims.contains(d))
        .chain(dims.iter().copied())
        .collect();
    let moved = order.iter().enumerate().any(|(place, &axis)| place != axis);
    let source = if moved {
        input.permute(order.iter().map(|&d| d as isize).collect())?
    } else {
        input.clone()
    }
    .contiguous()?;
    let len = dims.iter().map(|&d| shape[d]).product();
    Ok((source, len, moved.then_some(order)))
}

/// A tensor laid out as [`runs_over`] laid its input, its axes put back.
fn moved_back(tensor: Tensor, order: Option<Vec<usize>>) -> Result<Tensor> {
    let Some(order) = order else {
        return Ok(tensor);
    };
    let mut back = vec![0isize; order.len()];
    for (place, &axis) in order.iter().enumerate() {
        back[axis] = place as isize;
    }
    tensor.permute(back)?.contiguous()
}

/// The norm of `order` over `dims` of a float tensor, each the float nearest
/// the exact one of its slice; see `arithmetic::exact_sum::order_norm`. The
/// slices are read from a copy with the reduced axes moved last where they
/// are not already.
fn order_norm_over(input: &Tensor, dims: &[usize], order: Order) -> Result<Tensor> {
    let (source, len, _) = runs_over(input, dims)?;
    let (values, nearest) = (Floats::of(&source)?, nearest_for(input.dtype()));
    let mut norms = vec![0.0; source.numel().checked_div(len).unwrap_or(0)];
    let rows_per_task = (TASK / len.max(1)).max(1);
    par_out_chunks(&mut norms, rows_per_task, &|start, block| {
        for (offset, slot) in block.iter_mut().enumerate() {
            let row = start + offset;
            let row = values.span(row * len..(row + 1) * len);
            *slot = order_norm(Entries::of(&row), order, nearest);
        }
    });
    let like = (input.dtype(), input.device());
    float_tensor(norms, keepdim_shape(input.shape(), dims), like)
}

/// Vector p-norm over `dim`, or over the flattened tensor when `dim` is `None`.
///
/// Supported orders: any finite `p > 0`, plus `inf` (maximum magnitude), `-inf`
/// (minimum magnitude) and `0` (count of non-zeros, which is not a norm but is
/// the conventional reading of `p = 0`). Finite negative orders are rejected —
/// they are defined by a limit but have no useful derivative here, and silently
/// returning something differentiable-looking would be worse than an error.
///
/// The 2-norm is the float nearest the exact `sqrt(Σ x²)`; see
/// [`euclidean_norm`]. Another finite order is the float nearest the exact
/// `(Σ |x|^p)^(1/p)` too, taken as `m (Σ (|x| / m)^p)^(1/p)` with
/// `m = max|x|`, so that no term leaves the range: raising first overflows
/// once `|x|^p` passes it, and `norm` is what you call to *detect* a blow-up,
/// so saturating right at that point would defeat the purpose. See
/// [`order_norm_over`].
pub fn norm(tensor: &Tensor, p: f64, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    // An integer argument widens rather than being refused, the rule `mean`
    // already follows: a variance, a norm and a log-sum-exp of integers are
    // all real numbers. See `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, norm(&widened, p, dim, keepdim));
    }
    if !tensor.dtype().is_float() {
        return Err(MinitensorError::invalid_operation(
            "norm requires floating point tensors",
        ));
    }
    let order = Order::of(p)?;
    let dims = normalize_norm_dims(dim, tensor.ndim())?;
    let reduced_shape = keepdim_shape(tensor.shape(), &dims);

    let input = tensor.detach();

    // An empty reduction has nothing to accumulate, so every order gives 0.
    let value_kd = if tensor.numel() == 0 {
        Tensor::zeros(
            reduced_shape.clone(),
            tensor.dtype(),
            tensor.device(),
            false,
        )
    } else {
        match order {
            Order::Extreme(Extreme::Largest) => abs_max_over(&input, &dims)?,
            // The *smallest* magnitude is not recoverable from the reductions
            // of `x` alone -- a slice straddling zero has neither endpoint
            // nearest it -- so this order still materialises `|x|`.
            Order::Extreme(Extreme::Least) => {
                reduce_extremum(&activation::abs(&input)?, &dims, false)?
            }
            Order::Count => count_nonzero_over(&input, &dims)?,
            // The sum of the magnitudes *is* the answer, each of them exact,
            // so there is no power to take and the sum rounds once.
            Order::Taxicab => {
                let axes = dims.iter().map(|&d| d as isize).collect();
                reduction::sum(&activation::abs(&input)?, Some(axes), true)?
            }
            Order::Euclidean => euclidean_norm(&input, &dims)?,
            Order::Power(_) => order_norm_over(&input, &dims, order)?,
        }
    };

    let output = if keepdim {
        value_kd.clone()
    } else {
        let kept: Vec<usize> = tensor
            .shape()
            .dims()
            .iter()
            .enumerate()
            .filter(|(i, _)| !dims.contains(i))
            .map(|(_, &d)| d)
            .collect();
        value_kd.reshape(Shape::new(kept))?
    };

    // Order zero counts non-zeros: it is a step function, so its derivative is
    // zero wherever it exists and there is no gradient worth recording.
    if order != Order::Count && manual_backward_needed(&[tensor]) {
        let grad_fn = Arc::new(NormBackward {
            input_id: tensor.id(),
            input,
            norm: value_kd,
            order,
            dims,
            keepdim_shape: reduced_shape,
        });
        let output = output.requires_grad_(true);
        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    fn tensor_f64(data: Vec<f64>, shape: Vec<usize>, requires_grad: bool) -> Tensor {
        Tensor::new(
            Arc::new(TensorData::from_vec_f64(data, Device::cpu())),
            Shape::new(shape),
            DataType::Float64,
            Device::cpu(),
            requires_grad,
        )
    }

    /// Independent p-norm over a flat slice.
    fn reference(values: &[f64], p: f64) -> f64 {
        if p == f64::INFINITY {
            return values.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        }
        if p == f64::NEG_INFINITY {
            return values
                .iter()
                .fold(f64::INFINITY, |a: f64, v| a.min(v.abs()));
        }
        if p == 0.0 {
            return values.iter().filter(|v| **v != 0.0).count() as f64;
        }
        values
            .iter()
            .map(|v| v.abs().powf(p))
            .sum::<f64>()
            .powf(1.0 / p)
    }

    #[test]
    fn test_norm_matches_reference_for_every_supported_order() {
        let values = vec![1.5, -2.0, 0.25, 3.0, -0.5, 4.0];
        for &p in &[1.0, 2.0, 3.0, 0.5, 0.0, f64::INFINITY, f64::NEG_INFINITY] {
            let t = tensor_f64(values.clone(), vec![6], false);
            let got = norm(&t, p, None, false).unwrap();
            let want = reference(&values, p);
            let got = got.data().as_f64_slice().unwrap()[0];
            assert!(
                (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                "p={p}: {got} != {want}"
            );
        }
    }

    #[test]
    fn test_norm_over_dim_keepdim_shapes_and_values() {
        // [2, 3], reduced over the last axis.
        let t = tensor_f64(vec![3.0, 4.0, 0.0, 1.0, 2.0, 2.0], vec![2, 3], false);

        let squeezed = norm(&t, 2.0, Some(vec![1]), false).unwrap();
        assert_eq!(squeezed.shape().dims(), &[2]);
        let got = squeezed.data().as_f64_slice().unwrap();
        assert!((got[0] - 5.0).abs() < 1e-12);
        assert!((got[1] - 3.0).abs() < 1e-12);

        let kept = norm(&t, 2.0, Some(vec![1]), true).unwrap();
        assert_eq!(kept.shape().dims(), &[2, 1]);

        // A negative axis means the same axis.
        let negative = norm(&t, 2.0, Some(vec![-1]), false).unwrap();
        assert_eq!(
            negative.data().as_f64_slice().unwrap(),
            squeezed.data().as_f64_slice().unwrap()
        );
    }

    #[test]
    fn test_norm_two_scales_instead_of_squaring() {
        // 1e200 squared overflows f64, so an unscaled sum-of-squares would give
        // inf for a norm that is perfectly representable.
        let t = tensor_f64(vec![1e200, 1e200], vec![2], false);
        let got = norm(&t, 2.0, None, false)
            .unwrap()
            .data()
            .as_f64_slice()
            .unwrap()[0];
        let want = 1e200 * std::f64::consts::SQRT_2;
        assert!(got.is_finite(), "norm overflowed: {got}");
        assert!((got - want).abs() <= 1e-6 * want, "{got} != {want}");
    }

    #[test]
    fn test_norm_gradient_is_zero_at_origin() {
        // The p-norm has a corner at the origin; report the zero subgradient
        // rather than the 0/0 a composed implementation would produce.
        for &p in &[1.0, 2.0, 3.0] {
            let t = tensor_f64(vec![0.0, 0.0, 0.0], vec![3], true);
            let out = norm(&t, p, None, false).unwrap();
            let grads = crate::autograd::backward_collect(&out, None).unwrap();
            for g in grads[&t.id()].data().as_f64_slice().unwrap() {
                assert!(g.is_finite() && *g == 0.0, "p={p}: grad {g}");
            }
        }
    }

    #[test]
    fn test_norm_gradient_matches_central_differences() {
        let base = vec![1.5, -2.0, 0.25, 3.0, -0.5, 4.0];
        for &p in &[1.0, 2.0, 3.0, 0.5] {
            let t = tensor_f64(base.clone(), vec![6], true);
            let out = norm(&t, p, None, false).unwrap();
            let grads = crate::autograd::backward_collect(&out, None).unwrap();
            let analytic = grads[&t.id()].data().as_f64_slice().unwrap().to_vec();

            let h = 1e-6;
            for i in 0..base.len() {
                let mut plus = base.clone();
                plus[i] += h;
                let mut minus = base.clone();
                minus[i] -= h;
                let central = (reference(&plus, p) - reference(&minus, p)) / (2.0 * h);
                assert!(
                    (analytic[i] - central).abs() < 1e-6,
                    "p={p} i={i}: {} != {central}",
                    analytic[i]
                );
            }
        }
    }

    #[test]
    fn test_norm_inf_splits_gradient_among_ties() {
        // |x| peaks at 3 three times, so each tied entry takes a third, signed.
        let t = tensor_f64(vec![3.0, -3.0, 1.0, 3.0], vec![4], true);
        let out = norm(&t, f64::INFINITY, None, false).unwrap();
        let grads = crate::autograd::backward_collect(&out, None).unwrap();
        let g = grads[&t.id()].data().as_f64_slice().unwrap();
        let third = 1.0 / 3.0;
        for (got, want) in g.iter().zip([third, -third, 0.0, third]) {
            assert!((got - want).abs() < 1e-12, "{got} != {want}");
        }
    }

    #[test]
    fn test_norm_zero_order_counts_nonzeros_without_gradient() {
        let t = tensor_f64(vec![0.0, 1.0, 0.0, 2.0], vec![4], true);
        let out = norm(&t, 0.0, None, false).unwrap();
        assert_eq!(out.data().as_f64_slice().unwrap()[0], 2.0);
        // Piecewise constant, so there is no gradient edge to record.
        assert!(!out.requires_grad());
    }

    #[test]
    fn test_norm_of_empty_tensor_is_zero() {
        let t = tensor_f64(vec![], vec![0, 3], false);
        let out = norm(&t, 2.0, Some(vec![0]), false).unwrap();
        assert_eq!(out.shape().dims(), &[3]);
        assert!(out.data().as_f64_slice().unwrap().iter().all(|v| *v == 0.0));
    }

    #[test]
    fn test_norm_rejects_unsupported_orders() {
        let t = tensor_f64(vec![1.0], vec![1], false);
        assert!(norm(&t, -2.0, None, false).is_err());
        assert!(norm(&t, f64::NAN, None, false).is_err());
        assert!(norm(&t, 2.0, Some(vec![5]), false).is_err());
    }

    /// The exact norm reduces every set of axes over the right extent: it is
    /// compared with `mul`, `sum` and `sqrt` composed, which differ from it
    /// by their roundings only, on trailing blocks and on axes that are not.
    #[test]
    fn the_exact_norm_agrees_with_mul_then_sum_then_sqrt() {
        let values: Vec<f64> = (0..(3 * 4 * 5)).map(|i| (i as f64) * 0.37 - 8.0).collect();
        let t = tensor_f64(values, vec![3, 4, 5], false);

        for dims in [
            vec![0usize, 1, 2], // every axis: the flattened norm
            vec![2],            // the last: one run per row
            vec![1, 2],         // a trailing block of two
            vec![0],            // a leading axis
            vec![0, 2],         // axes that are not a block
        ] {
            let exact = euclidean_norm(&t, &dims).unwrap();

            let squared = arithmetic::mul(&t, &t).unwrap();
            let dims_isize: Vec<isize> = dims.iter().map(|&d| d as isize).collect();
            let summed = reduction::sum(&squared, Some(dims_isize), true).unwrap();
            let composed = activation::sqrt(&summed).unwrap();

            assert_eq!(exact.shape().dims(), composed.shape().dims(), "{dims:?}");
            let a = exact.data().as_f64_slice().unwrap();
            let b = composed.data().as_f64_slice().unwrap();
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x - y).abs() <= 1e-12 * y.abs().max(1.0),
                    "{dims:?}: {x} != {y}"
                );
            }
        }
    }

    /// A float32 norm needs no scaling at the ends of the range, where
    /// squaring in float32 overflows or underflows: it lands within an ulp of
    /// the root of the float64 sum of squares, which is within a hair of the
    /// exact one, on lengths and magnitudes where a float32 accumulator was
    /// an ulp or more off.
    #[test]
    fn a_float32_norm_needs_no_scaling() {
        fn float32(values: Vec<f32>) -> Tensor {
            let shape = vec![values.len()];
            Tensor::new(
                Arc::new(TensorData::from_vec_f32(values, Device::cpu())),
                Shape::new(shape),
                DataType::Float32,
                Device::cpu(),
                false,
            )
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        for len in [1usize, 17, 1000, 100_000, 2_000_000] {
            for scale in [10.0f32, 1e20, 1e-25] {
                let values: Vec<f32> = (0..len).map(|_| next() * scale).collect();
                let near = values
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt() as f32;
                let t = float32(values);
                let got = euclidean_norm(&t, &[0]).unwrap();
                let got = got.data().as_f32_slice().unwrap()[0];
                assert!(
                    got == near || got == near.next_up() || got == near.next_down(),
                    "len {len}, scale {scale:e}: {got} against {near}"
                );
            }
        }
    }

    /// Integers have a real norm, that of the floats they widen to.
    #[test]
    fn an_integer_tensor_widens_before_its_norm() {
        let t = Tensor::new(
            Arc::new(TensorData::from_vec_i64(vec![3, 4], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Int64,
            Device::cpu(),
            false,
        );
        let got = norm(&t, 2.0, None, false).unwrap();
        assert_eq!(got.data().as_f64_slice(), Some(&[5.0][..]));
    }

    /// Squares past the largest float64 are summed exactly, and the norm,
    /// which is in range, is still found.
    #[test]
    fn a_norm_whose_squares_overflow_is_in_range() {
        let t = tensor_f64(vec![1e200, 1e200], vec![2], false);
        let got = norm(&t, 2.0, None, false).unwrap();
        let value = got.data().as_f64_slice().unwrap()[0];
        assert!(value.is_finite(), "norm of 1e200s came back {value}");
        assert!((value / (1e200 * std::f64::consts::SQRT_2) - 1.0).abs() < 1e-12);
    }

    /// The other direction: squares below the least subnormal.
    #[test]
    fn a_norm_whose_squares_underflow_is_not_zero() {
        let t = tensor_f64(vec![1e-200, 1e-200], vec![2], false);
        let got = norm(&t, 2.0, None, false).unwrap();
        let value = got.data().as_f64_slice().unwrap()[0];
        assert!(value > 0.0, "norm of 1e-200s came back {value}");
        assert!((value / (1e-200 * std::f64::consts::SQRT_2) - 1.0).abs() < 1e-12);
    }
}
