// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The norm of a tensor's slices, of any order, and its gradient, each rounded
//! once: of the distances' rows of differences too.

use super::{
    boolean_impl::truth_counts,
    core_impl::reduced_axes,
    extrema_impl::extrema_of,
    greatest_impl::Extremum,
    runs_impl::{LIGHT_TASK, Runs, TASK},
    sum_impl::exact_reduction,
};
use crate::{
    autograd::{NormBackward, manual_backward_needed, with_grad_fn},
    error::Result,
    ops::{
        activation::abs,
        arithmetic::{
            exact_sum::{
                Element, Entries, Output, Reduction, column_norms, norm_f32, norm_f64, order_norm,
                order_slopes, row_norm_slopes,
            },
            neg,
        },
        floats::{
            Floats, Numbers, float_tensor, floats_where_exact, nearest_for, not_float, real_dtype,
            with_float_type,
        },
        map::{outputs_per_task, par_out_chunks, ternary_map},
        minmax::maximum,
        norm_order::{Extreme, Order},
        util::sign_of,
    },
    tensor::{DataType, Shape, Tensor},
};
use std::sync::Arc;

/// The 2-norm of each of the `runs` of a float tensor, each the float nearest
/// the exact `sqrt(Σ x²)`; see `arithmetic::exact_sum::norm_f32` and `norm_f64`.
///
/// Rounded from float64 sums of the squares, a float64 norm was a few ulps
/// out on ordinary data and a float32 one occasionally an ulp, and a sum of
/// squares that left the range at either end had to be redone scaled by the
/// largest magnitude, rounding at the divide and again at the multiply. The
/// exact root needs no scaling: squares past the range are summed exactly,
/// so a float64 norm of `1e200`s or of `1e-200`s is in range and rounded
/// once.
///
/// The squares are never written down: the runs are read in place where the
/// reduced axes lie side by side, and from a copy with them moved last
/// otherwise.
fn euclidean_norm(input: &Tensor, runs: &Runs) -> Result<Tensor> {
    let (source, inner) = runs.columns(input)?;
    let shape = runs.output_shape(true);
    macro_rules! norms {
        ($norm:path, $ty:ty) => {{
            let values = source.values::<$ty>()?;
            let norms = if inner == 1 {
                // Rows enough to a task for a block's work; one long row spreads
                // its own blocks across the pool instead.
                runs.map(LIGHT_TASK, |run, _: &mut ()| $norm(&values[runs.span(run)]))
            } else {
                let mut norms = vec![<$ty>::default(); runs.count];
                column_norms(values, runs.count / inner, runs.len, inner, &mut norms);
                norms
            };
            Ok(Tensor::from_vec(norms, shape, input.device()))
        }};
    }
    match input.dtype() {
        DataType::Float32 => norms!(norm_f32, f32),
        DataType::Float64 => norms!(norm_f64, f64),
        other @ (DataType::Int32 | DataType::Int64 | DataType::Bool) => Err(not_float(other)),
    }
}

/// Rows whose norms a gradient is taken of: `width` entries of a contiguous
/// tensor `a` each, or their exact differences from `b`, plus `shift`. Either
/// is of floats or of integers.
pub(super) struct NormRows<'a> {
    pub(super) a: &'a Tensor,
    pub(super) b: Option<&'a Tensor>,
    pub(super) shift: f64,
    pub(super) width: usize,
    /// Which row of either a norm is of, by the norm's index.
    pub(super) at: &'a (dyn Fn(usize) -> [usize; 2] + Sync),
}

/// The gradient of the norm of `order` of each of `rows` at `grad`, a value a
/// norm in the norms' dtype and contiguous, as a tensor of `shape` and a float
/// `dtype`: each entry the value nearest its exact slope, and `+0` across a row
/// of zeros, a corner of every norm; see `arithmetic::exact_sum::order_slopes`.
/// The 2-norm's slopes have a kernel of their own where everything is of that
/// dtype, `row_norm_slopes` there.
pub(super) fn norm_slope_tensor(
    rows: &NormRows<'_>,
    grad: &Tensor,
    order: Order,
    (shape, dtype): (Shape, DataType),
) -> Result<Tensor> {
    let NormRows { a, b, width, .. } = *rows;
    let device = a.device();
    let alike = |tensor: &Tensor| tensor.dtype() == dtype;
    if order == Order::Euclidean && alike(a) && b.is_none_or(alike) && alike(grad) {
        return with_float_type!(dtype, T => {
            let slopes = euclidean_slopes::<T>(rows, grad)?;
            Ok(Tensor::from_vec(slopes, shape, device))
        });
    }
    let (x, y) = (Numbers::of(a)?, b.map(Numbers::of).transpose()?);
    let (flows, nearest) = (Floats::of(grad)?.all(), nearest_for(dtype));
    let mut slopes = vec![0.0; shape.numel()];
    par_out_chunks(
        &mut slopes,
        outputs_per_task(width) * width,
        &|start, block| {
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
        },
    );
    float_tensor(slopes, shape, (dtype, device))
}

/// [`norm_slope_tensor`] of the 2-norm where the operands, the gradient and
/// the slopes are all of `T`.
fn euclidean_slopes<T: Element + Output>(rows: &NormRows<'_>, grad: &Tensor) -> Result<Vec<T>> {
    let NormRows { a, b, width, .. } = *rows;
    let (x, y) = (a.values::<T>()?, b.map(|b| b.values::<T>()).transpose()?);
    let g = grad.values::<T>()?;
    let operands = |row: usize| {
        let [i, j] = (rows.at)(row);
        (
            &x[i * width..][..width],
            y.map(|y| &y[j * width..][..width]),
        )
    };
    Ok(row_norm_slopes(&operands, rows.shift, g, width))
}

/// The gradient over `dims` of the norm of a float tensor, `norm`, for an
/// `order` above zero or an infinity, at `grad`: a value of either for each
/// slice, the axes reduced at extent one. Each entry is the float nearest its
/// exact slope; see [`norm_slope_tensor`].
///
/// The slices are read from a copy with the reduced axes moved last where
/// they are not already, and the gradient moved back.
pub(crate) fn norm_gradient(
    input: &Tensor,
    [norm, grad]: [&Tensor; 2],
    dims: &[usize],
    order: Order,
) -> Result<Tensor> {
    let grad = grad.astype(input.dtype())?.contiguous()?;
    if order == Order::Taxicab {
        return taxicab_gradient(input, norm, &grad);
    }
    let runs = Runs::over(input.shape(), dims);
    let source = runs.rows(input)?;
    let rows = NormRows {
        a: &source,
        b: None,
        shift: 0.0,
        width: runs.len,
        at: &|row| [row; 2],
    };
    let like = (source.shape().clone(), source.dtype());
    runs.restored(&norm_slope_tensor(&rows, &grad, order, like)?)
}

/// The 1-norm's gradient, `g sign(x)`, and nothing across a slice whose norm
/// is zero: what `arithmetic::exact_sum::order_slopes` gives, element by
/// element in the input's own dtype, which for one long slice is three times
/// as fast.
fn taxicab_gradient(input: &Tensor, norm: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let shape: Vec<isize> = input.shape().dims().iter().map(|&d| d as isize).collect();
    let beside = |tensor: &Tensor| tensor.expand(shape.clone())?.contiguous();
    let (norm, grad) = (beside(norm)?, beside(grad)?);
    with_float_type!(input.dtype(), T => {
        let slope = |x: T, n: T, g: T| if n == 0.0 { 0.0 } else { g * sign_of(x) };
        let slopes = ternary_map(input.values()?, norm.values()?, grad.values()?, slope);
        Ok(Tensor::from_vec(slopes, input.shape().clone(), input.device()))
    })
}

/// The norm of `order` of each of the `runs` of a tensor of numbers, each the
/// float of `dtype` nearest the exact one; see
/// `arithmetic::exact_sum::order_norm`. The slices are read from a copy with
/// the reduced axes moved last where they are not already.
fn order_norm_over(input: &Tensor, runs: &Runs, order: Order, dtype: DataType) -> Result<Tensor> {
    let source = runs.rows(input)?;
    let (values, nearest) = (Numbers::of(&source)?, nearest_for(dtype));
    let norms = runs.map(TASK, |run, _: &mut ()| {
        order_norm(Entries::of(&values.span(runs.span(run))), order, nearest)
    });
    float_tensor(norms, runs.output_shape(true), (dtype, input.device()))
}

/// [`order_norm_over`] of a float tensor in its own dtype, by the kernel each
/// order has for one.
fn float_norm_over(input: &Tensor, runs: &Runs, order: Order) -> Result<Tensor> {
    match order {
        // The larger of the largest and of the least negated, both read from
        // the input itself, where a maximum of `|x|` would need a copy of it.
        // Of zeros alone either may be a negative one.
        Order::Extreme(Extreme::Largest) => {
            let highest = extrema_of(input, runs, true, Extremum::MAX)?;
            let lowest = extrema_of(input, runs, true, Extremum::MIN)?;
            abs(&maximum(&highest, &neg(&lowest)?)?)
        }
        // The *smallest* magnitude is not recoverable from the reductions of
        // `x` alone -- a slice straddling zero has neither endpoint nearest it
        // -- so this order still materialises `|x|`.
        Order::Extreme(Extreme::Least) => extrema_of(&abs(input)?, runs, true, Extremum::MIN),
        Order::Count => truth_counts(input, runs, true)?.astype(input.dtype()),
        // The sum of the magnitudes *is* the answer, each of them exact, so
        // there is no power to take and the sum rounds once.
        Order::Taxicab => exact_reduction(&abs(input)?, runs, true, Reduction::Sum),
        Order::Euclidean => euclidean_norm(input, runs),
        Order::Power(_) => order_norm_over(input, runs, order, input.dtype()),
    }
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
///
/// The norm of integers is a real number, float32 for an int32 tensor and
/// float64 for an int64 one, and the float nearest that of the integers
/// themselves, however large they are. A boolean is refused.
pub fn norm(tensor: &Tensor, p: f64, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let dtype = real_dtype("norm", tensor.dtype())?;
    let order = Order::of(p)?;
    let runs = Runs::over(tensor.shape(), &reduced_axes(dim, tensor.ndim())?);
    // Integers that are floats of the answer's dtype take the floats' kernels.
    let input = floats_where_exact(tensor, dtype)?;
    let value_kd = if tensor.numel() == 0 {
        // An empty reduction has nothing to accumulate, so every order gives 0.
        Tensor::zeros(runs.output_shape(true), dtype, tensor.device(), false)
    } else if input.dtype() == dtype {
        float_norm_over(&input, &runs, order)?
    } else {
        order_norm_over(&input, &runs, order, dtype)?
    };

    let output = if keepdim {
        value_kd.clone()
    } else {
        value_kd.reshape(runs.output_shape(false))?
    };

    // Order zero counts non-zeros: it is a step function, so its derivative is
    // zero wherever it exists and there is no gradient worth recording.
    if order != Order::Count && manual_backward_needed(&[tensor]) {
        let grad_fn = Arc::new(NormBackward {
            input_id: tensor.id(),
            input,
            norm: value_kd,
            order,
            dims: runs.axes().to_vec(),
            keepdim_shape: runs.output_shape(true),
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
    use crate::ops::{activation, arithmetic};
    use crate::tensor::TensorData;
    use crate::test_support::tensor_of;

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
            let exact = euclidean_norm(&t, &Runs::over(t.shape(), &dims)).unwrap();

            let squared = arithmetic::mul(&t, &t).unwrap();
            let dims_isize: Vec<isize> = dims.iter().map(|&d| d as isize).collect();
            let summed = crate::ops::reduction::sum(&squared, Some(dims_isize), true).unwrap();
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
                let got = euclidean_norm(&t, &Runs::over(t.shape(), &[0])).unwrap();
                let got = got.data().as_f32_slice().unwrap()[0];
                assert!(
                    got == near || got == near.next_up() || got == near.next_down(),
                    "len {len}, scale {scale:e}: {got} against {near}"
                );
            }
        }
    }

    /// Integers have a real norm, their own and not that of the floats nearest
    /// them.
    #[test]
    fn integers_have_the_norm_of_the_numbers_they_are() {
        let norm_of = |values: Vec<i64>, p| {
            let of = tensor_of(values, vec![2], false);
            norm(&of, p, None, false).unwrap().values::<f64>().unwrap()[0]
        };
        assert_eq!(norm_of(vec![3, 4], 2.0), 5.0);
        // `2^53 + 1` is taken for `2^53` as a float.
        let past = (1 << 53) + 1;
        assert_eq!(norm_of(vec![past, 1], 1.0), 2f64.powi(53) + 2.0);
        assert_eq!(norm_of(vec![past, 2], 1.0), 2f64.powi(53) + 4.0);
        assert_eq!(norm_of(vec![-past, -2], 1.0), 2f64.powi(53) + 4.0);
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
