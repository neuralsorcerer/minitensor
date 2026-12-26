// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Reductions of the numbers of each slice, its NaNs passed over: sums and
//! means, variances and products.
//!
//! Each is the reduction of the values kept, rounded once as that one is. The
//! extrema of the numbers are with the others, and their medians and quantiles
//! with those.

use super::{
    core_impl::{reduced_axes, takes_numbers},
    mean_impl::mean,
    numbers_impl::{holds_nan, number_mask, numbers},
    product_impl::prod,
    runs_impl::{Runs, TASK},
    sum_impl::{WholeSum, exact_reduction, sum},
    variance_impl::Dispersion,
    whole_impl::WholeFold,
};
use crate::{
    autograd::{NanMeanBackward, NanSumBackward, manual_backward_needed, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{Element, Output, Reduction},
        floats::with_float_type,
        selection::where_op,
        util::create_scalar_tensor,
    },
    tensor::{DataType, Shape, Tensor},
};
use std::sync::Arc;

/// Variance over the non-NaN entries along `dim`: [`var`](super::var) of each
/// slice's values that are not NaN, NaN of a single one when `unbiased` and of
/// none always. A boolean is refused. The gradient is `var`'s over the values
/// kept, and zero at a NaN skipped.
pub fn nanvar(
    tensor: &Tensor,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    unbiased: bool,
) -> Result<Tensor> {
    let variance = Dispersion::variance(usize::from(unbiased));
    variance.of_numbers().over(tensor, dim, keepdim)
}

/// Standard deviation over the non-NaN entries: each the float nearest the
/// exact root of [`nanvar`]'s variance, with the gradient through the root.
pub fn nanstd(
    tensor: &Tensor,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    unbiased: bool,
) -> Result<Tensor> {
    let deviation = Dispersion::standard_deviation(usize::from(unbiased));
    deviation.of_numbers().over(tensor, dim, keepdim)
}

/// The sum of the values of `tensor` over `dim` that are not NaN: each the
/// float nearest the exact sum of its slice's.
///
/// A slice of nothing but NaN sums to zero; one holding infinities of both
/// signs sums to NaN, a NaN that is the answer rather than one to skip. A zero
/// has the sign [`sum`] gives it. The gradient is one at each value kept and
/// zero at each NaN skipped.
pub fn nansum(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    if !tensor.dtype().is_float() {
        return sum(tensor, dim, keepdim);
    }
    let axes = reduced_axes(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    let total = reduction_of_numbers(tensor, &runs, keepdim, Reduction::Sum)?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(total);
    }
    let grad_fn = Arc::new(NanSumBackward {
        input_id: tensor.id(),
        input_shape: tensor.shape().dims().to_vec(),
        dims: axes.into_vec(),
        kept: number_mask(tensor)?,
    });
    with_grad_fn(total.requires_grad_(true), grad_fn)
}

/// The mean of the values of `tensor` over `dim` that are not NaN: each the
/// float nearest the exact mean of its slice's, NaN for a slice of nothing
/// but NaN; a boolean is refused. The gradient is one over that count at each
/// value kept and zero at each NaN skipped.
pub fn nanmean(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    if tensor.dtype() == DataType::Bool {
        return Err(takes_numbers("nanmean"));
    }
    if !tensor.dtype().is_float() {
        return mean(tensor, dim, keepdim);
    }
    let axes = reduced_axes(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    let value = reduction_of_numbers(tensor, &runs, keepdim, Reduction::Mean)?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(value);
    }
    let kept = number_mask(tensor)?;
    let grad_fn = Arc::new(NanMeanBackward {
        input_id: tensor.id(),
        input_shape: tensor.shape().dims().to_vec(),
        dims: axes.into_vec(),
        count: WholeSum::over(&kept, &runs, keepdim)?,
        kept,
    });
    with_grad_fn(value.requires_grad_(true), grad_fn)
}

/// The sum or the mean of the values of each of `runs` of a float `tensor`
/// that are not NaN, the exact one rounded once; no gradient.
///
/// With no NaN at all it is [`exact_reduction`]; otherwise each run holding
/// one is gathered without it. A run with nothing left sums to zero and has a
/// mean of NaN, and one holding infinities of both signs sums to NaN.
fn reduction_of_numbers(
    tensor: &Tensor,
    runs: &Runs,
    keepdim: bool,
    reduction: Reduction,
) -> Result<Tensor> {
    fn of_rows<T: Element + Output + Default>(
        rows: &Tensor,
        runs: &Runs,
        shape: Shape,
        reduction: Reduction,
    ) -> Result<Tensor> {
        let values = rows.values::<T>()?;
        let out: Vec<T> = runs.map(TASK, |run, kept: &mut Vec<T>| {
            reduction.of_slice(numbers(&values[runs.span(run)], kept), true)
        });
        Ok(Tensor::from_vec(out, shape, rows.device()))
    }
    if !holds_nan(tensor) {
        return exact_reduction(tensor, runs, keepdim, reduction);
    }
    let (rows, shape) = (runs.rows(tensor)?, runs.output_shape(keepdim));
    with_float_type!(tensor.dtype(), T => of_rows::<T>(&rows, runs, shape, reduction))
}

/// Product over the non-NaN entries, taking an all-NaN slice as 1.
///
/// Replacing NaN with the multiplicative identity is the same thing as
/// skipping it, and it is what makes an empty product 1 rather than NaN --
/// which is the convention `prod` already follows for a genuinely empty slice.
pub fn nanprod(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    if !tensor.dtype().is_float() {
        return prod(tensor, dim, keepdim);
    }
    // Only the NaN is replaced. `nan_to_num` with its defaults also replaces
    // the infinities -- with the dtype's finite extremes, which is what that
    // function is for -- so `nanprod([nan, inf])` came back as 1.8e308 rather
    // than `inf`, a finite number standing where an infinite one was.
    prod(&without_nan_replaced_by(tensor, 1.0)?, dim, keepdim)
}

/// The tensor with every NaN replaced by `replacement` and everything else,
/// infinities included, left alone.
fn without_nan_replaced_by(tensor: &Tensor, replacement: f64) -> Result<Tensor> {
    let filler = create_scalar_tensor(replacement, tensor.dtype(), tensor.device())?;
    where_op(&tensor.isnan()?, &filler, tensor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        autograd::backward_collect,
        test_support::{tensor_of, vector},
    };

    fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        tensor_of(data, shape, false)
    }

    fn wide(t: &Tensor) -> Vec<f64> {
        t.values().unwrap().to_vec()
    }

    const NAN: f64 = f64::NAN;

    /// Mean and variance of the finite entries, computed the long way.
    fn reference_var(values: &[f64], unbiased: bool) -> f64 {
        let finite: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
        let count = finite.len() as f64;
        let mean = finite.iter().sum::<f64>() / count;
        let total: f64 = finite.iter().map(|v| (v - mean) * (v - mean)).sum();
        total / (count - if unbiased { 1.0 } else { 0.0 })
    }

    #[test]
    fn nanvar_and_nanstd_ignore_nan() {
        let values = vec![1.0, NAN, 3.0, 5.0, NAN, 9.0];
        let t = tensor(values.clone(), vec![6]);

        for unbiased in [true, false] {
            let want = reference_var(&values, unbiased);
            let got = wide(&nanvar(&t, None, false, unbiased).unwrap())[0];
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");

            let got = wide(&nanstd(&t, None, false, unbiased).unwrap())[0];
            assert!((got - want.sqrt()).abs() < 1e-12);
        }
    }

    #[test]
    fn nanvar_along_a_dim_matches_the_row_by_row_answer() {
        let rows = [[1.0, NAN, 3.0], [2.0, 4.0, 6.0]];
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        let t = tensor(flat, vec![2, 3]);

        let got = wide(&nanvar(&t, Some(vec![1]), false, true).unwrap());
        for (index, row) in rows.iter().enumerate() {
            let want = reference_var(row, true);
            assert!((got[index] - want).abs() < 1e-12, "row {index}");
        }

        // `keepdim` keeps the axis rather than dropping it.
        let kept = nanvar(&t, Some(vec![1]), true, true).unwrap();
        assert_eq!(kept.shape().dims(), &[2, 1]);
    }

    #[test]
    fn a_slice_with_too_few_finite_entries_reports_no_variance() {
        // One finite value and an unbiased correction leaves `0 / 0`; none at
        // all leaves it whatever the numerator is over zero. Neither is a
        // number.
        let one = tensor(vec![NAN, 4.0, NAN], vec![3]);
        assert!(wide(&nanvar(&one, None, false, true).unwrap())[0].is_nan());
        assert_eq!(wide(&nanvar(&one, None, false, false).unwrap())[0], 0.0);

        let none = tensor(vec![NAN, NAN], vec![2]);
        assert!(wide(&nanvar(&none, None, false, false).unwrap())[0].is_nan());
    }

    #[test]
    fn nanprod_skips_nan_and_takes_an_all_nan_slice_as_one() {
        let t = tensor(vec![2.0, NAN, 3.0, NAN, 4.0], vec![5]);
        assert_eq!(wide(&nanprod(&t, None, false).unwrap())[0], 24.0);

        let all_nan = tensor(vec![NAN, NAN], vec![2]);
        assert_eq!(wide(&nanprod(&all_nan, None, false).unwrap())[0], 1.0);

        let rows = tensor(vec![2.0, NAN, 3.0, 4.0], vec![2, 2]);
        assert_eq!(
            wide(&nanprod(&rows, Some(vec![1]), false).unwrap()),
            vec![2.0, 12.0]
        );
    }

    #[test]
    fn gradients_reach_the_finite_entries_and_stop_at_the_nan() {
        let values = vec![1.0, NAN, 3.0, 5.0];
        let t = tensor(values, vec![4]).requires_grad_(true);
        let out = nanvar(&t, None, false, true).unwrap();
        let seed = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
        let grad = wide(
            backward_collect(&out, Some(seed))
                .unwrap()
                .get(&t.id())
                .unwrap(),
        );

        // The finite entries carry the gradient of a variance: 2(x - mean)/(n-1).
        let mean = (1.0 + 3.0 + 5.0) / 3.0;
        for (index, value) in [(0usize, 1.0), (2, 3.0), (3, 5.0)] {
            let want = 2.0 * (value - mean) / 2.0;
            assert!(
                (grad[index] - want).abs() < 1e-9,
                "index {index}: {} vs {want}",
                grad[index]
            );
        }
        assert_eq!(grad[1], 0.0, "the NaN entry must not pull the fit");
    }

    #[test]
    fn nanprod_carries_a_gradient_past_its_nan() {
        let t = tensor(vec![2.0, NAN, 3.0], vec![3]).requires_grad_(true);
        let out = nanprod(&t, None, false).unwrap();
        let seed = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
        let grad = wide(
            backward_collect(&out, Some(seed))
                .unwrap()
                .get(&t.id())
                .unwrap(),
        );
        // d(2 * 1 * 3)/d2 = 3 and /d3 = 2; the NaN contributed the constant 1.
        assert_eq!(grad[0], 3.0);
        assert_eq!(grad[1], 0.0);
        assert_eq!(grad[2], 2.0);
    }

    #[test]
    fn integer_tensors_fall_through_to_the_plain_reductions() {
        let ints = vector(vec![2i64, 5, 3]);
        // An integer cannot be NaN, so there is nothing to skip.
        assert_eq!(
            nanprod(&ints, None, false)
                .unwrap()
                .data()
                .as_i64_slice()
                .unwrap(),
            &[30]
        );
        // `nanvar` falls through too: it is `var`, which widens an integer
        // to a float rather than refusing it. It used to be the one member of
        // this family that raised.
        let variance = nanvar(&ints, None, false, true).unwrap();
        assert_eq!(variance.dtype(), DataType::Float64);
        let got = variance.data().as_f64_slice().unwrap()[0];
        assert!((got - 2.333_333_333_333_333_5).abs() < 1e-12, "got {got}");
    }

    /// These refused a list of axes while `var` and `std` accepted one, and
    /// the reason was the divisor rather than the statistic: the non-NaN count
    /// came from a `count_nonzero` that reduced a single axis. It counts over
    /// as many as it is given now, so the only thing left to check is that the
    /// divisor is still the number of values that were actually summed.
    #[test]
    fn several_reduction_dims_at_once_divide_by_the_non_nan_count() {
        let t = tensor(vec![1.0, 2.0, f64::NAN, 4.0], vec![2, 2]);
        let mean: f64 = (1.0 + 2.0 + 4.0) / 3.0;
        let biased: f64 =
            ((1.0 - mean).powi(2) + (2.0 - mean).powi(2) + (4.0 - mean).powi(2)) / 3.0;

        let got = nanvar(&t, Some(vec![0, 1]), false, false).unwrap();
        assert!((got.data().as_f64_slice().unwrap()[0] - biased).abs() < 1e-12);

        let unbiased = biased * 3.0 / 2.0;
        let got = nanvar(&t, Some(vec![0, 1]), false, true).unwrap();
        assert!((got.data().as_f64_slice().unwrap()[0] - unbiased).abs() < 1e-12);

        let got = nanstd(&t, Some(vec![0, 1]), false, true).unwrap();
        assert!((got.data().as_f64_slice().unwrap()[0] - unbiased.sqrt()).abs() < 1e-12);
    }
}
