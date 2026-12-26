// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The variance and the standard deviation, of every value or of those that
//! are not NaN, and their gradient.

use super::{
    core_impl::{reduced_axes, takes_numbers},
    numbers_impl::{holds_nan, numbers},
    runs_impl::{Runs, TASK},
};
use crate::{
    autograd::{GradientFunction, TensorId, manual_backward_needed, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{
            Element, Output, column_variances, integer_variance, spread_slopes, variance_of,
        },
        floats::with_float_type,
    },
    tensor::{DataType, Shape, Tensor, TensorElement},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// The variance of `tensor` over `dim`, over every axis for `None`: each the
/// value nearest the exact `(N Σx² - (Σx)²) / (N (N - ddof))` of its slice,
/// `ddof` one when `unbiased`; in float32 for int32 and in float64 for int64,
/// as a mean is. See [`Dispersion`] for any other `ddof`.
///
/// The variance of a single value is NaN when `unbiased`, that of none always,
/// and that of a slice holding a NaN or an infinity too; squares past the top
/// of the float range are taken exactly. A boolean is refused. The gradient is
/// `2 (x - mean) / (N - ddof)`.
pub fn var(
    tensor: &Tensor,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    unbiased: bool,
) -> Result<Tensor> {
    Dispersion::variance(usize::from(unbiased)).over(tensor, dim, keepdim)
}

/// The standard deviation of `tensor` over `dim`: each the value nearest the
/// exact root of its slice's variance; see [`var`]. The gradient is the
/// variance's through the root, zero where a slice is constant.
pub fn std(
    tensor: &Tensor,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    unbiased: bool,
) -> Result<Tensor> {
    Dispersion::standard_deviation(usize::from(unbiased)).over(tensor, dim, keepdim)
}

/// How far the values of a slice lie from their mean: the variance, the squares
/// of those distances over `ddof` fewer than there are values, or its root, the
/// standard deviation.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispersion {
    ddof: usize,
    root: bool,
    skips_nan: bool,
}

impl Dispersion {
    /// The variance over `ddof` fewer than there are values, the degrees of
    /// freedom taken from their count: with none that of a whole population,
    /// and with one the unbiased estimate of it from a sample, as [`var`] is
    /// when `unbiased`.
    pub fn variance(ddof: usize) -> Self {
        Self {
            ddof,
            root: false,
            skips_nan: false,
        }
    }

    /// The root of [`Self::variance`], rounded once.
    pub fn standard_deviation(ddof: usize) -> Self {
        Self {
            root: true,
            ..Self::variance(ddof)
        }
    }

    /// This of the values that are not NaN, those being passed over.
    pub fn of_numbers(self) -> Self {
        Self {
            skips_nan: true,
            ..self
        }
    }

    /// The function this is, for its errors.
    fn name(self) -> &'static str {
        match (self.root, self.skips_nan) {
            (false, false) => "var",
            (true, false) => "std",
            (false, true) => "nanvar",
            (true, true) => "nanstd",
        }
    }

    /// This of each slice of `tensor` over `dim`, over every axis for `None`:
    /// the value nearest the exact one, in float32 for int32 and in float64 for
    /// int64. A boolean is refused.
    ///
    /// Of no more values than `ddof` it is a quotient by zero: infinite where
    /// they differ, and NaN where they do not. With an infinity among the
    /// values, or a NaN not passed over, it is NaN whatever `ddof`.
    ///
    /// The gradient is `2 (x - mean) / (N - ddof)` over the values taken, or
    /// `(x - mean) / ((N - ddof) s)` for a standard deviation `s`, and zero
    /// for a NaN passed over.
    pub fn over(self, tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
        let runs = Runs::over(tensor.shape(), &reduced_axes(dim, tensor.ndim())?);
        let shape = runs.output_shape(keepdim);
        let value = match tensor.dtype() {
            DataType::Int32 => return self.of_integers::<i32, f32>(tensor, &runs, shape),
            DataType::Int64 => return self.of_integers::<i64, f64>(tensor, &runs, shape),
            DataType::Bool => return Err(takes_numbers(self.name())),
            float => with_float_type!(float, T => self.of_floats::<T>(tensor, &runs, shape))?,
        };
        if !manual_backward_needed(&[tensor]) {
            return Ok(value);
        }
        let grad_fn = Arc::new(VarianceBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
            runs,
            dispersion: self,
        });
        with_grad_fn(value.requires_grad_(true), grad_fn)
    }

    /// This of each of `runs` of an integer `tensor`, in `shape`.
    fn of_integers<I, T>(self, tensor: &Tensor, runs: &Runs, shape: Shape) -> Result<Tensor>
    where
        I: TensorElement + Into<i64>,
        T: Output + Default,
    {
        let rows = runs.rows(tensor)?;
        let values = rows.values::<I>()?;
        let out: Vec<T> = runs.map(TASK, |run, _: &mut ()| {
            integer_variance(&values[runs.span(run)], self.ddof, self.root)
        });
        Ok(Tensor::from_vec(out, shape, tensor.device()))
    }

    /// This of each of `runs` of a float `tensor`, in `shape`; no gradient.
    ///
    /// Reduced axes that are one block with axes after it are read where they
    /// lie, as columns, when there are columns enough to share out; otherwise
    /// each slice is one run. So is each column where there is nothing to
    /// divide by, and where there is a NaN to pass over: its values are then
    /// gathered without it, at the cost of a copy.
    fn of_floats<T>(self, tensor: &Tensor, runs: &Runs, shape: Shape) -> Result<Tensor>
    where
        T: Element + Output + Default,
    {
        let Self {
            ddof,
            root,
            skips_nan,
        } = self;
        let columns = runs.block().filter(|&[_, len, after]| {
            after >= 8 && runs.count >= 32 && len > ddof && !(skips_nan && holds_nan(tensor))
        });
        let out: Vec<T> = match columns {
            Some(layout) => column_variances(tensor.values::<T>()?, layout, ddof, root),
            None => {
                let rows = runs.rows(tensor)?;
                let values = rows.values::<T>()?;
                runs.map(TASK, |run, kept: &mut Vec<T>| {
                    let run = &values[runs.span(run)];
                    let run = if skips_nan { numbers(run, kept) } else { run };
                    variance_of(run, ddof, root)
                })
            }
        };
        Ok(Tensor::from_vec(out, shape, tensor.device()))
    }

    /// The gradient of `input`, whose dispersion over `runs` this is, at
    /// `grad`, that of the output.
    ///
    /// Each slice goes as one run, widened to float64 -- which holds every
    /// value -- and each slope is rounded once to `T`, the input's dtype.
    fn gradient<T>(self, input: &Tensor, grad: &Tensor, runs: &Runs) -> Result<Tensor>
    where
        T: Output + Default,
    {
        let rows = runs.rows(&input.astype(DataType::Float64)?)?;
        let grad = grad.astype(DataType::Float64)?.contiguous()?;
        let (values, flows) = (rows.values::<f64>()?, grad.values::<f64>()?);
        let how = (self.ddof, self.root);
        type Scratch<T> = (Vec<f64>, Vec<T>);
        let write = |run: usize, row: &mut [T], (kept, slopes): &mut Scratch<T>| {
            let (values, flow) = (&values[runs.span(run)], flows[run]);
            let taken = if self.skips_nan {
                numbers(values, kept)
            } else {
                values
            };
            if taken.len() == values.len() {
                return spread_slopes(values, flow, how, row);
            }
            slopes.clear();
            slopes.resize(taken.len(), T::default());
            spread_slopes(taken, flow, how, slopes);
            let mut found = slopes.iter().copied();
            for (slot, value) in row.iter_mut().zip(values) {
                *slot = if value.is_nan() {
                    T::default()
                } else {
                    found.next().unwrap_or_default()
                };
            }
        };
        runs.fill(TASK, input.device(), write)
    }
}

/// The gradient of a variance over some axes, `2 g (x - mean) / (N - ddof)`
/// at the incoming gradient `g`, or of a standard deviation, `g (x - mean) /
/// sqrt((N - ddof) Σ (x - mean)^2)`, spread back over the reduced axes; where
/// NaNs are skipped the mean and the count are of each slice's values that
/// are not NaN, and a NaN takes zero. Each is the value of the input's dtype
/// nearest the exact one, the deviation taken from the exact mean: from a
/// mean rounded to the dtype, `x - mean` was all rounding where the values
/// sit far from zero against their spread, and a standard deviation's
/// gradient, `g / (2 s)` through the variance's, was three roundings off its
/// own.
struct VarianceBackward {
    input_id: TensorId,
    /// The input, detached.
    input: Tensor,
    runs: Runs,
    dispersion: Dispersion,
}

impl GradientFunction for VarianceBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let (input, runs) = (&self.input, &self.runs);
        let gradient = with_float_type!(input.dtype(), T => {
            self.dispersion.gradient::<T>(input, grad_output, runs)
        })?;
        Ok(FxHashMap::from_iter([(self.input_id, gradient)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{tensor_of, vector};

    fn values(t: &Tensor) -> Vec<f32> {
        t.values().unwrap().to_vec()
    }

    /// Variance does not move when the data does: every shift here is one the
    /// data survives, whole multiples of `2^-12` and offsets of powers of two
    /// up to `2^40`, so that the shifted data is the data shifted and nothing
    /// else, and the answer is the same to the bit.
    #[test]
    fn variance_does_not_move_when_the_data_does() {
        // Deterministic, spread over the whole range, and every value a whole
        // multiple of `2^-12`.
        const STEP: f64 = 0.000_244_140_625; // 2^-12
        let base: Vec<f64> = (0..4096u64)
            .map(|i| ((i.wrapping_mul(2_654_435_761) % 16_384) as i64 - 8_192) as f64 * STEP)
            .collect();
        let variance = |data: Vec<f64>| {
            let variance = var(&vector(data), None, false, true).unwrap();
            variance.values::<f64>().unwrap()[0]
        };
        let reference = variance(base.clone());
        assert!(
            reference > 1.0,
            "the sample should have spread: {reference}"
        );
        for exponent in [10u32, 20, 30, 40] {
            // A shift, not `powi`: its precision is unspecified, and a power of
            // two that is not exactly one is not an exact shift.
            let offset = (1u64 << exponent) as f64;
            let shifted: Vec<f64> = base.iter().map(|v| v + offset).collect();
            assert!(
                shifted.iter().zip(&base).all(|(s, b)| s - offset == *b),
                "2^{exponent} should shift this data exactly"
            );
            let got = variance(shifted);
            assert_eq!(
                got.to_bits(),
                reference.to_bits(),
                "variance moved under an exact shift of 2^{exponent}: {got} against {reference}"
            );
        }
    }

    /// The variance of a run and that of a column are different code. Reducing
    /// a square tensor along each axis in turn runs both over data that is a
    /// transpose of itself, so the two must produce the same numbers.
    #[test]
    fn both_layouts_agree_on_a_transpose() {
        let n = 37;
        let data: Vec<f32> = (0..n * n).map(|i| (i % 13) as f32 * 0.3 - 3.0).collect();
        let mut transposed = vec![0.0f32; n * n];
        for r in 0..n {
            for c in 0..n {
                transposed[c * n + r] = data[r * n + c];
            }
        }
        let a = tensor_of(data, vec![n, n], false);
        let b = tensor_of(transposed, vec![n, n], false);
        for unbiased in [false, true] {
            // `a` reduced along its last axis is `b` reduced along its first.
            let last = values(&var(&a, Some(vec![1]), false, unbiased).unwrap());
            let first = values(&var(&b, Some(vec![0]), false, unbiased).unwrap());
            assert_eq!(last.len(), n);
            assert_eq!(last, first, "unbiased {unbiased}");
        }
    }

    /// Rows are shared out among tasks, and a row is its own whatever the
    /// task: a tall tensor whose rows are all the same must come back with one
    /// value repeated, at a height that leaves a partial task.
    #[test]
    fn a_row_is_the_same_whatever_task_takes_it() {
        let cols = 8;
        let rows = crate::ops::map::PAR_THRESHOLD / cols + 7;
        // Eight values 1.5 apart have the variance 1.5^2 (8^2 - 1) / 12.
        let row: Vec<f32> = (0..cols).map(|i| i as f32 * 1.5 - 2.0).collect();
        let t = tensor_of(row.repeat(rows), vec![rows, cols], false);
        let got = values(&var(&t, Some(vec![1]), false, false).unwrap());
        assert_eq!(got.len(), rows);
        assert!(got.iter().all(|&variance| variance == 11.8125), "{got:?}");
    }

    /// Bessel's correction has nowhere to go on a single sample, and the
    /// answer is NaN rather than a silent zero. Both layouts must say so, and
    /// so must integers.
    #[test]
    fn a_single_sample_is_undefined_when_unbiased() {
        let column = tensor_of(vec![1.0f32, 2.0], vec![2, 1], false);
        let row = tensor_of(vec![1.0f32, 2.0], vec![1, 2], false);
        let whole = tensor_of(vec![1i32, 2], vec![2, 1], false);
        for (tensor, axis) in [(&column, 1), (&row, 0), (&whole, 1)] {
            let variance = var(tensor, Some(vec![axis]), false, true).unwrap();
            assert!(values(&variance).iter().all(|v| v.is_nan()), "{variance:?}");
            // ...and is plain zero when it is not corrected.
            let biased = var(tensor, Some(vec![axis]), false, false).unwrap();
            assert_eq!(values(&biased), [0.0, 0.0]);
        }
    }

    /// Integers are never rounded on their way in: a slice may spread past
    /// 2^53, where a float64 of each would lose what tells them apart.
    #[test]
    fn integers_vary_by_what_they_are() {
        // Two values `d` apart vary by d^2 / 4, and by d^2 / 2 corrected.
        let apart = |low: i64, high: i64| {
            let t = tensor_of(vec![low, high], vec![1, 2], false);
            let read = |t: Tensor| t.values::<f64>().unwrap()[0];
            [
                read(var(&t, Some(vec![1]), false, false).unwrap()),
                read(var(&t, None, false, true).unwrap()),
                read(std(&t, Some(vec![0, 1]), false, false).unwrap()),
            ]
        };
        let odd = (1i64 << 53) + 1;
        assert_eq!(apart(-odd, odd), {
            // (2^54 + 2)^2 / 4 is (2^53 + 1)^2 = 2^106 + 2^54 + 1.
            let square = 2f64.powi(106) + 2f64.powi(54);
            [square, 2.0 * square, 2f64.powi(53)]
        });
        let whole = 2f64.powi(64);
        assert_eq!(
            apart(i64::MIN, i64::MAX),
            [whole * whole / 4.0, whole * whole / 2.0, whole / 2.0]
        );
        assert_eq!(apart(odd, odd + 1), [0.25, 0.5, 0.5]);
    }

    /// With any number of degrees of freedom lost, a slice's squares are taken
    /// over what is left of its values, along rows and down columns, and over
    /// nothing they come to infinity where the values differ and to NaN where
    /// they do not.
    #[test]
    fn any_degrees_of_freedom_may_be_lost() {
        // Three values 0, 1 and 5 about 2 have squares of 14 in all; the sums
        // of three equal ones and of three times as far are 0 and 126.
        let rows = [[0.0, 1.0, 5.0], [7.0, 7.0, 7.0], [3.0, 0.0, 15.0]];
        let squares = [14.0, 0.0, 126.0f64];
        for copies in [1, 40] {
            let count = 3 * copies;
            let row = |i: usize| rows[i % 3];
            let by_row: Vec<f64> = (0..count).flat_map(row).collect();
            let by_column = (0..3).flat_map(|k| (0..count).map(move |i| row(i)[k]));
            let tensors = [
                (tensor_of(by_row, vec![count, 3], false), 1),
                (tensor_of(by_column.collect(), vec![3, count], false), 0),
            ];
            for (tensor, axis) in &tensors {
                for ddof in 0..5 {
                    let left = 3usize.saturating_sub(ddof) as f64;
                    let found = |of: Dispersion| {
                        let found = of.over(tensor, Some(vec![*axis]), false).unwrap();
                        found.values::<f64>().unwrap().to_vec()
                    };
                    let variances = found(Dispersion::variance(ddof));
                    let roots = found(Dispersion::standard_deviation(ddof));
                    for i in 0..count {
                        let want = squares[i % 3] / left;
                        let same = |a: f64, b: f64| a == b || a.is_nan() && b.is_nan();
                        assert!(same(variances[i], want), "{ddof} {axis}: {variances:?}");
                        assert!(same(roots[i], want.sqrt()), "{ddof} {axis}: {roots:?}");
                    }
                }
            }
        }
    }
}
