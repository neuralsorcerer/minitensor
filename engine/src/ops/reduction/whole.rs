// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The sums and the products of integers and of booleans, in int64, where they
//! wrap: a fold over any axes, a step at a time.

use super::{
    fold_impl::{ColumnFold, TakeRow, fold_runs, join},
    runs_impl::Runs,
};
use crate::{
    error::{MinitensorError, Result},
    ops::simd::simd_capabilities,
    tensor::{DataType, Tensor},
};

/// The loops a fold in int64 takes elements by, of a type of its own for each.
#[derive(Clone, Copy)]
pub(super) struct Loops<'a, I> {
    /// The total of a run of them.
    pub(super) of_run: &'a (dyn Fn(&[I]) -> i64 + Sync),
    /// What takes a row of them into the totals of its columns.
    pub(super) take_row: TakeRow<'a, i64, I>,
}

/// A fold in int64, where it wraps, of integers or of booleans: their sum or
/// their product.
pub(super) trait WholeFold: Sized {
    /// The total of no elements at all.
    const OF_NONE: i64;

    /// The total of two of its totals, or of one and an element.
    fn of_two(total: i64, other: i64) -> i64;

    /// The total of a run.
    fn of_int32(run: &[i32]) -> i64;
    fn of_int64(run: &[i64]) -> i64;
    fn of_bool(run: &[bool]) -> i64;

    /// The total of each of `runs` of `tensor`, which is of no float dtype: an
    /// int64, each axis reduced staying at extent one where `keepdim`.
    fn over(tensor: &Tensor, runs: &Runs, keepdim: bool) -> Result<Tensor> {
        fn totals<F: WholeFold, I: Copy + Sync + Into<i64>>(
            values: &[I],
            of_run: fn(&[I]) -> i64,
            runs: &Runs,
        ) -> Vec<i64> {
            let loops = Loops {
                of_run: &of_run,
                take_row: &take_row::<F, I>,
            };
            F::totals(values, runs, loops)
        }
        let totals = match tensor.dtype() {
            DataType::Int32 => totals::<Self, i32>(tensor.values()?, Self::of_int32, runs),
            DataType::Int64 => totals::<Self, i64>(tensor.values()?, Self::of_int64, runs),
            DataType::Bool => totals::<Self, bool>(tensor.values()?, Self::of_bool, runs),
            dtype @ (DataType::Float32 | DataType::Float64) => {
                return Err(MinitensorError::internal_error(format!(
                    "a fold in int64 of a tensor of {dtype}"
                )));
            }
        };
        let shape = runs.output_shape(keepdim);
        Ok(Tensor::from_vec(totals, shape, tensor.device()))
    }

    /// The total of each of `runs` of the elements `values`, which `loops`
    /// take: a step at a time, the later ones of its own totals.
    fn totals<I: Sync>(values: &[I], runs: &Runs, loops: Loops<'_, I>) -> Vec<i64> {
        let mut steps = runs.steps();
        let Some(layout) = steps.next() else {
            // Over no axis each element is a run.
            return (values.chunks(1).map(loops.of_run)).collect();
        };
        let totals = step::<Self, I>(values, loops, layout);
        let loops = Loops {
            of_run: &Self::of_int64,
            take_row: &take_row::<Self, i64>,
        };
        steps.fold(totals, |totals, layout| {
            step::<Self, i64>(&totals, loops, layout)
        })
    }
}

/// The total of each run of `values`, which hold them as `[before, len,
/// after]` lays them out.
fn step<F: WholeFold, I: Sync>(
    values: &[I],
    loops: Loops<'_, I>,
    [before, len, after]: [usize; 3],
) -> Vec<i64> {
    let mut out = vec![F::OF_NONE; before * after];
    if after != 1 {
        let columns = ColumnFold {
            of_none: F::OF_NONE,
            take: loops.take_row,
            merge: &take_row::<F, i64>,
            settled: None,
        };
        columns.over(values, &mut out, [len, after]);
    } else if len != 0 {
        fold_runs(values, &mut out, len, F::OF_NONE, loops.of_run, &F::of_two);
    }
    out
}

/// Takes a row into the totals of its columns, by a loop built a second time
/// for the wider registers of AVX2.
fn take_row<F: WholeFold, I: Copy + Into<i64>>(totals: &mut [i64], row: &[I]) {
    #[inline(always)]
    fn body<F: WholeFold, I: Copy + Into<i64>>(totals: &mut [i64], row: &[I]) {
        join(totals, row, |total, value| F::of_two(total, value.into()));
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn wide<F: WholeFold, I: Copy + Into<i64>>(totals: &mut [i64], row: &[I]) {
            body::<F, I>(totals, row);
        }
        if simd_capabilities().avx2 {
            // SAFETY: the CPU has the feature the build is for.
            return unsafe { wide::<F, I>(totals, row) };
        }
    }
    body::<F, I>(totals, row);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tensor_of;

    struct Added;

    impl WholeFold for Added {
        const OF_NONE: i64 = 0;
        fn of_two(total: i64, other: i64) -> i64 {
            total.wrapping_add(other)
        }
        fn of_int32(run: &[i32]) -> i64 {
            run.iter().map(|&v| i64::from(v)).sum()
        }
        fn of_int64(run: &[i64]) -> i64 {
            run.iter().copied().fold(0, Self::of_two)
        }
        fn of_bool(run: &[bool]) -> i64 {
            run.iter().filter(|&&v| v).count() as i64
        }
    }

    /// Over any axes, side by side or apart, and of any dtype, each total is
    /// that of its slice, in the shape the reduction gives.
    #[test]
    fn whole_numbers_fold_over_any_axes() {
        let dims = [2usize, 3, 4, 5];
        let values: Vec<i64> = (0..120).map(|i| (i * 7919 + 13) % 1009 - 500).collect();
        let of = |values: Vec<i64>| tensor_of(values, dims.to_vec(), false);
        let truths: Vec<i64> = values.iter().map(|&v| i64::from(v > 0)).collect();
        let narrow = values.iter().map(|&v| v as i32).collect::<Vec<i32>>();
        let held = truths.iter().map(|&v| v == 1).collect::<Vec<bool>>();
        let tensors = [
            (of(values.clone()), &values),
            (tensor_of(narrow, dims.to_vec(), false), &values),
            (tensor_of(held, dims.to_vec(), false), &truths),
        ];
        for axes in [
            vec![0],
            vec![3],
            vec![1, 2],
            vec![0, 2],
            vec![1, 3],
            vec![0, 1, 3],
            vec![0, 1, 2, 3],
            vec![],
        ] {
            let kept = |d: usize| if axes.contains(&d) { 1 } else { dims[d] };
            let kept: Vec<usize> = (0..4).map(kept).collect();
            let left = (0..4).filter(|d| !axes.contains(d)).map(|d| dims[d]);
            let left: Vec<usize> = left.collect();
            for (tensor, values) in &tensors {
                let mut want = vec![0i64; left.iter().product()];
                for (at, value) in values.iter().enumerate() {
                    let (mut rest, mut place, mut scale) = (at, 0, 1);
                    for d in (0..4).rev() {
                        if !axes.contains(&d) {
                            place += rest % dims[d] * scale;
                            scale *= dims[d];
                        }
                        rest /= dims[d];
                    }
                    want[place] += value;
                }
                for (keepdim, shape) in [(true, &kept), (false, &left)] {
                    let runs = Runs::over(tensor.shape(), &axes);
                    let got = Added::over(tensor, &runs, keepdim).unwrap();
                    assert_eq!(got.shape().dims(), shape, "{axes:?}");
                    assert_eq!(got.values::<i64>().unwrap(), want, "{axes:?}");
                }
            }
        }
    }

    /// A fold of nothing is what it starts from, in every place there is.
    #[test]
    fn a_fold_of_nothing_is_its_start() {
        for (dims, axes, want) in [
            (vec![0], vec![0], vec![0]),
            (vec![2, 0], vec![1], vec![0, 0]),
            (vec![0, 3], vec![0], vec![0, 0, 0]),
            (vec![0, 3], vec![1], vec![]),
            (vec![2, 0, 3], vec![0, 2], vec![]),
        ] {
            let tensor = tensor_of::<i64>(vec![], dims.clone(), false);
            let runs = Runs::over(tensor.shape(), &axes);
            let got = Added::over(&tensor, &runs, false).unwrap();
            assert_eq!(got.values::<i64>().unwrap(), want, "{dims:?} {axes:?}");
        }
    }
}
