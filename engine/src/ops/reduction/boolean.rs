// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Reductions of whether elements count as true: whether any do or all, how
//! many, and which. A number does where it is not zero, a NaN among them.

use super::{
    core_impl::reduced_axes,
    fold_impl::{ColumnFold, FEW, join},
    runs_impl::Runs,
    sum_impl::WholeSum,
    whole_impl::{Loops, WholeFold},
};
use crate::{
    error::{MinitensorError, Result},
    ops::map::{
        Compaction, PAR_CHUNK, compact_into, outputs_per_task, par_any_chunk, par_out_chunks_sized,
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

/// Expand `$body` once per dtype, with `$input` bound to the element slice and
/// `$truthy` to the predicate that decides whether one element counts.
///
/// "Counts" is nonzero for the numeric dtypes and the value itself for `Bool`,
/// which is what makes `any`/`all` work on any tensor rather than only on masks.
macro_rules! with_truthy_slice {
    ($tensor:expr, |$input:ident, $truthy:ident| $body:expr) => {{
        macro_rules! arm {
            ($ty:ty, $counts:expr) => {{
                let ($input, $truthy) = ($tensor.values::<$ty>()?, $counts);
                $body
            }};
        }
        match $tensor.dtype() {
            DataType::Float32 => arm!(f32, |v: f32| v != 0.0),
            DataType::Float64 => arm!(f64, |v: f64| v != 0.0),
            DataType::Int32 => arm!(i32, |v: i32| v != 0),
            DataType::Int64 => arm!(i64, |v: i64| v != 0),
            DataType::Bool => arm!(bool, |v: bool| v),
        }
    }};
}

/// Whether every element of `tensor` counts as true, or every one of each
/// slice over the axes `dim`: true of no elements at all.
pub fn all(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let runs = Runs::over(tensor.shape(), &reduced_axes(dim, tensor.ndim())?);
    truths(tensor, &runs, keepdim, true)
}

/// Whether any element of `tensor` counts as true, or any of each slice over
/// the axes `dim`: false of no elements at all.
pub fn any(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let runs = Runs::over(tensor.shape(), &reduced_axes(dim, tensor.ndim())?);
    truths(tensor, &runs, keepdim, false)
}

/// Whether every element of each of `runs` of `tensor` counts as true where
/// `every`, and whether any does otherwise. They are one search, for an element
/// that settles the answer: one that does not count, or one that does.
pub(super) fn truths(tensor: &Tensor, runs: &Runs, keepdim: bool, every: bool) -> Result<Tensor> {
    let (source, inner) = runs.columns(tensor)?;
    let mut out = vec![false; runs.count];
    with_truthy_slice!(&source, |input, truthy| {
        any_along(input, &mut out, [runs.len, inner], |value| {
            truthy(value) != every
        });
    });
    for answer in &mut out {
        *answer ^= every;
    }
    let shape = runs.output_shape(keepdim);
    Ok(Tensor::from_vec(out, shape, tensor.device()))
}

/// How many elements of a run are asked together, without a branch, before
/// the search may stop: enough to fill a few vector registers, and few enough
/// that one which is settled at once reads little more than it has to.
const RUN_BLOCK: usize = 64;

/// Whether any element of each slice of `input`, laid out `[outer, len,
/// inner]`, along the middle axis `settles` it.
///
/// Where the axis is the last, a slice's elements are one run, read until a
/// block of them holds one. Otherwise they are `inner` apart, and whole rows
/// are read, for every slice at once, until none is left open.
fn any_along<T: Copy + Sync>(
    input: &[T],
    out: &mut [bool],
    [len, inner]: [usize; 2],
    settles: impl Fn(T) -> bool + Copy + Sync,
) {
    if len == 0 {
        return;
    }
    if inner == 1 {
        let block = |values: &[T]| values.iter().fold(false, |any, &v| any | settles(v));
        if out.len() < FEW {
            for (run, answer) in input.chunks_exact(len).zip(out) {
                *answer = par_any_chunk(run, PAR_CHUNK, &block);
            }
            return;
        }
        let bytes = size_of_val(input);
        par_out_chunks_sized(out, outputs_per_task(len), bytes, &|start, out| {
            let runs = input[start * len..].chunks_exact(len);
            for (run, answer) in runs.zip(out) {
                *answer = run.chunks(RUN_BLOCK).any(block);
            }
        });
        return;
    }
    let take = |any: &mut [bool], row: &[T]| join(any, row, |any, value| any | settles(value));
    let merge = |any: &mut [bool], other: &[bool]| join(any, other, |any, other| any | other);
    let columns = ColumnFold {
        of_none: false,
        take: &take,
        merge: &merge,
        settled: Some(&|any| any.iter().fold(true, |all, &any| all & any)),
    };
    columns.over(input, out, [len, inner]);
}

/// The index of every element that counts as true, one row per element.
///
/// The result is `[found, ndim]` of `Int64`, in row-major order: row `i` is the
/// multi-index of the `i`-th truthy element, so `result[i]` indexes straight
/// back into the input. A 0-d input gives `[0, 0]` or `[1, 0]` -- there is no
/// index to report, only whether there is a row at all.
///
/// This is the piece boolean masking could not supply. Selecting *values*
/// already worked (`tensor[mask]`, and [`masked_select`] below), but there was
/// no way to learn *where* they were, which is what anything wanting to write
/// back, cross-reference another tensor, or report which sample failed
/// actually needs.
///
/// "Counts as true" is the same predicate `any` and `all` use -- nonzero for
/// the numeric dtypes, the value itself for `Bool` -- because it comes from the
/// same macro. NaN is nonzero, so it counts.
///
/// The output length is not known until the input has been scanned, so the scan
/// happens twice: once to count what each band finds and once to write it. That
/// reads as a pass wasted and is not, because the two passes are not the same
/// size -- the count reads the input and writes nothing, and only the fill
/// writes the rows. It also replaces a second serial pass that unravelled every
/// linear position after the fact; the fill does that as it goes.
pub fn nonzero(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims().to_vec();
    let ndim = dims.len();
    let contiguous = tensor.contiguous()?;

    let (found, flat) = with_truthy_slice!(&contiguous, |input, truthy| {
        let found = Compaction::count(input.len(), &|places| {
            input[places].iter().filter(|&&v| truthy(v)).count()
        });
        let mut flat = vec![0i64; found.total() * ndim];
        found.fill(&mut flat, ndim, &|places, piece| {
            let first = places.start;
            let band = &input[places];
            let mut row = 0usize;
            if ndim == 1 {
                // A position is its own coordinate: no division to unravel.
                compact_into(
                    piece,
                    band.len(),
                    |i| truthy(band[i]),
                    |i| (first + i) as i64,
                );
                return;
            }
            for (offset, &value) in band.iter().enumerate() {
                if !truthy(value) {
                    continue;
                }
                // Unravel right to left, which is the order row-major
                // strides divide in.
                let mut position = first + offset;
                for axis in (0..ndim).rev() {
                    piece[row * ndim + axis] = (position % dims[axis]) as i64;
                    position /= dims[axis];
                }
                row += 1;
            }
        });
        (found.total(), flat)
    });

    let shape = Shape::new(vec![found, ndim]);
    Ok(Tensor::new(
        Arc::new(TensorData::from_vec_i64(flat, tensor.device())),
        shape,
        DataType::Int64,
        tensor.device(),
        false,
    ))
}

/// How many elements count as true, over the axes `dim` or the whole tensor.
///
/// Reported as `Int64` for the reason every accumulating reduction is: a count
/// over a large tensor leaves the range of the thing being counted, and `Bool`
/// has no room for a count at all.
pub fn count_nonzero(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let runs = Runs::over(tensor.shape(), &reduced_axes(dim, tensor.ndim())?);
    truth_counts(tensor, &runs, keepdim)
}

/// How many elements of each of `runs` of `tensor` count as true, in int64.
pub(super) fn truth_counts(tensor: &Tensor, runs: &Runs, keepdim: bool) -> Result<Tensor> {
    // A boolean tensor is its own mask. Copying it into a fresh one cost
    // seven times what the sum did: 0.57ms for four million, against 0.08.
    if tensor.dtype() == DataType::Bool {
        return WholeSum::over(tensor, runs, keepdim);
    }
    // The elements are counted where they lie rather than through a mask: as
    // int64s one was eight times the size of a boolean tensor, and as booleans
    // a second pass.
    let counts = with_truthy_slice!(tensor, |input, truthy| {
        let of_run = |run: &[_]| run.iter().map(|&v| i64::from(truthy(v))).sum::<i64>();
        let take_row = |counts: &mut [i64], row: &[_]| {
            join(counts, row, |count, value| count + i64::from(truthy(value)));
        };
        let loops = Loops {
            of_run: &of_run,
            take_row: &take_row,
        };
        WholeSum::totals(input, runs, loops)
    });
    let shape = runs.output_shape(keepdim);
    Ok(Tensor::from_vec(counts, shape, tensor.device()))
}

/// The values a boolean mask selects, as a 1-D tensor.
///
/// The named form of what `tensor[mask]` already did, which is worth having
/// under the name everyone reaches for -- and it is the same call underneath,
/// so the two cannot drift apart. Differentiable: the gradient scatters back to
/// the positions that were selected.
pub fn masked_select(tensor: &Tensor, mask: &Tensor) -> Result<Tensor> {
    if mask.shape().dims() != tensor.shape().dims() {
        return Err(MinitensorError::invalid_argument(format!(
            "masked_select expects the mask to have the tensor's shape, got {:?} against {:?}",
            mask.shape().dims(),
            tensor.shape().dims()
        )));
    }
    crate::ops::selection::masked_index(tensor, mask)
}

#[cfg(test)]
mod bool_fold_tests {
    use super::*;
    use crate::device::Device;

    fn f32_tensor(data: Vec<f32>, shape: Vec<usize>) -> Tensor {
        let shape = Shape::new(shape);
        Tensor::new(
            Arc::new(TensorData::from_vec::<f32>(
                data,
                DataType::Float32,
                Device::cpu(),
            )),
            shape,
            DataType::Float32,
            Device::cpu(),
            false,
        )
    }

    fn bool_tensor(data: Vec<bool>, shape: Vec<usize>) -> Tensor {
        let shape = Shape::new(shape);
        Tensor::new(
            Arc::new(TensorData::from_vec::<bool>(
                data,
                DataType::Bool,
                Device::cpu(),
            )),
            shape,
            DataType::Bool,
            Device::cpu(),
            false,
        )
    }

    fn out(t: &Tensor) -> Vec<bool> {
        t.data().as_bool_slice().unwrap().to_vec()
    }

    /// Both folds along each axis of the same tensor, against the answer read
    /// off by hand. The two used to be separate implementations in separate
    /// files, so nothing forced them to agree about layout; now they are one
    /// walk and this says what that walk produces.
    #[test]
    fn any_and_all_agree_with_a_hand_reduction_on_every_axis() {
        // 2x3, with a row that is all-nonzero, a row that is all-zero in one
        // column and mixed elsewhere.
        let t = f32_tensor(vec![1.0, 2.0, 3.0, 0.0, 0.0, 4.0], vec![2, 3]);

        assert_eq!(
            out(&any(&t, Some(vec![0]), false).unwrap()),
            vec![true, true, true]
        );
        assert_eq!(
            out(&all(&t, Some(vec![0]), false).unwrap()),
            vec![false, false, true]
        );
        assert_eq!(
            out(&any(&t, Some(vec![1]), false).unwrap()),
            vec![true, true]
        );
        assert_eq!(
            out(&all(&t, Some(vec![1]), false).unwrap()),
            vec![true, false]
        );

        // negative axis resolves the same way
        assert_eq!(
            out(&all(&t, Some(vec![-1]), false).unwrap()),
            out(&all(&t, Some(vec![1]), false).unwrap())
        );

        // keepdim only changes the shape
        let kept = all(&t, Some(vec![1]), true).unwrap();
        assert_eq!(kept.shape().dims(), &[2, 1]);
        assert_eq!(out(&kept), vec![true, false]);

        // whole-tensor
        assert_eq!(out(&any(&t, None, false).unwrap()), vec![true]);
        assert_eq!(out(&all(&t, None, false).unwrap()), vec![false]);
        assert_eq!(all(&t, None, true).unwrap().shape().dims(), &[1, 1]);
    }

    /// An axis of length zero reduces to each fold's identity: `any` of nothing
    /// is false, `all` of nothing is vacuously true. This is the case a scan
    /// written as "stop at the first disagreement" gets right only because it
    /// starts from the identity.
    #[test]
    fn an_empty_axis_reduces_to_the_identity() {
        let t = f32_tensor(Vec::new(), vec![2, 0]);
        assert_eq!(
            out(&any(&t, Some(vec![1]), false).unwrap()),
            vec![false, false]
        );
        assert_eq!(
            out(&all(&t, Some(vec![1]), false).unwrap()),
            vec![true, true]
        );

        // Reducing the *other* axis leaves an empty output, not an identity.
        assert!(out(&any(&t, Some(vec![0]), false).unwrap()).is_empty());
        assert!(out(&all(&t, Some(vec![0]), false).unwrap()).is_empty());

        // ...and so does the whole-tensor form over no elements at all.
        assert_eq!(out(&any(&t, None, false).unwrap()), vec![false]);
        assert_eq!(out(&all(&t, None, false).unwrap()), vec![true]);
    }

    /// Truthiness is "nonzero" for the numeric dtypes and the value itself for
    /// `Bool`. Negative and NaN both count as truthy, being nonzero.
    #[test]
    fn truthiness_is_nonzero_including_negatives_and_nan() {
        let t = f32_tensor(vec![-1.0, f32::NAN, -0.0, 0.0], vec![4]);
        assert_eq!(out(&any(&t, None, false).unwrap()), vec![true]);
        assert_eq!(out(&all(&t, None, false).unwrap()), vec![false]);

        // -0.0 is zero, so a slice of only signed zeros is entirely falsy.
        let zeros = f32_tensor(vec![0.0, -0.0], vec![2]);
        assert_eq!(out(&any(&zeros, None, false).unwrap()), vec![false]);

        let b = bool_tensor(vec![false, true, false, false], vec![2, 2]);
        assert_eq!(
            out(&any(&b, Some(vec![1]), false).unwrap()),
            vec![true, false]
        );
        assert_eq!(
            out(&all(&b, Some(vec![1]), false).unwrap()),
            vec![false, false]
        );
    }

    /// The along-axis fold runs sequentially below the threshold and in
    /// parallel above it. The split is over whole output slabs, so it cannot
    /// change an answer -- which this checks at a size that crosses it, with
    /// the one disagreeing element placed at each end of the scanned axis.
    #[test]
    fn the_parallel_split_does_not_change_the_answer() {
        let rows = crate::ops::map::PAR_THRESHOLD + 3;
        let cols = 4;
        for offender in [0usize, cols - 1] {
            let mut data = vec![1.0f32; rows * cols];
            // one zero per row, at a fixed position along the reduced axis
            for r in 0..rows {
                data[r * cols + offender] = 0.0;
            }
            let t = f32_tensor(data, vec![rows, cols]);

            let alls = out(&all(&t, Some(vec![1]), false).unwrap());
            let anys = out(&any(&t, Some(vec![1]), false).unwrap());
            assert_eq!(alls.len(), rows);
            assert!(alls.iter().all(|&v| !v), "offender at {offender}");
            assert!(anys.iter().all(|&v| v), "offender at {offender}");
        }
    }
}
