// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Where the gradient of a value read from a slice goes: an extremum's, or a
//! median's.
//!
//! Where a place is reported beside the value the gradient goes to the element
//! there, so that the value, the place and the gradient name the same one.
//! Where none is there is no such element to name, and every one equal to the
//! value takes an equal part. Both are subgradients of a function that has no
//! derivative at a tie.

use super::runs_impl::{LIGHT_TASK, Runs};
use crate::{
    autograd::{GradientFunction, TensorId, manual_backward_needed, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::{Element, Output, over_count},
        floats::with_float_type,
        map::{items_per_task, par_map_indexed, par_out_chunks},
        shape_ops::gathered,
    },
    tensor::Tensor,
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// The element of each of `runs` of `tensor`, over axes side by side, that
/// stands at its place of `places`, each reduced axis staying at extent one
/// where `keepdim`, and the places in the same shape. The gradient of an
/// element goes to where it stands.
pub(super) fn elements_at(
    tensor: &Tensor,
    runs: &Runs,
    places: Vec<i64>,
    keepdim: bool,
) -> Result<(Tensor, Tensor)> {
    let Some([_, len, after]) = runs.block() else {
        return Err(MinitensorError::internal_error(
            "a run over axes that lie apart has no one axis to have places along",
        ));
    };
    let shape = runs.output_shape(keepdim);
    let values = gathered(tensor, [len, after], &places, shape.clone())?;
    Ok((values, Tensor::from_vec(places, shape, tensor.device())))
}

/// `values`, read from each of `runs` of `input` and reported without their
/// places, with their gradient. NaNs were passed over where `skips_nan`, and
/// a value is NaN there only where a run has no number, none of whose elements
/// it was read from.
pub(super) fn with_tied_grad(
    values: Tensor,
    input: &Tensor,
    runs: Runs,
    skips_nan: bool,
) -> Result<Tensor> {
    if !(input.dtype().is_float() && manual_backward_needed(&[input])) {
        return Ok(values);
    }
    let grad_fn = Arc::new(TiedBackward {
        input_id: input.id(),
        input: input.detach(),
        values: values.detach(),
        runs,
        skips_nan,
    });
    with_grad_fn(values.requires_grad_(true), grad_fn)
}

/// The gradient [`with_tied_grad`] records.
struct TiedBackward {
    input_id: TensorId,
    /// The input and the values read from it, detached.
    input: Tensor,
    values: Tensor,
    runs: Runs,
    skips_nan: bool,
}

impl GradientFunction for TiedBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let gradient = with_float_type!(self.input.dtype(), T => self.shares::<T>(grad_output))?;
        Ok(FxHashMap::from_iter([(self.input_id, gradient)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

impl TiedBackward {
    /// Each element's part of `grad`, one value for each run.
    fn shares<T>(&self, grad: &Tensor) -> Result<Tensor>
    where
        T: Element + Output + Default + PartialOrd,
    {
        let grad = grad.astype(T::DTYPE)?.contiguous()?;
        let (source, after) = self.runs.columns(&self.input)?;
        let shares = spread_over_ties(
            source.values::<T>()?,
            [self.values.values()?, grad.values()?],
            [self.runs.len, after],
            !self.skips_nan,
        );
        let shares = Tensor::from_vec(shares, source.shape().clone(), source.device());
        self.runs.restored_columns(&shares)
    }
}

/// Whether `element` is one a slice whose value is `value` was read from:
/// equal to it, or a NaN where it is NaN and `nans_read`. `x != x` holds
/// only for NaN.
///
/// The tests are combined without branching, so that a row of them runs in
/// vector lanes.
#[allow(clippy::eq_op)]
#[inline(always)]
fn read_from<T: Copy + PartialOrd>(element: T, value: T, nans_read: bool) -> bool {
    (element == value) | (nans_read & (value != value) & (element != element))
}

/// The part each element of `x` takes of its slice's entry of `grad`: slices of
/// `len` elements `inner` apart, whose values and gradients `value` and `grad`
/// hold, one for each. An element its slice's value was read from takes the
/// float nearest the gradient over the number of them, and any other nothing,
/// of an infinite or NaN gradient too.
///
/// The input is taken a band of whole rows at a time, the elements of a row
/// side by side: once to count each slice's elements read, and once more
/// to give them their shares.
fn spread_over_ties<T: Element + Output + Default + PartialOrd>(
    x: &[T],
    [value, grad]: [&[T]; 2],
    [len, inner]: [usize; 2],
    nans_read: bool,
) -> Vec<T> {
    let mut out = vec![T::default(); x.len()];
    if len == 0 || inner == 0 {
        return out;
    }
    let rows = x.len() / inner;
    let band = items_per_task(LIGHT_TASK, inner);
    // Each run of a band's rows that lies in one slice, as the slice, its
    // first row and the row past its last.
    let runs = |first: usize, last: usize| {
        let (mut row, mut slice) = (first, first / len);
        std::iter::from_fn(move || {
            (row < last).then(|| {
                let end = ((slice + 1) * len).min(last);
                let run = (slice, row, end);
                (row, slice) = (end, slice + 1);
                run
            })
        })
    };
    let counted = par_map_indexed(rows.div_ceil(band), &|task| {
        let (first, last) = (task * band, ((task + 1) * band).min(rows));
        // A band is of `LIGHT_TASK` rows at the most, so its counts fit in 32
        // bits, which take twice the lanes 64 would.
        let start = first / len;
        let mut counts = vec![0u32; ((last - 1) / len + 1 - start) * inner];
        for (slice, row, end) in runs(first, last) {
            let elements = &x[row * inner..end * inner];
            let tally = &mut counts[(slice - start) * inner..][..inner];
            if inner == 1 {
                let value = value[slice];
                tally[0] += elements
                    .iter()
                    .map(|&element| u32::from(read_from(element, value, nans_read)))
                    .sum::<u32>();
                continue;
            }
            let values = &value[slice * inner..][..inner];
            for row in elements.chunks_exact(inner) {
                for ((count, &element), &value) in tally.iter_mut().zip(row).zip(values) {
                    *count += u32::from(read_from(element, value, nans_read));
                }
            }
        }
        (start, counts)
    });
    let mut counts = vec![0u64; value.len()];
    for (start, part) in counted {
        for (total, count) in counts[start * inner..].iter_mut().zip(part) {
            *total += u64::from(count);
        }
    }
    let shares: Vec<T> = counts
        .iter()
        .zip(grad)
        // A slice nothing was read from has no element to take its share.
        .map(|(&count, &g)| over_count(g, count))
        .collect();
    par_out_chunks(&mut out, band * inner, &|offset, chunk| {
        let first = offset / inner;
        for (slice, row, end) in runs(first, first + chunk.len() / inner) {
            let cells = &mut chunk[(row - first) * inner..(end - first) * inner];
            let elements = &x[row * inner..end * inner];
            // Every cell is written, the share or zero, so that the row is a
            // select in vector lanes rather than a branch at each cell.
            let zero = T::default();
            if inner == 1 {
                let (value, share) = (value[slice], shares[slice]);
                for (cell, &element) in cells.iter_mut().zip(elements) {
                    *cell = if read_from(element, value, nans_read) {
                        share
                    } else {
                        zero
                    };
                }
                continue;
            }
            let values = &value[slice * inner..][..inner];
            let given = &shares[slice * inner..][..inner];
            for (cells, row) in cells
                .chunks_exact_mut(inner)
                .zip(elements.chunks_exact(inner))
            {
                for (((cell, &element), &value), &share) in
                    cells.iter_mut().zip(row).zip(values).zip(given)
                {
                    *cell = if read_from(element, value, nans_read) {
                        share
                    } else {
                        zero
                    };
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tensor_of;

    /// The elements at a place of each run, with the places, in the shape the
    /// reduction gives; of runs over axes that lie apart there are none.
    #[test]
    fn elements_are_read_at_their_places() {
        let tensor = tensor_of((0..12i64).collect(), vec![2, 3, 2], false);
        let read = |tensor: &Tensor| tensor.values::<i64>().unwrap().to_vec();
        for (axes, places, values, shapes) in [
            (
                vec![1],
                vec![2, 0, 1, 2],
                vec![4, 1, 8, 11],
                [vec![2, 1, 2], vec![2, 2]],
            ),
            (vec![1, 2], vec![5, 2], vec![5, 8], [vec![2, 1, 1], vec![2]]),
            (vec![0, 1, 2], vec![7], vec![7], [vec![1; 3], vec![]]),
        ] {
            let runs = Runs::over(tensor.shape(), &axes);
            for (keepdim, shape) in [true, false].into_iter().zip(shapes) {
                let (elements, at) = elements_at(&tensor, &runs, places.clone(), keepdim).unwrap();
                assert_eq!(read(&elements), values, "{axes:?}");
                assert_eq!(read(&at), places, "{axes:?}");
                assert_eq!(elements.shape().dims(), shape, "{axes:?}");
                assert_eq!(at.shape().dims(), shape, "{axes:?}");
            }
        }
        let apart = Runs::over(tensor.shape(), &[0, 2]);
        assert!(elements_at(&tensor, &apart, vec![0; 3], false).is_err());
    }

    /// Slices of three elements, two apart: each tie takes its part, whether
    /// numbers or NaN are read, and an element that is not read takes nothing
    /// of an infinite gradient.
    #[test]
    fn ties_share_evenly_and_others_take_nothing() {
        let nan = f64::NAN;
        let x = [1.0, 5.0, 1.0, nan, 0.5, nan, 2.0, -0.0, 7.0, 0.0, 1.0, 3.0];
        let value = [1.0, nan, 7.0, 0.0];
        let grad = [3.0, 1.0, f64::INFINITY, -1.0];
        let shares = spread_over_ties(&x, [&value, &grad], [3, 2], true);
        let inf = f64::INFINITY;
        let want = [1.5, 0.0, 1.5, 0.5, 0.0, 0.5, 0.0, -0.5, inf, -0.5, 0.0, 0.0];
        assert_eq!(shares, want);
        // Passed over, the NaNs are read by none.
        let shares = spread_over_ties(&x, [&value, &grad], [3, 2], false);
        assert_eq!(shares[1..6], [0.0, 1.5, 0.0, 0.0, 0.0]);
    }
}
