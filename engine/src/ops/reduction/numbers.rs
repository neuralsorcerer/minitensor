// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The numbers of a run: its elements that are not NaN.

use crate::{
    error::Result,
    ops::{
        arithmetic::exact_sum::Element,
        floats::with_float_type,
        map::{Compaction, SIMD_PAR_CHUNK, compact_into, par_all_chunk, unary_map},
    },
    tensor::Tensor,
};

/// Whether any element of a float `tensor`, in whatever order it holds them,
/// is NaN.
pub(super) fn holds_nan(tensor: &Tensor) -> bool {
    let data = tensor.data();
    data.as_f32_slice().is_some_and(any_nan) || data.as_f64_slice().is_some_and(any_nan)
}

/// Which elements of a float `tensor` are numbers, as booleans in its shape.
pub(super) fn number_mask(tensor: &Tensor) -> Result<Tensor> {
    let mask = with_float_type!(tensor.dtype(), T => {
        Ok(unary_map(tensor.values()?, |value: T| !value.is_nan()))
    })?;
    Ok(Tensor::from_vec(
        mask,
        tensor.shape().clone(),
        tensor.device(),
    ))
}

/// `run` without its NaNs, in order: itself where it holds none, and gathered
/// in `kept` otherwise.
pub(super) fn numbers<'a, I: Element>(run: &'a [I], kept: &'a mut Vec<I>) -> &'a [I] {
    if !any_nan(run) {
        return run;
    }
    keep_numbers(run, kept);
    kept
}

/// Whether any of `values` is NaN: a block at a time across the pool for a
/// long run, each block folded without an early exit, which keeps it
/// vectorized.
fn any_nan<I: Element>(values: &[I]) -> bool {
    !par_all_chunk(values, SIMD_PAR_CHUNK, &|block| {
        block
            .iter()
            .fold(true, |clear, value| clear & !value.wide().is_nan())
    })
}

/// `values` without their NaNs, in order, in `kept`: a long run in bands
/// across the pool, how many each keeps first and then where they go.
fn keep_numbers<I: Element>(values: &[I], kept: &mut Vec<I>) {
    kept.clear();
    let is_number = |value: I| !value.wide().is_nan();
    let Some(&filler) = values.iter().find(|&&value| is_number(value)) else {
        return;
    };
    let numbers = Compaction::count(values.len(), &|places| {
        let band = values[places].iter();
        band.filter(|&&value| is_number(value)).count()
    });
    kept.resize(numbers.total(), filler);
    numbers.fill(kept, 1, &|places, part| {
        let band = &values[places];
        compact_into(part, band.len(), |i| is_number(band[i]), |i| band[i]);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::map::COMPACT_MIN_BAND;

    /// The numbers of a run in their order, to the bit, whichever of them are
    /// NaN and however many bands it is cut into.
    #[test]
    fn numbers_are_kept_in_order() {
        let long = [
            COMPACT_MIN_BAND,
            COMPACT_MIN_BAND + 1,
            3 * COMPACT_MIN_BAND + 7,
        ];
        for len in [0, 1, 2, 17, 1000].into_iter().chain(long) {
            for (every, first) in [
                (1, 0),
                (2, 0),
                (2, 1),
                (7, 3),
                (len.max(1), 0),
                (len + 1, len),
            ] {
                let run: Vec<f32> = (0..len)
                    .map(|i| match i % every == first {
                        true => f32::NAN,
                        false => [i as f32, -0.0, f32::INFINITY][i % 3],
                    })
                    .collect();
                let want: Vec<u32> = (run.iter().filter(|v| !v.is_nan()))
                    .map(|v| v.to_bits())
                    .collect();
                let mut kept = vec![9.0];
                let found = numbers(&run, &mut kept).iter().map(|v| v.to_bits());
                assert_eq!(found.collect::<Vec<_>>(), want, "{len} {every} {first}");
            }
        }
    }
}
