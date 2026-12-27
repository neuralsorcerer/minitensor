// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The softmax family: each entry's share of its slice's exponentials, or the
//! logarithm of that share, over every entry of the slice or those a mask
//! leaves in; and the gradient of each, all rounded once.

use crate::{
    autograd::{GradientFunction, TensorId, manual_backward_needed, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_sum::{
                Element, LogSum, Output, Share, softmax_row_values, softmax_slopes, softmax_values,
            },
            extended::Pair,
            neg,
            rounded_once::split_uint64,
        },
        bitwise::bitwise_not,
        floats::{
            depth_below, exact_up_to, exponent_at, floats_where_exact, real_dtype, with_float_type,
        },
        map::{VECTOR_F32_PAR_THRESHOLD, par_out_chunks, par_out_chunks_gated},
        simd::EXP_GROUP,
        util::{check_dim, first_place},
    },
    tensor::{DataType, Strides, Tensor, TensorData, TensorElement},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// `e^x` over the sum of the exponentials of `x`'s slice along `dim`, the last
/// axis for `None`: each the float nearest the exact share. Integers are the
/// real numbers they are, their shares float32 for an int32 tensor and float64
/// for an int64 one, and a boolean is refused: so too by the rest of the
/// family. A 0-d tensor is a slice of one. A slice with a NaN is NaN throughout,
/// one whose largest entry is `+inf` shares all of the mass among those, and an
/// entry of `-inf` has none of it.
pub fn softmax(tensor: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    shares("softmax", tensor, None, dim, Share::Fraction)
}

/// The logarithms of the shares [`softmax`] gives, each the float nearest the
/// exact one: `-inf` for an entry without a share.
pub fn log_softmax(tensor: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    shares("log_softmax", tensor, None, dim, Share::Logarithm)
}

/// [`softmax`] over the entries of each slice where `mask`, which broadcasts
/// to `tensor`, is false: those where it is true have no share, whatever they
/// hold.
pub fn masked_softmax(tensor: &Tensor, mask: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    shares("masked_softmax", tensor, Some(mask), dim, Share::Fraction)
}

/// [`log_softmax`] over the entries [`masked_softmax`] shares the mass among.
pub fn masked_log_softmax(tensor: &Tensor, mask: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    shares(
        "masked_log_softmax",
        tensor,
        Some(mask),
        dim,
        Share::Logarithm,
    )
}

/// [`softmax`] of the negated entries: the distribution that favours the
/// smallest.
pub fn softmin(tensor: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    // A negation is exact but for an integer's least, and `!x`, which is
    // `-x - 1`, lies as far from its neighbours as `-x` does.
    let turned = match tensor.dtype() {
        DataType::Float32 | DataType::Float64 => neg(tensor)?,
        DataType::Int32 | DataType::Int64 | DataType::Bool => bitwise_not(tensor)?,
    };
    shares("softmin", &turned, None, dim, Share::Fraction)
}

/// The `share` of each entry of `tensor` in its slice along `dim`, of those
/// that `mask` leaves in, for the function `name`.
fn shares(
    name: &str,
    tensor: &Tensor,
    mask: Option<&Tensor>,
    dim: Option<usize>,
    share: Share,
) -> Result<Tensor> {
    let dtype = real_dtype(name, tensor.dtype())?;
    if let Some(mask) = mask {
        if mask.dtype() != DataType::Bool {
            let refusal = format!("{name} mask must have bool dtype");
            return Err(MinitensorError::invalid_operation(refusal));
        }
        if tensor.device() != mask.device() {
            return Err(MinitensorError::device_mismatch(
                format!("{:?}", tensor.device()),
                format!("{:?}", mask.device()),
            ));
        }
        if &mask.shape().broadcast_with(tensor.shape())? != tensor.shape() {
            return Err(MinitensorError::shape_mismatch(
                mask.shape().dims().to_vec(),
                tensor.shape().dims().to_vec(),
            ));
        }
    }
    let rank = tensor.ndim().max(1);
    let dim = dim.unwrap_or(rank - 1);
    check_dim(dim, rank)?;
    let slices = Slices::along(tensor, dim);
    let numbers = floats_where_exact(tensor, dtype)?;
    let output = with_float_type!(dtype, T => if numbers.dtype() == dtype {
        slices.of_floats::<T>(&numbers, mask, share)
    } else {
        slices.of_whole::<T>(&numbers, mask, share)
    })?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(output);
    }
    let node = SharesBackward {
        input_id: tensor.id(),
        input: tensor.detach(),
        mask: mask.map(Tensor::detach),
        slices,
        share,
    };
    with_grad_fn(output.requires_grad_(true), Arc::new(node))
}

/// The gradient of one of the family. It keeps the input rather than the
/// output: each slope is formed again from the input, as the float nearest its
/// exact value, which the rounded output could not give. An entry left out,
/// which the output does not depend on, has a slope of `+0`.
struct SharesBackward {
    input_id: TensorId,
    input: Tensor,
    mask: Option<Tensor>,
    slices: Slices,
    share: Share,
}

impl GradientFunction for SharesBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let (x, Slices { n, after, .. }) = (&self.input, self.slices);
        let grad_output = grad_output.astype(x.dtype())?;
        let mut data = TensorData::zeros_on_device(x.numel(), x.dtype(), x.device());
        with_mask(x, self.mask.as_ref(), |masked| {
            with_float_type!(x.dtype(), T => {
                let (z, g) = (x.values::<T>()?, grad_output.values::<T>()?);
                let out = data.as_slice_mut::<T>().ok_or_else(no_floats)?;
                softmax_slopes(z, g, out, (n, after), masked, self.share);
                Ok(())
            })
        })?;
        let (shape, dtype, device) = (x.shape().clone(), x.dtype(), x.device());
        let slopes = Tensor::new(Arc::new(data), shape, dtype, device, false);
        Ok(FxHashMap::from_iter([(self.input_id, slopes)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

fn no_floats() -> MinitensorError {
    MinitensorError::internal_error("softmax: no data of the tensor's dtype")
}

/// Slices of `n` entries along the axis `dim`, with `after` entries past it, for
/// each of which one slice runs through a block side by side with the others.
#[derive(Clone, Copy)]
struct Slices {
    dim: usize,
    n: usize,
    after: usize,
}

impl Slices {
    /// The slices of `tensor` along `dim`: of a 0-d one, itself.
    fn along(tensor: &Tensor, dim: usize) -> Self {
        let dims = tensor.shape().dims();
        Self {
            dim,
            n: dims.get(dim).copied().unwrap_or(1),
            after: dims.iter().skip(dim + 1).product(),
        }
    }

    /// The `share` of each entry of `x` that `mask` leaves in: the float
    /// nearest its exact value (see [`softmax_values`]).
    fn of_floats<T: Element + Output + TensorElement>(
        self,
        x: &Tensor,
        mask: Option<&Tensor>,
        share: Share,
    ) -> Result<Tensor> {
        let Self { n, after, .. } = self;
        let (shape, dtype, device) = (x.shape().clone(), x.dtype(), x.device());
        if x.numel() == 0 {
            return Ok(Tensor::zeros(shape, dtype, device, false));
        }
        let mut data = TensorData::uninitialized_on_device(x.numel(), dtype, device);
        if let (Some(z), 1) = (x.data().as_f32_slice(), after) {
            let out = data.as_f32_slice_mut().ok_or_else(no_floats)?;
            let mask = mask.map(|mask| MaskView::of(mask, x)).transpose()?;
            // Enough rows to a task that a short one is not a call of its own.
            let task = EXP_GROUP.div_ceil(n) * n;
            par_out_chunks_gated(out, task, VECTOR_F32_PAR_THRESHOLD, &|first, values| {
                let rows = &z[first..first + values.len()];
                self.of_rows((first, rows), values, mask.as_ref(), share);
            });
        } else {
            let out = data.as_slice_mut::<T>().ok_or_else(no_floats)?;
            with_mask(x, mask, |masked| {
                softmax_values(x.values::<T>()?, out, (n, after), masked, share);
                Ok(())
            })?;
        }
        Ok(Tensor::new(Arc::new(data), shape, dtype, device, false))
    }

    /// The `share` of each entry of the float32 `rows`, slices whose entries
    /// lie next to one another, the first at `first` in the tensor, into `out`:
    /// a run of them in one call built with AVX2 where the CPU has it. See
    /// [`softmax_row_values`].
    ///
    /// Under a mask, each row's entries left out are taken as `-inf`, which has
    /// no share either, and set to theirs once the row is done: none, whatever
    /// the rest are, NaN among them.
    fn of_rows(
        self,
        (first, rows): (usize, &[f32]),
        out: &mut [f32],
        mask: Option<&MaskView<'_>>,
        share: Share,
    ) {
        #[inline(always)]
        fn body(
            Slices { dim, n, .. }: Slices,
            (first, rows): (usize, &[f32]),
            out: &mut [f32],
            mask: Option<&MaskView<'_>>,
            share: Share,
        ) {
            let none = share.none() as f32;
            let mut terms = vec![0.0f64; n];
            let mut kept = vec![0.0f32; if mask.is_some() { n } else { 0 }];
            let rows = rows.chunks_exact(n).zip(out.chunks_exact_mut(n));
            for (r, (row, values)) in rows.enumerate() {
                let left_out = mask.map(|mask| mask.along(dim, first + r * n));
                let row = match &left_out {
                    Some(left_out) => {
                        for (k, (cell, &v)) in kept.iter_mut().zip(row).enumerate() {
                            *cell = if left_out(k) { f32::NEG_INFINITY } else { v };
                        }
                        &kept[..]
                    }
                    None => row,
                };
                softmax_row_values(row, values, &mut terms, share);
                if let Some(left_out) = left_out {
                    for (k, cell) in values.iter_mut().enumerate() {
                        if left_out(k) {
                            *cell = none;
                        }
                    }
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        fn body_avx2(
            slices: Slices,
            rows: (usize, &[f32]),
            out: &mut [f32],
            mask: Option<&MaskView<'_>>,
            share: Share,
        ) {
            body(slices, rows, out, mask, share)
        }
        #[cfg(target_arch = "x86_64")]
        if crate::ops::simd::simd_capabilities().avx2_fma {
            // SAFETY: avx2 and fma were detected on this CPU.
            return unsafe { body_avx2(self, (first, rows), out, mask, share) };
        }
        body(self, (first, rows), out, mask, share)
    }

    /// [`Self::of_floats`] of integers some of which are no `T`: the shares of
    /// how far each lies below the largest its slice has left in.
    ///
    /// No share depends on by how much one lies past the depths that are all of
    /// them a `T` ([`exponent_at`]). A share's own logarithm does: it is formed
    /// again from the depth as it is, `-(depth + log1p(R))` with `R` the others'
    /// exponentials.
    fn of_whole<T: Element + Output + TensorElement>(
        self,
        x: &Tensor,
        mask: Option<&Tensor>,
        share: Share,
    ) -> Result<Tensor> {
        let Self { n, after, .. } = self;
        let (shape, device) = (x.shape(), x.device());
        let depths = self.depths(x, mask)?;
        let near = |depth: &Option<u64>| depth.map_or(T::NEG_INFINITY, exponent_at::<T>);
        let near = Tensor::from_vec(depths.iter().map(near).collect(), shape.clone(), device);
        let output = self.of_floats::<T>(&near, None, share)?;
        let far = |depth: Option<u64>| depth.filter(|&depth| depth > exact_up_to::<T>());
        if share == Share::Fraction || !depths.iter().any(|&depth| far(depth).is_some()) {
            return Ok(output);
        }
        let near = near.values::<T>()?;
        let mut logs = output.values::<T>()?.to_vec();
        let block = n * after;
        par_out_chunks(&mut logs, block, &|first, part| {
            for c in 0..after {
                let places = (c..block).step_by(after);
                if !places.clone().any(|at| far(depths[first + at]).is_some()) {
                    continue;
                }
                let slice = places.clone().map(|at| near[first + at].wide());
                let slice: Vec<f64> = slice.collect();
                let top = first_place(&slice, |depth| depth == 0.0);
                let sum = LogSum::of(&slice, (0.0, top));
                for at in places {
                    if let Some(depth) = far(depths[first + at]) {
                        let (high, low) = split_uint64(depth);
                        let value: T = sum.added_to(Pair(high, low));
                        part[at] = T::narrow(-value.wide());
                    }
                }
            }
        });
        Ok(Tensor::from_vec(logs, shape.clone(), device))
    }

    /// How far each of the integers `x` lies below the largest that `mask`
    /// leaves in of its slice, or None for one it leaves out.
    fn depths(self, x: &Tensor, mask: Option<&Tensor>) -> Result<Vec<Option<u64>>> {
        let Self { n, after, .. } = self;
        let block = (n * after).max(1);
        let whole = x.astype(DataType::Int64)?;
        let values = whole.values::<i64>()?;
        let mut depths = vec![None; values.len()];
        with_mask(x, mask, |masked| {
            par_out_chunks(&mut depths, block, &|first, part| {
                let kept = |at: &usize| !masked.is_some_and(|masked| masked(first + at));
                for c in 0..after {
                    let places = (c..block).step_by(after).filter(kept);
                    let top = places.clone().map(|at| values[first + at]).max();
                    for at in places {
                        part[at] = top.map(|top| depth_below(top, values[first + at]));
                    }
                }
            });
            Ok(())
        })?;
        Ok(depths)
    }
}

/// Runs `run` with what says of each position of `input` whether `mask` leaves
/// it out of its slice: nothing, without a mask.
fn with_mask<R>(
    input: &Tensor,
    mask: Option<&Tensor>,
    run: impl FnOnce(Option<&(dyn Fn(usize) -> bool + Sync)>) -> Result<R>,
) -> Result<R> {
    match mask {
        Some(mask) => {
            let view = MaskView::of(mask, input)?;
            run(Some(&|index| view.at(index)))
        }
        None => run(None),
    }
}

/// A mask over the entries of a tensor, to whose shape it broadcasts: true for
/// one that it leaves out.
struct MaskView<'a> {
    left_out: &'a [bool],
    dims: &'a [usize],
    mask_dims: &'a [usize],
    strides: Strides,
    mask_strides: Strides,
}

impl<'a> MaskView<'a> {
    fn of(mask: &'a Tensor, input: &'a Tensor) -> Result<Self> {
        Ok(Self {
            left_out: mask.values::<bool>()?,
            dims: input.shape().dims(),
            mask_dims: mask.shape().dims(),
            strides: Strides::from_shape(input.shape()),
            mask_strides: Strides::from_shape(mask.shape()),
        })
    }

    /// Where the input's entry at `index` lies in the mask, whose dimensions
    /// stand under the input's last ones, one of extent one under all of a
    /// dimension.
    #[inline]
    fn place(&self, index: usize) -> usize {
        if self.dims == self.mask_dims {
            return index;
        }
        let own = self.dims.iter().zip(self.strides.as_slice()).rev();
        let under = self
            .mask_dims
            .iter()
            .zip(self.mask_strides.as_slice())
            .rev();
        own.zip(under)
            .filter(|&(_, (&extent, _))| extent != 1)
            .map(|((&extent, &stride), (_, &step))| index / stride % extent * step)
            .sum()
    }

    /// Whether the input's entry at `index` is left out.
    #[inline]
    fn at(&self, index: usize) -> bool {
        self.left_out[self.place(index)]
    }

    /// Whether each entry of the input's slice along `dim` that begins at
    /// `start` is left out, by its place in the slice.
    ///
    /// The first is found once a slice, and the others a step apart. Found for
    /// each entry, a broadcast mask's index took a division a dimension: on
    /// eight by eight heads of 256 by 256 scores under one `[256, 256]` mask,
    /// that was most of the time.
    #[inline]
    fn along(&self, dim: usize, start: usize) -> impl Fn(usize) -> bool + 'a {
        // A shorter mask lines up with the input from the right; one of a
        // single entry along `dim`, or none, serves the whole slice.
        let axis = (dim + self.mask_dims.len()).wrapping_sub(self.dims.len());
        let step = match self.mask_dims.get(axis) {
            Some(&extent) if extent > 1 => self.mask_strides.as_slice()[axis],
            _ => 0,
        };
        let (left_out, first) = (self.left_out, self.place(start));
        move |k| left_out[first + k * step]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tensor_of;

    #[test]
    fn a_broadcast_mask_is_read_at_the_entry_above_it() {
        let input = tensor_of(vec![0.0f32; 12], vec![2, 2, 3], false);
        let places = |mask: Vec<usize>| -> Vec<usize> {
            let left_out = vec![false; mask.iter().product()];
            let mask = tensor_of(left_out, mask, false);
            let view = MaskView::of(&mask, &input).unwrap();
            (0..12).map(|index| view.place(index)).collect()
        };
        assert_eq!(places(vec![2, 2, 3]), Vec::from_iter(0..12));
        // One row under both of each block, and one block under both.
        assert_eq!(places(vec![2, 1, 3]), [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5]);
        assert_eq!(places(vec![2, 3]), [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]);
        assert_eq!(places(vec![2, 1]), [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]);
        // A mask of one element, with dimensions and without.
        assert_eq!(places(vec![1, 1]), [0; 12]);
        assert_eq!(places(Vec::new()), [0; 12]);
    }
}
