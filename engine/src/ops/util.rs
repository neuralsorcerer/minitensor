// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Small helpers shared across op clusters and their gradient functions.
//!
//! Everything here was previously defined more than once — the same body
//! copied into a forward kernel and again into the matching backward kernel,
//! where the two copies could drift apart without anything noticing.

use crate::{
    device::Device,
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::halfway_f32,
        map::{PAR_CHUNK, par_out_chunks},
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;
use std::sync::atomic::{self, AtomicBool};

/// Whether reading the axes in `order` leaves the elements in the same linear
/// order they are already in -- in which case the reordering is a relabelling
/// and not a copy.
///
/// An axis of extent one contributes nothing to a row-major linear index, so it
/// can be moved anywhere for free; what has to stay put, relative to each
/// other, are the axes with something in them. That is the whole test, and it
/// catches the cases that come up constantly: transposing a row into a column,
/// or moving a batch axis of one out of the way.
///
/// It is worth catching. `cov` of a million observations spent 3.3 ms of its
/// 11 transposing a `(1, n)` matrix into an `(n, 1)` one -- a full strided copy
/// of eight megabytes to produce the bytes it already had.
pub(crate) fn preserves_memory_order(dims: &[usize], order: &[usize]) -> bool {
    let mut previous = 0usize;
    for &axis in order {
        if dims[axis] <= 1 {
            continue;
        }
        if axis < previous {
            return false;
        }
        previous = axis;
    }
    true
}

/// Resolve a possibly negative dimension index against `ndim`, erroring when
/// it falls outside `[-ndim, ndim)`. Shared by the shape, linalg, and
/// reduction clusters.
pub fn normalize_dim(dim: isize, ndim: usize) -> Result<usize> {
    let resolved = if dim < 0 { dim + ndim as isize } else { dim };
    if resolved < 0 || resolved >= ndim as isize {
        // Report what the caller passed, not what it resolved to: `-4` on a
        // 3-D tensor is a mistake about `-4`, and being told that `-1` is out
        // of bounds sends the reader looking for a different bug.
        Err(MinitensorError::dim_out_of_range(dim, ndim))
    } else {
        Ok(resolved as usize)
    }
}

/// Reject an already-resolved dimension that is past the end.
///
/// The counterpart to [`normalize_dim`] for the calls whose `dim` arrived as a
/// `usize` and so cannot be negative: there is nothing to resolve, only a
/// bound to check. It was written out thirteen times before this, which is
/// twelve chances for one of them to report a different message than the rest.
pub(crate) fn check_dim(dim: usize, ndim: usize) -> Result<()> {
    if dim >= ndim {
        return Err(MinitensorError::dim_out_of_range(dim as isize, ndim));
    }
    Ok(())
}

/// [`normalize_dim`] for calls that take more than one dimension, naming the
/// argument at fault.
///
/// `transpose(-5, 1)` used to report the *larger* of the two after resolving
/// both, which named `1` -- the argument that was fine -- as the problem.
pub fn normalize_dim_named(dim: isize, ndim: usize, argument: &'static str) -> Result<usize> {
    let resolved = if dim < 0 { dim + ndim as isize } else { dim };
    if resolved < 0 || resolved >= ndim as isize {
        Err(MinitensorError::dim_out_of_range_with_context(
            dim, ndim, argument,
        ))
    } else {
        Ok(resolved as usize)
    }
}

/// The dtype an *accumulating* reduction reports.
///
/// `sum`, `nansum`, `prod`, `nanprod`, `cumsum` and `cumprod` build a running
/// total, so the output can leave the range of the input long before the input
/// itself is remarkable: summing three billion-ish `int32` values overflows,
/// and the answer that came back was `1705032704` rather than `6000000000`.
/// Narrow integers therefore widen to 64 bits for exactly these operations.
///
/// It is only the accumulating reductions. The extrema, `sort`, `topk` and the
/// medians report a value that was already in the input, so widening them
/// would be noise.
///
/// Floats are unchanged. Promoting `f32` to `f64` would silently alter every
/// existing result and double the memory of the most common reduction in the
/// library.
///
/// `Bool` was already handled this way for `sum` and `cumsum` before this
/// existed, by casting to `Int64` up front -- counting a mask is the usual
/// reason to sum one. `prod` and `cumprod` had been left behind, so
/// `mask.prod()` came back as `Bool`; routing every accumulating reduction
/// through here is what makes them agree.
pub(crate) fn accumulating_dtype(dtype: DataType) -> DataType {
    match dtype {
        DataType::Int32 | DataType::Bool => DataType::Int64,
        other => other,
    }
}

/// How a kernel generic over the dtype adds up the parts of a sum: a float by
/// the ordinary operator, an integer by the wrapping one.
///
/// Rust's `+` on integers panics on overflow when overflow checks are on and
/// wraps when they are not, so an int32 sum that overflows would abort under
/// `cargo test` and wrap in the released wheel. Naming the wrap makes every
/// build give the answer an integer tensor is expected to.
pub(crate) trait Accumulate: Copy {
    /// `self + other`, wrapping for integers.
    fn acc_add(self, other: Self) -> Self;
}

macro_rules! impl_accumulate {
    ($($ty:ty: $add:expr;)*) => {$(
        impl Accumulate for $ty {
            #[inline(always)]
            fn acc_add(self, other: Self) -> Self {
                $add(self, other)
            }
        }
    )*};
}

impl_accumulate! {
    f32: std::ops::Add::add;
    f64: std::ops::Add::add;
    i32: i32::wrapping_add;
    i64: i64::wrapping_add;
}

/// [`pairwise_fold`] over owned accumulator *vectors*.
///
/// `pairwise_fold` wants `Copy`, which a `Vec` is not, so the same halving is
/// spelled out here and moves buffers instead of copying them. `merge` joins
/// two accumulators elementwise.
pub(crate) fn pairwise_fold_vectors<A: Copy>(
    mut partials: Vec<Vec<A>>,
    merge: impl Fn(A, A) -> A,
) -> Vec<A> {
    debug_assert!(!partials.is_empty());
    let mut len = partials.len();
    while len > 1 {
        let mut write = 0;
        let mut read = 0;
        while read + 1 < len {
            let (left, right) = partials.split_at_mut(read + 1);
            for (a, &b) in left[read].iter_mut().zip(right[0].iter()) {
                *a = merge(*a, b);
            }
            partials.swap(write, read);
            write += 1;
            read += 2;
        }
        if read < len {
            partials.swap(write, read);
            write += 1;
        }
        len = write;
    }
    partials.swap_remove(0)
}

/// Bins beyond which a private tally per task costs more than the contention it
/// saves: each task allocates one, and a wide one is a page fault per task.
const TALLY_PRIVATE_BINS: usize = 1 << 16;

/// The smallest run worth handing a task, and how many to aim for.
///
/// Both come from the value count alone -- never from the thread pool --
/// because a weighted tally adds floats, and a sum whose grouping follows the
/// pool answers differently on different machines.
///
/// 131,072 values, from 16,384: a band that short is tens of microseconds,
/// less than the pool costs to wake from Python, and `bincount` of 65,536
/// labels took 170-220us split four ways.
const TALLY_MIN_BAND: usize = 1 << 17;
const TALLY_BANDS: usize = 64;

/// Add each value's contribution into `bins` slots: `fill(first, last,
/// slots)` adds everything in `first..last` into `slots`.
///
/// Each band keeps a private tally and they merge pairwise afterwards, which is
/// what makes this parallel at all: the slots a band touches are scattered, so
/// bands cannot be given disjoint pieces of one output.
pub(crate) fn tally_bands<T, F>(count: usize, bins: usize, zero: T, fill: F) -> Vec<T>
where
    T: Copy + Send + Sync + std::ops::Add<Output = T>,
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    if bins == 0 || count == 0 {
        return vec![zero; bins];
    }
    let band = count.div_ceil(TALLY_BANDS).max(TALLY_MIN_BAND);
    let bands = count.div_ceil(band);
    if bands < 2 || bins > TALLY_PRIVATE_BINS {
        let mut slots = vec![zero; bins];
        fill(0, count, &mut slots);
        return slots;
    }
    let partials = crate::ops::map::par_map_indexed(bands, &|index| {
        let first = index * band;
        let last = (first + band).min(count);
        let mut slots = vec![zero; bins];
        fill(first, last, &mut slots);
        slots
    });
    pairwise_fold_vectors(partials, |a, b| a + b)
}

/// How many terms a block of a long sum takes, whose blocks are then folded
/// pairwise: [`accurate_pair_sum`]'s, a log-sum-exp's and a matrix product's.
pub(crate) const PAIRWISE_BLOCK: usize = 8192;

/// What a magnitude moves by with its number `v`: one, minus one, zero at a
/// zero of either sign, its corner, and NaN at a NaN.
#[inline(always)]
pub(crate) fn sign_of<T: num_traits::Float>(v: T) -> T {
    if v == T::zero() {
        T::zero()
    } else {
        v.signum()
    }
}

/// The place of the first element of `run` that `is` it.
///
/// A block at a time, every element of it asked without a branch, and only the
/// block that holds one searched in order: an element at a time none of it
/// vectorizes. A long block is wider than the lanes a comparison takes, one
/// flag being all it keeps in a register; what is left after the last goes by
/// short ones, as a run of a few dozen elements does.
#[inline(always)]
pub(crate) fn first_place<T: Copy>(run: &[T], is: impl Fn(T) -> bool) -> Option<usize> {
    #[inline(always)]
    fn in_blocks<T: Copy, const BLOCK: usize>(
        run: &[T],
        is: &impl Fn(T) -> bool,
    ) -> std::result::Result<usize, usize> {
        let (blocks, rest) = run.as_chunks::<BLOCK>();
        for (nth, block) in blocks.iter().enumerate() {
            if block.iter().fold(false, |any, &value| any | is(value)) {
                let place = block.iter().position(|&value| is(value));
                return Ok(nth * BLOCK + place.unwrap_or(0));
            }
        }
        Err(run.len() - rest.len())
    }
    let mut searched = 0;
    for blocks in [in_blocks::<T, 64>, in_blocks::<T, 16>] {
        match blocks(&run[searched..], &is) {
            Ok(place) => return Some(searched + place),
            Err(more) => searched += more,
        }
    }
    let place = run[searched..].iter().position(|&value| is(value));
    place.map(|place| searched + place)
}

/// The sum over two slices walked together, parallel when it is worth it.
///
/// `run(a_block, b_block)` reduces one aligned pair of blocks -- `simd_dot_f32`
/// and friends -- and the block results are folded pairwise, which makes the
/// answer depend on the length alone and not on how rayon split the work.
///
/// The blocks are `PAIRWISE_BLOCK` in both the serial and the parallel case, so
/// crossing the parallel threshold does not change the answer. Partials combine
/// through [`Accumulate`], which is what lets an integer dot product take this
/// path too: its accumulation wraps, and `+` on `i32` panics rather than
/// wrapping when overflow checks are on.
pub(crate) fn accurate_pair_sum<T, U, F>(a: &[T], b: &[T], zero: U, run: F) -> U
where
    T: Sync,
    U: Copy + Send + Accumulate,
    F: Fn(&[T], &[T]) -> U + Send + Sync,
{
    debug_assert_eq!(a.len(), b.len());
    if a.len() <= PAIRWISE_BLOCK {
        return run(a, b);
    }
    let partials: Vec<U> = if a.len() >= crate::ops::map::PAR_THRESHOLD {
        let len = a.len();
        crate::parallel::map_tasks(len.div_ceil(PAIRWISE_BLOCK), &|nth| {
            let span = nth * PAIRWISE_BLOCK..(nth * PAIRWISE_BLOCK + PAIRWISE_BLOCK).min(len);
            run(&a[span.clone()], &b[span])
        })
    } else {
        a.chunks(PAIRWISE_BLOCK)
            .zip(b.chunks(PAIRWISE_BLOCK))
            .map(|(x, y)| run(x, y))
            .collect()
    };
    pairwise_fold(partials, zero, |p, q| p.acc_add(q))
}

/// Combine `values` with a fixed binary tree rather than a running total.
///
/// The obvious way to finish a chunked sum is a sequential fold over the
/// partials, and it is deterministic -- but it is also a chain of one rounding
/// error per chunk, so error grows with the number of chunks instead of with
/// its logarithm: relative error on a 10^7-element `f32` sum measured 8.1e-07
/// that way against 1.2e-08 through a tree. A fixed tree keeps that accuracy
/// and makes the result depend on the length alone, never on how the work was
/// scheduled.
///
/// `combine` is passed explicitly because not every accumulator is `Add`:
/// an integer's wraps, and some are pairs.
pub(crate) fn pairwise_fold<U, F>(mut values: Vec<U>, identity: U, combine: F) -> U
where
    U: Copy,
    F: Fn(U, U) -> U,
{
    if values.is_empty() {
        return identity;
    }
    let mut len = values.len();
    while len > 1 {
        let mut write = 0;
        let mut read = 0;
        while read + 1 < len {
            values[write] = combine(values[read], values[read + 1]);
            write += 1;
            read += 2;
        }
        if read < len {
            values[write] = values[read];
            write += 1;
        }
        len = write;
    }
    values[0]
}

/// Sigmoid evaluated through `e^-|x|`, which cannot overflow, so a
/// large-magnitude input saturates to 1 or 0 instead of producing `inf/inf`
/// (NaN). Used by the sigmoid/SiLU forward kernels and their gradients.
///
/// `1 / (1 + e)` for a non-negative `x` and `e / (1 + e)` for a negative one,
/// with the numerator chosen by a select. As a branch on the sign it was
/// mispredicted for half of any mixed-sign input, which cost float64 sigmoid
/// as much again as its exponential.
#[inline]
pub(crate) fn stable_sigmoid_f64(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    std::hint::select_unpredictable(x >= 0.0, 1.0, e) / (1.0 + e)
}

/// The float tensor an integer input is evaluated in, or `None` if it is
/// already a float (or a boolean, which has no width to take).
///
/// `sqrt(4)` is 2 and `sin(1)` is 0.841…; neither has an integer answer, so an
/// op whose value is a real number takes an integer argument by widening it.
/// The result's width follows the rule `mean` already documents -- `int32` to
/// `float32`, `int64` to `float64` -- so a tensor widened by one of these ops
/// lands where the same tensor averaged would. [`narrowed`] gives the result
/// that width.
///
/// Both evaluate in float64, which holds every int32 exactly. Widened to
/// float32 first, an int32 past 2^24 was rounded before the op saw it, and
/// for a periodic function that is not an ulp but the wrong answer:
/// `sin(16777217)` is 0.106, and came out `sin(16777216)`, -0.779. From the
/// exact argument, the result is rounded to float32 once.
///
/// A boolean is left alone. What a mask should mean to a reduction is a
/// question this library has deliberately declined to answer, and answering it
/// here for `sqrt` and nowhere else would be worse than not answering it.
pub(crate) fn widen_integer_input(tensor: &Tensor) -> Result<Option<Tensor>> {
    match tensor.dtype() {
        DataType::Int32 | DataType::Int64 => Ok(Some(tensor.astype(DataType::Float64)?)),
        _ => Ok(None),
    }
}

/// Both operands of a real-valued binary op in float64, when one is an integer
/// and the result `kind` promotes them to is float32; `None` for any other
/// pair.
///
/// Promoted to float32 first, the integer was rounded before the op saw it,
/// so `hypot(16777217, 1)` came out `16777216` where the exact value rounds to
/// `16777218`. In float64 the integer is exact, and the caller rounds the
/// result to float32 once, and records its gradient for the operands as given:
/// these are outside the graph. An int64 beside a float32 is within half a
/// float64 ulp there, far below where float32 rounds.
pub(crate) fn widened_pair(
    lhs: &Tensor,
    rhs: &Tensor,
    kind: crate::ops::binary::BinaryOpKind,
) -> Result<Option<[Tensor; 2]>> {
    let integral = |dtype: DataType| matches!(dtype, DataType::Int32 | DataType::Int64);
    if !(integral(lhs.dtype()) || integral(rhs.dtype()))
        || crate::ops::binary::result_dtype_for_binary_op(lhs.dtype(), rhs.dtype(), kind)?
            != DataType::Float32
    {
        return Ok(None);
    }
    let wide = |operand: &Tensor| operand.detach().astype(DataType::Float64);
    Ok(Some([wide(lhs)?, wide(rhs)?]))
}

/// `result`, of an op on `input` as [`widen_integer_input`] widened it, at
/// the width that input's result takes: an int32's float64 result rounded
/// once to float32. Any other result is as given.
pub(crate) fn narrowed(input: &Tensor, result: Result<Tensor>) -> Result<Tensor> {
    let result = result?;
    if input.dtype() == DataType::Int32 && result.dtype() == DataType::Float64 {
        result.astype(DataType::Float32)
    } else {
        Ok(result)
    }
}

/// [`narrowed`] for an op that is `kind`, whose float64 result is the float
/// nearest the exact value: an int32's result rounded to float32 once, from
/// `widened`, the input as [`widen_integer_input`] widened it -- the float64
/// narrowed, which is that float32 but where the float64 lies halfway
/// between two float32s, and there the exact value's float32. Narrowed with
/// a cast, the float64's own rounding left such a value a float32 ulp out
/// whenever it had landed on the halfway point from the far side.
pub(crate) fn narrowed_as(
    input: &Tensor,
    widened: &Tensor,
    result: Result<Tensor>,
    kind: crate::ops::arithmetic::exact_sum::Activation,
) -> Result<Tensor> {
    narrowed_beside(input, widened, result, &|x, _| {
        crate::ops::arithmetic::exact_sum::exact_f32(x, kind)
    })
}

/// [`narrowed`] for an op whose float64 result is the float nearest its
/// exact value, given `side`: an int32's result rounded to float32 once.
/// Where the float64 lies halfway between two float32s, the exact value may
/// lie on either side of it or on it, and a cast breaks the tie to the even
/// neighbour whichever it is; `side(x, m)` says, as the exact value's order
/// against the halfway point `m` at the widened input `x`, and the float32
/// is the neighbour on that side, or the even one on it.
pub(crate) fn narrowed_by(
    input: &Tensor,
    widened: &Tensor,
    result: Result<Tensor>,
    side: &(dyn Fn(f64, f64) -> std::cmp::Ordering + Sync),
) -> Result<Tensor> {
    narrowed_beside(input, widened, result, &|x, v| {
        let tie = v as f32;
        // The neighbours either side of `v`, the tie being one of them.
        let step = |f: f32, up: bool| {
            let toward = if up { f32::INFINITY } else { f32::NEG_INFINITY };
            if f == toward {
                f
            } else {
                next_toward(f, toward)
            }
        };
        let (below, above) = if f64::from(tie) > v {
            (step(tie, false), tie)
        } else {
            (tie, step(tie, true))
        };
        match side(x, v) {
            std::cmp::Ordering::Less => below,
            std::cmp::Ordering::Greater => above,
            std::cmp::Ordering::Equal => tie,
        }
    })
}

/// [`narrowed`] for an op whose float64 result is the float nearest its
/// exact value: an int32's result rounded to float32 once, each value
/// narrowed but where it lies halfway between two float32s, and there what
/// `beside` gives for its widened input and it.
fn narrowed_beside(
    input: &Tensor,
    widened: &Tensor,
    result: Result<Tensor>,
    beside: &(dyn Fn(f64, f64) -> f32 + Sync),
) -> Result<Tensor> {
    let result = result?;
    if input.dtype() != DataType::Int32 || result.dtype() != DataType::Float64 {
        return Ok(result);
    }
    let (widened, result) = (widened.contiguous()?, result.contiguous()?);
    let (x, wide) = (widened.values::<f64>()?, result.values::<f64>()?);
    let (mut narrow, halfway) = narrowed_values(wide);
    if halfway {
        decide_halfway(&mut narrow, wide, &|place| beside(x[place], wide[place]));
    }
    let shape = result.shape().clone();
    Ok(Tensor::from_vec(narrow, shape, result.device()))
}

/// The float32s nearest the values of `wide`, and whether any of those lies
/// halfway between two float32s.
///
/// Where each is the float64 nearest an exact value, its float32 is the one
/// nearest that value too, but at such a place: there the value may lie on
/// either side, and [`decide_halfway`] asks for it again.
pub(crate) fn narrowed_values(wide: &[f64]) -> (Vec<f32>, bool) {
    let found = AtomicBool::new(false);
    let mut narrow = vec![0f32; wide.len()];
    par_out_chunks(&mut narrow, PAR_CHUNK, &|start, block| {
        let wide = &wide[start..][..block.len()];
        // Two plain passes, several values to an instruction each: the few
        // that may lie halfway, by their last bits or below the normal
        // float32s, are looked at one by one only where there are any.
        let mut suspect = false;
        for (out, &v) in block.iter_mut().zip(wide) {
            *out = v as f32;
        }
        for &v in wide {
            let small = (v != 0.0) & (v.abs() < f64::from(f32::MIN_POSITIVE));
            suspect |= small | ((v.to_bits() & 0x1fff_ffff) == 0x1000_0000);
        }
        if suspect && wide.iter().any(|&v| halfway_f32(v)) {
            found.store(true, atomic::Ordering::Relaxed);
        }
    });
    (narrow, found.into_inner())
}

/// Puts into `narrow`, the [`narrowed_values`] of `wide`, what `exactly` gives
/// for each place where the float64 lies halfway between two float32s: the
/// float32 nearest the exact value there.
pub(crate) fn decide_halfway(
    narrow: &mut [f32],
    wide: &[f64],
    exactly: &(dyn Fn(usize) -> f32 + Sync),
) {
    par_out_chunks(narrow, PAR_CHUNK, &|start, block| {
        for (k, out) in block.iter_mut().enumerate() {
            if halfway_f32(wide[start + k]) {
                *out = exactly(start + k);
            }
        }
    });
}

/// `a b` rounded to float32 once: the float64 product, within half its own
/// ulp of the exact one, narrowed -- but where it lies halfway between two
/// float32s, the neighbour on the side its rounding error says, which a cast
/// would have left to the even one.
#[inline(always)]
pub(crate) fn product_f32(a: f64, b: f64) -> f32 {
    let product = a * b;
    let narrow = product as f32;
    // A tie has its low 29 bits `1000...0` among the normal float32s; below
    // them the cold check takes the subnormals' grid.
    let suspect = (product.to_bits() & 0x1fff_ffff) == 0x1000_0000
        || product.abs() < f64::from(f32::MIN_POSITIVE);
    if !suspect || !halfway_f32(product) {
        return narrow;
    }
    let order = product_order(a, b, product);
    let toward = match order {
        std::cmp::Ordering::Greater => f32::INFINITY,
        std::cmp::Ordering::Less => f32::NEG_INFINITY,
        std::cmp::Ordering::Equal => return narrow,
    };
    // `narrow` is one neighbour of the tie; the other is a step past it.
    let other = next_toward(
        narrow,
        if f64::from(narrow) > product {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        },
    );
    let (low, high) = if f64::from(narrow) > product {
        (other, narrow)
    } else {
        (narrow, other)
    };
    if toward > 0.0 { high } else { low }
}

/// The float32 next to `f` towards `toward`, for a finite `f`.
fn next_toward(f: f32, toward: f32) -> f32 {
    if f == 0.0 {
        return f32::from_bits(1).copysign(toward);
    }
    let bits = f.to_bits();
    f32::from_bits(if (toward > f) == (f > 0.0) {
        bits + 1
    } else {
        bits - 1
    })
}

/// The order of `a b` against `c`, exactly: the product as the float
/// nearest it and that float's error, which together are it while neither
/// overflows nor underflows.
pub(crate) fn product_order(a: f64, b: f64, c: f64) -> std::cmp::Ordering {
    // Far from one, both sides scaled by the same power of two, exactly, so
    // that the error's halves neither underflow nor overflow.
    let magnitude = (a * b).abs();
    let scale = if magnitude < 2f64.powi(-900) {
        2f64.powi(600)
    } else if magnitude > 2f64.powi(900) {
        2f64.powi(-600)
    } else {
        1.0
    };
    let (a, c) = (a * scale, c * scale);
    let product = a * b;
    let error = crate::ops::arithmetic::rounded_once::product_error(a, b, product);
    match product.partial_cmp(&c) {
        Some(std::cmp::Ordering::Equal) | None => {
            error.partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
        }
        Some(order) => {
            // `product` and `c` are floats, so where they differ by at least
            // an ulp of the product, the error, under half of one, cannot
            // close the gap.
            order
        }
    }
}

/// A 0-d float tensor holding `value`, for the scalar coefficients the loss
/// and gradient kernels multiply through (`1/n`, `2/n`, …).
///
/// The shape is `[]`, not `[1]`. Both broadcast against an operand of rank one
/// or more and give the same answer there, but `[1]` also *raises* the rank of
/// a 0-d operand: `count - 1` on a full reduction came back shaped `[1]`, and
/// so did the gradient every backward kernel that reaches for a constant
/// handed to a 0-d input. A gradient has to have its input's shape, so the
/// scalar has to be a scalar.
pub(crate) fn create_scalar_tensor(value: f64, dtype: DataType, device: Device) -> Result<Tensor> {
    let mut data = TensorData::zeros_on_device(1, dtype, device);
    match dtype {
        DataType::Float32 => {
            let slice = data.as_f32_slice_mut().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get mutable f32 slice from scalar")
            })?;
            slice[0] = value as f32;
        }
        DataType::Float64 => {
            let slice = data.as_f64_slice_mut().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get mutable f64 slice from scalar")
            })?;
            slice[0] = value;
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Scalar tensors only supported for floating point types",
            ));
        }
    }

    Ok(Tensor::new(
        Arc::new(data),
        Shape::scalar(),
        dtype,
        device,
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_dims_wrap_and_bounds_error() {
        assert_eq!(normalize_dim(-1, 3).unwrap(), 2);
        assert_eq!(normalize_dim(0, 3).unwrap(), 0);
        assert_eq!(normalize_dim(2, 3).unwrap(), 2);
        assert!(normalize_dim(3, 3).is_err());
        assert!(normalize_dim(-4, 3).is_err());
        assert!(normalize_dim(0, 0).is_err());
    }

    #[test]
    fn stable_sigmoid_saturates_instead_of_producing_nan() {
        // The naive `1/(1 + e^-x)` overflows to `inf` for x <= -710 and then
        // divides inf by inf; these must be plain 0 and 1.
        assert_eq!(stable_sigmoid_f64(-800.0), 0.0);
        assert_eq!(stable_sigmoid_f64(800.0), 1.0);
        assert_eq!(stable_sigmoid_f64(0.0), 0.5);
        // Symmetry: sigmoid(-x) == 1 - sigmoid(x).
        for x in [0.5f64, 1.0, 3.25, 12.0] {
            assert!((stable_sigmoid_f64(-x) - (1.0 - stable_sigmoid_f64(x))).abs() < 1e-15);
        }
    }

    #[test]
    fn create_scalar_tensor_builds_a_zero_dimensional_tensor() {
        let t = create_scalar_tensor(0.25, DataType::Float32, Device::cpu()).unwrap();
        assert!(t.shape().dims().is_empty());
        assert_eq!(t.numel(), 1);
        assert_eq!(t.data().as_f32_slice().unwrap(), &[0.25]);
        assert!(!t.requires_grad());

        let t = create_scalar_tensor(0.25, DataType::Float64, Device::cpu()).unwrap();
        assert_eq!(t.data().as_f64_slice().unwrap(), &[0.25]);

        assert!(create_scalar_tensor(1.0, DataType::Int64, Device::cpu()).is_err());
    }
}
