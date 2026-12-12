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
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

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

/// Sum a float slice in parallel with a result that does not depend on how
/// rayon schedules the work.
///
/// `par_iter().sum()` and `par_chunks(n).map(..).sum()` both look deterministic
/// and are not. Chunking fixes the accumulation order *inside* a chunk, but
/// `sum()` on a parallel iterator folds the chunk partials together in
/// split-and-steal order, which varies between runs. Floating point addition is
/// not associative, so the last bits of the total move with it: summing 10^7
/// `f32` values here produced several distinct results across repeated calls on
/// the same input, which is enough to make a seeded training run
/// irreproducible.
///
/// Collecting the partials first pins them to chunk order -- `collect` on an
/// indexed parallel iterator is order-preserving -- so the combination step is
/// then fully determined by the input length. The extra allocation is one
/// element per chunk (about 1200 floats for a 10^7-element input), which does
/// not measurably change the timing.
///
/// `sum_chunk` may widen (`&[f32] -> f64`), which is how the gradient-norm
/// accumulator squares `f32` parameters into an `f64` total.
///
/// Below [`FOLD_PAR_BYTES`](crate::ops::map::FOLD_PAR_BYTES) the same chunks
/// are summed on the calling thread, in the same order, into the same pairwise
/// combination -- so the answer is bit-for-bit the parallel one, without the
/// pool. Entering the pool from the interpreter's thread averaged 30us under
/// back-to-back calls here, against 5us for its best case: 65536 float64 took
/// 42us through it and 13 without. The crossover is the fold's, 2 MiB.
pub(crate) fn deterministic_par_sum<T, U, F>(data: &[T], chunk: usize, sum_chunk: F) -> U
where
    T: Sync,
    U: Copy + Send + Default + std::ops::Add<Output = U>,
    F: Fn(&[T]) -> U + Send + Sync,
{
    let partials: Vec<U> =
        if std::mem::size_of_val(data) < crate::ops::map::FOLD_PAR_BYTES || data.len() <= chunk {
            data.chunks(chunk).map(&sum_chunk).collect()
        } else {
            let len = data.len();
            crate::parallel::map_tasks(len.div_ceil(chunk), &|nth| {
                sum_chunk(&data[nth * chunk..(nth * chunk + chunk).min(len)])
            })
        };
    pairwise_fold(partials, U::default(), |a, b| a + b)
}

/// The dtype an *accumulating* reduction reports.
///
/// `sum`, `nansum`, `prod`, `cumsum` and `cumprod` build a running total, so
/// the output can leave the range of the input long before the input itself is
/// remarkable: summing three billion-ish `int32` values overflows, and the
/// answer that came back was `1705032704` rather than `6000000000`. Narrow
/// integers therefore widen to 64 bits for exactly these operations.
///
/// It is only the accumulating reductions. `max`, `min`, `argmax` and the
/// quantiles report a value that was already in the input, so widening them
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

/// How a reduction or scan accumulates, per dtype.
///
/// Integer accumulation wraps; float accumulation is the ordinary operator.
/// The distinction has to live somewhere, because the kernels that do the
/// accumulating -- `sum_along_dim`, `prod_along_dim`, the cumulative scans, the
/// lane folds -- are written once and instantiated for every dtype, so a bare
/// `+` in one of them means two different things depending on which type it
/// lands on and which profile it was built under.
///
/// Rust's `+`, `-` and `*` on integers panic on overflow when overflow checks
/// are on and wrap when they are not, so `sum` of an int32 tensor that
/// overflows aborted under `cargo test` and returned a wrapped value from the
/// released wheel. Naming the wrap makes every build agree on the answer the
/// release build was already giving, which is also what an integer tensor is
/// expected to do.
///
/// The float impls are `self + other` and `self * other` exactly, so no
/// summation order and no rounding changes anywhere -- which matters, because
/// the order these kernels accumulate in is pinned by `tests/determinism.rs`.
pub(crate) trait Accumulate: Copy {
    /// `self + other`, wrapping for integers.
    fn acc_add(self, other: Self) -> Self;
    /// `self * other`, wrapping for integers.
    fn acc_mul(self, other: Self) -> Self;
}

macro_rules! impl_accumulate_float {
    ($ty:ty) => {
        impl Accumulate for $ty {
            #[inline(always)]
            fn acc_add(self, other: Self) -> Self {
                self + other
            }
            #[inline(always)]
            fn acc_mul(self, other: Self) -> Self {
                self * other
            }
        }
    };
}

macro_rules! impl_accumulate_int {
    ($ty:ty) => {
        impl Accumulate for $ty {
            #[inline(always)]
            fn acc_add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn acc_mul(self, other: Self) -> Self {
                self.wrapping_mul(other)
            }
        }
    };
}

impl_accumulate_float!(f32);
impl_accumulate_float!(f64);
impl_accumulate_int!(i32);
impl_accumulate_int!(i64);

/// Sum `count` terms produced by `term(k)`, blocked and folded pairwise.
///
/// [`accurate_run_sum`] for sequences that are not a slice: a strided walk down
/// a column, a masked subset, or terms computed on the fly. It also takes the
/// zero explicitly rather than through `Default`, which is what lets the
/// softmax kernels use it -- they are generic over `num_traits::Float`, and
/// `Float` does not imply `Default`.
///
/// Its blocks are `RUN_SUM_CHUNK / 8`, because it can afford them: the partials
/// here are single values, so a million terms leave 976 of them rather than 976
/// *vectors*, which is what made a small block ruinous for the slab form this
/// once had.
/// Eight times shorter blocks means eight times shorter runs inside a lane, and
/// that is the whole remaining error -- it took `softmax` over a million-class
/// axis from 6.9e-7 to 2.5e-8, and measured no slower on any shape.
#[inline]
pub(crate) fn accurate_indexed_sum<U>(count: usize, zero: U, mut term: impl FnMut(usize) -> U) -> U
where
    U: Copy + std::ops::Add<Output = U>,
{
    /// Eight independent chains rather than one, the same split `simd_sum_f32`
    /// uses. It divides the dependent chain -- and so the error growth -- by
    /// eight, and lets the loop vectorize where a single accumulator cannot.
    #[inline(always)]
    fn run<U, F>(from: usize, to: usize, zero: U, term: &mut F) -> U
    where
        U: Copy + std::ops::Add<Output = U>,
        F: FnMut(usize) -> U,
    {
        const LANES: usize = 8;
        let mut lanes = [zero; LANES];
        let whole = from + (to - from) / LANES * LANES;
        let mut k = from;
        while k < whole {
            for (lane, slot) in lanes.iter_mut().enumerate() {
                *slot = *slot + term(k + lane);
            }
            k += LANES;
        }
        let mut acc = zero;
        for slot in lanes {
            acc = acc + slot;
        }
        while k < to {
            acc = acc + term(k);
            k += 1;
        }
        acc
    }

    const BLOCK: usize = RUN_SUM_CHUNK / 8;
    if count <= BLOCK {
        return run(0, count, zero, &mut term);
    }
    let partials: Vec<U> = (0..count)
        .step_by(BLOCK)
        .map(|from| run(from, (from + BLOCK).min(count), zero, &mut term))
        .collect();
    pairwise_fold(partials, zero, |a, b| a + b)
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

/// Combine `values` with a fixed binary tree rather than a running total.
///
/// The obvious way to finish `deterministic_par_sum` is a sequential fold over
/// the partials, and it is deterministic -- but it is also a chain of one
/// rounding error per chunk, so error grows with the number of chunks instead
/// of with its logarithm. That measurably regressed accuracy: relative error on
/// a 10^7-element `f32` sum went from 1.2e-08 to 8.1e-07, because rayon's own
/// `sum()` had been reducing the partials as a tree all along. This keeps the
/// tree and drops only the scheduling dependence, so the result is both stable
/// across runs and as accurate as it was before.
///
/// `combine` is passed explicitly because not every accumulator is `Add`:
/// `nanmean` carries `(sum, count)` pairs through the same fold.
/// Chunk length for [`accurate_run_sum`]. The same 8192 `deterministic_par_sum`
/// uses, so a long run and a whole-tensor reduction accumulate the same way.
pub(crate) const RUN_SUM_CHUNK: usize = 8192;

/// Sum one contiguous run with the accuracy a whole-tensor reduction gets.
///
/// `sum()` over a tensor and `sum(dim=0)` over the same tensor viewed as one
/// axis are the same arithmetic, and they were not the same answer. The first
/// goes through `deterministic_par_sum`, which folds 8192-element partials
/// pairwise, so its error grows like `log n`. The second walked the run with a
/// single `simd_sum`, whose eight accumulator lanes leave the error growing
/// like `n`. Summing 4M positive float32 values, the axis form was **613 times**
/// less accurate than the whole-tensor form on identical data (4.4e-6 against
/// 7.1e-9), and a single long row inside a 2-D reduction had the same problem.
///
/// This is `deterministic_par_sum`'s accumulation without its parallelism,
/// because the caller is already inside a parallel loop over rows: the partials
/// are pinned to chunk order and folded pairwise, so the result depends only on
/// the run length. Short runs go straight to `sum_run`, which is every row of a
/// normal matrix -- the extra allocation only appears once a single run is long
/// enough to need it, where it is amortized over at least 8192 elements.
#[inline]
pub(crate) fn accurate_run_sum<T, U, F>(data: &[T], sum_run: F) -> U
where
    U: Copy + Default + std::ops::Add<Output = U>,
    F: Fn(&[T]) -> U,
{
    if data.len() <= RUN_SUM_CHUNK {
        return sum_run(data);
    }
    let partials: Vec<U> = data.chunks(RUN_SUM_CHUNK).map(&sum_run).collect();
    pairwise_fold(partials, U::default(), |a, b| a + b)
}

/// [`accurate_run_sum`] over two slices walked together, parallel when it is
/// worth it.
///
/// A dot product is a sum like any other and needs the same accumulation, but
/// it reads two runs at once, so it cannot go through the single-slice form.
/// `run(a_block, b_block)` reduces one aligned pair of blocks -- `simd_dot_f32`
/// and friends -- and the block results are folded pairwise, which makes the
/// answer depend on the length alone and not on how rayon split the work.
///
/// The blocks are `RUN_SUM_CHUNK` in both the serial and the parallel case, so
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
    if a.len() <= RUN_SUM_CHUNK {
        return run(a, b);
    }
    let partials: Vec<U> = if a.len() >= crate::ops::map::PAR_THRESHOLD {
        let len = a.len();
        crate::parallel::map_tasks(len.div_ceil(RUN_SUM_CHUNK), &|nth| {
            let span = nth * RUN_SUM_CHUNK..(nth * RUN_SUM_CHUNK + RUN_SUM_CHUNK).min(len);
            run(&a[span.clone()], &b[span])
        })
    } else {
        a.chunks(RUN_SUM_CHUNK)
            .zip(b.chunks(RUN_SUM_CHUNK))
            .map(|(x, y)| run(x, y))
            .collect()
    };
    pairwise_fold(partials, zero, |p, q| p.acc_add(q))
}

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

/// `log(exp(a) + exp(b))`, without forming either exponential.
///
/// One implementation for every caller that needs it -- the elementwise
/// `logaddexp`, the CTC forward-backward, and the cumulative form. There were
/// two before, and they were not equally right.
///
/// `ln_1p` rather than `ln` of the sum is the whole point. Writing it as
/// `max + ln(exp(a - max) + exp(b - max))` adds a number near 1 to a tiny one
/// and then takes the logarithm, so the tiny one is rounded away entirely:
/// `logaddexp(1e-20, -39)` came back as `1e-20` where the answer is `1.15e-17`,
/// three orders out. `ln(1 + x)` evaluated as `ln_1p(x)` keeps it.
///
/// The infinite guard is not decoration either. Without it `+inf` against
/// `+inf` reaches `inf - inf`, which is NaN, and a sum of two certainties comes
/// back as no answer at all.
///
/// The exponent is the exact difference, a two-sum's pair, where rounding it
/// put its error into the power. And where `e^a + e^b` is near one the sum
/// `high + log1p(...)` cancels to a number many times smaller than its terms,
/// which a float64 `log1p` leaves with an ulp of the larger: `logaddexp` at
/// `(-0.7, -0.69)` was some 270 ulps out, and of equal operands near `-log 2`
/// thousands. Those few are formed again with the terms carried as pairs; see
/// [`crate::ops::arithmetic::extended`].
#[inline]
pub(crate) fn log_add_exp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let (high, low) = if a > b { (a, b) } else { (b, a) };
    if high.is_infinite() {
        // `+inf` swallows anything; `-inf` here means both were `-inf`, and
        // the log of nothing at all is still `-inf`.
        return high;
    }
    let rest = crate::ops::activation::exp_difference(low, high).ln_1p();
    let value = high + rest;
    if value.abs() < rest {
        cancelled_log_add_exp(high, low).unwrap_or(value)
    } else {
        value
    }
}

/// [`log_add_exp`] where its sum cancelled: `high + log1p(exp(low - high))`
/// with the difference, the power and the logarithm carried as pairs, and the
/// sum rounded once. `None` past where the pairs reach, a difference below
/// -700, whose power no float64 sum can hold beside a `high` it cancels.
#[cold]
fn cancelled_log_add_exp(high: f64, low: f64) -> Option<f64> {
    use crate::ops::arithmetic::extended::{self, Pair};
    use crate::ops::arithmetic::rounded_once::two_sum;
    #[inline(always)]
    fn body<const FMA: bool>(high: f64, low: f64) -> f64 {
        let (d, e) = two_sum(low, -high);
        let rest = extended::ln_1p::<FMA>(extended::exp::<FMA>(Pair(d, e)));
        let (sum, error) = two_sum(high, rest.0);
        sum + (error + rest.1)
    }
    let d = low - high;
    if d.is_nan() || d < -700.0 {
        return None;
    }
    Some(extended::fused!(body(high: f64, low: f64) -> f64))
}

/// Map a linear index into an output tensor onto the corresponding element of
/// a mask that broadcasts against it.
///
/// Used by the masked softmax / log-softmax kernels and their gradients, which
/// must agree exactly on which mask element governs which output position.
pub(crate) fn broadcast_mask_index(
    linear_idx: usize,
    output_dims: &[usize],
    output_strides: &[usize],
    mask_dims: &[usize],
    mask_strides: &[usize],
) -> usize {
    if mask_dims.is_empty() {
        return 0;
    }

    let output_ndim = output_dims.len();
    let mask_ndim = mask_dims.len();
    let mut mask_index = 0usize;

    for i in 0..mask_ndim {
        let output_dim_idx = output_ndim - 1 - i;
        let mask_dim_idx = mask_ndim - 1 - i;
        let stride = output_strides[output_dim_idx];
        let coord = linear_idx
            .checked_div(stride)
            .map_or(0, |quotient| quotient % output_dims[output_dim_idx]);
        let mask_dim = mask_dims[mask_dim_idx];
        let mask_coord = if mask_dim == 1 { 0 } else { coord };
        mask_index += mask_coord * mask_strides[mask_dim_idx];
    }

    mask_index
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
/// result to float32 once. An int64 beside a float32 is within half a
/// float64 ulp there, far below where float32 rounds.
pub(crate) fn widened_pair(
    lhs: &Tensor,
    rhs: &Tensor,
    kind: crate::ops::binary::BinaryOpKind,
) -> Result<Option<(Tensor, Tensor)>> {
    let integral = |dtype: DataType| matches!(dtype, DataType::Int32 | DataType::Int64);
    if !(integral(lhs.dtype()) || integral(rhs.dtype()))
        || crate::ops::binary::result_dtype_for_binary_op(lhs.dtype(), rhs.dtype(), kind)?
            != DataType::Float32
    {
        return Ok(None);
    }
    Ok(Some((
        lhs.astype(DataType::Float64)?,
        rhs.astype(DataType::Float64)?,
    )))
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
    let result = result?;
    if input.dtype() != DataType::Int32 || result.dtype() != DataType::Float64 {
        return Ok(result);
    }
    let (widened, wide) = (widened.contiguous()?, result.contiguous()?);
    let (Some(x), Some(values)) = (widened.data().as_f64_slice(), wide.data().as_f64_slice())
    else {
        return result.astype(DataType::Float32);
    };
    let narrow = crate::ops::arithmetic::exact_sum::narrowed_values(x, values, kind);
    Ok(Tensor::new(
        std::sync::Arc::new(TensorData::from_vec(
            narrow,
            DataType::Float32,
            wide.device(),
        )),
        wide.shape().clone(),
        DataType::Float32,
        wide.device(),
        false,
    ))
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
    side: &dyn Fn(f64, f64) -> std::cmp::Ordering,
) -> Result<Tensor> {
    let result = result?;
    if input.dtype() != DataType::Int32 || result.dtype() != DataType::Float64 {
        return Ok(result);
    }
    let (widened, wide) = (widened.contiguous()?, result.contiguous()?);
    let (Some(x), Some(values)) = (widened.data().as_f64_slice(), wide.data().as_f64_slice())
    else {
        return result.astype(DataType::Float32);
    };
    let narrow: Vec<f32> = (values.iter().zip(x))
        .map(|(&v, &x)| {
            let tie = v as f32;
            if !crate::ops::arithmetic::exact_sum::halfway_f32(v) {
                return tie;
            }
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
        .collect();
    Ok(Tensor::new(
        std::sync::Arc::new(TensorData::from_vec(
            narrow,
            DataType::Float32,
            wide.device(),
        )),
        wide.shape().clone(),
        DataType::Float32,
        wide.device(),
        false,
    ))
}

/// `a b` of a float32 `a` and a float64 `b`, rounded to float32 once: the
/// float64 product, within half its own ulp of the exact one, narrowed --
/// but where it lies halfway between two float32s, the neighbour on the side
/// its rounding error says, which a cast would have left to the even one.
#[inline(always)]
pub(crate) fn product_f32(a: f32, b: f64) -> f32 {
    let product = f64::from(a) * b;
    let narrow = product as f32;
    // A tie has its low 29 bits `1000...0` among the normal float32s; below
    // them the cold check takes the subnormals' grid.
    let suspect = (product.to_bits() & 0x1fff_ffff) == 0x1000_0000
        || product.abs() < f64::from(f32::MIN_POSITIVE);
    if !suspect || !crate::ops::arithmetic::exact_sum::halfway_f32(product) {
        return narrow;
    }
    let order = product_order(f64::from(a), b, product);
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
    fn broadcast_mask_index_maps_output_positions_onto_a_broadcast_mask() {
        // output [2, 3] with a [1, 3] mask: both rows read the same mask row.
        let out_dims = [2usize, 3];
        let out_strides = [3usize, 1];
        let mask_dims = [1usize, 3];
        let mask_strides = [3usize, 1];
        let got: Vec<usize> = (0..6)
            .map(|i| broadcast_mask_index(i, &out_dims, &out_strides, &mask_dims, &mask_strides))
            .collect();
        assert_eq!(got, vec![0, 1, 2, 0, 1, 2]);

        // A rank-0 mask always selects its single element.
        assert_eq!(
            broadcast_mask_index(5, &out_dims, &out_strides, &[], &[]),
            0
        );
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
