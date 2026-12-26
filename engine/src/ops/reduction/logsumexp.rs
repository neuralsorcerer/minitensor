// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The logarithm of a sum of exponentials, and its gradient, each rounded
//! once.

use super::{
    core_impl::{reduced_axes, takes_numbers},
    fold_impl::each_slab,
    greatest_impl::{Extremum, Ordered},
    runs_impl::Runs,
};
use crate::{
    autograd::{LogSumExpBackward, manual_backward_needed, with_grad_fn},
    error::Result,
    ops::{
        activation::{CarriedSum, ShiftedExp, exp_columns_into, log1p_of_rest},
        arithmetic::{
            exact_sum::{Element, Output, entropy_slopes, exp_rest, logsumexp_value},
            extended::Pair,
        },
        floats::with_float_type,
        map::{par_map_indexed, unary_map},
        util::{
            PAIRWISE_BLOCK, first_place, narrowed, pairwise_fold, pairwise_fold_vectors,
            widen_integer_input,
        },
    },
    tensor::{DataType, Tensor},
};
use std::{borrow::Cow, sync::Arc};

/// The logarithm of the sum of `exp` of `tensor` over `dim`, over every axis
/// for `None`: each the float nearest the exact one, whatever the axes and
/// whether or not a gradient is wanted. Of nothing it is `log 0`, minus
/// infinity; of a zero of either sign alone it is `log 1`, `+0`. A boolean is
/// refused.
///
/// The gradient is its own, the softmax times the output's: see
/// [`softmax_times`]. Composed from `sub`, `exp`, `sum` and `log1p` in the
/// input's dtype, the value rounded every term to float32 for a float32
/// input, took its exponents of rounded differences, and kept nothing of a
/// sum that cancelled -- a float64 `logsumexp` of normalised
/// log-probabilities, with a gradient wanted, was 1e16 ulps out.
pub fn logsumexp(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    // An integer argument widens rather than being refused: the answer is a
    // real number, as a mean's and a norm's is.
    if let Some(widened) = widen_integer_input(tensor)? {
        return narrowed(tensor, logsumexp(&widened, dim, keepdim));
    }
    if !tensor.dtype().is_float() {
        return Err(takes_numbers("logsumexp"));
    }
    let axes = reduced_axes(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    let (shape, device) = (runs.output_shape(keepdim), tensor.device());
    let value = with_float_type!(tensor.dtype(), T => {
        Ok(Tensor::from_vec(run_values::<T>(tensor, &runs)?, shape, device))
    })?;
    if !manual_backward_needed(&[tensor]) {
        return Ok(value);
    }
    let grad_fn = Arc::new(LogSumExpBackward {
        input_id: tensor.id(),
        input: tensor.detach(),
        dims: axes.into_vec(),
    });
    with_grad_fn(value.requires_grad_(true), grad_fn)
}

/// The log-sum-exp of each of `runs` of a `tensor` of `T`.
///
/// Each is `max + ln(sum(exp(x - max)))`, a non-finite maximum being the answer
/// itself: a run with a NaN gives NaN, one with a `+inf` that, and one of
/// `-inf` throughout `-inf`. Axes side by side are one axis of the tensor as it
/// stands, whose runs are taken beside one another by [`lse_columns`]; others
/// are brought together behind the rest, each run by itself for [`lse_run`] --
/// and so is a float64 axis with others behind it, whose exponentials are taken
/// as pairs.
///
/// A slab is done whole on one thread, or spread across the pool where there
/// are too few of them. Both cut it into the same pieces and fold them the same
/// way, so which it is changes the time and not the answer.
fn run_values<T: ShiftedExp + Ordered>(tensor: &Tensor, runs: &Runs) -> Result<Vec<T>> {
    let (source, inner) = match runs.block() {
        Some([_, _, after]) if after != 1 && T::CARRIES => (Cow::Owned(runs.rows(tensor)?), 1),
        _ => runs.columns(tensor)?,
    };
    let values = source.values::<T>()?;
    if runs.len == 1 {
        // The logarithm of its own exponential, which is `+0` of either zero.
        return Ok(unary_map(values, |x| x + T::zero()));
    }
    let mut out = vec![T::neg_infinity(); runs.count];
    each_slab(
        values,
        &mut out,
        [runs.len, inner],
        shared_from::<T>(),
        &|slab, out, _: &mut (), spread| {
            if T::CARRIES || inner == 1 {
                out[0] = lse_run(slab, spread);
            } else {
                lse_columns(slab, out, spread);
            }
        },
    );
    Ok(out)
}

/// `logsumexp`'s gradient: `grad`, one value for each slice of `input` over
/// the axes in `dims`, times the slice's softmax, each the float nearest the
/// exact product. The slopes of a slice are cross entropy's against no target
/// at a weight and a count of one, `g p` -- see `exact_sum::entropy_slopes`.
/// A rounded softmax times `g` rounded twice, and a quarter of float32's
/// slopes were an ulp off. A slice of `-inf` throughout takes the zeros
/// `softmax` takes there, times `g`.
pub(crate) fn softmax_times(input: &Tensor, dims: &[usize], grad: &Tensor) -> Result<Tensor> {
    /// The slopes of the elements of each of `runs`, in the input's shape.
    fn slopes<T: ShiftedExp + Element + Output>(
        input: &Tensor,
        runs: &Runs,
        grad: &Tensor,
    ) -> Result<Tensor> {
        let rows = runs.rows(input)?;
        let flows = grad.astype(DataType::Float64)?.contiguous()?;
        let (flows, one) = (flows.values::<f64>()?, (1.0, 0.0));
        let targets = vec![runs.len; runs.count];
        let shifted = <T as ShiftedExp>::exp_shifted_into;
        let z = rows.values::<T>()?;
        let slopes = entropy_slopes(z, runs.len, &targets, (flows, &[]), one, shifted, None);
        let shape = rows.shape().clone();
        runs.restored(&Tensor::from_vec(slopes, shape, input.device()))
    }
    let (dtype, device) = (input.dtype(), input.device());
    if input.numel() == 0 {
        return Ok(Tensor::zeros(input.shape().clone(), dtype, device, false));
    }
    let runs = Runs::over(input.shape(), dims);
    with_float_type!(dtype, T => slopes::<T>(input, &runs, grad))
}

/// The bytes of input from which slabs are shared out, some thirty microseconds
/// of work: an exponential takes a nanosecond or two, and one as a pair of
/// float64s twenty or more.
const fn shared_from<T: ShiftedExp>() -> usize {
    if T::CARRIES { 1 << 13 } else { 1 << 16 }
}

/// Bands a slab's rows are cut into, and the fewest elements a band may hold,
/// so what a band costs to set up is spread over enough work to vanish. Both
/// are fixed: band boundaries follow from the shape alone.
const LSE_TARGET_BANDS: usize = 64;

const LSE_MIN_BAND: usize = 1 << 16;

/// What `work` makes of each of `count` pieces, across the pool where `spread`.
fn of_pieces<U: Send>(count: usize, spread: bool, work: &(dyn Fn(usize) -> U + Sync)) -> Vec<U> {
    if spread && count > 1 {
        par_map_indexed(count, work)
    } else {
        (0..count).map(work).collect()
    }
}

/// [`of_pieces`], folded pairwise by `join`; `none` for no pieces.
fn joined_pieces<U: Copy + Send>(
    (count, spread): (usize, bool),
    none: U,
    work: &(dyn Fn(usize) -> U + Sync),
    join: impl Fn(U, U) -> U,
) -> U {
    if count == 1 {
        // Most runs are one piece, and a short one is over before a list of
        // them would be made.
        return work(0);
    }
    pairwise_fold(of_pieces(count, spread, work), none, join)
}

/// Log-sum-exp of one contiguous run: every last-axis reduction, one output
/// at a time, and every float64 one. The value is the float nearest the
/// exact one: float32's from a float64 sum where a bound on its error settles
/// that, and float64's, or float32's where it does not, from the
/// exponentials as pairs; see `exact_sum::logsumexp_value`.
///
/// [`lse_columns`] would do this as a one-column slab, but it sizes its
/// buffers to a group of rows and folds them back to columns, which a row of
/// a few thousand elements cannot pay for: 16384 rows of 256 took 67ms on one
/// thread. Here the exponentials land in a stack buffer straight from the
/// kernel. Runs longer than `PAIRWISE_BLOCK` split into chunks of that length
/// -- fixed, so the split is the same on any pool -- whose partials fold
/// pairwise.
fn lse_run<T: ShiftedExp + Ordered>(run: &[T], spread: bool) -> T {
    const PIECE: usize = 1024;

    // The sum of `exp(x - top)` over the chunk, less the term at `skip`, in
    // float64; see `ShiftedExp::wide_sum`.
    fn chunk_sum<T: ShiftedExp>(chunk: &[T], top: T, skip: Option<usize>) -> f64 {
        // Built with AVX2 where the CPU has it: the float64 lanes are half the
        // float32 ones' width on the baseline.
        //
        // A short run takes a short buffer: zeroing the full piece for a row
        // of 64 cost more than the row's arithmetic.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        fn avx2<T: ShiftedExp, const P: usize>(chunk: &[T], top: T, skip: Option<usize>) -> f64 {
            chunk_body::<T, P>(chunk, top, skip)
        }
        let short = chunk.len() <= SHORT_PIECE;
        #[cfg(target_arch = "x86_64")]
        if crate::ops::simd::simd_capabilities().avx2_fma {
            // SAFETY: avx2 and fma were detected on this CPU.
            return unsafe {
                if short {
                    avx2::<T, SHORT_PIECE>(chunk, top, skip)
                } else {
                    avx2::<T, PIECE>(chunk, top, skip)
                }
            };
        }
        if short {
            chunk_body::<T, SHORT_PIECE>(chunk, top, skip)
        } else {
            chunk_body::<T, PIECE>(chunk, top, skip)
        }
    }

    const SHORT_PIECE: usize = 128;

    #[inline(always)]
    fn chunk_body<T: ShiftedExp, const P: usize>(chunk: &[T], top: T, skip: Option<usize>) -> f64 {
        let mut buffer = [0.0f64; P];
        let mut sum = CarriedSum::default();
        for (index, piece) in chunk.chunks(P).enumerate() {
            let terms = &mut buffer[..piece.len()];
            T::exp_shifted_into(piece, top, terms);
            if let Some(at) = skip.and_then(|at| at.checked_sub(index * P))
                && at < terms.len()
            {
                terms[at] = 0.0;
            }
            sum.add(T::total(terms));
        }
        sum.value()
    }

    let pieces = (run.len().div_ceil(PAIRWISE_BLOCK), spread);
    let span = |index: usize| index * PAIRWISE_BLOCK..((index + 1) * PAIRWISE_BLOCK).min(run.len());
    let (top, nan) = joined_pieces(
        pieces,
        (T::LEAST, false),
        &|index| T::greatest(&run[span(index)], T::mask(false)),
        |a, b| (a.0.max(b.0), a.1 | b.1),
    );
    if nan {
        return T::nan();
    }
    if !top.is_finite() {
        // `+inf` runs reduce to `+inf`, and all-`-inf` runs to `-inf`.
        return top;
    }
    // The maximum's own term, `exp(0) = 1` exactly, is left out of the sum
    // and comes back through `log1p`: `logsumexp([0, -20])` is
    // `log1p(2e-9)`, and the logarithm of the whole total gave 0 in float32.
    // See `ExpTotal`.
    let at = first_place(run, |value| value == top);
    let skip = |index: usize| {
        at.and_then(|at| at.checked_sub(index * PAIRWISE_BLOCK))
            .filter(|&s| s < PAIRWISE_BLOCK)
    };
    let m = top.wide();
    if let Some(values) = T::as_wide(run) {
        // Float64: every exponential a pair, from the exact difference, and
        // `m + log1p(R)` settled from their sum `R`; see
        // `exact_sum::logsumexp_value`. Formed in float64, the logarithm and
        // its sum with `m` rounded twice, and the terms' own roundings came
        // to an ulp of the value.
        let rest = joined_pieces(
            pieces,
            (Pair(0.0, 0.0), 0),
            &|index| exp_rest(&values[span(index)], m, skip(index)),
            |a, b| (a.0.add(b.0), a.1 + b.1),
        );
        return T::narrow(logsumexp_value::<f64>(values, m, at, rest));
    }
    let rest = joined_pieces(
        pieces,
        0.0,
        &|index| chunk_sum(&run[span(index)], top, skip(index)),
        |a, b| a + b,
    );
    let log_total = log1p_of_rest(rest);
    let value = m + log_total;
    if lse_settled(value, log_total) {
        T::narrow(value)
    } else {
        let values: Vec<f64> = run.iter().map(|v| v.wide()).collect();
        let rest = exp_rest(&values, m, at);
        T::narrow(f64::from(logsumexp_value::<f32>(&values, m, at, rest)))
    }
}

/// Whether a float32 log-sum-exp's float64 `value` -- the maximum plus the
/// logarithm of the total, `log_total` -- stands: where its rounding is
/// settled, the value moved either way by a bound on its error rounding the
/// same way, to the same bits, so that a zero's sign is settled too.
///
/// A float32 total is a blocked float64 sum, a few hundred additions in a
/// chain at most, so within 2^-44 of itself; the bound is twice that, and the
/// logarithm's and the sum's own roundings. Where the sum is many times
/// smaller than the logarithm the bound is a larger share of it, but a float32
/// value is in doubt only near a point where its rounding changes.
#[inline]
fn lse_settled(value: f64, log_total: f64) -> bool {
    const TOTAL: f64 = 1.0 / 8_796_093_022_208.0; // 2^-43
    const VALUE: f64 = 1.0 / 4_503_599_627_370_496.0; // 2^-52
    let bound = log_total * TOTAL + value.abs() * VALUE;
    value.is_nan() || ((value - bound) as f32).to_bits() == ((value + bound) as f32).to_bits()
}

/// Log-sum-exp down each column of a float32 `slab`, whose rows are as wide as
/// `out`.
///
/// Two passes: the column maxima, then the column sums of `exp(x - max)` over
/// bands of rows from [`exp_columns_into`], which never stores the exponentials
/// beyond one group. Bands fold pairwise. `spread` runs them on the pool; it
/// does not change how they are cut or folded, so it cannot change the result.
fn lse_columns<T: ShiftedExp + Ordered>(slab: &[T], out: &mut [T], spread: bool) {
    let cols = out.len();
    let rows = slab.len() / cols;
    let band_rows = rows
        .div_ceil(LSE_TARGET_BANDS)
        .max(LSE_MIN_BAND.div_ceil(cols));
    let band =
        |index: usize| &slab[index * band_rows * cols..((index + 1) * band_rows).min(rows) * cols];
    let maxima = Extremum::MAX.values(slab, [rows, cols]);
    let totals = pairwise_fold_vectors(
        of_pieces(rows.div_ceil(band_rows), spread, &|index| {
            exp_columns_into::<T, true>(band(index), None, &maxima, cols)
        }),
        |a, b| a + b,
    );
    // The logarithm of each total split as `ExpTotal` splits it, so a total
    // near one keeps its small part; a column whose value does not stand is
    // formed again from its terms as a run.
    for (c, (slot, (&m, &t))) in out.iter_mut().zip(maxima.iter().zip(&totals)).enumerate() {
        let log_total = t.ln();
        let value = m.wide() + log_total;
        *slot = if !m.is_finite() {
            if m.is_nan() { T::nan() } else { m }
        } else if lse_settled(value, log_total) {
            T::narrow(value)
        } else {
            let column: Vec<T> = slab.iter().skip(c).step_by(cols).copied().collect();
            lse_run(&column, false)
        };
    }
}
