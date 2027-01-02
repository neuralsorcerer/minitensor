// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The logarithm of a sum of exponentials, and its gradient, each rounded
//! once.

use super::{
    core_impl::reduced_axes,
    fold_impl::each_slab,
    greatest_impl::{Extremum, Ordered},
    runs_impl::Runs,
};
use crate::{
    autograd::{LogSumExpBackward, manual_backward_needed, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::{
            exact_sum::{
                Element, ExpSum, LogSum, Output, WeightTotal, chained, entropy_slopes, exp_rest,
            },
            extended::Pair,
            rounded_once::split_int64,
        },
        floats::{depth_below, exponent_at, floats_where_exact, real_dtype, with_float_type},
        map::{par_map_indexed, unary_map},
        simd::{EXP_GROUP, F32Kernel},
        util::{PAIRWISE_BLOCK, first_place, pairwise_fold, pairwise_fold_vectors},
    },
    tensor::{DataType, Tensor},
};
use num_traits::Float;
use std::{borrow::Cow, sync::Arc};

/// A float dtype whose log-sum-exp is formed here.
trait Real: Element + Output + Ordered + Float {}

impl<T: Element + Output + Ordered + Float> Real for T {}

/// The logarithm of the sum of `exp` of `tensor` over `dim`, over every axis
/// for `None`: each the float nearest the exact one, whatever the axes and
/// whether or not a gradient is wanted. Of nothing it is `log 0`, minus
/// infinity; of a zero of either sign alone it is `log 1`, `+0`. That of
/// integers is of the real numbers they are, float32 for an int32 tensor and
/// float64 for an int64 one, and a boolean is refused.
///
/// The gradient is its own, the softmax times the output's: see
/// [`softmax_times`]. Composed from `sub`, `exp`, `sum` and `log1p` in the
/// input's dtype, the value rounded every term to float32 for a float32
/// input, took its exponents of rounded differences, and kept nothing of a
/// sum that cancelled -- a float64 `logsumexp` of normalised
/// log-probabilities, with a gradient wanted, was 1e16 ulps out.
pub fn logsumexp(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let dtype = real_dtype("logsumexp", tensor.dtype())?;
    let axes = reduced_axes(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    let (shape, device) = (runs.output_shape(keepdim), tensor.device());
    let numbers = floats_where_exact(tensor, dtype)?;
    let value = with_float_type!(dtype, T => {
        let values = if numbers.dtype() == dtype {
            run_values::<T>(&numbers, &runs)
        } else {
            whole_run_values::<T>(&numbers, &runs)
        };
        Ok(Tensor::from_vec(values?, shape, device))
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
fn run_values<T: Real>(tensor: &Tensor, runs: &Runs) -> Result<Vec<T>> {
    let (source, inner) = match runs.block() {
        Some([_, _, after]) if after != 1 && !T::PLAIN => (Cow::Owned(runs.rows(tensor)?), 1),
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
        &|slab, out, _: &mut (), spread| match T::as_single(slab) {
            Some(slab) if inner != 1 => lse_columns(slab, out, spread),
            _ => out[0] = lse_run(slab, Pair(0.0, 0.0), spread),
        },
    );
    Ok(out)
}

/// [`run_values`] for integers with one among them that is no `T`: each run's
/// by how far they lie below its largest ([`exponent_at`]), and that largest
/// exactly.
fn whole_run_values<T: Real>(tensor: &Tensor, runs: &Runs) -> Result<Vec<T>> {
    let rows = runs.rows(&tensor.astype(DataType::Int64)?)?;
    let mut out = vec![T::neg_infinity(); runs.count];
    each_slab(
        rows.values::<i64>()?,
        &mut out,
        [runs.len, 1],
        shared_from::<T>(),
        &|run, out, below: &mut Vec<T>, spread| {
            let Some(&top) = run.iter().max() else {
                return;
            };
            below.clear();
            below.extend((run.iter()).map(|&value| exponent_at::<T>(depth_below(top, value))));
            let (high, low) = split_int64(top);
            out[0] = lse_run(below, Pair(high, low), spread);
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
    fn slopes<T: Real>(input: &Tensor, runs: &Runs, grad: &Tensor) -> Result<Tensor> {
        let rows = runs.rows(input)?;
        let flows = grad.astype(DataType::Float64)?.contiguous()?;
        let (flows, one) = (flows.values::<f64>()?, WeightTotal::count(1));
        let targets = vec![runs.len; runs.count];
        let z = rows.values::<T>()?;
        let slopes = entropy_slopes(z, runs.len, &targets, (flows, &[]), &one, None);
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
const fn shared_from<T: Real>() -> usize {
    if T::PLAIN { 1 << 16 } else { 1 << 13 }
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

/// Log-sum-exp of one contiguous run, every entry of it `raised` by an exact
/// number, which is zero or the entries' largest is: every last-axis
/// reduction, one output at a time, and every float64 one. The value is the
/// float nearest the exact one: float32's from a float64 sum where a bound on
/// its error settles that, and float64's, or float32's where it does not, from
/// the exponentials as pairs; see `exact_sum::LogSum`.
///
/// [`lse_columns`] would do this as a one-column slab, but it sizes its
/// buffers to a group of rows and folds them back to columns, which a row of
/// a few thousand elements cannot pay for: 16384 rows of 256 took 67ms on one
/// thread. Runs longer than `PAIRWISE_BLOCK` split into chunks of that length
/// -- fixed, so the split is the same on any pool -- whose partials fold
/// pairwise.
fn lse_run<T: Real>(run: &[T], raised: Pair, spread: bool) -> T {
    let pieces = (run.len().div_ceil(PAIRWISE_BLOCK), spread);
    let span = |index: usize| index * PAIRWISE_BLOCK..((index + 1) * PAIRWISE_BLOCK).min(run.len());
    let (top, nan) = joined_pieces(
        pieces,
        (<T as Ordered>::LEAST, false),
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
    let lead = raised.add(Pair(m, 0.0));
    if let Some(run) = T::as_single(run) {
        let rest = joined_pieces(
            pieces,
            0.0,
            &|index| chunk_sum(&run[span(index)], m, skip(index)),
            |a, b| a + b,
        );
        let log_total = log1p_of_rest(rest);
        let value = lead.0 + log_total;
        if lse_settled(value, log_total) {
            return T::narrow(value);
        }
    }
    // Every exponential a pair, from the exact difference, and `m + log1p(R)`
    // settled from their sum `R`; see `exact_sum::LogSum`. Formed in float64, a
    // float64 one's logarithm and its sum with `m` rounded twice, and the
    // terms' own roundings came to an ulp of the value.
    let values = match T::as_wide(run) {
        Some(values) => Cow::Borrowed(values),
        None => run.iter().map(|value| value.wide()).collect(),
    };
    let rest = joined_pieces(
        pieces,
        ExpSum::NONE,
        &|index| exp_rest(&values[span(index)], m, skip(index)),
        ExpSum::join,
    );
    LogSum::of_rest(&values, (m, at), rest).added_to(lead)
}

/// The sum of `exp(x - m)` over `chunk`, less its term at `skip`, in float64:
/// the exponentials land in a buffer on the stack straight from the kernel.
fn chunk_sum(chunk: &[f32], m: f64, skip: Option<usize>) -> f64 {
    /// In pieces of at most `P`.
    #[inline(always)]
    fn body<const P: usize>(chunk: &[f32], m: f64, skip: Option<usize>) -> f64 {
        let mut buffer = [0.0f64; P];
        let mut sum = 0.0;
        for (index, piece) in chunk.chunks(P).enumerate() {
            let terms = &mut buffer[..piece.len()];
            F32Kernel::select().exp_shifted_wide(piece, terms, m);
            if let Some(at) = skip.and_then(|at| at.checked_sub(index * P))
                && at < terms.len()
            {
                terms[at] = 0.0;
            }
            sum += chained(terms).0;
        }
        sum
    }
    // A short run takes a short buffer: zeroing the full piece for a row of 64
    // cost more than the row's arithmetic.
    #[inline(always)]
    fn sized(chunk: &[f32], m: f64, skip: Option<usize>) -> f64 {
        if chunk.len() <= 128 {
            body::<128>(chunk, m, skip)
        } else {
            body::<1024>(chunk, m, skip)
        }
    }
    // Built with AVX2 where the CPU has it: the float64 lanes are half the
    // float32 ones' width on the baseline.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn avx2(chunk: &[f32], m: f64, skip: Option<usize>) -> f64 {
        sized(chunk, m, skip)
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { avx2(chunk, m, skip) };
    }
    sized(chunk, m, skip)
}

/// Whether a float32 log-sum-exp's float64 `value` -- the maximum plus the
/// logarithm of the total, `log_total` -- stands: where its rounding is
/// settled, the value moved either way by a bound on its error rounding the
/// same way, to the same bits, so that a zero's sign is settled too.
///
/// The total is within 2^-43 of itself: a term's exponent is off by its
/// rounding, half an ulp of at most 700, 2^-44, and the additions, a few
/// hundred in a chain at most, are off by less. The logarithm is off by no
/// more than that where the total is at least two, and is `log 2` at least;
/// below, by no more than that of itself: the bound is twice it, and the sum's
/// own rounding. Where the sum is many times smaller than the logarithm the
/// bound is a larger share of it, but a float32 value is in doubt only near a
/// point where its rounding changes.
#[inline]
fn lse_settled(value: f64, log_total: f64) -> bool {
    const TOTAL: f64 = 1.0 / 4_398_046_511_104.0; // 2^-42
    const VALUE: f64 = 1.0 / 4_503_599_627_370_496.0; // 2^-52
    let bound = log_total * TOTAL + value.abs() * VALUE;
    value.is_nan() || ((value - bound) as f32).to_bits() == ((value + bound) as f32).to_bits()
}

/// Log-sum-exp down each column of a float32 `slab`, whose rows are as wide as
/// `out`.
///
/// Two passes: the column maxima, then the column sums of `exp(x - max)` over
/// bands of rows from [`column_totals`], which never stores the exponentials
/// beyond one group. Bands fold pairwise. `spread` runs them on the pool; it
/// does not change how they are cut or folded, so it cannot change the result.
fn lse_columns<T: Real>(slab: &[f32], out: &mut [T], spread: bool) {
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
            column_totals(band(index), &maxima)
        }),
        ExpTotal::join,
    );
    // A column whose value does not stand is formed again from its terms as a
    // run.
    for (c, (slot, (&m, &total))) in out.iter_mut().zip(maxima.iter().zip(&totals)).enumerate() {
        let m = f64::from(m);
        let log_total = total.ln();
        let value = m + log_total;
        *slot = if m.is_nan() {
            T::nan()
        } else if m.is_infinite() {
            T::narrow(m)
        } else if lse_settled(value, log_total) {
            T::narrow(value)
        } else {
            let column = slab.iter().skip(c).step_by(cols);
            let column: Vec<T> = column.map(|&v| T::narrow(f64::from(v))).collect();
            lse_run(&column, Pair(0.0, 0.0), false)
        };
    }
}

/// The total of a slice's `exp(x - max)`, split for its logarithm: how many
/// of the terms are exactly one -- the maximum's own always is -- and the sum
/// of the rest.
///
/// The total of a slice with one dominant entry is `1 + rest` for a small
/// `rest`. Taken whole, its logarithm keeps only the digits of `rest` that
/// survived being added to one; `log1p(rest)` keeps them.
#[derive(Clone, Copy)]
struct ExpTotal {
    /// How many terms are exactly one.
    ones: f64,
    /// The sum of the others.
    rest: f64,
}

impl ExpTotal {
    fn join(self, other: Self) -> Self {
        Self {
            ones: self.ones + other.ones,
            rest: self.rest + other.rest,
        }
    }

    /// `log` of the whole total: `log1p(rest)` over a single unit term, the
    /// case where taking the total first loses digits. Over several the total
    /// is at least two and its logarithm loses nothing.
    fn ln(self) -> f64 {
        if self.ones == 1.0 {
            log1p_of_rest(self.rest)
        } else {
            (self.ones + self.rest).ln()
        }
    }
}

/// `log(1 + rest)`, through `log1p` where that keeps digits -- a `rest` below
/// one, where `1 + rest` rounds part of it away -- and as the logarithm of the
/// sum above, where the sum is at least two and a logarithm of it is at least
/// `log 2`: the rounding of `1 + rest` moves it by under an ulp, and the call
/// costs half of `log1p`'s, once a row.
#[inline]
fn log1p_of_rest(rest: f64) -> f64 {
    if rest < 1.0 {
        rest.ln_1p()
    } else {
        (1.0 + rest).ln()
    }
}

/// The rounding chain each column accumulator lane is held to.
const EXP_BLOCK_ROWS: usize = 128;

/// The total of `exp(x - shift[column])` down each column of a row-major block
/// of rows as wide as `shift`, in float64. One under a shift that is not finite
/// is of no use, and not read.
///
/// The exponentials go through the vectorized kernel a group of rows at a
/// time, the shift tiled to match: one kernel call per [`EXP_GROUP`] elements
/// however narrow the rows, where a call per row of three would cost more
/// than the arithmetic. Each accumulator lane runs `EXP_BLOCK_ROWS` additions
/// before the blocks fold pairwise.
fn column_totals(rows: &[f32], shift: &[f32]) -> Vec<ExpTotal> {
    #[inline(always)]
    fn body(rows: &[f32], shift: &[f32]) -> Vec<ExpTotal> {
        let cols = shift.len();
        let group = EXP_GROUP.div_ceil(cols) * cols;
        let shifts: Vec<f32> = shift.iter().copied().cycle().take(group).collect();
        let mut buffer = vec![0.0f64; group];
        let kernel = F32Kernel::select();
        let blocks = rows.chunks(group * EXP_BLOCK_ROWS).map(|block| {
            let (mut ones, mut rest) = (vec![0.0f64; group], vec![0.0f64; group]);
            for part in block.chunks(group) {
                let terms = &mut buffer[..part.len()];
                kernel.exp_diff_wide(part, &shifts[..part.len()], terms);
                for ((one, rest), &term) in ones.iter_mut().zip(&mut rest).zip(&*terms) {
                    let whole = term == 1.0;
                    *one += if whole { 1.0 } else { 0.0 };
                    *rest += if whole { 0.0 } else { term };
                }
            }
            // The lanes folded back down to one value for each column.
            let mut totals: Vec<ExpTotal> = (ones.iter().zip(&rest))
                .map(|(&ones, &rest)| ExpTotal { ones, rest })
                .collect();
            let (first, tiles) = totals.split_at_mut(cols);
            for tile in tiles.chunks_exact(cols) {
                for (total, &other) in first.iter_mut().zip(tile) {
                    *total = total.join(other);
                }
            }
            totals.truncate(cols);
            totals
        });
        pairwise_fold_vectors(blocks.collect(), ExpTotal::join)
    }
    // Built with AVX2 as `chunk_sum` is.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn avx2(rows: &[f32], shift: &[f32]) -> Vec<ExpTotal> {
        body(rows, shift)
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { avx2(rows, shift) };
    }
    body(rows, shift)
}
