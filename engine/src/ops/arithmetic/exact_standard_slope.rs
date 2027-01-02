// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The gradients of standardized values, rounded once.
//!
//! A standardized value is `y = d r`, with `d = x - mean` and
//! `r = 1 / sqrt(var + eps)`, or, not centred, `d = x` and
//! `r = 1 / sqrt(mean(x^2) + eps)`. With `h = g w`, the upstream gradient
//! times the weight, the input's gradient is
//!
//! ```text
//! r (u - r^2 C d),    u = h - mean(h) (h, not centred),    C = mean(u d).
//! ```
//!
//! `u` in place of `h` changes nothing where the deviations sum to zero, and
//! leaves an upstream gradient that is the same everywhere with nothing at
//! all. Formed in the dtype from the rounded standardized values and inverse
//! root, the two terms all but cancel wherever the upstream gradient lies
//! near the span of one and `y`, and kept only their roundings: a float32
//! gradient was 13 ulps out on ordinary data and two million near that span,
//! a float64 one 74 and fifteen million.
//!
//! A float32 row is taken first in plain float64, each gradient with a bound
//! on what its roundings can have moved it, from carried sums: there are 29
//! bits to spare, and nearly every row settles. Otherwise, and for float64,
//! each piece is a pair of float64s with a bound on how far it is from the
//! exact value, from the statistics [`Standard`] carries for the forward, so
//! that each gradient is a pair and a bound, settled where the bound places
//! it. One the bound leaves open, and every one of a row whose values
//! lie too far out for the pairs, is decided in whole numbers: with `n`
//! values, `S = Σx`, `G = Σh`, `H = Σhx` and the forward's divisor `D`, the
//! gradient is the root of `N^2 / D^3` with the sign of `N`, where centred
//! `N = (n h - G) D - (n H - S G)(n x - S)`, and, not centred, the root of
//! `n N^2 / D^3` with `N = h D - x H`.
//!
//! The weight's gradient adds up `g y` over the values each weight
//! multiplies: all of a row's, or a run of its columns, in every row the
//! weight serves. A row's part of it is `r Σ g d`, from the same pieces, and
//! the parts add up as a carried total with their bounds. Rounded without
//! them, the gradient under an upstream one that is the same everywhere, which
//! moves no output of a whole row, came out near 1e-15 rather than at zero.
//! A total its bound leaves open is decided in whole numbers too: a row's
//! part is `n Σ g x - S Σ g` over the root of `D`, not centred `n Σ g x` over
//! that of `n D`, and [`Roots`] adds them up.

use super::super::nearest::{Nearest, Root, root_rounding};
use super::super::roots::Roots;
use super::super::{BLOCK, Carried, Element, Floats, Output, Total, two_sum};
use super::{Exactly, Given, Standard, Whole, alike, by_value, comfortable, generous, split};
use crate::ops::arithmetic::extended::{Pair, fused};
use crate::ops::map::{outputs_per_task, par_map_indexed, par_out_chunks_mapped};
use crate::ops::util::pairwise_fold;
use std::ops::Range;

/// One row's operands, in float64.
struct Set<'a> {
    x: &'a [f64],
    g: &'a [f64],
    /// Each value's weight, where a weight serves less than the row.
    weight: Option<&'a [f64]>,
    /// The weight of every value, where `weight` is None. It waits for the
    /// last factor: until then the row is taken under `g` itself.
    gain: f64,
    /// How many columns side by side a weight serves.
    run: usize,
    eps: f64,
    centred: bool,
}

/// What a row's pass leaves: the upstream gradient, times the weight where
/// each value has its own, as a product and its exact error, and each input
/// gradient as a pair and a bound.
struct Parts<'a> {
    head: &'a mut [f64],
    tail: &'a mut [f64],
    value: &'a mut [f64],
    rest: &'a mut [f64],
    bound: &'a mut [f64],
}

impl<'a> Parts<'a> {
    /// The parts of a row of `norm` values in `room` for five times as many.
    fn of(room: &'a mut [f64], norm: usize) -> Self {
        let (head, room) = room.split_at_mut(norm);
        let (tail, room) = room.split_at_mut(norm);
        let (value, room) = room.split_at_mut(norm);
        let (rest, bound) = room.split_at_mut(norm);
        Self {
            head,
            tail,
            value,
            rest,
            bound,
        }
    }
}

/// How a row's input gradients were found.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    /// Each a pair and a bound, in the parts.
    Pairs,
    /// Each a float64, in the parts' values: a row holding a value that is
    /// not finite, which the formula carries as it comes.
    Plain,
    /// None: the values lie too far out for the pairs, so every one is
    /// decided in whole numbers.
    Exact,
}

/// The weight's gradients as they add up, `width` to a row: carried totals,
/// each part of one beside the same part of the next.
struct Slots {
    width: usize,
    sum: Vec<f64>,
    error: Vec<f64>,
    slack: Vec<f64>,
}

/// One row of [`Slots`].
struct SlotRow<'a> {
    sum: &'a mut [f64],
    error: &'a mut [f64],
    slack: &'a mut [f64],
}

impl Slots {
    fn new(rows: usize, width: usize) -> Self {
        let zeros = || vec![0.0; rows * width];
        Self {
            width,
            sum: zeros(),
            error: zeros(),
            slack: zeros(),
        }
    }

    fn row(&mut self, row: usize) -> SlotRow<'_> {
        let at = row * self.width..(row + 1) * self.width;
        SlotRow {
            sum: &mut self.sum[at.clone()],
            error: &mut self.error[at.clone()],
            slack: &mut self.slack[at],
        }
    }

    /// The totals, each row's in turn.
    fn totals(&self) -> impl Iterator<Item = Carried> + '_ {
        let parts = self.sum.iter().zip(&self.error).zip(&self.slack);
        parts.map(|((&sum, &error), &slack)| Carried { sum, error, slack })
    }

    /// Each total's value, where its bound says which it is.
    fn settled(&self, nearest: Nearest) -> Vec<Option<f64>> {
        let settled = |total: Carried| {
            let (value, rest) = two_sum(total.sum, total.error);
            let bound = total.slack * (1.0 + 2f64.powi(-20));
            let known = value.is_finite() && bound.is_finite();
            known.then(|| (nearest.settle)(value, rest, bound))?
        };
        self.totals().map(settled).collect()
    }
}

impl SlotRow<'_> {
    /// `term` added to the total at `at`.
    #[inline(always)]
    fn add(&mut self, at: usize, term: Carried) {
        let (sum, error, slack) = (self.sum[at], self.error[at], self.slack[at]);
        let total = Carried { sum, error, slack }.merge(term);
        (self.sum[at], self.error[at], self.slack[at]) = (total.sum, total.error, total.slack);
    }

    /// Every total left open: by a row whose part float64s do not hold.
    fn open(&mut self) {
        self.slack.fill(f64::INFINITY);
    }
}

/// A total over `n` as a pair and its bound: zeros for a total that is
/// exactly zero, and None where the quotient leaves the range the pairs
/// keep.
#[inline(always)]
fn over<const FMA: bool>(total: Carried, n: f64) -> Option<(f64, f64, f64)> {
    if total.sum == 0.0 && total.error == 0.0 && total.slack == 0.0 {
        return Some((0.0, 0.0, 0.0));
    }
    let (value, rest, bound, ordinary) = total.quotient_parts::<FMA>(n);
    (ordinary || value == 0.0).then_some((value, rest, bound))
}

/// `h` less the mean `mean + rest`, which is within `bound` of the exact
/// one, as a pair and how far the exact difference can be from it; `h`
/// itself, exactly, where not centred.
#[inline(always)]
fn upstream(
    head: f64,
    tail: f64,
    (mean, rest, bound): (f64, f64, f64),
    centred: bool,
) -> (f64, f64, f64) {
    if !centred {
        return (head, tail, 0.0);
    }
    let (lead, lead_error) = two_sum(head, -mean);
    let first = lead_error + tail;
    let second = first - rest;
    let (high, low) = two_sum(lead, second);
    (
        high,
        low,
        bound + (first.abs() + second.abs()) * 2f64.powi(-52),
    )
}

/// `Σ u d` over `count` places, where `at` gives both factors, each as a pair
/// of floats and how far the exact number can be from it.
#[inline(always)]
fn moment<const FMA: bool>(count: usize, at: impl Fn(usize) -> [(f64, f64, f64); 2]) -> Carried {
    if count <= BLOCK {
        return moment_block::<FMA>(0..count, &at);
    }
    let blocks = (0..count).step_by(BLOCK);
    let blocks = blocks.map(|from| moment_block::<FMA>(from..(from + BLOCK).min(count), &at));
    pairwise_fold(blocks.collect(), Carried::default(), Carried::merge)
}

/// [`moment`] over a block: each product of pairs split, the large parts added
/// by two-sums and the small ones in float64 with their magnitudes kept for
/// the bound, as the forward's sum of squares is.
#[inline(always)]
fn moment_block<const FMA: bool>(
    places: Range<usize>,
    at: &impl Fn(usize) -> [(f64, f64, f64); 2],
) -> Carried {
    let m = places.len() as f64;
    let (mut large, mut small, mut magnitude) = (0.0f64, 0.0f64, 0.0f64);
    let (mut spread, mut drift) = (0.0f64, 0.0f64);
    for k in places {
        let [(u, u_low, u_error), (d, d_low, d_error)] = at(k);
        let (product, product_error) = split::<FMA>(u, d);
        let cross = [u * d_low, u_low * d, u_low * d_low];
        let tail = product_error + (cross[0] + cross[1] + cross[2]);
        let (sum, carry) = two_sum(large, product);
        large = sum;
        small += carry + tail;
        magnitude += carry.abs() + tail.abs() + product_error.abs();
        spread += cross[0].abs() + cross[1].abs() + cross[2].abs();
        // Within `u_error` and `d_error` of the pairs, the product moves by at
        // most this.
        drift += (u.abs() + u_low.abs()) * d_error
            + (d.abs() + d_low.abs()) * u_error
            + u_error * d_error;
    }
    // The roundings of the small parts are bounded as the forward's are, the
    // three cross products' by twice their sizes, and the drift grown by the
    // roundings of its own sum.
    let slack = generous(
        magnitude * (m + 4.0) * 2f64.powi(-52)
            + spread * 2f64.powi(-51)
            + drift * (1.0 + (m + 4.0) * 2f64.powi(-52)),
    );
    Carried {
        sum: large,
        error: small,
        slack,
    }
}

/// `term` with a bound past anything where it lies so low that the lower
/// parts of what it was formed from may have been rounded among the
/// subnormals.
#[inline(always)]
fn above_the_subnormals(term: Carried) -> Carried {
    if term.sum != 0.0 && term.sum.abs() < 2f64.powi(-900) {
        return Carried {
            slack: f64::INFINITY,
            ..term
        };
    }
    term
}

/// A row's part `r Σ g d` of a weight's gradient from the sum, the inverse
/// root being within `relative` of `r` relative to it.
#[inline(always)]
fn weighed<const FMA: bool>(moment: Carried, r: Pair, relative: f64) -> Carried {
    let (sum, error) = two_sum(moment.sum, moment.error);
    let part = r.mul::<FMA>(Pair(sum, error));
    let r_size = r.0.abs() + r.1.abs();
    above_the_subnormals(Carried {
        sum: part.0,
        error: part.1,
        slack: generous(
            moment.slack * r_size * (1.0 + relative) + part.0.abs() * (relative + 2f64.powi(-98)),
        ),
    })
}

/// One row's input gradients into `parts` where `input`, and its part of each
/// weight's gradient added to `slots`.
#[inline(always)]
fn row_slopes<const FMA: bool>(
    set: &Set<'_>,
    input: bool,
    parts: &mut Parts<'_>,
    mut slots: Option<&mut SlotRow<'_>>,
) -> Outcome {
    let len = set.x.len();
    let (x, g) = (&set.x[..len], &set.g[..len]);
    let weights = set.weight.unwrap_or(std::slice::from_ref(&set.gain));
    let finite = |values: &[f64]| values.iter().all(|value| value.is_finite());
    if !(finite(x) && finite(g) && finite(weights)) {
        slots.iter_mut().for_each(|slots| slots.open());
        if input {
            plain_row(set, parts);
        }
        return Outcome::Plain;
    }
    match set.weight {
        Some(weight) => {
            for k in 0..len {
                (parts.head[k], parts.tail[k]) = split::<FMA>(g[k], weight[k]);
            }
        }
        None => {
            parts.head.copy_from_slice(g);
            parts.tail.fill(0.0);
        }
    }
    let (head, tail) = (&parts.head[..len], &parts.tail[..len]);
    let ordinary = |values: &[f64]| values.iter().all(|&value| comfortable(value));
    let standard = (ordinary(g) && ordinary(weights) && ordinary(head))
        .then(|| Standard::of::<FMA>(x, set.eps, set.centred))
        .flatten();
    let n = len as f64;
    // The mean of the upstream gradient times the weight.
    let mean = if set.centred && standard.is_some() {
        let mut total = super::super::carried_with(head, false);
        if set.weight.is_some() {
            total = total.merge(super::super::carried_with(tail, false));
        }
        over::<FMA>(total, n)
    } else {
        Some((0.0, 0.0, 0.0))
    };
    let (Some(standard), Some(mean)) = (standard, mean) else {
        slots.iter_mut().for_each(|slots| slots.open());
        return Outcome::Exact;
    };
    let r = Pair(standard.scale, standard.scale_rest);
    let relative = standard.scale_relative;
    // Where every value of the upstream gradient is its mean, `u` is zero
    // throughout, and so, exactly, is every gradient of the input and the part
    // of a weight that serves the whole row.
    let nothing = set.centred && alike(head) && alike(tail);
    let whole = slots.is_some() && set.weight.is_none();
    let total = if nothing || !(input || whole) {
        Carried::default()
    } else {
        moment::<FMA>(len, |k| {
            [
                upstream(head[k], tail[k], mean, set.centred),
                standard.deviation(x[k]),
            ]
        })
    };
    if input {
        // `C`, but for a gain of zero, which leaves nothing either.
        let scale = if nothing || set.gain == 0.0 {
            Some((0.0, 0.0, 0.0))
        } else {
            over::<FMA>(total, n)
        };
        let Some((c, c_rest, c_bound)) = scale else {
            slots.iter_mut().for_each(|slots| slots.open());
            return Outcome::Exact;
        };
        if nothing || set.gain == 0.0 {
            parts.value.fill(0.0);
            parts.rest.fill(0.0);
            parts.bound.fill(0.0);
        } else {
            // `t = r^2 C`. A product of pairs is within 2^-100 of the
            // product of what it multiplies, and `r` within `relative` of
            // the exact inverse root, so its square within about twice that.
            let square = r.mul::<FMA>(r);
            let square_size = square.0.abs() + square.1.abs();
            let square_relative = generous(2.0 * relative + relative * relative + 2f64.powi(-100));
            let t = square.mul::<FMA>(Pair(c, c_rest));
            let t_size = t.0.abs() + t.1.abs();
            let c_size = c.abs() + c_rest.abs();
            let t_bound = generous(
                square_size * c_bound
                    + (c_size + c_bound)
                        * square_size
                        * square_relative
                        * (1.0 + 2.0 * square_relative)
                    + t_size * 2f64.powi(-100),
            );
            // The last factor: the inverse root times the gain.
            let last = r.mul::<FMA>(Pair(set.gain, 0.0));
            let last_size = last.0.abs() + last.1.abs();
            let last_relative = generous(relative + 2f64.powi(-100));
            for k in 0..len {
                let (d, d_low, d_error) = standard.deviation(x[k]);
                let (u, u_low, u_error) = upstream(head[k], tail[k], mean, set.centred);
                let along = t.mul::<FMA>(Pair(d, d_low));
                let along_size = along.0.abs() + along.1.abs();
                let along_bound = along_size * 2f64.powi(-100)
                    + t_size * d_error
                    + (d.abs() + d_low.abs()) * t_bound
                    + t_bound * d_error;
                // A sum of pairs is within 2^-100 of their sizes.
                let left = Pair(u, u_low).add(along.neg());
                let left_size = left.0.abs() + left.1.abs();
                let left_bound =
                    u_error + along_bound + (u.abs() + u_low.abs() + along_size) * 2f64.powi(-100);
                let slope = last.mul::<FMA>(left);
                let slope_size = slope.0.abs() + slope.1.abs();
                let slack = generous(
                    slope_size * 2f64.powi(-100)
                        + last_size * (1.0 + last_relative) * left_bound
                        + left_size * last_size * last_relative,
                );
                let slope = above_the_subnormals(Carried {
                    sum: slope.0,
                    error: slope.1,
                    slack,
                });
                // A gradient that is exactly zero is a positive one.
                parts.value[k] = slope.sum + 0.0;
                parts.rest[k] = slope.error;
                parts.bound[k] = slope.slack;
            }
        }
    }
    let Some(slots) = slots else {
        return Outcome::Pairs;
    };
    if whole {
        slots.add(0, weighed::<FMA>(total, r, relative));
    } else if set.run == 1 {
        let r_size = r.0.abs() + r.1.abs();
        for k in 0..len {
            let (d, d_low, d_error) = standard.deviation(x[k]);
            let term = Pair(d, d_low).mul::<FMA>(r).mul::<FMA>(Pair(g[k], 0.0));
            let slack = generous(
                term.0.abs() * (relative + 2f64.powi(-98))
                    + g[k].abs() * r_size * (1.0 + relative) * d_error,
            );
            let term = Carried {
                sum: term.0,
                error: term.1,
                slack,
            };
            slots.add(k, above_the_subnormals(term));
        }
    } else {
        for (at, from) in (0..len).step_by(set.run).enumerate() {
            let part = moment::<FMA>(set.run, |k| {
                [(g[from + k], 0.0, 0.0), standard.deviation(x[from + k])]
            });
            slots.add(at, weighed::<FMA>(part, r, relative));
        }
    }
    Outcome::Pairs
}

/// [`row_slopes`] in the widest build the CPU runs.
fn row_slopes_fused(
    set: &Set<'_>,
    input: bool,
    parts: &mut Parts<'_>,
    slots: Option<&mut SlotRow<'_>>,
) -> Outcome {
    fused!(
        row_slopes(
            set: &Set<'_>,
            input: bool,
            parts: &mut Parts<'_>,
            slots: Option<&mut SlotRow<'_>>,
        ) -> Outcome
    )
}

/// The input's gradients of a row holding a value that is not finite: the
/// formula in float64, which carries its infinities and NaNs as they come.
#[cold]
#[inline(never)]
fn plain_row(set: &Set<'_>, parts: &mut Parts<'_>) {
    let len = set.x.len();
    let n = len as f64;
    let h = |k: usize| set.g[k] * set.weight.map_or(set.gain, |weight| weight[k]);
    let mean = if set.centred {
        set.x.iter().sum::<f64>() / n
    } else {
        0.0
    };
    let var = set.x.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let r = 1.0 / (var + set.eps).sqrt();
    let upstream_mean = if set.centred {
        (0..len).map(h).sum::<f64>() / n
    } else {
        0.0
    };
    let c = (0..len)
        .map(|k| (h(k) - upstream_mean) * (set.x[k] - mean))
        .sum::<f64>()
        / n;
    let t = r * r * c;
    for k in 0..len {
        let d = set.x[k] - mean;
        parts.value[k] = r * ((h(k) - upstream_mean) - t * d);
    }
}

/// The input gradients at `which` -- at every index where it is None -- in
/// whole numbers; see the module's doc.
#[cold]
#[inline(never)]
fn exact_slopes(
    set: &Set<'_>,
    which: Option<&[usize]>,
    root: Root,
    out: &mut dyn FnMut(usize, f64),
) {
    let len = set.x.len();
    let exactly = Exactly::of(set.x, set.eps, set.centred);
    let n = Whole::float(exactly.count);
    let weight = |k: usize| set.weight.map_or(set.gain, |weight| weight[k]);
    let upstream = |k: usize| Whole::of(Total::of_terms(&[(set.g[k], weight(k), 1.0)]));
    let summed = |factor: &dyn Fn(usize) -> f64| {
        let terms = (0..len).map(|k| (set.g[k], weight(k), factor(k)));
        Whole::of(Total::of_terms(&terms.collect::<Vec<_>>()))
    };
    let (total, moment) = (summed(&|_| 1.0), summed(&|k| set.x[k]));
    let divisor = &exactly.divisor;
    let cube = divisor.times(divisor).times(divisor);
    // `n H - S G` centred, and `H` not.
    let across = if set.centred {
        moment.times(&n).plus(&exactly.sum.times(&total).negated())
    } else {
        moment
    };
    let one = |k: usize| -> f64 {
        if divisor.is_zero() {
            return f64::NAN;
        }
        let x = Whole::float(set.x[k]);
        let numerator = if set.centred {
            let first = upstream(k)
                .times(&n)
                .plus(&total.clone().negated())
                .times(divisor);
            let deviation = x.times(&n).plus(&exactly.sum.clone().negated());
            first.plus(&across.times(&deviation).negated())
        } else {
            upstream(k).times(divisor).plus(&x.times(&across).negated())
        };
        if numerator.is_zero() {
            return 0.0;
        }
        let negative = numerator.negative;
        let mut square = numerator.times(&numerator);
        if !set.centred {
            square = square.times(&n);
        }
        let magnitude = root(square.total(), cube.clone().total());
        if negative { -magnitude } else { magnitude }
    };
    match which {
        Some(which) => {
            for &k in which {
                out(k, one(k));
            }
        }
        None => {
            for k in 0..len {
                out(k, one(k));
            }
        }
    }
}

/// A row's input gradients in plain float64 for a float32 output, each with
/// a bound on how far its roundings can have moved it, into `out` where it
/// is given: whether every bound places its value clear of the halfway
/// points around it, and its part of each weight's gradient then added to
/// `slots`. The operands are float32s, so that an upstream gradient times a
/// value's own weight is exact; a row holding one that is not finite is left
/// to the formula.
///
/// The means come from carried sums, each within a few units of its own last
/// place, and `C` from the carried `Σ h x` less the mean of `x` times `Σ h`:
/// off the exact mean the deviations sum to nothing, so whatever `h` is taken
/// less, `Σ h (x - μ)` is the same. Each deviation `d` is then within
/// `mean_error + |d| 2^-53` of the exact one and each `u` likewise, so that
/// every bound below is a row's constants against `|d|` and `|v|`. The margins
/// cover the bounds' own roundings.
fn plain_settled<T: Output>(
    set: &Set<'_>,
    work: &mut [f64],
    out: Option<&mut [T]>,
    slots: Option<&mut SlotRow<'_>>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { plain_settled_avx2(set, work, out, slots) };
    }
    plain_settled_body(set, work, out, slots)
}

/// [`plain_settled`] built with AVX2, four float64s to a register. Rust
/// neither fuses nor reorders the arithmetic, so every value and bound is
/// the same to the bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn plain_settled_avx2<T: Output>(
    set: &Set<'_>,
    work: &mut [f64],
    out: Option<&mut [T]>,
    slots: Option<&mut SlotRow<'_>>,
) -> bool {
    plain_settled_body(set, work, out, slots)
}

#[inline(always)]
fn plain_settled_body<T: Output>(
    set: &Set<'_>,
    work: &mut [f64],
    out: Option<&mut [T]>,
    slots: Option<&mut SlotRow<'_>>,
) -> bool {
    let len = set.x.len();
    let (products, squares) = work[..2 * len].split_at_mut(len);
    let (x, g) = (&set.x[..len], &set.g[..len]);
    let n = len as f64;
    let unit = 2f64.powi(-53);
    let margin = 1.0 + 2f64.powi(-20);
    let block = <f64 as Element>::block;
    // A mean as the quotient of a carried sum: the float64 nearest it and
    // the pair's rest and bound, or zeros where not centred.
    let mean_of = |values: &[f64]| -> Option<(f64, f64, f64)> {
        if !set.centred {
            return Some((0.0, 0.0, 0.0));
        }
        let (value, rest, bound, ordinary) = block(values).quotient_parts::<false>(n);
        (ordinary || value == 0.0).then_some((value, rest, bound))
    };
    let Some((mean, mean_rest, mean_bound)) = mean_of(x) else {
        return false;
    };
    let mean_error = (mean_rest.abs() + mean_bound) * margin;
    // The squares of the deviations off the float64 mean, each rounded twice
    // -- within `3 2^-53` of itself -- and their carried sum; off the exact
    // mean they sum to `n (m - μ)^2` less.
    for (square, &x) in squares.iter_mut().zip(x) {
        let d = x - mean;
        *square = d * d;
    }
    let carried = block(squares);
    let (squares, _) = two_sum(carried.sum, carried.error);
    let q = squares / n + set.eps;
    let q_error = (4.0 * unit * squares + carried.slack + n * mean_error * mean_error) / n * margin
        + 2.0 * unit * q;
    if !(q > 0.0 && q.is_finite() && q_error <= q * 2f64.powi(-30)) {
        return false;
    }
    // `r` relative to the exact inverse root: half the variance's, and the
    // root's and the quotient's roundings.
    let r = 1.0 / q.sqrt();
    let relative = (0.5 * (q_error / q) * (1.0 + q_error / q) + 2.0 * unit) * margin;
    // `Σ h (x - μ)` over some of the row's places, from the carried sums and
    // the mean's pair, each product of pairs within 2^-98 of its size: the
    // float64 nearest and how far the exact sum can be from it.
    let gathered = |h: &[f64], x: &[f64]| -> (f64, f64) {
        let across = <f64 as Element>::carried_dot(h, x);
        let (value, rest) = two_sum(across.sum, across.error);
        if !set.centred {
            return (value, (rest.abs() + across.slack) * margin);
        }
        let total = block(h);
        let (sum, error) = two_sum(total.sum, total.error);
        let along = Pair(sum, error).mul::<false>(Pair(-mean, -mean_rest));
        let left = Pair(value, rest).add(along);
        let slack = across.slack
            + mean.abs() * total.slack
            + (sum.abs() + total.slack) * mean_bound
            + (value.abs() + along.0.abs()) * 2f64.powi(-98);
        (left.0, (left.1.abs() + slack) * margin)
    };
    let mut whole = None;
    if let Some(out) = out {
        let out = &mut out[..len];
        let h = match set.weight {
            Some(weight) => {
                for ((h, &g), &w) in products.iter_mut().zip(g).zip(&weight[..len]) {
                    *h = g * w;
                }
                &*products
            }
            None => g,
        };
        let known = |values: &[f64]| values.iter().all(|value| value.is_finite());
        if !set.gain.is_finite() {
            return false;
        }
        if (set.gain == 0.0 && known(h)) || (set.centred && alike(h)) {
            // `u` is zero throughout, or its last factor is, and so, exactly,
            // is every gradient.
            out.fill(T::narrow(0.0));
        } else {
            let Some((upstream, upstream_rest, upstream_bound)) = mean_of(h) else {
                return false;
            };
            let upstream_error = (upstream_rest.abs() + upstream_bound) * margin;
            let (product, product_error) = gathered(h, x);
            if !product.is_finite() {
                return false;
            }
            whole = Some((product, product_error));
            let c = product / n;
            let c_error = (product_error / n + unit * c.abs()) * margin;
            let square = r * r;
            let square_relative = 2.0 * relative + relative * relative + unit;
            let t = square * c;
            let t_error = (square * c_error
                + (c.abs() + c_error) * square * square_relative
                + unit * t.abs())
                * margin;
            // `v = u - t d` is within `A0 + A1 |d| + A2 |v|` of the exact
            // value, and the slope, `v` times the inverse root and the gain,
            // within `B0 + B1 |d| + B2 |v|`.
            let a0 = upstream_error + t.abs() * mean_error + mean_error * t_error;
            let a1 = 3.0 * unit * t.abs() + t_error;
            let a2 = 2.0 * unit;
            let (last, relative) = (r * set.gain, (relative + unit) * margin);
            let scaled = last.abs() * (1.0 + relative) * margin;
            let (b0, b1) = (scaled * a0, scaled * a1);
            let b2 = last.abs() * ((1.0 + relative) * a2 + relative + 2.0 * unit) * margin;
            // Settled where both ends of the interval round to the same
            // value, so that every number between them does: rounding is
            // monotonic. The ends, rounded themselves, are pushed out by
            // twice what that can take from them, and a zero's sign counts.
            let mut clear = true;
            for ((cell, &x), &h) in out.iter_mut().zip(x).zip(h) {
                let d = x - mean;
                let v = (h - upstream) - t * d;
                let slope = last * v;
                let bound = b0 + b1 * d.abs() + b2 * v.abs() + 2f64.powi(-51) * slope.abs();
                let (low, high) = (T::narrow(slope - bound), T::narrow(slope + bound));
                *cell = high;
                clear &= low.widen().to_bits() == high.widen().to_bits();
            }
            if !clear {
                return false;
            }
        }
    }
    let Some(slots) = slots else {
        return true;
    };
    let part = |(sum, error): (f64, f64)| {
        let part = sum * r;
        let slack = error * r * (1.0 + relative) + part.abs() * (relative + unit);
        Carried {
            sum: part,
            error: 0.0,
            slack: slack * margin,
        }
    };
    if set.weight.is_none() {
        // One weight serves the row, and an upstream gradient that is the same
        // everywhere moves none of it.
        if !(set.centred && alike(g)) {
            slots.add(0, part(whole.unwrap_or_else(|| gathered(g, x))));
        }
    } else if set.run == 1 {
        // Each term's own roundings, and its sum's, which is added plainly.
        let near = r * (1.0 + relative) * mean_error * margin;
        let rounded = (relative + 3.1 * unit) * margin;
        let (sums, slacks) = (&mut slots.sum[..len], &mut slots.slack[..len]);
        for (((sum, slack), &x), &g) in sums.iter_mut().zip(slacks).zip(x).zip(g) {
            let term = g * ((x - mean) * r);
            let total = *sum + term;
            *slack += g.abs() * near + term.abs() * rounded + unit * total.abs();
            *sum = total;
        }
    } else {
        for (at, (g, x)) in g.chunks(set.run).zip(x.chunks(set.run)).enumerate() {
            slots.add(at, part(gathered(g, x)));
        }
    }
    true
}

/// The row's input gradients rounded into `out`: each the pass settled, and
/// the rest in whole numbers.
fn round_row<T: Output>(
    set: &Set<'_>,
    parts: &Parts<'_>,
    outcome: Outcome,
    out: &mut [T],
    open: &mut Vec<usize>,
) {
    match outcome {
        Outcome::Plain => {
            for (cell, &value) in out.iter_mut().zip(parts.value.iter()) {
                *cell = T::narrow(value);
            }
        }
        Outcome::Exact => {
            let mut put = |k: usize, value: f64| out[k] = T::narrow(value);
            exact_slopes(set, None, root_rounding::<T>(), &mut put);
        }
        Outcome::Pairs => {
            open.clear();
            for (k, cell) in out.iter_mut().enumerate() {
                let (value, clear) = T::settle_lanes(parts.value[k], parts.rest[k], parts.bound[k]);
                *cell = value;
                if !clear {
                    open.push(k);
                }
            }
            if !open.is_empty() {
                let mut put = |k: usize, value: f64| out[k] = T::narrow(value);
                exact_slopes(set, Some(open), root_rounding::<T>(), &mut put);
            }
        }
    }
}

/// The weight's gradient of a channel under statistics given rather than
/// found, `Σ g y` with `y = (x - m) / sqrt(v + eps)`, as the value nearest it:
/// the inverse root's pair is common to every term, and takes the carried
/// `Σ g x - m Σ g`; one its bound leaves open is decided in whole numbers.
pub(crate) fn given_weight_slope(
    values: &[f64],
    grad: &[f64],
    given: &Given,
    nearest: Nearest,
) -> f64 {
    let quick = || -> Option<f64> {
        let mut all = values.iter().chain(grad);
        if !(given.pairs && all.all(|&value| comfortable(value))) {
            return None;
        }
        let along = super::super::carried_with(grad, false).times(-given.mean)?;
        let moment = <f64 as Element>::carried_dot(grad, values).merge(along);
        let (scale, scale_rest) = given.scale;
        let scale = Carried {
            sum: scale,
            error: scale_rest,
            slack: generous(scale * given.relative),
        };
        let total = scale.product(moment)?;
        let (value, rest) = two_sum(total.sum, total.error);
        let known = value.is_finite() && total.slack.is_finite();
        known.then(|| (nearest.settle)(value, rest, total.slack))?
    };
    quick().unwrap_or_else(|| given_weight_exact(values, grad, given, nearest))
}

/// [`given_weight_slope`] in whole numbers. Statistics that are not finite or
/// have no root take the formula, and a term that is no finite number, which
/// no finite one beside it moves, takes the exact sign of its value.
#[cold]
#[inline(never)]
fn given_weight_exact(values: &[f64], grad: &[f64], given: &Given, nearest: Nearest) -> f64 {
    let pairs = || grad.iter().copied().zip(values.iter().copied());
    if given.formula {
        let term = |(g, x): (f64, f64)| g * ((x - given.mean) * given.root);
        return (nearest.narrow)(pairs().map(term).fold(0.0, |sum, term| sum + term));
    }
    let endless = |(g, x): (f64, f64)| {
        let side = |x: f64| f64::from(i8::from(x > given.mean) - i8::from(x < given.mean));
        let side = if x.is_nan() { x } else { side(x) };
        g * side * f64::INFINITY
    };
    let (mut finite, mut special) = (Vec::with_capacity(values.len()), 0.0);
    for (g, x) in pairs() {
        if g.is_finite() && x.is_finite() {
            finite.push((g, x));
        } else {
            special += endless((g, x));
        }
    }
    if special != 0.0 {
        return special;
    }
    let exactly = Exactly::given(given.mean, given.var, given.eps);
    let mut roots = Roots::of(vec![Some(exactly.square())]);
    roots.sum(&|_| exactly.gathered(&finite), 1, nearest)
}

/// The operands of a call to [`standardized_slopes`] and how its rows and
/// weights lie in them.
struct Rows<'a> {
    input: Floats<'a>,
    grad: Floats<'a>,
    norm: usize,
    period: usize,
    run: usize,
    eps: f64,
    centred: bool,
}

/// The gradients of each `norm`-wide row of `input` standardized -- less
/// its mean where `centred` -- under the upstream gradient `grad` and the
/// weight: the input's into `input_grad` where given, each the value nearest
/// its exact one, and, returned where `weight_grad` says how they round, the
/// weight's. The weight is `period` rows of a value for each run of `run`
/// columns -- which divides `norm` -- row `r` taking row `r % period`, and
/// each of its gradients sums the terms `g y` of every value it weighs.
///
/// A row holding a value that is not finite takes the formula's float64
/// values for the input's gradients, and reaches only the weights that serve
/// it: a term that is no finite number, which no finite one beside it moves,
/// is what the exact sign of its `y` makes it.
pub(crate) fn standardized_slopes<T: Output>(
    (input, grad): (Floats<'_>, Floats<'_>),
    weight: Option<Floats<'_>>,
    (norm, period, run): (usize, usize, usize),
    (eps, centred): (f64, bool),
    input_grad: Option<&mut [T]>,
    weight_grad: Option<Nearest>,
) -> Vec<f64> {
    if norm == 0 {
        return Vec::new();
    }
    debug_assert!(weight.is_some() || weight_grad.is_none());
    let (period, run) = (period.max(1), run.max(1));
    let (rows, width) = (input.len() / norm, norm / run);
    let narrow = |floats: &Floats<'_>| matches!(floats, Floats::Narrow(_));
    let quick = T::PLAIN
        && [Some(input), Some(grad), weight]
            .iter()
            .flatten()
            .all(narrow);
    let weights = weight.map(|weight| weight.all());
    let weights = by_value(weights.as_deref(), norm, run);
    // Rows a task takes, from the shape alone; and few enough tasks that their
    // totals stay small beside the gradient.
    let per_task = outputs_per_task(norm * 16).max(rows.div_ceil(256)).max(1);
    let slots = |rows: usize| Slots::new(if weight_grad.is_some() { rows } else { 0 }, width);
    let task = |first: usize, count: usize, quick: bool, mut out: Option<&mut [T]>| -> Slots {
        // The rows' own totals: as many as there are rows, or weights' rows.
        let mut totals = slots(count.min(period));
        let (mut x_room, mut g_room) = (input.room(norm), grad.room(norm));
        let mut work = vec![0.0f64; if quick { 2 * norm } else { 0 }];
        // The pairs' room, made for the first row that needs it.
        let mut pairs: Vec<f64> = Vec::new();
        let mut open = Vec::new();
        for nth in 0..count {
            let row = first + nth;
            let (places, slot) = (row * norm..(row + 1) * norm, row % period);
            let weights = weights.as_deref();
            let set = Set {
                x: input.held(places.clone(), &mut x_room),
                g: grad.held(places, &mut g_room),
                weight: weights
                    .filter(|_| run < norm)
                    .map(|weights| &weights[slot * norm..][..norm]),
                gain: weights.filter(|_| run == norm).map_or(1.0, |w| w[slot]),
                run,
                eps,
                centred,
            };
            let mut cells = (out.as_deref_mut()).map(|out| &mut out[nth * norm..][..norm]);
            let mut row = weight_grad.map(|_| totals.row(nth % period));
            if quick && plain_settled(&set, &mut work, cells.as_deref_mut(), row.as_mut()) {
                continue;
            }
            if pairs.is_empty() {
                pairs = vec![0.0f64; 5 * norm];
            }
            let mut parts = Parts::of(&mut pairs, norm);
            let outcome = row_slopes_fused(&set, cells.is_some(), &mut parts, row.as_mut());
            if let Some(cells) = cells {
                round_row(&set, &parts, outcome, cells, &mut open);
            }
        }
        totals
    };
    let pass = |quick: bool, out: Option<&mut [T]>| -> Slots {
        let parts = match out {
            Some(out) => par_out_chunks_mapped(out, per_task * norm, &|start, chunk| {
                task(start / norm, chunk.len() / norm, quick, Some(chunk))
            }),
            None => {
                let mut marks = vec![(); rows];
                par_out_chunks_mapped(&mut marks, per_task, &|start, chunk| {
                    task(start, chunk.len(), quick, None)
                })
            }
        };
        let mut totals = slots(period);
        for (nth, part) in parts.iter().enumerate() {
            for (at, total) in part.totals().enumerate() {
                let row = (nth * per_task + at / width) % period;
                totals.row(row).add(at % width, total);
            }
        }
        totals
    };
    let totals = pass(quick, input_grad);
    let Some(nearest) = weight_grad else {
        return Vec::new();
    };
    let mut settled = totals.settled(nearest);
    if quick && settled.iter().any(Option::is_none) {
        // From the pairs alone, before anything is taken in whole numbers.
        settled = pass(false, None).settled(nearest);
    }
    if settled.iter().any(Option::is_none) {
        let rows = Rows {
            input,
            grad,
            norm,
            period,
            run,
            eps,
            centred,
        };
        rows.settle(&mut settled, nearest);
    }
    settled.into_iter().flatten().collect()
}

impl Rows<'_> {
    /// Each of the weight's gradients that is open among `settled`, in whole
    /// numbers.
    #[cold]
    #[inline(never)]
    fn settle(&self, settled: &mut [Option<f64>], nearest: Nearest) {
        let width = self.norm / self.run;
        let open: Vec<(usize, Vec<usize>)> = settled
            .chunks(width)
            .map(|row| (0..width).filter(|&at| row[at].is_none()).collect())
            .enumerate()
            .filter(|(_, open): &(usize, Vec<usize>)| !open.is_empty())
            .collect();
        let values = par_map_indexed(open.len(), &|nth| {
            let (slot, open) = &open[nth];
            self.exact(*slot, open, nearest)
        });
        for ((slot, open), values) in open.iter().zip(values) {
            for (&at, value) in open.iter().zip(values) {
                settled[slot * width + at] = Some(value);
            }
        }
    }

    /// The gradients of the weights of row `slot` that serve the runs of
    /// columns `open`.
    fn exact(&self, slot: usize, open: &[usize], nearest: Nearest) -> Vec<f64> {
        let norm = self.norm;
        let rows = (slot..self.input.len() / norm).step_by(self.period);
        // Each row's statistics; and for one that has none, the factor that
        // takes its values to their standardized ones: zero past an infinite
        // mean square, and NaN off a mean that is not finite, from a value that
        // is not a number, and over a spread of zero.
        let rows: Vec<(usize, Result<Exactly, f64>)> = rows
            .map(|row| {
                let x = self.input.span(row * norm..(row + 1) * norm);
                let flat = self.eps == 0.0 && alike(&x) && (self.centred || x[0] == 0.0);
                let known = !flat && x.iter().all(|x| x.is_finite());
                let number = !flat && !self.centred && !x.iter().any(|x| x.is_nan());
                let factor = if number { 0.0 } else { f64::NAN };
                let of = known.then(|| Exactly::of(&x, self.eps, self.centred));
                (row * norm, of.ok_or(factor))
            })
            .collect();
        let squares = rows
            .iter()
            .map(|(_, of)| of.as_ref().ok().map(Exactly::square));
        let mut roots = Roots::of(squares.collect());
        let one = |&at: &usize| -> f64 {
            // The run's upstream gradients and values in a row.
            let pairs = |row: usize| -> Vec<(f64, f64)> {
                let places = row + at * self.run..row + (at + 1) * self.run;
                let (g, x) = (self.grad.span(places.clone()), self.input.span(places));
                g.iter().copied().zip(x.iter().copied()).collect()
            };
            let special: f64 = (rows.iter())
                .flat_map(|(row, of)| pairs(*row).into_iter().map(move |pair| (of, pair)))
                .map(|(of, (g, x))| match of {
                    Ok(_) if g.is_finite() => 0.0,
                    Ok(exactly) => g * exactly.sign(x),
                    Err(factor) => g * (x * factor),
                })
                .sum();
            if special != 0.0 {
                return (nearest.narrow)(special);
            }
            let of = |term: usize| match &rows[term] {
                (row, Ok(exactly)) => exactly.gathered(&pairs(*row)),
                _ => unreachable!("a row without statistics has no root"),
            };
            roots.sum(&of, 1, nearest)
        };
        open.iter().map(one).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generator(mut state: u64) -> impl FnMut() -> f64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            let exponent = ((state >> 3) % 17) as i32 - 8;
            (unit - 0.5) * 2f64.powi(exponent)
        }
    }

    /// Every gradient the bound settles agrees with the one taken in whole
    /// numbers, which is the definition, whether the row is ordinary, sits
    /// far from zero against its spread, or has an upstream gradient lying
    /// all but in the span of one and the standardized values.
    #[test]
    fn the_settled_gradients_are_the_exact_ones() {
        let mut next = generator(0x2545_f491_4f6c_dd1d);
        for trial in 0..48 {
            let width = 2 + trial % 9;
            let mut x: Vec<f64> = (0..width).map(|_| next()).collect();
            if trial % 4 == 1 {
                for value in &mut x {
                    *value += 1e6;
                }
            }
            let mut g: Vec<f64> = (0..width).map(|_| next()).collect();
            if trial % 3 == 2 {
                let mean = x.iter().sum::<f64>() / width as f64;
                for (gv, &xv) in g.iter_mut().zip(&x) {
                    *gv = 0.75 + 1.25 * (xv - mean) + *gv * 1e-9;
                }
            }
            let weight: Vec<f64> = (0..width).map(|_| 1.0 + next()).collect();
            for &centred in &[true, false] {
                let eps = if trial % 5 == 0 { 0.0 } else { 1e-5 };
                let each = trial % 2 == 0;
                let set = Set {
                    x: &x,
                    g: &g,
                    weight: each.then_some(weight.as_slice()),
                    gain: if each { 1.0 } else { weight[0] },
                    run: if each { 1 } else { width },
                    eps,
                    centred,
                };
                let mut room = vec![0.0f64; 5 * width];
                let mut parts = Parts::of(&mut room, width);
                let outcome = row_slopes::<false>(&set, true, &mut parts, None);
                let mut exact = vec![0.0f64; width];
                let mut put = |k: usize, value: f64| exact[k] = value;
                exact_slopes(&set, None, root_rounding::<f64>(), &mut put);
                if outcome != Outcome::Pairs {
                    continue;
                }
                for k in 0..width {
                    let (value, clear) =
                        f64::settle_lanes(parts.value[k], parts.rest[k], parts.bound[k]);
                    if clear {
                        assert_eq!(
                            value.to_bits(),
                            exact[k].to_bits(),
                            "{x:?} {g:?} {centred} {k}"
                        );
                    }
                }
            }
        }
    }

    /// The weight's gradients of rows of `norm` values, a weight to every
    /// `run` columns of each of `period` rows, in each dtype.
    fn weights_of(x: &[f64], g: &[f64], shape: (usize, usize, usize), eps: f64) -> [Vec<f64>; 2] {
        [Nearest::of::<f32>(), Nearest::of::<f64>()].map(|nearest| {
            let weight = vec![1.0; shape.1 * (shape.0 / shape.2)];
            standardized_slopes::<f64>(
                (Floats::Wide(x), Floats::Wide(g)),
                Some(Floats::Wide(&weight)),
                shape,
                (eps, true),
                None,
                Some(nearest),
            )
        })
    }

    /// Every one of the weight's gradients the bounds settle agrees with the
    /// one taken in whole numbers, for a weight to a value, to a run of
    /// them and to a row, over one row and over several.
    #[test]
    fn the_settled_weight_gradients_are_the_exact_ones() {
        let mut next = generator(0x9e37_79b9_7f4a_7c15);
        for trial in 0..60 {
            let run = [1, 2, 6][trial % 3];
            let (norm, period, rows) = (6, 1 + trial % 2, [2, 4, 6][trial % 5 % 3]);
            let single = trial % 4 == 1;
            let mut value = || {
                let value = next();
                if single {
                    f64::from(value as f32)
                } else {
                    value
                }
            };
            let x: Vec<f64> = (0..rows * norm).map(|_| value()).collect();
            let g: Vec<f64> = (0..rows * norm).map(|_| value()).collect();
            let found = weights_of(&x, &g, (norm, period, run), 1e-5);
            let whole = Rows {
                input: Floats::Wide(&x),
                grad: Floats::Wide(&g),
                norm,
                period,
                run,
                eps: 1e-5,
                centred: true,
            };
            for (nearest, found) in [Nearest::of::<f32>(), Nearest::of::<f64>()]
                .into_iter()
                .zip(found)
            {
                let mut exact = vec![None; found.len()];
                whole.settle(&mut exact, nearest);
                let exact: Vec<f64> = exact.into_iter().flatten().collect();
                assert_eq!(found, exact, "{x:?} {g:?} {run} {period}");
                if single {
                    let of = |values: &[f64]| values.iter().map(|&v| v as f32).collect::<Vec<_>>();
                    let (x, g) = (of(&x), of(&g));
                    let weight = vec![1.0f32; found.len()];
                    let mut slopes = vec![0.0f32; x.len()];
                    let quick = standardized_slopes::<f32>(
                        (Floats::Narrow(&x), Floats::Narrow(&g)),
                        Some(Floats::Narrow(&weight)),
                        (norm, period, run),
                        (1e-5, true),
                        Some(&mut slopes),
                        Some(nearest),
                    );
                    assert_eq!(quick, exact, "{x:?} {g:?} {run} {period}");
                }
            }
        }
    }

    /// An upstream gradient that is the same everywhere leaves a centred
    /// row with exactly nothing, whatever the weight is, and so a weight that
    /// serves all of it.
    #[test]
    fn a_constant_upstream_gradient_leaves_nothing() {
        let x = [0.25, -1.5, 3.0, 0.125, 7.0, 0.1, 0.7, -0.3, 0.9, 5.3];
        let g = [0.1, 0.1, 0.1, 0.1, 0.1, -0.7, -0.7, -0.7, -0.7, -0.7];
        for run in [1, 5] {
            let weight = vec![1.0 / 3.0; 5 / run];
            let mut out = vec![1.0f64; 10];
            let slopes = standardized_slopes::<f64>(
                (Floats::Wide(&x), Floats::Wide(&g)),
                Some(Floats::Wide(&weight)),
                (5, 1, run),
                (1e-5, true),
                Some(&mut out),
                Some(Nearest::of::<f64>()),
            );
            let nothing = |values: &[f64]| values.iter().all(|value| value.to_bits() == 0);
            assert!(nothing(&out), "{out:?}");
            assert_eq!((slopes.len(), nothing(&slopes)), (5 / run, run == 5));
        }
    }

    /// Rows whose standardized values are ones, so that what each adds to the
    /// weight is its upstream gradient: a sum halfway between two values goes
    /// to the even one, and to either side with the least that is added.
    #[test]
    fn a_halfway_weight_gradient_goes_to_the_even_value() {
        for (of, half) in [2f64.powi(-24), 2f64.powi(-53)].into_iter().enumerate() {
            // The last row's divisor is another one, so that the sum stands
            // over two roots.
            let x = [-1.0, 1.0, 3.0, 5.0, -2.0, 2.0];
            let sum = |rest: f64| {
                let g = [0.0, 1.0, 0.0, half, 0.0, rest];
                weights_of(&x, &g, (2, 1, 2), 0.0)[of].clone()
            };
            assert_eq!(sum(0.0), [1.0]);
            assert_eq!(sum(2f64.powi(-200)), [1.0 + 2.0 * half]);
            assert_eq!(sum(-2f64.powi(-200)), [1.0]);
            assert_eq!(sum(2.0 * half), [1.0 + 4.0 * half]);
        }
    }

    /// The input's gradients of a row holding an operand that is not finite are
    /// the formula's, whether the row is of float32s or not.
    #[test]
    fn a_row_that_is_not_finite_takes_the_formula() {
        let inf = f32::INFINITY;
        let x = [1.0f32, 2.0, 4.0, 7.0];
        let of = |g: [f32; 4], weight: &[f32], centred: bool| {
            let wide = |values: &[f32]| values.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
            let shape = (4, 1, 4 / weight.len());
            let (mut quick, mut careful) = ([0.0f32; 4], [0.0f64; 4]);
            standardized_slopes(
                (Floats::Narrow(&x), Floats::Narrow(&g)),
                Some(Floats::Narrow(weight)),
                shape,
                (1e-5, centred),
                Some(&mut quick),
                None,
            );
            standardized_slopes(
                (Floats::Wide(&wide(&x)), Floats::Wide(&wide(&g))),
                Some(Floats::Wide(&wide(weight))),
                shape,
                (1e-5, centred),
                Some(&mut careful),
                None,
            );
            for (quick, careful) in quick.iter().zip(careful) {
                assert_eq!(
                    quick.is_nan(),
                    careful.is_nan(),
                    "{g:?} {weight:?} {centred}"
                );
                assert!(quick.is_nan() || *quick == careful as f32);
            }
            quick
        };
        let plain = [1.0, -1.0, 2.0, 0.5];
        for centred in [true, false] {
            for g in [plain, [inf; 4], [-inf; 4], [1.0, inf, 1.0, 1.0], [0.0; 4]] {
                for weight in [&[1.0][..], &[0.0], &[inf], &[-inf], &[f32::NAN]] {
                    of(g, weight, centred);
                }
                for odd in [1.0, 0.0, inf, f32::NAN] {
                    of(g, &[2.0, odd, 1.0, -1.0], centred);
                    of(g, &[2.0, odd], centred);
                }
            }
        }
        assert!(
            of([inf; 4], &[1.0], true)
                .iter()
                .all(|slope| slope.is_nan())
        );
        assert!(
            of([1.0, inf, 1.0, 1.0], &[0.0], false)
                .iter()
                .all(|slope| slope.is_nan())
        );
    }

    /// A value or an upstream gradient that is not finite reaches the weights
    /// that serve it and no other.
    #[test]
    fn values_that_are_not_finite_keep_to_their_own_weights() {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        // Two weights' rows of two runs each; the second row's first run holds
        // the odd one.
        let x = [1.0, 2.0, 4.0, 7.0, 0.0, 3.0, 1.0, 0.0];
        let slopes = |place: usize, x_odd: Option<f64>, g_odd: f64| {
            let mut x = x;
            let mut g = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0];
            x[place] = x_odd.unwrap_or(x[place]);
            g[place] = g_odd;
            weights_of(&x, &g, (4, 2, 2), 1e-5)
        };
        for of in 0..2 {
            let plain = &slopes(4, None, 1.0)[of];
            let kept = |found: &[f64]| found[..2] == plain[..2];
            // An infinite gradient takes the sign of its standardized value.
            let up = &slopes(5, None, inf)[of];
            assert!(kept(up) && up[2] == inf && up[3] == plain[3], "{up:?}");
            let down = &slopes(4, None, inf)[of];
            assert!(kept(down) && down[2] == -inf && down[3] == plain[3]);
            let odd = &slopes(5, None, nan)[of];
            assert!(kept(odd) && odd[2].is_nan() && odd[3] == plain[3]);
            // One that is the same everywhere is infinite on both sides.
            let x = [1.0f32, 2.0, 4.0, 7.0];
            let endless = standardized_slopes::<f32>(
                (Floats::Narrow(&x), Floats::Narrow(&[f32::INFINITY; 4])),
                Some(Floats::Narrow(&[1.0])),
                (4, 1, 4),
                (1e-5, true),
                None,
                Some([Nearest::of::<f32>(), Nearest::of::<f64>()][of]),
            );
            assert!(endless[0].is_nan());
            // A row that has no mean has no standardized values.
            for value in [inf, -inf, nan] {
                let lost = &slopes(5, Some(value), 0.0)[of];
                assert!(kept(lost) && lost[2].is_nan() && lost[3].is_nan());
            }
        }
    }
}
