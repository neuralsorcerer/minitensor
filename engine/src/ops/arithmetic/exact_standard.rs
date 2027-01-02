// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Standardized float64 values rounded once.
//!
//! A normalization layer takes each value of a slice less the slice's mean,
//! over the root of the slice's variance plus a floor `eps` -- or, not
//! centred, over the root of its mean square plus the floor -- and may then
//! scale it by a weight and shift it by a bias. Computed in float64 step by
//! step, most outputs of a float64 layer came out an ulp or more from the
//! exact value. Here each is the float64 nearest it.
//!
//! The mean, the variance and the inverse root are carried as pairs of
//! float64s with bounds on how far each is from the exact value, so that
//! each output is a pair and a bound, and settled where the bound places it.
//! An output the bound leaves open, and every output of a slice whose values
//! lie too far out for the pairs to be bounded, is decided in whole numbers:
//! with `n` values, sum `S` and sum of squares `Q`, the standardized value is
//! the root of `U / D` with its sign, where centred `U = (n x - S)^2` and
//! `D = n Q - S^2 + eps n^2`, and not centred `U = n x^2` and
//! `D = Q + eps n`. Without an affine part that root is rounded directly;
//! with one, `w y + b` is placed against the halfway points around a guess
//! by comparing squares.

use std::borrow::Cow;
use std::cmp::Ordering;

use super::nearest::Nearest;
use super::{
    Carried, Element, Floats, Output, Total, at_least, shifted, subtract, times_zero, two_sum,
};

#[path = "exact_standard_slope.rs"]
mod slope;

pub(crate) use self::slope::{given_weight_slope, standardized_slopes};

/// A slice's statistics as pairs of float64s, with bounds.
pub(crate) struct Standard {
    /// The mean, within `centre_bound` of `centre + centre_rest`; zero when
    /// not centred.
    centre: f64,
    centre_rest: f64,
    centre_bound: f64,
    /// The inverse root, within `scale_relative` of `scale + scale_rest`
    /// relative to it.
    scale: f64,
    scale_rest: f64,
    scale_relative: f64,
}

/// Whether a value lies far enough inside the range that its squares,
/// products and their errors stay ordinary float64s.
#[inline(always)]
fn comfortable(value: f64) -> bool {
    let size = value.abs();
    (value == 0.0) | ((size >= 2f64.powi(-300)) & (size <= 2f64.powi(300)))
}

/// Whether every value is the first one, a finite number, or there is none.
#[inline(always)]
fn alike(values: &[f64]) -> bool {
    let alike = |first: &f64| first.is_finite() && values.iter().all(|value| value == first);
    values.first().is_none_or(alike)
}

/// `x · y` and its exact error, by a fused multiply-add where `FMA`.
#[inline(always)]
fn split<const FMA: bool>(x: f64, y: f64) -> (f64, f64) {
    let product = x * y;
    let error = if FMA {
        x.mul_add(y, -product)
    } else {
        super::product_error(x, y, product)
    };
    (product, error)
}

/// A bound grown a little past itself, so that the roundings of its own
/// arithmetic cannot leave it short.
#[inline(always)]
fn generous(bound: f64) -> f64 {
    bound * (1.0 + 2f64.powi(-40))
}

impl Standard {
    /// The statistics of `values`, all finite, or None where a value or a
    /// statistic lies too far out for the pairs to be bounded.
    ///
    /// Inlined, so that its products are fused where the caller is built
    /// with fused multiply-adds: a call of its own is built without them,
    /// and each of its `mul_add`s was a call into a software one.
    #[inline(always)]
    pub(crate) fn of<const FMA: bool>(values: &[f64], eps: f64, centred: bool) -> Option<Self> {
        if !comfortable(eps) {
            return None;
        }
        let ((centre, centre_rest, centre_bound), total) = moments::<FMA>(values, centred)?;
        // Over the count, and the floor added.
        let (mean, mean_rest, mean_bound, ordinary) =
            total.quotient_parts::<FMA>(values.len() as f64);
        if !ordinary && mean != 0.0 {
            return None;
        }
        let (high, carry) = two_sum(mean, eps);
        let low = carry + mean_rest;
        let bound = generous(mean_bound + low.abs() * 2f64.powi(-52));
        let (scale, scale_rest, scale_relative) = inverse_root::<FMA>(high, low, bound)?;
        Some(Self {
            centre,
            centre_rest,
            centre_bound,
            scale,
            scale_rest,
            scale_relative,
        })
    }

    /// The statistics of a variance's gradient over `values`, all finite,
    /// for `ddof` below their count `n` -- each deviation times
    /// `2 / (n - ddof)` -- or with `root` of a standard deviation's, each
    /// over the root of `(n - ddof)` times the sum of the squared
    /// deviations; None where a value or a statistic lies too far out for
    /// the pairs to be bounded.
    #[inline(always)]
    fn spread<const FMA: bool>(values: &[f64], (ddof, root): (usize, bool)) -> Option<Self> {
        let m = (values.len() - ddof) as f64;
        let ((centre, centre_rest, centre_bound), total) = moments::<FMA>(values, true)?;
        let (scale, scale_rest, scale_relative) = if root {
            let (high, low, bound, ordinary) = total.times(m)?.quotient_parts::<FMA>(1.0);
            if !ordinary {
                return None;
            }
            inverse_root::<FMA>(high, low, generous(bound))?
        } else {
            // `2 / m` as a pair: `q m` lies within a rounding of 2, so the
            // remainder `2 - q m` is exact, and its quotient rounds once.
            let q = 2.0 / m;
            let (product, error) = split::<FMA>(q, m);
            (q, ((2.0 - product) - error) / m, 2f64.powi(-100))
        };
        Some(Self {
            centre,
            centre_rest,
            centre_bound,
            scale,
            scale_rest,
            scale_relative,
        })
    }

    /// `x` less the mean: a pair and how far the exact deviation can be from
    /// it.
    #[inline(always)]
    fn deviation(&self, x: f64) -> (f64, f64, f64) {
        deviation(x, self.centre, self.centre_rest, self.centre_bound)
    }

    /// The float64 nearest the standardized `x` -- times `weight` plus
    /// `bias` with `affine` -- where the bound settles it, as the pair's
    /// float64 nearest and whether it did.
    #[inline(always)]
    pub(crate) fn settled<const FMA: bool>(
        &self,
        x: f64,
        affine: Option<(f64, f64)>,
    ) -> (f64, bool) {
        self.settled_to::<f64, FMA>(x, affine)
    }

    /// [`Standard::settled`] for an output of `T`: the value of `T` nearest
    /// the pair, and whether the bound settles it.
    #[inline(always)]
    pub(crate) fn settled_to<T: Output, const FMA: bool>(
        &self,
        x: f64,
        affine: Option<(f64, f64)>,
    ) -> (T, bool) {
        let (high, low, error) = self.deviation(x);
        let (product, product_error) = split::<FMA>(high, self.scale);
        let parts = [
            high * self.scale_rest,
            low * self.scale,
            low * self.scale_rest,
        ];
        let cross = parts[0] + parts[1] + parts[2];
        let (value, rest) = two_sum(product, product_error + cross);
        // The pair is zero only where the deviation from the pair's mean
        // is, the values lying well inside the range; and a zero is the
        // formula's: a zero input keeps its sign, as `x - 0` and `x · r` do,
        // and a value equal to a mean that is not zero gives a positive zero.
        let value = if (value == 0.0) & (x == 0.0) {
            x
        } else {
            value
        };
        let size = value.abs() + rest.abs();
        // The cross terms' roundings are of each part, however they cancel.
        let spread = parts.iter().map(|part| part.abs()).sum::<f64>();
        let bound = generous(
            size * self.scale_relative
                + error * (self.scale.abs() + self.scale_rest.abs()) * (1.0 + self.scale_relative)
                + (2.0 * spread + (product_error + cross).abs()) * 2f64.powi(-52),
        );
        // Whether the standardized value's sign is certain: the pair's,
        // where the bound cannot carry it across zero, or an exact zero's.
        let signed = (value.abs() > rest.abs() + bound) | (bound == 0.0);
        match affine {
            None => {
                let (settled, clear) = T::settle_lanes(value, rest, bound);
                (settled, clear & comfortable(value))
            }
            Some((weight, bias)) => {
                let (scaled, scaled_error) = split::<FMA>(value, weight);
                let carried = rest * weight;
                let (head, head_error) = two_sum(scaled, bias);
                let tail = head_error + (scaled_error + carried);
                let (sum, sum_rest) = two_sum(head, tail);
                let bound = generous(
                    bound * weight.abs()
                        + (carried.abs() + (scaled_error + carried).abs() + tail.abs())
                            * 2f64.powi(-52),
                );
                // Where the product is a zero, `head` is `w y + b` exactly,
                // signed as the formula signs it given the sign of `y`, which
                // adding the zero `tail` could turn.
                let direct = (value == 0.0) | (weight == 0.0);
                let sum = if direct { head } else { sum };
                let (settled, clear) = T::settle_lanes(sum, sum_rest, bound);
                let ordinary = comfortable(value)
                    & comfortable(sum)
                    & comfortable(weight)
                    & comfortable(bias)
                    & (!direct | signed);
                (settled, clear & ordinary)
            }
        }
    }
}

/// The mean of `values` as a pair and its bound -- zeros where not
/// centred -- and the carried sum of the squared deviations from it, or None
/// where a value or the mean lies too far out for the pairs. The mean of
/// values all alike is that value and their deviations are zeros, each
/// exactly.
#[inline(always)]
fn moments<const FMA: bool>(values: &[f64], centred: bool) -> Option<((f64, f64, f64), Carried)> {
    let count = values.len();
    if count == 0 || count >= 1 << 40 || !values.iter().all(|&value| comfortable(value)) {
        return None;
    }
    if centred && alike(values) {
        return Some(((values[0], 0.0, 0.0), Carried::default()));
    }
    let n = count as f64;
    let (centre, centre_rest, centre_bound) = if centred {
        let sum = super::carried_with(values, false);
        let (value, rest, bound, ordinary) = sum.quotient_parts::<FMA>(n);
        if !ordinary && value != 0.0 {
            return None;
        }
        (value, rest, bound)
    } else {
        (0.0, 0.0, 0.0)
    };
    // The sum of the squared deviations, a block at a time: each deviation
    // a pair within `error` of the exact one, its square split, the large
    // parts added by two-sums and the small ones in float64 with their
    // magnitudes kept for the bound.
    let block = |values: &[f64]| -> Carried {
        let (mut large, mut small, mut magnitude, mut drift) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &x in values {
            let (high, low, error) = deviation(x, centre, centre_rest, centre_bound);
            let (square, square_error) = split::<FMA>(high, high);
            let tail = square_error + (2.0 * high + low) * low;
            let (sum, carry) = two_sum(large, square);
            large = sum;
            small += carry + tail;
            magnitude += carry.abs() + tail.abs() + square_error.abs();
            // A deviation within `error` of the pair moves its square by at
            // most `error · (2 |pair| + error)`.
            drift += error * (2.0 * (high.abs() + low.abs()) + error);
        }
        // Each float64 sum of `m` terms that are not negative falls short
        // of the exact sum by at most `m + 4` units of its last place in
        // all, the terms' own roundings included: the roundings of the small
        // parts are bounded by twice that, and the drift grown by it.
        let m = values.len() as f64;
        let slack = generous(
            magnitude * (m + 4.0) * 2f64.powi(-52) + drift * (1.0 + (m + 4.0) * 2f64.powi(-52)),
        );
        Carried {
            sum: large,
            error: small,
            slack,
        }
    };
    // Blocks merged pairwise, so that the bound grows with the depth of the
    // merges rather than with the square of the count.
    let total = if count <= super::BLOCK {
        block(values)
    } else {
        let blocks = values.chunks(super::BLOCK).map(block).collect();
        crate::ops::util::pairwise_fold(blocks, Carried::default(), Carried::merge)
    };
    Some(((centre, centre_rest, centre_bound), total))
}

/// What a training step leaves in a channel's running buffers from its
/// values: `(1 - m) old + m new` for the mean and for the variance, `new` the
/// values' own mean and, over the `runs` equal runs they come in -- one for
/// `batch_norm`, a sample's positions for `instance_norm` -- the mean of
/// each run's variance over its count less one, nothing for a run of one
/// value; each the value nearest its exact one of the dtype its buffer has.
///
/// A buffer that is not finite takes the formula and leaves the other one
/// alone; and among values that are not finite, the mean is what those add up
/// to and the variance is NaN.
pub(crate) fn running_update(
    values: &[f64],
    buffers: [(f64, Nearest); 2],
    momentum: f64,
    runs: usize,
) -> [f64; 2] {
    let finite = values.iter().all(|value| value.is_finite());
    let moved = if finite {
        let known = |old: f64| if old.is_finite() { old } else { 0.0 };
        let buffers = buffers.map(|(old, nearest)| (known(old), nearest));
        running_finite(values, buffers, momentum, runs.max(1))
    } else {
        let mean: f64 = values.iter().filter(|value| !value.is_finite()).sum();
        [momentum * mean, f64::NAN]
    };
    std::array::from_fn(|i| {
        let (old, nearest) = buffers[i];
        if finite && old.is_finite() {
            moved[i]
        } else {
            (nearest.narrow)((1.0 - momentum) * old + moved[i])
        }
    })
}

/// [`running_update`] for values and buffers that are all finite. For
/// float32 buffers first in plain float64 from carried sums with a bound, as
/// [`plain_row`] takes its statistics; then from the pairs [`moments`]
/// carries; and in whole numbers where neither settles both.
fn running_finite(
    values: &[f64],
    [(mean, of_mean), (var, of_var)]: [(f64, Nearest); 2],
    momentum: f64,
    runs: usize,
) -> [f64; 2] {
    let count = values.len();
    let per = count / runs;
    let (n, r, p) = (count as f64, runs as f64, per as f64);
    // What a run's squared deviations are over: a single value has none.
    let free = (p - 1.0).max(1.0);
    let unit = 2f64.powi(-53);
    let (centre, centre_rest, centre_bound, ordinary) =
        <f64 as Element>::block(values).quotient_parts::<false>(n);
    let centre = (ordinary || centre == 0.0).then_some((centre, centre_rest, centre_bound));
    if of_mean.plain.is_some()
        && of_var.plain.is_some()
        && let Some((centre, centre_rest, centre_bound)) = centre
    {
        // A run at a time, its mean and the sum of the squares off it carried
        // as `plain_row` bounds them, over the run's count less one; the
        // runs' sum rounding once an addition and the quotient once more.
        // Then `(1 - m) old + m new` in float64, `1 - m`, its product and the
        // other product and their sum each rounding once. Settled where both
        // ends of the interval round alike.
        let margin = 1.0 + 2f64.powi(-20);
        let (mut spreads, mut error, mut clear) = (0.0f64, 0.0f64, true);
        let mut squares = Vec::with_capacity(per);
        for run in values.chunks(per) {
            let (middle, rest, bound, ordinary) =
                <f64 as Element>::block(run).quotient_parts::<false>(p);
            clear &= ordinary || middle == 0.0;
            let middle_error = (rest.abs() + bound) * margin;
            squares.clear();
            squares.extend(run.iter().map(|&x| (x - middle) * (x - middle)));
            let total = <f64 as Element>::block(&squares);
            let (sum, _) = two_sum(total.sum, total.error);
            let spread = sum / free;
            spreads += spread;
            error += (4.0 * unit * sum + total.slack + p * middle_error * middle_error) / free
                * margin
                + unit * (spread + spreads.abs());
        }
        let spread = spreads / r;
        let spread_error = error / r * margin + unit * spread;
        let blend = |old: f64, new: f64, error: f64, nearest: Nearest| -> Option<f64> {
            let (kept, moved) = ((1.0 - momentum) * old, momentum * new);
            let y = kept + moved;
            let bound =
                (2.0 * unit * kept.abs() + unit * (moved.abs() + y.abs()) + momentum * error)
                    * margin
                    + 2f64.powi(-51) * y.abs();
            let [low, high] = [y - bound, y + bound].map(nearest.narrow);
            (low.to_bits() == high.to_bits()).then_some(high)
        };
        let centre_error = (centre_rest.abs() + centre_bound) * margin;
        if clear
            && let (Some(mean), Some(var)) = (
                blend(mean, centre, centre_error, of_mean),
                blend(var, spread, spread_error, of_var),
            )
        {
            return [mean, var];
        }
    }
    // The pairs: each run's squares as the forward's statistics take them,
    // their quotients summed as a carried pair; `1 - m` exact as a
    // two-sum's, each product split, and the statistic within its bound.
    let spread = || -> Option<(f64, f64, f64)> {
        let (mut sum, mut error, mut slack) = (0.0f64, 0.0f64, 0.0f64);
        for run in values.chunks(per) {
            let (spread, rest, bound) = run_spread(run)?;
            let (total, carry) = two_sum(sum, spread);
            sum = total;
            let term = carry + rest;
            error += term;
            slack += bound + (term.abs() + error.abs()) * unit;
        }
        let total = Carried {
            sum,
            error,
            slack: generous(slack),
        };
        let (value, rest, bound, ordinary) = total.quotient_parts::<false>(r);
        (ordinary || value == 0.0).then_some((value, rest, bound))
    };
    let blend = |old: f64, new: (f64, f64, f64), nearest: Nearest| -> Option<f64> {
        let (new, new_rest, new_bound) = new;
        let (keep, keep_low) = two_sum(1.0, -momentum);
        let (kept, kept_error) = split::<false>(keep, old);
        let kept_low = keep_low * old;
        let (moved, moved_error) = split::<false>(momentum, new);
        let moved_low = momentum * new_rest;
        let (head, head_error) = two_sum(kept, moved);
        let (first, second) = (kept_error + kept_low, moved_error + moved_low);
        let inner = first + second;
        let tail = head_error + inner;
        let (value, value_rest) = two_sum(head, tail);
        let bound = generous(
            momentum * new_bound
                + (kept_low.abs()
                    + moved_low.abs()
                    + first.abs()
                    + second.abs()
                    + inner.abs()
                    + tail.abs())
                    * unit,
        );
        let ordinary = [old, new, momentum, keep, kept, moved, value]
            .iter()
            .all(|&v| comfortable(v));
        if !ordinary {
            return None;
        }
        (nearest.settle)(value, value_rest, bound)
    };
    if let (Some(centre), Some(spread)) = (centre, spread())
        && let (Some(mean), Some(var)) = (blend(mean, centre, of_mean), blend(var, spread, of_var))
    {
        return [mean, var];
    }
    running_exact(values, [(mean, of_mean), (var, of_var)], momentum, runs)
}

/// A run's variance over its count less one, as a pair and its bound, from
/// the squares [`moments`] carries: in the widest build the CPU runs, each
/// product's error exact either way, so the same to the bit.
fn run_spread(run: &[f64]) -> Option<(f64, f64, f64)> {
    use crate::ops::arithmetic::extended::fused;
    fused!(run_spread_lanes(run: &[f64]) -> Option<(f64, f64, f64)>)
}

#[inline(always)]
fn run_spread_lanes<const FMA: bool>(run: &[f64]) -> Option<(f64, f64, f64)> {
    let (_, squares) = moments::<FMA>(run, true)?;
    let free = (run.len() as f64 - 1.0).max(1.0);
    let (spread, rest, bound, ordinary) = squares.quotient_parts::<FMA>(free);
    (ordinary || spread == 0.0).then_some((spread, rest, bound))
}

/// [`running_update`] in whole numbers: with `S = Σx` over every value, `P`
/// values a run and each run's `D = P Σx^2 - S_run^2`, the mean
/// `((1 - m) old n + m S) / n` and the variance
/// `((1 - m) old R P (P - 1) + m ΣD) / (R P (P - 1))`, each rounded once;
/// where `P` is one, `P - 1` is taken as one and every `D` is zero.
#[cold]
#[inline(never)]
fn running_exact(
    values: &[f64],
    [(mean, of_mean), (var, of_var)]: [(f64, Nearest); 2],
    momentum: f64,
    runs: usize,
) -> [f64; 2] {
    let per = values.len() / runs;
    let (mut sum, mut divisors) = (Whole::float(0.0), Whole::float(0.0));
    for run in values.chunks(per) {
        let exactly = Exactly::of(run, 0.0, true);
        sum = sum.plus(&exactly.sum);
        divisors = divisors.plus(&exactly.divisor);
    }
    let count = Whole::float(values.len() as f64);
    let keep = Whole::float(1.0).plus(&Whole::float(momentum).negated());
    let rate = Whole::float(momentum);
    let mean = (of_mean.quotient)(
        keep.times(&Whole::float(mean))
            .times(&count)
            .plus(&rate.times(&sum))
            .total(),
        count.total(),
    );
    let pairs = Whole::float(runs as f64)
        .times(&Whole::float(per as f64))
        .times(&Whole::float((per as f64 - 1.0).max(1.0)));
    let var = (of_var.quotient)(
        keep.times(&Whole::float(var))
            .times(&pairs)
            .plus(&rate.times(&divisors))
            .total(),
        pairs.total(),
    );
    [mean, var]
}

/// The inverse root of `high + low`, which is within `bound` of the
/// variance plus the floor, as a pair and its bound relative to it, by one
/// Newton step from the float64 one: the step's own error is below 2^-100 of
/// it, and the pair's error and `bound` move it by half their part of it.
/// None where the root lies too far out for the pairs.
#[inline(always)]
fn inverse_root<const FMA: bool>(high: f64, low: f64, bound: f64) -> Option<(f64, f64, f64)> {
    if !(2f64.powi(-600)..=2f64.powi(600)).contains(&high) || bound >= high * 2f64.powi(-60) {
        return None;
    }
    let first = 1.0 / high.sqrt();
    let (square, square_error) = split::<FMA>(first, first);
    let (product, product_error) = split::<FMA>(high, square);
    let residual = (product - 1.0) + (product_error + high * square_error + low * square);
    let correction = -0.5 * first * residual;
    let (scale, scale_rest) = two_sum(first, correction);
    Some((
        scale,
        scale_rest,
        generous(2f64.powi(-96) + (bound / high) * 0.5),
    ))
}

/// `x` less the mean `centre + rest`, which is within `bound` of the exact
/// one: a pair and how far the exact deviation can be from it.
#[inline(always)]
fn deviation(x: f64, centre: f64, rest: f64, bound: f64) -> (f64, f64, f64) {
    let (head, head_error) = two_sum(x, -centre);
    let tail = head_error - rest;
    let (high, low) = two_sum(head, tail);
    (high, low, tail.abs() * 2f64.powi(-52) + bound)
}

/// A whole number of `2^least`, with its sign.
#[derive(Clone)]
struct Whole {
    negative: bool,
    limbs: Vec<u64>,
    least: i32,
}

impl Whole {
    /// A total's value, its zero limbs at either end trimmed away.
    fn of(total: Total) -> Self {
        let (negative, limbs, least) = total.difference();
        Self {
            negative,
            limbs,
            least,
        }
        .trimmed()
    }

    fn trimmed(mut self) -> Self {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        let low = self.limbs.iter().take_while(|&&limb| limb == 0).count();
        if low > 0 {
            self.limbs.drain(..low);
            self.least += 64 * low as i32;
        }
        if self.limbs.is_empty() {
            self.negative = false;
        }
        self
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn negated(mut self) -> Self {
        if !self.is_zero() {
            self.negative = !self.negative;
        }
        self
    }

    fn times(&self, other: &Self) -> Self {
        let mut limbs = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &x) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &y) in other.limbs.iter().enumerate() {
                let sum = u128::from(x) * u128::from(y) + u128::from(limbs[i + j]) + carry;
                limbs[i + j] = sum as u64;
                carry = sum >> 64;
            }
            limbs[i + other.limbs.len()] = carry as u64;
        }
        Self {
            negative: self.negative != other.negative,
            limbs,
            least: self.least + other.least,
        }
        .trimmed()
    }

    fn plus(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let least = self.least.min(other.least);
        let mut a = shifted(&self.limbs, (self.least - least) as usize);
        let mut b = shifted(&other.limbs, (other.least - least) as usize);
        let negative = if self.negative == other.negative {
            if a.len() < b.len() {
                std::mem::swap(&mut a, &mut b);
            }
            a.push(0);
            let mut carry = false;
            for (index, limb) in a.iter_mut().enumerate() {
                let other = b.get(index).copied().unwrap_or(0);
                let (value, first) = limb.overflowing_add(other);
                let (value, second) = value.overflowing_add(u64::from(carry));
                *limb = value;
                carry = first || second;
            }
            self.negative
        } else if at_least(&a, &b) {
            subtract(&mut a, &b);
            self.negative
        } else {
            subtract(&mut b, &a);
            a = b;
            other.negative
        };
        Self {
            negative,
            limbs: a,
            least,
        }
        .trimmed()
    }

    fn sign(&self) -> Ordering {
        match (self.is_zero(), self.negative) {
            (true, _) => Ordering::Equal,
            (false, true) => Ordering::Less,
            (false, false) => Ordering::Greater,
        }
    }

    fn total(self) -> Total {
        let empty = vec![0u64; self.limbs.len()];
        if self.negative {
            Total {
                positive: empty,
                negative: self.limbs,
                least: self.least,
            }
        } else {
            Total {
                positive: self.limbs,
                negative: empty,
                least: self.least,
            }
        }
    }

    /// A float64's exact value.
    fn float(value: f64) -> Self {
        Self::of(Total::of_wide(std::iter::once(value)).expect("finite"))
    }
}

/// A slice's statistics in whole numbers, for its outputs the bound leaves
/// open.
pub(crate) struct Exactly {
    count: f64,
    centred: bool,
    sum: Whole,
    divisor: Whole,
}

impl Exactly {
    /// The statistics of `values`, all finite.
    pub(crate) fn of(values: &[f64], eps: f64, centred: bool) -> Self {
        let n = values.len() as f64;
        let sum = Whole::of(Total::of_wide(values.iter().copied()).expect("finite"));
        let factor = if centred { n } else { 1.0 };
        let mut terms: Vec<(f64, f64, f64)> =
            values.iter().map(|&value| (factor, value, value)).collect();
        terms.push((eps, n, factor));
        let mut divisor = Whole::of(Total::of_terms(&terms));
        if centred {
            divisor = divisor.plus(&sum.times(&sum).negated());
        }
        Self {
            count: n,
            centred,
            sum,
            divisor,
        }
    }

    /// Statistics given rather than found: `x` less `mean`, over the root
    /// of `var + eps`.
    pub(crate) fn given(mean: f64, var: f64, eps: f64) -> Self {
        Self {
            count: 1.0,
            centred: true,
            sum: Whole::float(mean),
            divisor: Whole::of(Total::of_terms(&[(var, 1.0, 1.0), (eps, 1.0, 1.0)])),
        }
    }

    /// [`Standard::spread`]'s statistics in whole numbers: the divisor
    /// `(n (n - ddof) / 2)^2` for a variance's gradient, and
    /// `n (n - ddof) (n Q - S^2)` for a standard deviation's.
    fn spread(values: &[f64], (ddof, root): (usize, bool)) -> Self {
        let n = values.len() as f64;
        let m = Whole::float((values.len() - ddof) as f64);
        let sum = Whole::of(Total::of_wide(values.iter().copied()).expect("finite"));
        let divisor = if root {
            let terms: Vec<_> = values.iter().map(|&value| (n, value, value)).collect();
            let spread = Whole::of(Total::of_terms(&terms)).plus(&sum.times(&sum).negated());
            spread.times(&Whole::float(n)).times(&m)
        } else {
            let half = Whole::float(0.5 * n).times(&m);
            half.times(&half)
        };
        Self {
            count: n,
            centred: true,
            sum,
            divisor,
        }
    }

    /// The standardized `x` as the root of `U / D` and its sign: `U` and
    /// whether the value is negative.
    fn numerator(&self, x: f64) -> (Whole, bool) {
        if self.centred {
            let scaled = Whole::of(Total::of_terms(&[(self.count, x, 1.0)]));
            let deviation = scaled.plus(&self.sum.clone().negated());
            let negative = deviation.negative;
            (deviation.times(&deviation), negative)
        } else {
            (
                Whole::of(Total::of_terms(&[(self.count, x, x)])),
                x.is_sign_negative() && x != 0.0,
            )
        }
    }

    /// The sign of the standardized `x` as a float: one, minus one, or zero.
    fn sign(&self, x: f64) -> f64 {
        match self.numerator(x) {
            (square, _) if square.is_zero() => 0.0,
            (_, negative) => {
                if negative {
                    -1.0
                } else {
                    1.0
                }
            }
        }
    }

    /// The number whose root the sum `Σ g y` of standardized values times
    /// others stands over, whose numerator [`Exactly::gathered`] is: `D`, and
    /// not centred `n D`.
    fn square(&self) -> Total {
        if self.centred {
            self.divisor.clone().total()
        } else {
            self.divisor.times(&Whole::float(self.count)).total()
        }
    }

    /// `Σ g y` over the finite pairs `(g, x)`, times the root of
    /// [`Exactly::square`]: `n Σ g x - S Σ g`, and not centred `n Σ g x`.
    fn gathered(&self, pairs: &[(f64, f64)]) -> Total {
        let across = Total::of_term_iter(pairs.iter().map(|&(g, x)| (self.count, g, x)));
        if !self.centred {
            return across;
        }
        let along = Total::of_wide(pairs.iter().map(|&(g, _)| g)).expect("finite");
        Whole::of(across)
            .plus(&self.sum.times(&Whole::of(along)).negated())
            .total()
    }

    /// The float64 nearest the standardized `x`, times `weight` plus `bias`
    /// with `affine`; `guess` is a float64 near it.
    pub(crate) fn value(&self, x: f64, affine: Option<(f64, f64)>, guess: f64) -> f64 {
        self.value_to::<f64>(x, affine, guess)
    }

    /// The standardized value -- the root of `U / D` with its sign -- as the
    /// value of `T` nearest it, and where `U` is zero the formula's zero: a
    /// zero input keeps its sign, a value equal to a mean that is not zero
    /// gives a positive zero.
    fn standardized<T: Output>(&self, x: f64, square: Whole, negative: bool) -> T {
        if square.is_zero() && !self.divisor.is_zero() {
            return T::narrow(if x == 0.0 { x } else { 0.0 });
        }
        let magnitude = square
            .total()
            .quotient_root::<T>(self.divisor.clone().total())
            .widen();
        T::narrow(if negative { -magnitude } else { magnitude })
    }

    /// [`Exactly::value`] as the value of `T` nearest it.
    ///
    /// With an affine part the float64 nearest is found first. Narrowed, it
    /// rounds again, which goes astray only where it is itself the halfway
    /// point between two values of `T`; there the exact value's side of it
    /// decides.
    pub(crate) fn value_to<T: Output>(&self, x: f64, affine: Option<(f64, f64)>, guess: f64) -> T {
        let (square, negative) = self.numerator(x);
        let Some((weight, bias)) = affine else {
            return self.standardized::<T>(x, square, negative);
        };
        // `w y + b` with `y = s sqrt(U / D)`: the gain `g = w s` and the
        // value `g sqrt(U / D) + b`.
        let gain = if negative { -weight } else { weight };
        let plain = square.is_zero() || self.divisor.is_zero();
        if !(weight.is_finite() && bias.is_finite()) && !plain {
            let unit = if negative { -1.0 } else { 1.0 };
            return T::narrow(beside_infinity(unit, (weight, bias)));
        }
        if gain == 0.0 || plain {
            // A zero product, whose sum with the bias float64 holds exactly
            // and signs as the formula does, or a value that is not finite.
            let wide: f64 = self.standardized::<f64>(x, square, negative);
            let product = if plain {
                wide * weight
            } else {
                times_zero(wide, weight)
            };
            return T::narrow(product + bias);
        }
        let weighed = square.times(&Whole::float(gain).times(&Whole::float(gain)));
        let bias_exact = Whole::float(bias);
        // How `g sqrt(U / D) + b` compares with `m`, a float64 or a halfway
        // point between two.
        let compare = |m: &Whole| -> Ordering {
            let v = m.plus(&bias_exact.clone().negated());
            let positive = gain > 0.0;
            match (positive, v.sign()) {
                (true, Ordering::Less | Ordering::Equal) => Ordering::Greater,
                (false, Ordering::Greater | Ordering::Equal) => Ordering::Less,
                _ => {
                    let order = weighed
                        .plus(&v.times(&v).times(&self.divisor).negated())
                        .sign();
                    if positive { order } else { order.reverse() }
                }
            }
        };
        // The float64s in order, as whole numbers: both zeros at zero, the
        // negatives below it.
        let key = |value: f64| -> i64 {
            let bits = value.to_bits() as i64;
            if bits < 0 { -(bits & i64::MAX) } else { bits }
        };
        let float = |key: i64| -> f64 {
            if key < 0 {
                -f64::from_bits(key.unsigned_abs())
            } else {
                f64::from_bits(key as u64)
            }
        };
        let top = key(f64::MAX);
        // The halfway point between the float64 at `k` and the next one up,
        // and whether the value lies at or below it.
        let halfway = |k: i64| -> Whole {
            let low = float(k);
            let mut half = if k == top {
                // Past the largest float64, half its gap: the overflow line.
                Whole::float(low).plus(&Whole::float(2f64.powi(970)))
            } else {
                Whole::float(low).plus(&Whole::float(float(k + 1)))
            };
            half.least -= 1;
            half
        };
        let not_above = |k: i64| compare(&halfway(k)) != Ordering::Greater;
        // The least `k` whose halfway point up is not below the value: from
        // the guess, by steps that double until the value is passed, then by
        // halving.
        let start = key(if guess.is_finite() { guess } else { 0.0 }).clamp(-top, top);
        let (mut low, mut high) = if not_above(start) {
            let mut step = 1i64;
            let mut high = start;
            loop {
                let next = high.saturating_sub(step).max(-top - 1);
                if next == -top - 1 || !not_above(next) {
                    break (next, high);
                }
                high = next;
                step = step.saturating_mul(2);
            }
        } else {
            let mut step = 1i64;
            let mut low = start;
            loop {
                let next = low.saturating_add(step).min(top);
                if not_above(next) {
                    break (low, next);
                }
                if next == top {
                    // Past the overflow line: the value rounds to infinity.
                    return T::narrow(f64::INFINITY);
                }
                low = next;
                step = step.saturating_mul(2);
            }
        };
        // `low` is below the answer (or past the bottom), `high` is it or above.
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            if not_above(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        if high == -top {
            // At or past the overflow line below the lowest float64, a tie
            // going out as it does at the top.
            let line = Whole::float(-f64::MAX).plus(&Whole::float(-(2f64.powi(970))));
            if compare(&line) != Ordering::Greater {
                return T::narrow(f64::NEG_INFINITY);
            }
        }
        let mut answer = float(high);
        if answer.to_bits() & 1 == 1 && compare(&halfway(high)) == Ordering::Equal {
            // A tie with the next one up goes to the even of the two.
            answer = if high == top {
                f64::INFINITY
            } else {
                float(high + 1)
            };
        }
        if answer == 0.0 && compare(&Whole::float(0.0)) == Ordering::Less {
            // A negative value too small for any float64 rounds to the zero
            // below; an exact zero, the product cancelling the bias, is the
            // positive one.
            answer = -0.0;
        }
        let narrow = T::narrow(answer);
        if !answer.is_finite() || narrow.widen() == answer {
            return narrow;
        }
        // Within half a float64's gap of `answer`.
        let half = (answer.next_up() - answer)
            .abs()
            .max((answer - answer.next_down()).abs())
            * 0.5;
        let side =
            |high: f64, low: f64| Some(compare(&Whole::float(high).plus(&Whole::float(low))));
        T::split(answer, 0.0, half, side).unwrap_or(narrow)
    }
}

/// Each `norm`-wide row of `input` standardized into `out` -- less its mean
/// where `centred`, then times the weight plus the bias where given -- each
/// the value of `T` nearest its exact value. Each parameter is `period` rows
/// of a value for each `run` columns, which divides `norm`, row `r` taking
/// row `r % period`. A row holding a value that is not finite takes the
/// formula in float64, which carries it as it comes. An `eps` that is
/// negative or not finite, which the layers refuse, leaves `out` as it is.
pub(crate) fn standardized_rows<T: Output>(
    input: Floats<'_>,
    (norm, period, run): (usize, usize, usize),
    (weight, bias): (Option<&[f64]>, Option<&[f64]>),
    (eps, centred): (f64, bool),
    out: &mut [T],
) {
    if norm == 0 || !(eps.is_finite() && eps >= 0.0) {
        return;
    }
    let (period, run) = (period.max(1), run.max(1));
    let (weights, biases) = (by_value(weight, norm, run), by_value(bias, norm, run));
    let affine = |row: usize| {
        let slot = row % period;
        if run == norm {
            return Affine::constant(
                weights.as_ref().map_or(1.0, |values| values[slot]),
                biases.as_ref().map_or(-0.0, |values| values[slot]),
            );
        }
        let at = slot * norm..(slot + 1) * norm;
        Affine::each(
            weights.as_ref().map(|values| &values[at.clone()]),
            biases.as_ref().map(|values| &values[at]),
        )
    };
    // Rows a task takes, by their work: the plain pass a float32 row takes
    // is light beside the pairs a float64 one does.
    let per_task = crate::ops::map::outputs_per_task(if T::PLAIN { norm } else { norm * 8 }).max(1);
    crate::ops::map::par_out_chunks(out, per_task * norm, &|start, out| {
        // The row in float64, and its squares for the plain pass.
        let mut room = input.room(norm);
        let mut squares = vec![0.0f64; if T::PLAIN { norm } else { 0 }];
        for (row, cells) in (start / norm..).zip(out.chunks_mut(norm)) {
            let shape = Row {
                affine: affine(row),
                eps,
                centred,
                spread: None,
            };
            let values = input.held(row * norm..(row + 1) * norm, &mut room);
            one_row(values, &mut squares, &shape, cells);
        }
    });
}

/// Rows of a parameter with one value for each `run` columns of `norm` as rows
/// of a value a column -- but where a row has only the one, as they are.
fn by_value(values: Option<&[f64]>, norm: usize, run: usize) -> Option<Cow<'_, [f64]>> {
    values.map(|values| {
        if run == 1 || run == norm {
            return Cow::Borrowed(values);
        }
        (values.iter())
            .flat_map(|&value| std::iter::repeat_n(value, run))
            .collect()
    })
}

/// `w y + b` where `w` or `b` is not finite, from a `d` with the sign of `y` or
/// zero as it is: a finite `w` times it is finite, however large, and an
/// infinite one is an infinity, however small `y`.
fn beside_infinity(d: f64, (weight, bias): (f64, f64)) -> f64 {
    d.clamp(-1.0, 1.0) * weight + bias
}

/// A channel's statistics and parameters as an evaluation pass takes them,
/// given rather than found from its values: each output
/// `w (x - m) / sqrt(v + eps) + b`. See [`given_values`].
pub(crate) struct Given {
    mean: f64,
    var: f64,
    eps: f64,
    weight: f64,
    bias: f64,
    /// `1 / sqrt(v + eps)` in float64, and the bound on `d r` it leaves
    /// against `|d|`: the floor's sum, the root and the quotient each round
    /// once, and so does the deviation.
    root: f64,
    spread: f64,
    /// The inverse root as a pair and `w` times it, each within `relative`
    /// of the exact value relative to it; the float64 root where the pairs
    /// are not taken.
    scale: (f64, f64),
    gain: (f64, f64),
    relative: f64,
    pairs: bool,
    /// Whether every value takes the formula: statistics that are not finite,
    /// or a variance and floor that are not positive.
    formula: bool,
    /// Whether the weight and the bias are finite.
    bounded: bool,
}

impl Given {
    pub(crate) fn new(mean: f64, var: f64, eps: f64, (weight, bias): (f64, f64)) -> Self {
        let unit = 2f64.powi(-53);
        let margin = 1.0 + 2f64.powi(-20);
        let root = 1.0 / (var + eps).sqrt();
        let relative = (0.5 * unit * (1.0 + 2.0 * unit) + 2.0 * unit) * margin;
        let spread = root * (relative + unit * (1.0 + relative)) * margin;
        let formula = !([mean, var, eps].iter().all(|v| v.is_finite()) && var + eps > 0.0);
        let bounded = weight.is_finite() && bias.is_finite();
        let (high, low) = two_sum(var, eps);
        let parameters = [mean, var, eps, weight, bias];
        let pair = (!formula && parameters.iter().all(|&v| comfortable(v)))
            .then(|| inverse_root::<false>(high, low, 0.0))
            .flatten();
        let (scale, gain, relative) = match pair {
            Some((scale, scale_rest, relative)) => {
                // `w` times the pair, but for the rounding of `w s'`, which
                // is below 2^-104 of it.
                let (gain, gain_error) = split::<false>(weight, scale);
                let gain_rest = gain_error + weight * scale_rest;
                (
                    (scale, scale_rest),
                    (gain, gain_rest),
                    generous(relative + 2f64.powi(-104)),
                )
            }
            None => ((root, 0.0), (weight * root, 0.0), 0.0),
        };
        Self {
            mean,
            var,
            eps,
            weight,
            bias,
            root,
            spread,
            scale,
            gain,
            relative,
            pairs: pair.is_some(),
            formula,
            bounded,
        }
    }

    /// The plain float64 output for `x` and its bound, as [`plain_outputs`]
    /// bounds it: `d r` within `spread |d| + |d r| 2^-53`, and the product
    /// and sum each rounding once more.
    #[inline(always)]
    fn plain(&self, x: f64) -> (f64, f64) {
        let unit = 2f64.powi(-53);
        let margin = 1.0 + 2f64.powi(-20);
        let d = x - self.mean;
        let z = d * self.root;
        let p = z * self.weight;
        let y = p + self.bias;
        let bound = (self.weight.abs() * (self.spread * d.abs() + unit * z.abs())
            + unit * (p.abs() + y.abs()))
            * margin
            + 2f64.powi(-51) * y.abs();
        (y, bound)
    }

    /// `A (d + d') + b` for `x`, with the exact deviation `d + d'` and `A`
    /// the gain's pair, as the value of `T` nearest it and whether its bound
    /// settles it: never for a value that is not finite or lies too far out
    /// for the pairs. Without branches, for a pass over a run or row.
    ///
    /// The pair is the exact `(A + A') (d + d') + b` but for the roundings
    /// of the cross terms `A d'` and `A' d`, of their sum and of the tail's
    /// two additions, each within 2^-53 of itself, and the dropped `A' d'`;
    /// and `A + A'` is within `relative` of the exact gain.
    #[inline(always)]
    fn pair<T: Output, const FMA: bool>(&self, x: f64) -> (T, bool) {
        let (d, d_low) = two_sum(x, -self.mean);
        let (a, a_low) = self.gain;
        let (product, product_error) = split::<FMA>(a, d);
        let cross = a * d_low + a_low * d;
        let (head, head_error) = two_sum(product, self.bias);
        let inner = product_error + cross;
        let tail = head_error + inner;
        let (value, rest) = two_sum(head, tail);
        let bound = generous(
            (a.abs() + a_low.abs()) * (d.abs() + d_low.abs()) * self.relative
                + (a.abs() * d_low.abs()
                    + a_low.abs() * d.abs()
                    + cross.abs()
                    + inner.abs()
                    + tail.abs())
                    * 2f64.powi(-53)
                + a_low.abs() * d_low.abs(),
        );
        // Where the product is a zero, `head` is the formula's sum exactly
        // and signed as it signs it, which adding the zero `tail` could turn.
        let direct = (d == 0.0) | (a == 0.0);
        let value = if direct { head } else { value };
        let ordinary = comfortable(d) & comfortable(product) & comfortable(value);
        let (settled, clear) = T::settle_lanes(value, rest, bound);
        (settled, clear & ordinary & self.pairs)
    }

    /// The output for `x`: for a float32 first in plain float64 with a
    /// bound, then from [`Given::pair`], and only where neither settles it,
    /// in whole numbers.
    #[inline(always)]
    fn value<T: Output, const FMA: bool>(&self, x: f64) -> T {
        if self.formula | !x.is_finite() {
            return T::narrow((x - self.mean) * self.root * self.weight + self.bias);
        }
        if !self.bounded {
            return T::narrow(beside_infinity(x - self.mean, (self.weight, self.bias)));
        }
        if T::PLAIN {
            let (y, bound) = self.plain(x);
            let (low, high) = (T::narrow(y - bound), T::narrow(y + bound));
            if low.widen().to_bits() == high.widen().to_bits() {
                return high;
            }
        }
        match self.pair::<T, FMA>(x) {
            (settled, true) => settled,
            _ => self.exact(x),
        }
    }

    /// The output for a finite `x` in whole numbers, for one the bounds leave
    /// open.
    #[cold]
    #[inline(never)]
    pub(crate) fn exact<T: Output>(&self, x: f64) -> T {
        let guess = (x - self.mean) * self.root * self.weight + self.bias;
        Exactly::given(self.mean, self.var, self.eps).value_to::<T>(
            x,
            Some((self.weight, self.bias)),
            guess,
        )
    }
}

/// Each of `values` under its channel's statistics into `out`, the channels
/// taken in turn from `givens`: one for a run of a channel's values, or a
/// row's worth for a row of one value a channel. Each output is the value of
/// `T` nearest its exact one; a value that is not finite, and every value of
/// a channel whose statistics are not finite or whose variance plus `eps` is
/// not positive, takes the formula in float64.
pub(crate) fn given_values<T: Element + Output>(values: &[T], givens: &[Given], out: &mut [T]) {
    // A float32 output first in plain float64 over the whole run or row, a
    // pass the compiler can lay out lane by lane; settled where both ends of
    // each interval round alike, a zero's sign counted.
    if T::PLAIN {
        let mut clear = true;
        let mut settle = |cell: &mut T, (y, bound): (f64, f64)| {
            let (low, high) = (T::narrow(y - bound), T::narrow(y + bound));
            *cell = high;
            clear &= low.widen().to_bits() == high.widen().to_bits();
        };
        if let [given] = givens {
            for (cell, &x) in out.iter_mut().zip(values) {
                settle(cell, given.plain(x.wide()));
            }
        } else {
            for ((cell, &x), given) in out.iter_mut().zip(values).zip(givens) {
                settle(cell, given.plain(x.wide()));
            }
        }
        if clear {
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        if unsafe { given_pairs_fma(values, givens, out) } {
            return;
        }
    }
    given_each(values, givens, out);
}

/// Each output from its pair where the bound settles it, in one pass,
/// built with AVX2 and fused multiply-adds: whether every one did.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn given_pairs_fma<T: Element + Output>(values: &[T], givens: &[Given], out: &mut [T]) -> bool {
    let mut clear = true;
    if let [given] = givens {
        for (cell, &x) in out.iter_mut().zip(values) {
            let (value, settled) = given.pair::<T, true>(x.wide());
            *cell = value;
            clear &= settled;
        }
    } else {
        for ((cell, &x), given) in out.iter_mut().zip(values).zip(givens) {
            let (value, settled) = given.pair::<T, true>(x.wide());
            *cell = value;
            clear &= settled;
        }
    }
    clear
}

/// Each output one value at a time, from its pair and in whole numbers
/// where that does not settle it: a run or row the passes left open, or
/// every one on a CPU without fused multiply-adds. Each product's error is
/// exact either way, so the values are the same to the bit.
#[inline(never)]
fn given_each<T: Element + Output>(values: &[T], givens: &[Given], out: &mut [T]) {
    for ((cell, &x), given) in out.iter_mut().zip(values).zip(givens.iter().cycle()) {
        *cell = given.value::<T, false>(x.wide());
    }
}

/// How a row is standardized.
struct Row<'a> {
    affine: Affine<'a>,
    eps: f64,
    centred: bool,
    /// For a variance's gradient `(ddof, false)`, and for a standard
    /// deviation's `(ddof, true)`: the deviations over `(n - ddof) / 2`, or
    /// over the root of `n - ddof` times the sum of their squares, in place
    /// of the root of their mean square plus `eps`.
    spread: Option<(usize, bool)>,
}

/// What a row's standardized values are taken times and plus.
#[derive(Clone, Copy)]
enum Affine<'a> {
    /// Nothing, which changes no value at all.
    Identity,
    /// One weight and one bias for every value.
    Constant(f64, f64),
    /// A weight and a bias for each value, a missing one changing none.
    Each(Option<&'a [f64]>, Option<&'a [f64]>),
}

/// The gradient of the variance of `values` at `g` -- `2 g (x - mean) /
/// (n - ddof)` for each of the `n` values -- or with `root` of their
/// standard deviation, `g (x - mean) / sqrt((n - ddof) Σ (x - mean)^2)`,
/// into `out`: each the value of `T` nearest its exact one, found as
/// [`standardized_rows`] finds a standardized value, `g` the weight.
///
/// Values that are not all finite have a variance of NaN and NaN gradients, as
/// does a NaN `g`. Values all alike have no spread to move, and each gradient
/// is `g · 0`, the corner's zero slope for a standard deviation. An infinite
/// `g` gives an infinity of each deviation's sign, and NaN where the deviation
/// is exactly zero; so does any `g` over no more values than `ddof`, where a
/// zero over nothing is NaN.
pub(crate) fn spread_slopes<T: Output>(
    values: &[f64],
    g: f64,
    (ddof, root): (usize, bool),
    out: &mut [T],
) {
    let spread = (ddof, root);
    let over_nothing = values.len() <= ddof;
    let alike = alike(values);
    if g.is_nan()
        || (over_nothing && (alike || g == 0.0))
        || !values.iter().all(|value| value.is_finite())
    {
        out.fill(T::narrow(f64::NAN));
        return;
    }
    if alike {
        out.fill(T::narrow(g * 0.0));
        return;
    }
    if g.is_infinite() || over_nothing {
        // Only which side of the mean a value lies on counts, whatever the
        // squares are over.
        let exactly = Exactly::spread(values, (0, false));
        for (slot, &x) in out.iter_mut().zip(values) {
            let (square, negative) = exactly.numerator(x);
            let side = if negative { -g } else { g };
            *slot = T::narrow(if square.is_zero() {
                f64::NAN
            } else {
                side / 0.0
            });
        }
        return;
    }
    let shape = Row {
        affine: Affine::constant(g, -0.0),
        eps: 0.0,
        centred: true,
        spread: Some(spread),
    };
    // Room for the squares, which only the plain float32 pass takes.
    let mut squares = vec![0.0f64; if T::PLAIN { values.len() } else { 0 }];
    one_row(values, &mut squares, &shape, out);
}

impl<'a> Affine<'a> {
    /// One weight and one bias for every value. A weight of one and a bias of
    /// negative zero change none; a bias of positive zero still turns a
    /// negative zero positive.
    fn constant(weight: f64, bias: f64) -> Self {
        if weight == 1.0 && bias == 0.0 && bias.is_sign_negative() {
            Self::Identity
        } else {
            Self::Constant(weight, bias)
        }
    }

    /// A weight and a bias for each value.
    fn each(weights: Option<&'a [f64]>, biases: Option<&'a [f64]>) -> Self {
        if weights.is_none() && biases.is_none() {
            Self::Identity
        } else {
            Self::Each(weights, biases)
        }
    }

    /// The weight and bias of value `i`, where it takes any: a missing one is
    /// the value that changes nothing.
    #[inline(always)]
    fn at(self, i: usize) -> Option<(f64, f64)> {
        match self {
            Self::Identity => None,
            Self::Constant(weight, bias) => Some((weight, bias)),
            Self::Each(weight, bias) => {
                Some((weight.map_or(1.0, |w| w[i]), bias.map_or(-0.0, |b| b[i])))
            }
        }
    }
}

/// One row: for a float32 output first in plain float64 with a bound, then
/// each output from its pair where the bound settles it, and only where one
/// did not, the row in whole numbers.
fn one_row<T: Output>(row: &[f64], squares: &mut [f64], shape: &Row<'_>, out: &mut [T]) {
    if !row.iter().all(|value| value.is_finite()) {
        return formula_row(row, shape, out);
    }
    if T::PLAIN && plain_row_built(row, squares, shape, out) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { pair_row_fma(row, shape, out) };
    }
    pair_row::<T, false>(row, shape, out);
}

/// [`pair_row`] built with AVX2 and fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn pair_row_fma<T: Output>(row: &[f64], shape: &Row<'_>, out: &mut [T]) {
    pair_row::<T, true>(row, shape, out);
}

/// Each output from its pair where the bound settles it, and then, only
/// where one did not, the row's outputs again by [`exact_row`].
#[inline(always)]
fn pair_row<T: Output, const FMA: bool>(row: &[f64], shape: &Row<'_>, out: &mut [T]) {
    let standard = match shape.spread {
        None => Standard::of::<FMA>(row, shape.eps, shape.centred),
        Some(spread) => Standard::spread::<FMA>(row, spread),
    };
    let Some(standard) = standard else {
        return exact_row(row, shape, None, out);
    };
    // A loop for each kind of parameter, so that none is told apart for each
    // value.
    let clear = match shape.affine {
        Affine::Identity => pair_outputs::<T, FMA>(row, &standard, |_| None, out),
        Affine::Constant(weight, bias) => {
            pair_outputs::<T, FMA>(row, &standard, |_| Some((weight, bias)), out)
        }
        each => pair_outputs::<T, FMA>(row, &standard, |i| each.at(i), out),
    };
    if !clear {
        exact_row(row, shape, Some(&standard), out);
    }
}

/// Each output of a row from its pair: whether every bound settles its own.
#[inline(always)]
fn pair_outputs<T: Output, const FMA: bool>(
    row: &[f64],
    standard: &Standard,
    affine: impl Fn(usize) -> Option<(f64, f64)>,
    out: &mut [T],
) -> bool {
    let mut clear = true;
    for (i, (cell, &x)) in out.iter_mut().zip(row).enumerate() {
        let (value, settled) = standard.settled_to::<T, FMA>(x, affine(i));
        *cell = value;
        clear &= settled;
    }
    clear
}

/// [`plain_row`] in the widest build the CPU runs: built with AVX2 it holds
/// four float64s to a register, and Rust neither fuses nor reorders the
/// arithmetic, so every value and bound is the same to the bit.
fn plain_row_built<T: Output>(
    row: &[f64],
    squares: &mut [f64],
    shape: &Row<'_>,
    out: &mut [T],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { plain_row_avx2(row, squares, shape, out) };
    }
    plain_row(row, squares, shape, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn plain_row_avx2<T: Output>(
    row: &[f64],
    squares: &mut [f64],
    shape: &Row<'_>,
    out: &mut [T],
) -> bool {
    plain_row(row, squares, shape, out)
}

/// A row's outputs in plain float64 for a float32 output, each with a bound
/// on how far its roundings can have moved it: whether every bound places
/// its value clear of the halfway points around it.
///
/// The mean and the sum of squares are carried sums, each within a few
/// units of its own last place, so that the deviation `d` is within
/// `e + |d| 2^-53` of the exact one and the inverse root within `ρ` of it,
/// relative to it. Then `z = d r` is within `B0 + B1 |d| + |z| 2^-53`,
/// `p = z w` within `|w|` times that and `|p| 2^-53`, and `y = p + b` within
/// that and `|y| 2^-53`. The margins cover the bounds' own roundings.
#[inline(always)]
fn plain_row<T: Output>(row: &[f64], squares: &mut [f64], shape: &Row<'_>, out: &mut [T]) -> bool {
    let n = row.len() as f64;
    let unit = 2f64.powi(-53);
    let margin = 1.0 + 2f64.powi(-20);
    let (mean, mean_error) = if shape.centred {
        let (value, rest, bound, ordinary) =
            <f64 as Element>::block(row).quotient_parts::<false>(n);
        if !(ordinary || value == 0.0) {
            return false;
        }
        (value, (rest.abs() + bound) * margin)
    } else {
        (0.0, 0.0)
    };
    // The squares, each rounded twice -- within `3 2^-53` of itself -- and
    // their carried sum; off the exact mean they sum to `n (m - μ)^2` less.
    for (square, &x) in squares.iter_mut().zip(row) {
        let d = x - mean;
        *square = d * d;
    }
    let total = <f64 as Element>::block(squares);
    let (sum, _) = super::two_sum(total.sum, total.error);
    let off = 4.0 * unit * sum + total.slack + n * mean_error * mean_error;
    // The mean square plus the floor, or for a standard deviation's
    // gradient the sum of squares times `n - ddof`, each operation rounding
    // once; a variance's gradient takes `2 / (n - ddof)` itself.
    let (q, q_error) = match shape.spread {
        None => {
            let q = sum / n + shape.eps;
            (q, off / n * margin + 2.0 * unit * q)
        }
        Some((ddof, root)) => {
            let m = n - ddof as f64;
            if !root {
                let scale = (2.0 / m, unit * margin);
                return plain_scaled(row, (mean, mean_error), scale, shape.affine, out);
            }
            let q = sum * m;
            (q, off * m * margin + unit * q)
        }
    };
    if !(q > 0.0 && q.is_finite() && q_error <= q * 2f64.powi(-30)) {
        return false;
    }
    let r = 1.0 / q.sqrt();
    let relative = (0.5 * (q_error / q) * (1.0 + q_error / q) + 2.0 * unit) * margin;
    plain_scaled(row, (mean, mean_error), (r, relative), shape.affine, out)
}

/// [`plain_row`]'s outputs from the mean, within `mean_error` of the exact
/// one, and the factor `r` each deviation is taken times, within `relative`
/// of the exact one relative to it.
#[inline(always)]
fn plain_scaled<T: Output>(
    row: &[f64],
    (mean, mean_error): (f64, f64),
    (r, relative): (f64, f64),
    affine: Affine<'_>,
    out: &mut [T],
) -> bool {
    let unit = 2f64.powi(-53);
    let margin = 1.0 + 2f64.powi(-20);
    let b0 = r * (1.0 + relative) * mean_error * margin;
    let b1 = r * (relative + unit * (1.0 + relative)) * margin;
    let statistics = (mean, r, b0, b1);
    // A loop for each kind of parameter, so that none is tested or looked up
    // through an option for each value.
    let len = row.len();
    match affine {
        Affine::Constant(weight, bias) => plain_outputs(row, statistics, |_| weight, |_| bias, out),
        Affine::Each(Some(w), Some(b)) => {
            let (w, b) = (&w[..len], &b[..len]);
            plain_outputs(row, statistics, |i| w[i], |i| b[i], out)
        }
        Affine::Each(Some(w), None) => {
            let w = &w[..len];
            plain_outputs(row, statistics, |i| w[i], |_| -0.0, out)
        }
        Affine::Each(None, Some(b)) => {
            let b = &b[..len];
            plain_outputs(row, statistics, |_| 1.0, |i| b[i], out)
        }
        Affine::Identity | Affine::Each(None, None) => {
            plain_outputs(row, statistics, |_| 1.0, |_| -0.0, out)
        }
    }
}

/// [`plain_row`]'s outputs from its statistics: `z = d r` is within
/// `B0 + B1 |d| + |z| 2^-53` of the exact value, `p = z w` within `|w|` times
/// that and `|p| 2^-53`, and `y = p + b` within that and `|y| 2^-53`; each
/// settled where both ends of its interval round to the same value, so that
/// every number between them does, rounding being monotonic. A zero's sign
/// counts. A NaN, which an infinite weight makes of a `z` rounded to zero,
/// settles nothing.
#[inline(always)]
fn plain_outputs<T: Output>(
    row: &[f64],
    (mean, r, b0, b1): (f64, f64, f64, f64),
    weight: impl Fn(usize) -> f64,
    bias: impl Fn(usize) -> f64,
    out: &mut [T],
) -> bool {
    let unit = 2f64.powi(-53);
    let margin = 1.0 + 2f64.powi(-20);
    let mut clear = true;
    for (i, (cell, &x)) in out.iter_mut().zip(row).enumerate() {
        let (weight, bias) = (weight(i), bias(i));
        let d = x - mean;
        let z = d * r;
        let p = z * weight;
        let y = p + bias;
        let bound = (weight.abs() * (b0 + b1 * d.abs() + unit * z.abs())
            + unit * (p.abs() + y.abs()))
            * margin
            + 2f64.powi(-51) * y.abs();
        let (low, high) = (T::narrow(y - bound), T::narrow(y + bound));
        *cell = high;
        clear &= (low.widen().to_bits() == high.widen().to_bits()) & !y.is_nan();
    }
    clear
}

/// A row holding a value that is not finite: the formula in float64.
#[cold]
#[inline(never)]
fn formula_row<T: Output>(row: &[f64], shape: &Row<'_>, out: &mut [T]) {
    let n = row.len() as f64;
    let mean = if shape.centred {
        row.iter().sum::<f64>() / n
    } else {
        0.0
    };
    let var = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let r = 1.0 / (var + shape.eps).sqrt();
    for (i, (cell, &x)) in out.iter_mut().zip(row).enumerate() {
        let (weight, bias) = shape.affine.at(i).unwrap_or((1.0, -0.0));
        *cell = T::narrow((x - mean) * r * weight + bias);
    }
}

/// A row's outputs where the quick ones did not all settle, or where its
/// statistics could not be bounded: each output its bound settles from the
/// pair, and the rest in whole numbers.
#[cold]
#[inline(never)]
fn exact_row<T: Output>(row: &[f64], shape: &Row<'_>, standard: Option<&Standard>, out: &mut [T]) {
    let exactly = match shape.spread {
        None => Exactly::of(row, shape.eps, shape.centred),
        Some(spread) => Exactly::spread(row, spread),
    };
    for (i, &x) in row.iter().enumerate() {
        let plain = match standard.map(|standard| standard.settled::<false>(x, None)) {
            Some((value, true)) => value,
            Some((value, false)) => exactly.value(x, None, value),
            None => exactly.value(x, None, 0.0),
        };
        let affine = shape.affine.at(i);
        let guess = affine.map_or(plain, |(weight, bias)| plain * weight + bias);
        out[i] = match standard.map(|standard| standard.settled_to::<T, false>(x, affine)) {
            Some((value, true)) => value,
            _ => exactly.value_to::<T>(x, affine, guess),
        };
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

    /// Every output the bound settles agrees with the one taken in whole
    /// numbers, which is the definition.
    #[test]
    fn the_quick_outputs_are_the_exact_ones() {
        let mut next = generator(0x9e37_79b9_7f4a_7c15);
        for trial in 0..60 {
            let width = 1 + trial % 11;
            let mut row: Vec<f64> = (0..width).map(|_| next()).collect();
            if trial % 5 == 0 {
                // A mean that dominates the spread.
                for value in &mut row {
                    *value += 1e6;
                }
            }
            if trial % 7 == 3 {
                // Zeros of both signs, about a mean of exactly zero.
                let half = row.clone();
                row.extend(half.iter().map(|value| -value));
                row.extend([-0.0, 0.0]);
            }
            for &centred in &[true, false] {
                let eps = if trial % 3 == 0 { 0.0 } else { 1e-5 };
                let exactly = Exactly::of(&row, eps, centred);
                let quick = Standard::of::<false>(&row, eps, centred);
                for &x in &row {
                    let weight = next();
                    let bias = next();
                    for affine in [
                        None,
                        Some((weight, bias)),
                        Some((weight, 0.0)),
                        Some((weight, -0.0)),
                        Some((0.0, -0.0)),
                        Some((-0.0, -0.0)),
                    ] {
                        let Some(standard) = &quick else {
                            continue;
                        };
                        let (value, clear) = standard.settled::<false>(x, affine);
                        // From the quick value and from far off alike.
                        let want = exactly.value(x, affine, value);
                        assert_eq!(
                            exactly.value(x, affine, -value * 3.0 + 1.0).to_bits(),
                            want.to_bits()
                        );
                        if clear {
                            assert_eq!(
                                value.to_bits(),
                                want.to_bits(),
                                "{row:?} {x} {affine:?} {centred}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The standardized row, times `weight` plus `bias` where given.
    fn standardize(
        row: &[f64],
        centred: bool,
        eps: f64,
        weight: Option<f64>,
        bias: Option<f64>,
    ) -> Vec<f64> {
        let n = row.len();
        let one = |value: Option<f64>, times: usize| value.map(|value| vec![value; times]);
        // One weight and bias for the row, and one for each of its values.
        let [out, each] = [1, n].map(|times| {
            let (weights, biases) = (one(weight, times), one(bias, times));
            let mut out = vec![f64::NAN; n];
            standardized_rows::<f64>(
                Floats::Wide(row),
                (n, 1, n / times),
                (weights.as_deref(), biases.as_deref()),
                (eps, centred),
                &mut out,
            );
            out
        });
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            each.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        out
    }

    /// An infinite weight meets the exact sign of what it weighs, though its
    /// deviation rounds to zero or it lies below every float; and a finite
    /// product, however large, adds nothing to an infinite bias.
    #[test]
    fn a_weight_or_bias_that_is_not_finite_meets_the_sign_of_the_value() {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        let same = |got: &[f64], want: &[f64]| {
            for (got, want) in got.iter().zip(want) {
                assert!(got == want || got.is_nan() && want.is_nan(), "{got} {want}");
            }
        };
        // One less the mean of these is a third of -1e-30.
        let narrow = |row: &[f32], weight: f64, bias: f64| {
            let mut out = vec![0.0f32; row.len()];
            let affine = (Some(&[weight][..]), Some(&[bias][..]));
            let shape = (row.len(), 1, row.len());
            standardized_rows(Floats::Narrow(row), shape, affine, (1e-5, true), &mut out);
            out.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()
        };
        for (weight, bias, want) in [
            (inf, 0.5, [-inf, inf, -inf]),
            (-inf, 0.5, [inf, -inf, inf]),
            (nan, 0.5, [nan; 3]),
            (f64::MAX, -inf, [-inf; 3]),
            (2.0, nan, [nan; 3]),
            (0.0, inf, [inf; 3]),
            (inf, -inf, [-inf, nan, -inf]),
        ] {
            let wide = standardize(&[1.0, 2.0, 1e-30], true, 1e-5, Some(weight), Some(bias));
            same(&wide, &want);
            same(&narrow(&[1.0, 2.0, 1e-30], weight, bias), &want);
        }
        // An exact zero, and nothing over nothing.
        let row = [1.0, 2.0, 3.0];
        same(
            &standardize(&row, true, 0.0, Some(inf), None),
            &[-inf, nan, inf],
        );
        same(
            &standardize(&[2.0], true, 0.0, Some(1.0), Some(inf)),
            &[nan],
        );
        let given = |weight: f64, bias: f64| {
            let given = [Given::new(1.0, 1e300, 1e-5, (weight, bias))];
            let mut out = vec![0.0; 3];
            given_values(&[1.0, 1f64.next_up(), 1f64.next_down()], &given, &mut out);
            out
        };
        same(&given(inf, 0.5), &[nan, inf, -inf]);
        same(&given(f64::MAX, -inf), &[-inf; 3]);
        // Values that no float64 holds, for the statistics are so large.
        let far = [Given::new(0.0, 1e300, 0.0, (-inf, 0.0))];
        let mut out = vec![0.0; 2];
        given_values(&[5e-324, -5e-324], &far, &mut out);
        same(&out, &[-inf, inf]);
    }

    /// A zero output is signed as the formula signs it: a zero input keeps
    /// its sign, a value equal to a mean that is not zero gives a positive
    /// zero, `w · y + b` signs a zero product as float64 does, and a value
    /// too small for any float64 rounds to the zero on its side.
    #[test]
    fn zeros_are_signed_as_the_formula_signs_them() {
        let same = |got: f64, want: f64| {
            assert_eq!(got.to_bits(), want.to_bits(), "{got} where {want}");
        };
        // A zero input keeps its sign, not centred and about a mean of zero.
        let zero_first = [-0.0, 3.0, 4.0];
        same(standardize(&zero_first, false, 0.0, None, None)[0], -0.0);
        same(
            standardize(&[0.0, 3.0, 4.0], false, 0.0, None, None)[0],
            0.0,
        );
        same(
            standardize(&zero_first, false, 0.0, Some(-2.0), None)[0],
            0.0,
        );
        same(
            standardize(&zero_first, false, 0.0, Some(2.0), Some(0.0))[0],
            0.0,
        );
        same(
            standardize(&[-0.0, 1.0, -1.0], true, 1e-5, None, None)[0],
            -0.0,
        );
        same(
            standardize(&[0.0, 1.0, -1.0], true, 1e-5, None, None)[0],
            0.0,
        );
        // A value equal to a mean that is not zero gives a positive zero, and
        // the weight and bias sign it as `w · y + b` does.
        let middle = [2.0, 1.0, 3.0];
        same(standardize(&middle, true, 1e-5, None, None)[0], 0.0);
        same(standardize(&middle, true, 1e-5, Some(-1.0), None)[0], -0.0);
        same(
            standardize(&middle, true, 1e-5, Some(-1.0), Some(0.0))[0],
            0.0,
        );
        // A zero weight times a negative value, plus a bias.
        same(
            standardize(&middle, true, 1e-5, Some(0.0), Some(-0.0))[1],
            -0.0,
        );
        same(
            standardize(&middle, true, 1e-5, Some(-0.0), Some(-0.0))[1],
            0.0,
        );
        same(
            standardize(&middle, true, 1e-5, Some(0.0), Some(1.5))[1],
            1.5,
        );
        // -1/3 times the smallest float64 rounds to the zero below.
        let mut tenth = [0.0; 10];
        tenth[9] = 1.0;
        let smallest = f64::from_bits(1);
        same(
            standardize(&tenth, true, 0.0, Some(smallest), None)[0],
            -0.0,
        );
        same(
            standardize(&tenth, true, 0.0, Some(smallest), Some(0.0))[0],
            -0.0,
        );
    }
}
