// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Standardized values rounded once.
//!
//! A normalization layer takes each value of a slice less the slice's mean,
//! over the root of the slice's variance plus a floor `eps` -- or, not
//! centred, over the root of its mean square plus the floor -- and may then
//! scale it by a weight and shift it by a bias. Computed in float64 step by
//! step, most outputs of a float64 layer came out an ulp or more from the
//! exact value, and a float32 one's too wherever the bias all but cancels the
//! product. Here each output is the value of its dtype, float32 or float64,
//! nearest the exact one.
//!
//! A float32 output is taken first in plain float64 with a bound on its
//! roundings (`plain`), which nearly always settles it. Otherwise, and for
//! float64, the mean, the variance and the inverse root are carried as pairs of
//! float64s with bounds on how far each is from the exact value, so that
//! each output is a pair and a bound, and settled where the bound places it.
//! An output the bound leaves open, and every output of a slice whose values
//! lie too far out for the pairs to be bounded, is decided in whole numbers
//! (`whole`): with `n` values, sum `S` and sum of squares `Q`, the
//! standardized value is the root of `U / D` with its sign, where centred
//! `U = (n x - S)^2` and `D = n Q - S^2 + eps n^2`, and not centred
//! `U = n x^2` and `D = Q + eps n`. Without an affine part that root is
//! rounded directly; with one, `w y + b` is placed against the halfway points
//! around a guess by comparing squares.
//!
//! | module | what it holds |
//! |---|---|
//! | `plain` | the first pass of a float32 result, and the analysis of its error |
//! | `whole` | the statistics in whole numbers, which define every result |
//! | `slope` | the gradients of standardized values, and of the weight |
//! | `given` | values standardized by statistics that are given |
//! | `running` | the running statistics a training step leaves |

use std::borrow::Cow;

use self::plain::{Mean, plain_row};
use self::whole::Exactly;
use super::{Carried, Floats, Output, two_sum};

#[path = "exact_standard_given.rs"]
mod given;
#[path = "exact_standard_plain.rs"]
mod plain;
#[path = "exact_standard_running.rs"]
mod running;
#[path = "exact_standard_slope.rs"]
mod slope;
#[path = "exact_standard_whole.rs"]
mod whole;

pub(crate) use self::given::{Channel, Given, given_values, given_weight_slope};
pub(crate) use self::running::running_update;
pub(crate) use self::slope::{Standardized, standardized_slopes};

/// What a row's values are standardized by: each less their mean or as it is,
/// over the root of the mean square that leaves plus a floor.
#[derive(Clone, Copy)]
pub(crate) struct Standardization {
    eps: f64,
    centred: bool,
}

impl Standardization {
    /// Less their mean, over the root of their variance plus `eps`.
    pub(crate) fn about_mean(eps: f64) -> Self {
        Self { eps, centred: true }
    }

    /// As they are, over the root of their mean square plus `eps`.
    pub(crate) fn about_zero(eps: f64) -> Self {
        Self {
            eps,
            centred: false,
        }
    }

    /// What `values` are taken less, for the plain pass; see [`Mean::of`].
    #[inline(always)]
    fn mean(self, values: &[f64]) -> Option<Mean> {
        if self.centred {
            Mean::of(values)
        } else {
            Some(Mean::default())
        }
    }
}

/// How the values of an input make rows, one after the other, and which of
/// them share a weight and a bias.
#[derive(Clone, Copy)]
pub(crate) struct RowShape {
    /// The values of a row.
    pub(crate) width: usize,
    /// How many rows have parameters of their own: the one after them takes
    /// the first's again.
    pub(crate) period: usize,
    /// How many of a row's values, side by side, share a parameter: a divisor
    /// of `width`.
    pub(crate) run: usize,
}

impl RowShape {
    /// Which rows' parameters `row` takes.
    fn slot(self, row: usize) -> usize {
        row % self.period
    }

    /// How many parameters a row has.
    fn parameters(self) -> usize {
        self.width / self.run
    }

    /// Whether every value of a row shares one parameter.
    fn shares_one(self) -> bool {
        self.run == self.width
    }

    /// `values`, a parameter to each run of each row that has its own, with one
    /// to each value instead -- but where a row has only the one, as they are.
    fn by_value(self, values: Option<&[f64]>) -> Option<Cow<'_, [f64]>> {
        values.map(|values| {
            if self.run == 1 || self.shares_one() {
                return Cow::Borrowed(values);
            }
            (values.iter())
                .flat_map(|&value| std::iter::repeat_n(value, self.run))
                .collect()
        })
    }
}

/// A slice's statistics as pairs of float64s, with bounds.
struct Standard {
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
    fn of<const FMA: bool>(values: &[f64], by: Standardization) -> Option<Self> {
        let Standardization { eps, centred } = by;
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
    fn settled<const FMA: bool>(&self, x: f64, affine: Option<(f64, f64)>) -> (f64, bool) {
        self.settled_to::<f64, FMA>(x, affine)
    }

    /// [`Standard::settled`] for an output of `T`: the value of `T` nearest
    /// the pair, and whether the bound settles it.
    #[inline(always)]
    fn settled_to<T: Output, const FMA: bool>(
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

/// Each row of `input` standardized into `out`, then times its weight plus its
/// bias where given: each the value of `T` nearest its exact value. A weight
/// and a bias are a value to each run of columns, for as many rows as have
/// their own. A row holding a value that is not finite takes the formula in
/// float64, which carries it as it comes. An `eps` that is negative or not
/// finite, which the layers refuse, leaves `out` as it is.
pub(crate) fn standardized_rows<T: Output>(
    input: Floats<'_>,
    rows: RowShape,
    by: Standardization,
    weight: Option<&[f64]>,
    bias: Option<&[f64]>,
    out: &mut [T],
) {
    let width = rows.width;
    if width == 0 || !(by.eps.is_finite() && by.eps >= 0.0) {
        return;
    }
    let (weights, biases) = (rows.by_value(weight), rows.by_value(bias));
    let affine = |row: usize| {
        let slot = rows.slot(row);
        if rows.shares_one() {
            return Affine::constant(
                weights.as_ref().map_or(1.0, |values| values[slot]),
                biases.as_ref().map_or(-0.0, |values| values[slot]),
            );
        }
        let at = slot * width..(slot + 1) * width;
        Affine::each(
            weights.as_ref().map(|values| &values[at.clone()]),
            biases.as_ref().map(|values| &values[at]),
        )
    };
    // Rows a task takes, by their work: the plain pass a float32 row takes
    // is light beside the pairs a float64 one does.
    let work = if T::PLAIN { width } else { width * 8 };
    let per_task = crate::ops::map::outputs_per_task(work).max(1);
    crate::ops::map::par_out_chunks(out, per_task * width, &|start, out| {
        // The row in float64, and its squares for the plain pass.
        let mut room = Vec::new();
        let mut squares = vec![0.0f64; if T::PLAIN { width } else { 0 }];
        for (row, cells) in (start / width..).zip(out.chunks_mut(width)) {
            let values = input.row(row, width).held(&mut room);
            let affine = affine(row);
            if values.iter().all(|value| value.is_finite()) {
                let over = Over::Floored(by);
                finite_row(values, &mut squares, &Row { affine, over }, cells);
            } else {
                formula_row(values, by, affine, cells);
            }
        }
    });
}

/// `w y + b` where `w` or `b` is not finite, from a `d` with the sign of `y` or
/// zero as it is: a finite `w` times it is finite, however large, and an
/// infinite one is an infinity, however small `y`.
fn beside_infinity(d: f64, (weight, bias): (f64, f64)) -> f64 {
    d.clamp(-1.0, 1.0) * weight + bias
}

/// What a row of finite values becomes.
struct Row<'a> {
    affine: Affine<'a>,
    over: Over,
}

/// What a row's deviations are taken over.
#[derive(Clone, Copy)]
enum Over {
    /// The root of their mean square plus a floor: the row standardized.
    Floored(Standardization),
    /// `(n - ddof) / 2` of the row's `n` values, for the gradient of a
    /// variance, or with `root`, for that of a standard deviation, the root of
    /// `n - ddof` times the sum of their squares.
    Spread { ddof: usize, root: bool },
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
        over: Over::Spread { ddof, root },
    };
    // Room for the squares, which only the plain float32 pass takes.
    let mut squares = vec![0.0f64; if T::PLAIN { values.len() } else { 0 }];
    finite_row(values, &mut squares, &shape, out);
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

/// One row of finite values: for a float32 output first in plain float64 with
/// a bound, then each output from its pair where the bound settles it, and only
/// where one did not, the row in whole numbers.
fn finite_row<T: Output>(row: &[f64], squares: &mut [f64], shape: &Row<'_>, out: &mut [T]) {
    if T::PLAIN && plain_row(row, squares, shape, out) {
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
    let standard = match shape.over {
        Over::Floored(by) => Standard::of::<FMA>(row, by),
        Over::Spread { ddof, root } => Standard::spread::<FMA>(row, (ddof, root)),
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

/// A row holding a value that is not finite: the formula in float64.
#[cold]
#[inline(never)]
fn formula_row<T: Output>(row: &[f64], by: Standardization, affine: Affine<'_>, out: &mut [T]) {
    let n = row.len() as f64;
    let mean = if by.centred {
        row.iter().sum::<f64>() / n
    } else {
        0.0
    };
    let var = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let r = 1.0 / (var + by.eps).sqrt();
    for (i, (cell, &x)) in out.iter_mut().zip(row).enumerate() {
        let (weight, bias) = affine.at(i).unwrap_or((1.0, -0.0));
        *cell = T::narrow((x - mean) * r * weight + bias);
    }
}

/// A row's outputs where the quick ones did not all settle, or where its
/// statistics could not be bounded: each output its bound settles from the
/// pair, and the rest in whole numbers.
#[cold]
#[inline(never)]
fn exact_row<T: Output>(row: &[f64], shape: &Row<'_>, standard: Option<&Standard>, out: &mut [T]) {
    let exactly = match shape.over {
        Over::Floored(by) => Exactly::of(row, by),
        Over::Spread { ddof, root } => Exactly::spread(row, (ddof, root)),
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

    /// Numbers of either sign and of many exponents, in an order `state` sets.
    pub(super) fn generator(mut state: u64) -> impl FnMut() -> f64 {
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
                let by = Standardization { eps, centred };
                let exactly = Exactly::of(&row, by);
                let quick = Standard::of::<false>(&row, by);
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
                RowShape {
                    width: n,
                    period: 1,
                    run: n / times,
                },
                Standardization { eps, centred },
                weights.as_deref(),
                biases.as_deref(),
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
            let rows = RowShape {
                width: row.len(),
                period: 1,
                run: row.len(),
            };
            let by = Standardization::about_mean(1e-5);
            let (weight, bias) = ([weight], [bias]);
            let input = Floats::Narrow(row);
            standardized_rows(input, rows, by, Some(&weight), Some(&bias), &mut out);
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
