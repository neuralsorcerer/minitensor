// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Cross entropy's gradient in its logits, rounded once.
//!
//! A row's term `-log p_t`, `p_c = e_c / S` for `e_c = e^(z_c - m)`, `m` the
//! row's largest logit and `S` the sum of the `e`, has the slope `p_c` in
//! each logit but the target's, and `-R / S` in the target's, `R = S - e_t`
//! the others' sum: neither cancels. They were taken from the forward's
//! probabilities, rounded to the logits' dtype, times the incoming gradient
//! over the count, itself rounded: up to 1.2 ulps out in float32 and 3 in
//! float64, a third to a half of them not the nearest.
//!
//! Here float32 is tried in plain float64 first. Then each `e_c` is a pair
//! of floats within 2^-98 of itself, from the exact difference `z_c - m`, `R`
//! and `S` their sums as pairs, and each slope times `g / n` carried with a
//! bound. Where that does not settle the answer, the row's quotients are
//! taken in whole numbers at either end of what its exponentials may lack:
//! first as pairs, then in limbs of 64 bits, as many as that takes.
//!
//! The loss is taken from the logits the same way ([`entropy_losses`]):
//! each row's `log1p(R) - d_t`, and its weighed and smoothed forms, summed
//! with a bound, where it was `log_softmax`'s values, each rounded, weighed
//! and summed.

use super::divergence::{Quotient, rounding};
use super::regression::{divided, in_range, rounded};
use super::softmax::SCALE;
use super::wide::{Wide, exp_wide, scaled_exp};
use super::{Carried, Element, Output, Total, power_of_two, two_sum};
use crate::ops::arithmetic::extended::{
    Pair, Pairs, WIDTH, error_of, exp_lanes, exp_pair, ln_1p_pair,
};
use std::mem::MaybeUninit;

/// Below this difference from a row's largest logit, its exponential is below
/// 2^-865, and a pair holds it only to its last few bits.
pub(super) const FAR: f64 = -600.0;

/// Below this difference, the exponential is below 2^-4299: see
/// [`exact_row`].
pub(super) const BEYOND: f64 = -2980.0;

/// Each logit's slope in cross entropy against class-index targets, times
/// `g w / count`, `g` one incoming gradient for every row or each row's own
/// and `w` each row's weight, one where `weights` is empty, and `count` the
/// exact sum of a pair: the value of `T` nearest it, wherever 65 limbs of the
/// row's exponentials settle which that is, as they have for every input
/// tried, and always where they are exact. `targets` holds each row's class,
/// or one past the classes where it has none; a row with a NaN has NaN
/// slopes, and one whose largest logit is infinite those of the limit
/// `softmax` takes there, rounded once.
pub(crate) fn entropy_slopes<T: Element + Output>(
    logits: &[T],
    classes: usize,
    targets: &[usize],
    (upstream, weights): (&[f64], &[f64]),
    count: (f64, f64),
    shifted: Shifted<T>,
    smoothing: Option<&Smoothing>,
) -> Vec<T> {
    if classes == 0 {
        return Vec::new();
    }
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    let rows = (4096 / classes).max(1);
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, rows * classes, &|start, part| {
            let mut scratch = Scratch::default();
            for (k, out) in part.chunks_mut(classes).enumerate() {
                let r = start / classes + k;
                let z = &logits[r * classes..(r + 1) * classes];
                let g = upstream[if upstream.len() == 1 { 0 } else { r }];
                let w = weights.get(r).copied().unwrap_or(1.0);
                let row = (z, targets[r], (g, w), count, shifted);
                if let Some(smoothing) = smoothing {
                    smoothed(row, smoothing, &mut scratch, out);
                } else if fma && !T::PLAIN {
                    // SAFETY: where `fma` the CPU has avx2 and fma, or the
                    // target a fused multiply-add of its own.
                    #[allow(unused_unsafe)]
                    unsafe {
                        row_fma(row, &mut scratch, out)
                    };
                } else {
                    slopes::<T, false>(row, &mut scratch, out);
                }
            }
        });
    };
    // SAFETY: the chunks cover the output, and a row writes each element.
    unsafe { crate::ops::map::build_vec(logits.len(), fill) }
}

/// A row: its logits, its target, its incoming gradient and weight, the
/// count as a pair, and [`Shifted`].
type Row<'a, T> = (&'a [T], usize, (f64, f64), (f64, f64), Shifted<T>);

/// `out[i] = exp(z[i] - top)` in float64 for a row `z` and its largest
/// value `top`, each difference rounded to float64 and the exponential at
/// least `e^-700`: the vectorized pass `softmax` takes, which float32's first
/// pass here does.
pub(crate) type Shifted<T> = fn(&[T], T, &mut [f64]);

/// What a row's slopes are formed in, kept from row to row.
#[derive(Default)]
struct Scratch {
    /// Each difference `z - m`, exactly, as a pair.
    d: Vec<(f64, f64)>,
    /// Each exponential: plain for float32's first pass, and as pairs.
    plain: Vec<f64>,
    e: Vec<Pair>,
    /// The classes not yet settled, and those left to the whole numbers.
    pending: Vec<usize>,
    cold: Vec<usize>,
    /// A smoothed row's values, each rounded to the output's dtype.
    values: Vec<f64>,
}

/// [`slopes`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn row_fma<T: Element + Output>(
    row: Row<'_, T>,
    scratch: &mut Scratch,
    out: &mut [MaybeUninit<T>],
) {
    slopes::<T, true>(row, scratch, out);
}

/// One row's slopes: see [`entropy_slopes`].
#[inline(always)]
fn slopes<T: Element + Output, const FMA: bool>(
    (z, target, (g, w), (count, under), shifted): Row<'_, T>,
    scratch: &mut Scratch,
    out: &mut [MaybeUninit<T>],
) {
    let k = z.len();
    let t = (target < k).then_some(target);
    let (mut top, mut nan) = (z[0], false);
    for &v in z {
        nan |= v.wide().is_nan();
        if v.wide() > top.wide() || top.wide().is_nan() {
            top = v;
        }
    }
    let m = top.wide();
    if nan || m.is_infinite() || !g.is_finite() || !w.is_finite() {
        return special(z, t, (m, nan), (g, w), (count, under), out);
    }
    // Whether the target's slope is an exact zero: no other logit above
    // `-inf`, so that the others' sum is nothing.
    let lone = (0..k).all(|j| Some(j) == t || z[j].wide() == f64::NEG_INFINITY);
    // `+0` times `g w`: a zero slope's, signed as the factors sign it.
    let zero = 0.0 * g * w;
    if g == 0.0 || w == 0.0 {
        // A zero, signed as `g w` and the slope sign it.
        for (c, cell) in out.iter_mut().enumerate() {
            let below = Some(c) == t && !lone;
            cell.write(T::narrow(if below { -zero } else { zero }));
        }
        return;
    }
    // `g w` as a pair, exact where neither part has lost bits to the range.
    let product = g * w;
    let factor = (product, error_of::<FMA>(g, w, product));
    let inverse = 1.0 / count;
    let Scratch {
        d,
        plain,
        e,
        pending,
        cold,
        ..
    } = scratch;
    // Each difference `z - m` exactly, as a pair; `-inf` as itself.
    d.clear();
    d.extend(z.iter().map(|&v| {
        let v = v.wide();
        if v == f64::NEG_INFINITY {
            (v, 0.0)
        } else {
            two_sum(v, -m)
        }
    }));
    let absent = |j: usize| d[j].0 == f64::NEG_INFINITY;
    pending.clear();
    if T::PLAIN && factor.1 == 0.0 && under == 0.0 {
        let g = factor.0;
        // For float32, plain float64 first: the exponentials of the
        // differences rounded, vectorized and within an ulp or two, each
        // difference's trailing part put back to first order, and the others'
        // sum in plain chains, with a bound of 2^-46 and twice the chains'
        // rounding. The exponentials are floored at `e^-700`, whose excess, at
        // most `e^-700` a term, is in the bound, and a floored logit's own
        // slope is below `e^-700 g / (n S)`. A value below 2^-160 is a zero of
        // float32, signed as it is.
        plain.clear();
        plain.resize(k, 0.0);
        shifted(z, top, plain);
        for (value, &(_, low)) in plain.iter_mut().zip(d.iter()) {
            *value *= 1.0 + low;
        }
        let floored = d.iter().filter(|&&(high, _)| high < -700.0).count();
        let excess = floored as f64 * 2f64.powi(-1009) * (g * inverse).abs();
        // The others' sum in plain chains, its own rounding in the bound:
        // carried errors of terms near `e^-700` would be subnormals.
        let own = t.map(|t| std::mem::take(&mut plain[t]));
        let (rest, relative) = chained(plain);
        if let (Some(t), Some(own)) = (t, own) {
            plain[t] = own;
        }
        let total = rest + t.map_or(0.0, |t| plain[t]);
        let scale = g * inverse / total;
        let relative = 2f64.powi(-46) + 2.0 * relative;
        for (c, cell) in out.iter_mut().enumerate() {
            let target = Some(c) == t;
            if (target && lone) || (!target && absent(c)) {
                cell.write(T::narrow(zero));
                continue;
            }
            if !target && d[c].0 < -700.0 {
                if scale.abs() < 2f64.powi(849) {
                    cell.write(T::narrow(zero));
                } else {
                    pending.push(c);
                }
                continue;
            }
            let slope = if target { -rest } else { plain[c] };
            let value = slope * scale;
            if value.abs() < 2f64.powi(-200) && excess < 2f64.powi(-200) {
                // Far below float32's least value whatever the bound, without
                // the subnormals the bound would take.
                cell.write(T::narrow(value));
                continue;
            }
            let bound = value.abs() * relative + excess;
            let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
            if clear & (in_range(value) | (value.abs() + bound < 2f64.powi(-160))) {
                cell.write(narrow);
            } else {
                pending.push(c);
            }
        }
        if pending.is_empty() {
            return;
        }
    } else {
        pending.extend(0..k);
    }
    // The exponentials as pairs, side by side for float64 with fused
    // multiply-adds; one past `FAR` is left to the whole numbers, and below
    // it adds less than `2^-865` to a total of at least one.
    let near = |(high, _): (f64, f64)| high >= FAR;
    let argument = |pair: (f64, f64)| {
        if near(pair) {
            Pair(pair.0, pair.1)
        } else {
            Pair(0.0, 0.0)
        }
    };
    e.clear();
    if FMA && !T::PLAIN {
        for block in d.chunks(WIDTH) {
            if block.len() == WIDTH {
                let values = exp_lanes::<FMA>(Pairs::of(|lane| argument(block[lane])));
                e.extend((0..WIDTH).map(|lane| values.lane(lane)));
            } else {
                e.extend(block.iter().map(|&pair| exp_pair::<FMA>(argument(pair))));
            }
        }
    } else {
        e.extend(d.iter().map(|&pair| exp_pair::<FMA>(argument(pair))));
    }
    for (cell, &pair) in e.iter_mut().zip(d.iter()) {
        if !near(pair) {
            *cell = Pair(0.0, 0.0);
        }
    }
    let far = d
        .iter()
        .filter(|&&(high, _)| !near((high, 0.0)) && high != f64::NEG_INFINITY)
        .count();
    let mut rest = Pair(0.0, 0.0);
    for (j, &v) in e.iter().enumerate() {
        if Some(j) != t {
            rest = rest.add(v);
        }
    }
    let total = t.map_or(rest, |t| rest.add(e[t]));
    let reciprocal = Pair(1.0, 0.0).div::<FMA>(total);
    // The pairs' and the sums' roundings, and what the far terms add.
    let relative = 2f64.powi(-95) + k as f64 * 2f64.powi(-104);
    let reach = far as f64 * 2f64.powi(-864);
    cold.clear();
    let shares = (reciprocal, relative + reach);
    for &c in pending.iter() {
        let target = Some(c) == t;
        if (target && lone) || (!target && absent(c)) {
            out[c].write(T::narrow(zero));
            continue;
        }
        let row = (factor, (count, under), inverse);
        if !target && !near(d[c]) {
            match far_slope::<T>(d[c], shares, row) {
                Some(value) => {
                    out[c].write(value);
                }
                None => cold.push(c),
            }
            continue;
        }
        let share = if target { rest.neg() } else { e[c] };
        let quotient = share.mul::<FMA>(reciprocal);
        let bound = quotient.0.abs() * (relative + reach) + if target { reach } else { 0.0 };
        let value =
            carried_by::<T, FMA>(quotient, bound, factor, (count, under), inverse).or_else(|| {
                // The far terms may outweigh the others' share: with them, at
                // `2^SCALE` times itself.
                let alone = target && far > 0 && rest.0 < 2f64.powi(-700);
                alone
                    .then(|| scaled_target::<T>(d, t, shares, row))
                    .flatten()
            });
        match value {
            Some(value) => {
                out[c].write(value);
            }
            None => cold.push(c),
        }
    }
    if !cold.is_empty() {
        let mut put = |c: usize, value: f64| {
            out[c].write(T::narrow(value));
        };
        let gw = (g, w);
        exact_row(d, t, gw, (count, under), cold, rounding::<T>(), &mut put);
    }
}

/// Label smoothing over a row of class `t`, `ε` of its target spread evenly
/// over the `C` classes: targets `τ_c = (1 - ε) w_t [c = t] + (ε / C) w_c`,
/// `w_c` each class's weight, and their sum `A = (1 - ε) w_t + (ε / C) Ω`,
/// `Ω` the weights' total; a row's slopes are `A p_c - τ_c`. Times `C`, each
/// is a sum of products of two floats, `C (1 - ε) w_t` being `C w_t - (C ε)
/// w_t` and `C ε` the exact sum of a pair. Each class's `A`, `τ` as a target
/// and `τ` beside one are kept as pairs with their bounds.
pub(crate) struct Smoothing {
    epsilon: f64,
    classes: f64,
    /// `C ε`, exactly.
    spread: (f64, f64),
    /// Each class's weight, one each where there are none, and `Ω` exactly.
    weights: Option<Vec<f64>>,
    total: (f64, f64),
    /// For each class `c`: `A` and `τ_c` for a row of class `c`, and `τ_c`
    /// for a row of another.
    pairs: Vec<[(Pair, f64); 3]>,
}

impl Smoothing {
    pub(crate) fn new(
        epsilon: f64,
        classes: usize,
        weights: Option<Vec<f64>>,
        total: (f64, f64),
    ) -> Self {
        let count = classes as f64;
        let spread = count * epsilon;
        let mut smoothing = Self {
            epsilon,
            classes: count,
            spread: (spread, error_of::<false>(count, epsilon, spread)),
            weights,
            total,
            pairs: Vec::new(),
        };
        smoothing.pairs = (0..classes)
            .map(|c| {
                let other = if classes > 1 {
                    (c + 1) % classes
                } else {
                    classes
                };
                [
                    over_classes(&smoothing.whole(c), count),
                    over_classes(&smoothing.target(c, c), count),
                    over_classes(&smoothing.target(other, c), count),
                ]
            })
            .collect();
        smoothing
    }

    fn weight(&self, c: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |w| w[c])
    }

    /// `C A` for a row of class `t`, as products of two floats.
    fn whole(&self, t: usize) -> [(f64, f64); 5] {
        let w = self.weight(t);
        [
            (self.classes, w),
            (-self.spread.0, w),
            (-self.spread.1, w),
            (self.epsilon, self.total.0),
            (self.epsilon, self.total.1),
        ]
    }

    /// `C τ_c` for a row of class `t`, as products of two floats.
    fn target(&self, t: usize, c: usize) -> [(f64, f64); 4] {
        let spread = (self.epsilon, self.weight(c));
        if c == t {
            let w = self.weight(t);
            [
                (self.classes, w),
                (-self.spread.0, w),
                (-self.spread.1, w),
                spread,
            ]
        } else {
            [spread, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
        }
    }
}

/// `Σ a b / C` over `products` as a pair, and a bound on how far from it
/// the pair may lie: each product split exactly, the parts added by
/// two-sums and the quotient's remainder put back.
fn over_classes(products: &[(f64, f64)], classes: f64) -> (Pair, f64) {
    let (mut sum, mut tail, mut size) = (0.0f64, 0.0f64, 0.0f64);
    for &(a, b) in products {
        let product = a * b;
        let (total, rounding) = two_sum(sum, product);
        sum = total;
        tail += rounding + error_of::<false>(a, b, product);
        size += product.abs();
    }
    let quotient = sum / classes;
    let back = quotient * classes;
    let remainder = (sum - back) - error_of::<false>(quotient, classes, back);
    let low = (remainder + tail) / classes;
    let (high, low) = two_sum(quotient, low);
    // The tail's additions, each within 2^-52 of what it adds, and the last
    // division's rounding; and what the products lose to the subnormals.
    let bound = size / classes * 2f64.powi(-100) + low.abs() * 2f64.powi(-52) + f64::from_bits(8);
    (Pair(high, low), bound)
}

/// How a value is rounded to the output's dtype `T`, each the value of `T`
/// widened: a carried slope's settling, a quotient of carried totals, the
/// numerator `2^-power` times what it carries, and one of whole numbers, a
/// float64 narrowed, and for float32 a plain value within a bound; so that
/// what forms the values need not be built for each dtype.
pub(crate) struct Rounding {
    carried: Settle,
    pub(super) settled: fn(Carried, Carried, i32) -> Option<f64>,
    pub(super) quotient: Quotient,
    pub(super) narrow: fn(f64) -> f64,
    pub(super) plain: Option<fn(f64, f64) -> Option<f64>>,
}

/// [`carried_by`] for one dtype, the value widened.
type Settle = fn(Pair, f64, (f64, f64), (f64, f64), f64) -> Option<f64>;

impl Rounding {
    pub(crate) fn of<T: Output>() -> Self {
        Self {
            carried: |slope, bound, g, count, inverse| {
                carried_by::<T, false>(slope, bound, g, count, inverse).map(T::widen)
            },
            settled: |numerator, divisor, power| {
                super::quotient_at::<T>(numerator, divisor, power).map(T::widen)
            },
            quotient: rounding::<T>(),
            narrow: |value| T::narrow(value).widen(),
            plain: T::PLAIN.then_some(|value, bound| T::settle(value, 0.0, bound).map(T::widen)),
        }
    }
}

/// Values of either float dtype, read as float64.
#[derive(Clone, Copy)]
pub(crate) enum Wides<'a> {
    Single(&'a [f32]),
    Double(&'a [f64]),
}

impl Wides<'_> {
    pub(super) fn at(self, i: usize) -> f64 {
        match self {
            Self::Single(values) => f64::from(values[i]),
            Self::Double(values) => values[i],
        }
    }

    /// Row `r` of rows `classes` long.
    pub(super) fn row(self, r: usize, classes: usize) -> Self {
        let span = r * classes..(r + 1) * classes;
        match self {
            Self::Single(values) => Self::Single(&values[span]),
            Self::Double(values) => Self::Double(&values[span]),
        }
    }
}

/// How [`entropy_losses`] reduces its rows: not at all, to their sum, or
/// to their sum over the weights' total, the exact sum of a pair.
pub(crate) enum Reduce {
    None,
    Sum,
    Mean((f64, f64)),
}

/// Each row's mass in cross entropy's loss: against class indices on its
/// target its weight, and under label smoothing on each class its target
/// `τ_c`; against a score per class, the scores.
pub(crate) enum Mass<'a> {
    /// Each row's class, one past the classes where it has none, and its
    /// weight; one each where there are none.
    Index(&'a [usize], &'a [f64]),
    /// Each row's class, its target smoothed.
    Smoothed(&'a [usize], &'a Smoothing),
    /// Each row's score `t_c` on each class, how many classes `C` a row has,
    /// and the label smoothing `ε` that trains against `(1 - ε) t_c + ε / C`.
    Dense(&'a [f64], usize, f64),
}

/// `C ε` exactly, as a pair, for `C` classes and the smoothing `ε`.
fn spread(classes: f64, epsilon: f64) -> (f64, f64) {
    let product = classes * epsilon;
    (product, error_of::<false>(classes, epsilon, product))
}

impl Mass<'_> {
    /// How many rows there are.
    fn rows(&self) -> usize {
        match self {
            Self::Index(targets, _) | Self::Smoothed(targets, _) => targets.len(),
            Self::Dense(scores, classes, _) => scores.len() / (*classes).max(1),
        }
    }

    /// Row `r`'s class, one past the classes where it has none; none for a
    /// row of scores, which has its mass on every class.
    fn target(&self, r: usize) -> Option<usize> {
        match self {
            Self::Index(targets, _) | Self::Smoothed(targets, _) => Some(targets[r]),
            Self::Dense(..) => None,
        }
    }

    /// What each row's loss is taken times, so that its masses are sums of
    /// products of two floats: the classes under label smoothing.
    fn scale(&self) -> f64 {
        match self {
            Self::Index(..) => 1.0,
            Self::Smoothed(_, smoothing) => smoothing.classes,
            Self::Dense(_, classes, epsilon) => {
                if *epsilon == 0.0 {
                    1.0
                } else {
                    *classes as f64
                }
            }
        }
    }

    /// Row `r`'s mass on class `c`, times the scale, as products.
    fn on(&self, r: usize, c: usize) -> [(f64, f64); 4] {
        match self {
            Self::Index(targets, weights) => {
                let w = if c == targets[r] {
                    weights.get(r).copied().unwrap_or(1.0)
                } else {
                    0.0
                };
                [(w, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
            }
            Self::Smoothed(targets, smoothing) => smoothing.target(targets[r], c),
            Self::Dense(scores, classes, epsilon) => {
                let score = scores[r * classes + c];
                if *epsilon == 0.0 {
                    return [(score, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
                }
                // `C τ_c = C t_c - (C ε) t_c + ε`.
                let count = *classes as f64;
                let (high, low) = spread(count, *epsilon);
                [
                    (count, score),
                    (-high, score),
                    (-low, score),
                    (*epsilon, 1.0),
                ]
            }
        }
    }

    /// Row `r`'s whole mass `K`, times the scale, as products `a b 2^place`:
    /// a row of scores' as the halves of their exact sum.
    fn whole(&self, r: usize) -> Vec<(f64, f64, i32)> {
        match self {
            Self::Index(_, weights) => vec![(weights.get(r).copied().unwrap_or(1.0), 1.0, 0)],
            Self::Smoothed(targets, smoothing) => {
                let whole = smoothing.whole(targets[r]);
                whole.into_iter().map(|(a, b)| (a, b, 0)).collect()
            }
            Self::Dense(scores, classes, epsilon) => {
                let row = &scores[r * classes..(r + 1) * classes];
                let terms: Vec<_> = row.iter().map(|&t| ([t, 1.0, 1.0, 1.0], 0)).collect();
                let halves = super::softmax::halves(Total::of_scaled(&terms));
                if *epsilon == 0.0 {
                    return (halves.into_iter())
                        .map(|(part, place)| (part, 1.0, place))
                        .collect();
                }
                // `C A = (C - C ε) T + C ε`, `T` the scores' sum.
                let count = *classes as f64;
                let (high, low) = spread(count, *epsilon);
                let mut whole: Vec<_> = (halves.into_iter())
                    .flat_map(|(part, place)| {
                        [count, -high, -low].map(|factor| (factor, part, place))
                    })
                    .collect();
                whole.push((*epsilon, count, 0));
                whole
            }
        }
    }

    /// Row `r`'s mass on class `c`, zero where it has none: its weight, on
    /// the target and under label smoothing on every class, or its score.
    fn value(&self, r: usize, c: usize) -> f64 {
        match self {
            Self::Index(targets, weights) if c == targets[r] => {
                weights.get(r).copied().unwrap_or(1.0)
            }
            Self::Smoothed(targets, smoothing) if c == targets[r] || smoothing.epsilon != 0.0 => {
                smoothing.weight(c)
            }
            Self::Dense(scores, classes, epsilon) => {
                let score = scores[r * classes + c];
                if *epsilon == 0.0 {
                    return score;
                }
                // `C τ_c`, its sign exact where rounding could leave it in
                // doubt; NaN for an infinite score where `ε` is one.
                let count = *classes as f64;
                let (high, low) = spread(count, *epsilon);
                let value = count * score - high * score - low * score + epsilon;
                let size = (count * score).abs() + *epsilon;
                if !value.is_finite() || value.abs() > size * 2f64.powi(-40) {
                    return value;
                }
                let products = [
                    (count, score),
                    (-high, score),
                    (-low, score),
                    (*epsilon, 1.0),
                ];
                let terms = products.map(|(a, b)| ([a, b, 1.0, 1.0], 0));
                match super::softmax::sign(&Total::of_scaled(&terms)) {
                    None => 0.0,
                    Some(true) => -f64::MIN_POSITIVE,
                    Some(false) => f64::MIN_POSITIVE,
                }
            }
            _ => 0.0,
        }
    }

    /// The sign of row `r`'s mass on class `c`, zero where it has none.
    fn sign(&self, r: usize, c: usize) -> f64 {
        let w = self.value(r, c);
        if w > 0.0 {
            1.0
        } else if w < 0.0 {
            -1.0
        } else {
            0.0
        }
    }
}

/// Cross entropy's loss against class indices, or a score per class, from
/// the logits themselves: each row's `Σ_c κ_c (log S - d_c)`, `κ` its mass,
/// `d_c = z_c - m` exactly for `m` its largest logit and `S` the sum of the
/// `e^d_c`; for a sum or a mean the rows' sum, over the weights' total, or
/// the rows, for a mean. Each is the value `rounding` rounds it to, nearest
/// it, wherever 65 limbs settle which that is.
///
/// `log S` is `log1p(R)`, `R` the sum of all but the first of the largest
/// exponentials, and no `-d_c` is below zero, so that for masses of one sign
/// a row's loss is a sum of terms of one sign. Float32 tries plain float64
/// first, `log1p(R)` within 2^-46 of itself and what the floor at `e^-700`
/// adds; then pairs of floats, within 2^-95; and whole numbers, as
/// [`exact_losses`] takes them, where those do not settle the answer. A row
/// whose target is ignored adds nothing, and so does one without mass, though
/// its target has no probability; one with a NaN logit or score makes the
/// loss NaN, and a class with mass but no probability, or an infinite score,
/// an infinity of its mass's sign, but `inf * 0`, NaN, on the one class with
/// any probability.
pub(crate) fn entropy_losses(
    logits: Wides<'_>,
    classes: usize,
    mass: &Mass<'_>,
    reduce: Reduce,
    rounding: &Rounding,
    shifted: Shifted<f32>,
) -> Vec<f64> {
    let rows = mass.rows();
    let scale = mass.scale();
    let (whole, none) = match reduce {
        Reduce::None => ((1.0, 0.0), true),
        Reduce::Sum => ((1.0, 0.0), false),
        Reduce::Mean(total) => (total, false),
    };
    let product = scale * whole.0;
    let divisor = Carried {
        sum: product,
        error: error_of::<false>(scale, whole.0, product) + scale * whole.1,
        slack: (scale * whole.1).abs() * 2f64.powi(-52),
    };
    let exact = |rows: std::ops::Range<usize>| {
        let divisor = [
            ([scale, whole.0, 1.0, 1.0], 0),
            ([scale, whole.1, 1.0, 1.0], 0),
        ];
        exact_losses(
            logits,
            classes,
            mass,
            rows,
            &Total::of_scaled(&divisor),
            rounding,
        )
    };
    let tiers: &[bool] = if matches!(logits, Wides::Single(_)) {
        &[true, false]
    } else {
        &[false]
    };
    let per_task = (4096 / classes.max(1)).max(1);
    let term = |r: usize, plain: bool, scratch: &mut Scratch| {
        row_term(logits, classes, mass, r, plain, shifted, scratch)
    };
    if none {
        let mut out = vec![0.0; rows];
        crate::ops::map::par_out_chunks(&mut out, per_task, &|start, part| {
            let mut scratch = Scratch::default();
            for (k, cell) in part.iter_mut().enumerate() {
                let r = start + k;
                let mut value = None;
                for &plain in tiers {
                    match term(r, plain, &mut scratch) {
                        Term::Outright(outright) => value = Some((rounding.narrow)(outright)),
                        Term::Carried(total, power) => {
                            value = (rounding.settled)(total, divisor, power);
                        }
                        Term::Exact => break,
                    }
                    if value.is_some() {
                        break;
                    }
                }
                *cell = value.unwrap_or_else(|| exact(r..r + 1));
            }
        });
        return out;
    }
    // The rows' total at each power, what they are outright, and whether one
    // is left to the whole numbers.
    type Part = ([Carried; 2], f64, bool);
    let gather = |plain: bool| {
        let mut parts: Vec<Part> = vec![Default::default(); rows.div_ceil(per_task)];
        crate::ops::map::par_out_chunks(&mut parts, 1, &|chunk, cell| {
            let mut scratch = Scratch::default();
            let (mut totals, mut outright, mut exact) = ([Carried::default(); 2], 0.0, false);
            for r in chunk * per_task..((chunk + 1) * per_task).min(rows) {
                match term(r, plain, &mut scratch) {
                    Term::Carried(part, power) => {
                        let total = &mut totals[usize::from(power != 0)];
                        *total = total.merge(part);
                    }
                    Term::Outright(value) => outright += value,
                    Term::Exact => exact = true,
                }
            }
            cell[0] = (totals, outright, exact);
        });
        parts
            .into_iter()
            .fold(Part::default(), |(totals, outright, exact), part| {
                let ([normal, scaled], value, whole) = part;
                (
                    [totals[0].merge(normal), totals[1].merge(scaled)],
                    outright + value,
                    exact | whole,
                )
            })
    };
    for &plain in tiers {
        let ([normal, scaled], outright, exact) = gather(plain);
        if outright != 0.0 {
            // An infinity or NaN, over the divisor as float64 divides them.
            return vec![(rounding.narrow)(outright / (scale * (whole.0 + whole.1)))];
        }
        if exact {
            break;
        }
        // The two totals together, at the scale of the larger.
        let none = |total: &Carried| (total.sum, total.error, total.slack) == (0.0, 0.0, 0.0);
        let (total, power) = if none(&scaled) {
            (Some(normal), 0)
        } else if none(&normal) {
            (Some(scaled), SCALE)
        } else if normal.sum.abs().max(scaled.sum.abs() * 2f64.powi(-SCALE)) >= 2f64.powi(-800) {
            (
                scaled
                    .times(2f64.powi(-SCALE))
                    .map(|part| normal.merge(part)),
                0,
            )
        } else {
            (Some(super::scaled_by(normal, SCALE).merge(scaled)), SCALE)
        };
        if let Some(value) = total.and_then(|total| (rounding.settled)(total, divisor, power)) {
            return vec![value];
        }
    }
    vec![exact(0..rows)]
}

/// A row's term of the loss, times the scale.
#[derive(Clone, Copy)]
enum Term {
    /// Carried with its bound, `2^power` times itself.
    Carried(Carried, i32),
    /// Outright: nothing for a row with no target or no mass, NaN, or an
    /// infinity.
    Outright(f64),
    /// Left to the whole numbers, a part lying past what a split takes.
    Exact,
}

/// Row `r`'s term `K log S - Σ_c κ_c d_c`, `K` the sum of its masses `κ`,
/// times the scale: `log S` for float32 in plain float64 where `plain`, and
/// otherwise from pairs of floats.
fn row_term(
    logits: Wides<'_>,
    classes: usize,
    mass: &Mass<'_>,
    r: usize,
    plain: bool,
    shifted: Shifted<f32>,
    scratch: &mut Scratch,
) -> Term {
    let target = mass.target(r);
    if target.is_some_and(|t| t >= classes) {
        return Term::Outright(0.0);
    }
    let t = target.unwrap_or_default();
    let Scratch {
        d,
        plain: terms,
        e,
        values,
        ..
    } = scratch;
    let row = logits.row(r, classes);
    let (m, nan, top) = match row {
        Wides::Single(z) => scan(z, d),
        Wides::Double(z) => scan(z, d),
    };
    if nan {
        return Term::Outright(f64::NAN);
    }
    // The classes with mass: none, one with no probability or an infinite
    // score, or one whose difference lies past float64's range.
    let span = match mass {
        Mass::Index(..) => t..t + 1,
        Mass::Smoothed(..) | Mass::Dense(..) => 0..classes,
    };
    let (mut any, mut up, mut down, mut far, mut void) = (false, false, false, false, false);
    for c in span {
        let w = mass.value(r, c);
        if w != 0.0 {
            if w.is_nan() {
                return Term::Outright(f64::NAN);
            }
            let high = d[c].0;
            any = true;
            let endless = high == f64::NEG_INFINITY || w.is_infinite();
            up |= endless && w > 0.0;
            down |= endless && w < 0.0;
            far |= high == f64::MIN;
            // An infinite score on the one class with any probability, whose
            // `log S - d_c` is zero: `inf * 0`.
            void |= w.is_infinite()
                && high == 0.0
                && d.iter().filter(|&&(h, _)| h != f64::NEG_INFINITY).count() == 1;
        }
    }
    if !any {
        return Term::Outright(0.0);
    }
    if void {
        return Term::Outright(f64::NAN);
    }
    if up || down {
        return Term::Outright(match (up, down) {
            (true, true) => f64::NAN,
            (true, false) => f64::INFINITY,
            _ => f64::NEG_INFINITY,
        });
    }
    if far {
        return Term::Exact;
    }
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    let (log, bound, power) = match row {
        Wides::Single(z) if plain && m.is_finite() => {
            let (log, bound) = plain_log(z, m, d, top, terms, shifted);
            (Pair(log, 0.0), bound, 0)
        }
        // SAFETY: where `fma` the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        Wides::Double(_) if fma => unsafe { pair_log_fma(d, top, e) },
        _ => pair_log::<false>(d, top, e),
    };
    let log = Carried {
        sum: log.0,
        error: log.1,
        slack: bound,
    };
    if let Mass::Dense(scores, _, epsilon) = mass {
        let row = &scores[r * classes..(r + 1) * classes];
        return dense_term(row, *epsilon, d, log, power, values);
    }
    let unweighted = |weights: &[f64]| weights.get(r).copied().unwrap_or(1.0);
    if let (Mass::Index(_, weights), true) = (mass, power != 0 && top == Some(t)) {
        // The target alone has a share worth a float: its loss, `w log S`,
        // at the scale `log S` is kept at.
        return log
            .times(unweighted(weights))
            .map_or(Term::Exact, |total| Term::Carried(total, power));
    }
    // Elsewhere `log S` that small is nothing beside the rest, at its own
    // scale.
    let Some(log) = log.times(2f64.powi(-power)) else {
        return Term::Exact;
    };
    let total = match mass {
        Mass::Index(_, weights) => {
            let (high, low) = d[t];
            let difference = Carried {
                sum: -high,
                error: -low,
                slack: 0.0,
            };
            log.merge(difference).times(unweighted(weights))
        }
        Mass::Smoothed(_, smoothing) => smoothed_term(smoothing, t, d, log, values),
        Mass::Dense(..) => None,
    };
    total.map_or(Term::Exact, |total| Term::Carried(total, 0))
}

/// A row of scores' term `T log S - Σ_c t_c d_c`, `T` their sum and `log` at
/// `2^power` times itself: at that power where only the largest has a
/// score, the term being `T log S` alone, and otherwise at its own, `log S`
/// that small nothing beside the rest. Smoothed by `ε`, the term times `C`,
/// `C A log S - Σ_c C τ_c d_c`, with `C A = (C - C ε) T + C ε` and `C τ_c =
/// (C - C ε) t_c + ε`.
fn dense_term(
    row: &[f64],
    epsilon: f64,
    d: &[(f64, f64)],
    log: Carried,
    power: i32,
    parts: &mut Vec<f64>,
) -> Term {
    let whole = super::carried_with(row, false);
    if power != 0
        && epsilon == 0.0
        && row
            .iter()
            .zip(d)
            .all(|(&t, &pair)| t == 0.0 || pair == (0.0, 0.0))
    {
        return whole
            .product(log)
            .map_or(Term::Exact, |total| Term::Carried(total, power));
    }
    let dot = dotted(d, Some(row), parts);
    let smoothed = |total: Carried, uniform: Carried| {
        // `(C - C ε) total + ε uniform`, the classes `C` the scale.
        let classes = row.len() as f64;
        let (high, low) = spread(classes, epsilon);
        let mut sum = total.times(classes)?;
        for factor in [-high, -low] {
            sum = sum.merge(total.times(factor)?);
        }
        Some(sum.merge(uniform.times(epsilon)?))
    };
    let (mass, dot) = if epsilon == 0.0 {
        (Some(whole), Some(dot))
    } else {
        let one = Carried {
            sum: row.len() as f64,
            error: 0.0,
            slack: 0.0,
        };
        let uniform = dotted(d, None, parts);
        (smoothed(whole, one), smoothed(dot, uniform))
    };
    let total = log
        .times(2f64.powi(-power))
        .zip(mass)
        .and_then(|(log, mass)| mass.product(log))
        .zip(dot)
        .map(|(total, dot)| {
            total.merge(Carried {
                sum: -dot.sum,
                error: -dot.error,
                slack: dot.slack,
            })
        });
    total.map_or(Term::Exact, |total| Term::Carried(total, 0))
}

/// A row's largest logit, whether it holds a NaN, and the first place of the
/// largest; and each difference from it exactly, as a pair, into `d`: as
/// `softmax` takes them, only the `+inf`s with a share where the largest is
/// one, none in a row of `-inf`, and a difference past float64's range below
/// every other, as `f64::MIN`.
pub(super) fn scan<T: Element>(z: &[T], d: &mut Vec<(f64, f64)>) -> (f64, bool, Option<usize>) {
    let (mut m, mut nan) = (f64::NEG_INFINITY, false);
    for v in z {
        let x = v.wide();
        nan |= x.is_nan();
        m = if x > m { x } else { m };
    }
    d.clear();
    d.extend(z.iter().map(|v| {
        let x = v.wide();
        if x == f64::NEG_INFINITY || (m == f64::INFINITY && x != m) {
            (f64::NEG_INFINITY, 0.0)
        } else if m == f64::INFINITY {
            (0.0, 0.0)
        } else {
            let (high, low) = two_sum(x, -m);
            if high.is_finite() {
                (high, low)
            } else {
                (f64::MIN, 0.0)
            }
        }
    }));
    let top = d.iter().position(|&(high, _)| high == 0.0);
    (m, nan, top)
}

/// `log S` for a float32 row in plain float64, and how far from it the
/// exact one may lie: the exponentials vectorized and each difference's
/// trailing part put back to first order, within 2^-46 of `log S` with
/// `log1p`'s rounding, as `log_softmax` takes them, and the others' sum's
/// own rounding; one below `e^-700` floored there, at most that much too
/// large.
fn plain_log(
    z: &[f32],
    m: f64,
    d: &[(f64, f64)],
    top: Option<usize>,
    terms: &mut Vec<f64>,
    shifted: Shifted<f32>,
) -> (f64, f64) {
    terms.clear();
    terms.resize(z.len(), 0.0);
    shifted(z, m as f32, terms);
    let mut floored = 0usize;
    for (value, &(high, low)) in terms.iter_mut().zip(d) {
        if high >= -700.0 {
            *value *= 1.0 + low;
        } else if high != f64::NEG_INFINITY {
            floored += 1;
        }
    }
    if let Some(top) = top {
        terms[top] = 0.0;
    }
    let (rest, relative) = chained(terms);
    let log = rest.ln_1p();
    (
        log,
        (2f64.powi(-46) + relative) * log + floored as f64 * 2f64.powi(-1009),
    )
}

/// The sum of `terms`, none below zero, in eight chains merged pairwise, and
/// a bound on its rounding relative to it: `γ_k` for the `k` additions along
/// the longest of its paths. Without the carried errors that a carried sum
/// keeps, it does no arithmetic on subnormals for terms of `e^-700` and up.
pub(super) fn chained(terms: &[f64]) -> (f64, f64) {
    let mut chains = [0.0f64; 8];
    let (blocks, rest) = terms.as_chunks::<8>();
    for block in blocks {
        for (chain, &term) in chains.iter_mut().zip(block) {
            *chain += term;
        }
    }
    for (chain, &term) in chains.iter_mut().zip(rest) {
        *chain += term;
    }
    let [a, b, c, d, e, f, g, h] = chains;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    let k = (blocks.len() + 4) as f64 * 2f64.powi(-53);
    (sum, k / (1.0 - k) * (1.0 + 2f64.powi(-50)))
}

/// `log S` for a row from pairs of floats, how far from it the exact one
/// may lie, and the power of two it is kept at: each exponential within
/// 2^-98 of itself, one past `FAR` left out, which moves the sum by less than
/// `2^-864` of a total of at least one, and `log1p` of the others' sum
/// within 2^-95 of itself, as `log_softmax` takes it; and for a sum near the
/// subnormals, the least places they may lose. Where the far terms may
/// outweigh the others, `log S` at `2^1000` times itself, [`SCALE`].
#[inline(always)]
fn pair_log<const FMA: bool>(
    d: &[(f64, f64)],
    top: Option<usize>,
    e: &mut Vec<Pair>,
) -> (Pair, f64, i32) {
    let mut shift = Pair(0.0, 0.0);
    let (rest, far) = loop {
        let (rest, far) = pair_rest::<FMA>(d, top, e, shift);
        if shift.0 != 0.0 {
            // `log1p(R)` is `R` to within `R / 2` of itself, and each term
            // within 2^-96 of itself, from its difference with `1000 log 2`
            // added.
            let relative = 2f64.powi(-94) + d.len() as f64 * 2f64.powi(-103);
            let slack = rest.0 * (relative + 2f64.powi(-699)) + far as f64 * 2f64.powi(-864);
            return (rest, slack, SCALE);
        }
        if far == 0 || rest.0 >= 2f64.powi(-700) {
            break (rest, far);
        }
        // The far terms may outweigh the rest: each at `2^1000` times itself,
        // through the same lanes.
        shift = super::softmax::SHIFT;
    };
    let log = ln_1p_pair::<FMA>(rest);
    let relative = 2f64.powi(-95) + d.len() as f64 * 2f64.powi(-103);
    let tiny = if rest.0 != 0.0 && rest.0 < 2f64.powi(-900) {
        f64::from_bits(16)
    } else {
        0.0
    };
    let slack = rest.0 * relative + far as f64 * 2f64.powi(-864) + log.0 * 2f64.powi(-95) + tiny;
    (log, slack, 0)
}

/// The sum of a row's exponentials but the first of the largest, each from
/// its difference with `shift` added, as pairs; one past `FAR` left out, and
/// how many were.
#[inline(always)]
pub(super) fn pair_rest<const FMA: bool>(
    d: &[(f64, f64)],
    top: Option<usize>,
    e: &mut Vec<Pair>,
    shift: Pair,
) -> (Pair, usize) {
    let moved = |(high, low): (f64, f64)| {
        if high <= f64::MIN {
            Pair(f64::NEG_INFINITY, 0.0)
        } else if shift.0 == 0.0 {
            Pair(high, low)
        } else {
            Pair(high, low).add(shift)
        }
    };
    let near = |high: f64| high >= FAR;
    let argument = |pair: (f64, f64)| {
        let moved = moved(pair);
        if near(moved.0) { moved } else { Pair(0.0, 0.0) }
    };
    e.clear();
    if FMA {
        for block in d.chunks(WIDTH) {
            if block.len() == WIDTH {
                let values = exp_lanes::<FMA>(Pairs::of(|lane| argument(block[lane])));
                e.extend((0..WIDTH).map(|lane| values.lane(lane)));
            } else {
                e.extend(block.iter().map(|&pair| exp_pair::<FMA>(argument(pair))));
            }
        }
    } else {
        e.extend(d.iter().map(|&pair| exp_pair::<FMA>(argument(pair))));
    }
    let mut far = 0usize;
    for (j, (cell, &pair)) in e.iter_mut().zip(d).enumerate() {
        if !near(moved(pair).0) {
            far += usize::from(pair.0 != f64::NEG_INFINITY);
            *cell = Pair(0.0, 0.0);
        } else if Some(j) == top {
            *cell = Pair(0.0, 0.0);
        }
    }
    (super::softmax::pair_sum(e), far)
}

/// [`pair_log`] compiled for fused multiply-adds.
///
/// # Safety
///
/// The CPU has avx2 and fma, or the target a fused multiply-add of its own.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe fn pair_log_fma(
    d: &[(f64, f64)],
    top: Option<usize>,
    e: &mut Vec<Pair>,
) -> (Pair, f64, i32) {
    pair_log::<true>(d, top, e)
}

/// A smoothed row's term times the classes, `C A log S - (C - C ε) w_t d_t -
/// ε Σ_c w_c d_c`, `C A` the sum of products [`Smoothing::whole`] gives,
/// each product split and carried.
fn smoothed_term(
    smoothing: &Smoothing,
    t: usize,
    d: &[(f64, f64)],
    log: Carried,
    parts: &mut Vec<f64>,
) -> Option<Carried> {
    let mut whole = Carried::default();
    for (a, b) in smoothing.whole(t) {
        let factor = Carried {
            sum: a,
            error: 0.0,
            slack: 0.0,
        };
        whole = whole.merge(factor.times(b)?);
    }
    let (high, low) = d[t];
    let own = Carried {
        sum: high,
        error: low,
        slack: 0.0,
    };
    let mine = own.times(smoothing.weight(t))?;
    let dot = dotted(d, smoothing.weights.as_deref(), parts);
    let (count, spread) = (smoothing.classes, smoothing.spread);
    let mut total = whole.product(log)?;
    let rest = [
        (mine, -count),
        (mine, spread.0),
        (mine, spread.1),
        (dot, -smoothing.epsilon),
    ];
    for (part, factor) in rest {
        total = total.merge(part.times(factor)?);
    }
    Some(total)
}

/// `Σ_c w_c d_c` over a row's exact differences, `w` ones where there are
/// none, carried; a class with no probability or past float64's range has
/// no mass here, and adds nothing.
fn dotted(d: &[(f64, f64)], weights: Option<&[f64]>, parts: &mut Vec<f64>) -> Carried {
    let kept = |value: f64| {
        if value == f64::NEG_INFINITY || value == f64::MIN {
            0.0
        } else {
            value
        }
    };
    let mut total = Carried::default();
    for trailing in [false, true] {
        parts.clear();
        parts.extend(
            d.iter()
                .map(|&(high, low)| if trailing { low } else { kept(high) }),
        );
        if trailing && parts.iter().all(|&part| part == 0.0) {
            break;
        }
        total = total.merge(match weights {
            Some(weights) => <f64 as Element>::carried_dot(parts, weights).allowing(d.len()),
            None => super::carried_with(parts, false),
        });
    }
    total
}

/// The loss of `rows` over the divisor in whole numbers: at each level, each
/// row's `log S` at the end of what its exponentials and its logarithm may
/// lack that its whole mass's sign points to, and the rows' sum over the
/// divisor at both ends, settled where they round alike; past the last
/// level, which no input has needed, the value at the exponentials
/// themselves. A row's loss moves one way with `log S`, as its whole mass is
/// signed, so that the exact one lies between the ends and rounds as they
/// do. A row with no target or no mass adds nothing.
#[cold]
#[inline(never)]
fn exact_losses(
    logits: Wides<'_>,
    classes: usize,
    mass: &Mass<'_>,
    rows: std::ops::Range<usize>,
    divisor: &Total,
    rounding: &Rounding,
) -> f64 {
    const FOLD: usize = 1 << 16;
    let (mut z, mut d) = (Vec::new(), Vec::new());
    let read = |r: usize, z: &mut Vec<f64>, d: &mut Vec<(f64, f64)>| {
        z.clear();
        z.extend((0..classes).map(|c| logits.at(r * classes + c)));
        let (m, _, top) = scan(z, d);
        (m, top)
    };
    // What does not move with the level, `-Σ_c κ_c d_c`, and each row kept,
    // with its whole mass's sign.
    let (mut fixed, mut kept) = (Vec::new(), Vec::new());
    for r in rows {
        let none = mass.target(r).is_some_and(|t| t >= classes);
        if none || (0..classes).all(|c| mass.sign(r, c) == 0.0) {
            continue;
        }
        let (m, _) = read(r, &mut z, &mut d);
        for (c, &(high, low)) in d.iter().enumerate() {
            if high == f64::NEG_INFINITY {
                continue;
            }
            // Past float64's range, `z_c - m` from the values themselves.
            let parts = if high == f64::MIN {
                [-z[c], m]
            } else {
                [-high, -low]
            };
            for (a, b) in mass.on(r, c) {
                if a != 0.0 && b != 0.0 {
                    fixed.extend(parts.map(|part| ([a, b, part, 1.0], 0)));
                }
            }
        }
        fold(&mut fixed, FOLD);
        let whole: Vec<_> = (mass.whole(r).into_iter())
            .map(|(a, b, place)| ([a, b, 1.0, 1.0], place))
            .collect();
        let sign = match super::softmax::sign(&Total::of_scaled(&whole)) {
            None => 0.0,
            Some(true) => -1.0,
            Some(false) => 1.0,
        };
        kept.push((r, sign));
    }
    let mut sums: [Vec<([f64; 4], i32)>; 3] = Default::default();
    for level in 0..=LIMBS.len() {
        let l = if level == 0 { 3 } else { LIMBS[level - 1] };
        let reach = 96 - 64 * l as i64;
        let last = level == LIMBS.len();
        for sum in &mut sums {
            sum.clone_from(&fixed);
        }
        for &(r, sign) in kept.iter().filter(|&&(_, sign)| sign != 0.0) {
            let (_, top) = read(r, &mut z, &mut d);
            let logs = logs_at(&d, top, level, l, last);
            let ends = if last { 3 } else { 2 };
            for (sum, side) in sums.iter_mut().zip([-1.0, 1.0, 0.0]).take(ends) {
                let pick = side * sign;
                let log = &logs[if pick < 0.0 {
                    0
                } else if pick > 0.0 {
                    1
                } else {
                    2
                }];
                for (a, b, at) in mass.whole(r) {
                    if a != 0.0 && b != 0.0 {
                        let parts = log
                            .parts(1.0, 0)
                            .chain(log.parts(pick, reach).filter(|_| pick != 0.0));
                        sum.extend(parts.map(|(part, place)| ([a, b, part, 1.0], place + at)));
                    }
                }
                fold(sum, FOLD);
            }
        }
        let [low, high] =
            [0, 1].map(|end| (rounding.quotient)(Total::of_scaled(&sums[end]), divisor.clone()));
        if low.to_bits() == high.to_bits() {
            return low;
        }
        if last {
            return (rounding.quotient)(Total::of_scaled(&sums[2]), divisor.clone());
        }
    }
    unreachable!("the last level returns")
}

/// A row's `log S` at a level of [`exact_losses`], to `l` limbs: from `S - 1`
/// at the low and the high end of what its exponentials may lack, and at the
/// last level at the exponentials themselves.
fn logs_at(d: &[(f64, f64)], top: Option<usize>, level: usize, l: usize, last: bool) -> [Wide; 3] {
    let mut sides: [Vec<([f64; 4], i32)>; 3] = Default::default();
    for (j, &pair) in d.iter().enumerate() {
        if Some(j) == top || pair.0 == f64::NEG_INFINITY {
            continue;
        }
        let (value, reach) = term(pair, level);
        for (terms, side) in sides.iter_mut().zip([-1.0, 1.0, 0.0]) {
            let spread = reach.filter(|_| side != 0.0).map(|reach| (side, reach));
            push(terms, &value, spread, [1.0; 3]);
        }
    }
    let log = |terms: &[([f64; 4], i32)]| {
        let (_, limbs, least) = Total::of_scaled(terms).difference();
        super::softmax::log1p_wide_any(&Wide::cut(limbs, i64::from(least), l + 1), l)
    };
    let [low, high, middle] = &sides;
    [
        log(low),
        log(high),
        if last { log(middle) } else { Wide::of(0.0) },
    ]
}

/// `terms` folded, once they pass `limit`, into the halves of their total.
fn fold(terms: &mut Vec<([f64; 4], i32)>, limit: usize) {
    if terms.len() > limit {
        let total = Total::of_scaled(terms);
        terms.clear();
        let halves = super::softmax::halves(total).into_iter();
        terms.extend(halves.map(|(part, place)| ([part, 1.0, 1.0, 1.0], place)));
    }
}

/// One row's slopes under label smoothing, `(A p_c - τ_c) g / count`: as
/// [`slopes`] forms them without it, for float32 in plain float64 first,
/// then from pairs of floats with a bound, and in whole numbers where that
/// does not settle the answer, each formed in float64 and rounded to `T`
/// once (see [`Rounding`]). A row with no target has none to smooth, and is
/// left for the caller to set.
#[inline(never)]
fn smoothed<T: Element + Output>(
    (z, target, (g, _), count, _): Row<'_, T>,
    smoothing: &Smoothing,
    scratch: &mut Scratch,
    out: &mut [MaybeUninit<T>],
) {
    let Scratch {
        d,
        plain,
        e,
        pending,
        values,
        ..
    } = scratch;
    plain.clear();
    plain.extend(z.iter().map(|v| v.wide()));
    values.clear();
    values.resize(z.len(), 0.0);
    let rounding = Rounding::of::<T>();
    smoothed_wide(
        plain,
        target,
        (g, count),
        smoothing,
        (d, e, pending),
        &rounding,
        values,
    );
    for (cell, &value) in out.iter_mut().zip(values.iter()) {
        cell.write(T::narrow(value));
    }
}

/// [`smoothed`] in float64, each value rounded by `rounding`; a zero `g`
/// times each slope's sign, a zero slope's `+0`.
/// A row's masses under label smoothing, for its slopes `(A p_c - τ_c) g /
/// count`: `A` and each `τ_c` as pairs with how far from them the exact
/// ones may lie, and `C A` and each `C τ_c` as products of two floats for the
/// whole numbers, `C` the classes.
trait Masses {
    /// The classes, `C`.
    fn classes(&self) -> f64;
    /// `A`, the masses' sum.
    fn whole(&self) -> (Pair, f64);
    /// `τ_c`.
    fn tau(&self, c: usize) -> (Pair, f64);
    /// `C A`, as products.
    fn whole_products(&self) -> Vec<(f64, f64)>;
    /// `C τ_c`, as products.
    fn target_products(&self, c: usize) -> [(f64, f64); 4];
}

/// A row of class `t` under [`Smoothing`].
struct Indexed<'a>(&'a Smoothing, usize);

impl Masses for Indexed<'_> {
    fn classes(&self) -> f64 {
        self.0.classes
    }

    fn whole(&self) -> (Pair, f64) {
        self.0.pairs[self.1][0]
    }

    fn tau(&self, c: usize) -> (Pair, f64) {
        if c == self.1 {
            self.0.pairs[self.1][1]
        } else {
            self.0.pairs[c][2]
        }
    }

    fn whole_products(&self) -> Vec<(f64, f64)> {
        self.0.whole(self.1).to_vec()
    }

    fn target_products(&self, c: usize) -> [(f64, f64); 4] {
        self.0.target(self.1, c)
    }
}

/// A row of finite scores `t` smoothed by `ε`: `τ_c = (1 - ε) t_c + ε / C`,
/// `C τ_c = C t_c - (C ε) t_c + ε`, and `C A = (C - C ε) T + C ε` for `T`
/// the scores' sum, exactly as the floats its whole numbers hold.
struct Scored<'a> {
    scores: &'a [f64],
    epsilon: f64,
    classes: f64,
    spread: (f64, f64),
    whole: Vec<(f64, f64)>,
    pair: (Pair, f64),
}

impl<'a> Scored<'a> {
    fn new(scores: &'a [f64], epsilon: f64) -> Self {
        let classes = scores.len() as f64;
        let spread = spread(classes, epsilon);
        let terms: Vec<_> = scores.iter().map(|&t| ([t, 1.0, 1.0, 1.0], 0)).collect();
        let mut whole = Vec::new();
        for (part, place) in super::softmax::halves(Total::of_scaled(&terms)) {
            // A whole number of at most 32 bits at a place no lower than the
            // scores' least, which a float holds.
            let part = super::softmax::scaled(part, place);
            whole.extend([(classes, part), (-spread.0, part), (-spread.1, part)]);
        }
        whole.push((epsilon, classes));
        let pair = over_classes(&whole, classes);
        Self {
            scores,
            epsilon,
            classes,
            spread,
            whole,
            pair,
        }
    }
}

impl Masses for Scored<'_> {
    fn classes(&self) -> f64 {
        self.classes
    }

    fn whole(&self) -> (Pair, f64) {
        self.pair
    }

    fn tau(&self, c: usize) -> (Pair, f64) {
        over_classes(&self.target_products(c), self.classes)
    }

    fn whole_products(&self) -> Vec<(f64, f64)> {
        self.whole.clone()
    }

    fn target_products(&self, c: usize) -> [(f64, f64); 4] {
        let t = self.scores[c];
        [
            (self.classes, t),
            (-self.spread.0, t),
            (-self.spread.1, t),
            (self.epsilon, 1.0),
        ]
    }
}

/// One row of scores' slopes in its logits under label smoothing `ε`,
/// `(A p_c - τ_c) g / count` for `τ_c = (1 - ε) t_c + ε / C` and their sum
/// `A`, each rounded once to `T`, as [`smoothed_wide`] takes those of a row
/// of class indices. Where a score is not finite, `τ` as float64 makes it of
/// each, and the slopes as float64 forms them.
pub(crate) fn scored_slopes<T: Element + Output>(
    z: &[T],
    scores: &[T],
    epsilon: f64,
    (g, count): (f64, f64),
    out: &mut [T],
) {
    let rounding = Rounding::of::<T>();
    let plain: Vec<f64> = z.iter().map(|v| v.wide()).collect();
    let row: Vec<f64> = scores.iter().map(|v| v.wide()).collect();
    let mut values = vec![0.0; z.len()];
    if row.iter().all(|t| t.is_finite()) {
        let masses = Scored::new(&row, epsilon);
        let (mut d, mut e, mut pending) = (Vec::new(), Vec::new(), Vec::new());
        masses_wide(
            &plain,
            &masses,
            (g, (count, 0.0)),
            (&mut d, &mut e, &mut pending),
            &rounding,
            &mut values,
        );
    } else {
        let classes = z.len() as f64;
        let tau: Vec<f64> = row
            .iter()
            .map(|&t| (1.0 - epsilon) * t + epsilon / classes)
            .collect();
        let whole: f64 = tau.iter().sum();
        let m = plain.iter().fold(f64::NEG_INFINITY, |top, &v| top.max(v));
        let total: f64 = plain.iter().map(|&v| (v - m).exp()).sum();
        for ((value, &v), &tau) in values.iter_mut().zip(&plain).zip(&tau) {
            *value = (whole * ((v - m).exp() / total) - tau) * g / count;
        }
    }
    for (cell, &value) in out.iter_mut().zip(&values) {
        *cell = T::narrow(value);
    }
}

/// [`smoothed_wide`] for any [`Masses`].
fn masses_wide(
    z: &[f64],
    masses: &impl Masses,
    (g, count): (f64, (f64, f64)),
    scratch: (&mut Vec<(f64, f64)>, &mut Vec<Pair>, &mut Vec<usize>),
    rounding: &Rounding,
    out: &mut [f64],
) {
    let m = z.iter().fold(f64::NEG_INFINITY, |top, &v| top.max(v));
    let nan = z.iter().any(|v| v.is_nan());
    if nan || m.is_infinite() || !g.is_finite() {
        return smoothed_special(z, (m, nan), masses, (g, count), rounding, out);
    }
    // A zero `g` times each slope's sign: the slopes for one, then times it.
    let factor = if g == 0.0 { 1.0 } else { g };
    smoothed_row(z, m, masses, (factor, count), scratch, rounding, out);
    if g == 0.0 {
        for value in out.iter_mut() {
            *value *= g;
        }
    }
}

fn smoothed_wide(
    z: &[f64],
    target: usize,
    (g, count): (f64, (f64, f64)),
    smoothing: &Smoothing,
    scratch: (&mut Vec<(f64, f64)>, &mut Vec<Pair>, &mut Vec<usize>),
    rounding: &Rounding,
    out: &mut [f64],
) {
    if target >= z.len() {
        out.fill(0.0 * g);
        return;
    }
    let masses = Indexed(smoothing, target);
    masses_wide(z, &masses, (g, count), scratch, rounding, out);
}

/// [`smoothed_wide`] for a finite row, its largest logit `m`, beside a finite
/// `g` that is not zero.
fn smoothed_row(
    z: &[f64],
    m: f64,
    masses: &impl Masses,
    (g, (count, under)): (f64, (f64, f64)),
    (d, e, pending): (&mut Vec<(f64, f64)>, &mut Vec<Pair>, &mut Vec<usize>),
    rounding: &Rounding,
    out: &mut [f64],
) {
    let k = z.len();
    let inverse = 1.0 / count;
    d.clear();
    d.extend(z.iter().map(|&v| {
        if v == f64::NEG_INFINITY {
            (v, 0.0)
        } else {
            two_sum(v, -m)
        }
    }));
    let (whole, whole_bound) = masses.whole();
    let tau = |c: usize| masses.tau(c);
    pending.clear();
    match rounding.plain {
        Some(settle) if under == 0.0 => {
            // For float32, plain float64 first: each exponential within
            // 2^-52 of itself and of its difference's trailing part, a term
            // below `e^-745` lost, and their sum and each share within
            // `(k + 3) 2^-53`; `A` and `τ` within 2^-52 of their pairs.
            let scale = g * inverse;
            let shares = |c: usize| {
                let (high, low) = d[c];
                if high == f64::NEG_INFINITY {
                    0.0
                } else {
                    high.exp() * (1.0 + low)
                }
            };
            let total: f64 = (0..k).map(shares).sum();
            let relative = (k as f64 + 8.0) * 2f64.powi(-52);
            for c in 0..k {
                let (tau, _) = tau(c);
                let product = whole.0 * (shares(c) / total);
                let slope = product - tau.0;
                let value = slope * scale;
                let bound = ((product.abs() * relative + tau.0.abs() * 2f64.powi(-51))
                    * scale.abs()
                    + value.abs() * 2f64.powi(-51))
                    * (1.0 + 2f64.powi(-40))
                    + k as f64 * power_of_two(-1070) * (whole.0 * scale).abs();
                match settle(value, bound) {
                    Some(value) => out[c] = value,
                    None => pending.push(c),
                }
            }
        }
        _ => pending.extend(0..k),
    }
    if pending.is_empty() {
        return;
    }
    let near = |(high, _): (f64, f64)| high >= FAR;
    e.clear();
    e.extend(d.iter().map(|&pair| {
        if near(pair) {
            exp_pair::<false>(Pair(pair.0, pair.1))
        } else {
            Pair(0.0, 0.0)
        }
    }));
    let far = d
        .iter()
        .filter(|&&(high, _)| !near((high, 0.0)) && high != f64::NEG_INFINITY)
        .count();
    let total = e.iter().fold(Pair(0.0, 0.0), |sum, &v| sum.add(v));
    let reciprocal = Pair(1.0, 0.0).div::<false>(total);
    // The pairs' and the sums' roundings, and what the far terms add.
    let relative = 2f64.powi(-95) + k as f64 * 2f64.powi(-104) + far as f64 * 2f64.powi(-864);
    let open = std::mem::take(pending);
    for c in open {
        let (tau, tau_bound) = tau(c);
        let share = e[c].mul::<false>(reciprocal);
        let product = whole.mul::<false>(share);
        let slope = product.add(tau.neg());
        // The share within `relative` of itself, or for a far term below
        // 2^-864; the factors' own bounds; and the product's and the
        // difference's roundings.
        let gap = if near(d[c]) || d[c].0 == f64::NEG_INFINITY {
            0.0
        } else {
            2f64.powi(-863)
        };
        let bound = product.0.abs() * (relative + 2f64.powi(-98))
            + (whole.0.abs() + whole_bound) * gap
            + whole_bound * (share.0.abs() + gap)
            + tau_bound
            + (tau.0.abs() + slope.0.abs()) * 2f64.powi(-100);
        match (rounding.carried)(slope, bound, (g, 0.0), (count, under), inverse) {
            Some(value) => out[c] = value,
            None => pending.push(c),
        }
    }
    if !pending.is_empty() {
        smoothed_exact(d, masses, (g, (count, under)), pending, rounding, out);
    }
}

/// [`smoothed_wide`]'s slopes where the bound cannot settle them, in whole
/// numbers as [`exact_row`] takes them: at each level the exponentials with
/// what each may lack taken off and put on, and `(C A e_c - C τ_c S) g /
/// (C S count)` at both ends, `e_c` at one and `S` at the other, between
/// which the slope lies whichever sign `A` has.
#[cold]
#[inline(never)]
fn smoothed_exact(
    d: &[(f64, f64)],
    masses: &impl Masses,
    (g, (count, under)): (f64, (f64, f64)),
    pending: &[usize],
    rounding: &Rounding,
    out: &mut [f64],
) {
    let mut pending = pending.to_vec();
    let whole = masses.whole_products();
    let classes = masses.classes();
    for level in 0..=LIMBS.len() {
        let last = level == LIMBS.len();
        let terms: Vec<_> = d.iter().map(|&pair| term(pair, level)).collect();
        let at = |side: f64, j: usize| {
            terms[j]
                .1
                .filter(|_| side != 0.0)
                .map(|reach| (side, reach))
        };
        let divisor = |side: f64| {
            let mut parts = Vec::new();
            for (j, (value, _)) in terms.iter().enumerate() {
                push(&mut parts, value, at(side, j), [classes, count, 1.0]);
                if under != 0.0 {
                    push(&mut parts, value, at(side, j), [classes, under, 1.0]);
                }
            }
            Total::of_scaled(&parts)
        };
        let ends = if last {
            [divisor(0.0), divisor(0.0)]
        } else {
            [divisor(1.0), divisor(-1.0)]
        };
        pending.retain(|&c| {
            let target = masses.target_products(c);
            // `(C A e_c - C τ_c S) g`, `e_c` at `side` and `S` at `other`.
            let numerator = |side: f64, other: f64| {
                let mut parts = Vec::new();
                for &(a, b) in &whole {
                    push(&mut parts, &terms[c].0, at(side, c), [a, b, g]);
                }
                for (j, (value, _)) in terms.iter().enumerate() {
                    for &(a, b) in target.iter().filter(|(a, b)| *a != 0.0 && *b != 0.0) {
                        push(&mut parts, value, at(other, j), [-a, b, g]);
                    }
                }
                Total::of_scaled(&parts)
            };
            let sides = if last {
                [(0.0, 0.0); 2]
            } else {
                [(-1.0, 1.0), (1.0, -1.0)]
            };
            let values = [0, 1].map(|end| {
                let numerator = numerator(sides[end].0, sides[end].1);
                if numerator.positive == numerator.negative {
                    0.0 * g
                } else {
                    (rounding.quotient)(numerator, ends[end].clone())
                }
            });
            let settled = last || values[0].to_bits() == values[1].to_bits();
            if settled {
                out[c] = values[0];
            }
            !settled
        });
        if pending.is_empty() {
            return;
        }
    }
}

/// A smoothed row with a NaN, an infinite largest logit, or an incoming
/// gradient that is not finite: NaN beside a NaN; otherwise `softmax`'s
/// limit, `1 / k` for each of `k` logits of `+inf` and nothing for the
/// rest, or nothing anywhere in a row of `-inf`, as the share, each slope
/// `(A share - τ_c) g / count` rounded once; and beside an infinite `g`
/// what float64 makes of it.
#[cold]
#[inline(never)]
fn smoothed_special(
    z: &[f64],
    (m, nan): (f64, bool),
    masses: &impl Masses,
    (g, (count, under)): (f64, (f64, f64)),
    rounding: &Rounding,
    out: &mut [f64],
) {
    let infinities = z.iter().filter(|&&v| v == f64::INFINITY).count();
    let rounded = |products: &[(f64, f64)]| {
        products.iter().map(|&(a, b)| a * b).sum::<f64>() / masses.classes()
    };
    let whole = masses.whole_products();
    for (c, cell) in out.iter_mut().enumerate() {
        let target = masses.target_products(c);
        let infinite = z[c] == f64::INFINITY && m == f64::INFINITY;
        let value = if nan {
            f64::NAN
        } else if m.is_finite() {
            let total: f64 = z.iter().map(|&v| (v - m).exp()).sum();
            let share = (z[c] - m).exp() / total;
            (rounded(&whole) * share - rounded(&target)) * g / (count + under)
        } else if !g.is_finite() {
            let share = if infinite {
                1.0 / infinities as f64
            } else {
                0.0
            };
            (rounded(&whole) * share - rounded(&target)) * g / (count + under)
        } else {
            // `(C A [c is +inf] - k C τ_c) g / (k C count)` exactly, `k` the
            // infinities, or one for a row of `-inf`.
            let k = infinities.max(1) as f64;
            let mut parts = Vec::new();
            if infinite {
                parts.extend(whole.iter().map(|&(a, b)| ([a, b, g, 1.0], 0)));
            }
            parts.extend(target.iter().map(|&(a, b)| ([-a, b, g, k], 0)));
            let numerator = Total::of_scaled(&parts);
            *cell = if numerator.positive == numerator.negative {
                0.0 * g
            } else {
                let classes = masses.classes();
                let divisor = [([k, classes, count, 1.0], 0), ([k, classes, under, 1.0], 0)];
                (rounding.quotient)(numerator, Total::of_scaled(&divisor))
            };
            continue;
        };
        *cell = (rounding.narrow)(value);
    }
}

/// A slope's pair, within `bound` of it, times `g` and over the count: the
/// value of `T` nearest it where the bound settles which that is.
#[inline(always)]
pub(super) fn carried<T: Output, const FMA: bool>(
    slope: Pair,
    bound: f64,
    g: f64,
    (count, inverse): (f64, f64),
) -> Option<T> {
    carried_by::<T, FMA>(slope, bound, (g, 0.0), (count, 0.0), inverse)
}

/// [`carried`] with the factor `g` and the count each the exact sum of a
/// pair, the count's reciprocal of its leading part `inverse`.
///
/// The factor's trailing part adds a product carried beside the leading
/// one's error, and its roundings, and what of the two parts' product is
/// left out, to the slack; for the count's, `x / (c + l)` is `(x - x l / c)
/// / c` to within `2^-104` of itself, so `x l / c` is taken from the
/// numerator.
#[inline(always)]
pub(super) fn carried_by<T: Output, const FMA: bool>(
    slope: Pair,
    bound: f64,
    factor: (f64, f64),
    count: (f64, f64),
    inverse: f64,
) -> Option<T> {
    carried_total::<FMA>(slope, bound, factor, count, inverse).and_then(rounded::<T>)
}

/// [`carried_by`]'s total before its rounding.
#[inline(always)]
fn carried_total<const FMA: bool>(
    slope: Pair,
    bound: f64,
    (g, trailing): (f64, f64),
    (count, under): (f64, f64),
    inverse: f64,
) -> Option<Carried> {
    let product = slope.0 * g;
    let mut total = Carried {
        sum: product,
        error: error_of::<FMA>(slope.0, g, product) + slope.1 * g,
        // The bound, and the trailing product's rounding.
        slack: bound * g.abs() + product.abs() * 2f64.powi(-104),
    };
    if trailing != 0.0 {
        let part = slope.0 * trailing;
        total.error += part;
        total.slack += bound * trailing.abs() + product.abs() * 2f64.powi(-103) + f64::from_bits(2);
    }
    if under != 0.0 {
        let ratio = under / count;
        let part = total.sum * ratio;
        total.error -= part;
        total.slack += total.sum.abs() * 2f64.powi(-103) + total.error.abs() * 2f64.powi(-52);
    }
    let fine = in_range(product)
        & (g.abs() < 2f64.powi(990))
        & (slope.0.abs() < 2f64.powi(990))
        & (trailing == 0.0 || in_range(g));
    fine.then(|| divided::<FMA>(total, (count, inverse)))
        .flatten()
}

/// A row's shares of its total: its reciprocal as a pair, and the bound on
/// it relative to itself.
type Shares = (Pair, f64);

/// A row's factor of its slopes, `g w` as a pair, its count as a pair, and
/// the reciprocal of the count's leading part.
type Factors = ((f64, f64), (f64, f64), f64);

/// A class's slope, `e_c g w / (S count)`, whose difference `d` lies past
/// `FAR`: its exponential scaled ([`scaled_exp`]), within the pairs' bound,
/// and the slope settled at its power; below `BEYOND`, a zero signed as `g w`
/// where nothing it is times can lift it into range.
#[cold]
#[inline(never)]
fn far_slope<T: Output>(
    (high, low): (f64, f64),
    (reciprocal, relative): Shares,
    (factor, count, inverse): Factors,
) -> Option<T> {
    if high < BEYOND {
        let lifted = factor.0.abs() * inverse.abs() < 2f64.powi(3000);
        return lifted.then(|| T::narrow(0.0 * factor.0 * inverse));
    }
    let (share, power) = scaled_exp((-high, -low));
    let quotient = share.mul::<false>(reciprocal);
    let bound = quotient.0.abs() * 3.0 * relative;
    let total = carried_total::<false>(quotient, bound, factor, count, inverse)?;
    super::softmax::beneath_total::<T>(total, -power)
}

/// The target's slope, `-R g w / (S count)`, where the target is the largest
/// and the others' sum `R` may lie wholly past `FAR`: `R` at `2^SCALE` times
/// itself with every term ([`scaled_rest`](super::softmax::scaled_rest)),
/// and the slope settled at that power; where every term is past the
/// scaling too, a zero signed against `g w`, `R` being more than nothing.
#[cold]
#[inline(never)]
pub(super) fn scaled_target<T: Output>(
    d: &[(f64, f64)],
    t: Option<usize>,
    (reciprocal, relative): Shares,
    (factor, count, inverse): Factors,
) -> Option<T> {
    let (rest, slack) = super::softmax::scaled_rest(d, t);
    if rest.0 == 0.0 {
        // `R` below `2^-SCALE slack`, beside a factor that leaves it below
        // half the least subnormal.
        let lifted = factor.0.abs() * inverse.abs() * slack < 2f64.powi(-80);
        return lifted.then(|| T::narrow(-(0.0 * factor.0 * inverse)));
    }
    let quotient = rest.neg().mul::<false>(reciprocal);
    let bound = quotient.0.abs() * relative + slack * reciprocal.0.abs() * 1.01;
    let total = carried_total::<false>(quotient, bound, factor, count, inverse)?;
    super::softmax::beneath_total::<T>(total, -SCALE)
}

/// [`carried`] for a slope kept at `2^-power` times itself: the value of `T`
/// nearest `slope g 2^power / count`, settled at that power, down to the
/// subnormals.
#[cold]
#[inline(never)]
pub(super) fn carried_at<T: Output>(
    slope: Pair,
    bound: f64,
    g: f64,
    (count, inverse): (f64, f64),
    power: i32,
) -> Option<T> {
    let total = carried_total::<false>(slope, bound, (g, 0.0), (count, 0.0), inverse)?;
    super::softmax::beneath_total::<T>(total, power)
}

/// The value of `T` nearest `(x + λ) g / count` for an exact pair `x` and a
/// `λ` above zero and at most `most`, where a bound on it reaches the
/// halfway point between two values: which side of the point `h` the value
/// lies on is the sign of `x g - h count + λ g`, of `g` where `x g - h count`
/// is an exact zero and otherwise of `x g - h count` where adding `most g`
/// keeps it, each sum of products exact in whole numbers.
#[cold]
#[inline(never)]
pub(super) fn beside_point<T: Output>(
    x: Pair,
    most: f64,
    g: f64,
    (count, inverse): (f64, f64),
) -> Option<T> {
    let middle = most * 0.5;
    let s = x.add(Pair(middle, 0.0));
    let bound = middle * (1.0 + 2f64.powi(-50)) + s.0.abs() * 2f64.powi(-104);
    let total = carried_total::<false>(s, bound, (g, 0.0), (count, 0.0), inverse)?;
    let (value, rest) = two_sum(total.sum, total.error);
    T::split(value, rest, total.slack, |high, low| {
        let mut terms = vec![
            ([x.0, g, 1.0, 1.0], 0),
            ([x.1, g, 1.0, 1.0], 0),
            ([-high, count, 1.0, 1.0], 0),
            ([-low, count, 1.0, 1.0], 0),
        ];
        let below = match super::softmax::sign(&Total::of_scaled(&terms)) {
            None => g < 0.0,
            Some(below) => {
                terms.push(([most, g, 1.0, 1.0], 0));
                (super::softmax::sign(&Total::of_scaled(&terms)) == Some(below)).then_some(below)?
            }
        };
        Some(if below {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        })
    })
}

/// A row with a NaN, an infinite largest logit, or an incoming gradient that
/// is not finite: the slopes of `softmax`'s own values there -- NaN beside a
/// NaN, and otherwise `1 / k` for each of `k` logits of `+inf` and nothing
/// for the rest, or nothing anywhere in a row of `-inf` -- times `g` over the
/// count, rounded once.
#[cold]
#[inline(never)]
fn special<T: Element + Output>(
    z: &[T],
    t: Option<usize>,
    (m, nan): (f64, bool),
    (g, w): (f64, f64),
    (count, under): (f64, f64),
    out: &mut [MaybeUninit<T>],
) {
    let (factor, whole) = (g * w, count + under);
    let infinities = z.iter().filter(|&&v| v.wide() == f64::INFINITY).count();
    for (c, cell) in out.iter_mut().enumerate() {
        let target = f64::from(u8::from(Some(c) == t));
        let value = if nan {
            f64::NAN
        } else if m.is_finite() {
            // A finite row beside an incoming gradient that is not finite.
            let total: f64 = z.iter().map(|&v| (v.wide() - m).exp()).sum();
            ((z[c].wide() - m).exp() / total - target) * factor / whole
        } else if !factor.is_finite() || whole.is_infinite() {
            let share = if z[c].wide() == m && m == f64::INFINITY {
                1.0 / infinities as f64
            } else {
                0.0
            };
            (share - target) * factor / whole
        } else {
            // `(1 - k [c = t]) g / (k n)` for a logit of `+inf`, and
            // `-[c = t] g / n` for the rest, exactly; `+0` times `g` for none.
            let infinite = z[c].wide() == f64::INFINITY && m == f64::INFINITY;
            let (share, parts) = if infinite {
                (1.0 - infinities as f64 * target, infinities as f64)
            } else {
                (-target, 1.0)
            };
            if share == 0.0 {
                cell.write(T::narrow(0.0 * factor));
                continue;
            }
            let numerator = Total::of_scaled(&[([share, g, w, 1.0], 0)]);
            let divisor = [([parts, count, 1.0, 1.0], 0), ([parts, under, 1.0, 1.0], 0)];
            cell.write(numerator.quotient(Total::of_scaled(&divisor)));
            continue;
        };
        cell.write(T::narrow(value));
    }
}

/// A row's exponential `e^d` for the exact difference `d = high + low` at a
/// level of [`exact_row`]: the value, and how far below itself it may lie
/// off, as a power of two -- none where it is exact, at a difference of zero
/// or `-inf`.
fn term((high, low): (f64, f64), level: usize) -> (Wide, Option<i64>) {
    if high == 0.0 {
        return (Wide::of(1.0), None);
    }
    if high == f64::NEG_INFINITY {
        return (Wide::of(0.0), None);
    }
    if high < BEYOND {
        // Below 2^-4299, from zero up: half of 2^-4299 either way of its
        // middle.
        let mut middle = Wide::of(1.0);
        middle.e -= 4300;
        return (middle, Some(0));
    }
    match level {
        0 if high >= FAR => {
            let pair = exp_pair_any(Pair(high, low));
            (Wide::pair(pair, 0, 3), Some(-95))
        }
        0 => {
            let (pair, power) = scaled_exp((-high, -low));
            (Wide::pair(pair, -power, 3), Some(-95))
        }
        _ => {
            let l = LIMBS[level - 1];
            (exp_wide((-high, -low), l), Some(88 - 64 * l as i64))
        }
    }
}

/// [`exp_pair`] as the CPU allows, outside a build for either.
fn exp_pair_any(x: Pair) -> Pair {
    crate::ops::arithmetic::extended::exp_pair_any_cpu(x)
}

/// The limbs of each level of [`exact_row`] past the first.
pub(super) const LIMBS: [usize; 6] = [3, 5, 9, 17, 33, 65];

/// The slopes of a row's classes `pending` in whole numbers: at each level,
/// its exponentials ([`term`]) with what each may lack taken off and put on,
/// and the quotients at both ends, the same for every slope of the row; a
/// slope is settled where its two ends round alike. Its quotient moves one
/// way with each exponential, so that the exact one lies between the ends and
/// rounds as they do. Past the last level, which no input has needed, the
/// value at the exponentials themselves. Below 2^-4299 an exponential is
/// below 2^-4250 of its total, which is at least one, over the finest place
/// the last level reaches.
#[cold]
#[inline(never)]
fn exact_row(
    d: &[(f64, f64)],
    t: Option<usize>,
    (g, w): (f64, f64),
    (count, under): (f64, f64),
    pending: &[usize],
    round: Quotient,
    out: &mut dyn FnMut(usize, f64),
) {
    let mut pending = pending.to_vec();
    let mut terms = Vec::new();
    for level in 0..=LIMBS.len() {
        terms = d.iter().map(|&pair| term(pair, level)).collect();
        // The total at an end, `side` a whole one or zero, times the count.
        let total = |side: f64| {
            let mut parts = Vec::new();
            for (value, reach) in &terms {
                let spread = reach.filter(|_| side != 0.0).map(|reach| (side, reach));
                push(&mut parts, value, spread, [count, 1.0, 1.0]);
                if under != 0.0 {
                    push(&mut parts, value, spread, [under, 1.0, 1.0]);
                }
            }
            Total::of_scaled(&parts)
        };
        let (low, high) = (total(-1.0), total(1.0));
        pending.retain(|&c| {
            let [small, large] = [-1.0, 1.0].map(|side| share(&terms, c, t, side, (g, w)));
            let ends = [(small, &high), (large, &low)].map(|(numerator, divisor)| {
                if numerator.positive == numerator.negative {
                    0.0 * g * w
                } else {
                    round(numerator, divisor.clone())
                }
            });
            let settled = ends[0].to_bits() == ends[1].to_bits();
            if settled {
                out(c, ends[0]);
            }
            !settled
        });
        if pending.is_empty() {
            return;
        }
    }
    let mut parts = Vec::new();
    for (value, _) in &terms {
        push(&mut parts, value, None, [count, 1.0, 1.0]);
        if under != 0.0 {
            push(&mut parts, value, None, [under, 1.0, 1.0]);
        }
    }
    let total = Total::of_scaled(&parts);
    for c in pending {
        let numerator = share(&terms, c, t, 0.0, (g, w));
        let value = if numerator.positive == numerator.negative {
            0.0 * g * w
        } else {
            round(numerator, total.clone())
        };
        out(c, value);
    }
}

/// A slope's numerator at an end, `side` a whole one or zero: `e_c g w`, or
/// for the target `-R g w`, each exponential with what it may lack put on by
/// `side`.
fn share(
    terms: &[(Wide, Option<i64>)],
    c: usize,
    t: Option<usize>,
    side: f64,
    (g, w): (f64, f64),
) -> Total {
    let mut parts = Vec::new();
    let mut add = |j: usize, sign: f64| {
        let (value, reach) = &terms[j];
        let spread = reach.filter(|_| side != 0.0);
        push(
            &mut parts,
            value,
            spread.map(|reach| (side, reach)),
            [sign * g, w, 1.0],
        );
    };
    if Some(c) == t {
        for j in (0..terms.len()).filter(|&j| j != c) {
            add(j, -1.0);
        }
    } else {
        add(c, 1.0);
    }
    Total::of_scaled(&parts)
}

/// The parts of `value` times all three `factors`, and with `spread` what it
/// may lack, `side 2^reach` of it.
fn push(
    parts: &mut Vec<([f64; 4], i32)>,
    value: &Wide,
    spread: Option<(f64, i64)>,
    [a, b, c]: [f64; 3],
) {
    parts.extend(
        value
            .parts(1.0, 0)
            .map(|(part, power)| ([part, a, b, c], power)),
    );
    if let Some((side, reach)) = spread {
        parts.extend(
            value
                .parts(side, reach)
                .map(|(part, power)| ([part, a, b, c], power)),
        );
    }
}
