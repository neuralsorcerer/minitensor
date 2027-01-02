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

use super::carried::{SCALE, beneath_total, carried_by, carried_total, in_range};
use super::entries::Floats;
use super::exponentials::{
    BEYOND, ExpSum, Exponential, FAR, FLOOR, Factor, chained, differences, exponentials, left_out,
    linear_in_shares, pair_rest, plain_exponentials, scaled_rest, without,
};
use super::nearest::{Nearest, rounding};
use super::wide::{LIMBS, Wide, scaled_exp};
use super::{Carried, Element, Output, Total, fold, power_of_two, times_zero, two_sum};
use crate::ops::arithmetic::extended::{Pair, error_of, ln_1p_pair_any_cpu};
use std::mem::MaybeUninit;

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
    smoothing: Option<&Smoothing>,
) -> Vec<T> {
    if classes == 0 {
        return Vec::new();
    }
    let fma = super::splits_fused();
    let rows = (4096 / classes).max(1);
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, rows * classes, &|start, part| {
            let mut scratch = Scratch::default();
            for (k, out) in part.chunks_mut(classes).enumerate() {
                let r = start / classes + k;
                let z = &logits[r * classes..(r + 1) * classes];
                let g = upstream[if upstream.len() == 1 { 0 } else { r }];
                let w = weights.get(r).copied().unwrap_or(1.0);
                let row = (z, targets[r], (g, w), count);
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

/// A row: its logits, its target, its incoming gradient and weight, and the
/// count as a pair.
type Row<'a, T> = (&'a [T], usize, (f64, f64), (f64, f64));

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
    (z, target, (g, w), (count, under)): Row<'_, T>,
    scratch: &mut Scratch,
    out: &mut [MaybeUninit<T>],
) {
    let k = z.len();
    let t = (target < k).then_some(target);
    let (mut m, mut nan) = (z[0].wide(), false);
    for &v in z {
        let v = v.wide();
        nan |= v.is_nan();
        if v > m || m.is_nan() {
            m = v;
        }
    }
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
    differences(z, m, d);
    let absent = |j: usize| d[j].0 == f64::NEG_INFINITY;
    pending.clear();
    if let Some(single) = T::as_single(z).filter(|_| factor.1 == 0.0 && under == 0.0) {
        let g = factor.0;
        // For float32, plain float64 first, with a bound of 2^-46, what the
        // floor may add, and twice the rounding of the others' sum in plain
        // chains: carried errors of terms near `e^-700` would be subnormals. A
        // floored logit's own slope is below `e^-700 g / (n S)`. A value below
        // 2^-160 is a zero of float32, signed as it is.
        let excess = plain_exponentials(single, m, d, plain) * (g * inverse).abs();
        let (rest, relative) = without(plain, t, chained);
        let total = rest + t.map_or(0.0, |t| plain[t]);
        let scale = g * inverse / total;
        let relative = 2f64.powi(-46) + 2.0 * relative;
        for (c, cell) in out.iter_mut().enumerate() {
            let target = Some(c) == t;
            if (target && lone) || (!target && absent(c)) {
                cell.write(T::narrow(zero));
                continue;
            }
            if !target && d[c].0 < FLOOR {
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
    // The exponentials as pairs, and the others' sum; a slope past `FAR` is
    // settled by itself.
    let rest = pair_rest(d, t, e);
    let total = t.map_or(rest, |t| rest.with(e[t]));
    let shares = total.inverse::<FMA>();
    // `reach` is what the far terms may add to the others' sum, of which the
    // target's slope is made.
    let (relative, reach) = (total.relative_of_share(), total.left_out());
    cold.clear();
    for &c in pending.iter() {
        let target = Some(c) == t;
        if (target && lone) || (!target && absent(c)) {
            out[c].write(T::narrow(zero));
            continue;
        }
        let row = (factor, (count, under), inverse);
        if !target && d[c].0 < FAR {
            match far_slope::<T>(d[c], shares, row) {
                Some(value) => {
                    out[c].write(value);
                }
                None => cold.push(c),
            }
            continue;
        }
        let share = if target { rest.sum.neg() } else { e[c] };
        let quotient = share.mul::<FMA>(shares.0);
        let bound = quotient.0.abs() * relative + if target { reach } else { 0.0 };
        let value =
            carried_by::<T, FMA>(quotient, bound, factor, (count, under), inverse).or_else(|| {
                // The far terms may outweigh the others' share: with them, at
                // `2^SCALE` times itself.
                (target && rest.outweighed())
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
        // `e_c g w / (S n)`, and less `S g w / (S n)` for the target.
        let kept: Vec<usize> = (0..k).filter(|&c| !absent(c)).collect();
        let line = |c: usize| {
            let own = f64::from(u8::from(Some(c) == t));
            [vec![([g, w, 1.0], 0)], vec![([-own, g, w], 0)]]
        };
        linear_in_shares(
            (d, &kept),
            cold,
            &line,
            (&Total::of_pieces([(count, 0), (under, 0)]), zero),
            rounding::<T>(),
            &mut |c, value| {
                out[c].write(T::narrow(value));
            },
        );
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

/// `C τ = C t - (C ε) t + ε`, what a score `t` among `C` is against smoothed by
/// `ε`, times the classes, as products.
fn smoothed_score(t: f64, classes: f64, epsilon: f64) -> [(f64, f64); 4] {
    let (high, low) = spread(classes, epsilon);
    [(classes, t), (-high, t), (-low, t), (epsilon, 1.0)]
}

/// `C A = (C - C ε) T + C ε`, the sum of a row's [`smoothed_score`]s, `T` that
/// of the scores: as products `a b 2^place`, `T` in the pieces of its exact
/// sum, which may lie past float64's range.
fn smoothed_scores(scores: &[f64], epsilon: f64) -> Vec<(f64, f64, i32)> {
    let classes = scores.len() as f64;
    let (high, low) = spread(classes, epsilon);
    let terms: Vec<_> = scores.iter().map(|&t| ([t, 1.0, 1.0, 1.0], 0)).collect();
    let mut whole: Vec<_> = (Total::of_scaled(&terms).pieces().into_iter())
        .flat_map(|(part, place)| [classes, -high, -low].map(|factor| (factor, part, place)))
        .collect();
    whole.push((epsilon, classes, 0));
    whole
}

/// A number of the sign of [`smoothed_score`], which may lie past float64's
/// range though `t` does not: zero where it is zero, and for an infinite `t`
/// that infinity, or NaN where `ε` is one.
fn smoothed_sign(t: f64, classes: f64, epsilon: f64) -> f64 {
    let value = classes * (1.0 - epsilon) * t + epsilon;
    if !t.is_finite() {
        return value;
    }
    if value.abs() > epsilon * 2f64.powi(-40) {
        return value.clamp(-1.0, 1.0);
    }
    // Rounding may have moved it across zero.
    let terms = smoothed_score(t, classes, epsilon).map(|(a, b)| ([a, b, 1.0, 1.0], 0));
    match Total::of_scaled(&terms).below_zero() {
        None => 0.0,
        Some(true) => -1.0,
        Some(false) => 1.0,
    }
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
                smoothed_score(score, *classes as f64, *epsilon)
            }
        }
    }

    /// Row `r`'s whole mass `K`, times the scale, as products `a b 2^place`:
    /// a row of scores' as the pieces of their exact sum.
    fn whole(&self, r: usize) -> Vec<(f64, f64, i32)> {
        match self {
            Self::Index(_, weights) => vec![(weights.get(r).copied().unwrap_or(1.0), 1.0, 0)],
            Self::Smoothed(targets, smoothing) => {
                let whole = smoothing.whole(targets[r]);
                whole.into_iter().map(|(a, b)| (a, b, 0)).collect()
            }
            Self::Dense(scores, classes, epsilon) => {
                let row = &scores[r * classes..(r + 1) * classes];
                if *epsilon != 0.0 {
                    return smoothed_scores(row, *epsilon);
                }
                let terms: Vec<_> = row.iter().map(|&t| ([t, 1.0, 1.0, 1.0], 0)).collect();
                (Total::of_scaled(&terms).pieces().into_iter())
                    .map(|(part, place)| (part, 1.0, place))
                    .collect()
            }
        }
    }

    /// A number of the sign of row `r`'s mass on class `c`, zero where it has
    /// none, and an infinity or NaN where the mass is one: its weight, on the
    /// target and under label smoothing on every class, or its score.
    fn sign(&self, r: usize, c: usize) -> f64 {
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
                smoothed_sign(score, *classes as f64, *epsilon)
            }
            _ => 0.0,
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
    logits: Floats<'_>,
    classes: usize,
    mass: &Mass<'_>,
    reduce: Reduce,
    nearest: &Nearest,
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
            nearest,
        )
    };
    let tiers: &[bool] = if matches!(logits, Floats::Narrow(_)) {
        &[true, false]
    } else {
        &[false]
    };
    let per_task = (4096 / classes.max(1)).max(1);
    let term = |r: usize, plain: bool, scratch: &mut Scratch| {
        row_term(logits, classes, mass, r, plain, scratch)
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
                        Term::Outright(outright) => value = Some((nearest.narrow)(outright)),
                        Term::Carried(total, power) => {
                            value = (nearest.settled)(total, divisor, power);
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
            return vec![(nearest.narrow)(outright / (scale * (whole.0 + whole.1)))];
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
        if let Some(value) = total.and_then(|total| (nearest.settled)(total, divisor, power)) {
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
    logits: Floats<'_>,
    classes: usize,
    mass: &Mass<'_>,
    r: usize,
    plain: bool,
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
        Floats::Narrow(z) => scan(z, d),
        Floats::Wide(z) => scan(z, d),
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
        let w = mass.sign(r, c);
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
    let (log, bound, power) = match row {
        Floats::Narrow(z) if plain && m.is_finite() => {
            let (log, bound) = plain_log(z, m, d, top, terms);
            (Pair(log, 0.0), bound, 0)
        }
        _ => pair_log(d, top, e),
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
/// largest; and its [`differences`] from it, into `d`.
pub(super) fn scan<T: Element>(z: &[T], d: &mut Vec<(f64, f64)>) -> (f64, bool, Option<usize>) {
    let (mut m, mut nan) = (f64::NEG_INFINITY, false);
    for v in z {
        let x = v.wide();
        nan |= x.is_nan();
        m = if x > m { x } else { m };
    }
    differences(z, m, d);
    let top = d.iter().position(|&(high, _)| high == 0.0);
    (m, nan, top)
}

/// `log S` for a float32 row in plain float64, and how far from it the
/// exact one may lie: within 2^-46 of itself with `log1p`'s rounding, the
/// others' sum's own rounding, and what the floor may add.
fn plain_log(
    z: &[f32],
    m: f64,
    d: &[(f64, f64)],
    top: Option<usize>,
    terms: &mut Vec<f64>,
) -> (f64, f64) {
    let excess = plain_exponentials(z, m, d, terms);
    let (rest, relative) = without(terms, top, chained);
    let log = rest.ln_1p();
    (log, (2f64.powi(-46) + relative) * log + excess)
}

/// `log S` for a row from pairs of floats, how far from it the exact one
/// may lie, and the power of two it is kept at: `log1p` of the others' sum
/// `R`, within 2^-95 of itself, as `log_softmax` takes it. Where the far terms
/// may outweigh the others it is `R` to within `R / 2` of itself, at `2^SCALE`
/// times itself.
fn pair_log(d: &[(f64, f64)], top: Option<usize>, e: &mut Vec<Pair>) -> (Pair, f64, i32) {
    let rest = pair_rest(d, top, e);
    if rest.outweighed() {
        let rest = scaled_rest(d, top);
        let slack = rest.bound() + rest.sum.0 * 2f64.powi(-699);
        return (rest.sum, slack, SCALE);
    }
    let (log, bound) = rest.log1p(ln_1p_pair_any_cpu);
    (log, bound, 0)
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
    logits: Floats<'_>,
    classes: usize,
    mass: &Mass<'_>,
    rows: std::ops::Range<usize>,
    divisor: &Total,
    nearest: &Nearest,
) -> f64 {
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
        fold(&mut fixed);
        let whole: Vec<_> = (mass.whole(r).into_iter())
            .map(|(a, b, place)| ([a, b, 1.0, 1.0], place))
            .collect();
        let sign = match Total::of_scaled(&whole).below_zero() {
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
                fold(sum);
            }
        }
        let [low, high] =
            [0, 1].map(|end| (nearest.quotient)(Total::of_scaled(&sums[end]), divisor.clone()));
        if low.to_bits() == high.to_bits() {
            return low;
        }
        if last {
            return (nearest.quotient)(Total::of_scaled(&sums[2]), divisor.clone());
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
        let term = Exponential::at(pair, level, Exponential::DEEPEST);
        for (terms, side) in sides.iter_mut().zip([-1.0, 1.0, 0.0]) {
            term.push(side, [1.0; 3], terms);
        }
    }
    let log = |terms: &[([f64; 4], i32)]| {
        let (_, limbs, least) = Total::of_scaled(terms).difference();
        super::wide::log1p_wide_any(&Wide::cut(&limbs, i64::from(least), l + 1), l)
    };
    let [low, high, middle] = &sides;
    [
        log(low),
        log(high),
        if last { log(middle) } else { Wide::of(0.0) },
    ]
}

/// One row's slopes under label smoothing, `(A p_c - τ_c) g / count`: as
/// [`slopes`] forms them without it, for float32 in plain float64 first,
/// then from pairs of floats with a bound, and in whole numbers where that
/// does not settle the answer, each formed in float64 and rounded to `T`
/// once (see [`Nearest`]). A row with no target has none to smooth, and is
/// left for the caller to set.
#[inline(never)]
fn smoothed<T: Element + Output>(
    (z, target, (g, _), count): Row<'_, T>,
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
    let nearest = Nearest::of::<T>();
    smoothed_wide(
        plain,
        target,
        (g, count),
        smoothing,
        (d, e, pending),
        &nearest,
        values,
    );
    for (cell, &value) in out.iter_mut().zip(values.iter()) {
        cell.write(T::narrow(value));
    }
}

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
    /// `C A`, as products `a b 2^place`.
    fn whole_products(&self) -> Vec<(f64, f64, i32)>;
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

    fn whole_products(&self) -> Vec<(f64, f64, i32)> {
        self.0.whole(self.1).map(|(a, b)| (a, b, 0)).to_vec()
    }

    fn target_products(&self, c: usize) -> [(f64, f64); 4] {
        self.0.target(self.1, c)
    }
}

/// A row of finite scores `t` smoothed by `ε`: `τ_c = (1 - ε) t_c + ε / C`,
/// and `C A` as [`smoothed_scores`] gives it.
struct Scored<'a> {
    scores: &'a [f64],
    epsilon: f64,
    classes: f64,
    whole: Vec<(f64, f64, i32)>,
    pair: (Pair, f64),
}

impl<'a> Scored<'a> {
    fn new(scores: &'a [f64], epsilon: f64) -> Self {
        let classes = scores.len() as f64;
        let whole = smoothed_scores(scores, epsilon);
        // A whole number of at most 32 bits at a place no lower than the
        // scores' least, which a float holds unless their sum is past its range:
        // then the pair is no finite number, and settles nothing.
        let floats: Vec<_> = (whole.iter())
            .map(|&(factor, part, place)| (factor, super::carried::scaled(part, place)))
            .collect();
        let pair = over_classes(&floats, classes);
        Self {
            scores,
            epsilon,
            classes,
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

    fn whole_products(&self) -> Vec<(f64, f64, i32)> {
        self.whole.clone()
    }

    fn target_products(&self, c: usize) -> [(f64, f64); 4] {
        smoothed_score(self.scores[c], self.classes, self.epsilon)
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
    let nearest = Nearest::of::<T>();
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
            &nearest,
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
    nearest: &Nearest,
    out: &mut [f64],
) {
    let m = z.iter().fold(f64::NEG_INFINITY, |top, &v| top.max(v));
    let nan = z.iter().any(|v| v.is_nan());
    if nan || m.is_infinite() || !g.is_finite() {
        return smoothed_special(z, (m, nan), masses, (g, count), nearest, out);
    }
    // A zero `g` times each slope's sign: the slopes for one, then times it.
    let factor = if g == 0.0 { 1.0 } else { g };
    smoothed_row(z, m, masses, (factor, count), scratch, nearest, out);
    if g == 0.0 {
        out.iter_mut()
            .for_each(|slope| *slope = times_zero(*slope, g));
    }
}

/// [`smoothed`] in float64, each value rounded by `rounding`; a zero `g`
/// times each slope's sign, a zero slope's `+0`.
fn smoothed_wide(
    z: &[f64],
    target: usize,
    (g, count): (f64, (f64, f64)),
    smoothing: &Smoothing,
    scratch: (&mut Vec<(f64, f64)>, &mut Vec<Pair>, &mut Vec<usize>),
    nearest: &Nearest,
    out: &mut [f64],
) {
    if target >= z.len() {
        out.fill(0.0 * g);
        return;
    }
    let masses = Indexed(smoothing, target);
    masses_wide(z, &masses, (g, count), scratch, nearest, out);
}

/// [`smoothed_wide`] for a finite row, its largest logit `m`, beside a finite
/// `g` that is not zero.
fn smoothed_row(
    z: &[f64],
    m: f64,
    masses: &impl Masses,
    (g, (count, under)): (f64, (f64, f64)),
    (d, e, pending): (&mut Vec<(f64, f64)>, &mut Vec<Pair>, &mut Vec<usize>),
    nearest: &Nearest,
    out: &mut [f64],
) {
    let k = z.len();
    let inverse = 1.0 / count;
    differences(z, m, d);
    let (whole, whole_bound) = masses.whole();
    let tau = |c: usize| masses.tau(c);
    pending.clear();
    match nearest.plain {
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
    let far = exponentials(d, e);
    let total = ExpSum::of(e, far);
    let (reciprocal, _) = total.inverse::<false>();
    let relative = total.relative_of_share();
    let open = std::mem::take(pending);
    for c in open {
        let (tau, tau_bound) = tau(c);
        let share = e[c].mul::<false>(reciprocal);
        let product = whole.mul::<false>(share);
        let slope = product.add(tau.neg());
        // The share within `relative` of itself, or for a far term no more
        // than what that leaves out; the factors' own bounds; and the product's
        // and the difference's roundings.
        let gap = if d[c].0 >= FAR || d[c].0 == f64::NEG_INFINITY {
            0.0
        } else {
            left_out(1)
        };
        let bound = product.0.abs() * (relative + 2f64.powi(-98))
            + (whole.0.abs() + whole_bound) * gap
            + whole_bound * (share.0.abs() + gap)
            + tau_bound
            + (tau.0.abs() + slope.0.abs()) * 2f64.powi(-100);
        match (nearest.carried)(slope, bound, (g, 0.0), (count, under), inverse) {
            Some(value) => out[c] = value,
            None => pending.push(c),
        }
    }
    if !pending.is_empty() {
        // `(C A e_c - C τ_c S) g / (C S n)`.
        let kept: Vec<usize> = (0..k).filter(|&c| d[c].0 != f64::NEG_INFINITY).collect();
        let whole: Factor = (masses.whole_products().into_iter())
            .map(|(a, b, place)| ([a, b, g], place))
            .collect();
        let line = |c: usize| {
            let own = masses.target_products(c).map(|(a, b)| ([-a, b, g], 0));
            [whole.clone(), own.to_vec()]
        };
        let over = [count, under].map(|part| ([masses.classes(), part, 1.0, 1.0], 0));
        linear_in_shares(
            (d, &kept),
            pending,
            &line,
            (&Total::of_scaled(&over), 0.0 * g),
            nearest.quotient,
            &mut |c, value| out[c] = value,
        );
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
    nearest: &Nearest,
    out: &mut [f64],
) {
    let infinities = z.iter().filter(|&&v| v == f64::INFINITY).count();
    let rounded = |products: &[(f64, f64, i32)]| {
        let float = |&(a, b, place): &(f64, f64, i32)| a * super::carried::scaled(b, place);
        products.iter().map(float).sum::<f64>() / masses.classes()
    };
    let whole = masses.whole_products();
    for (c, cell) in out.iter_mut().enumerate() {
        let target = masses.target_products(c).map(|(a, b)| (a, b, 0));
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
                parts.extend(whole.iter().map(|&(a, b, at)| ([a, b, g, 1.0], at)));
            }
            parts.extend(target.iter().map(|&(a, b, at)| ([-a, b, g, k], at)));
            let numerator = Total::of_scaled(&parts);
            *cell = if numerator.positive == numerator.negative {
                0.0 * g
            } else {
                let classes = masses.classes();
                let divisor = [([k, classes, count, 1.0], 0), ([k, classes, under, 1.0], 0)];
                (nearest.quotient)(numerator, Total::of_scaled(&divisor))
            };
            continue;
        };
        *cell = (nearest.narrow)(value);
    }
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
        let within = (factor.0 * inverse).is_finite();
        return within.then(|| T::narrow(0.0 * factor.0 * inverse));
    }
    let (share, power) = scaled_exp((-high, -low));
    let quotient = share.mul::<false>(reciprocal);
    let bound = quotient.0.abs() * 3.0 * relative;
    let total = carried_total::<false>(quotient, bound, factor, count, inverse)?;
    beneath_total::<T>(total, -power)
}

/// The target's slope, `-R g w / (S count)`, where the target is the largest
/// and the others' sum `R` may lie wholly past `FAR`: `R` at `2^SCALE` times
/// itself with every term ([`scaled_rest`]),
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
    let rest = scaled_rest(d, t);
    let (rest, slack) = (rest.sum, rest.bound());
    if rest.0 == 0.0 {
        // `R` below `2^-SCALE slack`, beside a factor that leaves it below
        // half the least subnormal.
        let lifted = factor.0.abs() * inverse.abs() * slack < 2f64.powi(-80);
        return lifted.then(|| T::narrow(-(0.0 * factor.0 * inverse)));
    }
    let quotient = rest.neg().mul::<false>(reciprocal);
    let bound = quotient.0.abs() * relative + slack * reciprocal.0.abs() * 1.01;
    let total = carried_total::<false>(quotient, bound, factor, count, inverse)?;
    beneath_total::<T>(total, -SCALE)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A smoothed score's sign is that of its exact value, where rounding would
    /// have it zero or its multiples lie past float64's range, and an infinite
    /// score's is an infinity.
    #[test]
    fn a_smoothed_score_has_the_sign_of_its_exact_value() {
        // `3 · 0.75 t + 0.25`, zero for no float, and `4 · 0.5 t + 0.5`.
        let ninth: f64 = -1.0 / 9.0;
        assert_eq!(smoothed_sign(ninth, 3.0, 0.25), 1.0);
        assert_eq!(smoothed_sign(ninth.next_down(), 3.0, 0.25), -1.0);
        assert_eq!(smoothed_sign(-0.25, 4.0, 0.5), 0.0);
        assert_eq!(smoothed_sign(-f64::MAX, 3.0, 0.1), -1.0);
        assert_eq!(smoothed_sign(f64::MAX, 3.0, 0.1), 1.0);
        assert_eq!(
            smoothed_sign(f64::NEG_INFINITY, 3.0, 0.1),
            f64::NEG_INFINITY
        );
        assert!(smoothed_sign(f64::INFINITY, 3.0, 1.0).is_nan());
        assert_eq!(smoothed_sign(-f64::MAX, 3.0, 1.0), 1.0);
    }

    /// The masses' sum holds where it lies past float64's range, and leaves no
    /// pair to settle a slope by.
    #[test]
    fn scores_whose_sum_is_past_every_float_keep_it() {
        let scores = [f64::MAX, f64::MAX, 0.5];
        let masses = Scored::new(&scores, 0.25);
        assert!(!masses.whole().0.0.is_finite());
        let total = |products: &[(f64, f64, i32)]| {
            let terms: Vec<_> = (products.iter())
                .map(|&(a, b, place)| ([a, b, 1.0, 1.0], place))
                .collect();
            Total::of_scaled(&terms)
        };
        // `C A` less `C τ` of every class.
        let mut rest = masses.whole_products();
        for c in 0..scores.len() {
            rest.extend(masses.target_products(c).map(|(a, b)| (-a, b, 0)));
        }
        assert_eq!(total(&rest).below_zero(), None);
    }
}
