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

use super::regression::{divided, in_range, rounded};
use super::wide::{Wide, exp_wide, scaled_exp};
use super::{Carried, Element, Output, Total, two_sum};
use crate::ops::arithmetic::extended::{Pair, Pairs, WIDTH, error_of, exp_lanes, exp_pair};
use std::mem::MaybeUninit;

/// Below this difference from a row's largest logit, its exponential is below
/// 2^-865, and a pair holds it only to its last few bits.
const FAR: f64 = -600.0;

/// Below this difference, the exponential is below 2^-4299: see
/// [`exact_row`].
const BEYOND: f64 = -2980.0;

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
        // sum carried, with a bound of 2^-46. The exponentials are floored at
        // `e^-700`, whose excess, at most `e^-700` a term, is in the bound, and
        // a floored logit's own slope is below `e^-700 g / (n S)`. A value
        // below 2^-160 is a zero of float32, signed as it is.
        plain.clear();
        plain.resize(k, 0.0);
        shifted(z, top, plain);
        for (value, &(_, low)) in plain.iter_mut().zip(d.iter()) {
            *value *= 1.0 + low;
        }
        let floored = d.iter().filter(|&&(high, _)| high < -700.0).count();
        let excess = floored as f64 * 2f64.powi(-1009) * (g * inverse).abs();
        let mut rest = (0.0, 0.0);
        for (j, &v) in plain.iter().enumerate() {
            if Some(j) != t {
                let (sum, error) = two_sum(rest.0, v);
                rest = (sum, rest.1 + error);
            }
        }
        let rest = rest.0 + rest.1;
        let total = rest + t.map_or(0.0, |t| plain[t]);
        let scale = g * inverse / total;
        for (c, cell) in out.iter_mut().enumerate() {
            let target = Some(c) == t;
            if (target && lone) || (!target && absent(c)) {
                cell.write(T::narrow(zero));
                continue;
            }
            let slope = if target { -rest } else { plain[c] };
            let value = slope * scale;
            let bound = value.abs() * 2f64.powi(-46) + excess;
            if !target && d[c].0 < -700.0 {
                if scale.abs() < 2f64.powi(849) {
                    cell.write(T::narrow(zero));
                } else {
                    pending.push(c);
                }
                continue;
            }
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
    for &c in pending.iter() {
        let target = Some(c) == t;
        if (target && lone) || (!target && absent(c)) {
            out[c].write(T::narrow(zero));
            continue;
        }
        if !target && !near(d[c]) {
            cold.push(c);
            continue;
        }
        let share = if target { rest.neg() } else { e[c] };
        let quotient = share.mul::<FMA>(reciprocal);
        let bound = quotient.0.abs() * (relative + reach) + if target { reach } else { 0.0 };
        match carried_by::<T, FMA>(quotient, bound, factor, (count, under), inverse) {
            Some(value) => {
                out[c].write(value);
            }
            None => cold.push(c),
        }
    }
    if !cold.is_empty() {
        exact_row(d, t, (g, w), (count, under), cold, out);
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
/// widened: a carried slope's settling, a quotient of carried totals and
/// one of whole numbers, a float64 narrowed, and for float32 a plain value
/// within a bound; so that what forms the values need not be built for
/// each dtype.
pub(crate) struct Rounding {
    carried: Settle,
    settled: fn(Carried, Carried) -> Option<f64>,
    quotient: fn(Total, Total) -> f64,
    narrow: fn(f64) -> f64,
    plain: Option<fn(f64, f64) -> Option<f64>>,
}

/// [`carried_by`] for one dtype, the value widened.
type Settle = fn(Pair, f64, (f64, f64), (f64, f64), f64) -> Option<f64>;

impl Rounding {
    pub(crate) fn of<T: Output>() -> Self {
        Self {
            carried: |slope, bound, g, count, inverse| {
                carried_by::<T, false>(slope, bound, g, count, inverse).map(T::widen)
            },
            settled: |numerator, divisor| {
                super::quotient_settled::<T>(numerator, divisor).map(T::widen)
            },
            quotient: |numerator, divisor| numerator.quotient::<T>(divisor).widen(),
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
    fn at(self, i: usize) -> f64 {
        match self {
            Self::Single(values) => f64::from(values[i]),
            Self::Double(values) => values[i],
        }
    }
}

/// How [`smoothed_losses`] reduces its rows: not at all, to their sum, or
/// to their sum over the weights' total, the exact sum of a pair.
pub(crate) enum Reduce {
    None,
    Sum,
    Mean((f64, f64)),
}

/// Each row's loss under label smoothing from its log-probabilities' rounded
/// terms `l_c = -log p_c`, `Σ_c τ_c l_c`; for a sum or a mean the rows'
/// sum, over the weights' total for a mean: the value `rounding` rounds it
/// to, nearest it.
///
/// Times `C`, a row's loss is `C (1 - ε) w_t l_t + ε Σ_c w_c l_c`: the
/// target's product and the row's dot, each carried, scaled and added with
/// a bound; and in whole numbers where that cannot say. Beside a term that
/// is not finite, what float64 makes of them. A class the smoothing puts no
/// mass on adds nothing, though its probability is zero, and a row with no
/// target, an ignored one, nothing at all.
pub(crate) fn smoothed_losses(
    log_p: Wides<'_>,
    classes: usize,
    targets: &[usize],
    smoothing: &Smoothing,
    reduce: Reduce,
    rounding: &Rounding,
) -> Vec<f64> {
    // The class weights in the log-probabilities' dtype, which holds them.
    let carried: Vec<Option<Carried>> = match log_p {
        Wides::Single(p) => {
            let weights = smoothing.weights.as_ref();
            let narrow: Option<Vec<f32>> = weights.map(|w| w.iter().map(|&v| v as f32).collect());
            row_totals(p, narrow.as_deref(), classes, targets, smoothing)
        }
        Wides::Double(p) => {
            row_totals(p, smoothing.weights.as_deref(), classes, targets, smoothing)
        }
    };
    let terms = |rows: std::ops::Range<usize>| {
        rows.filter(|&r| targets[r] < classes).flat_map(move |r| {
            (0..classes).flat_map(move |c| {
                let l = -log_p.at(r * classes + c);
                let target = smoothing.target(targets[r], c);
                target
                    .into_iter()
                    .filter(|&(a, b)| a != 0.0 && b != 0.0)
                    .map(move |(a, b)| (a, b, l))
            })
        })
    };
    let classes_f = smoothing.classes;
    let rounded = |rows: std::ops::Range<usize>, (high, low): (f64, f64)| -> f64 {
        let divisor = Carried {
            sum: classes_f * high,
            error: error_of::<false>(classes_f, high, classes_f * high) + classes_f * low,
            slack: (classes_f * low).abs() * 2f64.powi(-52),
        };
        let numerator = rows
            .clone()
            .filter(|&r| targets[r] < classes)
            .try_fold(Carried::default(), |sum, r| {
                carried[r].map(|row| sum.merge(row))
            });
        numerator
            .and_then(|numerator| (rounding.settled)(numerator, divisor))
            .unwrap_or_else(|| {
                if terms(rows.clone()).any(|(_, _, l)| !l.is_finite()) {
                    // Each class's coefficient `C τ_c` first, in float64,
                    // which keeps its sign and whether it is zero, then times
                    // its term: split, an infinite term made `inf - inf`.
                    let total: f64 = rows
                        .clone()
                        .filter(|&r| targets[r] < classes)
                        .flat_map(|r| (0..classes).map(move |c| (r, c)))
                        .map(|(r, c)| {
                            let target = smoothing.target(targets[r], c);
                            let coefficient: f64 = target.iter().map(|&(a, b)| a * b).sum();
                            if coefficient == 0.0 {
                                0.0
                            } else {
                                coefficient * -log_p.at(r * classes + c)
                            }
                        })
                        .sum();
                    return (rounding.narrow)(total / (classes_f * (high + low)));
                }
                let numerator = Total::of_term_iter(terms(rows.clone()));
                let parts = [(classes_f, high, 1.0), (classes_f, low, 1.0)];
                (rounding.quotient)(numerator, Total::of_terms(&parts))
            })
    };
    let rows = targets.len();
    match reduce {
        Reduce::None => (0..rows)
            .map(|r| {
                if targets[r] < classes {
                    rounded(r..r + 1, (1.0, 0.0))
                } else {
                    0.0
                }
            })
            .collect(),
        Reduce::Sum => vec![rounded(0..rows, (1.0, 0.0))],
        Reduce::Mean(total) => vec![rounded(0..rows, total)],
    }
}

/// Each kept row's `C L_i = (C - C ε) w_t l_t + ε Σ_c w_c l_c` carried,
/// `l = -log p`: the dot carried as sums and dots are, the target's product
/// split exactly, each scaled with its rounding in the slack. None where a
/// part is not finite or so near the subnormals that a split may not be
/// exact, which the whole numbers settle.
fn row_totals<T: Element>(
    log_p: &[T],
    weights: Option<&[T]>,
    classes: usize,
    targets: &[usize],
    smoothing: &Smoothing,
) -> Vec<Option<Carried>> {
    targets
        .iter()
        .enumerate()
        .map(|(r, &t)| {
            if t >= classes {
                return Some(Carried::default());
            }
            let row = &log_p[r * classes..(r + 1) * classes];
            let dot = match weights {
                Some(w) => T::carried_dot(row, w).allowing(classes),
                None => super::carried_with(row, false),
            };
            let w = smoothing.weight(t);
            let own = row[t].wide();
            let product = w * own;
            let mine = Carried {
                sum: product,
                error: error_of::<false>(w, own, product),
                slack: 0.0,
            };
            let (count, spread) = (smoothing.classes, smoothing.spread);
            let parts = [
                (mine, count),
                (mine, -spread.0),
                (mine, -spread.1),
                (dot, smoothing.epsilon),
            ];
            let mut total = Carried::default();
            for (part, factor) in parts {
                total = total.merge(scaled(part, factor)?);
            }
            // The log-probabilities' negations.
            Some(Carried {
                sum: -total.sum,
                error: -total.error,
                slack: total.slack,
            })
        })
        .collect()
}

/// `total` times `factor`, the product split exactly and the error's
/// rounding in the slack; none where a part is not finite or so near the
/// subnormals that the split may not be exact.
fn scaled(total: Carried, factor: f64) -> Option<Carried> {
    let sum = total.sum * factor;
    let error = total.error * factor;
    let fine =
        |value: f64| value == 0.0 || (2f64.powi(-900)..=2f64.powi(900)).contains(&value.abs());
    (fine(sum) && fine(error) && total.slack.is_finite()).then(|| Carried {
        sum,
        error: error_of::<false>(total.sum, factor, sum) + error,
        slack: total.slack * factor.abs() + error.abs() * 2f64.powi(-52),
    })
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
    let m = z.iter().fold(f64::NEG_INFINITY, |top, &v| top.max(v));
    let nan = z.iter().any(|v| v.is_nan());
    if nan || m.is_infinite() || !g.is_finite() {
        return smoothed_special(z, target, (m, nan), smoothing, (g, count), rounding, out);
    }
    // A zero `g` times each slope's sign: the slopes for one, then times it.
    let factor = if g == 0.0 { 1.0 } else { g };
    smoothed_row(
        z,
        target,
        m,
        smoothing,
        (factor, count),
        scratch,
        rounding,
        out,
    );
    if g == 0.0 {
        for value in out.iter_mut() {
            *value *= g;
        }
    }
}

/// [`smoothed_wide`] for a finite row, its largest logit `m`, beside a finite
/// `g` that is not zero.
#[allow(clippy::too_many_arguments)]
fn smoothed_row(
    z: &[f64],
    target: usize,
    m: f64,
    smoothing: &Smoothing,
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
    let [(whole, whole_bound), (own, own_bound), _] = smoothing.pairs[target];
    let tau = |c: usize| {
        if c == target {
            (own, own_bound)
        } else {
            smoothing.pairs[c][2]
        }
    };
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
                    + k as f64 * 2f64.powi(-1070) * (whole.0 * scale).abs();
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
        smoothed_exact(
            d,
            target,
            smoothing,
            (g, (count, under)),
            pending,
            rounding,
            out,
        );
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
    t: usize,
    smoothing: &Smoothing,
    (g, (count, under)): (f64, (f64, f64)),
    pending: &[usize],
    rounding: &Rounding,
    out: &mut [f64],
) {
    let mut pending = pending.to_vec();
    let whole = smoothing.whole(t);
    let classes = smoothing.classes;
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
            let target = smoothing.target(t, c);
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
    t: usize,
    (m, nan): (f64, bool),
    smoothing: &Smoothing,
    (g, (count, under)): (f64, (f64, f64)),
    rounding: &Rounding,
    out: &mut [f64],
) {
    let infinities = z.iter().filter(|&&v| v == f64::INFINITY).count();
    let rounded = |products: &[(f64, f64)]| {
        products.iter().map(|&(a, b)| a * b).sum::<f64>() / smoothing.classes
    };
    let whole = smoothing.whole(t);
    for (c, cell) in out.iter_mut().enumerate() {
        let target = smoothing.target(t, c);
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
                let classes = smoothing.classes;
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
    (g, trailing): (f64, f64),
    (count, under): (f64, f64),
    inverse: f64,
) -> Option<T> {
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
        .and_then(rounded::<T>)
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
const LIMBS: [usize; 6] = [3, 5, 9, 17, 33, 65];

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
fn exact_row<T: Output>(
    d: &[(f64, f64)],
    t: Option<usize>,
    (g, w): (f64, f64),
    (count, under): (f64, f64),
    pending: &[usize],
    out: &mut [MaybeUninit<T>],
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
                    T::narrow(0.0 * g * w)
                } else {
                    numerator.quotient::<T>(divisor.clone())
                }
            });
            let settled = ends[0].widen().to_bits() == ends[1].widen().to_bits();
            if settled {
                out[c].write(ends[0]);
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
        out[c].write(if numerator.positive == numerator.negative {
            T::narrow(0.0 * g * w)
        } else {
            numerator.quotient(total.clone())
        });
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
