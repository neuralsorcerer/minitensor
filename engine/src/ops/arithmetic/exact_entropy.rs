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
                if fma && !T::PLAIN {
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
                push(&mut parts, value, spread, [count, 1.0]);
                if under != 0.0 {
                    push(&mut parts, value, spread, [under, 1.0]);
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
        push(&mut parts, value, None, [count, 1.0]);
        if under != 0.0 {
            push(&mut parts, value, None, [under, 1.0]);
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
            [sign * g, w],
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

/// The parts of `value` times both `factors`, and with `spread` what it may
/// lack, `side 2^reach` of it.
fn push(
    parts: &mut Vec<([f64; 4], i32)>,
    value: &Wide,
    spread: Option<(f64, i64)>,
    [factor, other]: [f64; 2],
) {
    parts.extend(
        value
            .parts(1.0, 0)
            .map(|(part, power)| ([part, factor, other, 1.0], power)),
    );
    if let Some((side, reach)) = spread {
        parts.extend(
            value
                .parts(side, reach)
                .map(|(part, power)| ([part, factor, other, 1.0], power)),
        );
    }
}
