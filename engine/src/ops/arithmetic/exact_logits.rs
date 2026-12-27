// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Binary cross entropy from logits: its loss and gradients, rounded once.
//!
//! Each term of the loss was formed in float64 and rounded, and a sum or a
//! mean was of the terms so rounded: a fifth of the float64 terms were not
//! the float nearest the exact one, and more with a weight. Each term, and
//! each sum and mean, is now the float nearest its exact value -- see
//! [`logit_losses`].
//!
//! A term `(1 - t) x + (1 + (w - 1) t) softplus(-x)` of
//! `binary_cross_entropy_with_logits`, `w` the positive class's weight, has
//! the slope `(1 - t) s(x) - w t s(-x)` in its logit and
//! `-x + (w - 1) softplus(-x)` in its target. The first was formed in float64
//! and rounded twice more, over the count and times the incoming gradient: up
//! to 3 ulps out in float64, and hundreds where its terms all but cancel, as
//! at a soft label's own logit rounded. The second was formed in the logits'
//! dtype with a rounded `1 / n`: up to 37 ulps out with a weight, and about
//! its zero, where its terms cancel, nothing of it left.
//!
//! With `u = e^-|x|` the logit's slope is `(1 - t - w t u) / (1 + u)` for a
//! logit of zero or more and `((1 - t) u - w t) / (1 + u)` below, and the
//! target's `-x + (w - 1) log1p(u)`, or `-w x + (w - 1) log1p(u)` below: each
//! a pair of floats within 2^-97 of the sizes of its terms, its product with
//! the incoming gradient and quotient by the count carried with a bound.
//! Where that does not settle the answer, or a part leaves float64's range,
//! the quotient is taken in whole numbers from `u`, or its `log1p`, in limbs
//! of 64 bits: with what they may lack taken off and put on, and in more limbs
//! until both ends round alike.

use super::bce::scaled;
use super::carried::{divided, in_range, rounded, times};
use super::levels::{Put, decays, gathered, settled_total};
use super::losses::{Term, settled_losses};
use super::nearest::{Quotient, rounding};
use super::wide::{Wide, exp_wide, log1p_wide, quotient, settled};
use super::{
    Carried, Element, Output, binary_exponent, fold, power_of_two, product_error, two_sum,
};
use crate::ops::arithmetic::extended::{
    Pair, Pairs, WIDTH, error_of, exp_lanes, exp_pair, ln_1p_lanes, ln_1p_pair,
};
use std::mem::MaybeUninit;
use std::ops::Range;

/// Up to this size of a logit `u` is above 2^-866, and its pair within 2^-98
/// of it; past it, `u` is below 2^-865.
const FAR: f64 = 600.0;

/// Past this size of a logit `u` is below 2^-4299: see
/// [`exact_logit_slope`].
const BEYOND: f64 = 2980.0;

/// The operands of a run of terms: logits, targets, the positive weights
/// where there are any, the upstream gradients, one for all or one a term,
/// and the terms' own weights where there are any, likewise.
type Operands<'a, T> = (
    &'a [T],
    &'a [T],
    Option<&'a [T]>,
    &'a [f64],
    Option<&'a [f64]>,
);

/// Each term's slope in its logit, or with `of_target` in its target, times
/// `g / count`, `g` one incoming gradient for every term or each term's own:
/// the value of `T` nearest it, wherever 65 limbs of `u` settle which that is,
/// as they have for every input tried, and always where the slope is a ratio
/// of whole numbers -- at a zero logit, without a weight in the target, and
/// where `1 + (w - 1) t` is zero. Where an operand is NaN, or the target or
/// the weight is infinite, it is the formula's; an infinite logit's is the
/// limit's, and a zero or infinite `g` gives a zero or an infinity signed as
/// it and the slope sign it, NaN for an infinite one and a slope of zero.
///
/// With `weights`, one a term or one for every term, each slope is the
/// weighted term's: `g` is the incoming gradient times the weight, an exact
/// pair, and in whole numbers each product is taken with each of its parts.
/// Below 2^-960 that product's error may lie past the least subnormal, and
/// the product of two floats may lie past the greatest: there the gradient is
/// taken at the power of two that brings the product near 2^-900 or 2^900,
/// the divisor at the same power, and the slope in whole numbers.
pub(crate) fn logit_slopes<T: Element + Output>(
    (x, t, w): (&[T], &[T], Option<&[T]>),
    (upstream, weights): (&[f64], Option<&[f64]>),
    count: f64,
    of_target: bool,
) -> Vec<T> {
    let fma = super::splits_fused();
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
            let end = start + part.len();
            let operands = (
                &x[start..end],
                &t[start..end],
                w.map(|w| &w[start..end]),
                spanned(upstream, start..end),
                weights.map(|v| spanned(v, start..end)),
            );
            // Float32 settles in plain float64 and seldom reaches the pairs.
            if fma && !T::PLAIN {
                // SAFETY: where `fma` the CPU has avx2 and fma, or the target a
                // fused multiply-add of its own.
                #[allow(unused_unsafe)]
                return unsafe { run_fma(operands, (count, of_target), part) };
            }
            run::<T, false>(operands, (count, of_target), part);
        });
    };
    // SAFETY: the chunks cover the output, and a run writes each element.
    unsafe { crate::ops::map::build_vec(x.len(), fill) }
}

/// The values of a run, `span`, of one value for all or one a term.
fn spanned(values: &[f64], span: Range<usize>) -> &[f64] {
    if values.len() == 1 {
        values
    } else {
        &values[span]
    }
}

/// [`run`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn run_fma<T: Element + Output>(
    operands: Operands<'_, T>,
    how: (f64, bool),
    out: &mut [MaybeUninit<T>],
) {
    run::<T, true>(operands, how, out);
}

/// A run of slopes: for float64 with fused multiply-adds, side by side in
/// blocks of [`WIDTH`], each pair's exponential a chain of some two hundred
/// operations, which they run together, to the same bits.
#[inline(always)]
fn run<T: Element + Output, const FMA: bool>(
    (x, t, w, upstream, weights): Operands<'_, T>,
    (count, of_target): (f64, bool),
    out: &mut [MaybeUninit<T>],
) {
    let how = (count, 1.0 / count);
    let at = |i: usize| {
        let weight = w.map_or(1.0, |w| w[i].wide());
        let g = upstream[if upstream.len() == 1 { 0 } else { i }];
        // The incoming gradient times the term's own weight, exactly, at
        // `2^shift` times itself.
        let (g, shift) = match weights {
            None => (Pair(g, 0.0), 0),
            Some(v) => {
                let v = v[if v.len() == 1 { 0 } else { i }];
                let size = (g * v).abs();
                let shift = if !(g != 0.0 && v != 0.0 && g.is_finite() && v.is_finite()) {
                    0
                } else if size < 2f64.powi(-960) {
                    -900 - binary_exponent(g) - binary_exponent(v)
                } else if size.is_infinite() {
                    900 - binary_exponent(g) - binary_exponent(v)
                } else {
                    0
                };
                let g = g * power_of_two(shift / 2) * power_of_two(shift - shift / 2);
                let product = g * v;
                (Pair(product, g.mul_add(v, -product)), shift)
            }
        };
        (x[i].wide(), t[i].wide(), weight, g, shift)
    };
    let each = |i: usize| {
        let (x, t, w, g, shift) = at(i);
        if shift != 0 {
            return shifted::<T>((x, t, w), g, (count, shift), of_target);
        }
        if of_target {
            target_slope::<T, FMA>(x, w, g, how, || target_pair::<FMA>(x, w))
        } else {
            logit_slope::<T, FMA>(x, t, w, g, how, || logit_pair::<FMA>(x, t, w))
        }
    };
    if T::PLAIN || !FMA {
        for (i, cell) in out.iter_mut().enumerate() {
            cell.write(each(i));
        }
        return;
    }
    let whole = out.len() / WIDTH * WIDTH;
    let (blocks, rest) = out.split_at_mut(whole);
    for (k, block) in blocks.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let operands: [(f64, f64, f64, Pair, i32); WIDTH] =
            std::array::from_fn(|lane| at(WIDTH * k + lane));
        let lanes = operands.map(|(x, t, w, g, _)| (x, t, w, g.0));
        let pairs = if of_target {
            target_lanes::<FMA>(lanes)
        } else {
            logit_lanes::<FMA>(lanes)
        };
        for ((cell, (x, t, w, g, shift)), pair) in block.iter_mut().zip(operands).zip(pairs) {
            cell.write(if shift != 0 {
                shifted::<T>((x, t, w), g, (count, shift), of_target)
            } else if of_target {
                target_slope::<T, FMA>(x, w, g, how, || pair)
            } else {
                logit_slope::<T, FMA>(x, t, w, g, how, || pair)
            });
        }
    }
    for (k, cell) in rest.iter_mut().enumerate() {
        cell.write(each(whole + k));
    }
}

/// [`logit_slope`], or with `of_target` [`target_slope`], for `g` the
/// incoming gradient times the term's weight at `2^shift` times itself: in
/// whole numbers over `count` times `2^shift`, and where an operand is not
/// finite the formula's infinity or NaN -- at an infinite logit the target's
/// limit, `-x` or `-w x` -- which only `g`'s sign moves.
#[cold]
#[inline(never)]
fn shifted<T: Output>(
    (x, t, w): (f64, f64, f64),
    g: Pair,
    (count, shift): (f64, i32),
    of_target: bool,
) -> T {
    let open = if of_target {
        w.is_finite() && x.is_finite()
    } else {
        t.is_finite() && w.is_finite() && !x.is_nan()
    };
    if open {
        return T::narrow(if of_target {
            exact_target_slope(x, w, g, (count, shift), rounding::<T>())
        } else {
            exact_logit_slope(x, t, w, g, (count, shift), rounding::<T>())
        });
    }
    let slope = if !of_target {
        logit_formula(x, t, w).0
    } else if x.is_infinite() && w.is_finite() {
        let lead = if x > 0.0 { 1.0 } else { w };
        if lead == 0.0 { -0.0 } else { -lead * x }
    } else {
        target_formula(x, w).0
    };
    T::narrow(slope * g.0 / count)
}

/// The logit's slope in float64, and the size of its terms: within 2^-50 of
/// them where they stay in range.
#[inline(always)]
fn logit_formula(x: f64, t: f64, w: f64) -> (f64, f64) {
    let (a, b, u) = (1.0 - t, w * t, (-x.abs()).exp());
    let (first, second) = if x >= 0.0 { (a, b * u) } else { (a * u, b) };
    let divisor = 1.0 + u;
    (
        (first - second) / divisor,
        (first.abs() + second.abs()) / divisor,
    )
}

/// One slope in the logit, `pair` its [`logit_pair`]: see [`logit_slopes`].
#[inline(always)]
fn logit_slope<T: Output, const FMA: bool>(
    x: f64,
    t: f64,
    w: f64,
    g: Pair,
    (count, inverse): (f64, f64),
    pair: impl FnOnce() -> (Pair, f64),
) -> T {
    let ordinary = t.is_finite() & w.is_finite() & !g.0.is_nan() & !x.is_nan();
    if !ordinary || g.0 == 0.0 || g.0.is_infinite() {
        let (slope, terms) = logit_formula(x, t, w);
        if !ordinary {
            return T::narrow(slope * g.0 / count);
        }
        return signed((slope, terms), g.0, || {
            exact_logit_slope(x, t, w, Pair(1.0, 0.0), (1.0, RAISED), rounding::<f64>())
        });
    }
    let near =
        (x.abs() <= FAR) & ((1.0 - t).abs() <= 2f64.powi(900)) & ((w * t).abs() <= 2f64.powi(900));
    if !near {
        return beyond_logit(x, t, w, g, (count, inverse));
    }
    if T::PLAIN {
        // For float32, plain float64 first: `u` within an ulp or two and a
        // few roundings, with a bound of 2^-48 of the terms.
        let (slope, terms) = logit_formula(x, t, w);
        let value = slope * g.0 * inverse;
        let bound = terms * (g.0 * inverse).abs() * 2f64.powi(-48);
        let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
        if clear & in_range(value) & in_range(terms) {
            return narrow;
        }
    }
    let (slope, terms) = pair();
    in_range(terms)
        .then(|| carried::<T, FMA>(slope, terms * 2f64.powi(-96), g, (count, inverse)))
        .flatten()
        .unwrap_or_else(|| T::narrow(exact_logit_slope(x, t, w, g, (count, 0), rounding::<T>())))
}

/// The logit's slope as a pair, within 2^-97 of the size of its terms,
/// returned beside it: `u` a pair within 2^-98 of itself, `1 - t` and `w t`
/// exact, and their product, difference and quotient as pairs.
#[inline(always)]
fn logit_pair<const FMA: bool>(x: f64, t: f64, w: f64) -> (Pair, f64) {
    let u = exp_pair::<FMA>(Pair(-x.abs(), 0.0));
    let (a, a_low) = two_sum(1.0, -t);
    let b = w * t;
    let (a, b) = (Pair(a, a_low), Pair(b, error_of::<FMA>(w, t, b)));
    let (first, second) = if x >= 0.0 {
        (a, b.mul::<FMA>(u))
    } else {
        (a.mul::<FMA>(u), b)
    };
    let divisor = Pair(1.0, 0.0).add(u);
    let slope = first.add(second.neg()).div::<FMA>(divisor);
    (slope, (first.0.abs() + second.0.abs()) / divisor.0)
}

/// [`logit_pair`] on each of [`WIDTH`] lanes' logits, targets and weights,
/// to the same bits.
#[inline(always)]
fn logit_lanes<const FMA: bool>(operands: [(f64, f64, f64, f64); WIDTH]) -> [(Pair, f64); WIDTH] {
    let u = exp_lanes::<FMA>(Pairs::of(|lane| Pair(-operands[lane].0.abs(), 0.0)));
    let a = Pairs::of(|lane| {
        let (head, tail) = two_sum(1.0, -operands[lane].1);
        Pair(head, tail)
    });
    let b = Pairs::of(|lane| {
        let (_, t, w, _) = operands[lane];
        let b = w * t;
        Pair(b, error_of::<FMA>(w, t, b))
    });
    let (au, bu) = (a.mul::<FMA>(u), b.mul::<FMA>(u));
    let above = operands.map(|(x, ..)| x >= 0.0);
    let pick = |yes: Pairs, no: Pairs| {
        Pairs::of(|lane| {
            if above[lane] {
                yes.lane(lane)
            } else {
                no.lane(lane)
            }
        })
    };
    let (first, second) = (pick(a, au), pick(bu, b));
    let divisor = Pairs::of(|_| Pair(1.0, 0.0)).add(u);
    let slope = first.add(second.neg()).div::<FMA>(divisor);
    std::array::from_fn(|lane| {
        let terms = (first.0[lane].abs() + second.0[lane].abs()) / divisor.0[lane];
        (slope.lane(lane), terms)
    })
}

/// The target's slope in float64, and the size of its terms: within 2^-50 of
/// them where they stay in range.
#[inline(always)]
fn target_formula(x: f64, w: f64) -> (f64, f64) {
    let lead = if x >= 0.0 { 1.0 } else { w };
    let (linear, term) = (-lead * x, (w - 1.0) * (-x.abs()).exp().ln_1p());
    (linear + term, linear.abs() + term.abs())
}

/// One slope in the target, `pair` its [`target_pair`]: see
/// [`logit_slopes`].
#[inline(always)]
fn target_slope<T: Output, const FMA: bool>(
    x: f64,
    w: f64,
    g: Pair,
    (count, inverse): (f64, f64),
    pair: impl FnOnce() -> (Pair, f64),
) -> T {
    let ordinary = w.is_finite() & !g.0.is_nan() & x.is_finite();
    if !ordinary || g.0 == 0.0 || g.0.is_infinite() {
        if x.is_infinite() & w.is_finite() & !g.0.is_nan() {
            // The limit, `-x` or `-w x`; below zero without a weight, `-0`.
            let lead = if x > 0.0 { 1.0 } else { w };
            let slope = if lead == 0.0 { -0.0 } else { -lead * x };
            return T::narrow(slope * g.0 / count);
        }
        let (slope, terms) = target_formula(x, w);
        if !ordinary {
            return T::narrow(slope * g.0 / count);
        }
        return signed((slope, terms), g.0, || {
            exact_target_slope(x, w, Pair(1.0, 0.0), (1.0, RAISED), rounding::<f64>())
        });
    }
    let near = (x.abs() <= FAR) & (w.abs() <= 2f64.powi(890));
    if !near {
        return beyond_target(x, w, g, (count, inverse));
    }
    if T::PLAIN {
        // For float32, plain float64 first: `u` and its `log1p` within an
        // ulp or two and a few roundings, with a bound of 2^-48 of the terms.
        let (slope, terms) = target_formula(x, w);
        let value = slope * g.0 * inverse;
        let bound = terms * (g.0 * inverse).abs() * 2f64.powi(-48);
        let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
        if clear & in_range(value) & in_range(terms) {
            return narrow;
        }
    }
    let (slope, terms) = pair();
    in_range(terms)
        .then(|| carried::<T, FMA>(slope, terms * 2f64.powi(-96), g, (count, inverse)))
        .flatten()
        .unwrap_or_else(|| T::narrow(exact_target_slope(x, w, g, (count, 0), rounding::<T>())))
}

/// The target's slope as a pair, within 2^-97 of the size of its terms,
/// returned beside it: `-x` or `-w x` and `w - 1` exact, `log1p(u)` within
/// 2^-98, and their product and sum as pairs.
#[inline(always)]
fn target_pair<const FMA: bool>(x: f64, w: f64) -> (Pair, f64) {
    let tail = ln_1p_pair::<FMA>(exp_pair::<FMA>(Pair(-x.abs(), 0.0)));
    let (spare, spare_low) = two_sum(w, -1.0);
    let term = Pair(spare, spare_low).mul::<FMA>(tail);
    let lead = if x >= 0.0 { 1.0 } else { w };
    let product = lead * x;
    let linear = Pair(-product, -error_of::<FMA>(lead, x, product));
    (linear.add(term), linear.0.abs() + term.0.abs())
}

/// [`target_pair`] on each of [`WIDTH`] lanes' logits and weights, to the
/// same bits.
#[inline(always)]
fn target_lanes<const FMA: bool>(operands: [(f64, f64, f64, f64); WIDTH]) -> [(Pair, f64); WIDTH] {
    let u = exp_lanes::<FMA>(Pairs::of(|lane| Pair(-operands[lane].0.abs(), 0.0)));
    let tail = ln_1p_lanes::<FMA>(u);
    let spare = Pairs::of(|lane| {
        let (head, low) = two_sum(operands[lane].2, -1.0);
        Pair(head, low)
    });
    let term = spare.mul::<FMA>(tail);
    std::array::from_fn(|lane| {
        let (x, _, w, _) = operands[lane];
        let lead = if x >= 0.0 { 1.0 } else { w };
        let product = lead * x;
        let linear = Pair(-product, -error_of::<FMA>(lead, x, product));
        let term = term.lane(lane);
        (linear.add(term), linear.0.abs() + term.0.abs())
    })
}

/// A power of two under a divisor at which no slope of finite operands that
/// is not zero is rounded to one: each is a sum of whole multiples of the
/// least product of three floats and `2^-4300`.
const RAISED: i32 = -8000;

/// A zero or infinite `g` times the slope: signed as `g` and the slope sign
/// it, the slope's sign taken from `exact`, the slope over `2^RAISED`, where
/// the float64 one lies within its roundings of zero, or past the range. An
/// exact zero slope is positive beside a zero, and makes NaN of an infinity.
#[cold]
#[inline(never)]
fn signed<T: Output>((slope, terms): (f64, f64), g: f64, exact: impl FnOnce() -> f64) -> T {
    let clear = (slope.abs() > terms * 2f64.powi(-48)) & in_range(terms) & in_range(slope);
    let slope = if clear { slope } else { exact() };
    let sign = if slope == 0.0 && g.is_infinite() {
        0.0
    } else {
        slope.signum()
    };
    T::narrow(sign * g)
}

/// A slope's pair, within `bound` of it, times the pair `g` and over the
/// count: the value of `T` nearest it where the bound settles which that is.
#[inline(always)]
fn carried<T: Output, const FMA: bool>(
    slope: Pair,
    bound: f64,
    g: Pair,
    (count, inverse): (f64, f64),
) -> Option<T> {
    let product = slope.0 * g.0;
    let total = Carried {
        sum: product,
        error: error_of::<FMA>(slope.0, g.0, product) + slope.1 * g.0 + slope.0 * g.1,
        // The bound, and the trailing products' roundings and the one left
        // out, `slope.1 g.1`.
        slack: bound * g.0.abs() * (1.0 + 2f64.powi(-50)) + product.abs() * 2f64.powi(-103),
    };
    let fine = in_range(product) & (g.0.abs() < 2f64.powi(990)) & (slope.0.abs() < 2f64.powi(990));
    fine.then(|| divided::<FMA>(total, (count, inverse)))
        .flatten()
        .and_then(rounded::<T>)
}

/// Whether `size / count` lies below a quarter of `T`'s least subnormal,
/// where every value rounds to a zero.
fn vanishes<T: Output>(size: f64, count: f64) -> bool {
    size * 2f64.powi(200) < count * 2f64.powi(T::LEAST - 2 + 200)
}

/// [`logit_slope`] past [`FAR`] or float64's range. For a finite logit past
/// `FAR`, `u` is below 2^-865, and the slope is its limit -- `1 - t` above
/// zero and `-w t` below -- less `c u / (1 + u)` above and plus it below,
/// `c = 1 - t + w t`: the limit with that as a bound, or where the limit is
/// zero, a zero where the bound is below what rounds to one. Otherwise, and
/// where that does not settle, in whole numbers.
#[cold]
#[inline(never)]
fn beyond_logit<T: Output>(x: f64, t: f64, w: f64, g: Pair, how: (f64, f64)) -> T {
    if x.is_finite() && x.abs() > FAR {
        let reach = ((1.0 - t).abs() + (w * t).abs()) * 2f64.powi(-864);
        let limit = if x >= 0.0 {
            (t != 1.0).then(|| two_sum(1.0, -t))
        } else {
            let b = w * t;
            (w != 0.0 && t != 0.0).then(|| (-b, -product_error(w, t, b)))
        };
        match limit {
            Some((lead, low)) => {
                let value = in_range(lead)
                    .then(|| carried::<T, false>(Pair(lead, low), reach, g, how))
                    .flatten();
                if let Some(value) = value {
                    return value;
                }
            }
            None if vanishes::<T>(reach * g.0.abs(), how.0) => {
                // All of the slope is `c u` against it: `-w u` above zero,
                // `t` being one, and `(1 - t) u` below, `w t` being zero.
                let part = if x >= 0.0 { -w } else { 1.0 - t };
                let part = if part == 0.0 { 0.0 } else { part.signum() };
                return T::narrow(0.0f64.copysign(part) * g.0);
            }
            None => {}
        }
    }
    T::narrow(exact_logit_slope(x, t, w, g, (how.0, 0), rounding::<T>()))
}

/// [`target_slope`] past [`FAR`] or float64's range. For a logit past `FAR`,
/// `u` is below 2^-865, and the slope is `-x`, or `-w x` below zero, and
/// `(w - 1) log1p(u)`, at most `|w - 1| 2^-865` in size: the first with that
/// as a bound, or where the first is zero, a zero where the bound is below
/// what rounds to one. Otherwise, and where that does not settle, in whole
/// numbers.
#[cold]
#[inline(never)]
fn beyond_target<T: Output>(x: f64, w: f64, g: Pair, how: (f64, f64)) -> T {
    if x.abs() > FAR {
        let reach = (w - 1.0).abs() * 2f64.powi(-864);
        let lead = if x >= 0.0 { 1.0 } else { w };
        if lead != 0.0 {
            let product = lead * x;
            let linear = Pair(-product, -product_error(lead, x, product));
            let value = in_range(product)
                .then(|| carried::<T, false>(linear, reach, g, how))
                .flatten();
            if let Some(value) = value {
                return value;
            }
        } else if vanishes::<T>(reach * g.0.abs(), how.0) {
            // All of the slope is `-log1p(u)`.
            return T::narrow(-0.0 * g.0);
        }
    }
    T::narrow(exact_target_slope(x, w, g, (how.0, 0), rounding::<T>()))
}

/// [`logit_slope`] in whole numbers: `(1 - t - w t u) g` or
/// `((1 - t) u - w t) g` over `(1 + u) n`. `u` is exact at a zero or an
/// infinite logit; past [`BEYOND`] it is below 2^-4299 and `2^-4300` stands
/// in for it: either is below 2^-4250 of the size of the slope's terms over
/// their finest place, so that both move the quotient the same way, and less
/// far than a tie of the rest lies from any other value.
#[cold]
#[inline(never)]
fn exact_logit_slope(
    x: f64,
    t: f64,
    w: f64,
    g: Pair,
    (count, shift): (f64, i32),
    round: Quotient,
) -> f64 {
    let at = |parts: &[(f64, i32)]| {
        let mut numerator = Vec::with_capacity(4 * parts.len() + 4);
        for g in [g.0, g.1].into_iter().filter(|&g| g != 0.0) {
            if x >= 0.0 {
                numerator.extend([([1.0, g, 1.0, 1.0], 0), ([-t, g, 1.0, 1.0], 0)]);
                numerator.extend(parts.iter().map(|&(part, power)| ([-w, t, part, g], power)));
            } else {
                numerator.push(([-w, t, g, 1.0], 0));
                for &(part, power) in parts {
                    numerator.extend([([1.0, part, g, 1.0], power), ([-t, part, g, 1.0], power)]);
                }
            }
        }
        let mut divisor = vec![([count, 1.0, 1.0, 1.0], shift)];
        divisor.extend(
            parts
                .iter()
                .map(|&(part, power)| ([count, part, 1.0, 1.0], power + shift)),
        );
        quotient(&numerator, &divisor, g.0, round)
    };
    let size = x.abs();
    if size == f64::INFINITY {
        return at(&[]);
    }
    if size == 0.0 {
        return at(&[(1.0, 0)]);
    }
    if size > BEYOND {
        return at(&[(1.0, -4300)]);
    }
    settled(&|l| exp_wide((size, 0.0), l), &at)
}

/// [`target_slope`] in whole numbers: `(-x + (w - 1) log1p(u)) g`, or with
/// `-w x` below zero, over `n`; past [`BEYOND`] `2^-4300` stands in for
/// `log1p(u)`, below `u`, as for [`exact_logit_slope`]'s `u`.
#[cold]
#[inline(never)]
fn exact_target_slope(x: f64, w: f64, g: Pair, (count, shift): (f64, i32), round: Quotient) -> f64 {
    let (spare, spare_low) = two_sum(w, -1.0);
    let lead = if x >= 0.0 { 1.0 } else { w };
    let at = |parts: &[(f64, i32)]| {
        let mut numerator = Vec::with_capacity(4 * parts.len() + 2);
        for g in [g.0, g.1].into_iter().filter(|&g| g != 0.0) {
            numerator.push(([-lead, x, g, 1.0], 0));
            for &(part, power) in parts {
                numerator.extend([
                    ([spare, part, g, 1.0], power),
                    ([spare_low, part, g, 1.0], power),
                ]);
            }
        }
        quotient(&numerator, &[([count, 1.0, 1.0, 1.0], shift)], g.0, round)
    };
    let size = x.abs();
    if spare == 0.0 {
        return at(&[]);
    }
    if size > BEYOND {
        return at(&[(1.0, -4300)]);
    }
    settled(
        &|l| {
            let u = if size == 0.0 {
                Wide::of(1.0)
            } else {
                exp_wide((size, 0.0), l + 1)
            };
            log1p_wide(&u, l)
        },
        &at,
    )
}

/// `binary_cross_entropy_with_logits`'s loss for logits `x`, targets `t` and
/// positive weights `w`, one each where there are none: each term
/// `k |x| + c log1p(u)`, `u = e^-|x|`, `k = 1 - t` for a logit of zero or
/// more and `w t` below, and `c = 1 - t + w t`, or with a divisor their
/// total over it -- one for a sum, the count of terms for a mean -- as
/// [`settled_losses`] rounds them.
///
/// For a target from 0 to 1 and a weight not negative neither part is
/// negative, so nothing cancels: `k` is an exact pair and `c` the sum of
/// two, `log1p(u)` a pair within 2^-94 of itself -- past [`FAR`] only its
/// bound -- and the products are carried with their bounds. Float32 tries
/// plain float64 first, within 2^-48 of the sizes of the parts. Where the
/// bound does not settle the value it is taken in whole numbers. `c` is one
/// where the weight is, whatever the target; where an operand is not finite
/// the term is the formula's: NaN for a NaN, and at an infinite logit
/// `k |x|`, nothing where `k` is.
///
/// With `scale`, `(v, per)`, each term is `v` times it over `per`: `v` one
/// weight a term, or one for every term -- the weighted loss with `per` one,
/// and with `v` an incoming gradient and `per` the count, a weight's
/// gradient. The weighted pair is the term's times `v`, split exactly, and in
/// whole numbers `v` is a factor of every product. A weight that is not
/// finite gives the formula's term times it.
pub(crate) fn logit_losses<T: Element + Output>(
    (x, t, w): (&[T], &[T], Option<&[T]>),
    scale: Option<(&[f64], f64)>,
    divisor: Option<f64>,
) -> Vec<T> {
    let fma = super::splits_fused();
    let at = |i: usize| (x[i].wide(), t[i].wide(), w.map_or(1.0, |w| w[i].wide()));
    let (weights, per) = scale.unwrap_or((&[1.0], 1.0));
    let weight = |i: usize| weights[if weights.len() == 1 { 0 } else { i }];
    let terms = |run: Range<usize>, plain: bool, out: &mut [Term]| {
        if fma && !plain {
            // SAFETY: where `fma` the CPU has avx2 and fma, or the target a
            // fused multiply-add of its own.
            #[allow(unused_unsafe)]
            unsafe {
                pair_terms_fma(run.clone(), &at, out)
            };
        } else {
            for (i, slot) in run.clone().zip(out.iter_mut()) {
                let (x, t, w) = at(i);
                *slot = logit_term(x, t, w, plain, || tail::<false>(x.abs()));
            }
        }
        if scale.is_none() {
            return;
        }
        for (i, slot) in run.zip(out.iter_mut()) {
            let v = weight(i);
            *slot = if v.is_finite() {
                scaled(*slot, v, per)
            } else {
                // The formula's term times a weight that is not finite.
                let (x, t, w) = at(i);
                Term::Outright(plain_logit_loss(x, t, w).0 * v / per)
            };
        }
    };
    let exact = |run: Range<usize>, divisor: f64, quotient: Quotient| {
        let terms: Vec<_> = (run.map(|i| (at(i), weight(i))))
            .map(|((x, t, w), v)| (x, t, w, v))
            .collect();
        exact_logit_losses(&terms, divisor * per, quotient)
    };
    settled_losses(x.len(), &terms, &exact, divisor)
}

/// The terms of a run from pairs, compiled for fused multiply-adds: their
/// tails side by side in blocks of [`WIDTH`], each a chain of some few
/// hundred operations, which they run together, to the same bits.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn pair_terms_fma(run: Range<usize>, at: &dyn Fn(usize) -> (f64, f64, f64), out: &mut [Term]) {
    let (from, whole) = (run.start, run.len() / WIDTH * WIDTH);
    // A tail past `FAR`, or of a logit that is not finite, is not taken.
    let reach = |x: f64| if x.abs() <= FAR { -x.abs() } else { 0.0 };
    for block in (0..whole).step_by(WIDTH) {
        let operands: [(f64, f64, f64); WIDTH] =
            std::array::from_fn(|lane| at(from + block + lane));
        let e = exp_lanes::<true>(Pairs::of(|lane| Pair(reach(operands[lane].0), 0.0)));
        let tails = ln_1p_lanes::<true>(e);
        for (lane, &(x, t, w)) in operands.iter().enumerate() {
            out[block + lane] = logit_term(x, t, w, false, || tails.lane(lane));
        }
    }
    for k in whole..run.len() {
        let (x, t, w) = at(from + k);
        out[k] = logit_term(x, t, w, false, || tail::<true>(x.abs()));
    }
}

/// `log1p(e^-m)` as a pair for `m` from zero to [`FAR`], within 2^-97 of
/// itself: `e^-m` and its `log1p` as pairs.
#[inline(always)]
fn tail<const FMA: bool>(m: f64) -> Pair {
    ln_1p_pair::<FMA>(exp_pair::<FMA>(Pair(-m, 0.0)))
}

/// [`logit_losses`] for float32 without a weight, its plain float64 from
/// the vectorized kernel: a term where the kernel's bound does not settle
/// it, and a total where its terms' bounds do not, as [`logit_losses`]
/// takes them.
pub(crate) fn plain_logit_losses(x: &[f32], t: &[f32], divisor: Option<f64>) -> Vec<f32> {
    const PIECE: usize = 256;
    let kernel = crate::ops::simd::F32Kernel::select();
    // Each piece of a run of terms in plain float64, with its bound.
    let pieces = |run: Range<usize>, each: &mut dyn FnMut(usize, f64, f64)| {
        let (mut values, mut bounds) = ([0.0; PIECE], [0.0; PIECE]);
        for from in run.clone().step_by(PIECE) {
            let to = (from + PIECE).min(run.end);
            let (values, bounds) = (&mut values[..to - from], &mut bounds[..to - from]);
            kernel.bce_with_logits(&x[from..to], &t[from..to], values, bounds);
            for (k, (&value, &bound)) in values.iter().zip(bounds.iter()).enumerate() {
                each(from + k, value, bound);
            }
        }
    };
    let Some(divisor) = divisor else {
        let fill = |out: &mut [MaybeUninit<f32>]| {
            crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
                pieces(start..start + part.len(), &mut |i, value, bound| {
                    let (low, high) = ((value - bound) as f32, (value + bound) as f32);
                    part[i - start].write(if value.is_nan() || low.to_bits() == high.to_bits() {
                        value as f32
                    } else {
                        logit_losses::<f32>((&x[i..=i], &t[i..=i], None), None, None)[0]
                    });
                });
            });
        };
        // SAFETY: the chunks cover the output, and each element is written.
        return unsafe { crate::ops::map::build_vec(x.len(), fill) };
    };
    if divisor == 0.0 {
        return vec![f32::NAN];
    }
    const PER_TASK: usize = 1 << 12;
    // Each block's total, and what its terms that are not finite add to.
    let mut parts = vec![(Carried::default(), 0.0); x.len().div_ceil(PER_TASK)];
    crate::ops::map::par_out_chunks(&mut parts, 1, &|chunk, cell| {
        let (mut total, mut outright) = (Carried::default(), 0.0);
        let run = chunk * PER_TASK..((chunk + 1) * PER_TASK).min(x.len());
        pieces(run, &mut |_, value, bound| {
            if value.is_finite() {
                let part = Carried {
                    sum: value,
                    error: 0.0,
                    slack: bound,
                };
                total = total.merge(part);
            } else {
                outright += value;
            }
        });
        cell[0] = (total, outright);
    });
    let (total, outright) = (parts.into_iter()).fold(
        Default::default(),
        |(total, outright): (Carried, f64), part| (total.merge(part.0), outright + part.1),
    );
    if outright != 0.0 {
        // An infinity or NaN, over the divisor.
        return vec![(outright / divisor) as f32];
    }
    match divided::<false>(total, (divisor, 1.0 / divisor)).and_then(rounded::<f32>) {
        Some(value) => vec![value],
        None => logit_losses::<f32>((x, t, None), None, Some(divisor)),
    }
}

/// The term `k |x| + c log1p(u)` in plain float64, and the size of its
/// parts, against which its roundings are measured -- `c`'s among them,
/// where its two parts cancel. A NaN logit's is NaN whatever the
/// coefficients, and a part whose coefficient is zero is nothing.
#[inline(always)]
fn plain_logit_loss(x: f64, t: f64, w: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, 0.0);
    }
    let magnitude = x.abs();
    let tail = (-magnitude).exp().ln_1p();
    let (keep, weighted) = (1.0 - t, w * t);
    let k = if x >= 0.0 { keep } else { weighted };
    let (c, spread) = if w == 1.0 {
        (1.0, 1.0)
    } else {
        (keep + weighted, keep.abs() + weighted.abs())
    };
    let linear = if k == 0.0 { 0.0 } else { k * magnitude };
    let curved = if c == 0.0 { 0.0 } else { c * tail };
    (linear + curved, linear.abs() + spread * tail)
}

/// One term of [`logit_losses`] as the sum takes it, `tail()` its
/// `log1p(u)` as a pair where the logit is not past [`FAR`].
#[inline(always)]
fn logit_term(x: f64, t: f64, w: f64, plain: bool, tail: impl FnOnce() -> Pair) -> Term {
    if !(x.is_finite() & t.is_finite() & w.is_finite()) {
        // NaN, an infinity or zero.
        return Term::Outright(plain_logit_loss(x, t, w).0);
    }
    if plain {
        let (value, size) = plain_logit_loss(x, t, w);
        return Term::Carried(Carried {
            sum: value,
            error: 0.0,
            // And what an exponential that underflows may lose.
            slack: size * 2f64.powi(-48) + 2f64.powi(-1000),
        });
    }
    let weighted = w * t;
    let large = 2f64.powi(990);
    let split = (w == 0.0) | (t == 0.0) | in_range(weighted);
    if (x.abs() >= large) | (t.abs() >= large) | !split {
        return Term::Exact;
    }
    // `1 - t` and `w t` as exact pairs.
    let (keep, keep_low) = two_sum(1.0, -t);
    let (keep, weighted) = (
        Pair(keep, keep_low),
        Pair(weighted, product_error(w, t, weighted)),
    );
    let magnitude = x.abs();
    let (tail, bound) = if magnitude <= FAR {
        let tail = tail();
        (tail, tail.0 * 2f64.powi(-94))
    } else {
        // Below `u`, which is below 2^-865.
        (Pair(0.0, 0.0), 2f64.powi(-865))
    };
    let k = if x >= 0.0 { keep } else { weighted };
    let Some(mut total) = times(magnitude, k, 0.0) else {
        return Term::Exact;
    };
    let parts = if w == 1.0 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [keep.0, keep.1, weighted.0, weighted.1]
    };
    for part in parts.into_iter().filter(|&part| part != 0.0) {
        let Some(curved) = times(part, tail, part.abs() * bound) else {
            return Term::Exact;
        };
        total = total.merge(curved);
    }
    Term::Carried(total)
}

/// [`logit_losses`]'s total of `terms`, each `(x, t, w, v)`, over `divisor`
/// in whole numbers (see [`settled_total`]): `v k |x|` and `v c` exactly,
/// and `log1p(u)` to as many limbs as it takes. A term at an infinite logit,
/// or of no weight, is nothing: it reaches here only where its `k` is, or
/// its weight.
///
/// The `c` of the terms at one size of logit are added exactly, so that they
/// may cancel ([`gathered`]), and a size far out is taken as [`decays`] does:
/// `c` of either sign, their total keeps its own.
#[cold]
#[inline(never)]
fn exact_logit_losses(terms: &[(f64, f64, f64, f64)], divisor: f64, quotient: Quotient) -> f64 {
    let (mut exact, mut tails) = (Vec::new(), Vec::new());
    for &(x, t, w, v) in terms.iter().filter(|(x, .., v)| x.is_finite() && *v != 0.0) {
        let magnitude = x.abs();
        if x >= 0.0 {
            exact.extend([([magnitude, v, 1.0, 1.0], 0), ([-t, magnitude, v, 1.0], 0)]);
        } else {
            exact.push(([w, t, magnitude, v], 0));
        }
        fold(&mut exact);
        let key = (magnitude, 0.0);
        tails.push((key, ([v, 1.0, 1.0, 1.0], 0)));
        if w != 1.0 {
            tails.push((key, ([-t, v, 1.0, 1.0], 0)));
            tails.push((key, ([w, t, v, 1.0], 0)));
        }
    }
    let tails = gathered(&tails);
    let wides = |l: usize, put: &mut Put<'_>| {
        let depths = tails
            .iter()
            .map(|&((magnitude, _), _)| Some((Wide::of(magnitude), false)));
        let decays = decays(depths.collect(), l + 1);
        for ((_, factors), u) in tails.iter().zip(decays.iter().flatten()) {
            let sizes: Vec<_> = factors.iter().map(|&(part, at)| (part.abs(), at)).collect();
            put(&log1p_wide(u, l), factors, &sizes);
        }
    };
    settled_total(&exact, (&[], &[]), &wides, divisor, quotient)
}
