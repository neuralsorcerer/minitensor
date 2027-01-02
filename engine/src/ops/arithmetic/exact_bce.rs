// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Binary cross entropy's loss and gradients, rounded once.
//!
//! A term was formed in float64 with some five roundings and a sum or a
//! mean of the terms so rounded; here each term, and each total, is the
//! float nearest its exact value -- see [`bce_losses`].
//!
//! A term `-(t log p + (1 - t) log(1 - p))` of `binary_cross_entropy`, each
//! logarithm floored at -100 -- `log p` below `e^-100`, `log(1 - p)` at one --
//! has the slope `(p - t) / (p (1 - p))` in its prediction where neither is
//! floored, `-t / p` or `(1 - t) / (1 - p)` where one is, and `log((1 - p) /
//! p)`, the floors kept, in its target.
//! Each was formed in float64, a few roundings, and then times a rounded
//! `1 / n` and the incoming gradient: up to 2.1 ulps out in float64. Here the
//! prediction's, a ratio of whole numbers, is carried exactly but for the
//! divisor's last roundings, and rounded once -- in whole numbers where the
//! bound does not settle it -- and the target's is a pair of floats, as
//! `log1p((1 - 2p) / p)` near a half, where the two logarithms all but
//! cancel, its product with the incoming gradient and quotient by the count
//! carried with a bound, and taken in whole numbers, the logarithms to as many
//! limbs as they take, where the bound does not settle it.

use super::carried::{divided, in_range, rounded, times};
use super::levels::{Put, settled_total};
use super::losses::{Term, one_by_one, settled_losses};
use super::nearest::{Quotient, rounding};
use super::wide::{Wide, log1p_wide, whole};
use super::{Carried, Element, Output, Total, fold, product_error, ratio_settled, two_sum};
use crate::ops::arithmetic::extended::{Pair, ln_1p_pair, ln_pair};
use std::mem::MaybeUninit;

/// Each term's slope in its prediction, or with `of_target` in its target,
/// times `g / count`, `g` one incoming gradient for every term or each term's
/// own: in the prediction the value of `T` nearest it, and in the target the
/// value nearest it wherever 65 limbs settle which that is, as they have for
/// every input tried. With `weights`, one a term, each
/// slope is the weighted term's, `w g` taken exactly as a pair, and where an
/// operand or a weight is not finite, or `g` or the weight is zero, the formula's
/// (see [`beside_ends`]).
pub(crate) fn bce_slopes<T: Element + Output>(
    (p, t): (&[T], &[T]),
    upstream: &[f64],
    weights: Option<&[f64]>,
    count: f64,
    of_target: bool,
) -> Vec<T> {
    let fma = super::splits_fused();
    let inverse = 1.0 / count;
    let flow = |i: usize| upstream[if upstream.len() == 1 { 0 } else { i }];
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
            for (k, cell) in part.iter_mut().enumerate() {
                let i = start + k;
                let (p, t, g) = (p[i].wide(), t[i].wide(), flow(i));
                let w = weights.map_or(1.0, |w| w[i]);
                cell.write(if of_target {
                    target_slope(p, (g, w), (count, inverse), fma)
                } else {
                    prediction_slope(p, t, (g, w), count)
                });
            }
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(p.len(), fill) }
}

/// The least float whose logarithm is -100 or more: `e^-100` rounded up.
const FLOOR_EDGE: f64 = 3.720_075_976_020_836e-44;

/// Whether the forward's `log p` and `log(1 - p)` are at least its floor of
/// -100, for `p` from 0 to 1: `p` at least `e^-100`, and below one -- the
/// float below one is 2^-53 short of it, far past `e^-100`. As comparisons
/// rather than of the logarithms: the 53 float64s below `e^-100` whose
/// logarithm rounds to -100 were taken for unfloored, a slope of `1 / p`
/// where the floored term has none. NaN is neither.
#[inline(always)]
fn unfloored(p: f64) -> (bool, bool) {
    (p >= FLOOR_EDGE, p < 1.0)
}

/// The prediction's slope in float64, as the forward's derivative: a NaN
/// prediction's is NaN.
#[inline(always)]
fn prediction_formula(p: f64, t: f64) -> f64 {
    match unfloored(p) {
        (true, true) => (p - t) / (p * (1.0 - p)),
        (true, false) => -t / p,
        (false, true) => (1.0 - t) / (1.0 - p),
        (false, false) => p + t,
    }
}

/// The target's slope in float64, the floors kept, and `log1p((1 - 2p) / p)`
/// near a half; and the size a bound on it is taken of, the slope's there and
/// the logarithms' elsewhere.
#[inline(always)]
fn target_formula(p: f64) -> (f64, f64) {
    if (0.25..=0.75).contains(&p) {
        let slope = ((1.0 - 2.0 * p) / p).ln_1p();
        return (slope, slope.abs());
    }
    if p.is_nan() {
        return (p, p);
    }
    let (above, below) = unfloored(p);
    let log_p = if above { p.ln() } else { -100.0 };
    let log_q = if below { (-p).ln_1p() } else { -100.0 };
    (log_q - log_p, 1.0 + log_p.abs() + log_q.abs())
}

/// The slope times `g` and the weight `w` where one of them is a zero or not
/// finite, or the slope's own operands are not: a zero, an infinity or NaN, for
/// which only the factors' signs count. Their product in floats may pass the
/// range before it meets the zero, or fall to one before the infinity. None for
/// any others.
#[inline(always)]
fn beside_ends(slope: impl Fn() -> f64, operands_finite: bool, (g, w): (f64, f64)) -> Option<f64> {
    let apart = |x: f64| x == 0.0 || !x.is_finite();
    if operands_finite && !apart(g) && !apart(w) {
        return None;
    }
    let sign = |x: f64| if apart(x) { x } else { x.signum() };
    // A slope of finite operands is finite, though it may be past every float.
    let slope = if operands_finite {
        slope().clamp(-1.0, 1.0)
    } else {
        slope()
    };
    Some(sign(slope) * sign(g) * sign(w))
}

/// One slope in the prediction: `a g / (b n)` for the slope `a / b`, the
/// numerator exact as a pair and the divisor within 2^-104 of it, and in
/// whole numbers where the bound does not settle it.
#[inline(always)]
fn prediction_slope<T: Output>(p: f64, t: f64, (g, w): (f64, f64), count: f64) -> T {
    let floors = unfloored(p);
    let formula = || prediction_formula(p, t);
    if let Some(value) = beside_ends(formula, p.is_finite() && t.is_finite(), (g, w)) {
        return T::narrow(value);
    }
    if T::PLAIN {
        // For float32, plain float64 first: `p - t`, `1 - p` and their
        // products exact, and a few roundings besides.
        let value = formula() * g * w / count;
        let (narrow, clear) = T::settle_lanes(value, 0.0, value.abs() * 2f64.powi(-48));
        if clear & in_range(value) {
            return narrow;
        }
    }
    // The slope as `a / b`, both pairs: `(p - t) / (p (1 - p))`, `-t / p` or
    // `(1 - t) / (1 - p)`, each difference exact.
    let pair = |(head, tail): (f64, f64)| Pair(head, tail);
    let (a, b) = match floors {
        (true, true) => {
            let (head, tail) = two_sum(1.0, -p);
            let lead = p * head;
            let b = pair(two_sum(lead, product_error(p, head, lead) + p * tail));
            (pair(two_sum(p, -t)), b)
        }
        (true, false) => (Pair(-t, 0.0), Pair(p, 0.0)),
        _ => (pair(two_sum(1.0, -t)), pair(two_sum(1.0, -p))),
    };
    if a.0 == 0.0 {
        // A zero, signed as the formula signs it.
        return T::narrow(formula() * g.signum() * w.signum());
    }
    // `g w` exactly as a pair.
    let (gw, gw_low) = (g * w, product_error(g, w, g * w));
    let lead = a.0 * gw;
    let trailing = a.1 * gw + a.0 * gw_low;
    let numerator = Carried {
        sum: lead,
        error: product_error(a.0, gw, lead) + trailing,
        // The trailing products' roundings and the one left out, and the
        // divisor's 2^-104.
        slack: trailing.abs() * 2f64.powi(-51)
            + (a.1 * gw_low).abs()
            + lead.abs() * 2f64.powi(-102)
            + f64::from_bits(4),
    };
    let divisor_lead = b.0 * count;
    let divisor = two_sum(
        divisor_lead,
        product_error(b.0, count, divisor_lead) + b.1 * count,
    );
    let fine = in_range(lead) & in_range(divisor_lead) & in_range(gw) & in_range(g) & in_range(w);
    match fine
        .then(|| ratio_settled::<T, false>(numerator, divisor))
        .flatten()
    {
        Some(value) => value,
        None => exact_prediction_slope(p, t, (g, w), count, floors),
    }
}

/// [`prediction_slope`] in whole numbers.
#[cold]
#[inline(never)]
fn exact_prediction_slope<T: Output>(
    p: f64,
    t: f64,
    (g, w): (f64, f64),
    count: f64,
    floors: (bool, bool),
) -> T {
    let (numerator, divisor) = match floors {
        (true, true) => (
            Total::of_terms(&[(p, g, w), (-t, g, w)]),
            Total::of_terms(&[(p, count, 1.0), (-p, p, count)]),
        ),
        (true, false) => (
            Total::of_terms(&[(-t, g, w)]),
            Total::of_terms(&[(p, count, 1.0)]),
        ),
        _ => (
            Total::of_terms(&[(1.0, g, w), (-t, g, w)]),
            Total::of_terms(&[(1.0, count, 1.0), (-p, count, 1.0)]),
        ),
    };
    numerator.quotient::<T>(divisor)
}

/// One slope in the target: the slope as a pair, within 2^-96 of it, times
/// `g` and over the count with the bound; past it, in whole numbers.
#[inline(always)]
fn target_slope<T: Output>(
    p: f64,
    (g, w): (f64, f64),
    (count, inverse): (f64, f64),
    fma: bool,
) -> T {
    let floors = unfloored(p);
    let formula = || target_formula(p).0;
    if let Some(value) = beside_ends(formula, p.is_finite(), (g, w)) {
        return T::narrow(value);
    }
    if p == 0.5 {
        // A zero slope, signed as the formula signs it.
        return T::narrow(formula() * g.signum() * w.signum());
    }
    let middle = (0.25..=0.75).contains(&p);
    if T::PLAIN {
        // For float32, plain float64 first: the logarithms within an ulp or
        // two and five roundings besides, with a bound of 2^-45 of the slope
        // near a half and otherwise of the logarithms' sizes.
        let (slope, size) = target_formula(p);
        let value = slope * g * w * inverse;
        let bound = (g * w * inverse).abs() * size * 2f64.powi(-45);
        let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
        if clear & in_range(value) {
            return narrow;
        }
    }
    let ln_1p = |w: Pair| {
        if fma {
            ln_1p_pair::<true>(w)
        } else {
            ln_1p_pair::<false>(w)
        }
    };
    let slope = if middle {
        // `(1 - 2p) / p` as a pair, its numerator exact and its quotient's
        // remainder too.
        let numerator = 1.0 - 2.0 * p;
        let quotient = numerator / p;
        let back = quotient * p;
        let remainder = (numerator - back) - product_error(quotient, p, back);
        ln_1p(Pair(quotient, 0.0).add(Pair(remainder / p, 0.0)))
    } else {
        match floors {
            (true, true) => ln_1p(Pair(-p, 0.0)).add(ln_pair(Pair(p, 0.0), fma).neg()),
            // `log p` floored: `log(1 - p) + 100`.
            (false, true) => Pair(100.0, 0.0).add(ln_1p(Pair(-p, 0.0))),
            // `log(1 - p)` floored, at `p = 1`: `-100 - log 1`.
            _ => Pair(-100.0, 0.0),
        }
    };
    // `g w` exactly as a pair.
    let (gw, gw_low) = (g * w, product_error(g, w, g * w));
    let product = slope.0 * gw;
    let total = Carried {
        sum: product,
        error: product_error(slope.0, gw, product) + slope.1 * gw + slope.0 * gw_low,
        slack: product.abs() * 2f64.powi(-96) + f64::from_bits(4),
    };
    let fine = in_range(product) & in_range(gw) & in_range(g) & in_range(w);
    let total = fine
        .then(|| divided::<false>(total, (count, inverse)))
        .flatten();
    match total.and_then(rounded::<T>) {
        Some(value) => value,
        None => T::narrow(exact_target_slope(p, (g, w), count, rounding::<T>())),
    }
}

/// [`target_slope`] past what the bound settles, for finite `g` and `w`
/// neither zero, in whole numbers (see [`settled_total`]): `log(1 - p) - log
/// p` times `g w` over the count, each logarithm `k log 2 + log1p(u)` as
/// [`exact_losses`] takes it, or its floor. Away from 0, a half and 1 the
/// slope is irrational, so that no value is a halfway point.
#[cold]
#[inline(never)]
fn exact_target_slope(p: f64, (g, w): (f64, f64), count: f64, quotient: Quotient) -> f64 {
    let (above, below) = unfloored(p);
    // `g w` as `m 2^e`, `m` an exact pair from 1 to 4.
    let (eg, ew) = (
        super::binary_exponent(g.abs()),
        super::binary_exponent(w.abs()),
    );
    let (x, y) = (libm::scalbn(g, -eg), libm::scalbn(w, -ew));
    let (m, e) = ([x * y, product_error(x, y, x * y)], eg + ew);
    // The floors' multiple of `g w`, that of `log 2`, and each `u`, signed.
    let (mut floors, mut k, mut logs) = (0.0, 0, Vec::new());
    if !below {
        floors -= 100.0;
    } else if p > 0.0 {
        let (power, limbs, least) = below_one(p);
        k += power;
        logs.push((limbs, i64::from(least), 1.0));
    }
    if !above {
        floors += 100.0;
    } else if p < 1.0 {
        let (b, power) = whole(p);
        k -= power + 52;
        logs.push((vec![b - (1 << 52)], -52, -1.0));
    }
    let k = f64::from(k);
    let wides = |l: usize, put: &mut Put<'_>| {
        for (limbs, least, sign) in &logs {
            let log = log1p_wide(&Wide::cut(limbs, *least, l + 1), l);
            put(&log, &m.map(|m| (sign * m, e)), &m.map(|m| (m.abs(), e)));
        }
    };
    settled_total(
        &[([floors, g, w, 1.0], 0)],
        (
            &[([k, g, w, 1.0], 0)],
            &[([k.abs(), g.abs(), w.abs(), 1.0], 0)],
        ),
        &wides,
        count,
        quotient,
    )
}

/// `1 - p` for a `p` from zero to below one as `2^k (1 + u)`: `k`, and `u`,
/// from zero to below one, as limbs with the place of the least.
fn below_one(p: f64) -> (i32, Vec<u64>, i32) {
    let one = ([1.0, 1.0, 1.0, 1.0], 0);
    let rest = Total::of_scaled(&[one, ([-p, 1.0, 1.0, 1.0], 0)]);
    let (_, limbs, least) = rest.difference();
    let top = limbs.iter().rposition(|&limb| limb != 0).expect("positive");
    let k = least + 64 * top as i32 + 63 - limbs[top].leading_zeros() as i32;
    let u = Total::of_scaled(&[
        ([1.0, 1.0, 1.0, 1.0], -k),
        ([-p, 1.0, 1.0, 1.0], -k),
        ([-1.0, 1.0, 1.0, 1.0], 0),
    ]);
    let (_, limbs, least) = u.difference();
    (k, limbs, least)
}

/// `binary_cross_entropy`'s loss for predictions `p` and targets `t` from 0
/// to 1: each term `t (-log p) + (1 - t) (-log(1 - p))`, each logarithm
/// floored at -100, or with a divisor their total over it -- one for a sum,
/// the count of terms for a mean -- as [`settled_losses`] rounds them.
///
/// Neither part of a term is negative, so nothing cancels: each logarithm
/// is a pair within `2^-98 (1 + |log|)` of itself, `1 - t` and `1 - p` exact
/// pairs, and the products carried with their bounds. Float32 tries plain
/// float64 first, within 2^-48 of the parts' sizes. Where the bound does not
/// settle the value it is taken in whole numbers. A NaN makes the term NaN.
///
/// With `scale`, `(w, per)`, each term is `w` times it over `per`: `w` one
/// weight a term, or one for every term, and `per` what each is over -- the
/// weighted loss with `per` one, and with `w` an incoming gradient and `per`
/// the count, a weight's gradient. The weighted pair is the term's times `w`,
/// split exactly, and in whole numbers `w` is a factor of every product. A
/// weight that is not finite gives the formula's term times it.
pub(crate) fn bce_losses<T: Element + Output>(
    (p, t): (&[T], &[T]),
    scale: Option<(&[f64], f64)>,
    divisor: Option<f64>,
) -> Vec<T> {
    let fma = super::splits_fused();
    let (weights, per) = scale.unwrap_or((&[1.0], 1.0));
    let weight = |i: usize| weights[if weights.len() == 1 { 0 } else { i }];
    let term = |i: usize, plain: bool| {
        let (p, t, w) = (p[i].wide(), t[i].wide(), weight(i));
        if !w.is_finite() {
            // The formula's term times a weight that is not finite.
            return Term::Outright(plain_term(p, t) * w / per);
        }
        scaled(bce_term(p, t, plain, fma), w, per)
    };
    let exact = |run: std::ops::Range<usize>, divisor: f64, quotient: Quotient| {
        let terms: Vec<_> = run.map(|i| (p[i].wide(), t[i].wide(), weight(i))).collect();
        exact_losses(&terms, divisor * per, quotient)
    };
    settled_losses(p.len(), &one_by_one(term), &exact, divisor)
}

/// The term of [`bce_losses`] in plain float64, its logarithms floored.
#[cold]
#[inline(never)]
fn plain_term(p: f64, t: f64) -> f64 {
    match bce_term(p, t, true, false) {
        Term::Carried(total) => total.sum,
        Term::Outright(value) => value,
        Term::Exact => f64::NAN,
    }
}

/// `term` times a finite `w` over `per`: the carried total's product split
/// exactly, and left to the whole numbers where it may not be.
#[inline(always)]
pub(super) fn scaled(term: Term, w: f64, per: f64) -> Term {
    if w == 1.0 && per == 1.0 {
        return term;
    }
    match term {
        Term::Outright(value) => Term::Outright(value * w / per),
        Term::Exact => Term::Exact,
        Term::Carried(total) => (total.times(w))
            .and_then(|total| divided::<false>(total, (per, 1.0 / per)))
            .map_or(Term::Exact, Term::Carried),
    }
}

/// One term of [`bce_losses`] as the sum takes it.
#[inline(always)]
fn bce_term(p: f64, t: f64, plain: bool, fma: bool) -> Term {
    if p.is_nan() || t.is_nan() {
        return Term::Outright(f64::NAN);
    }
    let (above, below) = unfloored(p);
    // Either part is nothing where its weight is, as with a hard label, and
    // its logarithm is not taken.
    let keep = 1.0 - t;
    if plain {
        let log_p = if !above {
            -100.0
        } else if t == 0.0 {
            0.0
        } else {
            p.ln()
        };
        let log_q = if !below {
            -100.0
        } else if keep == 0.0 {
            0.0
        } else {
            (-p).ln_1p()
        };
        let value = -(t * log_p + keep * log_q);
        return Term::Carried(Carried {
            sum: value,
            error: 0.0,
            slack: (t * log_p.abs() + log_q.abs()) * 2f64.powi(-48),
        });
    }
    // `-log p` and `-log(1 - p)` as pairs with their bounds, or the floor.
    let less_log = |x: Pair, unfloored: bool| {
        if !unfloored {
            return (Pair(100.0, 0.0), 0.0);
        }
        let log = ln_pair(x, fma);
        (log.neg(), (1.0 + log.0.abs()) * 2f64.powi(-98))
    };
    let mut total = Carried::default();
    if t != 0.0 {
        let (of_p, bound) = less_log(Pair(p, 0.0), above);
        let Some(part) = times(t, of_p, t * bound) else {
            return Term::Exact;
        };
        total = total.merge(part);
    }
    if keep != 0.0 {
        let (q, q_low) = two_sum(1.0, -p);
        let (of_q, bound) = less_log(Pair(q, q_low), below);
        // `1 - t` exactly, as a pair.
        let (keep, keep_low) = two_sum(1.0, -t);
        for factor in [keep, keep_low] {
            let Some(part) = times(factor, of_q, factor.abs() * bound) else {
                return Term::Exact;
            };
            total = total.merge(part);
        }
    }
    Term::Carried(total)
}

/// [`bce_losses`]'s total of `pairs` over `divisor` in whole numbers (see
/// [`settled_total`]): each logarithm as a whole multiple of `log 2` and the
/// `log1p` of what is left, `p = 2^k (1 + u)` from its digits and `1 - p`
/// exactly, and a floor as the exact hundred.
#[cold]
#[inline(never)]
fn exact_losses(terms: &[(f64, f64, f64)], divisor: f64, quotient: Quotient) -> f64 {
    let (mut exact, mut multiple, mut size, mut logs) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &(p, t, w) in terms {
        let (above, below) = unfloored(p);
        // `w` as `m 2^e`, `m` from 1 to 2 or zero, and `t m` exactly as a
        // pair, which no size of weight can overflow.
        let e = if w == 0.0 {
            0
        } else {
            super::binary_exponent(w.abs())
        };
        let m = libm::scalbn(w, -e);
        let (tw, tw_low) = (t * m, product_error(t, m, t * m));
        // `t w (-log p)`.
        if !above {
            exact.push(([t, 100.0, w, 1.0], 0));
        } else if p < 1.0 {
            let (b, place) = whole(p);
            let k = f64::from(place + 52);
            multiple.push(([-t, k, w, 1.0], 0));
            size.push(([t, -k, w.abs(), 1.0], 0));
            let factors = [(-tw, tw.abs()), (-tw_low, tw_low.abs()), (0.0, 0.0)];
            logs.push((vec![b - (1 << 52)], -52, factors, e));
        }
        // `(1 - t) w (-log(1 - p))`, `1 - t` as `1` and `-t`.
        if !below {
            exact.push(([100.0, w, 1.0, 1.0], 0));
            exact.push(([-t, 100.0, w, 1.0], 0));
        } else if p > 0.0 {
            let (k, limbs, least) = below_one(p);
            for (factor, size_of) in [(-1.0, 1.0), (t, t)] {
                multiple.push(([factor, f64::from(k), w, 1.0], 0));
                size.push(([size_of, f64::from(k.abs()), w.abs(), 1.0], 0));
            }
            let factors = [(-m, m.abs()), (tw, tw.abs()), (tw_low, tw_low.abs())];
            logs.push((limbs, i64::from(least), factors, e));
        }
        for terms in [&mut exact, &mut multiple, &mut size] {
            fold(terms);
        }
    }
    let wides = |l: usize, put: &mut Put<'_>| {
        for &(ref limbs, least, factors, power) in &logs {
            let u = Wide::cut(limbs, least, l + 1);
            let log = log1p_wide(&u, l);
            let signed: Vec<_> = factors.iter().map(|&(signed, _)| (signed, power)).collect();
            let sizes: Vec<_> = factors.iter().map(|&(_, size)| (size, power)).collect();
            put(&log, &signed, &sizes);
        }
    };
    settled_total(&exact, (&multiple, &size), &wides, divisor, quotient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::log_cosh::tests::draw;

    #[test]
    fn target_slopes_are_the_nearest_floats() {
        let tiny = f64::from_bits(1);
        // `(p, g, w, count)` and the nearest float64 and float32.
        let cases = [
            (0.3, 1.0, 1.0, 1.0, 0.8472978603872037, 0.8472978472709656),
            (
                0.4999999999999999,
                1.0,
                1.0,
                1.0,
                4.440892098500626e-16,
                4.440892098500626e-16,
            ),
            (
                0.5000000000000001,
                2.0,
                3.0,
                7.0,
                -3.806478941571965e-16,
                -3.806478979385936e-16,
            ),
            (1e-20, 1.0, 1.0, 1.0, 46.051701859880914, 46.051700592041016),
            (
                0.9999999999999999,
                1.0,
                1.0,
                1.0,
                -36.7368005696771,
                -36.73680114746094,
            ),
            (1e-50, 1.0, 1.0, 1.0, 100.0, 100.0),
            (
                0.75,
                -1.5,
                0.25,
                9.0,
                0.0457755120278379,
                0.045775510370731354,
            ),
            // Halfway points, at each floor, which go to the even float.
            (0.0, 3.0 * tiny, 1.0, 200.0, 2.0 * tiny, 0.0),
            (1.0, 3.0 * tiny, 1.0, 200.0, -2.0 * tiny, -0.0),
        ];
        for (p, g, w, count, wide, narrow) in cases {
            let fast: f64 = target_slope(p, (g, w), (count, 1.0 / count), false);
            let fast32: f32 = target_slope(p, (g, w), (count, 1.0 / count), false);
            let exact = exact_target_slope(p, (g, w), count, rounding::<f64>());
            let exact32 = exact_target_slope(p, (g, w), count, rounding::<f32>());
            assert_eq!(fast.to_bits(), wide.to_bits(), "{p:e} {g:e} {w:e} {count}");
            assert_eq!(exact.to_bits(), wide.to_bits(), "{p:e} {g:e} {w:e} {count}");
            assert_eq!(fast32.to_bits(), (narrow as f32).to_bits(), "{p:e} {g:e}");
            assert_eq!(
                exact32.to_bits(),
                f64::from(narrow as f32).to_bits(),
                "{p:e}"
            );
        }
    }

    #[test]
    fn whole_numbers_agree_with_the_settled_pairs() {
        let mut state = 13;
        for k in 0..1500 {
            let p = match k % 4 {
                0 => draw(&mut state, (-1074, 0)).abs(),
                1 => 0.5 + draw(&mut state, (-60, -2)),
                2 => 1.0 - draw(&mut state, (-53, -1)).abs(),
                _ => draw(&mut state, (-160, -140)).abs(),
            };
            let (g, w) = (draw(&mut state, (-60, 60)), draw(&mut state, (-8, 8)));
            let count = (1 + k % 83) as f64;
            if p == 0.5 {
                continue;
            }
            let fast: f64 = target_slope(p, (g, w), (count, 1.0 / count), false);
            let exact = exact_target_slope(p, (g, w), count, rounding::<f64>());
            assert_eq!(fast.to_bits(), exact.to_bits(), "{p:e} {g:e} {w:e} {count}");
            let fast32: f32 = target_slope(p, (g, w), (count, 1.0 / count), false);
            let exact32 = exact_target_slope(p, (g, w), count, rounding::<f32>());
            assert_eq!(
                f64::from(fast32).to_bits(),
                exact32.to_bits(),
                "{p:e} {g:e}"
            );
        }
    }

    /// A loss for each of `terms`, or their total over `divisor`, from the
    /// pairs: `bce_losses` of their values and weights, each over `per`.
    fn losses<T: Element + Output>(
        terms: &[(T, T, f64)],
        per: f64,
        divisor: Option<f64>,
    ) -> Vec<T> {
        let p: Vec<T> = terms.iter().map(|term| term.0).collect();
        let t: Vec<T> = terms.iter().map(|term| term.1).collect();
        let w: Vec<f64> = terms.iter().map(|term| term.2).collect();
        bce_losses((&p, &t), Some((&w, per)), divisor)
    }

    #[test]
    fn whole_numbers_give_the_losses_the_settled_pairs_do() {
        let mut state = 29;
        let mut terms = Vec::new();
        for k in 0..2000 {
            let p = match k % 4 {
                0 => draw(&mut state, (-1074, 0)).abs(),
                1 => 1.0 - draw(&mut state, (-53, -1)).abs(),
                2 => draw(&mut state, (-150, -140)).abs(),
                _ => draw(&mut state, (-120, -50)).abs(),
            };
            let t = match k % 5 {
                0 => draw(&mut state, (-60, -40)).abs(),
                1 => 1.0 - draw(&mut state, (-53, -1)).abs(),
                2 => 0.0,
                3 => 1.0,
                _ => draw(&mut state, (-3, 0)).abs(),
            };
            let w = draw(&mut state, (-40, 40));
            let per = (1 + k % 7) as f64;
            let one = [(p, t, w)];
            let whole = exact_losses(&one, per, rounding::<f64>());
            assert_eq!(
                losses(&one, per, None)[0].to_bits(),
                whole.to_bits(),
                "{one:?}"
            );
            let one = [(p as f32, t as f32, w)];
            let held = one.map(|(p, t, w)| (f64::from(p), f64::from(t), w));
            let whole = exact_losses(&held, per, rounding::<f32>()) as f32;
            assert_eq!(
                losses(&one, per, None)[0].to_bits(),
                whole.to_bits(),
                "{one:?}"
            );
            terms.push((p, t, w));
            if terms.len() == 5 {
                let whole = exact_losses(&terms, 5.0 * per, rounding::<f64>());
                let total = losses(&terms, per, Some(5.0))[0];
                assert_eq!(total.to_bits(), whole.to_bits(), "{terms:?} over {per}");
                terms.clear();
            }
        }
    }
}
