// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The margin losses' values, rounded once, and `soft_margin_loss`'s
//! gradients.
//!
//! A term of `hinge_embedding_loss` is its input `x` where the target is one
//! and `max(0, margin - x)` elsewhere; one of `margin_ranking_loss` is
//! `max(0, margin - y (x1 - x2))`; one of `soft_margin_loss` is
//! `log(1 + e^-s)` for `s = y x`, a softplus of the rounded product, with
//! slopes `-y σ(-s)` and `-x σ(-s)` through autograd's roundings -- see
//! [`soft_margin_losses`] and [`soft_margin_slopes`]. The ranking's was formed from a rounded
//! difference, product and sum, and a sum or a mean of either loss was of
//! the terms so rounded. Here each term, and each total, is the float
//! nearest its exact value: whether a term counts is decided by its exact
//! sign, what counts is carried exactly but for its error additions, and
//! where the bound does not settle a value it is taken in whole numbers.

use super::divergence::{
    Put, Quotient, Term, fold, one_by_one, rounding, settled_losses, settled_total,
};
use super::regression::{divided, in_range, rounded};
use super::wide::{Wide, exp_neg, log1p_wide, quotient, settled};
use super::{Carried, Output, Total, product_error, two_sum};
use crate::ops::arithmetic::extended::{Pair, exp_pair, ln_1p_pair};
use std::mem::MaybeUninit;
use std::ops::Range;

/// Below this in size every part is carried; past it a term is left to the
/// whole numbers, whose sums cannot overflow.
const LARGE: f64 = 1.0e270;

/// `hinge_embedding_loss`'s loss for inputs `x` and targets `y`, as
/// float64 values of the loss's dtype: each term
/// `x` where `y` is one and `max(0, margin - x)` elsewhere, or with a
/// divisor their total over it -- one for a sum, the count of terms for a
/// mean -- as [`settled_losses`] rounds them. A NaN input makes the term
/// NaN; an infinite one is the formula's.
pub(crate) fn hinge_losses<T: Output>(
    (x, y): (&[f64], &[f64]),
    margin: f64,
    divisor: Option<f64>,
) -> Vec<T> {
    let term = |i: usize, _: bool| hinge_term(x[i], y[i], margin);
    let exact = |run: Range<usize>, divisor: f64, quotient: Quotient| {
        let mut parts = Vec::new();
        for (x, y) in run.map(|i| (x[i], y[i])) {
            if !x.is_finite() {
                // A zero: the rest were outright.
                continue;
            }
            if y == 1.0 {
                parts.push(([x, 1.0, 1.0, 1.0], 0));
            } else if margin > x {
                parts.extend([([margin, 1.0, 1.0, 1.0], 0), ([-x, 1.0, 1.0, 1.0], 0)]);
            }
            fold(&mut parts);
        }
        settled_total(&parts, (&[], &[]), &|_, _, _| {}, divisor, quotient)
    };
    settled_losses(x.len(), &one_by_one(term), &exact, divisor)
}

/// One term of [`hinge_losses`] as the sum takes it.
#[inline(always)]
fn hinge_term(x: f64, y: f64, margin: f64) -> Term {
    let value = if y == 1.0 {
        (x, 0.0)
    } else if margin > x {
        two_sum(margin, -x)
    } else {
        // Nothing, or a NaN input's NaN.
        return Term::Outright(if x.is_nan() { x } else { 0.0 });
    };
    if !value.0.is_finite() {
        return Term::Outright(value.0);
    }
    if value.0.abs() > LARGE {
        return Term::Exact;
    }
    Term::Carried(Carried {
        sum: value.0,
        error: value.1,
        slack: 0.0,
    })
}

/// `margin_ranking_loss`'s loss for inputs `x1`, `x2` and targets `y`, as
/// float64 values of the loss's dtype: each
/// term `max(0, margin - y (x1 - x2))`, or with a divisor their total over
/// it, as [`settled_losses`] rounds them. Where an operand is not finite the
/// term is the formula's.
pub(crate) fn ranking_losses<T: Output>(
    (x1, x2, y): (&[f64], &[f64], &[f64]),
    margin: f64,
    divisor: Option<f64>,
) -> Vec<T> {
    let at = |i: usize| (x1[i], x2[i], y[i]);
    let term = |i: usize, _: bool| {
        let (a, b, c) = at(i);
        ranking_term(a, b, c, margin)
    };
    let exact = |run: Range<usize>, divisor: f64, quotient: Quotient| {
        let mut parts = Vec::new();
        for (a, b, c) in run.map(at) {
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                // A zero: the rest were outright.
                continue;
            }
            let terms = ranking_products(a, b, c, margin);
            if super::softmax::sign(&Total::of_scaled(&terms)) == Some(false) {
                parts.extend(terms);
            }
            fold(&mut parts);
        }
        settled_total(&parts, (&[], &[]), &|_, _, _| {}, divisor, quotient)
    };
    settled_losses(x1.len(), &one_by_one(term), &exact, divisor)
}

/// `margin - y x1 + y x2` as exact products.
fn ranking_products(x1: f64, x2: f64, y: f64, margin: f64) -> [([f64; 4], i32); 3] {
    [
        ([margin, 1.0, 1.0, 1.0], 0),
        ([-y, x1, 1.0, 1.0], 0),
        ([y, x2, 1.0, 1.0], 0),
    ]
}

/// The formula's term, `max(0, margin - y (x1 - x2))` in float64, a NaN
/// kept.
fn plain_ranking(x1: f64, x2: f64, y: f64, margin: f64) -> f64 {
    let v = margin - y * (x1 - x2);
    if v > 0.0 || v.is_nan() { v } else { 0.0 }
}

/// `margin - y x1 + y x2` carried, its products split exactly; None where a
/// product or the margin lies past what is carried.
#[inline(always)]
fn ranking_carried(x1: f64, x2: f64, y: f64, margin: f64) -> Option<Carried> {
    let (p1, p2) = (y * x1, y * x2);
    let splits = |a: f64, p: f64| (a == 0.0) | (y == 0.0) | (in_range(p) & (p.abs() <= LARGE));
    if !(splits(x1, p1) & splits(x2, p2)) || margin.abs() > LARGE {
        return None;
    }
    let part = |sum: f64, error: f64| Carried {
        sum,
        error,
        slack: 0.0,
    };
    let first = part(-p1, -product_error(y, x1, p1));
    let second = part(p2, product_error(y, x2, p2));
    Some(part(margin, 0.0).merge(first).merge(second))
}

/// Whether a carried value is above zero, or None where its bound does not
/// say.
#[inline(always)]
fn above_zero(value: Carried) -> Option<bool> {
    let lead = value.sum + value.error;
    let room = value.slack + lead.abs() * 2f64.powi(-52);
    if lead > room {
        Some(true)
    } else if lead < -room || (value.sum == 0.0 && value.error == 0.0 && value.slack == 0.0) {
        Some(false)
    } else {
        None
    }
}

/// One term of [`ranking_losses`] as the sum takes it.
#[inline(always)]
fn ranking_term(x1: f64, x2: f64, y: f64, margin: f64) -> Term {
    if !(x1.is_finite() & x2.is_finite() & y.is_finite()) {
        return Term::Outright(plain_ranking(x1, x2, y, margin));
    }
    let Some(value) = ranking_carried(x1, x2, y, margin) else {
        return Term::Exact;
    };
    match above_zero(value) {
        Some(true) => Term::Carried(value),
        Some(false) => Term::Outright(0.0),
        None => Term::Exact,
    }
}

/// Whether `margin_ranking_loss`'s term counts, `margin - y (x1 - x2)`
/// above zero exactly; where an operand is not finite, the formula's.
pub(crate) fn ranking_active(x1: f64, x2: f64, y: f64, margin: f64) -> bool {
    if !(x1.is_finite() & x2.is_finite() & y.is_finite()) {
        return margin - y * (x1 - x2) > 0.0;
    }
    ranking_carried(x1, x2, y, margin)
        .and_then(above_zero)
        .unwrap_or_else(|| {
            let total = Total::of_scaled(&ranking_products(x1, x2, y, margin));
            super::softmax::sign(&total) == Some(false)
        })
}

/// Up to this size of `s` its exponential is a pair; past it `e^-|s|` is
/// below 2^-865.
const FAR: f64 = 600.0;

/// `y x` as an exact pair where the product splits, or is exactly zero;
/// None past that.
#[inline(always)]
fn exact_product(y: f64, x: f64) -> Option<Pair> {
    let p = y * x;
    if (x == 0.0) | (y == 0.0) {
        return Some(Pair(p, 0.0));
    }
    in_range(p).then(|| Pair(p, product_error(y, x, p)))
}

/// `e^-m` as a pair, for `m` from zero to [`FAR`].
#[inline(always)]
fn decay(m: Pair, fma: bool) -> Pair {
    if fma {
        exp_pair::<true>(m.neg())
    } else {
        exp_pair::<false>(m.neg())
    }
}

/// `soft_margin_loss`'s loss for inputs `x` and targets `y`, as float64
/// values of the loss's dtype: each term `log(1 + e^-s)` for `s = y x`, or
/// with a divisor their total over it, as [`settled_losses`] rounds them.
///
/// The term is `max(-s, 0) + log1p(u)`, `u = e^-|s|`, two parts that do not
/// cancel: `s` an exact pair, and `log1p(u)` a pair within 2^-94 of itself
/// from the exponential and `log1p` as pairs -- past `|s| = 600` only its
/// bound. Float32 tries plain float64 first, within 2^-48 of the term.
/// Where the bound does not settle the value it is taken in whole numbers.
/// Where an operand is not finite the term is the formula's.
pub(crate) fn soft_margin_losses<T: Output>(
    (x, y): (&[f64], &[f64]),
    divisor: Option<f64>,
) -> Vec<T> {
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    let term = |i: usize, plain: bool| soft_term(x[i], y[i], plain, fma);
    let exact = |run: Range<usize>, divisor: f64, quotient: Quotient| {
        let pairs: Vec<_> = run.map(|i| (x[i], y[i])).collect();
        exact_soft_losses(&pairs, divisor, quotient)
    };
    settled_losses(x.len(), &one_by_one(term), &exact, divisor)
}

/// The formula's term in plain float64, `max(-s, 0) + log1p(e^-|s|)`.
fn plain_soft(x: f64, y: f64) -> f64 {
    let s = y * x;
    let tail = (-s.abs()).exp().ln_1p();
    if s < 0.0 { tail - s } else { tail }
}

/// One term of [`soft_margin_losses`] as the sum takes it.
// Shared by both dtypes: its pairs cost far more than the call.
#[inline(never)]
fn soft_term(x: f64, y: f64, plain: bool, fma: bool) -> Term {
    if !(x.is_finite() & y.is_finite()) {
        // NaN, an infinity or zero.
        return Term::Outright(plain_soft(x, y));
    }
    if plain {
        // Some four roundings and those of `exp` and `log1p`, on two
        // parts that do not cancel.
        let value = plain_soft(x, y);
        return Term::Carried(Carried {
            sum: value,
            error: 0.0,
            slack: value * 2f64.powi(-48) + 2f64.powi(-1000),
        });
    }
    let Some(s) = exact_product(y, x) else {
        return Term::Exact;
    };
    let below = s.0 < 0.0;
    let m = if below { s.neg() } else { s };
    let linear = Carried {
        sum: if below { m.0 } else { 0.0 },
        error: if below { m.1 } else { 0.0 },
        slack: 0.0,
    };
    let tail = if m.0 <= FAR {
        let tail = if fma {
            ln_1p_pair::<true>(decay(m, true))
        } else {
            ln_1p_pair::<false>(decay(m, false))
        };
        Carried {
            sum: tail.0,
            error: tail.1,
            slack: tail.0 * 2f64.powi(-94),
        }
    } else {
        // Below `u`, which is below 2^-865.
        Carried {
            sum: 0.0,
            error: 0.0,
            slack: 2f64.powi(-865),
        }
    };
    Term::Carried(linear.merge(tail))
}

/// `e^-|y x|` to `l` limbs, for a product from zero to 2980 in size.
fn soft_decay(x: f64, y: f64, l: usize) -> Wide {
    let (x, y) = (x.abs(), y.abs());
    if x == 0.0 || y == 0.0 {
        return Wide::of(1.0);
    }
    exp_neg(&Wide::of(y).times(&Wide::of(x), l + 1), x * y, l)
}

/// [`soft_margin_losses`]'s total of `pairs` over `divisor` in whole numbers
/// (see [`settled_total`]): `-s` exactly where it is positive, and
/// `log1p(e^-|s|)` to as many limbs as it takes; past `|s| = 2980` a
/// positive amount below 2^-4298. A term an infinite operand makes zero is
/// nothing.
#[cold]
#[inline(never)]
fn exact_soft_losses(pairs: &[(f64, f64)], divisor: f64, quotient: Quotient) -> f64 {
    let finite: Vec<_> = (pairs.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    let mut exact = Vec::new();
    for &&(x, y) in &finite {
        if (x < 0.0) != (y < 0.0) && x != 0.0 && y != 0.0 {
            exact.push(([-y, x, 1.0, 1.0], 0));
            fold(&mut exact);
        }
    }
    let wides = |l: usize, reach: i32, put: &mut Put<'_>| {
        for &&(x, y) in &finite {
            if (x * y).abs() > 2980.0 {
                // Between zero and 2^-4298: its middle, and all of it as
                // what it may lack.
                let tiny = Wide::cut(vec![1], -4299, 1);
                put(&tiny, &[(1.0, 0)], &[(1.0, -reach)]);
                continue;
            }
            put(
                &log1p_wide(&soft_decay(x, y, l), l),
                &[(1.0, 0)],
                &[(1.0, 0)],
            );
        }
    };
    settled_total(&exact, (&[], &[]), &wides, divisor, quotient)
}

/// Each term's slope in its input, `-y σ(-s)`, or with `of_target` in its
/// target, `-x σ(-s)`, `σ(-s) = 1 / (1 + e^s)`, times `g / count`, `g` one
/// incoming gradient for every term or each term's own: the value of `T`
/// nearest it wherever 65 limbs settle which that is, as they have for every
/// input tried -- `σ(-s)` from `u = e^-|s|` as `u / (1 + u)` or
/// `1 / (1 + u)`, a pair within 2^-96 of itself, carried with its bound, and
/// where that does not settle the value, the quotient in whole numbers.
/// Where an operand is not finite, or `g` or the factor is zero, it is the
/// formula's.
pub(crate) fn soft_margin_slopes<T: Output>(
    (x, y): (&[f64], &[f64]),
    upstream: &[f64],
    count: f64,
    of_target: bool,
) -> Vec<T> {
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    let how = (count, 1.0 / count);
    let flow = |i: usize| upstream[if upstream.len() == 1 { 0 } else { i }];
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
            for (k, cell) in part.iter_mut().enumerate() {
                let i = start + k;
                cell.write(soft_slope((x[i], y[i], flow(i)), how, of_target, fma));
            }
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(x.len(), fill) }
}

/// `σ(-s)` for `s = y x` in plain float64, from `u = e^-|s|`, and the
/// slope it gives.
fn plain_soft_slope(x: f64, y: f64, of_target: bool) -> f64 {
    let s = y * x;
    let u = (-s.abs()).exp();
    let sigma = if s >= 0.0 {
        u / (1.0 + u)
    } else {
        1.0 / (1.0 + u)
    };
    -(if of_target { x } else { y }) * sigma
}

/// One slope of [`soft_margin_slopes`] times `g / count`.
#[inline(always)]
fn soft_slope<T: Output>(
    (x, y, g): (f64, f64, f64),
    (count, inverse): (f64, f64),
    of_target: bool,
    fma: bool,
) -> T {
    let factor = if of_target { x } else { y };
    let ordinary = x.is_finite() & y.is_finite() & g.is_finite() & (g != 0.0) & (factor != 0.0);
    if !ordinary {
        return T::narrow(plain_soft_slope(x, y, of_target) * g / count);
    }
    if T::PLAIN {
        // For float32, plain float64 first: some six roundings and that of
        // `exp`, with a bound of 2^-48 of the value.
        let value = plain_soft_slope(x, y, of_target) * g * inverse;
        let (narrow, clear) = T::settle_lanes(value, 0.0, value.abs() * 2f64.powi(-48));
        if clear & in_range(value) {
            return narrow;
        }
    }
    let settled = soft_pair(x, y, factor, fma).and_then(|(slope, bound)| {
        let product = slope.0 * g;
        let total = Carried {
            sum: product,
            error: product_error(slope.0, g, product) + slope.1 * g,
            slack: bound * g.abs() + product.abs() * 2f64.powi(-100),
        };
        let fine = in_range(product) & (g.abs() < 2f64.powi(990));
        fine.then(|| divided::<false>(total, (count, inverse)))
            .flatten()
            .and_then(rounded::<T>)
    });
    settled.unwrap_or_else(|| T::narrow(exact_soft_slope(x, y, g, count, factor, rounding::<T>())))
}

/// `-f σ(-s)` as a pair, and a bound on how far it lies from the exact one;
/// None where `s` lies past what pairs take, or `σ(-s)` is below 2^-865.
// Shared by both dtypes: its pairs cost far more than the call.
#[inline(never)]
fn soft_pair(x: f64, y: f64, factor: f64, fma: bool) -> Option<(Pair, f64)> {
    let s = exact_product(y, x)?;
    let below = s.0 < 0.0;
    let m = if below { s.neg() } else { s };
    let (sigma, share) = if m.0 <= FAR {
        let u = decay(m, fma);
        let divisor = Pair(1.0, 0.0).add(u);
        let top = if below { Pair(1.0, 0.0) } else { u };
        let sigma = if fma {
            top.div::<true>(divisor)
        } else {
            top.div::<false>(divisor)
        };
        (sigma, 2f64.powi(-96))
    } else if below {
        // `1 / (1 + u)`, `u` below 2^-865.
        (Pair(1.0, 0.0), 2f64.powi(-864))
    } else {
        return None;
    };
    let factor = Pair(-factor, 0.0);
    let slope = if fma {
        sigma.mul::<true>(factor)
    } else {
        sigma.mul::<false>(factor)
    };
    Some((slope, slope.0.abs() * (share + 2f64.powi(-100))))
}

/// [`soft_slope`] in whole numbers: `-f g u` where `s` is not negative, and
/// `-f g` where it is, over `count (1 + u)`, `u = e^-|s|` to as many limbs
/// as it takes; past `|s| = 2980` `2^-4300` stands in for `u`, below 2^-4250
/// of the size of the quotient's terms over their finest place, so that both
/// move it the same way.
#[cold]
#[inline(never)]
fn exact_soft_slope(x: f64, y: f64, g: f64, count: f64, factor: f64, round: Quotient) -> f64 {
    let below = (x < 0.0) != (y < 0.0) && x != 0.0 && y != 0.0;
    let at = |parts: &[(f64, i32)]| {
        let numerator: Vec<_> = if below {
            vec![([-factor, g, 1.0, 1.0], 0)]
        } else {
            (parts.iter())
                .map(|&(part, power)| ([-factor, g, part, 1.0], power))
                .collect()
        };
        let mut divisor = vec![([count, 1.0, 1.0, 1.0], 0)];
        divisor.extend(
            parts
                .iter()
                .map(|&(part, power)| ([count, part, 1.0, 1.0], power)),
        );
        quotient(&numerator, &divisor, g, round)
    };
    if x == 0.0 || y == 0.0 {
        return at(&[(1.0, 0)]);
    }
    if (x * y).abs() > 2980.0 {
        return at(&[(1.0, -4300)]);
    }
    settled(&|l| soft_decay(x, y, l), &at)
}
