// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The margin losses' values, rounded once.
//!
//! A term of `hinge_embedding_loss` is its input `x` where the target is one
//! and `max(0, margin - x)` elsewhere; one of `margin_ranking_loss` is
//! `max(0, margin - y (x1 - x2))`. The ranking's was formed from a rounded
//! difference, product and sum, and a sum or a mean of either loss was of
//! the terms so rounded. Here each term, and each total, is the float
//! nearest its exact value: whether a term counts is decided by its exact
//! sign, what counts is carried exactly but for its error additions, and
//! where the bound does not settle a value it is taken in whole numbers.

use super::divergence::{Quotient, Term, fold, one_by_one, settled_losses, settled_total};
use super::regression::in_range;
use super::{Carried, Output, Total, product_error, two_sum};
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
