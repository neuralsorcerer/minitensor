// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The gradients a product or a quotient hands an operand it broadcast,
//! each rounded once.
//!
//! An operand read at several positions gathers, at each of its elements, the
//! gradient of every position it was read at: for a factor, the dot of the
//! incoming gradient with the other factor over those positions; for a
//! divisor, which is the one value at all of them, minus that dot with the
//! numerator over its square. Each was its terms rounded and then added.
//! Here each is the dot carried -- over the divisor's square, an exact pair
//! -- and rounded once, in whole numbers where the bound does not settle it.
//! The divisor's gradient with a second factor in place of the square is
//! `kl_div`'s in its prediction, `-t g / (p n)`.
//!
//! A modulus' divisor gathers minus the incoming gradient times the whole
//! quotient its convention takes: each quotient exact, from the exact
//! remainder, and the sum rounded once. And an operand of `logaddexp`,
//! `logaddexp2`, `hypot`, `xlogy`, `atan2` or `pow` gathers the sum of its
//! slope's terms, and a numerator that of the incoming gradient over the
//! divisor: each a pair within a bound, carried and settled once, and where
//! that cannot say, every term to more limbs in whole numbers -- those that
//! are rational exactly, a sum of quotients, which may be a halfway point
//! itself, as one whole fraction, and an exponential however far below the
//! others on the side it moves their sum to.
//!
//! These read their operands as the float64s that hold them, an integer or
//! a float32 beside a float64 as well as either alone, and round as asked:
//! one build for every dtype, and a sum rounded to float32 may be held in
//! float64.

use super::activation::{
    log_wide, pow_depth, pow_rational, pow_term, pow_wide, share_depth, share_pair,
};
use super::levels::{Depth, Gathered, Keyed, Put, decays, gathered, settled_ratio_or};
use super::nearest::{Nearest, Quotient};
use super::norm::{hypot_pair, hypot_slope};
use super::pool::{Placed, placed_quotients};
use super::wide::{Wide, inverse_root, reciprocal};
use super::{
    Carried, Element, Exact, Output, Total, power_of_two, ratio_settled, two_difference, two_sum,
};
use crate::ops::arithmetic::extended::{LOG2_E, Pair, error_of, ln_pair};
use std::mem::MaybeUninit;

/// For each of `groups` runs of `run` positions, `a` and `b` laid out a run
/// at a time, `dot` of the run's values: zero for a run of none.
pub(crate) fn group_dots<T: Element + Output>(
    (a, b): (&[T], &[T]),
    (run, groups): (usize, usize),
    dot: fn(&[T], &[T]) -> T,
) -> Vec<T> {
    grouped(groups, run, |k| {
        let span = k * run..(k + 1) * run;
        dot(&a[span.clone()], &b[span])
    })
}

/// For each of the runs of `run` positions, `g` and `x` laid out a run at a
/// time, `-(Σ g x)` over the run over `y[k] z`, the value of `T` nearest it:
/// with `z = y[k]`, where `scale` is none, the gradient of `x / y` in its
/// divisor, and otherwise `z = scale`. Where a value is not finite or the
/// divisor is zero, it is what the formula has there, an infinity, NaN or a
/// zero. A float64 run's products' errors are fused multiply-adds where the
/// CPU has them, the same to the bit.
pub(crate) fn divisor_slopes<T: Element + Output>(
    (g, x): (&[T], &[T]),
    (y, scale): (&[T], Option<f64>),
    run: usize,
) -> Vec<T> {
    let fma = super::splits_fused();
    let chunk = (8192 / run.max(1)).max(1);
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, chunk, &|start, part| {
            let span = start * run..(start + part.len()) * run;
            let operands = (&g[span.clone()], &x[span], &y[start..start + part.len()]);
            if fma && !T::PLAIN {
                // SAFETY: where `fma` the CPU has avx2 and fma, or the target a
                // fused multiply-add of its own.
                #[allow(unused_unsafe)]
                return unsafe { ratios_fma(operands, (scale, run), part) };
            }
            ratios::<T, false>(operands, (scale, run), part);
        });
    };
    // SAFETY: the chunks cover the output, and a run writes each element.
    unsafe { crate::ops::map::build_vec(y.len(), fill) }
}

/// [`ratios`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn ratios_fma<T: Element + Output>(
    operands: (&[T], &[T], &[T]),
    how: (Option<f64>, usize),
    out: &mut [MaybeUninit<T>],
) {
    ratios::<T, true>(operands, how, out);
}

/// A part of [`divisor_slopes`]. For float32 with a term a position, first
/// the plain quotient of its two products, rounded once where each is exact
/// and twice where a large `scale` rounds the divisor's: a pass without
/// branches, and then the terms it does not settle.
#[inline(always)]
fn ratios<T: Element + Output, const FMA: bool>(
    (g, x, y): (&[T], &[T], &[T]),
    (scale, run): (Option<f64>, usize),
    out: &mut [MaybeUninit<T>],
) {
    if run == 0 {
        out.iter_mut().for_each(|cell| {
            cell.write(T::narrow(0.0));
        });
        return;
    }
    // The divisor's second factor.
    let factor = |c: f64| scale.unwrap_or(c);
    // The plain quotient and whether its bound settles it.
    let plain = |a: T, b: T, c: T| {
        let c = c.wide();
        let value = -(a.wide() * b.wide()) / (c * factor(c));
        let (narrow, clear) = T::settle_lanes(value, 0.0, value.abs() * 2f64.powi(-51));
        let size = value.abs();
        let ordinary = (size == 0.0) | ((size >= 2f64.powi(-900)) & (size <= 2f64.powi(900)));
        (narrow, clear & ordinary)
    };
    // For float64 with fused multiply-adds, the quotient of the two exact
    // products, its exact remainder, and what is left over the divisor's
    // square, which the bound allows eight roundings for and takes four.
    let pair = |a: T, b: T, c: T| {
        let (a, b, c) = (a.wide(), b.wide(), c.wide());
        let z = factor(c);
        let (p, s) = (a * b, c * z);
        let (e, es) = (a.mul_add(b, -p), c.mul_add(z, -s));
        let q = p / s;
        let r = (-q).mul_add(s, p);
        let t = ((r + e) - q * es) / s;
        let (value, rest) = two_sum(-q, -t);
        let bound = ((r.abs() + e.abs() + (q * es).abs()) / s + t.abs()) * 2f64.powi(-50);
        let (narrow, clear) = T::settle_lanes(value, rest, bound);
        let in_range = |v: f64| (v.abs() >= 2f64.powi(-900)) & (v.abs() <= 2f64.powi(900));
        (narrow, clear & in_range(p) & in_range(s) & in_range(q))
    };
    if (T::PLAIN || FMA) && run == 1 {
        let pass = |a, b, c| {
            if T::PLAIN {
                plain(a, b, c)
            } else {
                pair(a, b, c)
            }
        };
        let mut rest = false;
        for (((cell, &a), &b), &c) in out.iter_mut().zip(g).zip(x).zip(y) {
            let (value, settled) = pass(a, b, c);
            cell.write(value);
            rest |= !settled;
        }
        if rest {
            for (k, cell) in out.iter_mut().enumerate() {
                if !pass(g[k], x[k], y[k]).1 {
                    let y = y[k].wide();
                    let divisor = (y, factor(y));
                    cell.write(negated_ratio::<T, FMA>(&g[k..k + 1], &x[k..k + 1], divisor));
                }
            }
        }
        return;
    }
    for (k, cell) in out.iter_mut().enumerate() {
        let span = k * run..(k + 1) * run;
        let divisor = (y[k].wide(), factor(y[k].wide()));
        cell.write(negated_ratio::<T, FMA>(&g[span.clone()], &x[span], divisor));
    }
}

/// For each of the runs of `run` positions, `g` and `x` laid out a run at a
/// time, the gradient of `fmod` in its divisor `y[k]` -- or with `floored`
/// of `remainder` -- `-(Σ g q)` over the run, `q` the whole quotient the
/// convention takes, the value `nearest` rounds it to: each `q` exact, and
/// each product with it split exactly and carried; where the bound cannot
/// say, or a quotient reaches `2^50`, in whole numbers. A value that is not
/// finite, or a zero divisor, makes the formula's: NaN where the dividend is
/// infinite or the divisor zero, whose remainder is NaN. The operands come
/// as the float64s that hold them -- a dividend past what one holds, an
/// int64, as the nearest in `x` and what that lacks in `low`, which is empty
/// where none does -- and each value as the float64 that holds it, so that
/// one build serves every dtype.
pub(crate) fn modulus_slopes(
    (g, (x, low)): (&[f64], (&[f64], &[f64])),
    y: &[f64],
    (run, floored): (usize, bool),
    nearest: Nearest,
) -> Vec<f64> {
    grouped(y.len(), run, |k| {
        let span = k * run..(k + 1) * run;
        let dividends = (&x[span.clone()], low.get(span.clone()).unwrap_or(&[]));
        modulus_slope(&g[span], dividends, (y[k], floored), nearest)
    })
}

/// What the dividend `x + low` leaves over the divisor `y`, exactly, as the
/// two floats and the multiple of `y` that sum to it: the remainder of each
/// part, exact and of its sign, and `y` as often as takes their sum to the
/// side of zero the convention keeps -- the divisor's where `floored`, and
/// otherwise the dividend's -- short of a whole `y` from it.
fn whole_remainder((x, low): (f64, f64), (y, floored): (f64, bool)) -> (f64, f64, f64) {
    let (first, second) = (x % y, if low == 0.0 { 0.0 } else { low % y });
    let side = if floored { y } else { x }.signum();
    let (high, error) = two_sum(first, second);
    // The sum on that side, and one divisor there: a pair as a two-sum
    // leaves it compares as its value does.
    let (sum, one) = ((high * side, error * side), y.abs());
    let turns = if sum >= (one, 0.0) {
        -1.0
    } else if high * side >= 0.0 {
        return (first, second, 0.0);
    } else if sum >= (-one, 0.0) {
        1.0
    } else {
        2.0
    };
    (first, second, turns * side * y.signum())
}

/// The whole quotient of the dividend `x + low` by `y` that `fmod` takes, or
/// with `floored` `remainder`: from the exact remainder, each part's
/// `(part - r) / y` to the nearest whole number -- exact while the quotient
/// lies below `2^51`, where the two roundings on the way cannot carry it a
/// half from that number -- less the divisors the remainder took in. Past
/// that, about the quotient; NaN where the remainder is.
fn whole_quotient((x, low): (f64, f64), how: (f64, bool)) -> f64 {
    let y = how.0;
    if !x.is_finite() || y == 0.0 || y.is_nan() {
        return f64::NAN;
    }
    let (first, second, turns) = whole_remainder((x, low), how);
    let q = ((x - first) / y).round();
    if q.abs() < 2f64.powi(51) {
        q + ((low - second) / y).round() - turns
    } else {
        q
    }
}

/// What a part of a run carries: its terms' total, and whether a term is not
/// finite, every one is an exact zero, and every product is exact as split.
type Scan = (Carried, bool, bool, bool);

/// One run of [`modulus_slopes`], a long one in parts side by side, their
/// totals merged in order; a run of none sums to `+0`.
#[inline(never)]
fn modulus_slope(g: &[f64], (x, low): (&[f64], &[f64]), how: (f64, bool), nearest: Nearest) -> f64 {
    if g.is_empty() {
        return 0.0;
    }
    let dividend = |i: usize| (x[i], low.get(i).copied().unwrap_or(0.0));
    let ordinary = |v: f64| (2f64.powi(-900)..=2f64.powi(900)).contains(&v.abs());
    let scan = |start: usize, part: &[f64]| -> Scan {
        let mut total = Carried::default();
        let (mut special, mut zeros, mut clear) = (false, true, true);
        for (i, &a) in part.iter().enumerate() {
            let q = whole_quotient(dividend(start + i), how);
            special |= !a.is_finite() || q.is_nan();
            // A zero factor makes an exact zero; any other product is exact
            // only where its error splits off exactly.
            let zero = a == 0.0 || q == 0.0;
            zeros &= zero;
            let p = if zero { 0.0 } else { a * q };
            clear &= q.abs() < 2f64.powi(50) && (zero || ordinary(p));
            let error = if zero {
                0.0
            } else {
                error_of::<false>(a, q, p)
            };
            total = (total.merge(exactly(p))).merge(exactly(error));
        }
        (total, special, zeros, clear)
    };
    let combine = |(t, s, z, c): Scan, (u, r, w, d): Scan| (t.merge(u), s | r, z & w, c & d);
    let start = (Carried::default(), false, true, true);
    let (total, special, zeros, clear) =
        crate::ops::map::par_fold_chunks(g, 1 << 15, start, &scan, &combine);
    let terms = || g.iter().enumerate().map(|(i, &a)| (a, dividend(i)));
    if special || zeros {
        // The formula's: NaN or an infinity, or a zero signed as the sum of
        // its terms' zeros, `-g q`. Beside an infinity the finite terms
        // change nothing, though one be past the floats: so each finite
        // factor is brought within one, which keeps a zero and every sign.
        let within = |v: f64| v.clamp(-1.0, 1.0);
        let term = |(a, x): (f64, (f64, f64))| {
            let a = if a.is_infinite() { a } else { within(a) };
            -(a * within(whole_quotient(x, how)))
        };
        return (nearest.narrow)(terms().map(term).sum::<f64>());
    }
    let (value, rest) = two_sum(total.sum, total.error);
    match (clear && ordinary(value)).then(|| (nearest.settle)(-value, -rest, total.slack)) {
        Some(Some(settled)) => settled,
        _ => exact_modulus_slope(terms().collect(), how, nearest),
    }
}

/// [`modulus_slope`] in whole numbers, of the terms' incoming gradients and
/// dividends: `-(Σ g q)` from the exact quotients, and past `2^50`, where a
/// quotient may not be a float, as `Σ (g r - g x) / y` for the exact
/// remainder `r`.
#[cold]
#[inline(never)]
fn exact_modulus_slope(terms: Vec<(f64, (f64, f64))>, how: (f64, bool), nearest: Nearest) -> f64 {
    let total = |products: Vec<(f64, f64)>| Total::of_products(products).expect("finite values");
    let whole: Vec<_> = (terms.iter())
        .map(|&(a, x)| (-a, whole_quotient(x, how)))
        .collect();
    if whole.iter().all(|(_, q)| q.abs() < 2f64.powi(50)) {
        return (nearest.exact)(total(whole), 1);
    }
    let y = how.0;
    let left = terms.iter().flat_map(|&(a, (x, low))| {
        let (first, second, turns) = whole_remainder((x, low), how);
        [(-a, x), (-a, low), (a, first), (a, second), (a, turns * y)]
    });
    (nearest.quotient)(total(left.collect()), total(vec![(y, 1.0)]))
}

/// A term of a slope's sum at one position, `g` times the slope, as a pair
/// gives it.
#[derive(Clone, Copy)]
pub(super) enum Term {
    /// Exactly the product of the two floats.
    Exact(f64, f64),
    /// Within `bound` of `value + rest`, a two-sum's pair.
    Pair(f64, f64, f64),
    /// Not finite: NaN or an infinity, which the sum then is.
    Special(f64),
    /// Past what a pair holds: in whole numbers only.
    Open,
}

/// `p q` as a term: exact, or not finite.
pub(super) fn exact_term(p: f64, q: f64) -> Term {
    let product = p * q;
    if product.is_finite() {
        Term::Exact(p, q)
    } else {
        Term::Special(product)
    }
}

/// A binary op whose operand, broadcast, gathers the sum of its slope's
/// terms: the slope in the first operand, or in the second.
#[derive(Clone, Copy)]
pub enum Summed {
    /// `logaddexp`'s, or where not `natural` `logaddexp2`'s: `g` times the
    /// operand's share of the sum.
    Share(bool),
    /// `hypot`'s, `g x / hypot(x, y)` in `x`.
    Hypot,
    /// `xlogy`'s, `g log y` in `x` and `g x / y` in `y`.
    Xlogy,
    /// `atan2(y, x)`'s, `g x / (x² + y²)` in `y` and `-g y / (x² + y²)` in
    /// `x`.
    Atan2,
    /// `pow`'s, `g e b^(e - 1)` in the base `b` and `g b^e log b` in the
    /// exponent `e`.
    Pow,
    /// `x / y`'s in `x`, `g / y`: `y` the second operand, or where the flag
    /// is set an int64 past what a float64 holds, the second its float64
    /// and the first what that lacks of it.
    Quotient(bool),
    /// `x 2^n`'s in `x`, `g 2^n`, for a whole `n`.
    Ldexp,
}

impl Summed {
    /// The term at the operands `(a, b)` and the incoming `g`, of the slope
    /// in the `second` operand or the first, as the op's own slope takes
    /// its conventions.
    fn term(self, (a, b, g): (f64, f64, f64), second: bool) -> Term {
        let (x, y) = if second { (b, a) } else { (a, b) };
        match self {
            Self::Share(natural) => share_term(x, y, g, natural),
            Self::Hypot => hypot_term(x, y, g),
            Self::Xlogy => xlogy_term(a, b, g, second),
            Self::Atan2 => atan2_term(a, b, g, second),
            Self::Pow => pow_term(a, b, g, second),
            Self::Quotient(split) => quotient_term(g, (b, if split { a } else { 0.0 })),
            Self::Ldexp => ldexp_term(g, b),
        }
    }

    /// A term that is no one product, as the exact products of what is
    /// rational in it -- over the run's one `y`, `xlogy`'s in `y`; `pow`'s in
    /// the base where `b^(e - 1)` is; and `g` itself for the larger operand's
    /// share, one less the other's -- and what is left at its key: the size
    /// of the difference for a share, below zero where that is half of it,
    /// and else the operands.
    fn split(
        self,
        (a, b, g): (f64, f64, f64),
        second: bool,
        exact: &mut Vec<Scaled>,
        parts: &mut Vec<Keyed>,
    ) {
        let alone = |g: f64| ([g, 1.0, 1.0, 1.0], 0);
        match self {
            Self::Share(_) => {
                let (Pair(t, rest), half) = if second { apart(b, a) } else { apart(a, b) };
                let side = if (t < 0.0) == half { 1.0 } else { -1.0 };
                if t > 0.0 {
                    exact.push(alone(g));
                }
                let g = if t > 0.0 { -g } else { g };
                parts.push(((side * t, side * rest), alone(g)));
            }
            Self::Xlogy if second => exact.push(([g, a, 1.0, 1.0], 0)),
            Self::Ldexp => exact.push(([g, 1.0, 1.0, 1.0], power_within(b))),
            Self::Pow if !second && let Some(terms) = pow_rational(a, b, g) => exact.extend(terms),
            _ => parts.push(((a, b), alone(g))),
        }
    }

    /// The `y` of the exponential `e^-y` in the part at `key`, to `l` limbs
    /// below the point, where it has one.
    fn depth(self, (a, b): (f64, f64), second: bool, l: usize) -> Option<Depth> {
        match self {
            Self::Share(natural) => {
                let (size, half) = (Pair(a, b), a < 0.0);
                let size = if half { size.neg() } else { size };
                let mut y = share_depth(size, natural, l);
                y.e += i64::from(half);
                Some((y, false))
            }
            Self::Pow => Some(pow_depth(a, b, second, l)),
            _ => None,
        }
    }

    /// The size of the part at `key` [`Summed::split`] leaves, its
    /// exponential `decay` where it has one, to `l` limbs and some, well
    /// within 2^-(64 l - 88) of itself, and whether it is below zero.
    fn wide(self, (a, b): (f64, f64), second: bool, decay: Option<Wide>, l: usize) -> (Wide, bool) {
        let (x, y) = if second { (b, a) } else { (a, b) };
        // `1 / √(x² + y²)`.
        let root = |x: f64, y: f64| {
            let square = Total::of_scaled(&[([x, x, 1.0, 1.0], 0), ([y, y, 1.0, 1.0], 0)]);
            inverse_root(&square, l + 1)
        };
        match self {
            // The smaller operand's share, `u / (1 + u)`.
            Self::Share(_) => {
                let u = decay.expect("a share's");
                let whole = Wide::of(1.0).plus(&u, false, l + 1);
                (u.times(&reciprocal(&whole, l + 1), l + 1), false)
            }
            Self::Hypot => (Wide::of(x.abs()).times(&root(x, y), l + 1), x < 0.0),
            Self::Xlogy => log_wide(b, l + 1),
            Self::Atan2 => {
                let num = if second { -a } else { b };
                let inverse = root(a, b);
                let w = Wide::of(num.abs()).times(&inverse.times(&inverse, l + 1), l + 1);
                (w, num < 0.0)
            }
            Self::Pow => pow_wide(a, b, second, &decay.expect("a power's"), l + 1),
            Self::Quotient(split) => {
                let low = if split { a } else { 0.0 };
                let size = Wide::of(b.abs());
                let size = size.plus(&Wide::of(low.abs()), (low < 0.0) != (b < 0.0), l + 1);
                (reciprocal(&size, l + 1), b < 0.0)
            }
            Self::Ldexp => unreachable!("every term is an exact product"),
        }
    }
}

/// Four factors and a power of two, an exact product as
/// [`Total::of_scaled`] adds it.
type Scaled = ([f64; 4], i32);

/// `logaddexp`'s slope in `x` times `g`, or `logaddexp2`'s, as a term:
/// [`share_slope`]'s pair and bound, and its exact limits -- `g / 2` at
/// equal operands, at an infinite operand the share's limit, a zero or
/// infinite `g` that times one. Past 1000 apart, 2200 for base two, `u`
/// lies below 2^-1442: the larger's slope is `g` within `|g| 2^-1000`, and
/// the smaller's within the least subnormal of zero, but where `g` may
/// bring it back.
///
/// [`share_slope`]: super::activation::share_slope
fn share_term(x: f64, y: f64, g: f64, natural: bool) -> Term {
    let least = power_of_two(-1074);
    if x == y {
        return exact_term(g, if x == f64::NEG_INFINITY { 0.0 } else { 0.5 });
    }
    let (Pair(t, rest), _) = apart(x, y);
    if !t.is_finite() || g == 0.0 || !g.is_finite() {
        let share = if t.is_nan() {
            f64::NAN
        } else if t == f64::NEG_INFINITY {
            0.0
        } else {
            1.0
        };
        return exact_term(g, share);
    }
    // Clear of the products' splits overflowing, and of their parts'
    // falling among the subnormals.
    if !(2f64.powi(-900)..=2f64.powi(960)).contains(&g.abs()) {
        return Term::Open;
    }
    let larger = t > 0.0;
    let m = if larger {
        Pair(t, rest)
    } else {
        Pair(-t, -rest)
    };
    if m.0 > if natural { 1000.0 } else { 2200.0 } {
        if larger {
            return Term::Pair(g, 0.0, g.abs() * 2f64.powi(-1000) + least);
        }
        let size = g.abs().log2() - m.0 * if natural { LOG2_E.0 } else { 1.0 };
        return if size < -1080.0 {
            Term::Pair(0.0, 0.0, least)
        } else {
            Term::Open
        };
    }
    // Scaled down by `u`'s power of two, each part rounds among the
    // subnormals by at most half the least one, twice.
    let (value, rest) = share_pair(m, g, larger, natural);
    Term::Pair(value, rest, value.abs() * 2f64.powi(-90) + 4.0 * least)
}

/// `x - y` as an exact pair, or half of it, and that it is, where two floats
/// lie further apart than the largest.
fn apart(x: f64, y: f64) -> (Pair, bool) {
    let (t, rest) = two_difference(x, y);
    if t.is_infinite() && x.is_finite() && y.is_finite() {
        let (t, rest) = two_sum(0.5 * x, -0.5 * y);
        return (Pair(t, rest), true);
    }
    (Pair(t, rest), false)
}

/// `xlogy`'s slope times `g` as a term: in `x`, `g log y` -- `log y` the
/// pair [`xlogy_of`] takes, within some 2^-96, and 2^-90 allowed for the
/// product -- and in `y`, `g x / y`, `g x` exactly over `y` within some
/// 2^-100, 2^-96 allowed. Their conventions as the slopes' own: in `x`,
/// where `log y` or `g` is not a finite nonzero, the plain product, never a
/// float other than zero but as infinite or NaN as it is; in `y`, zero
/// times `g` where `x` is zero, the plain `g (x / y)` where a value is not
/// finite or `y` is zero, and a zero `g` that of the quotient's sign.
///
/// [`xlogy_of`]: super::activation::xlogy_of
fn xlogy_term(x: f64, y: f64, g: f64, in_y: bool) -> Term {
    let inside = |v: f64| (2f64.powi(-900)..=2f64.powi(900)).contains(&v.abs());
    let (value, rest, share) = if in_y {
        if x == 0.0 && !y.is_nan() {
            return exact_term(0.0, g);
        }
        if !(x.is_finite() && y.is_finite() && g.is_finite()) || y == 0.0 {
            return exact_term(g * (x / y), 1.0);
        }
        if g == 0.0 {
            return Term::Exact(g, x.signum() * y.signum());
        }
        let gx = g * x;
        if !inside(gx) {
            return Term::Open;
        }
        let q = Pair(gx, error_of::<false>(g, x, gx)).div::<false>(Pair(y, 0.0));
        let (value, rest) = two_sum(q.0, q.1);
        (value, rest, 2f64.powi(-96))
    } else {
        if !(g != 0.0 && g.is_finite() && y > 0.0 && y.is_finite() && y != 1.0) {
            return exact_term(g * y.ln(), 1.0);
        }
        let product = Pair(g, 0.0).mul::<false>(ln_pair(Pair(y, 0.0), false));
        let (value, rest) = two_sum(product.0, product.1);
        (value, rest, 2f64.powi(-90))
    };
    if inside(value) {
        Term::Pair(value, rest, value.abs() * share)
    } else {
        Term::Open
    }
}

/// `hypot`'s slope in `x` times `g` as a term: [`hypot_slope`]'s pair and
/// bound, and the slope itself -- a signed zero, or not finite -- where `x`
/// or `g` is zero or a value is not finite.
fn hypot_term(x: f64, y: f64, g: f64) -> Term {
    if let Some((value, rest, bound)) = hypot_pair(x, y, g) {
        return Term::Pair(value, rest, bound);
    }
    if x == 0.0 || g == 0.0 || !(x.is_finite() && y.is_finite() && g.is_finite()) {
        return exact_term(hypot_slope::<f64, f64>(x, y, g), 1.0);
    }
    Term::Open
}

/// `atan2(y, x)`'s slope times `g` as a term, in `y` -- or in `x` where
/// `in_x` -- with the conventions of [`atan2_slope_y`]: NaN beside a NaN
/// and at the origin, zero times `g` at an infinity, and the numerator
/// times `g` where it, or `g`, is zero, or `g` is infinite. Otherwise, the
/// operands and `g` within 2^±480, `g` times the numerator exactly over the
/// sum of the squares as a pair, within some 2^-103, 2^-96 allowed.
///
/// [`atan2_slope_y`]: super::activation::atan2_slope_y
fn atan2_term(y: f64, x: f64, g: f64, in_x: bool) -> Term {
    let num = if in_x { -y } else { x };
    if y.is_nan() || x.is_nan() || g.is_nan() || (x == 0.0 && y == 0.0) {
        return Term::Special(f64::NAN);
    }
    if x.is_infinite() || y.is_infinite() {
        return exact_term(0.0, g);
    }
    if num == 0.0 || g == 0.0 || g.is_infinite() {
        return exact_term(num, g);
    }
    let inside = |v: f64| v == 0.0 || (2f64.powi(-480)..=2f64.powi(480)).contains(&v.abs());
    if !(inside(x) && inside(y) && inside(g)) {
        return Term::Open;
    }
    let square = |v: f64| Pair(v * v, error_of::<false>(v, v, v * v));
    let gn = g * num;
    let q = Pair(gn, error_of::<false>(g, num, gn)).div::<false>(square(x).add(square(y)));
    let (value, rest) = two_sum(q.0, q.1);
    if (2f64.powi(-960)..=2f64.powi(960)).contains(&value.abs()) {
        Term::Pair(value, rest, value.abs() * 2f64.powi(-96))
    } else {
        Term::Open
    }
}

/// `x / y`'s slope in `x` times `g` as a term, `g / y` for `y = high +
/// low`: where a value is not finite, or `g` or `y` is zero, the quotient
/// itself -- NaN, an infinity, or a zero signed as it is; where `low` is
/// not zero, a whole number past what a float64 holds, in whole numbers
/// only; and otherwise, the operands and the quotient within 2^±900, `g`
/// exactly over `y` as a pair, within some 2^-100, 2^-96 allowed.
fn quotient_term(g: f64, (high, low): (f64, f64)) -> Term {
    if g == 0.0 || high == 0.0 || !g.is_finite() || !high.is_finite() {
        return exact_term(g / high, 1.0);
    }
    let inside = |v: f64| (2f64.powi(-900)..=2f64.powi(900)).contains(&v.abs());
    if low != 0.0 || !(inside(g) && inside(high) && inside(g / high)) {
        return Term::Open;
    }
    let q = Pair(g, 0.0).div::<false>(Pair(high, 0.0));
    let (value, rest) = two_sum(q.0, q.1);
    Term::Pair(value, rest, value.abs() * 2f64.powi(-96))
}

/// The whole power of two `n` as `ldexp` takes it, where past 2200 either way
/// every float64 has left the floats.
fn power_within(n: f64) -> i32 {
    n.clamp(-2200.0, 2200.0) as i32
}

/// `x 2^n`'s slope in `x` times `g` as a term, `g 2^n`: a float while it lies
/// within 2^±960, a zero or not finite as `g` is, and otherwise in whole
/// numbers only.
fn ldexp_term(g: f64, n: f64) -> Term {
    if g == 0.0 || !g.is_finite() {
        return exact_term(g, 1.0);
    }
    let value = libm::scalbn(g, power_within(n));
    if (2f64.powi(-960)..=2f64.powi(960)).contains(&value.abs()) {
        Term::Exact(value, 1.0)
    } else {
        Term::Open
    }
}

/// `Σ g / y` over the `parts` of a run, `(a, b)` and what `g` sums to there,
/// every value finite, rounded by `round`: `y` the float `b`, or where
/// `split` the whole number `b + a`. Each divisor is taken apart into its odd
/// part and a power of two, the values over each odd part summed exactly,
/// and the sums brought over the product of those parts: one whole fraction,
/// which says even where the sum is a halfway point exactly, as a sum of
/// quotients may be.
#[cold]
#[inline(never)]
fn exact_quotients(parts: &[Gathered], split: bool, round: Quotient) -> f64 {
    // Each value's divisor's odd part, its sign, and its digits and their
    // place, the divisor's power of two taken out.
    let mut placed: Vec<Placed> = Vec::new();
    for &((a, b), ref values) in parts {
        let Some(high) = Exact::float(b).filter(|high| high.magnitude != 0) else {
            continue;
        };
        let (negative, digits, power) = if split && a != 0.0 {
            let whole = b as i128 + a as i128;
            (whole < 0, whole.unsigned_abs() as u64, 0)
        } else {
            (high.negative, high.magnitude, high.exponent)
        };
        let zeros = digits.trailing_zeros();
        for &(value, at) in values {
            if let Some(value) = Exact::float(value) {
                placed.push((
                    digits >> zeros,
                    value.negative != negative,
                    value.magnitude,
                    value.exponent + at - power - zeros as i32,
                ));
            }
        }
    }
    placed_quotients(&placed, round)
}

/// For each of `groups` runs of `run` positions, `g`, `a` and `b` laid out
/// a run at a time, the sum over the run of `summed`'s slope in the
/// `second` operand or the first times `g`, the value `nearest` rounds it
/// to: the terms carried as pairs and settled once by the bound, a long run
/// in parts side by side; where that cannot say, or a term lies past a
/// pair, every term of the run in whole numbers. A term that is not finite
/// makes the sum the float64 sum of those that are not. The operands come
/// as the float64s that hold them, and each sum as the float64 that holds
/// it, so that one build serves every dtype.
pub(crate) fn summed_slopes(
    (g, a, b): (&[f64], &[f64], &[f64]),
    (run, groups): (usize, usize),
    how: (Summed, bool),
    nearest: Nearest,
) -> Vec<f64> {
    grouped(groups, run, |k| {
        let span = k * run..(k + 1) * run;
        let operands = (&a[span.clone()], &b[span.clone()]);
        summed_slope(&g[span], operands, how, nearest)
    })
}

/// What a part of a run carries: its terms' total, the sum of those not
/// finite and whether there is one, whether a term lies past the pairs,
/// and whether every term is a zero below zero.
type Run = (Carried, f64, bool, bool, bool);

/// One run of [`summed_slopes`]; a run of none sums to `+0`.
#[inline(never)]
pub(crate) fn summed_slope(
    g: &[f64],
    (a, b): (&[f64], &[f64]),
    how: (Summed, bool),
    nearest: Nearest,
) -> f64 {
    if g.is_empty() {
        return 0.0;
    }
    let ordinary = |v: f64| (2f64.powi(-960)..=2f64.powi(960)).contains(&v.abs());
    let scan = |start: usize, part: &[f64]| -> Run {
        let mut run: Run = (Carried::default(), 0.0, false, false, true);
        for (k, &gk) in part.iter().enumerate() {
            let operands = (a[start + k], b[start + k], gk);
            match how.0.term(operands, how.1) {
                Term::Exact(p, q) => {
                    // A zero factor makes an exact zero; any other product is
                    // exact where its error splits off exactly.
                    let product = p * q;
                    let zero = p == 0.0 || q == 0.0;
                    run.4 &= zero && product.is_sign_negative();
                    run.3 |= !(zero || ordinary(product));
                    if !zero {
                        let error = error_of::<false>(p, q, product);
                        run.0 = run.0.merge(exactly(product)).merge(exactly(error));
                    }
                }
                Term::Pair(sum, error, slack) => {
                    run.4 = false;
                    run.0 = run.0.merge(Carried { sum, error, slack });
                }
                Term::Special(value) => {
                    run.1 += value;
                    run.2 = true;
                }
                Term::Open => {
                    run.3 = true;
                    run.4 = false;
                }
            }
        }
        run
    };
    let combine =
        |(t, s, n, o, z): Run, (u, r, m, p, w): Run| (t.merge(u), s + r, n | m, o | p, z & w);
    let start: Run = (Carried::default(), 0.0, false, false, true);
    let (total, special, any_special, open, negative) =
        crate::ops::map::par_fold_chunks(g, 1 << 13, start, &scan, &combine);
    if any_special {
        return (nearest.narrow)(special);
    }
    if !open {
        if total.sum == 0.0 && total.error == 0.0 && total.slack == 0.0 {
            // Every term exact, and their total zero: signed as their
            // float64 sum would be.
            return if negative { -0.0 } else { 0.0 };
        }
        let (value, rest) = two_sum(total.sum, total.error);
        if ordinary(value)
            && let Some(settled) = (nearest.settle)(value, rest, total.slack)
        {
            return settled;
        }
    }
    exact_summed_slope(g, (a, b), how, nearest)
}

/// [`summed_slope`] in whole numbers: each exact term as its product, what is
/// rational in any other as [`Summed::split`] gives it, and the rest, the `g`
/// of those at one key added exactly, to more limbs until both ends of what
/// the run may lack round alike; `xlogy`'s in `y` over the one `y` of the
/// run, as the exact sum of `g x` over it. A sum of quotients, where the ends
/// do not settle it, is one whole fraction.
#[cold]
#[inline(never)]
fn exact_summed_slope(
    g: &[f64],
    (a, b): (&[f64], &[f64]),
    (summed, second): (Summed, bool),
    nearest: Nearest,
) -> f64 {
    let over = matches!(summed, Summed::Xlogy) && second;
    let divisor = if over { b[0] } else { 1.0 };
    let mut exact = Vec::new();
    let mut parts = Vec::new();
    for ((&g, &a), &b) in g.iter().zip(a).zip(b) {
        let operands = (a, b, g);
        match summed.term(operands, second) {
            Term::Exact(p, q) => exact.push(([p, q, divisor, 1.0], 0)),
            _ => summed.split(operands, second, &mut exact, &mut parts),
        }
    }
    let parts = gathered(&parts);
    let wides = |l: usize, put: &mut Put<'_>| {
        let depths = parts
            .iter()
            .map(|&(key, _)| summed.depth(key, second, l + 1));
        let decays = decays(depths.collect(), l + 1);
        for (&(key, ref factors), decay) in parts.iter().zip(decays) {
            let (w, below) = summed.wide(key, second, decay, l);
            let side = if below { -1.0 } else { 1.0 };
            let signed: Vec<_> = factors.iter().map(|&(g, at)| (side * g, at)).collect();
            let sizes: Vec<_> = factors.iter().map(|&(g, at)| (g.abs(), at)).collect();
            put(&w, &signed, &sizes);
        }
    };
    let fraction = |_: (f64, f64), _: bool| match summed {
        Summed::Quotient(split) => Some(exact_quotients(&parts, split, nearest.quotient)),
        _ => None,
    };
    let divisor = [([divisor, 1.0, 1.0, 1.0], 0)];
    settled_ratio_or(
        &exact,
        (&[], &[]),
        &wides,
        &divisor,
        nearest.quotient,
        &fraction,
    )
}

/// An exact value carried as itself.
fn exactly(value: f64) -> Carried {
    Carried {
        sum: value,
        error: 0.0,
        slack: 0.0,
    }
}

/// `each(k)` for each of `groups` runs of `run` positions, side by side:
/// zero where a run has none.
fn grouped<T: Output>(groups: usize, run: usize, each: impl Fn(usize) -> T + Sync) -> Vec<T> {
    // Some 8192 positions a task.
    let chunk = (8192 / run.max(1)).max(1);
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, chunk, &|start, part| {
            for (k, cell) in part.iter_mut().enumerate() {
                cell.write(if run == 0 {
                    T::narrow(0.0)
                } else {
                    each(start + k)
                });
            }
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(groups, fill) }
}

/// `-(Σ g x) / (y z)`: the dot carried, settled over the exact pair `y z`,
/// and in whole numbers where the bound cannot say -- or where a product is
/// small enough that its error might have been rounded. An exact zero is
/// signed as the formula signs it: minus the one product, or a longer dot's
/// `+0`, over the divisor.
#[inline(always)]
fn negated_ratio<T: Element + Output, const FMA: bool>(g: &[T], x: &[T], (y, z): (f64, f64)) -> T {
    let error =
        |a: f64, b: f64, product: f64| crate::ops::simd::product_error::<FMA>(a, b, product);
    let pairs = || g.iter().zip(x).map(|(&a, &b)| (a.wide(), b.wide()));
    let divides = |v: f64| v.is_finite() && v != 0.0;
    let (mut finite, mut tiny) = (divides(y) && divides(z), false);
    for (a, b) in pairs() {
        finite &= a.is_finite() & b.is_finite();
        tiny |= (a != 0.0) & (b != 0.0) & ((a * b).abs() < 2f64.powi(-968));
    }
    if !finite {
        return T::narrow(limiting_ratio(pairs().collect(), (y, z)));
    }
    let square = y * z;
    let numerator = if let ([a], [b]) = (g, x) {
        let (a, b) = (a.wide(), b.wide());
        if a == 0.0 || b == 0.0 {
            // The signs alone: `y z` itself may fall below the floats.
            return T::narrow(-(a * b) / (y.signum() * z.signum()));
        }
        let sum = a * b;
        Carried {
            sum,
            error: error(a, b, sum),
            slack: 0.0,
        }
    } else {
        T::carried_dot(g, x)
    };
    let divisor = (square, error(y, z, square));
    match (!tiny).then(|| ratio_settled::<T, FMA>(numerator, divisor)) {
        Some(Some(value)) => T::narrow(-value.widen()),
        _ => exact_negated_ratio(g, x, (y, z)),
    }
}

/// [`negated_ratio`] where a value is not finite or the divisor is zero: NaN,
/// an infinity or a zero, as the formula has it at the exact dot -- its sign,
/// that is, though its products, or `y z`, lie past the floats at either end.
#[cold]
#[inline(never)]
fn limiting_ratio(terms: Vec<(f64, f64)>, (y, z): (f64, f64)) -> f64 {
    let finite = |v: f64| v.is_finite();
    let dot = if terms.iter().all(|&(a, b)| finite(a) && finite(b)) {
        let zero = match terms[..] {
            [(a, b)] => a * b,
            _ => 0.0,
        };
        let total = Total::of_products(terms).expect("finite values");
        total
            .below_zero()
            .map_or(zero, |below| if below { -1.0 } else { 1.0 })
    } else {
        // Beside an infinity the finite terms change nothing, so each finite
        // factor is brought within one, which keeps a zero and every sign.
        let within = |v: f64| {
            if v.is_infinite() {
                v
            } else {
                v.clamp(-1.0, 1.0)
            }
        };
        terms.iter().map(|&(a, b)| within(a) * within(b)).sum()
    };
    -dot / y / z
}

/// `-(Σ g x) / (y z)` in whole numbers, for finite values and a divisor that
/// is not zero: one element of [`divisor_slopes`], rounded to either dtype
/// whatever the terms' own is.
#[cold]
#[inline(never)]
pub(crate) fn exact_negated_ratio<E: Element, T: Output>(
    g: &[E],
    x: &[E],
    (y, z): (f64, f64),
) -> T {
    let terms: Vec<(f64, f64, f64)> = g
        .iter()
        .zip(x)
        .map(|(&a, &b)| (a.wide(), b.wide(), 1.0))
        .collect();
    let ratio = Total::of_terms(&terms).quotient::<T>(Total::of_terms(&[(y, z, 1.0)]));
    T::narrow(-ratio.widen())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Σ g / y` over one run, as the gradient of a broadcast numerator
    /// gathers it, rounded as `nearest` rounds.
    fn quotients(g: &[f64], y: &[f64], nearest: Nearest) -> f64 {
        let how = (Summed::Quotient(false), false);
        summed_slopes((g, y, y), (g.len(), 1), how, nearest)[0]
    }

    #[test]
    fn sums_of_quotients_round_once_and_halfway_ones_to_even() {
        let (wide, single) = (Nearest::of::<f64>(), Nearest::of::<f32>());
        let tiny = 2f64.powi(-53);
        // `1 + 2^-53`, halfway between 1 and the float64 above it, from one
        // divisor and from three: 1, the even one.
        assert_eq!(quotients(&[3.0, 3.0 * tiny], &[3.0, 3.0], wide), 1.0);
        let thirds = [7.0 * tiny, 3.0 - 4.0 * tiny];
        assert_eq!(quotients(&thirds, &[3.0, 3.0], wide), 1.0);
        let fifteenths = [1.0, 1.0, 7.0, tiny];
        assert_eq!(quotients(&fifteenths, &[3.0, 5.0, 15.0, 1.0], wide), 1.0);
        // `1 + 3 2^-53`, halfway above an odd float64: up to the even one.
        let odd = [1.0, 1.0, 7.0, 3.0 * tiny];
        let up = 1.0 + 4.0 * tiny;
        assert_eq!(quotients(&odd, &[3.0, 5.0, 15.0, 1.0], wide), up);
        // A power of two in the divisor changes nothing: 2/6 + 4/20 + 7/15.
        let scaled = [2.0, 4.0, 7.0, 3.0 * tiny];
        assert_eq!(quotients(&scaled, &[6.0, 20.0, 15.0, 1.0], wide), up);
        // Just past the halfway point, the nearer one.
        let past = [3.0, 3.0 * tiny * (1.0 + 2f64.powi(-50))];
        assert_eq!(quotients(&past, &[3.0, 3.0], wide), 1.0 + 2.0 * tiny);
        // Float32's halfway points, `1 + 2^-24` and `1 + 3 2^-24`.
        let half = 2f64.powi(-24);
        assert_eq!(quotients(&[3.0, 3.0 * half], &[3.0, 3.0], single), 1.0);
        let above = quotients(&[3.0, 9.0 * half], &[3.0, 3.0], single);
        assert_eq!(above, 1.0 + 4.0 * half);
        // An ordinary sum, settled by its bound: 1/3 + 1/3 in float64.
        assert_eq!(quotients(&[1.0, 1.0], &[3.0, 3.0], wide), 2.0 / 3.0);
    }

    #[test]
    fn sums_of_quotients_keep_their_zeros_and_specials() {
        let wide = Nearest::of::<f64>();
        // Quotients that cancel exactly make `+0`; negative zeros alone `-0`.
        let zero = quotients(&[1.0, -1.0, 2.0, -2.0], &[3.0, 3.0, 7.0, 7.0], wide);
        assert!(zero == 0.0 && zero.is_sign_positive());
        let zero = quotients(&[-0.0, 0.0], &[3.0, -2.0], wide);
        assert!(zero == 0.0 && zero.is_sign_negative());
        // An infinite divisor's quotient is a zero, a zero divisor's an
        // infinity or NaN, and any of those the float sum takes.
        assert_eq!(quotients(&[1.0, 3.0], &[f64::INFINITY, 3.0], wide), 1.0);
        assert_eq!(quotients(&[1.0, 1.0], &[0.0, 3.0], wide), f64::INFINITY);
        assert!(quotients(&[0.0, 1.0], &[0.0, 3.0], wide).is_nan());
        assert!(quotients(&[f64::NAN, 1.0], &[2.0, 3.0], wide).is_nan());
        // A run of none is `+0`.
        let empty = summed_slopes(
            (&[], &[], &[]),
            (0, 2),
            (Summed::Quotient(false), false),
            wide,
        );
        assert_eq!(empty, vec![0.0, 0.0]);
    }

    #[test]
    fn quotients_past_the_pairs_are_taken_whole() {
        let wide = Nearest::of::<f64>();
        // Subnormal values and divisors, and a divisor past 2^900: each
        // quotient exact here, and their sum.
        let least = f64::from_bits(1);
        assert_eq!(
            quotients(&[least, least], &[least, 0.5], wide),
            1.0 + 2.0 * least
        );
        let large = 2f64.powi(1000);
        assert_eq!(
            quotients(&[large, 3.0 * large], &[large, 3.0 * large], wide),
            2.0
        );
        // `3 / (2^53 + 1)`, the divisor an int64 a float64 cannot hold, as
        // its float64 `2^53` and the rest: `3 2^-53` less three quarters of
        // an ulp, so the float64 below.
        let how = (Summed::Quotient(true), false);
        let split = |g: f64, (high, low): (f64, f64)| {
            summed_slopes((&[g], &[low], &[high]), (1, 1), how, wide)[0]
        };
        let below = 3.0 * 2f64.powi(-53) - 2f64.powi(-104);
        assert_eq!(split(3.0, (2f64.powi(53), 1.0)), below);
        // And taken whole beside an ordinary quotient: `3 / (2^53 + 1)` and
        // `-3 / 2^53` leave minus that quarter ulp's worth, `-3 / (2^53
        // (2^53 + 1))`.
        let pair = summed_slopes(
            (&[3.0, -3.0], &[1.0, 0.0], &[2f64.powi(53), 2f64.powi(53)]),
            (2, 1),
            how,
            wide,
        )[0];
        let exact = -3.0 * 2f64.powi(-106) * (1.0 - 2f64.powi(-53));
        assert_eq!(pair, exact);
    }

    /// `-(Σ g x) / (y z)` over one run, `z` the divisor `y` itself where it is
    /// none, as a divisor broadcast over it gathers its gradient.
    fn divisor_slope<T: Element + Output>(g: &[T], x: &[T], (y, z): (T, Option<f64>)) -> f64 {
        divisor_slopes((g, x), (&[y], z), g.len())[0].wide()
    }

    #[test]
    fn a_divisors_slope_is_past_the_floats_only_where_its_value_is() {
        let two = |k: i32| libm::scalbn(1.0, k);
        // Products and squares that leave the floats, and a quotient that
        // does not: `-(2^k 2^k) / 2^(2k)`, over one position and three.
        for k in [-1070, -600, -500, 500, 600, 1000] {
            let run = [two(k); 3];
            assert_eq!(
                divisor_slope(&run[..1], &run[..1], (two(k), None)),
                -1.0,
                "{k}"
            );
            assert_eq!(divisor_slope(&run, &run, (two(k), None)), -3.0, "{k}");
            let single = two(k / 8) as f32;
            assert_eq!(
                divisor_slope(&[single], &[single], (single, None)),
                -1.0,
                "{k}"
            );
            // Over `y z`, each on its own side of one.
            let k = k.max(-1000);
            let apart = (two(k), Some(two(-k)));
            assert_eq!(divisor_slope(&[two(3)], &[5.0], apart), -40.0, "{k}");
        }
        // Below every float and past the largest, by its sign.
        let zero = divisor_slope(&[two(-600)], &[two(-600)], (-1.0, None));
        assert!(zero == 0.0 && zero.is_sign_negative());
        let zero = divisor_slope(&[-two(-600)], &[two(-600)], (3.0, None));
        assert!(zero == 0.0 && zero.is_sign_positive());
        assert_eq!(
            divisor_slope(&[two(600)], &[-two(600)], (1.0, None)),
            f64::INFINITY
        );
        // An exact zero is minus the one product, or a longer dot's `+0`,
        // over the divisor -- whose own product may be less than any float.
        for (y, z) in [(3.0, None), (two(-600), None), (two(600), None)] {
            for (g, x, negative) in [(0.0, 5.0, true), (-0.0, 5.0, false), (2.0, -0.0, false)] {
                let zero = divisor_slope(&[g], &[x], (y, z));
                assert!(
                    zero == 0.0 && zero.is_sign_negative() == negative,
                    "{g} {x} {y}"
                );
            }
            let zero = divisor_slope(&[1.0, -1.0], &[5.0, 5.0], (y, z));
            assert!(zero == 0.0 && zero.is_sign_negative(), "{y}");
        }
    }

    #[test]
    fn a_divisors_slope_beside_infinities_and_zeros_is_the_formulas() {
        let inf = f64::INFINITY;
        let slope = |g: &[f64], x: &[f64], y: f64| divisor_slope(g, x, (y, None));
        let small = 2f64.powi(-600);
        // Over a zero, an infinity of the sign its exact dot says, though
        // each product is less than any float; NaN for an exact zero.
        assert_eq!(slope(&[small], &[small], 0.0), -inf);
        assert_eq!(slope(&[-small, small], &[small, 0.5 * small], -0.0), inf);
        assert!(slope(&[0.0], &[3.0], 0.0).is_nan());
        assert!(slope(&[1.0, -1.0], &[3.0, 3.0], 0.0).is_nan());
        // Over an infinity a zero of that sign, and NaN for an infinite dot.
        for (g, negative) in [(3.0, true), (-3.0, false)] {
            let zero = slope(&[g, g], &[2.0, 5.0], inf);
            assert!(zero == 0.0 && zero.is_sign_negative() == negative);
        }
        assert!(slope(&[1.0], &[inf], inf).is_nan());
        // An infinite dividend is one however large the divisor's square, and
        // whatever overflows beside it.
        assert_eq!(slope(&[2.0], &[inf], 2f64.powi(600)), -inf);
        assert_eq!(slope(&[-2.0], &[inf], small), inf);
        let large = 2f64.powi(600);
        assert_eq!(slope(&[1.0, -large], &[inf, large], 3.0), -inf);
        assert!(slope(&[1.0, 1.0], &[inf, -inf], 3.0).is_nan());
        assert!(slope(&[0.0, 1.0], &[inf, 1.0], 3.0).is_nan());
        assert!(slope(&[f64::NAN], &[1.0], 3.0).is_nan());
    }

    #[test]
    fn a_scaled_gradient_is_scaled_once_however_far() {
        let nearest = Nearest::of::<f64>();
        let slope = |g: &[f64], n: &[f64]| {
            summed_slopes((g, g, n), (g.len(), 1), (Summed::Ldexp, false), nearest)[0]
        };
        let two = |k: i32| libm::scalbn(1.0, k);
        // Terms a float cannot hold that leave one it can.
        assert_eq!(slope(&[3.0, -3.0, 1.0], &[1100.0, 1100.0, 0.0]), 1.0);
        assert_eq!(
            slope(&[two(-1000), two(-1000)], &[1500.0, 1501.0]),
            3.0 * two(500)
        );
        // Half of the least float twice is that float, and once nothing.
        assert_eq!(slope(&[1.0, 1.0], &[-1075.0, -1075.0]), two(-1074));
        assert_eq!(slope(&[1.0], &[-1075.0]), 0.0);
        // However far an exponent lies, which side of a tie its term leaves.
        let [one, half] = TIE;
        assert_eq!(slope(&[one, half, 1.0], &[0.0, 0.0, -1e18]), ABOVE);
        assert_eq!(slope(&[one, half, -1.0], &[0.0, 0.0, -1e18]), BELOW);
        assert_eq!(slope(&[-1.0, 1.0], &[1e18, 0.0]), -f64::INFINITY);
        // Zeros and specials are the float sum's.
        assert!(slope(&[-0.0, -0.0], &[5.0, 7.0]).is_sign_negative());
        assert!(slope(&[1.0, -1.0], &[5.0, 5.0]).is_sign_positive());
        assert_eq!(slope(&[f64::INFINITY, 1.0], &[-5000.0, 3.0]), f64::INFINITY);
    }

    /// `1 + 2^-52 + 2^-53`, a halfway point whose float64s are `BELOW`, odd,
    /// and `ABOVE`, even: as the sum of two floats.
    const TIE: [f64; 2] = [1.0 + f64::EPSILON, f64::EPSILON / 2.0];
    const BELOW: f64 = 1.0 + f64::EPSILON;
    const ABOVE: f64 = 1.0 + 2.0 * f64::EPSILON;

    /// `summed`'s slope in one first operand `a` beside each of `b`, `g` times
    /// each, gathered; and all of it below zero, which is to mirror it.
    fn slope_beside(summed: Summed, a: f64, b: &[f64], g: &[f64]) -> f64 {
        let nearest = Nearest::of::<f64>();
        let a = vec![a; b.len()];
        let at = |g: &[f64]| summed_slopes((g, &a, b), (b.len(), 1), (summed, false), nearest)[0];
        let negated: Vec<f64> = g.iter().map(|g| -g).collect();
        assert_eq!(at(&negated), -at(g), "{b:?}, {g:?}");
        at(g)
    }

    #[test]
    fn shares_however_far_apart_say_which_side_of_a_tie_they_leave() {
        let [one, half] = TIE;
        for natural in [true, false] {
            let share =
                |x: f64, y: &[f64], g: &[f64]| slope_beside(Summed::Share(natural), x, y, g);
            for far in [5e3, 1e4, 2e4, 1e6, 1e10, 1e16, 1e300] {
                // The larger operand's share is one less next to nothing.
                assert_eq!(share(0.0, &[-far, -2.0 * far], &TIE), BELOW, "{far}");
                assert_eq!(share(0.0, &[-far, -far], &TIE), BELOW, "{far}");
                // The smaller's is more than nothing: the nearer one says.
                let g = [one, half, 1.0];
                assert_eq!(share(0.0, &[-far, -far, 0.75 * far], &g), ABOVE, "{far}");
                assert_eq!(share(0.0, &[-far, -far, 1.25 * far], &g), BELOW, "{far}");
                // Shares at one distance cancel, and leave it to the next.
                let y = [-far, -far, far, far, 1.5 * far];
                assert_eq!(share(0.0, &y, &[one, half, one, half, 1.0]), ABOVE, "{far}");
                assert_eq!(
                    share(0.0, &y, &[one, half, one, half, -1.0]),
                    BELOW,
                    "{far}"
                );
            }
            // Further apart than the largest float, by twice it and half again:
            // the nearer one says.
            let (x, y) = (f64::MAX, -f64::MAX);
            assert_eq!(share(x, &[y, y], &TIE), BELOW);
            let y = [0.5 * y, y, y, y];
            assert_eq!(share(x, &y, &[-0.5, 0.5, one, half]), ABOVE);
            assert_eq!(share(x, &y, &[0.5, -0.5, one, half]), BELOW);
            // A sum of the smaller operand's shares alone is below every
            // float, and a zero of its own sign.
            let zero = share(0.0, &[1e10, 2e10, 1e10], &[1.0, -5.0, -1.0]);
            assert!(zero == 0.0 && zero.is_sign_negative());
        }
    }

    #[test]
    fn powers_however_small_say_which_side_of_a_tie_they_leave() {
        let [one, half] = TIE;
        // `g e b^(e - 1)`: `g` for an exponent of one.
        let slope = |b: f64, e: &[f64], g: &[f64]| slope_beside(Summed::Pow, b, e, g);
        for b in [0.7, 0.5, 0.25, 0.75, 1e-300, 1.0 - f64::EPSILON / 2.0] {
            let scale = 1.0 / -b.log2();
            for far in [2e4, 1e5, 1e6, 1e9, 1e12, 1e300] {
                let far = (far * scale).min(f64::MAX / 4.0);
                let e = [1.0, 1.0, far];
                assert_eq!(slope(b, &e, &[one, half, 1.0]), ABOVE, "{b} ** {far}");
                assert_eq!(slope(b, &e, &[one, half, -1.0]), BELOW, "{b} ** {far}");
                let e = [1.0, 1.0, 1.5 * far, far];
                let g = [one, half, -1e9, 1.0];
                assert_eq!(slope(b, &e, &g), ABOVE, "{b} ** {far} and beyond");
                let g = [one, half, 1e9, -1.0];
                assert_eq!(slope(b, &e, &g), BELOW, "{b} ** {far} and beyond");
            }
        }
        // Above one with a negative exponent, whose slope is below zero.
        assert_eq!(slope(1.5, &[1.0, 1.0, -1e9], &[one, half, 1.0]), BELOW);
        assert_eq!(slope(1.5, &[1.0, 1.0, -1e9], &[one, half, -1.0]), ABOVE);
        // A negative base's odd power.
        assert_eq!(slope(-0.7, &[1.0, 1.0, 1e9], &[one, half, 1.0]), BELOW);
        assert_eq!(
            slope(-0.7, &[1.0, 1.0, 1e9 + 1.0], &[one, half, 1.0]),
            ABOVE
        );
        // Past every float, the largest one says which infinity.
        for (e, sign) in [
            ([1e5, 2e5, 1.0], -1.0),
            ([3e7, 2e7, 1e5], 1.0),
            ([1e300, -1e5, 5e299], 1.0),
        ] {
            let got = slope(1.5, &e, &[1.0, -1.0, -1.0]);
            assert_eq!(got, sign * f64::INFINITY, "{e:?}");
            let got = slope(2.0, &e, &[1.0, -1.0, -1.0]);
            assert_eq!(got, sign * f64::INFINITY, "{e:?}");
        }
        // Whole powers of two that cancel exactly, far past the range.
        let run = &[6001.0 * 2.0, -6000.0, 0.75][..];
        assert_eq!(slope(2.0, &[6000.0, 6001.0, 3.0], run), 9.0);
        // Slopes that cancel, and one far below every float beside them.
        let nearest = Nearest::of::<f64>();
        let how = (Summed::Pow, true);
        let bases = [0.5, 0.5, 0.25];
        for (last, negative) in [(1.0, true), (-1.0, false)] {
            let run = (&[1.0, -1.0, last][..], &bases[..], &[1e6; 3][..]);
            let zero = summed_slopes(run, (3, 1), how, nearest)[0];
            assert!(zero == 0.0 && zero.is_sign_negative() == negative);
        }
    }

    /// `-(Σ g q)` for int64 dividends, each the float64 nearest it and the
    /// rest, over one divisor.
    fn whole_slope(g: &[f64], dividends: &[i64], how: (f64, bool)) -> f64 {
        let x: Vec<f64> = dividends.iter().map(|&v| v as f64).collect();
        let rests = dividends.iter().zip(&x);
        let low: Vec<f64> = rests
            .map(|(&v, &x)| (v as i128 - x as i128) as f64)
            .collect();
        let run = (g.len(), how.1);
        modulus_slopes((g, (&x, &low)), &[how.0], run, Nearest::of::<f64>())[0]
    }

    #[test]
    fn a_dividend_of_two_floats_takes_its_own_whole_quotient() {
        // A sum of whole quotients in integers, which no float rounds: the
        // two parts' remainders sum to less than nothing, to a divisor and
        // more, and to less than minus one, on either side of zero.
        let top = 1i64 << 62;
        for step in [-511i64, -3, -1, 0, 1, 3, 511] {
            for x in [
                top + step,
                -top + step,
                (1 << 53) + step,
                i64::MAX,
                i64::MIN,
            ] {
                for y in [3i64, -3, 5, -5, 7, 640, -(1 << 40), top, -top, i64::MIN] {
                    let (x, y) = (i128::from(x), i128::from(y));
                    let floored = x.div_euclid(y) - i128::from(y < 0 && x.rem_euclid(y) != 0);
                    for (how, q) in [(true, floored), (false, x / y)] {
                        let got = whole_slope(&[1.0], &[x as i64], (y as f64, how));
                        assert_eq!(got, -q as f64, "{x} by {y}, floored {how}");
                        // Beside a term that takes the rounded quotient away,
                        // what is left is what the float lacked, exactly.
                        let near = q as f64;
                        let rest =
                            whole_slope(&[1.0, -near], &[x as i64, y as i64], (y as f64, how));
                        assert_eq!(rest, (near as i128 - q) as f64, "{x} by {y}, floored {how}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_term_past_the_floats_leaves_an_infinity_beside_it() {
        // `1e300 / 1e-20` is past the floats and finite: beside an infinite
        // gradient the sum is that infinity, and a zero gradient's is zero.
        let nearest = Nearest::of::<f64>();
        let slope =
            |g: &[f64]| modulus_slopes((g, (&[7.0, 1e300], &[])), &[1e-20], (2, false), nearest)[0];
        assert_eq!(slope(&[f64::INFINITY, -1.0]), f64::NEG_INFINITY);
        assert_eq!(slope(&[f64::NEG_INFINITY, 1.0]), f64::INFINITY);
        assert!(slope(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(slope(&[f64::NAN, 1.0]).is_nan());
        assert_eq!(slope(&[0.0, 0.0]), 0.0);
    }
}
