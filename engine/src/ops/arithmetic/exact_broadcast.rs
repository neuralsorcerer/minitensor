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
//! slope's terms: each a pair within a bound, carried and settled once, and
//! where that cannot say, every term to more limbs in whole numbers -- those
//! that are rational exactly.

use super::activation::{inverse_wide, log_wide, pow_rational, pow_term, pow_wide, share_pair};
use super::divergence::{Put, ln_pair, rounding, settled_total};
use super::norm::{hypot_pair, hypot_slope, inverse_root};
use super::wide::{Wide, exp_neg, log_2_wide};
use super::{Carried, Element, Output, Total, ratio_settled, two_sum};
use crate::ops::arithmetic::extended::{LN_2, LOG2_E, Pair, error_of};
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
/// divisor is zero, it is the formula's. A float64 run's products' errors
/// are fused multiply-adds where the CPU has them, the same to the bit.
pub(crate) fn divisor_slopes<T: Element + Output>(
    (g, x): (&[T], &[T]),
    (y, scale): (&[T], Option<f64>),
    run: usize,
) -> Vec<T> {
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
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
/// convention takes, the value of `T` nearest it: each `q` exact, and each
/// product with it split exactly and carried; where the bound cannot say,
/// or a quotient reaches `2^50`, in whole numbers. A value that is not
/// finite, or a zero divisor, makes the formula's: NaN where the dividend is
/// infinite or the divisor zero, whose remainder is NaN.
pub(crate) fn modulus_slopes<T: Element + Output>(
    (g, x): (&[T], &[T]),
    y: &[T],
    (run, floored): (usize, bool),
) -> Vec<T> {
    grouped(y.len(), run, |k| {
        let span = k * run..(k + 1) * run;
        modulus_slope(&g[span.clone()], &x[span], (y[k].wide(), floored))
    })
}

/// The whole quotient of `x` by `y` that `fmod` takes, or with `floored`
/// `remainder`: from the exact remainder `r`, `(x - r) / y` to the nearest
/// whole number -- exact while the quotient lies below `2^51`, where the
/// two roundings on the way cannot carry it a half from that number -- and
/// one less where the floored remainder takes `y` in. NaN where the
/// remainder is.
fn whole_quotient(x: f64, (y, floored): (f64, bool)) -> f64 {
    if !x.is_finite() || y == 0.0 || y.is_nan() {
        return f64::NAN;
    }
    let rest = x % y;
    let q = ((x - rest) / y).round();
    if floored && rest != 0.0 && (rest < 0.0) != (y < 0.0) {
        q - 1.0
    } else {
        q
    }
}

/// What a part of a run carries: its terms' total, and whether a term is not
/// finite, every one is an exact zero, and every product is exact as split.
type Scan = (Carried, bool, bool, bool);

/// One run of [`modulus_slopes`], a long one in parts side by side, their
/// totals merged in order; a run of none sums to `+0`.
fn modulus_slope<T: Element + Output>(g: &[T], x: &[T], how: (f64, bool)) -> T {
    if g.is_empty() {
        return T::narrow(0.0);
    }
    let pairs = || g.iter().zip(x).map(|(&a, &b)| (a.wide(), b.wide()));
    let ordinary = |v: f64| (2f64.powi(-900)..=2f64.powi(900)).contains(&v.abs());
    let scan = |start: usize, part: &[T]| -> Scan {
        let mut total = Carried::default();
        let (mut special, mut zeros, mut clear) = (false, true, true);
        for (&a, &b) in part.iter().zip(&x[start..]) {
            let (a, q) = (a.wide(), whole_quotient(b.wide(), how));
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
    if special || zeros {
        // The formula's: NaN or an infinity, or a zero signed as the sum of
        // its terms' zeros -- `-g q`, but for a zero `g` beside a quotient
        // too large for a float, zero signed as the two are.
        let term = |a: f64, q: f64| -(a * if a == 0.0 { q.clamp(-1.0, 1.0) } else { q });
        let terms = pairs().map(|(a, b)| term(a, whole_quotient(b, how)));
        return T::narrow(terms.sum::<f64>());
    }
    let (value, rest) = two_sum(total.sum, total.error);
    match (clear && ordinary(value)).then(|| T::settle(-value, -rest, total.slack)) {
        Some(Some(settled)) => settled,
        _ => exact_modulus_slope(g, x, how),
    }
}

/// [`modulus_slope`] in whole numbers: `-(Σ g q)` from the exact quotients,
/// and past `2^50`, where a quotient may not be a float, as `Σ (g r - g x)
/// / y` for the exact remainder `r`, with `g y` beside it where the floored
/// one took `y` in.
#[cold]
#[inline(never)]
fn exact_modulus_slope<T: Element + Output>(g: &[T], x: &[T], how: (f64, bool)) -> T {
    let pairs = || g.iter().zip(x).map(|(&a, &b)| (a.wide(), b.wide()));
    let total = |products: Vec<(f64, f64)>| Total::of_products(products).expect("finite values");
    if pairs().all(|(_, b)| whole_quotient(b, how).abs() < 2f64.powi(50)) {
        return total(pairs().map(|(a, b)| (-a, whole_quotient(b, how))).collect()).rounded();
    }
    let (y, floored) = how;
    let mut products = Vec::new();
    for (a, b) in pairs() {
        let rest = b % y;
        products.extend([(-a, b), (a, rest)]);
        if floored && rest != 0.0 && (rest < 0.0) != (y < 0.0) {
            products.push((a, y));
        }
    }
    total(products).quotient(total(vec![(y, 1.0)]))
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
        }
    }

    /// A term that is no one product but rational, as exact products: over
    /// the run's one `y`, `xlogy`'s in `y`; and `pow`'s in the base where
    /// `b^(e - 1)` is rational.
    fn rational(self, (a, b, g): (f64, f64, f64), second: bool) -> Option<Vec<Scaled>> {
        match self {
            Self::Xlogy if second => Some(vec![([g, a, 1.0, 1.0], 0)]),
            Self::Pow if !second => pow_rational(a, b, g),
            _ => None,
        }
    }

    /// The size of the slope at `(a, b)` that is not exact, to `l` limbs
    /// and some, well within 2^-(64 l - 88) of itself, and whether it is
    /// below zero. A term [`Summed::rational`] takes never comes here.
    fn wide(self, (a, b): (f64, f64), second: bool, l: usize) -> (Wide, bool) {
        let (x, y) = if second { (b, a) } else { (a, b) };
        // `1 / √(x² + y²)`.
        let root = |x: f64, y: f64| {
            let square = Total::of_scaled(&[([x, x, 1.0, 1.0], 0), ([y, y, 1.0, 1.0], 0)]);
            inverse_root(&square, l + 1)
        };
        match self {
            Self::Share(natural) => (share_wide(x, y, natural, l + 1), false),
            Self::Hypot => (Wide::of(x.abs()).times(&root(x, y), l + 1), x < 0.0),
            Self::Xlogy => log_wide(b, l + 1),
            Self::Atan2 => {
                let num = if second { -a } else { b };
                let inverse = root(a, b);
                let w = Wide::of(num.abs()).times(&inverse.times(&inverse, l + 1), l + 1);
                (w, num < 0.0)
            }
            Self::Pow => pow_wide(a, b, second, l + 1),
        }
    }
}

/// Four factors and a power of two, an exact product as
/// [`Total::of_scaled`] adds it.
type Scaled = ([f64; 4], i32);

/// `logaddexp`'s slope in `x` times `g`, or `logaddexp2`'s, as a term:
/// [`share_slope`]'s pair and bound, and its exact limits -- `g / 2` at
/// equal operands, at an infinite difference the share's limit, a zero or
/// infinite `g` that times one. Past 1000 apart, 2200 for base two, `u`
/// lies below 2^-1442: the larger's slope is `g` within `|g| 2^-1000`, and
/// the smaller's within the least subnormal of zero, but where `g` may
/// bring it back.
///
/// [`share_slope`]: super::activation::share_slope
fn share_term(x: f64, y: f64, g: f64, natural: bool) -> Term {
    let least = 2f64.powi(-1074);
    if x == y {
        return exact_term(g, if x == f64::NEG_INFINITY { 0.0 } else { 0.5 });
    }
    let (t, rest) = two_sum(x, -y);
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

/// `1 / (1 + u)`, or where `x` is the smaller `u / (1 + u)`, for `u =
/// b^-|x - y|`, to `l` limbs: `u` as [`exp_neg`]'s, `|x - y| log 2` its
/// argument for base two, within some 2^-(64 l - 1) of itself times its
/// power of two -- under 2^52 -- and past 2^50 apart, where it is below
/// 2^-(2^50), left out. Then `1 + u` inverted by Newton's iteration.
fn share_wide(x: f64, y: f64, natural: bool, l: usize) -> Wide {
    let (t, rest) = two_sum(x, -y);
    let m = if t < 0.0 {
        Pair(-t, -rest)
    } else {
        Pair(t, rest)
    };
    let (u, estimate) = if m.0 > 2f64.powi(50) {
        (Wide::of(0.0), 0.0)
    } else if natural {
        (exp_neg(&Wide::pair(m, 0, l), m.0, l), (-m.0).exp())
    } else {
        let y = Wide::pair(m, 0, l).times(&log_2_wide(l), l);
        (exp_neg(&y, m.0 * LN_2.0, l), (-m.0).exp2())
    };
    let sum = Wide::of(1.0).plus(&u, false, l);
    let inverse = inverse_wide(&sum, 1.0 / (1.0 + estimate), l);
    if t > 0.0 {
        inverse
    } else {
        u.times(&inverse, l)
    }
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

/// For each of `groups` runs of `run` positions, `g`, `a` and `b` laid out
/// a run at a time, the sum over the run of `summed`'s slope in the
/// `second` operand or the first times `g`, the value of `T` nearest it:
/// the terms carried as pairs and settled once by the bound, a long run in
/// parts side by side; where that cannot say, or a term lies past a pair,
/// every term of the run in whole numbers. A term that is not finite makes
/// the sum the float64 sum of those that are not.
pub(crate) fn summed_slopes<T: Element + Output>(
    (g, a, b): (&[T], &[T], &[T]),
    (run, groups): (usize, usize),
    (summed, second): (Summed, bool),
) -> Vec<T> {
    grouped(groups, run, |k| {
        let span = k * run..(k + 1) * run;
        let operands = (&a[span.clone()], &b[span.clone()]);
        summed_slope(&g[span], operands, (summed, second))
    })
}

/// What a part of a run carries: its terms' total, the sum of those not
/// finite and whether there is one, whether a term lies past the pairs,
/// and whether every term is a zero below zero.
type Run = (Carried, f64, bool, bool, bool);

/// One run of [`summed_slopes`]; a run of none sums to `+0`.
fn summed_slope<T: Element + Output>(g: &[T], (a, b): (&[T], &[T]), how: (Summed, bool)) -> T {
    if g.is_empty() {
        return T::narrow(0.0);
    }
    let ordinary = |v: f64| (2f64.powi(-960)..=2f64.powi(960)).contains(&v.abs());
    let scan = |start: usize, part: &[T]| -> Run {
        let mut run: Run = (Carried::default(), 0.0, false, false, true);
        for (k, &gk) in part.iter().enumerate() {
            let operands = (a[start + k].wide(), b[start + k].wide(), gk.wide());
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
        return T::narrow(special);
    }
    if !open {
        if total.sum == 0.0 && total.error == 0.0 && total.slack == 0.0 {
            // Every term exact, and their total zero: signed as their
            // float64 sum would be.
            return T::narrow(if negative { -0.0 } else { 0.0 });
        }
        let (value, rest) = two_sum(total.sum, total.error);
        if ordinary(value)
            && let Some(settled) = T::settle(value, rest, total.slack)
        {
            return settled;
        }
    }
    exact_summed_slope(g, (a, b), how)
}

/// [`summed_slope`] in whole numbers: each exact term as its product, each
/// rational one as [`Summed::rational`] gives it, and every other to more
/// limbs until both ends of what the run may lack round alike; `xlogy`'s
/// in `y` over the one `y` of the run, as the exact sum of `g x` over it.
#[cold]
#[inline(never)]
fn exact_summed_slope<T: Element + Output>(
    g: &[T],
    (a, b): (&[T], &[T]),
    (summed, second): (Summed, bool),
) -> T {
    let over = matches!(summed, Summed::Xlogy) && second;
    let divisor = if over { b[0].wide() } else { 1.0 };
    let mut exact = Vec::new();
    let mut wide = Vec::new();
    for ((&g, &a), &b) in g.iter().zip(a).zip(b) {
        let operands = (a.wide(), b.wide(), g.wide());
        match summed.term(operands, second) {
            Term::Exact(p, q) => exact.push(([p, q, divisor, 1.0], 0)),
            _ => match summed.rational(operands, second) {
                Some(parts) => exact.extend(parts),
                None => wide.push(operands),
            },
        }
    }
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        for &(a, b, g) in &wide {
            let (w, below) = summed.wide((a, b), second, l);
            put(&w, &[(if below { -g } else { g }, 0)], &[(g.abs(), 0)]);
        }
    };
    T::narrow(settled_total(
        &exact,
        (&[], &[]),
        &wides,
        divisor,
        rounding::<T>(),
    ))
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
/// small enough that its error might have been rounded.
#[inline(always)]
fn negated_ratio<T: Element + Output, const FMA: bool>(g: &[T], x: &[T], (y, z): (f64, f64)) -> T {
    let error =
        |a: f64, b: f64, product: f64| crate::ops::simd::product_error::<FMA>(a, b, product);
    let pairs = || g.iter().zip(x).map(|(&a, &b)| (a.wide(), b.wide()));
    let (mut finite, mut tiny) = (
        y.is_finite() && y != 0.0 && z.is_finite() && z != 0.0,
        false,
    );
    for (a, b) in pairs() {
        finite &= a.is_finite() & b.is_finite();
        tiny |= (a != 0.0) & (b != 0.0) & ((a * b).abs() < 2f64.powi(-968));
    }
    if !finite {
        let dot: f64 = pairs().map(|(a, b)| a * b).sum();
        return T::narrow(-dot / (y * z));
    }
    let square = y * z;
    let numerator = if let ([a], [b]) = (g, x) {
        let (a, b) = (a.wide(), b.wide());
        let sum = a * b;
        if sum == 0.0 {
            // Signed as the formula signs it.
            return T::narrow(-sum / square);
        }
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

/// [`negated_ratio`] in whole numbers.
#[cold]
#[inline(never)]
fn exact_negated_ratio<T: Element + Output>(g: &[T], x: &[T], (y, z): (f64, f64)) -> T {
    let terms: Vec<(f64, f64, f64)> = g
        .iter()
        .zip(x)
        .map(|(&a, &b)| (-a.wide(), b.wide(), 1.0))
        .collect();
    Total::of_terms(&terms).quotient::<T>(Total::of_terms(&[(y, z, 1.0)]))
}
