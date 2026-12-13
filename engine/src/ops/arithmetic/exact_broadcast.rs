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
//! remainder, and the sum rounded once.

use super::{Carried, Element, Output, Total, ratio_settled, two_sum};
use crate::ops::arithmetic::extended::error_of;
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
/// totals merged in order.
fn modulus_slope<T: Element + Output>(g: &[T], x: &[T], how: (f64, bool)) -> T {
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
