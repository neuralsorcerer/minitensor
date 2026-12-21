// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The p-norms of orders other than 0, 1 and 2, and their slopes, each
//! rounded once.
//!
//! A slice's p-norm is `N = m (1 + R)^(1 / p)`, `m` its largest magnitude and
//! `R = Σ (|x| / m)^p` over all but the first entry at it. Formed as tensor
//! operations -- each magnitude over `m`, its power, their sum, the root and
//! the product with `m`, each rounded -- two float64 norms in five were not
//! the float nearest the exact one, and the slopes `g sign(x) (|x| / n)^(p -
//! 1)` took the rounded norm `n`. Here each term is `e^(p d)`, `d = log |x| -
//! log m` from pairs of floats, `R` their sum and `u = log1p(R) / p` a pair,
//! so that `N = m e^u` and each slope `g sign(x) e^((p - 1)(d - u))` are
//! pairs settled by a bound; and where the bound cannot say, they are taken
//! in whole numbers. An order of whole and half numbers takes each term as
//! a product of pairs, `q^k` and `sqrt(q)` for `q = |x| / m`, and each slope
//! as `q^(p - 1)` times `(m / N)^(p - 1)`, one exponential a slice: some
//! twenty times faster than a logarithm and an exponential an entry.
//!
//! A norm can be a float, or lie with a value it scales exactly on the
//! halfway point between two: a whole order's `N^p` is the exact `Σ |x|^p`,
//! and wherever the magnitudes are one factor times powers of rationals --
//! a level slice, perfect squares for an order of one half -- some whole
//! power of the norm is exact. There each value close to a halfway point is
//! set against it exactly, and on it taken to the even neighbour.

use super::activation::{exp_up, log_wide, pair_of, reciprocal};
use super::cosine_terms::{pieces, power_into};
use super::divergence::{Put, Quotient, ln_pair, rounding, settled_ratio, settled_ratio_or};
use super::softmax::{finish, log1p_wide_any};
use super::wide::{Wide, exp_neg, scaled_exp};
use super::{Element, Output, Total, over_floor, power_of_two, product_error, two_sum};
use crate::ops::arithmetic::extended::{Pair, exp_pair_any_cpu, ln_1p_pair};
use crate::ops::util::pairwise_fold;
use std::cell::{OnceCell, RefCell};
use std::cmp::Ordering;

/// Below this, a term `e^(p d)` lies under `2^-864` and is left out of a sum
/// of at least one, which it moves by less than that.
const FAR: f64 = -600.0;

/// A slice longer than this sums its terms in chunks of it, across the pool
/// where it is the only work.
const CHUNK: usize = 4096;

/// What a slice's terms are formed from beside its largest magnitude `m`:
/// `log m`, `1 / m` and `1 / sqrt(m)` as pairs, and the order as [`whole`]
/// reads it.
#[derive(Clone, Copy)]
struct Base {
    log_m: Pair,
    inverse: Pair,
    inverse_root: Pair,
    whole: Option<(u32, bool)>,
}

/// What a slice's norm and slopes are formed from: its [`Base`], and `u =
/// log1p(R) / p` as a pair with how far from it the exact one may lie.
#[derive(Clone, Copy)]
struct Parts {
    base: Base,
    u: Pair,
    reach: f64,
}

/// Whether the pair arithmetic runs with fused multiply-adds.
fn fused() -> bool {
    !cfg!(target_arch = "x86_64") || super::fused()
}

/// A positive finite float as `s 2^k`, `s` from one to two.
fn split(x: f64) -> (f64, i32) {
    let (x, extra) = if x < f64::MIN_POSITIVE {
        (x * 2f64.powi(64), -64)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let power = (bits >> 52) as i32 - 1023;
    (
        f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52)),
        power + extra,
    )
}

/// `x 2^k`, exactly where it stays normal.
fn scaled(x: f64, k: i32) -> f64 {
    x * power_of_two(k / 2) * power_of_two(k - k / 2)
}

/// `a b` for pairs `a` and `b`, `b` other than zero and of any size: `b` as
/// `±s 2^k`, `s` from one to two, so that the product's split stays clear of
/// the largest float, and the product scaled back by `2^k`.
fn times(a: Pair, b: Pair) -> Pair {
    let (s, k) = split(b.0.abs());
    let product = a.mul::<false>(Pair(s.copysign(b.0), scaled(b.1, -k)));
    Pair(scaled(product.0, k), scaled(product.1, k))
}

/// A slice's largest magnitude and the first entry at it; or, where there
/// is none to scale by, the slice's norm itself: NaN where an entry is NaN,
/// `+inf` where one is infinite, and zero for a slice of zeros or none.
fn largest(x: &[f64]) -> Result<(f64, usize), f64> {
    let mut m = 0.0f64;
    for &v in x {
        if v.is_nan() {
            return Err(f64::NAN);
        }
        m = m.max(v.abs());
    }
    if m == 0.0 || m.is_infinite() {
        return Err(m);
    }
    Ok((m, x.iter().position(|v| v.abs() == m).unwrap_or(0)))
}

/// `d = log |x| - log m` as a pair, within `(|d| + 2 |log m| + 2) 2^-100` of
/// it: each logarithm within 2^-100 of its size and one more.
#[inline(always)]
fn difference(a: f64, log_m: Pair, fma: bool) -> Pair {
    ln_pair(Pair(a, 0.0), fma).add(log_m.neg())
}

/// An order of whole and half numbers from one half to 2^16 as its whole
/// part and whether a half is added, beside a largest magnitude from
/// 2^-990 to 2^990, where every product of pairs it takes stays clear of
/// both ends of the range; None for any other.
fn whole(p: f64, m: f64) -> Option<(u32, bool)> {
    let twice = 2.0 * p;
    let usable = twice.fract() == 0.0
        && (1.0..=131_072.0).contains(&twice)
        && (2f64.powi(-990)..=2f64.powi(990)).contains(&m);
    usable.then_some(((twice as u32) / 2, twice as u32 % 2 == 1))
}

/// A slice's [`Base`] for its largest magnitude `m`.
fn base(m: f64, p: f64) -> Base {
    let whole = whole(p, m);
    let (inverse, inverse_root) = if whole.is_some() {
        let one = Pair(1.0, 0.0);
        (one.div::<false>(Pair(m, 0.0)), one.div::<false>(root(m)))
    } else {
        (Pair(0.0, 0.0), Pair(0.0, 0.0))
    };
    Base {
        log_m: ln_pair(Pair(m, 0.0), fused()),
        inverse,
        inverse_root,
        whole,
    }
}

/// `sqrt(a)` as a pair within 2^-104 of it for a positive finite `a`: the
/// float64 root and the residual's step, a tiny `a` moved up by 2^128 first.
fn root(a: f64) -> Pair {
    let (a, shift) = if a < 2f64.powi(-900) {
        (a * 2f64.powi(128), 2f64.powi(-64))
    } else {
        (a, 1.0)
    };
    let s = a.sqrt();
    let square = s * s;
    let residual = (a - square) - product_error(s, s, square);
    let (high, low) = two_sum(s, residual / (2.0 * s));
    Pair(high * shift, low * shift)
}

/// `q^k` for a pair `q` and a whole `k` at least one, by squaring: each
/// square and product a power of `q` no higher than `q^k`.
fn powi(mut q: Pair, mut k: u32) -> Pair {
    let mut out: Option<Pair> = None;
    loop {
        if k & 1 == 1 {
            out = Some(out.map_or(q, |done| done.mul::<false>(q)));
        }
        k >>= 1;
        if k == 0 {
            return out.unwrap_or(q);
        }
        q = q.mul::<false>(q);
    }
}

/// A piece of a number: a float at a power of two, as [`pieces`] gives it.
type Piece = (f64, i32);

/// A number in pieces.
type Pieces = Vec<Piece>;

/// A list of pieces as an exact total.
fn total(list: &[(f64, i32)]) -> Total {
    let terms: Vec<_> = (list.iter())
        .map(|&(piece, at)| ([piece, 1.0, 1.0, 1.0], at))
        .collect();
    Total::of_scaled(&terms)
}

/// The product of two sums in pieces, exactly in pieces.
fn product(a: &[(f64, i32)], b: &[(f64, i32)]) -> Pieces {
    let terms: Vec<_> = (a.iter())
        .flat_map(|&(x, at)| (b.iter()).map(move |&(y, place)| ([x, y, 1.0, 1.0], at + place)))
        .collect();
    pieces(&Total::of_scaled(&terms))
}

/// A sum in pieces to a whole power `k` at least one, exactly in pieces, by
/// squaring.
fn power_of(base: &[(f64, i32)], mut k: u32) -> Pieces {
    let mut square = base.to_vec();
    let mut out: Option<Pieces> = None;
    loop {
        if k & 1 == 1 {
            out = Some(out.map_or_else(|| square.clone(), |done| product(&done, &square)));
        }
        k >>= 1;
        if k == 0 {
            return out.unwrap_or(square);
        }
        square = product(&square, &square);
    }
}

/// How two sums in pieces stand, exactly.
fn compare(a: &[(f64, i32)], b: &[(f64, i32)]) -> Ordering {
    let mut list = a.to_vec();
    list.extend(b.iter().map(|&(piece, at)| (-piece, at)));
    match pieces(&total(&list)).first() {
        None => Ordering::Equal,
        Some(&(piece, _)) if piece > 0.0 => Ordering::Greater,
        Some(_) => Ordering::Less,
    }
}

/// `Σ |x|^k` over a slice exactly in pieces, for a whole `k` at least one:
/// each power exact, and the sum gathered a chunk at a time.
fn powers(x: &[f64], k: u32) -> Pieces {
    let mut chunks = Vec::new();
    for chunk in x.chunks(CHUNK) {
        let mut each = Vec::new();
        for &v in chunk.iter().filter(|&&v| v != 0.0) {
            each.extend(power_of(&[(v.abs(), 0)], k));
        }
        chunks.extend(pieces(&total(&each)));
    }
    pieces(&total(&chunks))
}

/// A slice whose magnitudes are each `b t^(2^E)` for an order `p = M 2^-E`,
/// one `b` and each `t` exact, so that `N^p = b^p T` for `T = Σ t^M` and
/// `N^M = b^M T^(2^E)`: over a level slice, each `t` one and `b = m` for any
/// order; for a whole order to sixteen, `t = |x|` and `b = 1`; and for an
/// order whose `M` is at most sixteen and `2^E` at most 64, where each
/// magnitude over `m` is the `2^E`-th power of a rational.
struct Form {
    /// Each entry's `t`, zero at an entry of zero.
    roots: Vec<f64>,
    /// `M`, one over a level slice of any other order.
    order: u32,
    /// `T` in pieces.
    sum: Pieces,
    /// `N^M` in pieces, where `M` and `2^E` are each at most 64.
    power: Option<Pieces>,
}

/// A float other than zero as `o 2^e`, `o` an odd whole number.
fn odd(v: f64) -> (u64, i32) {
    let (s, power) = split(v.abs());
    let whole = (s * 2f64.powi(52)) as u64;
    let zeros = whole.trailing_zeros();
    (whole >> zeros, power - 52 + zeros as i32)
}

/// The greatest common divisor of two whole numbers.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A slice's [`Form`] beside its largest magnitude `m`, or None.
fn form(x: &[f64], p: f64, m: f64) -> Option<Form> {
    let ratio = (0..7)
        .map(|e| (p * f64::from(1u32 << e), e))
        .find(|(whole, _)| whole.fract() == 0.0)
        .filter(|&(whole, _)| whole <= 64.0)
        .map(|(whole, e)| (whole as u32, e));
    let level = x.iter().all(|&v| v == 0.0 || v.abs() == m);
    let (base, roots): (f64, Vec<f64>) = match ratio {
        _ if level => (
            m,
            (x.iter())
                .map(|&v| if v == 0.0 { 0.0 } else { 1.0 })
                .collect(),
        ),
        Some((order, 0)) if order <= 16 => (1.0, x.iter().map(|v| v.abs()).collect()),
        Some((order, e)) if order <= 16 => {
            // `|x| / m = (o / o_m) 2^(power - power_m)`, the odd parts in
            // lowest terms each a `2^E`-th power and the powers of two apart
            // by a multiple of `2^E`: `t` the numerator's root times `Δ` over
            // the denominator's, for `Δ` the least common multiple of those.
            let root = |n: u64| {
                let r = (0..e).fold(n as f64, |r, _| r.sqrt()).round() as u64;
                (r.checked_pow(1 << e) == Some(n)).then_some(r)
            };
            let (o_m, power_m) = odd(m);
            let mut taken = Vec::with_capacity(x.len());
            let mut delta = 1;
            for &v in x {
                if v == 0.0 {
                    taken.push((0, 1, 0));
                    continue;
                }
                let (o, power) = odd(v);
                let common = gcd(o, o_m);
                let (numerator, denominator) = (root(o / common)?, root(o_m / common)?);
                if (power - power_m) % (1 << e) != 0 {
                    return None;
                }
                delta = delta / gcd(delta, denominator) * denominator;
                taken.push((numerator, denominator, (power - power_m) >> e));
            }
            let roots = (taken.iter())
                .map(|&(numerator, below, shift)| {
                    scaled((numerator * (delta / below)) as f64, shift)
                })
                .collect();
            (m / delta.pow(1 << e) as f64, roots)
        }
        _ => return None,
    };
    let order = ratio.map_or(1, |(order, _)| order);
    let sum = powers(&roots, order);
    let power =
        ratio.map(|(order, e)| product(&power_of(&[(base, 0)], order), &power_of(&sum, 1 << e)));
    Some(Form {
        roots,
        order,
        sum,
        power,
    })
}

/// A sum in pieces, not zero, as a pair at a power of two within 2^-105 of
/// it: the float nearest it over its top piece's place, and the float
/// nearest what that leaves.
fn leading(pieces: &[(f64, i32)]) -> (Pair, i32) {
    let shift = pieces.last().map_or(0, |&(_, at)| at);
    let mut terms: Vec<_> = (pieces.iter())
        .map(|&(piece, at)| ([piece, 1.0, 1.0, 1.0], at - shift))
        .collect();
    let high: f64 = Total::of_scaled(&terms).rounded();
    terms.push(([-high, 1.0, 1.0, 1.0], 0));
    (Pair(high, Total::of_scaled(&terms).rounded()), shift)
}

/// A term `(a / m)^p` as a pair and a bound on its relative error, or None
/// for one below `e^FAR`: `q^k`, times `sqrt(q)` for a half, `q = a / m`,
/// for an order [`whole`] reads -- `q`'s error times `p` and some forty
/// products' -- and `e^(p d)` for any other.
#[inline(always)]
fn term(a: f64, base: &Base, p: f64, fma: bool) -> Option<(Pair, f64)> {
    let least = 2f64.powi(-865);
    if let Some((k, half)) = base.whole {
        let mut value = if k == 0 {
            Pair(1.0, 0.0)
        } else {
            let q = Pair(a, 0.0).mul::<false>(base.inverse);
            if q.0 < least {
                return None;
            }
            powi(q, k)
        };
        if half {
            value = value.mul::<false>(root(a).mul::<false>(base.inverse_root));
        }
        let relative = p * 2f64.powi(-102) + 2f64.powi(-98);
        return (value.0 >= least).then_some((value, relative));
    }
    let d = difference(a, base.log_m, fma);
    if d.0 * p < FAR {
        return None;
    }
    let size = d.0.abs() + 2.0 * base.log_m.0.abs() + 2.0;
    let value = exp_pair_any_cpu(times(d, Pair(p, 0.0)));
    Some((value, size * p * 2f64.powi(-100) + 2f64.powi(-98)))
}

/// The sum of the terms over `x` but its entry at `skip` and its zeros, as
/// a pair, and how far from it the exact one may lie: a term below `e^FAR`
/// left out, and each within its bound ([`term`]).
fn terms(x: &[f64], skip: Option<usize>, base: &Base, p: f64) -> (Pair, f64) {
    let fma = fused();
    let (mut sum, mut slack) = (Pair(0.0, 0.0), 0.0);
    for (index, &v) in x.iter().enumerate() {
        if v == 0.0 || Some(index) == skip {
            continue;
        }
        match term(v.abs(), base, p, fma) {
            Some((value, relative)) => {
                sum = sum.add(value);
                slack += value.0 * relative;
            }
            None => slack += 2f64.powi(-864),
        }
    }
    (sum, slack + sum.0 * x.len() as f64 * 2f64.powi(-104))
}

/// A slice's [`Parts`], from its largest magnitude `m` and the first entry
/// at it: the terms summed a chunk at a time, the chunks across the pool
/// where `spread`, and `u = log1p(R) / p` from their sum.
fn parts(x: &[f64], (m, top): (f64, usize), p: f64, spread: bool) -> Parts {
    let fma = fused();
    let base = base(m, p);
    let chunks = x.len().div_ceil(CHUNK);
    let chunk = |nth: usize| {
        let span = nth * CHUNK..((nth + 1) * CHUNK).min(x.len());
        let skip = top.checked_sub(nth * CHUNK).filter(|&at| at < CHUNK);
        terms(&x[span], skip, &base, p)
    };
    let partials = if spread && chunks > 1 {
        crate::parallel::map_tasks(chunks, &chunk)
    } else {
        (0..chunks).map(chunk).collect()
    };
    let (rest, slack) = pairwise_fold(partials, (Pair(0.0, 0.0), 0.0), |a, b| {
        (a.0.add(b.0), a.1 + b.1)
    });
    // `log1p(R)` within 2^-95 of itself and of what `R` may lack, which moves
    // it by less; `u` within 2^-104 more of itself, and a least subnormal
    // where a tiny `p` scales it there.
    let log = if fma {
        ln_1p_pair::<true>(rest)
    } else {
        ln_1p_pair::<false>(rest)
    };
    let (s, k) = split(p);
    let over = log.div::<false>(Pair(s, 0.0));
    let u = Pair(scaled(over.0, -k), scaled(over.1, -k));
    let reach = (slack / (1.0 + rest.0) + log.0 * 2f64.powi(-95)) / p
        + u.0 * 2f64.powi(-103)
        + power_of_two(-1074);
    Parts { base, u, reach }
}

/// A slice's p-norm `(Σ |x|^p)^(1 / p)` for a finite order `p` above zero,
/// the value of `T` nearest it: `m e^u` as a pair settled by a bound, and
/// where that cannot say, in whole numbers ([`exact_norm`]). NaN where an
/// entry is, infinite where one is, and zero for a slice of zeros or none.
/// Its terms are summed across the pool where `spread`.
pub(crate) fn lp_norm<T: Output>(x: &[f64], p: f64, spread: bool) -> T {
    let (m, top) = match largest(x) {
        Ok(found) => found,
        Err(norm) => return T::narrow(norm),
    };
    let parts = parts(x, (m, top), p, spread);
    let u = parts.u;
    if u.0 == 0.0 && parts.reach <= power_of_two(-1074) {
        // The largest entry alone.
        return T::narrow(m);
    }
    if u.0 > 1500.0 {
        // `m e^u` past `2^-1074 e^1500`, which is past the largest float.
        return T::narrow(f64::INFINITY);
    }
    let (e, k) = scaled_exp((-u.0, -u.1));
    let (s, power) = split(m);
    let w = Pair(s, 0.0).mul::<false>(e);
    finish::<T>(w, w.0 * (parts.reach + 2f64.powi(-98)), power - k)
        .unwrap_or_else(|| T::narrow(exact_norm(x, p, (m, top), rounding::<T>())))
}

/// Each slope of a slice's p-norm at an incoming `g`, `g sign(x) (|x| /
/// N)^(p - 1)` for a finite order `p` above zero other than one, into
/// `out`: the value of `T` nearest it, from `|x| / N = e^(d - u)` as a pair
/// settled by a bound, and where that cannot say, in whole numbers
/// ([`exact_slope`]). An entry of zero takes the zero slope `g 0`, a corner
/// of the norm for an order below one; across a slice of zeros every slope
/// is `+0`. A NaN entry makes NaN of every slope, and an infinite one NaN of
/// its own and the others' limits, `g sign(x) 0^(p - 1)`. The entries are
/// taken across the pool where `spread`.
pub(crate) fn lp_slopes<T: Output>(x: &[f64], g: f64, p: f64, out: &mut [T], spread: bool) {
    let sign = |v: f64| if v < 0.0 { -g } else { g };
    let (m, top) = match largest(x) {
        Ok(found) => found,
        Err(norm) => {
            for (slot, &v) in out.iter_mut().zip(x) {
                *slot = T::narrow(if norm == 0.0 {
                    0.0
                } else if norm.is_nan() || v.abs() == norm {
                    f64::NAN
                } else if v == 0.0 {
                    g * 0.0
                } else {
                    sign(v) * if p > 1.0 { 0.0 } else { f64::INFINITY }
                });
            }
            return;
        }
    };
    let parts = parts(x, (m, top), p, spread);
    let fma = fused();
    let (gs, power) = if g == 0.0 || !g.is_finite() {
        (g, 0)
    } else {
        let (s, power) = split(g.abs());
        (s.copysign(g), power)
    };
    let less = two_sum(p, -1.0);
    let base = parts.base;
    let size = (2.0 * base.log_m.0.abs() + 2.0) * 2f64.powi(-100);
    // `(m / N)^(p - 1)` for an order of whole and half numbers from 1.5; see
    // [`whole_slope`].
    let shared = whole_scale(&parts, less);
    let slope = |index: usize| {
        let v = x[index];
        if v == 0.0 {
            return T::narrow(g * 0.0);
        }
        let signed = if v < 0.0 { -gs } else { gs };
        if gs == 0.0 || !gs.is_finite() {
            return T::narrow(signed);
        }
        let quick = shared.and_then(|((e, k), c)| {
            let (w, bound) = whole_slope(v.abs(), signed, &base, (e, c), p)?;
            Some(finish::<T>(
                w,
                bound + w.0.abs() * less.0 * parts.reach,
                power - k,
            ))
        });
        if let Some(settled) = quick {
            return settled.unwrap_or_else(|| {
                T::narrow(exact_slope(x, (index, g), p, (m, top), rounding::<T>()))
            });
        }
        let d = if v.abs() == m {
            Pair(0.0, 0.0)
        } else {
            difference(v.abs(), base.log_m, fma)
        };
        let t = times(d.add(parts.u.neg()), Pair(less.0, less.1));
        if t.0 < -2980.0 {
            // Below `2^-4300` times the incoming gradient: a zero.
            return T::narrow(0.0 * signed);
        }
        if t.0 > 1500.0 {
            // Past `2^2164` times it: an infinity.
            return T::narrow(f64::INFINITY * signed);
        }
        let (e, k) = scaled_exp((-t.0, -t.1));
        let w = Pair(signed, 0.0).mul::<false>(e);
        // `d - u` within its bound and `u`'s, times `p - 1`; the
        // exponential and the product within 2^-98 more.
        let bound = (less.0.abs() * (d.0.abs() * 2f64.powi(-100) + size + parts.reach)
            + t.0.abs() * 2f64.powi(-103)
            + 2f64.powi(-98))
            * w.0.abs();
        finish::<T>(w, bound, power - k)
            .unwrap_or_else(|| T::narrow(exact_slope(x, (index, g), p, (m, top), rounding::<T>())))
    };
    if spread && x.len() > CHUNK {
        crate::ops::map::par_out_chunks(out, CHUNK, &|start, chunk| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = slope(start + offset);
            }
        });
    } else {
        for (index, slot) in out.iter_mut().enumerate() {
            *slot = slope(index);
        }
    }
}

/// `(m / N)^(p - 1) = e^-c` as `e 2^-k`, and `c = (p - 1) u` in float64, for
/// an order of whole and half numbers from 1.5 whose `c` the exponential
/// reaches: None for any other.
fn whole_scale(parts: &Parts, less: (f64, f64)) -> Option<((Pair, i32), f64)> {
    (parts.base.whole)
        .filter(|&(k, half)| k >= 2 || (k == 1 && half))
        .map(|_| times(parts.u, Pair(less.0, less.1)))
        .filter(|c| c.0 <= 2980.0)
        .map(|c| (scaled_exp((c.0, c.1)), c.0))
}

/// `q^(p - 1)` at an entry of magnitude `a`, `q = a / m`, for an order of
/// whole and half numbers from one, as a pair within `p 2^-102 + 2^-98` of
/// itself: `q`'s error times `p - 1` and some forty products'. None where it
/// lies too low for a pair to hold all its bits, which the callers then
/// take through logarithms.
#[inline(always)]
fn whole_share(a: f64, base: &Base) -> Option<Pair> {
    let (k, half) = base.whole.filter(|&(k, _)| k >= 1)?;
    let q = Pair(a, 0.0).mul::<false>(base.inverse);
    if q.0 < 2f64.powi(-600) {
        return None;
    }
    let mut share = if k > 1 {
        powi(q, k - 1)
    } else {
        Pair(1.0, 0.0)
    };
    if half {
        share = share.mul::<false>(root(a).mul::<false>(base.inverse_root));
    }
    (share.0 >= 2f64.powi(-900)).then_some(share)
}

/// The slope `g sign(x) q^(p - 1) (m / N)^(p - 1)` at an entry of magnitude
/// `a`, `q = a / m`, for an order of whole and half numbers from 1.5, as a
/// pair from `signed`, `g sign(x)` without its power of two, and `e` with
/// `(m / N)^(p - 1) = e 2^-k` for `c = (p - 1) u`; and a bound on its error
/// but for what `u` may lack: [`whole_share`]'s, two products' and `c`'s
/// rounding. None where [`whole_share`] is.
#[inline(always)]
fn whole_slope(
    a: f64,
    signed: f64,
    base: &Base,
    (e, c): (Pair, f64),
    p: f64,
) -> Option<(Pair, f64)> {
    let share = whole_share(a, base)?;
    let w = Pair(signed, 0.0).mul::<false>(e).mul::<false>(share);
    let relative = p * 2f64.powi(-102) + c * 2f64.powi(-103) + 2f64.powi(-97);
    Some((w, w.0.abs() * relative))
}

/// `log x` to `l` limbs as its size and whether it is below zero, for a
/// positive finite `x`: nothing for one.
fn signed_log(x: f64, l: usize) -> (Wide, bool) {
    if x == 1.0 {
        (Wide::of(0.0), false)
    } else {
        log_wide(x, l)
    }
}

/// `log m - log a` for `a` at most `m`, to `l` limbs: the difference of
/// their sizes, or the sum where they lie either side of one.
fn gap((log_m, below): &(Wide, bool), a: f64, l: usize) -> Wide {
    let (log_a, a_below) = signed_log(a, l);
    match (below, a_below) {
        (false, true) => log_m.plus(&log_a, false, l),
        (false, false) => log_m.plus(&log_a, true, l),
        (true, _) => log_a.plus(log_m, true, l),
    }
}

/// Limbs past a level's own that a slice's whole numbers are taken to: two,
/// and one more for each 64 bits of a large `p`, which multiplies what the
/// logarithms lack.
fn margin(p: f64) -> usize {
    2 + (p.log2().max(0.0) / 64.0) as usize
}

/// `u = log1p(R) / p` to `l` limbs, `R` the sum of the terms `e^(-p (log m -
/// log |x|))` over all but the entry at `top` and the zeros: a term below
/// `e^-2980`, which a total of at least one holds below its 4300th bit, left
/// out. And `u` in float64.
fn wide_share(x: &[f64], p: f64, (m, top): (f64, usize), l: usize) -> (Wide, f64) {
    let log_m = signed_log(m, l);
    let power = Wide::of(p);
    let (mut rest, mut approx) = (Wide::of(0.0), 0.0);
    for (index, &v) in x.iter().enumerate() {
        let a = v.abs();
        if index == top || a == 0.0 {
            continue;
        }
        let estimate = p * (m.ln() - a.ln());
        if estimate > 2980.0 {
            continue;
        }
        let term = if a == m {
            Wide::of(1.0)
        } else {
            // The exponent's own leading digits place its reduction: the
            // float64 estimate, `p` times a difference of logarithms, can
            // stray by more than `log 2` for a large `p`.
            let y = gap(&log_m, a, l).times(&power, l);
            exp_neg(&y, pair_of(&y, false).0, l)
        };
        approx += (-estimate).exp();
        rest = rest.plus(&term, false, l);
    }
    let over = reciprocal(&power, l);
    (log1p_wide_any(&rest, l).times(&over, l), approx.ln_1p() / p)
}

/// [`lp_norm`] in whole numbers, rounded by `round`: `m e^u` from
/// [`wide_share`] to two limbs or more past each level's, and on a halfway
/// point the even neighbour ([`halfway`]).
#[cold]
#[inline(never)]
fn exact_norm(x: &[f64], p: f64, (m, top): (f64, usize), round: Quotient) -> f64 {
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + margin(p);
        let (u, approx) = wide_share(x, p, (m, top), l);
        put(&exp_up(&u, approx, l), &[(m, 0)], &[(m, 0)]);
    };
    let taken = OnceCell::new();
    let decide = |low, high| {
        let form = taken.get_or_init(|| form(x, p, m)).as_ref()?;
        halfway(form, (&[(1.0, 0)], &[(1.0, 0)]), true, round, (low, high))
    };
    settled_ratio_or(&[], (&[], &[]), &wides, &[([1.0; 4], 0)], round, &decide)
}

/// [`lp_slopes`]' slope at an entry, other than zero, and the incoming `g`,
/// in whole numbers, rounded by `round`: `g sign(x) e^(-(p - 1)(log m - log
/// |x| + u))` from [`wide_share`] to two limbs or more past each level's,
/// and on a halfway point the even neighbour ([`halfway`]).
#[cold]
#[inline(never)]
fn exact_slope(
    x: &[f64],
    (index, g): (usize, f64),
    p: f64,
    (m, top): (f64, usize),
    round: Quotient,
) -> f64 {
    let a = x[index].abs();
    let signed = if x[index] < 0.0 { -g } else { g };
    let (high, low) = two_sum(p, -1.0);
    let less = if high < 0.0 {
        Pair(-high, -low)
    } else {
        Pair(high, low)
    };
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + margin(p);
        let (u, _) = wide_share(x, p, (m, top), l);
        let below = if a == m {
            u
        } else {
            gap(&signed_log(m, l), a, l).plus(&u, false, l)
        };
        let size = below.times(&Wide::pair(less, 0, l), l);
        let estimate = pair_of(&size, false).0;
        let factor = if p > 1.0 {
            exp_neg(&size, estimate, l)
        } else {
            exp_up(&size, estimate, l)
        };
        put(&factor, &[(signed, 0)], &[(g.abs(), 0)]);
    };
    // Over a slice with a [`Form`], `(|x_k| / N)^(p - 1) = t_k^M N / (|x_k|
    // T)`.
    let taken = OnceCell::new();
    let decide = |low, high| {
        let form = taken.get_or_init(|| form(x, p, m)).as_ref()?;
        let rise = product(
            &[(signed, 0)],
            &power_of(&[(form.roots[index], 0)], form.order),
        );
        let below = product(&form.sum, &[(a, 0)]);
        halfway(form, (&rise, &below), true, round, (low, high))
    };
    settled_ratio_or(&[], (&[], &[]), &wides, &[([1.0; 4], 0)], round, &decide)
}

/// A value `a / (b N)` -- `a N / b` where `times` -- rounded by `round`, for
/// a slice whose [`Form`] gives `N^M`, and `a` and `b` in pieces, where the
/// ends of a level past the first round to `low` and `high`: for ends that
/// are neighbours, the value set against the halfway point `h` between them
/// as `|a|^M` against `N^M |h b|^M`, or `N^M |a|^M` against `|h b|^M`, each
/// exact, and the even one where it lies on it. Nothing for any other,
/// which a later level brings closer.
fn halfway(
    form: &Form,
    (a, b): (&[Piece], &[Piece]),
    times: bool,
    round: Quotient,
    (low, high): (f64, f64),
) -> Option<f64> {
    let power = form.power.as_ref()?;
    // Half of each end; an infinite one as the power of two past the
    // other, which is the largest float where they are neighbours.
    let half = |end: f64, other: f64| {
        if end.is_finite() {
            (end, -1)
        } else {
            (1f64.copysign(end), split(other.abs()).1)
        }
    };
    let ends = [half(low, high), half(high, low)];
    let middle = round(total(&ends), total(&[(1.0, 0)]));
    let h = pieces(&total(&ends));
    if h.is_empty()
        || [low, high]
            .iter()
            .all(|end| end.to_bits() != middle.to_bits())
    {
        return None;
    }
    let size =
        |s: &[(f64, i32)]| -> Pieces { s.iter().map(|&(piece, at)| (piece.abs(), at)).collect() };
    let mut left = power_of(&size(a), form.order);
    let mut right = power_of(&product(&size(&h), &size(b)), form.order);
    if times {
        left = product(power, &left);
    } else {
        right = product(power, &right);
    }
    Some(match compare(&left, &right) {
        Ordering::Equal => middle,
        order if (order == Ordering::Greater) == (h[0].0 > 0.0) => high,
        _ => low,
    })
}

/// What a slice's sums in whole numbers share at each level: `u` from
/// [`wide_share`] to the level's limbs and [`margin`]'s more, its float64
/// value, `c e^-u` for a scale `c` and `log m`, each taken once a level
/// however many entries ask for it; and its [`Form`], taken once where one
/// asks for it.
struct Shares<'a> {
    x: &'a [f64],
    p: f64,
    largest: (f64, usize),
    c: f64,
    taken: RefCell<Vec<Level>>,
    form: OnceCell<Option<Form>>,
}

/// What [`Shares`] holds at a level: the limbs it is taken to, `u`, `u` in
/// float64, `c e^-u` and `log m` as [`signed_log`] gives it.
type Level = (usize, Wide, f64, Wide, (Wide, bool));

impl<'a> Shares<'a> {
    fn new(x: &'a [f64], p: f64, largest: (f64, usize), c: f64) -> Self {
        let taken = RefCell::new(Vec::new());
        Self {
            x,
            p,
            largest,
            c,
            taken,
            form: OnceCell::new(),
        }
    }

    /// The slice's [`Form`], where it has one.
    fn form(&self) -> Option<&Form> {
        (self.form)
            .get_or_init(|| form(self.x, self.p, self.largest.0))
            .as_ref()
    }

    /// The slice's [`Level`] at a level of `l` limbs.
    fn at(&self, l: usize) -> Level {
        let l = l + margin(self.p);
        let known = (self.taken.borrow().iter())
            .find(|taken| taken.0 == l)
            .cloned();
        known.unwrap_or_else(|| {
            let (u, approx) = wide_share(self.x, self.p, self.largest, l);
            let scaled = exp_neg(&u, approx, l).times(&Wide::of(self.c), l);
            let taken = (l, u, approx, scaled, signed_log(self.largest.0, l));
            self.taken.borrow_mut().push(taken.clone());
            taken
        })
    }

    /// `c e^((p - 1)(log a - log m) - (p + 1) u)` at a [`Level`], for an
    /// entry of magnitude `a` other than zero: the exponent the difference
    /// of `(p + 1) u` and `|p - 1| (log m - log a)`, or for an order above
    /// one their sum, taken as a size.
    fn along(&self, (l, u, .., log_m): &Level, a: f64) -> Wide {
        let (l, m, p) = (*l, self.largest.0, self.p);
        let (high, low) = two_sum(p, 1.0);
        let rise = u.times(&Wide::pair(Pair(high, low), 0, l), l);
        let (high, low) = two_sum(p, -1.0);
        let less = if high < 0.0 {
            Pair(-high, -low)
        } else {
            Pair(high, low)
        };
        let fall = if a == m {
            Wide::of(0.0)
        } else {
            gap(log_m, a, l).times(&Wide::pair(less, 0, l), l)
        };
        let power = if p > 1.0 || !fall.exceeds(&rise) {
            let y = rise.plus(&fall, p < 1.0, l);
            exp_neg(&y, pair_of(&y, false).0, l)
        } else {
            let y = fall.plus(&rise, true, l);
            exp_up(&y, pair_of(&y, false).0, l)
        };
        power.times(&Wide::of(self.c), l)
    }
}

/// Each of `x` over the greater of its p-norm `N` and `floor`, into `out`,
/// or with `capped` each times `floor` over `N` where `N` exceeds `floor`
/// and as it is where it does not, for a finite order `p` above zero and
/// the floor as `T` holds it: the value of `T` nearest each. `x / N = (x /
/// m) e^-u` is a pair settled by a bound, and where that cannot say, taken
/// in whole numbers ([`exact_over`]); `N` is set against the floor alike
/// ([`above`]). Whether the values were taken over `N`; None for a slice
/// with no largest magnitude to scale by -- one holding a NaN or an
/// infinity, or only zeros -- or a cap of zero or an infinity, whose values
/// do not depend on `p`.
pub(crate) fn lp_normalized<T: Output>(
    x: &[f64],
    out: &mut [T],
    p: f64,
    floor: f64,
    capped: bool,
) -> Option<bool> {
    let floor = T::narrow(floor).widen();
    let (m, top) = largest(x).ok()?;
    if capped && !(floor > 0.0 && floor < f64::INFINITY) {
        return None;
    }
    let parts = parts(x, (m, top), p, false);
    let c = if capped { floor } else { 1.0 };
    let shares = Shares::new(x, p, (m, top), c);
    // Over the norm but where it lies below the floor -- for a cap, at or
    // below it. A norm no level parts from the floor gives the same values
    // either way.
    let over = floor.is_nan() || floor <= 0.0 || above(&shares, &parts, floor).unwrap_or(!capped);
    if !over {
        for (slot, &v) in out.iter_mut().zip(x) {
            *slot = if capped {
                T::narrow(v)
            } else {
                over_floor(v, floor)
            };
        }
        return Some(false);
    }
    let u = parts.u;
    if u.0 > 2900.0 {
        // `x c / N` below `2^1024 e^-2900`, far below the least float: a
        // zero of each value's sign.
        for (slot, &v) in out.iter_mut().zip(x) {
            *slot = T::narrow(0.0 * v);
        }
        return Some(true);
    }
    // `(c / m) e^-u` as a pair at `2^(power_c - power_m - k)`, within its
    // bound, and each value its significand times that.
    let (e, k) = scaled_exp((u.0, u.1));
    let ((sm, em), (sc, ec)) = (split(m), split(c));
    let factor = Pair(sc, 0.0).div::<false>(Pair(sm, 0.0)).mul::<false>(e);
    let relative = parts.reach + 2f64.powi(-97);
    for (slot, &v) in out.iter_mut().zip(x) {
        *slot = if v == 0.0 {
            T::narrow(v)
        } else {
            let (s, power) = split(v.abs());
            let w = Pair(s.copysign(v), 0.0).mul::<false>(factor);
            finish::<T>(w, w.0.abs() * relative, power + ec - em - k)
                .unwrap_or_else(|| T::narrow(exact_over(&shares, v, rounding::<T>())))
        };
    }
    Some(true)
}

/// [`lp_normalized`]'s value at an entry `v` other than zero, in whole
/// numbers, rounded by `round`: `v c e^-u / m` from the slice's [`Shares`],
/// and on a halfway point the even neighbour ([`halfway`]).
#[cold]
#[inline(never)]
fn exact_over(shares: &Shares<'_>, v: f64, round: Quotient) -> f64 {
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        put(&shares.at(l).3, &[(v, 0)], &[(v.abs(), 0)]);
    };
    let decide = |low, high| {
        let a = product(&[(shares.c, 0)], &[(v, 0)]);
        halfway(shares.form()?, (&a, &[(1.0, 0)]), false, round, (low, high))
    };
    let divisor = [([shares.largest.0, 1.0, 1.0, 1.0], 0)];
    settled_ratio_or(&[], (&[], &[]), &wides, &divisor, round, &decide)
}

/// Whether a slice's p-norm `N = m e^u` lies above `floor`, a positive
/// number: from `m` where `N` is `m`, by the pairs' bound on `m - floor
/// e^-u`, and where that cannot say, by `N^M` against `floor^M` where the
/// slice's [`Form`] gives it, both exact, and for any other in whole numbers,
/// that difference over `m 2^-1000` rounded to float64. None for a norm
/// equal to the floor, or one no level parts from it.
fn above(shares: &Shares<'_>, parts: &Parts, floor: f64) -> Option<bool> {
    let (m, u) = (shares.largest.0, parts.u);
    if floor == f64::INFINITY {
        return Some(false);
    }
    if u.0 == 0.0 && parts.reach <= power_of_two(-1074) {
        // The largest entry alone: `N` is `m`.
        return (m != floor).then_some(m > floor);
    }
    if floor <= m || u.0 > 2900.0 {
        // `N` past `m`, or past `2^-1074 e^2900`.
        return Some(true);
    }
    // `m > floor e^-u` where `s_m > s_f e 2^shift`, for `m = s_m 2^power_m`
    // and `floor = s_f 2^power_f`, each significand from one to two, and
    // `e^-u = e 2^-k` with `e` from `2^-1/2` to `2^1/2`.
    let (e, k) = scaled_exp((u.0, u.1));
    let ((sm, em), (sf, ef)) = (split(m), split(floor));
    let shift = ef - k - em;
    if !(-3..=2).contains(&shift) {
        return Some(shift < 0);
    }
    let t = Pair(sf, 0.0).mul::<false>(e);
    let at = power_of_two(shift);
    let (high, low) = two_sum(sm, -t.0 * at);
    let gap = high + (low - t.1 * at);
    if gap.abs() > t.0 * at * (parts.reach + 2f64.powi(-98)) {
        return Some(gap > 0.0);
    }
    if let Some((form, power)) = shares
        .form()
        .and_then(|form| Some((form, form.power.as_ref()?)))
    {
        return match compare(power, &power_of(&[(floor, 0)], form.order)) {
            Ordering::Equal => None,
            order => Some(order == Ordering::Greater),
        };
    }
    let c = shares.c;
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        put(&shares.at(l).3, &[(-floor / c, 0)], &[(floor / c, 0)]);
    };
    let exact = [([m, 1.0, 1.0, 1.0], 0)];
    let divisor = [([m, 1.0, 1.0, 1.0], -1000)];
    let gap = settled_ratio(&exact, (&[], &[]), &wides, &divisor, rounding::<f64>());
    (gap != 0.0).then_some(gap > 0.0)
}

/// Each slope of a slice `x` taken over its p-norm `N`, times `scale`, at
/// an incoming gradient `g`, into `out`, for a finite order `p` above zero:
/// `c (g_k - d_k S / N) / N`, for `d_k = sign(x_k) (|x_k| / N)^(p - 1)` the
/// norm's own slope -- zero at an entry of zero -- and `S = Σ g x`; the
/// value of `T` nearest it, `+0` for an exact zero, and for an infinite
/// scale the slope's sign's infinity, NaN for a zero. `x` and `g` are
/// finite and `x` not all zeros; `scratch` is room for the two scaled.
///
/// `S` is carried over the slices scaled by powers of two, `d_k S / N`
/// taken as `sign(x_k) e^((p - 1)(d - u)) (S / m) e^-u` from pairs -- for an
/// order of whole and half numbers from 1.5, `e^((p - 1)(d - u))` as a
/// product of pairs and one exponential a slice -- and its difference from
/// `g_k` formed beside it, and each slope settled by a bound
/// ([`bounded_slopes`]); where that cannot say, it is formed from whole
/// numbers ([`exact_slopes`]).
pub(crate) fn lp_normalized_slopes<T: Output>(
    (x, g): (&[f64], &[f64]),
    p: f64,
    scale: f64,
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    if scale == 0.0 || x.len() == 1 || g.iter().all(|&v| v == 0.0) {
        // Every slope exactly zero: a slice of one entry is its sign
        // whatever it moves by.
        return out.fill(if scale.is_infinite() { f64::NAN } else { 0.0 });
    }
    if scale.is_infinite() {
        lp_normalized_slopes::<T>((x, g), p, 1.0, scratch, out);
        for slot in out.iter_mut() {
            *slot *= scale;
        }
        return;
    }
    let Ok((m, top)) = largest(x) else {
        return out.fill(f64::NAN);
    };
    let parts = parts(x, (m, top), p, false);
    let u = parts.u;
    // `e^-u / m` at `2^place` and `c e^-u / m` at `2^(place + ec)`, each
    // within `parts.reach + 2^-99` of itself, where `u` is in the
    // exponential's reach.
    let factors = (u.0 <= 2900.0).then(|| {
        let (e, k) = scaled_exp((u.0, u.1));
        let ((sm, em), (sc, ec)) = (split(m), split(scale));
        let f = e.div::<false>(Pair(sm, 0.0));
        (f, f.mul::<false>(Pair(sc, 0.0)), -k - em, ec)
    });
    let settle = |w: Pair, bound: f64, power: i32| finish::<T>(w, bound, power).map(|v| v.widen());
    let open = match factors {
        Some(factors) => bounded_slopes((x, g), (m, p, &parts), factors, &settle, scratch, out),
        None => (0..x.len()).collect(),
    };
    if !open.is_empty() {
        let shares = Shares::new(x, p, (m, top), scale);
        let relative = parts.reach + 2f64.powi(-99);
        let quick = factors.map(|(_, h, place, ec)| (h, place + ec, relative));
        exact_slopes(&shares, g, (quick, &settle), rounding::<T>(), out, &open);
    }
}

/// The slopes of [`lp_normalized_slopes`] whose bounds settle them, into
/// `out`, and the slots they leave open: `S` as a pair, carried over `x`
/// and `g` scaled into `[1, 2)`, beside `e^-u / m` at `2^place` and `c e^-u
/// / m` at `2^(place + ec)` as pairs, and at each entry `d_k S / N`, its
/// difference from `g_k` at the larger of their powers of two, and that
/// times `c e^-u / m`, each within its bound, rounded by `settle`.
#[inline(never)]
fn bounded_slopes(
    (x, g): (&[f64], &[f64]),
    (m, p, parts): (f64, f64, &Parts),
    (f, h, place, ec): (Pair, Pair, i32, i32),
    settle: &dyn Fn(Pair, f64, i32) -> Option<f64>,
    (a, b): &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) -> Vec<usize> {
    let fma = fused();
    let (px, (x1, x2)) = power_into(x);
    let (pg, (g1, g2)) = power_into(g);
    a.clear();
    a.extend(x.iter().map(|v| v * x1 * x2));
    b.clear();
    b.extend(g.iter().map(|v| v * g1 * g2));
    // `S 2^(px + pg)` as a pair, within `slack` of it with what entries the
    // scaling took below the normal range may leave out.
    let dot = f64::carried_dot(a, b);
    let (s1, s2) = two_sum(dot.sum, dot.error);
    let slack = dot.slack + x.len() as f64 * f64::from_bits(4);
    let u = parts.u;
    // `S / N` at `2^(place - px - pg)`, within `relative` of itself, as `e^-u
    // / m` and `c e^-u / m` are, but for what `S` may lack.
    let q = Pair(s1, s2).mul::<false>(f);
    let relative = parts.reach + 2f64.powi(-99);
    let outer = place + ec;
    let less = two_sum(p, -1.0);
    let base = parts.base;
    let size = (2.0 * base.log_m.0.abs() + 2.0) * 2f64.powi(-100);
    // `(m / N)^(p - 1)` for an order of whole and half numbers from 1.5.
    let shared = whole_scale(parts, less);
    let mut open = Vec::new();
    for (index, (&v, &w)) in x.iter().zip(g).enumerate() {
        let slope = if v == 0.0 {
            // `c g_k / N`, or an exact zero.
            if w == 0.0 {
                Some(0.0)
            } else {
                let (s, power) = split(w.abs());
                let r = Pair(s.copysign(w), 0.0).mul::<false>(h);
                settle(r, r.0.abs() * (relative + 2f64.powi(-102)), power + outer)
            }
        } else {
            // `e^t = (|x_k| / N)^(p - 1)` as `y 2^-j`, and its error relative
            // to itself but for what `u` may lack: [`whole_share`] over its
            // power of two times `(m / N)^(p - 1)`, within its bound, two
            // products' and `c`'s rounding; or the exponential of `t = (p -
            // 1)(d - u)`, `d` within its bound and `t` within its rounding.
            let whole = shared.and_then(|((e, k), c)| {
                let share = whole_share(v.abs(), &base)?;
                let (s, at) = split(share.0);
                let y = e.mul::<false>(Pair(s, scaled(share.1, -at)));
                let error = p * 2f64.powi(-102) + c * 2f64.powi(-103) + 2f64.powi(-97);
                Some((y, k - at, error))
            });
            let found = whole.or_else(|| {
                let d = if v.abs() == m {
                    Pair(0.0, 0.0)
                } else {
                    difference(v.abs(), base.log_m, fma)
                };
                let t = times(d.add(u.neg()), Pair(less.0, less.1));
                (t.0.abs() <= 2980.0).then(|| {
                    let (y, j) = scaled_exp((-t.0, -t.1));
                    let error = less.0.abs() * (d.0.abs() * 2f64.powi(-100) + size)
                        + t.0.abs() * 2f64.powi(-103);
                    (y, j, error)
                })
            });
            found.and_then(|(y, j, error)| {
                // `d_k S / N = sign(x_k) e^t S / N` at `2^power`: `e^t`
                // within its error and `u`'s times `p - 1`, and the
                // exponential and products within 2^-97 more.
                let product = y.mul::<false>(q);
                let along = if v < 0.0 { product.neg() } else { product };
                let power = -j - px - pg + place;
                let off = y.0 * f.0 * slack * (1.0 + 2f64.powi(-50))
                    + product.0.abs()
                        * (error + less.0.abs() * parts.reach + relative + 2f64.powi(-97));
                // `g_k - d_k S / N` at the larger of the two powers.
                let (lead, at) = if w == 0.0 {
                    (0.0, power)
                } else {
                    let (s, place) = split(w.abs());
                    let at = place.max(power);
                    (scaled(s.copysign(w), place - at), at)
                };
                let tail = Pair(scaled(along.0, power - at), scaled(along.1, power - at));
                let r = Pair(lead, 0.0).add(tail.neg());
                let bound = scaled(off, power - at)
                    + (lead.abs() + tail.0.abs()) * 2f64.powi(-104)
                    + 2f64.powi(-1060);
                let slope = r.mul::<false>(h);
                let far = bound * h.0 * (1.0 + 2f64.powi(-50))
                    + slope.0.abs() * (relative + 2f64.powi(-102));
                settle(slope, far, at + outer)
            })
        };
        match slope {
            Some(value) => out[index] = value,
            None => open.push(index),
        }
    }
    open
}

/// What [`exact_slopes`] settles a slope from a pair with: `c e^-u / m` as
/// a pair at a power of two and its error relative to itself, where `u` is
/// in the exponential's reach, and the rounding of a pair within a bound at
/// a power of two, where the bound settles it.
type Quick<'a> = (
    Option<(Pair, i32, f64)>,
    &'a dyn Fn(Pair, f64, i32) -> Option<f64>,
);

/// The slopes of [`lp_normalized_slopes`] at `open` from whole numbers,
/// rounded by `round`. Over a slice with a [`Form`], `|x| = b t^(2^E)` and
/// `N^p = b^p T`, so that each slope is `c Z / (Q N) = c e^-u Z / (m Q)` for
/// the exact `Z = g_k |x_k| T - sign(x_k) t_k^M S` and `Q = |x_k| T`, `S =
/// Σ g x` -- `Z = g_k` and `Q = 1` at an entry of zero: `+0` where `Z` is
/// zero, as it is wherever `g` runs along the norm's slopes, and otherwise
/// `Z / Q` as a pair times `quick`'s `c e^-u / m` and its error, settled by
/// `settle` where that bound can, and in whole numbers where it cannot, a
/// halfway point taken by [`halfway`]. Any other slope is, over
/// `m²`, `c g_k m e^-u - c sign(x_k) S e^((p - 1)(log |x_k| - log m) - (p +
/// 1) u)` in whole numbers, from the slice's [`Shares`].
#[cold]
#[inline(never)]
fn exact_slopes(
    shares: &Shares<'_>,
    g: &[f64],
    (quick, settle): Quick<'_>,
    round: Quotient,
    out: &mut [f64],
    open: &[usize],
) {
    let (x, m) = (shares.x, shares.largest.0);
    let sign = |v: f64| if v == 0.0 { 0.0 } else { 1f64.copysign(v) };
    let total = Total::of_products(x.iter().copied().zip(g.iter().copied()));
    let s = pieces(&total.expect("finite values"));
    let sizes: Vec<_> = s.iter().map(|&(piece, at)| (piece.abs(), at)).collect();
    let form = shares.form();
    for &k in open {
        let (v, w) = (x[k], g[k]);
        let signed: Vec<_> = s
            .iter()
            .map(|&(piece, at)| (-sign(v) * piece, at))
            .collect();
        out[k] = if let Some(form) = form {
            let (z, q) = if v == 0.0 {
                (
                    pieces(&Total::of_scaled(&[([w, 1.0, 1.0, 1.0], 0)])),
                    vec![(1.0, 0)],
                )
            } else {
                let mut terms: Vec<_> = (form.sum.iter())
                    .map(|&(piece, at)| ([piece, w, v.abs(), 1.0], at))
                    .collect();
                for (factor, from) in power_of(&[(form.roots[k], 0)], form.order) {
                    terms.extend(
                        (signed.iter()).map(|&(piece, at)| ([factor, piece, 1.0, 1.0], from + at)),
                    );
                }
                let q = product(&form.sum, &[(v.abs(), 0)]);
                (pieces(&Total::of_scaled(&terms)), q)
            };
            // `Z` and `Q` each within 2^-105 of itself, their quotient within
            // 2^-100 more and the product 2^-104.
            let paired = || {
                let (h, outer, relative) = quick?;
                let ((top, at), (lead, place)) = (leading(&z), leading(&q));
                let slope = top.div::<false>(lead).mul::<false>(h);
                let bound = slope.0.abs() * (relative + 2f64.powi(-98));
                settle(slope, bound, at - place + outer)
            };
            if z.is_empty() {
                0.0
            } else {
                paired().unwrap_or_else(|| {
                    let reach: Vec<_> = z.iter().map(|&(piece, at)| (piece.abs(), at)).collect();
                    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
                        put(&shares.at(l).3, &z, &reach);
                    };
                    let divisor: Vec<_> = (q.iter())
                        .map(|&(piece, at)| ([piece, m, 1.0, 1.0], at))
                        .collect();
                    let decide = |low, high| {
                        let a = product(&[(shares.c, 0)], &z);
                        halfway(form, (&a, &q), false, round, (low, high))
                    };
                    settled_ratio_or(&[], (&[], &[]), &wides, &divisor, round, &decide)
                })
            }
        } else {
            // `g_k m` as two floats at a power of two.
            let first = if w == 0.0 {
                Vec::new()
            } else {
                let ((s_g, e_g), (s_m, e_m)) = (split(w.abs()), split(m));
                let high = s_g * s_m;
                let low = product_error(s_g, s_m, high);
                let sign = sign(w);
                vec![(sign * high, e_g + e_m), (sign * low, e_g + e_m)]
            };
            let first_sizes: Vec<_> = first.iter().map(|&(f, at)| (f.abs(), at)).collect();
            let wides = |l: usize, _: i32, put: &mut Put<'_>| {
                let taken = shares.at(l);
                put(&taken.3, &first, &first_sizes);
                if v != 0.0 {
                    put(&shares.along(&taken, v.abs()), &signed, &sizes);
                }
            };
            settled_ratio(&[], (&[], &[]), &wides, &[([m, m, 1.0, 1.0], 0)], round)
        };
    }
}
