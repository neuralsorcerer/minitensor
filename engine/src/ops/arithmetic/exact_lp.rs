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

use super::activation::{exp_up, log_wide, pair_of, reciprocal};
use super::divergence::{Put, Quotient, ln_pair, rounding, settled_total};
use super::softmax::{finish, log1p_wide_any};
use super::wide::{Wide, exp_neg, scaled_exp};
use super::{Output, power_of_two, product_error, two_sum};
use crate::ops::arithmetic::extended::{Pair, exp_pair_any_cpu, ln_1p_pair};
use crate::ops::util::pairwise_fold;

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
    // `(m / N)^(p - 1) = e^-c` for an order of whole and half numbers from
    // 1.5, `c = (p - 1) u`, as `v 2^-k`; see [`whole_slope`].
    let shared = base
        .whole
        .filter(|&(k, half)| k >= 2 || (k == 1 && half))
        .map(|_| times(parts.u, Pair(less.0, less.1)))
        .filter(|c| c.0 <= 2980.0)
        .map(|c| (scaled_exp((c.0, c.1)), c.0));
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

/// The slope `g sign(x) q^(p - 1) (m / N)^(p - 1)` at an entry of magnitude
/// `a`, `q = a / m`, for an order of whole and half numbers from 1.5, as a
/// pair from `signed`, `g sign(x)` without its power of two, and `e` with
/// `(m / N)^(p - 1) = e 2^-k` for `c = (p - 1) u`; and a bound on its error
/// but for what `u` may lack: `q`'s error times `p - 1`, some forty products'
/// and `c`'s rounding. None where `q^(p - 1)` lies too low for a pair to
/// hold all its bits, which [`lp_slopes`] then takes through logarithms.
#[inline(always)]
fn whole_slope(
    a: f64,
    signed: f64,
    base: &Base,
    (e, c): (Pair, f64),
    p: f64,
) -> Option<(Pair, f64)> {
    let (k, half) = base.whole?;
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
    if share.0 < 2f64.powi(-900) {
        return None;
    }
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
/// [`wide_share`] to two limbs or more past each level's.
#[cold]
#[inline(never)]
fn exact_norm(x: &[f64], p: f64, (m, top): (f64, usize), round: Quotient) -> f64 {
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + margin(p);
        let (u, approx) = wide_share(x, p, (m, top), l);
        put(&exp_up(&u, approx, l), &[(m, 0)], &[(m, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// [`lp_slopes`]' slope at an entry, other than zero, and the incoming `g`,
/// in whole numbers, rounded by `round`: `g sign(x) e^(-(p - 1)(log m - log
/// |x| + u))` from [`wide_share`] to two limbs or more past each level's.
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
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}
