// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! A slice over its p-norm, for a finite order above zero, and that quotient's
//! gradient, each value rounded once. The orders 1 and 2 of floats have kernels
//! of their own; of integers past what a float holds, they are taken here too.
//!
//! Over the norm `N = m e^u` of [`super::lp`] an entry is `(x / m) e^-u`, a
//! pair settled by a bound, and `N` is set against the floor the same way.
//! At an incoming gradient `g` the slice moves by `c (g_k - d_k S / N) / N`,
//! `d` the norm's own slopes and `S = Σ g x`: two terms that all but cancel
//! wherever `g` runs along the slopes, so that they are formed as pairs, and
//! their difference taken before it is rounded. Where a bound cannot say,
//! both are taken in whole numbers.

use super::addend::{scaled, split};
use super::entries::Entries;
use super::form::{NormAs, Pieces, compare, halfway, leading, power_of, product};
use super::lp::{Parts, Scaled, UnitSlopes};
use super::lp_total::{NONE, ONCE, Power, Powers, UNIT};
use super::lp_whole::Whole;
use super::nearest::{Nearest, Quotient};
use super::normalize_slopes::{divides_by_norm, limited};
use super::wide::scaled_exp;
use super::{Element, Total, power_into, power_of_two, two_sum};
use crate::ops::arithmetic::extended::Pair;
use crate::ops::norm_order::Limit;
use std::cmp::Ordering;

/// Past this, a slice's norm is so far above its largest magnitude that each
/// value over it lies below `2^1024 e^-2900`, far below the least float.
const VANISHED: f64 = 2900.0;

/// Each entry of the slice `x` over its p-norm `N`, for a finite order `p`
/// above zero, as `limit` has it, a number of the dtype, into `out`: the value
/// nearest each. `x / N = (x / m) e^-u` is a pair settled by a bound, and where
/// that cannot say, taken in whole numbers ([`exact_over`]); `N` is set against
/// the limit alike ([`above`]). Whether the values were taken over `N`; None for
/// a slice with no largest magnitude to scale by -- one holding a NaN or an
/// infinity, or only zeros -- or a cap of zero or an infinity, whose values do
/// not depend on `p`.
pub(super) fn lp_normalized(
    x: Entries<'_>,
    out: &mut [f64],
    p: f64,
    limit: Limit,
    nearest: Nearest,
) -> Option<bool> {
    let taken = Scaled::of(x, p).ok()?;
    let parts = taken.parts?;
    if let Limit::Cap(cap) = limit
        && !(cap > 0.0 && cap < f64::INFINITY)
    {
        return None;
    }
    let whole = Whole::new(x, p, taken.top);
    let m = parts.base.m;
    // A norm no level parts from the limit gives the same values either way.
    let over = if taken.alone || limit.number().is_nan() {
        divides_by_norm(m, limit)
    } else {
        above(&whole, &parts, limit.number()).unwrap_or(limit.divides_by_norm(Ordering::Equal))
    };
    let u = parts.u;
    if !over {
        limited(x, out, limit, nearest);
        return Some(false);
    }
    if u.0 > VANISHED {
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = 0.0 * x.at(k).0;
        }
        return Some(true);
    }
    // `(c / m) e^-u` as a pair at `2^(power_c - power_m - k)`, within its
    // bound, and each value its significand times that.
    let c = limit.scale();
    let (e, k) = scaled_exp((u.0, u.1));
    let ((sm, em), (sc, ec)) = (parts.base.split, split(c));
    let factor = Pair(sc, 0.0).div::<false>(sm).mul::<false>(e);
    let relative = parts.reach + 2f64.powi(-97);
    for (at, slot) in out.iter_mut().enumerate() {
        let v = x.at(at);
        *slot = if v.0 == 0.0 {
            v.0
        } else {
            let (s, power) = split(v.0.abs());
            let rest = if v.1 == 0.0 { 0.0 } else { scaled(v.1, -power) };
            let w = Pair(s.copysign(v.0), rest).mul::<false>(factor);
            (nearest.finish)(w, w.0.abs() * relative, power + ec - em - k)
                .unwrap_or_else(|| exact_over(&whole, (v, c, m), nearest.quotient))
        };
    }
    Some(true)
}

/// [`lp_normalized`]'s value at an entry `v` other than zero, in whole
/// numbers, rounded by `round`: `v c e^-u / m`, and on a halfway point the
/// even neighbour ([`halfway`]).
#[cold]
#[inline(never)]
fn exact_over(whole: &Whole<'_>, (v, c, m): (Pair, f64, Pair), round: Quotient) -> f64 {
    let a = product(&[(c, 0)], &[(v.0, 0), (v.1, 0)]);
    let m = [m.0, m.1].map(|part| ([part, 1.0, 1.0, 1.0], 0));
    let over = Powers::over(whole, a.clone(), m.to_vec());
    let decide = |low, high| {
        let (form, one) = (whole.form()?, [(1.0, 0)]);
        halfway(form, (&a, &one), NormAs::Divisor, round, (low, high))
    };
    over.rounded(round, &decide)
}

/// Whether the p-norm `N = m e^u` of a slice of more than one entry other
/// than zero lies above `floor`, a positive number: by the pairs' bound on
/// `m - floor e^-u`, and where that cannot say, by `N^M` against `floor^M`
/// where the slice's form gives it, both exact, and for any other by that
/// difference's sign in whole numbers. None for a norm equal to the floor, or
/// one no level parts from it.
fn above(whole: &Whole<'_>, parts: &Parts, floor: f64) -> Option<bool> {
    let (m, u) = (parts.base.m, parts.u);
    if floor == f64::INFINITY {
        return Some(false);
    }
    if divides_by_norm(m, Limit::Floor(floor)) || u.0 > VANISHED {
        // `N` past `m`, or past `2^-1074 e^2900`.
        return Some(true);
    }
    // `m > floor e^-u` where `s_m > s_f e 2^shift`, for `m = s_m 2^power_m`
    // and `floor = s_f 2^power_f`, each significand from one to two, and
    // `e^-u = e 2^-k` with `e` from `2^-1/2` to `2^1/2`.
    let (e, k) = scaled_exp((u.0, u.1));
    let ((sm, em), (sf, ef)) = (parts.base.split, split(floor));
    let shift = ef - k - em;
    if !(-3..=2).contains(&shift) {
        return Some(shift < 0);
    }
    let t = Pair(sf, 0.0).mul::<false>(e);
    let at = power_of_two(shift);
    let (high, low) = two_sum(sm.0, -t.0 * at);
    let gap = high + (low + (sm.1 - t.1 * at));
    if gap.abs() > t.0 * at * (parts.reach + 2f64.powi(-98)) {
        return Some(gap > 0.0);
    }
    if let Some(form) = whole.form()
        && let Some(power) = form.power.as_ref()
    {
        return match compare(power, &power_of(&[(floor, 0)], form.order)) {
            Ordering::Equal => None,
            order => Some(order == Ordering::Greater),
        };
    }
    let mut gap = Powers::over(whole, vec![(-floor, 0)], vec![UNIT]);
    let m = [m.0, m.1].map(|part| ([part, 1.0, 1.0, 1.0], 0));
    gap.exact.extend(m);
    match gap.sign() {
        Ordering::Equal => None,
        order => Some(order == Ordering::Greater),
    }
}

/// Each slope of a slice `x` taken over its p-norm `N`, times `scale`, at
/// an incoming gradient `g`, into `out`, for a finite order `p` above zero:
/// `c (g_k - d_k S / N) / N`, for `d_k = sign(x_k) (|x_k| / N)^(p - 1)` the
/// norm's own slope -- zero at an entry of zero -- and `S = Σ g x`; the
/// value nearest it, `+0` for an exact zero, and for an infinite scale the
/// slope's sign's infinity, NaN for a zero. `x` and `g` are finite and `x`
/// not all zeros; `scratch` is room for the two scaled.
///
/// `S` is carried over the slices scaled by powers of two, `d_k S / N`
/// taken as `d_k (S / m) e^-u` from pairs, `|d_k|` as [`UnitSlopes`] has it,
/// and its difference from `g_k` formed beside it, and each slope settled by
/// a bound ([`bounded_slopes`]); where that cannot say, it is formed from
/// whole numbers ([`exact_slopes`]).
pub(super) fn lp_normalized_slopes(
    (x, g): (&[f64], &[f64]),
    p: f64,
    scale: f64,
    nearest: Nearest,
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    if scale == 0.0 || x.len() == 1 || g.iter().all(|&v| v == 0.0) {
        // Every slope exactly zero: a slice of one entry is its sign
        // whatever it moves by.
        return out.fill(if scale.is_infinite() { f64::NAN } else { 0.0 });
    }
    if scale.is_infinite() {
        lp_normalized_slopes((x, g), p, 1.0, nearest, scratch, out);
        for slot in out.iter_mut() {
            *slot *= scale;
        }
        return;
    }
    let entries = Entries::of(x);
    let Ok(Scaled {
        top,
        parts: Some(parts),
        ..
    }) = Scaled::of(entries, p)
    else {
        return out.fill(f64::NAN);
    };
    let (u, m) = (parts.u, parts.base.m.0);
    // `e^-u / m` at `2^place` and `c e^-u / m` at `2^(place + ec)`, each
    // within `parts.reach + 2^-99` of itself, where `u` is in the
    // exponential's reach.
    let factors = (u.0 <= VANISHED).then(|| {
        let (e, k) = scaled_exp((u.0, u.1));
        let ((sm, em), (sc, ec)) = (split(m), split(scale));
        let f = e.div::<false>(Pair(sm, 0.0));
        (f, f.mul::<false>(Pair(sc, 0.0)), -k - em, ec)
    });
    let relative = parts.reach + 2f64.powi(-99);
    let open = match factors {
        Some(factors) => {
            let unit = UnitSlopes::new(parts, p);
            bounded_slopes((x, g), (&unit, relative), factors, nearest, scratch, out)
        }
        None => (0..x.len()).collect(),
    };
    if !open.is_empty() {
        let quick = factors.map(|(_, h, place, ec)| (h, place + ec, relative));
        let whole = Whole::new(entries, p, top);
        exact_slopes(&whole, (x, g), (scale, m), quick, nearest, (out, &open));
    }
}

/// The slopes of [`lp_normalized_slopes`] whose bounds settle them, into
/// `out`, and the slots they leave open: `S` as a pair, carried over `x`
/// and `g` scaled into `[1, 2)`, beside `e^-u / m` at `2^place` and `c e^-u
/// / m` at `2^(place + ec)` as pairs `relative` off, and at each entry `d_k S
/// / N`, its difference from `g_k` at the larger of their powers of two, and
/// that times `c e^-u / m`, each within its bound.
#[inline(never)]
fn bounded_slopes(
    (x, g): (&[f64], &[f64]),
    (unit, relative): (&UnitSlopes, f64),
    (f, h, place, ec): (Pair, Pair, i32, i32),
    nearest: Nearest,
    (a, b): &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) -> Vec<usize> {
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
    // `S / N` at `2^(place - px - pg)`, within `relative` of itself, as `e^-u
    // / m` and `c e^-u / m` are, but for what `S` may lack.
    let q = Pair(s1, s2).mul::<false>(f);
    let outer = place + ec;
    let mut open = Vec::new();
    for (index, (&v, &w)) in x.iter().zip(g).enumerate() {
        let slope = if v == 0.0 {
            // `c g_k / N`, or an exact zero.
            if w == 0.0 {
                Some(0.0)
            } else {
                let (s, power) = split(w.abs());
                let r = Pair(s.copysign(w), 0.0).mul::<false>(h);
                let bound = r.0.abs() * (relative + 2f64.powi(-102));
                (nearest.finish)(r, bound, power + outer)
            }
        } else {
            unit.at(Pair(v.abs(), 0.0)).and_then(|own| {
                // `|d_k|` as `y 2^from`, `y` from one to two: past 2^20 powers
                // of two, as far below the other term or above it as makes no
                // difference.
                let (s, up) = split(own.pair.0);
                let y = Pair(s, scaled(own.pair.1, -up));
                let far = 1 << 20;
                let from = (own.power + i64::from(up)).clamp(-far, far) as i32;
                // `d_k S / N` at `2^power`, each factor within its own bound.
                let product = y.mul::<false>(q);
                let along = if v < 0.0 { product.neg() } else { product };
                let power = from - px - pg + place;
                let off = (s * f.0 * slack + scaled(own.bound, -up) * q.0.abs())
                    * (1.0 + 2f64.powi(-50))
                    + product.0.abs() * (relative + 2f64.powi(-97));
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
                    + power_of_two(-1060);
                let slope = r.mul::<false>(h);
                let far = bound * h.0 * (1.0 + 2f64.powi(-50))
                    + slope.0.abs() * (relative + 2f64.powi(-102));
                (nearest.finish)(slope, far, at + outer)
            })
        };
        match slope {
            Some(value) => out[index] = value,
            None => open.push(index),
        }
    }
    open
}

/// The slopes of [`lp_normalized_slopes`] at `open` from whole numbers, for
/// the scale `c` and the slice's largest magnitude `m`. Over a slice with a
/// form, `|x| = b t^(2^E)` and `N^p = b^p T`, so that each slope is `c Z / (Q
/// N) = c e^-u Z / (m Q)` for the exact `Z = g_k |x_k| T - sign(x_k) t_k^M S`
/// and `Q = |x_k| T`, `S = Σ g x` -- `Z = g_k` and `Q = 1` at an entry of
/// zero: `+0` where `Z` is zero, as it is wherever `g` runs along the norm's
/// slopes, and otherwise `Z / Q` as a pair times `quick` -- `c e^-u / m` as a
/// pair at a power of two and its error relative to itself, where `u` is in
/// the exponential's reach -- settled where that bound can, and in whole
/// numbers where it cannot, a halfway point taken by [`halfway`]. Any other
/// slope is, over `m²`, `c g_k m e^-u - c sign(x_k) S e^((p - 1)(log |x_k| -
/// log m) - (p + 1) u)` in whole numbers.
#[cold]
#[inline(never)]
fn exact_slopes(
    whole: &Whole<'_>,
    (x, g): (&[f64], &[f64]),
    (c, m): (f64, f64),
    quick: Option<(Pair, i32, f64)>,
    nearest: Nearest,
    (out, open): (&mut [f64], &[usize]),
) {
    let total = Total::of_products(x.iter().copied().zip(g.iter().copied()));
    let s = total.expect("finite values").pieces();
    let round = nearest.quotient;
    let order = |change: f64| {
        let (high, low) = two_sum(whole.p, change);
        Pair(high, low)
    };
    for &k in open {
        let (v, w) = (x[k], g[k]);
        // `-sign(x_k) S`, nothing at an entry of zero.
        let against: Pieces = if v == 0.0 {
            Vec::new()
        } else {
            let sign = -1f64.copysign(v);
            s.iter().map(|&(piece, at)| (sign * piece, at)).collect()
        };
        out[k] = if let Some(form) = whole.form() {
            let (z, q) = if v == 0.0 {
                (product(&[(w, 0)], &[(1.0, 0)]), vec![(1.0, 0)])
            } else {
                let mut terms: Vec<_> = (form.sum.iter())
                    .map(|&(piece, at)| ([piece, w, v.abs(), 1.0], at))
                    .collect();
                for (factor, from) in power_of(&form.roots[k], form.order) {
                    terms.extend(
                        (against.iter()).map(|&(piece, at)| ([factor, piece, 1.0, 1.0], from + at)),
                    );
                }
                let q = product(&form.sum, &[(v.abs(), 0)]);
                (Total::of_scaled(&terms).pieces(), q)
            };
            if z.is_empty() {
                out[k] = 0.0;
                continue;
            }
            // `Z` and `Q` each within 2^-105 of itself, their quotient within
            // 2^-100 more and the product 2^-104.
            let paired = || {
                let (h, outer, relative) = quick?;
                let ((top, at), (lead, place)) = (leading(&z), leading(&q));
                let slope = top.div::<false>(lead).mul::<false>(h);
                let bound = slope.0.abs() * (relative + 2f64.powi(-98));
                (nearest.finish)(slope, bound, at - place + outer)
            };
            paired().unwrap_or_else(|| {
                let a = product(&[(c, 0)], &z);
                let divisor = (q.iter()).map(|&(piece, at)| ([piece, m, 1.0, 1.0], at));
                let slope = Powers::over(whole, a.clone(), divisor.collect());
                let decide =
                    |low, high| halfway(form, (&a, &q), NormAs::Divisor, round, (low, high));
                slope.rounded(round, &decide)
            })
        } else {
            let first = product(&[(w, 0)], &product(&[(m, 0)], &[(c, 0)]));
            let second = product(&against, &[(c, 0)]);
            let slope = Powers {
                exact: Vec::new(),
                terms: [((NONE, ONCE), first), ((order(-1.0), order(1.0)), second)]
                    .into_iter()
                    .filter(|(_, c)| !c.is_empty())
                    .map(|(by, c)| Power::new(whole, k, by, c))
                    .collect(),
                divisor: vec![([m, m, 1.0, 1.0], 0)],
            };
            slope.rounded(round, &|_, _| None)
        };
    }
}
