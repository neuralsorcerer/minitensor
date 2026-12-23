// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The p-norms of finite orders above zero, and their slopes, each rounded
//! once: of a slice, and of the exact differences of two rows, whose p-norm
//! is their distance. The orders 1 and 2 have kernels of their own, built for
//! each dtype, and come here for what those do not take ([`super::distances`]).
//!
//! The p-norm of a slice's [`Entries`] is `N = m (1 + R)^(1 / p)`, `m` the
//! largest magnitude and `R = Σ (|x| / m)^p` over all but the first entry at
//! it. Formed as tensor operations -- each magnitude over `m`, its power,
//! their sum, the root and the product with `m`, each rounded -- two float64
//! norms in five were not the float nearest the exact one, and the slopes `g
//! sign(x) (|x| / n)^(p - 1)` took the rounded norm `n`. Here each term is
//! `e^(p d)`, `d = log |x| - log m` from pairs of floats, `R` their sum and
//! `u = log1p(R) / p` a pair, so that `N = m e^u` and each slope `g sign(x)
//! e^((p - 1)(d - u))` are pairs settled by a bound; and where the bound
//! cannot say, they are taken in whole numbers. An order of whole and half
//! numbers takes each term as a product of pairs, `q^k` and `sqrt(q)` for `q
//! = |x| / m`, and each slope as `q^(p - 1)` times `(m / N)^(p - 1)`, one
//! exponential a slice: some twenty times faster than a logarithm and an
//! exponential an entry.
//!
//! An entry is a pair within 2^-103 of itself, a product of pairs is within
//! 2^-103 of the exact one and a quotient within 2^-102: the bounds here are
//! those, a term at a time.

use super::addend::{Addend, Near, added, beside, scaled, split};
use super::divergence::ln_pair;
use super::entries::Entries;
use super::lp_total::{Power, exact_norm, exact_slope};
use super::lp_whole::Whole;
use super::nearest::Nearest;
use super::wide::{scaled_exp, scaled_exp_any};
use super::{power_of_two, product_error, two_sum};
use crate::ops::arithmetic::extended::{LOG2_E, Pair, exp_pair_any_cpu, expm1, ln_1p_pair};
use crate::ops::util::pairwise_fold;
use std::cell::OnceCell;

/// Below this, a term `e^(p d)` lies under `2^-864` and is left out of a sum
/// of at least one, which it moves by less than that.
const FAR: f64 = -600.0;

/// A slice longer than this takes its entries in chunks of it, across the
/// pool where that is not already taken up by other slices.
const CHUNK: usize = 4096;

/// How large an exponent [`scaled_exp_any`] takes.
const REACH: f64 = (1u64 << 35) as f64;

/// What a slice's terms are formed from beside its largest magnitude `m`:
/// `m` and as `s 2^k`, `s` from one to two; `log m`, `1 / m` and `1 /
/// sqrt(m)`; and the order as [`half_integer`] reads it.
#[derive(Clone, Copy)]
pub(super) struct Base {
    pub(super) m: Pair,
    split: (Pair, i32),
    log_m: Pair,
    inverse: Pair,
    inverse_root: Pair,
    half_integer: Option<(u32, bool)>,
}

/// What a slice's norm and slopes are formed from as pairs: its [`Base`],
/// and `u = log1p(R) / p` with how far from it the exact one may lie.
#[derive(Clone, Copy)]
pub(super) struct Parts {
    pub(super) base: Base,
    pub(super) u: Pair,
    pub(super) reach: f64,
}

/// A slice `x` against its largest magnitude for an order `p`: the first
/// place of that, whether every other entry is zero, and its [`Parts`] --
/// none where a difference of finite operands is past float64's range, which
/// only whole numbers hold.
pub(super) struct Scaled<'a> {
    x: Entries<'a>,
    p: f64,
    pub(super) top: usize,
    pub(super) alone: bool,
    pub(super) parts: Option<Parts>,
}

/// Whether the pair arithmetic runs with fused multiply-adds.
pub(super) fn fused() -> bool {
    !cfg!(target_arch = "x86_64") || super::fused()
}

/// A pair of a positive number as `s 2^k`, `s` a pair from one to two.
fn split_pair(a: Pair) -> (Pair, i32) {
    let (s, k) = split(a.0);
    (Pair(s, scaled(a.1, -k)), k)
}

/// `a b` for pairs `a` and `b`, `b` other than zero and of any size: `b` as
/// `±s 2^k`, `s` from one to two, so that the product's split stays clear of
/// the largest float, and the product scaled back by `2^k`.
fn times(a: Pair, b: Pair) -> Pair {
    let (s, k) = split(b.0.abs());
    let product = a.mul::<false>(Pair(s.copysign(b.0), scaled(b.1, -k)));
    Pair(scaled(product.0, k), scaled(product.1, k))
}

/// `d = log a - log m` for magnitudes `a` and `m`, and a bound on how far it
/// may lie from the exact one: each logarithm within 2^-100 of its size and
/// one more, `|log a|` at most `|d| + |log m|`, what the two magnitudes may
/// lack a quarter of that one, and the difference's rounding under a twentieth
/// of their sizes. Nothing for `m` itself, or a pair equal to it.
#[inline(always)]
fn log_over(a: Pair, base: &Base, fma: bool) -> (Pair, f64) {
    let bound = |d: f64| (2.0 * d.abs() + 3.0 * base.log_m.0.abs() + 3.0) * 2f64.powi(-100);
    if a.0 == base.m.0 && a.1 == base.m.1 {
        return (Pair(0.0, 0.0), bound(0.0));
    }
    let d = ln_pair(a, fma).add(base.log_m.neg());
    (d, bound(d.0))
}

/// An order of whole and half numbers from one half to 2^16 as its whole
/// part and whether a half is added, beside a largest magnitude from
/// 2^-990 to 2^960, where every product of pairs it takes stays clear of
/// both ends of the range, and the low part of its reciprocal of the
/// subnormals; None for any other.
fn half_integer(p: f64, m: f64) -> Option<(u32, bool)> {
    let twice = 2.0 * p;
    let usable = twice.fract() == 0.0
        && (1.0..=131_072.0).contains(&twice)
        && (2f64.powi(-990)..=2f64.powi(960)).contains(&m);
    usable.then_some(((twice as u32) / 2, twice as u32 % 2 == 1))
}

/// A slice's [`Base`] for its largest magnitude `m`.
fn base(m: Pair, p: f64) -> Base {
    let half_integer = half_integer(p, m.0);
    let (inverse, inverse_root) = if half_integer.is_some() {
        let one = Pair(1.0, 0.0);
        (one.div::<false>(m), one.div::<false>(root(m)))
    } else {
        (Pair(0.0, 0.0), Pair(0.0, 0.0))
    };
    Base {
        m,
        split: split_pair(m),
        log_m: ln_pair(m, fused()),
        inverse,
        inverse_root,
        half_integer,
    }
}

/// `sqrt(a)` for a positive pair `a`, within 2^-104 of that pair's own root:
/// the float64 root and the residual's step, a tiny `a` moved up by 2^128
/// first.
fn root(a: Pair) -> Pair {
    let (a, shift) = if a.0 < 2f64.powi(-900) {
        let up = 2f64.powi(128);
        (Pair(a.0 * up, a.1 * up), 2f64.powi(-64))
    } else {
        (a, 1.0)
    };
    let s = a.0.sqrt();
    let square = s * s;
    let residual = (a.0 - square) - product_error(s, s, square) + a.1;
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
/// for an order [`half_integer`] reads -- `q` within `5 2^-103` of itself, its
/// square's rounding doubled along with it at each of the squarings, so
/// under `p 2^-100` in all, and sixteen products and the root's quotient
/// under 2^-98 more -- and `e^(p d)` for any other, `d` within its bound.
#[inline(always)]
fn term(a: Pair, base: &Base, p: f64, fma: bool) -> Option<(Pair, f64)> {
    let least = 2f64.powi(-865);
    if let Some((k, half)) = base.half_integer {
        let mut value = if k == 0 {
            Pair(1.0, 0.0)
        } else {
            let q = a.mul::<false>(base.inverse);
            if q.0 < least {
                return None;
            }
            powi(q, k)
        };
        if half {
            value = value.mul::<false>(root(a).mul::<false>(base.inverse_root));
        }
        let relative = p * 2f64.powi(-100) + 2f64.powi(-98);
        return (value.0 >= least).then_some((value, relative));
    }
    let (d, bound) = log_over(a, base, fma);
    if d.0 * p < FAR {
        return None;
    }
    let value = exp_pair_any_cpu(times(d, Pair(p, 0.0)));
    Some((value, bound * p + 2f64.powi(-98)))
}

/// The sum of the terms over a span of `x` but its entry at `skip` and its
/// zeros, as a pair, and how far from it the exact one may lie: a term below
/// `e^FAR` left out, and each within its bound ([`term`]).
fn terms(
    x: Entries<'_>,
    span: std::ops::Range<usize>,
    skip: usize,
    base: &Base,
    p: f64,
) -> (Pair, f64) {
    let fma = fused();
    let count = span.len() as f64;
    let (mut sum, mut slack) = (Pair(0.0, 0.0), 0.0);
    for k in span {
        let a = x.size(k);
        if a.0 == 0.0 || k == skip {
            continue;
        }
        match term(a, base, p, fma) {
            Some((value, relative)) => {
                sum = sum.add(value);
                slack += value.0 * relative;
            }
            None => slack += 2f64.powi(-864),
        }
    }
    (sum, slack + sum.0 * count * 2f64.powi(-104))
}

impl<'a> Scaled<'a> {
    /// `x` against its largest magnitude for an order `p`; or, where it has
    /// none to scale by, its norm itself ([`Entries::largest`]). The terms are
    /// summed a chunk at a time, and `u = log1p(R) / p` taken from their sum.
    pub(super) fn of(x: Entries<'a>, p: f64) -> Result<Self, f64> {
        let top = x.largest()?;
        let m = x.size(top);
        if m.0.is_infinite() {
            return Ok(Self {
                x,
                p,
                top,
                alone: x.alone(top),
                parts: None,
            });
        }
        let base = base(m, p);
        let chunks = x.len().div_ceil(CHUNK);
        let chunk = |nth: usize| {
            let span = nth * CHUNK..((nth + 1) * CHUNK).min(x.len());
            terms(x, span, top, &base, p)
        };
        let partials = if chunks > 1 {
            crate::parallel::map_tasks(chunks, &chunk)
        } else {
            vec![chunk(0)]
        };
        let (rest, slack) = pairwise_fold(partials, (Pair(0.0, 0.0), 0.0), |a, b| {
            (a.0.add(b.0), a.1 + b.1)
        });
        // `log1p(R)` within 2^-95 of itself and of what `R` may lack, which
        // moves it by less; `u` within 2^-104 more of itself, and a least
        // subnormal where a tiny `p` scales it there.
        let log = if fused() {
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
        Ok(Self {
            x,
            p,
            top,
            alone: rest.0 == 0.0 && slack == 0.0,
            parts: Some(Parts { base, u, reach }),
        })
    }

    /// `u` of a slice whose largest magnitude is not alone: a pair times a
    /// power of two, so that it keeps its digits where the other terms are too
    /// small for [`terms`] to hold, or for a pair of itself.
    fn rise(&self) -> Option<Near> {
        let Self { x, p, .. } = *self;
        let Parts { base, u, reach } = self.parts.as_ref()?;
        if u.0 * p > 2f64.powi(-700) {
            return Some(Near {
                pair: *u,
                bound: *reach,
                power: 0,
            });
        }
        let fma = fused();
        let term = |k: usize| {
            let (d, bound) = log_over(x.size(k), base, fma);
            let t = times(d, Pair(p, 0.0));
            if t.0 < -REACH {
                return Near {
                    pair: Pair(0.0, 0.0),
                    bound: 1.0,
                    power: (-REACH * LOG2_E.0) as i64,
                };
            }
            let (pair, j) = scaled_exp_any((-t.0, -t.1));
            let relative = bound * p - t.0 * 2f64.powi(-102) + 2f64.powi(-98);
            Near {
                pair,
                bound: pair.0 * relative,
                power: -(j as i64),
            }
        };
        let others: Vec<_> = (0..x.len())
            .filter(|&k| k != self.top && x.at(k).0 != 0.0)
            .map(term)
            .collect();
        // `log1p(R)` is `R` but for less than a 2^700th of it.
        let sum = added(&others)?;
        let (s, k) = split(p);
        let u = sum.pair.div::<false>(Pair(s, 0.0));
        Some(Near {
            pair: u,
            bound: sum.bound / s + u.0 * 2f64.powi(-98),
            power: sum.power - i64::from(k),
        })
    }
}

/// `f (e^(c u) - 1)` for `u` as [`Scaled::rise`] has it: what `e^(c u)` moves
/// `f` by, as close relative to itself as `u` is. None where that is more
/// than a hundredth of `f`, beside which it loses no digits.
fn moved(f: Pair, c: Pair, u: Near) -> Option<Near> {
    let v = times(u.pair, c);
    let bound = u.bound * c.0.abs() + v.0.abs() * 2f64.powi(-102);
    let grown = if u.power + i64::from(split(v.0.abs()).1) < -600 {
        // `v` itself, but for less than a part 2^-599 of it.
        v
    } else if u.power == 0 && v.0.abs() < 0.01 {
        expm1::<false>(v)
    } else {
        return None;
    };
    let pair = f.mul::<false>(grown);
    Some(Near {
        pair,
        bound: 1.02 * f.0.abs() * bound + pair.0.abs() * 2f64.powi(-97),
        power: u.power,
    })
}

/// The p-norm `(Σ |x|^p)^(1 / p)` of a slice's entries for a finite order `p`
/// above zero, the value nearest it: the largest magnitude alone, rounded
/// from its exact parts, where every other entry is zero; else `m e^u` as a
/// pair settled by a bound -- `u`'s, `m`'s, the exponential's and the
/// product's -- or as the exact `m` and what `u` moves it by, which a halfway
/// point at `m` itself leaves the side of; and where neither can say, in
/// whole numbers ([`exact_norm`]). NaN where an entry is, infinite where one
/// is or passes the range, and zero for a slice of zeros or none.
pub(super) fn lp_norm(x: Entries<'_>, p: f64, nearest: Nearest) -> f64 {
    let scaled = match Scaled::of(x, p) {
        Ok(scaled) => scaled,
        Err(norm) => return norm,
    };
    let top = scaled.top;
    if scaled.alone {
        return x.magnitude(top, nearest);
    }
    let Some(Parts { base, u, reach }) = scaled.parts.filter(|parts| parts.u.0 <= 1500.0) else {
        // A largest magnitude past the largest float, or `m e^u` past
        // `2^-1074 e^1500`, which is.
        return f64::INFINITY;
    };
    let (e, k) = scaled_exp((-u.0, -u.1));
    let (s, power) = base.split;
    let w = s.mul::<false>(e);
    let apart = || {
        let mut by = moved(s, Pair(1.0, 0.0), scaled.rise()?)?;
        by.power += i64::from(power);
        let m: Vec<_> = x.magnitude_parts(top, false).collect();
        beside(&m, &[by], nearest)
    };
    (nearest.finish)(w, w.0 * (reach + 2f64.powi(-98)), power - k)
        .or_else(apart)
        .unwrap_or_else(|| exact_norm(&Whole::new(x, p, top), nearest.quotient))
}

/// `q^(p - 1)` at an entry of magnitude `a`, `q = a / m`, for an order of
/// whole and half numbers from one, as a pair within `p 2^-100 + 2^-98` of
/// itself, as a [`term`] is. None where it lies too low for a pair to hold
/// all its bits.
#[inline(always)]
fn half_integer_power(a: Pair, base: &Base) -> Option<Pair> {
    let (k, half) = base.half_integer.filter(|&(k, _)| k >= 1)?;
    let q = a.mul::<false>(base.inverse);
    if q.0 < 2f64.powi(-600) {
        return None;
    }
    let mut power = if k > 1 {
        powi(q, k - 1)
    } else {
        Pair(1.0, 0.0)
    };
    if half {
        power = power.mul::<false>(root(a).mul::<false>(base.inverse_root));
    }
    (power.0 >= 2f64.powi(-900)).then_some(power)
}

/// The slopes of a slice's p-norm at an incoming gradient of one, but for
/// their signs: `(|x| / N)^(p - 1)` at an entry, for a finite order `p` above
/// zero other than one.
#[derive(Clone, Copy)]
pub(super) struct UnitSlopes {
    parts: Parts,
    p: f64,
    /// `p - 1`, exactly.
    less: Pair,
    /// `(m / N)^(p - 1) = e^-c` as `e 2^-k`, beside `c = (p - 1) u` in
    /// float64, for an order of whole and half numbers from 1.5 whose `c` the
    /// exponential reaches.
    shared: Option<((Pair, i32), f64)>,
}

impl UnitSlopes {
    pub(super) fn new(parts: Parts, p: f64) -> Self {
        let (high, low) = two_sum(p, -1.0);
        let less = Pair(high, low);
        let shared = (parts.base.half_integer)
            .filter(|&(k, half)| k >= 2 || (k == 1 && half))
            .map(|_| times(parts.u, less))
            .filter(|c| c.0 <= 2980.0)
            .map(|c| (scaled_exp((c.0, c.1)), c.0));
        Self {
            parts,
            p,
            less,
            shared,
        }
    }

    /// The slope at an entry of magnitude `a`, its bound with room for the
    /// rounding of a product more: `q^(p - 1)` times `(m / N)^(p - 1)`, `q = a
    /// / m`, where both are products of pairs, and otherwise the exponential
    /// of `(p - 1)(d - u)`, `d = log q`. None past what that takes.
    #[inline(always)]
    pub(super) fn at(&self, a: Pair) -> Option<Near> {
        let Parts { base, u, reach } = &self.parts;
        if let Some(((e, k), c)) = self.shared
            && let Some(power) = half_integer_power(a, base)
        {
            // The power's bound, `c`'s rounding and what `u` may lack, the
            // exponential's 2^-100 and two products'.
            let relative = self.p * 2f64.powi(-100)
                + c * 2f64.powi(-103)
                + self.less.0 * reach
                + 2f64.powi(-97);
            let pair = e.mul::<false>(power);
            return Some(Near {
                pair,
                bound: pair.0 * relative,
                power: -i64::from(k),
            });
        }
        let (d, near) = log_over(a, base, fused());
        let t = times(d.add(u.neg()), self.less);
        if t.0.abs() > REACH {
            return None;
        }
        // `d - u` within its bound and `u`'s, times `p - 1`, and the rounding
        // of `t`; the exponential and a product within 2^-98 more.
        let (pair, j) = scaled_exp_any((-t.0, -t.1));
        let relative =
            self.less.0.abs() * (near + reach) + t.0.abs() * 2f64.powi(-102) + 2f64.powi(-98);
        Some(Near {
            pair,
            bound: pair.0 * relative,
            power: -(j as i64),
        })
    }
}

/// A row whose p-norm moves at an incoming gradient `g`, for a finite order
/// `p` above zero other than one: its slope at an entry is `g sign(x) (|x| /
/// N)^(p - 1)`.
pub(super) struct Row<'a> {
    pub(super) x: Entries<'a>,
    p: f64,
    g: f64,
    /// `g` as a signed significand from one to two and its power of two; `g`
    /// itself where it is zero or not finite.
    flow: (f64, i32),
    /// The row against its largest magnitude, or its norm where it has none
    /// to scale by.
    scaled: Result<Scaled<'a>, f64>,
    /// None where only whole numbers hold the largest magnitude.
    unit: Option<UnitSlopes>,
}

impl<'a> Row<'a> {
    pub(super) fn new(x: Entries<'a>, g: f64, p: f64) -> Self {
        let flow = if g == 0.0 || !g.is_finite() {
            (g, 0)
        } else {
            let (s, power) = split(g.abs());
            (s.copysign(g), power)
        };
        let scaled = Scaled::of(x, p);
        let parts = scaled.as_ref().ok().and_then(|scaled| scaled.parts);
        Self {
            x,
            p,
            g,
            flow,
            scaled,
            unit: parts.map(|parts| UnitSlopes::new(parts, p)),
        }
    }

    /// `g sign(x)` at the entry at `k`, which is not zero.
    pub(super) fn signed(&self, k: usize) -> f64 {
        if self.x.at(k).0 < 0.0 {
            -self.g
        } else {
            self.g
        }
    }

    /// The row in whole numbers; none where its norm is none to scale by.
    pub(super) fn whole(&self) -> Option<Whole<'a>> {
        let top = self.scaled.as_ref().ok()?.top;
        Some(Whole::new(self.x, self.p, top))
    }

    /// The slope at `k` of a row with no largest magnitude to scale by, whose
    /// norm is `norm`: `+0` across a row of zeros; NaN across one with a NaN,
    /// and at an infinite entry; and beside one the others' limits, `g sign(x)
    /// 0^(p - 1)`, and `g 0` at a zero.
    fn formula(&self, k: usize, norm: f64) -> f64 {
        if norm == 0.0 {
            0.0
        } else if norm.is_nan() || !self.x.finite(k) {
            f64::NAN
        } else if self.x.at(k).0 == 0.0 {
            self.g * 0.0
        } else {
            self.signed(k) * if self.p > 1.0 { 0.0 } else { f64::INFINITY }
        }
    }

    /// The slope at `k`: `g 0` at an entry of zero, a corner of the norm for
    /// an order below one; `g sign(x)` where it is the only one that is not,
    /// or for a `g` of zero or not finite; and any other as a pair within a
    /// bound ([`UnitSlopes::at`]).
    #[inline(always)]
    pub(super) fn addend(&self, k: usize) -> Addend {
        let scaled = match &self.scaled {
            Ok(scaled) => scaled,
            Err(norm) => return Addend::Exact(self.formula(k, *norm)),
        };
        let v = self.x.at(k);
        if v.0 == 0.0 {
            return Addend::Exact(self.g * 0.0);
        }
        let along = |flow: f64| if v.0 < 0.0 { -flow } else { flow };
        let (gs, power) = (along(self.flow.0), i64::from(self.flow.1));
        if scaled.alone || gs == 0.0 || !gs.is_finite() {
            return Addend::Exact(along(self.g));
        }
        let a = if v.0 < 0.0 { v.neg() } else { v };
        let Some(unit) = self.unit.as_ref().and_then(|unit| unit.at(a)) else {
            return Addend::Open;
        };
        Addend::Near(Near {
            pair: Pair(gs, 0.0).mul::<false>(unit.pair),
            bound: unit.bound * gs.abs(),
            power: unit.power + power,
        })
    }

    /// The slope at an entry level with the largest, as `g sign(x)` and what
    /// the others move it by: none for any other entry, or where they move it
    /// by much.
    pub(super) fn apart(&self, k: usize) -> Option<(f64, Near)> {
        let scaled = self.scaled.as_ref().ok()?;
        if !self.x.level(k, scaled.top) {
            return None;
        }
        let less = self.unit.as_ref()?.less;
        let mut by = moved(Pair(self.flow.0, 0.0), less.neg(), scaled.rise()?)?;
        by.power += i64::from(self.flow.1);
        if self.x.at(k).0 < 0.0 {
            by.pair = by.pair.neg();
        }
        Some((self.signed(k), by))
    }
}

/// Each slope of a slice's p-norm at an incoming `g`, `g sign(x) (|x| /
/// N)^(p - 1)` for a finite order `p` above zero other than one, into
/// `out`: the value nearest it, from a pair settled by a bound
/// ([`Row::addend`]), and where that cannot say, in whole numbers
/// ([`exact_slope`]).
pub(super) fn lp_slopes(x: Entries<'_>, g: f64, p: f64, nearest: Nearest, out: &mut [f64]) {
    let row = Row::new(x, g, p);
    let slopes = |start: usize, chunk: &mut [f64]| {
        let whole = OnceCell::new();
        for (offset, slot) in chunk.iter_mut().enumerate() {
            let k = start + offset;
            let settled = match row.addend(k) {
                Addend::Exact(value) => Some((nearest.narrow)(value)),
                Addend::Near(slope) => slope.finished(nearest),
                Addend::Open => None,
            };
            *slot = settled.unwrap_or_else(|| {
                let whole = whole.get_or_init(|| row.whole().expect("a largest magnitude"));
                let slope = Power::slope(vec![(whole, k, vec![(row.signed(k), 0)])]);
                exact_slope(&[], vec![slope], nearest)
            });
        }
    };
    crate::ops::map::par_out_chunks(out, CHUNK, &slopes);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `u = log(N / m)` against the whole numbers' at orders where what the
    /// other entries add is seen by a pair, by none, and by no exponential.
    #[test]
    fn a_rise_keeps_its_digits_however_small() {
        let x = [1.0, -0.5, 0.25, 0.0, 1e-3];
        for p in [0.25, 3.0, 60.5, 699.0, 701.0, 5000.25, 1e6, 1e9] {
            let row = Scaled::of(Entries::of(&x), p).expect("a largest magnitude");
            let u = row.rise().expect("within reach");
            assert!(
                u.bound <= u.pair.0 * p.max(1.0) * 2f64.powi(-94),
                "order {p}"
            );
            // `log2 u`, from the whole numbers at that order: the falls past
            // what they take are left for the leading term.
            let want = if p * 2f64.ln() < 2000.0 {
                let whole = Whole::new(Entries::of(&x), p, 0).rise(5);
                super::super::lp_whole::near(&whole).log2()
            } else {
                -p - p.log2()
            };
            let got = u.pair.0.log2() + u.power as f64;
            assert!(
                (got - want).abs() < 1e-9 * want.abs().max(1.0),
                "order {p}: {got} {want}"
            );
        }
        // One past every exponential is within its bound and no more.
        let row = Scaled::of(Entries::of(&x), 1e12).expect("a largest magnitude");
        let u = row.rise().expect("a bound");
        assert!(u.pair.0 == 0.0 && u.bound > 0.0);
    }

    /// `f (e^(c u) - 1)` where `u` is large though its power is not zero, as
    /// for a tiny order, has nothing to keep apart.
    #[test]
    fn what_moves_a_factor_by_much_is_not_taken_apart() {
        let one = Pair(1.0, 0.0);
        let of = |u: f64, power: i64| Near {
            pair: Pair(u, 0.0),
            bound: 0.0,
            power,
        };
        let near = |u: f64, at: i64| moved(one, one, of(u, at)).map(|w| w.pair.0);
        assert_eq!(near(0.5, 0), None);
        assert_eq!(near(1.5, 300), None);
        assert_eq!(near(1.5, -500), None);
        assert_eq!(near(1.5, -700), Some(1.5));
        assert_eq!(near(2f64.powi(-30), 0), Some(2f64.powi(-30).exp_m1()));
        // A factor that brings `u` back is part of its size.
        let wide = Pair(2f64.powi(400), 0.0);
        assert!(moved(one, wide, of(1.0, -700)).is_none());
        assert!(moved(one, wide, of(1.0, -1100)).is_some());
    }

    /// A bound that is needlessly loose changes no answer and leaves more of
    /// them to whole numbers, which take a thousand times as long: of slices
    /// that nothing singles out, at most one in a hundred.
    #[test]
    fn few_answers_are_left_to_whole_numbers() {
        use super::super::divergence::LEVELLED;
        use super::super::lp_normalize::{lp_normalized, lp_normalized_slopes};
        use super::super::{Against, Crossing, Spread, order_slope_sums};
        use crate::ops::norm_order::Order;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let size = 1.0 + (state >> 12) as f64 * 2f64.powi(-52);
            size * 2f64.powi((state % 17) as i32 - 8) * if state & 32 == 0 { 1.0 } else { -1.0 }
        };
        let (rows, width) = (40, 6);
        for nearest in [Nearest::of::<f32>(), Nearest::of::<f64>()] {
            for p in [0.3, 0.5, 1.5, 3.0, 7.3, 40.0, 1000.0, 1e5] {
                let [x, y, g] = [(); 3].map(|()| -> Vec<f64> {
                    let values = (0..rows * width).map(|_| next());
                    values.map(|v| (nearest.narrow)(v)).collect()
                });
                let mut out = vec![0.0; width];
                let before = LEVELLED.with(std::cell::Cell::get);
                for ((x, y), g) in (x.chunks(width).zip(y.chunks(width))).zip(g.chunks(width)) {
                    let d = Entries::between(x, y, 1e-6);
                    lp_norm(d, p, nearest);
                    lp_slopes(d, g[0], p, nearest, &mut out);
                    lp_normalized(x, &mut out, p, (1e-12, false), nearest);
                    let mut scratch = Default::default();
                    lp_normalized_slopes((x, g), p, 1.0, nearest, &mut scratch, &mut out);
                }
                let crossing = Crossing {
                    x: &x[..4 * width],
                    y: &y,
                    rows: 4,
                    width,
                    shift: 0.0,
                    grad: &g,
                    spread: &Spread::whole(width),
                    others: &|row| {
                        let place = |j: usize| Against {
                            row: j,
                            place: row * rows + j,
                        };
                        (0..rows).map(place).collect()
                    },
                    others_per_row: rows,
                };
                order_slope_sums(&crossing, Order::Power(p), nearest);
                let taken = LEVELLED.with(std::cell::Cell::get) - before;
                let answers = rows * (1 + 3 * width) + 4 * width;
                assert!(taken * 100 <= answers, "order {p}: {taken} of {answers}");
            }
        }
    }

    /// Distances and sums of slopes that only what lies far below a halfway
    /// point tells, settled without whole numbers.
    #[test]
    fn halfway_points_are_told_by_pairs() {
        let nearest = Nearest::of::<f64>();
        let (e, half) = (f64::EPSILON, f64::EPSILON / 2.0);
        for p in [3.0, 100.0, 1000.0, 1e5] {
            let (a, b) = ([1.0, 0.5, 0.0], [-half, 0.0, 0.0]);
            let x = Entries::between(&a, &b, 0.0);
            let m: Vec<_> = x.magnitude_parts(0, false).collect();
            let row = Scaled::of(x, p).expect("a largest magnitude");
            let base = row.parts.expect("pairs").base.split.0;
            let near = moved(base, Pair(1.0, 0.0), row.rise().expect("a bound"));
            if p > 50.0 {
                assert_eq!(
                    beside(&m, &[near.unwrap()], nearest),
                    Some(1.0 + e),
                    "order {p}"
                );
                assert_eq!(lp_norm(x, p, nearest), 1.0 + e, "order {p}");
            }
            // A slope short of its gradient by as little.
            let x = Entries::of(&a);
            let taken = Row::new(x, -2.0, p).apart(0);
            if p > 50.0 {
                let (value, rest) = taken.expect("a level entry");
                assert!(value == -2.0 && rest.pair.0 > rest.bound, "order {p}");
            }
            assert!(Row::new(x, -2.0, p).apart(1).is_none());
        }
    }
}
