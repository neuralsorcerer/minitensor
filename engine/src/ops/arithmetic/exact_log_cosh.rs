// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The log-cosh loss and its gradient, each rounded once.
//!
//! A term `log(cosh(d))` was formed in float64 with each piece's rounding
//! carried to one at the end, within an ulp or two, and a sum or a mean was
//! of the terms so rounded. Here each term, and each total, is the float
//! nearest its exact value; see [`log_cosh_losses`].
//!
//! The gradient of `log(cosh(p - t))` in a prediction is `tanh(p - t)`, times
//! the upstream gradient `g` and over the count `n` for a mean. It was `tanh`
//! of the rounded difference, times a rounded `1 / n`, times `g`: up to 2.3
//! ulps out. Here `tanh` is taken of the exact difference as a pair of floats
//! within 2^-97 of it, and its product with `g` and the quotient by the count
//! are carried with a bound. Where the bound does not settle the value it is
//! taken in whole numbers, `tanh` to as many limbs as it takes.

use super::activation::{alternating, reciprocal};
use super::divergence::{
    Put, Quotient, Term, fold, one_by_one, rounding, settled_losses, settled_total,
};
use super::regression::{Operands, divided, in_range, rounded};
use super::wide::{Wide, exp_neg, log1p_wide};
use super::{Carried, Element, Output, Total, two_sum};
use crate::ops::arithmetic::extended::{
    LN_2, Pair, Pairs, WIDTH, error_of, exp_pair, expm1, expm1_lanes, ln_1p_pair,
};
use std::mem::MaybeUninit;

/// Past this size of the difference `tanh` is within 2^-102 of one.
const SATURATED: f64 = 36.0;

/// Below this size of the difference `tanh(d)` is within `d^2 / 3`, under
/// 2^-97, of `d`: 2^-48.
const TINY: f64 = 1.0 / (1u64 << 48) as f64;

/// A run of log-cosh's gradients in its predictions, each `tanh(p - t) g /
/// count`, the operands as [`super::regression_slopes`] takes them: the
/// value of `T` nearest each wherever 65 limbs settle which that is, as they
/// have for every input tried.
#[inline(always)]
pub(super) fn tanh_slopes<I: Element, T: Output, const FMA: bool>(
    (x, (highs, lows), upstream): Operands<'_, I>,
    count: f64,
    out: &mut [MaybeUninit<T>],
) {
    let inverse = 1.0 / count;
    let g_at = |i: usize| upstream[if upstream.len() == 1 { 0 } else { i }].wide();
    let each = |i: usize| {
        let target = (highs[i].wide(), lows.map_or(0.0, |lows| lows[i]));
        tanh_term::<T, FMA>(x[i].wide(), target, g_at(i), (count, inverse))
    };
    if T::PLAIN && lows.is_none() {
        // For float32, first plain float64 -- `tanh` within some 2^-48 of
        // it, and the difference, the reciprocal of the count and the two
        // products a rounding each -- with a bound of 2^-40: a pass without
        // branches over a block, and then the block's terms it does not
        // settle, some three in a hundred thousand.
        let plain = |p: I, t: I, g: f64| {
            let value = tanh_plain::<FMA>(p.wide() - t.wide()) * g * inverse;
            let (narrow, clear) = T::settle_lanes(value, 0.0, value.abs() * 2f64.powi(-40));
            (narrow, clear & ((value == 0.0) | in_range(value)))
        };
        for (k, block) in out.chunks_mut(512).enumerate() {
            let span = 512 * k..512 * k + block.len();
            let (xs, ts) = (&x[span.clone()], &highs[span.clone()]);
            let mut rest = false;
            if upstream.len() == 1 {
                let g = upstream[0].wide();
                for ((cell, &p), &t) in block.iter_mut().zip(xs).zip(ts) {
                    let (value, settled) = plain(p, t, g);
                    cell.write(value);
                    rest |= !settled;
                }
            } else {
                let gs = &upstream[span.clone()];
                for (((cell, &p), &t), &g) in block.iter_mut().zip(xs).zip(ts).zip(gs) {
                    let (value, settled) = plain(p, t, g.wide());
                    cell.write(value);
                    rest |= !settled;
                }
            }
            if rest {
                for (cell, i) in block.iter_mut().zip(span) {
                    if !plain(x[i], highs[i], g_at(i)).1 {
                        cell.write(each(i));
                    }
                }
            }
        }
        return;
    }
    if T::PLAIN || !FMA {
        // A float32 loss beside an integer target's parts, which is rare,
        // and a CPU without fused multiply-adds, whose products' splits the
        // lanes below would only make longer.
        for (i, cell) in out.iter_mut().enumerate() {
            cell.write(each(i));
        }
        return;
    }
    // A few terms side by side: each `tanh` is a chain of some two hundred
    // operations, which they run together.
    let target = |i: usize| (highs[i].wide(), lows.map_or(0.0, |lows| lows[i]));
    let whole = out.len() / WIDTH * WIDTH;
    let (blocks, rest) = out.split_at_mut(whole);
    for (k, block) in blocks.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let start = WIDTH * k;
        let operands: [(f64, (f64, f64), f64); WIDTH] = std::array::from_fn(|lane| {
            let i = start + lane;
            (x[i].wide(), target(i), g_at(i))
        });
        let pairs = operands.map(|(p, target, _)| difference(p, target));
        let tanhs = tanh_lanes::<FMA>(pairs);
        for (lane, cell) in block.iter_mut().enumerate() {
            let parts = (pairs[lane], tanhs[lane]);
            cell.write(finish::<T, FMA>(
                operands[lane],
                (count, inverse),
                parts.0,
                parts.1,
            ));
        }
    }
    for (k, cell) in rest.iter_mut().enumerate() {
        cell.write(each(whole + k));
    }
}

/// `tanh(d)` in float64 without a branch, within some 2^-48 of it: `u / (u +
/// 2)` for `u = expm1(2|d|)`, signed as `d`, with `|d|` held at 20, past
/// which `tanh` is within 2^-56 of one. NaN for NaN.
#[inline(always)]
fn tanh_plain<const FMA: bool>(d: f64) -> f64 {
    let u = crate::ops::simd::expm1_reduced::<FMA>(2.0 * d.abs().clamp(0.0, 20.0));
    (u / (u + 2.0)).copysign(d)
}

/// One gradient, `tanh(p - t) g / count` for the target `high + low`: see
/// [`tanh_slopes`].
#[inline(always)]
fn tanh_term<T: Output, const FMA: bool>(
    p: f64,
    (high, low): (f64, f64),
    g: f64,
    (count, inverse): (f64, f64),
) -> T {
    let (head, tail) = difference(p, (high, low));
    let tanh = tanh_pair::<FMA>(head, tail);
    finish::<T, FMA>((p, (high, low), g), (count, inverse), (head, tail), tanh)
}

/// The exact difference `p - (high + low)` as the pair `head + tail`; an
/// integer target's parts leave the tail rounded, within 2^-105 of the
/// difference.
#[inline(always)]
fn difference(p: f64, (high, low): (f64, f64)) -> (f64, f64) {
    let (first, error) = two_sum(p, -high);
    if low == 0.0 {
        return (first, error);
    }
    let (head, second) = two_sum(first, -low);
    two_sum(head, error + second)
}

/// `tanh(head + tail)` as the pair `t + t'`, within 2^-97 of it, for a head
/// that is not zero: `-m / (2 + m)` for `m = expm1(-2|d|)`, both as pairs,
/// from [`TINY`] to [`SATURATED`], the difference itself below and one past.
/// Without a branch, every piece formed and one chosen, and the pairs'
/// `expm1` of an argument in its range whichever is.
#[inline(always)]
fn tanh_pair<const FMA: bool>(head: f64, tail: f64) -> (f64, f64) {
    let size = head.abs();
    let sign = 1f64.copysign(head);
    let between = (TINY..=SATURATED).contains(&size);
    let (a, a_low) = if between {
        (size, sign * tail)
    } else {
        (1.0, 0.0)
    };
    let m = expm1::<FMA>(Pair(-2.0 * a, -2.0 * a_low));
    let th = m.neg().div::<FMA>(Pair(2.0, 0.0).add(m));
    let (t, t_low) = if size > SATURATED {
        (sign, 0.0)
    } else {
        (sign * th.0, sign * th.1)
    };
    if size < TINY {
        (head, tail)
    } else {
        (t, t_low)
    }
}

/// [`tanh_pair`] on each of [`WIDTH`] lanes, to the same bits.
#[inline(always)]
fn tanh_lanes<const FMA: bool>(pairs: [(f64, f64); WIDTH]) -> [(f64, f64); WIDTH] {
    let size = pairs.map(|(head, _)| head.abs());
    let sign = pairs.map(|(head, _)| 1f64.copysign(head));
    let m = expm1_lanes::<FMA>(Pairs::of(|lane| {
        if (TINY..=SATURATED).contains(&size[lane]) {
            Pair(-2.0 * size[lane], -2.0 * sign[lane] * pairs[lane].1)
        } else {
            Pair(-2.0, 0.0)
        }
    }));
    let th = m.neg().div::<FMA>(Pairs::of(|_| Pair(2.0, 0.0)).add(m));
    std::array::from_fn(|lane| {
        let (t, t_low) = if size[lane] > SATURATED {
            (sign[lane], 0.0)
        } else {
            (sign[lane] * th.0[lane], sign[lane] * th.1[lane])
        };
        if size[lane] < TINY {
            pairs[lane]
        } else {
            (t, t_low)
        }
    })
}

/// [`tanh_term`] from the difference's pair and its `tanh`'s. Where an
/// operand or `g` is not finite, or the difference or `g` is zero, it is the
/// formula's, but for an infinite difference's finite gradient, whose
/// `tanh` is one, rounded once.
#[inline(always)]
fn finish<T: Output, const FMA: bool>(
    (p, (high, low), g): (f64, (f64, f64), f64),
    (count, inverse): (f64, f64),
    (head, tail): (f64, f64),
    (t, t_low): (f64, f64),
) -> T {
    let d = (p - high) - low;
    let operands = p.is_finite() && high.is_finite();
    if !(operands && g.is_finite()) || d == 0.0 || g == 0.0 {
        if !operands && d.is_infinite() && g.is_finite() && g != 0.0 {
            return T::narrow(exact_slope((d, 0.0), g, count, 0.0, rounding::<T>()));
        }
        // A zero signed as the formula signs it, NaN, or an infinity.
        return T::narrow(d.tanh() * g / count);
    }
    // Times `g`, the leading product's error exact and a bound of 2^-96 for
    // `tanh`'s and the rest's, then over the count.
    let product = t * g;
    let total = Carried {
        sum: product,
        error: error_of::<FMA>(t, g, product) + t_low * g,
        slack: product.abs() * 2f64.powi(-96),
    };
    let fine = in_range(product) & (g.abs() < 2f64.powi(990));
    let total = fine
        .then(|| divided::<FMA>(total, (count, inverse)))
        .flatten();
    match total.and_then(rounded::<T>) {
        Some(value) => value,
        None => T::narrow(exact_slope(
            (head, tail),
            g,
            count,
            2f64.powi(-200),
            rounding::<T>(),
        )),
    }
}

/// [`tanh_term`] in whole numbers, for a finite `g` and a difference `head +
/// tail`, neither zero.
///
/// Past `|d| = 354`, where `tanh` is one less 2^-1020 at most, it is the
/// quotient of `g` less `nudge` of it: a halfway point that `g / count` is
/// exactly goes toward zero, as the exact value does, and every other is
/// over 2^-107 of it away, beyond what the nudge or `tanh` moves -- and for
/// an infinite difference, whose `tanh` is one, a nudge of zero. Up to there
/// `tanh |d|` is `u / (2 - u)` for `u = 1 - e^(-2|d|)`, to as many limbs as
/// it takes (see [`settled_total`]): `u` as its series up to `|d| = 1/4`, its
/// terms falling from `2|d|` with nothing to cancel, and past it from the
/// exponential. `tanh` of a difference that is not zero is irrational, so
/// that no value is a halfway point.
#[cold]
#[inline(never)]
fn exact_slope((head, tail): (f64, f64), g: f64, count: f64, nudge: f64, round: Quotient) -> f64 {
    let size = head.abs();
    let sign = 1f64.copysign(head);
    if size > 354.0 {
        let numerator = Total::of_terms(&[(sign, g, 1.0), (-sign, g, nudge)]);
        return round(numerator, Total::of_terms(&[(count, 1.0, 1.0)]));
    }
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + 1;
        // `2|d|`, exactly.
        let x = Wide::of(2.0 * size).plus(&Wide::of(2.0 * tail.abs()), sign * tail < 0.0, l);
        let u = if size <= 0.25 {
            alternating(x.clone(), &x, |n| n + 1, l)
        } else {
            Wide::of(1.0).plus(&exp_neg(&x, 2.0 * size, l), true, l)
        };
        let tanh = u.times(&reciprocal(&Wide::of(2.0).plus(&u, true, l), l), l);
        put(&tanh, &[(sign * g, 0)], &[(g.abs(), 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, count, round)
}

/// `log_cosh_loss`'s loss for predictions `p` and targets `high + low` -- an
/// integer target's float64 parts, `low` zero but past 2^53 -- each term
/// `log(cosh(p - t))`, or with a divisor their total over it -- one for a
/// sum, the count of terms for a mean -- as [`settled_losses`] rounds them.
///
/// Below `|d| = 1` a term is `log1p(c)` for `c = cosh(d) - 1`, which is
/// `u^2 / (2 (1 + u))` for `u = expm1(|d|)`: every piece a pair of floats
/// and none of them cancelling, within 2^-94 of the term. From one up it is
/// `|d| - log 2 + log1p(e^(-2|d|))`, within `2^-96 (1 + |d|)`, the last part
/// only its bound past `|d| = 330`. Float32 tries plain float64 first,
/// within 2^-46 of each term. A NaN, or an infinite difference, takes the
/// formula's value.
pub(crate) fn log_cosh_losses<T: Output>(
    p: &[f64],
    (highs, lows): (&[f64], Option<&[f64]>),
    divisor: Option<f64>,
) -> Vec<T> {
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    let target = |i: usize| (highs[i], lows.map_or(0.0, |lows| lows[i]));
    let term = |i: usize, plain: bool| log_cosh_term(p[i], target(i), plain, fma);
    let exact = |run: std::ops::Range<usize>, divisor: f64, quotient: Quotient| {
        let terms: Vec<_> = run.map(|i| (p[i], target(i))).collect();
        exact_losses(&terms, divisor, quotient)
    };
    settled_losses(p.len(), &one_by_one(term), &exact, divisor)
}

/// One term of [`log_cosh_losses`] as the sum takes it.
#[inline(always)]
fn log_cosh_term(p: f64, (high, low): (f64, f64), plain: bool, fma: bool) -> Term {
    let first = p - high;
    if !first.is_finite() {
        // NaN stays NaN; an infinite difference, or one past the largest
        // float, has an infinite loss. Taken before the pair, whose error
        // terms an infinity would make NaN.
        return Term::Outright((first - low).abs());
    }
    let (head, tail) = difference(p, (high, low));
    if head == 0.0 {
        return Term::Outright(0.0);
    }
    if plain {
        let value = plain_term(head, tail);
        return Term::Carried(Carried {
            sum: value,
            error: 0.0,
            slack: value * 2f64.powi(-46),
        });
    }
    let (size, low) = if head < 0.0 {
        (-head, -tail)
    } else {
        (head, tail)
    };
    if size < 2f64.powi(-450) {
        return Term::Exact;
    }
    let ln_1p = |w: Pair| {
        if fma {
            ln_1p_pair::<true>(w)
        } else {
            ln_1p_pair::<false>(w)
        }
    };
    let (value, bound) = if size < 1.0 {
        let u = if fma {
            expm1::<true>(Pair(size, low))
        } else {
            expm1::<false>(Pair(size, low))
        };
        let c = u
            .mul::<false>(u)
            .div::<false>(Pair(2.0, 0.0).add(Pair(2.0 * u.0, 2.0 * u.1)));
        let value = ln_1p(c);
        (value, value.0 * 2f64.powi(-90))
    } else {
        let rest = if size <= 330.0 {
            let e = if fma {
                exp_pair::<true>(Pair(-2.0 * size, -2.0 * low))
            } else {
                exp_pair::<false>(Pair(-2.0 * size, -2.0 * low))
            };
            ln_1p(e)
        } else {
            Pair(0.0, 0.0)
        };
        let value = Pair(size, low).add(LN_2.neg()).add(rest);
        // Below 2^-952 past 330.
        (value, (1.0 + size) * 2f64.powi(-96) + 2f64.powi(-952))
    };
    Term::Carried(Carried {
        sum: value.0,
        error: value.1,
        slack: bound,
    })
}

/// [`log_cosh_losses`]'s total of `terms` over `divisor` in whole numbers
/// (see [`settled_total`]): below `|d| = 1` `log1p` of `cosh(d) - 1`, its
/// series to as many limbs as it takes, and from one up `|d|` exactly less
/// `log 2` and the `log1p` of `e^(-2|d|)`, which below `e^-2980` is a
/// positive amount under 2^-4298.
#[cold]
#[inline(never)]
fn exact_losses(terms: &[(f64, (f64, f64))], divisor: f64, quotient: Quotient) -> f64 {
    /// A term's part taken to `l` limbs at each level: `log1p(cosh(d) -
    /// 1)`, or `log1p(e^(-2|d|))`, for `|d|` exactly.
    enum Piece {
        Cosh(Vec<u64>, i64),
        Exp(Vec<u64>, i64, f64),
        Tiny,
    }
    let (mut exact, mut multiple, mut size, mut pieces) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &(p, (high, low)) in terms {
        let difference = [
            ([p, 1.0, 1.0, 1.0], 0),
            ([-high, 1.0, 1.0, 1.0], 0),
            ([-low, 1.0, 1.0, 1.0], 0),
        ];
        let (negative, limbs, least) = Total::of_scaled(&difference).difference();
        if limbs.iter().all(|&limb| limb == 0) {
            continue;
        }
        let approx = ((p - high) - low).abs();
        if approx < 1.0 {
            pieces.push(Piece::Cosh(limbs, i64::from(least)));
            continue;
        }
        let sign = if negative { -1.0 } else { 1.0 };
        exact.extend(difference.map(|([part, ..], place)| ([sign * part, 1.0, 1.0, 1.0], place)));
        multiple.push(([-1.0, 1.0, 1.0, 1.0], 0));
        size.push(([1.0, 1.0, 1.0, 1.0], 0));
        pieces.push(if approx > 1490.0 {
            Piece::Tiny
        } else {
            Piece::Exp(limbs, i64::from(least) + 1, 2.0 * approx)
        });
        for terms in [&mut exact, &mut multiple, &mut size] {
            fold(terms);
        }
    }
    let wides = |l: usize, reach: i32, put: &mut Put<'_>| {
        for piece in &pieces {
            match piece {
                Piece::Cosh(limbs, least) => {
                    // `cosh(d) - 1`, every term of its series positive.
                    let d = Wide::cut(limbs.clone(), *least, l + 1);
                    let square = d.times(&d, l);
                    let mut term = square.over(2, l);
                    let mut sum = term.clone();
                    for k in 2u64.. {
                        term = term.times(&square, l).over((2 * k - 1) * (2 * k), l);
                        if term.top() < sum.top() - 64 * l as i64 - 8 {
                            break;
                        }
                        sum = sum.plus(&term, false, l);
                    }
                    put(&log1p_wide(&sum, l), &[(1.0, 0)], &[(1.0, 0)]);
                }
                Piece::Exp(limbs, least, approx) => {
                    let y = Wide::cut(limbs.clone(), *least, l + 1);
                    put(
                        &log1p_wide(&exp_neg(&y, *approx, l), l),
                        &[(1.0, 0)],
                        &[(1.0, 0)],
                    );
                }
                Piece::Tiny => {
                    // Between zero and 2^-4298: its middle, and all of it as
                    // what it may lack.
                    let tiny = Wide::cut(vec![1], -4299, 1);
                    put(&tiny, &[(1.0, 0)], &[(1.0, -reach)]);
                }
            }
        }
    };
    settled_total(&exact, (&multiple, &size), &wides, divisor, quotient)
}

/// `log(cosh(d))` for the difference `d = head + tail`, a two-sum's pair,
/// with each piece's rounding carried to one at the end.
///
/// Below `|d| = 1` it is `log1p(c)` for `c = cosh(d) - 1`, which cancels
/// nothing: `c` is the series `d^2/2 + d^4/24 + ...` as a pair, its leading
/// term formed exactly, and the pair's tail moves the logarithm of its head
/// by the slope, `1 / (1 + c)`. From `1` up it is `|d| - log 2` -- exact, as
/// a pair against `log 2` in two parts -- plus `log1p(exp(-2|d|))`, at most a
/// third of it. The tail of `d` moves the value by `tanh(d)` times itself.
///
/// It took `log1p(u^2 / (2 (1 + u)))` for `u = expm1(|d|)` below 20, which
/// doubles the error of `expm1` in `u^2` and rounds four times besides: up to
/// four ulps, more with a coarser `expm1`.
fn plain_term(head: f64, tail: f64) -> f64 {
    use crate::ops::arithmetic::rounded_once::{product_error, two_sum};
    /// `log 2` less the float64 nearest it.
    const LN_2_LOW: f64 = 2.319_046_813_846_299_6e-17;
    /// `1 / (2k)!` for `k` from 2 to 9: the series of `cosh(d) - 1 - d^2/2`
    /// in `s = d^2`, to the term below `2^-53` of the whole at `|d| = 1`.
    const SERIES: [f64; 8] = [
        1.0 / 24.0,
        1.0 / 720.0,
        1.0 / 40_320.0,
        1.0 / 3_628_800.0,
        1.0 / 479_001_600.0,
        1.0 / 87_178_291_200.0,
        1.0 / 20_922_789_888_000.0,
        1.0 / 6_402_373_705_728_000.0,
    ];

    if !head.is_finite() {
        // NaN stays NaN; an infinite difference, or one past the largest
        // float, has an infinite loss.
        return head.abs();
    }
    // The tail's share, `tanh(d)` of it: none for a float32 difference,
    // which float64 holds exactly.
    let slope = if tail == 0.0 { 0.0 } else { head.tanh() * tail };
    let magnitude = head.abs();
    if magnitude >= 1.0 {
        let (excess, excess_low) = two_sum(magnitude, -std::f64::consts::LN_2);
        let rest = (-2.0 * magnitude).exp().ln_1p();
        return excess + (((excess_low - LN_2_LOW) + rest) + slope);
    }
    let half = 0.5 * magnitude;
    let leading = magnitude * half;
    if leading < 1e-290 {
        // `d^2/2` rounded once, and nothing past it within reach of the
        // float: the series' next term is `d^2/12` of this one.
        return leading + slope;
    }
    let s = magnitude * magnitude;
    let series = SERIES.iter().rev().fold(0.0, |acc, &c| acc * s + c) * s * s;
    let (c, c_low) = two_sum(leading, product_error(magnitude, half, leading) + series);
    c.ln_1p() + (c_low / (1.0 + c) + slope)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A float of either sign, its exponent drawn from `low..high` and its
    /// 52 bits from `state`, which steps as a splitmix generator.
    pub(in crate::ops::arithmetic::exact_sum) fn draw(
        state: &mut u64,
        (low, high): (i32, i32),
    ) -> f64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let power = low + (z % (high - low) as u64) as i32;
        let value = libm::scalbn(1.0 + (z >> 12) as f64 * 2f64.powi(-52), power);
        if z >> 11 & 1 == 0 { value } else { -value }
    }

    #[test]
    fn slopes_are_the_nearest_floats() {
        // `(p, t, g, count)` and the nearest float64 and float32.
        let cases = [
            (0.3, 0.0, 1.0, 1.0, 0.2913126124515909, 0.2913126051425934),
            (1e-20, 0.0, 1.0, 1.0, 1e-20, 9.999999682655225e-21),
            (
                2.5,
                0.0,
                -3.0,
                7.0,
                -0.42283469920775585,
                -0.42283469438552856,
            ),
            (100.0, 0.0, 1.0, 3.0, 0.3333333333333333, 0.3333333432674408),
            (1.0, 1e-17, 1.0, 1.0, 0.7615941559557649, 0.7615941762924194),
            (
                0.2,
                0.1,
                5.0,
                11.0,
                0.04530363392043447,
                0.04530363529920578,
            ),
            (
                -0.7,
                2.0,
                1.0,
                1000.0,
                -0.0009910074536781176,
                -0.000991007429547608,
            ),
            (3e-310, 0.0, 1.0, 1.0, 3e-310, 0.0),
            (
                0.25,
                0.0,
                1.0,
                1.0,
                0.24491866240370913,
                0.24491865932941437,
            ),
            (
                0.2500000000000001,
                0.0,
                1.0,
                1.0,
                0.24491866240370924,
                0.24491865932941437,
            ),
            // `g / count` on a halfway point, `tanh` all but one: toward zero.
            (
                400.0,
                0.0,
                3.0 * f64::from_bits(1),
                2.0,
                f64::from_bits(1),
                0.0,
            ),
        ];
        for (p, t, g, count, wide, narrow) in cases {
            let operands = (g, count);
            let fast: f64 = tanh_term::<f64, false>(p, (t, 0.0), g, (count, 1.0 / count));
            let fast32: f32 = tanh_term::<f32, false>(p, (t, 0.0), g, (count, 1.0 / count));
            let pair = difference(p, (t, 0.0));
            let exact = exact_slope(pair, g, count, 2f64.powi(-200), rounding::<f64>());
            let exact32 = exact_slope(pair, g, count, 2f64.powi(-200), rounding::<f32>());
            assert_eq!(fast.to_bits(), wide.to_bits(), "{p:e} {t:e} {operands:?}");
            assert_eq!(exact.to_bits(), wide.to_bits(), "{p:e} {t:e} {operands:?}");
            assert_eq!(fast32.to_bits(), (narrow as f32).to_bits(), "{p:e} {t:e}");
            assert_eq!(
                exact32.to_bits(),
                f64::from(narrow as f32).to_bits(),
                "{p:e}"
            );
        }
    }

    #[test]
    fn whole_numbers_agree_with_the_settled_pairs() {
        // The pairs are right wherever their bound settles, which is all but
        // everywhere, so that the whole numbers must agree with them there.
        let mut state = 7;
        for k in 0..1500 {
            let reach = [(-1074, -40), (-40, -1), (-3, 9), (-1, 2)][k % 4];
            let p = draw(&mut state, reach);
            let t = if k % 3 == 0 {
                0.0
            } else {
                draw(&mut state, reach)
            };
            let g = draw(&mut state, (-60, 60));
            let count = (1 + k % 97) as f64;
            let pair = difference(p, (t, 0.0));
            if pair.0 == 0.0 {
                continue;
            }
            let inverse = 1.0 / count;
            let fast: f64 = tanh_term::<f64, false>(p, (t, 0.0), g, (count, inverse));
            let exact = exact_slope(pair, g, count, 2f64.powi(-200), rounding::<f64>());
            assert_eq!(fast.to_bits(), exact.to_bits(), "{p:e} {t:e} {g:e} {count}");
            let fast32: f32 = tanh_term::<f32, false>(p, (t, 0.0), g, (count, inverse));
            let exact32 = exact_slope(pair, g, count, 2f64.powi(-200), rounding::<f32>());
            assert_eq!(
                f64::from(fast32).to_bits(),
                exact32.to_bits(),
                "{p:e} {t:e} {g:e}"
            );
        }
    }
}
