// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The Kullback-Leibler divergence's loss, and its gradient in its target.
//!
//! A term `t log(t / p)` of `kl_div` was formed in float64 from the ratio, or
//! from `(t - p) / p` within a factor of two, its logarithm and a product,
//! each rounded, and a sum or a mean was the sum of the terms so rounded: for
//! predictions near their targets a third of the float64 terms were not the
//! float nearest the exact one, and half of the sums and means, whose terms
//! all but cancel. Here each term, and each total, is the float nearest its
//! exact value; see [`kl_losses`].
//!
//! The term has the slope `1 + log(t / p)` in its
//! target. It was `log t - log p + 1`, each logarithm rounded: where the two
//! cancel, as a good prediction's do, the slope kept the roundings of numbers
//! the size of `log t`, hundreds of ulps of it, and near `p = e t`, where the
//! slope is zero, nothing else. Here `log(t / p)` is a pair of floats -- the
//! ratio as a pair, brought within a factor of `sqrt 2` of one by a power of
//! two, the `log1p` of what is left and the power's logarithm as pairs -- one
//! is added to it exactly, and its product with the incoming gradient and the
//! quotient by the count are carried with a bound. Where that leaves the slope
//! below 2^-20, it is `log1p((e t - p) / p)` instead, the numerator exact in
//! whole numbers but for the 2^-217 of `e` its four floats leave out: the
//! slope of float64 operands comes within some 2^-112 of zero, past the reach
//! of any pair of `log 2`'s size. Where the bound does not settle the value it
//! is taken in whole numbers, the logarithm to as many limbs as it takes.

use super::carried::{divided, in_range, rounded, times};
use super::levels::{Put, settled_total};
use super::losses::{Term, one_by_one, settled_losses};
use super::nearest::{Quotient, rounding};
use super::wide::{Wide, log1p_wide, whole};
use super::{Carried, Element, Output, Total, fold, product_error, two_sum};
use crate::ops::arithmetic::extended::{Pair, ln_1p_pair, ln_pair};
use std::mem::MaybeUninit;
use std::ops::Range;

/// `e` as four floats, each the float64 nearest what the ones before leave:
/// within 2^-217 of it.
const E: [f64; 4] = [
    std::f64::consts::E,
    1.445_646_891_729_250_2e-16,
    -2.127_717_108_038_176_8e-33,
    1.515_630_159_841_219_1e-49,
];

/// Each `(1 + log(t / p)) g / count`, `g` one incoming gradient for every
/// term or each term's own: the value of `T` nearest it wherever 65 limbs
/// settle which that is, as they have for every input tried. A target or
/// prediction that is zero or not finite takes the formula's value.
pub(crate) fn kl_target_slopes<T: Element + Output>(
    (t, p): (&[T], &[T]),
    upstream: &[f64],
    count: f64,
) -> Vec<T> {
    let fma = super::splits_fused();
    let inverse = 1.0 / count;
    let flow = |i: usize| upstream[if upstream.len() == 1 { 0 } else { i }];
    // For float32, first plain float64: the ratio and the slope a rounding
    // each, the logarithm within 2^-51 of it, and the products two more,
    // with a bound of 2^-44 of `1 + |log|` and 2^-48 of the value. Where the
    // slope is near zero the bound is most of it, and the pairs take it.
    let plain = |i: usize| {
        let (t, p, g) = (t[i].wide(), p[i].wide(), flow(i));
        let log = crate::ops::simd::log_core::<false, false>(t / p, 0.0);
        let value = (1.0 + log) * g * inverse;
        let bound =
            (g * inverse).abs() * (1.0 + log.abs()) * 2f64.powi(-44) + value.abs() * 2f64.powi(-48);
        let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
        let ordinary = (t > 0.0) & (p > 0.0) & in_range(t / p) & in_range(value);
        (narrow, clear & ordinary)
    };
    let fill = |out: &mut [MaybeUninit<T>]| {
        crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
            for (k, cell) in part.iter_mut().enumerate() {
                let i = start + k;
                if T::PLAIN {
                    let (value, settled) = plain(i);
                    if settled {
                        cell.write(value);
                        continue;
                    }
                }
                let operands = (t[i].wide(), p[i].wide(), flow(i));
                cell.write(target_slope(operands, (count, inverse), fma));
            }
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(t.len(), fill) }
}

/// One slope of [`kl_target_slopes`].
#[inline(always)]
fn target_slope<T: Output>(
    (t, p, g): (f64, f64, f64),
    (count, inverse): (f64, f64),
    fma: bool,
) -> T {
    let ordinary = t.is_finite() && p.is_finite() && g.is_finite() && t > 0.0 && p > 0.0;
    if !ordinary {
        return T::narrow((t.ln() - p.ln() + 1.0) * g / count);
    }
    let (log, bound) = log_ratio(t, p, fma);
    let slope = Pair(1.0, 0.0).add(log);
    let (slope, bound) = if slope.0.abs() < 2f64.powi(-20) {
        let slope = slope_near_zero(t, p, fma);
        (slope, slope.0.abs() * 2f64.powi(-96))
    } else {
        (slope, bound)
    };
    if g == 0.0 {
        // Signed as the slope and `g` sign it.
        return T::narrow(slope.0 * g / count);
    }
    let product = slope.0 * g;
    let total = Carried {
        sum: product,
        error: product_error(slope.0, g, product) + slope.1 * g,
        slack: bound * g.abs(),
    };
    let fine = in_range(product) & (g.abs() < 2f64.powi(990)) & (slope.0.abs() < 2f64.powi(990));
    let total = fine
        .then(|| divided::<false>(total, (count, inverse)))
        .flatten();
    match total.and_then(rounded::<T>) {
        Some(value) => value,
        None => T::narrow(exact_target_slope((t, p), g, count, rounding::<T>())),
    }
}

/// `log(t / p)` as a pair for `t` and `p` positive and finite, and a bound on
/// its error, with one's rounding added to it: `2^-98 (1 + |log|)` where the
/// ratio is taken as a pair -- the quotient and its exact remainder over `p`,
/// all three far enough inside the range for the remainder's product to
/// split -- and otherwise `log t - log p`, each a pair, within `2^-98 (1 +
/// |log t| + |log p|)`.
#[inline(always)]
fn log_ratio(t: f64, p: f64, fma: bool) -> (Pair, f64) {
    let ratio = t / p;
    let inside = |x: f64| (x >= 2f64.powi(-960)) & (x <= 2f64.powi(990));
    if inside(t) && inside(p) && inside(ratio) {
        let back = ratio * p;
        // `back` is within a rounding of `t`, so the first difference is exact.
        let remainder = (t - back) - product_error(ratio, p, back);
        let (head, tail) = two_sum(ratio, remainder / p);
        let log = ln_pair(Pair(head, tail), fma);
        return (log, (1.0 + log.0.abs()) * 2f64.powi(-98));
    }
    let (a, b) = (ln_pair(Pair(t, 0.0), fma), ln_pair(Pair(p, 0.0), fma));
    let bound = (1.0 + a.0.abs() + b.0.abs()) * 2f64.powi(-98);
    (a.add(b.neg()), bound)
}

/// `1 + log(t / p)` where it is near zero, as a pair within 2^-96 of it:
/// `log1p(w)` for `w = (e t - p) / p`, its numerator exact in whole numbers
/// but for the 2^-217 of `e` that [`E`] leaves out -- some 2^-105 of the
/// slope -- and the quotient a pair from two roundings, of it and of what it
/// leaves.
#[cold]
#[inline(never)]
fn slope_near_zero(t: f64, p: f64, fma: bool) -> Pair {
    let mut terms = vec![
        (E[0], t, 1.0),
        (E[1], t, 1.0),
        (E[2], t, 1.0),
        (E[3], t, 1.0),
    ];
    terms.push((-1.0, p, 1.0));
    let over = || Total::of_terms(&[(p, 1.0, 1.0)]);
    let head: f64 = Total::of_terms(&terms).quotient(over());
    terms.push((-head, p, 1.0));
    let tail: f64 = Total::of_terms(&terms).quotient(over());
    let (head, tail) = two_sum(head, tail);
    if fma {
        ln_1p_pair::<true>(Pair(head, tail))
    } else {
        ln_1p_pair::<false>(Pair(head, tail))
    }
}

/// [`target_slope`] past what the bound settles, for `t` and `p` positive
/// and finite and `g` not zero, in whole numbers (see [`settled_total`]):
/// `g` and its product with `log(t / p)`, taken as [`log_parts`] does. Where
/// `t` and `p` are unequal the logarithm is irrational, so that no value is
/// a halfway point, nor zero.
#[cold]
#[inline(never)]
fn exact_target_slope(operands: (f64, f64), g: f64, count: f64, quotient: Quotient) -> f64 {
    let (sign, k, n, s) = log_parts(operands);
    let k = f64::from(k);
    let wides = |l: usize, put: &mut Put<'_>| {
        let u = Wide::of(n as f64).over(s, l);
        put(&log1p_wide(&u, l), &[(sign * g, 0)], &[(g.abs(), 0)]);
    };
    settled_total(
        &[([g, 1.0, 1.0, 1.0], 0)],
        (
            &[([sign * g, k, 1.0, 1.0], 0)],
            &[([g.abs(), k, 1.0, 1.0], 0)],
        ),
        &wides,
        count,
        quotient,
    )
}

/// `log(t / p)` for `t` and `p` positive and finite, as `σ (k log 2 +
/// log1p(n / s))`: the larger of the two over the smaller as `2^k (1 + n /
/// s)`, for whole numbers `n` below `s`, and `σ` one where `t` is the larger.
fn log_parts((t, p): (f64, f64)) -> (f64, i32, u64, u64) {
    let (sign, larger, smaller) = if t > p { (1.0, t, p) } else { (-1.0, p, t) };
    let ((b, eb), (s, es)) = (whole(larger), whole(smaller));
    if b >= s {
        (sign, eb - es, b - s, s)
    } else {
        (sign, eb - es - 1, 2 * b - s, s)
    }
}

/// `kl_div`'s loss for targets `t` and predictions `p`, neither negative:
/// each term `t log(t / p)`, or with a divisor their total over it -- one for
/// a sum, the count of terms for a mean, the batch for `batchmean` -- as
/// [`settled_losses`] rounds them.
///
/// A term is carried with a bound: within a factor of two of each other as
/// `(t - p) + p φ(w)` for `w = (t - p) / p`, the first part exact and the
/// second never negative (see [`phi`]), so that where a prediction is near
/// its target -- where the terms of a sum all but cancel, to some `w^2` of
/// themselves -- what the bound covers is that much smaller; further apart
/// as `t log(t / p)` from the ratio as a pair (see [`log_ratio`]). Float32
/// tries plain float64 first, within 2^-46 of each term. A zero target's
/// term is zero whatever the prediction, and so is the term of a target
/// equal to its prediction; a NaN makes the term NaN, and a zero or infinite
/// prediction, or an infinite target, the formula's infinity or NaN.
pub(crate) fn kl_losses<T: Element + Output>(t: &[T], p: &[T], divisor: Option<f64>) -> Vec<T> {
    let fma = super::splits_fused();
    let term = |i: usize, plain: bool| kl_term(t[i].wide(), p[i].wide(), plain, fma);
    let exact = |run: Range<usize>, divisor: f64, quotient: Quotient| {
        let pairs: Vec<(f64, f64)> = run
            .map(|i| (t[i].wide(), p[i].wide()))
            .filter(|&(t, p)| t != 0.0 && t != p)
            .collect();
        exact_losses(&pairs, divisor, quotient)
    };
    settled_losses(t.len(), &one_by_one(term), &exact, divisor)
}

/// The term `t log(t / p)` for a target and a prediction neither negative:
/// outright where it is zero or the formula's NaN or infinity, and otherwise
/// carried, from plain float64 where `plain`. A product below 2^-900 in size
/// is only its bound, which it adds to.
#[inline(always)]
fn kl_term(t: f64, p: f64, plain: bool, fma: bool) -> Term {
    if t == 0.0 {
        return Term::Outright(0.0);
    }
    if !(t.is_finite() && p.is_finite() && p > 0.0) {
        return Term::Outright(plain_term(t, p));
    }
    if t == p {
        return Term::Outright(0.0);
    }
    if plain {
        let value = plain_term(t, p);
        return Term::Carried(Carried {
            sum: value,
            error: 0.0,
            slack: value.abs() * 2f64.powi(-46),
        });
    }
    if t.max(p) >= 2f64.powi(990) {
        return Term::Exact;
    }
    let part = match near(t, p) {
        Some(w) => {
            let (phi, bound) = phi(w, fma);
            // Exact: the two are within a factor of two of each other.
            let difference = t - p;
            let exact = Carried {
                sum: difference,
                error: 0.0,
                slack: 0.0,
            };
            (difference.abs() <= 2f64.powi(900))
                .then(|| times(p, phi, p * bound))
                .flatten()
                .map(|part| exact.merge(part))
        }
        None => {
            let (log, bound) = log_ratio(t, p, fma);
            times(t, log, t * bound)
        }
    };
    part.map_or(Term::Exact, Term::Carried)
}

/// `w = (t - p) / p` as a pair, within 2^-104 of itself, for a target and a
/// prediction positive, finite and below 2^990, where they lie within a
/// factor of two of each other; None further apart. Both are first moved
/// by the power of two that brings `p` to `[1, 2)`, exactly, so that the
/// difference is exact, and the quotient's remainder too.
#[inline(always)]
fn near(t: f64, p: f64) -> Option<Pair> {
    let (t, p) = if p < f64::MIN_POSITIVE {
        (t * 2f64.powi(64), p * 2f64.powi(64))
    } else {
        (t, p)
    };
    let power = ((p.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    let scale = f64::from_bits(((1023 - power) as u64) << 52);
    let (t, p) = (t * scale, p * scale);
    if !(0.5 * p <= t && t <= 2.0 * p) {
        return None;
    }
    let difference = t - p;
    let quotient = difference / p;
    let back = quotient * p;
    // `back` is within a rounding of the difference, so the first
    // subtraction is exact, and the remainder is exact as well.
    let remainder = (difference - back) - product_error(quotient, p, back);
    let (head, tail) = two_sum(quotient, remainder / p);
    Some(Pair(head, tail))
}

/// `φ(w) = (1 + w) log1p(w) - w` as a pair, for `w` from -1/2 to one, and a
/// bound on its error: `t log(t / p)` is `(t - p) + p φ(w)` for `w = (t -
/// p) / p`, and `φ` is never negative, near `w^2 / 2` for a small `w`.
///
/// Below 2^-20 in size its series, `(w^2 / 2) (1 - w / 3 + w^2 / 6 - w^3 /
/// 10 + w^4 / 15 - ...)`, `w / 3` as a pair and the rest plain, within 2^-94
/// of `w^2`, which the bound of 2^-92 of it takes; further out `(1 + w)
/// log1p(w) - w` from `log1p(w)` as a pair, within 2^-98 of itself for every
/// `w` tried and taken as within 2^-94, which leaves `φ` within 2^-92 of `w`
/// and the bound 2^-88 of it.
#[inline(always)]
fn phi(w: Pair, fma: bool) -> (Pair, f64) {
    if w.0.abs() < 2f64.powi(-20) {
        let s = w.0 * w.0;
        let (s, t) = two_sum(s, product_error(w.0, w.0, s) + 2.0 * w.0 * w.1);
        let third = w.0 / 3.0;
        let back = 3.0 * third;
        // Exact, as `near`'s remainder is.
        let remainder = (w.0 - back) - product_error(3.0, third, back);
        let third = Pair(third, (remainder + w.1) / 3.0);
        let rest = s * (1.0 / 6.0 - 0.1 * w.0 + s / 15.0);
        let factor = Pair(1.0, 0.0).add(third.neg()).add(Pair(rest, 0.0));
        let phi = Pair(s, t).mul::<false>(factor);
        return (Pair(0.5 * phi.0, 0.5 * phi.1), s * 2f64.powi(-92));
    }
    let log = if fma {
        ln_1p_pair::<true>(w)
    } else {
        ln_1p_pair::<false>(w)
    };
    let phi = Pair(1.0, 0.0).add(w).mul::<false>(log).add(w.neg());
    (phi, w.0.abs() * 2f64.powi(-88))
}

/// The term `t log(t / p)` in plain float64, for a target and a prediction
/// neither negative: zero where the target is, whatever the prediction.
/// Within a factor of two of each other `t - p` is exact and the logarithm
/// is `log1p((t - p) / p)`; further apart it is the logarithm of the rounded
/// ratio, at least `log 2` in size, which keeps the ratio's relative error;
/// and where the ratio leaves the normal floats the logarithms are far
/// enough apart for their difference. For positive finite operands within
/// 2^-49 of the term: three roundings and those of `log1p` or `log`.
fn plain_term(t: f64, p: f64) -> f64 {
    if t == 0.0 {
        return 0.0;
    }
    let ratio = t / p;
    let log_ratio = if (0.5..=2.0).contains(&ratio) {
        ((t - p) / p).ln_1p()
    } else if ratio.is_normal() {
        ratio.ln()
    } else {
        t.ln() - p.ln()
    };
    t * log_ratio
}

/// `Σ t log(t / p)` over `pairs` -- positive, finite and unequal -- over
/// `divisor`, rounded by `quotient`, in whole numbers (see
/// [`settled_total`]): each logarithm `±(k log 2 + log1p(u))`, the larger of
/// the two over the smaller as `2^k (1 + u)`, `u = n / s` for whole numbers
/// `n` below `s`.
#[cold]
#[inline(never)]
fn exact_losses(pairs: &[(f64, f64)], divisor: f64, quotient: Quotient) -> f64 {
    // The multiple of `log 2`, signed and in size, and each term's signed
    // target, target and `u`.
    let (mut multiple, mut size, mut terms) = (Vec::new(), Vec::new(), Vec::new());
    for &(t, p) in pairs {
        let (sign, k, n, s) = log_parts((t, p));
        if k != 0 {
            multiple.push(([sign * t, f64::from(k), 1.0, 1.0], 0));
            size.push(([t, f64::from(k), 1.0, 1.0], 0));
            fold(&mut multiple);
            fold(&mut size);
        }
        if n != 0 {
            terms.push((sign * t, t, n, s));
        }
    }
    let wides = |l: usize, put: &mut Put<'_>| {
        for &(signed, t, n, s) in &terms {
            let u = Wide::of(n as f64).over(s, l);
            put(&log1p_wide(&u, l), &[(signed, 0)], &[(t, 0)]);
        }
    };
    settled_total(&[], (&multiple, &size), &wides, divisor, quotient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::log_cosh::tests::draw;

    #[test]
    fn target_slopes_are_the_nearest_floats() {
        let tiny = f64::from_bits(1);
        // `(t, p, g, count)` and the nearest float64 and float32.
        let cases = [
            (
                1.0,
                std::f64::consts::E,
                1.0,
                1.0,
                5.318237706605891e-17,
                5.318237641784749e-17,
            ),
            (0.3, 0.3, 1.0, 3.0, 0.3333333333333333, 0.3333333432674408),
            (
                0.2,
                0.7,
                -2.0,
                5.0,
                0.10110518739814715,
                0.10110519081354141,
            ),
            (
                1e-300,
                0.5,
                1.0,
                1.0,
                -689.0823807176538,
                -689.0823974609375,
            ),
            (0.5, 1e-300, 1.0, 1.0, 691.0823807176538, 691.0823974609375),
            (
                0.1,
                0.27182818284590454,
                3.0,
                1.0,
                -4.150481839534371e-17,
                -4.150481955625263e-17,
            ),
            (tiny, 1.0, 1.0, 1.0, -743.4400719213812, -743.4400634765625),
            // A halfway point, which goes to the even float.
            (0.25, 0.25, 3.0 * tiny, 2.0, 2.0 * tiny, 0.0),
        ];
        for (t, p, g, count, wide, narrow) in cases {
            let fast: f64 = target_slope((t, p, g), (count, 1.0 / count), false);
            let fast32: f32 = target_slope((t, p, g), (count, 1.0 / count), false);
            let exact = exact_target_slope((t, p), g, count, rounding::<f64>());
            let exact32 = exact_target_slope((t, p), g, count, rounding::<f32>());
            assert_eq!(fast.to_bits(), wide.to_bits(), "{t:e} {p:e} {g:e} {count}");
            assert_eq!(exact.to_bits(), wide.to_bits(), "{t:e} {p:e} {g:e} {count}");
            assert_eq!(fast32.to_bits(), (narrow as f32).to_bits(), "{t:e} {p:e}");
            assert_eq!(
                exact32.to_bits(),
                f64::from(narrow as f32).to_bits(),
                "{t:e}"
            );
        }
    }

    #[test]
    fn whole_numbers_agree_with_the_settled_pairs() {
        let mut state = 11;
        for k in 0..1500 {
            let t = draw(&mut state, [(-1074, 0), (-8, 0), (-2, 0)][k % 3]).abs();
            // Near `p = e t` every third time, where the slope is near zero.
            let p = if k % 3 == 2 {
                t * std::f64::consts::E * (1.0 + draw(&mut state, (-60, -20)))
            } else {
                draw(&mut state, (-1074, 0)).abs()
            };
            let g = draw(&mut state, (-60, 60));
            let count = (1 + k % 89) as f64;
            let fast: f64 = target_slope((t, p, g), (count, 1.0 / count), false);
            let exact = exact_target_slope((t, p), g, count, rounding::<f64>());
            assert_eq!(fast.to_bits(), exact.to_bits(), "{t:e} {p:e} {g:e} {count}");
            let fast32: f32 = target_slope((t, p, g), (count, 1.0 / count), false);
            let exact32 = exact_target_slope((t, p), g, count, rounding::<f32>());
            assert_eq!(
                f64::from(fast32).to_bits(),
                exact32.to_bits(),
                "{t:e} {p:e}"
            );
        }
    }
}
