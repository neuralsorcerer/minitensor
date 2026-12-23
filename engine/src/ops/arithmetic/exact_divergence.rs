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

use super::regression::{divided, in_range, rounded};
use super::wide::{LIMBS, Wide, log_2_wide, log1p_wide};
use super::{Carried, Element, Exact, Output, Total, power_of_two, product_error, two_sum};
use crate::ops::arithmetic::extended::{LN_2, Pair, ln_1p_pair};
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
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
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

/// `log(x)` as a pair for a positive finite `x = hi + lo`, a two-sum's pair:
/// `k log 2 + log1p(m - 1)` for `x = 2^k m`, `m` within a factor of `sqrt 2`
/// of one, so that `m - 1` is exact and its `log1p` small. A subnormal head
/// is moved up by `2^64` first.
#[inline(always)]
pub(super) fn ln_pair(x: Pair, fma: bool) -> Pair {
    let (x, shift) = if x.0 < f64::MIN_POSITIVE {
        (Pair(x.0 * 2f64.powi(64), x.1 * 2f64.powi(64)), -64)
    } else {
        (x, 0)
    };
    let bits = x.0.to_bits();
    let mut k = (bits >> 52) as i32 - 1023;
    let mut m = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let low = x.1 * 2f64.powi(-k);
    let w = Pair(m, low).add(Pair(-1.0, 0.0));
    let log = if fma {
        ln_1p_pair::<true>(w)
    } else {
        ln_1p_pair::<false>(w)
    };
    let k = f64::from(k + shift);
    let lead = k * LN_2.0;
    let power = Pair(lead, product_error(k, LN_2.0, lead) + k * LN_2.1);
    log.add(power)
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
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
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

/// A total in whole numbers rounded to an output dtype, widened.
pub(super) type Quotient = fn(Total, Total) -> f64;

/// The [`Quotient`] that rounds to `T`: one build of a slow path serves
/// both float widths, given this.
pub(super) fn rounding<T: Output>() -> Quotient {
    |numerator, divisor| numerator.quotient::<T>(divisor).widen()
}

/// The root of a quotient of totals, both not negative, rounded to an
/// output dtype and widened.
pub(super) type Root = fn(Total, Total) -> f64;

/// The [`Root`] that rounds to `T`.
pub(super) fn root_rounding<T: Output>() -> Root {
    |numerator, divisor| numerator.quotient_root::<T>(divisor).widen()
}

/// A loss of `len` terms: each term, or with a divisor their total over it,
/// the value of `T` nearest it wherever 65 limbs settle which that is, as
/// they have for every input tried; a total over a divisor of zero, which
/// has no terms, is NaN.
///
/// `terms(run, plain, out)` gives the terms of a run, at most [`RUN`] of
/// them, into `out` as [`Term`]s, from plain float64 where `plain`, which
/// float32 tries first, and otherwise from pairs of floats;
/// a sum adds the carried terms and settles their total over the divisor,
/// and an infinity or NaN among the terms is the total's. Where the bound
/// does not settle the value, or a term is left to the whole numbers,
/// `exact(run, divisor, quotient)` gives the total of a run of terms over a
/// divisor in whole numbers, rounded by `quotient`.
pub(super) fn settled_losses<T: Output>(
    len: usize,
    terms: &Terms<'_>,
    exact: &Whole<'_>,
    divisor: Option<f64>,
) -> Vec<T> {
    let quotient = rounding::<T>();
    let Some(divisor) = divisor else {
        let fill = |out: &mut [MaybeUninit<T>]| {
            crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
                let mut taken = [Term::Exact; RUN];
                for (k, cells) in part.chunks_mut(RUN).enumerate() {
                    let from = start + k * RUN;
                    let taken = &mut taken[..cells.len()];
                    terms(from..from + cells.len(), T::PLAIN, taken);
                    for (j, (cell, &term)) in cells.iter_mut().zip(taken.iter()).enumerate() {
                        let value = match term {
                            Term::Outright(value) => Some(T::narrow(value)),
                            Term::Carried(total) => rounded::<T>(total),
                            Term::Exact => None,
                        };
                        cell.write(value.unwrap_or_else(|| unsettled(from + j, terms, exact)));
                    }
                }
            });
        };
        // SAFETY: the chunks cover the output, and each element is written.
        return unsafe { crate::ops::map::build_vec(len, fill) };
    };
    if divisor == 0.0 {
        return vec![T::narrow(f64::NAN)];
    }
    const PER_TASK: usize = 1 << 12;
    // Each block's total, what its terms are outright, and whether one is
    // left to the whole numbers.
    type Part = (Carried, f64, bool);
    let gather = |plain: bool| {
        let mut parts: Vec<Part> = vec![Default::default(); len.div_ceil(PER_TASK)];
        crate::ops::map::par_out_chunks(&mut parts, 1, &|chunk, cell| {
            let (mut total, mut outright, mut exact) = Part::default();
            let mut taken = [Term::Exact; RUN];
            let end = ((chunk + 1) * PER_TASK).min(len);
            for from in (chunk * PER_TASK..end).step_by(RUN) {
                let taken = &mut taken[..(end - from).min(RUN)];
                terms(from..from + taken.len(), plain, taken);
                for &term in taken.iter() {
                    match term {
                        Term::Carried(part) => total = total.merge(part),
                        Term::Outright(value) => outright += value,
                        Term::Exact => exact = true,
                    }
                }
            }
            cell[0] = (total, outright, exact);
        });
        parts
            .into_iter()
            .fold(Part::default(), |(total, outright, exact), part| {
                (total.merge(part.0), outright + part.1, exact | part.2)
            })
    };
    let tiers: &[bool] = if T::PLAIN { &[true, false] } else { &[false] };
    for &plain in tiers {
        let (total, outright, exact) = gather(plain);
        if outright != 0.0 {
            // An infinity or NaN, over the divisor.
            return vec![T::narrow(outright / divisor)];
        }
        if exact {
            break;
        }
        if (total.sum, total.error, total.slack) == (0.0, 0.0, 0.0) {
            // Every term zero.
            return vec![T::narrow(0.0)];
        }
        let settled = divided::<false>(total, (divisor, 1.0 / divisor)).and_then(rounded::<T>);
        if let Some(value) = settled {
            return vec![value];
        }
    }
    vec![T::narrow(exact(0..len, divisor, quotient))]
}

/// A term [`settled_losses`] did not settle at first: from pairs of floats
/// for float32, which tried plain float64 first, and otherwise in whole
/// numbers.
#[cold]
#[inline(never)]
fn unsettled<T: Output>(i: usize, terms: &Terms<'_>, exact: &Whole<'_>) -> T {
    let mut term = [Term::Exact];
    if T::PLAIN {
        terms(i..i + 1, false, &mut term);
    }
    if let Term::Carried(total) = term[0]
        && let Some(value) = rounded::<T>(total)
    {
        return value;
    }
    T::narrow(exact(i..i + 1, 1.0, rounding::<T>()))
}

/// The most terms [`settled_losses`] takes in one run.
pub(super) const RUN: usize = 64;

/// What hands [`settled_losses`] the terms of a run.
pub(super) type Terms<'a> = dyn Fn(Range<usize>, bool, &mut [Term]) + Sync + 'a;

/// What gives [`settled_losses`] the total of a run of terms over a divisor
/// in whole numbers, rounded by the [`Quotient`] it is handed.
pub(super) type Whole<'a> = dyn Fn(Range<usize>, f64, Quotient) -> f64 + Sync + 'a;

/// [`settled_losses`]'s terms of a run taken one at a time, `term(i,
/// plain)` each.
#[inline(always)]
pub(super) fn one_by_one(
    term: impl Fn(usize, bool) -> Term + Sync,
) -> impl Fn(Range<usize>, bool, &mut [Term]) + Sync {
    move |run, plain, out| {
        for (i, slot) in run.zip(out.iter_mut()) {
            *slot = term(i, plain);
        }
    }
}

/// A term of a loss as [`settled_losses`] takes it.
#[derive(Clone, Copy)]
pub(super) enum Term {
    /// Carried with its bound.
    Carried(Carried),
    /// Outright: zero, NaN or an infinity.
    Outright(f64),
    /// Left to the whole numbers, a part lying past what a product splits.
    Exact,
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

/// `factor` times a pair within `bound` of what it stands for, carried:
/// the leading product split exactly, the trailing one rounded beside it.
/// Below 2^-900 in size only a bound on it, and None past 2^900.
#[inline(always)]
pub(super) fn times(factor: f64, pair: Pair, bound: f64) -> Option<Carried> {
    if factor == 0.0 || pair.0 == 0.0 {
        // Exactly zero, but for what the pair may lack.
        return Some(Carried {
            sum: 0.0,
            error: 0.0,
            slack: bound,
        });
    }
    let product = factor * pair.0;
    if product.abs() > 2f64.powi(900) {
        return None;
    }
    if product.abs() < 2f64.powi(-900) {
        // Within a subnormal's rounding of the leading product, and the
        // trailing one 2^-52 of that.
        let size = (product.abs() + power_of_two(-1074)) * (1.0 + 2f64.powi(-50));
        return Some(Carried {
            sum: 0.0,
            error: 0.0,
            slack: size + bound,
        });
    }
    Some(Carried {
        sum: product,
        error: product_error(factor, pair.0, product) + factor * pair.1,
        slack: bound + product.abs() * 2f64.powi(-100),
    })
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

/// A positive finite float as a whole number of 53 bits, its leading bit
/// set, and its power of two.
pub(super) fn whole(x: f64) -> (u64, i32) {
    let exact = Exact::float(x).expect("finite");
    let shift = exact.magnitude.leading_zeros() - 11;
    (exact.magnitude << shift, exact.exponent - shift as i32)
}

/// `terms` folded, once they pass 2^16, into the pieces of their total.
pub(super) fn fold(terms: &mut Vec<([f64; 4], i32)>) {
    if terms.len() > 1 << 16 {
        let pieces = Total::of_scaled(terms).pieces();
        terms.clear();
        terms.extend(
            pieces
                .into_iter()
                .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place)),
        );
    }
}

/// Products of four floats, each times a power of two, as
/// [`Total::of_scaled`] adds them.
pub(super) type Products = [([f64; 4], i32)];

/// What [`settled_total`] hands its parts to: a positive number to `l`
/// limbs, the factors it is taken at, each with a power of two, and the
/// sizes of those factors with theirs, against which what it may lack is
/// measured.
pub(super) type Put<'a> = dyn FnMut(&Wide, &[(f64, i32)], &[(f64, i32)]) + 'a;

/// How far below one an exponential among a total's parts is taken: past
/// this `y`, `e^-y` stands at `e^-FARTHEST`, below 2^-23636. A sum of
/// products of four floats is on a halfway point or further from one than
/// that, so that either exponential leaves it on the same side.
pub(super) const FARTHEST: f64 = 16_384.0;

/// The total `exact + c log 2 + Σ f W` over `divisor`, rounded by
/// `quotient`, in whole numbers: `exact` a sum of exact products, `c` the
/// sum of `multiple`'s and `size` that of its terms' sizes, and the `W`
/// positive numbers `wides(l, put)` hands to `put` taken to `l` limbs,
/// within some 2^-(64 l - 88) of themselves, each with its factors `f` and
/// their sizes. A part that is a float belongs in `exact`: as one of the
/// `W` it hides, by what it may lack, another too small for the last level.
///
/// At each level the total is taken at both ends of what the `W` and
/// `log 2` may lack, 2^-(64 l - 96) of each in size, and settled where the
/// ends round alike; past the last level, some four thousand bits, it is
/// taken to lie on the halfway point between the two they round to
/// ([`midpoint`]).
/// Gathered as one multiple, `log 2` cancels exactly where whole multiples of
/// it do, so that such a total is an exact `+0`.
pub(super) fn settled_total(
    exact: &Products,
    pieces: (&Products, &Products),
    wides: &dyn Fn(usize, &mut Put<'_>),
    divisor: f64,
    quotient: Quotient,
) -> f64 {
    let divisor = [([divisor, 1.0, 1.0, 1.0], 0)];
    settled_ratio(exact, pieces, wides, &divisor, quotient)
}

/// How a total between two values may be settled other than by more limbs:
/// from the two, and whether no level is left.
pub(super) type Decide<'a> = dyn Fn((f64, f64), bool) -> Option<f64> + 'a;

#[cfg(test)]
thread_local! {
    /// How many totals this thread has taken level by level: a kernel's
    /// bounds are to leave few of its answers to that.
    pub(super) static LEVELLED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`settled_total`] over a divisor that is itself a sum of exact products,
/// which is not zero.
pub(super) fn settled_ratio(
    exact: &Products,
    pieces: (&Products, &Products),
    wides: &dyn Fn(usize, &mut Put<'_>),
    divisor: &Products,
    quotient: Quotient,
) -> f64 {
    settled_ratio_or(exact, pieces, wides, divisor, quotient, &|_, _| None)
}

/// [`settled_ratio`], where at a level past the first whose ends round apart
/// -- a total on the halfway point between two values, or near it -- `decide`
/// may settle it by other means from the values the ends round to, `low` and
/// `high`, asked once for each two it meets, and at the last level, which it
/// is told of, again: the value it gives, or the next level where it gives
/// none.
pub(super) fn settled_ratio_or(
    exact: &Products,
    (multiple, size): (&Products, &Products),
    wides: &dyn Fn(usize, &mut Put<'_>),
    divisor: &Products,
    quotient: Quotient,
    decide: &Decide<'_>,
) -> f64 {
    #[cfg(test)]
    LEVELLED.with(|taken| taken.set(taken.get() + 1));
    let pieces = |terms: &Products| Total::of_scaled(terms).pieces();
    let (exact, multiple, size) = (pieces(exact), pieces(multiple), pieces(size));
    let divisor = Total::of_scaled(divisor);
    let mut asked = None;
    for (level, &l) in LIMBS.iter().enumerate() {
        let reach = 96 - 64 * l as i32;
        // The total at the parts, and what they may lack, in size.
        let mut middle: Vec<_> = (exact.iter())
            .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place))
            .collect();
        let mut spread = Vec::new();
        let mut put = |wide: &Wide, signed: &[(f64, i32)], sizes: &[(f64, i32)]| {
            for (part, place) in wide.parts(1.0, 0) {
                for &(factor, at) in signed {
                    middle.push(([factor, part, 1.0, 1.0], place + at));
                }
                for &(factor, at) in sizes {
                    spread.push(([factor, part, 1.0, 1.0], place + at + reach));
                }
            }
            fold(&mut middle);
            fold(&mut spread);
        };
        put(&log_2_wide(l), &multiple, &size);
        wides(l, &mut put);
        let (middle, spread) = (pieces(&middle), pieces(&spread));
        let end = |side: f64| {
            let parts: Vec<_> = (middle.iter().map(|&(part, place)| (part, place)))
                .chain(spread.iter().map(|&(part, place)| (side * part, place)))
                .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
                .collect();
            quotient(Total::of_scaled(&parts), divisor.clone())
        };
        let (low, high) = (end(-1.0), end(1.0));
        if low.to_bits() == high.to_bits() {
            return low;
        }
        let last = level + 1 == LIMBS.len();
        if level > 0 && (last || asked != Some((low.to_bits(), high.to_bits()))) {
            asked = Some((low.to_bits(), high.to_bits()));
            if let Some(value) = decide((low, high), last) {
                return value;
            }
        }
        if last {
            return midpoint((low, high), quotient).map_or_else(|| end(0.0), |(_, value)| value);
        }
    }
    unreachable!("the last level returns")
}

/// The point halfway between two values of the dtype `round` rounds to that
/// have none between them, `low` below `high`: two floats whose sum it is, and
/// the value it rounds to, the even one of the two. An infinite value stands
/// where the next power of two past the other would, which is where the dtype
/// begins to round to it; the two zeros meet at `+0`. Nothing for values
/// further apart.
pub(super) fn midpoint((low, high): (f64, f64), round: Quotient) -> Option<([(f64, i32); 2], f64)> {
    // Half of each, an infinite one's the power of two at or below the other,
    // which is the largest float where they are neighbours.
    let half = |end: f64, other: f64| {
        if end.is_finite() {
            return (end, -1);
        }
        let top = |other: Exact| other.exponent + 63 - other.magnitude.leading_zeros() as i32;
        (1f64.copysign(end), Exact::float(other).map_or(0, top))
    };
    let ends = [half(low, high), half(high, low)];
    let sum = ends.map(|(end, at)| ([end, 1.0, 1.0, 1.0], at));
    let value = round(Total::of_scaled(&sum), Total::of_scaled(&[([1.0; 4], 0)]));
    let either = [low, high].map(f64::to_bits).contains(&value.to_bits());
    either.then_some((ends, value))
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
