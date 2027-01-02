// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Softmax and its logarithm, their gradients, and those of the cross entropy
//! against dense targets, which are made of both: each rounded once.
//!
//! For `p = softmax(z)` along a slice and an incoming gradient `g`, the
//! gradient in `z` is `J^T g`, `J_jc = p_j ([j = c] - p_c)`: `p_c (g_c - D)`
//! in each entry, `D = sum_j p_j g_j`, which is `e_c N_c / S^2` for
//! `e_j = e^(z_j - m)`, `m` the slice's largest entry, `S` the sum of the `e`
//! and `N_c = sum_j (g_c - g_j) e_j`. It was formed from the forward's
//! probabilities, rounded to the dtype, and `g_c - D` cancels wherever `g_c`
//! is near the slice's mean gradient: up to 12.6 ulps out in float32 and 182
//! in float64, two thirds of the gradients not the nearest.
//!
//! Here float32 is tried in plain float64 first, with `g` less a reference
//! near `D`, so that what cancels is taken exactly. Then each `e` is a pair of
//! floats within 2^-98 of itself, from the exact difference `z - m`, `D` less
//! the reference from their sums as pairs, and each gradient carried with a
//! bound. Where that does not settle the answer, it is taken in whole numbers,
//! the entries together by their values and each exponential in limbs of 64
//! bits, as many as that takes ([`slope`]).
//!
//! `log_softmax`'s gradient, `g_c - p_c G` for `G` the sum of `g`, is
//! `(g_c S - e_c G) / S`, and cancels where `g_c` is near `p_c G`. Formed in
//! float64 and rounded it was up to 31 ulps out in float64. It is taken the
//! same way, `G` as a pair carried in four chains, exactly where that may be
//! zero; and in whole numbers at the corners of what `e_c` and the others'
//! sum may lack, between which it lies: the exponentials first as pairs, and
//! then in limbs. So are the cross entropy's slopes, in its logits `T p_c -
//! t_c` for targets `t` of the sum `T`, and in its targets `-log p_c`.

use super::carried::{
    SCALE, beneath_total, carried, carried_at, carried_by, carried_total, finish, scaled, settle,
};
use super::entropy::{scaled_target, scored_slopes};
use super::exponentials::{
    BEYOND, ExpSum, FAR, FLOOR, Factor, Level, below_largest, carried_pair, carried_sum,
    differences, exponentials, left_out, linear_in_shares, pair_rest, pair_sum, placed,
    plain_exponentials, plain_row, scaled_rest, without,
};
use super::nearest::{Quotient, rounding};
use super::wide::{LIMBS, Wide, quotient, scaled_exp};
use super::{Element, Output, Total, power_of_two, two_sum};
use crate::ops::arithmetic::extended::{Pair, exp_pair_any_cpu, ln_1p_pair};
use crate::ops::arithmetic::rounded_once::halves_of_power;
use crate::ops::util::first_place;

#[path = "exact_softmax_slope.rs"]
mod slope;

use self::slope::exact_slopes;

/// What the softmax family gives of an entry's share of its slice's mass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Share {
    /// The share: `e^x` over the sum of the slice's exponentials.
    Fraction,
    /// Its logarithm.
    Logarithm,
}

impl Share {
    /// That of an entry without any of the mass.
    pub(crate) fn none(self) -> f64 {
        match self {
            Self::Fraction => 0.0,
            Self::Logarithm => f64::NEG_INFINITY,
        }
    }
}

/// The gradient of `softmax`, or of `log_softmax` where `share` is the
/// logarithm, in its input `z`, against the incoming gradient `g`, into `out`,
/// along an axis of `n` entries with `after` past it in each block: the value
/// of `T` nearest each, wherever 65 limbs of a slice's exponentials settle
/// which that is, as they have for every input tried, and always where they
/// are exact. A slice with a NaN has NaN gradients; one whose largest entry is
/// infinite takes `softmax`'s limits there, and an infinite incoming gradient
/// the limit of `J^T g`. Where `J^T g` is an exact zero it is `+0`, but where
/// each of its products is a zero: then `-0` where all of them are. With
/// `masked`, which says of a position whether it is left out, each slice is
/// the softmax of the rest, and a position left out has a gradient of `+0`.
pub(crate) fn softmax_slopes<T: Element + Output>(
    z: &[T],
    g: &[T],
    out: &mut [T],
    (n, after): (usize, usize),
    masked: Option<&(dyn Fn(usize) -> bool + Sync)>,
    share: Share,
) {
    each_slice(z, g, out, (n, after), masked, 0.0, &|z, g, out, scratch| {
        slice_slopes(z, g, out, scratch, share)
    });
}

/// The `share` of each entry of `z` into `out`, along an axis of `n` entries
/// with `after` past it in each block: the value of `T` nearest each, wherever
/// 65 limbs of a slice's exponentials settle which that is, as they have for
/// every input tried, and always where they are exact. A slice with a NaN is
/// NaN throughout, and one whose largest entry is `+inf` shares all of the mass
/// among those; an entry of `-inf` has none of it. With `masked`, which says of
/// a position whether it is left out, each slice is that of the rest, and a
/// position left out has none either.
pub(crate) fn softmax_values<T: Element + Output>(
    z: &[T],
    out: &mut [T],
    (n, after): (usize, usize),
    masked: Option<&(dyn Fn(usize) -> bool + Sync)>,
    share: Share,
) {
    each_slice(
        z,
        &[],
        out,
        (n, after),
        masked,
        share.none(),
        &|z, _, out, scratch| {
            if let Some(single) = T::as_single(z) {
                scratch.plain.resize(z.len(), 0.0);
                if certified(single, out, &mut scratch.plain, share) {
                    return;
                }
            }
            value_slices(z, out, scratch, share);
        },
    );
}

/// The shares of one float32 row, as [`softmax_values`] takes a slice: in
/// float64 alone where that settles every one, its exponentials formed in
/// `terms`, as long as the row. Built for the CPU as its caller is.
#[inline(always)]
pub(crate) fn softmax_row_values(z: &[f32], out: &mut [f32], terms: &mut [f64], share: Share) {
    if !certified(z, out, terms, share) {
        value_slices(z, out, &mut Scratch::default(), share);
    }
}

/// The largest of `values` that is not NaN, or `-inf` where there is none.
///
/// Across eight lanes, so that the comparison vectorizes: one running maximum
/// is a chain of compares each waiting on the last, and cost a softmax over
/// rows of 64 more than its exponentials.
#[inline(always)]
fn largest(values: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 8];
    let (blocks, rest) = values.as_chunks::<8>();
    for block in blocks {
        for (lane, &v) in lanes.iter_mut().zip(block) {
            if v > *lane {
                *lane = v;
            }
        }
    }
    let of = |top: f32, &v: &f32| if v > top { v } else { top };
    lanes.iter().chain(rest).fold(f32::NEG_INFINITY, of)
}

/// A float32 slice's shares into `out` from float64 alone, its exponentials
/// ([`plain_row`]) formed in `terms` and their sum carried: whether each is
/// settled by a bound on what float64 lost, 2^-46 of it and what the floor
/// adds. One that is not -- a halfway point within reach, a NaN, a largest
/// entry that is infinite -- leaves the slice to the pairs.
///
/// An entry's logarithm is `(v - m) - log1p(R)` as a two-sum's pair, all but
/// `log1p(R)` exact. Rounded in float64 and then to float32, one whose `v - m`
/// is halfway between two float32s would lose the logarithm to the first
/// rounding, which takes it just past that point.
#[inline(always)]
fn certified<T: Output>(z: &[f32], out: &mut [T], terms: &mut [f64], share: Share) -> bool {
    let top = largest(z);
    if !top.is_finite() {
        return false;
    }
    let m = f64::from(top);
    let excess = plain_row(z, m, terms);
    let settled = |value: f64, rest: f64, bound: f64| {
        // The lanes' test settles nearly every one.
        let (narrow, clear) = T::settle_lanes(value, rest, bound);
        if clear {
            Some(narrow)
        } else {
            T::past_halfway(value, rest, bound)
        }
    };
    match share {
        Share::Logarithm => {
            let first = first_place(z, |v| v == top);
            let offset = without(terms, first, carried_sum).ln_1p();
            for (cell, &v) in out.iter_mut().zip(z) {
                let (high, low) = two_sum(f64::from(v), -m);
                if high == f64::NEG_INFINITY {
                    *cell = T::narrow(share.none());
                    continue;
                }
                let (sum, first) = two_sum(high, -offset);
                let (value, second) = two_sum(sum, low);
                let bound = 2f64.powi(-46) * offset + excess + 2f64.powi(-104) * value.abs();
                // Another entry, however deep, makes the logarithm more than
                // nothing.
                let beside = || {
                    let reach = offset * (1.0 + 2f64.powi(-46)) + excess;
                    (reach > 0.0)
                        .then(|| T::beside_halfway(high, low, reach, false))
                        .flatten()
                };
                match settled(value, first + second, bound).or_else(beside) {
                    Some(narrow) => *cell = narrow,
                    None => return false,
                }
            }
        }
        Share::Fraction => {
            let reciprocal = 1.0 / carried_sum(terms);
            for ((cell, &term), &v) in out.iter_mut().zip(terms.iter()).zip(z) {
                // Below `e^-700` a share is a zero of float32.
                if f64::from(v) - m < FLOOR {
                    *cell = T::narrow(0.0);
                    continue;
                }
                let fraction = term * reciprocal;
                let bound = fraction * (2f64.powi(-46) + excess) + power_of_two(-1070);
                match settled(fraction, 0.0, bound) {
                    Some(narrow) => *cell = narrow,
                    None => return false,
                }
            }
        }
    }
    true
}

/// What [`each_slice`] does with a slice, its part of the incoming
/// gradient, its output and the scratch space.
type Each<'a, T> = &'a (dyn Fn(&[T], &[T], &mut [T], &mut Scratch) + Sync);

/// `each` of every slice along an axis of `n` entries with `after` past it in
/// each block, and of its part of `g` where `g` is not empty: in place where
/// the slice is whole and in one piece, and otherwise of the entries `masked`
/// leaves in, gathered, a position left out set to `left_out`.
fn each_slice<T: Element + Output>(
    z: &[T],
    g: &[T],
    out: &mut [T],
    (n, after): (usize, usize),
    masked: Option<&(dyn Fn(usize) -> bool + Sync)>,
    left_out: f64,
    each: Each<'_, T>,
) {
    if n == 0 || out.is_empty() {
        return;
    }
    let slices = out.len() / n;
    let per_task = (4096 / n).max(1);
    let parts = crate::parallel::Parts::of(out);
    crate::parallel::for_each_task(slices.div_ceil(per_task), &|task| {
        let mut scratch = Scratch::default();
        let (mut zs, mut gs, mut os, mut kept) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for s in task * per_task..((task + 1) * per_task).min(slices) {
            let (block, base) = (s / after, s % after);
            let at = |k: usize| block * n * after + base + k * after;
            if after == 1 && masked.is_none() {
                let span = s * n..(s + 1) * n;
                // SAFETY: slice `s` is its own task's alone, and inside `out`,
                // which stays borrowed for the whole loop.
                let out = unsafe { std::slice::from_raw_parts_mut(parts.start().add(s * n), n) };
                each(
                    &z[span.clone()],
                    g.get(span).unwrap_or(&[]),
                    out,
                    &mut scratch,
                );
                continue;
            }
            kept.clear();
            for k in 0..n {
                let index = at(k);
                if masked.is_some_and(|masked| masked(index)) {
                    // SAFETY: as above, the entries of slice `s` are this
                    // task's.
                    unsafe { *parts.start().add(index) = T::narrow(left_out) };
                } else {
                    kept.push(index);
                }
            }
            zs.clear();
            zs.extend(kept.iter().map(|&index| z[index]));
            gs.clear();
            if !g.is_empty() {
                gs.extend(kept.iter().map(|&index| g[index]));
            }
            os.clear();
            os.resize(kept.len(), T::narrow(0.0));
            each(&zs, &gs, &mut os, &mut scratch);
            for (&index, &value) in kept.iter().zip(&os) {
                // SAFETY: as above.
                unsafe { *parts.start().add(index) = value };
            }
        }
    });
}

/// What a slice's gradient is formed in, kept from slice to slice.
#[derive(Default)]
struct Scratch {
    /// Each difference `z - m`, exactly, as a pair: `-inf` where the entry
    /// has no share, and below every other where a finite entry's lies past
    /// float64's range.
    d: Vec<(f64, f64)>,
    /// The incoming gradient in float64.
    g: Vec<f64>,
    /// Each exponential: plain for float32's first pass, and as pairs; and
    /// then each gradient scaled, with nothing where it has no share.
    plain: Vec<f64>,
    e: Vec<Pair>,
    products: Vec<Pair>,
    /// Each scaled gradient less the reference, exactly, as a pair; and for
    /// float32's first pass each term times its gradient less the reference.
    less: Vec<(f64, f64)>,
    terms: Vec<f64>,
    /// The entries with a share, those not yet settled, and those left to
    /// the whole numbers.
    kept: Vec<usize>,
    pending: Vec<usize>,
    cold: Vec<usize>,
}

/// One slice's gradient, `z`, `g` and `out` the slice's own: see
/// [`softmax_slopes`].
fn slice_slopes<T: Element + Output>(
    z: &[T],
    g: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    share: Share,
) {
    if z.is_empty() {
        return;
    }
    let fma = super::splits_fused();
    if fma && !T::PLAIN {
        // SAFETY: where `fma` the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        #[allow(unused_unsafe)]
        unsafe {
            slice_fma(z, g, out, scratch, share)
        };
    } else {
        match share {
            Share::Fraction => slice::<T, false>(z, g, out, scratch),
            Share::Logarithm => log_slice::<T, false>(z, g, out, scratch),
        }
    }
}

/// [`slice`] or [`log_slice`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn slice_fma<T: Element + Output>(
    z: &[T],
    g: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    share: Share,
) {
    match share {
        Share::Fraction => slice::<T, true>(z, g, out, scratch),
        Share::Logarithm => log_slice::<T, true>(z, g, out, scratch),
    }
}

/// One slice's values: see [`softmax_values`].
fn value_slices<T: Element + Output>(z: &[T], out: &mut [T], scratch: &mut Scratch, share: Share) {
    if z.is_empty() {
        return;
    }
    let fma = super::splits_fused();
    if fma && !T::PLAIN {
        // SAFETY: where `fma` the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        #[allow(unused_unsafe)]
        unsafe {
            value_fma(z, out, scratch, share)
        };
    } else {
        value_slice::<T, false>(z, out, scratch, share);
    }
}

/// [`value_slice`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn value_fma<T: Element + Output>(z: &[T], out: &mut [T], scratch: &mut Scratch, share: Share) {
    value_slice::<T, true>(z, out, scratch, share);
}

/// One slice's shares `p_c = e_c / S`, or their logarithms `d_c - log1p(R)`,
/// for `d_c = z_c - m`, `e_c = e^d_c`, `S` their sum and `R` that of all but
/// the first of the largest. The exact ones first: none for an entry without a
/// share, all of it for one with all of the share, `1 / k` for `k` equal ones.
/// Then pairs of floats, within 2^-94; and whole numbers for the rest, at
/// either end of what the exponentials may lack.
#[inline(always)]
fn value_slice<T: Element + Output, const FMA: bool>(
    z: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    share: Share,
) {
    let Scratch {
        d,
        e,
        kept,
        pending,
        ..
    } = scratch;
    if z.iter().any(|v| v.wide().is_nan()) {
        out.fill(T::narrow(f64::NAN));
        return;
    }
    let m = z.iter().fold(f64::NEG_INFINITY, |top, v| top.max(v.wide()));
    differences(z, m, d);
    kept.clear();
    kept.extend((0..z.len()).filter(|&c| d[c].0 != f64::NEG_INFINITY));
    let shared = kept.len();
    for (cell, &(high, _)) in out.iter_mut().zip(d.iter()) {
        if high == f64::NEG_INFINITY {
            *cell = T::narrow(share.none());
        }
    }
    if shared < 2 {
        if let Some(&c) = kept.first() {
            out[c] = T::narrow(match share {
                Share::Fraction => 1.0,
                Share::Logarithm => 0.0,
            });
        }
        return;
    }
    if share == Share::Fraction && kept.iter().all(|&c| d[c].0 == 0.0) {
        let each = T::narrow(quotient(
            &[([1.0, 1.0, 1.0, 1.0], 0)],
            &[([shared as f64, 1.0, 1.0, 1.0], 0)],
            1.0,
            super::nearest::rounding::<T>(),
        ));
        for &c in kept.iter() {
            out[c] = each;
        }
        return;
    }
    pending.clear();
    pending.extend_from_slice(kept);
    let far = exponentials(d, e);
    if share == Share::Logarithm {
        // `log1p(R)` within 2^-95 of itself and what the far terms add; a
        // difference past float64's range in whole numbers. The first of the
        // largest, whose exponential is one, stays out of `R`.
        let top = kept.iter().copied().find(|&c| d[c].0 == 0.0);
        let rest = without(e, top, |e| ExpSum::of(e, far));
        if let Some(t) = top.filter(|_| rest.outweighed()) {
            // The largest entry's `-log1p(R)` is `-R` to within `R^2`, at
            // `2^SCALE` times itself with every term.
            let scaled = scaled_rest(d, top);
            let total = super::Carried {
                sum: -scaled.sum.0,
                error: -scaled.sum.1,
                slack: scaled.bound() + scaled.sum.0 * 2f64.powi(-699),
            };
            let one = super::Carried {
                sum: 1.0,
                error: 0.0,
                slack: 0.0,
            };
            // Every other term below `2^-1800`, their sum above nothing.
            let value = if scaled.sum.0 == 0.0 {
                Some(T::narrow(-0.0))
            } else {
                super::quotient_at::<T>(total, one, SCALE)
            };
            if let Some(value) = value {
                out[t] = value;
                pending.retain(|&c| c != t);
            }
        }
        let (offset, slack) = rest.log1p(ln_1p_pair::<FMA>);
        pending.retain(|&c| {
            let (high, low) = d[c];
            let s = Pair(high, low).add(offset.neg());
            let (value, rest) = two_sum(s.0, s.1);
            let bound = slack + value.abs() * 2f64.powi(-104);
            let reach = offset.0 + offset.1.abs() + slack;
            high == f64::MIN
                || settle::<T>(value, rest, bound)
                    .or_else(|| T::beside_halfway(high, low, reach, false))
                    .map(|value| out[c] = value)
                    .is_none()
        });
        if !pending.is_empty() {
            exact_log_targets(
                (&|j| z[j].wide(), m),
                d,
                top,
                (kept, pending),
                (-1.0, 1.0, 0.0),
                rounding::<T>(),
                &mut |c, v| out[c] = T::narrow(v),
            );
        }
        return;
    }
    let total = ExpSum::of(e, far);
    let (reciprocal, _) = total.inverse::<FMA>();
    let relative = total.relative_of_share();
    pending.retain(|&c| {
        let (own, power) = placed(d[c], e[c]);
        if own.0 == 0.0 {
            out[c] = T::narrow(0.0);
            return false;
        }
        let p = own.mul::<FMA>(reciprocal);
        finish::<T>(p, p.0.abs() * relative, power)
            .map(|value| out[c] = value)
            .is_none()
    });
    if !pending.is_empty() {
        linear_in_shares(
            (d, kept),
            pending,
            &|_| [vec![([1.0; 3], 0)], Vec::new()],
            (&Total::of_pieces([(1.0, 0)]), 0.0),
            rounding::<T>(),
            &mut |c, v| out[c] = T::narrow(v),
        );
    }
}

/// One slice's gradient of `softmax`: see [`softmax_slopes`].
#[inline(always)]
fn slice<T: Element + Output, const FMA: bool>(
    z: &[T],
    incoming: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
) {
    let n = z.len();
    let Scratch {
        d,
        g,
        plain,
        e,
        products,
        less,
        terms,
        pending,
        cold,
        ..
    } = scratch;
    g.clear();
    g.extend(incoming.iter().map(|w| w.wide()));
    let nan = z.iter().fold(false, |any, v| any | v.wide().is_nan())
        | g.iter().fold(false, |any, w| any | w.is_nan());
    if nan {
        out.fill(T::narrow(f64::NAN));
        return;
    }
    let m = z.iter().fold(f64::NEG_INFINITY, |top, v| {
        let x = v.wide();
        if x > top { x } else { top }
    });
    if g.iter().fold(false, |any, w| any | w.is_infinite()) {
        return limits(g, z, m, out);
    }
    differences(z, m, d);
    let shares = |c: usize| d[c].0 != f64::NEG_INFINITY;
    let shared = d
        .iter()
        .filter(|&&(high, _)| high != f64::NEG_INFINITY)
        .count();
    // Where every product `J_jc g_j` is a zero -- `p_c` is zero or one, or the
    // gradients with a share are zeros -- `J^T g` is `-0` where each of them
    // is: `J_cc` is never below zero and `J_jc` never above, so where `g_c`
    // is signed below zero and every other `g_j` above.
    let negative = g.iter().filter(|w| w.is_sign_negative()).count();
    let zero = |c: usize| {
        T::narrow(if g[c].is_sign_negative() && negative == 1 {
            -0.0
        } else {
            0.0
        })
    };
    if shared < n {
        for c in (0..n).filter(|&c| !shares(c)) {
            out[c] = zero(c);
        }
    }
    let first = (0..n).find(|&c| shares(c)).map_or(0.0, |c| g[c]);
    if shared < 2 || (0..n).all(|c| !shares(c) || g[c] == first) {
        // Equal gradients with a share make `D` theirs, and `N_c` vanish;
        // its products cancel where they are not zeros.
        let cancel = shared >= 2 && first != 0.0;
        for c in (0..n).filter(|&c| shares(c)) {
            out[c] = if cancel { T::narrow(0.0) } else { zero(c) };
        }
        return;
    }
    pending.clear();
    if let Some(single) = T::as_single(z).filter(|_| m.is_finite()) {
        // For float32, plain float64 first, the exponentials' sum carried; `g`
        // less a rough `D`, so that `g_c - D` is the difference of two small
        // numbers, with a bound of 2^-46 and what the floor may add. A floored
        // entry's own gradient is below `e^-700 |g_c - D|`, a zero of float32
        // signed as it is.
        let excess = plain_exponentials(single, m, d, plain);
        let total = carried_sum(plain);
        let inverse = 1.0 / total;
        let rough: f64 = plain.iter().zip(g.iter()).map(|(&term, &w)| term * w).sum();
        let reference = rough * inverse;
        terms.clear();
        terms.extend(
            plain
                .iter()
                .zip(g.iter())
                .map(|(&term, &w)| term * (w - reference)),
        );
        let shift = carried_sum(terms) * inverse;
        let spread =
            terms.iter().map(|term| term.abs()).sum::<f64>() * inverse * (1.0 + 2f64.powi(-40));
        let widest = plain
            .iter()
            .zip(g.iter())
            .fold(0.0f64, |widest, (&term, &w)| {
                let less = if term == 0.0 {
                    0.0
                } else {
                    (w - reference).abs()
                };
                if less > widest { less } else { widest }
            });
        let tiny = n as f64 * power_of_two(-1072);
        for c in 0..n {
            let high = d[c].0;
            if high == f64::NEG_INFINITY {
                continue;
            }
            let less = g[c] - reference;
            let q = less - shift;
            let slack = 2f64.powi(-46) * (less.abs() + q.abs() + 2.0 * shift.abs() + spread)
                + excess * (widest + shift.abs() + q.abs())
                + tiny;
            if high < FLOOR {
                if q.abs() > slack {
                    out[c] = T::narrow(0.0 * q);
                } else {
                    pending.push(c);
                }
                continue;
            }
            let share = plain[c] * inverse;
            let value = share * q;
            let bound = 1.05 * share * slack + value.abs() * (2f64.powi(-46) + excess);
            let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
            if clear && (narrow.widen() != 0.0 || value.abs() > bound) {
                out[c] = narrow;
            } else {
                pending.push(c);
            }
        }
        if pending.is_empty() {
            return;
        }
    } else {
        pending.extend((0..n).filter(|&c| shares(c)));
    }
    // The exponentials as pairs. The gradients scaled so that the largest with a
    // share is near one: past float64's range the sums could overflow, and far
    // below it lose digits.
    let largest = d
        .iter()
        .zip(g.iter())
        .fold(0.0f64, |largest, (&(high, _), &w)| {
            largest.max(if high == f64::NEG_INFINITY {
                0.0
            } else {
                w.abs()
            })
        });
    let power = largest.log2().floor() as i32;
    let (first, second) = halves_of_power(-power);
    plain.clear();
    plain.extend(d.iter().zip(g.iter()).map(|(&(high, _), &w)| {
        if high == f64::NEG_INFINITY {
            0.0
        } else {
            w * first * second
        }
    }));
    let far = exponentials(d, e);
    let total = ExpSum::of(e, far);
    let rough: f64 = e
        .iter()
        .zip(plain.iter())
        .map(|(term, &w)| term.0 * w)
        .sum();
    let reference = rough / total.sum.0;
    less.clear();
    less.extend(plain.iter().map(|&w| two_sum(w, -reference)));
    products.clear();
    products.extend(
        e.iter()
            .zip(less.iter())
            .map(|(term, &(high, low))| term.mul::<FMA>(Pair(high, low))),
    );
    let sum = pair_sum(products);
    let size: f64 = e
        .iter()
        .zip(less.iter())
        .map(|(term, &(high, _))| (term.0 * high).abs())
        .sum();
    let widest = less
        .iter()
        .fold(0.0f64, |widest, &(high, _)| widest.max(high.abs()));
    let inverse = total.inverse::<FMA>();
    let reciprocal = inverse.0;
    let shift = sum.mul::<FMA>(reciprocal);
    // The pairs' and the sums' roundings, what the far terms add, and what
    // the scaled gradients' products may lose below float64's range.
    let (relative, reach) = (total.relative(), total.left_out());
    let tiny = n as f64 * power_of_two(-1070);
    let spread = size * reciprocal.0 * (1.0 + 2f64.powi(-40));
    let least = if T::PLAIN { -151.0 } else { -1076.0 };
    cold.clear();
    for &c in pending.iter() {
        let (high, low) = less[c];
        let q = Pair(high, low).add(shift.neg());
        let slack = relative * (high.abs() + 2.0 * shift.0.abs() + spread)
            + reach * (widest + shift.0.abs())
            + tiny;
        let (share, own) = placed(d[c], e[c]);
        if share.0 != 0.0 {
            let p = share.mul::<FMA>(reciprocal);
            let w = p.mul::<FMA>(q);
            let bound = p.0.abs() * slack * 1.01 + w.0.abs() * total.relative_of_share();
            if let Some(value) = finish::<T>(w, bound, power + own) {
                out[c] = value;
                continue;
            }
        }
        // A gradient below half the least float of `T`, signed as `q` where
        // the bound says which sign that is.
        let lead = if share.0 == 0.0 {
            -4296.0
        } else {
            (share.0 * (1.0 + 2f64.powi(-40))).log2() + f64::from(own)
        };
        let reach_q = (q.0.abs() + q.1.abs() + slack).log2();
        if q.0.abs() > 1.01 * slack + q.1.abs() && lead + reach_q + f64::from(power) < least {
            out[c] = T::narrow(0.0 * q.0);
            continue;
        }
        // An entry with all of the largest's share, where the far terms may
        // be all of its slope.
        let alone = far > 0 && d[c] == (0.0, 0.0);
        if let Some(value) = alone
            .then(|| anchored_top::<T>(&|j| z[j].wide(), d, c, plain, inverse, power))
            .flatten()
        {
            out[c] = value;
            continue;
        }
        cold.push(c);
    }
    if !cold.is_empty() {
        let kept: Vec<usize> = (0..n).filter(|&j| shares(j)).collect();
        exact_slopes(
            &|j| z[j].wide(),
            g,
            (&kept, cold),
            rounding::<T>(),
            &mut |c, v| out[c] = T::narrow(v),
        );
    }
}

/// The slope in `softmax`'s gradient of an entry with all of the largest's
/// share, `e_c = 1`: `Σ_j e_j (g_c - g_j) / S^2` over the others, `w` the
/// gradients at `2^-power` times themselves, where the others may all lie
/// past `FAR`. Each other's exponential is taken as `e^{z* - m}`, `z*` the
/// largest of them, times `e^{z_j - z*}`, so that their weights stay as they
/// are however far below the largest they lie; one still past `FAR` below
/// `2^-864` of the sum's largest term. The slope is settled at `e^{z* - m}`'s
/// power and the gradients' own; None where the sum's sign is not certain.
#[cold]
#[inline(never)]
fn anchored_top<T: Output>(
    z: &dyn Fn(usize) -> f64,
    d: &[(f64, f64)],
    c: usize,
    w: &[f64],
    (reciprocal, relative): (Pair, f64),
    power: i32,
) -> Option<T> {
    let others = || (0..d.len()).filter(|&j| j != c && d[j].0 != f64::NEG_INFINITY);
    let anchor = others().reduce(|top, j| if z(j) > z(top) { j } else { top })?;
    let (mut sum, mut far, mut widest) = (super::Carried::default(), 0usize, 0.0f64);
    for j in others() {
        let (high, low) = two_sum(w[c], -w[j]);
        widest = widest.max(high.abs());
        let x = below_largest(z(j), z(anchor));
        if x.0 < FAR {
            far += 1;
            continue;
        }
        let e = exp_pair_any_cpu(Pair(x.0, x.1));
        let term = super::Carried {
            sum: e.0,
            error: e.1,
            slack: e.0 * 2f64.powi(-94),
        };
        let gap = super::Carried {
            sum: high,
            error: low,
            slack: 0.0,
        };
        sum = sum.merge(term.product(gap)?);
    }
    sum.slack += left_out(far) * widest;
    // One past `BEYOND` makes the slope a zero of the sum's sign, as `2^-4299`
    // in its place does.
    let (high, low) = d[anchor];
    let (pair, shift) = if high < BEYOND {
        (Pair(1.0, 0.0), 4299)
    } else {
        scaled_exp((-high, -low))
    };
    let anchor = super::Carried {
        sum: pair.0,
        error: pair.1,
        slack: pair.0 * 2f64.powi(-94),
    };
    let inverse = super::Carried {
        sum: reciprocal.0,
        error: reciprocal.1,
        slack: reciprocal.0.abs() * relative,
    };
    let total = sum.product(anchor)?.product(inverse)?.product(inverse)?;
    beneath_total::<T>(total, power - shift)
}

/// A slice with an infinite incoming gradient and no NaN, its largest entry
/// `m`: the limit of `J^T g`, the infinity its infinite products make where
/// they agree in sign, and NaN where they do not or one is an infinity times
/// a zero. Between entries with a share, `J_cc` is above zero and `J_jc`
/// below, and everywhere else zero.
#[cold]
#[inline(never)]
fn limits<T: Element + Output>(g: &[f64], z: &[T], m: f64, out: &mut [T]) {
    let shares = |j: usize| {
        let x = z[j].wide();
        if m == f64::INFINITY {
            x == m
        } else {
            x > f64::NEG_INFINITY
        }
    };
    let kept = (0..g.len()).filter(|&j| shares(j)).count();
    let unshared = (0..g.len()).any(|j| g[j].is_infinite() && !shares(j));
    let count = |sign: f64| (0..g.len()).filter(|&j| shares(j) && g[j] == sign).count();
    let (up, down) = (count(f64::INFINITY), count(f64::NEG_INFINITY));
    for (c, cell) in out.iter_mut().enumerate() {
        let value = if kept < 2 || unshared || !shares(c) {
            f64::NAN
        } else {
            // `J_jc g_j` is `-g_j` in sign for each other entry, and `J_cc g_c`
            // is `g_c`'s own.
            let (mut above, mut below) = (down, up);
            if g[c] == f64::INFINITY {
                (above, below) = (above + 1, below - 1);
            } else if g[c] == f64::NEG_INFINITY {
                (above, below) = (above - 1, below + 1);
            }
            match (above > 0, below > 0) {
                (true, false) => f64::INFINITY,
                (false, true) => f64::NEG_INFINITY,
                _ => f64::NAN,
            }
        };
        *cell = T::narrow(value);
    }
}

/// One slice's gradient of `log_softmax`, `g_c - p_c G` for `G` the sum of
/// `g`: see [`softmax_slopes`]. It is `(g_c S - e_c G) / S`, which moves one
/// way with each exponential -- with `G`'s sign in the others', and against
/// it in `e_c` -- and cancels where `g_c` is near `p_c G`.
#[inline(always)]
fn log_slice<T: Element + Output, const FMA: bool>(
    z: &[T],
    incoming: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
) {
    let n = z.len();
    let Scratch {
        d,
        g,
        plain,
        e,
        terms,
        kept,
        pending,
        cold,
        ..
    } = scratch;
    g.clear();
    g.extend(incoming.iter().map(|w| w.wide()));
    let nan = z.iter().fold(false, |any, v| any | v.wide().is_nan())
        | g.iter().fold(false, |any, w| any | w.is_nan());
    if nan {
        out.fill(T::narrow(f64::NAN));
        return;
    }
    let m = z.iter().fold(f64::NEG_INFINITY, |top, v| {
        let x = v.wide();
        if x > top { x } else { top }
    });
    if g.iter().fold(false, |any, w| any | w.is_infinite()) {
        return log_limits(g, z, m, out);
    }
    differences(z, m, d);
    let shares = |c: usize| d[c].0 != f64::NEG_INFINITY;
    let shared = d
        .iter()
        .filter(|&&(high, _)| high != f64::NEG_INFINITY)
        .count();
    // Where every product `J_jc g_j` is a zero, `-0` where each of them is:
    // `J_cc = 1 - p_c` is never below zero and `J_jc = -p_c` never above.
    let negative = g.iter().filter(|w| w.is_sign_negative()).count();
    let zero = |c: usize| {
        T::narrow(if g[c].is_sign_negative() && negative == 1 {
            -0.0
        } else {
            0.0
        })
    };
    let lively = g.iter().any(|&w| w != 0.0);
    // `G` scaled so that the largest gradient is near one, carried in four
    // chains as a pair within `slack` of it; and in whole numbers where it
    // may be zero, and wherever the rest of the slice needs it exactly.
    let largest = g.iter().fold(0.0f64, |largest, &w| largest.max(w.abs()));
    let power = if lively {
        largest.log2().floor() as i32
    } else {
        0
    };
    let (first, second) = halves_of_power(-power);
    terms.clear();
    terms.extend(g.iter().map(|&w| w * first * second));
    let (high, low) = carried_pair(terms);
    let slack = n as f64
        * (2f64.powi(-103) * terms.iter().map(|w| w.abs()).sum::<f64>() + power_of_two(-1070));
    let exactly = || Total::of_wide(g.iter().copied()).unwrap_or_else(|_| unreachable!());
    let known = (high.abs() <= 2.0 * slack).then(exactly);
    let whole = match &known {
        Some(total) => total.below_zero(),
        None => Some(high < 0.0),
    };
    // Where `p_c` is zero, or `G` is, the gradient is `g_c` itself; a zero
    // there is `+0` where another entry's product with `-p_c` is not one.
    for c in 0..n {
        if !shares(c) || whole.is_none() {
            out[c] = if g[c] != 0.0 {
                T::narrow(g[c])
            } else if shares(c) && lively {
                T::narrow(0.0)
            } else {
                zero(c)
            };
        }
    }
    if whole.is_none() || shared == 0 {
        return;
    }
    let below = whole == Some(true);
    kept.clear();
    kept.extend((0..n).filter(|&c| shares(c)));
    if kept.iter().all(|&c| d[c].0 == 0.0) {
        // Every share alike, `1 / k`: the gradient `(k g_c - G) / k` in whole
        // numbers -- the others' sum negated, for one.
        let k = shared as f64;
        let negated: Vec<_> = known
            .unwrap_or_else(exactly)
            .pieces()
            .into_iter()
            .map(|(part, place)| ([-part, 1.0, 1.0, 1.0], place))
            .collect();
        for &c in kept.iter() {
            let mut terms = negated.clone();
            terms.push(([g[c], k, 1.0, 1.0], 0));
            let numerator = Total::of_scaled(&terms);
            out[c] = match numerator.below_zero() {
                None if lively
                    && (shared > 1 || g.iter().enumerate().any(|(j, &w)| j != c && w != 0.0)) =>
                {
                    T::narrow(0.0)
                }
                None => zero(c),
                Some(_) => numerator.quotient(Total::of_scaled(&[([k, 1.0, 1.0, 1.0], 0)])),
            };
        }
        return;
    }
    // An exponential below 2^-4299 moves a gradient by less than 2^-3273:
    // `g_c` itself, or where that is a zero, one signed against `G`.
    let past = |c: usize| d[c].0 < BEYOND;
    let settled_past = |c: usize| {
        if g[c] != 0.0 {
            T::narrow(g[c])
        } else {
            T::narrow(if below { 0.0 } else { -0.0 })
        }
    };
    pending.clear();
    if let Some(single) = T::as_single(z) {
        // For float32, plain float64 first, as `softmax`'s gradient takes it:
        // `p_c G` within 2^-46 of itself, and the difference rounded once in
        // float64. A floored entry's `p_c G` is below `e^-700 |G|`, far below
        // half an ulp of a float32 `g_c`. The largest entry is finite here, or
        // every share would be alike.
        let excess = plain_exponentials(single, m, d, plain);
        let inverse = 1.0 / carried_sum(plain);
        let (sum, off) = (scaled(high + low, power), scaled(slack, power));
        for &c in kept.iter() {
            if d[c].0 < FLOOR {
                out[c] = settled_past(c);
                continue;
            }
            let share = plain[c] * inverse;
            let q = share * sum;
            let value = g[c] - q;
            let bound =
                2f64.powi(-46) * (q.abs() + value.abs()) + excess * q.abs() + 1.01 * share * off;
            let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
            if clear && (narrow.widen() != 0.0 || value.abs() > bound) {
                out[c] = narrow;
            } else {
                pending.push(c);
            }
        }
        if pending.is_empty() {
            return;
        }
    } else {
        pending.extend_from_slice(kept);
    }
    // The exponentials as pairs, as `softmax`'s gradient takes them, and `G`
    // scaled so that the largest gradient is near one, as a pair rounded from
    // its whole value.
    let far = exponentials(d, e);
    let total = ExpSum::of(e, far);
    let sum = Pair(high, low);
    let inverse = total.inverse::<FMA>();
    let (reciprocal, relative) = (inverse.0, total.relative_of_share());
    let least = if T::PLAIN { -151.0 } else { -1076.0 };
    cold.clear();
    for &c in pending.iter() {
        if past(c) {
            out[c] = settled_past(c);
            continue;
        }
        let (share, own) = placed(d[c], e[c]);
        let p = share.mul::<FMA>(reciprocal);
        let q = p.mul::<FMA>(sum);
        let mine = terms[c];
        if mine == 0.0 && own != 0 {
            // `-p_c G` alone, settled at its own power, where scaled first it
            // may fall below the subnormals and lose its sign.
            let bound = q.0.abs() * (relative + 2f64.powi(-104)) + 1.01 * p.0.abs() * slack;
            if let Some(value) = finish::<T>(q.neg(), bound, power + own) {
                out[c] = value;
                continue;
            }
        }
        let q = Pair(scaled(q.0, own), scaled(q.1, own));
        let w = Pair(mine, 0.0).add(q.neg());
        let bound = q.0.abs() * relative
            + 2f64.powi(-104) * (mine.abs() + q.0.abs())
            + 1.01 * scaled(p.0.abs() * slack, own)
            + power_of_two(-1070);
        if let Some(value) = finish::<T>(w, bound, power) {
            out[c] = value;
            continue;
        }
        // A gradient below half the least float of `T`, signed as `w` where
        // the bound says which sign that is.
        let reach_w = (w.0.abs() + w.1.abs() + bound).log2();
        if w.0.abs() > 1.01 * bound + w.1.abs() && reach_w + f64::from(power) < least {
            out[c] = T::narrow(0.0 * w.0);
            continue;
        }
        // An entry with all of the largest's share, where the far terms may
        // be what is left of its slope.
        let lead = far > 0 && d[c] == (0.0, 0.0);
        if let Some(value) = lead
            .then(|| scaled_log_top::<T>(d, c, terms, inverse, power, plain))
            .flatten()
        {
            out[c] = value;
            continue;
        }
        cold.push(c);
    }
    if !cold.is_empty() {
        // `(g_c S - e_c G) / S`, `G` the sum of `g` exactly.
        let sum = known.unwrap_or_else(exactly).pieces().into_iter();
        let less: Factor = sum
            .map(|(part, place)| ([-part, 1.0, 1.0], place))
            .collect();
        linear_in_shares(
            (d, kept),
            cold,
            &|c| [less.clone(), vec![([g[c], 1.0, 1.0], 0)]],
            (&Total::of_pieces([(1.0, 0)]), 0.0),
            rounding::<T>(),
            &mut |c, v| out[c] = T::narrow(v),
        );
    }
}

/// The slope of an entry with all of the largest's share, `e_c = 1`, in
/// `log_softmax`'s gradient, `(g_c R - A) / S` for `R` the others'
/// exponentials and `A` their incoming gradients, `terms` the gradients at
/// `2^-power` times themselves: `R` at `2^SCALE` times itself with every term
/// ([`scaled_rest`]), `A` carried, and the slope settled at that power and the
/// gradients' own; where every term lies past the scaling too and `A` is
/// nothing, a zero signed as `g_c`, `R` being more than nothing. None where
/// `A` lies past the scaling.
#[cold]
#[inline(never)]
fn scaled_log_top<T: Output>(
    d: &[(f64, f64)],
    c: usize,
    terms: &[f64],
    (reciprocal, relative): (Pair, f64),
    power: i32,
    others: &mut Vec<f64>,
) -> Option<T> {
    others.clear();
    others.extend((0..terms.len()).filter(|&j| j != c).map(|j| terms[j]));
    let rest = super::carried_with(others, false);
    let shares = scaled_rest(d, Some(c));
    let (sum, slack) = (shares.sum, shares.bound());
    let mine = terms[c];
    if sum.0 == 0.0 && (rest.sum, rest.error, rest.slack) == (0.0, 0.0, 0.0) {
        // `g_c R / S` with `R` below `2^-SCALE slack`.
        let reach = mine.abs() * slack;
        let below = reach == 0.0 || reach.log2() + f64::from(power - SCALE) < -1080.0;
        return below.then(|| T::narrow(0.0 * mine));
    }
    if rest.sum.abs() > 2f64.powi(-24) {
        return None;
    }
    let moved = super::scaled_by(rest, SCALE);
    let share = super::Carried {
        sum: sum.0,
        error: sum.1,
        slack,
    }
    .times(mine)?;
    let numerator = share.merge(super::Carried {
        sum: -moved.sum,
        error: -moved.error,
        slack: moved.slack,
    });
    let inverse = super::Carried {
        sum: reciprocal.0,
        error: reciprocal.1,
        slack: reciprocal.0.abs() * relative,
    };
    beneath_total::<T>(numerator.product(inverse)?, power - SCALE)
}

/// A slice with an infinite incoming gradient and no NaN, its largest entry
/// `m`, for `log_softmax`: the limit of `J^T g`, as [`limits`] takes
/// softmax's. `J_cc = 1 - p_c`, zero where `p_c` is one, and `J_jc = -p_c`,
/// zero where `p_c` is.
#[cold]
#[inline(never)]
fn log_limits<T: Element + Output>(g: &[f64], z: &[T], m: f64, out: &mut [T]) {
    let shares = |j: usize| {
        let x = z[j].wide();
        if m == f64::INFINITY {
            x == m
        } else {
            x > f64::NEG_INFINITY
        }
    };
    let kept = (0..g.len()).filter(|&j| shares(j)).count();
    let up = g.iter().filter(|&&w| w == f64::INFINITY).count();
    let down = g.iter().filter(|&&w| w == f64::NEG_INFINITY).count();
    for (c, cell) in out.iter_mut().enumerate() {
        let (none, all) = (!shares(c), shares(c) && kept == 1);
        let (mine_up, mine_down) = (g[c] == f64::INFINITY, g[c] == f64::NEG_INFINITY);
        let (others_up, others_down) = (up - usize::from(mine_up), down - usize::from(mine_down));
        let nan = (none && others_up + others_down > 0) || (all && (mine_up || mine_down));
        // `J_cc g_c` is `g_c`'s own sign, and `J_jc g_j` against `g_j`'s.
        let above = usize::from(mine_up && !all) + if none { 0 } else { others_down };
        let below = usize::from(mine_down && !all) + if none { 0 } else { others_up };
        let value = match (nan, above > 0, below > 0) {
            (false, true, false) => f64::INFINITY,
            (false, false, true) => f64::NEG_INFINITY,
            _ => f64::NAN,
        };
        *cell = T::narrow(value);
    }
}

/// Cross entropy's gradients against dense targets `t`, each times `g /
/// count` for its row's incoming gradient `g`: in the logits `T p_c - t_c`,
/// `T` the row's sum of targets, and in the targets `-log p_c`, each the
/// float nearest it, as [`softmax_slopes`] takes softmax's. Rows are
/// `classes` long; a gradient not `wanted` comes back empty. A row with a NaN
/// logit has NaN gradients, and a NaN target NaN ones in the logits; an
/// infinite target gives the limit of the sum of `t_j (p_c - [j = c])`, and
/// an entry without a share, `p_c = 0`, `-t_c` in its logit and `+inf` in its
/// target. A zero, infinite or NaN `g` times each slope's exact value, a
/// zero slope `+0`.
pub(crate) fn dense_entropy_slopes<T: Element + Output>(
    logits: &[T],
    targets: &[T],
    classes: usize,
    upstream: &[f64],
    count: f64,
    wanted: [bool; 2],
    epsilon: f64,
) -> [Vec<T>; 2] {
    let len = logits.len();
    let mut outs = wanted.map(|want| {
        if want {
            vec![T::narrow(0.0); len]
        } else {
            Vec::new()
        }
    });
    if classes == 0 || len == 0 {
        return outs;
    }
    let rows = len / classes;
    let per_task = (4096 / classes).max(1);
    let [of_logits, of_targets] = &mut outs;
    let parts = [
        crate::parallel::Parts::of(of_logits),
        crate::parallel::Parts::of(of_targets),
    ];
    crate::parallel::for_each_task(rows.div_ceil(per_task), &|task| {
        let mut scratch = Scratch::default();
        for r in task * per_task..((task + 1) * per_task).min(rows) {
            let span = r * classes..(r + 1) * classes;
            let g = upstream[if upstream.len() == 1 { 0 } else { r }];
            // SAFETY: row `r` of each output is this task's alone, and inside
            // it, which stays borrowed for the whole loop.
            let [gz, gt] = [0, 1].map(|which| {
                wanted[which].then(|| unsafe {
                    std::slice::from_raw_parts_mut(parts[which].start().add(r * classes), classes)
                })
            });
            let (z, t) = (&logits[span.clone()], &targets[span]);
            if epsilon == 0.0 {
                dense_slopes((z, t, g, count, 0.0), &mut scratch, [gz, gt]);
                continue;
            }
            // Smoothed, the logits' slopes `(A p_c - τ_c) g / count` as those
            // of class indices are (see `scored_slopes`), and the targets'
            // `(1 - ε) (log S - d_c) g / count`.
            if let Some(gz) = gz {
                scored_slopes(z, t, epsilon, (g, count), gz);
            }
            if gt.is_some() {
                dense_slopes((z, t, g, count, epsilon), &mut scratch, [None, gt]);
            }
        }
    });
    outs
}

/// A dense row: its logits and targets, its incoming gradient, the count, and
/// the label smoothing `ε`, which scales the targets' slopes by `1 - ε`.
type Dense<'a, T> = (&'a [T], &'a [T], f64, f64, f64);

/// One row's gradients: see [`dense_entropy_slopes`]. Where `g` is a zero,
/// an infinity or NaN, the row's slopes themselves, rounded once, give each
/// gradient's sign, and an exact zero slope `+0` times `g`.
fn dense_slopes<T: Element + Output>(
    (z, t, g, count, epsilon): Dense<'_, T>,
    scratch: &mut Scratch,
    mut outs: [Option<&mut [T]>; 2],
) {
    if z.is_empty() {
        return;
    }
    let plain_g = g.is_finite() && g != 0.0;
    let row = (
        z,
        t,
        if plain_g { g } else { 1.0 },
        if plain_g { count } else { 1.0 },
        epsilon,
    );
    let fma = super::splits_fused();
    if fma && !T::PLAIN {
        // SAFETY: where `fma` the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        #[allow(unused_unsafe)]
        unsafe {
            dense_fma(row, scratch, &mut outs)
        };
    } else {
        dense_row::<T, false>(row, scratch, &mut outs);
    }
    if plain_g {
        return;
    }
    // Which slopes are exact zeros: in the logits `T p_c = t_c`, which for an
    // entry with no share is `t_c = 0`, for `k` equal shares `T = k t_c`, and
    // otherwise, `p_c` being irrational, `T = t_c = 0`; in the targets
    // `p_c = 1`, an entry with all of the share.
    let m = z.iter().fold(f64::NEG_INFINITY, |top, v| top.max(v.wide()));
    differences(z, m, &mut scratch.d);
    let d = &scratch.d;
    let shares = |c: usize| d[c].0 != f64::NEG_INFINITY;
    let shared = (0..z.len()).filter(|&c| shares(c)).count();
    let even = (0..z.len()).all(|c| !shares(c) || d[c].0 == 0.0);
    let whole = Total::of_wide(t.iter().map(|v| v.wide()));
    for (which, out) in outs.iter_mut().enumerate() {
        let Some(out) = out else { continue };
        for (c, cell) in out.iter_mut().enumerate() {
            let slope = cell.widen();
            // Infinite, and not only past every float: in the logits beside an
            // infinite target, in the targets for an entry without a share.
            let endless = slope.is_infinite()
                && if which == 1 {
                    !shares(c)
                } else {
                    whole.is_err()
                };
            let exact = if which == 1 {
                (shares(c) && shared == 1) || epsilon == 1.0
            } else if !shares(c) {
                t[c].wide() == 0.0
            } else if let Ok(total) = &whole {
                let mut terms: Vec<_> = total
                    .pieces()
                    .into_iter()
                    .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
                    .collect();
                let k = if even { shared as f64 } else { 0.0 };
                terms.push(([-t[c].wide(), k.max(1.0), 1.0, 1.0], 0));
                Total::of_scaled(&terms).below_zero().is_none() && (even || t[c].wide() == 0.0)
            } else {
                false
            };
            let value = if slope.is_nan() || endless {
                slope * g
            } else if exact {
                0.0 * g
            } else {
                1f64.copysign(slope) * g
            };
            *cell = T::narrow(value);
        }
    }
}

/// [`dense_row`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn dense_fma<T: Element + Output>(
    row: Dense<'_, T>,
    scratch: &mut Scratch,
    outs: &mut [Option<&mut [T]>; 2],
) {
    dense_row::<T, true>(row, scratch, outs);
}

/// One row's gradients for a finite `g` that is not zero: see
/// [`dense_entropy_slopes`]. The exact ones first, then for float32 a pass
/// in plain float64, then pairs of floats, and whole numbers for the rest.
#[inline(always)]
fn dense_row<T: Element + Output, const FMA: bool>(
    (z, t, g, count, epsilon): Dense<'_, T>,
    scratch: &mut Scratch,
    outs: &mut [Option<&mut [T]>; 2],
) {
    let n = z.len();
    let inverse = 1.0 / count;
    // The targets' slopes' factor `(1 - ε) g` as a pair, `1 - ε` exactly the
    // sum of two floats, within `2^-104 (|f_0| + |g|)` of itself: in slope
    // units `stray` times the slope's size; none without smoothing.
    let (keep, kept_low) = two_sum(1.0, -epsilon);
    let head = g * keep;
    let factor = (
        head,
        crate::ops::arithmetic::extended::error_of::<FMA>(g, keep, head) + g * kept_low,
    );
    let stray = if epsilon == 0.0 {
        0.0
    } else {
        2f64.powi(-104) * (1.0 + g.abs() / head.abs())
    };
    // Below 2^-960 the product's error may lie past the least subnormal, and
    // the targets' slopes are taken in whole numbers.
    let whole_factor = head.abs() >= 2f64.powi(-960) || keep == 0.0;
    let Scratch {
        d,
        g: targets,
        plain,
        e,
        terms,
        kept,
        pending,
        cold,
        ..
    } = scratch;
    let [gz, gt] = outs;
    if z.iter().any(|v| v.wide().is_nan()) {
        for out in [gz.as_deref_mut(), gt.as_deref_mut()].into_iter().flatten() {
            out.fill(T::narrow(f64::NAN));
        }
        return;
    }
    let m = z.iter().fold(f64::NEG_INFINITY, |top, v| top.max(v.wide()));
    differences(z, m, d);
    let shares = |c: usize| d[c].0 != f64::NEG_INFINITY;
    kept.clear();
    kept.extend((0..n).filter(|&c| shares(c)));
    let shared = kept.len();
    targets.clear();
    targets.extend(t.iter().map(|v| v.wide()));
    // The first of the largest, whose exponential is one and stays out of
    // `S - 1`.
    let top = kept.iter().copied().find(|&c| d[c].0 == 0.0);
    let even = kept.iter().all(|&c| d[c].0 == 0.0);
    // Exactly, `x g / (divisor count)` for a sum of scaled products `x`,
    // and `+0` times `g` where `x` is a zero.
    let exactly = |terms: &[([f64; 4], i32)], divisor: f64| -> T {
        let scaled: Vec<_> = terms
            .iter()
            .map(|&([a, b, c, _], place)| ([a, b, c, g], place))
            .collect();
        let numerator = Total::of_scaled(&scaled);
        if numerator.below_zero().is_none() {
            return T::narrow(0.0 * g);
        }
        numerator.quotient(Total::of_scaled(&[([count, divisor, 1.0, 1.0], 0)]))
    };
    // `-t_c g / count`, a zero `+0` times `g`.
    let alone = |c: usize| -> T {
        let w = targets[c];
        if w == 0.0 {
            return T::narrow(0.0 * g);
        }
        carried::<T, FMA>(Pair(-w, 0.0), 0.0, g, (count, inverse))
            .unwrap_or_else(|| exactly(&[([-w, 1.0, 1.0, 1.0], 0)], 1.0))
    };
    // The targets' gradients `-log p_c`: `-log 0 = +inf` without a share and
    // `-log 1`, an exact zero, with all of it; the rest `pending`.
    pending.clear();
    if let Some(out) = gt.as_deref_mut() {
        for c in 0..n {
            if shares(c) && shared > 1 && epsilon != 1.0 {
                pending.push(c);
            } else {
                // `1 - ε` of `-log 1 = 0` or `-log 0 = +inf`, or of anything
                // where `ε` is one: an exact zero, `+0` times `g`, beside a
                // share, and `0 inf`, NaN, without one.
                let value = if shares(c) { 0.0 } else { f64::INFINITY };
                out[c] = T::narrow(value * (keep + kept_low) * g);
            }
        }
    }
    // The logits' gradients `T p_c - t_c`: NaN beside a NaN target and the
    // limits of an infinite one; `-t_c` where `p_c` or `T` is zero and `(T -
    // k t_c) / k` for `k` equal shares, each exactly; the rest `cold`.
    cold.clear();
    if let Some(out) = gz.as_deref_mut() {
        if targets.iter().any(|w| w.is_nan()) {
            out.fill(T::narrow(f64::NAN));
        } else if targets.iter().any(|w| w.is_infinite()) {
            let up = targets.iter().filter(|&&w| w == f64::INFINITY).count();
            let down = targets.iter().filter(|&&w| w == f64::NEG_INFINITY).count();
            for (c, cell) in out.iter_mut().enumerate() {
                // `t_c (p_c - 1)` is against `t_c` in sign, zero where `p_c` is
                // one, and `t_j p_c` with it, zero where `p_c` is.
                let (none, all) = (!shares(c), shares(c) && shared == 1);
                let (mine_up, mine_down) =
                    (targets[c] == f64::INFINITY, targets[c] == f64::NEG_INFINITY);
                let (others_up, others_down) =
                    (up - usize::from(mine_up), down - usize::from(mine_down));
                let nan = (all && (mine_up || mine_down)) || (none && others_up + others_down > 0);
                let above = usize::from(mine_down && !all) + if none { 0 } else { others_up };
                let below = usize::from(mine_up && !all) + if none { 0 } else { others_down };
                let limit = match (nan, above > 0, below > 0) {
                    (false, true, false) => f64::INFINITY,
                    (false, false, true) => f64::NEG_INFINITY,
                    _ => f64::NAN,
                };
                *cell = T::narrow(limit * g);
            }
        } else {
            // `T` is zero where its carried sum lies within its bound of zero
            // and the whole numbers say so.
            let size = targets.iter().map(|w| w.abs()).sum::<f64>();
            let none = carried_sum(targets).abs() <= n as f64 * 2f64.powi(-104) * size
                && Total::of_wide(targets.iter().copied())
                    .is_ok_and(|total| total.below_zero().is_none());
            for c in (0..n).filter(|&c| none || !shares(c)) {
                out[c] = alone(c);
            }
            if !none && !even {
                cold.extend_from_slice(kept);
            } else if !none && shared > 0 {
                let k = shared as f64;
                let whole =
                    Total::of_wide(targets.iter().copied()).unwrap_or_else(|_| unreachable!());
                let mut base: Vec<_> = whole
                    .pieces()
                    .into_iter()
                    .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
                    .collect();
                for &c in kept.iter() {
                    base.push(([-targets[c], k, 1.0, 1.0], 0));
                    out[c] = exactly(&base, k);
                    base.pop();
                }
            }
        }
    }
    if pending.is_empty() && cold.is_empty() {
        return;
    }
    if let Some(single) = T::as_single(z).filter(|_| m.is_finite()) {
        // For float32, plain float64 first, as softmax's gradient takes it:
        // the exponentials' sums carried, and each gradient within 2^-46 of the
        // terms that make it and of what the floor may add.
        let excess = plain_exponentials(single, m, d, plain);
        let scale = g.abs() * inverse;
        // The float32 nearest, where the bound leaves no doubt of it, nor of
        // a zero's sign: that of the value, or where `signed` of the slope
        // itself, which the value has.
        let settled = |value: f64, bound: f64, signed: bool| {
            let bound = bound + power_of_two(-1070);
            let (narrow, clear) = T::settle_lanes(value, 0.0, bound);
            (clear && (narrow.widen() != 0.0 || value.abs() > bound || signed)).then_some(narrow)
        };
        if let Some(out) = gt.as_deref_mut() {
            // `-log p_c = log1p(R) - d_c`, two terms of one sign, for `R` the
            // others' sum.
            let log = without(plain, top, carried_sum).ln_1p();
            // The largest's, `log S`, is above zero, the others' sum being more
            // than nothing.
            pending.retain(|&c| {
                let (high, low) = d[c];
                // Times `1 - ε` rounded, twice more within 2^-53 of itself.
                let value = ((log - high) - low) * g * inverse * keep;
                let bound = (2f64.powi(-46) * (log - high) + excess) * scale * keep
                    + if epsilon == 0.0 {
                        0.0
                    } else {
                        value.abs() * 2f64.powi(-51)
                    };
                let signed = (high, low) == (0.0, 0.0);
                settled(value, bound, signed)
                    .map(|value| out[c] = value)
                    .is_none()
            });
        }
        if let Some(out) = gz.as_deref_mut() {
            // `T` carried, within `n 2^-105` of the targets' magnitudes; a
            // floored entry's `T p_c` at most `e^-700` of them off, and a
            // subnormal share's last bit.
            let whole = carried_sum(targets);
            let size = targets.iter().map(|w| w.abs()).sum::<f64>();
            let reciprocal = 1.0 / carried_sum(plain);
            // Without a target, `T p_c` has the sign of `T`, where its sum
            // leaves no doubt of it.
            let sure = whole.abs() > n as f64 * 2f64.powi(-103) * size;
            cold.retain(|&c| {
                let share = plain[c] * reciprocal;
                // Without a target, a zero keeps the sign `T p_c` gives it.
                let slope = if targets[c] == 0.0 {
                    whole * share
                } else {
                    whole * share - targets[c]
                };
                let value = slope * g * inverse;
                let own = power_of_two(if d[c].0 < FLOOR { -1009 } else { -1074 });
                let bound = (2f64.powi(-46) * (size * share + targets[c].abs())
                    + size * (share * excess + own))
                    * scale;
                let signed = sure && targets[c] == 0.0;
                settled(value, bound, signed)
                    .map(|value| out[c] = value)
                    .is_none()
            });
        }
        if pending.is_empty() && cold.is_empty() {
            return;
        }
    }
    // The exponentials as pairs, and the others' sum, which both gradients take.
    let rest = pair_rest(d, top, e);
    if let Some(out) = gt.as_deref_mut()
        && !pending.is_empty()
    {
        // `-log p_c = log S - d_c`, two terms of one sign: `log1p` of the
        // others' sum, within 2^-95 of itself and what the far terms add,
        // less the exact difference; one past float64's range in whole
        // numbers.
        let (log, slack) = rest.log1p(ln_1p_pair::<FMA>);
        // `log S` is above zero, the others' sum being more than nothing, and
        // at most `most`.
        let most = (log.0 + log.1 + slack) * (1.0 + 2f64.powi(-50));
        let lifted = rest.outweighed();
        pending.retain(|&c| {
            if !whole_factor {
                return true;
            }
            let (high, low) = d[c];
            // Where the far terms may outweigh the others' sum, the largest's
            // `log S = log1p(R)` from `R` at `2^SCALE` times itself, within
            // `R / 2` of itself; where every term is past the scaling too, a
            // zero signed as `g`, beside a factor that leaves it below half
            // the least subnormal.
            let scaled = (lifted && (high, low) == (0.0, 0.0)).then(|| {
                let rest = scaled_rest(d, top);
                let (rest, slack) = (rest.sum, rest.bound());
                if rest.0 == 0.0 {
                    return (factor.0.abs() * inverse * slack < 2f64.powi(-80))
                        .then(|| T::narrow(0.0 * factor.0));
                }
                // The factor's trailing part, below 2^-52 of its lead, in the
                // bound.
                let trailing = if factor.1 == 0.0 { 0.0 } else { 2f64.powi(-51) };
                let bound =
                    slack * (1.0 + 2f64.powi(-699)) + rest.0 * (2f64.powi(-699) + trailing + stray);
                carried_at::<T>(rest, bound, factor.0, (count, inverse), -SCALE)
            });
            let s = log.add(Pair(-high, -low));
            let bound = slack + s.0.abs() * (2f64.powi(-104) + stray);
            let x = Pair(-high, -low);
            scaled
                .flatten()
                .or_else(|| {
                    (high != f64::MIN)
                        .then(|| carried_by::<T, FMA>(s, bound, factor, (count, 0.0), inverse))
                        .flatten()
                })
                .or_else(|| {
                    // `-d_c` on a halfway point, which `log S` moves off.
                    (high != f64::MIN && epsilon == 0.0)
                        .then(|| beside_point::<T>(x, most, g, (count, inverse)))
                        .flatten()
                })
                .map(|value| out[c] = value)
                .is_none()
        });
        if !pending.is_empty() {
            exact_log_targets(
                (&|j| z[j].wide(), m),
                d,
                top,
                (kept, pending),
                (g, count, epsilon),
                rounding::<T>(),
                &mut |c, v| out[c] = T::narrow(v),
            );
        }
    }
    let Some(out) = gz.as_deref_mut().filter(|_| !cold.is_empty()) else {
        return;
    };
    // `T` scaled so that the largest target is near one, carried in four
    // chains within `off` of itself.
    let largest = targets
        .iter()
        .fold(0.0f64, |largest, &w| largest.max(w.abs()));
    let power = if largest == 0.0 {
        0
    } else {
        largest.log2().floor() as i32
    };
    let (first, second) = halves_of_power(-power);
    terms.clear();
    terms.extend(targets.iter().map(|&w| w * first * second));
    let (high, low) = carried_pair(terms);
    let sum = Pair(high, low);
    let off = n as f64
        * (2f64.powi(-103) * terms.iter().map(|w| w.abs()).sum::<f64>() + power_of_two(-1070));
    let scale = scaled(g, power);
    let total = top.map_or(rest, |top| rest.with(e[top]));
    let inverse_total = total.inverse::<FMA>();
    let (reciprocal, relative) = (inverse_total.0, total.relative_of_share());
    // The largest logit, where every other target is a zero and the far
    // terms may outweigh the others' sum `R`: its slope `-t R / S` with `R` at
    // `2^SCALE` times itself, its factor `t g` as a pair -- exact from 2^-960.
    let alone = top.filter(|&top| {
        let whole = (targets[top] * g).abs() >= 2f64.powi(-960) || targets[top] == 0.0;
        whole && rest.outweighed() && (0..n).all(|j| j == top || targets[j] == 0.0)
    });
    let factor = alone.map_or((0.0, 0.0), |top| {
        let product = targets[top] * g;
        (
            product,
            crate::ops::arithmetic::extended::error_of::<FMA>(targets[top], g, product),
        )
    });
    cold.retain(|&c| {
        // `p_c` as a pair and a power of two: nothing past `BEYOND`.
        let (value, own) = placed(d[c], e[c]);
        let (share, beyond) = (value.mul::<FMA>(reciprocal), value.0 == 0.0);
        let q = share.mul::<FMA>(sum);
        if targets[c] == 0.0 && beyond {
            // `T p_c` a zero signed as `T g`, where the sum leaves no doubt of
            // the sign and what it is times is no larger than a float.
            let within = ((high.abs() + off) * scale.abs() * inverse).is_finite();
            if within && high.abs() > 1.01 * off + low.abs() {
                out[c] = T::narrow(0.0 * high * scale);
                return false;
            }
        } else if targets[c] == 0.0 && own != 0 {
            // `T p_c` alone, settled at its own power.
            let bound = q.0.abs() * (relative + 2f64.powi(-104))
                + 1.01 * share.0.abs() * off
                + power_of_two(-1070);
            let value = carried_at::<T>(q, bound, scale, (count, inverse), own);
            if let Some(value) = value {
                out[c] = value;
                return false;
            }
        }
        let q = Pair(scaled(q.0, own), scaled(q.1, own));
        let slope = q.add(Pair(-terms[c], 0.0));
        let bound = q.0.abs() * relative
            + 2f64.powi(-104) * (q.0.abs() + terms[c].abs())
            + 1.01 * scaled(share.0.abs() * off, own)
            + power_of_two(-1070);
        (scale.abs() < 2f64.powi(990))
            .then(|| carried::<T, FMA>(slope, bound, scale, (count, inverse)))
            .flatten()
            .filter(|value| value.widen() != 0.0 || slope.0.abs() > bound + slope.1.abs())
            .or_else(|| {
                let row = (factor, (count, 0.0), inverse);
                (alone == Some(c))
                    .then(|| scaled_target::<T>(d, top, inverse_total, row))
                    .flatten()
            })
            .map(|value| out[c] = value)
            .is_none()
    });
    if !cold.is_empty() {
        // `(T e_c - t_c S) g / (count S)`, `T` the sum of the targets exactly.
        let whole = Total::of_wide(targets.iter().copied()).unwrap_or_else(|_| unreachable!());
        let whole: Factor = (whole.pieces().into_iter())
            .map(|(part, place)| ([part, g, 1.0], place))
            .collect();
        linear_in_shares(
            (d, kept),
            cold,
            &|c| [whole.clone(), vec![([-targets[c], g, 1.0], 0)]],
            (&Total::of_pieces([(count, 0)]), 0.0 * g),
            rounding::<T>(),
            &mut |c, v| out[c] = T::narrow(v),
        );
    }
}

/// The value of `T` nearest `(x + λ) g / count` for an exact pair `x` and a
/// `λ` above zero and at most `most`, where a bound on it reaches the
/// halfway point between two values: which side of the point `h` the value
/// lies on is the sign of `x g - h count + λ g`, of `g` where `x g - h count`
/// is an exact zero and otherwise of `x g - h count` where adding `most g`
/// keeps it, each sum of products exact in whole numbers.
#[cold]
#[inline(never)]
fn beside_point<T: Output>(x: Pair, most: f64, g: f64, (count, inverse): (f64, f64)) -> Option<T> {
    let middle = most * 0.5;
    let s = x.add(Pair(middle, 0.0));
    let bound = middle * (1.0 + 2f64.powi(-50)) + s.0.abs() * 2f64.powi(-104);
    let total = carried_total::<false>(s, bound, (g, 0.0), (count, 0.0), inverse)?;
    let (value, rest) = two_sum(total.sum, total.error);
    T::split(value, rest, total.slack, |high, low| {
        let mut terms = vec![
            ([x.0, g, 1.0, 1.0], 0),
            ([x.1, g, 1.0, 1.0], 0),
            ([-high, count, 1.0, 1.0], 0),
            ([-low, count, 1.0, 1.0], 0),
        ];
        let below = match Total::of_scaled(&terms).below_zero() {
            None => g < 0.0,
            Some(below) => {
                terms.push(([most, g, 1.0, 1.0], 0));
                (Total::of_scaled(&terms).below_zero() == Some(below)).then_some(below)?
            }
        };
        Some(if below {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        })
    })
}

/// The targets' gradients `pending` of a dense row in whole numbers,
/// `(log S - d_c) g / count`, `d_c = z_c - m` from the values themselves where
/// it lies past float64's range: at each level `S - 1` at either end of what
/// its exponentials may lack, its `log1p` within 2^-(64 l - 96) of itself,
/// and the gradient at both ends, between which the exact one lies, as it
/// grows with `S`. Past the last level, the value at the exponentials
/// themselves.
#[cold]
#[inline(never)]
fn exact_log_targets(
    (z, m): (&dyn Fn(usize) -> f64, f64),
    d: &[(f64, f64)],
    top: Option<usize>,
    (kept, pending): (&[usize], &[usize]),
    (g, count, epsilon): (f64, f64, f64),
    round: Quotient,
    out: &mut dyn FnMut(usize, f64),
) {
    let mut pending = pending.to_vec();
    let others: Vec<usize> = kept.iter().copied().filter(|&j| Some(j) != top).collect();
    for index in 0..=LIMBS.len() {
        let l = if index == 0 { 3 } else { LIMBS[index - 1] };
        let reach = 96 - 64 * l as i64;
        // From `S - 1` at its two ends, and last at the exponentials themselves.
        let level = Level::at(index, d, &others);
        let logs = [-1.0, 1.0].map(|side| level.log1p(side, l));
        let last = (index == LIMBS.len()).then(|| level.log1p(0.0, l));
        pending.retain(|&c| {
            let value = |log: &Wide, side: f64| {
                let mut terms: Vec<_> = log
                    .parts(1.0, 0)
                    .chain(log.parts(side, reach).filter(|_| side != 0.0))
                    .map(|(part, place)| ([part, g, 1.0, 1.0], place))
                    .collect();
                if d[c].0 == f64::MIN {
                    terms.push(([m, g, 1.0, 1.0], 0));
                    terms.push(([-z(c), g, 1.0, 1.0], 0));
                } else {
                    terms.push(([-d[c].0, g, 1.0, 1.0], 0));
                    terms.push(([-d[c].1, g, 1.0, 1.0], 0));
                }
                if epsilon != 0.0 {
                    // `(1 - ε) g`: each product again, times `-ε`.
                    let smoothed: Vec<_> = (terms.iter())
                        .map(|&([a, b, c, _], place)| ([a, b, c, -epsilon], place))
                        .collect();
                    terms.extend(smoothed);
                }
                round(Total::of_scaled(&terms), Total::of_pieces([(count, 0)]))
            };
            let [low, high] = [value(&logs[0], -1.0), value(&logs[1], 1.0)];
            if low.to_bits() == high.to_bits() {
                out(c, low);
                return false;
            }
            // The exact one is above zero times `g`, and below the upper end:
            // where that rounds to a zero, so does it.
            if high == 0.0 {
                out(c, 0.0 * g);
                return false;
            }
            if let Some(log) = &last {
                out(c, value(log, 0.0));
                return false;
            }
            true
        });
        if pending.is_empty() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Carried;
    use super::*;

    #[test]
    fn a_total_below_every_float_is_a_zero_of_its_sign() {
        let at = |sum: f64, slack: f64, power: i32| {
            let total = Carried {
                sum,
                error: 0.0,
                slack,
            };
            beneath_total::<f64>(total, power).map(f64::to_bits)
        };
        let half = 2f64.powi(-1);
        for power in [
            -1074,
            -1076,
            -1100,
            -1999,
            -2050,
            -2076,
            -2100,
            -4000,
            -1 << 30,
        ] {
            for sign in [1.0, -1.0] {
                let least = if power == -1074 {
                    f64::from_bits(1)
                } else {
                    0.0
                };
                assert_eq!(
                    at(sign, 1e-30, power),
                    Some((sign * least).to_bits()),
                    "2^{power}"
                );
            }
            // Within its bound of zero, it has no sign to give.
            assert_eq!(at(half, 1.0, power), None, "2^{power}");
        }
        for sign in [1.0, -1.0] {
            let past = Some((sign * f64::INFINITY).to_bits());
            assert_eq!(at(sign, 1e-30, 1 << 20), past);
        }
    }
}
