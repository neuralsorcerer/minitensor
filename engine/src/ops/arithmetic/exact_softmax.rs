// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Softmax's gradient, rounded once.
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
//! bound. Where that does not settle the answer, it is taken in whole numbers
//! at either end of what the exponentials may lack, every `N_c` from the
//! slice's totals: first as pairs, then in limbs of 64 bits, as many as that
//! takes.
//!
//! `log_softmax`'s gradient, `g_c - p_c G` for `G` the sum of `g`, is
//! `(g_c S - e_c G) / S`, and cancels where `g_c` is near `p_c G`. Formed in
//! float64 and rounded it was up to 31 ulps out in float64. It is taken the
//! same way, `G` as a pair carried in four chains, exactly where that may be
//! zero; and in whole numbers at the corners of what `e_c` and the others'
//! sum may lack, between which it lies.

use super::entropy::Shifted;
use super::regression::in_range;
use super::wide::{LIMBS, Wide, exp_wide, quotient, scaled_exp};
use super::{Element, Output, Total, power_of_two, product_of, two_sum};
use crate::ops::arithmetic::extended::{
    LN_2, Pair, Pairs, WIDTH, exp_lanes, exp_pair, exp_pair_any_cpu, ln_1p_pair,
};
use crate::ops::order::ranked;

/// Below this difference from a slice's largest entry, its exponential is
/// below 2^-865, and a pair holds it only to its last few bits.
const FAR: f64 = -600.0;

/// Below this one, the exponential is below 2^-4297: a zero of either type
/// times anything a gradient of float64s can be.
const BEYOND: f64 = -2979.0;

/// The power of two a value is kept at where it lies below float64's
/// ordinary range: `2^1000` times itself.
pub(super) const SCALE: i32 = 1000;

/// `1000 log 2` as a pair of floats, within 2^-104 of itself: an exponent's
/// difference with it added has the exponential at `2^SCALE` times itself.
pub(super) const SHIFT: Pair = Pair(693.1471805599454, -4.5199270178446646e-14);

/// `2^SCALE R` for a slice's others' sum `R`, all of them but the first of
/// the largest, where the terms a pair leaves out may outweigh the rest:
/// each from its difference with [`SHIFT`] added, within 2^-94 of itself;
/// one still past `FAR`, below `2^-864` of it, left out. The sum, and how far
/// from it the exact one may lie.
#[cold]
#[inline(never)]
pub(super) fn scaled_rest(d: &[(f64, f64)], top: Option<usize>) -> (Pair, f64) {
    let (mut rest, mut far) = (Pair(0.0, 0.0), 0usize);
    for (j, &(high, low)) in d.iter().enumerate() {
        if Some(j) == top || high == f64::NEG_INFINITY {
            continue;
        }
        let moved = Pair(high, low).add(SHIFT);
        if high <= f64::MIN || moved.0 < FAR {
            far += 1;
            continue;
        }
        rest = rest.add(exp_pair_any_cpu(moved));
    }
    let relative = 2f64.powi(-94) + d.len() as f64 * 2f64.powi(-103);
    (rest, rest.0 * relative + far as f64 * 2f64.powi(-864))
}

/// The sum of `exp(z - m)` over `z` but its entry at `skip`, each from the
/// exact difference as a pair within 2^-98 of itself; and how many were left
/// out of it for lying past `FAR`, below `2^-864` each. An entry of `-inf`
/// has no share, and is neither.
pub(crate) fn exp_rest(z: &[f64], m: f64, skip: Option<usize>) -> (Pair, usize) {
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    fn fused(z: &[f64], m: f64, skip: Option<usize>) -> (Pair, usize) {
        rest_lanes::<true>(z, m, skip)
    }
    if !cfg!(target_arch = "x86_64") || super::fused() {
        // SAFETY: the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        #[allow(unused_unsafe)]
        unsafe {
            fused(z, m, skip)
        }
    } else {
        rest_lanes::<false>(z, m, skip)
    }
}

/// [`exp_rest`], [`WIDTH`] exponentials side by side.
#[inline(always)]
fn rest_lanes<const FMA: bool>(z: &[f64], m: f64, skip: Option<usize>) -> (Pair, usize) {
    let mut sums = Pairs::of(|_| Pair(0.0, 0.0));
    let mut far = 0;
    for (index, block) in z.chunks(WIDTH).enumerate() {
        let d = |lane: usize| block.get(lane).map_or((0.0, 0.0), |&x| two_sum(x, -m));
        let near = |lane: usize| d(lane).0 >= FAR && Some(index * WIDTH + lane) != skip;
        let argument = |lane: usize| {
            let (high, low) = if near(lane) { d(lane) } else { (0.0, 0.0) };
            Pair(high, low)
        };
        let values = if block.len() == WIDTH {
            exp_lanes::<FMA>(Pairs::of(argument))
        } else {
            Pairs::of(|lane| exp_pair::<FMA>(argument(lane)))
        };
        sums = sums.add(Pairs::of(|lane| {
            if lane < block.len() && near(lane) {
                values.lane(lane)
            } else {
                Pair(0.0, 0.0)
            }
        }));
        far += (block.iter().enumerate())
            .filter(|&(lane, &x)| x != f64::NEG_INFINITY && d(lane).0 < FAR)
            .count();
    }
    let lane = |k: usize| sums.lane(k);
    let halves = [0, 2, 4, 6].map(|k| lane(k).add(lane(k + 1)));
    (halves[0].add(halves[1]).add(halves[2].add(halves[3])), far)
}

/// `log(sum(exp(z)))` of a slice whose largest entry `m` is finite, the first
/// of them at `top`, from `R`, the sum of the others' exponentials
/// `exp(z - m)` that [`exp_rest`] gives, `far` of them left out of it:
/// `m + log1p(R)`, the value of `T` nearest it. Where pairs leave which that
/// is in doubt, it is taken again as [`exact_logsumexp`] takes it.
pub(crate) fn logsumexp_value<T: Output>(
    z: &[f64],
    m: f64,
    top: Option<usize>,
    (rest, far): (Pair, usize),
) -> T {
    if rest.0 == 0.0 && far == 0 {
        // The largest entry's own term alone, `m + log 1`.
        return T::narrow(m + 0.0);
    }
    let offset = if !cfg!(target_arch = "x86_64") || super::fused() {
        ln_1p_pair::<true>(rest)
    } else {
        ln_1p_pair::<false>(rest)
    };
    // `R` within 2^-95 of itself and what the far terms add, which move
    // `log1p(R)` by less than they move `R`; and `log1p(R)` within 2^-95 of
    // that.
    let relative = 2f64.powi(-95) + z.len() as f64 * 2f64.powi(-103);
    let slack = rest.0 * relative + far as f64 * 2f64.powi(-864) + offset.0 * 2f64.powi(-95);
    let sum = Pair(m, 0.0).add(offset);
    let (value, low) = two_sum(sum.0, sum.1);
    settle::<T>(value, low, slack + value.abs() * 2f64.powi(-104))
        .unwrap_or_else(|| T::narrow(exact_logsumexp(Width::of::<T>(), z, m, top, (rest, far))))
}

/// [`logsumexp_value`] where pairs leave the value in doubt. Where `R` lies
/// below `2^-700` and `m` below `2^-600`, `log1p(R)` is `R` to within `R^2`,
/// and `m + R` is taken at `2^SCALE` times itself with every term, as
/// [`scaled_rest`] gives `R`. Otherwise, or where that leaves it in doubt
/// too, in whole numbers: at each level `R` at either end of what its
/// exponentials may lack, its `log1p` within 2^-(64 l - 96) of itself, and
/// `m` plus that at both ends, between which the exact value lies, as it
/// grows with `R`. Past the last level, the value at the exponentials
/// themselves.
#[cold]
#[inline(never)]
fn exact_logsumexp(
    width: Width,
    z: &[f64],
    m: f64,
    top: Option<usize>,
    (rest, far): (Pair, usize),
) -> f64 {
    let mut d = Vec::with_capacity(z.len());
    differences(z, m, &mut d);
    if far > 0 && rest.0 < 2f64.powi(-700) && m.abs() < 2f64.powi(-600) {
        let (scaled_sum, slack) = scaled_rest(&d, top);
        if m == 0.0 && scaled_sum.0 == 0.0 {
            // Every other term below `2^-1800`: above zero, and nearer it
            // than to any value of either type.
            return 0.0;
        }
        let (sum, carry) = two_sum(scaled(m, SCALE), scaled_sum.0);
        let error = carry + scaled_sum.1;
        let total = super::Carried {
            sum,
            error,
            slack: slack + scaled_sum.0 * 2f64.powi(-699) + error.abs() * 2f64.powi(-52),
        };
        let one = super::Carried {
            sum: 1.0,
            error: 0.0,
            slack: 0.0,
        };
        // Below a zero, `m` and `R` may cancel past what the bound tells
        // apart, and a sign that is not settled is left to the whole numbers.
        let signed = sum.abs() > 1.01 * total.slack + error.abs();
        let settled = if !signed {
            None
        } else if width.single {
            super::quotient_at::<f32>(total, one, SCALE).map(f64::from)
        } else {
            super::quotient_at::<f64>(total, one, SCALE)
        };
        if let Some(value) = settled {
            return value;
        }
    }
    let others: Vec<usize> = (0..d.len())
        .filter(|&j| Some(j) != top && d[j].0 != f64::NEG_INFINITY)
        .collect();
    let one = Total::of_scaled(&[([1.0, 1.0, 1.0, 1.0], 0)]);
    for level in 0..=LIMBS.len() {
        let l = if level == 0 { 3 } else { LIMBS[level - 1] };
        let floor = if level == 0 {
            -200
        } else {
            -(64 * l as i64 + 40)
        };
        // `R` at its two ends and at the exponentials themselves.
        let mut sides: [Vec<([f64; 4], i32)>; 3] = Default::default();
        for &j in &others {
            let (value, reach) = term(d[j], level, floor);
            let [low, high, middle] = &mut sides;
            for terms in [&mut *low, &mut *high, &mut *middle] {
                push(terms, &value, 1.0, 0);
            }
            if let Some(reach) = reach {
                push(low, &value, -1.0, reach);
                push(high, &value, 1.0, reach);
            }
        }
        let reach = 96 - 64 * l as i64;
        let [low, high, middle] = sides.map(|terms| {
            let (_, limbs, least) = Total::of_scaled(&terms).difference();
            log1p_wide_any(&Wide::cut(limbs, i64::from(least), l + 1), l)
        });
        let value = |log: &Wide, side: f64| {
            let mut terms: Vec<_> = (log.parts(1.0, 0))
                .chain(log.parts(side, reach).filter(|_| side != 0.0))
                .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
                .collect();
            terms.push(([m, 1.0, 1.0, 1.0], 0));
            width.round(Total::of_scaled(&terms), one.clone())
        };
        if level == LIMBS.len() {
            return value(&middle, 0.0);
        }
        let below = value(&low, -1.0);
        if below.to_bits() == value(&high, 1.0).to_bits() {
            return below;
        }
    }
    unreachable!("the last level returns")
}

/// `softmax`'s gradient in its input `z`, against the incoming gradient `g`,
/// into `out`, along an axis of `n` entries with `after` past it in each
/// block: the value of `T` nearest each, wherever 65 limbs of a slice's
/// exponentials settle which that is, as they have for every input tried,
/// and always where they are exact. A slice with a NaN has NaN gradients; one
/// whose largest entry is infinite takes `softmax`'s limits there, and an
/// infinite incoming gradient the limit of `J^T g`. Where `J^T g` is an exact
/// zero it is `+0`, but where each of its products is a zero: then `-0` where
/// all of them are. With `masked`, which says of a position whether it is
/// left out, each slice is the softmax of the rest, and a position left out
/// has a gradient of `+0`.
pub(crate) fn softmax_slopes<T: Element + Output>(
    z: &[T],
    g: &[T],
    out: &mut [T],
    (n, after): (usize, usize),
    shifted: Shifted<T>,
    masked: Option<&(dyn Fn(usize) -> bool + Sync)>,
    log: bool,
) {
    each_slice(z, g, out, (n, after), masked, 0.0, &|z, g, out, scratch| {
        slice_slopes(z, g, out, scratch, shifted, log)
    });
}

/// `softmax`, or with `log` `log_softmax`, of `z` into `out`, along an axis
/// of `n` entries with `after` past it in each block: the value of `T`
/// nearest each, wherever 65 limbs of a slice's exponentials settle which
/// that is, as they have for every input tried, and always where they are
/// exact. A slice with a NaN is NaN throughout; one whose largest entry is
/// `+inf` shares all of the mass among those; an entry without a share has
/// none, `-inf` for `log`. With `masked`, which says of a position whether
/// it is left out, each slice is that of the rest, and a position left out
/// has none.
pub(crate) fn softmax_values<T: Element + Output>(
    z: &[T],
    out: &mut [T],
    (n, after): (usize, usize),
    shifted: Shifted<T>,
    masked: Option<&(dyn Fn(usize) -> bool + Sync)>,
    log: bool,
) {
    let none = if log { f64::NEG_INFINITY } else { 0.0 };
    each_slice(
        z,
        &[],
        out,
        (n, after),
        masked,
        none,
        &|z, _, out, scratch| value_slices(z, out, scratch, shifted, log),
    );
}

/// One slice of `softmax` or `log_softmax`, as [`softmax_values`] takes it.
pub(crate) fn softmax_row_values<T: Element + Output>(
    z: &[T],
    out: &mut [T],
    shifted: Shifted<T>,
    log: bool,
) {
    value_slices(z, out, &mut Scratch::default(), shifted, log);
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
    shifted: Shifted<T>,
    log: bool,
) {
    if z.is_empty() {
        return;
    }
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    if fma && !T::PLAIN {
        // SAFETY: where `fma` the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        #[allow(unused_unsafe)]
        unsafe {
            slice_fma(z, g, out, scratch, shifted, log)
        };
    } else if log {
        log_slice::<T, false>(z, g, out, scratch, shifted);
    } else {
        slice::<T, false>(z, g, out, scratch, shifted);
    }
}

/// [`slice`] or [`log_slice`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn slice_fma<T: Element + Output>(
    z: &[T],
    g: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    shifted: Shifted<T>,
    log: bool,
) {
    if log {
        log_slice::<T, true>(z, g, out, scratch, shifted);
    } else {
        slice::<T, true>(z, g, out, scratch, shifted);
    }
}

/// One slice's values: see [`softmax_values`].
fn value_slices<T: Element + Output>(
    z: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    shifted: Shifted<T>,
    log: bool,
) {
    if z.is_empty() {
        return;
    }
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    if fma && !T::PLAIN {
        // SAFETY: where `fma` the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        #[allow(unused_unsafe)]
        unsafe {
            value_fma(z, out, scratch, shifted, log)
        };
    } else {
        value_slice::<T, false>(z, out, scratch, shifted, log);
    }
}

/// [`value_slice`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn value_fma<T: Element + Output>(
    z: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    shifted: Shifted<T>,
    log: bool,
) {
    value_slice::<T, true>(z, out, scratch, shifted, log);
}

/// One slice's `softmax`, or with `log` its `log_softmax`: `p_c = e_c / S`
/// and `log p_c = d_c - log1p(R)`, for `d_c = z_c - m`, `e_c = e^d_c`, `S`
/// their sum and `R` that of all but the first of the largest. The exact
/// ones first: none for an entry without a share, all of it for one with
/// all of the share, `1 / k` for `k` equal ones. Float32 then tries plain
/// float64, `log1p(R)` within 2^-46 of itself and what the floor at `e^-700`
/// adds, `d_c` exactly beside it, and `p_c` within 2^-46; then pairs, within
/// 2^-95; and whole numbers for the rest, at either end of what the
/// exponentials may lack.
#[inline(always)]
fn value_slice<T: Element + Output, const FMA: bool>(
    z: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    shifted: Shifted<T>,
    log: bool,
) {
    let n = z.len();
    let Scratch {
        d,
        g: zeros,
        plain,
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
    kept.extend((0..n).filter(|&c| d[c].0 != f64::NEG_INFINITY));
    let shared = kept.len();
    let none = T::narrow(if log { f64::NEG_INFINITY } else { 0.0 });
    for (cell, &(high, _)) in out.iter_mut().zip(d.iter()) {
        if high == f64::NEG_INFINITY {
            *cell = none;
        }
    }
    if shared < 2 {
        if let Some(&c) = kept.first() {
            out[c] = T::narrow(if log { 0.0 } else { 1.0 });
        }
        return;
    }
    // The first of the largest, whose exponential is one and stays out of `R`.
    let top = kept.iter().copied().find(|&c| d[c].0 == 0.0);
    let even = kept.iter().all(|&c| d[c].0 == 0.0);
    if even && !log {
        let share = T::narrow(quotient(
            &[([1.0, 1.0, 1.0, 1.0], 0)],
            &[([shared as f64, 1.0, 1.0, 1.0], 0)],
            1.0,
            super::divergence::rounding::<T>(),
        ));
        for &c in kept.iter() {
            out[c] = share;
        }
        return;
    }
    pending.clear();
    pending.extend_from_slice(kept);
    if T::PLAIN && m.is_finite() {
        plain.clear();
        plain.resize(n, 0.0);
        shifted(z, T::narrow(m), plain);
        for (value, &(_, low)) in plain.iter_mut().zip(d.iter()) {
            *value *= 1.0 + low;
        }
        let floor = 2f64.powi(-1009);
        let floored = |c: usize| d[c].0 < -700.0;
        let excess = kept.iter().filter(|&&c| floored(c)).count() as f64 * floor;
        if log {
            let lead = top.map_or(0.0, |c| std::mem::take(&mut plain[c]));
            let offset = carried(plain).ln_1p();
            if let Some(c) = top {
                plain[c] = lead;
            }
            pending.retain(|&c| {
                // `d_c - log1p(R)` as a two-sum's pair, all but `log1p(R)`
                // exact; and where `d_c` is itself a halfway point, the
                // logarithm of more than one just past it.
                let (high, low) = d[c];
                let (sum, first) = two_sum(high, -offset);
                let (value, second) = two_sum(sum, low);
                let bound = 2f64.powi(-46) * offset + excess + 2f64.powi(-104) * value.abs();
                let reach = offset * (1.0 + 2f64.powi(-46)) + excess;
                settle::<T>(value, first + second, bound)
                    .or_else(|| T::beside_halfway(high, low, reach, false))
                    .map(|value| out[c] = value)
                    .is_none()
            });
        } else {
            let reciprocal = 1.0 / carried(plain);
            pending.retain(|&c| {
                // Floored, `p_c` is below `e^-700`: a zero of float32.
                if floored(c) && T::narrow(floor).widen() == 0.0 {
                    out[c] = T::narrow(0.0);
                    return false;
                }
                let share = plain[c] * reciprocal;
                let bound = share * (2f64.powi(-46) + excess) + power_of_two(-1070);
                settle::<T>(share, 0.0, bound)
                    .map(|value| out[c] = value)
                    .is_none()
            });
        }
        if pending.is_empty() {
            return;
        }
    }
    // The exponentials as pairs; one past `FAR` is left out of the sums,
    // which it moves by less than `2^-864` of a total of at least one.
    let near = |(high, _): (f64, f64)| high >= FAR;
    let argument = |pair: (f64, f64)| {
        if near(pair) {
            Pair(pair.0, pair.1)
        } else {
            Pair(0.0, 0.0)
        }
    };
    let keep = |pair: (f64, f64), value: Pair| if near(pair) { value } else { Pair(0.0, 0.0) };
    e.clear();
    e.resize(n, Pair(0.0, 0.0));
    if even {
        for &c in kept.iter() {
            e[c] = Pair(1.0, 0.0);
        }
    } else {
        for (block, cells) in d.chunks(WIDTH).zip(e.chunks_mut(WIDTH)) {
            if FMA && !T::PLAIN && block.len() == WIDTH {
                let values = exp_lanes::<FMA>(Pairs::of(|lane| argument(block[lane])));
                for (lane, cell) in cells.iter_mut().enumerate() {
                    *cell = keep(block[lane], values.lane(lane));
                }
            } else {
                for (cell, &pair) in cells.iter_mut().zip(block) {
                    *cell = keep(pair, exp_pair::<FMA>(argument(pair)));
                }
            }
        }
    }
    let far = kept.iter().filter(|&&c| !near(d[c])).count();
    let relative = 2f64.powi(-95) + n as f64 * 2f64.powi(-103);
    let reach = far as f64 * 2f64.powi(-864);
    if log {
        // `log1p(R)` within 2^-95 of itself and what the far terms add; a
        // difference past float64's range in whole numbers.
        let mut rest = Pair(0.0, 0.0);
        for (j, &term) in e.iter().enumerate() {
            if Some(j) != top {
                rest = rest.add(term);
            }
        }
        if let Some(t) = top.filter(|_| far > 0 && rest.0 < 2f64.powi(-700)) {
            // The largest entry's `-log1p(R)` is `-R` to within `R^2`, at
            // `2^SCALE` times itself with every term.
            let (scaled, slack) = scaled_rest(d, top);
            let total = super::Carried {
                sum: -scaled.0,
                error: -scaled.1,
                slack: slack + scaled.0 * 2f64.powi(-699),
            };
            let one = super::Carried {
                sum: 1.0,
                error: 0.0,
                slack: 0.0,
            };
            // Every other term below `2^-1800`, their sum above nothing.
            let value = if scaled.0 == 0.0 {
                Some(T::narrow(-0.0))
            } else {
                super::quotient_at::<T>(total, one, SCALE)
            };
            if let Some(value) = value {
                out[t] = value;
                pending.retain(|&c| c != t);
            }
        }
        let offset = crate::ops::arithmetic::extended::ln_1p_pair::<FMA>(rest);
        let slack = rest.0 * relative + reach + offset.0 * 2f64.powi(-95);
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
                Width::of::<T>(),
                &|j| z[j].wide(),
                d,
                m,
                top,
                kept,
                pending,
                (-1.0, 1.0, 0.0),
                &mut |c, v| out[c] = T::narrow(v),
            );
        }
        return;
    }
    let reciprocal = Pair(1.0, 0.0).div::<FMA>(pair_sum(e));
    pending.retain(|&c| {
        // `e_c` as a pair and a power of two: below `FAR` scaled, and past
        // `BEYOND` below 2^-4297, a zero of either type.
        let (share, own) = if near(d[c]) {
            (e[c], 0)
        } else if d[c].0 >= BEYOND {
            let (value, power) = scaled_exp((-d[c].0, -d[c].1));
            (value, -power)
        } else {
            out[c] = T::narrow(0.0);
            return false;
        };
        let p = share.mul::<FMA>(reciprocal);
        let bound = p.0.abs() * (3.0 * relative + reach);
        finish::<T>(p, bound, own)
            .map(|value| out[c] = value)
            .is_none()
    });
    if !pending.is_empty() {
        zeros.clear();
        zeros.resize(n, 0.0);
        let one = Total::of_wide(std::iter::once(1.0)).unwrap_or_else(|_| unreachable!());
        exact_dense_logits(
            Width::of::<T>(),
            d,
            zeros,
            kept,
            pending,
            &one,
            (1.0, 1.0),
            &mut |c, v| out[c] = T::narrow(v),
        );
    }
}

/// One slice's gradient: see [`softmax_slopes`].
#[inline(always)]
fn slice<T: Element + Output, const FMA: bool>(
    z: &[T],
    incoming: &[T],
    out: &mut [T],
    scratch: &mut Scratch,
    shifted: Shifted<T>,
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
    let top = T::narrow(m);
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
    if T::PLAIN {
        // For float32, plain float64 first: the exponentials of the
        // differences rounded, vectorized and within an ulp or two, each
        // difference's trailing part put back to first order, and their sums
        // carried; `g` less a rough `D`, so that `g_c - D` is the difference
        // of two small numbers, with a bound of 2^-46. The exponentials are
        // floored at `e^-700`, whose excess, at most `e^-700` a term, is in
        // the bound, and a floored entry's own gradient is below
        // `e^-700 |g_c - D|`, a zero of float32 signed as it is. An entry
        // without a share has a term of zero.
        plain.clear();
        plain.resize(n, 0.0);
        if m.is_finite() {
            shifted(z, top, plain);
            for (value, &(_, low)) in plain.iter_mut().zip(d.iter()) {
                *value *= 1.0 + low;
            }
        } else {
            for (value, &(high, _)) in plain.iter_mut().zip(d.iter()) {
                *value = if high == 0.0 { 1.0 } else { 0.0 };
            }
        }
        let floored = d
            .iter()
            .filter(|&&(high, _)| high < -700.0 && high != f64::NEG_INFINITY)
            .count();
        let excess = floored as f64 * 2f64.powi(-1009);
        let total = carried(plain);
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
        let shift = carried(terms) * inverse;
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
            if high < -700.0 {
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
    // The exponentials as pairs, side by side for float64 with fused
    // multiply-adds; one past `FAR` is left out of the sums, which it moves by
    // less than `2^-865` of a total of at least one.
    let near = |(high, _): (f64, f64)| high >= FAR;
    let argument = |pair: (f64, f64)| {
        if near(pair) {
            Pair(pair.0, pair.1)
        } else {
            Pair(0.0, 0.0)
        }
    };
    let kept = |pair: (f64, f64), value: Pair| if near(pair) { value } else { Pair(0.0, 0.0) };
    e.clear();
    e.resize(n, Pair(0.0, 0.0));
    for (block, cells) in d.chunks(WIDTH).zip(e.chunks_mut(WIDTH)) {
        if FMA && !T::PLAIN && block.len() == WIDTH {
            let values = exp_lanes::<FMA>(Pairs::of(|lane| argument(block[lane])));
            for (lane, cell) in cells.iter_mut().enumerate() {
                *cell = kept(block[lane], values.lane(lane));
            }
        } else {
            for (cell, &pair) in cells.iter_mut().zip(block) {
                *cell = kept(pair, exp_pair::<FMA>(argument(pair)));
            }
        }
    }
    let far = d
        .iter()
        .filter(|&&(high, _)| high < FAR && high != f64::NEG_INFINITY)
        .count();
    // The gradients scaled so that the largest with a share is near one: past
    // float64's range the sums could overflow, and far below it lose digits.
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
    // `2^-power` as two powers of one direction, each a normal float, so that
    // a product with both is exact wherever it stays normal.
    let step = (-power).clamp(-1000, 1000);
    let [first, second] = [step, -power - step].map(|p| f64::from_bits(((p + 1023) as u64) << 52));
    plain.clear();
    plain.extend(d.iter().zip(g.iter()).map(|(&(high, _), &w)| {
        if high == f64::NEG_INFINITY {
            0.0
        } else {
            w * first * second
        }
    }));
    let total = pair_sum(e);
    let rough: f64 = e
        .iter()
        .zip(plain.iter())
        .map(|(term, &w)| term.0 * w)
        .sum();
    let reference = rough / total.0;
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
    let reciprocal = Pair(1.0, 0.0).div::<FMA>(total);
    let shift = sum.mul::<FMA>(reciprocal);
    // The pairs' and the sums' roundings, what the far terms add, and what
    // the scaled gradients' products may lose below float64's range.
    let relative = 2f64.powi(-95) + n as f64 * 2f64.powi(-103);
    let reach = far as f64 * 2f64.powi(-864);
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
        // `e_c` as a pair and a power of two: below `FAR` scaled, and past
        // `BEYOND` below 2^-4297.
        let (share, own) = if near(d[c]) {
            (e[c], 0)
        } else if d[c].0 >= BEYOND {
            let (value, power) = scaled_exp((-d[c].0, -d[c].1));
            (value, -power)
        } else {
            (Pair(0.0, 0.0), 0)
        };
        if share.0 != 0.0 {
            let p = share.mul::<FMA>(reciprocal);
            let w = p.mul::<FMA>(q);
            let bound = p.0.abs() * slack * 1.01 + w.0.abs() * (3.0 * relative + reach);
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
            .then(|| anchored_top::<T>(d, c, plain, (reciprocal, relative + reach), power))
            .flatten()
        {
            out[c] = value;
            continue;
        }
        cold.push(c);
    }
    if !cold.is_empty() {
        let kept: Vec<usize> = (0..n).filter(|&j| shares(j)).collect();
        exact_slice(
            Width::of::<T>(),
            &|j| z[j].wide(),
            d,
            g,
            &kept,
            cold,
            &mut |c, v| out[c] = T::narrow(v),
        );
    }
}

/// The sum of `terms`, each addition's error carried, in four chains that
/// do not wait on one another.
#[inline(always)]
fn carried(terms: &[f64]) -> f64 {
    let (sum, error) = carried_pair(terms);
    sum + error
}

/// [`carried`] as a two-sum's pair: within `n 2^-105` times the sum of the
/// terms' magnitudes of their exact sum.
#[inline(always)]
fn carried_pair(terms: &[f64]) -> (f64, f64) {
    let (mut sums, mut errors) = ([0.0; 4], [0.0; 4]);
    let (blocks, rest) = terms.as_chunks::<4>();
    for block in blocks {
        for lane in 0..4 {
            let (next, rounding) = two_sum(sums[lane], block[lane]);
            (sums[lane], errors[lane]) = (next, errors[lane] + rounding);
        }
    }
    for (lane, &term) in rest.iter().enumerate() {
        let (next, rounding) = two_sum(sums[lane], term);
        (sums[lane], errors[lane]) = (next, errors[lane] + rounding);
    }
    let (mut total, mut error) = (0.0, errors.iter().sum::<f64>());
    for value in sums {
        let (sum, rounding) = two_sum(total, value);
        (total, error) = (sum, error + rounding);
    }
    two_sum(total, error)
}

/// The sum of the pairs `terms`, in four chains.
#[inline(always)]
pub(super) fn pair_sum(terms: &[Pair]) -> Pair {
    let mut chains = [Pair(0.0, 0.0); 4];
    let (blocks, rest) = terms.as_chunks::<4>();
    for block in blocks {
        for lane in 0..4 {
            chains[lane] = chains[lane].add(block[lane]);
        }
    }
    for (lane, &term) in rest.iter().enumerate() {
        chains[lane] = chains[lane].add(term);
    }
    chains[0].add(chains[1]).add(chains[2].add(chains[3]))
}

/// `x 2^power`, exactly while it stays normal.
#[inline(always)]
pub(super) fn scaled(mut x: f64, mut power: i32) -> f64 {
    while power != 0 {
        let step = power.clamp(-1000, 1000);
        // `2^step` from its bits.
        x *= f64::from_bits(((step + 1023) as u64) << 52);
        power -= step;
    }
    x
}

/// The value nearest every number within `bound` of `value + rest`, a
/// two-sum's pair, where that is one value -- of one sign, where it is a
/// zero -- and where `value` is itself a halfway point, on `rest`'s side.
#[inline(always)]
fn settle<T: Output>(value: f64, rest: f64, bound: f64) -> Option<T> {
    let (narrow, clear) = T::settle_lanes(value, rest, bound);
    (clear && (narrow.widen() != 0.0 || value.abs() > bound + rest.abs()))
        .then_some(narrow)
        .or_else(|| T::past_halfway(value, rest, bound))
}

/// `w 2^power`, a gradient within `bound 2^power` of `w`, rounded to `T`
/// where the bound settles it and the value lies well inside float64's
/// range, where the scaling is exact but for the trailing part's last bits.
#[inline(always)]
pub(super) fn finish<T: Output>(w: Pair, bound: f64, power: i32) -> Option<T> {
    let (value, rest, reach) = if (-1022..=1023).contains(&power) {
        let factor = f64::from_bits(((power + 1023) as u64) << 52);
        (w.0 * factor, w.1 * factor, bound * factor)
    } else {
        (scaled(w.0, power), scaled(w.1, power), scaled(bound, power))
    };
    if !in_range(value) {
        return beneath::<T>(w, bound, power);
    }
    let reach = reach * (1.0 + 2f64.powi(-50)) + power_of_two(-1073);
    let (value, rest) = two_sum(value, rest);
    settle::<T>(value, rest, reach)
}

/// [`finish`] for a value below float64's ordinary range, signed as the
/// bound says: at `2^SCALE` times itself, where that brings it into range,
/// and a zero of its sign below `2^-2000` of it.
#[cold]
#[inline(never)]
fn beneath<T: Output>(w: Pair, bound: f64, power: i32) -> Option<T> {
    let total = super::Carried {
        sum: w.0,
        error: w.1,
        slack: bound,
    };
    beneath_total::<T>(total, power)
}

/// The value of `T` nearest `total 2^power`, signed as its bound says: at
/// `2^SCALE` times itself, where that brings it into float64's ordinary
/// range, a zero of its sign where that still leaves it below `2^-100`, and
/// an infinity of its sign where the total is past the largest float.
pub(super) fn beneath_total<T: Output>(total: super::Carried, power: i32) -> Option<T> {
    let shift = power + SCALE;
    let (high, low) = two_sum(total.sum, total.error);
    let signed = high.abs() > 1.01 * total.slack + low.abs();
    // Where it lands: within float64's range at that scale, or so far below
    // it that it is a zero, or eight powers of two past the largest float
    // without it, against the seven the bound may take.
    let place = high.abs().log2() + f64::from(shift);
    if signed && place > f64::from(SCALE + 1032) {
        return Some(T::narrow(f64::INFINITY.copysign(high)));
    }
    if !signed || high.abs() > 2f64.powi(900) || place > 900.0 {
        return None;
    }
    if place < -100.0 {
        return Some(T::narrow(0.0 * high));
    }
    let moved = super::Carried {
        sum: scaled(total.sum, shift),
        error: scaled(total.error, shift),
        slack: scaled(total.slack, shift) * (1.0 + 2f64.powi(-50)) + power_of_two(-1070),
    };
    let one = super::Carried {
        sum: 1.0,
        error: 0.0,
        slack: 0.0,
    };
    super::quotient_at::<T>(moved, one, SCALE)
}

/// The slope in `softmax`'s gradient of an entry with all of the largest's
/// share, `e_c = 1`: `Σ_j e_j (g_c - g_j) / S^2` over the others, `w` the
/// gradients at `2^-power` times themselves, where the others may all lie
/// past `FAR`. Each other's exponential is taken as `e^{d*}` times
/// `e^{d_j - d*}`, `d*` the largest of their differences, so that their
/// weights stay as they are however far below the largest they lie; one
/// still past `FAR` below `2^-864` of the sum's largest term. The slope is
/// settled at `e^{d*}`'s power and the gradients' own; None where the sum's
/// sign is not certain.
#[cold]
#[inline(never)]
fn anchored_top<T: Output>(
    d: &[(f64, f64)],
    c: usize,
    w: &[f64],
    (reciprocal, relative): (Pair, f64),
    power: i32,
) -> Option<T> {
    let finite = |j: usize| j != c && d[j].0 != f64::NEG_INFINITY;
    let anchor = (0..d.len()).filter(|&j| finite(j)).map(|j| d[j]).fold(
        None,
        |best: Option<(f64, f64)>, pair| match best {
            Some(top) if top.0 > pair.0 || (top.0 == pair.0 && top.1 >= pair.1) => Some(top),
            _ => Some(pair),
        },
    )?;
    if anchor.0 <= f64::MIN {
        return None;
    }
    let (mut sum, mut far, mut widest) = (super::Carried::default(), 0usize, 0.0f64);
    for j in (0..d.len()).filter(|&j| finite(j)) {
        let (high, low) = two_sum(w[c], -w[j]);
        widest = widest.max(high.abs());
        let x = Pair(d[j].0, d[j].1).add(Pair(-anchor.0, -anchor.1));
        if d[j].0 <= f64::MIN || x.0 < FAR {
            far += 1;
            continue;
        }
        let e = exp_pair_any_cpu(x);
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
    sum.slack += far as f64 * 2f64.powi(-864) * widest;
    let (pair, shift) = scaled_exp((-anchor.0, -anchor.1));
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

/// Each difference `z - m` exactly, as a pair, into `d`: as `softmax` takes
/// them, the `+inf`s alone have a share where the largest is one, and none
/// in a slice of `-inf`, whose differences are `-inf`; a finite entry's past
/// float64's range lies below every other.
#[inline(always)]
fn differences<T: Element>(z: &[T], m: f64, d: &mut Vec<(f64, f64)>) {
    d.clear();
    if m == f64::INFINITY {
        d.extend(z.iter().map(|v| {
            if v.wide() == m {
                (0.0, 0.0)
            } else {
                (f64::NEG_INFINITY, 0.0)
            }
        }));
    } else {
        d.extend(z.iter().map(|v| {
            let x = v.wide();
            let (high, low) = two_sum(x, -m);
            if x == f64::NEG_INFINITY {
                (x, 0.0)
            } else if high.is_finite() {
                (high, low)
            } else {
                (f64::MIN, 0.0)
            }
        }));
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
    shifted: Shifted<T>,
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
    let step = (-power).clamp(-1000, 1000);
    let [first, second] = [step, -power - step].map(|p| f64::from_bits(((p + 1023) as u64) << 52));
    terms.clear();
    terms.extend(g.iter().map(|&w| w * first * second));
    let (high, low) = carried_pair(terms);
    let slack = n as f64
        * (2f64.powi(-103) * terms.iter().map(|w| w.abs()).sum::<f64>() + power_of_two(-1070));
    let exactly = || Total::of_wide(g.iter().copied()).unwrap_or_else(|_| unreachable!());
    let known = (high.abs() <= 2.0 * slack).then(exactly);
    let whole = match &known {
        Some(total) => sign(total),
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
            out[c] = match sign(&numerator) {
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
    // An exponential below 2^-4297 moves a gradient by less than 2^-3271:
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
    if T::PLAIN {
        // For float32, plain float64 first, as `softmax`'s gradient takes it:
        // `p_c G` within 2^-46 of itself, and the difference rounded once in
        // float64. A floored entry's `p_c G` is below `e^-700 |G|`, far below
        // half an ulp of a float32 `g_c`.
        plain.clear();
        plain.resize(n, 0.0);
        if m.is_finite() {
            shifted(z, T::narrow(m), plain);
            for (value, &(_, low)) in plain.iter_mut().zip(d.iter()) {
                *value *= 1.0 + low;
            }
        }
        let floored = d
            .iter()
            .filter(|&&(high, _)| high < -700.0 && high != f64::NEG_INFINITY)
            .count();
        let excess = floored as f64 * 2f64.powi(-1009);
        let inverse = 1.0 / carried(plain);
        let (sum, off) = (scaled(high + low, power), scaled(slack, power));
        for &c in kept.iter() {
            if d[c].0 < -700.0 {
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
    let near = |(high, _): (f64, f64)| high >= FAR;
    let argument = |pair: (f64, f64)| {
        if near(pair) {
            Pair(pair.0, pair.1)
        } else {
            Pair(0.0, 0.0)
        }
    };
    let keep = |pair: (f64, f64), value: Pair| if near(pair) { value } else { Pair(0.0, 0.0) };
    e.clear();
    e.resize(n, Pair(0.0, 0.0));
    for (block, cells) in d.chunks(WIDTH).zip(e.chunks_mut(WIDTH)) {
        if FMA && !T::PLAIN && block.len() == WIDTH {
            let values = exp_lanes::<FMA>(Pairs::of(|lane| argument(block[lane])));
            for (lane, cell) in cells.iter_mut().enumerate() {
                *cell = keep(block[lane], values.lane(lane));
            }
        } else {
            for (cell, &pair) in cells.iter_mut().zip(block) {
                *cell = keep(pair, exp_pair::<FMA>(argument(pair)));
            }
        }
    }
    let far = d
        .iter()
        .filter(|&&(high, _)| high < FAR && high != f64::NEG_INFINITY)
        .count();
    let sum = Pair(high, low);
    let reciprocal = Pair(1.0, 0.0).div::<FMA>(pair_sum(e));
    let relative = 2f64.powi(-95) + n as f64 * 2f64.powi(-103);
    let reach = far as f64 * 2f64.powi(-864);
    let least = if T::PLAIN { -151.0 } else { -1076.0 };
    cold.clear();
    for &c in pending.iter() {
        if past(c) {
            out[c] = settled_past(c);
            continue;
        }
        let (share, own) = if near(d[c]) {
            (e[c], 0)
        } else {
            let (value, power) = scaled_exp((-d[c].0, -d[c].1));
            (value, -power)
        };
        let p = share.mul::<FMA>(reciprocal);
        let q = p.mul::<FMA>(sum);
        let mine = terms[c];
        if mine == 0.0 && own != 0 {
            // `-p_c G` alone, settled at its own power, where scaled first it
            // may fall below the subnormals and lose its sign.
            let bound =
                q.0.abs() * (3.0 * relative + reach + 2f64.powi(-104)) + 1.01 * p.0.abs() * slack;
            if let Some(value) = finish::<T>(q.neg(), bound, power + own) {
                out[c] = value;
                continue;
            }
        }
        let q = Pair(scaled(q.0, own), scaled(q.1, own));
        let w = Pair(mine, 0.0).add(q.neg());
        let bound = q.0.abs() * (3.0 * relative + reach)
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
            .then(|| scaled_log_top::<T>(d, c, terms, (reciprocal, relative + reach), power, plain))
            .flatten()
        {
            out[c] = value;
            continue;
        }
        cold.push(c);
    }
    if !cold.is_empty() {
        exact_log_slice(
            Width::of::<T>(),
            d,
            g,
            kept,
            cold,
            &known.unwrap_or_else(exactly),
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
    let (sum, slack) = scaled_rest(d, Some(c));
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

/// The `log_softmax` gradients `pending` of a slice in whole numbers, as
/// [`exact_slice`] takes softmax's: at each level the exponentials with
/// what each may lack, `S` at either end of that, and then the quotient
/// `(g_c S - e_c G) / S` at the two corners of `R = S - e_c` and `e_c` that
/// bound it, `G` the sum of `g` exactly. It grows with `R` and falls with
/// `e_c` where `G` is above zero, and the other way where it is below.
#[cold]
#[inline(never)]
fn exact_log_slice(
    width: Width,
    d: &[(f64, f64)],
    g: &[f64],
    kept: &[usize],
    pending: &[usize],
    total: &Total,
    out: &mut dyn FnMut(usize, f64),
) {
    let mut pending = pending.to_vec();
    for level in 0..=LIMBS.len() {
        let floor = if level == 0 {
            -200
        } else {
            -(64 * LIMBS[level - 1] as i64 + 40)
        };
        let terms: Vec<_> = kept.iter().map(|&j| term(d[j], level, floor)).collect();
        let mut parts: [Vec<([f64; 4], i32)>; 3] = Default::default();
        for (value, reach) in &terms {
            let [center, low, high] = &mut parts;
            push(center, value, 1.0, 0);
            if let Some(reach) = *reach {
                push(low, value, -1.0, reach);
                push(high, value, 1.0, reach);
            }
        }
        let [center, mut low, mut high] = parts;
        low.extend_from_slice(&center);
        high.extend_from_slice(&center);
        let [center, low, high] =
            [center, low, high].map(|terms| Total::of_scaled(&terms).pieces());
        let last = level == LIMBS.len();
        pending.retain(|&c| {
            let (own, reach) = match kept.binary_search(&c) {
                Ok(index) if d[c].0 >= floor as f64 * LN_2.0 - 2.0 => terms[index].clone(),
                _ => term(d[c], level, -4296),
            };
            let [e_low, e_high, e_mid] =
                [Some(-1.0), Some(1.0), None].map(|side| widened(&own, side.zip(reach)).pieces());
            // `(g_c S - e G) / S` at `S = R + e`, from `S`'s end and the
            // `e_c` that went into it, and the `e` of the corner.
            let corner = |s: &[(f64, i32)], taken: &[(f64, i32)], e: &[(f64, i32)]| {
                let mut terms: Vec<_> = s
                    .iter()
                    .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place))
                    .collect();
                terms.extend(
                    taken
                        .iter()
                        .map(|&(part, place)| ([-part, 1.0, 1.0, 1.0], place)),
                );
                terms.extend(
                    e.iter()
                        .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place)),
                );
                let divisor = Total::of_scaled(&terms);
                let e_total = Total::of_scaled(
                    &e.iter()
                        .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place))
                        .collect::<Vec<_>>(),
                );
                let mut numerator: Vec<_> = divisor
                    .pieces()
                    .into_iter()
                    .map(|(part, place)| ([part, g[c], 1.0, 1.0], place))
                    .collect();
                numerator.extend(
                    times(e_total, total.clone())
                        .pieces()
                        .into_iter()
                        .map(|(part, place)| ([-part, 1.0, 1.0, 1.0], place)),
                );
                width.round(Total::of_scaled(&numerator), divisor)
            };
            // The corners `(R_lo, e_hi)` and `(R_hi, e_lo)`, between which
            // it lies whichever sign `G` has.
            let ends = [
                corner(&low, &e_low, &e_high),
                corner(&high, &e_high, &e_low),
            ];
            if ends[0].to_bits() == ends[1].to_bits() {
                out(c, ends[0]);
                return false;
            }
            if last {
                out(c, corner(&center, &e_mid, &e_mid));
                return false;
            }
            true
        });
        if pending.is_empty() {
            return;
        }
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_entropy_slopes<T: Element + Output>(
    logits: &[T],
    targets: &[T],
    classes: usize,
    upstream: &[f64],
    count: f64,
    shifted: Shifted<T>,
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
                dense_slopes((z, t, g, count, shifted, 0.0), &mut scratch, [gz, gt]);
                continue;
            }
            // Smoothed, the logits' slopes `(A p_c - τ_c) g / count` as those
            // of class indices are (see `scored_slopes`), and the targets'
            // `(1 - ε) (log S - d_c) g / count`.
            if let Some(gz) = gz {
                super::entropy::scored_slopes(z, t, epsilon, (g, count), gz);
            }
            if gt.is_some() {
                dense_slopes((z, t, g, count, shifted, epsilon), &mut scratch, [None, gt]);
            }
        }
    });
    outs
}

/// A dense row: its logits and targets, its incoming gradient, the count,
/// [`Shifted`], and the label smoothing `ε`, which scales the targets'
/// slopes by `1 - ε`.
type Dense<'a, T> = (&'a [T], &'a [T], f64, f64, Shifted<T>, f64);

/// One row's gradients: see [`dense_entropy_slopes`]. Where `g` is a zero,
/// an infinity or NaN, the row's slopes themselves, rounded once, give each
/// gradient's sign, and an exact zero slope `+0` times `g`.
fn dense_slopes<T: Element + Output>(
    (z, t, g, count, shifted, epsilon): Dense<'_, T>,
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
        shifted,
        epsilon,
    );
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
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
                sign(&Total::of_scaled(&terms)).is_none() && (even || t[c].wide() == 0.0)
            } else {
                false
            };
            let value = if slope.is_nan() || slope.is_infinite() {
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
    (z, t, g, count, shifted, epsilon): Dense<'_, T>,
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
        if sign(&numerator).is_none() {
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
        super::entropy::carried::<T, FMA>(Pair(-w, 0.0), 0.0, g, (count, inverse))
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
            let none = carried(targets).abs() <= n as f64 * 2f64.powi(-104) * size
                && Total::of_wide(targets.iter().copied())
                    .is_ok_and(|total| sign(&total).is_none());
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
    if T::PLAIN && m.is_finite() {
        // For float32, plain float64 first, as softmax's gradient takes it:
        // the exponentials of the differences within an ulp or two, each
        // difference's trailing part put back to first order, floored at
        // `e^-700`, so that a term is at most that much too large, and their
        // sums carried; each gradient within 2^-46 of the terms that make it
        // and of what the floor may add.
        plain.clear();
        plain.resize(n, 0.0);
        shifted(z, T::narrow(m), plain);
        for (value, &(_, low)) in plain.iter_mut().zip(d.iter()) {
            *value *= 1.0 + low;
        }
        let floor = 2f64.powi(-1009);
        let floored = |c: usize| d[c].0 < -700.0;
        let excess = kept.iter().filter(|&&c| floored(c)).count() as f64 * floor;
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
            let lead = top.map_or(0.0, |c| std::mem::take(&mut plain[c]));
            let log = carried(plain).ln_1p();
            if let Some(c) = top {
                plain[c] = lead;
            }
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
            let whole = carried(targets);
            let size = targets.iter().map(|w| w.abs()).sum::<f64>();
            let reciprocal = 1.0 / carried(plain);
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
                let own = if floored(c) {
                    floor
                } else {
                    power_of_two(-1074)
                };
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
    // The exponentials as pairs, and the sums both gradients take of them.
    let near = |(high, _): (f64, f64)| high >= FAR;
    let argument = |pair: (f64, f64)| {
        if near(pair) {
            Pair(pair.0, pair.1)
        } else {
            Pair(0.0, 0.0)
        }
    };
    let keep = |pair: (f64, f64), value: Pair| if near(pair) { value } else { Pair(0.0, 0.0) };
    e.clear();
    e.resize(n, Pair(0.0, 0.0));
    if !even {
        for (block, cells) in d.chunks(WIDTH).zip(e.chunks_mut(WIDTH)) {
            if FMA && !T::PLAIN && block.len() == WIDTH {
                let values = exp_lanes::<FMA>(Pairs::of(|lane| argument(block[lane])));
                for (lane, cell) in cells.iter_mut().enumerate() {
                    *cell = keep(block[lane], values.lane(lane));
                }
            } else {
                for (cell, &pair) in cells.iter_mut().zip(block) {
                    *cell = keep(pair, exp_pair::<FMA>(argument(pair)));
                }
            }
        }
    } else {
        for &c in kept.iter() {
            e[c] = Pair(1.0, 0.0);
        }
    }
    let far = kept.iter().filter(|&&c| !near(d[c])).count();
    let relative = 2f64.powi(-95) + n as f64 * 2f64.powi(-103);
    let reach = far as f64 * 2f64.powi(-864);
    let total = pair_sum(e);
    let reciprocal = Pair(1.0, 0.0).div::<FMA>(total);
    if let Some(out) = gt.as_deref_mut()
        && !pending.is_empty()
    {
        // `-log p_c = log S - d_c`, two terms of one sign: `log1p` of the
        // others' sum, within 2^-95 of itself and what the far terms add,
        // less the exact difference; one past float64's range in whole
        // numbers.
        let mut rest = Pair(0.0, 0.0);
        for (j, &term) in e.iter().enumerate() {
            if Some(j) != top {
                rest = rest.add(term);
            }
        }
        let log = crate::ops::arithmetic::extended::ln_1p_pair::<FMA>(rest);
        let slack = rest.0 * relative + reach + log.0 * 2f64.powi(-95);
        // `log S` is above zero, the others' sum being more than nothing, and
        // at most `most`.
        let most = (log.0 + log.1 + slack) * (1.0 + 2f64.powi(-50));
        let lifted = far > 0 && rest.0 < 2f64.powi(-700);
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
                let (rest, slack) = scaled_rest(d, top);
                if rest.0 == 0.0 {
                    return (factor.0.abs() * inverse * slack < 2f64.powi(-80))
                        .then(|| T::narrow(0.0 * factor.0));
                }
                // The factor's trailing part, below 2^-52 of its lead, in the
                // bound.
                let trailing = if factor.1 == 0.0 { 0.0 } else { 2f64.powi(-51) };
                let bound =
                    slack * (1.0 + 2f64.powi(-699)) + rest.0 * (2f64.powi(-699) + trailing + stray);
                super::entropy::carried_at::<T>(rest, bound, factor.0, (count, inverse), -SCALE)
            });
            let s = log.add(Pair(-high, -low));
            let bound = slack + s.0.abs() * (2f64.powi(-104) + stray);
            let x = Pair(-high, -low);
            scaled
                .flatten()
                .or_else(|| {
                    (high != f64::MIN)
                        .then(|| {
                            super::entropy::carried_by::<T, FMA>(
                                s,
                                bound,
                                factor,
                                (count, 0.0),
                                inverse,
                            )
                        })
                        .flatten()
                })
                .or_else(|| {
                    // `-d_c` on a halfway point, which `log S` moves off.
                    (high != f64::MIN && epsilon == 0.0)
                        .then(|| super::entropy::beside_point::<T>(x, most, g, (count, inverse)))
                        .flatten()
                })
                .map(|value| out[c] = value)
                .is_none()
        });
        if !pending.is_empty() {
            exact_log_targets(
                Width::of::<T>(),
                &|j| z[j].wide(),
                d,
                m,
                top,
                kept,
                pending,
                (g, count, epsilon),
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
    let step = (-power).clamp(-1000, 1000);
    let [first, second] = [step, -power - step].map(|p| f64::from_bits(((p + 1023) as u64) << 52));
    terms.clear();
    terms.extend(targets.iter().map(|&w| w * first * second));
    let (high, low) = carried_pair(terms);
    let sum = Pair(high, low);
    let off = n as f64
        * (2f64.powi(-103) * terms.iter().map(|w| w.abs()).sum::<f64>() + power_of_two(-1070));
    let scale = scaled(g, power);
    // The largest logit, where every other target is a zero and the far
    // terms may outweigh the others' sum `R`: its slope `-t R / S` with `R` at
    // `2^SCALE` times itself, its factor `t g` as a pair -- exact from 2^-960.
    let alone = top.filter(|&top| {
        let rest = total.0 - 1.0 + total.1;
        let whole = (targets[top] * g).abs() >= 2f64.powi(-960) || targets[top] == 0.0;
        whole && far > 0 && rest < 2f64.powi(-700) && (0..n).all(|j| j == top || targets[j] == 0.0)
    });
    let factor = alone.map_or((0.0, 0.0), |top| {
        let product = targets[top] * g;
        (
            product,
            crate::ops::arithmetic::extended::error_of::<FMA>(targets[top], g, product),
        )
    });
    cold.retain(|&c| {
        // `p_c` as a pair and a power of two: below `FAR` scaled, and past
        // `BEYOND` anything below 2^-4296.
        let (share, own, below) = if near(d[c]) {
            (e[c].mul::<FMA>(reciprocal), 0, 0.0)
        } else if d[c].0 >= BEYOND {
            let (value, power) = scaled_exp((-d[c].0, -d[c].1));
            (value.mul::<FMA>(reciprocal), -power, 0.0)
        } else {
            (Pair(0.0, 0.0), 0, 2f64.powi(-4296))
        };
        let q = share.mul::<FMA>(sum);
        if targets[c] == 0.0 && below > 0.0 {
            // `T p_c` a zero signed as `T g`, where the sum leaves no doubt of
            // the sign and nothing it is times can lift it into range.
            let lifted = (high.abs() + off) * scale.abs() * inverse >= 2f64.powi(3000);
            if !lifted && high.abs() > 1.01 * off + low.abs() {
                out[c] = T::narrow(0.0 * high * scale);
                return false;
            }
        } else if targets[c] == 0.0 && own != 0 {
            // `T p_c` alone, settled at its own power.
            let bound = q.0.abs() * (3.0 * relative + reach + 2f64.powi(-104))
                + 1.01 * share.0.abs() * off
                + power_of_two(-1070);
            let value = super::entropy::carried_at::<T>(q, bound, scale, (count, inverse), own);
            if let Some(value) = value {
                out[c] = value;
                return false;
            }
        }
        let q = Pair(scaled(q.0, own), scaled(q.1, own));
        let slope = q.add(Pair(-terms[c], 0.0));
        let bound = q.0.abs() * (3.0 * relative + reach)
            + 2f64.powi(-104) * (q.0.abs() + terms[c].abs())
            + 1.01 * scaled(share.0.abs() * off, own)
            + below * (high.abs() + off)
            + power_of_two(-1070);
        (scale.abs() < 2f64.powi(990))
            .then(|| super::entropy::carried::<T, FMA>(slope, bound, scale, (count, inverse)))
            .flatten()
            .filter(|value| value.widen() != 0.0 || slope.0.abs() > bound + slope.1.abs())
            .or_else(|| {
                let shares = (reciprocal, relative + reach);
                (alone == Some(c))
                    .then(|| {
                        super::entropy::scaled_target::<T>(
                            d,
                            top,
                            shares,
                            (factor, (count, 0.0), inverse),
                        )
                    })
                    .flatten()
            })
            .map(|value| out[c] = value)
            .is_none()
    });
    if !cold.is_empty() {
        let whole = Total::of_wide(targets.iter().copied()).unwrap_or_else(|_| unreachable!());
        exact_dense_logits(
            Width::of::<T>(),
            d,
            targets,
            kept,
            cold,
            &whole,
            (g, count),
            &mut |c, v| out[c] = T::narrow(v),
        );
    }
}

/// `log(1 + rest)` to `l` limbs for a `rest` that is not negative: `log1p`
/// of it up to one, and past that of `(1 + rest) 2^-k - 1` with `k log 2`
/// added, `k` the power of two below `1 + rest`.
pub(super) fn log1p_wide_any(rest: &Wide, l: usize) -> Wide {
    if rest.top() <= 0 {
        return super::wide::log1p_wide(rest, l);
    }
    let mut whole = rest.plus(&Wide::of(1.0), false, l + 1);
    let k = whole.top() - 1;
    whole.e -= k;
    let u = whole.plus(&Wide::of(1.0), true, l + 1);
    super::wide::log1p_wide(&u, l).plus(
        &super::wide::log_2_wide(l).times(&Wide::of(k as f64), l),
        false,
        l,
    )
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
#[allow(clippy::too_many_arguments)]
fn exact_log_targets(
    width: Width,
    z: &dyn Fn(usize) -> f64,
    d: &[(f64, f64)],
    m: f64,
    top: Option<usize>,
    kept: &[usize],
    pending: &[usize],
    (g, count, epsilon): (f64, f64, f64),
    out: &mut dyn FnMut(usize, f64),
) {
    let mut pending = pending.to_vec();
    let others: Vec<usize> = kept.iter().copied().filter(|&j| Some(j) != top).collect();
    for level in 0..=LIMBS.len() {
        let l = if level == 0 { 3 } else { LIMBS[level - 1] };
        let floor = if level == 0 {
            -200
        } else {
            -(64 * l as i64 + 40)
        };
        // `S - 1` at its two ends and at the exponentials themselves.
        let mut sides: [Vec<([f64; 4], i32)>; 3] = Default::default();
        for &j in &others {
            let (value, reach) = term(d[j], level, floor);
            let [low, high, middle] = &mut sides;
            for terms in [&mut *low, &mut *high, &mut *middle] {
                push(terms, &value, 1.0, 0);
            }
            if let Some(reach) = reach {
                push(low, &value, -1.0, reach);
                push(high, &value, 1.0, reach);
            }
        }
        let reach = 96 - 64 * l as i64;
        let logs = sides.map(|terms| {
            let (_, limbs, least) = Total::of_scaled(&terms).difference();
            log1p_wide_any(&Wide::cut(limbs, i64::from(least), l + 1), l)
        });
        let last = level == LIMBS.len();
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
                width.round(
                    Total::of_scaled(&terms),
                    Total::of_scaled(&[([count, 1.0, 1.0, 1.0], 0)]),
                )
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
            if last {
                out(c, value(&logs[2], 0.0));
                return false;
            }
            true
        });
        if pending.is_empty() {
            return;
        }
    }
}

/// The logits' gradients `pending` of a dense row in whole numbers,
/// `(T p_c - t_c) g / count`: at each level `p_c` at the corners of what
/// `e_c` and the others' sum `R` may lack, `e / (e + R)`, and the gradient at
/// both, between which the exact one lies, as it moves one way with `p_c`.
/// Past the last level, the value at the exponentials themselves.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exact_dense_logits(
    width: Width,
    d: &[(f64, f64)],
    targets: &[f64],
    kept: &[usize],
    pending: &[usize],
    whole: &Total,
    (g, count): (f64, f64),
    out: &mut dyn FnMut(usize, f64),
) {
    let mut pending = pending.to_vec();
    for level in 0..=LIMBS.len() {
        let floor = if level == 0 {
            -200
        } else {
            -(64 * LIMBS[level - 1] as i64 + 40)
        };
        let terms: Vec<_> = kept.iter().map(|&j| term(d[j], level, floor)).collect();
        let mut parts: [Vec<([f64; 4], i32)>; 3] = Default::default();
        for (value, reach) in &terms {
            let [center, low, high] = &mut parts;
            push(center, value, 1.0, 0);
            if let Some(reach) = *reach {
                push(low, value, -1.0, reach);
                push(high, value, 1.0, reach);
            }
        }
        let [center, mut low, mut high] = parts;
        low.extend_from_slice(&center);
        high.extend_from_slice(&center);
        let [center, low, high] =
            [center, low, high].map(|terms| Total::of_scaled(&terms).pieces());
        let last = level == LIMBS.len();
        pending.retain(|&c| {
            let (own, reach) = match kept.binary_search(&c) {
                Ok(index) if d[c].0 >= floor as f64 * LN_2.0 - 2.0 => terms[index].clone(),
                _ => term(d[c], level, -4296),
            };
            let [e_low, e_high, e_mid] =
                [Some(-1.0), Some(1.0), None].map(|side| widened(&own, side.zip(reach)).pieces());
            // `(T e - t_c S) g / (count S)` at `S = R + e`, from `S`'s end and
            // the `e_c` that went into it, and the `e` of the corner.
            let corner = |s: &[(f64, i32)], taken: &[(f64, i32)], e: &[(f64, i32)]| {
                let mut sum: Vec<_> = s
                    .iter()
                    .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place))
                    .collect();
                sum.extend(
                    taken
                        .iter()
                        .map(|&(part, place)| ([-part, 1.0, 1.0, 1.0], place)),
                );
                sum.extend(
                    e.iter()
                        .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place)),
                );
                let divisor = Total::of_scaled(&sum);
                let e_total = Total::of_scaled(
                    &e.iter()
                        .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place))
                        .collect::<Vec<_>>(),
                );
                let mut numerator: Vec<_> = times(e_total, whole.clone())
                    .pieces()
                    .into_iter()
                    .map(|(part, place)| ([part, g, 1.0, 1.0], place))
                    .collect();
                numerator.extend(
                    divisor
                        .pieces()
                        .into_iter()
                        .map(|(part, place)| ([part, -targets[c], g, 1.0], place)),
                );
                let below = times(divisor, Total::of_scaled(&[([count, 1.0, 1.0, 1.0], 0)]));
                let numerator = Total::of_scaled(&numerator);
                let zero = sign(&numerator).is_none();
                let value = width.round(numerator, below);
                (value, zero)
            };
            let ends = [
                corner(&low, &e_low, &e_high),
                corner(&high, &e_high, &e_low),
            ];
            if ends[0].1 && ends[1].1 {
                // Both corners exact zeros: `p_c` is known exactly, and the
                // slope is a zero, `+0` times `g`.
                out(c, 0.0 * g);
                return false;
            }
            if ends[0].0.to_bits() == ends[1].0.to_bits() {
                out(c, ends[0].0);
                return false;
            }
            if last {
                out(c, corner(&center, &e_mid, &e_mid).0);
                return false;
            }
            true
        });
        if pending.is_empty() {
            return;
        }
    }
}

/// The width the whole-number paths round to: each is compiled once, for
/// both, and hands back the float64 that holds the float32 exactly where the
/// output is float32 -- which a float32's `narrow` takes back unchanged.
#[derive(Clone, Copy)]
struct Width {
    single: bool,
}

impl Width {
    fn of<T: Output>() -> Self {
        Width {
            single: T::DIGITS == 24,
        }
    }

    /// `numerator / divisor`, rounded to this width.
    fn round(self, numerator: Total, divisor: Total) -> f64 {
        if self.single {
            f64::from(numerator.quotient::<f32>(divisor))
        } else {
            numerator.quotient::<f64>(divisor)
        }
    }
}

/// The exponential `e^d` of an exact difference `d = high + low` at a level
/// of [`exact_slice`]: the value, and how far from it the exponential may
/// lie, as a power of two of it -- none where it is exact, at a difference of
/// zero or `-inf`. Below `2^floor` it is anything from zero to that: half of
/// it either way of its middle.
fn term((high, low): (f64, f64), level: usize, floor: i64) -> (Wide, Option<i64>) {
    if high == 0.0 {
        return (Wide::of(1.0), None);
    }
    if high == f64::NEG_INFINITY {
        return (Wide::of(0.0), None);
    }
    if high < floor as f64 * LN_2.0 - 2.0 {
        let mut middle = Wide::of(1.0);
        middle.e += floor - 1;
        return (middle, Some(0));
    }
    match level {
        0 if high >= FAR => {
            let pair = exp_pair_any_cpu(Pair(high, low));
            (Wide::pair(pair, 0, 3), Some(-95))
        }
        0 => {
            let (pair, power) = scaled_exp((-high, -low));
            (Wide::pair(pair, -power, 3), Some(-95))
        }
        _ => {
            let l = LIMBS[level - 1];
            (exp_wide((-high, -low), l), Some(88 - 64 * l as i64))
        }
    }
}

/// Scaled products for [`Total::of_scaled`]: `factor` times `value`, or
/// with `reach` what it may lack, `2^reach` of it.
fn push(terms: &mut Vec<([f64; 4], i32)>, value: &Wide, factor: f64, reach: i64) {
    terms.extend(
        value
            .parts(1.0, reach)
            .map(|(part, place)| ([part, factor, 1.0, 1.0], place)),
    );
}

/// Whether a total is below zero, or None where it is an exact zero.
pub(super) fn sign(total: &Total) -> Option<bool> {
    let order = total.order();
    order.is_ne().then(|| order.is_lt())
}

/// Whether a sum of scaled products is below zero, or None where it is an
/// exact zero.
fn sign_of(terms: &[([f64; 4], i32)]) -> Option<bool> {
    sign(&Total::of_scaled(terms))
}

/// The product of two totals, exactly: their magnitudes' limbs, without the
/// zero limbs at either end, multiplied.
fn times(a: Total, b: Total) -> Total {
    let trim = |total: Total| {
        let (negative, limbs, least) = total.difference();
        let low = limbs.iter().position(|&limb| limb != 0).unwrap_or(0);
        let high = limbs
            .iter()
            .rposition(|&limb| limb != 0)
            .map_or(low, |top| top + 1);
        (negative, limbs[low..high].to_vec(), least + 64 * low as i32)
    };
    let ((a_negative, a, a_least), (b_negative, b, b_least)) = (trim(a), trim(b));
    let product = product_of(&a, &b);
    let other = vec![0; product.len()];
    let (positive, negative) = if a_negative == b_negative {
        (product, other)
    } else {
        (other, product)
    };
    Total {
        positive,
        negative,
        least: a_least + b_least,
    }
}

/// A wide number's exact total, and with `reach` what it may lack, `sign
/// 2^reach` of it.
fn widened(value: &Wide, spread: Option<(f64, i64)>) -> Total {
    let mut terms: Vec<_> = value
        .parts(1.0, 0)
        .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
        .collect();
    if let Some((sign, reach)) = spread {
        terms.extend(
            value
                .parts(sign, reach)
                .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place)),
        );
    }
    Total::of_scaled(&terms)
}

/// The gradients `pending` of a slice in whole numbers: at each level its
/// exponentials ([`term`]), each with what it may lack, and the slice's
/// totals from them -- `S`, `sum g e`, and what each may lack -- so that
/// every `N_c = g_c S - sum g e` is known to within `|g_c|` times the first's
/// reach and the second's. Then the quotient `e_c N_c / S^2` at both ends of
/// that: it moves one way with each of `e_c`, `N_c` and `S` while `N_c` keeps
/// a sign, so that the exact one lies between the ends and rounds as they do.
/// A gradient is settled where both ends round alike, or where `N_c` is an
/// exact zero ([`vanishes`]). Past the last level, which no input has needed,
/// the value at the exponentials themselves. Below `2^floor` a level takes an
/// exponential as anything up to that, far below what the level holds of the
/// total of at least one, and each gradient's own `e_c` down to 2^-4296.
#[cold]
#[inline(never)]
fn exact_slice(
    width: Width,
    z: &dyn Fn(usize) -> f64,
    d: &[(f64, f64)],
    g: &[f64],
    kept: &[usize],
    pending: &[usize],
    out: &mut dyn FnMut(usize, f64),
) {
    let mut pending = pending.to_vec();
    for level in 0..=LIMBS.len() {
        let floor = if level == 0 {
            -200
        } else {
            -(64 * LIMBS[level - 1] as i64 + 40)
        };
        let terms: Vec<_> = kept.iter().map(|&j| term(d[j], level, floor)).collect();
        let mut parts: [Vec<([f64; 4], i32)>; 6] = Default::default();
        for (&j, (value, reach)) in kept.iter().zip(&terms) {
            let [center, spread, weighted, wide, low, high] = &mut parts;
            push(center, value, 1.0, 0);
            push(weighted, value, g[j], 0);
            if let Some(reach) = *reach {
                push(spread, value, 1.0, reach);
                push(wide, value, g[j].abs(), reach);
                push(low, value, -1.0, reach);
                push(high, value, 1.0, reach);
            }
        }
        let [center, spread, weighted, wide, mut low, mut high] = parts;
        low.extend_from_slice(&center);
        high.extend_from_slice(&center);
        let [center, spread, weighted, wide, low, high] =
            [center, spread, weighted, wide, low, high].map(|terms| Total::of_scaled(&terms));
        let square = |total: &Total| times(total.clone(), total.clone());
        let (small, large, middle) = (square(&low), square(&high), square(&center));
        let [center, spread, weighted, wide] =
            [center, spread, weighted, wide].map(|total| total.pieces());
        let last = level == LIMBS.len();
        pending.retain(|&c| {
            // The entry's own exponential: the slice's, but where that is
            // only what it lies below.
            let (own, reach) = match kept.binary_search(&c) {
                Ok(index) if d[c].0 >= floor as f64 * LN_2.0 - 2.0 => terms[index].clone(),
                _ => term(d[c], level, -4296),
            };
            let factor = |sign: f64| widened(&own, reach.map(|reach| (sign, reach)));
            // `N_c`, and what it may lack either way.
            let mut numerator: Vec<_> = center
                .iter()
                .map(|&(part, place)| ([part, g[c], 1.0, 1.0], place))
                .collect();
            numerator.extend(
                weighted
                    .iter()
                    .map(|&(part, place)| ([part, -1.0, 1.0, 1.0], place)),
            );
            let bound = |sign: f64| {
                let mut terms = numerator.clone();
                terms.extend(
                    spread
                        .iter()
                        .map(|&(part, place)| ([part, sign * g[c].abs(), 1.0, 1.0], place)),
                );
                terms.extend(
                    wide.iter()
                        .map(|&(part, place)| ([part, sign, 1.0, 1.0], place)),
                );
                Total::of_scaled(&terms)
            };
            let (under, over) = (bound(-1.0), bound(1.0));
            let round = |e: Total, n: &Total, divisor: &Total, zero: f64| {
                let value = width.round(times(e, n.clone()), divisor.clone());
                if value == 0.0 { zero } else { value }
            };
            let ends = match (sign(&under), sign(&over)) {
                (Some(false), _) => Some([
                    round(factor(-1.0), &under, &large, 0.0),
                    round(factor(1.0), &over, &small, 0.0),
                ]),
                (_, Some(true)) => Some([
                    round(factor(1.0), &under, &small, -0.0),
                    round(factor(-1.0), &over, &large, -0.0),
                ]),
                _ => None,
            };
            if let Some([first, second]) = ends
                && first.to_bits() == second.to_bits()
            {
                out(c, first);
                return false;
            }
            let center = Total::of_scaled(&numerator);
            if ends.is_none() && sign(&center).is_none() && vanishes(z, g, kept, c) {
                out(c, 0.0);
                return false;
            }
            if last {
                let zero = if sign(&center) == Some(true) {
                    -0.0
                } else {
                    0.0
                };
                out(c, round(widened(&own, None), &center, &middle, zero));
                return false;
            }
            true
        });
        if pending.is_empty() {
            return;
        }
    }
}

/// Whether `N_c = sum_j (g_c - g_j) e^(z_j - m)` is an exact zero: the
/// exponentials of distinct numbers are independent over the rationals, so
/// it is where `g_c - g_j`, summed over the entries of each value, is.
fn vanishes(z: &dyn Fn(usize) -> f64, g: &[f64], kept: &[usize], c: usize) -> bool {
    let order = ranked(kept.to_vec(), &|a, b| z(a).total_cmp(&z(b)));
    order.chunk_by(|&a, &b| z(a) == z(b)).all(|group| {
        let terms: Vec<_> = group
            .iter()
            .flat_map(|&j| [([g[c], 1.0, 1.0, 1.0], 0), ([-g[j], 1.0, 1.0, 1.0], 0)])
            .collect();
        sign_of(&terms).is_none()
    })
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
