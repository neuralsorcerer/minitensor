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
use super::wide::{Wide, exp_wide, scaled_exp};
use super::{Element, Output, Total, product_of, two_sum};
use crate::ops::arithmetic::extended::{
    LN_2, Pair, Pairs, WIDTH, exp_lanes, exp_pair, exp_pair_any_cpu,
};

/// Below this difference from a slice's largest entry, its exponential is
/// below 2^-865, and a pair holds it only to its last few bits.
const FAR: f64 = -600.0;

/// Below this one, the exponential is below 2^-4297: a zero of either type
/// times anything a gradient of float64s can be.
const BEYOND: f64 = -2979.0;

/// The limbs of each level of [`exact_slice`] past the first.
const LIMBS: [usize; 6] = [3, 5, 9, 17, 33, 65];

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
                slice_slopes(&z[span.clone()], &g[span], out, &mut scratch, shifted, log);
                continue;
            }
            kept.clear();
            for k in 0..n {
                let index = at(k);
                if masked.is_some_and(|masked| masked(index)) {
                    // SAFETY: as above, the entries of slice `s` are this
                    // task's.
                    unsafe { *parts.start().add(index) = T::narrow(0.0) };
                } else {
                    kept.push(index);
                }
            }
            zs.clear();
            zs.extend(kept.iter().map(|&index| z[index]));
            gs.clear();
            gs.extend(kept.iter().map(|&index| g[index]));
            os.clear();
            os.resize(kept.len(), T::narrow(0.0));
            slice_slopes(&zs, &gs, &mut os, &mut scratch, shifted, log);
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
        let tiny = n as f64 * 2f64.powi(-1072);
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
    let tiny = n as f64 * 2f64.powi(-1070);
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
        cold.push(c);
    }
    if !cold.is_empty() {
        let kept: Vec<usize> = (0..n).filter(|&j| shares(j)).collect();
        exact_slice(z, d, g, &kept, cold, out);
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
fn pair_sum(terms: &[Pair]) -> Pair {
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
fn scaled(mut x: f64, mut power: i32) -> f64 {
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
/// zero.
#[inline(always)]
fn settle<T: Output>(value: f64, rest: f64, bound: f64) -> Option<T> {
    let (narrow, clear) = T::settle_lanes(value, rest, bound);
    (clear && (narrow.widen() != 0.0 || value.abs() > bound + rest.abs())).then_some(narrow)
}

/// `w 2^power`, a gradient within `bound 2^power` of `w`, rounded to `T`
/// where the bound settles it and the value lies well inside float64's
/// range, where the scaling is exact but for the trailing part's last bits.
#[inline(always)]
fn finish<T: Output>(w: Pair, bound: f64, power: i32) -> Option<T> {
    let (value, rest, bound) = if (-1022..=1023).contains(&power) {
        let factor = f64::from_bits(((power + 1023) as u64) << 52);
        (w.0 * factor, w.1 * factor, bound * factor)
    } else {
        (scaled(w.0, power), scaled(w.1, power), scaled(bound, power))
    };
    if !in_range(value) {
        return None;
    }
    let bound = bound * (1.0 + 2f64.powi(-50)) + 2f64.powi(-1073);
    let (value, rest) = two_sum(value, rest);
    settle::<T>(value, rest, bound)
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
        * (2f64.powi(-103) * terms.iter().map(|w| w.abs()).sum::<f64>() + 2f64.powi(-1070));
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
        let negated: Vec<_> = halves(known.unwrap_or_else(exactly))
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
        let q = Pair(scaled(q.0, own), scaled(q.1, own));
        let mine = terms[c];
        let w = Pair(mine, 0.0).add(q.neg());
        let bound = q.0.abs() * (3.0 * relative + reach)
            + 2f64.powi(-104) * (mine.abs() + q.0.abs())
            + 1.01 * scaled(p.0.abs() * slack, own)
            + 2f64.powi(-1070);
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
        cold.push(c);
    }
    if !cold.is_empty() {
        exact_log_slice(d, g, kept, cold, &known.unwrap_or_else(exactly), out);
    }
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
fn exact_log_slice<T: Element + Output>(
    d: &[(f64, f64)],
    g: &[f64],
    kept: &[usize],
    pending: &[usize],
    total: &Total,
    out: &mut [T],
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
        let [center, low, high] = [center, low, high].map(|terms| halves(Total::of_scaled(&terms)));
        let last = level == LIMBS.len();
        pending.retain(|&c| {
            let (own, reach) = match kept.binary_search(&c) {
                Ok(index) if d[c].0 >= floor as f64 * LN_2.0 - 2.0 => terms[index].clone(),
                _ => term(d[c], level, -4296),
            };
            let [e_low, e_high, e_mid] =
                [Some(-1.0), Some(1.0), None].map(|side| halves(widened(&own, side.zip(reach))));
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
                let mut numerator: Vec<_> = halves(divisor.clone())
                    .into_iter()
                    .map(|(part, place)| ([part, g[c], 1.0, 1.0], place))
                    .collect();
                numerator.extend(
                    halves(times(e_total, total.clone()))
                        .into_iter()
                        .map(|(part, place)| ([-part, 1.0, 1.0, 1.0], place)),
                );
                let value: T = Total::of_scaled(&numerator).quotient(divisor);
                value
            };
            // The corners `(R_lo, e_hi)` and `(R_hi, e_lo)`, between which
            // it lies whichever sign `G` has.
            let ends = [
                corner(&low, &e_low, &e_high),
                corner(&high, &e_high, &e_low),
            ];
            if ends[0].widen().to_bits() == ends[1].widen().to_bits() {
                out[c] = ends[0];
                return false;
            }
            if last {
                out[c] = corner(&center, &e_mid, &e_mid);
                return false;
            }
            true
        });
        if pending.is_empty() {
            return;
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

/// A total's value as exact floats and their powers of two: each limb's
/// halves.
fn halves(total: Total) -> Vec<(f64, i32)> {
    let (negative, limbs, least) = total.difference();
    let sign = if negative { -1.0 } else { 1.0 };
    let mut parts = Vec::new();
    for (index, &limb) in limbs.iter().enumerate().filter(|&(_, &limb)| limb != 0) {
        let place = least + 64 * index as i32;
        parts.push((sign * (limb >> 32) as f64, place + 32));
        parts.push((sign * (limb & 0xffff_ffff) as f64, place));
    }
    parts
}

/// Whether a total is below zero, or None where it is an exact zero.
fn sign(total: &Total) -> Option<bool> {
    match total.negative.iter().rev().cmp(total.positive.iter().rev()) {
        std::cmp::Ordering::Equal => None,
        order => Some(order == std::cmp::Ordering::Greater),
    }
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
fn exact_slice<T: Element + Output>(
    z: &[T],
    d: &[(f64, f64)],
    g: &[f64],
    kept: &[usize],
    pending: &[usize],
    out: &mut [T],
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
        let [center, spread, weighted, wide] = [center, spread, weighted, wide].map(halves);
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
                let value: T = times(e, n.clone()).quotient(divisor.clone());
                if value.widen() == 0.0 {
                    T::narrow(zero)
                } else {
                    value
                }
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
                && first.widen().to_bits() == second.widen().to_bits()
            {
                out[c] = first;
                return false;
            }
            let center = Total::of_scaled(&numerator);
            if ends.is_none() && sign(&center).is_none() && vanishes(z, g, kept, c) {
                out[c] = T::narrow(0.0);
                return false;
            }
            if last {
                let zero = if sign(&center) == Some(true) {
                    -0.0
                } else {
                    0.0
                };
                out[c] = round(widened(&own, None), &center, &middle, zero);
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
fn vanishes<T: Element>(z: &[T], g: &[f64], kept: &[usize], c: usize) -> bool {
    let mut order = kept.to_vec();
    order.sort_by(|&a, &b| z[a].wide().total_cmp(&z[b].wide()));
    order
        .chunk_by(|&a, &b| z[a].wide() == z[b].wide())
        .all(|group| {
            let terms: Vec<_> = group
                .iter()
                .flat_map(|&j| [([g[c], 1.0, 1.0, 1.0], 0), ([-g[j], 1.0, 1.0, 1.0], 0)])
                .collect();
            sign_of(&terms).is_none()
        })
}
