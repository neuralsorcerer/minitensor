// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The gradient of a slice taken over its 1-, 2- or extreme norm, each slope
//! rounded once; and a slice over its norm of an order of zero or an
//! infinity, each value rounded once.
//!
//! A slice `x` over its norm, times a scale `c` -- one for `normalize`, the
//! cap for `renorm` -- moves at an incoming gradient `g` by `c (g - d (x .
//! g) / |x|) / |x|`, for `d` the norm's own slopes: the direction `x / |x|`
//! of the 2-norm, the signs of the 1-norm, and for the largest magnitude --
//! the order of infinity -- or the least -- minus infinity -- the signs of
//! the `K` entries that reach it over `K`, zero at any other. Each is
//! `c (g_k - w_k D / L) / A` for `D` the dot: `w_k = x_k`, `L = S` the sum
//! of the squares and `A` its root; `w_k = sign(x_k)` and `L = A` the sum
//! of the magnitudes; or `w_k` that sign at an entry of the extreme
//! magnitude `n`, zero at any other, `L = K n` and `A = n`. Formed in
//! float64 as a difference and a quotient, a float64 slope was within two
//! ulps of its value, and a float32 one was rounded twice.
//!
//! Here the sums are carried over the slices scaled by powers of two, the
//! multiple `D / L` is taken as a pair within its bound, and each difference
//! `g_k - (D / L) w_k` is formed whole beside it, as the cosine's slopes form
//! theirs: a slope is rounded where its bound settles it. Where it does not
//! -- a difference that all but cancels, or is exactly zero, or an entry the
//! scaling took below the normal range -- the slope is formed in whole
//! numbers: `N = c (g_k L - w_k D)` from the pieces of the exact sums, and the
//! slope the value nearest `N / (L A)` -- for the 2-norm the root of `N² /
//! S³`, signed as `N` is -- by long division.
//!
//! The count of the entries that are not zero, the norm of order zero, does
//! not move with them where it has a slope at all: a slice over it moves by
//! `c g / N` alone. That count, and the largest and the least magnitude, are
//! exact, so each value `c x_k / N` and each such slope is one quotient
//! rounded once ([`scaled_quotient`]).

use super::cosine_terms::{pieces, power_into};
use super::divergence::{Quotient, Root, root_rounding, rounding};
use super::norm::Nearest;
use super::{
    Carried, Element, Output, Total, binary_exponent, over_floor, power_of_two, product_of,
    root_parts, trimmed, two_sum,
};
use crate::ops::arithmetic::extended::{Pair, error_of};

/// The value nearest every number within a bound of a pair, where that is
/// one value; see `Output::settle`.
type Settle = fn(f64, f64, f64) -> Option<f64>;

/// The norm a slice is taken over, for its slopes: the 1-norm, the 2-norm,
/// or a magnitude `n` that `count` entries reach -- the largest for the
/// order of infinity, the least for minus infinity -- whose slope is split
/// evenly among them, as `Extreme(count, n)`.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Norm {
    Taxicab,
    Euclidean,
    Extreme(f64, f64),
}

impl Norm {
    /// `w_k` at an entry `v`: the entry for the 2-norm, else its sign, and
    /// for an extreme norm zero where its magnitude is not the norm's.
    #[inline(always)]
    fn weight(self, v: f64) -> f64 {
        match self {
            Norm::Euclidean => v,
            Norm::Extreme(_, n) if v.abs() != n => 0.0,
            _ => sign(v),
        }
    }
}

/// Each slope of a slice `x`, finite and not all zeros, taken over its
/// `norm` times `scale`, at a finite incoming gradient `g`, into `out`: the
/// value of `T` nearest the exact slope, `+0` for an exact zero, and for an
/// infinite scale the slope's sign's infinity, NaN for an exact zero.
/// `scratch` is room for the two slices scaled.
#[inline]
pub(crate) fn normalized_slopes<T: Output>(
    (x, g): (&[f64], &[f64]),
    norm: Norm,
    scale: f64,
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    let rounding = (
        Nearest::of::<T>().settle,
        rounding::<T>(),
        root_rounding::<T>(),
    );
    slopes((x, g), norm, scale, rounding, scratch, out);
}

/// [`normalized_slopes`], rounded by the three it is handed: a bound's
/// settling, the quotient of two totals and the root of one.
fn slopes(
    (x, g): (&[f64], &[f64]),
    norm: Norm,
    scale: f64,
    rounding: (Settle, Quotient, Root),
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    if scale == 0.0 || x.len() == 1 || g.iter().all(|&v| v == 0.0) {
        // Every slope is exactly zero: a slice of one entry is its sign
        // whatever it moves by.
        return out.fill(if scale.is_infinite() { f64::NAN } else { 0.0 });
    }
    let open = if scale.is_finite() {
        bounded_slopes((x, g), norm, scale, rounding.0, scratch, out)
    } else {
        (0..x.len()).collect()
    };
    if !open.is_empty() {
        exact_slopes((x, g), norm, scale, (rounding.1, rounding.2), out, &open);
    }
}

/// A slice's norm of an order `p` of zero or an infinity, exactly: the
/// count of its entries that are not zero -- a NaN among them -- or its
/// largest or least magnitude, NaN where it holds a NaN.
#[inline(never)]
fn extreme_norm(x: &[f64], p: f64) -> f64 {
    if p == 0.0 {
        return x.iter().filter(|&&v| v != 0.0).count() as f64;
    }
    let mut n = if p > 0.0 { 0.0 } else { f64::INFINITY };
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        n = if p > 0.0 {
            n.max(v.abs())
        } else {
            n.min(v.abs())
        };
    }
    n
}

/// The value nearest `v c / n`, for exact operands: where the product and
/// the quotient lie well inside the range, the float64 quotient of the
/// product beside what is left of it -- the product's error and the
/// quotient's remainder, each exact, over `n` -- settled by the bound on
/// that; where that cannot say, by long division of the exact product. A
/// zero, an infinity, a NaN or a factor of zero takes what `v (c / n)`
/// takes, which holds no rounding.
#[inline(never)]
fn scaled_quotient(v: f64, c: f64, n: f64, (settle, round): (Settle, Quotient)) -> f64 {
    let (high, q) = (v * c, v * c / n);
    let range = 2f64.powi(-968)..=2f64.powi(1000);
    if range.contains(&high.abs()) && range.contains(&q.abs()) {
        let rest = (v.mul_add(c, -high) + (-q).mul_add(n, high)) / n;
        let (value, low) = two_sum(q, rest);
        if let Some(value) = settle(value, low, rest.abs() * 2f64.powi(-51) + 2f64.powi(-1070)) {
            return value;
        }
    }
    let finite = v.is_finite() && c.is_finite() && n.is_finite();
    if v == 0.0 || !(finite && c > 0.0 && n > 0.0) {
        return v * (c / n);
    }
    let exact = |a: f64, b: f64| Total::of_products([(a, b)]).expect("finite factors");
    round(exact(v, c), exact(n, 1.0))
}

/// Each of `x` over the greater of its norm `N` of an order `p` of zero or
/// an infinity ([`extreme_norm`]) and `floor`, into `out`, or with `capped`
/// each times `floor` over `N` where `N` exceeds `floor` and as it is where
/// it does not, the floor as `T` holds it: the value of `T` nearest each,
/// `N` being exact. A norm equal to the floor is taken as over it, or for a
/// cap as under it; a NaN norm makes NaN of each value. Whether the values
/// were taken over `N`.
pub(crate) fn extreme_normalized<T: Output>(
    x: &[f64],
    out: &mut [T],
    p: f64,
    floor: f64,
    capped: bool,
) -> bool {
    let floor = T::narrow(floor).widen();
    let n = extreme_norm(x, p);
    // A NaN norm is under nothing.
    let under = if capped { n <= floor } else { n < floor };
    let rounding = (Nearest::of::<T>().settle, rounding::<T>());
    let c = if capped { floor } else { 1.0 };
    for (slot, &v) in out.iter_mut().zip(x) {
        *slot = match (!under, capped) {
            (true, _) => T::narrow(scaled_quotient(v, c, n, rounding)),
            (false, true) => T::narrow(v),
            (false, false) => over_floor(v, floor),
        };
    }
    !under
}

/// Each slope of a slice `x` taken over its norm `N` of an order `p` of
/// zero or an infinity, times `scale`, at an incoming gradient `g`, into
/// `out`: the value of `T` nearest it, `+0` for an exact zero.
///
/// The count does not move with the slice, and an entry short of the
/// extreme magnitude does not move it: each such slope is `c g_k / N`
/// ([`scaled_quotient`]). Where `x` and `g` are finite, the largest or
/// least magnitude's slopes are the extreme norm's ([`normalized_slopes`]);
/// where they are not, each entry at it moves by `c g_k / N` less `c` times
/// its sign times `Σ g x` as float sums take it, an infinity or NaN -- NaN
/// for a zero `c`. A norm that is zero, infinite or NaN, or a NaN scale,
/// makes NaN of every slope.
#[inline]
pub(crate) fn extreme_slopes<T: Output>(
    (x, g): (&[f64], &[f64]),
    p: f64,
    scale: f64,
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    let rounding = (
        Nearest::of::<T>().settle,
        rounding::<T>(),
        root_rounding::<T>(),
    );
    extreme_slopes_by((x, g), p, scale, rounding, scratch, out);
}

/// [`extreme_slopes`], rounded by the three it is handed, as [`slopes`] is.
#[inline(never)]
fn extreme_slopes_by(
    (x, g): (&[f64], &[f64]),
    p: f64,
    scale: f64,
    rounding: (Settle, Quotient, Root),
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    let n = extreme_norm(x, p);
    if !(n > 0.0 && n < f64::INFINITY) || scale.is_nan() {
        return out.fill(f64::NAN);
    }
    let finite = x.iter().chain(g).all(|v| v.is_finite());
    if p != 0.0 && finite {
        let count = x.iter().filter(|v| v.abs() == n).count() as f64;
        return slopes(
            (x, g),
            Norm::Extreme(count, n),
            scale,
            rounding,
            scratch,
            out,
        );
    }
    let rounding = (rounding.0, rounding.1);
    let dot: f64 = if p != 0.0 {
        x.iter().zip(g).map(|(a, b)| a * b).sum()
    } else {
        0.0
    };
    for ((slot, &v), &w) in out.iter_mut().zip(x).zip(g) {
        let alone = if (w == 0.0 && scale.is_finite()) || (scale == 0.0 && w.is_finite()) {
            0.0
        } else {
            scaled_quotient(w, scale, n, rounding)
        };
        *slot = if p != 0.0 && v.abs() == n {
            alone - scale * sign(v) * dot
        } else {
            alone
        };
    }
}

/// The sign of `v` as a float: one, minus one, or zero.
#[inline(always)]
fn sign(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { 1f64.copysign(v) }
}

/// The slopes of [`normalized_slopes`] whose bounds settle them, into
/// `out`, and the slots they leave open.
///
/// The slices are scaled into `scratch` by the powers of two that bring
/// each largest magnitude into `[1, 2)` -- a slope of the scaled slices is
/// this one's times `2^(power_g - power_x)` -- and their sums carried, with
/// what entries the scaling took below the normal range may leave out of
/// each in its slack. `q = D / L` is a pair within its bound; each
/// difference `g_k - q w_k` is formed whole beside it; and the slope `(g_k -
/// q w_k) (m / A)`, for the scale `m 2^e` with `m` in `[1, 2)` in size, a
/// pair within its own bound, is settled at `2^(e + power_x - power_g)`
/// times itself. An extreme magnitude the scaling takes near the normal
/// range leaves every slope open.
fn bounded_slopes(
    (x, g): (&[f64], &[f64]),
    norm: Norm,
    scale: f64,
    settle: Settle,
    (a, b): &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) -> Vec<usize> {
    let (power_x, (x1, x2)) = power_into(x);
    let (power_g, (g1, g2)) = power_into(g);
    a.clear();
    a.extend(x.iter().map(|v| v * x1 * x2));
    b.clear();
    b.extend(g.iter().map(|v| v * g1 * g2));
    let (a, b) = (&a[..], &b[..]);
    // The norm's extreme magnitude scaled as its entries are.
    let norm = match norm {
        Norm::Extreme(count, n) => Norm::Extreme(count, n * x1 * x2),
        other => other,
    };
    // What values lost below the normal range, their bits or their
    // products' errors, may leave out of a carried sum.
    let lost = a.len() as f64 * f64::from_bits(4);
    let length = match norm {
        Norm::Taxicab => {
            for (slot, v) in out.iter_mut().zip(a) {
                *slot = v.abs();
            }
            f64::block(out)
        }
        Norm::Euclidean => f64::carried_dot(a, a),
        Norm::Extreme(count, n) => {
            let product = count * n;
            Carried::of(product, error_of::<false>(count, n, product), 0.0)
        }
    };
    let pair = |carried: Carried| {
        let (high, low) = two_sum(carried.sum, carried.error);
        (high, low, carried.slack + lost)
    };
    let ((s1, s2, ss), (d1, d2, sd)) = (pair(length), pair(f64::carried_dot(a, b)));
    let (n1, n2, bn, ordinary) = match norm {
        Norm::Taxicab => (s1, s2, ss, true),
        Norm::Euclidean => root_parts::<false>(Carried {
            sum: s1,
            error: s2,
            slack: ss,
        }),
        Norm::Extreme(_, n) => (n, 0.0, 0.0, n >= 2f64.powi(-900)),
    };
    if !ordinary || ss > s1 * 2f64.powi(-40) {
        return (0..a.len()).collect();
    }
    // `q` as a pair, and how far it may lie from the exact one.
    let q = Pair(d1, d2).div::<false>(Pair(s1, s2));
    let size = q.0.abs() + q.1.abs();
    let off = (sd + size * ss) / (s1 * (1.0 - 2f64.powi(-50))) * (1.0 + 2f64.powi(-40))
        + size * 2f64.powi(-100)
        + 2f64.powi(-1060);
    let length_bound = bn / n1 * (1.0 + 2f64.powi(-40)) + 2f64.powi(-100);
    // `m / A` as a pair, for the scale `m 2^power`.
    let power = binary_exponent(scale.abs());
    let inverse = Pair(libm::scalbn(scale, -power), 0.0).div::<false>(Pair(n1, n2));
    // What a difference's bound becomes through it, with room for the
    // roundings on the way.
    let reach = inverse.0.abs() * (1.0 + 2f64.powi(-49));
    // `2^(power + power_x - power_g)` as two factors, each a float where
    // a slope that both leave in the range needs it.
    let shift = power + power_x - power_g;
    let (f1, f2) = (power_of_two(shift / 2), power_of_two(shift - shift / 2));
    let below = |v: f64| v.abs() < 2f64.powi(-900);
    let mut open = Vec::new();
    for (k, (&u, &y)) in a.iter().zip(b).enumerate() {
        let w = norm.weight(u);
        let p = q.0 * w;
        // A sign takes the multiple exactly.
        let e = if norm == Norm::Euclidean {
            error_of::<false>(q.0, w, p)
        } else {
            0.0
        };
        let (h, low) = two_sum(y, -p);
        let tail = (low - e) - q.1 * w;
        let (r1, r2) = two_sum(h, tail);
        // An entry of no weight takes `g_k` exactly, with no bound to carry
        // -- nor one among the subnormals, which are slow to work with.
        let bound = if w == 0.0 {
            0.0
        } else {
            w.abs() * off
                + (low.abs() + e.abs() + 2.0 * (q.1 * w).abs()) * 2f64.powi(-52)
                + 2f64.powi(-1070)
        };
        let size = r1.abs() * (1.0 - 2f64.powi(-50));
        // An entry the scaling may have taken below the normal range, or a
        // product too near it for its error to split off exactly, is left
        // to the sums in whole numbers; so is an exact zero but for one of
        // no weight, `+0`.
        let lost = (x[k] != 0.0 && below(u)) || (g[k] != 0.0 && below(y)) || (p != 0.0 && below(p));
        if !lost && bound == 0.0 && y == 0.0 {
            out[k] = 0.0;
            continue;
        }
        if lost || bound > size * 2f64.powi(-40) {
            open.push(k);
            continue;
        }
        let slope = Pair(r1, r2).mul::<false>(inverse);
        // Clear of the subnormals before the power of two and after it, and
        // so on the way between: the leading part is scaled exactly, and
        // the trailing one within the least subnormal.
        let (value, rest) = (slope.0 * f1 * f2, slope.1 * f1 * f2);
        let fine = (2f64.powi(-900)..=2f64.powi(900)).contains(&slope.0.abs())
            && (2f64.powi(-960)..=2f64.powi(960)).contains(&value.abs());
        // How far the slope may lie from the pair: the difference's bound
        // through `m / A`, the length's relative one, and what the pairs'
        // own products and quotient may leave.
        let far = (bound * reach * f1 * f2 + value.abs() * length_bound) * (1.0 + 2f64.powi(-38))
            + value.abs() * 2f64.powi(-98)
            + 2f64.powi(-1070);
        let settled = fine.then(|| settle(value, rest, far)).flatten();
        match settled {
            Some(value) => out[k] = value,
            None => open.push(k),
        }
    }
    open
}

/// The slopes of [`normalized_slopes`] at `slots` in whole numbers, from
/// the exact sums of the slices as they stand: `N = c (g_k L - w_k D)` from
/// the pieces of the sums, and the value nearest `N / (L A)` -- `N / L²`, or
/// for an extreme norm `K N / L²`, or the root of `N² / S³` signed as `N`
/// is; `+0` for an exact zero. An infinite `c` takes `N`'s sign's infinity,
/// and NaN for an exact zero.
#[cold]
#[inline(never)]
fn exact_slopes(
    (x, g): (&[f64], &[f64]),
    norm: Norm,
    scale: f64,
    (quotient, root): (Quotient, Root),
    out: &mut [f64],
    slots: &[usize],
) {
    let finite = |total: Result<Total, f64>| total.expect("finite values");
    let (length, count) = match norm {
        Norm::Taxicab => (Total::of_wide(x.iter().map(|v| v.abs())), 1.0),
        Norm::Euclidean => (Total::of_products(x.iter().map(|&v| (v, v))), 1.0),
        Norm::Extreme(count, n) => (Total::of_products([(count, n)]), count),
    };
    let length = finite(length);
    let dot = finite(Total::of_products(x.iter().copied().zip(g.iter().copied())));
    let (lengths, dots) = (pieces(&length), pieces(&dot));
    // `L²`, or `S³`.
    let (_, limbs, least) = length.difference();
    let (limbs, least) = trimmed(&limbs, least);
    let (mut power, mut at) = (product_of(limbs, limbs), 2 * least);
    if norm == Norm::Euclidean {
        power = product_of(&power, limbs);
        at += least;
    }
    let divisor = Total::of_magnitude(power, at);
    let c = if scale.is_finite() { scale } else { 1.0 };
    for &k in slots {
        let w = norm.weight(x[k]);
        let terms: Vec<([f64; 4], i32)> = (lengths.iter())
            .map(|&(piece, at)| ([c, g[k], piece, count], at))
            .chain(dots.iter().map(|&(piece, at)| ([-c, w, piece, count], at)))
            .collect();
        let (negative, limbs, least) = Total::of_scaled(&terms).difference();
        let (limbs, least) = trimmed(&limbs, least);
        if limbs.is_empty() {
            out[k] = if scale.is_finite() { 0.0 } else { f64::NAN };
            continue;
        }
        let sign = if negative { -1.0 } else { 1.0 };
        out[k] = sign
            * if !scale.is_finite() {
                scale
            } else if norm != Norm::Euclidean {
                quotient(Total::of_magnitude(limbs.to_vec(), least), divisor.clone())
            } else {
                let square = Total::of_magnitude(product_of(limbs, limbs), 2 * least);
                root(square, divisor.clone())
            };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::log_cosh::tests::draw;

    /// [`slopes`] of a slice over the 1- or the 2-norm, rounded to `T`, and
    /// every slope in whole numbers.
    fn both<T: Output>(x: &[f64], g: &[f64], taxicab: bool, scale: f64) -> [Vec<f64>; 2] {
        let norm = if taxicab {
            Norm::Taxicab
        } else {
            Norm::Euclidean
        };
        over::<T>(x, g, norm, scale)
    }

    /// [`slopes`] of a slice over `norm`, rounded to `T`, and every slope in
    /// whole numbers.
    fn over<T: Output>(x: &[f64], g: &[f64], norm: Norm, scale: f64) -> [Vec<f64>; 2] {
        let rounding = (
            Nearest::of::<T>().settle,
            rounding::<T>(),
            root_rounding::<T>(),
        );
        let mut out = vec![0.0; x.len()];
        slopes(
            (x, g),
            norm,
            scale,
            rounding,
            &mut Default::default(),
            &mut out,
        );
        let mut exact = vec![0.0; x.len()];
        let every: Vec<usize> = (0..x.len()).collect();
        exact_slopes(
            (x, g),
            norm,
            scale,
            (rounding.1, rounding.2),
            &mut exact,
            &every,
        );
        [out, exact]
    }

    /// A slice, its incoming gradient, whether the norm is the 1-norm, the
    /// scale, and the slopes it should give.
    type Case<'a> = (&'a [f64], &'a [f64], bool, f64, &'a [f64]);

    /// Whether two runs of floats agree bit for bit, the signs of zeros
    /// with them.
    fn same(got: &[f64], want: &[f64]) -> bool {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[test]
    fn slopes_are_the_nearest_floats() {
        let inf = f64::INFINITY;
        // (x, g, taxicab, scale, the float64 slopes) from exact fractions.
        let cases: [Case; 10] = [
            (&[3.0, 4.0], &[1.0, 0.0], false, 1.0, &[0.128, -0.096]),
            (
                &[3.0, 4.0],
                &[1.0, 0.0],
                true,
                1.0,
                &[0.081_632_653_061_224_48, -0.061_224_489_795_918_366],
            ),
            // Along the slice: every slope exactly zero.
            (&[1.0, 2.0, 2.0], &[2.0, 4.0, 4.0], false, 1.0, &[0.0; 3]),
            (
                &[0.1, -0.7, 0.3],
                &[0.2, 0.9, -0.4],
                false,
                0.5,
                &[
                    0.210_729_508_452_011_55,
                    0.022_065_917_115_393_883,
                    -0.018_756_029_548_084_8,
                ],
            ),
            (
                &[0.1, -0.7, 0.3],
                &[0.2, 0.9, -0.4],
                true,
                0.5,
                &[
                    0.392_561_983_471_074_4,
                    0.107_438_016_528_925_64,
                    0.119_834_710_743_801_66,
                ],
            ),
            // Among the subnormals, past the range, and far above it.
            (
                &[1e300, -1e300, 3e299],
                &[1e-10, 3e-10, 0.0],
                false,
                1.0,
                &[
                    1.353_642_180_484_33e-310,
                    1.413_215_674_98e-310,
                    1.985_783_149_855e-311,
                ],
            ),
            (
                &[1e-300, 3e-300],
                &[5e-20, -1e-20],
                false,
                1.0,
                &[1.517_893_276_880_821_9e280, -5.059_644_256_269_407e279],
            ),
            (
                &[1e-300, 3e-300],
                &[5e200, -1e200],
                false,
                1.0,
                &[inf, -inf],
            ),
            (&[1e-300, 3e-300], &[5e200, -1e200], true, 1.0, &[inf, -inf]),
            // An entry far below the rest.
            (
                &[2.0, 1e-200, -3.0],
                &[1.0, 7.0, 0.5],
                false,
                3.0,
                &[
                    0.768_046_425_542_624_9,
                    5.824_352_060_364_906,
                    0.512_030_950_361_75,
                ],
            ),
        ];
        for (x, g, taxicab, scale, want) in cases {
            for got in both::<f64>(x, g, taxicab, scale) {
                assert!(
                    same(&got, want),
                    "{x:?} {g:?} {taxicab}: {got:?} against {want:?}"
                );
            }
        }
        // (x, g, taxicab, scale, the float32 slopes), the operands float32's.
        let cases: [Case; 5] = [
            (
                &[3.0, 4.0],
                &[1.0, 0.0],
                false,
                1.0,
                &[0.128_000_006_079_673_77, -0.096_000_000_834_465_03],
            ),
            (
                &[1.0, -2.0, 0.0],
                &[-1.0, 2.0, 5.0],
                true,
                1.0,
                &[
                    0.222_222_223_877_906_8,
                    0.111_111_111_938_953_4,
                    1.666_666_626_930_236_8,
                ],
            ),
            // The first slope is exactly `1 + 2^-24 + 2^-60`, past the
            // halfway point `1 + 2^-24`, which a float64 on the way to it
            // rounds to and float32 takes to 1.
            (
                &[1.0, 1.0, 1.0],
                &[4.5, -9.0 * 2f64.powi(-24), -9.0 * 2f64.powi(-60)],
                true,
                1.0,
                &[
                    1.000_000_119_209_289_6,
                    -0.500_000_119_209_289_6,
                    -0.499_999_940_395_355_2,
                ],
            ),
            (&[1.0, 2.0, 2.0], &[2.0, 4.0, 4.0], false, 1.0, &[0.0; 3]),
            (
                &[2.0, 0.0, -3.0],
                &[1.0, 7.0, 0.5],
                true,
                3.0,
                &[
                    0.540_000_021_457_672_1,
                    4.199_999_809_265_137,
                    0.360_000_014_305_114_75,
                ],
            ),
        ];
        for (x, g, taxicab, scale, want) in cases {
            for got in both::<f32>(x, g, taxicab, scale) {
                assert!(
                    same(&got, want),
                    "{x:?} {g:?} {taxicab}: {got:?} against {want:?}"
                );
            }
        }
    }

    #[test]
    fn whole_numbers_agree_with_the_bounded_pairs() {
        let mut state = 41;
        let (mut slots, mut open) = (0usize, 0usize);
        for case in 0..1200 {
            let len = 1 + case % 11;
            // Exponents near one another, then far apart; and every third
            // incoming gradient along the slice but for a little.
            let spread = if case % 2 == 0 { (-4, 4) } else { (-300, 300) };
            let x: Vec<f64> = (0..len).map(|_| draw(&mut state, spread)).collect();
            let c = draw(&mut state, (-3, 3));
            let g: Vec<f64> = if case % 3 == 0 {
                let little = (case % 40) as i32;
                (x.iter())
                    .map(|&v| c * v + draw(&mut state, (-20 - little, -10 - little)) * v)
                    .collect()
            } else {
                (0..len).map(|_| draw(&mut state, spread)).collect()
            };
            let scale = draw(&mut state, (-8, 8)).abs();
            let narrow =
                |v: &[f64]| -> Vec<f64> { v.iter().map(|&u| f64::from(u as f32)).collect() };
            for taxicab in [false, true] {
                let [got, want] = both::<f64>(&x, &g, taxicab, scale);
                assert!(same(&got, &want), "{x:?} {g:?} {taxicab} {scale}");
                if case % 2 == 0 {
                    let (x, g) = (narrow(&x), narrow(&g));
                    let scale = f64::from(scale as f32);
                    let [got, want] = both::<f32>(&x, &g, taxicab, scale);
                    assert!(same(&got, &want), "{x:?} {g:?} {taxicab} {scale}");
                }
                if case % 6 == 2 && len > 1 {
                    // A slice of ordinary values, its incoming gradient no
                    // nearer it than chance: the bounds settle its slopes.
                    let rounding = (
                        Nearest::of::<f64>().settle,
                        rounding::<f64>(),
                        root_rounding::<f64>(),
                    );
                    let mut out = vec![0.0; len];
                    let norm = if taxicab {
                        Norm::Taxicab
                    } else {
                        Norm::Euclidean
                    };
                    let left = bounded_slopes(
                        (&x, &g),
                        norm,
                        scale,
                        rounding.0,
                        &mut Default::default(),
                        &mut out,
                    );
                    slots += len;
                    open += left.len();
                }
            }
        }
        assert!(open * 100 <= slots, "{open} of {slots} slopes left open");
    }

    /// The extreme norm of a slice of order `p`, an infinity: its largest or
    /// least magnitude and how many entries reach it.
    fn extreme(x: &[f64], p: f64) -> Norm {
        let n = extreme_norm(x, p);
        Norm::Extreme(x.iter().filter(|v| v.abs() == n).count() as f64, n)
    }

    #[test]
    fn extreme_slopes_are_the_nearest_floats() {
        // (x, g, p, scale, the slopes) from exact fractions: `c (g_k - w_k D
        // / (K n)) / n`, `w_k` the sign at the extreme magnitude `n` that
        // `K` entries reach, zero at any other.
        type Case<'a> = (&'a [f64], &'a [f64], f64, f64, &'a [f64]);
        let inf = f64::INFINITY;
        let cases: [Case; 6] = [
            (&[3.0, 4.0], &[1.0, 0.0], inf, 1.0, &[0.25, -0.1875]),
            (&[3.0, 4.0], &[1.0, 0.0], -inf, 1.0, &[0.0, 0.0]),
            (
                &[3.0, 4.0],
                &[0.0, 1.0],
                -inf,
                2.0,
                &[-8.0 / 9.0, 2.0 / 3.0],
            ),
            // Along the tied entries: every slope exactly zero.
            (&[3.0, -3.0, 1.0], &[1.0, -1.0, 0.0], inf, 1.0, &[0.0; 3]),
            // Two tied entries share the slope, `D = -10`: `(1 + 10 / 6) /
            // 3` and `(5 - 10 / 6) / 3`, and `2 / 3` short of them.
            (
                &[3.0, -3.0, 1.0],
                &[1.0, 5.0, 2.0],
                inf,
                1.0,
                &[8.0 / 9.0, 10.0 / 9.0, 2.0 / 3.0],
            ),
            // Far apart: the least magnitude far below the largest, its
            // slope `(1 - D / n) / n` past the range, and the other's
            // `1e-300 / 1e-300`.
            (&[1e-300, 1e300], &[1.0, 1e-300], -inf, 1.0, &[-inf, 1.0]),
        ];
        for (x, g, p, scale, want) in cases {
            let norm = extreme(x, p);
            for got in over::<f64>(x, g, norm, scale) {
                assert!(
                    same(&got, want),
                    "{x:?} {g:?} {p}: {got:?} against {want:?}"
                );
            }
        }
    }

    #[test]
    fn extreme_slopes_agree_with_whole_numbers() {
        let mut state = 23;
        let (mut slots, mut open) = (0usize, 0usize);
        for case in 0..1200 {
            let len = 1 + case % 9;
            let spread = if case % 2 == 0 { (-4, 4) } else { (-300, 300) };
            let mut x: Vec<f64> = (0..len).map(|_| draw(&mut state, spread)).collect();
            // Every other case ties entries at the first one's magnitude.
            if case % 4 < 2 {
                for k in (1..len).step_by(2) {
                    x[k] = x[0].abs().copysign(x[k]);
                }
            }
            let c = draw(&mut state, (-3, 3));
            // Every third incoming gradient along the tied signs but for a
            // little.
            let g: Vec<f64> = if case % 3 == 0 {
                (x.iter())
                    .map(|&v| c * sign(v) + draw(&mut state, (-40, -20)))
                    .collect()
            } else {
                (0..len).map(|_| draw(&mut state, spread)).collect()
            };
            let scale = draw(&mut state, (-8, 8)).abs();
            let narrow =
                |v: &[f64]| -> Vec<f64> { v.iter().map(|&u| f64::from(u as f32)).collect() };
            for p in [f64::INFINITY, f64::NEG_INFINITY] {
                let [got, want] = over::<f64>(&x, &g, extreme(&x, p), scale);
                assert!(same(&got, &want), "{x:?} {g:?} {p} {scale}");
                if case % 2 == 0 {
                    let (x, g) = (narrow(&x), narrow(&g));
                    let scale = f64::from(scale as f32);
                    let [got, want] = over::<f32>(&x, &g, extreme(&x, p), scale);
                    assert!(same(&got, &want), "{x:?} {g:?} {p} {scale}");
                }
                if case % 6 == 2 && len > 1 {
                    let mut out = vec![0.0; len];
                    let settle = Nearest::of::<f64>().settle;
                    let left = bounded_slopes(
                        (&x, &g),
                        extreme(&x, p),
                        scale,
                        settle,
                        &mut Default::default(),
                        &mut out,
                    );
                    slots += len;
                    open += left.len();
                }
            }
        }
        assert!(open * 100 <= slots, "{open} of {slots} slopes left open");
    }

    #[test]
    fn extreme_values_and_count_slopes_are_rounded_once() {
        let mut state = 5;
        let round = (Nearest::of::<f64>().settle, rounding::<f64>());
        let round32 = (Nearest::of::<f32>().settle, rounding::<f32>());
        for _ in 0..4000 {
            let (v, c) = (draw(&mut state, (-300, 300)), draw(&mut state, (-300, 300)));
            let n = draw(&mut state, (-300, 300)).abs();
            let exact = |a: f64, b: f64| Total::of_products([(a, b)]).unwrap();
            let want = exact(v, c.abs()).quotient::<f64>(exact(n, 1.0));
            assert_eq!(
                scaled_quotient(v, c.abs(), n, round).to_bits(),
                want.to_bits()
            );
            let (v, c, n) = (v as f32 as f64, (c as f32 as f64).abs(), n as f32 as f64);
            if v.is_finite() && c.is_finite() && n.is_finite() && v != 0.0 && c > 0.0 && n > 0.0 {
                let want = exact(v, c).quotient::<f32>(exact(n, 1.0));
                assert_eq!(scaled_quotient(v, c, n, round32), f64::from(want));
            }
        }
        // A zero keeps its sign, an infinite norm takes each finite value to
        // a zero of its sign, and a factor of zero leaves `v (0 / n)`.
        assert_eq!(
            scaled_quotient(-0.0, 2.0, 3.0, round).to_bits(),
            (-0f64).to_bits()
        );
        assert_eq!(
            scaled_quotient(1.0, 1.0, f64::INFINITY, round32).to_bits(),
            0
        );
        assert!(scaled_quotient(f64::INFINITY, 0.0, 3.0, round).is_nan());
        // `x` over its count: the count does not move with it.
        let (x, g) = ([0.0, 2.0, -1.0, 0.0], [1.0, 3.0, -0.0, f64::INFINITY]);
        let mut out = [0.0; 4];
        extreme_slopes::<f64>((&x, &g), 0.0, 1.0, &mut Default::default(), &mut out);
        assert_eq!(out, [0.5, 1.5, 0.0, f64::INFINITY]);
        assert_eq!(out[2].to_bits(), 0);
        // At the largest magnitude an infinite incoming gradient is what its
        // terms make; short of it, its own infinity or its quotient.
        let (x, g) = ([3.0, -1.0, 2.0], [f64::INFINITY, 4.0, 1.0]);
        extreme_slopes::<f64>(
            (&x, &g),
            f64::INFINITY,
            1.0,
            &mut Default::default(),
            &mut out[..3],
        );
        assert!(out[0].is_nan());
        assert_eq!(&out[1..3], &[4.0 / 3.0, 1.0 / 3.0]);
        let (x, g) = ([3.0, -1.0, 2.0], [1.0, 4.0, f64::INFINITY]);
        extreme_slopes::<f64>(
            (&x, &g),
            f64::INFINITY,
            1.0,
            &mut Default::default(),
            &mut out[..3],
        );
        assert_eq!(&out[..3], &[f64::NEG_INFINITY, 4.0 / 3.0, f64::INFINITY]);
        // A cap of zero takes each finite term to zero, and each infinite
        // one to NaN.
        extreme_slopes::<f64>(
            (&x, &g),
            f64::INFINITY,
            0.0,
            &mut Default::default(),
            &mut out[..3],
        );
        assert!(out[0].is_nan() && out[2].is_nan());
        assert_eq!(out[1].to_bits(), 0);
        // A least magnitude of zero, with no floor, has no slope.
        extreme_slopes::<f64>(
            (&[0.0, 1.0], &[1.0, 1.0]),
            f64::NEG_INFINITY,
            1.0,
            &mut Default::default(),
            &mut out[..2],
        );
        assert!(out[..2].iter().all(|v| v.is_nan()));
    }
}
