// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `erfinv` of a float64, and its slope, each the float nearest its exact
//! value.
//!
//! The inverse is AS241's estimate and one Newton step on `erf(y) = |x|`
//! whose residual is a pair -- `erf`'s series, or `erfc`'s fraction against
//! `1 - |x|`, which is exact there -- settled by a bound on what the step
//! may lack. Where the bound does not say, the float nearest the inverse is
//! the one whose neighbouring halfway points have `erf` either side of
//! `|x|`, each compared in whole numbers as wide as it takes.
//!
//! The slope `√π/2 e^y²` is the inverse's pair squared and exponentiated;
//! where that does not settle, the inverse to as many limbs as it takes, by
//! Newton's iteration in whole numbers.

use super::*;
use crate::ops::gaussian::erf_inverse_estimate;

/// `√π / 2` as a pair, within 2^-107 of itself: `erfinv'(0)`.
const HALF_SQRT_PI: Pair = Pair(0.886_226_925_452_758, -3.833_293_249_912_899_3e-17);

/// 2^-499: below this in size `erfinv(x)` is `√π/2 x`, its `x³` term, `π/12
/// x²` of it, under 2^-998 of it: a pair's product, settled.
const LINEAR: f64 = f64::from_bits(0x20c0_0000_0000_0000);

one_copy! {
    /// See [`erfinv_pair_inner`].
    fn erfinv_pair = erfinv_pair_inner(m: f64) -> (Pair, f64)
}

/// `(y, bound)`: `erfinv(m)` for `m` from [`LINEAR`] to below one as a pair
/// `y` within `bound` of it. One Newton step from AS241's estimate `y0`,
/// within some 4 ulps: the residual `erf(y0) - m` a pair -- from `erf`'s
/// series below 3, within 2^-96 of `erf(y0)`, which is `m` to within some
/// ulps, and past it `(1 - m) - erfc(y0)`, the subtraction exact and the
/// fraction within 2^-95.5 of `erfc(y0)` -- over `erf'(y0) = 2/√π e^-y0²` in
/// floats, within `(y0² + 4) 2^-53` of itself. The step is a few ulps of
/// `y0`, within `(y0² + 6) 2^-53` of what the residual gives, and Newton's
/// own leaves at most `y0 step²` beside it, as `erf''/erf' = -2y`.
#[inline(always)]
fn erfinv_pair_inner<const FMA: bool>(m: f64) -> (Pair, f64) {
    let y0 = erf_inverse_estimate(m);
    let square = Pair(y0 * y0, error_of::<FMA>(y0, y0, y0 * y0));
    let (residual, slack) = if y0 < ERF_SPLIT {
        let e = erf_below::<FMA>(y0, square);
        (e.add(Pair(-m, 0.0)), m * power_of_two(-94))
    } else {
        let tail = 1.0 - m;
        let c = erfc_above::<FMA>(y0, square);
        (Pair(tail, 0.0).add(c.neg()), tail * power_of_two(-93))
    };
    let slope = FRAC_2_SQRT_PI.0 * (-square.0).exp();
    let step = -(residual.0 + residual.1) / slope;
    let y = Pair(y0, 0.0).add(Pair(step, 0.0));
    let rounding = step.abs() * (square.0 + 8.0) * power_of_two(-53);
    (
        y,
        (slack / slope + rounding) * 1.01 + 2.0 * y0 * step * step,
    )
}

/// `erfinv(x)` settled: NaN past ±1, the infinities at ±1, a zero and a NaN
/// themselves; below [`LINEAR`] in size `√π/2 x`, scaled up and settled
/// into the subnormals; and otherwise [`erfinv_pair`]'s pair by its bound.
#[inline(always)]
pub(super) fn erfinv_value<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m == 0.0 {
        return Some(x);
    }
    if m >= 1.0 {
        return Some(if m == 1.0 {
            f64::INFINITY.copysign(x)
        } else {
            f64::NAN
        });
    }
    if m < LINEAR {
        let p = HALF_SQRT_PI.mul::<FMA>(Pair(m * power_of_two(600), 0.0));
        return settle_scaled(p, -600, power_of_two(-100)).map(|v| v.copysign(x));
    }
    let (y, bound) = erfinv_pair::<FMA>(m);
    settle(y, bound / y.0).map(|v| v.copysign(x))
}

/// `g erfinv'(x) = g √π/2 e^y²` for `y = erfinv(x)`, settled: NaN past ±1
/// and `g` times infinity at ±1; below [`LINEAR`] in size `g √π/2`, `e^y²`
/// there within 2^-996 of one; otherwise from [`erfinv_pair`]'s `y`, its
/// square a pair within `2y` of `y`'s bound and 2^-103 more of itself,
/// which is what `e^y²` may lack of itself, beside the exponential's own
/// 2^-100.
#[inline(always)]
pub(super) fn erfinv_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let m = x.abs();
    if m >= 1.0 {
        return Some(if m == 1.0 {
            g * f64::INFINITY
        } else {
            f64::NAN
        });
    }
    if m < LINEAR {
        return times_settled::<FMA>(HALF_SQRT_PI, g, power_of_two(-100));
    }
    let (y, bound) = erfinv_pair::<FMA>(m);
    let square = y.mul::<FMA>(y);
    let moved = 2.0 * y.0 * bound * 1.01 + square.0 * power_of_two(-103);
    let slope = HALF_SQRT_PI.mul::<FMA>(exp_pair::<FMA>(square));
    times_settled::<FMA>(slope, g, moved * 1.01 + power_of_two(-98))
}

/// `√π / 2` to `l` limbs, `π` over the root of `π`, twice.
fn half_sqrt_pi_wide(l: usize) -> Wide {
    let pi = pi_wide(l + 1);
    let mut half = pi.times(&inverse_sqrt_wide(&pi, FRAC_1_SQRT_PI.0, l + 1), l);
    half.e -= 1;
    half
}

/// The float64 nearest `erfinv(m)` for `m` above zero and below one, and
/// whether `erfinv(m)` lies below it: from AS241's estimate, within some 4
/// ulps, the side of `y` and then of the halfway point that way, by the sign
/// of `erf - m` there in whole numbers -- times 2^1000, so that a difference
/// among the subnormals keeps its sign -- until `erfinv(m)` lies between
/// `y` and that point. `erf` of a float is never one, but at zero.
fn erfinv_bracket(m: f64) -> (f64, bool) {
    let above = |t: &Wide, near: f64| {
        let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
            put(&erf_wide_at(t, near, l), &[(1.0, 0)], &[(1.0, 0)]);
        };
        let difference = settled_total(
            &[([-m, 1.0, 1.0, 1.0], 0)],
            (&[], &[]),
            &wides,
            power_of_two(-1000),
            nearest_f64,
        );
        difference > 0.0
    };
    let mut y = erf_inverse_estimate(m);
    loop {
        let below = above(&Wide::of(y), y);
        let neighbour = if below { y.next_down() } else { y.next_up() };
        let mut middle = Wide::of(y).plus(&Wide::of(neighbour), false, 3);
        middle.e -= 1;
        if above(&middle, y) != below {
            return (y, below);
        }
        y = neighbour;
    }
}

/// `erfinv(x)` in whole numbers for `0 < |x| < 1`: the float64 nearest it
/// and its side, from [`erfinv_bracket`], moved towards it by far less than
/// any gap, and that rounded -- the float64 itself, or where that is a
/// float32 halfway point the float32 on its side: no other halfway point
/// lies between the float64 nearest a value and the value.
pub(super) fn exact_erfinv(x: f64, round: Quotient) -> f64 {
    let m = x.abs();
    if m.is_nan() || m == 0.0 || m >= 1.0 {
        return erfinv_value::<false>(x).unwrap_or(f64::NAN);
    }
    let (y, below) = erfinv_bracket(m);
    let place = ((y.to_bits() >> 52) as i32) - 1023;
    let side = if below { -1.0 } else { 1.0 };
    let sign = 1f64.copysign(x);
    ratio(
        &[
            ([sign * y, 1.0, 1.0, 1.0], 0),
            ([sign * side, 1.0, 1.0, 1.0], place - 200),
        ],
        &[([1.0, 1.0, 1.0, 1.0], 0)],
        round,
    )
}

/// `erfinv(m)` for `m` from zero to below one to `l` limbs: Newton's
/// iteration on `erf` from `start`, the float64 nearest it, each step the
/// distance between `erf(y)` and `m` times `√π/2 e^y²`, taken off or put on
/// as `erf(y)` lies above or below `m`. Each step squares the relative
/// error, within `y²` of it, but for `erf`'s own, a relative 2^-(64 l - 90)
/// of `erf(y)`, over `y erf'(y)`: 2^47.4 at most, near 6, so within a
/// relative 2^-(64 l - 138) in all.
fn erfinv_wide(m: f64, start: f64, l: usize) -> Wide {
    let target = Wide::of(m);
    let half_root = half_sqrt_pi_wide(l);
    let mut y = Wide::of(start);
    for _ in 0..(64 * l / 40).ilog2() + 2 {
        let value = erf_wide_at(&y, start, l);
        let square = y.times(&y, l);
        let growth = inverse_wide(
            &exp_neg(&square, start * start, l),
            (start * start).exp(),
            l,
        );
        let high = value.exceeds(&target);
        let residual = if high {
            value.plus(&target, true, l)
        } else {
            target.plus(&value, true, l)
        };
        y = y.plus(&residual.times(&growth, l).times(&half_root, l), high, l);
    }
    y
}

/// `g erfinv'(x)` in whole numbers, `g √π/2 e^y²` for `y = erfinv(x)` to two
/// limbs more than the total, from [`erfinv_wide`]: within a relative
/// 2^-(64 l - 10) of itself, so `e^y²` within 2^-(64 l - 16).
pub(super) fn exact_erfinv_slope(x: f64, g: f64, round: Quotient) -> f64 {
    let m = x.abs();
    if m.is_nan() || m >= 1.0 {
        return erfinv_slope::<false>(x, g).unwrap_or(f64::NAN);
    }
    let start = erfinv_bracket(m).0;
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let y = erfinv_wide(m, start, l + 2);
        let square = y.times(&y, l + 2);
        let growth = inverse_wide(
            &exp_neg(&square, start * start, l + 2),
            (start * start).exp(),
            l + 1,
        );
        put(
            &growth.times(&half_sqrt_pi_wide(l + 1), l),
            &[(g, 0)],
            &[(g.abs(), 0)],
        );
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}
