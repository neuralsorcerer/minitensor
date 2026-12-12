// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `erfcx(x) = e^x² erfc(x)` and its slope, `2x erfcx(x) - 2/√π`: each the
//! float nearest its exact value.
//!
//! With `E = e^x²` and `T = 2/√π x Σ (2x²)^n / (2n + 1)!!`, which is `E
//! erf(x)`, `erfcx(x)` is `E - T`, and at `-x` it is `E + T`, nothing
//! cancelling. Below 3 the pairs take it so, the cancellation of `E - T`
//! growing the bound by `(E + T) / (E - T)`, some 2^16.5 at most; from 3 to
//! 27.5 it is `erfc`'s continued fraction over `√π`; past that the asymptotic
//! series `1/(x √π) Σ (-1)^k (2k - 1)!! / (2x²)^k`, alternating, its terms
//! falling to where they turn near `k = x²`, so that what is left out is
//! under the first term it leaves out. Below -3 it is `2E - erfcx(-x)`, `E`
//! as `p 2^n`. The slope is the series' own: `2x E - (2x T + 2/√π)` below 3,
//! `-(2/√π) (1 - xF)` from the fraction, where `1 - xF` is `N / A` for a third
//! chain `N` of one sign, and past it `2/√π` times the series without its
//! first term. Each is settled by a bound on what its pairs may lack, and
//! where the bound cannot say, in whole numbers: `E ∓ T` as one number, as
//! wide as its cancellation takes, or past where the series' least term
//! falls below the limbs kept, its even and odd terms apart.

use super::super::wide::exp_series;
use super::*;

/// Past this the asymptotic series: the fraction is measured to it.
const FAR: f64 = 27.5;

/// Past this `erfcx(x)` is `1 / (x √π)` and its slope `-1 / (x² √π)`, the
/// series' next terms under 2^-119 of them.
const LEADING: f64 = 1_152_921_504_606_846_976.0;

one_copy! {
    /// See [`erfcx_inner`].
    fn erfcx_parts = erfcx_inner(x: f64, slope: bool) -> Option<(Pair, i32, f64)>
}

/// `(p, n, share)`: `erfcx(x)`, or with `slope` its slope, as `p 2^n`
/// within a relative `share` of it, for a finite `x`; None from -27.5 down,
/// where both lie past the floats' range.
#[inline(always)]
fn erfcx_inner<const FMA: bool>(x: f64, slope: bool) -> Option<(Pair, i32, f64)> {
    let share = power_of_two(-93);
    if x <= -FAR {
        return None;
    }
    if x >= LEADING {
        // `x` as `s 2^e`, `s` in `[1, 2)`, so that neither `1 / x` nor its
        // square leaves the floats' range.
        let e = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        let s = Pair(x * power_of_two(-e), 0.0);
        let lead = FRAC_1_SQRT_PI.div::<FMA>(s);
        return Some(if slope {
            (lead.div::<FMA>(s).neg(), -2 * e, share)
        } else {
            (lead, -e, share)
        });
    }
    if x >= FAR {
        let square = Pair(x * x, error_of::<FMA>(x, x, x * x));
        let inverse = Pair(0.5, 0.0).div::<FMA>(square);
        // The series without its first term, `-1/(2x²) + 3/(4x⁴) - ...`, to
        // where a term falls under 2^-107 of the first.
        let (mut term, mut tail) = (inverse, inverse.neg());
        let mut k = 2.0;
        loop {
            term = term
                .mul::<FMA>(inverse)
                .mul::<FMA>(Pair(2.0 * k - 1.0, 0.0));
            if term.0 < power_of_two(-107) * inverse.0 {
                break;
            }
            tail = tail.add(if k % 2.0 == 0.0 { term } else { term.neg() });
            k += 1.0;
        }
        return Some(if slope {
            (FRAC_2_SQRT_PI.mul::<FMA>(tail), 0, share)
        } else {
            let sum = Pair(1.0, 0.0).add(tail);
            (
                FRAC_1_SQRT_PI.mul::<FMA>(sum).div::<FMA>(Pair(x, 0.0)),
                0,
                share,
            )
        });
    }
    if x >= ERF_SPLIT {
        let (a, b, n) = erfc_chains::<FMA>(Pair(x, 0.0));
        return Some(if slope {
            // The fraction's own error, measured under 2^-106.4 of it, is
            // `2x²` times as much of the slope.
            let grown = share + (2.0 * x * x + 4.0) * power_of_two(-106);
            (FRAC_2_SQRT_PI.mul::<FMA>(n.div::<FMA>(a)).neg(), 0, grown)
        } else {
            (FRAC_1_SQRT_PI.mul::<FMA>(b.div::<FMA>(a)), 0, share)
        });
    }
    let m = x.abs();
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    if m < ERF_SPLIT {
        let rise = exp_pair::<FMA>(square);
        let twice = Pair(2.0 * square.0, 2.0 * square.1);
        let part = FRAC_2_SQRT_PI
            .mul::<FMA>(Pair(m, 0.0))
            .mul::<FMA>(erf_sum::<FMA>(twice));
        let double = Pair(2.0 * m, 0.0);
        if x < 0.0 {
            let value = rise.add(part);
            if !slope {
                return Some((value, 0, share));
            }
            let s = double.mul::<FMA>(value).add(FRAC_2_SQRT_PI).neg();
            return Some((s, 0, share));
        }
        if !slope {
            let value = rise.add(part.neg());
            return Some((value, 0, share * (rise.0 + part.0) / value.0));
        }
        let up = double.mul::<FMA>(rise);
        let down = double.mul::<FMA>(part).add(FRAC_2_SQRT_PI);
        let s = up.add(down.neg());
        return Some((s, 0, share * (up.0 + down.0) / s.0.abs()));
    }
    // Below -3: `2E - F / √π` and `-(4m E + (2/√π) (1 - mF))`, `E = p 2^n`
    // with `n` past twelve, the fraction's parts taken 2^n down.
    let (p, n) = exp_split::<FMA>(square);
    let (a, b, chain) = erfc_chains::<FMA>(Pair(m, 0.0));
    let down = |v: Pair| Pair(v.0 * power_of_two(-n), v.1 * power_of_two(-n));
    if !slope {
        let fraction = down(FRAC_1_SQRT_PI.mul::<FMA>(b.div::<FMA>(a)));
        return Some((Pair(2.0 * p.0, 2.0 * p.1).add(fraction.neg()), n, share));
    }
    let rest = down(FRAC_2_SQRT_PI.mul::<FMA>(chain.div::<FMA>(a)));
    let lift = Pair(4.0 * m, 0.0).mul::<FMA>(p);
    Some((lift.add(rest).neg(), n, share))
}

/// About `log2` of the slope's size from -27.5 down, `4m e^m²`, within far
/// less than [`far_product`]'s margins of it.
fn far_size(m: f64) -> f64 {
    m * m * LOG2_E.0 + (4.0 * m).log2()
}

/// `erfcx(x)` settled: NaN itself, zero at `+inf`, infinite at `-inf` and
/// from -27.5 down, and from [`erfcx_parts`] by its bound.
#[inline(always)]
pub(super) fn erfcx_value<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x == f64::INFINITY {
        return Some(0.0);
    }
    let Some((p, n, share)) = erfcx_parts::<FMA>(x, false) else {
        return Some(f64::INFINITY);
    };
    settle_scaled(p, n, share)
}

/// `g` times the slope of `erfcx`, settled: at `+inf` the limit from below,
/// `-0`; at `-inf` and from -27.5 down, the product's infinity or zero where
/// it lies far outside the floats, and the whole numbers between, where a
/// small `g` brings it back into range; and from [`erfcx_parts`] by its
/// bound.
#[inline(always)]
pub(super) fn erfcx_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x + g);
    }
    if x.is_infinite() {
        return Some(if x > 0.0 { -0.0 } else { f64::NEG_INFINITY } * g);
    }
    let Some((p, n, share)) = erfcx_parts::<FMA>(x, true) else {
        return far_product(g, far_size(-x), -1.0);
    };
    times_scaled::<FMA>(p, n, g, share)
}

/// `e^y` to `l` limbs for `y` from zero, `approx` within a few ulps of it:
/// `2^k e^r`, `r = y - k log 2` from `log 2` to under `log 4` for `k` two
/// short of `approx / log 2`, or below `log 4` `y` itself.
fn exp_rising(y: &Wide, approx: f64, l: usize) -> Wide {
    let k = ((approx * LOG2_E.0).floor() - 1.0).max(0.0);
    let r = y.plus(&log_2_wide(l).times(&Wide::of(k), l), true, l);
    let mut u = exp_series(&r, l);
    u.e += k as i64;
    u
}

/// `e^m² ∓ 2/√π m Σ (2m²)^n / (2n + 1)!!` for `m` from zero to 38.5, minus
/// with `minus`, `erfcx(m)`, else `erfcx(-m)`, to `l` limbs: the two taken
/// past the bits their difference cancels, `1.45 m²` of them, so that it is
/// within some 2^-(64 l - 88) of itself.
fn series_wide(m: f64, minus: bool, l: usize) -> Wide {
    let extra = if minus {
        (1.45 * m * m / 64.0) as usize + 2
    } else {
        1
    };
    let wide = l + extra;
    let x = Wide::of(m);
    let square = x.times(&x, wide);
    let mut twice = square.clone();
    twice.e += 1;
    let mut root = inverse_sqrt_wide(&pi_wide(wide + 1), FRAC_1_SQRT_PI.0, wide);
    root.e += 1;
    let part = gauss_sum_wide(&twice, 2.0 * m * m, wide)
        .times(&x, wide)
        .times(&root, wide);
    exp_rising(&square, m * m, wide).plus(&part, minus, l)
}

/// The asymptotic series' even and odd terms apart, each a positive number
/// to `l` limbs, `[Σ even, Σ odd]`, for `x` where its least term, near
/// `e^-x²`, is far below them: to where a term falls under 2^-(64 l + 24)
/// of the third, `3 / (4x⁴)`, the least of the parts the value and slope
/// take, under which is all the alternating series may lack.
fn asymptotic_wide(x: f64, l: usize) -> [Wide; 2] {
    // `1 / (2x²)` from `1 / x`, whose float is never zero.
    let reciprocal = inverse_wide(&Wide::of(x), 1.0 / x, l + 1);
    let mut inverse = reciprocal.times(&reciprocal, l + 1);
    inverse.e -= 1;
    let mut parts = [Wide::of(1.0), Wide::of(0.0)];
    let (mut term, mut least) = (Wide::of(1.0), 0);
    for k in 1u64.. {
        term = term
            .times(&inverse, l + 1)
            .times(&Wide::of((2 * k - 1) as f64), l + 1);
        if k > 2 && term.top() < least {
            break;
        }
        if k == 2 {
            least = term.top() - 64 * l as i64 - 24;
        }
        let side = (k % 2) as usize;
        parts[side] = parts[side].plus(&term, false, l + 1);
    }
    parts
}

/// Whether the asymptotic series serves `x` at `l` limbs: past 8, where
/// its least term, near `e^-x²`, lies far below 2^-(64 l + 24) of its
/// third, near `1 / x⁴`, so that it stops before its terms turn.
fn far_enough(x: f64, l: usize) -> bool {
    x > 8.0 && 1.44 * x * x >= 64.0 * l as f64 + 40.0 + 4.0 * x.log2()
}

/// `erfcx(x)` in whole numbers for a finite `x` above -27.5.
pub(super) fn exact_erfcx(x: f64, round: Quotient) -> f64 {
    if !x.is_finite() || x <= -FAR {
        return erfcx_value::<false>(x).unwrap_or(f64::NAN);
    }
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        if far_enough(x, l) {
            let [even, odd] = asymptotic_wide(x, l);
            // `1 / (x √π)`.
            let scale = inverse_sqrt_wide(&pi_wide(l + 1), FRAC_1_SQRT_PI.0, l + 1)
                .times(&inverse_wide(&Wide::of(x), 1.0 / x, l + 1), l + 1);
            put(&even.times(&scale, l), &[(1.0, 0)], &[(1.0, 0)]);
            put(&odd.times(&scale, l), &[(-1.0, 0)], &[(1.0, 0)]);
            return;
        }
        put(&series_wide(x.abs(), x >= 0.0, l), &[(1.0, 0)], &[(1.0, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `g` times `erfcx`'s slope in whole numbers for a finite `x`, from -38.5
/// up -- below it no `g` brings the product into range.
pub(super) fn exact_erfcx_slope(x: f64, g: f64, round: Quotient) -> f64 {
    if !x.is_finite() || x <= -38.5 {
        return erfcx_slope::<false>(x, g).unwrap_or(f64::NAN);
    }
    let size = [(g.abs(), 0)];
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let mut two_over_root = inverse_sqrt_wide(&pi_wide(l + 1), FRAC_1_SQRT_PI.0, l + 1);
        two_over_root.e += 1;
        if far_enough(x, l) {
            let [even, odd] = asymptotic_wide(x, l);
            let even = even.plus(&Wide::of(1.0), true, l + 1);
            put(&even.times(&two_over_root, l), &[(g, 0)], &size);
            put(&odd.times(&two_over_root, l), &[(-g, 0)], &size);
            return;
        }
        let m = x.abs();
        let value = series_wide(m, x >= 0.0, l);
        let double = Wide::of(2.0 * m);
        // `2x erfcx(x) - 2/√π`: below zero both of one sign.
        let sign = if x < 0.0 { -g } else { g };
        put(&value.times(&double, l), &[(sign, 0)], &size);
        put(&two_over_root, &[(-g, 0)], &size);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}
