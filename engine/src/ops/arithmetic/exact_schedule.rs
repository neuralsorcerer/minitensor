// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Learning-rate schedules, each rate the float64 nearest its formula's
//! exact value.
//!
//! A decayed rate `b γ^n` is settled from `γ^n` taken by squaring to more
//! limbs at each level, exactly wherever it can be on a halfway point; a
//! cosine-annealed rate from `cos(π t / T)` by its series, exact at the five
//! steps where that cosine is rational and never on a halfway point
//! elsewhere; a warmed-up rate `b t / W` as an exact ratio; and a
//! polynomially decayed rate from `(1 - t / T)^p` as `e^(-p log(T / (T - t)))`,
//! decided exactly where that power is rational. Taken in float64, each was
//! rounded several times: once for each multiplication of a power, and
//! `π t / T` before its cosine.

use super::activation::alternating;
use super::adam::{ALL, DIGITS, raised};
use super::levels::{Put, settled_ratio, settled_ratio_or};
use super::nearest::rounding;
use super::wide::{Wide, atanh_twice, exp_neg, log_2_wide, pi_wide, reciprocal};
use super::{Total, exact_ratio};
use crate::ops::arithmetic::rounded_once::gcd;

/// The divisor of a rate that is not a ratio.
const ONE: [([f64; 4], i32); 1] = [([1.0; 4], 0)];

/// A whole number, exactly.
fn wide_of(n: u64) -> Wide {
    Wide::cut(vec![n], 0, 1)
}

/// A whole number as two float64s that hold it exactly between them.
fn halves_of(n: u64) -> [f64; 2] {
    [(n >> 32 << 32) as f64, (n & 0xffff_ffff) as f64]
}

/// The float64 nearest `b γ^n`, for `b` and `γ` finite and at least zero:
/// settled from `γ^n` to more limbs at each level. Only a power whose odd
/// part has at most 54 bits can put the rate on a halfway point, and every
/// level holds all of such a power's digits, so the last level's value is
/// exact there. Far past the float64 range, zero or infinite outright.
/// `None` off those operands.
pub(crate) fn decayed(base: f64, gamma: f64, n: u64) -> Option<f64> {
    if !(base.is_finite() && base >= 0.0 && gamma.is_finite() && gamma >= 0.0) {
        return None;
    }
    if n == 0 || base == 0.0 || gamma == 1.0 {
        return Some(base);
    }
    if gamma == 0.0 {
        return Some(0.0);
    }
    let approx = base.log2() + n as f64 * gamma.log2();
    if approx.abs() > 1200.0 {
        return Some(if approx < 0.0 { 0.0 } else { f64::INFINITY });
    }
    let wides = |l: usize, put: &mut Put<'_>| {
        let power = raised(&Wide::of(gamma), n, l + 2);
        put(&power, &[(base, 0)], &[(base, 0)]);
    };
    Some(settled_ratio(
        &[],
        (&[], &[]),
        &wides,
        &ONE,
        rounding::<f64>(),
    ))
}

/// `cos(π n / d)` to `l` limbs, for `n / d` above zero and below a half:
/// the cosine series at `π n / d`, or past a quarter the sine series at
/// `π (d - 2n) / 2d`, so that neither is taken past `π / 4`, where neither
/// loses its relative accuracy to its alternating terms.
fn cos_pi(n: u64, d: u64, l: usize) -> Wide {
    let sine = u128::from(n) * 4 > u128::from(d);
    let (top, half) = if sine { (d - 2 * n, -1) } else { (n, 0) };
    let x = pi_wide(l + 1).times(&Wide::cut(vec![top], half, 1).over(d, l + 1), l + 1);
    let square = x.times(&x, l + 1);
    if sine {
        alternating(x, &square, |k| 2 * k * (2 * k + 1), l)
    } else {
        alternating(Wide::of(1.0), &square, |k| (2 * k - 1) * (2 * k), l)
    }
}

/// The float64 nearest `η + (b - η) (1 + cos(π t / T)) / 2`, for a step `t`
/// up to `T` and `b` and `η` finite: where `t / T` is 0, 1/3, 1/2, 2/3 or 1,
/// the five places the cosine is rational, the exact `η + (b - η) k / 4`;
/// elsewhere the cosine is irrational, so the rate is never on a halfway
/// point, and is settled from the cosine to more limbs at each level. `None`
/// off those operands.
pub(crate) fn annealed(base: f64, eta: f64, t: u64, period: u64) -> Option<f64> {
    if !(base.is_finite() && eta.is_finite() && t <= period && period > 0) {
        return None;
    }
    if base == eta {
        return Some(base);
    }
    let (n, d) = (u128::from(t), u128::from(period));
    let quarters = [
        (0, 1, 4.0),
        (3, 1, 3.0),
        (2, 1, 2.0),
        (3, 2, 1.0),
        (1, 1, 0.0),
    ];
    if let Some(&(.., k)) = (quarters.iter()).find(|&&(a, b, _)| a * n == b * d) {
        let exact = [([eta, 4.0 - k, 1.0, 1.0], -2), ([base, k, 1.0, 1.0], -2)];
        return Some(Total::of_scaled(&exact).rounded::<f64>());
    }
    // Past the half, `cos(π t / T) = -cos(π (T - t) / T)`.
    let (near, sign) = if 2 * n < d {
        (t, 1.0)
    } else {
        (period - t, -1.0)
    };
    let exact = [([base, 1.0, 1.0, 1.0], -1), ([eta, 1.0, 1.0, 1.0], -1)];
    let factors = [(sign * base, -1), (-sign * eta, -1)];
    let sizes = [(base.abs(), -1), (eta.abs(), -1)];
    let wides = |l: usize, put: &mut Put<'_>| {
        put(&cos_pi(near, period, l + 2), &factors, &sizes);
    };
    Some(settled_ratio(
        &exact,
        (&[], &[]),
        &wides,
        &ONE,
        rounding::<f64>(),
    ))
}

/// The float64 nearest `b t / W`, for a finite `b` and `W` above zero, as
/// an exact ratio; `None` for a `b` that is not finite.
pub(crate) fn warmed(base: f64, t: u64, steps: u64) -> Option<f64> {
    (base.is_finite() && steps > 0)
        .then(|| exact_ratio(&[base; 2], &halves_of(t), &halves_of(steps)))
}

/// `log(b / a)` to `l` limbs, for `a` from one to below `b`: `k log 2 - log r`
/// for `r = 2^k a / b` from one to below two, `log r` as
/// `2 atanh((r - 1) / (r + 1))`, its argument under a third.
fn log_ratio(a: u64, b: u64, l: usize) -> Wide {
    let mut r = wide_of(a).over(b, l);
    let k = 1 - r.top();
    r.e += k;
    let one = Wide::of(1.0);
    let z = (r.plus(&one, true, l)).times(&reciprocal(&r.plus(&one, false, l), l), l);
    (log_2_wide(l).times(&Wide::of(k as f64), l)).plus(&atanh_twice(&z, l), true, l)
}

/// `(a / b)^p` as `(c / d)^e` for a whole `e`, where it is rational, `a / b`
/// in lowest terms: `p` whole, or `e / 2^j` with `a` and `b` each a `2^j`-th
/// power. A `b` from two to below 2^64 is no fourth power after six square
/// roots, so the search ends there.
fn rational_power(mut a: u64, mut b: u64, mut p: f64) -> Option<(u64, u64, f64)> {
    while p.fract() != 0.0 {
        let (c, d) = (a.isqrt(), b.isqrt());
        if c * c != a || d * d != b {
            return None;
        }
        (a, b, p) = (c, d, 2.0 * p);
    }
    Some((a, b, p))
}

/// The float64 nearest `η + (b - η) (1 - t / T)^p`, for a step `t` from one
/// to below `T`, `b` and `η` finite and `p` finite and above zero: settled
/// from the power as `e^(-p log(T / (T - t)))` to more limbs at each level,
/// and on a halfway point, which only a rational power can put it on,
/// decided exactly where that power's digits number at most [`DIGITS`].
/// Where the power moves the rate by less than 2^-1199 it is `η`, the zero
/// of `b`'s sign for an `η` of zero. `None` off those operands.
pub(crate) fn polynomial(base: f64, end: f64, t: u64, steps: u64, power: f64) -> Option<f64> {
    let usual = base.is_finite() && end.is_finite() && power.is_finite() && power > 0.0;
    if !(usual && 0 < t && t < steps) {
        return None;
    }
    if base == end {
        return Some(base);
    }
    let common = gcd(steps - t, steps);
    let (a, b) = ((steps - t) / common, steps / common);
    // `p log(T / (T - t))` to a few ulps: past a half, `log1p` would take
    // `-t / T` near -1, where its argument has lost the digits that matter.
    let log = if 2 * t <= steps {
        -(-(t as f64) / steps as f64).ln_1p()
    } else {
        (steps as f64 / (steps - t) as f64).ln()
    };
    let approx = power * log;
    if approx * std::f64::consts::LOG2_E > 1200.0 + base.abs().max(end.abs()).log2() {
        return Some(if end == 0.0 { base * 0.0 } else { end });
    }
    let exact = [([end, 1.0, 1.0, 1.0], 0)];
    let factors = [(base, 0), (-end, 0)];
    let sizes = [(base.abs(), 0), (end.abs(), 0)];
    let wides = |l: usize, put: &mut Put<'_>| {
        let l = l + 3;
        let y = log_ratio(a, b, l).times(&Wide::of(power), l);
        put(&exp_neg(&y, approx, l), &factors, &sizes);
    };
    // `η + (b - η) c^e / d^e` over `d^e`, in whole numbers.
    let decide = |_: (f64, f64), _: bool| {
        let (c, d, e) = rational_power(a, b, power)?;
        if f64::from(64 - d.leading_zeros()) * e > DIGITS {
            return None;
        }
        let (top, bottom) = (
            raised(&wide_of(c), e as u64, ALL),
            raised(&wide_of(d), e as u64, ALL),
        );
        let mut terms: Vec<_> = (bottom.parts(1.0, 0))
            .map(|(part, at)| ([end, part, 1.0, 1.0], at))
            .collect();
        for (part, at) in top.parts(1.0, 0) {
            terms.extend([([base, part, 1.0, 1.0], at), ([-end, part, 1.0, 1.0], at)]);
        }
        let divisor: Vec<_> = (bottom.parts(1.0, 0))
            .map(|(part, at)| ([part, 1.0, 1.0, 1.0], at))
            .collect();
        Some(rounding::<f64>()(
            Total::of_scaled(&terms),
            Total::of_scaled(&divisor),
        ))
    };
    Some(settled_ratio_or(
        &exact,
        (&[], &[]),
        &wides,
        &ONE,
        rounding::<f64>(),
        &decide,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::wide::pair_of;
    use super::*;

    const TINY: f64 = f64::from_bits(1);

    #[test]
    fn rational_powers_are_found_and_only_those() {
        assert_eq!(rational_power(1, 4, 0.5), Some((1, 2, 1.0)));
        assert_eq!(rational_power(9, 16, 1.5), Some((3, 4, 3.0)));
        assert_eq!(rational_power(1, 1 << 16, 0.0625), Some((1, 2, 1.0)));
        assert_eq!(rational_power(7, 10, 2.0), Some((7, 10, 2.0)));
        assert_eq!(rational_power(3, 4, 0.5), None);
        assert_eq!(rational_power(1, 4, 0.25), None);
        assert_eq!(rational_power(1, 2, 0.1), None);
    }

    #[test]
    fn decayed_rates_take_halfway_points_to_even() {
        // `b 2^-1075` for an odd `b`: halfway between two subnormals.
        assert_eq!(decayed(3.0, 0.5, 1075), Some(2.0 * TINY));
        assert_eq!(decayed(5.0, 0.5, 1075), Some(2.0 * TINY));
        assert_eq!(decayed(7.0, 0.5, 1075), Some(4.0 * TINY));
        assert_eq!(decayed(1.0, 0.5, 1075), Some(0.0));
        assert_eq!(decayed(1.0, 0.5, 1 << 40), Some(0.0));
        assert_eq!(decayed(1.0, 2.0, 1100), Some(f64::INFINITY));
        assert_eq!(decayed(TINY, 2.0, 2000), Some(2f64.powi(926)));
        // Seven roundings of 0.9 made this one ulp more.
        assert_eq!(decayed(1.0, 0.9, 7), Some(0.478_296_900_000_000_1));
        assert_eq!(decayed(0.25, 0.0, 3), Some(0.0));
        assert_eq!(decayed(-1.0, 0.9, 7), None);
        assert_eq!(decayed(1.0, f64::NAN, 7), None);
    }

    #[test]
    fn the_cosine_and_the_logarithm_hold_their_digits() {
        for (n, d) in [(1, 7), (2, 7), (3, 7), (1, 100), (49, 100), (1, 1 << 60)] {
            let cosine = pair_of(&cos_pi(n, d, 3), false);
            // Past a quarter, as a sine, whose argument keeps its digits.
            let pi = std::f64::consts::PI;
            let want = if 4 * n > d {
                (pi * (d - 2 * n) as f64 / (2 * d) as f64).sin()
            } else {
                (pi * n as f64 / d as f64).cos()
            };
            assert!(
                (cosine.0 - want).abs() <= 2.0 * f64::EPSILON * want,
                "{n}/{d}"
            );
        }
        // Near a half the cosine is small, and keeps its relative digits.
        let d = 1u64 << 60;
        let small = pair_of(&cos_pi(d / 2 - 1, d, 3), false).0;
        let want = std::f64::consts::PI / d as f64;
        assert!((small - want).abs() <= 4.0 * f64::EPSILON * want);
        for (a, b) in [
            (1, 2),
            (3, 4),
            (999, 1000),
            (1, 1 << 63),
            ((1 << 62) - 1, 1 << 62),
        ] {
            let log = pair_of(&log_ratio(a, b, 3), false).0;
            let want = if b > 2 * a {
                (b as f64 / a as f64).ln()
            } else {
                ((b - a) as f64 / a as f64).ln_1p()
            };
            assert!((log - want).abs() <= 2.0 * f64::EPSILON * want, "{a}/{b}");
        }
    }

    #[test]
    fn rational_rates_are_exact() {
        // Three quarters of `1 + 2^-52`, halfway between two floats.
        let base = 1.0 + f64::EPSILON;
        assert_eq!(annealed(base, 0.0, 2, 6), Some(0.75 + f64::EPSILON));
        assert_eq!(annealed(base, 0.0, 3, 6), Some(0.5 + f64::EPSILON / 2.0));
        assert_eq!(annealed(base, 0.0, 6, 6), Some(0.0));
        assert_eq!(annealed(base, 0.5, 0, 6), Some(base));
        assert_eq!(annealed(0.5, 0.5, 1, 7), Some(0.5));
        // `9 2^-1074 / 6`, halfway between the two least subnormals.
        assert_eq!(warmed(9.0 * TINY, 1, 6), Some(2.0 * TINY));
        assert_eq!(warmed(1.0, 1, 3), Some(1.0 / 3.0));
        assert_eq!(warmed(1.0, u64::MAX - 1, u64::MAX), Some(1.0));
        // `(1/4)^(1/2)` puts the rate halfway between 1 and the next float.
        assert_eq!(polynomial(2.0, f64::EPSILON, 3, 4, 0.5), Some(1.0));
        // Halves, as `(1/2)^1`, `(1/4)^(1/2)` and `(1/16)^(1/4)`, of odd
        // multiples of the least subnormal: halfway points, to even. Taken
        // from the power's series alone, each fell on the odd side.
        assert_eq!(polynomial(3.0 * TINY, 0.0, 1, 2, 1.0), Some(2.0 * TINY));
        assert_eq!(polynomial(7.0 * TINY, 0.0, 3, 4, 0.5), Some(4.0 * TINY));
        assert_eq!(polynomial(11.0 * TINY, 0.0, 15, 16, 0.25), Some(6.0 * TINY));
        assert_eq!(polynomial(15.0 * TINY, 0.0, 12, 16, 0.5), Some(8.0 * TINY));
        assert_eq!(polynomial(1.0, 0.0, 1, 2, 3.0), Some(0.125));
        assert_eq!(polynomial(1.0, 0.25, 1, 10, 1e300), Some(0.25));
        assert_eq!(polynomial(1.0, 0.0, 1, 10, 1e300), Some(0.0));
        assert_eq!(polynomial(1.0, 0.0, 0, 10, 2.0), None);
    }
}
