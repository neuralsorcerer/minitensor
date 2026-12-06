// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `x ** y` of two float64s, the float nearest the exact power.
//!
//! IEEE's table answers where an operand is a zero, an infinity or a NaN, or
//! `x` is one, each answer exact, and a negative `x` to a power that is not
//! whole is NaN; a whole `y` is the whole power, by [`integer_power_of`].
//! Any other power is of a positive `x`, `e^(y log x)`: `log x` as
//! `k log 2 + log1p(m - 1)` for `x = m 2^k`, `m` near one, a pair; times
//! `y`; and `e` of that from [`exp_split`], settled by a bound that grows
//! with `y log x`, the product's error turned by the exponential into its
//! own, relatively.
//!
//! Where the bound cannot say, the power is rational or it is not. For
//! `y = n / 2^k`, `n` odd, `x^y` is rational exactly where `x^(1 / 2^k)` is:
//! where `x` is a power of two whose exponent `2^k` divides, or, `k` at most
//! five -- the `2^6`-th root of a 53-bit odd part is below two -- a float
//! whose `k` square roots are each exact. It is then a power of two, or that
//! root to the whole power `n`, rounded as whole powers are, a halfway point
//! among them. Any other power is irrational, never a halfway point, and is
//! taken in whole numbers to as many limbs as its rounding needs, `log m` as
//! `2 atanh((m - 1) / (m + 1))`.

use super::super::wide::exp_series;
use super::*;
use crate::ops::arithmetic::exact_product::{integer_power_of, whole_exponent};

/// `x ** y` where it does not follow from `e^(y log x)` for a positive `x`:
/// one at a zero `y` or an `x` of one, NaN beside a NaN, a whole `y`'s whole
/// power, IEEE's zeros and infinities at an infinite `y` and at a zero or
/// infinite `x` -- one for `x = -1` to an infinite power -- NaN for a finite
/// negative `x` to a power that is not whole, and one for `x = -1` to an
/// even power past 2^63. None for a finite nonzero `x` other than `±1` and
/// a finite `y` that is not whole -- or is, past 2^63, and so even -- whose
/// power is that of `|x|`.
#[inline(always)]
pub(super) fn pow_special<T: Output>(x: f64, y: f64) -> Option<T> {
    if y == 0.0 || x == 1.0 {
        return Some(T::narrow(1.0));
    }
    if x.is_nan() || y.is_nan() {
        // The NaN operand itself, as arithmetic passes one on.
        return Some(T::narrow(x + y));
    }
    if let Some(n) = whole_exponent(y) {
        return Some(integer_power_of::<T>(x, n));
    }
    // `y` is not an odd whole number from here, and no power is negative.
    let m = x.abs();
    if y.is_infinite() || m == 0.0 || m.is_infinite() {
        let large = (m > 1.0) == (y > 0.0);
        let value = if m == 1.0 {
            1.0
        } else if large {
            f64::INFINITY
        } else {
            0.0
        };
        return Some(T::narrow(value));
    }
    if x < 0.0 && y.abs() < 2f64.powi(63) {
        return Some(T::narrow(invalid(x)));
    }
    // `-1` to an even power past 2^63.
    (m == 1.0).then(|| T::narrow(1.0))
}

/// The NaN an invalid operation makes on this machine, as the square root of
/// a negative number does: `0 / 0` of a zero formed from `x` at run time,
/// which nothing folds into a constant. A NaN `x` is itself.
// `x - x` and `zero / zero` are the point: an invalid operation, performed.
#[allow(clippy::eq_op)]
fn invalid(x: f64) -> f64 {
    let zero = x - x;
    zero / zero
}

/// The scaling a square-root chain is taken at below 2^-900: 2^960, which
/// 2^5 divides 960 times over, so that the chain's roots and squares stay
/// normal and `x` stays a float's `2^k`-th power exactly where it was.
const LIFT: i32 = 960;

/// `x ** y` for a positive, finite `x` other than one and a finite `y` that
/// is not whole, where it is rational -- for `y = n / 2^k`, `n` odd, `2^(e n
/// / 2^k)` for `x = 2^e` and `2^k` dividing `e`, or a float's `2^k`-th power
/// to `k` five, that float to the whole power `n` -- rounded to `T`. None
/// where it is irrational.
fn exact_power<T: Output>(x: f64, y: f64) -> Option<T> {
    let bits = y.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    if field == 0 {
        // A subnormal `y` has some 1000 bits past its point.
        return None;
    }
    let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
    let zeros = significand.trailing_zeros();
    let k = 1075 - field - zeros as i32;
    if k <= 0 {
        return None;
    }
    let n = (significand >> zeros) as i64 * if y < 0.0 { -1 } else { 1 };
    let (lifted, lift) = if x < 2f64.powi(-900) {
        (x * power_of_two(LIFT), LIFT)
    } else {
        (x, 0)
    };
    let x_bits = lifted.to_bits();
    if x_bits & ((1 << 52) - 1) == 0 {
        // A power of two, `2^e`: `e y` whole where `2^k` divides `e`, and
        // with `e` at most 1074 in size, `k` is then below eleven.
        let e = i64::from(((x_bits >> 52) & 0x7ff) as i32 - 1023 - lift);
        if k > 10 || e % (1 << k) != 0 {
            return None;
        }
        let power = (e >> k) * n;
        return Some(T::narrow(power_of_two(power.clamp(-1100, 1100) as i32)));
    }
    if k > 5 {
        return None;
    }
    let mut root = lifted;
    for _ in 0..k {
        let next = root.sqrt();
        let square = next * next;
        if square != root || error_of::<false>(next, next, square) != 0.0 {
            return None;
        }
        root = next;
    }
    Some(integer_power_of::<T>(root * power_of_two(-(lift >> k)), n))
}

one_copy! {
    /// `x ** y` for a positive, finite `x` other than one and a finite `y`,
    /// as a pair `p`, a power of two `n` and a relative bound on `p 2^n`:
    /// `e^t` for `t = y log x`, `log x` within 2^-101 of its parts' sizes --
    /// `k log 2` and `log1p(m - 1)`, which cancel by at most half -- so that
    /// `t` is within that times `|y|`, and `e^t` within it, relatively, with
    /// the product's and the exponential's own 2^-103 of `t`. A bound of
    /// zero past 710, where `e^t` is infinite, and below -746, where it is
    /// below 2^-1076 and rounds to zero, `t` as a float alone out there.
    fn pow_pair = pow_pair_inner(x: f64, y: f64) -> (Pair, i32, f64)
}

/// See [`pow_pair`].
#[inline(always)]
fn pow_pair_inner<const FMA: bool>(x: f64, y: f64) -> (Pair, i32, f64) {
    let (m, k) = split_near_one(x);
    let tail = ln_1p_pair::<FMA>(Pair(m - 1.0, 0.0));
    let log = Pair(f64::from(k), 0.0).mul::<FMA>(LN_2).add(tail);
    // Past 746 in size the product alone says which way the power goes; as
    // a pair it may overflow, and its error with it, to a NaN.
    let rough = log.0 * y;
    let t = if rough.abs() <= 746.0 {
        log.mul::<FMA>(Pair(y, 0.0))
    } else {
        Pair(rough, 0.0)
    };
    if t.0 > 710.0 {
        return (Pair(f64::INFINITY, 0.0), 0, 0.0);
    }
    if t.0 < -746.0 {
        return (Pair(0.0, 0.0), 0, 0.0);
    }
    let (p, n) = exp_split::<FMA>(t);
    let size = (f64::from(k).abs() * LN_2.0 + tail.0.abs()) * y.abs();
    (p, n, (size + 1.0) * 2f64.powi(-97))
}

/// `x ** y`, settled, for a positive, finite `x` other than one and a finite
/// `y`: [`pow_pair`].
#[inline(always)]
pub(super) fn pow_settled<const FMA: bool>(x: f64, y: f64) -> Option<f64> {
    let (p, n, share) = pow_pair::<FMA>(x, y);
    if share == 0.0 {
        return Some(p.0);
    }
    settle_scaled(p, n, share)
}

/// `x ** y` to `l` limbs for a positive, finite `x` other than one and a
/// finite `y` with `|y log x|` at most 746: `e^t`, `t = y log x`, with
/// `log x = k log 2 ± 2 atanh(|m - 1| / (m + 1))` for `x = m 2^k`, `m` near
/// one, the larger part first where the two differ in sign -- `k log 2`
/// where `k` is not zero, at least `log 2` against at most half of it. Below
/// zero `e^t` is [`exp_neg`]'s, and above it `2^j e^(t - j log 2)` by
/// [`exp_series`], `j` one short of `t / log 2`, so that the series' argument
/// lies from `log 2` to `log 4`. Each of its few hundred steps is rounded
/// within 2^-(64 l - 64) of its result, and `t`, at most 2^10, carries them
/// into the power's relative error.
fn power_wide(x: f64, y: f64, l: usize) -> Wide {
    let (m, k) = split_near_one(x);
    let ratio = Wide::of((m - 1.0).abs()).times(
        &inverse_wide(
            &Wide::of(m).plus(&Wide::of(1.0), false, l),
            1.0 / (m + 1.0),
            l,
        ),
        l,
    );
    let tail = atanh_twice(&ratio, l);
    let whole = log_2_wide(l).times(&Wide::of(f64::from(k.unsigned_abs())), l);
    let (log, below) = if k == 0 {
        (tail, m < 1.0)
    } else {
        (whole.plus(&tail, (k < 0) != (m < 1.0), l), k < 0)
    };
    let t = log.times(&Wide::of(y.abs()), l);
    let approx = (f64::from(k) * std::f64::consts::LN_2 + (m - 1.0).ln_1p()).abs() * y.abs();
    if below != (y < 0.0) {
        return exp_neg(&t, approx, l);
    }
    let j = ((approx * std::f64::consts::LOG2_E).floor() - 1.0).max(0.0);
    let r = t.plus(&log_2_wide(l).times(&Wide::of(j), l), true, l);
    let mut power = exp_series(&r, l);
    power.e += j as i64;
    power
}

/// `x ** y` rounded to `T` by `round`, for a positive, finite `x` other than
/// one and a finite `y` that [`pow_pair`] could not settle: its exact value
/// where it is rational, and otherwise in whole numbers.
#[cold]
#[inline(never)]
pub(super) fn exact_pow<T: Output>(x: f64, y: f64, round: Quotient) -> f64 {
    if let Some(value) = exact_power::<T>(x, y) {
        return value.widen();
    }
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        put(&power_wide(x, y, l + 1), &[(1.0, 0)], &[(1.0, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}
