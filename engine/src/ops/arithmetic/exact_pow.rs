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
use crate::ops::arithmetic::exact_sum::broadcast::{Term, exact_term};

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

/// `x^(1 / 2^k)` where it is rational: a power of two, by its exponent, or
/// a float.
enum Root {
    Two(i64),
    Float(f64),
}

/// For `y = n / 2^k`, `n` odd or `k` zero, `|y|` below 2^63, the root
/// `x^(1 / 2^k)` of a positive, finite `x` where it is rational, with `n`
/// and `k`: `2^(e / 2^k)` for `x = 2^e` and `2^k` dividing `e`, or a
/// float's `2^k`-th power to `k` five, that float. None where it is
/// irrational -- and so is `x^y`, and `x^(y - 1)`, `(y - 1) 2^k` being `n -
/// 2^k`.
fn rational_root(x: f64, y: f64) -> Option<(Root, i64, u32)> {
    let bits = y.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    // A subnormal `y` has some 1000 bits past its point; an infinite or NaN
    // one is no fraction.
    if field == 0 || field == 0x7ff || y.abs() >= 2f64.powi(63) {
        return None;
    }
    let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
    let zeros = significand.trailing_zeros();
    let k = (1075 - field - zeros as i32).max(0) as u32;
    let n = if k == 0 {
        y as i64
    } else {
        (significand >> zeros) as i64 * if y < 0.0 { -1 } else { 1 }
    };
    let (lifted, lift) = if x < 2f64.powi(-900) {
        (x * power_of_two(LIFT), LIFT)
    } else {
        (x, 0)
    };
    let x_bits = lifted.to_bits();
    if x_bits & ((1 << 52) - 1) == 0 {
        // A power of two, `2^e`, `e` at most 1074 in size: `2^k` divides it
        // only below `k = 11`, but where `e` is zero, at `x = 1`.
        let e = i64::from(((x_bits >> 52) & 0x7ff) as i32 - 1023 - lift);
        return (k < 11 && e % (1 << k) == 0).then_some((Root::Two(e >> k), n, k));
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
    Some((Root::Float(root * power_of_two(-(lift >> k))), n, k))
}

/// `x ** y` for a positive, finite `x` other than one and a finite `y` that
/// is not whole, or is past 2^63, where it is rational: a power of two, or
/// a float to the whole power `n` (see [`rational_root`]), rounded to `T`.
/// None where it is irrational.
fn exact_power<T: Output>(x: f64, y: f64) -> Option<T> {
    let (root, n, _) = rational_root(x, y)?;
    Some(match root {
        Root::Two(e) => T::narrow(power_of_two(e.saturating_mul(n).clamp(-1100, 1100) as i32)),
        Root::Float(root) => integer_power_of::<T>(root, n),
    })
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

/// `|log x|` to `l` limbs, and whether `log x` is below zero, for a
/// positive, finite `x` other than one: `k log 2 ± 2 atanh(|m - 1| / (m +
/// 1))` for `x = m 2^k`, `m` near one, the larger part first where the two
/// differ in sign -- `k log 2` where `k` is not zero, at least `log 2`
/// against at most half of it.
pub(in crate::ops::arithmetic::exact_sum) fn log_wide(x: f64, l: usize) -> (Wide, bool) {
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
    if k == 0 {
        return (tail, m < 1.0);
    }
    let whole = log_2_wide(l).times(&Wide::of(f64::from(k.unsigned_abs())), l);
    (whole.plus(&tail, (k < 0) != (m < 1.0), l), k < 0)
}

/// `x ** y` to `l` limbs for a positive, finite `x` other than one and a
/// pair `y`, `|y log x|` at most [`FAR`], with `|log x|` and whether it is
/// below zero, from [`log_wide`]: `e^t`, `t = y log x`, below zero
/// [`exp_neg`]'s, and above it `2^j e^(t - j log 2)` by [`exp_series`], `j`
/// one short of `t / log 2`, so that the series' argument lies from `log 2`
/// to `log 4`. Each of its few hundred steps is rounded within 2^-(64 l -
/// 64) of its result, and `t`, at most 2^20, carries them into the power's
/// relative error: within 2^-(64 l - 84) of it.
fn power_wide(x: f64, y: Pair, l: usize) -> (Wide, Wide, bool) {
    let (log, below) = log_wide(x, l);
    let size = if y.0 < 0.0 { y.neg() } else { y };
    let t = log.times(&Wide::pair(size, 0, l), l);
    let approx = (y.0 * x.ln()).abs();
    if below != (y.0 < 0.0) {
        return (exp_neg(&t, approx, l), log, below);
    }
    (exp_up(&t, approx, l), log, below)
}

/// `e^t` to `l` limbs for `t` at least zero, `approx` near it: `2^j e^(t -
/// j log 2)` by [`exp_series`], `j` one short of `t / log 2`, so that the
/// series' argument lies from `log 2` to `log 4`.
pub(in crate::ops::arithmetic::exact_sum) fn exp_up(t: &Wide, approx: f64, l: usize) -> Wide {
    let j = ((approx * std::f64::consts::LOG2_E).floor() - 1.0).max(0.0);
    let r = t.plus(&log_2_wide(l).times(&Wide::of(j), l), true, l);
    let mut power = exp_series(&r, l);
    power.e += j as i64;
    power
}

/// `x ** (-n / d)` to `l` limbs for a positive, finite `x` other than one
/// and whole numbers `n` and `d`, `n` at most `d`: `e^t` for `t = -(n / d)
/// log x`, the logarithm from [`log_wide`] times `n` and over `d` in whole
/// numbers, and `e^t` as [`power_wide`] takes it -- below zero [`exp_neg`]'s,
/// and above it `2^j e^(t - j log 2)` by [`exp_series`]. `|t|` is at most
/// 745, and the power within some 2^-(64 l - 88) of itself.
pub(super) fn rational_power_wide(x: f64, (n, d): (u64, u64), l: usize) -> Wide {
    let (log, below) = log_wide(x, l);
    let t = log.times(&Wide::of(n as f64), l).over(d, l);
    let approx = (n as f64 / d as f64 * x.ln()).abs();
    if !below {
        return exp_neg(&t, approx, l);
    }
    exp_up(&t, approx, l)
}

/// `x log y` for a finite `x` other than zero and a positive finite `y`
/// other than one, the value of `T` nearest it: `log y` as a pair, the sum
/// of `k log 2` and `log1p(m - 1)` for `y = m 2^k`, times `x` and settled
/// by a bound; where the bound cannot say, or the product lies far out, in
/// whole numbers, `log y` from [`log_wide`] to as many limbs as it takes.
/// `log y` is transcendental, and so is its product with a float other than
/// zero: never a float or a halfway point.
///
/// The pair is within some 2^-96 of `log y`: within `√2` of one `log1p`
/// from one Newton step, which keeps its relative accuracy however small
/// `y - 1` is, and elsewhere `k log 2` at least twice the `log1p` beside
/// it. The product adds some 2^-104, and the bound allows 2^-90. Between
/// 2^-960 and 2^960 the product's parts are exact, its splits clear of
/// both overflow and the subnormals.
pub(crate) fn xlogy_of<T: Output>(x: f64, y: f64) -> T {
    let log = super::super::divergence::ln_pair(Pair(y, 0.0), false);
    let product = Pair(x, 0.0).mul::<false>(log);
    let (value, rest) = two_sum(product.0, product.1);
    let ordinary = value.abs() > 2f64.powi(-960) && value.abs() < 2f64.powi(960);
    if ordinary && let Some(settled) = T::settle(value, rest, value.abs() * 2f64.powi(-90)) {
        return settled;
    }
    T::narrow(exact_xlogy(x, y, rounding::<T>()))
}

/// [`xlogy_of`] in whole numbers, rounded by `round`.
#[cold]
#[inline(never)]
fn exact_xlogy(x: f64, y: f64, round: Quotient) -> f64 {
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let (log, below) = log_wide(y, l + 1);
        put(&log, &[(if below { -x } else { x }, 0)], &[(x.abs(), 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `g b^x / (b^x + b^y)`, the slope in `x` of `logaddexp` (`b = e`, where
/// `natural`) or `logaddexp2` (`b = 2`) times `g`, the value of `T` nearest
/// it. With `t = x - y` exactly, as a pair, and `u = b^-|t|`, the slope is
/// `g / (1 + u)` where `x` is the larger and `g u / (1 + u)` where it is
/// the smaller: `u` as a pair times `2^-k`, `k` whole -- [`exp_split`]'s
/// for `e`, and for `2` the whole part of `|t|` and `2^-f` from `f log 2`
/// for the rest -- the quotient a pair within some 2^-98 of itself, and
/// settled by a bound; where that cannot say, in whole numbers.
///
/// Equal operands give `g / 2`, a halfway point where `g` is an odd
/// multiple of the least subnormal, and are rounded once from that
/// exactly. At any other `t` the share is irrational -- for `e`, whose
/// powers are; for `2`, but at a whole `t`, where `2^t / (1 + 2^t)` has an
/// odd divisor that keeps the slope off every halfway point. At the
/// infinities the limits hold, as `logsumexp`'s do: an operand at `+inf`
/// takes the whole slope, half of it each when both are, and two at `-inf`
/// take none. A zero or infinite `g` takes the share's sign, which is
/// positive.
pub(crate) fn share_slope<T: Output>(x: f64, y: f64, g: f64, natural: bool) -> T {
    if x == y {
        let share = if x == f64::NEG_INFINITY { 0.0 } else { 0.5 };
        return T::narrow(g * share);
    }
    let (t, rest) = two_sum(x, -y);
    if !t.is_finite() || g == 0.0 || !g.is_finite() {
        let share = if t.is_nan() {
            f64::NAN
        } else if t == f64::NEG_INFINITY {
            0.0
        } else {
            1.0
        };
        return T::narrow(g * share);
    }
    let larger = t > 0.0;
    let m = if larger { t } else { -t };
    // Past these `u` is below 2^-1442 or 2^-2200: the share is one within
    // it, and the other's slope is past the least subnormal but for an
    // exponent from 1000 to 1525, which `g` may bring back.
    if m > if natural { 1000.0 } else { 2200.0 } {
        if larger {
            return T::narrow(g);
        }
        if !natural || m > 1525.0 {
            return T::narrow(g * 0.0);
        }
        return T::narrow(exact_share(Pair(t, rest), g, natural, rounding::<T>()));
    }
    let size = if larger {
        Pair(t, rest)
    } else {
        Pair(-t, -rest)
    };
    let (value, tail) = share_pair(size, g, larger, natural);
    let ordinary = value.abs() > 2f64.powi(-960) && value.abs() <= f64::MAX;
    if ordinary && let Some(settled) = T::settle(value, tail, value.abs() * 2f64.powi(-90)) {
        return settled;
    }
    // `u`'s power of two, at least `|t|` itself.
    let k = if natural {
        m * std::f64::consts::LOG2_E
    } else {
        m.floor()
    };
    if !larger && g.abs().log2().floor() + 1.0 - k.floor() < f64::from(T::LEAST - 2) {
        // Below a quarter of the least subnormal.
        return T::narrow(g * 0.0);
    }
    T::narrow(exact_share(Pair(t, rest), g, natural, rounding::<T>()))
}

/// [`share_slope`]'s pair at `|t| = m`, at most 1000 -- 2200 for base two
/// -- `t` above zero where `larger`, for a finite nonzero `g` clear of the
/// range's ends: `u` as a pair times `2^-k`, and the quotient within some
/// 2^-98 of itself, times the power of two where the share is the
/// smaller's.
#[inline(never)]
pub(in crate::ops::arithmetic::exact_sum) fn share_pair(
    m: Pair,
    g: f64,
    larger: bool,
    natural: bool,
) -> (f64, f64) {
    let (power, k) = if natural {
        let (p, n) = exp_split::<false>(m.neg());
        (p, -n)
    } else {
        let k = m.0.floor();
        let (fraction, below) = two_sum(m.0 - k, m.1);
        let p = exp_pair::<false>(Pair(fraction, below).mul::<false>(LN_2).neg());
        (p, k as i32)
    };
    // Past 2^-110, `u` moves `1 + u` by less than the bound allows for.
    let divisor = if k <= 110 {
        let scale = power_of_two(-k);
        Pair(1.0, 0.0).add(Pair(power.0 * scale, power.1 * scale))
    } else {
        Pair(1.0, 0.0)
    };
    let (pair, shift) = if larger {
        (Pair(g, 0.0).div::<false>(divisor), 0)
    } else {
        let share = Pair(g, 0.0).mul::<false>(power).div::<false>(divisor);
        (share, k)
    };
    let half = shift / 2;
    let scale = |v: f64| v * power_of_two(-half) * power_of_two(half - shift);
    two_sum(scale(pair.0), scale(pair.1))
}

/// `log(e^a + e^b)`, or where not `natural` `log2(2^a + 2^b)`, the value of
/// `T` nearest it: the larger operand plus `log_b(1 + u)`, `u = b^-m` for
/// the exact difference `m` -- as a pair times a power of two, as
/// [`share_pair`] takes it, and its `log1p` a pair, times `log2(e)` for base
/// two -- the sum settled by a bound; where that cannot say, in whole
/// numbers. A NaN is NaN, `+inf` takes anything and `-inf` adds nothing.
/// Equal operands in base two are `a + 1`, rounded once; any other sum is
/// irrational -- `log(1 + u)` of a positive algebraic `u` -- and never a
/// float or a halfway point.
pub(crate) fn logaddexp_of<T: Output>(a: f64, b: f64, natural: bool) -> T {
    if a.is_nan() || b.is_nan() {
        return T::narrow(f64::NAN);
    }
    let (high, low) = if a > b { (a, b) } else { (b, a) };
    if high.is_infinite() || low == f64::NEG_INFINITY {
        return T::narrow(high);
    }
    if !natural && a == b {
        let (value, rest) = two_sum(a, 1.0);
        return T::settle(value, rest, 0.0).unwrap_or(T::narrow(value));
    }
    let (d, e) = two_sum(low, -high);
    let least = 2f64.powi(-1074);
    // Past these `u` is below 2^-1442, and the sum is `high` within it.
    let (value, rest, bound) = if -d > if natural { 1000.0 } else { 2200.0 } {
        (high, 0.0, 2f64.powi(-1400))
    } else {
        let (power, k) = if natural {
            let (p, n) = exp_split::<false>(Pair(d, e));
            (p, -n)
        } else {
            let k = (-d).floor();
            let (fraction, below) = two_sum(-d - k, -e);
            let p = exp_pair::<false>(Pair(fraction, below).mul::<false>(LN_2).neg());
            (p, k as i32)
        };
        // `u` scaled down, each part among the subnormals at most half the
        // least one out, twice; and `log1p` moves it by at most as much.
        let half = k / 2;
        let scale = |v: f64| v * power_of_two(-half) * power_of_two(half - k);
        let tail = ln_1p_pair::<false>(Pair(scale(power.0), scale(power.1)));
        let tail = if natural {
            tail
        } else {
            tail.mul::<false>(LOG2_E)
        };
        let (sum, error) = two_sum(high, tail.0);
        let (value, rest) = two_sum(sum, error + tail.1);
        (value, rest, tail.0.abs() * 2f64.powi(-90) + 8.0 * least)
    };
    let ordinary = value == 0.0 || value.abs() > 2f64.powi(-960);
    if ordinary && let Some(settled) = T::settle(value, rest, bound) {
        return settled;
    }
    T::narrow(exact_logaddexp(Pair(d, e), high, natural, rounding::<T>()))
}

/// [`logaddexp_of`] in whole numbers, rounded by `round`: `high` exactly,
/// and `log_b(1 + u)` for `u = b^-|d|` from [`share_power`] and
/// [`log1p_wide`], over `log 2` for base two, at both ends of what it may
/// lack.
#[cold]
#[inline(never)]
fn exact_logaddexp(d: Pair, high: f64, natural: bool, round: Quotient) -> f64 {
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let (u, _) = share_power(d.neg(), natural, l + 1);
        let mut tail = log1p_wide(&u, l + 1);
        if !natural {
            let log_2 = log_2_wide(l + 1);
            tail = tail.times(&inverse_wide(&log_2, LOG2_E.0, l + 1), l + 1);
        }
        put(&tail, &[(1.0, 0)], &[(1.0, 0)]);
    };
    settled_total(
        &[([high, 1.0, 1.0, 1.0], 0)],
        (&[], &[]),
        &wides,
        1.0,
        round,
    )
}

/// `u = b^-m` for `m` at least zero to `l` limbs, `b = e` where `natural`
/// and two elsewhere, and a float near it: [`exp_neg`]'s, `m log 2` its
/// argument for base two, within some 2^-(64 l - 1) of itself times its
/// power of two -- under 2^52 -- and past 2^50, where it is below
/// 2^-(2^50), nothing.
pub(in crate::ops::arithmetic::exact_sum) fn share_power(
    m: Pair,
    natural: bool,
    l: usize,
) -> (Wide, f64) {
    if m.0 > 2f64.powi(50) {
        (Wide::of(0.0), 0.0)
    } else if natural {
        (exp_neg(&Wide::pair(m, 0, l), m.0, l), (-m.0).exp())
    } else {
        let y = Wide::pair(m, 0, l).times(&log_2_wide(l), l);
        (exp_neg(&y, m.0 * LN_2.0, l), (-m.0).exp2())
    }
}

/// [`share_slope`] in whole numbers, rounded by `round`: `u = b^-|t|` from
/// [`exp_wide`] or [`power_wide`], and the slope at both ends of what it
/// may lack, the exact value lying between them.
#[cold]
#[inline(never)]
fn exact_share(t: Pair, g: f64, natural: bool, round: Quotient) -> f64 {
    let size = if t.0 < 0.0 { t.neg() } else { t };
    let u = |l: usize| {
        if natural {
            exp_wide((size.0, size.1), l)
        } else {
            power_wide(2.0, size.neg(), l + 1).0
        }
    };
    settled(&u, &|parts| {
        let numerator = if t.0 > 0.0 {
            vec![([g, 1.0, 1.0, 1.0], 0)]
        } else {
            times(parts, g)
        };
        let mut divisor = times(parts, 1.0);
        divisor.push(([1.0, 1.0, 1.0, 1.0], 0));
        ratio(&numerator, &divisor, round)
    })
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
        put(
            &power_wide(x, Pair(y, 0.0), l + 1).0,
            &[(1.0, 0)],
            &[(1.0, 0)],
        );
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `x = f 2^s`, `|f|` from one to two, for a finite nonzero `x`: `f`
/// exactly, the power taken in two halves so that neither leaves the range.
fn scale_apart(x: f64) -> (f64, i32) {
    let (lifted, shift) = if x.abs() < f64::MIN_POSITIVE {
        (x * 2f64.powi(54), -54)
    } else {
        (x, 0)
    };
    let s = ((lifted.to_bits() >> 52) & 0x7ff) as i32 - 1023 + shift;
    (x * power_of_two(-(s / 2)) * power_of_two(s / 2 - s), s)
}

/// `g e b^(e - 1)`, the slope of `b ** e` in `b` times `g`, where it does not
/// follow from `|b|^(e - 1)`: zero times `g` at a zero `e`, where `b^0` is the
/// constant one, and where `b^(e - 1)` is zero; elsewhere `e b^(e - 1)` times
/// `g`, `b^(e - 1)` from IEEE's table at a NaN, a zero or an infinite operand
/// and at `b = ±1`, and NaN for a negative `b` to a power that is not whole.
/// `e - 1` is taken exactly, odd where `e` is even, past 2^53 too. None for
/// a finite `b` other than zero and `±1` and a finite nonzero `e`, whole
/// where `b` is negative.
fn base_slope_special(b: f64, e: f64, g: f64) -> Option<f64> {
    if e == 0.0 {
        return Some(0.0 * g);
    }
    if e.is_nan() || b.is_nan() {
        // `NaN^0` is one; any other power of a NaN, and a NaN power, the NaN.
        return Some(if e == 1.0 { g } else { (b + e) * g });
    }
    let whole = e.is_finite() && (e.abs() >= 2f64.powi(52) || e == e.trunc());
    let even = whole && (e.abs() >= 2f64.powi(53) || 0.5 * e == (0.5 * e).trunc());
    let m = b.abs();
    let power = if m == 1.0 {
        if b > 0.0 || e.is_infinite() || (whole && !even) {
            1.0
        } else if whole {
            -1.0
        } else {
            invalid(b)
        }
    } else if e.is_infinite() {
        if (m > 1.0) == (e > 0.0) {
            f64::INFINITY
        } else {
            0.0
        }
    } else if m == 0.0 || m.is_infinite() {
        if e == 1.0 {
            1.0
        } else {
            let large = (m > 1.0) == (e > 1.0);
            let value = if large { f64::INFINITY } else { 0.0 };
            if b.is_sign_negative() && even {
                -value
            } else {
                value
            }
        }
    } else if b < 0.0 && !whole {
        invalid(b)
    } else {
        return None;
    };
    Some(if power == 0.0 { 0.0 * g } else { e * power * g })
}

/// `g b^e log b`, the slope of `b ** e` in `e` times `g`, where it does not
/// follow from `e^(e log b)`: zero times `g` at `b = 1`, NaN beside a NaN,
/// zero times `g` where `b^e` is zero -- flat there, as `0^e` is for `e`
/// above zero -- and otherwise `b^e` times `log b` times `g`, `log b` NaN
/// below zero and infinite at zero and at infinity. None for a positive
/// finite `b` other than one and a finite `e`.
fn exponent_slope_special(b: f64, e: f64, g: f64) -> Option<f64> {
    if b == 1.0 {
        return Some(0.0 * g);
    }
    if b > 0.0 && b.is_finite() && e.is_finite() {
        return None;
    }
    let power = super::pow_of(b, e);
    if power == 0.0 {
        return Some(0.0 * g);
    }
    let log = if b == 0.0 {
        f64::NEG_INFINITY
    } else if b > 0.0 {
        // Infinite, or a positive finite `b` to an infinite power, whose
        // slope is infinite: only the sign counts.
        b.ln()
    } else {
        // Below zero, or NaN: the NaN an invalid operation makes, or `b`.
        invalid(b)
    };
    Some(power * log * g)
}

one_copy! {
    /// `e b^(e - 1)`, or with `of_exponent` `b^e log b`, for a positive,
    /// finite `b` other than one and a finite `e`, as a pair `q`, a power of
    /// two `n` and a relative bound on `q 2^n`: `e^t` for `t = (e - 1) log
    /// b`, `e - 1` an exact pair, or `t = e log b`, as [`pow_pair`] takes
    /// it, times `e` -- taken a power of two nearer one -- or times `log b`,
    /// within 2^-100 of itself. None past 1000 in size, beyond
    /// [`exp_split`].
    fn slope_pair = slope_pair_inner(b: f64, e: f64, of_exponent: bool) -> Option<(Pair, i32, f64)>
}

/// See [`slope_pair`].
#[inline(always)]
fn slope_pair_inner<const FMA: bool>(
    b: f64,
    e: f64,
    of_exponent: bool,
) -> Option<(Pair, i32, f64)> {
    let (m, k) = split_near_one(b);
    let tail = ln_1p_pair::<FMA>(Pair(m - 1.0, 0.0));
    let log = Pair(f64::from(k), 0.0).mul::<FMA>(LN_2).add(tail);
    let size = f64::from(k).abs() * LN_2.0 + tail.0.abs();
    let power = if of_exponent {
        Pair(e, 0.0)
    } else {
        let (high, low) = two_sum(e, -1.0);
        Pair(high, low)
    };
    if (log.0 * power.0).abs() > 1000.0 {
        return None;
    }
    let (p, n) = exp_split::<FMA>(log.mul::<FMA>(power));
    let share = (size * power.0.abs() + 1.0) * 2f64.powi(-96);
    Some(if of_exponent {
        (p.mul::<FMA>(log), n, share + 2f64.powi(-98))
    } else {
        let (f, s) = scale_apart(e);
        (p.mul::<FMA>(Pair(f, 0.0)), n + s, share)
    })
}

/// `g e b^(e - 1)` for a whole `e` from -1 to 3, `b` and `g` finite and
/// nonzero, settled: `e b^(e - 1)` from `b`'s pair powers, `b` taken a power
/// of two nearer one, within 2^-103 of itself; and where that does not
/// settle, as exact products, or for a negative `e - 1` their quotient.
fn whole_slope<const FMA: bool>(b: f64, e: f64, g: f64) -> f64 {
    let (f, s) = scale_apart(b);
    let n = e as i32 - 1;
    let square = Pair(f, 0.0).mul::<FMA>(Pair(f, 0.0));
    let power = match n.abs() {
        0 => Pair(1.0, 0.0),
        1 => Pair(f, 0.0),
        _ => square,
    };
    let power = if n < 0 {
        Pair(1.0, 0.0).div::<FMA>(power)
    } else {
        power
    };
    let q = power.mul::<FMA>(Pair(e, 0.0));
    times_scaled::<FMA>(q, n * s, g, 2f64.powi(-100))
        .unwrap_or_else(|| whole_exact(b, e, g, nearest_f64))
}

/// [`whole_slope`]'s product as exact products, or for a negative `e - 1`
/// their quotient, rounded by `round`.
fn whole_exact(b: f64, e: f64, g: f64, round: Quotient) -> f64 {
    let n = e as i32 - 1;
    // `b^|n|` as two factors, each `b` or one.
    let [p, r] = [n.abs() > 0, n.abs() > 1].map(|take| if take { b } else { 1.0 });
    let (top, bottom) = if n < 0 {
        ([e, g, 1.0, 1.0], [p, r, 1.0, 1.0])
    } else {
        ([e, g, p, r], [1.0; 4])
    };
    round(
        Total::of_scaled(&[(top, 0)]),
        Total::of_scaled(&[(bottom, 0)]),
    )
}

/// `g e b^(e - 1)` or, with `of_exponent`, `g b^e log b`: the float nearest
/// the exact product. IEEE's table and the conventions of
/// [`base_slope_special`] and [`exponent_slope_special`]; small whole
/// exponents by [`whole_slope`]; a negative `b` to a whole power as `|b|`,
/// against `g` where `e - 1` is odd; then [`slope_pair`], settled, and
/// where it does not settle, or `t` is past 1000, [`far_slope`].
#[inline(always)]
pub(super) fn slope_settled<const FMA: bool>(b: f64, e: f64, g: f64, of_exponent: bool) -> f64 {
    if small_whole(b, e, g, of_exponent) {
        return whole_slope::<FMA>(b, e, g);
    }
    let (b, g) = match general(b, e, g, of_exponent) {
        Ok(operands) => operands,
        Err(value) => return value,
    };
    match slope_pair::<FMA>(b, e, of_exponent) {
        Some((q, n, share)) => times_scaled::<FMA>(q, n, g, share)
            .unwrap_or_else(|| exact_slope(b, e, g, of_exponent, nearest_f64)),
        None => far_slope(b, e, g, of_exponent),
    }
}

/// Whether [`whole_slope`] takes `g e b^(e - 1)`: a whole `e` from -1 to 3
/// other than zero, `b` and `g` finite and nonzero.
fn small_whole(b: f64, e: f64, g: f64, of_exponent: bool) -> bool {
    let small = !of_exponent && (-1.0..=3.0).contains(&e) && e == e.trunc() && e != 0.0;
    small && b.is_finite() && b != 0.0 && g.is_finite() && g != 0.0
}

/// The operands of a slope that follows from `|b|^(e - 1)` or `b^e` --
/// `|b|`, and `g` against the sign of an odd power of a negative `b` -- or
/// else the slope itself: the conventions of [`base_slope_special`] and
/// [`exponent_slope_special`], and an infinite or zero `g` times the sign
/// of a factor that is neither zero nor infinite.
fn general(b: f64, e: f64, g: f64, of_exponent: bool) -> Result<(f64, f64), f64> {
    let special = if of_exponent {
        exponent_slope_special(b, e, g)
    } else {
        base_slope_special(b, e, g)
    };
    if let Some(value) = special {
        return Err(value);
    }
    let odd = !of_exponent && b < 0.0 && (e.abs() >= 2f64.powi(53) || 0.5 * e == (0.5 * e).trunc());
    let (b, g) = (b.abs(), if odd { -g } else { g });
    if !g.is_finite() || g == 0.0 {
        let factor = if of_exponent { b - 1.0 } else { e };
        return Err(g * factor.signum());
    }
    Ok((b, g))
}

/// [`slope_settled`]'s product rounded once to float32 (widened), for
/// operands whose float64 product lies on a float32 halfway point, where
/// narrowing it would round twice: the small whole exponents' exact
/// products, the conventions' values -- `±e g`, a zero, an infinity or NaN,
/// each exact for float32 operands -- and otherwise [`exact_slope`] to
/// float32.
#[cold]
#[inline(never)]
pub(super) fn slope_exact_f32(b: f64, e: f64, g: f64, of_exponent: bool) -> f64 {
    if small_whole(b, e, g, of_exponent) {
        return whole_exact(b, e, g, nearest_f32);
    }
    match general(b, e, g, of_exponent) {
        Ok((b, g)) => exact_slope(b, e, g, of_exponent, nearest_f32),
        Err(value) => value,
    }
}

/// [`slope_settled`] past 1000 in `t`'s size, beyond [`exp_split`]: the
/// product's size, `t / log 2` and the logarithms of its other factors,
/// says where it is infinite or zero; between, the whole numbers.
#[cold]
#[inline(never)]
fn far_slope(b: f64, e: f64, g: f64, of_exponent: bool) -> f64 {
    let log = b.ln();
    let (t, factor) = if of_exponent {
        (e * log, log)
    } else {
        ((e - 1.0) * log, e)
    };
    let size = t * std::f64::consts::LOG2_E + factor.abs().log2() + g.abs().log2();
    let sign = factor.signum() * g.signum();
    if size > 1030.0 {
        return sign * f64::INFINITY;
    }
    if size < -1080.0 {
        return sign * 0.0;
    }
    exact_slope(b, e, g, of_exponent, nearest_f64)
}

/// `g e b^(e - 1)` exactly where `b^(e - 1)` is rational and the product may
/// be a float or a halfway point between two: `b^(e - 1)` a power of two,
/// or the root to a whole power `n - 2^k` from 0 to 34 (see
/// [`rational_root`]). A larger power of a root with an odd part has more
/// than 54 bits in its own, and a negative one is no dyadic fraction: neither
/// is a float or a halfway point. `b` positive, `g` finite and nonzero.
fn rational_slope(b: f64, e: f64, g: f64, round: Quotient) -> Option<f64> {
    let terms = rational_terms(b, e, g)?;
    Some(round(
        Total::of_scaled(&terms),
        Total::of_scaled(&[([1.0; 4], 0)]),
    ))
}

/// [`rational_slope`]'s product as exact products, each times a power of
/// two.
pub(in crate::ops::arithmetic::exact_sum) fn rational_terms(
    b: f64,
    e: f64,
    g: f64,
) -> Option<Vec<([f64; 4], i32)>> {
    let (root, n, k) = rational_root(b, e)?;
    let n = n.checked_sub(1 << k)?;
    Some(match root {
        Root::Two(power) => vec![(
            [g, e, 1.0, 1.0],
            power.saturating_mul(n).clamp(-5000, 5000) as i32,
        )],
        Root::Float(root) => {
            if !(0..=34).contains(&n) {
                return None;
            }
            let mut power = Wide::of(1.0);
            for _ in 0..n {
                power = power.times(&Wide::of(root), 40);
            }
            power
                .parts(1.0, 0)
                .map(|(part, place)| ([g, e, part, 1.0], place))
                .collect()
        }
    })
}

/// `g e b^(e - 1)` or `g b^e log b` in whole numbers, for a positive, finite
/// `b` other than one, a finite `e` and a finite nonzero `g`, rounded by
/// `round`: exactly where [`rational_slope`] takes it, and otherwise
/// [`power_wide`]'s power times `|e|` or `|log b|` to as many limbs as it
/// takes -- irrational, and so never a float or a halfway point.
#[cold]
#[inline(never)]
fn exact_slope(b: f64, e: f64, g: f64, of_exponent: bool, round: Quotient) -> f64 {
    if !of_exponent && let Some(value) = rational_slope(b, e, g, round) {
        return value;
    }
    let power = if of_exponent {
        Pair(e, 0.0)
    } else {
        let (high, low) = two_sum(e, -1.0);
        Pair(high, low)
    };
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let (w, log, below) = power_wide(b, power, l + 1);
        let (factor, negative) = if of_exponent {
            (log, below)
        } else {
            (Wide::of(e.abs()), e < 0.0)
        };
        let g = if negative { -g } else { g };
        put(&w.times(&factor, l + 1), &[(g, 0)], &[(g.abs(), 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `g e b^(e - 1)`, or with `of_exponent` `g b^e log b`, as a term of a sum:
/// [`slope_settled`]'s conventions, `±e g` exactly for a base of one in
/// size, and its pair -- `g` times [`slope_pair`]'s, within the bound it
/// gives and 2^-98 for the product -- where that and its power of two stay
/// clear of the range's ends. Past 1000 in `t`'s size, a term below 2^-1100
/// is nothing within the least subnormal, and one past 2^20, beyond any
/// float by far, infinite as the slope is; between, whole numbers.
pub(in crate::ops::arithmetic::exact_sum) fn pow_term(
    b: f64,
    e: f64,
    g: f64,
    of_exponent: bool,
) -> Term {
    if !of_exponent && b.abs() == 1.0 && e != 0.0 {
        // `e b^(e - 1)` is `±e`, or NaN, which the conventions give at a
        // `g` of one exactly: the term is that times `g`.
        return exact_term(base_slope_special(b, e, 1.0).unwrap_or(f64::NAN), g);
    }
    let (b, g) = match general(b, e, g, of_exponent) {
        Ok(operands) => operands,
        // Every other value of the conventions is exact: a zero, an
        // infinity or NaN, or `g` itself.
        Err(value) => return exact_term(value, 1.0),
    };
    let Some((q, n, share)) = slope_pair::<false>(b, e, of_exponent) else {
        let log = b.ln();
        let (t, factor) = if of_exponent {
            (e * log, log)
        } else {
            ((e - 1.0) * log, e)
        };
        let size = t * std::f64::consts::LOG2_E + factor.abs().log2() + g.abs().log2();
        return if size < -1100.0 {
            Term::Pair(0.0, 0.0, 2f64.powi(-1074))
        } else if t > FAR {
            Term::Special(factor.signum() * g.signum() * f64::INFINITY)
        } else {
            Term::Open
        };
    };
    // `g` taken a power of two nearer one, as `times_scaled` takes it.
    let shift = if g.abs() > 2f64.powi(600) {
        -600
    } else if g.abs() < 2f64.powi(-600) {
        600
    } else {
        0
    };
    let p = q.mul::<false>(Pair(g * power_of_two(shift), 0.0));
    let k = n - shift;
    let half = k / 2;
    let scale = |v: f64| v * power_of_two(half) * power_of_two(k - half);
    let (value, rest) = two_sum(scale(p.0), scale(p.1));
    if (2f64.powi(-960)..=2f64.powi(960)).contains(&value.abs()) {
        Term::Pair(value, rest, value.abs() * (share + 2f64.powi(-98)))
    } else {
        Term::Open
    }
}

/// A term of [`pow_term`]'s in the base that is rational, as the exact
/// products [`rational_terms`] gives.
pub(in crate::ops::arithmetic::exact_sum) fn pow_rational(
    b: f64,
    e: f64,
    g: f64,
) -> Option<Vec<([f64; 4], i32)>> {
    let (b, g) = general(b, e, g, false).ok()?;
    rational_terms(b, e, g)
}

/// How far from zero `t` may lie for [`pow_wide`]: [`power_wide`]'s
/// steps, each within 2^-(64 l - 64) of its result, carried by `t` into
/// the power's relative error, stay within 2^-(64 l - 84) of it.
const FAR: f64 = 1_048_576.0;

/// The size of a [`pow_term`] that is not exact, over `g`, to `l` limbs
/// and some, as [`exact_slope`] takes it -- `|b|^(e - 1) |e|`, or `|b|^e
/// |log |b||` -- and whether the slope is below zero against `g`: the
/// sign of `e` or of the logarithm, against that of an odd power of a
/// negative `b`. Past [`FAR`] in `t`'s size, where the term is below the
/// least subnormal by more than any level reaches, nothing.
pub(in crate::ops::arithmetic::exact_sum) fn pow_wide(
    b: f64,
    e: f64,
    of_exponent: bool,
    l: usize,
) -> (Wide, bool) {
    let odd = !of_exponent && b < 0.0 && (e.abs() >= 2f64.powi(53) || 0.5 * e == (0.5 * e).trunc());
    let b = b.abs();
    let power = if of_exponent {
        Pair(e, 0.0)
    } else {
        let (high, low) = two_sum(e, -1.0);
        Pair(high, low)
    };
    if (power.0 * b.ln()).abs() > FAR {
        return (Wide::of(0.0), false);
    }
    let (w, log, below) = power_wide(b, power, l);
    let (factor, negative) = if of_exponent {
        (log, below)
    } else {
        (Wide::of(e.abs()), e < 0.0)
    };
    (w.times(&factor, l), negative != odd)
}
