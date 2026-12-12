// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `sin`, `cos` and `tan` of a float64, their inverses `atan`, `asin` and
//! `acos`, and their slopes, each the float nearest its exact value.
//!
//! `x = k π/2 + r` with `|r|` at most a little past `π/4`, and the answer
//! is `±sin(r)` or `±cos(r)` as `k` falls, or their quotient: each a series
//! in pairs of floats, settled by a bound. Below 2^30 the reduction takes
//! `π/2` in three floats, exactly as far as its first two go; past it, `2/π`
//! to as many limbs as `x`'s size takes. Where the bound cannot say, the
//! same in whole numbers. None of these values but at zero is a halfway
//! point between floats, so that more limbs always settle it.
//!
//! Each inverse is an angle `atan(y / x)` with `y` and `x` not below zero:
//! `atan` of the smaller over the larger, or `π / 2` less that -- `x` over
//! one for `atan`, and `x` and `√((1 - x)(1 + x))` for the others, `1 - x`
//! exact -- from the nearest sixteenth and a series, as pairs and settled
//! as the others are; in whole numbers, Euler's series, every term
//! positive. Neither they nor their slopes are halfway points but at zero
//! and, for `atan`'s slope at one, `g / 2`.

use super::super::wide::two_over_pi_wide;
use super::*;
use crate::ops::arithmetic::extended::{PI as PI_PAIR, sin_cos_pi};

/// `π / 2` as three floats, within 2^-164 of itself.
const HALF_PI: [f64; 3] = [
    std::f64::consts::FRAC_PI_2,
    6.123233995736766e-17,
    -1.4973849048591698e-33,
];

/// `(-1)^n / (2n + 1)!` for `n` from zero, as pairs within 2^-107.6 of
/// themselves: `sin(r) = r Σ s_n r^2n`, the first left out below 2^-122 of
/// the sum at `|r| = 0.8`.
const SINE: [Pair; 15] = [
    Pair(1.0, 0.0),
    Pair(-0.16666666666666666, -9.25185853854297e-18),
    Pair(0.008333333333333333, 1.1564823173178714e-19),
    Pair(-0.0001984126984126984, -1.7209558293420705e-22),
    Pair(2.7557319223985893e-06, -1.858393274046472e-22),
    Pair(-2.505210838544172e-08, 1.448814070935912e-24),
    Pair(1.6059043836821613e-10, 1.2585294588752098e-26),
    Pair(-7.647163731819816e-13, -7.03872877733453e-30),
    Pair(2.8114572543455206e-15, 1.6508842730861433e-31),
    Pair(-8.22063524662433e-18, -2.2141894119604265e-34),
    Pair(1.9572941063391263e-20, -1.3643503830087908e-36),
    Pair(-3.868170170630684e-23, 8.843177655482344e-40),
    Pair(6.446950284384474e-26, -1.9330404233703465e-42),
    Pair(-9.183689863795546e-29, -1.4303150396787322e-45),
    Pair(1.1309962886447716e-31, 1.0498015412959506e-47),
];

/// `(-1)^n / (2n)!`, as [`SINE`]: `cos(r) = Σ c_n r^2n`, the first left out
/// below 2^-127 of the sum.
const COSINE: [Pair; 16] = [
    Pair(1.0, 0.0),
    Pair(-0.5, 0.0),
    Pair(0.041666666666666664, 2.3129646346357427e-18),
    Pair(-0.001388888888888889, 5.300543954373577e-20),
    Pair(2.48015873015873e-05, 2.1511947866775882e-23),
    Pair(-2.755731922398589e-07, -2.3767714622250297e-23),
    Pair(2.08767569878681e-09, -1.20734505911326e-25),
    Pair(-1.1470745597729725e-11, -2.0655512752830745e-28),
    Pair(4.779477332387385e-14, 4.399205485834081e-31),
    Pair(-1.5619206968586225e-16, -1.1910679660273754e-32),
    Pair(4.110317623312165e-19, 1.4412973378659527e-36),
    Pair(-8.896791392450574e-22, 7.911402614872376e-38),
    Pair(1.6117375710961184e-24, -3.6846573564509766e-41),
    Pair(-2.4795962632247976e-27, 1.2953730964765229e-43),
    Pair(3.279889237069838e-30, 1.5117542744029879e-46),
    Pair(-3.7699876288159054e-33, -2.5870347832750324e-49),
];

/// Where [`HALF_PI`]'s reduction stops: `|k|` below 2^29.4 there, whose
/// products with its floats a pair holds exactly but for the last, within
/// 2^-132 of itself.
const REACH: f64 = 1_073_741_824.0;

/// `(r, k, slack)` for `x = k π/2 + r`, `|r|` at most a little past `π/4`:
/// `r` a pair within `slack` of itself, `k` whole. Below [`REACH`] from
/// [`HALF_PI`], each of `k`'s products with it exact as a pair but the
/// last's; past it from `2/π` to as many limbs as `x` takes, which leaves
/// `r` within 2^-120 of itself.
#[inline(always)]
fn reduced<const FMA: bool>(x: f64) -> (Pair, f64, f64) {
    if x.abs() < REACH {
        let k = (x * std::f64::consts::FRAC_2_PI).round();
        let (lead, middle) = (k * HALF_PI[0], k * HALF_PI[1]);
        // `x - lead` is exact: the two lie within a factor of two of each
        // other, or `lead` is zero.
        let r = Pair(x - lead, 0.0)
            .add(Pair(-error_of::<FMA>(k, HALF_PI[0], lead), 0.0))
            .add(Pair(-middle, -error_of::<FMA>(k, HALF_PI[1], middle)))
            .add(Pair(-k * HALF_PI[2], 0.0));
        return (r, k, k.abs() * 2f64.powi(-131));
    }
    let ((r, below), k) = reduced_wide(x.abs(), 2);
    let r = pair_of(&r, below != (x < 0.0));
    (r, (k as f64).copysign(x), 0.0)
}

/// `|x| = k π/2 ± r` in whole numbers for `l` limbs of `r`, `r` at most a
/// little past `π/4`: `(r, negative)` and `k`'s last two bits. `|x|` times
/// `2/π` to `l + 3` limbs past its point, whose fraction is within
/// 2^-64(l + 2) of itself and, `|x|` a float, no nearer a whole number than
/// 2^-62; `r` that fraction, or one less it, times `π / 2`.
fn reduced_wide(m: f64, l: usize) -> ((Wide, bool), u64) {
    let x = Wide::of(m);
    let limbs = l + 3 + (x.top().max(0) as usize).div_ceil(64);
    let (mut k, fraction) = x.times(&two_over_pi_wide(limbs), limbs).whole_and_rest();
    let negative = fraction.top() == 0;
    let fraction = if negative {
        k = (k + 1) & 3;
        Wide::of(1.0).plus(&fraction, true, l + 1)
    } else {
        fraction
    };
    let mut half_pi = pi_wide(l + 1);
    half_pi.e -= 1;
    ((fraction.times(&half_pi, l + 1), negative), k)
}

/// A positive number, to 2^-128 of itself, as a pair of floats of its sign.
pub(super) fn pair_of(wide: &Wide, negative: bool) -> Pair {
    let parts: Vec<_> = wide.parts(1.0, 0).collect();
    let mut sum = Pair(0.0, 0.0);
    for &(part, place) in parts.iter().rev().take(5).rev() {
        sum = sum.add(Pair(part * power_of_two(place), 0.0));
    }
    if negative { sum.neg() } else { sum }
}

/// `sin(r)`, or with `cosine` `cos(r)`, for `|r|` at most 0.8 as a pair:
/// [`SINE`] or [`COSINE`] in `r²`, within some 2^-100 of itself.
#[inline(always)]
fn series<const FMA: bool>(r: Pair, cosine: bool) -> Pair {
    let square = r.mul::<FMA>(r);
    let sum = if cosine {
        horner::<FMA>(&COSINE, 9, square)
    } else {
        horner::<FMA>(&SINE, 8, square)
    };
    if cosine { sum } else { sum.mul::<FMA>(r) }
}

/// `Σ c_n u^n` for a pair `u`: from the `split`th term on, each below 2^-53
/// of the sum, in floats of `u`'s first part, and the rest in pairs -- the
/// floats' roundings below 2^-104 of the sum.
#[inline(always)]
fn horner<const FMA: bool>(coefficients: &[Pair], split: usize, u: Pair) -> Pair {
    let mut tail = 0.0;
    for c in coefficients[split..].iter().rev() {
        tail = tail * u.0 + c.0;
    }
    let mut sum = Pair(tail, 0.0);
    for &c in coefficients[..split].iter().rev() {
        sum = sum.mul::<FMA>(u).add(c);
    }
    sum
}

one_copy! {
    /// `sin(x)`, `cos(x)` or `tan(x)` for `which` 0, 1 or 2, as a pair and a
    /// relative bound on it: `±sin(r)` or `±cos(r)` as `k` falls mod 4, or
    /// their quotient. `r`'s slack becomes, relatively, at most twice itself
    /// over `|r|`.
    fn trig_pair = trig_pair_inner(x: f64, which: u8) -> (Pair, f64)
}

/// See [`trig_pair`].
#[inline(always)]
fn trig_pair_inner<const FMA: bool>(x: f64, which: u8) -> (Pair, f64) {
    let (r, k, slack) = reduced::<FMA>(x);
    let turns = k.rem_euclid(4.0) as u8;
    let share = 2f64.powi(-99) + 2.0 * slack / r.0.abs();
    if which == 2 {
        let (sine, cosine) = (series::<FMA>(r, false), series::<FMA>(r, true));
        let value = if turns & 1 == 0 {
            sine.div::<FMA>(cosine)
        } else {
            cosine.div::<FMA>(sine).neg()
        };
        return (value, 2.0 * share);
    }
    let quarter = (turns + which) & 3;
    let value = series::<FMA>(r, quarter & 1 == 1);
    (if quarter >= 2 { value.neg() } else { value }, share)
}

/// `sin`, `cos` or `tan` of `x`, settled: zero for a zero, and below 2^-27
/// in size `x` itself, or one -- `sin` and `tan` lie within `x³ / 3`, below
/// 2^-55.6 of `x`, and `cos` within `x² / 2`, below 2^-55, of one. An
/// infinity's is NaN.
#[inline(always)]
pub(super) fn trig_value<const FMA: bool>(x: f64, kind: Activation) -> Option<f64> {
    if !x.is_finite() {
        return Some(f64::NAN);
    }
    if x.abs() < 2f64.powi(-27) {
        return Some(if kind == Activation::Cos { 1.0 } else { x });
    }
    let which = match kind {
        Activation::Sin => 0,
        Activation::Cos => 1,
        _ => 2,
    };
    let (value, share) = trig_pair::<FMA>(x, which);
    settle(value, share)
}

/// `g` times the slope of `sin`, `cos` or `tan` at `x`, settled: `g cos(x)`,
/// `-g sin(x)` and `g / cos²(x)`. At a zero they are `g`, `-x g` -- `-sin`
/// is odd, a zero of the other sign -- and `g`, and `cos`'s below 2^-27 in
/// size [`tiny_sine_times`]; an infinity's is NaN, as its value is -- where
/// the whole numbers, given it, had no answer.
#[inline(always)]
pub(super) fn trig_slope<const FMA: bool>(x: f64, g: f64, kind: Activation) -> Option<f64> {
    if !x.is_finite() {
        return Some(f64::NAN);
    }
    if x == 0.0 {
        return Some(if kind == Activation::Cos { -x * g } else { g });
    }
    if kind == Activation::Cos && x.abs() < 2f64.powi(-27) {
        return tiny_sine_times::<FMA>(x, -g);
    }
    let (value, share) = trig_pair::<FMA>(x, u8::from(kind != Activation::Cos));
    match kind {
        Activation::Sin => times_settled::<FMA>(value, g, share),
        Activation::Cos => times_settled::<FMA>(value.neg(), g, share),
        _ => {
            let inverse = Pair(1.0, 0.0).div::<FMA>(value);
            times_settled::<FMA>(inverse.mul::<FMA>(inverse), g, 2.0 * share)
        }
    }
}

/// `h sin(x)` for `x` below 2^-27 in size, settled: `w = h x` moved towards
/// zero by `w d`, `d = 1 - sin(x) / x` between `x²/6 - x⁴/120` and `x²/6`,
/// less than a quarter of any gap there. So it is `w`'s float `p` unless `w`
/// lies on the halfway point towards zero from `p`, or short of it by less
/// than `w d` -- often, for a gradient that is a small whole number, and too
/// near for any bound on a pair -- and then the float beyond. `Δ`, `w`'s
/// distance past that point, is taken exactly against `w x² / 6` and that
/// less a part in 2^57, which `d`'s bounds put either side of `w d`;
/// between the two, None.
fn tiny_sine_times<const FMA: bool>(x: f64, h: f64) -> Option<f64> {
    let p = h * x;
    if p == 0.0 {
        return Some(p);
    }
    let toward = f64::from_bits(p.to_bits() - 1);
    let gap = (p - toward).abs();
    if p.abs() > 2f64.powi(-960) && h.abs() < 2f64.powi(990) {
        // `w` exact, or past `p` from the halfway point, or short of it by
        // more than `w d`, below `|p| x² 0.17` -- or, where `x²` leaves the
        // normal floats, below the 2^-107 of `|p|` that short is at least.
        let e = error_of::<FMA>(h, x, p);
        let nudge = p.abs() * (x * x) * 0.17;
        if e == 0.0 || (e > 0.0) == (p > 0.0) || e.abs() + nudge < 0.5 * gap {
            return Some(p);
        }
    }
    let (h, m, q) = (h.abs(), x.abs(), p.abs());
    // `6 Δ = 6 |w| - 6 |p| + 3 gap`, against `|h| |x|³ = |w| x²`.
    let mut terms = vec![
        ([6.0, h, m, 1.0], 0),
        ([-6.0, q, 1.0, 1.0], 0),
        ([3.0, gap, 1.0, 1.0], 0),
        ([-h, m, m, m], 0),
    ];
    if super::super::softmax::sign(&Total::of_scaled(&terms)) != Some(true) {
        return Some(p);
    }
    terms.extend([
        ([6.0, h, m, 1.0], -57),
        ([-6.0, q, 1.0, 1.0], -57),
        ([3.0, gap, 1.0, 1.0], -57),
    ]);
    (super::super::softmax::sign(&Total::of_scaled(&terms)) != Some(false)).then_some(toward)
}

/// `sin(x)` and `cos(x)` in whole numbers to `l` limbs, each `(size,
/// negative)`, within a relative 2^-(64 l - 16) of itself: [`reduced_wide`]
/// of `|x|`, and the series in `r`, its positive and negative terms apart.
pub(super) fn trig_wide(x: f64, l: usize) -> ((Wide, bool), (Wide, bool)) {
    let ((r, below), k) = reduced_wide(x.abs(), l);
    let square = r.times(&r, l + 1);
    let series = |first: Wide, step: u64| {
        alternating(first, &square, |n| (2 * n + step - 1) * (2 * n + step), l)
    };
    let (sine, cosine) = (series(r.clone(), 1), series(Wide::of(1.0), 0));
    // `|x| = k π/2 ± r`: the quarter turns' signs, `r`'s on the sine.
    let (sine_of, cosine_of) = match k {
        0 => ((sine, below), (cosine, false)),
        1 => ((cosine.clone(), false), (sine, !below)),
        2 => ((sine, !below), (cosine, true)),
        _ => ((cosine.clone(), true), (sine, below)),
    };
    ((sine_of.0, sine_of.1 != (x < 0.0)), cosine_of)
}

/// `Σ (-1)^n t_n` for `t_0 = first` and `t_n = t_(n-1) q / divisor(n)`, to
/// `l` limbs, its positive and negative terms apart: the series of a sine,
/// a cosine and their quotients, the terms falling from the first.
pub(super) fn alternating(first: Wide, q: &Wide, divisor: impl Fn(u64) -> u64, l: usize) -> Wide {
    let (mut term, mut sum) = (first.clone(), [first, Wide::of(0.0)]);
    // Below the first's last limb, or zero, whose place is far below all.
    let floor = (sum[0].top() - 64 * l as i64 - 16).max(i64::MIN / 8);
    for n in 1u64.. {
        term = term.times(q, l + 1).over(divisor(n), l + 1);
        if term.top() < floor {
            break;
        }
        let side = (n % 2) as usize;
        sum[side] = sum[side].plus(&term, false, l + 1);
    }
    sum[0].plus(&sum[1], true, l)
}

/// `x` reduced mod 2 into `[-1, 1]`, exactly: adding and subtracting `2^52`
/// rounds `x / 2` to a whole number in the floating-point unit's own
/// rounding, two adds and a select a lane, where `round` is a call. Past
/// `2^52`, `x / 2` is whole already, so `x` is even and the remainder 0.
#[inline(always)]
fn reduced_mod_two(x: f64) -> f64 {
    let big = power_of_two(52);
    let half = x * 0.5;
    let shift = big.copysign(half);
    let nearest = (half + shift) - shift;
    if half.abs() >= big {
        0.0
    } else {
        x - (nearest + nearest)
    }
}

/// [`reduced_mod_two`] folded into `[-1/2, 1/2]` by `sin(π r) = sin(π (1 -
/// r))`, both candidates formed and one selected, so that a loop of them
/// vectorizes.
#[inline(always)]
fn folded_for_sin(r: f64) -> f64 {
    let mirrored = 1f64.copysign(r) - r;
    if r.abs() > 0.5 { mirrored } else { r }
}

/// `sin(π x) / (π x)` as a pair, settled, at `m = |x|`, the function even:
/// the sine of `π f` for `f` the exact fold of `m` mod 2, relatively within
/// some 2^-100 of itself, over the pair `π m`. One below 2^-28, where `(π
/// x)² / 6` lies under a quarter of the gap below one; zero at a whole
/// number, as every float past 2^52 is, and at an infinity, the limit.
#[inline(always)]
pub(super) fn sinc_value<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() {
        return Some(x);
    }
    if m < power_of_two(-28) {
        return Some(1.0);
    }
    if m.is_infinite() {
        return Some(0.0);
    }
    let f = folded_for_sin(reduced_mod_two(m));
    if f == 0.0 {
        return Some(0.0);
    }
    let (sine, _) = sin_cos_pi::<FMA>(f);
    settle(
        sine.div::<FMA>(PI_PAIR.mul::<FMA>(Pair(m, 0.0))),
        power_of_two(-96),
    )
}

/// `sin(π x) / (π x)` in whole numbers, for `|x|` at least 2^-28, finite
/// and not whole: to a half, where `π x` is at most `π / 2`, the quotient's
/// own series in `(π x)²`, which needs no division; past it the sine's at
/// `π |f|`, `f` the fold of `|x|` mod 2, with `f`'s sign, over `π |x|`.
pub(super) fn exact_sinc(x: f64, round: Quotient) -> f64 {
    let m = x.abs();
    let f = folded_for_sin(reduced_mod_two(m));
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let pi = pi_wide(l + 1);
        if m <= 0.5 {
            let u = pi.times(&Wide::of(m), l + 1);
            let z = u.times(&u, l + 1);
            let series = alternating(Wide::of(1.0), &z, |n| (2 * n) * (2 * n + 1), l);
            put(&series, &[(1.0, 0)], &[(2.0, 0)]);
        } else {
            let r = pi.times(&Wide::of(f.abs()), l + 1);
            let square = r.times(&r, l + 1);
            let sine = alternating(r, &square, |n| (2 * n) * (2 * n + 1), l);
            let divisor = pi.times(&Wide::of(m), l + 1);
            let inverse = inverse_wide(&divisor, 1.0 / (std::f64::consts::PI * m), l + 1);
            put(
                &sine.times(&inverse, l),
                &[(1f64.copysign(f), 0)],
                &[(4.0, 0)],
            );
        }
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `π² / 3` and `-1 / 10` as pairs, for [`sinc_slope`]'s series.
const PI_SQUARED_THIRD: Pair = Pair(3.289_868_133_696_453, 6.081_344_700_796_952e-17);
const MINUS_TENTH: Pair = Pair(-0.1, 5.551_115_123_125_783e-18);

/// `g` times sinc's slope, `(π x cos(π x) - sin(π x)) / (π x²)`, settled.
///
/// The two terms agree near the origin, where their difference is `-u² / 3`
/// for `u = π x`, and again near the slope's zeros away from it, where
/// `tan(π x)` is `π x`. Below `|u| = 0.1` the slope is the series `-(π² x /
/// 3)(1 - u²/10 + u⁴/280 - u⁶/15120 + u⁸/1330560 - u¹⁰/172972800)`, the
/// leading product and `u² / 10` pairs and the rest, under a thousandth of
/// it, float64; its first dropped term is `42 u¹² / 15!` of the whole. Past
/// it the slope is the sine and cosine of `π r` for the exact `r = x mod 2`,
/// from [`sin_cos_pi`], each within 2^-104 of the larger, as pairs, settled
/// by a bound on the numerator taken against its size: near a zero the
/// numerator cancels and the bound leaves it to the whole numbers. A whole
/// `x` -- as every float past 2^52 is -- or an infinite one has `sin(π x)`
/// zero and the slope `cos(π x) / x`.
#[inline(always)]
pub(super) fn sinc_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let m = x.abs();
    if m == 0.0 {
        // Zero, signed as the slope beside it, `-x`'s.
        return Some(-x * g);
    }
    if m * std::f64::consts::PI < 0.1 {
        if m < power_of_two(-500) || g.abs() >= power_of_two(900) {
            return None;
        }
        let u = PI_PAIR.mul::<FMA>(Pair(x, 0.0));
        let s = u.mul::<FMA>(u);
        let w = s.0;
        let rest = w
            * w
            * (1.0 / 280.0 + w * (-1.0 / 15120.0 + w * (1.0 / 1_330_560.0 - w / 172_972_800.0)));
        let series = Pair(1.0, 0.0)
            .add(s.mul::<FMA>(MINUS_TENTH))
            .add(Pair(rest, 0.0));
        let slope = PI_SQUARED_THIRD
            .mul::<FMA>(Pair(-x, 0.0))
            .mul::<FMA>(series);
        return times_settled::<FMA>(slope, g, power_of_two(-70));
    }
    let r = reduced_mod_two(x);
    let f = folded_for_sin(r);
    if f == 0.0 {
        let cosine = if r == 0.0 { 1.0 } else { -1.0 };
        return Some((cosine * g) / x);
    }
    let (sine, cosine) = sin_cos_pi::<FMA>(f);
    let cosine = if r.abs() > 0.5 { cosine.neg() } else { cosine };
    let u = PI_PAIR.mul::<FMA>(Pair(x, 0.0));
    let lead = u.mul::<FMA>(cosine);
    let numerator = lead.add(sine.neg());
    let slope = numerator.div::<FMA>(u.mul::<FMA>(Pair(x, 0.0)));
    // Each of the sine and cosine within 2^-104, and `u` times the cosine's
    // error: the numerator within 2^-100 of the sizes, relative to itself.
    let size = lead.0.abs() + sine.0.abs() + u.0.abs();
    times_settled::<FMA>(slope, g, power_of_two(-100) * size / numerator.0.abs())
}

/// `g` times sinc's slope in whole numbers, for a finite `x` that is not
/// whole: below `|π x| = 1/2` the series `-(π² x / 3) Σ (-1)^k c_k u^2k`,
/// `c_k / c_(k-1) = 1 / (2k (2k + 3))`; past it `(π m C - S) / (π m²)` with
/// `x`'s sign, `S` and `C` the sine and cosine of `π x`, from their series at
/// `π |f|` for `f` the fold of `m = |x|` mod 2, each with its sign, as wide
/// as their cancellation takes.
pub(super) fn exact_sinc_slope(x: f64, g: f64, round: Quotient) -> f64 {
    let m = x.abs();
    let sign = if x < 0.0 { -g } else { g };
    let r = reduced_mod_two(m);
    let f = folded_for_sin(r);
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let pi = pi_wide(l + 1);
        let u = pi.times(&Wide::of(m), l + 1);
        if m * std::f64::consts::PI < 0.5 {
            let z = u.times(&u, l + 1);
            let lead = pi.times(&u, l + 1).over(3, l + 1);
            let series = alternating(lead, &z, |k| (2 * k) * (2 * k + 3), l);
            put(&series, &[(-sign, 0)], &[(g.abs(), 1)]);
        } else {
            let t = pi.times(&Wide::of(f.abs()), l + 1);
            let square = t.times(&t, l + 1);
            let sine = alternating(t, &square, |n| (2 * n) * (2 * n + 1), l + 1);
            let cosine = alternating(Wide::of(1.0), &square, |n| (2 * n - 1) * (2 * n), l + 1);
            let divisor = u.times(&Wide::of(m), l + 1);
            let estimate = 1.0 / (std::f64::consts::PI * m * m);
            let inverse = inverse_wide(&divisor, estimate, l + 1);
            let turned = if r.abs() > 0.5 { -sign } else { sign };
            put(
                &u.times(&cosine, l + 1).times(&inverse, l),
                &[(turned, 0)],
                &[(g.abs(), 2)],
            );
            put(
                &sine.times(&inverse, l),
                &[(-sign * 1f64.copysign(f), 0)],
                &[(g.abs(), 2)],
            );
        }
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `atan(j / 16)` for `j` from 0 to 16, as pairs within 2^-107 of
/// themselves.
const SIXTEENTHS: [Pair; 17] = [
    Pair(0.0, 0.0),
    Pair(0.06241880999595735, -1.5490756308295046e-18),
    Pair(0.12435499454676144, -3.1253241424539383e-18),
    Pair(0.18534794999569476, 4.180692268843079e-18),
    Pair(0.24497866312686414, 1.0698755618734451e-17),
    Pair(0.3028848683749714, -1.1010827903001369e-17),
    Pair(0.35877067027057225, -2.4623815582638635e-17),
    Pair(0.4124104415973873, -1.587652227770689e-17),
    Pair(0.4636476090008061, 2.2698777452961687e-17),
    Pair(0.5123894603107377, -2.5462781472855804e-17),
    Pair(0.5585993153435624, -5.4556305485916264e-18),
    Pair(0.6022873461349642, 2.950430737228402e-17),
    Pair(0.6435011087932844, 1.5834785051444286e-17),
    Pair(0.6823165548747481, 6.943223671560008e-18),
    Pair(0.7188299996216245, -2.1478388444456983e-17),
    Pair(0.7531512809621944, -2.4256934659182068e-17),
    Pair(std::f64::consts::FRAC_PI_4, 3.061616997868383e-17),
];

/// `(-1)^n / (2n + 1)` for `n` from zero, as pairs within 2^-108 of
/// themselves: `atan(u) = u Σ a_n u^2n`, the first left out below 2^-114
/// of the sum for `|u|` at most 1/32.
const ARCTANGENT: [Pair; 11] = [
    Pair(1.0, 0.0),
    Pair(-0.3333333333333333, -1.850371707708594e-17),
    Pair(0.2, -1.1102230246251566e-17),
    Pair(-0.14285714285714285, -7.93016446160826e-18),
    Pair(0.1111111111111111, 6.1679056923619804e-18),
    Pair(-0.09090909090909091, 2.523234146875356e-18),
    Pair(0.07692307692307693, -4.270088556250602e-18),
    Pair(-0.06666666666666667, -9.251858538542971e-19),
    Pair(0.058823529411764705, 8.163404592832033e-19),
    Pair(-0.05263157894736842, -2.921639538487254e-18),
    Pair(0.047619047619047616, 2.64338815386942e-18),
];

/// `atan(t)` for a pair `t` from zero to a little past one: `atan(c) +
/// atan(u)` for `c` the sixteenth nearest `t` and `u = (t - c) / (1 + c t)`,
/// at most 1/32 in size, within some 2^-104 of itself. `t - c` is exact,
/// and so is all of `u` where `c` is zero.
#[inline(always)]
fn atan_pair<const FMA: bool>(t: Pair) -> Pair {
    let j = (16.0 * t.0).round();
    let c = Pair(j / 16.0, 0.0);
    let u = t
        .add(c.neg())
        .div::<FMA>(Pair(1.0, 0.0).add(t.mul::<FMA>(c)));
    let sum = horner::<FMA>(&ARCTANGENT, 5, u.mul::<FMA>(u));
    SIXTEENTHS[j as usize].add(sum.mul::<FMA>(u))
}

/// `atan(y / x)` for pairs not below zero, not both zero: [`atan_pair`] of
/// the smaller over the larger, or `π / 2` less it -- at least `π / 4`.
#[inline(always)]
fn angle<const FMA: bool>(y: Pair, x: Pair) -> Pair {
    if y.0 <= x.0 {
        atan_pair::<FMA>(y.div::<FMA>(x))
    } else {
        Pair(HALF_PI[0], HALF_PI[1]).add(atan_pair::<FMA>(x.div::<FMA>(y)).neg())
    }
}

one_copy! {
    /// `atan(x)`, `asin(x)` or `acos(x)` for `which` 0, 1 or 2, `|x|` at
    /// most one for the last two, as a pair within some 2^-98 of itself: the
    /// [`angle`] of `(|x|, 1)`, `(|x|, s)` or `(s, |x|)` for `s = √((1 - x)
    /// (1 + x))`, both factors exact as pairs, with the sign of `x` -- or
    /// below zero for `acos`, `π` less it.
    fn arc_pair = arc_pair_inner(x: f64, which: u8) -> Pair
}

/// See [`arc_pair`].
#[inline(always)]
fn arc_pair_inner<const FMA: bool>(x: f64, which: u8) -> Pair {
    let m = Pair(x.abs(), 0.0);
    let value = if which == 0 {
        angle::<FMA>(m, Pair(1.0, 0.0))
    } else {
        let (below, above) = (two_sum(1.0, -m.0), two_sum(1.0, m.0));
        let root = sqrt_pair::<FMA>(Pair(below.0, below.1).mul::<FMA>(Pair(above.0, above.1)));
        if which == 1 {
            angle::<FMA>(m, root)
        } else {
            angle::<FMA>(root, m)
        }
    };
    match (which, x < 0.0) {
        (2, true) => Pair(2.0 * HALF_PI[0], 2.0 * HALF_PI[1]).add(value.neg()),
        (0 | 1, true) => value.neg(),
        _ => value,
    }
}

/// `atan`, `asin` or `acos` of `x`, settled. `atan` and `asin` are `x`
/// itself below 2^-27 in size, within `x³ / 3` and `x³ / 6` of it, below a
/// quarter of its gap; `atan` is the float nearest `±π / 2` from 2^53, where
/// it lies within `1 / x` of it, and at the infinities. `asin` and `acos`
/// are NaN past one in size, and at one the floats nearest `±π / 2`, zero
/// and `π`.
#[inline(always)]
pub(super) fn arc_value<const FMA: bool>(x: f64, kind: Activation) -> Option<f64> {
    let m = x.abs();
    let which = match kind {
        Activation::Atan => 0,
        Activation::Asin => 1,
        _ => 2,
    };
    if which == 0 {
        if m.is_nan() || m < 2f64.powi(-27) {
            return Some(x);
        }
        if m >= 2f64.powi(53) {
            return Some(std::f64::consts::FRAC_PI_2.copysign(x));
        }
    } else {
        if m.is_nan() || m > 1.0 {
            return Some(f64::NAN);
        }
        if m == 1.0 {
            return Some(match (which, x > 0.0) {
                (1, _) => std::f64::consts::FRAC_PI_2.copysign(x),
                (_, true) => 0.0,
                _ => std::f64::consts::PI,
            });
        }
        if which == 1 && m < 2f64.powi(-27) {
            return Some(x);
        }
    }
    settle(arc_pair::<FMA>(x, which), 2f64.powi(-96))
}

/// `g` times the slope of `atan`, `asin` or `acos` at `x`, settled: `g /
/// (1 + x²)`, as `g 4^-k / (y² + 4^-k)` for `x = 2^k y`, `y` from one to
/// two, so that nothing leaves the range, and `±g / √((1 - x)(1 + x))`. `g`
/// itself, or `-g`, below 2^-27 in size, where they lie within `g x²` of
/// it; `g / 2` exactly at `atan`'s `±1`, and a zero of `g`'s sign at its
/// infinities. `asin`'s and `acos`'s are infinite at `±1`, NaN past it.
#[inline(always)]
pub(super) fn arc_slope<const FMA: bool>(x: f64, g: f64, kind: Activation) -> Option<f64> {
    let m = x.abs();
    let g = if kind == Activation::Acos { -g } else { g };
    if m < 2f64.powi(-27) {
        return Some(g);
    }
    if kind == Activation::Atan {
        if m == 1.0 || m.is_infinite() {
            return Some(g * if m == 1.0 { 0.5 } else { 0.0 });
        }
        let k = (m.to_bits() >> 52) as i32 - 1023;
        let y = m * power_of_two(-k);
        let square = Pair(y * y, error_of::<FMA>(y, y, y * y)).add(Pair(power_of_two(-2 * k), 0.0));
        return times_scaled::<FMA>(Pair(1.0, 0.0).div::<FMA>(square), -2 * k, g, 2f64.powi(-96));
    }
    if m.is_nan() || m >= 1.0 {
        return Some(if m == 1.0 { g / 0.0 } else { f64::NAN });
    }
    let (below, above) = (two_sum(1.0, -m), two_sum(1.0, m));
    let root = sqrt_pair::<FMA>(Pair(below.0, below.1).mul::<FMA>(Pair(above.0, above.1)));
    times_settled::<FMA>(Pair(1.0, 0.0).div::<FMA>(root), g, 2f64.powi(-96))
}

/// `atan2(y, x)` where an operand is a zero or an infinity, IEEE's table,
/// each a multiple of `π / 4` and the float nearest it, with the sign of
/// `y`: a zero `y` makes zero towards a positive `x` or `+0` and `π`
/// towards a negative one or `-0`; a zero `x` makes `π / 2`; an infinite
/// `y` makes `π / 4`, `3π / 4` or `π / 2` as `x` is `+∞`, `-∞` or finite;
/// and an infinite `x` beside a finite `y` zero or `π`.
fn atan2_axes(y: f64, x: f64) -> f64 {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let angle = if y == 0.0 {
        if x > 0.0 || (x == 0.0 && x.is_sign_positive()) {
            0.0
        } else {
            PI
        }
    } else if y.is_infinite() {
        if x == f64::INFINITY {
            FRAC_PI_4
        } else if x == f64::NEG_INFINITY {
            // The float nearest `3π / 4`, a fifth of an ulp below it.
            3.0 * FRAC_PI_4
        } else {
            FRAC_PI_2
        }
    } else if x == 0.0 {
        FRAC_PI_2
    } else if x > 0.0 {
        0.0
    } else {
        PI
    };
    angle.copysign(y)
}

one_copy! {
    /// The [`angle`] of `(m, n)` as a pair, or `π` less it `behind` the
    /// y-axis, both taken a common power of two nearer one so that the
    /// pair's products and quotient stay among the normal floats.
    fn atan2_pair = atan2_pair_inner(m: f64, n: f64, behind: bool) -> Pair
}

/// See [`atan2_pair`].
#[inline(always)]
fn atan2_pair_inner<const FMA: bool>(m: f64, n: f64, behind: bool) -> Pair {
    let (m, n) = if m.max(n) < 2f64.powi(-1000) {
        (m * 2f64.powi(1000), n * 2f64.powi(1000))
    } else {
        (m, n)
    };
    let unit = power_of_two(1023 - (m.max(n).to_bits() >> 52) as i32);
    let a = angle::<FMA>(Pair(m * unit, 0.0), Pair(n * unit, 0.0));
    if behind {
        Pair(2.0 * HALF_PI[0], 2.0 * HALF_PI[1]).add(a.neg())
    } else {
        a
    }
}

/// `atan2(y, x)`, the angle of `(x, y)`, settled: IEEE's table at the axes
/// and the infinities, NaN for a NaN; and where `|y / x|` is below the
/// normal floats, the quotient itself, rounded once, or `π` behind the
/// y-axis -- the angle lies within the quotient's cube of it, below any gap
/// there -- but where the quotient is the halfway point below its rounding,
/// whose even neighbour lies away from the angle, the float beneath.
/// Otherwise [`atan2_pair`], with the sign of `y`.
#[inline(always)]
pub(super) fn atan2_settled<const FMA: bool>(y: f64, x: f64) -> Option<f64> {
    if y.is_nan() || x.is_nan() {
        return Some(y + x);
    }
    let (m, n) = (y.abs(), x.abs());
    if m == 0.0 || n == 0.0 || m.is_infinite() || n.is_infinite() {
        return Some(atan2_axes(y, x));
    }
    let q = m / n;
    if q < f64::MIN_POSITIVE {
        let below = q != 0.0
            && super::super::softmax::sign(&Total::of_scaled(&[
                ([m, 1.0, 1.0, 1.0], 0),
                ([-q, n, 1.0, 1.0], 0),
                ([n, 1.0, 1.0, 1.0], -1075),
            ]))
            .is_none();
        let angle = if x < 0.0 {
            std::f64::consts::PI
        } else if below {
            f64::from_bits(q.to_bits() - 1)
        } else {
            q
        };
        return Some(angle.copysign(y));
    }
    settle(atan2_pair::<FMA>(m, n, x < 0.0), 2f64.powi(-96)).map(|v| v.copysign(y))
}

/// `g` times `atan2`'s slope in `y` at `(y, x)`, `g x / (x² + y²)`, or with
/// `wrt_y` false its slope in `x`, `-g y / (x² + y²)`, settled: NaN beside a
/// NaN and at the origin; at an infinity the slope's limit of zero times
/// `g`; a zero numerator, `g` or an infinite `g` the numerator times `g`.
/// Otherwise the operands taken a common power of two nearer one, the sum
/// of squares a pair, and their quotient times `g`; a numerator too small
/// to scale exactly, None.
#[inline(always)]
pub(super) fn atan2_slope_settled<const FMA: bool>(
    y: f64,
    x: f64,
    g: f64,
    wrt_y: bool,
) -> Option<f64> {
    let num = if wrt_y { x } else { -y };
    if y.is_nan() || x.is_nan() || g.is_nan() {
        return Some(f64::NAN);
    }
    if x.is_infinite() || y.is_infinite() {
        return Some(0.0 * g);
    }
    if x == 0.0 && y == 0.0 {
        return Some(f64::NAN);
    }
    if num == 0.0 || g == 0.0 || g.is_infinite() {
        return Some(num * g);
    }
    // Taken 2^1000 up first where both are below 2^-1000, which the slope,
    // a quotient of degree -1, gives back as 2^1000 of its own.
    let (y, x, num, up) = if y.abs().max(x.abs()) < 2f64.powi(-1000) {
        let up = 2f64.powi(1000);
        (y * up, x * up, num * up, 1000)
    } else {
        (y, x, num, 0)
    };
    let k = (y.abs().max(x.abs()).to_bits() >> 52) as i32 - 1023;
    let unit = power_of_two(-k);
    let (y, x, n) = (y * unit, x * unit, num * unit);
    if n.abs() < 2f64.powi(-1000) {
        return None;
    }
    let square = |v: f64| Pair(v * v, error_of::<FMA>(v, v, v * v));
    let w = Pair(n, 0.0).div::<FMA>(square(x).add(square(y)));
    times_scaled::<FMA>(w, up - k, g, 2f64.powi(-100))
}

/// `atan`, `asin` or `acos` of `x` in whole numbers to `l` limbs, as `q π/2
/// + s W`, `q` and `s` small whole numbers and `W` within a relative
/// 2^-(64 l - 16) of itself; `atan`'s and `asin`'s for `|x|`, their sign
/// left to the caller. `atan`'s is [`angle_wide`] of `|x|` and one; for
/// `asin` and `acos`, `W` is the `atan` of the smaller of `t` and `1 / t`
/// for `t = |x| / √((1 - x)(1 + x))`, by [`euler`]: the factor in front is
/// `|x| √((1 - x)(1 + x))`, and `z` is `x²` or `(1 - x)(1 + x)`.
pub(super) fn arc_wide(x: f64, kind: Activation, l: usize) -> (f64, f64, Wide) {
    let m = x.abs();
    if kind == Activation::Atan {
        return angle_wide(m, 1.0, l);
    }
    let (wide, one) = (Wide::of(m), Wide::of(1.0));
    let square = one
        .plus(&wide, true, l)
        .times(&one.plus(&wide, false, l), l);
    let estimate = 1.0 / ((1.0 - m) * (1.0 + m)).sqrt();
    let root = square.times(&inverse_sqrt_wide(&square, estimate, l), l);
    let far = m * m > 0.5;
    let z = if far { square } else { wide.times(&wide, l) };
    let arc = euler(wide.times(&root, l), &z, l);
    // `acos(|x|)` is `π / 2` less `asin(|x|)`, and below zero `π` less that.
    let (q, s) = if far { (1.0, -1.0) } else { (0.0, 1.0) };
    let (q, s) = match (kind, x < 0.0) {
        (Activation::Acos, false) => (1.0 - q, -s),
        (Activation::Acos, true) => (1.0 + q, s),
        _ => (q, s),
    };
    (q, s, arc)
}

/// `atan(m / n)` for positive finite floats, as [`arc_wide`]'s `q π/2 + s
/// W`: `W` the `atan` of the smaller over the larger by [`euler`], with
/// `m n / (m² + n²)` in front and `z` the smaller's square over `m² + n²`,
/// at most a half; both taken a common power of two nearer one, so that
/// neither square leaves the range, and `π / 2` less it where `m` is the
/// larger.
pub(super) fn angle_wide(m: f64, n: f64, l: usize) -> (f64, f64, Wide) {
    let shift = i64::from(((m.max(n).to_bits() >> 52) as i32 - 1023).max(-1022));
    let (mut a, mut b) = (Wide::of(m), Wide::of(n));
    a.e -= shift;
    b.e -= shift;
    let (aa, bb) = (a.times(&a, l), b.times(&b, l));
    let sum = aa.plus(&bb, false, l);
    let unit = power_of_two(-shift as i32);
    let estimate = 1.0 / ((m * unit) * (m * unit) + (n * unit) * (n * unit));
    let inverse = inverse_wide(&sum, estimate, l);
    let far = m > n;
    let z = if far { bb } else { aa }.times(&inverse, l);
    let arc = euler(a.times(&b, l).times(&inverse, l), &z, l);
    if far {
        (1.0, -1.0, arc)
    } else {
        (0.0, 1.0, arc)
    }
}

/// `front Σ (2k)!! / (2k + 1)!! z^k` for `z` at most a half: every term
/// positive and under half the one before, to where a term falls below the
/// limbs kept -- Euler's series for `atan(t)`, `front = t / (1 + t²)` and
/// `z = t² / (1 + t²)`.
fn euler(front: Wide, z: &Wide, l: usize) -> Wide {
    let (mut term, mut sum) = (Wide::of(1.0), Wide::of(1.0));
    for k in 1u64.. {
        term = term
            .times(z, l)
            .times(&Wide::of((2 * k) as f64), l)
            .over(2 * k + 1, l);
        if term.top() < sum.top() - 64 * l as i64 - 16 {
            break;
        }
        sum = sum.plus(&term, false, l);
    }
    front.times(&sum, l)
}
