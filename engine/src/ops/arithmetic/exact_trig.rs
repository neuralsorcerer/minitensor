// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `sin`, `cos` and `tan` of a float64, and their slopes, each the float
//! nearest its exact value.
//!
//! `x = k π/2 + r` with `|r|` at most a little past `π/4`, and the answer
//! is `±sin(r)` or `±cos(r)` as `k` falls, or their quotient: each a series
//! in pairs of floats, settled by a bound. Below 2^30 the reduction takes
//! `π/2` in three floats, exactly as far as its first two go; past it, `2/π`
//! to as many limbs as `x`'s size takes. Where the bound cannot say, the
//! same in whole numbers. None of these values but at zero is a halfway
//! point between floats, so that more limbs always settle it.

use super::super::wide::two_over_pi_wide;
use super::*;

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
fn pair_of(wide: &Wide, negative: bool) -> Pair {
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
    let coefficients: &[Pair] = if cosine { &COSINE } else { &SINE };
    let mut sum = coefficients[coefficients.len() - 1];
    for &c in coefficients[..coefficients.len() - 1].iter().rev() {
        sum = sum.mul::<FMA>(square).add(c);
    }
    if cosine { sum } else { sum.mul::<FMA>(r) }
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
/// `-g sin(x)` and `g / cos²(x)`. At zero they are `g`, `-0 g` and `g`.
#[inline(always)]
pub(super) fn trig_slope<const FMA: bool>(x: f64, g: f64, kind: Activation) -> Option<f64> {
    if x == 0.0 {
        return Some(if kind == Activation::Cos { -0.0 * g } else { g });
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

/// `sin(x)` and `cos(x)` in whole numbers to `l` limbs, each `(size,
/// negative)`, within a relative 2^-(64 l - 16) of itself: [`reduced_wide`]
/// of `|x|`, and the series in `r`, its positive and negative terms apart.
pub(super) fn trig_wide(x: f64, l: usize) -> ((Wide, bool), (Wide, bool)) {
    let ((r, below), k) = reduced_wide(x.abs(), l);
    let square = r.times(&r, l + 1);
    let series = |first: Wide, step: u64| {
        let (mut term, mut sum) = (first.clone(), [first, Wide::of(0.0)]);
        for n in 1u64.. {
            term = term
                .times(&square, l + 1)
                .over((2 * n + step - 1) * (2 * n + step), l + 1);
            if term.top() < sum[0].top() - 64 * l as i64 - 16 {
                break;
            }
            let side = (n % 2) as usize;
            sum[side] = sum[side].plus(&term, false, l + 1);
        }
        sum[0].plus(&sum[1], true, l)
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
