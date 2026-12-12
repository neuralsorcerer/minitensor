// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `lgamma(x) = log |Γ(x)|`, its slope `digamma(x)`, and `digamma`'s slope
//! `trigamma(x)`: each the float nearest its exact value, and each slope
//! times its incoming gradient rounded once.
//!
//! Above zero each is moved up by its recurrence -- `lgamma(y) = lgamma(y +
//! n) - log(y (y + 1) ... (y + n - 1))`, `digamma(y) = digamma(y + n) - Σ
//! 1/(y + i)` and `trigamma(y) = trigamma(y + n) + Σ 1/(y + i)²`, the sums as
//! one fraction -- to where the series in `1/w²` the Bernoulli numbers make
//! have fallen far enough before they turn: Stirling's, and its derivatives.
//! What each leaves out is under the first term it leaves out, of that
//! term's sign. Below zero each reflects to `-x`: `log π - log |x sin(πx)| -
//! lgamma(-x)`, `digamma(-x) - 1/x - π cot(πx)` and `π² / sin²(πx) + 1/x² -
//! trigamma(-x)`. Below 2^-30 in size each is its series about zero.
//!
//! Each is taken in pairs of floats and settled by a bound measured against
//! the sizes of the terms it sums, which next to a zero of `lgamma` or of
//! `digamma` cancel; where the bound does not say which float is nearest,
//! in whole numbers -- the logarithms `k log 2 + log1p(u)`, the series to as
//! many limbs as it takes, its Bernoulli numbers from the tangent numbers,
//! which Knuth and Buckholtz's recurrence builds by sums of positive terms.
//! Through `libm`'s `lgamma` and float64 formulas a third of `lgamma`'s
//! values and a fifth of `digamma`'s were an ulp or more from the nearest
//! float.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::OnceLock;

use super::trig::{alternating, pair_of};
use super::*;
use crate::ops::arithmetic::extended::{PI, sin_cos_pi};

/// Below this in size each function is its series about zero, the terms it
/// leaves out under 2^-110 of the whole.
const TINY: f64 = 9.313_225_746_154_785e-10;

/// From this `lgamma(x)` is `x (log x - 1)`, the rest below 2^-890 of it, and
/// `trigamma(x)` is `1/x`: taken as `p 2^n`, so that neither leaves the
/// floats' range.
const LARGE: f64 = 8.452_712_498_170_644e270;

/// The pairs' series are summed past this: each then leaves out under
/// 2^-108 of the terms it is added to.
const PAIR_SHIFT: f64 = 16.0;

/// What the pairs may lack, relative to the sum of the sizes of the terms
/// they add: some sixty products and sums of pairs, each within 2^-104 of
/// its operands, and the logarithms within 2^-98 of their parts.
const PAIR_ERROR: f64 = 5.048_709_793_414_476e-29;

/// Euler's constant `γ`, `ζ(2) = π²/6` and `ζ(3)`, as pairs.
const EULER: Pair = Pair(std::f64::consts::EULER_GAMMA, -4.942_915_152_430_645e-18);
const ZETA2: Pair = Pair(1.644_934_066_848_226_4, 3.040_672_350_398_476e-17);
const ZETA3: Pair = Pair(1.202_056_903_159_594_2, 4.875_891_010_379_532e-17);

/// `log(2π) / 2`, `log π` and `π²`, as pairs.
const HALF_LN_TAU: Pair = Pair(0.918_938_533_204_672_8, -3.878_294_158_067_241_4e-17);
const LN_PI: Pair = Pair(1.144_729_885_849_400_2, 1.026_595_116_270_782_6e-17);
const PI_SQUARED: Pair = Pair(9.869_604_401_089_358, 6.265_295_508_739_711e-16);

/// Which function [`gamma_parts`] takes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Gamma {
    /// `lgamma`.
    Log,
    /// `digamma`, `lgamma`'s slope.
    Psi,
    /// `trigamma`, `digamma`'s slope.
    Trigamma,
}

/// A series `Σ a_k u^(k - 1)` in `u = 1/w²`, `k` from one to twenty: its
/// first six coefficients as pairs, the rest, whose terms fall below 2^-53
/// of the whole, as floats.
struct Series {
    head: [Pair; 6],
    tail: [f64; 14],
}

/// `B_2k / (2k (2k - 1))`: Stirling's series for `lgamma`, times `w`.
const LGAMMA_SERIES: Series = Series {
    head: [
        Pair(0.083_333_333_333_333_33, 4.625_929_269_271_485e-18),
        Pair(-0.002_777_777_777_777_778, 1.060_108_790_874_715_4e-19),
        Pair(0.000_793_650_793_650_793_7, 6.883_823_317_368_282e-22),
        Pair(-0.000_595_238_095_238_095_3, 5.369_382_187_547_26e-20),
        Pair(0.000_841_750_841_750_841_7, 3.687_017_488_923_769_4e-20),
        Pair(-0.001_917_526_917_526_917_6, 1.067_570_277_687_247_5e-19),
    ],
    tail: [
        0.006_410_256_410_256_41,
        -0.029_550_653_594_771_242,
        0.179_644_372_368_830_57,
        -1.392_432_216_905_901_1,
        13.402_864_044_168_393,
        -156.848_284_626_002_03,
        2_193.103_333_333_333_5,
        -36_108.771_253_724_99,
        691_472.268_851_313,
        -15_238_221.539_407_415,
        382_900_751.391_414_17,
        -10_882_266_035.784_391,
        347_320_283_765.002_26,
        -12_369_602_142_269.275,
    ],
};

/// `B_2k / 2k`: `digamma`'s series, times `w²`.
const DIGAMMA_SERIES: Series = Series {
    head: [
        Pair(0.083_333_333_333_333_33, 4.625_929_269_271_485e-18),
        Pair(-0.008_333_333_333_333_333, -1.156_482_317_317_871_4e-19),
        Pair(0.003_968_253_968_253_968, 2.202_823_461_557_85e-19),
        Pair(-0.004_166_666_666_666_667, -5.782_411_586_589_357e-20),
        Pair(0.007_575_757_575_757_576, -2.102_695_122_396_13e-19),
        Pair(-0.021_092_796_092_796_094, 1.391_167_739_953_073_2e-18),
    ],
    tail: [
        0.083_333_333_333_333_33,
        -0.443_259_803_921_568_6,
        3.053_954_330_270_119_8,
        -26.456_212_121_212_122,
        281.460_144_927_536_25,
        -3_607.510_546_398_046_2,
        54_827.583_333_333_336,
        -974_936.823_850_574_7,
        20_052_695.796_688_08,
        -472_384_867.721_629_9,
        12_635_724_795.916_666,
        -380_879_311_252.453_7,
        12_850_850_499_305.084,
        -482_414_483_548_501.7,
    ],
};

/// `B_2k`: `trigamma`'s series, times `w³`.
const TRIGAMMA_SERIES: Series = Series {
    head: [
        Pair(0.166_666_666_666_666_66, 9.251_858_538_542_97e-18),
        Pair(-0.033_333_333_333_333_33, -4.625_929_269_271_486e-19),
        Pair(0.023_809_523_809_523_808, 1.321_694_076_934_71e-18),
        Pair(-0.033_333_333_333_333_33, -4.625_929_269_271_486e-19),
        Pair(0.075_757_575_757_575_76, -2.102_695_122_396_13e-18),
        Pair(-0.253_113_553_113_553_1, -1.106_156_273_619_203_7e-17),
    ],
    tail: [
        1.166_666_666_666_666_7,
        -7.092_156_862_745_098,
        54.971_177_944_862_156,
        -529.124_242_424_242_4,
        6_192.123_188_405_797,
        -86_580.253_113_553_12,
        1_425_517.166_666_666_7,
        -27_298_231.067_816_094,
        601_580_873.900_642_4,
        -15_116_315_767.092_157,
        429_614_643_061.166_7,
        -13_711_655_205_088.332,
        488_332_318_973_593.2,
        -1.929_657_934_194_006_8e16,
    ],
};

/// `series` at `u`: the floats' terms first, then the pairs'.
#[inline(always)]
fn sum<const FMA: bool>(series: &Series, u: Pair) -> Pair {
    let mut tail = 0.0;
    for &c in series.tail.iter().rev() {
        tail = tail * u.0 + c;
    }
    let mut total = Pair(tail, 0.0);
    for &c in series.head.iter().rev() {
        total = total.mul::<FMA>(u).add(c);
    }
    total
}

/// `log(w)` of a positive pair, and the size of the two parts it is the sum
/// of: `k log 2 + log1p(m - 1 + low 2^-k)` for `w = m 2^k`, `m` near one.
#[inline(always)]
fn ln_of<const FMA: bool>(w: Pair) -> (Pair, f64) {
    let (m, k) = split_near_one(w.0);
    let rest = Pair(m - 1.0, 0.0).add(Pair(w.1 * power_of_two(-k), 0.0));
    let tail = ln_1p_pair::<FMA>(rest);
    let whole = Pair(f64::from(k), 0.0).mul::<FMA>(LN_2);
    (whole.add(tail), whole.0.abs() + tail.0.abs())
}

/// `x = s 2^e` for a finite `x` that is not zero, `|s|` from one to under
/// two.
#[inline(always)]
fn significand(x: f64) -> (f64, i32) {
    let (x, shift) = if x.abs() < f64::MIN_POSITIVE {
        (x * power_of_two(64), -64)
    } else {
        (x, 0)
    };
    let e = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    (x * power_of_two(-e), e + shift)
}

one_copy! {
    /// See [`gamma_inner`].
    fn gamma_parts = gamma_inner(x: f64, which: Gamma) -> (Pair, i32, f64)
}

/// `(p, n, share)`: `which` of `x` as `p 2^n` within a relative `share` of
/// it, for a finite `x` that is not a pole -- and for `lgamma` not one or
/// two, its zeros.
#[inline(always)]
fn gamma_inner<const FMA: bool>(x: f64, which: Gamma) -> (Pair, i32, f64) {
    if x.abs() < TINY {
        return tiny::<FMA>(x, which);
    }
    if x >= LARGE && which != Gamma::Psi {
        let (s, e) = significand(x);
        if which == Gamma::Trigamma {
            return (Pair(1.0, 0.0).div::<FMA>(Pair(s, 0.0)), -e, PAIR_ERROR);
        }
        let (log, _) = ln_of::<FMA>(Pair(x, 0.0));
        return (
            Pair(s, 0.0).mul::<FMA>(log.add(Pair(-1.0, 0.0))),
            e,
            PAIR_ERROR,
        );
    }
    // Below zero reflected to `-x`, its value at `-x` taken first: one copy
    // of the recurrence and the series in each build.
    let (mut value, mut size) = positive::<FMA>(x.abs(), which);
    if x < 0.0 {
        (value, size) = reflected::<FMA>(x, which, value, size);
    }
    (value, 0, PAIR_ERROR * size / value.0.abs())
}

/// The series about zero, for `x` below [`TINY`] in size and not zero, as
/// [`gamma_inner`] gives them: `-log|x| - γx + ζ(2) x²/2 - ζ(3) x³/3`,
/// `2^-e (-1/s - γ 2^e + ζ(2) s 2^2e - ζ(3) s² 2^3e)` and `2^-2e (1/s² +
/// ζ(2) 2^2e - 2ζ(3) s 2^3e)` for `x = s 2^e`.
#[inline(always)]
fn tiny<const FMA: bool>(x: f64, which: Gamma) -> (Pair, i32, f64) {
    if which == Gamma::Log {
        let (log, size) = ln_of::<FMA>(Pair(x.abs(), 0.0));
        let rest = EULER
            .mul::<FMA>(Pair(x, 0.0))
            .add(Pair(x * x * (ZETA3.0 / 3.0 * x - ZETA2.0 / 2.0), 0.0));
        let value = log.add(rest).neg();
        return (value, 0, PAIR_ERROR * (size + rest.0.abs()) / value.0.abs());
    }
    let (s, e) = significand(x);
    let lift = |c: Pair, n: i32| Pair(c.0 * power_of_two(n), c.1 * power_of_two(n));
    if which == Gamma::Psi {
        let p = Pair(1.0, 0.0)
            .div::<FMA>(Pair(s, 0.0))
            .add(lift(EULER, e))
            .add(Pair(
                s * (ZETA3.0 * s * power_of_two(3 * e) - ZETA2.0 * power_of_two(2 * e)),
                0.0,
            ));
        return (p.neg(), -e, PAIR_ERROR);
    }
    let square = Pair(s, 0.0).mul::<FMA>(Pair(s, 0.0));
    let p = Pair(1.0, 0.0)
        .div::<FMA>(square)
        .add(lift(ZETA2, 2 * e))
        .add(Pair(-2.0 * ZETA3.0 * s * power_of_two(3 * e), 0.0));
    (p, -2 * e, PAIR_ERROR)
}

/// `which` of a positive `y`, from [`TINY`] up and below [`LARGE`] but for
/// `digamma`, as a pair, and the sum of the sizes of the terms it adds: the
/// series at `w = y + n` past [`PAIR_SHIFT`], and the `n` steps that take
/// `y` there -- their product for `lgamma`, for the others the sum of their
/// reciprocals or their squares' as one fraction, every term positive.
#[inline(always)]
fn positive<const FMA: bool>(y: f64, which: Gamma) -> (Pair, f64) {
    let steps = if y < PAIR_SHIFT {
        (PAIR_SHIFT - y).ceil()
    } else {
        0.0
    };
    let (mut numerator, mut denominator) = (Pair(0.0, 0.0), Pair(1.0, 0.0));
    let mut i = 0.0;
    while i < steps {
        let (s, e) = two_sum(y, i);
        let mut step = Pair(s, e);
        if which == Gamma::Trigamma {
            step = step.mul::<FMA>(step);
        }
        if which != Gamma::Log {
            numerator = numerator.mul::<FMA>(step).add(denominator);
        }
        denominator = denominator.mul::<FMA>(step);
        i += 1.0;
    }
    let (s, e) = two_sum(y, steps);
    let w = Pair(s, e);
    let inverse = Pair(1.0, 0.0).div::<FMA>(w);
    let u = inverse.mul::<FMA>(inverse);
    let half = Pair(0.5 * inverse.0, 0.5 * inverse.1);
    match which {
        Gamma::Log => {
            // `(w - 1/2) log w - w + log(2π)/2 + Σ B_2k / (2k (2k - 1) w^(2k - 1))`.
            let (log, log_size) = ln_of::<FMA>(w);
            let (shift, shift_size) = ln_of::<FMA>(denominator);
            let lead = w.add(Pair(-0.5, 0.0)).mul::<FMA>(log);
            let series = sum::<FMA>(&LGAMMA_SERIES, u).mul::<FMA>(inverse);
            let value = lead
                .add(w.neg())
                .add(HALF_LN_TAU)
                .add(series)
                .add(shift.neg());
            (value, w.0 * log_size + w.0 + 1.0 + shift_size)
        }
        Gamma::Psi => {
            // `log w - 1/(2w) - Σ B_2k / (2k w^2k)`.
            let (log, log_size) = ln_of::<FMA>(w);
            let steps = numerator.div::<FMA>(denominator);
            let series = sum::<FMA>(&DIGAMMA_SERIES, u).mul::<FMA>(u);
            let value = log.add(half.add(series).add(steps).neg());
            (value, log_size + inverse.0 + steps.0)
        }
        Gamma::Trigamma => {
            // `1/w + 1/(2w²) + Σ B_2k / w^(2k + 1)`.
            let steps = numerator.div::<FMA>(denominator);
            let series = sum::<FMA>(&TRIGAMMA_SERIES, u).mul::<FMA>(u);
            let value = inverse
                .mul::<FMA>(Pair(1.0, 0.0).add(half).add(series))
                .add(steps);
            (value, value.0)
        }
    }
}

/// `which` of a negative `x` from [`TINY`] down that is not a whole number,
/// reflected to `-x`, given `rest`, its value at `-x`, and the sizes of the
/// terms that adds, `size`: as a pair, and the sum of the sizes of its terms.
#[inline(always)]
fn reflected<const FMA: bool>(x: f64, which: Gamma, rest: Pair, size: f64) -> (Pair, f64) {
    // `x` less the nearest whole number is exact; `sin(πx)` and `cos(πx)`
    // are its own up to a sign that cancels in each use.
    let (sine, cosine) = sin_cos_pi::<FMA>(x - x.round());
    match which {
        Gamma::Log => {
            // `log π - log |x sin(πx)| - lgamma(-x)`.
            let sine = if sine.0 < 0.0 { sine.neg() } else { sine };
            let (log, log_size) = ln_of::<FMA>(Pair(-x, 0.0).mul::<FMA>(sine));
            (
                LN_PI.add(log.neg()).add(rest.neg()),
                LN_PI.0 + log_size + size,
            )
        }
        Gamma::Psi => {
            // `digamma(-x) - 1/x - π cot(πx)`.
            let cotangent = PI.mul::<FMA>(cosine).div::<FMA>(sine);
            let reciprocal = Pair(-1.0, 0.0).div::<FMA>(Pair(x, 0.0));
            (
                rest.add(reciprocal).add(cotangent.neg()),
                size + reciprocal.0 + cotangent.0.abs(),
            )
        }
        Gamma::Trigamma => {
            // `π² / sin²(πx) + 1/x² - trigamma(-x)`.
            let first = PI_SQUARED.div::<FMA>(sine.mul::<FMA>(sine));
            let reciprocal = Pair(1.0, 0.0).div::<FMA>(Pair(x, 0.0).mul::<FMA>(Pair(x, 0.0)));
            (
                first.add(reciprocal).add(rest.neg()),
                first.0 + reciprocal.0 + size,
            )
        }
    }
}

/// Whether `x` is a pole, a whole number from zero down.
fn pole(x: f64) -> bool {
    x <= 0.0 && x == x.floor()
}

/// `digamma` where it has no value or an infinite one: NaN at NaN, at
/// `-inf`, where its poles crowd together, and at the negative whole numbers,
/// whose sides go to opposite infinities; `+inf` at `+inf`; and at zero the
/// infinity its sign says it was reached from, `-inf` from above.
fn psi_special(x: f64) -> Option<f64> {
    if x.is_nan() || x == f64::NEG_INFINITY || (x < 0.0 && pole(x)) {
        return Some(f64::NAN);
    }
    if x == f64::INFINITY {
        return Some(x);
    }
    (x == 0.0).then(|| {
        if x.is_sign_negative() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    })
}

/// `trigamma` where it has no value or an infinite one: NaN at NaN and at
/// `-inf`, `+0` at `+inf`, and `+inf` at the poles, which it rises to from
/// both sides.
fn trigamma_special(x: f64) -> Option<f64> {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return Some(f64::NAN);
    }
    if x == f64::INFINITY {
        return Some(0.0);
    }
    pole(x).then_some(f64::INFINITY)
}

/// `lgamma(x)` settled: NaN itself, `+inf` at the infinities and the poles,
/// zero at one and two, and from [`gamma_parts`] by its bound.
#[inline(always)]
pub(super) fn lgamma_value<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x.is_infinite() || pole(x) {
        return Some(f64::INFINITY);
    }
    if x == 1.0 || x == 2.0 {
        return Some(0.0);
    }
    let (p, n, share) = gamma_parts::<FMA>(x, Gamma::Log);
    settle_scaled(p, n, share)
}

/// `digamma(x)` settled: see [`psi_special`], and elsewhere from
/// [`gamma_parts`] by its bound.
#[inline(always)]
pub(super) fn digamma_value<const FMA: bool>(x: f64) -> Option<f64> {
    if let Some(special) = psi_special(x) {
        return Some(special);
    }
    let (p, n, share) = gamma_parts::<FMA>(x, Gamma::Psi);
    settle_scaled(p, n, share)
}

/// `g` times `lgamma`'s slope, `digamma(x)`, settled: `g` times
/// [`psi_special`] where that has a value, and elsewhere from
/// [`gamma_parts`] by its bound.
#[inline(always)]
pub(super) fn lgamma_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if let Some(special) = psi_special(x) {
        return Some(g * special);
    }
    let (p, n, share) = gamma_parts::<FMA>(x, Gamma::Psi);
    times_scaled::<FMA>(p, n, g, share)
}

/// `g` times `digamma`'s slope, `trigamma(x)`, settled: `g` times
/// [`trigamma_special`] where that has a value, and elsewhere from
/// [`gamma_parts`] by its bound.
#[inline(always)]
pub(super) fn digamma_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if let Some(special) = trigamma_special(x) {
        return Some(g * special);
    }
    let (p, n, share) = gamma_parts::<FMA>(x, Gamma::Trigamma);
    times_scaled::<FMA>(p, n, g, share)
}

/// `g` times `which` of `x` from the pairs unsettled, with fused
/// multiply-adds where the CPU has them: within 2^-50 of the exact product,
/// or NaN where the bound does not hold it so close -- next to a zero of
/// `lgamma` or `digamma` -- which a float32 narrowing takes to the whole
/// numbers. The special values are their settled ones.
pub(super) fn estimate(x: f64, g: f64, which: Gamma) -> f64 {
    let special = match which {
        Gamma::Log if x.is_nan() || x.is_infinite() || pole(x) || x == 1.0 || x == 2.0 => {
            lgamma_value::<false>(x)
        }
        Gamma::Log => None,
        Gamma::Psi => psi_special(x),
        Gamma::Trigamma => trigamma_special(x),
    };
    if let Some(special) = special {
        return g * special;
    }
    let (p, n, share) = if super::super::fused() || cfg!(target_arch = "aarch64") {
        gamma_parts::<true>(x, which)
    } else {
        gamma_parts::<false>(x, which)
    };
    if share > power_of_two(-50) {
        return f64::NAN;
    }
    let half = n / 2;
    (p.0 + p.1) * g * power_of_two(half) * power_of_two(n - half)
}

/// The shift the whole numbers' series start from at `l` limbs: past it
/// each falls below 2^-(64 l + 17) of its first term within [`wide_terms`]
/// terms, before it turns.
fn wide_shift(l: usize) -> f64 {
    (8 * l + 8) as f64
}

/// How many Bernoulli numbers [`bernoulli_wide`] keeps at `l` limbs: some
/// fourteen to each limb are taken at [`wide_shift`].
fn wide_terms(l: usize) -> usize {
    16 * l + 8
}

/// `|B_2k|` for `k` from one to [`wide_terms`]`(l)`, to `l + 1` limbs:
/// `2k T_k / (4^k (4^k - 1))` from the tangent numbers `T_k`, which Knuth and
/// Buckholtz's recurrence `T_j = (j - k) T_(j-1) + (j - k + 2) T_j` builds
/// from one by sums of positive terms. Taken once for each `l` on a thread
/// and kept, as [`log_2_wide`] is.
fn bernoulli_wide(l: usize) -> Rc<Vec<Wide>> {
    thread_local! {
        static KNOWN: RefCell<Vec<(usize, Rc<Vec<Wide>>)>> = const { RefCell::new(Vec::new()) };
    }
    KNOWN.with(|known| {
        if let Some((_, value)) = known.borrow().iter().find(|(limbs, _)| *limbs == l) {
            return value.clone();
        }
        let (count, m) = (wide_terms(l), l + 1);
        let mut tangent = vec![Wide::of(1.0)];
        for k in 1..count {
            let next = tangent[k - 1].times(&Wide::of(k as f64), m);
            tangent.push(next);
        }
        for k in 1..count {
            tangent[k] = tangent[k].times(&Wide::of(2.0), m);
            for j in k + 1..count {
                let below = tangent[j - 1].times(&Wide::of((j - k) as f64), m);
                let at = tangent[j].times(&Wide::of((j - k + 2) as f64), m);
                tangent[j] = below.plus(&at, false, m);
            }
        }
        let numbers: Vec<Wide> = (tangent.iter().enumerate())
            .map(|(index, t)| {
                // `1 / (1 - 4^-k) = Σ 4^-kj`, to below the limbs kept.
                let k = index as i64 + 1;
                let mut geometric = Wide::of(1.0);
                for j in 1..=(64 * m as i64 + 64) / (2 * k) {
                    let mut term = Wide::of(1.0);
                    term.e -= 2 * k * j;
                    geometric = geometric.plus(&term, false, m);
                }
                let mut number = t.times(&Wide::of((2 * k) as f64), m).times(&geometric, m);
                number.e -= 4 * k;
                number
            })
            .collect();
        let numbers = Rc::new(numbers);
        known.borrow_mut().push((l, numbers.clone()));
        numbers
    })
}

/// `1 / d` to `l` limbs for a positive `d`, by Newton's iteration from
/// three quarters of the power of two below `1/d`, which lies within a half
/// of it.
fn reciprocal(d: &Wide, l: usize) -> Wide {
    let mut start = Wide::of(0.75);
    start.e -= d.top() - 1;
    inverse_from(d, start, l)
}

/// `which`'s series in `1/w²` at `w` to `l` limbs, its terms of each sign
/// apart -- the first's sign's, then the other's -- to where a term falls
/// below 2^-(64 l + 17) of the first: what it leaves out is under that.
fn series_wide(w: &Wide, which: Gamma, l: usize) -> [Wide; 2] {
    let numbers = bernoulli_wide(l);
    let m = l + 1;
    let inverse = reciprocal(w, m);
    let square = inverse.times(&inverse, m);
    let mut power = match which {
        Gamma::Log => inverse,
        Gamma::Psi => square.clone(),
        Gamma::Trigamma => square.times(&inverse, m),
    };
    let mut sums = [Wide::of(0.0), Wide::of(0.0)];
    let mut floor = None;
    for (index, number) in numbers.iter().enumerate() {
        let k = index as u64 + 1;
        let mut term = number.times(&power, m);
        match which {
            Gamma::Log => term = term.over(2 * k * (2 * k - 1), m),
            Gamma::Psi => term = term.over(2 * k, m),
            Gamma::Trigamma => {}
        }
        let floor = *floor.get_or_insert(term.top() - 64 * l as i64 - 18);
        if term.top() < floor {
            return sums;
        }
        sums[index % 2] = sums[index % 2].plus(&term, false, m);
        power = power.times(&square, m);
    }
    unreachable!("the series falls below its floor within the numbers kept")
}

/// `n`, the steps that take `y` past [`wide_shift`]`(l)`, and `w = y + n`
/// exactly.
fn shifted(y: f64, l: usize) -> (f64, Wide) {
    let target = wide_shift(l);
    let n = if y < target { (target - y).ceil() } else { 0.0 };
    (n, Wide::of(y).plus(&Wide::of(n), false, l + 20))
}

/// `y + i` exactly.
fn step(y: f64, i: f64, l: usize) -> Wide {
    Wide::of(y).plus(&Wide::of(i), false, l + 20)
}

/// `scale log(p)` of a positive `p` to `put`, as `k log 2 + log1p(u)` for `p
/// = 2^k (1 + u)`: and, as an amount of `|scale| 2^reach`, what `u` may lack
/// beside its own size, which the rounding of `p` leaves it where `p` lies
/// just past a power of two.
fn put_log(p: &Wide, scale: f64, l: usize, put: &mut Put<'_>) {
    let (k, u) = split_log(p, l + 1);
    let size = [(scale.abs(), 0)];
    if k != 0 {
        let whole = log_2_wide(l).times(&Wide::of(k.unsigned_abs() as f64), l);
        put(&whole, &[(scale * k.signum() as f64, 0)], &size);
    }
    put(&log1p_wide(&u, l), &[(scale, 0)], &size);
    put(&Wide::of(1.0), &[], &size);
}

/// `log(2π) / 2 = log 2 + log1p(π/2 - 1) / 2` or `log π = log 2 + log1p(π/2
/// - 1)` times `scale` to `put`.
fn put_log_pi(halved: bool, scale: f64, l: usize, put: &mut Put<'_>) {
    let mut half_pi = pi_wide(l + 1);
    half_pi.e -= 1;
    let rest = log1p_wide(&half_pi.plus(&Wide::of(1.0), true, l + 1), l);
    let power = if halved { -1 } else { 0 };
    put(&log_2_wide(l), &[(scale, 0)], &[(scale.abs(), 0)]);
    put(&rest, &[(scale, power)], &[(scale.abs(), power)]);
}

/// `scale lgamma(y)` of a positive `y` to `put` at `l` limbs: `(w - 1/2) log
/// w - w + log(2π)/2` and the series at `w = y + n`, less the log of the
/// steps' product `y (y + 1) ... (y + n - 1)`.
fn put_lgamma(y: f64, scale: f64, l: usize, put: &mut Put<'_>) {
    let size = [(scale.abs(), 0)];
    let (n, w) = shifted(y, l);
    let (k, u) = split_log(&w, l + 1);
    let log = (log_2_wide(l + 1).times(&Wide::of(k as f64), l + 1)).plus(
        &log1p_wide(&u, l + 1),
        false,
        l + 1,
    );
    let lead = w.plus(&Wide::of(0.5), true, l + 20).times(&log, l);
    put(&lead, &[(scale, 0)], &size);
    put(&w, &[(-scale, 0)], &size);
    put_log_pi(true, scale, l, put);
    let [plus, minus] = series_wide(&w, Gamma::Log, l);
    put(&plus, &[(scale, 0)], &size);
    put(&minus, &[(-scale, 0)], &size);
    if n > 0.0 {
        let mut product = Wide::of(y);
        let mut i = 1.0;
        while i < n {
            product = product.times(&step(y, i, l), l + 1);
            i += 1.0;
        }
        put_log(&product, -scale, l, put);
    }
}

/// `Σ 1/(y + i)`, or with `squared` `Σ 1/(y + i)²`, for `i` from zero below
/// `n`, to `l` limbs: one fraction `N / D`, each step's terms positive.
fn reciprocal_sum(y: f64, n: f64, squared: bool, l: usize) -> Wide {
    let m = l + 1;
    let (mut numerator, mut denominator) = (Wide::of(0.0), Wide::of(1.0));
    let mut i = 0.0;
    while i < n {
        let mut t = step(y, i, l);
        if squared {
            t = t.times(&t, m);
        }
        numerator = numerator.times(&t, m).plus(&denominator, false, m);
        denominator = denominator.times(&t, m);
        i += 1.0;
    }
    numerator.times(&reciprocal(&denominator, m), l)
}

/// `scale digamma(y)` of a positive `y` to `put` at `l` limbs: `log w -
/// 1/(2w)` less the series at `w = y + n`, less the steps' reciprocals.
fn put_digamma(y: f64, scale: f64, l: usize, put: &mut Put<'_>) {
    let size = [(scale.abs(), 0)];
    let (n, w) = shifted(y, l);
    let (k, u) = split_log(&w, l + 1);
    put(
        &log_2_wide(l).times(&Wide::of(k as f64), l),
        &[(scale, 0)],
        &size,
    );
    put(&log1p_wide(&u, l), &[(scale, 0)], &size);
    put(&reciprocal(&w, l), &[(-scale, -1)], &[(scale.abs(), -1)]);
    let [plus, minus] = series_wide(&w, Gamma::Psi, l);
    put(&plus, &[(-scale, 0)], &size);
    put(&minus, &[(scale, 0)], &size);
    if n > 0.0 {
        put(&reciprocal_sum(y, n, false, l), &[(-scale, 0)], &size);
    }
}

/// `scale trigamma(y)` of a positive `y` to `put` at `l` limbs: `1/w +
/// 1/(2w²)` and the series at `w = y + n`, and the steps' squared
/// reciprocals.
fn put_trigamma(y: f64, scale: f64, l: usize, put: &mut Put<'_>) {
    let size = [(scale.abs(), 0)];
    let (n, w) = shifted(y, l);
    let inverse = reciprocal(&w, l + 1);
    put(
        &inverse.times(&inverse, l),
        &[(scale, -1)],
        &[(scale.abs(), -1)],
    );
    put(&inverse, &[(scale, 0)], &size);
    let [plus, minus] = series_wide(&w, Gamma::Trigamma, l);
    put(&plus, &[(scale, 0)], &size);
    put(&minus, &[(-scale, 0)], &size);
    if n > 0.0 {
        put(&reciprocal_sum(y, n, true, l), &[(scale, 0)], &size);
    }
}

/// `sin(π a)` and `cos(π a)` for `a` above zero and at most a half, to `l`
/// limbs: their series at `π a`, or past a quarter at `π (1/2 - a)` and
/// exchanged, so that each is taken at most at `π/4`, where neither loses
/// its relative accuracy to its alternating terms.
fn sin_cos_pi_wide(a: f64, l: usize) -> (Wide, Wide) {
    let (b, swapped) = if a > 0.25 {
        (0.5 - a, true)
    } else {
        (a, false)
    };
    let t = pi_wide(l + 1).times(&Wide::of(b), l + 1);
    let square = t.times(&t, l + 1);
    let sine = alternating(t, &square, |n| 2 * n * (2 * n + 1), l);
    let cosine = alternating(Wide::of(1.0), &square, |n| (2 * n - 1) * (2 * n), l);
    if swapped {
        (cosine, sine)
    } else {
        (sine, cosine)
    }
}

/// `scale` times `which` of a finite `x` that is not a pole, to `put` at
/// `l` limbs: above zero by [`put_lgamma`], [`put_digamma`] or
/// [`put_trigamma`], and below it reflected to `-x`.
fn put_gamma(x: f64, which: Gamma, scale: f64, l: usize, put: &mut Put<'_>) {
    let put_positive = match which {
        Gamma::Log => put_lgamma,
        Gamma::Psi => put_digamma,
        Gamma::Trigamma => put_trigamma,
    };
    if x > 0.0 {
        return put_positive(x, scale, l, put);
    }
    let size = [(scale.abs(), 0)];
    let f = x - x.round();
    let (sine, cosine) = sin_cos_pi_wide(f.abs(), l + 1);
    match which {
        Gamma::Log => {
            // `log π - log |x sin(πx)| - lgamma(-x)`.
            put_log_pi(false, scale, l, put);
            put_log(&Wide::of(-x).times(&sine, l + 1), -scale, l, put);
            put_lgamma(-x, -scale, l, put);
        }
        Gamma::Psi => {
            // `digamma(-x) - 1/x - π cot(πx)`.
            let cotangent =
                (pi_wide(l + 1).times(&cosine, l + 1)).times(&reciprocal(&sine, l + 1), l);
            put(&cotangent, &[(-scale * f.signum(), 0)], &size);
            put(&reciprocal(&Wide::of(-x), l), &[(scale, 0)], &size);
            put_digamma(-x, scale, l, put);
        }
        Gamma::Trigamma => {
            // `π² / sin²(πx) + 1/x² - trigamma(-x)`.
            let pi = pi_wide(l + 1);
            let first =
                (pi.times(&pi, l + 1)).times(&reciprocal(&sine.times(&sine, l + 1), l + 1), l);
            put(&first, &[(scale, 0)], &size);
            let inverse = reciprocal(&Wide::of(-x), l + 1);
            put(&inverse.times(&inverse, l), &[(scale, 0)], &size);
            put_trigamma(-x, -scale, l, put);
        }
    }
}

/// `g` times `which` of `x` in whole numbers, rounded by `round`, for a
/// finite `x` that is not a pole nor, for `lgamma`, one of its zeros at one
/// and two; elsewhere the settled value.
pub(super) fn exact_gamma(x: f64, g: f64, which: Gamma, round: Quotient) -> f64 {
    if !x.is_finite() || pole(x) || (which == Gamma::Log && (x == 1.0 || x == 2.0)) {
        return match which {
            Gamma::Log => g * lgamma_value::<false>(x).unwrap_or(f64::NAN),
            Gamma::Psi => lgamma_slope::<false>(x, g).unwrap_or(f64::NAN),
            Gamma::Trigamma => digamma_slope::<false>(x, g).unwrap_or(f64::NAN),
        };
    }
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| put_gamma(x, which, g, l, put);
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

// --- polygamma ---------------------------------------------------------------

/// `B_2j / (2j)!` for `j` from one, as pairs: the coefficients of the
/// Euler-Maclaurin series of the Hurwitz zeta function, which fall by about
/// `(2π)²` each.
const EULER_MACLAURIN: [Pair; 24] = [
    Pair(0.083_333_333_333_333_33, 4.625_929_269_271_485e-18),
    Pair(-0.001_388_888_888_888_889, 5.300_543_954_373_577e-20),
    Pair(3.306_878_306_878_307e-5, -2.230_071_928_855_766_5e-21),
    Pair(-8.267_195_767_195_768e-7, 3.457_597_454_003_665e-23),
    Pair(2.087_675_698_786_81e-8, -1.207_345_059_113_259_9e-24),
    Pair(-5.284_190_138_687_493e-10, 3.517_096_671_929_869e-27),
    Pair(1.338_253_653_068_467_9e-11, -2.828_354_019_907_999e-29),
    Pair(-3.389_680_296_322_582_7e-13, -1.498_692_840_996_429_5e-29),
    Pair(8.586_062_056_277_845e-15, -6.052_523_743_819_74e-31),
    Pair(-2.174_868_698_558_062e-16, 4.961_617_782_549_996e-33),
    Pair(5.509_002_828_360_229_5e-18, -1.498_271_521_944_99e-35),
    Pair(-1.395_446_468_581_252_2e-19, -1.035_059_049_725_625_1e-35),
    Pair(3.534_707_039_629_467e-21, 1.894_231_142_684_204e-37),
    Pair(-8.953_517_427_037_546e-23, -5.728_752_743_153_026e-39),
    Pair(2.267_952_452_337_683e-24, 1.304_345_846_261_956_3e-40),
    Pair(-5.744_790_668_872_202e-26, 1.663_242_973_708_004e-43),
    Pair(1.455_172_475_614_865e-27, -5.613_265_715_443_096e-44),
    Pair(-3.685_994_940_665_310_3e-29, 1.077_825_641_355_419_7e-45),
    Pair(9.336_734_257_095_045e-31, -3.934_797_021_073_187_7e-47),
    Pair(-2.365_022_415_700_63e-32, 2.034_717_093_153_249_4e-49),
    Pair(5.990_671_762_482_134e-34, 1.626_546_715_817_909_2e-50),
    Pair(-1.517_454_884_468_290_3e-35, 5.493_014_407_946_745e-52),
    Pair(3.843_758_125_454_189e-37, -3.685_053_096_067_968e-53),
    Pair(-9.736_353_072_646_691e-39, 2.258_059_165_188_444e-55),
];

/// Past this the pairs take `zeta(s, x)` from its Euler-Maclaurin series:
/// each term there is under `3.3 ((s + 2j) / (2π w))^2j` of the first, under
/// 2^-112 within [`EULER_MACLAURIN`]'s coefficients.
fn hurwitz_shift(s: f64) -> f64 {
    2.0 * s + 50.0
}

/// `n! = F 2^E` for `n` up to 170, `F` from one to two as a pair: from the
/// whole number exactly, taken once.
fn factorial_pair(n: u32) -> (Pair, i32) {
    static TABLE: OnceLock<Vec<(Pair, i32)>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut product = Wide::of(1.0);
        (0..=170u32)
            .map(|k| {
                if k > 1 {
                    product = product.times(&Wide::of(f64::from(k)), 20);
                }
                let e = product.top() - 1;
                let mut scaled = product.clone();
                scaled.e -= e;
                (pair_of(&scaled, false), e as i32)
            })
            .collect()
    })[n as usize]
}

/// `b^n` for a pair `b` at most one and a whole `n` from one, by squaring:
/// within some `2n 2^-104` of itself, `b`'s own error counted `n` times.
#[inline(always)]
fn power<const FMA: bool>(b: Pair, n: u32) -> Pair {
    let (mut result, mut base, mut k) = (Pair(1.0, 0.0), b, n);
    while k > 0 {
        if k & 1 == 1 {
            result = result.mul::<FMA>(base);
        }
        k >>= 1;
        if k > 0 {
            base = base.mul::<FMA>(base);
        }
    }
    result
}

one_copy! {
    /// See [`polygamma_inner`].
    fn polygamma_parts = polygamma_inner(n: u32, x: f64) -> Option<(Pair, i32, f64)>
}

/// `(p, e, share)`: `polygamma(n, x) = (-1)^(n+1) n! zeta(n + 1, x)` as `p
/// 2^e` within a relative `share` of it, for an order from two and a positive
/// finite `x`. Below [`hurwitz_shift`] `zeta(s, x) x^s` is `Σ (x / (x +
/// k))^s`, the first term one, to `w = x + N` past it, and there the
/// Euler-Maclaurin series times `(x / w)^s`; past it `zeta(s, x) x^(s - 1)` is
/// the series alone, `1/(s - 1) + 1/(2x) + ...`. Every term is positive but
/// the series' alternating ones, which fall from a fraction of its first, so
/// the bound is relative to the whole: the powers' `2s 2^-104`, and the
/// rest. None where the series does not fall far enough within its
/// coefficients, which past the shift it does.
#[inline(always)]
fn polygamma_inner<const FMA: bool>(n: u32, x: f64) -> Option<(Pair, i32, f64)> {
    let s = f64::from(n + 1);
    let target = hurwitz_shift(s);
    let steps = if x < target { (target - x).ceil() } else { 0.0 };
    let at = |k: f64| {
        let (sum, error) = two_sum(x, k);
        Pair(sum, error)
    };
    let w = at(steps);
    let inverse = Pair(1.0, 0.0).div::<FMA>(w);
    let square = inverse.mul::<FMA>(inverse);
    // `w / (s - 1)`, and the series past its first two terms, `B_2j/(2j)!
    // (s)_(2j-1) w^(1 - 2j)`, to where a term falls below 2^-112 of that.
    let lead = w.div::<FMA>(Pair(s - 1.0, 0.0));
    let (mut tail, mut rising, mut reach) = (Pair(0.0, 0.0), Pair(s, 0.0), inverse);
    let mut fell = false;
    for (index, &c) in EULER_MACLAURIN.iter().enumerate() {
        let term = c.mul::<FMA>(rising).mul::<FMA>(reach);
        if term.0.abs() < power_of_two(-112) * lead.0 {
            fell = true;
            break;
        }
        tail = tail.add(term);
        let a = s + 2.0 * index as f64 + 1.0;
        rising = rising.mul::<FMA>(Pair(a * (a + 1.0), 0.0));
        reach = reach.mul::<FMA>(square);
    }
    if !fell {
        return None;
    }
    let (m, e) = significand(x);
    let (bracket, exponent, lifted) = if steps > 0.0 {
        let mut total = Pair(0.0, 0.0);
        let mut k = steps - 1.0;
        while k >= 1.0 {
            total = total.add(power::<FMA>(Pair(x, 0.0).div::<FMA>(at(k)), n + 1));
            k -= 1.0;
        }
        let ratio = power::<FMA>(Pair(x, 0.0).mul::<FMA>(inverse), n + 1);
        let rest = ratio.mul::<FMA>(lead.add(Pair(0.5, 0.0)).add(tail));
        (
            total.add(rest).add(Pair(1.0, 0.0)),
            n + 1,
            -(n as i32 + 1) * e,
        )
    } else {
        let rest = Pair(0.5, 0.0).add(tail).mul::<FMA>(inverse);
        let first = Pair(1.0, 0.0).div::<FMA>(Pair(s - 1.0, 0.0));
        (first.add(rest), n, -(n as i32) * e)
    };
    // `n! x^-s` or `n! x^(1 - s)`, as `F m^-k 2^(E - k e)`.
    let (factorial, big) = factorial_pair(n);
    let scale = power::<FMA>(Pair(1.0, 0.0).div::<FMA>(Pair(m, 0.0)), exponent);
    let p = factorial.mul::<FMA>(scale).mul::<FMA>(bracket);
    let p = if n.is_multiple_of(2) { p.neg() } else { p };
    Some((p, big + lifted, (s + 16.0) * power_of_two(-102)))
}

/// `polygamma(n, x)` for an order from two where it is not a sum of
/// [`polygamma_parts`]: NaN at NaN and below zero, which this does not take;
/// at zero the infinity of `(-1)^(n+1) n! / x^(n+1)` from the side the zero's
/// sign names, and at `+inf` the zero it falls to.
fn polygamma_special(n: u32, x: f64) -> Option<f64> {
    let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
    if x.is_nan() || x < 0.0 {
        return Some(f64::NAN);
    }
    if x == 0.0 {
        let side = if n.is_multiple_of(2) && x.is_sign_negative() {
            -1.0
        } else {
            1.0
        };
        return Some(side * sign * f64::INFINITY);
    }
    (x == f64::INFINITY).then_some(sign * 0.0)
}

/// `polygamma(order, x)` settled: `digamma` and `trigamma` at orders zero
/// and one, and past them see [`polygamma_special`] and [`polygamma_parts`].
#[inline(always)]
pub(super) fn polygamma_value<const FMA: bool>(order: u32, x: f64) -> Option<f64> {
    match order {
        0 => digamma_value::<FMA>(x),
        1 => digamma_slope::<FMA>(x, 1.0),
        _ => {
            if let Some(special) = polygamma_special(order, x) {
                return Some(special);
            }
            let (p, e, share) = polygamma_parts::<FMA>(order, x)?;
            settle_scaled(p, e, share)
        }
    }
}

/// `g` times the slope of `polygamma(order, x)`, `polygamma(order + 1, x)`,
/// settled.
#[inline(always)]
pub(super) fn polygamma_slope<const FMA: bool>(order: u32, x: f64, g: f64) -> Option<f64> {
    if order == 0 {
        return digamma_slope::<FMA>(x, g);
    }
    let n = order + 1;
    if let Some(special) = polygamma_special(n, x) {
        return Some(g * special);
    }
    let (p, e, share) = polygamma_parts::<FMA>(n, x)?;
    times_scaled::<FMA>(p, e, g, share)
}

/// `g polygamma(order, x)` from the pairs unsettled, as [`estimate`] takes
/// `lgamma` and `digamma`: within 2^-50, or NaN.
pub(super) fn polygamma_estimate(order: u32, x: f64, g: f64) -> f64 {
    match order {
        0 => return estimate(x, g, Gamma::Psi),
        1 => return estimate(x, g, Gamma::Trigamma),
        _ => {}
    }
    if let Some(special) = polygamma_special(order, x) {
        return g * special;
    }
    let parts = if super::super::fused() || cfg!(target_arch = "aarch64") {
        polygamma_parts::<true>(order, x)
    } else {
        polygamma_parts::<false>(order, x)
    };
    match parts {
        Some((p, e, share)) if share <= power_of_two(-50) => {
            let half = e / 2;
            (p.0 + p.1) * g * power_of_two(half) * power_of_two(e - half)
        }
        _ => f64::NAN,
    }
}

/// `b^n` for a positive `b` to `l` limbs, by squaring.
fn wide_power(b: &Wide, n: u32, l: usize) -> Wide {
    let (mut result, mut base, mut k) = (Wide::of(1.0), b.clone(), n);
    while k > 0 {
        if k & 1 == 1 {
            result = result.times(&base, l);
        }
        k >>= 1;
        if k > 0 {
            base = base.times(&base, l);
        }
    }
    result
}

/// `scale polygamma(n, x)` for an order from two and a positive finite `x`,
/// to `put` at `l` limbs: `(-1)^(n+1) n!` times `Σ (x + k)^-s` to `w = x + N`
/// and the Euler-Maclaurin series there, `w^(1-s)/(s - 1) + w^-s/2 + Σ
/// |B_2j| (s)_(2j-1)/(2j)! w^(1-s-2j)`, its terms of each sign apart, past
/// where at `l` limbs they fall below 2^-(64 l + 17) of the first within the
/// Bernoulli numbers kept: under `3.3 ((s + 2j) / (2π w))^2j` of it, below a
/// quarter's power for `w` from `2 (s + 2J) / π`.
fn put_polygamma(n: u32, x: f64, scale: f64, l: usize, put: &mut Put<'_>) {
    let s = n + 1;
    let m = l + 1;
    let sign = if n.is_multiple_of(2) { -scale } else { scale };
    let size = [(scale.abs(), 0)];
    let target =
        (2.0 * f64::from(s + 2 * wide_terms(l) as u32) / std::f64::consts::PI).ceil() + 8.0;
    let steps = if x < target { (target - x).ceil() } else { 0.0 };
    let factorial = (2..=n).fold(Wide::of(1.0), |p, k| p.times(&Wide::of(f64::from(k)), m));
    let mut sum = Wide::of(0.0);
    let mut k = 0.0;
    while k < steps {
        let term = wide_power(&reciprocal(&step(x, k, l), m), s, m);
        sum = sum.plus(&term, false, m);
        k += 1.0;
    }
    let w = Wide::of(x).plus(&Wide::of(steps), false, l + 20);
    let inverse = reciprocal(&w, m);
    let lead = wide_power(&inverse, s - 1, m);
    let first = lead.over(u64::from(s - 1), m);
    let mut half = lead.times(&inverse, m);
    half.e -= 1;
    sum = sum.plus(&first, false, m).plus(&half, false, m);
    let square = inverse.times(&inverse, m);
    let (mut ratio, mut reach) = (Wide::of(f64::from(s)).over(2, m), lead.times(&square, m));
    let mut sums = [Wide::of(0.0), Wide::of(0.0)];
    let floor = first.top() - 64 * l as i64 - 18;
    let mut fell = false;
    for (index, number) in bernoulli_wide(l).iter().enumerate() {
        let term = number.times(&ratio, m).times(&reach, m);
        if term.top() < floor {
            fell = true;
            break;
        }
        sums[index % 2] = sums[index % 2].plus(&term, false, m);
        let j = index as u64 + 1;
        let next = (u64::from(s) + 2 * j - 1) * (u64::from(s) + 2 * j);
        ratio = ratio
            .times(&Wide::of(next as f64), m)
            .over((2 * j + 1) * (2 * j + 2), m);
        reach = reach.times(&square, m);
    }
    assert!(
        fell,
        "the series falls below its floor within the numbers kept"
    );
    put(&factorial.times(&sum, l), &[(sign, 0)], &size);
    put(&factorial.times(&sums[0], l), &[(sign, 0)], &size);
    put(&factorial.times(&sums[1], l), &[(-sign, 0)], &size);
}

/// `g polygamma(order, x)` in whole numbers, rounded by `round`: orders zero
/// and one by [`exact_gamma`], past them for a positive finite `x` by
/// [`put_polygamma`], and elsewhere the settled value.
pub(super) fn exact_polygamma(order: u32, x: f64, g: f64, round: Quotient) -> f64 {
    match order {
        0 => return exact_gamma(x, g, Gamma::Psi, round),
        1 => return exact_gamma(x, g, Gamma::Trigamma, round),
        _ => {}
    }
    if let Some(special) = polygamma_special(order, x) {
        return g * special;
    }
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| put_polygamma(order, x, g, l, put);
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Bernoulli numbers from the tangent numbers are the rationals
    /// they are: `1/6`, `1/30`, `1/42`, ..., `B_40` to its last bit.
    #[test]
    fn bernoulli_numbers_from_the_tangent_numbers() {
        let numbers = bernoulli_wide(3);
        let known = [
            (1.0 / 6.0, 1),
            (1.0 / 30.0, 2),
            (1.0 / 42.0, 3),
            (5.0 / 66.0, 5),
            (691.0 / 2730.0, 6),
            (7.0 / 6.0, 7),
            (1.929_657_934_194_006_8e16, 20),
        ];
        for (value, k) in known {
            let parts: Vec<_> = numbers[k - 1].parts(1.0, 0).collect();
            let total: f64 = parts.iter().map(|&(p, e)| p * 2f64.powi(e)).sum();
            assert_eq!(total, value, "B_{}", 2 * k);
        }
    }

    /// At the shift each level starts from, each series falls below its
    /// floor within the Bernoulli numbers kept.
    #[test]
    fn the_series_end_within_the_numbers_kept() {
        for l in [3, 5, 9, 17] {
            let w = Wide::of(wide_shift(l));
            for which in [Gamma::Log, Gamma::Psi, Gamma::Trigamma] {
                let [plus, _] = series_wide(&w, which, l);
                assert!(plus.top() > -64, "{which:?} at {l} limbs");
            }
        }
    }
}
