// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The float64 activations, and the exponentials, logarithms, `sinh` and
//! `cosh`, each value the float nearest its exact one.
//!
//! Each is a function of `u = e^-|x|`, or of `e^-2|x|` for `tanh`, or a
//! logarithm: taken from pairs of floats -- the exponential, `expm1` and
//! `log1p` within about 2^-98 of themselves -- and settled by a bound on
//! them, and where the bound does not say which float is nearest, from `u`
//! or the logarithm to as many limbs as it takes. Past 600, where `u`'s pair
//! would keep fewer bits among the subnormals, `u` is a pair and a power of
//! two kept apart. Through the platform's `tanh` and float64 formulas, one
//! `tanh` in four was an ulp from the nearest float, four `sigmoid`s and
//! `silu`s in ten one or two, a third of `mish`'s up to three and half of
//! `selu`'s up to two, and `tanhshrink` up to eleven; and of the platform's
//! own, a tenth of `sinh`'s up to 1.4 ulps and a seventh of `log10`'s.
//!
//! So is each slope times its incoming gradient, `g f'(x)`, as a quotient of
//! polynomials in `u` with `g` and `x` among the coefficients, or `g` over a
//! logarithm's argument: rounded once where the slope rounded and then its
//! product, which left a third to two thirds of them an ulp or so off.

use std::mem::MaybeUninit;

use super::levels::{Put, settled_total};
use super::nearest::{Quotient, rounding};
use super::wide::inverse_root;
use super::wide::{
    Ends, LIMBS, Wide, atanh_twice, exp_neg, exp_up, exp_wide, gauss_sum_wide, inverse_from,
    inverse_sqrt_wide, inverse_wide, log_2_wide, log1p_wide, pair_of, pi_wide, reciprocal, settled,
};
use super::{Output, Total, power_of_two, two_sum};
use crate::ops::arithmetic::extended::{
    LN_2, LOG2_E, Pair, error_of, exp_pair, exp_split, expm1, ln_1p_pair,
};

/// An activation [`activation_values`] takes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Activation {
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// `(1 - e^-2x) / (1 + e^-2x)`.
    Tanh,
    /// `x / (1 + e^-x)`.
    Silu,
    /// `log(1 + e^(beta x)) / beta`, and `x` itself where `beta x`, rounded,
    /// passes `threshold`.
    Softplus { beta: f64, threshold: f64 },
    /// `-log(1 + e^-x)`.
    LogSigmoid,
    /// `scale x` above zero, and `scale alpha (e^x - 1)` at and below it, the
    /// constants each a pair of floats, the second part zero for a float.
    Elu { alpha: Pair, scale: Pair },
    /// `x tanh(log(1 + e^x))`.
    Mish,
    /// `x - tanh(x)`.
    Tanhshrink,
    /// `e^x`.
    Exp,
    /// `e^x - 1`.
    Expm1,
    /// `log(x)`.
    Ln,
    /// `log(1 + x)`.
    Ln1p,
    /// `log2(x)`.
    Log2,
    /// `log10(x)`.
    Log10,
    /// `2^x`.
    Exp2,
    /// `sinh(x)`.
    Sinh,
    /// `cosh(x)`.
    Cosh,
    /// `asinh(x)`.
    Asinh,
    /// `acosh(x)`.
    Acosh,
    /// `atanh(x)`.
    Atanh,
    /// `erf(x)`.
    Erf,
    /// `erfc(x) = 1 - erf(x)`.
    Erfc,
    /// `x Φ(x)`, `Φ` the normal distribution's: GELU, its exact form.
    Gelu,
    /// `x / (1 + e^-2u)` for `u = √(2/π) (x + 0.044715 x³)`: GELU, its tanh
    /// form, `x (1 + tanh(u)) / 2`.
    GeluTanh,
    /// `sin(x)`.
    Sin,
    /// `cos(x)`.
    Cos,
    /// `tan(x)`.
    Tan,
    /// `atan(x)`.
    Atan,
    /// `asin(x)`.
    Asin,
    /// `acos(x)`.
    Acos,
    /// `∛x`, the real cube root.
    Cbrt,
    /// `log(x / (1 - x))`, the inverse of the sigmoid.
    Logit,
    /// `sin(π x) / (π x)`, one at zero.
    Sinc,
    /// The inverse of `erf` on `[-1, 1]`, infinite at the ends.
    Erfinv,
    /// `I_0(x)`, the modified Bessel function of the first kind of order
    /// zero.
    I0,
    /// `I_1(x)`, of order one.
    I1,
    /// `e^-|x| I_0(x)`.
    I0e,
    /// `e^-|x| I_1(x)`.
    I1e,
    /// `e^x² erfc(x)`.
    Erfcx,
    /// `log |Γ(x)|`.
    Lgamma,
    /// `Γ'(x) / Γ(x)`, `lgamma`'s slope.
    Digamma,
    /// `polygamma(order, x)`, the `order`-th derivative of `digamma`.
    Polygamma { order: u32 },
    /// `x` above zero, and `alpha (e^(x / alpha) - 1)` at and below it, the
    /// quotient exact.
    Celu { alpha: f64 },
}

/// SELU's constants, `1.6732632423543772848170429916717` and
/// `1.0507009873554804934193349852946`, each as the float nearest it and the
/// float nearest what that leaves: within 2^-109 of each.
pub(crate) const SELU_ALPHA: Pair = Pair(1.673_263_242_354_377_2, 1.065_722_254_771_753_1e-16);
pub(crate) const SELU_SCALE: Pair = Pair(1.050_700_987_355_480_5, 3.987_484_766_715_414_4e-17);

/// `kind` of each value, the float64 nearest it, across the pool.
pub(crate) fn activation_values(input: &[f64], kind: Activation) -> Vec<f64> {
    let fill = |out: &mut [MaybeUninit<f64>]| {
        crate::ops::map::par_out_chunks(out, 1 << 11, &|start, part| {
            let input = &input[start..start + part.len()];
            #[cfg(target_arch = "x86_64")]
            if super::fused() {
                // SAFETY: avx2 and fma were detected on this CPU.
                return unsafe { fill_fma(input, part, kind) };
            }
            fill::<{ cfg!(target_arch = "aarch64") }>(input, part, kind)
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(input.len(), fill) }
}

/// [`fill`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn fill_fma(input: &[f64], out: &mut [MaybeUninit<f64>], kind: Activation) {
    fill::<true>(input, out, kind)
}

/// Each value of `input` into `out`; see [`value`].
#[inline(always)]
fn fill<const FMA: bool>(input: &[f64], out: &mut [MaybeUninit<f64>], kind: Activation) {
    for (slot, &x) in out.iter_mut().zip(input) {
        slot.write(value::<FMA>(x, kind));
    }
}

/// `kind` of `x`, the float64 nearest the exact value: from its pair where
/// the bound settles it, and in whole numbers where it does not.
#[inline(always)]
fn value<const FMA: bool>(x: f64, kind: Activation) -> f64 {
    let settled = match kind {
        Activation::Sigmoid => sigmoid_pair::<FMA>(x),
        Activation::Tanh => tanh_pair::<FMA>(x),
        Activation::Silu => silu_pair::<FMA>(x),
        Activation::Softplus { beta, threshold } => softplus_pair::<FMA>(x, beta, threshold),
        Activation::LogSigmoid => log_sigmoid_pair::<FMA>(x),
        Activation::Elu { alpha, scale } => elu_pair::<FMA>(x, alpha, scale),
        Activation::Mish => mish_pair::<FMA>(x),
        Activation::Tanhshrink => tanhshrink_pair::<FMA>(x),
        Activation::Exp => exp_value::<FMA>(x),
        Activation::Expm1 => expm1_value::<FMA>(x),
        Activation::Ln | Activation::Log2 | Activation::Log10 => log_value::<FMA>(x, kind),
        Activation::Ln1p => ln1p_value::<FMA>(x),
        Activation::Exp2 => exp2_value::<FMA>(x),
        Activation::Sinh => sinh_value::<FMA>(x),
        Activation::Cosh => cosh_value::<FMA>(x),
        Activation::Asinh => asinh_value::<FMA>(x),
        Activation::Acosh => acosh_value::<FMA>(x),
        Activation::Atanh => atanh_value::<FMA>(x),
        Activation::Erf => erf_value::<FMA>(x),
        Activation::Erfc => erfc_value::<FMA>(x),
        Activation::Gelu => gelu_value::<FMA>(x),
        Activation::GeluTanh => gelu_tanh_value::<FMA>(x),
        Activation::Sin | Activation::Cos | Activation::Tan => trig_value::<FMA>(x, kind),
        Activation::Atan | Activation::Asin | Activation::Acos => arc_value::<FMA>(x, kind),
        Activation::Cbrt => cbrt_value::<FMA>(x),
        Activation::Logit => logit_value::<FMA>(x),
        Activation::Sinc => sinc_value::<FMA>(x),
        Activation::Erfinv => erfinv_value::<FMA>(x),
        Activation::I0 => bessel_value::<FMA>(x, 0, false),
        Activation::I1 => bessel_value::<FMA>(x, 1, false),
        Activation::I0e => bessel_value::<FMA>(x, 0, true),
        Activation::I1e => bessel_value::<FMA>(x, 1, true),
        Activation::Erfcx => erfcx_value::<FMA>(x),
        Activation::Lgamma => lgamma_value::<FMA>(x),
        Activation::Digamma => digamma_value::<FMA>(x),
        Activation::Polygamma { order } => polygamma_value::<FMA>(order, x),
        Activation::Celu { alpha } => celu_pair::<FMA>(x, alpha),
    };
    settled.unwrap_or_else(|| exact(x, kind, nearest_f64))
}

/// `kind` of a float32 `x`, the float32 nearest the exact value: the float64
/// nearest it, narrowed, which is that float32 unless the float64 lies
/// halfway between two float32s, the exact value on either side of it; and
/// there the whole numbers' rounding to float32 itself. For the float32
/// kernels' rare values a float64 does not settle.
#[cold]
#[inline(never)]
pub(crate) fn activation_value_f32(x: f32, kind: Activation) -> f32 {
    let x = f64::from(x);
    // Through the float64 path, as `activation_slope_f32` goes, rather than a
    // third build of every kernel for these rare lanes.
    let wide = activation_values(&[x], kind)[0];
    if halfway_f32(wide) {
        return exact(x, kind, nearest_f32) as f32;
    }
    wide as f32
}

/// `kind` of each float32 `input`, given as float64s, the float32 nearest
/// the exact value: the float64 nearest it narrowed once, which is that
/// float32 but where the float64 lies halfway between two float32s, and
/// there the whole numbers' rounding to float32 itself.
pub(crate) fn activation_values_f32(input: &[f64], kind: Activation) -> Vec<f32> {
    narrowed_values(input, &activation_values(input, kind), kind)
}

/// `wide`, `kind` of each of `input` as the float64 nearest it, narrowed to
/// the float32 nearest the exact value: that float64's float32 but where it
/// lies halfway between two float32s, and there the whole numbers' rounding
/// to float32 itself.
fn narrowed_values(input: &[f64], wide: &[f64], kind: Activation) -> Vec<f32> {
    (wide.iter().zip(input))
        .map(|(&value, &x)| {
            if halfway_f32(value) {
                exact_f32(x, kind)
            } else {
                value as f32
            }
        })
        .collect()
}

/// `kind` of `x`, the float32 nearest the exact value, by the whole numbers:
/// for where the float64 nearest it lies halfway between two float32s.
pub(crate) fn exact_f32(x: f64, kind: Activation) -> f32 {
    exact(x, kind, nearest_f32) as f32
}

/// `g f'(x)` of two float32s, the float32 nearest the exact product: the
/// float64 one narrowed, unless that lies on a float32 halfway point, where
/// the whole numbers round to float32 themselves. For the float32 gradient
/// kernels' rare lanes.
#[cold]
#[inline(never)]
pub(crate) fn activation_slope_f32(x: f32, g: f32, kind: Activation) -> f32 {
    slope_f32_of(f64::from(x), f64::from(g), kind)
}

/// [`activation_slope_f32`] of float64s: the float32 nearest `g f'(x)`, for
/// a gradient that is no float32 itself -- the exact product of two, say.
#[cold]
#[inline(never)]
pub(crate) fn slope_f32_of(x: f64, g: f64, kind: Activation) -> f32 {
    let wide = activation_slopes(&[x], &[g], kind)[0];
    if halfway_f32(wide) {
        return exact_slope(x, g, kind, nearest_f32) as f32;
    }
    wide as f32
}

/// `g f'(x)` for one of the Bessel kinds from its pair, unsettled: within
/// some 2^-94 of the exact product, what a float32 slope is narrowed from.
pub(crate) fn bessel_slope_estimate(x: f64, g: f64, kind: Activation) -> f64 {
    let (order, scaled) = match kind {
        Activation::I0 => (0, false),
        Activation::I1 => (1, false),
        Activation::I0e => (0, true),
        _ => (1, true),
    };
    bessel::slope_estimate(x, g, order, scaled)
}

/// `lgamma` or `digamma` of `x`, or with `slope` `g` times its slope, from
/// the pairs unsettled: within 2^-50 of the exact value, or NaN where their
/// bound does not hold it so close, which a float32 narrowing takes to the
/// whole numbers.
pub(crate) fn gamma_estimate(x: f64, g: f64, kind: Activation, slope: bool) -> f64 {
    let which = match (kind, slope) {
        (Activation::Lgamma, false) => Gamma::Log,
        (Activation::Lgamma, true) | (_, false) => Gamma::Psi,
        _ => Gamma::Trigamma,
    };
    gamma::estimate(x, g, which)
}

/// `g polygamma(order, x)` from the pairs unsettled, as [`gamma_estimate`].
pub(crate) fn polygamma_estimate(order: u32, x: f64, g: f64) -> f64 {
    gamma::polygamma_estimate(order, x, g)
}

/// `atan2(y, x)` of two float64s, the float nearest the exact angle: from
/// a pair where the bound settles it, and in whole numbers where it does
/// not.
pub(crate) fn atan2_of(y: f64, x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::fused() {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { atan2_fma(y, x) };
    }
    atan2_at::<{ cfg!(target_arch = "aarch64") }>(y, x)
}

/// [`atan2_at`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn atan2_fma(y: f64, x: f64) -> f64 {
    atan2_at::<true>(y, x)
}

/// See [`atan2_of`].
#[inline(always)]
fn atan2_at<const FMA: bool>(y: f64, x: f64) -> f64 {
    atan2_settled::<FMA>(y, x).unwrap_or_else(|| exact_atan2(y, x, nearest_f64))
}

/// `atan2(y, x)` of two float32s, the float32 nearest the exact angle, as
/// [`activation_value_f32`] narrows: for the float32 kernel's rare lanes.
#[cold]
#[inline(never)]
pub(crate) fn atan2_value_f32(y: f32, x: f32) -> f32 {
    atan2_narrow(f64::from(y), f64::from(x))
}

/// `atan2(y, x)` of two float64s, the float32 nearest the exact angle: the
/// float64 one narrowed, unless that lies on a float32 halfway point, where
/// the whole numbers round to float32 themselves.
pub(crate) fn atan2_narrow(y: f64, x: f64) -> f32 {
    let wide = atan2_at::<false>(y, x);
    if halfway_f32(wide) {
        return exact_atan2(y, x, nearest_f32) as f32;
    }
    wide as f32
}

/// `g` times `atan2`'s slope in `y` at `(y, x)`, `g x / (x² + y²)`, the float
/// nearest the exact product.
pub(crate) fn atan2_slope_y(y: f64, x: f64, g: f64) -> f64 {
    atan2_slope(y, x, g, true)
}

/// `g` times `atan2`'s slope in `x` at `(y, x)`, `-g y / (x² + y²)`, the
/// float nearest the exact product.
pub(crate) fn atan2_slope_x(y: f64, x: f64, g: f64) -> f64 {
    atan2_slope(y, x, g, false)
}

/// [`atan2_slope_y`] of three float32s, rounded once to float32.
pub(crate) fn atan2_slope_y_f32(y: f32, x: f32, g: f32) -> f32 {
    atan2_slope_narrow((y.into(), x.into(), g.into()), true)
}

/// [`atan2_slope_x`] of three float32s, rounded once to float32.
pub(crate) fn atan2_slope_x_f32(y: f32, x: f32, g: f32) -> f32 {
    atan2_slope_narrow((y.into(), x.into(), g.into()), false)
}

/// [`atan2_slope_y`], or [`atan2_slope_x`] where not `wrt_y`, rounded once
/// to float32: the float64 product narrowed, unless that lies on a float32
/// halfway point, where the exact quotient decides.
fn atan2_slope_narrow((y, x, g): (f64, f64, f64), wrt_y: bool) -> f32 {
    let wide = atan2_slope(y, x, g, wrt_y);
    if halfway_f32(wide) {
        return exact_atan2_slope(y, x, g, wrt_y, nearest_f32) as f32;
    }
    wide as f32
}

/// See [`atan2_slope_y`]: from a pair where the bound settles it, and as one
/// exact quotient where it does not.
fn atan2_slope(y: f64, x: f64, g: f64, wrt_y: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::fused() {
        // SAFETY: avx2 and fma were detected on this CPU.
        if let Some(slope) = unsafe { atan2_slope_fma(y, x, g, wrt_y) } {
            return slope;
        }
        return exact_atan2_slope(y, x, g, wrt_y, nearest_f64);
    }
    atan2_slope_settled::<{ cfg!(target_arch = "aarch64") }>(y, x, g, wrt_y)
        .unwrap_or_else(|| exact_atan2_slope(y, x, g, wrt_y, nearest_f64))
}

/// [`atan2_slope_settled`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn atan2_slope_fma(y: f64, x: f64, g: f64, wrt_y: bool) -> Option<f64> {
    atan2_slope_settled::<true>(y, x, g, wrt_y)
}

/// `g x / (x² + y²)` or `-g y / (x² + y²)`, one quotient of exact totals,
/// rounded by `round`.
#[cold]
#[inline(never)]
fn exact_atan2_slope(y: f64, x: f64, g: f64, wrt_y: bool, round: Quotient) -> f64 {
    let num = if wrt_y { x } else { -y };
    round(
        Total::of_scaled(&[([g, num, 1.0, 1.0], 0)]),
        Total::of_scaled(&[([x, x, 1.0, 1.0], 0), ([y, y, 1.0, 1.0], 0)]),
    )
}

/// `atan2(y, x)` in whole numbers for finite, nonzero operands:
/// [`angle_wide`]'s `q π/2 + s W` for `(|y|, |x|)`, or behind the y-axis
/// `π` less it, with the sign of `y`.
#[cold]
#[inline(never)]
fn exact_atan2(y: f64, x: f64, round: Quotient) -> f64 {
    let sign = 1f64.copysign(y);
    let wides = |l: usize, put: &mut Put<'_>| {
        let (q, s, arc) = angle_wide(y.abs(), x.abs(), l + 1);
        let (q, s) = if x < 0.0 { (2.0 - q, -s) } else { (q, s) };
        let mut half_pi = pi_wide(l + 1);
        half_pi.e -= 1;
        put(&half_pi, &[(sign * q, 0)], &[(q, 0)]);
        put(&arc, &[(sign * s, 0)], &[(1.0, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `x ** y` of two float64s, the float nearest the exact power: IEEE's
/// table and the whole powers as [`pow_special`] gives them, and any other
/// power from a pair where the bound settles it, exactly where it is
/// rational, and in whole numbers where it is not.
pub(crate) fn pow_of(x: f64, y: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::fused() {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { pow_fma(x, y) };
    }
    pow_at::<{ cfg!(target_arch = "aarch64") }>(x, y)
}

/// [`pow_at`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn pow_fma(x: f64, y: f64) -> f64 {
    pow_at::<true>(x, y)
}

/// See [`pow_of`].
#[inline(always)]
fn pow_at<const FMA: bool>(x: f64, y: f64) -> f64 {
    if let Some(value) = pow_special::<f64>(x, y) {
        return value;
    }
    let m = x.abs();
    pow_settled::<FMA>(m, y).unwrap_or_else(|| exact_pow::<f64>(m, y, nearest_f64))
}

/// `x ** y` of two float64s rounded once to float32: a whole power rounded
/// straight to it, and any other power's float64 narrowed, unless that lies
/// on a float32 halfway point, where the exact power decides.
pub(crate) fn pow_rounded_f32(x: f64, y: f64) -> f32 {
    if let Some(value) = pow_special::<f32>(x, y) {
        return value;
    }
    let wide = pow_of(x, y);
    if halfway_f32(wide) {
        return exact_pow::<f32>(x.abs(), y, nearest_f32) as f32;
    }
    wide as f32
}

/// [`pow_rounded_f32`] of two float32s, for the float32 kernels' rare lanes.
#[cold]
#[inline(never)]
pub(crate) fn pow_value_f32(x: f32, y: f32) -> f32 {
    pow_rounded_f32(f64::from(x), f64::from(y))
}

/// `g` times the slope of `b ** e` in `b`, `g e b^(e - 1)`, the float
/// nearest the exact product; zero times `g` where `e` is zero or `b^(e -
/// 1)` is.
pub(crate) fn pow_slope_base(b: f64, e: f64, g: f64) -> f64 {
    pow_slope(b, e, g, false)
}

/// `g` times the slope of `b ** e` in `e`, `g b^e log b`, the float nearest
/// the exact product; zero times `g` where `b^e` is zero.
pub(crate) fn pow_slope_exponent(b: f64, e: f64, g: f64) -> f64 {
    pow_slope(b, e, g, true)
}

/// [`pow_slope_base`] or, with `of_exponent`, [`pow_slope_exponent`] of
/// three float32s, rounded once to float32: the float64 product narrowed,
/// unless that lies on a float32 halfway point, where the exact product
/// decides.
pub(crate) fn pow_slope_f32(b: f32, e: f32, g: f32, of_exponent: bool) -> f32 {
    let (b, e, g) = (f64::from(b), f64::from(e), f64::from(g));
    let wide = pow_slope(b, e, g, of_exponent);
    if halfway_f32(wide) {
        return slope_exact_f32(b, e, g, of_exponent) as f32;
    }
    wide as f32
}

/// `g / (2 √x)`, `sqrt`'s slope times `g`, or with `cube` `-g / (2 x √x)`,
/// `rsqrt`'s: the float64 nearest the exact product, of the input -- through
/// the rounded root, `g / (2 y)` and `-y³ g / 2` rounded two and four times
/// more. For `x = m 4^k`, `m` in `[1, 4)`, `1 / √m` is a pair, `√m`'s
/// residual `m - y²` exact, settled with `g` by a bound, and in whole
/// numbers where the bound cannot say. A zero, an infinite, a negative or a
/// NaN `x`, or a zero, infinite or NaN `g`, takes the formula's IEEE value
/// from the rounded root, which is exact there.
pub(crate) fn root_slope_of(x: f64, g: f64, cube: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::fused() {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { root_slope_fma(x, g, cube) };
    }
    root_slope_at::<{ cfg!(target_arch = "aarch64") }>(x, g, cube)
}

/// [`root_slope_at`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn root_slope_fma(x: f64, g: f64, cube: bool) -> f64 {
    root_slope_at::<true>(x, g, cube)
}

/// See [`root_slope_of`].
#[inline(always)]
fn root_slope_at<const FMA: bool>(x: f64, g: f64, cube: bool) -> f64 {
    if !(x > 0.0 && x.is_finite() && g.is_finite() && g != 0.0) {
        return root_slope_formula(x, g, cube);
    }
    let field = ((x.to_bits() >> 52) & 0x7ff) as i32;
    let exponent = if field == 0 {
        (((x * 2f64.powi(64)).to_bits() >> 52) & 0x7ff) as i32 - 1023 - 64
    } else {
        field - 1023
    };
    let k = exponent.div_euclid(2);
    let m = x * power_of_two(-k) * power_of_two(-k);
    let y = m.sqrt();
    let residual = (m - y * y) - error_of::<FMA>(y, y, y * y);
    let inverse = Pair(1.0, 0.0).div::<FMA>(Pair(y, 0.5 * residual / y));
    let (slope, n) = if cube {
        (inverse.div::<FMA>(Pair(m, 0.0)).neg(), -1 - 3 * k)
    } else {
        (inverse, -1 - k)
    };
    times_scaled::<FMA>(slope, n, g, 2f64.powi(-97))
        .unwrap_or_else(|| exact_root_slope(x, g, cube, nearest_f64))
}

/// `g / (2 √x)` or `-g (1 / √x)³ / 2` in floats, for the operands
/// [`root_slope_of`] takes them at: there each step is exact. One factor at a
/// time from `g`'s side, as the cube of a finite inverse may leave the range
/// either way, and meets a zero or an infinite `g` as no slope does.
fn root_slope_formula(x: f64, g: f64, cube: bool) -> f64 {
    let root = x.sqrt();
    if cube {
        let inverse = 1.0 / root;
        -0.5 * g * inverse * inverse * inverse
    } else {
        g / (2.0 * root)
    }
}

/// [`root_slope_of`] for a positive finite `x` and a finite nonzero `g` in
/// whole numbers, rounded by `round`: `1 / √x` to as many limbs as it takes,
/// times `±g / 2`, over `x` for the cube. Never a halfway point: irrational
/// but where `x` is a square, and then `g` over a power of the root, with
/// no more bits than `g`.
#[cold]
#[inline(never)]
fn exact_root_slope(x: f64, g: f64, cube: bool, round: Quotient) -> f64 {
    let square = Total::of_scaled(&[([x, 1.0, 1.0, 1.0], 0)]);
    let factor = if cube { -g } else { g };
    let wides = |l: usize, put: &mut Put<'_>| {
        put(&inverse_root(&square, l), &[(factor, -1)], &[(g.abs(), -1)]);
    };
    settled_total(&[], (&[], &[]), &wides, if cube { x } else { 1.0 }, round)
}

/// [`root_slope_of`] of two float32s, rounded once to float32: the float64
/// narrowed, unless that lies on a float32 halfway point, where the whole
/// numbers round to float32 themselves.
#[cold]
#[inline(never)]
pub(crate) fn root_slope_f32(x: f32, g: f32, cube: bool) -> f32 {
    let (x, g) = (f64::from(x), f64::from(g));
    let wide = root_slope_of(x, g, cube);
    if halfway_f32(wide) {
        return exact_root_slope(x, g, cube, nearest_f32) as f32;
    }
    wide as f32
}

/// See [`pow_slope_base`] and [`pow_slope_exponent`].
fn pow_slope(b: f64, e: f64, g: f64, of_exponent: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::fused() {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { pow_slope_fma(b, e, g, of_exponent) };
    }
    slope_settled::<{ cfg!(target_arch = "aarch64") }>(b, e, g, of_exponent)
}

/// [`slope_settled`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn pow_slope_fma(b: f64, e: f64, g: f64, of_exponent: bool) -> f64 {
    slope_settled::<true>(b, e, g, of_exponent)
}

/// Whether a float64 lies exactly halfway between two float32s, its own
/// float32 rounding a tie; in magnitudes, where the next float32 up and down
/// are one step of the bits either way. The step past the largest float32 is
/// to `2^128`, halfway to which rounding overflows.
#[inline]
pub(crate) fn halfway_f32(v: f64) -> bool {
    let m = v.abs();
    // A normal float32 keeps all but the last 29 bits, and halfway to the
    // next those are a one before zeros: what one compare says of most.
    if v.to_bits() << 35 != 1 << 63 && m >= f64::from(f32::MIN_POSITIVE) {
        return false;
    }
    if !m.is_finite() || m == 0.0 {
        return false;
    }
    let nearest = (m as f32).min(f32::MAX);
    let below = if f64::from(nearest) > m {
        f32::from_bits(nearest.to_bits() - 1)
    } else {
        nearest
    };
    let above = if below == f32::MAX {
        2f64.powi(128)
    } else {
        f64::from(f32::from_bits(below.to_bits() + 1))
    };
    (f64::from(below) + above) * 0.5 == m
}

/// The value nearest `p`, where everything within a relative `share` of it,
/// and 2^-1068 more for the parts the subnormals round, rounds alike.
#[inline(always)]
fn settle(p: Pair, share: f64) -> Option<f64> {
    let (value, rest) = two_sum(p.0, p.1);
    <f64 as Output>::settle(value, rest, value.abs() * share + power_of_two(-1068))
}

/// `e^-|x|` as a pair, for `|x|` at most 708.
#[inline(always)]
fn decay<const FMA: bool>(x: f64) -> Pair {
    exp_pair::<FMA>(Pair(-x.abs(), 0.0))
}

/// Past 600 in size, where `u = e^-|x|` is below 2^-865: a pair keeps fewer of
/// its bits from 671.7, where its second part is subnormal, so the values and
/// slopes there take `u` as [`exp_split`]'s `p 2^n` -- and `1 + u` as one,
/// what that leaves within 2^-860 of each.
const TAIL: f64 = 600.0;

/// `p 2^n` settled, where everything within a relative `share` of `p` rounds
/// alike: a normal `p 2^n`, or one past the largest float, as `p` rounds,
/// times `2^n` in two halves -- exact, or as infinite as the whole is -- and
/// a subnormal one to the subnormals' grid (see [`settle_subnormal`]).
#[inline(always)]
fn settle_scaled(p: Pair, n: i32, share: f64) -> Option<f64> {
    let half = n / 2;
    let scale = |v: f64| v * power_of_two(half) * power_of_two(n - half);
    if scale(p.0).abs() < f64::MIN_POSITIVE {
        return settle_subnormal(p, n - half, half, share);
    }
    let scaled = scale(settle(p, share)?);
    (scaled.abs() >= f64::MIN_POSITIVE).then_some(scaled)
}

/// The subnormal nearest `p 2^(a + b)`, everything within a relative `share`
/// of `p` rounding alike: `q = p 2^(a + b + 1074)`, exact while `p`'s parts
/// are normal, to the whole number of least subnormals nearest both its
/// parts -- from 2^51 the first alone may lie halfway between two, and the
/// second past it -- where `q` and its bound stay short of the halfway points
/// either side: `q`'s fraction exact, and its second part added within
/// 2^-54.
#[cold]
#[inline(never)]
fn settle_subnormal(p: Pair, a: i32, b: i32, share: f64) -> Option<f64> {
    if !(p.0.abs() > 2f64.powi(-900) && p.0.abs() < 2f64.powi(900)) {
        return None;
    }
    let shift = a + b + 1074;
    let half = shift / 2;
    let scale = |v: f64| v * power_of_two(half) * power_of_two(shift - half);
    let q = Pair(scale(p.0), scale(p.1));
    let mut whole = q.0.round_ties_even();
    let mut off = (q.0 - whole) + q.1;
    if off.abs() > 0.5 {
        // The first part halfway between two, and the second towards the
        // one it did not round to.
        whole += off.signum();
        off -= off.signum();
    }
    if off.abs() + q.0.abs() * share + 2f64.powi(-53) >= 0.5 {
        return None;
    }
    Some(f64::from_bits(whole.abs() as u64).copysign(p.0))
}

/// `g p 2^n` settled, as [`settle_scaled`]; a zero `g` a zero of their signs.
/// A `g` past 2^600 in size, or below 2^-600, is taken that power of two
/// nearer one, and the power put with `n`: so that its product with `p`
/// neither leaves the range -- nor, split in halves where there is no fused
/// multiply-add, overflows from 2^996 -- and settles on its own grid. A `p`
/// below 2^-960, whose second part the subnormals round, holds fewer digits
/// than `share` says, which a large `g` would show: None.
#[inline(always)]
fn times_scaled<const FMA: bool>(p: Pair, n: i32, g: f64, share: f64) -> Option<f64> {
    if g == 0.0 {
        return Some(g * p.0);
    }
    if p.0 != 0.0 && p.0.abs() < 2f64.powi(-960) {
        return None;
    }
    let shift = if g.abs() > 2f64.powi(600) {
        -600
    } else if g.abs() < 2f64.powi(-600) {
        600
    } else {
        0
    };
    let g = g * power_of_two(shift);
    settle_scaled(p.mul::<FMA>(Pair(g, 0.0)), n - shift, share)
}

/// `σ(x)` as a pair, `(x < 0 ? u : 1) / (1 + u)` for `u = e^-|x|`, settled;
/// past 37.5 one -- `1 - σ` is below `u`, below 2^-54 -- and below -746 zero,
/// `σ` below `u`, below 2^-1076. A NaN is itself.
#[inline(always)]
fn sigmoid_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x >= 37.5 {
        return Some(1.0);
    }
    if x <= -746.0 {
        return Some(0.0);
    }
    if x <= -708.0 {
        return None;
    }
    let u = decay::<FMA>(x);
    let top = if x < 0.0 { u } else { Pair(1.0, 0.0) };
    settle(top.div::<FMA>(Pair(1.0, 0.0).add(u)), 2f64.powi(-96))
}

/// `tanh(|x|)` as a pair, `-w / (2 + w)` for `w = expm1(-2|x|)`, for `|x|`
/// up to 354.
#[inline(always)]
fn tanh_of<const FMA: bool>(m: f64) -> Pair {
    let w = expm1::<FMA>(Pair(-2.0 * m, 0.0));
    w.neg().div::<FMA>(Pair(2.0, 0.0).add(w))
}

/// `tanh(x)` as a pair with the sign of `x`, settled; below 2^-27 in size `x`
/// itself, `x^3 / 3` below half the gap to the float under it, and past
/// 19.5 one, `1 - tanh` below `2 e^-2|x|`, below 2^-55. A NaN and a zero are
/// themselves.
#[inline(always)]
fn tanh_pair<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m < 2f64.powi(-27) {
        return Some(x);
    }
    if m >= 19.5 {
        return Some(1f64.copysign(x));
    }
    settle(tanh_of::<FMA>(m), 2f64.powi(-94)).map(|value| value.copysign(x))
}

/// `silu(x)` as a pair, `x σ(x)`, settled; past 39 `x` itself, its `σ`
/// within 2^-56 of one, and below -760 a negative zero, `|x| e^x` below
/// 2^-1076, as at `-inf`, its limit. A NaN and a zero are themselves.
#[inline(always)]
fn silu_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x == 0.0 || x >= 39.0 {
        return Some(x);
    }
    if x <= -760.0 {
        return Some(-0.0);
    }
    if x < -TAIL {
        // `x u`.
        let (p, n) = exp_split::<FMA>(Pair(x, 0.0));
        return settle_scaled(p.mul::<FMA>(Pair(x, 0.0)), n, 2f64.powi(-96));
    }
    let u = decay::<FMA>(x);
    let top = if x < 0.0 { u } else { Pair(1.0, 0.0) };
    let sigma = top.div::<FMA>(Pair(1.0, 0.0).add(u));
    settle(sigma.mul::<FMA>(Pair(x, 0.0)), 2f64.powi(-95))
}

/// `softplus(x)` as a pair, `(max(s, 0) + log1p(e^-|s|)) / β` for the exact
/// `s = β x`, settled; `x` itself where `s` rounded passes the threshold or
/// 709, the logarithm below 2^-1022 of `s` there, and zero at and below
/// -2980, the value below `2^-4299 / β`. A NaN is itself.
#[inline(always)]
fn softplus_pair<const FMA: bool>(x: f64, beta: f64, threshold: f64) -> Option<f64> {
    let s = beta * x;
    if x.is_nan() || s > threshold || s >= 709.0 {
        return Some(x);
    }
    if s <= -2980.0 {
        // `β`'s sign.
        return Some(0.0 / beta);
    }
    // A product whose error a split would lose, or that underflowed.
    let split = if s == 0.0 {
        x == 0.0
    } else {
        s.abs() > 2f64.powi(-960) && beta.abs() < 2f64.powi(990) && x.abs() < 2f64.powi(990)
    };
    if s < -1000.0 || !split {
        return None;
    }
    let s = Pair(s, error_of::<FMA>(beta, x, s));
    if s.0 < -TAIL {
        // `e^s / β`.
        let (p, n) = exp_split::<FMA>(s);
        return settle_scaled(p.div::<FMA>(Pair(beta, 0.0)), n, 2f64.powi(-95));
    }
    let above = s.0 > 0.0;
    let tail = ln_1p_pair::<FMA>(exp_pair::<FMA>(if above { s.neg() } else { s }));
    let top = if above { s.add(tail) } else { tail };
    settle(top.div::<FMA>(Pair(beta, 0.0)), 2f64.powi(-92))
}

/// `logsigmoid(x)` as a pair, `min(x, 0) - log1p(e^-|x|)`, settled; `x` itself
/// at and below -709, the logarithm below 2^-1022 of it, and a negative zero
/// past 745.2, the logarithm below 2^-1075. A NaN is itself.
#[inline(always)]
fn log_sigmoid_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x <= -709.0 {
        return Some(x);
    }
    if x > 745.2 {
        return Some(-0.0);
    }
    if x > 708.0 {
        return None;
    }
    let tail = ln_1p_pair::<FMA>(decay::<FMA>(x)).neg();
    let value = if x < 0.0 {
        Pair(x, 0.0).add(tail)
    } else {
        tail
    };
    settle(value, 2f64.powi(-93))
}

/// `elu(x)` as a pair: `scale x` above zero, the leading part's product
/// split exactly and the rest's beside it, and at and below zero
/// `k expm1(x)` for `k = scale alpha`, settled; below -709 `-k` where `k` is a
/// float, `k e^x` below 2^-1022 of it. A NaN is itself, `inf` too, and a
/// zero `k` or `x` the zero of `k expm1(x)`; the whole numbers take `-inf`,
/// `-k` exactly.
#[inline(always)]
fn elu_pair<const FMA: bool>(x: f64, alpha: Pair, scale: Pair) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x > 0.0 {
        let p = scale.0 * x;
        if scale.1 == 0.0 || x == f64::INFINITY {
            return Some(p);
        }
        let split = p.abs() > 2f64.powi(-960) && p.abs() < 2f64.powi(990);
        if !split {
            return None;
        }
        // The rest's product rounds once, at 2^-53 of itself, below 2^-105 of
        // the whole.
        let value = Pair(p, error_of::<FMA>(scale.0, x, p)).add(Pair(scale.1 * x, 0.0));
        return settle(value, 2f64.powi(-104));
    }
    // A pair is zero where its leading part is, and a `k` too small for its
    // leading parts' product times `expm1`, at most one in size, is below
    // the least subnormal's half.
    let lead = scale.0 * alpha.0;
    if lead == 0.0 || x == 0.0 {
        return Some(lead * x.exp_m1());
    }
    let split = lead.abs() > 2f64.powi(-960) && lead.abs() < 2f64.powi(990);
    if !split || x == f64::NEG_INFINITY {
        return None;
    }
    let k = scale.mul::<FMA>(alpha);
    if x < -709.0 {
        let float = scale.1 == 0.0 && alpha.1 == 0.0 && k.1 == 0.0;
        return float.then_some(-k.0);
    }
    settle(k.mul::<FMA>(expm1::<FMA>(Pair(x, 0.0))), 2f64.powi(-94))
}

/// `x / alpha` as a pair within 2^-104 of itself -- the float64 quotient and
/// its remainder's, the remainder exact -- for `x` and `alpha` from 2^-960
/// to 2^960 in size; None outside, where a part may round.
#[inline(always)]
fn celu_quotient<const FMA: bool>(x: f64, alpha: f64) -> Option<Pair> {
    let inside = |v: f64| v.abs() > 2f64.powi(-960) && v.abs() < 2f64.powi(960);
    let q = x / alpha;
    (inside(x) && inside(alpha) && inside(q)).then(|| Pair(x, 0.0).div::<FMA>(Pair(alpha, 0.0)))
}

/// `celu(x)` settled: `x` above zero, and at and below it `alpha expm1(q)`
/// for `q = x / alpha` as [`celu_quotient`] gives it -- whose own error
/// moves `expm1` by up to `|q|` times as much. `x` itself where `|q|` is
/// below 2^-60, the rest of `expm1` below 2^-61 of `q`; `-alpha` below -40,
/// where `alpha e^q` is below 2^-57 of `alpha` -- and at `-inf`, or `-inf`
/// itself where `alpha` is negative and `q` positive. Past 708, `alpha e^q`
/// from [`exp_split`], the one it leaves out below 2^-1000 of it.
#[inline(always)]
fn celu_pair<const FMA: bool>(x: f64, alpha: f64) -> Option<f64> {
    if x.is_nan() || x >= 0.0 {
        return Some(x);
    }
    if x == f64::NEG_INFINITY {
        return Some(if alpha > 0.0 { -alpha } else { x });
    }
    let rough = x / alpha;
    if rough.abs() < 2f64.powi(-60) {
        return Some(x);
    }
    if rough < -40.0 {
        return Some(-alpha);
    }
    if rough > 1000.0 {
        return far_product(alpha, rough * LOG2_E.0, 1.0);
    }
    let q = celu_quotient::<FMA>(x, alpha)?;
    let share = 2f64.powi(-93) + rough.abs() * 2f64.powi(-103);
    if rough > 708.0 {
        let (p, n) = exp_split::<FMA>(q);
        return times_scaled::<FMA>(p, n, alpha, share);
    }
    settle(expm1::<FMA>(q).mul::<FMA>(Pair(alpha, 0.0)), share)
}

/// `celu'(x) g`: `g` above zero, and `g e^q` at and below it, `q` as
/// [`celu_pair`] takes it; past 600 in size `e^q` from [`exp_split`], and
/// past 1000 by [`far_product`].
#[inline(always)]
fn celu_slope<const FMA: bool>(x: f64, g: f64, alpha: f64) -> Option<f64> {
    if x >= 0.0 {
        return Some(g);
    }
    if x == f64::NEG_INFINITY {
        return Some(g * if alpha > 0.0 { 0.0 } else { f64::INFINITY });
    }
    let rough = x / alpha;
    if rough.abs() > 1000.0 {
        return far_product(g, rough * LOG2_E.0, 1.0);
    }
    if rough.abs() < 2f64.powi(-60) {
        // `e^q` within 2^-59 of one.
        return Some(g);
    }
    let q = celu_quotient::<FMA>(x, alpha)?;
    let share = 2f64.powi(-94) + rough.abs() * 2f64.powi(-103);
    if rough.abs() > TAIL {
        let (p, n) = exp_split::<FMA>(q);
        return times_scaled::<FMA>(p, n, g, share);
    }
    times_settled::<FMA>(exp_pair::<FMA>(q), g, share)
}

/// `celu(x)`, or with `Some(g)` its slope times `g`, in whole numbers: at
/// and below zero `alpha (u - 1)` and `g u` for `u = e^-|q|`, `q = x /
/// alpha` -- or `alpha (1 - u) / u` and `g / u` where `q` is positive --
/// the quotient taken a limb past the exponential's own; and `x` or `g`
/// above zero, and the limits at `-inf`.
fn exact_celu(x: f64, alpha: f64, g: Option<f64>, round: Quotient) -> f64 {
    let one = ([1.0, 1.0, 1.0, 1.0], 0);
    let whole = |v: f64| {
        if v == 0.0 || !v.is_finite() {
            v
        } else {
            ratio(&[([v, 1.0, 1.0, 1.0], 0)], &[one], round)
        }
    };
    if x.is_nan() || x >= 0.0 {
        return whole(g.unwrap_or(x));
    }
    if x == f64::NEG_INFINITY {
        return match g {
            None => whole(if alpha > 0.0 { -alpha } else { x }),
            Some(g) => g * if alpha > 0.0 { 0.0 } else { f64::INFINITY },
        };
    }
    let size = (x / alpha).abs();
    let at = |l: usize| {
        // `|alpha|` as `d 2^k`, `d` from one to two, and `|x| / d` over `2^k`.
        let mut d = Wide::of(alpha.abs());
        let k = d.top() - 1;
        d.e -= k;
        let mut q = Wide::of(x.abs()).times(&inverse_from(&d, Wide::of(0.75), l + 1), l + 1);
        q.e -= k;
        exp_neg(&q, l)
    };
    let c = |p: f64, q: f64| vec![[p, q, 1.0]];
    let above = alpha < 0.0;
    let (numerator, divisor) = match g {
        None if above => (
            vec![c(alpha, 1.0), c(-alpha, 1.0)],
            vec![vec![], c(1.0, 1.0)],
        ),
        None => (vec![c(-alpha, 1.0), c(alpha, 1.0)], vec![c(1.0, 1.0)]),
        Some(g) if above => (vec![c(g, 1.0)], vec![vec![], c(1.0, 1.0)]),
        Some(g) => (vec![vec![], c(g, 1.0)], vec![c(1.0, 1.0)]),
    };
    enclosed(size, &at, &numerator, &divisor, round)
}

/// `mish(x)` as a pair, `x r` for `r = (1 + 2u) / (1 + 2u + 2u^2)` above zero
/// and `(u^2 + 2u) / (u^2 + 2u + 2)` below it, `u = e^-|x|`, settled; `x`
/// itself from 20, `1 - r` below `2u^2`, below 2^-56, and a negative zero
/// below -760, `|x| u` below 2^-1076, as at `-inf`, its limit. A NaN and a
/// zero are themselves.
#[inline(always)]
fn mish_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x == 0.0 || x >= 20.0 {
        return Some(x);
    }
    if x <= -760.0 {
        return Some(-0.0);
    }
    if x < -TAIL {
        // `x u`, `r` within `u / 2` of `u`.
        let (p, n) = exp_split::<FMA>(Pair(x, 0.0));
        return settle_scaled(p.mul::<FMA>(Pair(x, 0.0)), n, 2f64.powi(-96));
    }
    let u = decay::<FMA>(x);
    let twice = Pair(2.0 * u.0, 2.0 * u.1);
    let r = if x > 0.0 {
        let top = Pair(1.0, 0.0).add(twice);
        top.div::<FMA>(top.add(twice.mul::<FMA>(u)))
    } else {
        let top = u.mul::<FMA>(u).add(twice);
        top.div::<FMA>(top.add(Pair(2.0, 0.0)))
    };
    settle(r.mul::<FMA>(Pair(x, 0.0)), 2f64.powi(-93))
}

/// `1/3`, `2/15` and `17/315` as pairs: `x - tanh(x)`'s series in `x^2`,
/// over `x^3`, to the third term.
const THIRD: Pair = Pair(0.333_333_333_333_333_3, 1.850_371_707_708_594e-17);
const TWO_FIFTEENTHS: Pair = Pair(0.133_333_333_333_333_33, 1.850_371_707_708_594_2e-18);
const SEVENTEEN_315THS: Pair = Pair(0.053_968_253_968_253_97, -2.555_275_215_407_106_5e-18);

/// `tanhshrink(x)` as a pair with the sign of `x`, settled: below 2^-20 in
/// size its series `|x|^3/3 - 2|x|^5/15 + 17|x|^7/315`, the next term below
/// 2^-120 of it, and otherwise `|x| - tanh|x|`, which loses some forty bits
/// at 2^-20 to the cancellation and fewer past it. Below 2^-300 the series'
/// first term alone, of `x` taken 2^320 up, and below 2^-359 a zero of `x`'s
/// sign, the value below 2^-1076; from 19.5 `|x| - 1` while that is a float,
/// `tanh` within 2^-55 of one, and `|x|` past 2^53, whose `|x| - 1` lies at
/// or past the halfway point below it. A NaN is itself.
#[inline(always)]
fn tanhshrink_pair<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() {
        return Some(x);
    }
    if m < 2f64.powi(-359) {
        return Some(0f64.copysign(x));
    }
    if m < 2f64.powi(-300) {
        let up = x * 2f64.powi(320);
        let square = Pair(up * up, error_of::<FMA>(up, up, up * up));
        let cube = square.mul::<FMA>(Pair(up, 0.0));
        return settle_scaled(cube.mul::<FMA>(THIRD), -960, 2f64.powi(-96));
    }
    if m >= 19.5 {
        let value = if m <= 2f64.powi(53) { m - 1.0 } else { m };
        return Some(value.copysign(x));
    }
    let (value, bound) = if m < 2f64.powi(-20) {
        let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
        let cube = square.mul::<FMA>(Pair(m, 0.0));
        let inner = SEVENTEEN_315THS
            .mul::<FMA>(square)
            .neg()
            .add(TWO_FIFTEENTHS);
        let series = inner.mul::<FMA>(square).neg().add(THIRD);
        let value = series.mul::<FMA>(cube);
        (value, value.0.abs() * 2f64.powi(-96))
    } else {
        // `tanh`'s pair is within 2^-97 of it, below `|x|`.
        (
            Pair(m, 0.0).add(tanh_of::<FMA>(m).neg()),
            m * 2f64.powi(-96),
        )
    };
    let (value, rest) = two_sum(value.0, value.1);
    <f64 as Output>::settle(value, rest, bound + power_of_two(-1068)).map(|value| value.copysign(x))
}

/// `1 / log 10` as a pair.
const LOG10_E: Pair = Pair(std::f64::consts::LOG10_E, 1.098_319_650_216_765e-17);

/// `e^x` as `p 2^n`, settled (see [`settle_scaled`]): infinite past 709.79,
/// where `e^x` passes the largest float by more than half its gap, and zero
/// below -745.14, `e^x` below 2^-1075; subnormal values from the whole
/// numbers. A NaN is itself.
#[inline(always)]
fn exp_value<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x > 709.79 {
        return Some(f64::INFINITY);
    }
    if x < -745.14 {
        return Some(0.0);
    }
    let (p, n) = exp_split::<FMA>(Pair(x, 0.0));
    settle_scaled(p, n, 2f64.powi(-96))
}

/// `e^x - 1` as a pair, settled: `x` itself below 2^-54 in size, `x^2 / 2`
/// below a quarter of its gap; minus one below -708, `e^x` below 2^-1021;
/// and past 708 as `e^x`, which the one is far below half an ulp of.
#[inline(always)]
fn expm1_value<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x.abs() < 2f64.powi(-54) {
        return Some(x);
    }
    if x < -708.0 {
        return Some(-1.0);
    }
    if x > 708.0 {
        return exp_value::<FMA>(x);
    }
    // Within 2^-94: past `log 2 / 128`, `e^x - 1` keeps the pair's error of
    // `e^x` near one, some 2^-105, at up to 2^7.5 times its size.
    settle(expm1::<FMA>(Pair(x, 0.0)), 2f64.powi(-94))
}

/// `x = m 2^k` for `m` from 1/sqrt(2) to sqrt(2), a positive finite `x`.
#[inline(always)]
fn split_near_one(x: f64) -> (f64, i32) {
    let (x, shift) = if x < f64::MIN_POSITIVE {
        (x * 2f64.powi(54), -54)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let k = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let m = f64::from_bits((bits & !(0x7ff << 52)) | (1023 << 52));
    if m > std::f64::consts::SQRT_2 {
        (m * 0.5, k + 1 + shift)
    } else {
        (m, k + shift)
    }
}

/// `log(x)`, `log2(x)` or `log10(x)` as a pair, `k log 2 + log1p(m - 1)` for
/// `x = m 2^k`, `m` near one, scaled for the base, settled: the bound measured
/// against the parts' sizes, which cancel by at most half. NaN below zero, an
/// infinity at zero and at infinity, zero at one, and `log2` of a power of
/// two its exponent.
#[inline(always)]
fn log_value<const FMA: bool>(x: f64, kind: Activation) -> Option<f64> {
    if x.is_nan() || x < 0.0 {
        return Some(f64::NAN);
    }
    if x == 0.0 || x.is_infinite() {
        return Some(if x == 0.0 { f64::NEG_INFINITY } else { x });
    }
    let (m, k) = split_near_one(x);
    if m == 1.0 {
        // A power of two: zero at one, and its exponent for `log2`.
        if k == 0 {
            return Some(0.0);
        }
        if kind == Activation::Log2 {
            return Some(f64::from(k));
        }
    }
    let tail = ln_1p_pair::<FMA>(Pair(m - 1.0, 0.0));
    let (value, size) = if kind == Activation::Log2 {
        let tail = tail.mul::<FMA>(LOG2_E);
        (
            Pair(f64::from(k), 0.0).add(tail),
            f64::from(k).abs() + tail.0.abs(),
        )
    } else {
        let whole = Pair(f64::from(k), 0.0).mul::<FMA>(LN_2).add(tail);
        let size = f64::from(k).abs() * LN_2.0 + tail.0.abs();
        if kind == Activation::Log10 {
            (whole.mul::<FMA>(LOG10_E), size * LOG10_E.0)
        } else {
            (whole, size)
        }
    };
    let (value, rest) = two_sum(value.0, value.1);
    <f64 as Output>::settle(value, rest, size * 2f64.powi(-94))
}

/// `log(1 + x)` as a pair, settled: `x` itself below 2^-54 in size, NaN
/// below -1 and minus infinity at it; past 2^1000 the whole numbers.
#[inline(always)]
fn ln1p_value<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x.abs() < 2f64.powi(-54) || x == f64::INFINITY {
        return Some(x);
    }
    if x <= -1.0 {
        return Some(if x == -1.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        });
    }
    if x > 2f64.powi(1000) {
        return None;
    }
    settle(ln_1p_pair::<FMA>(Pair(x, 0.0)), 2f64.powi(-94))
}

/// `2^x` as `e^(f log 2) 2^n`, `n` the whole part of `x` and `f = x - n`
/// exactly, settled (see [`settle_scaled`]): a whole `x` its power, infinite
/// from 1024, and zero at and below -1075, where `2^x` is at most half the
/// least subnormal and a tie goes to zero; subnormal values from the whole
/// numbers.
#[inline(always)]
fn exp2_value<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x >= 1024.0 {
        return Some(f64::INFINITY);
    }
    if x <= -1075.0 {
        return Some(0.0);
    }
    let n = x.trunc();
    if x == n {
        return Some(power_of_two(n as i32));
    }
    let f = Pair(x - n, 0.0).mul::<FMA>(LN_2);
    settle_scaled(exp_pair::<FMA>(f), n as i32, 2f64.powi(-96))
}

/// `sinh(x)` as a pair, `(E + E / (E + 1)) / 2` for `E = expm1(|x|)` with the
/// sign of `x`, settled: `x` itself below 2^-27 in size, `x^3 / 6` below a
/// quarter of its gap; past 40 `e^|x| / 2` as `p 2^n`, `e^-2|x|` below
/// 2^-115 of it; and infinite past 710.48.
#[inline(always)]
fn sinh_value<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m < 2f64.powi(-27) {
        return Some(x);
    }
    if m > 710.48 {
        return Some(f64::INFINITY.copysign(x));
    }
    if m > 40.0 {
        let (p, n) = exp_split::<FMA>(Pair(m, 0.0));
        return settle_scaled(p, n - 1, 2f64.powi(-96)).map(|v| v.copysign(x));
    }
    let e = expm1::<FMA>(Pair(m, 0.0));
    let s = e.add(e.div::<FMA>(e.add(Pair(1.0, 0.0))));
    settle(Pair(0.5 * s.0, 0.5 * s.1), 2f64.powi(-94)).map(|v| v.copysign(x))
}

/// `cosh(x)` as a pair, `(e + 1 / e) / 2` for `e = e^|x|`, settled: one below
/// 2^-26 in size, `x^2 / 2` below 2^-53; past 40 `e^|x| / 2` as `p 2^n`; and
/// infinite past 710.48.
#[inline(always)]
fn cosh_value<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() {
        return Some(m);
    }
    if m < 2f64.powi(-26) {
        return Some(1.0);
    }
    if m > 710.48 {
        return Some(f64::INFINITY);
    }
    if m > 40.0 {
        let (p, n) = exp_split::<FMA>(Pair(m, 0.0));
        return settle_scaled(p, n - 1, 2f64.powi(-96));
    }
    let e = exp_pair::<FMA>(Pair(m, 0.0));
    let c = e.add(Pair(1.0, 0.0).div::<FMA>(e));
    settle(Pair(0.5 * c.0, 0.5 * c.1), 2f64.powi(-95))
}

/// `sqrt(a)` as a pair for a pair `a` above zero: float64's root and one
/// Newton step on the remainder, `a - s^2` exact but for `a`'s second part.
#[inline(always)]
fn sqrt_pair<const FMA: bool>(a: Pair) -> Pair {
    let s = a.0.sqrt();
    let square = s * s;
    let rest = ((a.0 - square) - error_of::<FMA>(s, s, square) + a.1) / (2.0 * s);
    let (high, low) = two_sum(s, rest);
    Pair(high, low)
}

/// `log(2 m) ± 1 / (4 m^2)` as a pair for `m` past 2^28, where `asinh` and
/// `acosh` are that within 2^-115.
#[inline(always)]
fn log_twice<const FMA: bool>(m: f64, plus: bool) -> Pair {
    let (mm, k) = split_near_one(m);
    let tail = ln_1p_pair::<FMA>(Pair(mm - 1.0, 0.0));
    let small = 0.5 / m;
    let small = if plus {
        small * small
    } else {
        -(small * small)
    };
    (Pair(f64::from(k + 1), 0.0).mul::<FMA>(LN_2).add(tail)).add(Pair(small, 0.0))
}

/// `asinh(x)` as a pair, `log1p(m + m^2 / (1 + sqrt(1 + m^2)))` for `m = |x|`
/// with the sign of `x`, every term positive, settled: `x` itself below
/// 2^-27 in size, `m^3 / 6` below a quarter of its gap, and past 2^28
/// `log(2m) + 1 / (4 m^2)`. A NaN and an infinity are themselves.
#[inline(always)]
fn asinh_value<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m.is_infinite() || m < 2f64.powi(-27) {
        return Some(x);
    }
    let value = if m > 2f64.powi(28) {
        log_twice::<FMA>(m, true)
    } else {
        let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
        let root = sqrt_pair::<FMA>(Pair(1.0, 0.0).add(square));
        let w = Pair(m, 0.0).add(square.div::<FMA>(Pair(1.0, 0.0).add(root)));
        ln_1p_pair::<FMA>(w)
    };
    settle(value, 2f64.powi(-94)).map(|v| v.copysign(x))
}

/// `acosh(x)` as a pair, `log1p(t + sqrt(t (t + 2)))` for the exact `t = x -
/// 1`, settled; past 2^28 `log(2x) - 1 / (4 x^2)`. NaN below one, zero at
/// it, and infinite at infinity.
#[inline(always)]
fn acosh_value<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x < 1.0 {
        return Some(f64::NAN);
    }
    if x == 1.0 || x.is_infinite() {
        return Some(x - 1.0);
    }
    let value = if x > 2f64.powi(28) {
        log_twice::<FMA>(x, false)
    } else {
        let t = Pair(x - 1.0, 0.0);
        let root = sqrt_pair::<FMA>(t.mul::<FMA>(t.add(Pair(2.0, 0.0))));
        ln_1p_pair::<FMA>(t.add(root))
    };
    settle(value, 2f64.powi(-94))
}

/// `atanh(x)` as a pair, `log1p(2m / (1 - m)) / 2` for `m = |x|` with the sign
/// of `x`, `1 - m` exact as a pair, settled: `x` itself below 2^-27 in size,
/// `m^3 / 3` below a quarter of its gap, an infinity at one and NaN past it.
#[inline(always)]
fn atanh_value<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m < 2f64.powi(-27) {
        return Some(x);
    }
    if m >= 1.0 {
        return Some(if m == 1.0 {
            f64::INFINITY.copysign(x)
        } else {
            f64::NAN
        });
    }
    let (d, rest) = two_sum(1.0, -m);
    let value = ln_1p_pair::<FMA>(Pair(2.0 * m, 0.0).div::<FMA>(Pair(d, rest)));
    settle(Pair(0.5 * value.0, 0.5 * value.1), 2f64.powi(-94)).map(|v| v.copysign(x))
}

/// `log(x / (1 - x))` as a pair, settled. From a quarter to three quarters
/// the ratio is near one, and its logarithm would keep little of the
/// answer: `log1p((2x - 1) / (1 - x))` there, `2x - 1` exact and `1 - x` a
/// two-sum's pair. Below a quarter `log x - log1p(-x)`, `log x` at least
/// `log 4` in size and `log1p(-x)` below a fifth of that, and above three
/// quarters the same at `1 - x`, exact, negated. NaN outside `[0, 1]`, and
/// the infinities at its ends.
#[inline(always)]
fn logit_value<const FMA: bool>(x: f64) -> Option<f64> {
    if !(0.0..=1.0).contains(&x) {
        return Some(f64::NAN);
    }
    if x == 0.0 || x == 1.0 {
        return Some(if x == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if (0.25..=0.75).contains(&x) {
        let (d, rest) = two_sum(1.0, -x);
        let ratio = Pair(2.0 * x - 1.0, 0.0).div::<FMA>(Pair(d, rest));
        return settle(ln_1p_pair::<FMA>(ratio), power_of_two(-94));
    }
    let (y, sign) = if x > 0.5 { (1.0 - x, -1.0) } else { (x, 1.0) };
    let (m, k) = split_near_one(y);
    let tail = ln_1p_pair::<FMA>(Pair(m - 1.0, 0.0));
    let below = ln_1p_pair::<FMA>(Pair(-y, 0.0));
    let whole = Pair(f64::from(k), 0.0)
        .mul::<FMA>(LN_2)
        .add(tail)
        .add(below.neg());
    let size = f64::from(k).abs() * LN_2.0 + tail.0.abs() + below.0.abs();
    let (value, rest) = two_sum(sign * whole.0, sign * whole.1);
    <f64 as Output>::settle(value, rest, size * power_of_two(-94) + power_of_two(-1068))
}

/// `log(x / (1 - x))` in whole numbers, for `x` in `(0, 1)`: `log x -
/// log(1 - x)`, `1 - x` exact as a pair, each `k log 2 + log1p(u)` for the
/// argument `2^k (1 + u)`, as [`exact_atanh`] takes its two. A half, where
/// the two are alike, is an exact zero.
fn exact_logit(x: f64, round: Quotient) -> f64 {
    let (d, rest) = two_sum(1.0, -x);
    let wides = |l: usize, put: &mut Put<'_>| {
        let (k, u) = split_log(&Wide::of(x), l);
        let (j, v) = split_log(&Wide::pair(Pair(d, rest), 0, l + 1), l);
        let k = (k - j) as f64;
        put(&log_2_wide(l), &[(k, 0)], &[(k.abs(), 0)]);
        put(&log1p_wide(&u, l), &[(1.0, 0)], &[(1.0, 0)]);
        put(&log1p_wide(&v, l), &[(-1.0, 0)], &[(1.0, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `$name::<FMA>` as one copy for each build of its callers rather than one
/// at each call site, the fused one compiled with the fused multiply-add as
/// theirs are -- [`exp_split`]'s arrangement -- for a long path that inlined
/// would be copied into every loop that takes it.
macro_rules! one_copy {
    ($(#[$doc:meta])* fn $name:ident = $inner:ident($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        $(#[$doc])*
        #[inline(always)]
        fn $name<const FMA: bool>($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "fma")]
                #[inline(never)]
                fn fused($($arg: $ty),*) -> $ret {
                    $inner::<true>($($arg),*)
                }
                #[inline(never)]
                fn plain($($arg: $ty),*) -> $ret {
                    $inner::<false>($($arg),*)
                }
                if FMA {
                    // SAFETY: a build with `FMA` runs only where the CPU has
                    // the fused multiply-add; see [`exp_split`].
                    unsafe { fused($($arg),*) }
                } else {
                    plain($($arg),*)
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                #[inline(never)]
                fn any<const FMA: bool>($($arg: $ty),*) -> $ret {
                    $inner::<FMA>($($arg),*)
                }
                any::<FMA>($($arg),*)
            }
        }
    };
}

#[path = "exact_trig.rs"]
mod trig;
pub(super) use trig::alternating;
pub(crate) use trig::rotary;
use trig::{
    angle_wide, arc_slope, arc_value, arc_wide, atan2_settled, atan2_slope_settled, exact_sinc,
    exact_sinc_slope, sinc_slope, sinc_value, trig_slope, trig_value, trig_wide,
};

/// `g` times sinc's slope, the float64 nearest the exact product, as
/// [`activation_slopes`] has it: one at a time, for the float32 kernel's
/// first pass, with the fused multiply-add where the CPU has it.
pub(crate) fn sinc_slope_of(x: f64, g: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::fused() {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { sinc_slope_fma(x, g) };
    }
    sinc_slope_at::<{ cfg!(target_arch = "aarch64") }>(x, g)
}

/// [`sinc_slope_at`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn sinc_slope_fma(x: f64, g: f64) -> f64 {
    sinc_slope_at::<true>(x, g)
}

/// See [`sinc_slope_of`]; NaN and an infinite `g` as [`slopes`] takes them.
#[inline(always)]
fn sinc_slope_at<const FMA: bool>(x: f64, g: f64) -> f64 {
    if x.is_nan() || g.is_nan() {
        return x + g;
    }
    if g.is_infinite() {
        let slope = slope_at::<FMA>(x, 1.0, Activation::Sinc);
        return if x.is_infinite() {
            g * slope
        } else if x == 0.0 {
            f64::NAN
        } else {
            g * slope.signum()
        };
    }
    slope_at::<FMA>(x, g, Activation::Sinc)
}

#[path = "exact_cbrt.rs"]
mod cube;
use cube::{cbrt_bracket, cbrt_slope, cbrt_value, exact_cbrt_slope};

#[path = "exact_erfinv.rs"]
mod inverse_erf;
use inverse_erf::{erfinv_slope, erfinv_value, exact_erfinv, exact_erfinv_slope};

#[path = "exact_bessel.rs"]
mod bessel;
use bessel::{bessel_slope, bessel_value, exact_bessel, exact_bessel_slope};

#[path = "exact_erfcx.rs"]
mod scaled_erfc;
use scaled_erfc::{erfcx_slope, erfcx_value, exact_erfcx, exact_erfcx_slope};

#[path = "exact_gamma.rs"]
mod gamma;
use gamma::{
    Gamma, digamma_slope, digamma_value, exact_gamma, exact_polygamma, lgamma_slope, lgamma_value,
    polygamma_slope, polygamma_value,
};

#[path = "exact_pow.rs"]
mod power;
use power::{
    exact_pow, pow_settled, pow_special, rational_power_wide, slope_exact_f32, slope_settled,
};
pub(super) use power::{
    log_wide, pow_depth, pow_rational, pow_term, pow_wide, share_depth, share_pair,
};
pub(crate) use power::{logaddexp_of, share_slope, xlogy_of};

/// `2 / √π` as a pair, within 2^-108 of itself.
const FRAC_2_SQRT_PI: Pair = Pair(std::f64::consts::FRAC_2_SQRT_PI, 1.533_545_961_316_588e-17);

/// `1 / √π` as a pair, within 2^-108 of itself.
const FRAC_1_SQRT_PI: Pair = Pair(0.564_189_583_547_756_3, 7.667_729_806_582_94e-18);

/// Where `erf` and `erfc` turn from the series to the continued fraction:
/// below it the series takes at most 65 terms, past it the fraction at most
/// 98 steps.
const ERF_SPLIT: f64 = 3.0;

/// `1 / d` for a whole number `d` from 1 to 2^26, as a pair within 2^-106
/// of itself: `1 - h d` is exact for `h` the float nearest `1 / d`, `h d`
/// being `p + e` exactly -- `h` split into halves of 26 and 27 bits whose
/// products with `d` are exact -- and `1 - p` exact beside one; so the
/// second part, that over `d`, is rounded once. For the series' tables, a
/// product with each in place of a pair's division, whose two divisions in
/// a row are the slowest step there is.
const fn reciprocal_pair(d: f64) -> Pair {
    let high = 1.0 / d;
    let spread = 134_217_729.0 * high;
    let top = spread - (spread - high);
    let product = high * d;
    let error = (top * d - product) + (high - top) * d;
    Pair(high, ((1.0 - product) - error) / d)
}

/// `1 / k` for the odd `k` from 3 to 131: [`erf_sum`]'s divisors.
const ODD_RECIPROCALS: [Pair; 65] = {
    let mut table = [Pair(0.0, 0.0); 65];
    let mut index = 0;
    while index < table.len() {
        table[index] = reciprocal_pair((2 * index + 3) as f64);
        index += 1;
    }
    table
};

/// `Σ q^n / (2n + 1)!!` for a pair `q` from zero to 18: every term positive
/// and `q / (2n + 1)` of the one before, to where one past `2q`, after which
/// each is under half the one before, falls below 2^-106 of the sum -- by
/// `k = 129` at 18. Each term is within `2n` roundings and `n` reciprocals
/// of its own and the sum within as many more, some 2^-96.4 of it in all.
#[inline(always)]
fn erf_sum<const FMA: bool>(q: Pair) -> Pair {
    let (mut term, mut sum) = (Pair(1.0, 0.0), Pair(1.0, 0.0));
    let mut k = 3.0;
    for reciprocal in ODD_RECIPROCALS {
        term = term.mul::<FMA>(q).mul::<FMA>(reciprocal);
        sum = sum.add(term);
        if k > 2.0 * q.0 && term.0 <= sum.0 * 2f64.powi(-106) {
            break;
        }
        k += 2.0;
    }
    sum
}

/// `1 / (y + 1/2 / (y + 1 / (y + 3/2 / ...)))`, which is `erfc(y) e^y² √π`,
/// for a pair `y` of 3 or more: the fraction to depth `n = 20 + 700 / y^2`,
/// at most 98, as `B_n / A_n`, its convergent from the recurrence `A_k = y
/// A_(k-1) + (k/2) A_(k-2)` from `A_-1 = 1`, `A_0 = y`, and `B` from `0`
/// and `1` -- the products and sums of two chains side by side and one
/// division, where the fraction from the bottom up took a division a step.
/// Measured against the whole fraction from 3 to 27.5 that leaves out under
/// 2^-106.4 of it. Every term is positive, so each step adds at most three
/// roundings to the larger relative error of the two before, and the
/// quotient is within some 2^-95.8 of the fraction; `A` stays below
/// `(y + 7)^98`, far inside the range.
#[inline(always)]
fn erfc_fraction<const FMA: bool>(y: Pair) -> Pair {
    let (a, b, _) = erfc_chains::<FMA>(y);
    b.div::<FMA>(a)
}

/// `(A, B, N)`: [`erfc_fraction`]'s two chains, `F = B / A`, and beside them
/// `N = A - y B`, the same recurrence from `N_-1 = 1` and `N_0 = 0`, so that
/// `1 - y F = N / A` with every term of one sign: `erfcx`'s slope.
#[inline(always)]
fn erfc_chains<const FMA: bool>(y: Pair) -> (Pair, Pair, Pair) {
    let depth = (20.0 + 700.0 / (y.0 * y.0)).ceil();
    let (mut a, mut a_before) = (y, Pair(1.0, 0.0));
    let (mut b, mut b_before) = (Pair(1.0, 0.0), Pair(0.0, 0.0));
    let (mut n, mut n_before) = (Pair(0.0, 0.0), Pair(1.0, 0.0));
    let mut k = 1.0;
    while k <= depth {
        let half = Pair(0.5 * k, 0.0);
        let next_a = y.mul::<FMA>(a).add(half.mul::<FMA>(a_before));
        let next_b = y.mul::<FMA>(b).add(half.mul::<FMA>(b_before));
        let next_n = y.mul::<FMA>(n).add(half.mul::<FMA>(n_before));
        (a_before, a) = (a, next_a);
        (b_before, b) = (b, next_b);
        (n_before, n) = (n, next_n);
        k += 1.0;
    }
    (a, b, n)
}

/// `erf(m)` for `m` from 2^-500 to 3 and its square, `2/√π m e^-m² Σ
/// (2m²)^n / (2n + 1)!!`: within some 2^-96 of itself.
#[inline(always)]
fn erf_below<const FMA: bool>(m: f64, square: Pair) -> Pair {
    let sum = erf_sum::<FMA>(Pair(2.0 * square.0, 2.0 * square.1));
    let decay = exp_pair::<FMA>(square.neg());
    FRAC_2_SQRT_PI
        .mul::<FMA>(Pair(m, 0.0))
        .mul::<FMA>(decay)
        .mul::<FMA>(sum)
}

/// `erfc(m)` for `m` from 3 to 6 and its square, `e^-m² / √π` times the
/// fraction: within some 2^-95.5 of itself.
#[inline(always)]
fn erfc_above<const FMA: bool>(m: f64, square: Pair) -> Pair {
    let decay = exp_pair::<FMA>(square.neg());
    FRAC_1_SQRT_PI
        .mul::<FMA>(decay)
        .mul::<FMA>(erfc_fraction::<FMA>(Pair(m, 0.0)))
}

one_copy! {
    /// `erf(x)` as a pair with the sign of `x`, settled: below 2^-500 in
    /// size `2/√π x`, its `x^3` term below 2^-1000 of it, scaled up and
    /// settled into the subnormals; below 3 the series; then `1 - erfc`; and
    /// from 6 one, `erfc` below 2^-55. A NaN and a zero are themselves.
    fn erf_value = erf_settled(x: f64) -> Option<f64>
}

/// See [`erf_value`].
#[inline(always)]
fn erf_settled<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m == 0.0 {
        return Some(x);
    }
    if m >= 6.0 {
        return Some(1f64.copysign(x));
    }
    if m < 2f64.powi(-500) {
        let p = FRAC_2_SQRT_PI.mul::<FMA>(Pair(m * 2f64.powi(600), 0.0));
        return settle_scaled(p, -600, 2f64.powi(-100)).map(|v| v.copysign(x));
    }
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    let value = if m < ERF_SPLIT {
        erf_below::<FMA>(m, square)
    } else {
        Pair(1.0, 0.0).add(erfc_above::<FMA>(m, square).neg())
    };
    settle(value, 2f64.powi(-93)).map(|v| v.copysign(x))
}

one_copy! {
    /// `erfc(x)` as a pair, settled: below zero `1 + erf(|x|)` and `2 -
    /// erfc(|x|)`, neither cancelling, and from -6 two; above it `1 - erf(x)`
    /// below 3, its bound grown by `erf / erfc`, at most 2^15.6 there, and
    /// past 3 `e^-x² / √π` times the fraction as `p 2^n`, which the
    /// subnormals take as they should; and from 27.4 zero, below 2^-1075. A
    /// NaN is itself.
    fn erfc_value = erfc_settled(x: f64) -> Option<f64>
}

/// See [`erfc_value`].
#[inline(always)]
fn erfc_settled<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x >= 27.4 {
        return Some(0.0);
    }
    if x <= -6.0 {
        return Some(2.0);
    }
    let m = x.abs();
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    if m < ERF_SPLIT {
        let e = erf_below::<FMA>(m, square);
        if x < 0.0 {
            return settle(Pair(1.0, 0.0).add(e), 2f64.powi(-93));
        }
        let c = Pair(1.0, 0.0).add(e.neg());
        return settle(c, 2f64.powi(-93) * (e.0 / c.0));
    }
    if x < 0.0 {
        let c = erfc_above::<FMA>(m, square);
        return settle(Pair(2.0, 0.0).add(c.neg()), 2f64.powi(-93));
    }
    let (p, n) = exp_split::<FMA>(square.neg());
    let tail = FRAC_1_SQRT_PI
        .mul::<FMA>(p)
        .mul::<FMA>(erfc_fraction::<FMA>(Pair(m, 0.0)));
    settle_scaled(tail, n, 2f64.powi(-93))
}

/// `1 / √2` as a pair, within 2^-107 of itself.
const FRAC_1_SQRT_2: Pair = Pair(std::f64::consts::FRAC_1_SQRT_2, -4.833_646_656_726_457e-17);

/// `1 / √(2π)` as a pair, within 2^-108 of itself.
const FRAC_1_SQRT_2PI: Pair = Pair(0.398_942_280_401_432_7, -2.492_327_202_277_73e-17);

/// Where GELU turns from the series to the continued fraction: `|x| / √2`
/// at [`ERF_SPLIT`].
const GELU_SPLIT: f64 = 4.242_640_687_119_285;

/// `e^-x²/2 Σ x^2n / (2n + 1)!! / √(2π)` for `x²` exact as a pair, `x²` at
/// most 18: `erf(x / √2) / 2x`, every term positive, within some 2^-96 of
/// itself.
#[inline(always)]
fn gauss_ratio<const FMA: bool>(square: Pair) -> Pair {
    let half = Pair(0.5 * square.0, 0.5 * square.1);
    FRAC_1_SQRT_2PI
        .mul::<FMA>(exp_pair::<FMA>(half.neg()))
        .mul::<FMA>(erf_sum::<FMA>(square))
}

one_copy! {
    /// `gelu(x) = x Φ(x)` as a pair, settled. Below `3 √2` in size it is
    /// `x / 2 + x² R`, `R = e^-x²/2 Σ x^2n / (2n + 1)!! / √(2π)`, which below
    /// zero cancels, its bound grown by the ratio of the terms to the sum,
    /// at most 2^16.5; past it `x - x erfc(y) / 2` above zero, and below it
    /// `x erfc(y) / 2` as `p 2^n`, for `y = |x| / √2` a pair within 2^-106
    /// of itself, an error `erfc`'s fraction, near `1 / y`, keeps as small.
    /// From 9 it is `x`, `1 - Φ` below 2^-62, and from -38.6 a negative zero,
    /// `|x Φ(x)|` below 2^-1075. Below 2^-500 in size it is `x / 2`, and `x²
    /// / √(2π)` more, below 2^-1000 of it but on a halfway point the side
    /// it lies on, which the bound leaves to the whole numbers. A NaN and a
    /// zero are themselves.
    fn gelu_value = gelu_settled(x: f64) -> Option<f64>
}

/// See [`gelu_value`].
#[inline(always)]
fn gelu_settled<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x == 0.0 || x >= 9.0 {
        return Some(x);
    }
    if x <= -38.6 {
        return Some(-0.0);
    }
    let m = x.abs();
    if m < 2f64.powi(-500) {
        return settle_scaled(Pair(x * 2f64.powi(599), 0.0), -600, 2f64.powi(-100));
    }
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    let half_x = Pair(0.5 * x, 0.0);
    if m < GELU_SPLIT {
        let rise = square.mul::<FMA>(gauss_ratio::<FMA>(square));
        let value = half_x.add(rise);
        let ratio = (0.5 * m + rise.0) / value.0.abs();
        return settle(value, 2f64.powi(-93) * ratio);
    }
    let y = FRAC_1_SQRT_2.mul::<FMA>(Pair(m, 0.0));
    let half = Pair(0.5 * square.0, 0.5 * square.1);
    if x > 0.0 {
        let tail = FRAC_1_SQRT_PI
            .mul::<FMA>(exp_pair::<FMA>(half.neg()))
            .mul::<FMA>(erfc_fraction::<FMA>(y))
            .mul::<FMA>(half_x);
        return settle(Pair(x, 0.0).add(tail.neg()), 2f64.powi(-93));
    }
    let (p, n) = exp_split::<FMA>(half.neg());
    let tail = FRAC_1_SQRT_PI
        .mul::<FMA>(p)
        .mul::<FMA>(erfc_fraction::<FMA>(y))
        .mul::<FMA>(half_x);
    settle_scaled(tail, n, 2f64.powi(-93))
}

/// `√(2/π)` and `√(2/π) 0.044715` as pairs, within 2^-109.8 and 2^-110.2 of
/// themselves: GELU's tanh form's `u = L x + C x³`; and `3 C` the same way,
/// for its slope -- three times `C`'s first part does not hold in a float.
const TANH_LINEAR: Pair = Pair(0.797_884_560_802_865_4, -4.984_654_404_555_46e-17);
const TANH_CUBIC: Pair = Pair(0.035_677_408_136_300_125, -3.087_574_959_077_657_5e-19);
const TANH_CUBIC_3: Pair = Pair(0.107_032_224_408_900_37, 6.012_621_416_183_931e-18);

/// GELU's tanh form's `|u| = L m + C m³` for `m = |x|` and its square, exact
/// as a pair: both terms positive, within some 2^-104 of itself.
#[inline(always)]
fn tanh_gelu_argument<const FMA: bool>(m: f64, square: Pair) -> Pair {
    let cube = square.mul::<FMA>(Pair(m, 0.0));
    TANH_LINEAR
        .mul::<FMA>(Pair(m, 0.0))
        .add(TANH_CUBIC.mul::<FMA>(cube))
}

one_copy! {
    /// GELU's tanh form, `x / (1 + r)` above zero and `x r / (1 + r)` below
    /// it as `p 2^n`, for `r = e^-2|u|`: `2|u|`, at most 753.6, within 2^-94.6
    /// of itself, and so `r`. From 8 it is `x`, `r` below 2^-71, and from
    /// -21.6 a negative zero, its size below 2^-1075. Below 2^-500 in size it
    /// is `x / 2`, and `√(2/π) x² / 2` more, as [`gelu_value`] has it. A NaN
    /// and a zero are themselves.
    fn gelu_tanh_value = gelu_tanh_settled(x: f64) -> Option<f64>
}

/// See [`gelu_tanh_value`].
#[inline(always)]
fn gelu_tanh_settled<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x == 0.0 || x >= 8.0 {
        return Some(x);
    }
    if x <= -21.6 {
        return Some(-0.0);
    }
    let m = x.abs();
    if m < 2f64.powi(-500) {
        return settle_scaled(Pair(x * 2f64.powi(599), 0.0), -600, 2f64.powi(-100));
    }
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    let v = tanh_gelu_argument::<FMA>(m, square);
    let (p, n) = exp_split::<FMA>(Pair(-2.0 * v.0, -2.0 * v.1));
    let (one, f) = (Pair(1.0, 0.0), power_of_two(n));
    if x > 0.0 {
        let r = Pair(p.0 * f, p.1 * f);
        return settle(Pair(x, 0.0).div::<FMA>(one.add(r)), 2f64.powi(-92));
    }
    // Below 2^-199, `1 + r` is one within as much.
    let divisor = if n > -200 {
        one.add(Pair(p.0 * f, p.1 * f))
    } else {
        one
    };
    let value = Pair(x, 0.0).mul::<FMA>(p).div::<FMA>(divisor);
    settle_scaled(value, n, 2f64.powi(-92))
}

/// `w = 2^k (1 + u)` for a positive `w`, `u` from zero to under one.
fn split_log(w: &Wide, l: usize) -> (i64, Wide) {
    let k = w.top() - 1;
    let mut m = w.clone();
    m.e -= k;
    (k, m.plus(&Wide::of(1.0), true, l + 1))
}

/// `([part, factor, 1, 1], power)` for each part of a number's ends.
fn times(parts: &[(f64, i32)], factor: f64) -> Vec<([f64; 4], i32)> {
    (parts.iter())
        .map(|&(part, power)| ([part, factor, 1.0, 1.0], power))
        .collect()
}

/// `factor u^2` for the parts of `u`, each product of two parts exact.
fn squared(parts: &[(f64, i32)], factor: f64) -> Vec<([f64; 4], i32)> {
    let mut terms = Vec::with_capacity(parts.len() * parts.len());
    for &(a, p) in parts {
        for &(b, q) in parts {
            terms.push(([a, b, factor, 1.0], p + q));
        }
    }
    terms
}

/// A total over a divisor rounded to the float64 nearest it.
fn nearest_f64(numerator: Total, divisor: Total) -> f64 {
    numerator.quotient::<f64>(divisor)
}

/// A total over a divisor rounded to the float32 nearest it, widened.
fn nearest_f32(numerator: Total, divisor: Total) -> f64 {
    f64::from(numerator.quotient::<f32>(divisor))
}

/// The sum of exact products `numerator` over that of `divisor`, rounded by
/// `round`; a numerator of exactly zero is `+0`.
fn ratio(numerator: &[([f64; 4], i32)], divisor: &[([f64; 4], i32)], round: Quotient) -> f64 {
    let numerator = Total::of_scaled(numerator);
    if numerator.positive == numerator.negative {
        return 0.0;
    }
    round(numerator, Total::of_scaled(divisor))
}

/// `kind` of `x` in whole numbers. Each but `softplus`, `logsigmoid` and the
/// logarithms is a quotient that moves one way with `u = e^-|x|`, or
/// `e^-2|x|` for `tanh` and `tanhshrink`, and is taken exactly at both ends
/// of what `u` to as many limbs as it takes may lack, the exact value lying
/// between them; those add a logarithm to an exact part, at both ends of
/// what it may lack. Past 2980, where `u` is below 2^-4299, 2^-4300 stands
/// in for it, which moves the value the same way; and so it does for what
/// `softplus`, `logsigmoid` and the GELUs lack that far out of the float they
/// come to. `x` is not zero, and finite but for `elu`'s.
#[cold]
#[inline(never)]
fn exact(x: f64, kind: Activation, round: Quotient) -> f64 {
    let m = x.abs();
    let one = ([1.0, 1.0, 1.0, 1.0], 0);
    // An odd function's sign, put on what is rounded and not on the rounded:
    // two ends either side of zero are two answers.
    let side = 1f64.copysign(x);
    let over = |numerator: &[([f64; 4], i32)], divisor: &[([f64; 4], i32)]| -> f64 {
        ratio(numerator, divisor, round)
    };
    let over_one_plus = |numerator: Vec<([f64; 4], i32)>, parts: &[(f64, i32)]| -> f64 {
        let mut divisor = times(parts, 1.0);
        divisor.push(one);
        over(&numerator, &divisor)
    };
    let of_u = |y: f64, at: &Ends<'_>| -> f64 {
        if y > 2980.0 {
            return at(&[(1.0, -4300)]);
        }
        settled(&|l| exp_wide((y, 0.0), l), at)
    };
    // `limit`, moved to `side` by less than any halfway point lies from it.
    let beside = |limit: f64, side: f64| {
        let parts = [([limit, 1.0, 1.0, 1.0], 0), ([side, 1.0, 1.0, 1.0], -4300)];
        ratio(&parts, &[one], round)
    };
    match kind {
        Activation::Sigmoid => of_u(m, &|parts| {
            let numerator = if x < 0.0 {
                times(parts, 1.0)
            } else {
                vec![one]
            };
            over_one_plus(numerator, parts)
        }),
        Activation::Tanh => of_u(2.0 * m, &|parts| {
            let mut numerator = times(parts, -side);
            numerator.push(([side, 1.0, 1.0, 1.0], 0));
            over_one_plus(numerator, parts)
        }),
        Activation::Silu => of_u(m, &|parts| {
            let numerator = if x < 0.0 {
                times(parts, x)
            } else {
                vec![([x, 1.0, 1.0, 1.0], 0)]
            };
            over_one_plus(numerator, parts)
        }),
        Activation::Softplus { beta, threshold } => {
            // `max(s, 0) + log1p(e^-|s|)` over `β`, `s = β x` exactly, and
            // past the threshold `x` itself.
            let s = beta * x;
            if s > threshold {
                return beside(x, 0.0);
            }
            if s.abs() > 2980.0 {
                return beside(x.max(0.0), 1.0);
            }
            let rising = if s > 0.0 {
                vec![([beta, x, 1.0, 1.0], 0)]
            } else {
                Vec::new()
            };
            let y = Wide::of(beta.abs()).times(&Wide::of(m), 3);
            let wides = |l: usize, put: &mut Put<'_>| {
                let tail = log1p_wide(&exp_neg(&y, l), l);
                put(&tail, &[(1.0, 0)], &[(1.0, 0)]);
            };
            settled_total(&rising, (&[], &[]), &wides, beta, round)
        }
        Activation::LogSigmoid if m > 2980.0 => beside(x.min(0.0), -1.0),
        Activation::LogSigmoid => {
            let falling = if x < 0.0 {
                vec![([x, 1.0, 1.0, 1.0], 0)]
            } else {
                Vec::new()
            };
            let wides = |l: usize, put: &mut Put<'_>| {
                put(
                    &log1p_wide(&exp_wide((m, 0.0), l), l),
                    &[(-1.0, 0)],
                    &[(1.0, 0)],
                );
            };
            settled_total(&falling, (&[], &[]), &wides, 1.0, round)
        }
        Activation::Elu { alpha, scale } => {
            if x > 0.0 {
                let terms = [([scale.0, x, 1.0, 1.0], 0), ([scale.1, x, 1.0, 1.0], 0)];
                return ratio(&terms, &[one], round);
            }
            // `k (u - 1)`, each product of the constants' parts and `u`'s
            // exact, and at `-inf` `-k`.
            let k = [
                (scale.0, alpha.0),
                (scale.0, alpha.1),
                (scale.1, alpha.0),
                (scale.1, alpha.1),
            ];
            let minus_k: Vec<_> = (k.iter()).map(|&(s, a)| ([-s, a, 1.0, 1.0], 0)).collect();
            if x == f64::NEG_INFINITY {
                return ratio(&minus_k, &[one], round);
            }
            of_u(m, &|parts| {
                let mut terms = minus_k.clone();
                for &(s, a) in &k {
                    terms.extend(
                        parts
                            .iter()
                            .map(|&(part, power)| ([s, a, part, 1.0], power)),
                    );
                }
                ratio(&terms, &[one], round)
            })
        }
        Activation::Mish => of_u(m, &|parts| {
            let (numerator, divisor) = if x > 0.0 {
                // `x (1 + 2u) / (1 + 2u + 2u^2)`
                let mut numerator = times(parts, 2.0 * x);
                numerator.push(([x, 1.0, 1.0, 1.0], 0));
                let mut divisor = times(parts, 2.0);
                divisor.extend(squared(parts, 2.0));
                divisor.push(one);
                (numerator, divisor)
            } else {
                // `x (u^2 + 2u) / (u^2 + 2u + 2)`
                let mut numerator = squared(parts, x);
                numerator.extend(times(parts, 2.0 * x));
                let mut divisor = squared(parts, 1.0);
                divisor.extend(times(parts, 2.0));
                divisor.push(([2.0, 1.0, 1.0, 1.0], 0));
                (numerator, divisor)
            };
            over(&numerator, &divisor)
        }),
        Activation::Tanhshrink => of_u(2.0 * m, &|parts| {
            // `(|x| - 1 + v (|x| + 1)) / (1 + v)`, rising with `v`, and with
            // the sign of `x`.
            let mut numerator = times(parts, x);
            numerator.extend(times(parts, side));
            numerator.push(([x, 1.0, 1.0, 1.0], 0));
            numerator.push(([-side, 1.0, 1.0, 1.0], 0));
            over_one_plus(numerator, parts)
        }),
        // `u`, and `1 / u` for a positive `x`.
        Activation::Exp if x < 0.0 => of_u(m, &|parts| ratio(&times(parts, 1.0), &[one], round)),
        Activation::Exp => of_u(m, &|parts| over(&[one], &times(parts, 1.0))),
        Activation::Expm1 => of_u(m, &|parts| {
            if x < 0.0 {
                // `u - 1`
                let mut terms = times(parts, 1.0);
                terms.push(([-1.0, 1.0, 1.0, 1.0], 0));
                ratio(&terms, &[one], round)
            } else {
                // `(1 - u) / u`
                let mut numerator = times(parts, -1.0);
                numerator.push(one);
                over(&numerator, &times(parts, 1.0))
            }
        }),
        Activation::Ln | Activation::Log2 | Activation::Log10 => {
            exact_log(&|_| Wide::of(x), kind, round)
        }
        Activation::Ln1p => exact_ln1p(x, round),
        Activation::Exp2 => exact_exp2(x, round),
        // `(1 - u^2) / 2u` with the sign of `x`, and `(1 + u^2) / 2u`,
        // falling with `u`.
        Activation::Sinh | Activation::Cosh => of_u(m, &|parts| {
            let (first, second) = if kind == Activation::Sinh {
                (side, -side)
            } else {
                (1.0, 1.0)
            };
            let mut numerator = squared(parts, second);
            numerator.push(([first, 1.0, 1.0, 1.0], 0));
            over(&numerator, &times(parts, 2.0))
        }),
        Activation::Asinh | Activation::Acosh => {
            exact_inverse_hyperbolic(m, kind, round).copysign(x)
        }
        Activation::Atanh => exact_atanh(m, round).copysign(x),
        // `erf(x)` as `±erf(m)`, and `erfc(x)` as `1 ∓ erf(m)`, as wide as
        // the cancellation takes.
        Activation::Erf | Activation::Erfc => {
            let (factor, ones): (f64, &[([f64; 4], i32)]) = if kind == Activation::Erf {
                (1f64.copysign(x), &[])
            } else {
                (-(1f64.copysign(x)), &[one])
            };
            let wides = |l: usize, put: &mut Put<'_>| {
                put(&erf_wide(m, l), &[(factor, 0)], &[(1.0, 0)]);
            };
            settled_total(ones, (&[], &[]), &wides, 1.0, round)
        }
        // `x` less `x Φ(-x)`, or `x Φ(x)` below zero, under 2^-1150 of it.
        Activation::Gelu | Activation::GeluTanh if m > 40.0 => beside(x.max(0.0), -1.0),
        // `x / 2 + x² R`, as wide as the cancellation below zero takes; `x²`
        // exactly, of `x` taken 2^600 up below 2^-500, where it would leave
        // the range.
        Activation::Gelu => {
            let (scaled, power) = if m < 2f64.powi(-500) {
                (m * 2f64.powi(600), -1200)
            } else {
                (m, 0)
            };
            let (square, rest) = (
                scaled * scaled,
                error_of::<false>(scaled, scaled, scaled * scaled),
            );
            let wides = |l: usize, put: &mut Put<'_>| {
                put(
                    &gauss_ratio_wide(m, false, l),
                    &[(square, power), (rest, power)],
                    &[(2.0 * square, power)],
                );
            };
            settled_total(&[([x, 0.5, 1.0, 1.0], 0)], (&[], &[]), &wides, 1.0, round)
        }
        // `x / (1 + r)` and `x r / (1 + r)` for `r = e^-2|u|`, `2|u|` to as
        // many limbs as it takes.
        Activation::GeluTanh => settled(
            &|l| exp_neg(&tanh_gelu_twice_wide(m, l), l),
            &|parts: &[(f64, i32)]| {
                let numerator = if x < 0.0 {
                    times(parts, x)
                } else {
                    vec![([x, 1.0, 1.0, 1.0], 0)]
                };
                over_one_plus(numerator, parts)
            },
        ),
        // `sin`, `cos` and `tan` in whole numbers, as wide as the reduction
        // and the rounding take.
        Activation::Sin | Activation::Cos | Activation::Tan => {
            let wides = |l: usize, put: &mut Put<'_>| {
                let ((sine, sine_below), (cosine, cosine_below)) = trig_wide(x, l + 1);
                let (value, below) = match kind {
                    Activation::Sin => (sine, sine_below),
                    Activation::Cos => (cosine, cosine_below),
                    _ => {
                        let inverse = inverse_wide(&cosine, 1.0 / x.cos().abs(), l + 1);
                        (sine.times(&inverse, l), sine_below != cosine_below)
                    }
                };
                put(&value, &[(if below { -1.0 } else { 1.0 }, 0)], &[(1.0, 0)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        // `q π/2 + s W` in whole numbers, `atan`'s and `asin`'s with the sign
        // of `x`.
        Activation::Atan | Activation::Asin | Activation::Acos => {
            let sign = if kind != Activation::Acos && x < 0.0 {
                -1.0
            } else {
                1.0
            };
            let wides = |l: usize, put: &mut Put<'_>| {
                let (q, s, arc) = arc_wide(x, kind, l + 1);
                let mut half_pi = pi_wide(l + 1);
                half_pi.e -= 1;
                put(&half_pi, &[(sign * q, 0)], &[(q, 0)]);
                put(&arc, &[(sign * s, 0)], &[(1.0, 0)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        // The float nearest the root, moved towards it by far less than any
        // gap: the root lies within half an ulp of it, on that side of every
        // halfway point a narrower float has but the float itself.
        Activation::Cbrt => {
            let (y, below) = cbrt_bracket(m);
            let side = match below {
                Some(true) => -1.0,
                Some(false) => 1.0,
                None => 0.0,
            };
            let place = ((y.to_bits() >> 52) as i32) - 1023;
            let sign = 1f64.copysign(x);
            over(
                &[
                    ([sign * y, 1.0, 1.0, 1.0], 0),
                    ([sign * side, 1.0, 1.0, 1.0], place - 200),
                ],
                &[one],
            )
        }
        Activation::Logit => exact_logit(x, round),
        Activation::Sinc => exact_sinc(x, round),
        Activation::Erfinv => exact_erfinv(x, round),
        Activation::I0 => exact_bessel(x, 0, false, round),
        Activation::I1 => exact_bessel(x, 1, false, round),
        Activation::I0e => exact_bessel(x, 0, true, round),
        Activation::I1e => exact_bessel(x, 1, true, round),
        Activation::Erfcx => exact_erfcx(x, round),
        Activation::Lgamma => exact_gamma(x, 1.0, Gamma::Log, round),
        Activation::Digamma => exact_gamma(x, 1.0, Gamma::Psi, round),
        Activation::Polygamma { order } => exact_polygamma(order, x, 1.0, round),
        Activation::Celu { alpha } => exact_celu(x, alpha, None, round),
    }
}

/// Twice GELU's tanh form's `|u|`, `2 √(2/π) (m + 0.044715 m³)` for `m =
/// |x|`, in floats, within a few ulps.
fn tanh_gelu_twice(m: f64) -> f64 {
    2.0 * (TANH_LINEAR.0 * m + TANH_CUBIC.0 * (m * m * m))
}

/// [`tanh_gelu_twice`] to `l` limbs: `4 / √(2π)` from π's, and `0.044715`
/// the quotient of whole numbers it is, within a relative 2^-(64 l - 8).
fn tanh_gelu_twice_wide(m: f64, l: usize) -> Wide {
    let x = Wide::of(m);
    let cube = x.times(&x, l + 1).times(&x, l + 1);
    let cubic = cube.times(&Wide::of(44715.0), l + 1).over(1_000_000, l + 1);
    let mut two_pi = pi_wide(l + 1);
    two_pi.e += 1;
    let mut root = inverse_sqrt_wide(&two_pi, FRAC_1_SQRT_2PI.0, l + 1);
    root.e += 2;
    root.times(&x.plus(&cubic, false, l + 1), l)
}

/// `e^-m²/2 Σ m^2n / (2n + 1)!! / √(2π)`, GELU's `R`, for an `m` above zero
/// to `l` limbs -- with `slope`, `e^-m²/2 (Σ + 1) / √(2π)`, its slope's --
/// within a relative 2^-(64 l - 90) of itself for `m` up to 54, as
/// [`erf_wide`].
fn gauss_ratio_wide(m: f64, slope: bool, l: usize) -> Wide {
    let square = Wide::of(m).times(&Wide::of(m), l + 1);
    let mut half = square.clone();
    half.e -= 1;
    let mut sum = gauss_sum_wide(&square, m * m, l);
    if slope {
        sum = sum.plus(&Wide::of(1.0), false, l);
    }
    let mut two_pi = pi_wide(l + 1);
    two_pi.e += 1;
    exp_neg(&half, l)
        .times(&sum, l)
        .times(&inverse_sqrt_wide(&two_pi, FRAC_1_SQRT_2PI.0, l), l)
}

/// `erf(m)` for an `m` above zero to `l` limbs, `2/√π m e^-m² Σ (2m²)^n /
/// (2n + 1)!!`: within a relative 2^-(64 l - 90) of itself for `m` up to
/// 27.4, after some 3000 roundings each below 2^-64(l - 1) of its result,
/// and the exponential's and the constant's.
fn erf_wide(m: f64, l: usize) -> Wide {
    erf_wide_at(&Wide::of(m), m, l)
}

/// [`erf_wide`] of a number `m` that need not be a float, near the float
/// `near`, which places where the series may stop: a halfway point between
/// two floats, for `erfinv`.
fn erf_wide_at(m: &Wide, near: f64, l: usize) -> Wide {
    let square = m.times(m, l + 1);
    let mut twice = square.clone();
    twice.e += 1;
    let mut value = exp_neg(&square, l)
        .times(&gauss_sum_wide(&twice, 2.0 * near * near, l), l)
        .times(m, l)
        .times(&inverse_sqrt_wide(&pi_wide(l + 1), FRAC_1_SQRT_PI.0, l), l);
    value.e += 1;
    value
}

/// `log(w)` in whole numbers for `w = m + sqrt(m^2 + 1)`, `asinh(m)`, or
/// `m + sqrt(m^2 - 1)`, `acosh(m)`: the root from its square, exact, to as
/// many limbs as it takes, `w = 2^k (1 + u)` at each, and `k log 2 +
/// log1p(u)`; what `w` may lack, a relative 2^-(64 l - 66), is that much of
/// the logarithm, beside the rest's own. See [`settled_total`].
fn exact_inverse_hyperbolic(m: f64, kind: Activation, round: Quotient) -> f64 {
    let one = if kind == Activation::Asinh { 1.0 } else { -1.0 };
    let square = Total::of_scaled(&[([m, m, 1.0, 1.0], 0), ([one, 1.0, 1.0, 1.0], 0)]);
    let wides = |l: usize, put: &mut Put<'_>| {
        let (_, limbs, least) = square.clone().difference();
        let whole = Wide::cut(&limbs, i64::from(least), l + 1);
        let root = whole.times(&inverse_root(&square, l), l);
        let (k, u) = split_log(&Wide::of(m).plus(&root, false, l), l);
        put(&log_2_wide(l), &[(k as f64, 0)], &[((k as f64).abs(), 0)]);
        put(&log1p_wide(&u, l), &[(1.0, 0)], &[(1.0, 0)]);
        put(&Wide::of(1.0), &[], &[(1.0, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `atanh(m)` in whole numbers, `(log(1 + m) - log(1 - m)) / 2`, both
/// arguments exact as pairs. See [`exact_log`].
fn exact_atanh(m: f64, round: Quotient) -> f64 {
    let ends = [two_sum(1.0, m), two_sum(1.0, -m)];
    let wides = |l: usize, put: &mut Put<'_>| {
        let split = ends.map(|(sum, rest)| split_log(&Wide::pair(Pair(sum, rest), 0, l + 1), l));
        let k = (split[0].0 - split[1].0) as f64;
        put(&log_2_wide(l), &[(0.5 * k, 0)], &[(0.5 * k.abs(), 0)]);
        put(&log1p_wide(&split[0].1, l), &[(0.5, 0)], &[(0.5, 0)]);
        put(&log1p_wide(&split[1].1, l), &[(-0.5, 0)], &[(0.5, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `log(w)`, `log2(w)` or `log10(w)` in whole numbers for a positive `w`,
/// `w(l)` to `l` limbs: `k log 2 + log1p(u)` for `w = 2^k (1 + u)`, `log1p(u)`
/// to as many limbs as it takes, and for the others over `log 2` or `log 10`,
/// their reciprocals by Newton's iteration and the products' errors twice
/// the parts'. See [`settled_total`].
fn exact_log(w: &dyn Fn(usize) -> Wide, kind: Activation, round: Quotient) -> f64 {
    let (k, _) = split_log(&w(3), 3);
    let k = k as f64;
    match kind {
        Activation::Log2 => {
            // `k + log1p(u) / log 2`
            let wides = |l: usize, put: &mut Put<'_>| {
                let (_, u) = split_log(&w(l), l);
                let inverse = inverse_wide(&log_2_wide(l), LOG2_E.0, l);
                put(
                    &log1p_wide(&u, l).times(&inverse, l),
                    &[(1.0, 0)],
                    &[(4.0, 0)],
                );
            };
            settled_total(&[([k, 1.0, 1.0, 1.0], 0)], (&[], &[]), &wides, 1.0, round)
        }
        Activation::Log10 => {
            // `k log 2 / log 10 + log1p(u) / log 10`, `log 10 = 3 log 2 +
            // log1p(1/4)`.
            let wides = |l: usize, put: &mut Put<'_>| {
                let (_, u) = split_log(&w(l), l);
                let ln10 = (log_2_wide(l).times(&Wide::of(3.0), l)).plus(
                    &log1p_wide(&Wide::of(0.25), l),
                    false,
                    l,
                );
                let inverse = inverse_wide(&ln10, LOG10_E.0, l);
                put(
                    &log_2_wide(l).times(&inverse, l),
                    &[(k, 0)],
                    &[(4.0 * k.abs(), 0)],
                );
                put(
                    &log1p_wide(&u, l).times(&inverse, l),
                    &[(1.0, 0)],
                    &[(4.0, 0)],
                );
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        _ => {
            let wides = |l: usize, put: &mut Put<'_>| {
                let (_, u) = split_log(&w(l), l);
                put(&log1p_wide(&u, l), &[(1.0, 0)], &[(1.0, 0)]);
            };
            let multiple = [([k, 1.0, 1.0, 1.0], 0)];
            let size = [([k.abs(), 1.0, 1.0, 1.0], 0)];
            settled_total(&[], (&multiple, &size), &wides, 1.0, round)
        }
    }
}

/// `log(1 + x)` in whole numbers for an `x` above -1: `log1p(x)` itself to
/// one, `-2 atanh(|x| / (2 - |x|))` from -1/2 to zero, where `1 + x` would
/// cancel what `x` holds, and otherwise the logarithm of `1 + x`, exact as a
/// pair.
fn exact_ln1p(x: f64, round: Quotient) -> f64 {
    if (0.0..=1.0).contains(&x) {
        let wides = |l: usize, put: &mut Put<'_>| {
            put(&log1p_wide(&Wide::of(x), l), &[(1.0, 0)], &[(1.0, 0)]);
        };
        return settled_total(&[], (&[], &[]), &wides, 1.0, round);
    }
    if x > -0.5 && x < 0.0 {
        let wides = |l: usize, put: &mut Put<'_>| {
            let m = Wide::of(-x);
            let divisor = Wide::of(2.0).plus(&m, true, l);
            let z = m.times(&inverse_wide(&divisor, 1.0 / (2.0 + x), l), l);
            put(&atanh_twice(&z, l), &[(-1.0, 0)], &[(4.0, 0)]);
        };
        return settled_total(&[], (&[], &[]), &wides, 1.0, round);
    }
    let (sum, rest) = two_sum(1.0, x);
    exact_log(
        &|l| Wide::pair(Pair(sum, rest), 0, l),
        Activation::Ln,
        round,
    )
}

/// `2^x` in whole numbers: for a whole `x` the power itself, which no bound
/// around it settles where it is a halfway point (`2^-150`, half the least
/// float32 subnormal); otherwise `2^(n + 1) e^-y` for `n` the whole part of
/// `x` and `y = (n + 1 - x) log 2`, `x - n` exact, which moves the value one
/// way. See [`settled`].
fn exact_exp2(x: f64, round: Quotient) -> f64 {
    let n = x.trunc();
    let one = ([1.0, 1.0, 1.0, 1.0], 0);
    if x == n {
        return ratio(&[([1.0, 1.0, 1.0, 1.0], n as i32)], &[one], round);
    }
    let f = x - n;
    let power = n as i32 + 1;
    settled(
        &|l| {
            let rest = Wide::of(1.0).plus(&Wide::of(f.abs()), f > 0.0, l + 2);
            exp_neg(&rest.times(&log_2_wide(l + 1), l + 1), l)
        },
        &|parts| {
            let terms: Vec<_> = (parts.iter())
                .map(|&(part, at)| ([part, 1.0, 1.0, 1.0], at + power))
                .collect();
            ratio(&terms, &[one], round)
        },
    )
}

/// `g f'(x)` for each value and its incoming gradient, `f` the activation
/// `kind`: each the float64 nearest the exact product, across the pool.
pub(crate) fn activation_slopes(input: &[f64], grad: &[f64], kind: Activation) -> Vec<f64> {
    debug_assert_eq!(input.len(), grad.len());
    let fill = |out: &mut [MaybeUninit<f64>]| {
        crate::ops::map::par_out_chunks(out, 1 << 11, &|start, part| {
            let range = start..start + part.len();
            let (input, grad) = (&input[range.clone()], &grad[range]);
            #[cfg(target_arch = "x86_64")]
            if super::fused() {
                // SAFETY: avx2 and fma were detected on this CPU.
                return unsafe { slopes_fma(input, grad, part, kind) };
            }
            slopes::<{ cfg!(target_arch = "aarch64") }>(input, grad, part, kind)
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(input.len(), fill) }
}

/// [`slopes`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn slopes_fma(input: &[f64], grad: &[f64], out: &mut [MaybeUninit<f64>], kind: Activation) {
    slopes::<true>(input, grad, out, kind)
}

/// Each `g f'(x)` into `out`: from its pair where the bound settles it, and
/// in whole numbers where it does not. An infinite `x` takes the slope's
/// limit, and an infinite `g` the slope's sign, or NaN against a slope of
/// exactly zero.
#[inline(always)]
fn slopes<const FMA: bool>(
    input: &[f64],
    grad: &[f64],
    out: &mut [MaybeUninit<f64>],
    kind: Activation,
) {
    for ((slot, &x), &g) in out.iter_mut().zip(input).zip(grad) {
        let value = if x.is_nan() || g.is_nan() {
            x + g
        } else if g.is_infinite() {
            // The slope's sign, which its rounding keeps, or its limit at an
            // infinite `x`, where `g` times a limit of zero is NaN.
            let slope = slope_at::<FMA>(x, 1.0, kind);
            if x.is_infinite() {
                g * slope
            } else if slope_is_zero(x, kind) {
                f64::NAN
            } else {
                g * slope.signum()
            }
        } else {
            slope_at::<FMA>(x, g, kind)
        };
        slot.write(value);
    }
}

/// Whether `f'(x)` is exactly zero: `tanhshrink`'s and `cosh`'s at zero, and
/// `elu`'s at and below zero for a zero `k`. Every other slope of a float `x`
/// is not zero, though it may round to one.
fn slope_is_zero(x: f64, kind: Activation) -> bool {
    match kind {
        Activation::Tanhshrink
        | Activation::Cosh
        | Activation::Cos
        | Activation::Sinc
        | Activation::I0
        | Activation::I0e => x == 0.0,
        Activation::Elu { alpha, scale } => {
            if x > 0.0 {
                scale.0 == 0.0
            } else {
                scale.0 * alpha.0 == 0.0 && (scale.0 == 0.0 || alpha.0 == 0.0)
            }
        }
        _ => false,
    }
}

/// `g f'(x)` for a finite `g` and an `x` that is not NaN.
#[inline(always)]
fn slope_at<const FMA: bool>(x: f64, g: f64, kind: Activation) -> f64 {
    let settled = match kind {
        Activation::Sigmoid => sigmoid_slope::<FMA>(x, g),
        Activation::Tanh => tanh_slope::<FMA>(x, g),
        Activation::Silu => silu_slope::<FMA>(x, g),
        Activation::Softplus { beta, threshold } => softplus_slope::<FMA>(x, g, beta, threshold),
        Activation::LogSigmoid => log_sigmoid_slope::<FMA>(x, g),
        Activation::Elu { alpha, scale } => elu_slope::<FMA>(x, g, alpha, scale),
        Activation::Mish => mish_slope::<FMA>(x, g),
        Activation::Tanhshrink => tanhshrink_slope::<FMA>(x, g),
        Activation::Exp | Activation::Expm1 => exp_slope::<FMA>(x, g),
        // `g / x`, one division, rounded once.
        Activation::Ln => Some(g / x),
        Activation::Ln1p => ln1p_slope::<FMA>(x, g),
        Activation::Log2 | Activation::Log10 => log_base_slope::<FMA>(x, g, kind),
        Activation::Exp2 => exp2_slope::<FMA>(x, g),
        Activation::Sinh | Activation::Cosh => hyperbolic_slope::<FMA>(x, g, kind),
        Activation::Asinh | Activation::Acosh => root_slope::<FMA>(x, g, kind),
        Activation::Atanh => atanh_slope::<FMA>(x, g),
        Activation::Erf => erf_slope::<FMA>(x, g),
        Activation::Erfc => erf_slope::<FMA>(x, -g),
        Activation::Gelu => gelu_slope::<FMA>(x, g),
        Activation::GeluTanh => gelu_tanh_slope::<FMA>(x, g),
        Activation::Sin | Activation::Cos | Activation::Tan => trig_slope::<FMA>(x, g, kind),
        Activation::Atan | Activation::Asin | Activation::Acos => arc_slope::<FMA>(x, g, kind),
        Activation::Cbrt => cbrt_slope::<FMA>(x, g),
        Activation::Logit => logit_slope::<FMA>(x, g),
        Activation::Sinc => sinc_slope::<FMA>(x, g),
        Activation::Erfinv => erfinv_slope::<FMA>(x, g),
        Activation::I0 => bessel_slope::<FMA>(x, g, 0, false),
        Activation::I1 => bessel_slope::<FMA>(x, g, 1, false),
        Activation::I0e => bessel_slope::<FMA>(x, g, 0, true),
        Activation::I1e => bessel_slope::<FMA>(x, g, 1, true),
        Activation::Erfcx => erfcx_slope::<FMA>(x, g),
        Activation::Lgamma => lgamma_slope::<FMA>(x, g),
        Activation::Digamma => digamma_slope::<FMA>(x, g),
        Activation::Polygamma { order } => polygamma_slope::<FMA>(order, x, g),
        Activation::Celu { alpha } => celu_slope::<FMA>(x, g, alpha),
    };
    settled.unwrap_or_else(|| {
        if g == 0.0 {
            // A finite slope here: a zero with the signs of `g` and of the
            // slope, which whole numbers keep where it rounds to zero.
            return g * exact_slope(x, 1.0, kind, nearest_f64).signum();
        }
        exact_slope(x, g, kind, nearest_f64)
    })
}

/// `g p`, settled, for a pair `p` within a relative `share` of the slope, as
/// [`times_scaled`].
#[inline(always)]
fn times_settled<const FMA: bool>(p: Pair, g: f64, share: f64) -> Option<f64> {
    times_scaled::<FMA>(p, 0, g, share)
}

/// `g` times a slope of about `2^size`, with the slope's `sign`, where the
/// product lies far outside float64's range: its infinity or its zero, of
/// the product's sign, a zero for a zero `g`. None between, for the whole
/// numbers -- which, given `e^x` of an `x` near the float64 maximum, took some
/// 10 µs to say so.
#[inline(always)]
fn far_product(g: f64, size: f64, sign: f64) -> Option<f64> {
    // Of a zero `g` minus infinity, whatever the slope's.
    let size = g.abs().log2() + size.min(f64::MAX);
    if size > 1030.0 {
        Some(g.signum() * sign * f64::INFINITY)
    } else if size < -1080.0 {
        Some(g * sign * 0.0)
    } else {
        None
    }
}

/// `g c e^-y` for `y` past [`TAIL`], where the slope is `c e^-y` within
/// `3 e^-y` of itself, settled as [`times_scaled`]; past 1000, where `e^-y`
/// is below 2^-1442, by [`far_product`].
#[inline(always)]
fn far_slope<const FMA: bool>(y: f64, c: Pair, g: f64) -> Option<f64> {
    if y > 1000.0 {
        return far_product(g, c.0.abs().log2() - y * LOG2_E.0, c.0.signum());
    }
    let (p, n) = exp_split::<FMA>(Pair(-y, 0.0));
    times_scaled::<FMA>(p.mul::<FMA>(c), n, g, 2f64.powi(-94))
}

/// glu's gradient in its gate: `g a σ'(b)` for each gate value `b`, its
/// incoming gradient `g` and the value `a` it gates, each the float64
/// nearest the exact product.
pub(crate) fn gate_slopes(gate: &[f64], grad: &[f64], other: &[f64]) -> Vec<f64> {
    debug_assert!(gate.len() == grad.len() && grad.len() == other.len());
    let fill = |out: &mut [MaybeUninit<f64>]| {
        crate::ops::map::par_out_chunks(out, 1 << 11, &|start, part| {
            let range = start..start + part.len();
            let (b, g, a) = (&gate[range.clone()], &grad[range.clone()], &other[range]);
            #[cfg(target_arch = "x86_64")]
            if super::fused() {
                // SAFETY: avx2 and fma were detected on this CPU.
                return unsafe { gate_slopes_fma(b, g, a, part) };
            }
            gate_slopes_in::<{ cfg!(target_arch = "aarch64") }>(b, g, a, part)
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(gate.len(), fill) }
}

/// [`gate_slopes_in`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn gate_slopes_fma(b: &[f64], g: &[f64], a: &[f64], out: &mut [MaybeUninit<f64>]) {
    gate_slopes_in::<true>(b, g, a, out)
}

#[inline(always)]
fn gate_slopes_in<const FMA: bool>(b: &[f64], g: &[f64], a: &[f64], out: &mut [MaybeUninit<f64>]) {
    for (((slot, &b), &g), &a) in out.iter_mut().zip(b).zip(g).zip(a) {
        slot.write(gate_slope::<FMA>(b, g, a));
    }
}

/// `g a σ'(b)`: `g a` as the pair `h (1 + l / h)` of its exact parts, the
/// second within 2^-106 of `l / h`, through `σ'` as [`sigmoid_slope`] takes a
/// lone `g`; and in whole numbers, all three factors exact, where that does
/// not settle, or where `h` lies outside 2^±900 and `l` might not be exact.
/// An infinite `b` has a slope of exactly zero, and an infinite `g` or `a`
/// beside a finite `b` the product's infinity.
#[inline(always)]
fn gate_slope<const FMA: bool>(b: f64, g: f64, a: f64) -> f64 {
    let h = g * a;
    if b.is_nan() || h.is_nan() {
        return b + h;
    }
    if b.is_infinite() {
        return g * 0.0 * a;
    }
    if h == 0.0 || g.is_infinite() || a.is_infinite() {
        // A zero `g a`, or one below 2^-1075 whose product with a slope of
        // at most a quarter rounds to its zero; or an infinite one.
        return h;
    }
    if !(h.abs() > 2f64.powi(-900) && h.abs() < 2f64.powi(900)) {
        return exact_gate_slope(b, g, a);
    }
    let c = Pair(1.0, error_of::<FMA>(g, a, h) / h);
    let settled = if b.abs() > TAIL {
        far_slope::<FMA>(b.abs(), c, h)
    } else {
        let u = decay::<FMA>(b);
        let d = Pair(1.0, 0.0).add(u);
        let slope = u.div::<FMA>(d.mul::<FMA>(d));
        times_settled::<FMA>(slope.mul::<FMA>(c), h, 2f64.powi(-93))
    };
    settled.unwrap_or_else(|| exact_gate_slope(b, g, a))
}

/// `g a σ'(b)` in whole numbers: `g a u / (1 + u)^2` for `u = e^-|b|`.
#[cold]
#[inline(never)]
fn exact_gate_slope(b: f64, g: f64, a: f64) -> f64 {
    let m = b.abs();
    let at_m = |l: usize| exp_wide((m, 0.0), l);
    let c = |p: f64, q: f64| vec![[p, q, 1.0]];
    let one_plus_squared = vec![c(1.0, 1.0), c(2.0, 1.0), c(1.0, 1.0)];
    enclosed(m, &at_m, &[vec![], c(g, a)], &one_plus_squared, nearest_f64)
}

/// `σ'(x) = u / (1 + u)^2`.
#[inline(always)]
fn sigmoid_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_infinite() {
        return Some(g * 0.0);
    }
    if x.abs() > TAIL {
        return far_slope::<FMA>(x.abs(), Pair(1.0, 0.0), g);
    }
    let u = decay::<FMA>(x);
    let d = Pair(1.0, 0.0).add(u);
    times_settled::<FMA>(u.div::<FMA>(d.mul::<FMA>(d)), g, 2f64.powi(-94))
}

/// `tanh'(x) = 4v / (1 + v)^2` for `v = e^-2|x|`.
#[inline(always)]
fn tanh_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_infinite() {
        return Some(g * 0.0);
    }
    if 2.0 * x.abs() > TAIL {
        return far_slope::<FMA>(2.0 * x.abs(), Pair(4.0, 0.0), g);
    }
    let v = exp_pair::<FMA>(Pair(-2.0 * x.abs(), 0.0));
    let d = Pair(1.0, 0.0).add(v);
    let slope = Pair(4.0 * v.0, 4.0 * v.1).div::<FMA>(d.mul::<FMA>(d));
    times_settled::<FMA>(slope, g, 2f64.powi(-94))
}

/// `silu'(x)`: `(1 + u + x u) / (1 + u)^2` above zero and `u (1 + u + x) /
/// (1 + u)^2` below it, whose `1 + u + x` cancels about the zero near
/// -1.2785 -- the bound measured against its terms' sizes, so that the
/// whole numbers take the values the cancellation leaves unsettled.
#[inline(always)]
fn silu_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_infinite() {
        // Below zero the slope is negative, and tends to zero from below.
        return Some(if x > 0.0 { g } else { g * -0.0 });
    }
    if x >= 45.0 {
        // Within `x u`, below 2^-59, of one.
        return Some(g);
    }
    if x < -TAIL {
        // `u (1 + x)`.
        let (sum, rest) = two_sum(1.0, x);
        return far_slope::<FMA>(-x, Pair(sum, rest), g);
    }
    let u = decay::<FMA>(x);
    let d = Pair(1.0, 0.0).add(u);
    let x = Pair(x, 0.0);
    let (top, size) = if x.0 >= 0.0 {
        let top = d.add(x.mul::<FMA>(u));
        (top, top.0)
    } else {
        let sum = d.add(x);
        (u.mul::<FMA>(sum), u.0 * (d.0 - x.0))
    };
    let slope = top.div::<FMA>(d.mul::<FMA>(d));
    if g == 0.0 {
        return Some(g * slope.0);
    }
    let product = slope.mul::<FMA>(Pair(g, 0.0));
    let (value, rest) = two_sum(product.0, product.1);
    let bound = (size / (d.0 * d.0)) * g.abs() * 2f64.powi(-94) + value.abs() * 2f64.powi(-100);
    <f64 as Output>::settle(value, rest, bound + power_of_two(-1068))
}

/// `softplus'(x) = σ(β x)` for the exact `β x`, and one past the threshold.
#[inline(always)]
fn softplus_slope<const FMA: bool>(x: f64, g: f64, beta: f64, threshold: f64) -> Option<f64> {
    let s = beta * x;
    if s > threshold || x == f64::INFINITY {
        return Some(g);
    }
    if x == f64::NEG_INFINITY {
        return Some(g * 0.0);
    }
    if s >= 40.0 {
        // `σ` within `e^-s`, below 2^-57, of one.
        return Some(g);
    }
    let split = if s == 0.0 {
        x == 0.0
    } else {
        s.abs() > 2f64.powi(-960) && beta.abs() < 2f64.powi(990) && x.abs() < 2f64.powi(990)
    };
    if s < -1000.0 {
        // `σ(s)`, within `e^2s` of `e^s`.
        return far_product(g, s * LOG2_E.0, 1.0);
    }
    if !split {
        return None;
    }
    let s = Pair(s, error_of::<FMA>(beta, x, s));
    if s.0 < -TAIL {
        let (p, n) = exp_split::<FMA>(s);
        return times_scaled::<FMA>(p, n, g, 2f64.powi(-95));
    }
    let above = s.0 > 0.0;
    let u = exp_pair::<FMA>(if above { s.neg() } else { s });
    let top = if above { Pair(1.0, 0.0) } else { u };
    times_settled::<FMA>(top.div::<FMA>(Pair(1.0, 0.0).add(u)), g, 2f64.powi(-95))
}

/// `logsigmoid'(x) = σ(-x)`.
#[inline(always)]
fn log_sigmoid_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_infinite() {
        return Some(if x < 0.0 { g } else { g * 0.0 });
    }
    if x <= -40.0 {
        // `σ(-x)` within `e^x`, below 2^-57, of one.
        return Some(g);
    }
    if x > TAIL {
        return far_slope::<FMA>(x, Pair(1.0, 0.0), g);
    }
    let u = decay::<FMA>(x);
    let top = if x < 0.0 { Pair(1.0, 0.0) } else { u };
    times_settled::<FMA>(top.div::<FMA>(Pair(1.0, 0.0).add(u)), g, 2f64.powi(-95))
}

/// `elu'(x)`: `scale` above zero, and `k e^x` at and below it, `k = scale
/// alpha`.
#[inline(always)]
fn elu_slope<const FMA: bool>(x: f64, g: f64, alpha: Pair, scale: Pair) -> Option<f64> {
    if x > 0.0 {
        if scale.1 == 0.0 {
            return Some(g * scale.0);
        }
        let split = g == 0.0 || (g.abs() > 2f64.powi(-960) && g.abs() < 2f64.powi(990));
        return if split {
            times_settled::<FMA>(scale, g, 2f64.powi(-104))
        } else {
            None
        };
    }
    let lead = scale.0 * alpha.0;
    if x == f64::NEG_INFINITY || scale.0 == 0.0 || alpha.0 == 0.0 {
        // `e^x` at zero, or a zero `k`: a zero of `g k`'s sign.
        return Some(g * lead * 0.0);
    }
    // A `k` its leading parts' product does not hold, which `g` may bring
    // back, goes to the whole numbers.
    let split = lead.abs() > 2f64.powi(-960) && lead.abs() < 2f64.powi(990);
    if !split {
        return None;
    }
    let k = scale.mul::<FMA>(alpha);
    if x < -TAIL {
        return far_slope::<FMA>(-x, k, g);
    }
    times_settled::<FMA>(k.mul::<FMA>(decay::<FMA>(x)), g, 2f64.powi(-94))
}

/// `mish'(x) = N / D` in `w = e^x`: `N = w^4 + 4w^3 + (6 + 4x) w^2 + (4 + 4x) w`
/// and `D = (w^2 + 2w + 2)^2`, and above zero both over `w^4`, in `u = 1/w`.
/// `6 + 4x` and `4 + 4x` cancel about -1.5 and -1, and the slope itself about
/// its zero near -1.1924: the bound is measured against the terms' sizes.
#[inline(always)]
fn mish_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_infinite() {
        // Below zero the slope is negative, and tends to zero from below.
        return Some(if x > 0.0 { g } else { g * -0.0 });
    }
    if x >= 30.0 {
        // Within `4x u^2`, below 2^-79, of one.
        return Some(g);
    }
    if x < -TAIL {
        // `u (1 + x)`, within `3u` of it.
        let (sum, rest) = two_sum(1.0, x);
        return far_slope::<FMA>(-x, Pair(sum, rest), g);
    }
    let u = decay::<FMA>(x);
    let square = u.mul::<FMA>(u);
    let cube = square.mul::<FMA>(u);
    let four_x = Pair(4.0 * x, 0.0);
    let six = Pair(6.0, 0.0).add(four_x);
    let four = Pair(4.0, 0.0).add(four_x);
    let twice = Pair(2.0 * u.0, 2.0 * u.1);
    let (top, size, root) = if x > 0.0 {
        // `1 + 4u + (6 + 4x) u^2 + (4 + 4x) u^3` over `(1 + 2u + 2u^2)^2`.
        let terms = [
            Pair(1.0, 0.0),
            Pair(2.0 * twice.0, 2.0 * twice.1),
            six.mul::<FMA>(square),
            four.mul::<FMA>(cube),
        ];
        let root = Pair(1.0, 0.0).add(twice).add(square.add(square));
        let size: f64 = terms.iter().map(|t| t.0.abs()).sum();
        (
            terms.iter().fold(Pair(0.0, 0.0), |a, &t| a.add(t)),
            size,
            root,
        )
    } else {
        // `u^4 + 4u^3 + (6 + 4x) u^2 + (4 + 4x) u` over `(u^2 + 2u + 2)^2`.
        let terms = [
            square.mul::<FMA>(square),
            Pair(4.0 * cube.0, 4.0 * cube.1),
            six.mul::<FMA>(square),
            four.mul::<FMA>(u),
        ];
        let size: f64 = terms.iter().map(|t| t.0.abs()).sum();
        let root = square.add(twice).add(Pair(2.0, 0.0));
        (
            terms.iter().fold(Pair(0.0, 0.0), |a, &t| a.add(t)),
            size,
            root,
        )
    };
    let divisor = root.mul::<FMA>(root);
    let slope = top.div::<FMA>(divisor);
    if g == 0.0 {
        return Some(g * slope.0);
    }
    let product = slope.mul::<FMA>(Pair(g, 0.0));
    let (value, rest) = two_sum(product.0, product.1);
    let bound = size / divisor.0 * g.abs() * 2f64.powi(-94) + value.abs() * 2f64.powi(-100);
    <f64 as Output>::settle(value, rest, bound + power_of_two(-1068))
}

/// `tanhshrink'(x) = tanh(x)^2`.
#[inline(always)]
fn tanhshrink_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let m = x.abs();
    if m >= 40.0 {
        // `tanh^2` within `4 e^-2|x|`, below 2^-113, of one: inside a quarter
        // of `g`'s gap either side.
        return Some(g);
    }
    if m == 0.0 {
        return Some(g * 0.0);
    }
    if m < 2f64.powi(-400) {
        // `x^2` alone, the next term below 2^-800 of it, `x` taken 2^600 up.
        let up = m * 2f64.powi(600);
        let square = Pair(up * up, error_of::<FMA>(up, up, up * up));
        return times_scaled::<FMA>(square, -1200, g, 2f64.powi(-93));
    }
    let t = if m < 2f64.powi(-27) {
        // `x (1 - x^2/3)`, the next term below 2^-104 of it.
        let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
        Pair(m, 0.0).add(square.mul::<FMA>(Pair(m, 0.0)).mul::<FMA>(THIRD).neg())
    } else {
        tanh_of::<FMA>(m)
    };
    times_settled::<FMA>(t.mul::<FMA>(t), g, 2f64.powi(-93))
}

/// `g e^x`, the slope of `exp` and of `expm1`, as `g p 2^n` (see
/// [`times_scaled`]): `g e^x` is a float for some `g` well past where `e^x`
/// is not.
#[inline(always)]
fn exp_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_infinite() {
        return Some(if x > 0.0 { g * x } else { g * 0.0 });
    }
    if x.abs() > 1000.0 {
        return far_product(g, x * LOG2_E.0, 1.0);
    }
    let (p, n) = exp_split::<FMA>(Pair(x, 0.0));
    times_scaled::<FMA>(p, n, g, 2f64.powi(-95))
}

/// `g / (1 + x)`, `1 + x` an exact pair: one division where it is a float.
#[inline(always)]
fn ln1p_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let (sum, rest) = two_sum(1.0, x);
    if rest == 0.0 || !sum.is_finite() || g == 0.0 {
        return Some(g / sum);
    }
    if !(g.abs() > 2f64.powi(-960) && g.abs() < 2f64.powi(990)) {
        return None;
    }
    settle(Pair(g, 0.0).div::<FMA>(Pair(sum, rest)), 2f64.powi(-100))
}

/// `g / (x log b)` for `log2` and `log10`, `1 / log b` a pair.
#[inline(always)]
fn log_base_slope<const FMA: bool>(x: f64, g: f64, kind: Activation) -> Option<f64> {
    if x == 0.0 || x.is_infinite() || g == 0.0 {
        return Some(g / x);
    }
    let within = |v: f64| v.abs() > 2f64.powi(-900) && v.abs() < 2f64.powi(900);
    if !(within(g) && within(x)) {
        return None;
    }
    let inverse = if kind == Activation::Log2 {
        LOG2_E
    } else {
        LOG10_E
    };
    settle(
        Pair(g, 0.0).mul::<FMA>(inverse).div::<FMA>(Pair(x, 0.0)),
        2f64.powi(-98),
    )
}

/// `g 2^x log 2` as `g e^(f log 2) log 2 2^n`, `n` the whole part of `x` and
/// `f = x - n` exactly (see [`times_scaled`]).
#[inline(always)]
fn exp2_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x.is_infinite() {
        return Some(if x > 0.0 { g * x } else { g * 0.0 });
    }
    if x.abs() > 1400.0 {
        // `2^x log 2`.
        return far_product(g, x - 0.53, 1.0);
    }
    let n = x.trunc();
    let power = Pair(x - n, 0.0).mul::<FMA>(LN_2);
    let slope = exp_pair::<FMA>(power).mul::<FMA>(LN_2);
    times_scaled::<FMA>(slope, n as i32, g, 2f64.powi(-94))
}

/// `g cosh(x)` for `sinh` and `g sinh(x)` for `cosh`, from `e^|x|`: below
/// 2^-27 in size, `g` itself for `sinh`, `cosh(x)` within 2^-55 of one and
/// `g` moved by less than a quarter of its gap, and `g (x + x^3 / 6)` for
/// `cosh`; past 40 `g e^|x| / 2` with `x`'s sign for `cosh`; at an infinite
/// `x`, `g` times the slope's infinity.
#[inline(always)]
fn hyperbolic_slope<const FMA: bool>(x: f64, g: f64, kind: Activation) -> Option<f64> {
    let m = x.abs();
    if m.is_infinite() {
        return Some(if kind == Activation::Sinh {
            g * m
        } else {
            g * x
        });
    }
    if m > 40.0 {
        // `e^|x| / 2`, `e^-2|x|` below 2^-115 of it, as `p 2^n`.
        let negative = kind == Activation::Cosh && x < 0.0;
        if m > 1000.0 {
            return far_product(g, m * LOG2_E.0 - 1.0, if negative { -1.0 } else { 1.0 });
        }
        let (p, n) = exp_split::<FMA>(Pair(m, 0.0));
        let p = if negative { p.neg() } else { p };
        return times_scaled::<FMA>(p, n - 1, g, 2f64.powi(-95));
    }
    let slope = if kind == Activation::Sinh {
        if m < 2f64.powi(-27) {
            return Some(g);
        }
        let e = exp_pair::<FMA>(Pair(m, 0.0));
        let c = e.add(Pair(1.0, 0.0).div::<FMA>(e));
        Pair(0.5 * c.0, 0.5 * c.1)
    } else {
        if x == 0.0 {
            return Some(g * x);
        }
        let s = if m < 2f64.powi(-27) {
            Pair(m, 0.0).add(Pair(m * m * m / 6.0, 0.0))
        } else {
            let e = expm1::<FMA>(Pair(m, 0.0));
            let s = e.add(e.div::<FMA>(e.add(Pair(1.0, 0.0))));
            Pair(0.5 * s.0, 0.5 * s.1)
        };
        if x < 0.0 { s.neg() } else { s }
    };
    times_settled::<FMA>(slope, g, 2f64.powi(-94))
}

/// `g / sqrt(x^2 + 1)` for `asinh` and `g / sqrt(x^2 - 1)` for `acosh`, the
/// square a pair -- `x^2 - 1` as `t (t + 2)` for the exact `t = |x| - 1` --
/// and past 2^28 `g / (|x| (1 ± 1 / (2 x^2)))`, within 2^-113. `acosh`'s is
/// NaN below one and infinite at it.
#[inline(always)]
fn root_slope<const FMA: bool>(x: f64, g: f64, kind: Activation) -> Option<f64> {
    let m = x.abs();
    let asinh = kind == Activation::Asinh;
    if !asinh && (x.is_nan() || x < 1.0) {
        return Some(f64::NAN);
    }
    if m.is_infinite() || g == 0.0 || (!asinh && m == 1.0) {
        // The slope's limit at an infinity, zero; a zero `g` times a slope
        // that is positive -- `asinh`'s one at zero, where `g / m` was `0 /
        // 0` -- or infinite, `acosh`'s at one.
        return Some(if asinh { g / m.max(1.0) } else { g / (m - 1.0) });
    }
    if !(g.abs() > 2f64.powi(-900) && g.abs() < 2f64.powi(900)) {
        return None;
    }
    let root = if m > 2f64.powi(28) {
        let inverse = 1.0 / m;
        let half = 0.5 * inverse * inverse;
        Pair(m, 0.0).mul::<FMA>(Pair(1.0, if asinh { half } else { -half }))
    } else if asinh {
        let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
        sqrt_pair::<FMA>(Pair(1.0, 0.0).add(square))
    } else {
        let t = Pair(m - 1.0, 0.0);
        sqrt_pair::<FMA>(t.mul::<FMA>(t.add(Pair(2.0, 0.0))))
    };
    settle(Pair(g, 0.0).div::<FMA>(root), 2f64.powi(-99))
}

/// `g / ((1 - x) (1 + x))`, both factors exact as pairs; `g` itself below
/// 2^-27 in size, `x^2` below a quarter of its gap.
#[inline(always)]
fn atanh_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let m = x.abs();
    if m < 2f64.powi(-27) {
        return Some(g);
    }
    let (below, above) = (two_sum(1.0, -m), two_sum(1.0, m));
    if below.0 == 0.0 || m.is_infinite() || g == 0.0 {
        return Some(g / (below.0 * above.0));
    }
    let within = |v: f64| v.abs() > 2f64.powi(-900) && v.abs() < 2f64.powi(900);
    if !(within(g) && within(below.0) && m < 2f64.powi(500)) {
        return None;
    }
    let divisor = Pair(below.0, below.1).mul::<FMA>(Pair(above.0, above.1));
    settle(Pair(g, 0.0).div::<FMA>(divisor), 2f64.powi(-99))
}

/// `g / (x (1 - x))`, `1 - x` exact as a pair: one quotient, settled. An
/// infinity at zero and at one, a zero at an infinite `x`, and the whole
/// numbers where `g` or the product leaves the pairs' range.
#[inline(always)]
fn logit_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let (d, rest) = two_sum(1.0, -x);
    if x == 0.0 || d == 0.0 || !x.is_finite() || g == 0.0 {
        return Some(g / (x * d));
    }
    let within = |v: f64| v.abs() > power_of_two(-900) && v.abs() < power_of_two(900);
    if !(within(g) && within(x) && within(d)) {
        return None;
    }
    let divisor = Pair(x, 0.0).mul::<FMA>(Pair(d, rest));
    settle(Pair(g, 0.0).div::<FMA>(divisor), power_of_two(-99))
}

one_copy! {
    /// `g erf'(x) = g 2/√π e^-x²`, `x²` exact as a pair, settled as `p 2^n`;
    /// a zero of `g`'s sign past 38.3 in size and at an infinity, the slope
    /// times the largest float below 2^-1075 there, and past 31.6, where the
    /// square passes what [`exp_split`] takes, the whole numbers.
    fn erf_slope = erf_slope_settled(x: f64, g: f64) -> Option<f64>
}

/// See [`erf_slope`].
#[inline(always)]
fn erf_slope_settled<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let m = x.abs();
    if m > 38.3 {
        return Some(g * 0.0);
    }
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    if square.0 > 1000.0 {
        // `2 e^-x² / √π`.
        return far_product(g, 0.17 - square.0 * LOG2_E.0, 1.0);
    }
    let (p, n) = exp_split::<FMA>(square.neg());
    times_scaled::<FMA>(FRAC_2_SQRT_PI.mul::<FMA>(p), n, g, 2f64.powi(-96))
}

one_copy! {
    /// `g gelu'(x)`, `gelu'(x) = Φ(x) + x φ(x) = 1/2 + x R'` for `R' = e^-x²/2
    /// (Σ x^2n / (2n + 1)!! + 1) / √(2π)`, settled. Below `3 √2` in size
    /// that sum, which below zero cancels about the slope's zero near
    /// -0.7518, its bound grown by the ratio of the terms to the sum; past it
    /// above zero `1 + x φ(x) - erfc(y) / 2`, and below zero `φ(x) (x + F /
    /// √2)` as `p 2^n`, for `F` the fraction at `y = |x| / √2`, near `1 / y`,
    /// which cancels a seventeenth at most. From 9 the slope is one within
    /// 2^-56.6, and `g` itself; below -54 a zero of the sign of `-g`, the
    /// slope times the largest float below 2^-1075 there; and at zero one
    /// half exactly, `g / 2` rounded once.
    fn gelu_slope = gelu_slope_settled(x: f64, g: f64) -> Option<f64>
}

/// See [`gelu_slope`].
#[inline(always)]
fn gelu_slope_settled<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x >= 9.0 {
        return Some(g);
    }
    if x == 0.0 {
        // A slope of exactly one half: `g / 2` rounded once, a tie to even.
        return Some(0.5 * g);
    }
    if x <= -54.0 {
        return Some(g * -0.0);
    }
    let m = x.abs();
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    let half = Pair(0.5 * square.0, 0.5 * square.1);
    if m < GELU_SPLIT {
        let rise = FRAC_1_SQRT_2PI
            .mul::<FMA>(exp_pair::<FMA>(half.neg()))
            .mul::<FMA>(erf_sum::<FMA>(square).add(Pair(1.0, 0.0)))
            .mul::<FMA>(Pair(x, 0.0));
        let slope = Pair(0.5, 0.0).add(rise);
        let ratio = (0.5 + rise.0.abs()) / slope.0.abs();
        return times_settled::<FMA>(slope, g, 2f64.powi(-93) * ratio);
    }
    let fraction = erfc_fraction::<FMA>(FRAC_1_SQRT_2.mul::<FMA>(Pair(m, 0.0)));
    if x > 0.0 {
        let decay = exp_pair::<FMA>(half.neg());
        let density = FRAC_1_SQRT_2PI.mul::<FMA>(decay).mul::<FMA>(Pair(x, 0.0));
        let tail = FRAC_1_SQRT_PI.mul::<FMA>(decay).mul::<FMA>(fraction);
        let slope = Pair(1.0, 0.0).add(density.add(Pair(-0.5 * tail.0, -0.5 * tail.1)));
        return times_settled::<FMA>(slope, g, 2f64.powi(-93));
    }
    // `e^-x²/2` as the square of `e^-x²/4`, which [`exp_split`] takes down
    // to -54 where it would not take `x² / 2` past -44.7.
    let bracket = Pair(x, 0.0).add(FRAC_1_SQRT_2.mul::<FMA>(fraction));
    let (p, n) = exp_split::<FMA>(Pair(-0.25 * square.0, -0.25 * square.1));
    let slope = FRAC_1_SQRT_2PI
        .mul::<FMA>(p.mul::<FMA>(p))
        .mul::<FMA>(bracket);
    times_scaled::<FMA>(slope, 2 * n, g, 2f64.powi(-92))
}

one_copy! {
    /// `g gelu'(x)` in GELU's tanh form, `s + 2x s (1 - s) u'` for `s = 1 /
    /// (1 + e^-2u)` and `u' = √(2/π) (1 + 0.134145 x²)`: `1 / (1 + r) + 2x u'
    /// r / (1 + r)²` above zero, and `r / (1 + r) (1 + 2x u' / (1 + r))` below
    /// it as `q 2^2n`, for `r = e^-2|u|` the square of `e^-|u| = p 2^n`, which
    /// [`exp_split`] takes where `2|u|` passes it. `|u|`, at most 740, puts
    /// 2^-93.5 on `r`; below zero the bracket cancels about the slope's zero
    /// near -0.7525, and its bound grows by the ratio of its terms to it.
    /// From 8 the slope is one within 2^-64, and `g` itself; below -27.2 a
    /// zero of the sign of `-g`, the slope times the largest float below
    /// 2^-1075 there; and at zero one half exactly, `g / 2` rounded once.
    fn gelu_tanh_slope = gelu_tanh_slope_settled(x: f64, g: f64) -> Option<f64>
}

/// See [`gelu_tanh_slope`].
#[inline(always)]
fn gelu_tanh_slope_settled<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    if x >= 8.0 {
        return Some(g);
    }
    if x == 0.0 {
        // A slope of exactly one half: `g / 2` rounded once, a tie to even.
        return Some(0.5 * g);
    }
    if x <= -27.2 {
        return Some(g * -0.0);
    }
    let m = x.abs();
    let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
    let v = tanh_gelu_argument::<FMA>(m, square);
    let rise = TANH_LINEAR.add(TANH_CUBIC_3.mul::<FMA>(square));
    let (p, n) = exp_split::<FMA>(v.neg());
    let (one, q) = (Pair(1.0, 0.0), p.mul::<FMA>(p));
    let r = if n > -100 {
        let f = power_of_two(2 * n);
        Pair(q.0 * f, q.1 * f)
    } else {
        // Below 2^-199, `1 + r` is one within as much.
        Pair(0.0, 0.0)
    };
    let divisor = one.add(r);
    let term = Pair(2.0 * x, 0.0).mul::<FMA>(rise).div::<FMA>(divisor);
    if x > 0.0 {
        let slope = one.add(term.mul::<FMA>(r)).div::<FMA>(divisor);
        return times_settled::<FMA>(slope, g, 2f64.powi(-91));
    }
    let bracket = one.add(term);
    let ratio = (1.0 + term.0.abs()) / bracket.0.abs();
    let slope = q.div::<FMA>(divisor).mul::<FMA>(bracket);
    times_scaled::<FMA>(slope, 2 * n, g, 2f64.powi(-91) * ratio)
}

/// A polynomial in `u` with float coefficients: for each power from zero,
/// its coefficient as a sum of exact products of three floats.
type Poly = [Vec<[f64; 3]>];

/// `kind`'s slope times `g` in whole numbers: each is `N(u) / D(u)` for
/// polynomials in `u = e^-|x|` -- `e^-2|x|` for `tanh`, `e^-|β x|` for
/// `softplus` -- whose coefficients take `g` and `x` in (see [`enclosed`]),
/// or for the logarithms and `exp2` a quotient or product of exact parts
/// and numbers taken to as many limbs as it takes.
#[cold]
#[inline(never)]
fn exact_slope(x: f64, g: f64, kind: Activation, round: Quotient) -> f64 {
    let m = x.abs();
    let at_m = |l: usize| exp_wide((m, 0.0), l);
    let c = |a: f64, b: f64| vec![[a, b, 1.0]];
    let one_plus_squared = vec![c(1.0, 1.0), c(2.0, 1.0), c(1.0, 1.0)];
    match kind {
        Activation::Sigmoid => enclosed(m, &at_m, &[vec![], c(g, 1.0)], &one_plus_squared, round),
        Activation::Tanh => {
            let at = |l: usize| exp_wide((2.0 * m, 0.0), l);
            enclosed(2.0 * m, &at, &[vec![], c(4.0, g)], &one_plus_squared, round)
        }
        Activation::Silu => {
            let numerator = if x >= 0.0 {
                // `g + g (1 + x) u`
                vec![c(g, 1.0), vec![[g, 1.0, 1.0], [g, x, 1.0]]]
            } else {
                // `g (1 + x) u + g u^2`
                vec![vec![], vec![[g, 1.0, 1.0], [g, x, 1.0]], c(g, 1.0)]
            };
            enclosed(m, &at_m, &numerator, &one_plus_squared, round)
        }
        Activation::Softplus { beta, .. } => {
            let s = beta * x;
            let y = Wide::of(beta.abs()).times(&Wide::of(m), 3);
            let at = |l: usize| exp_neg(&y, l);
            let numerator = if s > 0.0 {
                vec![c(g, 1.0)]
            } else {
                vec![vec![], c(g, 1.0)]
            };
            enclosed(s.abs(), &at, &numerator, &[c(1.0, 1.0), c(1.0, 1.0)], round)
        }
        Activation::LogSigmoid => {
            let numerator = if x < 0.0 {
                vec![c(g, 1.0)]
            } else {
                vec![vec![], c(g, 1.0)]
            };
            enclosed(m, &at_m, &numerator, &[c(1.0, 1.0), c(1.0, 1.0)], round)
        }
        Activation::Elu { alpha, scale } => {
            if x > 0.0 {
                let terms = [([g, scale.0, 1.0, 1.0], 0), ([g, scale.1, 1.0, 1.0], 0)];
                return round(Total::of_scaled(&terms), Total::of_scaled(&[([1.0; 4], 0)]));
            }
            let k = vec![
                [g, scale.0, alpha.0],
                [g, scale.0, alpha.1],
                [g, scale.1, alpha.0],
                [g, scale.1, alpha.1],
            ];
            enclosed(m, &at_m, &[vec![], k], &[c(1.0, 1.0)], round)
        }
        Activation::Mish => {
            let six = vec![[6.0, g, 1.0], [4.0, x, g]];
            let four = vec![[4.0, g, 1.0], [4.0, x, g]];
            let (numerator, divisor) = if x > 0.0 {
                // Over `w^4`: `1 + 4u + (6 + 4x) u^2 + (4 + 4x) u^3`, and
                // `(1 + 2u + 2u^2)^2 = 1 + 4u + 8u^2 + 8u^3 + 4u^4`.
                (
                    vec![c(g, 1.0), c(4.0, g), six, four],
                    vec![
                        c(1.0, 1.0),
                        c(4.0, 1.0),
                        c(8.0, 1.0),
                        c(8.0, 1.0),
                        c(4.0, 1.0),
                    ],
                )
            } else {
                // `(4 + 4x) u + (6 + 4x) u^2 + 4u^3 + u^4`, and
                // `(u^2 + 2u + 2)^2 = 4 + 8u + 8u^2 + 4u^3 + u^4`.
                (
                    vec![vec![], four, six, c(4.0, g), c(g, 1.0)],
                    vec![
                        c(4.0, 1.0),
                        c(8.0, 1.0),
                        c(8.0, 1.0),
                        c(4.0, 1.0),
                        c(1.0, 1.0),
                    ],
                )
            };
            enclosed(m, &at_m, &numerator, &divisor, round)
        }
        Activation::Tanhshrink => {
            // `g (1 - v)^2 / (1 + v)^2`.
            let at = |l: usize| exp_wide((2.0 * m, 0.0), l);
            let numerator = vec![c(g, 1.0), c(-2.0, g), c(g, 1.0)];
            enclosed(2.0 * m, &at, &numerator, &one_plus_squared, round)
        }
        // `g u`, or `g / u` for a positive `x`.
        Activation::Exp | Activation::Expm1 if x < 0.0 => {
            enclosed(m, &at_m, &[vec![], c(g, 1.0)], &[c(1.0, 1.0)], round)
        }
        Activation::Exp | Activation::Expm1 => {
            enclosed(m, &at_m, &[c(g, 1.0)], &[vec![], c(1.0, 1.0)], round)
        }
        Activation::Ln => round(
            Total::of_scaled(&[([g, 1.0, 1.0, 1.0], 0)]),
            Total::of_scaled(&[([x, 1.0, 1.0, 1.0], 0)]),
        ),
        Activation::Ln1p => {
            let (sum, rest) = two_sum(1.0, x);
            let divisor = [([sum, 1.0, 1.0, 1.0], 0), ([rest, 1.0, 1.0, 1.0], 0)];
            round(
                Total::of_scaled(&[([g, 1.0, 1.0, 1.0], 0)]),
                Total::of_scaled(&divisor),
            )
        }
        Activation::Log2 | Activation::Log10 => {
            // `g (1 / log b)` over `x`.
            let wides = |l: usize, put: &mut Put<'_>| {
                let (base, estimate) = if kind == Activation::Log2 {
                    (log_2_wide(l), LOG2_E.0)
                } else {
                    let ln10 = (log_2_wide(l).times(&Wide::of(3.0), l)).plus(
                        &log1p_wide(&Wide::of(0.25), l),
                        false,
                        l,
                    );
                    (ln10, LOG10_E.0)
                };
                put(
                    &inverse_wide(&base, estimate, l),
                    &[(g, 0)],
                    &[(g.abs(), 2)],
                );
            };
            settled_total(&[], (&[], &[]), &wides, x, round)
        }
        Activation::Exp2 => {
            // `g log 2 2^(n + 1) e^-y`, `y = (n + 1 - x) log 2`.
            let n = x.trunc();
            let f = x - n;
            let power = n as i32 + 1;
            let wides = |l: usize, put: &mut Put<'_>| {
                let rest = Wide::of(1.0).plus(&Wide::of(f.abs()), f > 0.0, l + 2);
                let u = exp_neg(&rest.times(&log_2_wide(l + 1), l + 1), l);
                let slope = u.times(&log_2_wide(l), l);
                put(&slope, &[(g, power)], &[(g.abs(), power + 2)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        // `g (1 + u^2) / 2u` for `sinh`'s slope, and `g (1 - u^2) / 2u` with
        // `x`'s sign for `cosh`'s.
        Activation::Sinh | Activation::Cosh => {
            let g = if kind == Activation::Cosh && x < 0.0 {
                -g
            } else {
                g
            };
            let square = if kind == Activation::Sinh { g } else { -g };
            enclosed(
                m,
                &at_m,
                &[c(g, 1.0), vec![], c(square, 1.0)],
                &[vec![], c(2.0, 1.0)],
                round,
            )
        }
        // `g` times `1 / sqrt(x^2 ± 1)`, its square exact.
        Activation::Asinh | Activation::Acosh => {
            let one = if kind == Activation::Asinh { 1.0 } else { -1.0 };
            let square = Total::of_scaled(&[([m, m, 1.0, 1.0], 0), ([one, 1.0, 1.0, 1.0], 0)]);
            let wides = |l: usize, put: &mut Put<'_>| {
                put(&inverse_root(&square, l), &[(g, 0)], &[(g.abs(), 0)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        // `g / (1 - x^2)`, one quotient of exact totals.
        Activation::Atanh => {
            let divisor = [([1.0, 1.0, 1.0, 1.0], 0), ([-m, m, 1.0, 1.0], 0)];
            round(
                Total::of_scaled(&[([g, 1.0, 1.0, 1.0], 0)]),
                Total::of_scaled(&divisor),
            )
        }
        // `±g 2/√π e^-m²`, the exponential and the constant as wide as it
        // takes, the products' errors twice the parts'.
        Activation::Erf | Activation::Erfc => {
            let g = if kind == Activation::Erf { g } else { -g };
            let wides = |l: usize, put: &mut Put<'_>| {
                let square = Wide::of(m).times(&Wide::of(m), l + 1);
                let mut slope = exp_neg(&square, l)
                    .times(&inverse_sqrt_wide(&pi_wide(l + 1), FRAC_1_SQRT_PI.0, l), l);
                slope.e += 1;
                put(&slope, &[(g, 0)], &[(g.abs(), 2)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        // `g / 2 + g x R'`, `R'` GELU's slope's sum, as wide as the
        // cancellation about the slope's zero and below it takes.
        Activation::Gelu => {
            let wides = |l: usize, put: &mut Put<'_>| {
                let rise = Wide::of(m).times(&gauss_ratio_wide(m, true, l), l);
                put(&rise, &[(g * 1f64.copysign(x), 0)], &[(g.abs(), 2)]);
            };
            settled_total(&[([g, 0.5, 1.0, 1.0], 0)], (&[], &[]), &wides, 1.0, round)
        }
        // `g s + 2 g x u' s (1 - s)`, `s` as `1 / (1 + r)` above zero and `r
        // / (1 + r)` below it, as wide as the cancellation about the slope's
        // zero takes.
        Activation::GeluTanh => {
            let twice = tanh_gelu_twice(m);
            let wides = |l: usize, put: &mut Put<'_>| {
                let r = exp_neg(&tanh_gelu_twice_wide(m, l + 1), l + 1);
                let divisor = Wide::of(1.0).plus(&r, false, l + 1);
                let inverse = inverse_wide(&divisor, 1.0 / (1.0 + (-twice).exp()), l + 1);
                let s = if x > 0.0 {
                    inverse.clone()
                } else {
                    r.times(&inverse, l + 1)
                };
                // `x u' r / (1 + r)²` for `u' = 2 / √(2π) (1 + 0.134145 x²)`.
                let mut two_pi = pi_wide(l + 1);
                two_pi.e += 1;
                let mut root = inverse_sqrt_wide(&two_pi, FRAC_1_SQRT_2PI.0, l + 1);
                root.e += 1;
                let x_wide = Wide::of(m);
                let square = x_wide.times(&x_wide, l + 1);
                let share = square
                    .times(&Wide::of(134_145.0), l + 1)
                    .over(1_000_000, l + 1);
                let rise = root.times(&Wide::of(1.0).plus(&share, false, l + 1), l + 1);
                let tail = rise
                    .times(&x_wide, l + 1)
                    .times(&r, l + 1)
                    .times(&inverse, l + 1)
                    .times(&inverse, l);
                put(&s, &[(g, 0)], &[(g.abs(), 0)]);
                put(&tail, &[(g * 1f64.copysign(x), 1)], &[(g.abs(), 2)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        // `g cos(x)`, `-g sin(x)` and `g / cos²(x)`.
        Activation::Sin | Activation::Cos | Activation::Tan => {
            let wides = |l: usize, put: &mut Put<'_>| {
                let ((sine, sine_below), (cosine, cosine_below)) = trig_wide(x, l + 1);
                let (value, below) = match kind {
                    Activation::Sin => (cosine, cosine_below),
                    Activation::Cos => (sine, !sine_below),
                    _ => {
                        let inverse = inverse_wide(&cosine, 1.0 / x.cos().abs(), l + 1);
                        (inverse.times(&inverse, l), false)
                    }
                };
                put(&value, &[(if below { -g } else { g }, 0)], &[(g.abs(), 0)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        // `g / (1 + x²)`, one quotient of exact totals.
        Activation::Atan => {
            let divisor = [([1.0, 1.0, 1.0, 1.0], 0), ([m, m, 1.0, 1.0], 0)];
            round(
                Total::of_scaled(&[([g, 1.0, 1.0, 1.0], 0)]),
                Total::of_scaled(&divisor),
            )
        }
        // `±g` times `1 / √(1 - x²)`, its square exact.
        Activation::Asin | Activation::Acos => {
            let g = if kind == Activation::Asin { g } else { -g };
            let square = Total::of_scaled(&[([1.0, 1.0, 1.0, 1.0], 0), ([-m, m, 1.0, 1.0], 0)]);
            let wides = |l: usize, put: &mut Put<'_>| {
                put(&inverse_root(&square, l), &[(g, 0)], &[(g.abs(), 0)]);
            };
            settled_total(&[], (&[], &[]), &wides, 1.0, round)
        }
        Activation::Cbrt => exact_cbrt_slope(x, g, round),
        Activation::Sinc => exact_sinc_slope(x, g, round),
        Activation::Erfinv => exact_erfinv_slope(x, g, round),
        Activation::I0 => exact_bessel_slope(x, g, 0, false, round),
        Activation::I1 => exact_bessel_slope(x, g, 1, false, round),
        Activation::I0e => exact_bessel_slope(x, g, 0, true, round),
        Activation::I1e => exact_bessel_slope(x, g, 1, true, round),
        Activation::Erfcx => exact_erfcx_slope(x, g, round),
        Activation::Lgamma => exact_gamma(x, g, Gamma::Psi, round),
        Activation::Digamma => exact_gamma(x, g, Gamma::Trigamma, round),
        Activation::Polygamma { order } => exact_polygamma(order + 1, x, g, round),
        Activation::Celu { alpha } => exact_celu(x, alpha, Some(g), round),
        // `g / (x (1 - x))`, one quotient of exact totals.
        Activation::Logit => {
            let (d, rest) = two_sum(1.0, -x);
            let divisor = [([x, d, 1.0, 1.0], 0), ([x, rest, 1.0, 1.0], 0)];
            round(
                Total::of_scaled(&[([g, 1.0, 1.0, 1.0], 0)]),
                Total::of_scaled(&divisor),
            )
        }
    }
}

/// The value nearest `N(u) / D(u)`, rounded by `round`, for `u = e^-y` -- `wide(l)` to `l` limbs,
/// within a relative 2^-(64 l - 88) of it -- and `D` positive.
///
/// `u` is taken a little past both ends of what it may lack, so that the
/// powers' own roundings, each towards zero and below 2^-(64 l - 64) of
/// them, stay within; then each power's term at the end its coefficient's
/// sign sends it to gives `N` and `D` their least and greatest, and the
/// quotient lies between the least and greatest of theirs. Where those
/// round alike, that is the value; past the last level, which no input has
/// needed, the value at `u` itself. Past 2980, where `u` is below 2^-4299,
/// it lies between 2^-4302 and 2^-4299.
fn enclosed(
    y: f64,
    wide: &dyn Fn(usize) -> Wide,
    numerator: &Poly,
    divisor: &Poly,
    round: Quotient,
) -> f64 {
    let degree = numerator.len().max(divisor.len());
    let signs = |poly: &Poly| -> Vec<Option<bool>> {
        (poly.iter())
            .map(|terms| {
                let terms: Vec<_> = (terms.iter())
                    .map(|&[a, b, c]| ([a, b, c, 1.0], 0))
                    .collect();
                // `sign` says whether a total is below zero.
                Total::of_scaled(&terms).below_zero().map(|below| !below)
            })
            .collect()
    };
    let (numerator_signs, divisor_signs) = (signs(numerator), signs(divisor));
    let powers = |base: &Wide, l: usize| -> Vec<Wide> {
        let mut powers = vec![Wide::of(1.0)];
        for k in 1..degree {
            powers.push(powers[k - 1].times(base, l));
        }
        powers
    };
    // `poly` with each term at the end its sign sends it to: the greatest
    // where `upper`, and the least otherwise.
    let at = |poly: &Poly, signs: &[Option<bool>], ends: [&[Wide]; 2], upper: bool| -> Total {
        let mut terms = Vec::new();
        for (k, (coefficient, sign)) in poly.iter().zip(signs).enumerate() {
            let Some(positive) = *sign else { continue };
            let power = &ends[usize::from(positive == upper)][k];
            for (part, place) in power.parts(1.0, 0) {
                terms.extend(
                    coefficient
                        .iter()
                        .map(|&[a, b, c]| ([a, b, c, part], place)),
                );
            }
        }
        Total::of_scaled(&terms)
    };
    let quotient = round;
    for (level, &l) in LIMBS.iter().enumerate() {
        let (low, high) = if y > 2980.0 {
            (Wide::cut(&[1], -4302, 1), Wide::cut(&[1], -4299, 1))
        } else {
            let u = wide(l);
            let mut margin = u.clone();
            margin.e += 90 - 64 * l as i64;
            (u.plus(&margin, true, l), u.plus(&margin, false, l))
        };
        let (lows, highs) = (powers(&low, l), powers(&high, l));
        let ends: [&[Wide]; 2] = [&lows, &highs];
        let (n_low, n_high) = (
            at(numerator, &numerator_signs, ends, false),
            at(numerator, &numerator_signs, ends, true),
        );
        let (d_low, d_high) = (
            at(divisor, &divisor_signs, ends, false),
            at(divisor, &divisor_signs, ends, true),
        );
        let positive = |total: &Total| total.below_zero() != Some(true);
        let least = if positive(&n_low) {
            quotient(n_low, d_high.clone())
        } else {
            quotient(n_low, d_low.clone())
        };
        let greatest = if positive(&n_high) {
            quotient(n_high, d_low)
        } else {
            quotient(n_high, d_high)
        };
        if least.to_bits() == greatest.to_bits() {
            return least;
        }
        if level + 1 == LIMBS.len() || y > 2980.0 {
            let u = if y > 2980.0 {
                Wide::cut(&[1], -4300, 1)
            } else {
                wide(l)
            };
            let middle = powers(&u, l);
            let ends: [&[Wide]; 2] = [&middle, &middle];
            return quotient(
                at(numerator, &numerator_signs, ends, false),
                at(divisor, &divisor_signs, ends, false),
            );
        }
    }
    unreachable!("the last level returns")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The halfway points between float32 neighbours, subnormal ones and the
    /// one past the largest, where rounding overflows, among them.
    #[test]
    fn halfway_f32_finds_each_kind_of_halfway_point() {
        let two = power_of_two;
        for (v, halfway) in [
            (1.0 + two(-24), true),
            (1.0 + two(-23), false),
            (1.0 + two(-24) + two(-52), false),
            (two(-150), true),
            (3.0 * two(-150), true),
            (two(-149), false),
            (f64::from(f32::MIN_POSITIVE) - two(-150), true),
            (two(128) - two(103), true),
            (f64::from(f32::MAX), false),
            (two(128), false),
            (0.0, false),
            (f64::INFINITY, false),
            (f64::NAN, false),
        ] {
            assert_eq!(halfway_f32(v), halfway, "{v:e}");
            assert_eq!(halfway_f32(-v), halfway, "{:e}", -v);
        }
        // At every exponent, a value is halfway where it is an odd number of
        // halves of the last place a float32 has there.
        for exponent in -152..=128 {
            let half = two((exponent - 23).max(-149) - 1);
            for upper in [0u64, 1, 2, (1 << 23) - 1] {
                for lower in [
                    0u64,
                    1,
                    1 << 27,
                    (1 << 28) - 1,
                    1 << 28,
                    (1 << 28) + 1,
                    3 << 27,
                ] {
                    let mantissa = (upper << 29) | lower;
                    let v = two(exponent) * f64::from_bits(1f64.to_bits() | mantissa);
                    let halves = v / half;
                    let halfway = halves % 2.0 == 1.0 && exponent < 128;
                    assert_eq!(halfway_f32(v), halfway, "{v:e}");
                    assert_eq!(halfway_f32(-v), halfway, "{:e}", -v);
                }
            }
        }
    }

    /// Halfway points between two float32s, integers past 2^24, each with the
    /// float32s below and above it: the even one below, then above.
    const HALFWAY: [(f64, f32, f32); 4] = [
        (16_777_217.0, 16_777_216.0, 16_777_218.0),
        (16_777_219.0, 16_777_218.0, 16_777_220.0),
        (1_073_741_888.0, 1_073_741_824.0, 1_073_741_952.0),
        (1_073_742_016.0, 1_073_741_952.0, 1_073_742_080.0),
    ];

    /// Far out an activation comes to its argument and next to nothing more
    /// or less, however large that is: the float32 on that side.
    #[test]
    fn values_far_out_keep_their_side_of_a_halfway_point() {
        let at = |x: f64, kind: Activation| {
            narrowed_values(&[x], &activation_values(&[x], kind), kind)[0]
        };
        let plain = f64::INFINITY;
        for (x, below, above) in HALFWAY {
            for beta in [1.0, 0.1, 30.0] {
                let kind = Activation::Softplus {
                    beta,
                    threshold: plain,
                };
                assert_eq!(at(x, kind), above, "softplus({x}), beta {beta}");
                assert_eq!(at(-x, kind).to_bits(), 0, "softplus(-{x}), beta {beta}");
                // Past its threshold it is the argument: a tie.
                let kind = Activation::Softplus {
                    beta,
                    threshold: 20.0,
                };
                assert_eq!(at(x, kind), x as f32, "softplus({x}) past 20, beta {beta}");
            }
            assert_eq!(at(-x, Activation::LogSigmoid), -above, "logsigmoid(-{x})");
            assert!(at(x, Activation::LogSigmoid).to_bits() == (-0f32).to_bits());
            for kind in [
                Activation::Gelu,
                Activation::GeluTanh,
                Activation::Silu,
                Activation::Mish,
            ] {
                assert_eq!(at(x, kind), below, "{kind:?} of {x}");
                assert!(at(-x, kind).to_bits() == (-0f32).to_bits(), "{kind:?}");
            }
            let shrunk = at(x + 1.0, Activation::Tanhshrink);
            assert_eq!(shrunk, above, "tanhshrink({x} + 1)");
        }
    }

    /// `logaddexp` lies above its larger operand however far the other is
    /// below it.
    #[test]
    fn logaddexp_beside_a_far_operand_lies_above_the_other() {
        for natural in [true, false] {
            for (x, below, above) in HALFWAY {
                for apart in [1001.0, 2201.0, 5000.0, 1e9, 1e300, f64::MAX] {
                    let single = |a: f64, b: f64| logaddexp_of::<f32>(a, b, natural);
                    assert_eq!(single(x, x - apart), above, "{x}, {apart} apart");
                    assert_eq!(single(-x - apart, -x), -below, "-{x}, {apart} apart");
                    assert_eq!(logaddexp_of::<f64>(x, x - apart, natural), x);
                }
            }
            let zero = logaddexp_of::<f64>(-0.0, -5000.0, natural);
            assert_eq!(zero.to_bits(), 0, "a sum above zero");
            assert_eq!(logaddexp_of::<f64>(-0.0, f64::NEG_INFINITY, natural), 0.0);
        }
    }

    /// `2^-150` is itself the halfway point between zero and the least
    /// subnormal, so its rounding is to the even neighbour, zero; the powers
    /// beside it are float32 values.
    #[test]
    fn exp2_rounds_its_halfway_power_to_even() {
        assert_eq!(activation_value_f32(-150.0, Activation::Exp2).to_bits(), 0);
        assert_eq!(
            activation_value_f32(-149.0, Activation::Exp2),
            f32::from_bits(1)
        );
        assert_eq!(activation_value_f32(-151.0, Activation::Exp2).to_bits(), 0);
        assert_eq!(
            activation_value_f32(-150.0 + 2f32.powi(-15), Activation::Exp2),
            f32::from_bits(1)
        );
        assert_eq!(
            exact(-150.0, Activation::Exp2, nearest_f64),
            power_of_two(-150)
        );
    }

    /// From 2^51 least subnormals a pair's first part may lie halfway between
    /// two whole numbers of them, its second part then deciding which: the
    /// pair settles to that one.
    #[test]
    fn subnormal_pairs_settle_past_their_first_parts_halfway_points() {
        let units = |n: u64| f64::from_bits(n);
        let top = 2f64.powi(51);
        for (p, want) in [
            (Pair(top + 0.5, 0.2), units((1 << 51) + 1)),
            (Pair(top + 0.5, -0.2), units(1 << 51)),
            (Pair(top + 1.5, -0.2), units((1 << 51) + 1)),
            (Pair(-(top + 2.5), -0.2), -units((1 << 51) + 3)),
            (Pair(0.5, 0.2), units(1)),
            (Pair(-0.5, -0.2), -units(1)),
        ] {
            let got = settle_subnormal(p, -537, -537, 2f64.powi(-92));
            assert_eq!(got.map(f64::to_bits), Some(want.to_bits()), "{p:?}");
        }
    }

    /// Each slope times an incoming gradient from the largest float down to
    /// the least subnormal is the whole numbers' value, in the build without
    /// the fused multiply-add -- whose halves of a factor past 2^996 overflow
    /// -- and in the one with it.
    #[test]
    fn slopes_at_extreme_gradients_are_the_whole_numbers_values() {
        let common = [
            0.3,
            -0.3,
            2.0,
            -2.0,
            5.0,
            -5.0,
            30.0,
            -30.0,
            1e-5,
            -0.7517915246935645,
        ];
        let positive = [0.3, 2.0, 5.0, 30.0, 1e-5, 100.0, 1e-300];
        let turns = [
            0.5,
            -2.0,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            1e22,
            -1e300,
            -7.0,
        ];
        let elu = Activation::Elu {
            alpha: SELU_ALPHA,
            scale: SELU_SCALE,
        };
        let softplus = Activation::Softplus {
            beta: 1.0,
            threshold: f64::INFINITY,
        };
        let tangents = [0.3, -2.0, 1e-5, 1.0, -1.0, 16.0, -1e10, 1e200, -1e300];
        let sines = [
            0.3,
            -0.5,
            std::f64::consts::FRAC_1_SQRT_2,
            -0.99,
            1.0 - power_of_two(-53),
            1e-5,
            -1e-300,
        ];
        let roots = [0.3, -2.0, 8.0, -27.0, 1e-300, -1e300, 5e-324, f64::MAX];
        let odds = [0.3, 0.7, 1e-5, 1.0 - 1e-5, 1e-300, 5e-324, 2.0, -0.5, 1e300];
        let waves = [
            0.3,
            -0.75,
            0.02,
            0.031,
            0.032,
            0.159,
            0.16,
            1.430_296_653_124_202,
            -2.459_024_123_708_416,
            100.5,
            3.0,
            1e-200,
            2.5e15 + 0.5,
        ];
        let inverses = [
            0.3,
            -0.5,
            0.9,
            -0.999,
            0.999_977_909_503_001_4,
            1.0 - power_of_two(-53),
            1e-5,
            -1e-300,
            5e-324,
            0.0,
        ];
        let bessels = [
            0.3,
            -2.5,
            1.5451,
            10.0,
            44.9,
            45.1,
            100.0,
            -200.0,
            -1200.0,
            5000.0,
            1e-300,
            1e300,
            -f64::MAX,
            -1e-310,
        ];
        let erfcxs = [
            0.3, -2.5, 2.9999, 3.0, 10.0, 27.4, 27.6, 1e10, 1e300, -26.0, -27.0, 5e-324,
        ];
        let gammas = [
            0.3,
            1.461_632_144_968_362_2,
            2.5,
            15.9,
            16.0,
            1e10,
            1e300,
            -0.3,
            -2.457_024_738_220_800_6,
            -0.504_083_008_264_455_4,
            -100.25,
            9.3e-10,
            -1e-300,
            5e-324,
        ];
        let polygammas = [0.001, 0.5, 3.3, 55.9, 56.1, 1e10, 1e300, 5e-324];
        let celus = [-0.3, -2.5, -1e-20, -50.0, -700.0, -1e4, -5e-324, 3.0];
        // Slopes among the subnormals, which a large gradient brings back.
        let shrunk = [400, 470, 500, 512, 530, 537, 545].map(|k| 1.7 * power_of_two(-k));
        let small_elu = |alpha: f64| Activation::Elu {
            alpha: Pair(alpha, 0.0),
            scale: Pair(1.0, 0.0),
        };
        let cases: [(Activation, &[f64]); 49] = [
            (Activation::Sigmoid, &common),
            (Activation::Tanh, &common),
            (Activation::Silu, &common),
            (softplus, &common),
            (Activation::LogSigmoid, &common),
            (elu, &common),
            (Activation::Mish, &common),
            (Activation::Tanhshrink, &common),
            (Activation::Exp, &common),
            (Activation::Expm1, &common),
            (Activation::Ln, &positive),
            (Activation::Ln1p, &[0.3, -0.3, 2.0, 30.0, 1e-5, -0.9]),
            (Activation::Log2, &positive),
            (Activation::Log10, &positive),
            (Activation::Exp2, &common),
            (Activation::Sinh, &common),
            (Activation::Cosh, &common),
            (Activation::Asinh, &common),
            (
                Activation::Acosh,
                &[1.5, 2.0, 30.0, 1.0 + power_of_two(-30), 1e200],
            ),
            (Activation::Atanh, &[0.3, -0.3, 0.9, -0.99, 1e-5]),
            (Activation::Erf, &common),
            (Activation::Erfc, &common),
            (
                Activation::Gelu,
                &[0.3, -2.0, 5.0, -5.0, -30.0, -0.7517915246935645, -46.0],
            ),
            (
                Activation::GeluTanh,
                &[0.3, -2.0, 5.0, -5.0, -20.0, -0.7524614220710163, -26.0],
            ),
            (Activation::Sin, &turns),
            (Activation::Cos, &turns),
            (Activation::Tan, &turns),
            (Activation::Atan, &tangents),
            (Activation::Asin, &sines),
            (Activation::Acos, &sines),
            (Activation::Cbrt, &roots),
            (Activation::Logit, &odds),
            (Activation::Sinc, &waves),
            (Activation::Erfinv, &inverses),
            (Activation::I0, &bessels),
            (Activation::I1, &bessels),
            (Activation::I0e, &bessels),
            (Activation::I1e, &bessels),
            (Activation::Erfcx, &erfcxs),
            (Activation::Lgamma, &gammas),
            (Activation::Digamma, &gammas),
            (Activation::Polygamma { order: 2 }, &polygammas),
            (Activation::Polygamma { order: 9 }, &polygammas),
            (Activation::Celu { alpha: 0.1 }, &celus),
            (Activation::Celu { alpha: -0.5 }, &celus),
            (Activation::Celu { alpha: 7.25 }, &celus),
            (Activation::Tanhshrink, &shrunk),
            (small_elu(1.2345 * power_of_two(-320)), &celus),
            (small_elu(-1.2345 * power_of_two(-900)), &celus),
        ];
        let gradients = [
            f64::MAX,
            -f64::MAX,
            power_of_two(997) * 1.5,
            -1e300,
            power_of_two(600),
            3.0,
            f64::MIN_POSITIVE,
            -1e-310,
            power_of_two(-1074),
        ];
        for (kind, xs) in cases {
            for &x in xs {
                for g in gradients {
                    let want = exact_slope(x, g, kind, nearest_f64);
                    let mut builds = vec![slope_at::<false>(x, g, kind)];
                    if super::super::fused() {
                        // SAFETY: the fused build runs only where the CPU has
                        // the fused multiply-add, which `fused` has seen.
                        builds.push(unsafe { fused_slope_at(x, g, kind) });
                    }
                    for got in builds {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{kind:?} at {x:e} times {g:e}: {got:e} against {want:e}"
                        );
                    }
                }
            }
        }
    }

    /// `x - tanh x` below 2^-300 is `x^3 / 3` next to nothing less, down to
    /// where that leaves the floats: the float nearest it, its sign `x`'s
    /// and its zeros' too, from the pairs and in whole numbers.
    #[test]
    fn a_small_shrunk_tangent_is_a_third_of_its_cube() {
        let three = || Total::of_terms(&[(3.0, 1.0, 1.0)]);
        for m in [1.0, 2.0, 5.0, 1_000_003.0, (1u64 << 52) as f64 + 7.0] {
            let digits = super::super::binary_exponent(m);
            for k in -365..=-295 {
                let x = libm::scalbn(m, k - digits);
                let cube = Total::of_scaled(&[([m, m, m, 1.0], 3 * (k - digits))]);
                let want: f64 = cube.quotient(three());
                for (x, want) in [(x, want), (-x, -want)] {
                    let whole = exact(x, Activation::Tanhshrink, nearest_f64);
                    assert_eq!(whole.to_bits(), want.to_bits(), "{x:e} whole");
                    let plain = tanhshrink_pair::<false>(x).expect("settled");
                    assert_eq!(plain.to_bits(), want.to_bits(), "{x:e}");
                }
            }
        }
    }

    /// Each of `erf`'s reciprocals is `1 / k` within 2^-106 of it: `h k - 1`
    /// with one rounding, some 2^-107, against the second part's `l k`.
    #[test]
    fn odd_reciprocals_are_within_a_pair_of_their_values() {
        for (index, reciprocal) in ODD_RECIPROCALS.iter().enumerate() {
            let k = (2 * index + 3) as f64;
            let left = reciprocal.0.mul_add(k, -1.0) + reciprocal.1 * k;
            assert!(left.abs() <= 2f64.powi(-104), "1/{k}: {left:e}");
            assert!(reciprocal.1.abs() <= reciprocal.0 * 2f64.powi(-53));
        }
    }

    /// The Bessel functions from their pairs, in both builds, are the whole
    /// numbers' values: either side of where the power series gives way to
    /// the asymptotic one, beside where `I_0` and `I_1` overflow, past where
    /// the scaled ones' whole numbers turn asymptotic, and at the ends.
    #[test]
    fn bessel_values_are_the_whole_numbers_values() {
        let xs = [
            0.3,
            -2.5,
            1.5451,
            10.0,
            44.99,
            45.0,
            45.01,
            -100.0,
            700.0,
            713.9,
            2979.0,
            2981.0,
            -1e6,
            1e300,
            f64::MAX,
            5e-324,
        ];
        let kinds = [
            Activation::I0,
            Activation::I1,
            Activation::I0e,
            Activation::I1e,
        ];
        for kind in kinds {
            for x in xs {
                let want = exact(x, kind, nearest_f64);
                let mut builds = vec![value::<false>(x, kind)];
                if super::super::fused() {
                    // SAFETY: the fused build runs only where the CPU has the
                    // fused multiply-add, which `fused` has seen.
                    builds.push(unsafe { fused_value(x, kind) });
                }
                for got in builds {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{kind:?}({x:e}) = {got:e}, wanted {want:e}"
                    );
                }
            }
        }
        let at = |x: f64, kind: Activation| value::<false>(x, kind).to_bits();
        assert_eq!(at(0.0, Activation::I0), 1f64.to_bits());
        assert_eq!(at(-0.0, Activation::I1e), (-0.0f64).to_bits());
        assert_eq!(at(1000.0, Activation::I0), f64::INFINITY.to_bits());
        assert_eq!(at(-1000.0, Activation::I1), f64::NEG_INFINITY.to_bits());
        assert_eq!(at(f64::NEG_INFINITY, Activation::I1e), (-0.0f64).to_bits());
        // Halfway between zero and the least subnormal, `I_1` lies above and
        // `e^-x I_1` below.
        assert_eq!(at(-5e-324, Activation::I1), (-5e-324f64).to_bits());
        assert_eq!(at(5e-324, Activation::I1e), 0f64.to_bits());
    }

    /// `lgamma` and `digamma` from their pairs, in both builds, are the whole
    /// numbers' values: either side of where the pairs' recurrence stops, at
    /// the zeros' nearest floats -- one and two, `digamma`'s root, and the
    /// zeros left of zero -- in the series about zero and past where
    /// `lgamma` is taken as `p 2^n`, and at the ends of the range.
    #[test]
    fn gamma_values_are_the_whole_numbers_values() {
        let xs = [
            0.3,
            1.0 + power_of_two(-30),
            1.0 - power_of_two(-53),
            2.0 + power_of_two(-51),
            1.461_632_144_968_362_2,
            15.9,
            16.0,
            33.3,
            1e10,
            8.452_712_498_170_644e270,
            2.5e305,
            2.6e305,
            -0.3,
            -2.457_024_738_220_800_6,
            -2.747_682_646_727_412_7,
            -0.504_083_008_264_455_4,
            -1.573_498_473_162_390_4,
            -4_503_599_627_370_495.5,
            9.3e-10,
            -9.3e-10,
            1e-300,
            5e-324,
            -5e-324,
            1e-308,
        ];
        for kind in [Activation::Lgamma, Activation::Digamma] {
            for x in xs {
                let want = exact(x, kind, nearest_f64);
                let mut builds = vec![value::<false>(x, kind)];
                if super::super::fused() {
                    // SAFETY: the fused build runs only where the CPU has the
                    // fused multiply-add, which `fused` has seen.
                    builds.push(unsafe { fused_value(x, kind) });
                }
                for got in builds {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{kind:?}({x:e}) = {got:e}, wanted {want:e}"
                    );
                }
            }
        }
    }

    /// celu settles from its pairs on the value the whole numbers give, for
    /// either sign of `alpha`: about zero, through `expm1` and past it where
    /// `x / alpha` is far from zero either way, and where `alpha` or `x` lies
    /// outside the pairs' range.
    #[test]
    fn celu_values_are_the_whole_numbers_values() {
        let xs = [
            -0.3, -2.5, -1e-20, -1e-300, -36.0, -40.5, -50.0, -354.0, -700.0, -1e4, -5e-324,
            -1e300, 0.7,
        ];
        for alpha in [0.1, 1.5, 7.25, -0.5, -2.0, 1e-300, 3e300, -1e-300] {
            let kind = Activation::Celu { alpha };
            for x in xs {
                let want = exact(x, kind, nearest_f64);
                let mut builds = vec![value::<false>(x, kind)];
                if super::super::fused() {
                    // SAFETY: the fused build runs only where the CPU has the
                    // fused multiply-add, which `fused` has seen.
                    builds.push(unsafe { fused_value(x, kind) });
                }
                for got in builds {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "celu({x:e}, {alpha:e}) = {got:e}, wanted {want:e}"
                    );
                }
            }
        }
    }

    /// glu's gradient in its gate, `g a σ'(b)`, settles from its pairs on
    /// the value the whole numbers give: about zero, through the tails past
    /// 600 and 1000, and where `g a` leaves 2^±900 or the float64s outright
    /// though the product does not.
    #[test]
    fn gate_slopes_are_the_whole_numbers_values() {
        let points = [
            (0.0, 1.0, 1.0),
            (0.3, -1.7, 2.9),
            (-5.5, 3.0, 1e-3),
            (30.0, 1.0 + power_of_two(-52), 1.0 - power_of_two(-53)),
            (-36.7, 0.1, 0.7),
            (650.0, 2.0, -3.0),
            (-700.0, 1e300, 1e7),
            (1200.0, 1e300, 1e300),
            (2.0, 1e-200, 1e-200),
            (2.0, 1e-160, 1e-160),
            (100.0, 1e300, 1e30),
            (-1.5, 3e290, 4e20),
            (0.7, 5e-324, 3.0),
        ];
        for (b, g, a) in points {
            let want = exact_gate_slope(b, g, a);
            for got in [
                gate_slope::<false>(b, g, a),
                gate_slopes(&[b], &[g], &[a])[0],
            ] {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "g a σ'(b) at {b:e}, {g:e}, {a:e} = {got:e}, wanted {want:e}"
                );
            }
        }
    }

    /// `polygamma` of orders from two from its pairs, in both builds, is the
    /// whole numbers' value: either side of where the pairs' sum gives way to
    /// the series alone, at the highest order, and where the value leaves the
    /// floats' range at both ends.
    #[test]
    fn polygamma_values_are_the_whole_numbers_values() {
        let xs = [
            0.001, 0.5, 1.0, 3.3, 55.9, 56.1, 389.9, 390.1, 1e10, 1e300, 5e-324,
        ];
        for order in [2, 3, 7, 30, 100, 169] {
            let kind = Activation::Polygamma { order };
            for x in xs {
                let want = exact(x, kind, nearest_f64);
                let mut builds = vec![value::<false>(x, kind)];
                if super::super::fused() {
                    // SAFETY: the fused build runs only where the CPU has the
                    // fused multiply-add, which `fused` has seen.
                    builds.push(unsafe { fused_value(x, kind) });
                }
                for got in builds {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "polygamma({order}, {x:e}) = {got:e}, wanted {want:e}"
                    );
                }
            }
        }
    }

    /// `erfcx` from its pairs, in both builds, is the whole numbers' value:
    /// either side of 3, where the series gives way to the fraction, and of
    /// 27.5, where the fraction gives way to the asymptotic series, past
    /// where its next terms are under 2^-119 of the first, and below zero to
    /// where it overflows.
    #[test]
    fn erfcx_values_are_the_whole_numbers_values() {
        let xs = [
            0.3,
            -0.5,
            1.0,
            2.9999,
            3.0,
            8.0,
            27.4999,
            27.5,
            100.0,
            2f64.powi(60),
            1e300,
            f64::MAX,
            -3.0,
            -10.0,
            -26.6,
            -26.7,
            1e-300,
            -5e-324,
        ];
        for x in xs {
            let want = exact(x, Activation::Erfcx, nearest_f64);
            let mut builds = vec![value::<false>(x, Activation::Erfcx)];
            if super::super::fused() {
                // SAFETY: the fused build runs only where the CPU has the
                // fused multiply-add, which `fused` has seen.
                builds.push(unsafe { fused_value(x, Activation::Erfcx) });
            }
            for got in builds {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "erfcx({x:e}) = {got:e}, wanted {want:e}"
                );
            }
        }
        let at = |x: f64| value::<false>(x, Activation::Erfcx).to_bits();
        assert_eq!(at(0.0), 1f64.to_bits());
        assert_eq!(at(f64::INFINITY), 0f64.to_bits());
        assert_eq!(at(f64::NEG_INFINITY), f64::INFINITY.to_bits());
        assert_eq!(at(-27.5), f64::INFINITY.to_bits());
    }

    /// `erfinv` from its pairs, in both builds, is the whole numbers' value:
    /// either side of 3, where `erf`'s series gives way to `erfc`'s fraction,
    /// beside one, either side of where it turns linear, and among the
    /// subnormals.
    #[test]
    fn erfinv_values_are_the_whole_numbers_values() {
        let xs = [
            0.3,
            -0.75,
            0.5,
            0.842_700_792_949_714_9,
            0.999_977_909_503_001_4,
            0.999_977_909_503_001_5,
            0.9999,
            1.0 - power_of_two(-53),
            -(1.0 - power_of_two(-52)),
            power_of_two(-499) * 1.5,
            power_of_two(-500),
            1e-300,
            -5e-324,
        ];
        for x in xs {
            let want = exact(x, Activation::Erfinv, nearest_f64);
            let mut builds = vec![value::<false>(x, Activation::Erfinv)];
            if super::super::fused() {
                // SAFETY: the fused build runs only where the CPU has the
                // fused multiply-add, which `fused` has seen.
                builds.push(unsafe { fused_value(x, Activation::Erfinv) });
            }
            for got in builds {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "erfinv({x:e}) = {got:e}, wanted {want:e}"
                );
            }
        }
        for (x, want) in [
            (0.0, 0.0f64),
            (-0.0, -0.0),
            (1.0, f64::INFINITY),
            (-1.0, f64::NEG_INFINITY),
        ] {
            let got = value::<false>(x, Activation::Erfinv);
            assert_eq!(got.to_bits(), want.to_bits(), "{x}");
        }
        assert!(value::<false>(1.5, Activation::Erfinv).is_nan());
        assert!(value::<false>(f64::NAN, Activation::Erfinv).is_nan());
    }

    /// `sinc` from its pairs, in both builds, is the whole numbers' value:
    /// either side of a half, where the series and the quotient meet, beside
    /// the whole numbers, where it is near zero, near the top of its pairs'
    /// range, and below where it rounds to one.
    #[test]
    fn sinc_values_are_the_whole_numbers_values() {
        let step =
            |x: f64, up: bool| f64::from_bits(if up { x.to_bits() + 1 } else { x.to_bits() - 1 });
        let mut xs = vec![
            0.3,
            -0.75,
            2.5,
            1.0 + 1e-9,
            7.0 - 1e-12,
            1e-8,
            -3e-4,
            123_456.789,
            2.5e15 + 0.5,
            power_of_two(-27),
        ];
        for mark in [0.5, 1.0, 1.5, 2.0] {
            xs.extend([step(mark, true), step(mark, false)]);
        }
        for x in xs {
            let want = exact(x, Activation::Sinc, nearest_f64);
            let mut builds = vec![value::<false>(x, Activation::Sinc)];
            if super::super::fused() {
                // SAFETY: the fused build runs only where the CPU has the
                // fused multiply-add, which `fused` has seen.
                builds.push(unsafe { fused_value(x, Activation::Sinc) });
            }
            for got in builds {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "sinc({x:e}) = {got:e}, wanted {want:e}"
                );
            }
        }
        for (x, want) in [
            (0.0, 1.0f64),
            (3.0, 0.0),
            (-1e300, 0.0),
            (f64::INFINITY, 0.0),
            (1e-10, 1.0),
        ] {
            assert_eq!(
                value::<false>(x, Activation::Sinc).to_bits(),
                want.to_bits(),
                "{x}"
            );
        }
    }

    /// `logit` from its pairs, in the build with the fused multiply-add and
    /// in the one without, is the whole numbers' value: either side of the
    /// quarter marks where its forms meet, beside a half, where the answer
    /// is tiny, next to both ends and among the subnormals.
    #[test]
    fn logit_values_are_the_whole_numbers_values() {
        let step =
            |x: f64, up: bool| f64::from_bits(if up { x.to_bits() + 1 } else { x.to_bits() - 1 });
        let mut xs = vec![
            0.3,
            0.7,
            0.1,
            0.9,
            1e-5,
            1.0 - 1e-5,
            1e-300,
            power_of_two(-1074),
            power_of_two(-1022),
            1.0 - power_of_two(-53),
            power_of_two(-53),
        ];
        for mark in [0.25, 0.5, 0.75] {
            xs.extend([mark, step(mark, true), step(mark, false)]);
        }
        for x in xs {
            let want = exact(x, Activation::Logit, nearest_f64);
            let mut builds = vec![value::<false>(x, Activation::Logit)];
            if super::super::fused() {
                // SAFETY: the fused build runs only where the CPU has the
                // fused multiply-add, which `fused` has seen.
                builds.push(unsafe { fused_value(x, Activation::Logit) });
            }
            for got in builds {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "logit({x:e}) = {got:e}, wanted {want:e}"
                );
            }
        }
        assert_eq!(value::<false>(0.5, Activation::Logit).to_bits(), 0);
        assert_eq!(exact(0.5, Activation::Logit, nearest_f64).to_bits(), 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn fused_slope_at(x: f64, g: f64, kind: Activation) -> f64 {
        slope_at::<true>(x, g, kind)
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn fused_slope_at(x: f64, g: f64, kind: Activation) -> f64 {
        slope_at::<true>(x, g, kind)
    }

    /// `sin`, `cos`, `tan` and their inverses from their pairs, in the build
    /// with the fused multiply-add and in the one without, are the whole
    /// numbers' values: about multiples of `π / 2`, past 2^30, where `2/π`
    /// takes over the reduction, and at the float nearest a multiple of `π /
    /// 2` of all; and for the inverses beside the sixteenths their tangents
    /// start from, about `1 / √2`, where they change sides, and next to one.
    #[test]
    fn circular_values_are_the_whole_numbers_values() {
        let turns = [
            0.5,
            2.0,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            4.71238898038469,
            355.0,
            power_of_two(-26),
            power_of_two(30),
            power_of_two(30) - 1.0,
            1e22,
            6381956970095103.0 * power_of_two(797),
            1e300,
            f64::MAX,
        ];
        let tangents = [
            power_of_two(-26),
            1e-5,
            0.03125,
            0.5,
            1.0,
            1.0 + power_of_two(-52),
            2.0,
            15.96875,
            1e10,
            power_of_two(53) - 1.0,
            1e300,
        ];
        let sines = [
            1e-300,
            power_of_two(-26),
            1e-5,
            0.5,
            std::f64::consts::FRAC_1_SQRT_2 - power_of_two(-53),
            std::f64::consts::FRAC_1_SQRT_2,
            0.99,
            1.0 - power_of_two(-53),
        ];
        let cases: [(Activation, &[f64]); 6] = [
            (Activation::Sin, &turns),
            (Activation::Cos, &turns),
            (Activation::Tan, &turns),
            (Activation::Atan, &tangents),
            (Activation::Asin, &sines),
            (Activation::Acos, &sines),
        ];
        for (kind, points) in cases {
            for x in points.iter().flat_map(|&x| [x, -x]) {
                let want = exact(x, kind, nearest_f64);
                let mut builds = vec![value::<false>(x, kind)];
                if super::super::fused() {
                    // SAFETY: as in `fused_slope_at`.
                    builds.push(unsafe { fused_value(x, kind) });
                }
                for got in builds {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{kind:?} at {x:e}: {got:e} against {want:e}"
                    );
                }
            }
        }
    }

    /// `cbrt` from its pair, in both builds, is the float the cubes of the
    /// halfway points beside it settle: at exact cubes of floats, at the
    /// ends of the range, where the root is taken 2^333 nearer one, and
    /// between them.
    #[test]
    fn cube_roots_are_the_whole_numbers_values() {
        for x in [
            8.0,
            27.0,
            0.125,
            2.0,
            3.0,
            0.1,
            1.0 + power_of_two(-52),
            1e-300,
            power_of_two(-1074),
            power_of_two(-901),
            power_of_two(901),
            1e300,
            f64::MAX,
        ]
        .into_iter()
        .flat_map(|x| [x, -x])
        {
            let want = exact(x, Activation::Cbrt, nearest_f64);
            let mut builds = vec![value::<false>(x, Activation::Cbrt)];
            if super::super::fused() {
                // SAFETY: as in `fused_slope_at`.
                builds.push(unsafe { fused_value(x, Activation::Cbrt) });
            }
            for got in builds {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "cbrt({x:e}): {got:e} against {want:e}"
                );
            }
        }
        assert_eq!(value::<false>(-27.0, Activation::Cbrt), -3.0);
        assert_eq!(
            value::<false>(power_of_two(-1074), Activation::Cbrt),
            power_of_two(-358)
        );
    }

    #[test]
    fn root_slopes_settle_as_their_whole_numbers_do() {
        // Positive finite `x` of every size, subnormals among them, and `g`
        // of either sign and every size: each pair's settled product against
        // the whole numbers', in both builds.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4000 {
            let x = f64::from_bits(next() % 0x7ff0_0000_0000_0000).max(power_of_two(-1074));
            let g = f64::from_bits(next() % 0x7ff0_0000_0000_0000).max(power_of_two(-1074));
            let g = if next() % 2 == 0 { g } else { -g };
            for cube in [false, true] {
                let want = exact_root_slope(x, g, cube, nearest_f64);
                let mut builds = vec![root_slope_at::<false>(x, g, cube)];
                #[cfg(target_arch = "x86_64")]
                if super::super::fused() {
                    // SAFETY: avx2 and fma were detected on this CPU.
                    builds.push(unsafe { root_slope_fma(x, g, cube) });
                }
                for got in builds {
                    assert_eq!(got.to_bits(), want.to_bits(), "x={x:e} g={g:e} cube={cube}");
                }
            }
        }
        // A square root that is a float: `1 / (2 * 3)` and `-1 / (2 * 27)`.
        assert_eq!(root_slope_of(9.0, 1.0, false), 1.0 / 6.0);
        assert_eq!(root_slope_of(9.0, 1.0, true), -1.0 / 54.0);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn fused_value(x: f64, kind: Activation) -> f64 {
        value::<true>(x, kind)
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn fused_value(x: f64, kind: Activation) -> f64 {
        value::<true>(x, kind)
    }
}
