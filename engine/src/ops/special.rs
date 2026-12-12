// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The special functions: a named kernel and a named derivative each.
//!
//! `exp2`, `logit`, `sinc`, `lgamma`, `digamma` and `erfinv` have nothing in
//! common except their shape -- one value per element, one chain rule per
//! element -- which is the shape the activation units already run on. So they
//! borrow that skeleton rather than restating the dtype dispatch, the buffer
//! walk and the gradient node six more times, and what is written here is only
//! the mathematics: the function, its derivative, and the reason each is
//! evaluated the way it is.
//!
//! Two of them are worth reading closely. `sinc` cannot differentiate itself
//! from its own quotient near zero, so it switches to the series there;
//! `digamma` needs `trigamma` for its gradient, and nothing in the crate's
//! dependencies has one.

use crate::tensor::TensorData;
use crate::{
    error::{MinitensorError, Result},
    ops::activation::units::{
        UnitGradKernel, UnitKernel, UnitParams, unary_unit_called, unary_unit_from_data_called,
        unit_grad_kernel, unit_kernel,
    },
    ops::arithmetic::exact_sum::Activation,
    tensor::{DataType, Tensor},
};
use libm::erfc;
// `erf_inverse` from the AS241 quantile in `ops::gaussian` -- see there for
// why the inverse error function is spelled through the normal quantile's
// lower tail. It replaced `statrs`, whose only other use was the
// truncated-normal sampler.
use crate::ops::arithmetic::extended::{PI as PI_PAIR, Pair, sin_cos_pi};
use crate::ops::gaussian::{erf_inverse as erf_inv, erf_inverse_estimate};
use std::f64::consts::{FRAC_2_SQRT_PI, LN_2, PI};

mod reflection;

/// Defines a [`UnitKernel`] from a single `f64` body, with the `f32` arm
/// widening, evaluating there, and rounding once at the end.
///
/// The functions below that reach for this one are the ones whose kernel comes
/// from a library that only offers `f64`. Rounding a correctly-rounded `f64`
/// answer down to `f32` is within half an ulp of the `f32` answer, which is
/// better than a native `f32` implementation of a special function usually
/// manages, so this is the accurate arm rather than a fallback.
macro_rules! wide_kernel {
    ($(#[$meta:meta])* $name:ident, |$x:pat_param, $p:pat_param| $body:expr) => {
        $(#[$meta])*
        const $name: UnitKernel = {
            #[inline(always)]
            fn wide($x: f64, $p: UnitParams<f64>) -> f64 {
                $body
            }
            #[inline(always)]
            fn narrow(x: f32, p: UnitParams<f32>) -> f32 {
                wide(x as f64, [p[0] as f64, p[1] as f64]) as f32
            }
            (narrow, wide)
        };
    };
}

/// [`wide_kernel!`] for a chain rule, which also takes the incoming gradient.
macro_rules! wide_grad_kernel {
    ($(#[$meta:meta])* $name:ident, |$x:pat_param, $g:pat_param, $p:pat_param| $body:expr) => {
        $(#[$meta])*
        const $name: UnitGradKernel = {
            #[inline(always)]
            fn wide($x: f64, $g: f64, $p: UnitParams<f64>) -> f64 {
                $body
            }
            #[inline(always)]
            fn narrow(x: f32, g: f32, p: UnitParams<f32>) -> f32 {
                wide(x as f64, g as f64, [p[0] as f64, p[1] as f64]) as f32
            }
            (narrow, wide)
        };
    };
}

// --- cbrt ------------------------------------------------------------------

unit_kernel!(
    /// The real cube root. Float32 goes through the vectorized kernel and
    /// float64 through the exact one, and neither reaches this arm; see
    /// [`cbrt`].
    CBRT,
    |x, _p| x.cbrt()
);
unit_grad_kernel!(
    /// `d/dx x^(1/3) = 1 / (3 x^(2/3))`, written through the root rather than
    /// through a second fractional power so it is defined for a negative `x`
    /// -- and infinite at zero, where the curve is vertical and that is the
    /// honest answer. A float64 gradient is rounded once, with `g`, in
    /// `ops::arithmetic`.
    CBRT_D = Activation::Cbrt,
    |x, g, _p| {
        let root = x.cbrt();
        g / (3.0 * root * root)
    }
);

/// The real cube root, element-wise.
///
/// Not `x ** (1 / 3)`, which is NaN for every negative value: no real branch
/// of a fractional power exists there. This takes the root of the magnitude
/// and puts the sign back, which is the real root every real number has.
///
/// That used to be four passes of Python -- a `sign`, an `abs`, a `pow` and a
/// multiply, with three full-size temporaries -- and it is one kernel now.
/// Float32 takes the root in float64, from a guess off the bits and two
/// Halley steps, and narrows it once; a root beside a float32 halfway point,
/// where the narrowing could go the other way, is taken from the exact value,
/// so that each is the float32 nearest the exact root.
///
/// Float64 has no wider type to borrow that trick from. Each value is the
/// float nearest the exact root: the platform's root and one Newton step on
/// its exact residual, settled by a bound, and where the bound cannot say,
/// the float whose neighbouring halfway points' cubes enclose `x`, compared
/// exactly. `f64::cbrt` it replaces was an ulp out at one input in a few
/// thousand.
pub fn cbrt(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, cbrt(&widened));
    }
    let values = match tensor.dtype() {
        DataType::Float32 => crate::ops::activation::cbrt_f32(tensor)?,
        DataType::Float64 => crate::ops::activation::activation_f64(tensor, Activation::Cbrt)?,
        _ => return unary_unit_called(tensor, "cbrt", CBRT, CBRT_D, [0.0; 2]),
    };
    unary_unit_from_data_called(tensor, "cbrt", values, CBRT_D, [0.0; 2])
}

// --- exp2 ------------------------------------------------------------------

unit_kernel!(
    /// `2^x`. Float64 takes `libm`'s base-2 exponential; float32 goes
    /// through the vectorized `exp` kernel scaled by `ln 2` and never reaches
    /// this arm. See [`exp2`].
    EXP2,
    |x, _p| x.exp2()
);
unit_grad_kernel!(
    /// `d/dx 2^x = 2^x ln 2`, with `ln 2` the float64 constant whatever the
    /// tensor's dtype: as a parameter it arrived rounded to a float32 tensor's
    /// width, which put a float32 slope an ulp out for one input in ten.
    ///
    /// The slope is below the top of float64 for `x` up to 1024.53, where
    /// `2^x` overflows from 1024: past 1023 it is taken as `2^(x - 1)` times
    /// `2 ln 2`, which `x - 1` exact keeps in range.
    EXP2_D = Activation::Exp2,
    |x, g, _p| {
        let slope = if x > 1023.0 {
            (x - 1.0).exp2() * (2.0 * LN_2)
        } else {
            x.exp2() * LN_2
        };
        g * slope
    }
);

/// `2^x`, element-wise.
///
/// Float32 goes through `ops::simd::transcendental`'s `exp` kernel with the
/// argument scaled by `ln 2`, which this used to say it avoided on purpose:
/// `exp(x * ln 2)` "rounds the exponent before using it". In float32 that is
/// true. The kernel forms the product in float64, where `ln 2` carries 29 bits
/// more than the float32 answer can hold, so the only rounding left is the
/// narrowing at the end; and where the float64 lies beside a float32 halfway
/// point, which that narrowing could take the wrong way, the kernel settles
/// the value exactly. Each result is the float32 nearest `2^x` on all 2^32
/// inputs, where `exp2f` misses 168,364.
///
/// `exp2(-150)` is such a point, the tie itself: `2^-150` is exactly half of
/// `2^-149`, the smallest float32 subnormal, so the correctly rounded answer
/// is zero by round-half-to-even, where the float64 product lands a hair
/// above the tie and would round up to `2^-149`.
///
/// It is also about 3x faster.
///
/// Float64's values are each the float nearest the exact one, from a pair of
/// floats where a bound on it settles that and in whole numbers where it
/// does not.
pub fn exp2(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, exp2(&widened));
    }
    let values = match tensor.dtype() {
        DataType::Float32 => crate::ops::activation::exp2_f32(tensor)?,
        DataType::Float64 => crate::ops::activation::activation_f64(tensor, Activation::Exp2)?,
        _ => return unary_unit_called(tensor, "exp2", EXP2, EXP2_D, [0.0; 2]),
    };
    unary_unit_from_data_called(tensor, "exp2", values, EXP2_D, [0.0; 2])
}

// --- logit -----------------------------------------------------------------

/// `d/dx logit(x) = 1 / (x(1 - x))` times the incoming gradient, and zero
/// wherever the clamp took over: there the output does not vary with the
/// input at all. A float64 slope is `Activation::Logit`'s, rounded once,
/// which the backward takes it to; a float32 one the float64 quotient,
/// within a few ulps of the exact one, narrowed once, and the exact
/// quotient's float32 beside a float32 halfway point.
const LOGIT_D: UnitGradKernel = {
    #[inline(always)]
    fn narrow(x: f32, g: f32, p: UnitParams<f32>) -> f32 {
        if !p[0].is_nan() && (x < p[0] || x > 1.0 - p[0]) {
            return 0.0;
        }
        let wide = wide(f64::from(x), f64::from(g), [f64::NAN; 2]);
        crate::ops::simd::narrowed_near(wide, || {
            crate::ops::arithmetic::exact_sum::activation_slope_f32(x, g, Activation::Logit)
        })
    }
    #[inline(always)]
    fn wide(x: f64, g: f64, p: UnitParams<f64>) -> f64 {
        if !p[0].is_nan() && (x < p[0] || x > 1.0 - p[0]) {
            0.0
        } else {
            g / (x * (1.0 - x))
        }
    }
    (narrow, wide)
};

/// Each value's logit, clamped first, the float nearest the exact value:
/// in float64 by `Activation::Logit`, from pairs settled by a bound and in
/// whole numbers where the bound cannot say; a float32 clamped at its own
/// width, where its gradient tests the same bounds, and its float64 value
/// narrowed once, the exact value's float32 where that lies halfway
/// between two.
fn logit_values(tensor: &Tensor, clamp: f64) -> Result<TensorData> {
    use crate::ops::arithmetic::exact_sum::{activation_values, activation_values_f32};
    let missing = || MinitensorError::internal_error("logit: dtype does not match the data");
    match tensor.dtype() {
        DataType::Float32 => {
            let input = tensor.data().as_f32_slice().ok_or_else(missing)?;
            let eps = clamp as f32;
            let clamped: Vec<f64> = (input.iter())
                .map(|&x| {
                    f64::from(if clamp.is_nan() {
                        x
                    } else {
                        x.clamp(eps, 1.0 - eps)
                    })
                })
                .collect();
            Ok(TensorData::from_vec::<f32>(
                activation_values_f32(&clamped, Activation::Logit),
                DataType::Float32,
                tensor.device(),
            ))
        }
        DataType::Float64 => {
            let input = tensor.data().as_f64_slice().ok_or_else(missing)?;
            let values = if clamp.is_nan() {
                activation_values(input, Activation::Logit)
            } else {
                let clamped: Vec<f64> = (input.iter())
                    .map(|&x| x.clamp(clamp, 1.0 - clamp))
                    .collect();
                activation_values(&clamped, Activation::Logit)
            };
            Ok(TensorData::from_vec::<f64>(
                values,
                DataType::Float64,
                tensor.device(),
            ))
        }
        other => Err(MinitensorError::invalid_operation(format!(
            "logit is only supported for floating point tensors, got {other}"
        ))),
    }
}

/// `log(input / (1 - input))`, the inverse of `sigmoid`.
///
/// `eps` clamps the input into `[eps, 1 - eps]` before the logarithm, which
/// bounds the result for a probability that has rounded to 0 or 1. Without it
/// those give infinities, and anything outside `[0, 1]` gives NaN.
///
/// Each value is the float nearest the exact logit of the clamped input,
/// and each float64 gradient the float nearest `g / (x (1 - x))`. Taken as
/// `log(x / (1 - x))`, or through `log1p` near a half, the quotient and the
/// logarithm each rounded, and a quarter of the float64 values were an ulp
/// out.
pub fn logit(tensor: &Tensor, eps: Option<f64>) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, logit(&widened, eps));
    }
    let clamp = match eps {
        None => f64::NAN,
        // A NaN eps is refused along with the out-of-range ones: it compares
        // false against both bounds, so the negation catches it, and "not a
        // number" is not the same request as "no clamp".
        Some(eps) if !(0.0..=0.5).contains(&eps) => {
            return Err(MinitensorError::invalid_argument(format!(
                "logit requires eps in [0, 0.5], got {eps}"
            )));
        }
        Some(eps) => eps,
    };
    let values = logit_values(tensor, clamp)?;
    unary_unit_from_data_called(tensor, "logit", values, LOGIT_D, [clamp, 0.0])
}

// --- sinc ------------------------------------------------------------------

/// `x` reduced mod 2 into `[-1, 1]`, exactly, with no rounding call.
///
/// Adding and subtracting `2^p` (`p` the mantissa width, signed as `x / 2`)
/// rounds `x / 2` to an integer in the floating-point unit's own rounding, so
/// this is two adds and a select a lane and vectorizes. `round` instead is a
/// libm call on the baseline target, which kept the whole kernel scalar and
/// made `sinc` twice as slow as the unreduced form it replaced. Past `2^p`,
/// `x / 2` is an integer already, so `x` is even and the remainder is 0.
#[inline(always)]
fn reduced_mod_two<T: num_traits::Float>(x: T) -> T {
    let big = T::one() / T::epsilon();
    let half = x * (T::one() + T::one()).recip();
    let shift = big.copysign(half);
    let nearest = (half + shift) - shift;
    if half.abs() >= big {
        T::zero()
    } else {
        x - (nearest + nearest)
    }
}

/// [`reduced_mod_two`] folded into `[-1/2, 1/2]` by `sin(pi r) = sin(pi (1 - r))`.
///
/// Both candidates are formed and one is selected, so the loop it sits in
/// vectorizes; branching on which half `r` lies in mispredicts on most data.
#[inline(always)]
fn folded_for_sin<T: num_traits::Float>(r: T) -> T {
    let half = (T::one() + T::one()).recip();
    let mirrored = T::one().copysign(r) - r;
    if r.abs() > half { mirrored } else { r }
}

/// `sin(pi x) / (pi x)` over a whole tensor, and `1` at the origin, where the
/// quotient is `0 / 0` but the limit is not. At the infinities the value is
/// its limit, 0.
///
/// The sine is of `pi` times `x` reduced mod 2, not of `pi * x`: that product
/// is rounded before the sine sees it, so at an integer the sine was of a
/// near-multiple of pi rather than of one, and `sinc(50)` came out 6e-18
/// where it is 0. The reduction is exact, and it also keeps the digits a large
/// argument loses in the product. The quotient loses nothing near zero --
/// `sin(u)` and `u` agree there to the last bit -- which is why only the
/// derivative below needs a series.
///
/// A block at a time, the sines and then the quotients, in float64: a
/// float32 tensor is taken through float64 and narrowed once at the end.
fn sinc_values(tensor: &Tensor) -> Result<TensorData> {
    use crate::ops::map::{outputs_per_task, par_out_chunks};
    let missing = || MinitensorError::internal_error("sinc: dtype does not match the data");
    if tensor.dtype() == DataType::Float32 {
        // In float64 and narrowed once: in float32 the product with pi, the
        // sine and the quotient each rounded, and a third of the values were
        // an ulp out.
        let wide = sinc_values(&tensor.astype(DataType::Float64)?)?;
        let values = wide.as_f64_slice().ok_or_else(missing)?;
        let narrow = values.iter().map(|&value| value as f32).collect();
        return Ok(TensorData::from_vec::<f32>(
            narrow,
            DataType::Float32,
            tensor.device(),
        ));
    }
    if tensor.dtype() != DataType::Float64 {
        return Err(MinitensorError::invalid_operation(format!(
            "sinc needs a floating-point tensor, got {:?}",
            tensor.dtype()
        )));
    }
    let tensor = tensor.contiguous()?;
    let xs = tensor.data().as_f64_slice().ok_or_else(missing)?;
    let mut out = vec![0f64; xs.len()];
    par_out_chunks(&mut out, outputs_per_task(1), &|offset, block| {
        let x = &xs[offset..offset + block.len()];
        // sinc is even, and each value is taken at its magnitude, so that
        // `sinc(-x)` is `sinc(x)` to the bit: the zeros at the whole numbers
        // had the sign of their argument.
        for (o, &v) in block.iter_mut().zip(x) {
            *o = (PI * folded_for_sin(reduced_mod_two(v.abs()))).sin();
        }
        for (o, &v) in block.iter_mut().zip(x) {
            let v = v.abs();
            let quotient = *o / (PI * v);
            *o = if v == 0.0 {
                1.0
            } else if v.is_infinite() {
                0.0
            } else {
                quotient
            };
        }
    });
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

/// `g` times `sinc`'s slope, `(cos(pi x) - sinc(x)) / x`, as pairs and
/// rounded once: within half an ulp but where the exact value lies within
/// 2^-100 of it of a midpoint, or the input within a hundredth of an ulp of
/// one of the slope's zeros.
///
/// The two terms agree near the origin, where their difference is `-u^2 / 3`
/// for `u = pi x`, and again near the zeros away from it, where `tan(pi x)`
/// is `pi x`: at 1.4303, 2.4590, ... and then just short of each half-integer.
/// As float64 the difference there was what the terms' roundings left of it:
/// up to 7e14 ulps out at the inputs nearest the zeros, and a few ulps for
/// some distance either side. Here the slope is `(u cos(pi x) - sin(pi x)) /
/// (u x)` in pairs: the sine and cosine of `pi r` for the exact `r = x mod 2`,
/// from [`sin_cos_pi`], and `u` the pair `pi x`.
///
/// Below `|u| = 0.1`, where the pairs' own 2^-104 would show beside `u^2`,
/// the series `-(pi^2 x / 3) (1 - u^2/10 + u^4/280 - u^6/15120 + u^8/1330560
/// - u^10/172972800)` takes over, the leading product a pair and the rest, at
/// most a thousandth of it, float64. Its first dropped term is `42 u^12 / 15!`
/// of the whole, 3e-23 at the cutoff; the four-term series this was dropped
/// `u^8 / 1330560`, 7.5e-15 there, which was some sixty ulps.
#[inline(always)]
fn sinc_slope<const FMA: bool>(x: f64, g: f64) -> f64 {
    let u = PI * x;
    let slope = if u.abs() < 0.1 {
        let s = u * u;
        let w = s
            * (-0.1
                + s * (1.0 / 280.0
                    + s * (-1.0 / 15120.0 + s * (1.0 / 1_330_560.0 - s / 172_972_800.0))));
        let lead = PI_SQUARED_THIRD.mul::<FMA>(Pair(-x, 0.0));
        lead.add(Pair(lead.0 * w, 0.0))
    } else {
        let r = reduced_mod_two(x);
        let f = folded_for_sin(r);
        if f == 0.0 {
            // A whole number -- as every float past 2^52 is -- or infinite:
            // `sin(pi x)` is 0 and `cos(pi x)` is 1 or -1, so the slope is
            // that over `x`.
            let cosine = if r == 0.0 { 1.0 } else { -1.0 };
            return (cosine * g) / x;
        }
        let (sine, cosine) = sin_cos_pi::<FMA>(f);
        let cosine = if r.abs() > 0.5 { cosine.neg() } else { cosine };
        let u = PI_PAIR.mul::<FMA>(Pair(x, 0.0));
        let numerator = u.mul::<FMA>(cosine).add(sine.neg());
        numerator.div::<FMA>(u.mul::<FMA>(Pair(x, 0.0)))
    };
    slope.times_rounded::<FMA>(g)
}

/// `pi^2 / 3` as a pair: the leading coefficient of [`sinc_slope`]'s series.
const PI_SQUARED_THIRD: Pair = Pair(3.289_868_133_696_453, 6.081_344_700_796_952e-17);

unit_grad_kernel!(
    /// `d/dx sinc(x)`, by [`sinc_slope`], with the fused multiply-add where the
    /// CPU has it. The constants are float64 whatever the tensor's dtype: as
    /// parameters they arrived rounded to a float32 tensor's width, 3e-8 of
    /// them, and near the slope's zeros that was all of a float32 slope.
    SINC_D,
    |x, g, _p| crate::ops::arithmetic::extended::fused!(sinc_slope(x: f64, g: f64) -> f64)
);

/// `sin(pi * input) / (pi * input)`, taken as `1` at zero.
pub fn sinc(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, sinc(&widened));
    }
    let values = sinc_values(tensor)?;
    unary_unit_from_data_called(tensor, "sinc", values, SINC_D, [0.0; 2])
}

// --- lgamma and digamma ----------------------------------------------------

wide_kernel!(
    /// `log |gamma(x)|`, which stays finite where `gamma` itself overflows:
    /// `gamma(200)` is past the top of float64 and its logarithm is 857.
    LGAMMA,
    |x, _p| lgamma_scalar(x)
);

/// `log |gamma(x)|`.
///
/// Below minus one, away from the poles, by the reflection formula carried
/// past float64's precision: in float64 its terms cancel next to each zero
/// `lgamma` has there -- two between each pair of integers, out to where
/// they come closer to the integers than a float64 can -- and the answer was
/// what they rounded, 16% low at the float nearest the zero at -2.457 and up
/// to 17000 ulps out across (-3, -2). Elsewhere `libm`'s, within a few ulps.
fn lgamma_scalar(x: f64) -> f64 {
    if x < -1.0 && x.floor() != x {
        return reflection::lgamma_reflected(x);
    }
    libm::lgamma(x)
}
wide_grad_kernel!(
    /// `d/dx log gamma(x) = digamma(x)`, which is the definition of digamma.
    LGAMMA_D,
    |x, g, _p| g * digamma_scalar(x)
);
wide_kernel!(
    /// `digamma(x)`, the logarithmic derivative of the gamma function.
    DIGAMMA,
    |x, _p| digamma_scalar(x)
);
wide_grad_kernel!(
    /// `d/dx digamma(x) = trigamma(x)`.
    DIGAMMA_D,
    |x, g, _p| g * trigamma(x)
);

/// The Bernoulli numbers `B_2j` for `j = 1..=7`, which are the coefficients of
/// the Euler-Maclaurin expansion below and the only constants it needs.
const BERNOULLI: [f64; 7] = [
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
    7.0 / 6.0,
];

/// Where the recurrence stops and the expansion below takes over, for a zeta
/// of order `s`.
///
/// Where the first term the expansion drops falls under 2^-56 of its leading
/// one, from 12.9 at order two to 201 at order a hundred. The expansion's
/// terms carry a rising factorial in `s`, so the argument has to lead the
/// order; `s + 7`, which this was, left that term at 1e-13 for order eleven,
/// 600 ulps of `polygamma(10, x)`.
fn expansion_threshold(s: f64) -> f64 {
    2.0 * s + 12.0
}

/// `zeta(s, a)` divided by `a^-s`, for an `a` already large enough, by
/// Euler-Maclaurin.
///
/// The expansion is
/// `a^(1-s)/(s-1) + 1/(2 a^s) + sum_j B_2j/(2j)! (s)_(2j-1) a^-(s+2j-1)`,
/// where `(s)_m` is the rising factorial. Dividing it by the scale of its
/// leading term leaves every term of order one, which is the point: at a high
/// order, `a^-s` underflows long before the answer does, and the factorial in
/// front of it would have restored the scale had there been anything left to
/// restore. Kept apart, the two are combined in the exponent instead.
fn hurwitz_bracket(s: f64, a: f64) -> f64 {
    let mut total = a / (s - 1.0) + 0.5;
    let mut rising = s;
    let mut factorial = 1.0;
    for (index, bernoulli) in BERNOULLI.iter().enumerate() {
        let two_j = 2.0 * (index as f64 + 1.0);
        factorial *= two_j * (two_j - 1.0);
        total += bernoulli / factorial * rising * a.powf(-(two_j - 1.0));
        rising *= (s + two_j - 1.0) * (s + two_j);
    }
    total
}

/// `n!` for `n` up to 170, the last that is finite, as the double nearest it.
///
/// Built once, with each product's rounding carried: a hundred plain
/// multiplications leave it several ulps out, and every `polygamma` element
/// used to multiply it out again for itself.
fn factorial(n: u32) -> f64 {
    static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![1.0, 1.0];
        let (mut high, mut low) = (1.0f64, 0.0f64);
        for k in 2..=170u32 {
            let k = f64::from(k);
            let product = high * k;
            // The rounding of `high * k`, exactly; `mul_add` cannot overflow
            // where splitting the factors in halves would, near the top.
            low = high.mul_add(k, -product) + low * k;
            high = product;
            table.push(high + low);
        }
        table
    })[n as usize]
}

/// `polygamma(order, x)` for an order of one or more and a positive argument:
/// `(-1)^(n+1) n! zeta(n + 1, x)`, by the recurrence up to
/// [`expansion_threshold`] and the expansion past it, summed from the far end
/// with every rounding carried.
///
/// Each term is `n! (x + k)^-s`, and three things about it decide the error.
/// `x + k` rounds, and raised to the power that comes out `s` times over, so it
/// is taken as a sum and the rounding it leaves, `hi + lo`, and the term is
/// `hi^-s (1 - s lo / hi)`. The power is `powf`, rounded about once. And `n!`
/// goes in as `(n! hi^(-s/2)) hi^(-s/2)`, which underflows only where the
/// answer does: `hi^-s` alone vanishes long before `n! hi^-s`.
///
/// What this replaced scaled every term by `|x|^-s` and restored the scale as
/// `exp(lgamma(s) - s ln x)`. The ratios in the sum carried their rounding `s`
/// times and the exponential its argument's, and between them `polygamma` was
/// 27 ulps out at order three and 600 at order ten; it is now within four.
fn polygamma_series(order: u32, x: f64) -> f64 {
    let sign = if order.is_multiple_of(2) { -1.0 } else { 1.0 };
    let s = f64::from(order + 1);
    let factorial = factorial(order);
    let threshold = expansion_threshold(s);
    let steps = if x < threshold {
        (threshold - x).ceil()
    } else {
        0.0
    };
    // `n! (x + k)^-s`, times `scale` before the second half of the power.
    // The tail's scale is the expansion's bracket, near `x / (s - 1)` and so
    // large exactly where the power is small: applied after it, the product
    // went subnormal first and came back 1e-7 out from 5.8e-308.
    let term = |k: f64, scale: f64| {
        let hi = x + k;
        let back = hi - x;
        let lo = (x - (hi - back)) + (k - back);
        let half = hi.powf(-0.5 * s);
        ((factorial * half) * scale) * half * (1.0 - s * lo / hi)
    };
    let mut total = term(steps, hurwitz_bracket(s, x + steps));
    let mut carried = 0.0;
    let mut k = steps - 1.0;
    while k >= 0.0 {
        let next = term(k, 1.0);
        let sum = total + next;
        let back = sum - total;
        carried += (total - (sum - back)) + (next - back);
        total = sum;
        k -= 1.0;
    }
    // An infinite answer -- `x` so small its first term overflows -- is the
    // answer, and its compensation `inf - inf`.
    if total.is_infinite() {
        return sign * total;
    }
    sign * (total + carried)
}

// --- digamma ---------------------------------------------------------------

/// The positive root of `digamma`, in two pieces.
///
/// `1.4616...` is not a double, and near the root the subtraction is the whole
/// answer: `x - 1.4616321449683622` throws away the 9.5e-17 that double
/// misses, against a difference that may itself be of that size. Taking the
/// missing part off separately keeps it.
const DIGAMMA_ROOT_HI: f64 = 1.4616321449683622;
const DIGAMMA_ROOT_LO: f64 = 9.549995429965697e-17;

/// Where the series below is used: from just under one to two, so that every
/// other positive argument below [`DIGAMMA_ASYMPTOTIC_MIN`] reaches it in one
/// step up or in steps down.
///
/// A narrower window around the root left the arguments either side of it to
/// walk up to the asymptotic expansion, adding a dozen negative reciprocals
/// to a positive total of about 2.5 -- a subtraction that cost 14 ulps next
/// to one and two. Stepping down instead adds positive reciprocals to a value
/// on the window, and stepping from below adds one, so nothing cancels. Forty
/// terms hold the series to 2 ulps across it; its radius of convergence is
/// the root's distance to the pole at zero.
const DIGAMMA_SERIES_LOW: f64 = 0.92;
const DIGAMMA_SERIES_HIGH: f64 = 2.0;

/// Above this the asymptotic expansion below has converged; below it the
/// recurrence steps down to the series window.
///
/// Measured against the expansion's term count: stopping earlier leaves the
/// expansion to do more than an asymptotic series can -- nine terms at a
/// threshold of six measure an order of magnitude worse than six at twelve.
const DIGAMMA_ASYMPTOTIC_MIN: f64 = 12.0;

/// `digamma` on `[0.92, 2]`, as a Taylor series in `d = x - root` about its
/// positive root.
///
/// The root is where every other route fails: `digamma` is zero there, so any
/// method that reaches it by subtracting two quantities of size one loses
/// every digit the answer has. The series has no such subtraction -- it is
/// built around the zero.
///
/// The leading `d` stays outside the polynomial, as it does in `atan_poly`,
/// so the relative accuracy survives as `d -> 0`.
fn digamma_at_root(d: f64) -> f64 {
    let mut s = -1.7443695117727745e-07;
    s = s * d + 2.549626552021554e-07;
    s = s * d + -3.7266161283438227e-07;
    s = s * d + 5.446941930669446e-07;
    s = s * d + -7.96142543124197e-07;
    s = s * d + 1.1636675363548843e-06;
    s = s * d + -1.7008538854332607e-06;
    s = s * d + 2.486022733129538e-06;
    s = s * d + -3.6336507898010456e-06;
    s = s * d + 5.3110609208898636e-06;
    s = s * d + -7.762817668462094e-06;
    s = s * d + 1.134638458466385e-05;
    s = s * d + -1.6584242271854135e-05;
    s = s * d + 2.424006611860132e-05;
    s = s * d + -3.5430070947659604e-05;
    s = s * d + 5.178575795222081e-05;
    s = s * d + -7.569179582195066e-05;
    s = s * d + 0.0001106337276874741;
    s = s * d + -0.00016170622091974803;
    s = s * d + 0.00023635601564027053;
    s = s * d + -0.0003454680251063077;
    s = s * d + 0.000504953265834602;
    s = s * d + -0.0007380709389960052;
    s = s * d + 0.0010788252019162967;
    s = s * d + -0.0015769367714301972;
    s = s * d + 0.002305126326734928;
    s = s * d + -0.003369801655439328;
    s = s * d + 0.004926781395729853;
    s = s * d + -0.007204534386356869;
    s = s * d + 0.010538791616612175;
    s = s * d + -0.01542476590494896;
    s = s * d + 0.022597648232218104;
    s = s * d + -0.03316112647484736;
    s = s * d + 0.04880428816414311;
    s = s * d + -0.07219956125645471;
    s = s * d + 0.10782405069126237;
    s = s * d + -0.16394270544240652;
    s = s * d + 0.258499760955651;
    s = s * d + -0.4427631689835921;
    s = s * d + 0.9676722454476212;
    s * d
}

/// `digamma(x) - ln(x) + 1/(2x)` for `x` above [`DIGAMMA_ASYMPTOTIC_MIN`],
/// as the Bernoulli series in `1/x^2`.
///
/// Six terms, which is what the threshold above asks for.
fn digamma_asymptotic(x: f64) -> f64 {
    let inverse_square = 1.0 / (x * x);
    let mut s = 0.021_092_796_092_796_094;
    s = s * inverse_square - 0.007_575_757_575_757_576;
    s = s * inverse_square + 0.004_166_666_666_666_667;
    s = s * inverse_square - 0.003_968_253_968_253_968;
    s = s * inverse_square + 0.008_333_333_333_333_333;
    s = s * inverse_square - 0.083_333_333_333_333_33;
    x.ln() - 0.5 / x + s * inverse_square
}

/// Below this magnitude `digamma(x)` of a negative `x` is `-1/x` rounded:
/// `2^-500`.
const TINY_DIGAMMA: f64 = 3.054_936_363_499_605e-151;

/// `digamma(x)`, the logarithmic derivative of the gamma function.
///
/// Three routes, because no one of them holds everywhere. The negative half
/// reflects, so a large negative argument is one step rather than a million
/// of them, the same way [`trigamma`] handles it -- its terms carried in pairs
/// of float64s, because between each pair of negative integers `digamma`
/// crosses zero and there they cancel: in float64 the answer next to the zero
/// at -1.573 was 1.8e15 ulps out, and anywhere left of zero up to 1900. The
/// neighbourhood of the
/// positive root gets its own series, because that is where any other route
/// has nothing left to be accurate about, and the series is made wide enough
/// that every positive argument below the asymptotic expansion reaches it by
/// the recurrence without a subtraction: one step up from below it, steps
/// down from above, adding reciprocals of the same sign as the answer. The
/// worst of it is 2.4 ulps, where it was 14 walking up to the expansion.
///
/// The route this replaces -- `statrs`'s -- had no root case, and paid for it:
/// 7.2e-10 relative within a thousandth of the root against the 2.5e-16 here,
/// and 1.3e-14 on `(1.6, 6)` against 2e-16.
fn digamma_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        // Not a pole but an accumulation of them: `digamma` has one at every
        // non-positive integer, so it has no limit out that way. Tested for
        // before the pole check below, which `floor` would otherwise let
        // through as one.
        return f64::NAN;
    }
    if x == 0.0 {
        // `-1/x` near zero, and a signed zero says which side it was reached
        // from: `-inf` above, `+inf` below.
        return if x.is_sign_negative() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if x < 0.0 && x.floor() == x {
        // A negative integer is a simple pole whose two sides go to opposite
        // infinities, and an integer carries no sign to choose between them --
        // so there is no value, and NaN says so. Answering `-inf`, the limit
        // from the right only, claimed a side the argument never named.
        return f64::NAN;
    }
    if x < 0.0 {
        if x > -TINY_DIGAMMA {
            // `-1/x - gamma + O(x)`, where `gamma` is far below half an ulp of
            // `1/x`, and the reflection's reciprocals would overflow.
            return -1.0 / x;
        }
        // Reflected, its terms carried past float64's precision: they cancel
        // next to the zero `digamma` has between each pair of negative
        // integers, and in float64 the answer there was what they rounded.
        return reflection::digamma_reflected(x);
    }

    if x >= DIGAMMA_ASYMPTOTIC_MIN {
        return digamma_asymptotic(x);
    }
    if x < DIGAMMA_SERIES_LOW {
        // `digamma(x) = digamma(x + 1) - 1/x`, with `x + 1` on the window.
        // Its distance to the root is taken from `x` itself, since one less
        // than the root is exact and `x + 1` would round `x`.
        return digamma_at_root((x - (DIGAMMA_ROOT_HI - 1.0)) - DIGAMMA_ROOT_LO) - 1.0 / x;
    }
    if x <= DIGAMMA_SERIES_HIGH {
        return digamma_at_root((x - DIGAMMA_ROOT_HI) - DIGAMMA_ROOT_LO);
    }
    // `digamma(x) = digamma(x - n) + 1/(x - 1) + ... + 1/(x - n)`, with
    // `x - n` in `[1, 2)`. Every `x - k` is exact here -- `x` is a multiple of
    // its own ulp, which is fine enough below twelve -- and the terms are
    // added smallest first, each rounding carried in a two-sum.
    let steps = x.floor() - 1.0;
    let (mut total, mut carried) = (
        digamma_at_root(((x - steps) - DIGAMMA_ROOT_HI) - DIGAMMA_ROOT_LO),
        0.0,
    );
    let mut k = 1.0;
    while k <= steps {
        let term = 1.0 / (x - k);
        let sum = total + term;
        let back = sum - total;
        carried += (total - (sum - back)) + (term - back);
        total = sum;
        k += 1.0;
    }
    total + carried
}

/// `trigamma(x)`, the derivative of [`digamma`].
///
/// The negative half is reflected rather than walked, which is what keeps a
/// large negative argument a single step instead of a million of them:
/// `trigamma(x) + trigamma(1 - x) = pi^2 / sin^2(pi x)`, and `1 - x` is above
/// one for every negative `x`, so this recurses exactly once.
fn trigamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 && x.floor() == x {
        // Double poles at the non-positive integers: locally `1/(x - n)^2`,
        // which rises to `+inf` from both sides rather than changing sign.
        return f64::INFINITY;
    }
    if x < 0.0 {
        // `sin(pi x)^2` has period one; reduced as in `digamma_scalar`.
        let sine = (PI * (x - x.round())).sin();
        return PI * PI / (sine * sine) - trigamma(1.0 - x);
    }
    polygamma_series(1, x)
}

/// The largest order this can carry.
///
/// `polygamma` is `(-1)^(n+1) n! zeta(n + 1, x)`, so the factorial has to be
/// finite -- and the gradient is the next order up, which needs one more.
/// `170!` is the last that fits a double, so `169` is the last order whose
/// derivative is still computable.
pub const POLYGAMMA_MAX_ORDER: u32 = 169;

/// `polygamma(order, x)`, the `order`-th derivative of [`digamma`].
///
/// `(-1)^(n+1) n! zeta(n + 1, x)`, with the Hurwitz zeta split the way every
/// implementation splits it: walk the argument up by the recurrence until the
/// asymptotic expansion has converged, then evaluate it there.
///
/// Orders zero and one come from `digamma` and `trigamma`, which are the same
/// function with a better route for negative arguments.
fn polygamma_scalar(order: u32, x: f64) -> f64 {
    match order {
        0 => return digamma_scalar(x),
        1 => return trigamma(x),
        _ => {}
    }
    if x.is_nan() {
        return f64::NAN;
    }
    // The sign is the one the limit takes from the right, which is what
    // `digamma` and `trigamma` already answer at their own poles.
    let sign = if order.is_multiple_of(2) { -1.0 } else { 1.0 };
    if x == 0.0 {
        // Locally `(-1)^(n+1) n! / x^(n+1)`: an even order is an odd power of
        // `x`, whose sign the signed zero carries; an odd order is an even
        // power, the same infinity from either side.
        let side = if order.is_multiple_of(2) && x.is_sign_negative() {
            -1.0
        } else {
            1.0
        };
        return side * sign * f64::INFINITY;
    }
    if x < 0.0 {
        // Above order one the negative half is not computed, and NaN says so
        // rather than returning digits that are not there. Walking the
        // recurrence up from a negative argument sums terms that are enormous
        // beside the answer and alternate in sign: at order six and `x = -10.5`
        // that already costs eight digits, and by `x = -100.5` there is nothing
        // left. What avoids it is the reflection formula, and for a general
        // order that needs the `n`-th derivative of the cotangent -- a
        // polynomial in `cot(pi x)` whose coefficients overflow well before the
        // orders here do.
        //
        // Orders zero and one keep the whole line, because `digamma` and
        // `trigamma` reach it by routes this one does not have.
        return f64::NAN;
    }
    polygamma_series(order, x)
}

/// `log |gamma(input)|`, element-wise.
pub fn lgamma(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, lgamma(&widened));
    }
    unary_unit_called(tensor, "lgamma", LGAMMA, LGAMMA_D, [0.0; 2])
}

/// `digamma(input)`, the derivative of `lgamma`.
pub fn digamma(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, digamma(&widened));
    }
    unary_unit_called(tensor, "digamma", DIGAMMA, DIGAMMA_D, [0.0; 2])
}

wide_kernel!(
    /// `polygamma(order, x)`, with the order carried as a parameter.
    POLYGAMMA,
    |x, p| polygamma_scalar(p[0] as u32, x)
);
wide_grad_kernel!(
    /// `d/dx polygamma(n, x) = polygamma(n + 1, x)`.
    ///
    /// The derivative of a polygamma is the next one, so the chain rule needs
    /// no second formula and no finite difference -- which is also why the
    /// order is capped one below where the factorial stops fitting.
    POLYGAMMA_D,
    |x, g, p| g * polygamma_scalar(p[0] as u32 + 1, x)
);

/// `polygamma(order, input)`, the `order`-th derivative of `digamma`.
///
/// Order zero is `digamma` itself and order one is `trigamma`.
pub fn polygamma(order: i64, tensor: &Tensor) -> Result<Tensor> {
    if order < 0 {
        return Err(MinitensorError::invalid_argument(format!(
            "polygamma takes a non-negative order, got {order}"
        )));
    }
    if order > POLYGAMMA_MAX_ORDER as i64 {
        return Err(MinitensorError::invalid_argument(format!(
            "polygamma is defined here up to order {POLYGAMMA_MAX_ORDER}, where the \
             factorial in its definition and in its derivative both still fit a \
             double, got {order}"
        )));
    }
    unary_unit_called(
        tensor,
        "polygamma",
        POLYGAMMA,
        POLYGAMMA_D,
        [order as f64, 0.0],
    )
}

// --- the modified Bessel functions of the first kind ------------------------

/// Where the power series gives way to the asymptotic one.
///
/// The power series converges everywhere and its terms are all positive, so
/// nothing cancels; what grows is the number of them, roughly with the
/// argument -- forty-five at thirty, which is nothing. The asymptotic series
/// diverges and is only worth having once it gets close before it turns. Thirty
/// is where a fixed sixteen terms of it leave out 6e-18 for both orders, and
/// less for every larger argument, which is what makes the count fixed.
const BESSEL_CROSSOVER: f64 = 30.0;

/// How many terms of the asymptotic series to take, chosen for the crossover.
///
/// A fixed count rather than "stop at the smallest term", which is the usual
/// rule and is the wrong one here: where two consecutive terms are nearly equal
/// the stopping point turns on the last bit of the argument, and two arguments
/// a billionth apart come back with answers that differ in the tenth digit. The
/// series is a fixed cost either way, and this way the answer is a continuous
/// function of its input.
const BESSEL_ASYMPTOTIC_TERMS: i32 = 16;

/// `I_order(t)` by the power series, for a non-negative `t` below
/// [`BESSEL_CROSSOVER`] and an order of zero or one, rounded once.
///
/// `I_v(t) = sum_k (t/2)^(2k+v) / (k! (k+v)!)`, each term from the last by
/// `(t/2)^2 / (k (k+v))`. In doubles every term carried the roundings of every
/// one before it and of `(t/2)^2` once per step: the terms that matter near
/// `t = 30` had forty of them, and `i0` was 13 ulps out there. Here each term
/// carries what its roundings left -- the products' errors recovered exactly,
/// the reciprocals' taken from a table -- and the sum carries its own, so the
/// result is the float nearest the series. That costs about three times what
/// the plain series did, for a function that is not on any hot path.
fn bessel_series(order: u32, t: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("fma") {
            #[target_feature(enable = "fma")]
            fn with_fma(order: u32, t: f64) -> f64 {
                bessel_series_with::<true>(order, t)
            }
            // SAFETY: the feature was detected on this CPU just above.
            unsafe { with_fma(order, t) }
        } else {
            bessel_series_with::<false>(order, t)
        }
    }
    // A fused multiply is in the baseline here.
    #[cfg(target_arch = "aarch64")]
    {
        bessel_series_with::<true>(order, t)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        bessel_series_with::<false>(order, t)
    }
}

/// `1 / (k (k + v))` for `k` from one, as the double nearest it and what that
/// leaves out, for orders zero and one.
fn bessel_reciprocals(order: u32) -> &'static [(f64, f64)] {
    static TABLES: [std::sync::OnceLock<Vec<(f64, f64)>>; 2] =
        [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
    TABLES[order as usize].get_or_init(|| {
        // Past every term the series reaches below the crossover: at thirty it
        // has converged by seventy.
        (0..128u32)
            .map(|k| {
                let divisor = f64::from(k.max(1) * (k.max(1) + order));
                let high = 1.0 / divisor;
                (high, -high.mul_add(divisor, -1.0) / divisor)
            })
            .collect()
    })
}

#[inline(always)]
fn bessel_series_with<const FMA: bool>(order: u32, t: f64) -> f64 {
    let (total, total_low) = bessel_series_parts::<FMA>(order, t);
    total + total_low
}

/// [`bessel_series_with`]'s sum before its one rounding: the float nearest it
/// and what that leaves, a pair to about 2^-100 of it.
#[inline(always)]
fn bessel_series_parts<const FMA: bool>(order: u32, t: f64) -> (f64, f64) {
    use crate::ops::simd::product_error;
    let reciprocals = bessel_reciprocals(order);
    let half = t / 2.0;
    let square = half * half;
    let square_low = product_error::<FMA>(half, half, square);
    // `(t/2)^v / v!` for the orders here, zero and one, is exact.
    let (mut term, mut term_low) = (half.powi(order as i32), 0.0);
    let (mut total, mut total_low) = (term, 0.0);
    let mut k = 1;
    while term > 1e-18 * total && k < reciprocals.len() {
        let (reciprocal, reciprocal_low) = reciprocals[k];
        let product = term * square;
        let product_low = product_error::<FMA>(term, square, product);
        let next = product * reciprocal;
        let next_low = product_error::<FMA>(product, reciprocal, next);
        term_low = (term_low * square + product_low + term * square_low) * reciprocal
            + next_low
            + product * reciprocal_low;
        term = next;
        let sum = total + term;
        let back = sum - total;
        total_low += (total - (sum - back)) + (term - back) + term_low;
        total = sum;
        k += 1;
    }
    (total, total_low)
}

/// [`bessel_series`] without the roundings carried, which is what float32
/// asks of it.
///
/// Each term then carries the roundings of the ones before it, about forty
/// of them near the crossover and 13 float64 ulps of the answer -- a
/// ten-millionth of a float32 ulp, at a quarter of the cost.
fn plain_bessel_series(order: u32, t: f64) -> f64 {
    let reciprocals = bessel_reciprocals(order);
    let half = t / 2.0;
    let square = half * half;
    let mut term = half.powi(order as i32);
    let mut total = term;
    let mut k = 1;
    while term > 1e-18 * total && k < reciprocals.len() {
        term *= square * reciprocals[k].0;
        total += term;
        k += 1;
    }
    total
}

/// [`i0_with`] as float64 takes it, for the tests.
#[cfg(test)]
fn i0_scalar(x: f64) -> f64 {
    i0_with(x, bessel_series)
}

/// `I_0(x)` itself, by `series` below the crossover rather than as
/// `exp(|x|) i0e(x)`, whose two exponentials cancel and leave both roundings.
#[inline(always)]
fn i0_with(x: f64, series: impl Fn(u32, f64) -> f64) -> f64 {
    let t = x.abs();
    if t < BESSEL_CROSSOVER {
        series(0, t)
    } else if t.is_infinite() {
        // `exp(inf) * i0e(inf)` is `inf * 0`; the limit is infinite.
        f64::INFINITY
    } else {
        rescale(t, i0e_scalar(x))
    }
}

/// [`i1_with`] as float64 takes it, for the tests.
#[cfg(test)]
fn i1_scalar(x: f64) -> f64 {
    i1_with(x, bessel_series)
}

/// `I_1(x)` itself, as [`i0_with`] is; odd, which the sign of `x` carries.
#[inline(always)]
fn i1_with(x: f64, series: impl Fn(u32, f64) -> f64) -> f64 {
    let t = x.abs();
    if t < BESSEL_CROSSOVER {
        let magnitude = series(1, t);
        magnitude.copysign(x)
    } else if t.is_infinite() {
        x
    } else {
        rescale(t, i1e_scalar(x))
    }
}

/// `exp(t) * scaled`, for the `exp(-t)`-scaled value of a function that
/// overflows after `exp(t)` does.
///
/// `I_0` and `I_1` grow as `exp(t) / sqrt(2 pi t)`, so between 709.78, where
/// `exp(t)` passes the largest double, and 713.99, where they do, the product
/// was infinite for an answer in range: `i0(710)` is 3.3e306. There the
/// exponential is taken in two halves, each exact in its argument.
fn rescale(t: f64, scaled: f64) -> f64 {
    let rising = t.exp();
    if rising.is_finite() {
        rising * scaled
    } else {
        let half = (t / 2.0).exp();
        half * scaled * half
    }
}

/// `2 pi` as the double nearest it and what that leaves out.
const TWO_PI_HIGH: f64 = std::f64::consts::TAU;
const TWO_PI_LOW: f64 = 2.4492935982947064e-16;

/// `exp(-t) I_order(t)` by the asymptotic series, for a `t` above the
/// crossover.
///
/// `1/sqrt(2 pi t) sum_k (-1)^k a_k / t^k`, with
/// `a_k = a_(k-1) (4 v^2 - (2k-1)^2) / (8k)`. For orders zero and one every
/// term after the first has the same sign, and from the third on each is less
/// than an ulp of the sum: added to it one at a time they were each rounded
/// away, the same way every time, and `i0e` came out five ulps low. They are
/// summed apart from the leading one here, which is joined to them exactly,
/// and the root is divided out with its roundings carried, so the result is
/// within about half an ulp. Sixteen terms leave out 6e-18 of the sum at the
/// crossover, and less above it.
fn scaled_bessel_asymptotic(order: u32, t: f64) -> f64 {
    use crate::ops::simd::product_error;
    if t.is_infinite() {
        return 0.0;
    }
    let mu = 4.0 * (order as f64) * (order as f64);
    let mut tail = 0.0;
    let mut coefficient = 1.0;
    let mut sign = -1.0;
    let mut power = 1.0;
    for k in 1..=BESSEL_ASYMPTOTIC_TERMS {
        let step = 2.0 * k as f64 - 1.0;
        coefficient *= (mu - step * step) / (8.0 * k as f64);
        power *= t;
        tail += sign * coefficient / power;
        sign = -sign;
    }
    // The tail is a few thousandths at most, so this sum and what it rounded
    // off are exact.
    let sum = 1.0 + tail;
    let sum_low = (1.0 - sum) + tail;
    // Past about 2.9e307 `2 pi t` overflows, and from about 1e300 the split
    // that recovers a product's error does. A power of two taken out of `t`,
    // and half of it out of the root, keeps both in range exactly.
    let (t, unscale) = if t > 1e290 {
        (t * 2f64.powi(-128), 2f64.powi(-64))
    } else {
        (t, 1.0)
    };
    // `sqrt(2 pi t)`, and the correction the root's rounding leaves: the
    // differences of nearly equal values below are exact, and the products'
    // errors are recovered whole.
    let product = TWO_PI_HIGH * t;
    let product_low = product_error::<false>(TWO_PI_HIGH, t, product) + TWO_PI_LOW * t;
    let root = product.sqrt();
    let square = root * root;
    let root_low = ((product - square) - product_error::<false>(root, root, square) + product_low)
        / (2.0 * root);
    // And the quotient the same way.
    let quotient = sum / root;
    let back = quotient * root;
    let quotient_low = ((sum - back) - product_error::<false>(quotient, root, back) + sum_low
        - quotient * root_low)
        / root;
    (quotient + quotient_low) * unscale
}

/// `sqrt(2 pi t)`, which past about 2.9e307 cannot be formed as written:
/// `2 pi t` overflows, and the series then divided by infinity. Split, the
/// root fits; below the split it is the expression as written, to the bit.
fn root_two_pi_t(t: f64) -> f64 {
    if t > 1e300 {
        (2.0 * PI).sqrt() * t.sqrt()
    } else {
        (2.0 * PI * t).sqrt()
    }
}

/// `d/dt` of [`scaled_bessel_asymptotic`], term by term:
/// `-1/(t sqrt(2 pi t)) sum_k (k + 1/2) (-1)^k a_k / t^k`.
///
/// What the `e`-suffixed gradients need past the crossover. Their closed forms,
/// `i1e - i0e` and `i0e - i1e (1 + 1/t)`, subtract two values that agree to
/// `2t` parts in one; at `t = 1e8` that was eight digits gone. Differentiating
/// the series instead leaves nothing to cancel.
fn scaled_bessel_asymptotic_slope(order: u32, t: f64) -> f64 {
    let mu = 4.0 * (order as f64) * (order as f64);
    // The terms after the first are summed apart from it, for the reason
    // given in `scaled_bessel_asymptotic`.
    let mut tail = 0.0;
    let mut coefficient = 1.0;
    let mut sign = -1.0;
    let mut power = 1.0;
    for k in 1..=BESSEL_ASYMPTOTIC_TERMS {
        let step = 2.0 * k as f64 - 1.0;
        coefficient *= (mu - step * step) / (8.0 * k as f64);
        power *= t;
        tail += sign * (k as f64 + 0.5) * coefficient / power;
        sign = -sign;
    }
    -(0.5 + tail) / (t * root_two_pi_t(t))
}

/// `exp(-|x|) I_0(x)`. Even, and bounded by one.
fn i0e_scalar(x: f64) -> f64 {
    i0e_with(x, bessel_series)
}

/// [`i0e_scalar`] with the power series it sums below the crossover.
#[inline(always)]
fn i0e_with(x: f64, series: impl Fn(u32, f64) -> f64) -> f64 {
    let t = x.abs();
    if t < BESSEL_CROSSOVER {
        series(0, t) * (-t).exp()
    } else {
        scaled_bessel_asymptotic(0, t)
    }
}

/// `exp(-|x|) I_1(x)`. Odd, which the sign of `x` carries.
fn i1e_scalar(x: f64) -> f64 {
    i1e_with(x, bessel_series)
}

/// [`i1e_scalar`] with the power series it sums below the crossover.
#[inline(always)]
fn i1e_with(x: f64, series: impl Fn(u32, f64) -> f64) -> f64 {
    let t = x.abs();
    let magnitude = if t < BESSEL_CROSSOVER {
        series(1, t) * (-t).exp()
    } else {
        scaled_bessel_asymptotic(1, t)
    };
    magnitude.copysign(x)
}

/// `exp(-|x|) I_1(x) / x`, which is `1/2` at the origin where the quotient is
/// not.
///
/// Both gradients below need it there, and dividing would give `0/0`. Taking
/// the `t` out of the series instead leaves a series in `t^2` that starts at
/// `1/2` and is as accurate at zero as anywhere else.
fn scaled_i1_over_x(x: f64) -> f64 {
    let t = x.abs();
    if t >= BESSEL_CROSSOVER {
        return scaled_bessel_asymptotic(1, t) / t;
    }
    let quarter = t * t / 4.0;
    let mut term = 0.5;
    let mut total = term;
    let mut k = 1.0;
    while term > 1e-18 * total {
        term *= quarter / (k * (k + 1.0));
        total += term;
        k += 1.0;
    }
    total * (-t).exp()
}

/// The sign of `x`, and zero at zero -- which `f64::signum` is not.
fn direction(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.signum() }
}

/// A Bessel kernel whose float32 arm sums the plain series, which is exact to
/// float32, and whose float64 arm the one with its roundings carried; `$series`
/// names whichever it is in the body.
macro_rules! bessel_kernel {
    ($(#[$meta:meta])* $name:ident, |$x:ident, $series:ident| $body:expr) => {
        $(#[$meta])*
        const $name: UnitKernel = {
            fn narrow(x: f32, _p: UnitParams<f32>) -> f32 {
                let $x = f64::from(x);
                let $series = plain_bessel_series;
                ($body) as f32
            }
            fn wide($x: f64, _p: UnitParams<f64>) -> f64 {
                let $series = bessel_series;
                $body
            }
            (narrow, wide)
        };
    };
}

/// [`bessel_kernel!`] for the chain rule.
macro_rules! bessel_grad_kernel {
    ($(#[$meta:meta])* $name:ident, |$x:ident, $g:ident, $series:ident| $body:expr) => {
        $(#[$meta])*
        const $name: UnitGradKernel = {
            fn narrow(x: f32, g: f32, _p: UnitParams<f32>) -> f32 {
                let ($x, $g) = (f64::from(x), f64::from(g));
                let $series = plain_bessel_series;
                ($body) as f32
            }
            fn wide($x: f64, $g: f64, _p: UnitParams<f64>) -> f64 {
                let $series = bessel_series;
                $body
            }
            (narrow, wide)
        };
    };
}

bessel_kernel!(
    /// `I_0(x)`, the modified Bessel function of the first kind, order zero.
    I0,
    |x, series| i0_with(x, series)
);
bessel_grad_kernel!(
    /// `d/dx I_0(x) = I_1(x)`.
    I0_D,
    |x, g, series| g * i1_with(x, series)
);
bessel_kernel!(
    /// `I_1(x)`, the modified Bessel function of the first kind, order one.
    I1,
    |x, series| i1_with(x, series)
);
bessel_grad_kernel!(
    /// `d/dx I_1(x) = I_0(x) - I_1(x) / x`, and `1/2` at the origin.
    I1_D,
    |x, g, series| if x.is_infinite() {
        // `inf * (0 - 0)`; the slope grows without bound either way.
        g * f64::INFINITY
    } else {
        g * rescale(x.abs(), i0e_with(x, series) - scaled_i1_over_x(x))
    }
);
bessel_kernel!(
    /// `exp(-|x|) I_0(x)`, which stays under one where `I_0` overflows.
    I0E,
    |x, series| i0e_with(x, series)
);
/// `g` times the slope of `exp(-|x|) I_order(x)` below the crossover, in
/// float64: `sign(x) exp(-t) (I_1(t) - I_0(t))` for order zero and
/// `exp(-t) (I_0(t) - I_1(t) / t - I_1(t))` for order one, `t = |x|`, from
/// both series and `exp(-t)` as pairs, rounded once.
///
/// The terms agree to `2t` parts in one as `t` nears the crossover, and as
/// the difference of `i1e` and `i0e` each rounded the slope was a hundred
/// ulps out there; order one's also crosses zero by `t = 1.54`, where it had
/// no digit right. In pairs each is within 2^-95 of its terms.
#[inline(always)]
fn scaled_bessel_slope<const FMA: bool>(order: u32, x: f64, g: f64) -> f64 {
    use crate::ops::arithmetic::extended::exp_pair;
    let t = x.abs();
    if t == 0.0 {
        // Order zero's kink, whose one-sided slopes are -1 and 1; order
        // one's `I_1(t) / t` is its limit, 1/2.
        return if order == 0 { 0.0 * g } else { 0.5 * g };
    }
    let parts = |order: u32| {
        let (high, low) = bessel_series_parts::<FMA>(order, t);
        Pair(high, 0.0).add(Pair(low, 0.0))
    };
    let (zero, one) = (parts(0), parts(1));
    let inner = if order == 0 {
        one.add(zero.neg())
    } else {
        zero.add(one.div::<FMA>(Pair(t, 0.0)).neg()).add(one.neg())
    };
    let slope = exp_pair::<FMA>(Pair(-t, 0.0)).mul::<FMA>(inner);
    let slope = if order == 0 && x < 0.0 {
        slope.neg()
    } else {
        slope
    };
    slope.times_rounded::<FMA>(g)
}

/// `d/dx [exp(-|x|) I_0(x)] = i1e(x) - sign(x) i0e(x)`; past the crossover,
/// the asymptotic series' own slope, odd as `i0e` is even. Float32 takes the
/// difference of the two plain series, exact to float32.
const I0E_D: UnitGradKernel = {
    fn narrow(x: f32, g: f32, _p: UnitParams<f32>) -> f32 {
        let (x, g) = (f64::from(x), f64::from(g));
        (if x.abs() >= BESSEL_CROSSOVER {
            g * direction(x) * scaled_bessel_asymptotic_slope(0, x.abs())
        } else {
            g * (i1e_with(x, plain_bessel_series) - direction(x) * i0e_with(x, plain_bessel_series))
        }) as f32
    }
    fn wide(x: f64, g: f64, _p: UnitParams<f64>) -> f64 {
        if x.abs() >= BESSEL_CROSSOVER {
            g * direction(x) * scaled_bessel_asymptotic_slope(0, x.abs())
        } else {
            let order = 0;
            crate::ops::arithmetic::extended::fused!(
                scaled_bessel_slope(order: u32, x: f64, g: f64) -> f64
            )
        }
    }
    (narrow, wide)
};
bessel_kernel!(
    /// `exp(-|x|) I_1(x)`.
    I1E,
    |x, series| i1e_with(x, series)
);
/// `d/dx [exp(-|x|) I_1(x)] = i0e(x) - i1e(x)/x - sign(x) i1e(x)`; past the
/// crossover, the asymptotic series' own slope, even as `i1e` is odd, and
/// about its zero near 1.5451 its series there, in either dtype: the plain
/// difference left a float32 slope there an ulp out.
const I1E_D: UnitGradKernel = {
    fn narrow(x: f32, g: f32, _p: UnitParams<f32>) -> f32 {
        let (x, g) = (f64::from(x), f64::from(g));
        (if x.abs() >= BESSEL_CROSSOVER {
            g * scaled_bessel_asymptotic_slope(1, x.abs())
        } else if let Some(slope) = crate::ops::activation::slope_zeros::I1E.near(x.abs()) {
            g * slope
        } else {
            g * (i0e_with(x, plain_bessel_series)
                - scaled_i1_over_x(x)
                - direction(x) * i1e_with(x, plain_bessel_series))
        }) as f32
    }
    fn wide(x: f64, g: f64, _p: UnitParams<f64>) -> f64 {
        if x.abs() >= BESSEL_CROSSOVER {
            g * scaled_bessel_asymptotic_slope(1, x.abs())
        } else if let Some(slope) = crate::ops::activation::slope_zeros::I1E.near(x.abs()) {
            g * slope
        } else {
            let order = 1;
            crate::ops::arithmetic::extended::fused!(
                scaled_bessel_slope(order: u32, x: f64, g: f64) -> f64
            )
        }
    }
    (narrow, wide)
};

/// `i0(input)`, the modified Bessel function of the first kind, order zero.
pub fn i0(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, i0(&widened));
    }
    unary_unit_called(tensor, "i0", I0, I0_D, [0.0; 2])
}

/// `i1(input)`, the modified Bessel function of the first kind, order one.
pub fn i1(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, i1(&widened));
    }
    unary_unit_called(tensor, "i1", I1, I1_D, [0.0; 2])
}

/// `i0e(input)`, `exp(-|x|) i0(x)`.
pub fn i0e(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, i0e(&widened));
    }
    unary_unit_called(tensor, "i0e", I0E, I0E_D, [0.0; 2])
}

/// `i1e(input)`, `exp(-|x|) i1(x)`.
pub fn i1e(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, i1e(&widened));
    }
    unary_unit_called(tensor, "i1e", I1E, I1E_D, [0.0; 2])
}

// --- erfcx ------------------------------------------------------------------

/// Where `exp(x^2) erfc(x)` gives way to the asymptotic series.
///
/// Below it the product is exact, because `erfc` is a dedicated routine rather
/// than `1 - erf` and keeps the tail. Above about 26.6 the product cannot be
/// formed at all -- `exp(x^2)` overflows while `erfc(x)` underflows, and their
/// ratio is a perfectly ordinary number that `inf * 0` does not reach. Eight is
/// where the asymptotic series is already exact, so the switch happens long
/// before the product is in any trouble.
const ERFCX_CROSSOVER: f64 = 8.0;

/// How many terms of that series to take, chosen for the crossover.
///
/// Fixed rather than stopped where the terms turn, for the reason
/// [`BESSEL_ASYMPTOTIC_TERMS`] is fixed. Sixteen leave out 8e-18 of the sum at
/// the crossover, already far below its last bit; twenty, 6e-20, at the same
/// cost.
const ERFCX_ASYMPTOTIC_TERMS: i32 = 20;

/// `exp(x^2)`, with `x^2` split exactly into `hi + lo` first.
///
/// `exp` multiplies the relative error of its argument by the argument, so the
/// rounding of `x * x` alone cost `erfcx` 60 ulp near `x = 8`, where `x^2` is
/// 64. The fused multiply-add recovers that rounding as `lo`, which is far
/// below an ulp of `hi`, so `exp(lo)` is `1 + lo` to the last bit.
fn exp_of_square(x: f64) -> f64 {
    let hi = x * x;
    let lo = x.mul_add(x, -hi);
    let e = hi.exp();
    // Past the overflow `e * lo` is `inf * lo`, NaN for a zero or negative `lo`.
    if e.is_infinite() { e } else { e + e * lo }
}

/// `sum_{k >= 1} (-1)^k (2k-1)!! / (2 x^2)^k`: the asymptotic series of
/// `x sqrt(pi) erfcx(x)` without its leading 1.
fn erfcx_asymptotic_tail(x: f64) -> f64 {
    let mut total = 0.0;
    let mut term = 1.0;
    let denominator = 2.0 * x * x;
    for k in 1..=ERFCX_ASYMPTOTIC_TERMS {
        term *= -(2.0 * k as f64 - 1.0) / denominator;
        total += term;
    }
    total
}

/// `exp(x^2) erfc(x)`, the scaled complementary error function.
fn erfcx_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        // `erfcx(-x) = 2 exp(x^2) - erfcx(x)`, which recurses exactly once and
        // overflows below about -27 -- where the true value does too.
        return 2.0 * exp_of_square(x) - erfcx_scalar(-x);
    }
    if x < ERFCX_CROSSOVER {
        return exp_of_square(x) * erfc(x);
    }

    // `1/(x sqrt(pi)) sum_k (-1)^k (2k-1)!! / (2 x^2)^k`, with the roundings
    // of the sum, of `x sqrt(pi)` and of the quotient each carried into the
    // last one: as three plain operations on a root that was itself an ulp
    // off -- `sqrt` of the rounded `pi` -- they left `erfcx` two ulps out.
    use crate::ops::simd::product_error;
    let tail = erfcx_asymptotic_tail(x);
    // Under a hundredth from the crossover on, so the pair is exact.
    let sum = 1.0 + tail;
    let sum_low = (1.0 - sum) + tail;
    // From about 1e300 the split that recovers a product's error overflows,
    // and past about 1e308 so does the product: a power of two taken out of
    // `x` and put back into the quotient keeps both in range.
    let (x, unscale) = if x > 1e290 {
        (x * 2f64.powi(-64), 2f64.powi(-64))
    } else {
        (x, 1.0)
    };
    let denominator = x * SQRT_PI_HIGH;
    let denominator_low = product_error::<false>(x, SQRT_PI_HIGH, denominator) + x * SQRT_PI_LOW;
    let quotient = sum / denominator;
    let back = quotient * denominator;
    let quotient_low = ((sum - back) - product_error::<false>(quotient, denominator, back)
        + sum_low
        - quotient * denominator_low)
        / denominator;
    if unscale == 1.0 {
        return quotient + quotient_low;
    }
    // Scaling a normal answer back is exact. From about 2.5e307 the answer is
    // subnormal, though, and rounding the quotient and then scaling it would
    // round twice: scaled first, what the scaling lost is exact, and adding it
    // rounds to the nearest subnormal once.
    let scaled = quotient * unscale;
    if scaled >= f64::MIN_POSITIVE {
        (quotient + quotient_low) * unscale
    } else {
        scaled + ((quotient - scaled / unscale) + quotient_low) * unscale
    }
}

/// `sqrt(pi)` as the double nearest it and what that leaves out.
const SQRT_PI_HIGH: f64 = 1.772453850905516;
const SQRT_PI_LOW: f64 = -7.666586499825799e-17;

/// `d/dx erfcx(x) = 2 x erfcx(x) - 2/sqrt(pi)`.
///
/// For a positive `x` the two terms agree to `2 x^2` parts in one, so the
/// difference is taken where nothing cancels. Past the crossover it is the
/// series: `2 x erfcx(x)` is `2/sqrt(pi)` times one plus the tail, and the
/// difference is the tail alone. Subtracted, it lost seven digits at
/// `x = 1e4` and had the wrong sign by `1e12`; at `+inf` it is 0, the limit.
///
/// From one to the crossover it is Laplace's continued fraction for `erfc`,
/// `erfcx(x) = 1 / (sqrt(pi) (x + K))` with `K = (1/2) / (x + 1 / (x + (3/2) /
/// (x + 2 / ...)))`, by which the slope is `-(2/sqrt(pi)) K / (x + K)`: every
/// step of `K` a quotient of positive numbers, `260 / x^2 + 14` of them, a
/// few more than leave `K` within 2^-56 of itself. Subtracted there, the
/// slope was up to 250 ulps out by the crossover and 37 by `x = 2`; below one
/// the terms agree to at most seven parts, and it is still within five.
fn erfcx_derivative(x: f64) -> f64 {
    if x >= ERFCX_CROSSOVER {
        return FRAC_2_SQRT_PI * erfcx_asymptotic_tail(x);
    }
    if x >= 1.0 {
        let terms = (260.0 / (x * x)) as usize + 14;
        let mut fraction = 0.0;
        for n in (1..=terms).rev() {
            fraction = (0.5 * n as f64) / (x + fraction);
        }
        return -FRAC_2_SQRT_PI * (fraction / (x + fraction));
    }
    2.0 * x * erfcx_scalar(x) - FRAC_2_SQRT_PI
}

wide_kernel!(
    /// `exp(x^2) erfc(x)`, which stays finite where `erfc` has underflowed.
    ERFCX,
    |x, _p| erfcx_scalar(x)
);
wide_grad_kernel!(
    /// `d/dx erfcx(x) = 2 x erfcx(x) - 2/sqrt(pi)`.
    ///
    /// From differentiating the product: the `exp(x^2)` contributes the first
    /// term and `erfc` the second, and the second is a constant because
    /// `erfc'(x) = -2/sqrt(pi) exp(-x^2)` cancels the scaling exactly.
    ERFCX_D,
    |x, g, _p| g * erfcx_derivative(x)
);

/// `erfcx(input)`, `exp(x**2) erfc(x)`.
pub fn erfcx(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, erfcx(&widened));
    }
    unary_unit_called(tensor, "erfcx", ERFCX, ERFCX_D, [0.0; 2])
}

// --- erfinv ----------------------------------------------------------------

/// The inverse of `erf` on `[-1, 1]`, infinite at the endpoints.
///
/// Outside that interval there is nothing to invert, and NaN says so. A
/// float32 argument takes the estimate without the Newton step that float64
/// needs, which changes no float32 answer and is four times faster; see
/// [`crate::ops::gaussian::erf_inverse_estimate`].
const ERFINV: UnitKernel = {
    fn narrow(x: f32, _p: UnitParams<f32>) -> f32 {
        erf_inverse_estimate(f64::from(x)) as f32
    }
    fn wide(x: f64, _p: UnitParams<f64>) -> f64 {
        erf_inv(x)
    }
    (narrow, wide)
};
/// `d/dx erfinv(x) = (sqrt(pi) / 2) exp(erfinv(x)^2)`, from
/// differentiating `erf(erfinv(x)) = x`.
///
/// `exp(y^2)` multiplies the relative error of `y` by `2 y^2`, so near the
/// ends, where `y` is five or six, `erfinv`'s own ulp came out as thirty or
/// more. From `|x| = 1/2` on the factor is taken instead as
/// `erfcx(y) / erfc(y)`, and `erfc(y)` is `1 - |x|`, which is exact there:
/// `erfcx` changes with `y` only as `1/y` does, so `y`'s error passes
/// through it unamplified. Below a half `y^2` is under a quarter.
const ERFINV_D: UnitGradKernel = {
    fn narrow(x: f32, g: f32, _p: UnitParams<f32>) -> f32 {
        erfinv_slope(f64::from(x), f64::from(g), erf_inverse_estimate) as f32
    }
    fn wide(x: f64, g: f64, _p: UnitParams<f64>) -> f64 {
        erfinv_slope(x, g, erf_inv)
    }
    (narrow, wide)
};

/// [`ERFINV_D`]'s body, with the inverse it is built on as a parameter: the
/// float32 slope needs only the estimate, as the value does.
#[inline(always)]
fn erfinv_slope(x: f64, g: f64, inverse: impl Fn(f64) -> f64) -> f64 {
    let magnitude = x.abs();
    if magnitude.is_nan() || magnitude > 1.0 {
        f64::NAN
    } else if magnitude == 1.0 {
        g * f64::INFINITY
    } else if magnitude < 0.5 {
        g * (SQRT_PI_HIGH * 0.5) * exp_of_square(inverse(x))
    } else {
        let y = inverse(magnitude);
        g * (SQRT_PI_HIGH * 0.5) * (erfcx_scalar(y) / (1.0 - magnitude))
    }
}

/// The inverse error function on `[-1, 1]`.
pub fn erfinv(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, erfinv(&widened));
    }
    unary_unit_called(tensor, "erfinv", ERFINV, ERFINV_D, [0.0; 2])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::vector;
    use crate::{
        autograd::backward_collect,
        device::Device,
        tensor::{DataType, Shape, TensorData},
    };
    use std::sync::Arc;

    fn f64_tensor(data: Vec<f64>) -> Tensor {
        vector(data)
    }

    fn f32_tensor(data: Vec<f32>) -> Tensor {
        vector(data)
    }

    fn wide(tensor: &Tensor) -> Vec<f64> {
        tensor.data().as_f64_slice().unwrap().to_vec()
    }

    fn narrow(tensor: &Tensor) -> Vec<f32> {
        tensor.data().as_f32_slice().unwrap().to_vec()
    }

    /// The gradient the op reports, for a seed of ones.
    fn gradient(op: fn(&Tensor) -> Result<Tensor>, values: &[f64]) -> Vec<f64> {
        let input = f64_tensor(values.to_vec()).requires_grad_(true);
        let output = op(&input).unwrap();
        let seed = Tensor::ones(
            output.shape().clone(),
            output.dtype(),
            output.device(),
            false,
        );
        let grads = backward_collect(&output, Some(seed)).unwrap();
        wide(grads.get(&input.id()).unwrap())
    }

    /// The gradient central differences report, for the same seed.
    fn numeric_gradient(op: fn(&Tensor) -> Result<Tensor>, values: &[f64], eps: f64) -> Vec<f64> {
        values
            .iter()
            .map(|&v| {
                let up = wide(&op(&f64_tensor(vec![v + eps])).unwrap())[0];
                let down = wide(&op(&f64_tensor(vec![v - eps])).unwrap())[0];
                (up - down) / (2.0 * eps)
            })
            .collect()
    }

    fn assert_close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
            let scale = w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tolerance * scale,
                "{what}[{index}]: {g} vs {w}"
            );
        }
    }

    #[test]
    fn exp2_is_two_to_the_power_and_differentiates_to_itself_times_ln_two() {
        let values = [-3.5, -1.0, 0.0, 0.5, 4.0, 10.25];
        let got = wide(&exp2(&f64_tensor(values.to_vec())).unwrap());
        let want: Vec<f64> = values.iter().map(|v| 2f64.powf(*v)).collect();
        assert_close(&got, &want, 1e-15, "exp2");

        let analytic = gradient(exp2, &values);
        let expected: Vec<f64> = want.iter().map(|v| v * LN_2).collect();
        assert_close(&analytic, &expected, 1e-14, "exp2 gradient");
    }

    #[test]
    fn logit_inverts_sigmoid() {
        // Round-tripping is the whole claim, so it is what the test makes.
        let probabilities = [0.001, 0.1, 0.5, 0.75, 0.999];
        let logits = wide(&logit(&f64_tensor(probabilities.to_vec()), None).unwrap());
        let back = wide(&crate::ops::activation::sigmoid(&f64_tensor(logits)).unwrap());
        assert_close(&back, &probabilities, 1e-14, "sigmoid(logit(p))");
    }

    #[test]
    fn logit_without_an_eps_is_infinite_at_the_endpoints_and_nan_outside() {
        let got = wide(&logit(&f64_tensor(vec![0.0, 1.0, -0.5, 1.5]), None).unwrap());
        assert_eq!(got[0], f64::NEG_INFINITY);
        assert_eq!(got[1], f64::INFINITY);
        assert!(got[2].is_nan() && got[3].is_nan());
    }

    #[test]
    fn an_eps_bounds_the_endpoints_and_flattens_the_gradient_there() {
        let eps = 1e-6;
        let got = wide(&logit(&f64_tensor(vec![0.0, 1.0, 0.5]), Some(eps)).unwrap());
        // Each endpoint becomes the logit of the bound it was pulled to.
        let low = eps;
        let high = 1.0 - eps;
        assert!((got[0] - (low / (1.0 - low)).ln()).abs() < 1e-12);
        assert!((got[1] - (high / (1.0 - high)).ln()).abs() < 1e-12);
        // Which is symmetric about zero, to the precision `1 - eps` survives
        // at: the bounds are mirror images and the logit is an odd function
        // about a half.
        assert!((got[0] + got[1]).abs() < 1e-9);
        assert_eq!(got[2], 0.0);

        let input = f64_tensor(vec![0.0, 0.5, 1.0]).requires_grad_(true);
        let output = logit(&input, Some(eps)).unwrap();
        let seed = Tensor::ones(
            output.shape().clone(),
            output.dtype(),
            output.device(),
            false,
        );
        let grad = wide(
            backward_collect(&output, Some(seed))
                .unwrap()
                .get(&input.id())
                .unwrap(),
        );
        // Clamped on both ends, so the output does not move with the input.
        assert_eq!(grad[0], 0.0);
        assert_eq!(grad[2], 0.0);
        assert!((grad[1] - 4.0).abs() < 1e-12, "1 / (0.5 * 0.5)");
    }

    #[test]
    fn an_eps_outside_zero_to_a_half_is_refused() {
        // A clamp to `[eps, 1 - eps]` with `eps > 0.5` has an empty interval,
        // and `f64::clamp` panics on inverted bounds rather than reporting it.
        for bad in [-1e-9, 0.5 + 1e-9, 1.0, f64::NAN] {
            assert!(logit(&f64_tensor(vec![0.5]), Some(bad)).is_err(), "{bad}");
        }
        assert!(logit(&f64_tensor(vec![0.5]), Some(0.5)).is_ok());
    }

    #[test]
    fn sinc_is_one_at_the_origin_and_zero_at_every_other_integer() {
        let values = [0.0, 1.0, 2.0, -3.0, 0.5, -0.5, 1.5];
        let got = wide(&sinc(&f64_tensor(values.to_vec())).unwrap());
        let want: Vec<f64> = values
            .iter()
            .map(|&x| {
                if x == 0.0 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                }
            })
            .collect();
        assert_close(&got, &want, 1e-15, "sinc");
        assert_eq!(got[0], 1.0);
        for index in [1, 2, 3] {
            assert_eq!(got[index], 0.0, "sinc at an integer");
        }
        // Far out too, where `pi * x` has lost the digits that say it is a
        // multiple of pi.
        let far = wide(&sinc(&f64_tensor(vec![50.0, -1e6, 2f64.powi(60), 1e300])).unwrap());
        assert_eq!(far, vec![0.0; 4]);
    }

    #[test]
    fn the_sinc_series_and_the_quotient_agree_where_they_meet() {
        // The gradient switches formula at |pi x| = 0.1. If the two disagreed
        // there the gradient would have a step in it, which no amount of
        // testing either side alone would show.
        // Straddling by 1e-15 rather than something larger: the derivative
        // itself has a slope of about -pi^2/3 there, so over that gap its true
        // value moves by 7e-15, and anything the assertion below catches is a
        // step in the formula rather than the function going about its
        // business.
        let cutoff = 0.1 / PI;
        let just_below = gradient(sinc, &[cutoff - 1e-15])[0];
        let just_above = gradient(sinc, &[cutoff + 1e-15])[0];
        assert!(
            (just_below - just_above).abs() < 1e-13,
            "{just_below} vs {just_above}"
        );

        // And at the origin the derivative is zero by symmetry, which the
        // quotient cannot produce at all -- it is 0/0 there.
        assert_eq!(gradient(sinc, &[0.0])[0], 0.0);
    }

    #[test]
    fn sinc_gradient_matches_central_differences() {
        let values = [-2.3, -0.75, -0.01, 0.02, 0.4, 1.6, 3.25];
        let analytic = gradient(sinc, &values);
        let numeric = numeric_gradient(sinc, &values, 1e-6);
        assert_close(&analytic, &numeric, 1e-8, "sinc gradient");
    }

    #[test]
    fn lgamma_matches_the_values_it_is_named_for() {
        // gamma(1) = gamma(2) = 1, gamma(1/2) = sqrt(pi), gamma(5) = 24.
        let got = wide(&lgamma(&f64_tensor(vec![1.0, 2.0, 0.5, 5.0, 200.0])).unwrap());
        assert!(got[0].abs() < 1e-15 && got[1].abs() < 1e-15);
        assert!((got[2] - PI.sqrt().ln()).abs() < 1e-14);
        assert!((got[3] - 24f64.ln()).abs() < 1e-13);
        // The point of taking the logarithm: gamma(200) is past float64's top.
        assert!(got[4].is_finite() && (got[4] - 857.933_669_825_857).abs() < 1e-9);
    }

    #[test]
    fn lgamma_differentiates_to_digamma() {
        let values = [0.3, 1.0, 2.5, 7.75];
        let analytic = gradient(lgamma, &values);
        let expected = wide(&digamma(&f64_tensor(values.to_vec())).unwrap());
        assert_close(&analytic, &expected, 1e-14, "lgamma gradient");
        assert_close(
            &analytic,
            &numeric_gradient(lgamma, &values, 1e-6),
            1e-8,
            "against central differences",
        );
    }

    #[test]
    fn digamma_matches_the_values_it_is_named_for() {
        use std::f64::consts::EULER_GAMMA as EULER_MASCHERONI;
        let got = wide(&digamma(&f64_tensor(vec![1.0, 2.0, 0.5])).unwrap());
        assert!((got[0] + EULER_MASCHERONI).abs() < 1e-13);
        // psi(2) = 1 - gamma, from the recurrence psi(x+1) = psi(x) + 1/x.
        assert!((got[1] - (1.0 - EULER_MASCHERONI)).abs() < 1e-13);
        // psi(1/2) = -gamma - 2 log 2.
        assert!((got[2] + EULER_MASCHERONI + 2.0 * 2f64.ln()).abs() < 1e-13);
    }

    /// `logit` of a float64 under a clamp of `eps`, NaN for none, as the op
    /// takes it.
    fn logit_at(x: f64, eps: f64) -> f64 {
        let z = if eps.is_nan() {
            x
        } else {
            x.clamp(eps, 1.0 - eps)
        };
        crate::ops::arithmetic::exact_sum::activation_values(&[z], Activation::Logit)[0]
    }

    /// Values from a 40-digit evaluation at the doubles listed, straddling the
    /// quarter marks where the forms meet and reaching both ends, each within
    /// half an ulp.
    #[test]
    fn logit_matches_a_high_precision_reference_on_both_forms() {
        const CASES: [(f64, f64); 12] = [
            (1e-12, -27.63102111592755),
            (0.001, -6.906754778648554),
            (0.2, -1.3862943611198906),
            (0.2499999, -1.0986128220015141),
            (0.25, -1.0986122886681098),
            (0.2500001, -1.0986117553348476),
            (0.4999, -0.0004000000053332894),
            (0.5, 0.0),
            (0.5001, 0.0004000000053332894),
            (0.75, 1.0986122886681098),
            (0.9, 2.1972245773362196),
            (0.999999, 13.815509557935018),
        ];
        for (x, want) in CASES {
            let got = logit_at(x, f64::NAN);
            if want == 0.0 {
                assert_eq!(got, 0.0, "logit({x}) = {got}");
                continue;
            }
            let relative = ((got - want) / want).abs();
            assert!(
                relative < 1.2e-16,
                "logit({x}) = {got}, wanted {want} (relative {relative:e})"
            );
        }
    }

    /// Near a half the ratio is near one and its logarithm keeps almost none
    /// of the answer: the direct form was out by 1.1e-11 here, which this
    /// tolerance excludes by five orders. The identity has no such ratio.
    #[test]
    fn logit_keeps_its_digits_next_to_a_half() {
        for (x, want) in [
            (0.4999, -0.0004000000053332894),
            (0.5001, 0.0004000000053332894),
            (0.49999999, -3.999999997894577e-08),
        ] {
            let got = logit_at(x, f64::NAN);
            let relative = ((got - want) / want).abs();
            assert!(
                relative < 1.2e-16,
                "logit({x}) = {got}, wanted {want} (relative {relative:e})"
            );
        }
    }

    /// The ends, past them, and the clamp that exists to keep the ends finite.
    #[test]
    fn logit_answers_at_the_ends_and_under_the_clamp() {
        assert_eq!(logit_at(0.0, f64::NAN), f64::NEG_INFINITY);
        assert_eq!(logit_at(1.0, f64::NAN), f64::INFINITY);
        assert!(logit_at(1.5, f64::NAN).is_nan());
        assert!(logit_at(-0.5, f64::NAN).is_nan());
        assert!(logit_at(f64::NAN, f64::NAN).is_nan());
        // With a clamp the ends come back finite, at the logit of the clamp
        // bounds themselves. Those are not opposite numbers and the answers
        // are not either: `1 - 1e-6` is not a double, so `1 - (1 - 1e-6)` is
        // 1.0000000000287557e-6 rather than the `1e-6` at the other end. Each
        // side is checked against its own 40-digit value instead.
        for (bound, want) in [(0.0, -13.815509557963773), (1.0, 13.815509557935018)] {
            let got = logit_at(bound, 1e-6);
            let relative = ((got - want) / want).abs();
            assert!(
                relative < 1.2e-16,
                "clamped logit({bound}) = {got}, wanted {want} (relative {relative:e})"
            );
        }
    }

    #[test]
    fn digamma_matches_a_high_precision_reference_on_every_route() {
        // Each reference is the 40-digit value *at the double the test passes*,
        // not at the real number that rounds to it. Near the root those are
        // different questions: a step of one ulp in the argument moves the
        // answer by 2e-16, which against a value of 1e-6 is a relative 2e-10
        // -- four orders larger than the error being measured.
        const CASES: [(f64, f64); 11] = [
            (1.4616331449683622, 9.67671802512691e-07),
            (1.4615321449683623, -9.677165243504987e-05),
            (1.5116321449683623, 0.04730802478190584),
            (1.1116321449683624, -0.4072073587983321),
            (0.5, -1.9635100260214235),
            (3.5, 1.103156640645243),
            (11.999, 2.442574774329119),
            (12.001, 2.4427485780752995),
            (100000.0, 11.512920464961896),
            (-2.5, 1.103156640645243),
            (-0.3, 2.113309779635399),
        ];
        for (x, want) in CASES {
            let got = digamma_scalar(x);
            let relative = ((got - want) / want).abs();
            assert!(
                relative < 4e-15,
                "digamma({x}) = {got}, wanted {want} (relative {relative:e})"
            );
        }
    }

    /// Either side of the series window, where walking up to the asymptotic
    /// expansion added a dozen negative reciprocals to a total of about 2.5:
    /// 13 ulps at 1.054 and 14 at 1.999. References are 200-bit values at
    /// the doubles passed.
    #[test]
    fn digamma_is_within_a_few_ulps_either_side_of_the_series() {
        let cases = [
            (1.05363, -0.492296380827151),
            (1.99887, 0.42205530147762477),
            (0.897024, -0.7606626502649955),
            (2.04057, 0.44862213868034984),
            (0.92, -0.7171037973327289),
            (2.0, 0.42278433509846713),
            (1.0, -std::f64::consts::EULER_GAMMA),
            (0.25, -4.2274535333762655),
            (7.5, 1.9467574842460869),
            (11.5, 2.3982391295357814),
        ];
        for (x, want) in cases {
            let got: f64 = digamma_scalar(x);
            let ulps = (got - want).abs() / (want.abs() * f64::EPSILON / 2.0);
            assert!(
                ulps <= 6.0,
                "digamma({x}) = {got}, wanted {want} ({ulps} half-ulps)"
            );
        }
    }

    /// Next to a negative pole the reflection's cotangent is the whole
    /// answer, and it used to be taken of `pi * x` rounded: 2e-11 relative
    /// within 7e-5 of `-20`. References from 300-bit arithmetic.
    #[test]
    fn digamma_and_trigamma_keep_their_digits_next_to_a_pole() {
        let cases = [
            (-19.999931993712902, -14701.502067778356, 216222994.37518352),
            (-3.0000000001, 9999999173.852476, 9.999998345192786e+19),
            (-0.4999999999, 0.03648997487205682, 8.9348022004618),
            (-7.5, 2.08009081757942, 9.744766282170433),
        ];
        for (x, psi, psi1) in cases {
            let got = digamma_scalar(x);
            assert!(
                (got - psi).abs() <= 4e-16 * psi.abs(),
                "digamma({x}) = {got}, want {psi}"
            );
            let got = trigamma(x);
            assert!(
                (got - psi1).abs() <= 4e-16 * psi1.abs(),
                "trigamma({x}) = {got}, want {psi1}"
            );
        }
    }

    /// The first two are a thousandth and a millionth from the root, where
    /// `digamma` is small and any route that reaches it by subtracting two
    /// quantities of size one has nothing left. The series built around the
    /// zero has no such subtraction; the implementation this replaced was
    /// out by 7e-10 here, which this tolerance excludes by four orders.
    #[test]
    fn digamma_keeps_its_digits_next_to_the_root() {
        const ROOT: f64 = 1.4616321449683622;
        for (offset, want) in [
            (1e-6, 9.67671802512691e-07),
            (-1e-4, -9.677165243504987e-05),
        ] {
            let got = digamma_scalar(ROOT + offset);
            let relative = ((got - want) / want).abs();
            assert!(
                relative < 1e-13,
                "digamma(root {offset:+e}) = {got}, wanted {want} (relative {relative:e})"
            );
        }
        // And the root itself is smaller than any value either side of it.
        assert!(digamma_scalar(ROOT).abs() < 1e-15);
    }

    /// `psi(x + 1) = psi(x) + 1/x` has to hold across the seams as well as
    /// inside each route, which is what would break if a branch were
    /// misplaced by a step.
    #[test]
    fn digamma_obeys_its_recurrence_across_every_seam() {
        for x in [
            0.25,
            0.9,
            1.0616,
            1.0617,
            1.4616321449683622,
            1.8615,
            1.8617,
            2.5,
            7.0,
            11.0,
            11.9999,
            12.0,
            12.0001,
            40.0,
        ] {
            let stepped = digamma_scalar(x + 1.0);
            let expected = digamma_scalar(x) + 1.0 / x;
            let relative = ((stepped - expected) / expected).abs();
            assert!(
                relative < 2e-14,
                "psi({}) = {stepped} against psi({x}) + 1/{x} = {expected}",
                x + 1.0
            );
        }
    }

    /// The poles and the values that are not numbers, which the routes above
    /// have to answer before they divide by anything.
    #[test]
    fn digamma_answers_at_the_poles_and_beyond_them() {
        // Zero is reached from the side its sign names.
        assert_eq!(digamma_scalar(0.0), f64::NEG_INFINITY);
        assert_eq!(digamma_scalar(-0.0), f64::INFINITY);
        // A negative integer names no side, and the two disagree.
        for pole in [-1.0, -2.0, -50.0, -1e300] {
            assert!(digamma_scalar(pole).is_nan(), "at {pole}");
        }
        // Either side of a negative pole is still finite and of opposite sign.
        assert!(digamma_scalar(-1.0 - 1e-9) > 1e8);
        assert!(digamma_scalar(-1.0 + 1e-9) < -1e8);
        assert!(digamma_scalar(f64::NAN).is_nan());
        assert!(digamma_scalar(f64::NEG_INFINITY).is_nan());
        assert_eq!(digamma_scalar(f64::INFINITY), f64::INFINITY);
        // Just above zero the pole is approached from the right, as -1/x.
        assert!(digamma_scalar(1e-300) < -1e299);
    }

    #[test]
    fn trigamma_matches_its_closed_forms() {
        let sixth_of_pi_squared = PI * PI / 6.0;
        assert!((trigamma(1.0) - sixth_of_pi_squared).abs() < 1e-14);
        // psi'(x+1) = psi'(x) - 1/x^2.
        assert!((trigamma(2.0) - (sixth_of_pi_squared - 1.0)).abs() < 1e-14);
        assert!((trigamma(0.5) - PI * PI / 2.0).abs() < 1e-13);
        // Reflection: psi'(-1/2) + psi'(3/2) = pi^2 / sin^2(-pi/2) = pi^2.
        assert!((trigamma(-0.5) - (PI * PI / 2.0 + 4.0)).abs() < 1e-12);
        // Large arguments go straight to the expansion.
        assert!((trigamma(100.0) - 0.010_050_166_663_333_571).abs() < 1e-15);
        // The poles.
        assert_eq!(trigamma(0.0), f64::INFINITY);
        assert_eq!(trigamma(-3.0), f64::INFINITY);
        assert!(trigamma(f64::NAN).is_nan());
    }

    /// Below the crossover the series is summed with every rounding carried:
    /// in doubles it was 13 ulps out near thirty and 6 near nine. References
    /// are 200-bit values at the doubles passed; each is the nearest float.
    #[test]
    fn i0_and_i1_are_correctly_rounded_below_the_crossover() {
        let cases = [
            (0, 26.6132, 28080652006.10763),
            (0, 8.797, 903.2429611923352),
            (0, 29.9, 708478330489.0145),
            (1, -13.2106, -58198.322660846796),
            (1, 29.5, 469968885416.2773),
            (1, 0.25, 0.12597910894546793),
        ];
        for (order, x, want) in cases {
            let got: f64 = if order == 0 {
                i0_scalar(x)
            } else {
                i1_scalar(x)
            };
            assert_eq!(
                got.to_bits(),
                f64::to_bits(want),
                "I_{order}({x}) = {got}, wanted {want}"
            );
        }
        assert_eq!(i0_scalar(f64::INFINITY), f64::INFINITY);
        assert_eq!(i0_scalar(f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(i1_scalar(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(i1_scalar(-0.0).is_sign_negative() && i1e_scalar(-0.0).is_sign_negative());
    }

    #[test]
    fn the_scaled_forms_are_correctly_rounded_above_the_crossover() {
        // The first was five ulps low, the series' small terms rounded away.
        let cases = [
            (0, 44.65043493139369, 0.05987244328919441),
            (0, 30.0, 0.0731459464822373),
            (0, 512.25, 0.01763092764367014),
            (1, 170.0183838313482, 0.030528213722980924),
            (1, -96.5, -0.04045292334307893),
        ];
        for (order, x, want) in cases {
            let got = if order == 0 {
                i0e_scalar(x)
            } else {
                i1e_scalar(x)
            };
            assert_eq!(
                got.to_bits(),
                f64::to_bits(want),
                "exp(-|x|) I_{order}({x}) = {got}, wanted {want}"
            );
        }
        // Past where `exp(x)` overflows, and short of where they do.
        for (got, want) in [
            (i0_scalar(710.0), 3.345334558619656e306),
            (i1_scalar(-712.5), -4.0654371450013245e307),
        ] {
            assert!((got - want).abs() <= 3e-16 * want.abs(), "{got} vs {want}");
        }
        assert_eq!(i0_scalar(714.0), f64::INFINITY);
        assert_eq!(i0e_scalar(f64::INFINITY), 0.0);
    }

    /// `I_v(t)` by its defining series in extended range, for a reference the
    /// implementation shares no code with.
    fn bessel_reference(order: u32, t: f64) -> f64 {
        let half = t / 2.0;
        let mut term = half.powi(order as i32) / (1..=order).map(|k| k as f64).product::<f64>();
        let mut total = term;
        for k in 1..4000 {
            term *= half * half / (k as f64 * (k as f64 + order as f64));
            total += term;
            if term <= 1e-19 * total {
                break;
            }
        }
        total
    }

    #[test]
    fn the_bessel_functions_match_their_series_on_both_sides_of_the_crossover() {
        for &x in &[
            0.0,
            1e-8,
            0.1,
            1.0,
            5.0,
            29.9,
            BESSEL_CROSSOVER,
            30.1,
            50.0,
            100.0,
            -3.0,
            -40.0,
        ] {
            let t = x.abs();
            let scale = (-t).exp();
            let (zero, one) = (bessel_reference(0, t), bessel_reference(1, t));
            let sign = if x < 0.0 { -1.0 } else { 1.0 };
            assert!(
                (i0e_scalar(x) - zero * scale).abs() <= 1e-14 * (zero * scale),
                "i0e at {x}"
            );
            assert!(
                (i1e_scalar(x) - sign * one * scale).abs() <= 1e-14 * (one * scale).max(1e-300),
                "i1e at {x}"
            );
        }
    }

    #[test]
    fn erfcx_matches_the_product_it_is_named_for_where_the_product_exists() {
        for &x in &[
            0.0_f64, 1e-8, 0.1, 0.5, 1.0, 3.0, 7.0, 7.999, -0.5, -2.0, -5.0, -20.0,
        ] {
            let product = (x * x).exp() * erfc(x);
            assert!(
                (erfcx_scalar(x) - product).abs() <= 1e-14 * product.abs(),
                "at {x}: {} against {product}",
                erfcx_scalar(x)
            );
        }
    }

    #[test]
    fn erfcx_is_finite_where_the_product_cannot_be_formed() {
        // `erfc(30)` has underflowed to zero and `exp(900)` is infinite, so the
        // product is `inf * 0`; the answer is 0.0188.
        assert_eq!(erfc(30.0), 0.0);
        assert!((30.0_f64 * 30.0).exp().is_infinite());
        let value = erfcx_scalar(30.0);
        assert!((value - 0.018_795_888_861_416_76).abs() < 1e-15);
        // And it keeps going: `1/(x sqrt(pi))` is what it approaches.
        for &x in &[100.0_f64, 1e4, 1e100] {
            let limit = 1.0 / (x * PI.sqrt());
            assert!((erfcx_scalar(x) - limit).abs() <= 1e-3 * limit, "at {x}");
        }
    }

    #[test]
    fn erfcx_agrees_across_its_own_crossover() {
        let product = (ERFCX_CROSSOVER * ERFCX_CROSSOVER).exp() * erfc(ERFCX_CROSSOVER);
        // The asymptotic branch, reached by asking for the crossover exactly.
        let asymptotic = erfcx_scalar(ERFCX_CROSSOVER);
        assert!(
            (asymptotic - product).abs() <= 1e-14 * product,
            "{asymptotic} against {product}"
        );
    }

    /// References from 300-bit arithmetic. The slope used to be formed as
    /// `2 x erfcx(x) - 2/sqrt(pi)`, two terms that agree to `2 x^2` parts in
    /// one: seven digits gone at `1e4`, the wrong sign at `1e12`.
    #[test]
    fn erfcx_and_its_slope_keep_their_digits_far_out() {
        let cases = [
            (3.0, 0.17900115118138996, -0.05437226000717287),
            (7.9, 0.07085747736739713, -0.008831024690637856),
            (8.0, 0.06998516620088092, -0.008616507881417731),
            (10.0, 0.05614099274382259, -0.0055593122190608565),
            (100.0, 0.005641613782989433, -5.6410497625993184e-05),
            (1e4, 5.641895807268084e-05, -5.641895750849127e-09),
            (1e8, 5.641895835477562e-09, -5.641895835477562e-17),
            (1e12, 5.641895835477563e-13, -5.641895835477563e-25),
            (-3.0, 16205.988853999586, -97237.06150316462),
        ];
        for (x, value, slope) in cases {
            let got = erfcx_scalar(x);
            assert!(
                (got - value).abs() <= 4e-16 * value.abs(),
                "erfcx({x}) = {got}, want {value}"
            );
            // Below the crossover the slope is still that subtraction, which
            // multiplies `erfcx`'s own error by up to `1 + 2 x^2`.
            let conditioning = if (0.0..ERFCX_CROSSOVER).contains(&x) {
                1.0 + 2.0 * x * x
            } else {
                4.0
            };
            let got = erfcx_derivative(x);
            assert!(
                (got - slope).abs() <= 4e-16 * conditioning * slope.abs(),
                "erfcx'({x}) = {got}, want {slope}"
            );
        }
        assert_eq!(erfcx_derivative(f64::INFINITY), 0.0);
    }

    #[test]
    fn erfcx_is_correctly_rounded_past_the_crossover() {
        // Two ulps out before, the roundings of the asymptotic form left in.
        let cases = [
            (8.0, 0.06998516620088092),
            (10.0, 0.05614099274382259),
            (2441.878009286336, 0.00023104738815486164),
            (1e200, 5.641895835477563e-201),
            // Where `x sqrt(pi)` overflows, and the answer is subnormal.
            (1.5e308, 3.761263890318373e-309),
        ];
        for (x, want) in cases {
            let got = erfcx_scalar(x);
            assert_eq!(
                got.to_bits(),
                f64::to_bits(want),
                "erfcx({x}) = {got}, want {want}"
            );
        }
    }

    #[test]
    fn the_inverse_error_function_s_slope_keeps_its_digits_near_the_ends() {
        // `exp(erfinv(x)^2)` there multiplied `erfinv`'s own rounding by
        // `2 erfinv(x)^2`, and was thirty ulps out.
        let cases = [
            (0.9999999995677267, 255800173.6168971),
            (1.0 - 2f64.powi(-40), 106817285124.65913),
            (-0.75, 1.7174997693674523),
            (0.999999, 139146.31032670866),
        ];
        for (x, want) in cases {
            let got = (ERFINV_D.1)(x, 1.0, [0.0; 2]);
            assert!(
                (got - want).abs() <= 3.0 * f64::EPSILON * want,
                "erfinv'({x}) = {got}, want {want}"
            );
        }
        assert_eq!((ERFINV_D.1)(1.0, 1.0, [0.0; 2]), f64::INFINITY);
        assert!((ERFINV_D.1)(1.5, 1.0, [0.0; 2]).is_nan());
    }

    #[test]
    fn erfcx_overflows_only_where_its_value_does() {
        // `erfcx(-x)` grows like `2 exp(x^2)`, which passes the top of a double
        // a little past -26.6.
        assert!(erfcx_scalar(-26.0).is_finite());
        assert!(erfcx_scalar(-30.0).is_infinite());
        assert!(erfcx_scalar(f64::NAN).is_nan());
    }

    #[test]
    fn erfcx_differentiates_to_its_own_closed_form() {
        let values = [0.0, 0.5, 3.0, 8.5, 20.0, -2.0];
        let analytic = gradient(erfcx, &values);
        let expected: Vec<f64> = values
            .iter()
            .map(|&v| 2.0 * v * erfcx_scalar(v) - 2.0 / PI.sqrt())
            .collect();
        assert_close(&analytic, &expected, 1e-14, "erfcx gradient");
        assert_close(
            &analytic,
            &numeric_gradient(erfcx, &values, 1e-6),
            1e-6,
            "against central differences",
        );
    }

    #[test]
    fn the_two_series_agree_where_they_meet() {
        // Evaluated at the crossover itself rather than either side of it: the
        // two are different mathematics and have to give the same answer there,
        // and comparing points a whisker apart would measure the function's own
        // slope instead -- which at thirty is enough to swamp the agreement.
        for order in [0_u32, 1] {
            let series = bessel_series(order, BESSEL_CROSSOVER) * (-BESSEL_CROSSOVER).exp();
            let asymptotic = scaled_bessel_asymptotic(order, BESSEL_CROSSOVER);
            assert!(
                (series - asymptotic).abs() <= 1e-14 * series.abs(),
                "order {order}: series {series:?} against asymptotic {asymptotic:?}"
            );
        }
    }

    #[test]
    fn the_asymptotic_series_takes_a_fixed_number_of_terms() {
        // Which is the point of choosing one: the answer must not depend on
        // where a data-dependent stopping rule happened to stop. Two arguments
        // a billionth apart differ by the function's slope and nothing else.
        let slope = i1e_scalar(BESSEL_CROSSOVER) - i0e_scalar(BESSEL_CROSSOVER);
        let below = i0e_scalar(BESSEL_CROSSOVER + 1e-9);
        let above = i0e_scalar(BESSEL_CROSSOVER + 3e-9);
        assert!(
            ((above - below) - 2e-9 * slope).abs() <= 1e-16,
            "{below:?} to {above:?} against a slope of {slope:?}"
        );
    }

    #[test]
    fn the_scaled_bessels_stay_finite_where_the_plain_ones_overflow() {
        // `i0(750)` is past the top of a double and `i0e(750)` is 0.0146.
        assert!(i0(&f64_tensor(vec![750.0])).is_ok());
        assert!(wide(&i0(&f64_tensor(vec![750.0])).unwrap())[0].is_infinite());
        let scaled = wide(&i0e(&f64_tensor(vec![750.0])).unwrap())[0];
        assert!(scaled.is_finite() && scaled > 0.0);
        // `1/sqrt(2 pi t)` is what it approaches, from above.
        let limit = 1.0 / (2.0 * PI * 750.0).sqrt();
        assert!(scaled > limit && scaled < limit * 1.001);
    }

    #[test]
    fn the_bessel_gradients_match_central_differences() {
        let values = [0.0, 0.3, 1.0, 5.0, 20.0, -2.0, -25.0];
        for (name, op) in [
            ("i0", i0 as fn(&Tensor) -> Result<Tensor>),
            ("i1", i1 as fn(&Tensor) -> Result<Tensor>),
            ("i0e", i0e as fn(&Tensor) -> Result<Tensor>),
            ("i1e", i1e as fn(&Tensor) -> Result<Tensor>),
        ] {
            assert_close(
                &gradient(op, &values),
                &numeric_gradient(op, &values, 1e-6),
                1e-6,
                name,
            );
        }
    }

    #[test]
    fn the_first_bessel_is_the_derivative_of_the_zeroth() {
        let values = [0.2, 1.5, 6.0, 25.0];
        let expected = wide(&i1(&f64_tensor(values.to_vec())).unwrap());
        assert_close(&gradient(i0, &values), &expected, 1e-14, "i0' == i1");
    }

    #[test]
    fn polygamma_agrees_with_the_two_orders_that_have_their_own_route() {
        // Orders 0 and 1 are `digamma` and `trigamma`; the general path has to
        // be the same function, or the family has a seam in it.
        for &x in &[0.25_f64, 0.5, 1.0, 2.5, 7.0, 40.0] {
            assert!((polygamma_scalar(0, x) - digamma_scalar(x)).abs() < 1e-15);
            assert!((polygamma_scalar(1, x) - trigamma(x)).abs() <= 1e-14 * trigamma(x).abs());
        }
    }

    /// Orders and arguments where the scaled sum was tens to hundreds of ulps
    /// out -- the middle of the range at high order, and the edge of
    /// underflow, where the tail went subnormal before its bracket was
    /// applied. References are 200-bit values at the doubles passed.
    #[test]
    fn polygamma_is_within_a_few_ulps_at_every_order() {
        let cases = [
            (3, 12.0883, 0.0012804458934699784),
            (5, 9.5, 0.0004002927721168353),
            (10, 4.25, -0.49561885678680834),
            (10, 18.75, -8.733691867796471e-08),
            (30, 138900000000.0, -4.628832313880745e-304),
            (100, 13890.0, -5.0273774960827806e-259),
            (2, 0.001, -2000000002.3976321),
            (169, 25.0, 9.573800601666352e+66),
        ];
        for (order, x, want) in cases {
            let got: f64 = polygamma_scalar(order, x);
            let ulps = (got - want).abs() / (want.abs() * f64::EPSILON / 2.0);
            assert!(
                ulps <= 8.0,
                "polygamma({order}, {x}) = {got}, wanted {want} ({ulps} half-ulps)"
            );
        }
    }

    #[test]
    fn polygamma_matches_its_closed_forms() {
        // `polygamma(n, 1) = (-1)^(n+1) n! zeta(n + 1)`, and the zeta values at
        // small integers are known exactly.
        let zeta_3 = 1.202_056_903_159_594_3;
        let zeta_4 = std::f64::consts::PI.powi(4) / 90.0;
        let zeta_5 = 1.036_927_755_143_37;
        assert!((polygamma_scalar(2, 1.0) - (-2.0 * zeta_3)).abs() < 1e-14);
        assert!((polygamma_scalar(3, 1.0) - (6.0 * zeta_4)).abs() < 1e-13);
        assert!((polygamma_scalar(4, 1.0) - (-24.0 * zeta_5)).abs() < 1e-12);

        // The recurrence, which the walk uses and so cannot itself be right by
        // accident: `polygamma(n, x + 1) = polygamma(n, x) + (-1)^n n! / x^(n+1)`.
        for order in 2..=6_u32 {
            let factorial: f64 = (1..=order).map(|k| k as f64).product();
            let sign = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
            for &x in &[0.3_f64, 1.7, 5.5, 30.0] {
                let term = factorial / x.powi(order as i32 + 1);
                let stepped = polygamma_scalar(order, x + 1.0);
                let expected = polygamma_scalar(order, x) + sign * term;
                // The two sides of the recurrence cancel almost entirely for a
                // small `x`, so the error that matters is measured against what
                // cancelled rather than against the little that survived.
                assert!(
                    (stepped - expected).abs() <= 1e-14 * term.abs().max(stepped.abs()),
                    "order {order} at {x}: {stepped} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn polygamma_takes_the_sign_of_the_limit_from_the_right_at_a_pole() {
        // Which is what `digamma` and `trigamma` already answer at theirs, and
        // is the only sign the two sides agree on for an odd order.
        assert_eq!(polygamma_scalar(2, 0.0), f64::NEG_INFINITY);
        assert_eq!(polygamma_scalar(3, 0.0), f64::INFINITY);
        assert_eq!(polygamma_scalar(0, 0.0), f64::NEG_INFINITY);
        assert_eq!(polygamma_scalar(1, -1.0), f64::INFINITY);
        assert!(polygamma_scalar(4, f64::NAN).is_nan());
    }

    #[test]
    fn above_order_one_the_negative_half_says_nan_rather_than_guessing() {
        for &x in &[-0.5_f64, -1.0, -10.5, -1.0e6] {
            assert!(polygamma_scalar(2, x).is_nan(), "at {x}");
            assert!(polygamma_scalar(7, x).is_nan(), "at {x}");
        }
        // Orders zero and one reach the negative half by routes the general one
        // does not have, and keep it.
        assert!(trigamma(-1.0e9 + 0.5).is_finite());
        assert!(polygamma_scalar(1, -0.5).is_finite());
        assert!(polygamma_scalar(0, -0.5).is_finite());
        // Zero itself is the pole, not the negative half.
        assert_eq!(polygamma_scalar(2, 0.0), f64::NEG_INFINITY);
        assert_eq!(polygamma_scalar(3, 0.0), f64::INFINITY);
    }

    #[test]
    fn polygamma_refuses_an_order_it_cannot_carry() {
        let tensor = f64_tensor(vec![1.0]);
        assert!(polygamma(-1, &tensor).is_err());
        assert!(polygamma(POLYGAMMA_MAX_ORDER as i64 + 1, &tensor).is_err());
        // At the cap both the value and its derivative are still finite.
        assert!(polygamma_scalar(POLYGAMMA_MAX_ORDER, 1.0).is_finite());
        assert!(polygamma_scalar(POLYGAMMA_MAX_ORDER + 1, 1.0).is_finite());
    }

    #[test]
    fn polygamma_differentiates_to_the_next_order() {
        fn second(tensor: &Tensor) -> Result<Tensor> {
            polygamma(2, tensor)
        }
        let values = [0.4, 1.0, 2.5, 9.0];
        let analytic = gradient(second, &values);
        let expected: Vec<f64> = values.iter().map(|&v| polygamma_scalar(3, v)).collect();
        assert_close(&analytic, &expected, 1e-14, "polygamma gradient");
        assert_close(
            &analytic,
            &numeric_gradient(second, &values, 1e-6),
            1e-5,
            "against central differences",
        );
    }

    #[test]
    fn digamma_differentiates_to_trigamma() {
        let values = [0.4, 1.0, 3.5, 9.0];
        let analytic = gradient(digamma, &values);
        let expected: Vec<f64> = values.iter().map(|&v| trigamma(v)).collect();
        assert_close(&analytic, &expected, 1e-14, "digamma gradient");
        assert_close(
            &analytic,
            &numeric_gradient(digamma, &values, 1e-6),
            1e-7,
            "against central differences",
        );
    }

    #[test]
    fn erfinv_inverts_erf() {
        let values = [-0.99, -0.4, 0.0, 0.25, 0.9];
        let inverted = wide(&erfinv(&f64_tensor(values.to_vec())).unwrap());
        let back = wide(&crate::ops::activation::erf(&f64_tensor(inverted)).unwrap());
        assert_close(&back, &values, 1e-13, "erf(erfinv(x))");
    }

    #[test]
    fn erfinv_is_infinite_at_the_endpoints_and_nan_beyond_them() {
        let got = wide(&erfinv(&f64_tensor(vec![1.0, -1.0, 1.5, -2.0])).unwrap());
        assert_eq!(got[0], f64::INFINITY);
        assert_eq!(got[1], f64::NEG_INFINITY);
        assert!(
            got[2].is_nan() && got[3].is_nan(),
            "erf never reaches past 1, so nothing inverts to there"
        );
    }

    #[test]
    fn erfinv_gradient_matches_central_differences() {
        let values = [-0.8, -0.2, 0.0, 0.35, 0.95];
        assert_close(
            &gradient(erfinv, &values),
            &numeric_gradient(erfinv, &values, 1e-6),
            1e-7,
            "erfinv gradient",
        );
    }

    #[test]
    fn the_f32_arm_agrees_with_the_f64_one() {
        let values = [0.25f32, 0.75, 1.5, 3.0];
        let wide_values: Vec<f64> = values.iter().map(|&v| v as f64).collect();
        type Unary = fn(&Tensor) -> Result<Tensor>;
        for (name, op) in [
            ("exp2", exp2 as Unary),
            ("sinc", sinc),
            ("lgamma", lgamma),
            ("digamma", digamma),
        ] {
            let single = narrow(&op(&f32_tensor(values.to_vec())).unwrap());
            let double = wide(&op(&f64_tensor(wide_values.clone())).unwrap());
            for (index, (&s, &d)) in single.iter().zip(&double).enumerate() {
                let scale = (d.abs() as f32).max(1.0);
                assert!(
                    (s - d as f32).abs() <= 1e-6 * scale,
                    "{name}[{index}]: {s} vs {d}"
                );
            }
        }
    }

    #[test]
    fn an_integer_tensor_is_widened_and_a_mask_is_refused_by_name() {
        let integers = Tensor::new(
            Arc::new(TensorData::from_vec_i64(vec![0, 1], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Int64,
            Device::cpu(),
            false,
        );
        // These answer in real numbers, so an integer argument widens. `0` and
        // `1` are the only integers `logit` and `erfinv` are real at.
        for (name, result) in [
            ("exp2", exp2(&integers)),
            ("sinc", sinc(&integers)),
            ("lgamma", lgamma(&integers)),
            ("digamma", digamma(&integers)),
            ("erfinv", erfinv(&integers)),
            ("logit", logit(&integers, None)),
        ] {
            let widened = result.unwrap_or_else(|e| panic!("{name} refused an integer: {e}"));
            assert_eq!(widened.dtype(), DataType::Float64, "{name}");
        }

        let mask = Tensor::new(
            Arc::new(TensorData::from_vec(
                vec![true, false],
                DataType::Bool,
                Device::cpu(),
            )),
            Shape::new(vec![2]),
            DataType::Bool,
            Device::cpu(),
            false,
        );
        for (name, result) in [
            ("exp2", exp2(&mask)),
            ("sinc", sinc(&mask)),
            ("lgamma", lgamma(&mask)),
            ("digamma", digamma(&mask)),
            ("erfinv", erfinv(&mask)),
            ("logit", logit(&mask, None)),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(name), "{name} is missing from {error:?}");
        }
    }
}
