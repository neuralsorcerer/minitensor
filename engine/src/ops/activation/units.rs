// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The named activation units, on one skeleton.
//!
//! Each of these is the same shape: a value kernel, a chain-rule kernel, a
//! dtype dispatch and a gradient node. Only the first two say anything about
//! the op, so only those are written per unit; the rest is shared, and the
//! derivative sits next to the function it differentiates.
//!
//! Scalar parameters travel as a fixed-size array so one signature covers
//! `mish` (which takes none), `celu` (one) and `hardtanh` (two). They are
//! converted to the working width once per call rather than per element.

use super::*;
use crate::{
    autograd::{ActivationUnitBackward, with_grad_fn},
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::Activation,
    ops::map::unary_map,
    tensor::{DataType, Tensor, TensorData},
};
use std::sync::Arc;

/// Up to two scalar parameters, in the working width.
pub type UnitParams<T> = [T; 2];

/// An activation's value kernel, in both float widths. Both take the
/// parameters as the float64s given: a float32 kernel that compares against
/// one, or computes with it, answers for that number and not its float32.
pub type UnitKernel = (
    fn(f32, UnitParams<f64>) -> f32,
    fn(f64, UnitParams<f64>) -> f64,
);

/// An activation's chain rule, `(input, grad_out, params) -> grad_in`, in both
/// float widths, the parameters as [`UnitKernel`] takes them.
pub type UnitGradKernel = (
    fn(f32, f32, UnitParams<f64>) -> f32,
    fn(f64, f64, UnitParams<f64>) -> f64,
);

/// Apply a unit: `unary_unit!(tensor, name, KERNEL, GRAD_KERNEL, params)`.
///
/// A macro so that each kernel reaches the element loop as a closure naming
/// the constant, which the compiler calls -- and inlines -- directly. Passed
/// as a function pointer it was a value carried into the pool's workers and
/// called indirectly once per element, with nothing inlined or vectorized:
/// `hardtanh` cost ten times the `clamp` it is.
macro_rules! unary_unit {
    ($tensor:expr, $name:expr, $kernel:expr, $grad:expr, $params:expr $(,)?) => {
        $crate::ops::activation::units::unary_unit_with(
            $tensor,
            $name,
            (|x, p| ($kernel.0)(x, p), |x, p| ($kernel.1)(x, p)),
            (|x, g, p| ($grad.0)(x, g, p), |x, g, p| ($grad.1)(x, g, p)),
            $params,
        )
    };
}

/// [`unary_unit!`] with the kernels called through their pointers: one copy
/// of the element loops and of the chain rule's serves every unit applied so,
/// rather than a copy each, some 15 KB apiece. For the units each of whose
/// values costs far more than the indirect call -- the special functions,
/// whose kernels are series and continued fractions -- where inlining them
/// buys nothing; the cheap ones, a clamp or a line, keep [`unary_unit!`].
pub(crate) fn unary_unit_called(
    tensor: &Tensor,
    name: &'static str,
    value: UnitKernel,
    grad: UnitGradKernel,
    params: UnitParams<f64>,
) -> Result<Tensor> {
    unary_unit_with(tensor, name, value, grad, params)
}

/// Attach a unit's chain rule, its kernel called through its pointer as in
/// [`unary_unit_called`], to values computed some other way.
pub(crate) fn unary_unit_from_data_called(
    tensor: &Tensor,
    name: &'static str,
    output_data: TensorData,
    grad: UnitGradKernel,
    params: UnitParams<f64>,
) -> Result<Tensor> {
    unary_unit_from_data_with(tensor, name, output_data, grad, params)
}

/// Defines one [`UnitKernel`] from a single body, instantiated at both widths.
/// The body has to typecheck as `f32` and as `f64`, so it may not name either;
/// its float32 copy sees the parameters narrowed, which only a kernel that
/// does not depend on them may.
macro_rules! unit_kernel {
    ($(#[$meta:meta])* $name:ident, |$x:pat_param, $p:pat_param| $body:expr) => {
        $(#[$meta])*
        const $name: UnitKernel = {
            #[inline(always)]
            fn narrow($x: f32, params: UnitParams<f64>) -> f32 {
                let $p: UnitParams<f32> = params.map(|v| v as f32);
                $body
            }
            #[inline(always)]
            fn wide($x: f64, $p: UnitParams<f64>) -> f64 {
                $body
            }
            (narrow, wide)
        };
    };
}

/// [`unit_kernel!`] for the chain rule, which also takes the incoming gradient.
/// Given an activation `= kind` whose exact slope there is, a float32 that
/// the float64 leaves beside a halfway point is taken from it.
macro_rules! unit_grad_kernel {
    ($(#[$meta:meta])* $name:ident, |$x:pat_param, $g:pat_param, $p:pat_param| $body:expr) => {
        $(#[$meta])*
        const $name: UnitGradKernel = {
            // A float32 gradient is the float64 one rounded once: in float32
            // each step of the body rounded, and the incoming gradient's
            // product again.
            #[inline(always)]
            fn narrow(x: f32, g: f32, p: UnitParams<f64>) -> f32 {
                wide(f64::from(x), f64::from(g), p) as f32
            }
            #[inline(always)]
            fn wide($x: f64, $g: f64, $p: UnitParams<f64>) -> f64 {
                $body
            }
            (narrow, wide)
        };
    };
    ($(#[$meta:meta])* $name:ident = $kind:expr,
     |$x:pat_param, $g:pat_param, $p:pat_param| $body:expr) => {
        $(#[$meta])*
        const $name: UnitGradKernel = {
            // The float64 within a few ulps of the exact product, narrowed
            // once; beside a float32 halfway point, the exact product's
            // float32.
            #[inline(always)]
            fn narrow(x: f32, g: f32, p: UnitParams<f64>) -> f32 {
                let wide = wide(f64::from(x), f64::from(g), p);
                $crate::ops::simd::narrowed_near(wide, || {
                    $crate::ops::arithmetic::exact_sum::activation_slope_f32(x, g, $kind)
                })
            }
            #[inline(always)]
            fn wide($x: f64, $g: f64, $p: UnitParams<f64>) -> f64 {
                $body
            }
            (narrow, wide)
        };
    };
}

// The two macros above are the whole per-op cost of this skeleton, so the
// special functions in `ops::special` reach for them rather than restating it.
pub(crate) use {unit_grad_kernel, unit_kernel};

/// `1 / (1 + exp(-x))`, evaluated on whichever side of zero keeps the
/// exponential from overflowing. Several units below need it, and none of them
/// can call the tensor-level `sigmoid` from inside an element kernel.
macro_rules! stable_sigmoid {
    ($x:expr) => {{
        // As `ops::util::stable_sigmoid_f64` is, without a branch on the sign.
        let x = $x;
        let e = (-x.abs()).exp();
        std::hint::select_unpredictable(x >= 0.0, 1.0, e) / (1.0 + e)
    }};
}

// --- hardtanh, and relu6 on top of it --------------------------------------

/// `x` clamped to `[p[0], p[1]]`, a bound the float nearest it. NaN
/// survives, as it does for `clamp`. A float32 `x` is compared with the
/// bounds themselves: against their float32s, an `x` that a bound had
/// rounded onto from below counted as on that bound, not past it.
const HARDTANH: UnitKernel = {
    #[inline(always)]
    fn narrow(x: f32, p: UnitParams<f64>) -> f32 {
        let wide = f64::from(x);
        if wide < p[0] {
            p[0] as f32
        } else if wide > p[1] {
            p[1] as f32
        } else {
            x
        }
    }
    #[inline(always)]
    fn wide(x: f64, p: UnitParams<f64>) -> f64 {
        if x < p[0] {
            p[0]
        } else if x > p[1] {
            p[1]
        } else {
            x
        }
    }
    (narrow, wide)
};

/// Flat outside the bounds, so the gradient is the incoming one strictly
/// inside them and zero elsewhere -- the endpoints included, where the
/// one-sided derivatives disagree; a float32 `x` against the bounds given.
const HARDTANH_D: UnitGradKernel = {
    #[inline(always)]
    fn narrow(x: f32, g: f32, p: UnitParams<f64>) -> f32 {
        let wide = f64::from(x);
        if wide > p[0] && wide < p[1] { g } else { 0.0 }
    }
    #[inline(always)]
    fn wide(x: f64, g: f64, p: UnitParams<f64>) -> f64 {
        if x > p[0] && x < p[1] { g } else { 0.0 }
    }
    (narrow, wide)
};

// --- hardsigmoid and hardswish ---------------------------------------------

/// The piecewise-linear stand-in for `sigmoid`: `0` below -3, `1` above 3,
/// `(x + 3) / 6` between. No exponential, which is the point of it.
///
/// Rounded once, as `(x + 3) / 6`: `x / 6 + 1/2` cancelled near -3, where the
/// answer is small and the two terms are near `-1/2` and `1/2` -- a float64
/// answer there was some 10^6 ulps out, and a float32 one a quarter of
/// itself. A float32 `x` plus 3 is exact in float64, and its quotient by 6
/// narrows as the exact one would; a float64 one is the exact sum over 6,
/// settled by a bound.
const HARDSIGMOID: UnitKernel = {
    #[inline(always)]
    fn narrow(x: f32, _p: UnitParams<f64>) -> f32 {
        if x <= -3.0 {
            0.0
        } else if x >= 3.0 {
            1.0
        } else {
            ((f64::from(x) + 3.0) / 6.0) as f32
        }
    }
    #[inline(always)]
    fn wide(x: f64, _p: UnitParams<f64>) -> f64 {
        if x <= -3.0 {
            0.0
        } else if x >= 3.0 {
            1.0
        } else if x.is_nan() {
            x
        } else {
            sum_over_six(x)
        }
    }
    (narrow, wide)
};

/// The float64 nearest `(x + 3) / 6`, for `x` in `(-3, 3)`.
#[inline(never)]
fn sum_over_six(x: f64) -> f64 {
    use crate::ops::arithmetic::exact_sum::{Product, difference_over, ratio_of_products_once};
    difference_over::<f64, false>(x, -3.0, 6.0).unwrap_or_else(|| {
        let term = |value: f64| Product::new([(value, 0.0), (1.0, 0.0), (1.0, 0.0)], false);
        ratio_of_products_once(&[term(x), term(3.0)], &[term(6.0)])
    })
}

unit_grad_kernel!(
    /// `1/6` on the sloped segment, zero on the flats.
    HARDSIGMOID_D,
    |x, g, _p| if x > -3.0 && x < 3.0 { g / 6.0 } else { 0.0 }
);

/// `x * hardsigmoid(x)`: the piecewise-linear stand-in for `silu`.
///
/// A float32 `x` is taken through float64, where `x (x + 3)` is exact -- the
/// sum needs at most 26 bits and the product 50 -- so the division is the one
/// rounding before the last. In float32 all three operations rounded, and the
/// answer was nearly two ulps out.
const HARDSWISH: UnitKernel = {
    #[inline(always)]
    fn narrow(x: f32, _p: UnitParams<f64>) -> f32 {
        if x <= -3.0 {
            0.0
        } else if x >= 3.0 {
            x
        } else {
            let x = f64::from(x);
            (x * (x + 3.0) / 6.0) as f32
        }
    }
    #[inline(always)]
    fn wide(x: f64, _p: UnitParams<f64>) -> f64 {
        if x <= -3.0 {
            0.0
        } else if x >= 3.0 || x == 0.0 || x.is_nan() {
            x
        } else {
            swish_quotient(x)
        }
    }
    (narrow, wide)
};

/// The float64 nearest `x (x + 3) / 6`, for `x` in `(-3, 3)` and not zero:
/// `x + 3` a two-sum's pair, `x` times each part carried with the product's
/// error, settled by a bound, and the exact quotient where it cannot say.
#[inline(never)]
fn swish_quotient(x: f64) -> f64 {
    use crate::ops::arithmetic::exact_sum::{
        Carried, Product, ratio_of_products_once, ratio_settled,
    };
    use crate::ops::arithmetic::rounded_once::{product_error, two_sum};
    let (sum, rest) = two_sum(x, 3.0);
    let product = x * sum;
    let error = product_error(x, sum, product);
    let tail = x * rest;
    let low = error + tail;
    // The tail's rounding and the low part's, and what a product among the
    // subnormals drops.
    let slack = (tail.abs() + low.abs()) * 2f64.powi(-52) + f64::from_bits(4);
    ratio_settled::<f64, false>(Carried::of(product, low, slack), (6.0, 0.0)).unwrap_or_else(|| {
        let term = |a: f64, b: f64| Product::new([(a, 0.0), (b, 0.0), (1.0, 0.0)], false);
        ratio_of_products_once(&[term(x, x), term(3.0, x)], &[term(6.0, 1.0)])
    })
}
unit_grad_kernel!(
    /// `d/dx x(x+3)/6 = (2x+3)/6` on the quadratic segment; `0` and `1` on the
    /// flats either side.
    HARDSWISH_D,
    |x, g, _p| if x <= -3.0 {
        0.0
    } else if x >= 3.0 {
        g
    } else {
        g * (2.0 * x + 3.0) / 6.0
    }
);

// --- threshold and softshrink ----------------------------------------------

/// `x` where it exceeds `p[0]`, the replacement `p[1]` elsewhere, the float
/// nearest it. Asked as `x <= p[0]` so that NaN, which fails every
/// comparison, is passed through rather than replaced; a float32 `x` against
/// the threshold given, which its float32 may have rounded onto `x`.
const THRESHOLD: UnitKernel = {
    #[inline(always)]
    fn narrow(x: f32, p: UnitParams<f64>) -> f32 {
        if f64::from(x) <= p[0] { p[1] as f32 } else { x }
    }
    #[inline(always)]
    fn wide(x: f64, p: UnitParams<f64>) -> f64 {
        if x <= p[0] { p[1] } else { x }
    }
    (narrow, wide)
};

/// The replacement does not depend on `x`, so nothing flows through it.
const THRESHOLD_D: UnitGradKernel = {
    #[inline(always)]
    fn narrow(x: f32, g: f32, p: UnitParams<f64>) -> f32 {
        if f64::from(x) > p[0] { g } else { 0.0 }
    }
    #[inline(always)]
    fn wide(x: f64, g: f64, p: UnitParams<f64>) -> f64 {
        if x > p[0] { g } else { 0.0 }
    }
    (narrow, wide)
};

/// The float32 nearest `a + b`: their float64 sum rounded to odd at its last
/// bit -- the bit set where the sum's exact remainder is not zero -- and
/// narrowed once, which rounds as the exact sum does.
#[inline(always)]
fn sum_f32(a: f64, b: f64) -> f32 {
    let sum = a + b;
    let back = sum - a;
    let rest = (a - (sum - back)) + (b - back);
    if rest == 0.0 || !rest.is_finite() || sum.to_bits() & 1 == 1 {
        return sum as f32;
    }
    let bits = sum.to_bits();
    let odd = if (rest > 0.0) == (sum > 0.0) {
        bits + 1
    } else {
        bits - 1
    };
    f64::from_bits(odd) as f32
}

/// Shrinks towards zero by `p[0]`, and flattens the band `[-p[0], p[0]]`.
/// Unlike `hardshrink` this is continuous: it subtracts the threshold rather
/// than leaving the value where it was. The difference is the float nearest
/// the exact one: a float32's taken with the threshold given, not its
/// float32, and rounded once.
const SOFTSHRINK: UnitKernel = {
    #[inline(always)]
    fn narrow(x: f32, p: UnitParams<f64>) -> f32 {
        let wide = f64::from(x);
        if wide.abs() <= p[0] {
            0.0
        } else if wide > 0.0 {
            sum_f32(wide, -p[0])
        } else {
            // NaN fails the band test and arrives here, and stays NaN.
            sum_f32(wide, p[0])
        }
    }
    #[inline(always)]
    fn wide(x: f64, p: UnitParams<f64>) -> f64 {
        if x.abs() <= p[0] {
            0.0
        } else if x > 0.0 {
            x - p[0]
        } else {
            // The band test is the one NaN fails, so NaN arrives here and
            // stays NaN, where testing the two sides first sent it to the
            // zero between.
            x + p[0]
        }
    }
    (narrow, wide)
};

/// A unit slope outside the band, zero inside it.
const SOFTSHRINK_D: UnitGradKernel = {
    #[inline(always)]
    fn narrow(x: f32, g: f32, p: UnitParams<f64>) -> f32 {
        let wide = f64::from(x);
        if wide > p[0] || wide < -p[0] { g } else { 0.0 }
    }
    #[inline(always)]
    fn wide(x: f64, g: f64, p: UnitParams<f64>) -> f64 {
        if x > p[0] || x < -p[0] { g } else { 0.0 }
    }
    (narrow, wide)
};

// --- tanhshrink, mish, celu, logsigmoid ------------------------------------

/// The Taylor coefficients of `x - tanh(x)`, of `x^3` through `x^37`, from
/// the Bernoulli numbers: `-2^(2n) (2^(2n) - 1) B_(2n) / (2n)!` for
/// `n = 2..=19`.
const TANHSHRINK_SERIES: [f64; 18] = [
    0.3333333333333333,
    -0.13333333333333333,
    0.05396825396825397,
    -0.021869488536155203,
    0.008863235529902197,
    -0.003592128036572481,
    0.0014558343870513183,
    -0.000590027440945586,
    0.00023912911424355248,
    -9.691537956929451e-05,
    3.927832388331683e-05,
    -1.5918905069328964e-05,
    6.451689215655431e-06,
    -2.6147711512907546e-06,
    1.0597268320104654e-06,
    -4.294911078273806e-07,
    1.7406618963571648e-07,
    -7.054636946400968e-08,
];

/// `x - tanh(x)` in float64, accurately all the way to zero.
///
/// Near zero the two terms agree to almost every digit -- the answer is
/// `x^3/3` -- so subtracting them leaves only noise: in float32 the
/// difference at `x = 1e-4` came out negative and 22 times too large, and in
/// float64 it had lost half its digits there and all of them further in.
/// Below `|x| = 1/2` this sums the series instead; eighteen terms bring the
/// truncation under `1e-18` of the answer at the boundary, and above it the
/// subtraction loses at most about a dozen ulps and fewer as `x` grows.
#[inline(always)]
fn tanhshrink_wide(x: f64) -> f64 {
    if x.abs() < 0.5 {
        let x2 = x * x;
        let mut sum = 0.0;
        for &c in TANHSHRINK_SERIES.iter().rev() {
            sum = sum * x2 + c;
        }
        sum * x2 * x
    } else {
        x - x.tanh()
    }
}

/// `x - tanh(x)`: what `tanh` leaves behind, which is `x^3/3` near zero.
/// Evaluated in float64 at both widths and rounded once; see
/// [`tanhshrink_wide`].
const TANHSHRINK: UnitKernel = {
    #[inline(always)]
    fn narrow(x: f32, _p: UnitParams<f64>) -> f32 {
        tanhshrink_wide(x as f64) as f32
    }
    #[inline(always)]
    fn wide(x: f64, _p: UnitParams<f64>) -> f64 {
        tanhshrink_wide(x)
    }
    (narrow, wide)
};
unit_grad_kernel!(
    /// `1 - sech^2(x) = tanh^2(x)`, written as the square so no second
    /// transcendental is needed.
    TANHSHRINK_D = Activation::Tanhshrink,
    |x, g, _p| {
        let t = x.tanh();
        g * t * t
    }
);

/// `tanh(sp) + x * sech^2(sp) * sigmoid(x)`, where `sp = softplus(x)` and
/// `d(sp)/dx = sigmoid(x)`. Through the same `n = e * (e + 2)` the value uses:
/// `tanh(sp) = n / (n + 2)`, `sech^2(sp) = 4 (n + 1) / (n + 2)^2` and
/// `sigmoid(x) = e / (e + 1)`, so one exponential serves all three. float32
/// is evaluated in float64, for the reason the value is.
const MISH_D: UnitGradKernel = {
    #[inline(always)]
    fn narrow(x: f32, g: f32, _p: UnitParams<f64>) -> f32 {
        crate::ops::simd::mish_backward_f32(x, g)
    }
    #[inline(always)]
    fn wide(x: f64, g: f64, _p: UnitParams<f64>) -> f64 {
        if x > 20.0 {
            // The limit, 1, where `n` would be on its way to overflowing.
            g
        } else if x.is_infinite() {
            // The limit at the bottom, 0, where the formula would form `inf * 0`.
            0.0 * g
        } else if let Some(slope) = super::slope_zeros::MISH.near(x) {
            // About its zero, near -1.1924, the slope's two terms cancel.
            g * slope
        } else {
            let e = x.exp();
            let n = e * (e + 2.0);
            let d = n + 2.0;
            // `4 (n + 1) / d^2` divided twice, so `d^2` cannot overflow.
            g * (n / d + x * (4.0 * (n + 1.0) / d / d) * (e / (e + 1.0)))
        }
    }
    (narrow, wide)
};

// `logsigmoid`'s value kernel is not declared here. `-softplus(-x)` has a
// vectorized implementation, so the function computes its own values through
// that kernel rather than through the scalar unit machinery, and a
// constant restating the same formula would be a second definition that
// nothing evaluates. The gradient has no such kernel and stays.
unit_grad_kernel!(
    /// `d/dx log(sigmoid(x)) = 1 - sigmoid(x) = sigmoid(-x)`.
    LOGSIGMOID_D = Activation::LogSigmoid,
    |x, g, _p| g * stable_sigmoid!(-x)
);

/// Applies one value kernel over a float tensor.
fn unit_forward_data<VN, VW>(
    tensor: &Tensor,
    name: &str,
    narrow: VN,
    wide: VW,
    params: UnitParams<f64>,
) -> Result<TensorData>
where
    VN: Fn(f32, UnitParams<f64>) -> f32 + Copy + Send + Sync,
    VW: Fn(f64, UnitParams<f64>) -> f64 + Copy + Send + Sync,
{
    match tensor.dtype() {
        DataType::Float32 => {
            let input = tensor.data().as_f32_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get f32 slice from input tensor")
            })?;
            Ok(TensorData::from_vec::<f32>(
                unary_map(input, move |v| narrow(v, params)),
                DataType::Float32,
                tensor.device(),
            ))
        }
        DataType::Float64 => {
            let input = tensor.data().as_f64_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get f64 slice from input tensor")
            })?;
            Ok(TensorData::from_vec::<f64>(
                unary_map(input, move |v| wide(v, params)),
                DataType::Float64,
                tensor.device(),
            ))
        }
        other => Err(MinitensorError::invalid_operation(format!(
            "{name} is only supported for floating point tensors, got {other}"
        ))),
    }
}

/// The shared body behind [`unary_unit!`]: run the value kernel, and record
/// the chain rule if the input wants a gradient.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unary_unit_with<VN, VW, GN, GW>(
    tensor: &Tensor,
    name: &'static str,
    value: (VN, VW),
    grad: (GN, GW),
    params: UnitParams<f64>,
) -> Result<Tensor>
where
    VN: Fn(f32, UnitParams<f64>) -> f32 + Copy + Send + Sync,
    VW: Fn(f64, UnitParams<f64>) -> f64 + Copy + Send + Sync,
    GN: Fn(f32, f32, UnitParams<f64>) -> f32 + Copy + Send + Sync + 'static,
    GW: Fn(f64, f64, UnitParams<f64>) -> f64 + Copy + Send + Sync + 'static,
{
    let output_data = unit_forward_data(tensor, name, value.0, value.1, params)?;
    unary_unit_from_data_with(tensor, name, output_data, grad, params)
}

/// The half of [`unary_unit!`] after the values exist: wrap them in a tensor
/// and record the chain rule; see [`unary_unit_from_data_called`].
///
/// Split out for the units whose forward has a vectorized kernel and whose
/// backward does not, so they can compute their own values without also
/// restating how a unit's gradient is attached.
pub(crate) fn unary_unit_from_data_with<GN, GW>(
    tensor: &Tensor,
    name: &'static str,
    output_data: TensorData,
    grad: (GN, GW),
    params: UnitParams<f64>,
) -> Result<Tensor>
where
    GN: Fn(f32, f32, UnitParams<f64>) -> f32 + Copy + Send + Sync + 'static,
    GW: Fn(f64, f64, UnitParams<f64>) -> f64 + Copy + Send + Sync + 'static,
{
    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        return with_grad_fn(
            output,
            Arc::new(ActivationUnitBackward {
                input_id: tensor.id(),
                input: tensor.detach(),
                name,
                narrow: grad.0,
                wide: grad.1,
                params,
            }),
        );
    }

    Ok(output)
}

/// Declares a unit that takes no parameters.
///
/// Every unit declared this way is real-valued, so an integer argument widens
/// rather than being refused -- the same rule the transcendentals follow, and
/// the width `mean` documents. The units that *are* integer-valued on an
/// integer (`relu6` and `hardtanh`, which only clamp) are declared by hand.
macro_rules! plain_unit {
    ($name:ident, $kernel:ident, $grad:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(tensor: &Tensor) -> Result<Tensor> {
            if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
                return crate::ops::util::narrowed(tensor, $name(&widened));
            }
            unary_unit!(tensor, stringify!($name), $kernel, $grad, [0.0; 2])
        }
    };
}

plain_unit!(
    hardsigmoid,
    HARDSIGMOID,
    HARDSIGMOID_D,
    "`sigmoid` replaced by three straight lines: 0 below -3, 1 above 3, `x/6 + 1/2` between."
);
plain_unit!(
    hardswish,
    HARDSWISH,
    HARDSWISH_D,
    "`x * hardsigmoid(x)`: `silu` with the exponential replaced by three straight lines."
);
/// `x - tanh(x)`, what `tanh` leaves behind.
///
/// Written out rather than declared with `plain_unit!` so that float64 values
/// come from [`activation_f64`], each the float nearest the exact one; the
/// gradient is the unit one, attached the way every other unit attaches it.
pub fn tanhshrink(tensor: &Tensor) -> Result<Tensor> {
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(
            tensor,
            &widened,
            tanhshrink(&widened),
            Activation::Tanhshrink,
        );
    }
    let output_data = match tensor.dtype() {
        DataType::Float64 => activation_f64(tensor, Activation::Tanhshrink)?,
        _ => unit_forward_data(tensor, "tanhshrink", TANHSHRINK.0, TANHSHRINK.1, [0.0; 2])?,
    };
    unary_unit_from_data_called(tensor, "tanhshrink", output_data, TANHSHRINK_D, [0.0; 2])
}
/// `x * tanh(softplus(x))`: smooth, non-monotonic, and keeps a small negative
/// tail.
///
/// Written out rather than declared with `plain_unit!` so that float32 values
/// come from the vectorized kernel, which evaluates in float64 and rounds once;
/// the gradient is the unit one, attached the way every other unit attaches it.
pub fn mish(tensor: &Tensor) -> Result<Tensor> {
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, mish(&widened), Activation::Mish);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => mish_f32(tensor)?,
        DataType::Float64 => activation_f64(tensor, Activation::Mish)?,
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "mish is only supported for floating point tensors, got {other}"
            )));
        }
    };
    unary_unit_from_data_called(tensor, "mish", output_data, MISH_D, [0.0; 2])
}
/// `log(sigmoid(x))`, evaluated as `-softplus(-x)` so it stays exact where the
/// direct form underflows.
///
/// Written out rather than declared with `plain_unit!` because `-softplus(-x)`
/// has a vectorized kernel and the scalar rearrangement it replaces cost two
/// `libm` calls an element. Only the value kernel changes: the gradient is
/// still the unit one, attached the way every other unit attaches it.
pub fn logsigmoid(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and the widening is the one `mean` documents.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(
            tensor,
            &widened,
            logsigmoid(&widened),
            Activation::LogSigmoid,
        );
    }
    let output_data = match tensor.dtype() {
        // SAFETY: `neg_log_sigmoid` writes every element of `dst`, so the
        // negation that follows reads only what it wrote.
        DataType::Float32 => unsafe {
            map_f32_kernel(tensor, |kernel, src, dst| {
                kernel.neg_log_sigmoid(src, dst);
                // The kernel computes `-log(sigmoid(x))`, the form binary
                // cross-entropy wants; this is the other sign of it, over a
                // block still in cache.
                for o in dst.iter_mut() {
                    let value = o.assume_init();
                    o.write(-value);
                }
            })?
        },
        DataType::Float64 => activation_f64(tensor, Activation::LogSigmoid)?,
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "logsigmoid is only supported for floating point tensors, got {other}"
            )));
        }
    };
    unary_unit_from_data_called(tensor, "logsigmoid", output_data, LOGSIGMOID_D, [0.0; 2])
}

/// `x` clamped to `[min_val, max_val]`, with no gradient outside them.
pub fn hardtanh(tensor: &Tensor, min_val: f64, max_val: f64) -> Result<Tensor> {
    // Spelled out rather than as `!(min_val <= max_val)`: NaN bounds compare
    // false either way round, and a clamp against them has no meaning.
    if min_val.is_nan() || max_val.is_nan() || min_val > max_val {
        return Err(MinitensorError::invalid_argument(format!(
            "hardtanh requires min_val <= max_val, got {min_val} and {max_val}"
        )));
    }
    // A clamp answers with one of the bounds or the value itself, so on an
    // integer it has an integer answer exactly when the bounds are whole. Then
    // it goes to `clip`, which is the same operation and has handled integers
    // all along. Fractional bounds have no integer answer -- `hardtanh(x,
    // -0.5, 0.5)` is a half at both ends -- so those widen like the
    // real-valued units.
    if matches!(tensor.dtype(), DataType::Int32 | DataType::Int64) {
        if min_val.fract() == 0.0 && max_val.fract() == 0.0 {
            return crate::ops::activation::clip(tensor, Some(min_val), Some(max_val));
        }
        let widened =
            crate::ops::util::widen_integer_input(tensor)?.expect("an integer dtype always widens");
        return crate::ops::util::narrowed(tensor, hardtanh(&widened, min_val, max_val));
    }
    unary_unit!(tensor, "hardtanh", HARDTANH, HARDTANH_D, [min_val, max_val])
}

/// `hardtanh` on `[0, 6]`: the clipped ReLU that quantized networks use.
pub fn relu6(tensor: &Tensor) -> Result<Tensor> {
    // Named separately because it is what the literature calls it, but there is
    // nothing else to it -- including how it treats an integer, which
    // `hardtanh` decides.
    hardtanh(tensor, 0.0, 6.0)
}

/// `x` where it exceeds `threshold`, `value` everywhere else.
pub fn threshold(tensor: &Tensor, threshold: f64, value: f64) -> Result<Tensor> {
    // Nothing exceeds a NaN threshold, so every element became `value`. A NaN
    // `value` is a fill like any other and is left alone.
    if threshold.is_nan() {
        return Err(MinitensorError::invalid_argument(
            "threshold must not be NaN",
        ));
    }
    // An integer argument widens: `value` is not an integer, so neither is
    // the answer.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, self::threshold(&widened, threshold, value));
    }
    unary_unit!(
        tensor,
        "threshold",
        THRESHOLD,
        THRESHOLD_D,
        [threshold, value],
    )
}

/// Shrinks each element towards zero by `lambd`, flattening `[-lambd, lambd]`.
pub fn softshrink(tensor: &Tensor, lambd: f64) -> Result<Tensor> {
    // An integer argument widens: `|x| - lambd` is not an integer, so neither is
    // the answer. What its float64 leaves of the exact difference says which
    // side of a halfway point of float32 that lies on.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        let shrunk = softshrink(&widened, lambd);
        return crate::ops::util::narrowed_by(tensor, &widened, shrunk, &|x, _| {
            let exact = crate::ops::arithmetic::rounded_once::two_sum(x, -lambd.copysign(x));
            exact
                .1
                .partial_cmp(&0.0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    if lambd.is_nan() || lambd < 0.0 {
        return Err(MinitensorError::invalid_argument(format!(
            "softshrink requires lambd to be non-negative, got {lambd}"
        )));
    }
    unary_unit!(tensor, "softshrink", SOFTSHRINK, SOFTSHRINK_D, [lambd, 0.0])
}

/// `max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`: `elu` rescaled so the
/// slope is continuous at zero for every `alpha`. Each value is the float
/// nearest the exact one, `x / alpha` taken exactly for the float64 `alpha`
/// given: in float32 the float64 value, within a few ulps of it, narrowed
/// where no float32 halfway point lies near it, and the exact value's float32
/// where one does.
pub fn celu(tensor: &Tensor, alpha: f64) -> Result<Tensor> {
    let kind = Activation::Celu { alpha };
    // An integer argument widens: `alpha * expm1(x / alpha)` is not an integer, so neither is
    // the answer.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, celu(&widened, alpha), kind);
    }
    // An infinite alpha is refused too: `alpha * expm1(x / alpha)` is then
    // `inf * 0` on every negative input.
    if alpha == 0.0 || !alpha.is_finite() {
        return Err(MinitensorError::invalid_argument(format!(
            "celu requires a finite, non-zero alpha, got {alpha}"
        )));
    }
    let data = match tensor.dtype() {
        DataType::Float64 => {
            let input = tensor.data().as_f64_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get f64 slice from input tensor")
            })?;
            TensorData::from_vec::<f64>(
                crate::ops::arithmetic::exact_sum::activation_values(input, kind),
                DataType::Float64,
                tensor.device(),
            )
        }
        DataType::Float32 => {
            let input = tensor.data().as_f32_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get f32 slice from input tensor")
            })?;
            let values = unary_map(input, move |v: f32| {
                let x = f64::from(v);
                let wide = if x > 0.0 {
                    x
                } else {
                    alpha * (x / alpha).exp_m1()
                };
                crate::ops::simd::narrowed_near(wide, || {
                    crate::ops::arithmetic::exact_sum::activation_value_f32(v, kind)
                })
            });
            TensorData::from_vec::<f32>(values, DataType::Float32, tensor.device())
        }
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "celu is only supported for floating point tensors, got {other}"
            )));
        }
    };
    let output = Tensor::new(
        Arc::new(data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );
    if !output.requires_grad() {
        return Ok(output);
    }
    let grad_fn = Arc::new(crate::autograd::CeluBackward {
        input_id: tensor.id(),
        input: tensor.detach(),
        alpha,
    });
    with_grad_fn(output, grad_fn)
}

/// `softmax` of the negated input: the distribution that favours the smallest
/// element instead of the largest.
pub fn softmin(tensor: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, softmin(&widened, dim));
    }
    // Composed rather than given its own kernel: negation is exact in floating
    // point, so this is the same distribution to the last bit, and it inherits
    // the shift-by-the-maximum that keeps `softmax` from overflowing.
    softmax(&crate::ops::arithmetic::neg(tensor)?, dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{autograd::backward_collect, device::Device, tensor::Shape};

    fn f64_tensor(data: Vec<f64>) -> Tensor {
        let len = data.len();
        Tensor::new(
            Arc::new(TensorData::from_vec_f64(data, Device::cpu())),
            Shape::new(vec![len]),
            DataType::Float64,
            Device::cpu(),
            false,
        )
    }

    fn wide(tensor: &Tensor) -> Vec<f64> {
        tensor.data().as_f64_slice().unwrap().to_vec()
    }

    /// A spread that reaches every branch of every unit here: both flats of
    /// the hard units, the sloped middles, the shrink bands, and enough
    /// magnitude either way to overflow a naive `exp`.
    const SAMPLE: [f64; 13] = [
        -40.0, -6.0, -3.0, -2.5, -1.0, -0.25, 0.0, 0.25, 1.0, 2.5, 3.0, 6.0, 40.0,
    ];

    /// One unit under test: its name and the call with its parameters bound.
    type BoundUnit = (&'static str, fn(&Tensor) -> Result<Tensor>);

    /// One unit's reference: its name and the scalar it has to agree with.
    type Reference = (&'static str, Box<dyn Fn(f64) -> f64>);

    /// Every unit as a closure of one tensor, with its scalar parameters bound.
    fn units() -> Vec<BoundUnit> {
        vec![
            ("hardsigmoid", hardsigmoid),
            ("hardswish", hardswish),
            ("tanhshrink", tanhshrink),
            ("mish", mish),
            ("logsigmoid", logsigmoid),
            ("relu6", relu6),
            ("hardtanh", |t| hardtanh(t, -1.0, 1.0)),
            ("threshold", |t| threshold(t, 0.5, -1.0)),
            ("softshrink", |t| softshrink(t, 0.5)),
            ("celu", |t| celu(t, 1.5)),
        ]
    }

    #[test]
    fn forward_values_match_their_definitions() {
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        let softplus = |x: f64| x.exp().ln_1p();
        let expected: Vec<Reference> = vec![
            (
                "hardsigmoid",
                Box::new(|x: f64| (x / 6.0 + 0.5).clamp(0.0, 1.0)),
            ),
            (
                "hardswish",
                Box::new(move |x: f64| x * (x / 6.0 + 0.5).clamp(0.0, 1.0)),
            ),
            ("tanhshrink", Box::new(|x: f64| x - x.tanh())),
            ("relu6", Box::new(|x: f64| x.clamp(0.0, 6.0))),
            ("hardtanh", Box::new(|x: f64| x.clamp(-1.0, 1.0))),
            (
                "threshold",
                Box::new(|x: f64| if x > 0.5 { x } else { -1.0 }),
            ),
            (
                "softshrink",
                Box::new(|x: f64| {
                    if x > 0.5 {
                        x - 0.5
                    } else if x < -0.5 {
                        x + 0.5
                    } else {
                        0.0
                    }
                }),
            ),
            (
                "celu",
                Box::new(|x: f64| {
                    if x > 0.0 {
                        x
                    } else {
                        1.5 * ((x / 1.5).exp() - 1.0)
                    }
                }),
            ),
        ];

        let input = f64_tensor(SAMPLE.to_vec());
        for (name, op) in units() {
            let Some((_, reference)) = expected.iter().find(|(n, _)| *n == name) else {
                continue;
            };
            let got = wide(&op(&input).unwrap());
            for (i, &x) in SAMPLE.iter().enumerate() {
                let want = reference(x);
                assert!(
                    (got[i] - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "{name}({x}) = {}, want {want}",
                    got[i]
                );
            }
        }

        // `mish` and `logsigmoid` are checked against forms that only hold
        // where they do not overflow, so their extremes are checked separately.
        let got = wide(&mish(&input).unwrap());
        for (i, &x) in SAMPLE.iter().enumerate() {
            if x.abs() <= 20.0 {
                let want = x * softplus(x).tanh();
                assert!((got[i] - want).abs() <= 1e-12 * want.abs().max(1.0));
            }
        }
        let got = wide(&logsigmoid(&input).unwrap());
        for (i, &x) in SAMPLE.iter().enumerate() {
            if x.abs() <= 20.0 {
                let want = sigmoid(x).ln();
                assert!((got[i] - want).abs() <= 1e-12 * want.abs().max(1.0));
            }
        }
    }

    #[test]
    fn the_saturating_units_stay_finite_where_a_naive_form_overflows() {
        // exp(710) is infinity in f64, so `log(sigmoid(x))` and
        // `x * tanh(log(1 + exp(x)))` written directly give NaN at both ends.
        let extreme = f64_tensor(vec![-800.0, 800.0]);

        let got = wide(&logsigmoid(&extreme).unwrap());
        assert_eq!(got[0], -800.0, "logsigmoid must converge on x, not -inf");
        // At the other end sigmoid has already rounded to 1, so its log has
        // underflowed to zero -- but it must be a zero, not the NaN that
        // `log(1/(1 + exp(-800)))` gives.
        assert_eq!(got[1], 0.0, "logsigmoid({}) = {}", 800.0, got[1]);

        let got = wide(&mish(&extreme).unwrap());
        assert!(got[0].abs() < 1e-300, "mish({}) = {}", -800.0, got[0]);
        assert_eq!(got[1], 800.0, "mish must converge on x for large x");
    }

    #[test]
    fn gradients_match_central_differences() {
        // Off every kink: the hard units break at -3, 0, 3 and their bounds,
        // `threshold` at 0.5, `softshrink` at +/-0.5, `celu` at 0.
        let sample = [-4.5, -2.0, -0.75, 0.75, 2.0, 4.5];
        let eps = 1e-6;

        for (name, op) in units() {
            let input = f64_tensor(sample.to_vec()).requires_grad_(true);
            let out = op(&input).unwrap();
            let seed = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
            let grads = backward_collect(&out, Some(seed)).unwrap();
            let analytic = wide(grads.get(&input.id()).unwrap());

            for (i, &x) in sample.iter().enumerate() {
                let mut up = sample.to_vec();
                let mut down = sample.to_vec();
                up[i] = x + eps;
                down[i] = x - eps;
                let numeric = (wide(&op(&f64_tensor(up)).unwrap())[i]
                    - wide(&op(&f64_tensor(down)).unwrap())[i])
                    / (2.0 * eps);
                assert!(
                    (analytic[i] - numeric).abs() <= 1e-5 * (1.0 + numeric.abs()),
                    "{name}' at {x}: analytic {}, numeric {numeric}",
                    analytic[i]
                );
            }
        }
    }

    #[test]
    fn the_flat_regions_pass_no_gradient() {
        // Inside a flat segment the derivative is exactly zero, which a
        // finite difference cannot distinguish from "very small".
        let cases: Vec<(BoundUnit, Vec<f64>)> = vec![
            (("hardsigmoid", hardsigmoid), vec![-5.0, 5.0]),
            (("hardswish", hardswish), vec![-5.0]),
            (("relu6", relu6), vec![-1.0, 7.0]),
            (
                ("softshrink", |t| softshrink(t, 0.5)),
                vec![-0.25, 0.0, 0.25],
            ),
            (("threshold", |t| threshold(t, 0.5, -1.0)), vec![0.0, 0.5]),
        ];

        for ((name, op), values) in cases {
            let n = values.len();
            let input = f64_tensor(values).requires_grad_(true);
            let out = op(&input).unwrap();
            let seed = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
            let grads = backward_collect(&out, Some(seed)).unwrap();
            assert_eq!(
                wide(grads.get(&input.id()).unwrap()),
                vec![0.0; n],
                "{name} leaked a gradient through a flat segment"
            );
        }
    }

    #[test]
    fn relu6_is_hardtanh_on_its_interval() {
        let input = f64_tensor(SAMPLE.to_vec());
        assert_eq!(
            wide(&relu6(&input).unwrap()),
            wide(&hardtanh(&input, 0.0, 6.0).unwrap())
        );
    }

    #[test]
    fn softmin_is_softmax_of_the_negation() {
        let input = f64_tensor(vec![1.0, 2.0, 3.0]);
        let got = wide(&softmin(&input, Some(0)).unwrap());

        // It sums to one and ranks the smallest element highest, which is the
        // whole difference from `softmax`.
        assert!((got.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!(got[0] > got[1] && got[1] > got[2]);

        let negated = f64_tensor(vec![-1.0, -2.0, -3.0]);
        assert_eq!(got, wide(&softmax(&negated, Some(0)).unwrap()));
    }

    #[test]
    fn parameters_are_validated_and_masks_rejected() {
        let input = f64_tensor(vec![1.0]);
        assert!(hardtanh(&input, 1.0, -1.0).is_err());
        assert!(softshrink(&input, -0.5).is_err());
        assert!(celu(&input, 0.0).is_err());
        // The degenerate but well-defined bounds are accepted.
        assert_eq!(wide(&hardtanh(&input, 2.0, 2.0).unwrap()), vec![2.0]);
        assert_eq!(wide(&softshrink(&input, 0.0).unwrap()), vec![1.0]);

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
        for (name, op) in units() {
            assert!(op(&mask).is_err(), "{name} accepted a mask");
        }
    }

    /// An integer argument is widened by the units whose answer is a real
    /// number, and kept by the two that only clamp.
    #[test]
    fn integer_inputs_are_widened_unless_the_unit_only_clamps() {
        let clamps = ["relu6", "hardtanh"];
        let ints = Tensor::new(
            Arc::new(TensorData::from_vec_i64(vec![-3, 1, 9], Device::cpu())),
            Shape::new(vec![3]),
            DataType::Int64,
            Device::cpu(),
            false,
        );
        for (name, op) in units() {
            let out = op(&ints).unwrap_or_else(|e| panic!("{name} refused an integer: {e}"));
            if clamps.contains(&name) {
                assert_eq!(out.dtype(), DataType::Int64, "{name}");
            } else {
                assert_eq!(out.dtype(), DataType::Float64, "{name}");
            }
        }

        // `relu6` clamps into `[0, 6]`, and every one of those is an integer.
        let clamped = relu6(&ints).unwrap();
        assert_eq!(clamped.data().as_i64_slice().unwrap(), &[0, 1, 6]);

        // Fractional bounds have no integer answer, so those widen.
        let fractional = hardtanh(&ints, -0.5, 0.5).unwrap();
        assert_eq!(fractional.dtype(), DataType::Float64);
        assert_eq!(fractional.data().as_f64_slice().unwrap(), &[-0.5, 0.5, 0.5]);
    }

    /// NaN in is NaN out, at both widths. `threshold` and `softshrink` once
    /// asked their questions the way round that NaN fails and so answered
    /// with the replacement or the band's zero.
    #[test]
    fn nan_in_is_nan_out_at_both_widths() {
        let narrow_input = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![f32::NAN, 1.0], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        for (name, op) in units() {
            let wide_out = wide(&op(&f64_tensor(vec![f64::NAN, 1.0])).unwrap());
            assert!(wide_out[0].is_nan(), "{name} in float64: {wide_out:?}");
            assert!(wide_out[1].is_finite(), "{name} in float64: {wide_out:?}");
            let narrow_out = op(&narrow_input).unwrap();
            let narrow_out = narrow_out.data().as_f32_slice().unwrap().to_vec();
            assert!(narrow_out[0].is_nan(), "{name} in float32: {narrow_out:?}");
            assert!(
                narrow_out[1].is_finite(),
                "{name} in float32: {narrow_out:?}"
            );
        }
    }

    #[test]
    fn empty_tensors_come_back_empty() {
        let empty = f64_tensor(vec![]);
        for (name, op) in units() {
            let out = op(&empty).unwrap();
            assert_eq!(out.shape().dims(), &[0], "{name}");
            assert!(wide(&out).is_empty(), "{name}");
        }
    }
}
