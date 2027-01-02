// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic,
    ops::arithmetic::exact_sum::{Activation, activation_slope_f32},
    ops::binary_math::{Slopes, float_binary_tensor},
    ops::map::{binary_map, outputs_per_task, par_out_chunks},
    ops::simd::narrowed_near,
    ops::util::{create_scalar_tensor, sign_of},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

// Gradient functions for activation functions

/// Gradient function for exponential: `g e^x`, of the input, which keeps
/// the product from rounding twice through the rounded output.
pub struct ExpBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for ExpBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Exp, "exp", &f64::exp)?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for square root: `g / (2 sqrt(x))`, of the input, the
/// float nearest the exact product -- through the rounded output it was
/// rounded twice more. At `x = 0` it is infinite, the curve vertical there.
pub struct SqrtBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for SqrtBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = root_grad(&self.input, grad_output, false)?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for reciprocal square root: `-g / (2 x sqrt(x))`, of
/// the input, the float nearest the exact product -- as `-y^3 g / 2` of the
/// rounded output it was rounded four times more.
pub struct RsqrtBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for RsqrtBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = root_grad(&self.input, grad_output, true)?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// `sqrt`'s slope times `g`, or with `cube` `rsqrt`'s, at each place of the
/// saved input: see `exact_sum::root_slope_of`. A float32 one is its
/// float64 formula narrowed, within a few ulps of the exact product, and
/// beside a float32 halfway point that product's float32.
fn root_grad(input: &Tensor, grad_output: &Tensor, cube: bool) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::{root_slope_f32, root_slope_of};
    unary_chain_grad(
        input,
        grad_output,
        if cube { "rsqrt" } else { "sqrt" },
        move |x: f32, g: f32| {
            let (wide_x, wide_g) = (f64::from(x), f64::from(g));
            let root = wide_x.sqrt();
            let wide = if cube {
                let inverse = 1.0 / root;
                -0.5 * wide_g * (inverse * inverse * inverse)
            } else {
                wide_g / (2.0 * root)
            };
            narrowed_near(wide, || root_slope_f32(x, g, cube))
        },
        move |x: f64, g: f64| root_slope_of(x, g, cube),
    )
}

/// Gradient function for logarithm
pub struct LogBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for LogBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // d/dx log(x) = 1/x: `g / x`, one division, rounded once.
        let grad = arithmetic::div(grad_output, &self.input.detach())?;
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for log1p
pub struct Log1pBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for Log1pBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // `g / (1 + x)`, with `1 + x` never rounded on its own.
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Ln1p, "log1p", &|x| {
                1.0 / (1.0 + x)
            })?;
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for expm1
pub struct Expm1Backward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for Expm1Backward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx expm1(x) = e^x, taken of the input: as `expm1(x) + 1` of the
        // rounded output it was a difference of two numbers near -1, zero
        // from x = -38 in float64 where e^x is not.
        let grad = activation_chain_grad(
            &self.input,
            grad_output,
            Activation::Expm1,
            "expm1",
            &f64::exp,
        )?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for sine: `g cos(x)`, of the input.
pub struct SinBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for SinBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Sin, "sin", &f64::cos)?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for cosine: `-g sin(x)`, of the input.
pub struct CosBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for CosBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = activation_chain_grad(&self.input, grad_output, Activation::Cos, "cos", &|x| {
            -x.sin()
        })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for tangent: `g / cos²(x)`, of the input -- as `1 +
/// tan²` of the rounded output it rounded twice more.
pub struct TanBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for TanBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = activation_chain_grad(&self.input, grad_output, Activation::Tan, "tan", &|x| {
            let secant = 1.0 / x.cos();
            secant * secant
        })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for inverse sine: `g / √((1 - x)(1 + x))`, of the
/// input.
pub struct AsinBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for AsinBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx asin(x) = 1 / sqrt((1 - x)(1 + x)): `1 - x` is exact near one,
        // where `1 - x^2` lost the digits of `x^2` -- millions of ulps a
        // millionth below one.
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Asin, "asin", &|x| {
                1.0 / ((1.0 - x) * (1.0 + x)).sqrt()
            })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for inverse cosine: `-g / √((1 - x)(1 + x))`, of the
/// input.
pub struct AcosBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for AcosBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx acos(x) = -1 / sqrt((1 - x)(1 + x)), as for `asin`.
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Acos, "acos", &|x| {
                -1.0 / ((1.0 - x) * (1.0 + x)).sqrt()
            })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for inverse tangent: `g / (1 + x²)`, of the input.
pub struct AtanBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for AtanBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // A float32's square stays well inside float64's range.
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Atan, "atan", &|x| {
                1.0 / (1.0 + x * x)
            })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for hyperbolic sine
pub struct SinhBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for SinhBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // d/dx sinh(x) = cosh(x), its product with `g` rounded once.
        let grad = activation_chain_grad(
            &self.input,
            grad_output,
            Activation::Sinh,
            "sinh",
            &f64::cosh,
        )?;
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for hyperbolic cosine
pub struct CoshBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for CoshBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // d/dx cosh(x) = sinh(x), its product with `g` rounded once.
        let grad = activation_chain_grad(
            &self.input,
            grad_output,
            Activation::Cosh,
            "cosh",
            &f64::sinh,
        )?;
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for inverse hyperbolic sine
pub struct AsinhBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for AsinhBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx asinh(x) = 1 / sqrt(1 + x^2); a float32's square stays well
        // inside float64's range.
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Asinh, "asinh", &|x| {
                1.0 / (1.0 + x * x).sqrt()
            })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for inverse hyperbolic cosine
pub struct AcoshBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for AcoshBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx acosh(x) = 1 / (sqrt(x - 1) sqrt(x + 1)): `x - 1` exact near
        // one, and no product of the two to overflow.
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Acosh, "acosh", &|x| {
                1.0 / ((x - 1.0).sqrt() * (x + 1.0).sqrt())
            })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for inverse hyperbolic tangent
pub struct AtanhBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for AtanhBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx atanh(x) = 1 / ((1 - x)(1 + x)): `1 - x` is exact near one,
        // where `1 - x^2` lost the digits of `x^2`.
        let grad =
            activation_chain_grad(&self.input, grad_output, Activation::Atanh, "atanh", &|x| {
                1.0 / ((1.0 - x) * (1.0 + x))
            })?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `log2` and `log10`.
///
/// `d/dx log_b(x) = 1 / (x * ln b)`, so the two bases differ only by the stored
/// constant and share one implementation.
pub struct LogBaseBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    /// `ln(base)`: `std::f64::consts::LN_2` or `LN_10`.
    pub ln_base: f64,
}

impl GradientFunction for LogBaseBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let ln_base = self.ln_base;
        let kind = if ln_base == std::f64::consts::LN_2 {
            Activation::Log2
        } else {
            Activation::Log10
        };
        let grad = activation_chain_grad(&self.input, grad_output, kind, "log_base", &move |x| {
            1.0 / (x * ln_base)
        })?;
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `erf` and `erfc`.
///
/// `d/dx erf(x) = 2/sqrt(pi) * exp(-x^2)`, and `erfc = 1 - erf` so its
/// derivative is the same thing negated: each `g` times it the float
/// nearest the exact product -- in float32 the float64 of
/// [`crate::ops::gaussian::erf_slope`] narrowed, and beside a halfway point
/// the exact product's float32.
pub struct ErfBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    /// Whether this is `erfc`'s.
    pub complementary: bool,
}

impl GradientFunction for ErfBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        use crate::ops::gaussian::erf_slope;
        let (sign, kind) = if self.complementary {
            (-1.0, Activation::Erfc)
        } else {
            (1.0, Activation::Erf)
        };
        let grad = if self.input.dtype() == DataType::Float64 {
            activation_grad_f64(&self.input, grad_output, kind)?
        } else {
            unary_chain_grad(
                &self.input,
                grad_output,
                "erf",
                move |x: f32, g: f32| {
                    let wide = erf_slope(f64::from(x), sign * f64::from(g));
                    narrowed_near(wide, || activation_slope_f32(x, g, kind))
                },
                move |x: f64, g: f64| erf_slope(x, sign * g),
            )?
        };
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `pow` and every op in [`crate::ops::binary_math`].
///
/// Those ops differ only in their two partial derivatives, so this holds them
/// as kernels rather than there being one struct per op: the chain rule, the
/// broadcast reduction and the frozen-input gating are written once.
///
/// Each partial is evaluated in a single walk over the saved operands, which
/// is why they are kernels and not compositions of tensor ops -- `atan2`'s
/// would otherwise be four temporaries wide.
pub struct FloatBinaryBackward {
    /// The operands as the op read them, in one float dtype: the output's, or
    /// for an integer beside a float32 the float64 that holds both.
    pub lhs: Tensor,
    pub rhs: Tensor,
    /// The operands' own identifiers, and their shapes.
    pub input_ids: [TensorId; 2],
    pub input_shapes: [Vec<usize>; 2],
    /// Which inputs actually need a gradient; a frozen input's partial is
    /// never evaluated.
    pub input_requires_grad: [bool; 2],
    /// How each operand's gradient is formed from the incoming one.
    pub slopes: Slopes,
}

impl GradientFunction for FloatBinaryBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);
        for side in 0..2 {
            if self.input_requires_grad[side] {
                let id = self.input_ids[side];
                let grad = self.gradient(grad_output, side)?;
                accumulate_grad(&mut gradients, id, grad)?;
            }
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

impl FloatBinaryBackward {
    /// The gradient of the first operand, or for a `side` of one of the
    /// second.
    fn gradient(&self, grad_output: &Tensor, side: usize) -> Result<Tensor> {
        let shape = Shape::new(self.input_shapes[side].clone());
        let dtype = self.input_ids[side].dtype();
        match self.slopes {
            Slopes::Summed(chained, over) => {
                let slope = Gathered::Slope {
                    operands: [&self.lhs, &self.rhs],
                    second: side == 1,
                    at: chained[side],
                    over,
                };
                operand_gradient(grad_output, slope, &shape, dtype)
            }
            // Partials of zero and one, or minus one: each product is exact.
            Slopes::Partials(partials, selecting) => {
                let partial = float_binary_tensor(&self.lhs, &self.rhs, partials[side])?;
                let term = if selecting {
                    let zero =
                        create_scalar_tensor(0.0, grad_output.dtype(), grad_output.device())?;
                    let chosen = crate::ops::comparison::ne(&partial, &zero)?;
                    crate::ops::selection::where_op(&chosen, grad_output, &zero)?
                } else {
                    arithmetic::mul(&partial, grad_output)?
                };
                operand_gradient(&term, Gathered::Term, &shape, dtype)
            }
        }
    }
}

/// Gradient function for nan_to_num.
pub struct NanToNumBackward {
    pub input_id: TensorId,
    pub finite_mask: Vec<bool>,
}

impl GradientFunction for NanToNumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        if self.finite_mask.len() != grad_output.numel() {
            return Err(MinitensorError::gradient_error(
                "nan_to_num backward mask length does not match gradient size",
            ));
        }

        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let mut grad_data = TensorData::zeros_on_device(
            grad_output.numel(),
            grad_output.dtype(),
            grad_output.device(),
        );

        match grad_output.dtype() {
            DataType::Float32 => {
                let grad = grad_output.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from grad_output")
                })?;
                let out = grad_data.as_f32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f32 slice from grad_data",
                    )
                })?;
                apply_finite_mask(grad, out, &self.finite_mask);
            }
            DataType::Float64 => {
                let grad = grad_output.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from grad_output")
                })?;
                let out = grad_data.as_f64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f64 slice from grad_data",
                    )
                })?;
                apply_finite_mask(grad, out, &self.finite_mask);
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "nan_to_num backward only supported for floating point tensors",
                ));
            }
        }

        let grad_input = Tensor::new(
            Arc::new(grad_data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            false,
        );
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

#[inline(always)]
fn apply_finite_mask<T>(grad: &[T], output: &mut [T], finite_mask: &[bool])
where
    T: Copy + Default + Send + Sync,
{
    debug_assert_eq!(grad.len(), output.len());
    debug_assert_eq!(grad.len(), finite_mask.len());

    let len = grad.len();
    if len < PAR_THRESHOLD {
        for i in 0..len {
            output[i] = if finite_mask[i] {
                grad[i]
            } else {
                T::default()
            };
        }
    } else {
        par_out_chunks(output, outputs_per_task(1), &|start, chunk| {
            for (offset, out) in chunk.iter_mut().enumerate() {
                let i = start + offset;
                *out = if finite_mask[i] {
                    grad[i]
                } else {
                    T::default()
                };
            }
        });
    }
}

/// Gradient function for the element-wise absolute value.
///
/// `d/dx |x| = sign(x)` with the sub-gradient at `x == 0` taken as `0`.
/// The stored input shares storage with the forward input (a detached
/// clone), so no data is copied.
pub struct AbsBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for AbsBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        macro_rules! abs_grad {
            ($slice:ident, $ty:ty, $from_vec:ident) => {{
                let x = self.input.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to read input for abs backward")
                })?;
                let go = grad_output.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to read grad_output for abs backward")
                })?;
                TensorData::$from_vec(
                    binary_map(go, x, |o: $ty, v: $ty| o * sign_of(v)),
                    grad_output.device(),
                )
            }};
        }

        let grad_data = match grad_output.dtype() {
            DataType::Float32 => abs_grad!(as_f32_slice, f32, from_vec_f32),
            DataType::Float64 => abs_grad!(as_f64_slice, f64, from_vec_f64),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "abs backward only supported for floating point tensors",
                ));
            }
        };

        let grad_input = Tensor::new(
            Arc::new(grad_data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            false,
        );
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `clamp`/`clip`.
///
/// The gradient is passed through where the input lies inside the (inclusive)
/// clamp bounds and zeroed where it was saturated. Either
/// bound may be absent (`clamp_min`/`clamp_max`).
pub struct ClampBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl GradientFunction for ClampBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        macro_rules! clamp_grad {
            ($slice:ident, $ty:ty, $from_vec:ident) => {{
                let x = self.input.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to read input for clamp backward")
                })?;
                let go = grad_output.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to read grad_output for clamp backward")
                })?;
                let min = self.min.map(|m| m as $ty);
                let max = self.max.map(|m| m as $ty);
                TensorData::$from_vec(
                    binary_map(go, x, move |o: $ty, v: $ty| {
                        let passes = min.map_or(true, |m| v >= m) && max.map_or(true, |m| v <= m);
                        if passes { o } else { 0.0 }
                    }),
                    grad_output.device(),
                )
            }};
        }

        let grad_data = match grad_output.dtype() {
            DataType::Float32 => clamp_grad!(as_f32_slice, f32, from_vec_f32),
            DataType::Float64 => clamp_grad!(as_f64_slice, f64, from_vec_f64),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "clamp backward only supported for floating point tensors",
                ));
            }
        };

        let grad_input = Tensor::new(
            Arc::new(grad_data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            false,
        );
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
