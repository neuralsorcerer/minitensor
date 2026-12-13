// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::{Activation, activation_slope_f32},
    ops::binary_math::float_binary_tensor,
    ops::map::{binary_map, outputs_per_task, par_out_chunks, ternary_map},
    ops::simd::narrowed_near,
    ops::util::create_scalar_tensor,
    ops::{arithmetic, reduction, shape_ops},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

pub(crate) fn expand_reduction_grad(
    grad_output: &Tensor,
    input_shape: &[usize],
    dims: &Option<Vec<usize>>,
    keepdim: bool,
) -> Result<Tensor> {
    if keepdim {
        return Ok(grad_output.clone());
    }

    if let Some(dims) = dims {
        let mut shape = grad_output.shape().dims().to_vec();
        let mut sorted = dims.clone();
        sorted.sort_unstable();
        for &d in &sorted {
            shape.insert(d, 1);
        }
        shape_ops::reshape(grad_output, Shape::new(shape))
    } else {
        shape_ops::reshape(grad_output, Shape::new(vec![1; input_shape.len()]))
    }
}

impl GradientFunction for SumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let grad = expand_reduction_grad(grad_output, &self.input_shape, &self.dims, self.keepdim)?;

        // Every element of the input contributed once, so its gradient is the
        // output's, repeated over the axes that were summed away. That is what
        // `expand` says; multiplying by a tensor of ones said it by
        // materialising the ones first and then reading them back -- three
        // passes over the input's worth of memory where one does it.
        let grad_input = if self.input_shape.contains(&0) {
            // Nothing was summed, so there is nothing to repeat -- and the
            // reduced gradient is a single element that `expand` will not
            // stretch to a zero-length axis. Any tensor of the shape will do:
            // it holds no elements.
            Tensor::zeros(
                Shape::new(self.input_shape.clone()),
                grad_output.dtype(),
                grad_output.device(),
                false,
            )
        } else {
            let dims: Vec<isize> = self.input_shape.iter().map(|&d| d as isize).collect();
            grad.expand(dims)?.contiguous()?
        };
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for NaN-aware sum reduction
pub struct NanSumBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    pub dims: Option<Vec<usize>>,
    pub keepdim: bool,
    pub mask: Tensor,
}

impl GradientFunction for NanSumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let grad = expand_reduction_grad(grad_output, &self.input_shape, &self.dims, self.keepdim)?;
        let grad_input = kept_only(&self.mask, &grad)?;
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for NaN-aware mean reduction
pub struct NanMeanBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    pub dims: Option<Vec<usize>>,
    pub keepdim: bool,
    pub mask: Tensor,
    /// How many values of each slice are not NaN, as int64, in the shape of
    /// the mean.
    pub count: Tensor,
}

impl GradientFunction for NanMeanBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let shares = shares_over_counts(grad_output, &self.count)?;
        let grad = expand_reduction_grad(&shares, &self.input_shape, &self.dims, self.keepdim)?;
        let grad_input = kept_only(&self.mask, &grad)?;
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// `grad`, broadcast to the shape of `kept`, where `kept` holds, and zero
/// where it does not: a NaN a reduction skipped takes nothing, an infinite
/// or NaN gradient included. Multiplying by the mask made it `0 · inf`, NaN.
fn kept_only(kept: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let zero = create_scalar_tensor(0.0, grad.dtype(), grad.device())?;
    crate::ops::selection::where_op(kept, grad, &zero)
}

/// Each entry of `grad` over the int64 count beside it, the float nearest
/// the exact quotient. A count past 2^24 is not a float32, and dividing by
/// its rounding rounded twice. A count of zero, a slice of nothing but NaN,
/// takes zero: none of its values is kept to receive it.
fn shares_over_counts(grad: &Tensor, counts: &Tensor) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::{Element, Output, weighted_quotient};
    fn share<T: Element + Output + Default>(g: T, count: i64) -> T {
        match count {
            ..=0 => T::default(),
            1 => g,
            _ => weighted_quotient(std::iter::once((1u64, g)), count as u64),
        }
    }
    let (grad, counts) = (grad.contiguous()?, counts.contiguous()?);
    let missing = || MinitensorError::internal_error("nanmean backward: mismatched operands");
    let tally = counts.data().as_i64_slice().ok_or_else(missing)?;
    let data = match grad.dtype() {
        DataType::Float32 => {
            let g = grad.data().as_f32_slice().ok_or_else(missing)?;
            TensorData::from_vec_f32(binary_map(g, tally, share::<f32>), grad.device())
        }
        DataType::Float64 => {
            let g = grad.data().as_f64_slice().ok_or_else(missing)?;
            TensorData::from_vec_f64(binary_map(g, tally, share::<f64>), grad.device())
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "nanmean backward only supports floating point tensors",
            ));
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        grad.shape().clone(),
        grad.dtype(),
        grad.device(),
        false,
    ))
}

/// Gradient function for product reduction: each element's slope is the
/// product of the others in its slice, the float nearest the exact one (see
/// `exact_product::products_of_others`), times the output's gradient.
///
/// It was the whole product, rounded, over the element, with zeros taken
/// apart: two roundings, and where the whole product left the range the
/// slopes went with it -- `prod([1e300, 1e300])` had slopes of infinity and
/// `prod([1e-300, 1e-300])` of zero, where each is the other factor.
pub struct ProdBackward {
    pub input: Tensor,
    pub input_id: TensorId,
    pub dims: Option<Vec<usize>>,
    pub keepdim: bool,
}

impl GradientFunction for ProdBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let input_shape = self.input.shape().dims().to_vec();
        let dims = self
            .dims
            .clone()
            .unwrap_or_else(|| (0..input_shape.len()).collect());
        // The incoming gradient, one value for each slice, is one more
        // factor of each product of the others.
        let grad = reduction::products_of_others(&self.input, &dims, grad_output)?;
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for cumulative sum operation
pub struct CumsumBackward {
    pub input_id: TensorId,
    pub dim: usize,
}

/// Gradient function for cumulative product operation
pub struct CumprodBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub dim: usize,
}

impl GradientFunction for CumprodBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let grad_input = reduction::cumprod_backward(&self.input, grad_output, self.dim)?;
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

impl GradientFunction for CumsumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let grad_input = reduction::cumsum_backward(grad_output, self.dim)?;
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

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

/// Gradient function for sum reduction
pub struct SumBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    pub dims: Option<Vec<usize>>,
    pub keepdim: bool,
}
/// Gradient function for logaddexp: each slope the incoming gradient times
/// the operand's share of the sum, `e^a / (e^a + e^b)`, the float nearest
/// it -- see [`crate::ops::binary_math::LOGADDEXP_SLOPES`]. A sigmoid of the
/// rounded difference, times `g`, rounded more than once, and a fifth of
/// float32's slopes were an ulp off. At the infinities the limits hold: an
/// operand at `+inf` takes the whole slope, half of it each when both are,
/// and two at `-inf` take none. An operand broadcast gathers the sum of its
/// slopes over the positions it was read at, rounded once.
pub struct LogAddExpBackward {
    /// The operands at the output dtype.
    pub lhs: Tensor,
    pub rhs: Tensor,
    pub input_ids: [TensorId; 2],
    pub input_shapes: [Vec<usize>; 2],
    /// Which inputs actually need a gradient; a frozen input's slope is never
    /// evaluated.
    pub input_requires_grad: [bool; 2],
}
impl GradientFunction for LogAddExpBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        use crate::ops::arithmetic::exact_sum::Summed;
        use crate::ops::binary_math::{LOGADDEXP_SLOPES, Slopes};
        let slopes = Slopes::Summed(LOGADDEXP_SLOPES, Summed::Share(true));
        let operands = (&self.lhs, &self.rhs);
        let inputs = (self.input_ids, &self.input_shapes, self.input_requires_grad);
        binary_gradients(grad_output, operands, inputs, slopes)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for every op in [`crate::ops::binary_math`].
///
/// Those ops differ only in their two partial derivatives, so this holds them
/// as kernels rather than there being one struct per op: the chain rule, the
/// broadcast reduction and the frozen-input gating are written once.
///
/// Each partial is evaluated in a single walk over the saved operands, which
/// is why they are kernels and not compositions of tensor ops -- `atan2`'s
/// would otherwise be four temporaries wide.
pub struct FloatBinaryBackward {
    pub lhs: Tensor,
    pub rhs: Tensor,
    pub input_ids: [TensorId; 2],
    pub input_shapes: [Vec<usize>; 2],
    /// Which inputs actually need a gradient; a frozen input's partial is
    /// never evaluated.
    pub input_requires_grad: [bool; 2],
    /// How each operand's gradient is formed from the incoming one.
    pub slopes: crate::ops::binary_math::Slopes,
}

impl GradientFunction for FloatBinaryBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let operands = (&self.lhs, &self.rhs);
        let inputs = (self.input_ids, &self.input_shapes, self.input_requires_grad);
        binary_gradients(grad_output, operands, inputs, self.slopes)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Each operand's gradient that `slopes` forms from `grad_output`, for the
/// inputs' ids and shapes and which of them need one: for an operand
/// broadcast, with summed slopes, the sum of its terms over the positions
/// it was read at rounded once; and otherwise each slope at its position,
/// summed where the operand was broadcast.
fn binary_gradients(
    grad_output: &Tensor,
    (lhs, rhs): (&Tensor, &Tensor),
    (ids, shapes, wanted): ([TensorId; 2], &[Vec<usize>; 2], [bool; 2]),
    slopes: crate::ops::binary_math::Slopes,
) -> Result<FxHashMap<TensorId, Tensor>> {
    use crate::ops::binary_math::Slopes;
    let mut gradients = FxHashMap::default();
    gradients.reserve(2);
    for side in 0..2 {
        if !wanted[side] {
            continue;
        }
        let shape = Shape::new(shapes[side].clone());
        if let Slopes::Summed(_, summed) = slopes
            && let Some(grad) =
                summed_gradient(grad_output, (lhs, rhs), (summed, side == 1), &shape)?
        {
            accumulate_grad(&mut gradients, ids[side], grad)?;
            continue;
        }
        let contribution = match slopes {
            Slopes::Chained(chained) | Slopes::Summed(chained, _) => {
                chained_contribution(lhs, rhs, grad_output, chained[side])?
            }
            Slopes::Partials(partials, selecting) => {
                let partial = float_binary_tensor(lhs, rhs, partials[side])?;
                if selecting {
                    let zero =
                        create_scalar_tensor(0.0, grad_output.dtype(), grad_output.device())?;
                    let chosen = crate::ops::comparison::ne(&partial, &zero)?;
                    crate::ops::selection::where_op(&chosen, grad_output, &zero)?
                } else {
                    arithmetic::mul(&partial, grad_output)?
                }
            }
        };
        let grad = reduce_gradient_for_broadcasting(&contribution, &shape)?;
        accumulate_grad(&mut gradients, ids[side], grad)?;
    }
    Ok(gradients)
}

/// `chained(lhs, rhs, g)` at each place of the incoming gradient, the
/// operands broadcast to its shape, in the dtype's own width.
fn chained_contribution(
    lhs: &Tensor,
    rhs: &Tensor,
    grad_output: &Tensor,
    (narrow, wide): crate::ops::binary_math::ChainedPartial,
) -> Result<Tensor> {
    let dims: Vec<isize> = (grad_output.shape().dims().iter())
        .map(|&d| d as isize)
        .collect();
    let spread = |t: &Tensor| -> Result<Tensor> {
        if t.shape() == grad_output.shape() {
            t.contiguous()
        } else {
            t.expand(dims.clone())?.contiguous()
        }
    };
    let (a, b, g) = (spread(lhs)?, spread(rhs)?, grad_output.contiguous()?);
    let missing = || MinitensorError::internal_error("chained partials over mismatched dtypes");
    let data = match grad_output.dtype() {
        DataType::Float64 => {
            let (Some(a), Some(b), Some(g)) = (
                a.data().as_f64_slice(),
                b.data().as_f64_slice(),
                g.data().as_f64_slice(),
            ) else {
                return Err(missing());
            };
            TensorData::from_vec::<f64>(
                ternary_map(a, b, g, wide),
                DataType::Float64,
                grad_output.device(),
            )
        }
        DataType::Float32 => {
            let (Some(a), Some(b), Some(g)) = (
                a.data().as_f32_slice(),
                b.data().as_f32_slice(),
                g.data().as_f32_slice(),
            ) else {
                return Err(missing());
            };
            TensorData::from_vec::<f32>(
                ternary_map(a, b, g, narrow),
                DataType::Float32,
                grad_output.device(),
            )
        }
        _ => return Err(missing()),
    };
    Ok(Tensor::new(
        Arc::new(data),
        grad_output.shape().clone(),
        grad_output.dtype(),
        grad_output.device(),
        false,
    ))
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
                    binary_map(go, x, |o: $ty, v: $ty| {
                        let sign: $ty = if v > 0.0 {
                            1.0
                        } else if v < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                        o * sign
                    }),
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
/// The slopes of `b ** e` times an incoming gradient `g`, in the element
/// type: in the base `g e b^(e - 1)` and in the exponent `g b^e log b`, each
/// the float nearest the exact product -- a float32's taken in float64 and
/// narrowed once, or beside a halfway point rounded from the exact product.
/// See `exact_sum::pow_slope_base` for the conventions at the zeros and
/// infinities.
trait PowSlopes: Copy + Send + Sync {
    fn base_slope(b: Self, e: Self, g: Self) -> Self;
    fn exponent_slope(b: Self, e: Self, g: Self) -> Self;
}

impl PowSlopes for f64 {
    fn base_slope(b: f64, e: f64, g: f64) -> f64 {
        crate::ops::arithmetic::exact_sum::pow_slope_base(b, e, g)
    }

    fn exponent_slope(b: f64, e: f64, g: f64) -> f64 {
        crate::ops::arithmetic::exact_sum::pow_slope_exponent(b, e, g)
    }
}

impl PowSlopes for f32 {
    fn base_slope(b: f32, e: f32, g: f32) -> f32 {
        crate::ops::arithmetic::exact_sum::pow_slope_f32(b, e, g, false)
    }

    fn exponent_slope(b: f32, e: f32, g: f32) -> f32 {
        crate::ops::arithmetic::exact_sum::pow_slope_f32(b, e, g, true)
    }
}

/// The gradient of a one-element operand of `pow`: its terms, one for each
/// output, summed exactly and rounded once, which is the sum a broadcast
/// operand's gradient is everywhere else -- the operand expanded to the
/// output's shape, each element taking its own term, and those reduced by
/// `sum`. Added one at a time in the element type, each addition rounded,
/// and over many outputs the roundings mounted.
fn summed_terms<T>(terms: &[T]) -> T
where
    T: crate::ops::arithmetic::exact_sum::Element + crate::ops::arithmetic::exact_sum::Output,
{
    crate::ops::arithmetic::exact_sum::sum_to::<T, T>(terms)
}

/// Gradient function for power operation
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowBroadcast {
    None,
    BaseScalar,
    ExponentScalar,
}
pub struct PowBackward {
    pub base: Tensor,
    pub exponent: Tensor,
    pub input_ids: [TensorId; 2],
    pub base_requires_grad: bool,
    pub exp_requires_grad: bool,
    pub broadcast: PowBroadcast,
}

/// The two gradients of `pow` over one element type, for the operands that
/// ask for them: a one-element operand's the sum of its terms, rounded once
/// (see [`summed_terms`]). A shared zero exponent leaves every base a zero
/// slope, `b^0` being the constant one.
fn pow_grads<T>(
    (base, exponent, grad): (&[T], &[T], &[T]),
    broadcast: PowBroadcast,
    [of_base, of_exponent]: [bool; 2],
) -> [Option<Vec<T>>; 2]
where
    T: PowSlopes
        + crate::ops::arithmetic::exact_sum::Element
        + crate::ops::arithmetic::exact_sum::Output
        + num_traits::Float,
{
    let base_grad = of_base.then(|| match broadcast {
        PowBroadcast::None => ternary_map(base, exponent, grad, T::base_slope),
        PowBroadcast::BaseScalar => {
            let b = base[0];
            vec![summed_terms(&binary_map(exponent, grad, |e: T, g: T| {
                T::base_slope(b, e, g)
            }))]
        }
        PowBroadcast::ExponentScalar if exponent[0] == T::zero() => vec![T::zero(); base.len()],
        PowBroadcast::ExponentScalar => {
            let e = exponent[0];
            binary_map(base, grad, move |b: T, g: T| T::base_slope(b, e, g))
        }
    });
    let exponent_grad = of_exponent.then(|| match broadcast {
        PowBroadcast::None => ternary_map(base, exponent, grad, T::exponent_slope),
        PowBroadcast::BaseScalar => {
            let b = base[0];
            binary_map(exponent, grad, move |e: T, g: T| T::exponent_slope(b, e, g))
        }
        PowBroadcast::ExponentScalar => {
            let e = exponent[0];
            vec![summed_terms(&binary_map(base, grad, |b: T, g: T| {
                T::exponent_slope(b, e, g)
            }))]
        }
    });
    [base_grad, exponent_grad]
}

impl GradientFunction for PowBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);
        let wanted = [self.base_requires_grad, self.exp_requires_grad];
        let missing = || MinitensorError::internal_error("pow backward over mismatched dtypes");
        let grads: [Option<TensorData>; 2] = match grad_output.dtype() {
            DataType::Float32 => {
                let (Some(b), Some(e), Some(g)) = (
                    self.base.data().as_f32_slice(),
                    self.exponent.data().as_f32_slice(),
                    grad_output.data().as_f32_slice(),
                ) else {
                    return Err(missing());
                };
                pow_grads((b, e, g), self.broadcast, wanted).map(|values| {
                    values.map(|v| {
                        TensorData::from_vec::<f32>(v, DataType::Float32, grad_output.device())
                    })
                })
            }
            DataType::Float64 => {
                let (Some(b), Some(e), Some(g)) = (
                    self.base.data().as_f64_slice(),
                    self.exponent.data().as_f64_slice(),
                    grad_output.data().as_f64_slice(),
                ) else {
                    return Err(missing());
                };
                pow_grads((b, e, g), self.broadcast, wanted).map(|values| {
                    values.map(|v| {
                        TensorData::from_vec::<f64>(v, DataType::Float64, grad_output.device())
                    })
                })
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "Power backward only supported for floating point tensors",
                ));
            }
        };
        for ((data, operand), id) in grads
            .into_iter()
            .zip([&self.base, &self.exponent])
            .zip(self.input_ids)
        {
            if let Some(data) = data {
                let grad = Tensor::new(
                    Arc::new(data),
                    operand.shape().clone(),
                    operand.dtype(),
                    operand.device(),
                    false,
                );
                accumulate_grad(&mut gradients, id, grad)?;
            }
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient of [`crate::ops::reduction::cummax`] and `cummin`.
///
/// Each output took its value from exactly one input position, recorded during
/// the forward pass, so its gradient goes there and nowhere else -- the rule
/// `max` follows, applied once per prefix. An input position that won several
/// prefixes collects all of their gradients, which is why this accumulates
/// rather than assigns.
pub struct CummaxBackward {
    pub input_id: TensorId,
    pub indices: Tensor,
    pub dim: usize,
}

impl GradientFunction for CummaxBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);
        gradients.insert(
            self.input_id,
            reduction::cumextreme_backward(&self.indices, grad_output, self.dim)?,
        );
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient of [`crate::ops::reduction::logcumsumexp`].
///
/// `d(y_k)/d(x_i)` is `exp(x_i - y_k)` for every `k >= i`, so the gradient is a
/// reverse scan. Both the input and the output are needed to form it, and both
/// are already computed, so both are kept rather than recomputed.
pub struct LogcumsumexpBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub dim: usize,
}

impl GradientFunction for LogcumsumexpBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);
        gradients.insert(
            self.input_id,
            reduction::logcumsumexp_backward(&self.input, grad_output, self.dim)?,
        );
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
