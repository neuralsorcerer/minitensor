// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::Activation,
    ops::binary_math::{FloatBinaryKernel, float_binary_tensor},
    ops::map::{binary_map, outputs_per_task, par_out_chunks, par_out_chunks2, ternary_map},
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
        // Broadcast the upstream gradient back over the reduced axes.
        let grad = expand_reduction_grad(grad_output, &input_shape, &self.dims, self.keepdim)?;
        let dims = self
            .dims
            .clone()
            .unwrap_or_else(|| (0..input_shape.len()).collect());
        let others = reduction::products_of_others(&self.input, &dims)?;
        gradients.insert(self.input_id, arithmetic::mul(&grad, &others)?);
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

/// `g f'(x)` of the saved input: for float64 each the float nearest the
/// exact product, `f` the function `kind` (see [`activation_grad_f64`]), and
/// otherwise `local`'s derivative in float64, its product with `g` rounded
/// to the dtype.
fn transcendental_grad(
    input: &Tensor,
    grad_output: &Tensor,
    kind: Activation,
    op: &str,
    local: &(dyn Fn(f64) -> f64 + Sync),
) -> Result<Tensor> {
    if input.dtype() == DataType::Float64 {
        activation_grad_f64(input, grad_output, kind)
    } else {
        unary_chain_grad_f64(input, grad_output, op, local)
    }
}

/// Gradient function for exponential: `g e^x`, of the input, which keeps
/// the product from rounding twice through the rounded output.
pub struct ExpBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}

impl GradientFunction for ExpBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad =
            transcendental_grad(&self.input, grad_output, Activation::Exp, "exp", &f64::exp)?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for square root.
///
/// Saves the output `y = sqrt(x)` (rather than the input) so the derivative
/// `d/dx sqrt(x) = 0.5 / sqrt(x)` is a single division: `grad_output / (2y)`.
/// At `x == 0` this divides by zero and yields `inf`.
pub struct SqrtBackward {
    pub input_id: TensorId,
    pub output: Tensor,
}

impl GradientFunction for SqrtBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // d/dx sqrt(x) = 0.5 / sqrt(x) = 1 / (2 * y)
        let two_y = arithmetic::add(&self.output, &self.output)?;
        let grad = arithmetic::div(grad_output, &two_y)?;
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for reciprocal square root.
///
/// Saves the output `y = x^(-1/2)` so the derivative
/// `d/dx x^(-1/2) = -0.5 * x^(-3/2) = -0.5 * y^3` needs no reference to the
/// input.
pub struct RsqrtBackward {
    pub input_id: TensorId,
    pub output: Tensor,
}

impl GradientFunction for RsqrtBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // d/dx rsqrt(x) = -0.5 * y^3
        let y2 = arithmetic::mul(&self.output, &self.output)?;
        let y3 = arithmetic::mul(&y2, &self.output)?;
        let scaled = arithmetic::mul(&y3, grad_output)?;
        let neg_half = create_scalar_tensor(-0.5, self.output.dtype(), self.output.device())?;
        let grad = arithmetic::mul(&scaled, &neg_half)?;
        gradients.insert(self.input_id, grad);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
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
            transcendental_grad(&self.input, grad_output, Activation::Ln1p, "log1p", &|x| {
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
        let grad = transcendental_grad(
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
            transcendental_grad(&self.input, grad_output, Activation::Sin, "sin", &f64::cos)?;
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
        let grad = transcendental_grad(&self.input, grad_output, Activation::Cos, "cos", &|x| {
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
        let grad = transcendental_grad(&self.input, grad_output, Activation::Tan, "tan", &|x| {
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
        let grad = transcendental_grad(&self.input, grad_output, Activation::Asin, "asin", &|x| {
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
        let grad = transcendental_grad(&self.input, grad_output, Activation::Acos, "acos", &|x| {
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
        let grad = transcendental_grad(&self.input, grad_output, Activation::Atan, "atan", &|x| {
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
        let grad = transcendental_grad(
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
        let grad = transcendental_grad(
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
            transcendental_grad(&self.input, grad_output, Activation::Asinh, "asinh", &|x| {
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
            transcendental_grad(&self.input, grad_output, Activation::Acosh, "acosh", &|x| {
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
            transcendental_grad(&self.input, grad_output, Activation::Atanh, "atanh", &|x| {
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
        let grad = transcendental_grad(&self.input, grad_output, kind, "log_base", &move |x| {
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
/// derivative is the same thing negated: in float64 each `g` times it the
/// float nearest the exact product, and in float32
/// [`crate::ops::gaussian::erf_slope`].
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
        let sign = if self.complementary { -1.0 } else { 1.0 };
        let grad = if self.input.dtype() == DataType::Float64 {
            let kind = if self.complementary {
                Activation::Erfc
            } else {
                Activation::Erf
            };
            activation_grad_f64(&self.input, grad_output, kind)?
        } else {
            unary_chain_grad(
                &self.input,
                grad_output,
                "erf",
                move |x: f32, g: f32| erf_slope(f64::from(x), sign * f64::from(g)) as f32,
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
/// Whether a float tensor holds a NaN anywhere.
///
/// A fold within each block rather than `any`, whose early exit keeps the
/// loop from vectorizing: over a million float32 that was the difference
/// between a scan costing more than the gradient it guards and one that
/// does not.
///
/// Past a band's worth of elements the bands are scanned on the pool.
fn contains_nan(tensor: &Tensor) -> bool {
    const BAND: usize = 1 << 16;
    fn serial<T: num_traits::Float>(values: &[T]) -> bool {
        values
            .chunks(4096)
            .any(|block| block.iter().fold(false, |found, v| found | v.is_nan()))
    }
    fn scan<T: num_traits::Float + Sync>(values: &[T]) -> bool {
        if values.len() <= BAND {
            return serial(values);
        }
        let bands = values.len().div_ceil(BAND);
        crate::ops::map::par_map_indexed(bands, &|band| {
            serial(&values[band * BAND..((band + 1) * BAND).min(values.len())])
        })
        .into_iter()
        .any(|found| found)
    }
    match tensor.dtype() {
        DataType::Float32 => tensor.data().as_f32_slice().is_some_and(scan),
        DataType::Float64 => tensor.data().as_f64_slice().is_some_and(scan),
        _ => false,
    }
}

/// Both of logaddexp's gradients, `g * sigmoid(a - b)` and
/// `g * sigmoid(b - a)`, in one pass, when the operands and the upstream
/// gradient share a shape -- `None` otherwise, for the general path.
///
/// One `exp(-|a - b|)` serves both sides: with `e` that, the slopes are
/// `1 / (1 + e)` and `e / (1 + e)`, the larger going to the larger operand,
/// so neither is formed as `1 - s` and both keep their relative accuracy. The
/// exponential is the vectorized kernel for float32, finished in float64. A
/// NaN difference -- two operands at the same infinity, or a NaN -- takes the
/// exact per-element kernels, which hold the limits.
///
/// Composed from tensor ops this was seven passes and as many buffers; here it
/// is one read of the three inputs.
fn logaddexp_fused_grads(lhs: &Tensor, rhs: &Tensor, g: &Tensor) -> Result<Option<[Tensor; 2]>> {
    use crate::ops::binary_math::{LOGADDEXP_D_LHS, LOGADDEXP_D_RHS};
    if lhs.shape() != rhs.shape() || g.shape() != lhs.shape() || g.dtype() != lhs.dtype() {
        return Ok(None);
    }
    let g = g.contiguous()?;
    let len = lhs.numel();
    macro_rules! fused {
        ($ty:ty, $slice:ident, $exp_block:expr, $exact:tt) => {{
            let (Some(a), Some(b), Some(go)) =
                (lhs.data().$slice(), rhs.data().$slice(), g.data().$slice())
            else {
                return Ok(None);
            };
            let mut left = vec![<$ty>::default(); len];
            let mut right = vec![<$ty>::default(); len];
            par_out_chunks2(
                &mut left,
                &mut right,
                outputs_per_task(3),
                &|offset, l, r| {
                    let n = l.len();
                    let (a, b, go) = (
                        &a[offset..offset + n],
                        &b[offset..offset + n],
                        &go[offset..offset + n],
                    );
                    for i in 0..n {
                        r[i] = -(a[i] - b[i]).abs();
                    }
                    // `l` takes `exp(r)`; `r` is overwritten below.
                    $exp_block(&*r, l);
                    // Selects only, so the loop vectorizes; a NaN difference is only
                    // noted here, and patched below in the rare block that has one.
                    let mut undefined = false;
                    for i in 0..n {
                        let d = a[i] - b[i];
                        undefined |= d.is_nan();
                        let e = l[i] as f64;
                        let big = 1.0 / (1.0 + e);
                        let small = e * big;
                        let left_is_larger = d >= 0.0;
                        let sl = if left_is_larger { big } else { small };
                        let sr = if left_is_larger { small } else { big };
                        let gi = go[i] as f64;
                        l[i] = (sl * gi) as $ty;
                        r[i] = (sr * gi) as $ty;
                    }
                    if undefined {
                        for i in 0..n {
                            if (a[i] - b[i]).is_nan() {
                                l[i] = LOGADDEXP_D_LHS.$exact(a[i], b[i]) * go[i];
                                r[i] = LOGADDEXP_D_RHS.$exact(a[i], b[i]) * go[i];
                            }
                        }
                    }
                },
            );
            [left, right].map(|values| {
                Tensor::new(
                    Arc::new(TensorData::from_vec::<$ty>(
                        values,
                        lhs.dtype(),
                        lhs.device(),
                    )),
                    lhs.shape().clone(),
                    lhs.dtype(),
                    lhs.device(),
                    false,
                )
            })
        }};
    }
    let grads = match lhs.dtype() {
        DataType::Float32 => fused!(
            f32,
            as_f32_slice,
            |input: &[f32], out: &mut [f32]| {
                // An initialized `f32` is a valid `MaybeUninit<f32>`, and the
                // kernel only writes.
                let uninit = unsafe {
                    std::slice::from_raw_parts_mut(
                        out.as_mut_ptr() as *mut std::mem::MaybeUninit<f32>,
                        out.len(),
                    )
                };
                crate::ops::simd::F32Kernel::select().exp(input, uninit);
            },
            0
        ),
        DataType::Float64 => fused!(
            f64,
            as_f64_slice,
            |input: &[f64], out: &mut [f64]| {
                for (o, &x) in out.iter_mut().zip(input) {
                    *o = x.exp();
                }
            },
            1
        ),
        _ => return Ok(None),
    };
    Ok(Some(grads))
}

/// Gradient function for logaddexp. Each slope is a sigmoid of the operands'
/// difference; see [`crate::ops::binary_math::LOGADDEXP_D_LHS`].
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
        use crate::ops::binary_math::{LOGADDEXP_D_LHS, LOGADDEXP_D_RHS};
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        if let Some(slopes) = logaddexp_fused_grads(&self.lhs, &self.rhs, grad_output)? {
            for (side, grad) in slopes.into_iter().enumerate() {
                if self.input_requires_grad[side] {
                    accumulate_grad(&mut gradients, self.input_ids[side], grad)?;
                }
            }
            return Ok(gradients);
        }

        // Broadcast operands: `sigmoid(a - b)` through the vectorized kernels,
        // which is a third of the time the per-element kernels take. Its one
        // gap is `inf - inf`, two operands at the same infinity, which reads
        // NaN; the kernels take the limit there, so a difference with a NaN
        // in it sends both slopes to them. A NaN operand gives NaN either way.
        let difference = arithmetic::sub(&self.lhs, &self.rhs)?;
        let exact = contains_nan(&difference);
        for (side, kernel) in [LOGADDEXP_D_LHS, LOGADDEXP_D_RHS].into_iter().enumerate() {
            if !self.input_requires_grad[side] {
                continue;
            }
            let slope = if exact {
                float_binary_tensor(&self.lhs, &self.rhs, kernel)?
            } else if side == 0 {
                crate::ops::activation::sigmoid(&difference)?
            } else {
                crate::ops::activation::sigmoid(&arithmetic::neg(&difference)?)?
            };
            let contribution = arithmetic::mul(&slope, grad_output)?;
            let grad = reduce_gradient_for_broadcasting(
                &contribution,
                &Shape::new(self.input_shapes[side].clone()),
            )?;
            accumulate_grad(&mut gradients, self.input_ids[side], grad)?;
        }

        Ok(gradients)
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
    /// `d(out)/d(lhs)` and `d(out)/d(rhs)`, as functions of the two promoted
    /// operands.
    pub partials: [FloatBinaryKernel; 2],
    /// Whether the partials choose a side, one where it was chosen and zero
    /// where it was not, as `fmax`'s and `fmin`'s do. The gradient is then
    /// selected rather than multiplied: the side not chosen takes nothing, an
    /// infinite or NaN gradient included, as with `maximum`, where the
    /// product made it `0 · inf`, NaN.
    pub selecting: bool,
    /// The incoming gradient times each partial, rounded once, for an op
    /// that has them; its partials are then not formed apart.
    pub chained: Option<crate::ops::binary_math::ChainedPartials>,
}

impl GradientFunction for FloatBinaryBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        for side in 0..2 {
            if !self.input_requires_grad[side] {
                continue;
            }
            if let Some(chained) = self.chained {
                let contribution =
                    chained_contribution(&self.lhs, &self.rhs, grad_output, chained[side])?;
                let grad = reduce_gradient_for_broadcasting(
                    &contribution,
                    &Shape::new(self.input_shapes[side].clone()),
                )?;
                accumulate_grad(&mut gradients, self.input_ids[side], grad)?;
                continue;
            }
            let partial = float_binary_tensor(&self.lhs, &self.rhs, self.partials[side])?;
            let contribution = if self.selecting {
                let zero = create_scalar_tensor(0.0, grad_output.dtype(), grad_output.device())?;
                let chosen = crate::ops::comparison::ne(&partial, &zero)?;
                crate::ops::selection::where_op(&chosen, grad_output, &zero)?
            } else {
                arithmetic::mul(&partial, grad_output)?
            };
            let grad = reduce_gradient_for_broadcasting(
                &contribution,
                &Shape::new(self.input_shapes[side].clone()),
            )?;
            accumulate_grad(&mut gradients, self.input_ids[side], grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// `chained(lhs, rhs, g)` at each place of the incoming gradient, the
/// operands broadcast to its shape: in float64, and for float32 operands
/// taken in float64 and narrowed once.
fn chained_contribution(
    lhs: &Tensor,
    rhs: &Tensor,
    grad_output: &Tensor,
    chained: fn(f64, f64, f64) -> f64,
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
                ternary_map(a, b, g, chained),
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
            let narrowed = ternary_map(a, b, g, |a: f32, b: f32, g: f32| {
                chained(f64::from(a), f64::from(b), f64::from(g)) as f32
            });
            TensorData::from_vec::<f32>(narrowed, DataType::Float32, grad_output.device())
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
/// `e * b^(e-1) * g` for one exponent `e` shared by every base.
///
/// The small integer powers fold the way the forward `pow` folds them, with
/// no `libm` call per element: `x**2` differentiates to `2 * b`, where
/// `powf(b, 1)` is `b` exactly, and `x**3` to `3 * b * b`, the correctly
/// rounded square, which `powf(b, 2)` misses by an ulp on about one input in
/// a thousand.
fn scalar_exponent_base_grad<T>(base: &[T], grad: &[T], e: T) -> Vec<T>
where
    T: num_traits::Float + Send + Sync,
{
    let one = T::one();
    let power = e - one;
    if e == T::zero() {
        // `b^0` is 1 everywhere, so its slope is 0 everywhere, including at
        // `b = 0` where `0 * b^-1` would read `0 * inf`.
        vec![T::zero(); base.len()]
    } else if power == one {
        binary_map(base, grad, move |b: T, g: T| e * b * g)
    } else if power == T::zero() {
        binary_map(base, grad, move |_: T, g: T| e * g)
    } else if power == one + one {
        binary_map(base, grad, move |b: T, g: T| e * (b * b) * g)
    } else {
        binary_map(base, grad, move |b: T, g: T| pow_base_slope(b, e) * g)
    }
}

/// `d/db b^e = e * b^(e-1)`, taken as 0 for `e = 0` -- `b^0` is the constant
/// 1, though `0 * 0^-1` reads `0 * inf` = NaN at `b = 0` -- and wherever
/// `b^(e-1)` is 0, which against an infinite `e` (`0^inf`, flat at 0) is
/// `inf * 0` the same way.
#[inline(always)]
fn pow_base_slope<T: num_traits::Float>(b: T, e: T) -> T {
    let power = b.powf(e - T::one());
    if e == T::zero() || power == T::zero() {
        T::zero()
    } else {
        e * power
    }
}

/// `d/de b^e = b^e * ln(b)` given the power `o = b^e`, taken as 0 where the
/// power is 0. At `b = 0` (with `e > 0`) the power is 0 for every nearby
/// exponent, though `0 * ln(0)` reads `0 * -inf` = NaN; elsewhere a zero power
/// is an underflow whose true slope is smaller still.
#[inline(always)]
fn pow_exponent_slope<T: num_traits::Float>(o: T, log_base: T) -> T {
    if o == T::zero() {
        T::zero()
    } else {
        o * log_base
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
    pub output: Tensor,
    pub input_ids: [TensorId; 2],
    pub base_requires_grad: bool,
    pub exp_requires_grad: bool,
    pub broadcast: PowBroadcast,
}
impl GradientFunction for PowBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        match self.output.dtype() {
            DataType::Float32 => {
                let base_slice = self.base.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from base tensor")
                })?;
                let exp_slice = self.exponent.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from exponent tensor")
                })?;
                let out_slice = self.output.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from output tensor")
                })?;
                let grad_out = grad_output.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from grad_output")
                })?;

                if self.base_requires_grad {
                    // d/db (b^e) = e * b^(e-1)
                    let values: Vec<f32> = match self.broadcast {
                        PowBroadcast::None => ternary_map(
                            exp_slice,
                            base_slice,
                            grad_out,
                            |e: f32, b: f32, g: f32| pow_base_slope(b, e) * g,
                        ),
                        PowBroadcast::BaseScalar => {
                            // The scalar base receives the sum over every
                            // output, rounded once; see `summed_terms`.
                            let base_val = base_slice[0];
                            let terms = binary_map(exp_slice, grad_out, |e: f32, g: f32| {
                                pow_base_slope(base_val, e) * g
                            });
                            vec![summed_terms(&terms)]
                        }
                        PowBroadcast::ExponentScalar => {
                            scalar_exponent_base_grad(base_slice, grad_out, exp_slice[0])
                        }
                    };
                    let grad_data =
                        TensorData::from_vec::<f32>(values, self.base.dtype(), self.base.device());

                    let grad_tensor = Tensor::new(
                        Arc::new(grad_data),
                        self.base.shape().clone(),
                        self.base.dtype(),
                        self.base.device(),
                        false,
                    );
                    accumulate_grad(&mut gradients, self.input_ids[0], grad_tensor)?;
                }

                if self.exp_requires_grad {
                    // d/de (b^e) = b^e * ln(b)
                    let values: Vec<f32> = match self.broadcast {
                        PowBroadcast::None => ternary_map(
                            out_slice,
                            base_slice,
                            grad_out,
                            |o: f32, b: f32, g: f32| pow_exponent_slope(o, b.ln()) * g,
                        ),
                        PowBroadcast::BaseScalar => {
                            let log_base = base_slice[0].ln();
                            binary_map(out_slice, grad_out, move |o: f32, g: f32| {
                                pow_exponent_slope(o, log_base) * g
                            })
                        }
                        PowBroadcast::ExponentScalar => {
                            // The scalar exponent receives the sum over every
                            // output, rounded once; see `summed_terms`.
                            let terms = ternary_map(
                                out_slice,
                                base_slice,
                                grad_out,
                                |o: f32, b: f32, g: f32| pow_exponent_slope(o, b.ln()) * g,
                            );
                            vec![summed_terms(&terms)]
                        }
                    };
                    let grad_data = TensorData::from_vec::<f32>(
                        values,
                        self.exponent.dtype(),
                        self.exponent.device(),
                    );

                    let grad_tensor = Tensor::new(
                        Arc::new(grad_data),
                        self.exponent.shape().clone(),
                        self.exponent.dtype(),
                        self.exponent.device(),
                        false,
                    );
                    accumulate_grad(&mut gradients, self.input_ids[1], grad_tensor)?;
                }
            }
            DataType::Float64 => {
                let base_slice = self.base.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from base tensor")
                })?;
                let exp_slice = self.exponent.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from exponent tensor")
                })?;
                let out_slice = self.output.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from output tensor")
                })?;
                let grad_out = grad_output.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from grad_output")
                })?;

                if self.base_requires_grad {
                    // d/db (b^e) = e * b^(e-1)
                    let values: Vec<f64> = match self.broadcast {
                        PowBroadcast::None => ternary_map(
                            exp_slice,
                            base_slice,
                            grad_out,
                            |e: f64, b: f64, g: f64| pow_base_slope(b, e) * g,
                        ),
                        PowBroadcast::BaseScalar => {
                            // The scalar base receives the sum over every
                            // output, rounded once; see `summed_terms`.
                            let base_val = base_slice[0];
                            let terms = binary_map(exp_slice, grad_out, |e: f64, g: f64| {
                                pow_base_slope(base_val, e) * g
                            });
                            vec![summed_terms(&terms)]
                        }
                        PowBroadcast::ExponentScalar => {
                            scalar_exponent_base_grad(base_slice, grad_out, exp_slice[0])
                        }
                    };
                    let grad_data =
                        TensorData::from_vec::<f64>(values, self.base.dtype(), self.base.device());

                    let grad_tensor = Tensor::new(
                        Arc::new(grad_data),
                        self.base.shape().clone(),
                        self.base.dtype(),
                        self.base.device(),
                        false,
                    );
                    accumulate_grad(&mut gradients, self.input_ids[0], grad_tensor)?;
                }

                if self.exp_requires_grad {
                    // d/de (b^e) = b^e * ln(b)
                    let values: Vec<f64> = match self.broadcast {
                        PowBroadcast::None => ternary_map(
                            out_slice,
                            base_slice,
                            grad_out,
                            |o: f64, b: f64, g: f64| pow_exponent_slope(o, b.ln()) * g,
                        ),
                        PowBroadcast::BaseScalar => {
                            let log_base = base_slice[0].ln();
                            binary_map(out_slice, grad_out, move |o: f64, g: f64| {
                                pow_exponent_slope(o, log_base) * g
                            })
                        }
                        PowBroadcast::ExponentScalar => {
                            // The scalar exponent receives the sum over every
                            // output, rounded once; see `summed_terms`.
                            let terms = ternary_map(
                                out_slice,
                                base_slice,
                                grad_out,
                                |o: f64, b: f64, g: f64| pow_exponent_slope(o, b.ln()) * g,
                            );
                            vec![summed_terms(&terms)]
                        }
                    };
                    let grad_data = TensorData::from_vec::<f64>(
                        values,
                        self.exponent.dtype(),
                        self.exponent.device(),
                    );

                    let grad_tensor = Tensor::new(
                        Arc::new(grad_data),
                        self.exponent.shape().clone(),
                        self.exponent.dtype(),
                        self.exponent.device(),
                        false,
                    );
                    accumulate_grad(&mut gradients, self.input_ids[1], grad_tensor)?;
                }
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "Power backward only supported for floating point tensors",
                ));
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
