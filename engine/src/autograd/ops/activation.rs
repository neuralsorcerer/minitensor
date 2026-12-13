// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Gradient functions for the activation operations in
//! [`crate::ops::activation`].

use super::shape::{mask_select_into, zip_mask_into};
use super::*;
use crate::{
    error::{MinitensorError, Result},
    ops::activation::units::UnitParams,
    ops::arithmetic::exact_sum::{
        Activation, SELU_ALPHA, SELU_SCALE, activation_slope_f32, activation_slopes,
    },
    ops::arithmetic::extended::Pair,
    tensor::{DataType, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Wrap a single-input gradient into the map a [`GradientFunction`] returns.
#[inline]
fn single(input_id: TensorId, grad: Tensor) -> FxHashMap<TensorId, Tensor> {
    let mut gradients = FxHashMap::default();
    gradients.reserve(1);
    gradients.insert(input_id, grad);
    gradients
}
/// `g f'(x)` of a float64 activation `kind`, each the float64 nearest the
/// exact product; see [`activation_slopes`].
pub(crate) fn activation_grad_f64(
    saved: &Tensor,
    grad_output: &Tensor,
    kind: Activation,
) -> Result<Tensor> {
    if grad_output.numel() != saved.numel() {
        return Err(MinitensorError::shape_mismatch(
            grad_output.shape().dims().to_vec(),
            saved.shape().dims().to_vec(),
        ));
    }
    let (Some(x), Some(g)) = (
        saved.data().as_f64_slice(),
        grad_output.data().as_f64_slice(),
    ) else {
        return Err(MinitensorError::type_mismatch(
            format!("{:?}", saved.dtype()),
            format!("{:?}", grad_output.dtype()),
        ));
    };
    Ok(Tensor::new(
        Arc::new(TensorData::from_vec::<f64>(
            activation_slopes(x, g, kind),
            DataType::Float64,
            saved.device(),
        )),
        saved.shape().clone(),
        DataType::Float64,
        saved.device(),
        false,
    ))
}

/// `g f'(x)` of an activation `kind` whose float64 slope `local` lies
/// within a few ulps of the exact one: each float64 the float nearest the
/// exact product, from [`activation_grad_f64`], and each float32 the
/// float64 product narrowed by [`narrowed_near`], the exact product's float32
/// beside a halfway point. The slope comes behind a pointer, so that every
/// caller shares one copy of the loop.
///
/// [`narrowed_near`]: crate::ops::simd::narrowed_near
pub(crate) fn activation_chain_grad(
    saved: &Tensor,
    grad_output: &Tensor,
    kind: Activation,
    op: &str,
    local: &(dyn Fn(f64) -> f64 + Sync),
) -> Result<Tensor> {
    if saved.dtype() == DataType::Float64 {
        return activation_grad_f64(saved, grad_output, kind);
    }
    unary_chain_grad(
        saved,
        grad_output,
        op,
        move |x: f32, g: f32| {
            let wide = f64::from(g) * local(f64::from(x));
            crate::ops::simd::narrowed_near(wide, || activation_slope_f32(x, g, kind))
        },
        move |x: f64, g: f64| g * local(x),
    )
}

/// The units whose float64 slope [`activation_slopes`] rounds once.
fn exact_unit(name: &str, params: UnitParams<f64>) -> Option<Activation> {
    match name {
        "mish" => Some(Activation::Mish),
        "logsigmoid" => Some(Activation::LogSigmoid),
        "tanhshrink" => Some(Activation::Tanhshrink),
        "exp2" => Some(Activation::Exp2),
        "cbrt" => Some(Activation::Cbrt),
        "logit" => Some(Activation::Logit),
        "sinc" => Some(Activation::Sinc),
        "erfinv" => Some(Activation::Erfinv),
        "i0" => Some(Activation::I0),
        "i1" => Some(Activation::I1),
        "i0e" => Some(Activation::I0e),
        "i1e" => Some(Activation::I1e),
        "erfcx" => Some(Activation::Erfcx),
        "lgamma" => Some(Activation::Lgamma),
        "digamma" => Some(Activation::Digamma),
        "polygamma" => Some(Activation::Polygamma {
            order: params[0] as u32,
        }),
        _ => None,
    }
}

/// [`activation_grad_f64`] for `logit` clamped into `[eps, 1 - eps]`: zero
/// where the clamp took over, as the unit's own kernel has it, where the
/// output does not vary with the input -- those positions taken at a half
/// with a zero gradient, whose product is that zero.
fn clamped_logit_grad_f64(saved: &Tensor, grad_output: &Tensor, eps: f64) -> Result<Tensor> {
    let (Some(x), Some(g)) = (
        saved.data().as_f64_slice(),
        grad_output.data().as_f64_slice(),
    ) else {
        return Err(MinitensorError::type_mismatch(
            format!("{:?}", saved.dtype()),
            format!("{:?}", grad_output.dtype()),
        ));
    };
    if g.len() != x.len() {
        return Err(MinitensorError::shape_mismatch(
            grad_output.shape().dims().to_vec(),
            saved.shape().dims().to_vec(),
        ));
    }
    let outside = |x: f64| crate::ops::special::clamped_at(x, eps).is_some();
    let points: Vec<f64> = x
        .iter()
        .map(|&x| if outside(x) { 0.5 } else { x })
        .collect();
    let grads: Vec<f64> = (x.iter().zip(g))
        .map(|(&x, &g)| if outside(x) { 0.0 } else { g })
        .collect();
    Ok(Tensor::new(
        Arc::new(TensorData::from_vec::<f64>(
            activation_slopes(&points, &grads, Activation::Logit),
            DataType::Float64,
            saved.device(),
        )),
        saved.shape().clone(),
        DataType::Float64,
        saved.device(),
        false,
    ))
}

impl GradientFunction for SoftplusBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx softplus(x) = sigmoid(beta * x); above the threshold the forward
        // pass is the identity, so the gradient passes straight through. The
        // logistic of `-|v|` cannot overflow, and the rounding of `beta * x`,
        // which it turns into `|beta * x|` ulps of a far tail, is taken back
        // through its own slope, as the forward does. In float64 throughout,
        // the forward's threshold test included.
        let (beta, threshold) = (self.beta, self.threshold);
        let kind = Activation::Softplus { beta, threshold };
        let grad = activation_chain_grad(&self.input, grad_output, kind, "Softplus", &move |x| {
            let scaled = beta * x;
            if scaled > threshold {
                return 1.0;
            }
            let rounding = if scaled.abs() < 1e300 {
                crate::ops::simd::product_error::<false>(beta, x, scaled)
            } else {
                0.0
            };
            let decay = (-scaled.abs()).exp();
            let share = if scaled > 0.0 {
                1.0 / (1.0 + decay)
            } else {
                decay / (1.0 + decay)
            };
            share + share * (1.0 - share) * rounding
        })?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for GELU activation
pub struct GeluBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub approximate: bool,
}
/// The float32 GELU gradient, through the vectorized kernels.
///
/// Shaped like the forward pass in `ops::activation`: one backend selection,
/// then whole blocks handed to the multiversioned kernel. The `approximate`
/// branch is chosen per block, never per element.
fn gelu_backward_f32(input: &Tensor, grad_output: &Tensor, approximate: bool) -> Result<Tensor> {
    let saved = input.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from saved tensor")
    })?;
    let gout = grad_output.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from grad_output tensor")
    })?;
    if gout.len() != saved.len() {
        return Err(MinitensorError::shape_mismatch(
            grad_output.shape().dims().to_vec(),
            input.shape().dims().to_vec(),
        ));
    }

    let kernel = crate::ops::simd::F32Kernel::select();
    // SAFETY: both block kernels write every element of each block.
    let out = unsafe {
        crate::ops::map::binary_map_blocks_threshold(
            saved,
            gout,
            crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
            crate::ops::map::PAR_CHUNK,
            |x, g, dst| {
                if approximate {
                    kernel.gelu_tanh_backward(x, g, dst)
                } else {
                    kernel.gelu_erf_backward(x, g, dst)
                }
            },
        )
    };
    Ok(Tensor::new(
        Arc::new(TensorData::from_vec::<f32>(
            out,
            DataType::Float32,
            input.device(),
        )),
        input.shape().clone(),
        DataType::Float32,
        input.device(),
        false,
    ))
}

impl GradientFunction for GeluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // Exact:  d/dx x*Phi(x) = Phi(x) + x*phi(x).
        // Tanh approximation: differentiate 0.5*x*(1 + tanh(c*(x + a*x^3))).
        let approximate = self.approximate;

        // float32 takes the vectorized kernels (`ops::simd::transcendental`),
        // which is a 7.5x saving on what was the most expensive gradient in the
        // activation set. They also carry the forward pass's cancellation fix
        // into the derivative: `1 + tanh(v)` and `sech^2(v) = 1 - tanh(v)^2`
        // both collapse for negative `v`, and the scalar form destroyed them.
        if self.input.dtype() == DataType::Float32 {
            let grad = gelu_backward_f32(&self.input, grad_output, approximate)?;
            return Ok(single(self.input_id, grad));
        }
        // Either form's: each `g gelu'(x)` the float nearest the exact
        // product.
        let kind = if approximate {
            Activation::GeluTanh
        } else {
            Activation::Gelu
        };
        let grad = activation_grad_f64(&self.input, grad_output, kind)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for ELU activation
pub struct EluBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub alpha: f64,
}
impl GradientFunction for EluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // For x <= 0, elu(x) = alpha (e^x - 1) and d/dx = alpha e^x, taken of
        // the input: as `elu(x) + alpha` it was a difference of two numbers
        // near -alpha, zero from x = -38 in float64 where e^x is not.
        let alpha = self.alpha;
        let kind = Activation::Elu {
            alpha: Pair(alpha, 0.0),
            scale: Pair(1.0, 0.0),
        };
        let grad = activation_chain_grad(&self.input, grad_output, kind, "ELU", &move |x| {
            if x > 0.0 { 1.0 } else { alpha * x.exp() }
        })?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for SELU activation
pub struct SeluBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}
impl GradientFunction for SeluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // As with ELU, of the input: for x <= 0, selu(x) = scale alpha
        // (e^x - 1), so d/dx = scale alpha e^x.
        let kind = Activation::Elu {
            alpha: SELU_ALPHA,
            scale: SELU_SCALE,
        };
        let (alpha, scale) = (SELU_ALPHA.0, SELU_SCALE.0);
        let grad = activation_chain_grad(&self.input, grad_output, kind, "SELU", &|x| {
            if x > 0.0 {
                scale
            } else {
                scale * alpha * x.exp()
            }
        })?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for SiLU activation
pub struct SiluBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}
/// A float32 gradient through one of the vectorized kernels, `op` the
/// kernel's method: SiLU's, tanh's or sigmoid's.
type KernelBackward =
    fn(crate::ops::simd::F32Kernel, &[f32], &[f32], &mut [std::mem::MaybeUninit<f32>]);
fn kernel_backward_f32(input: &Tensor, grad_output: &Tensor, op: KernelBackward) -> Result<Tensor> {
    let saved = input.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from saved tensor")
    })?;
    let gout = grad_output.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from grad_output tensor")
    })?;
    if gout.len() != saved.len() {
        return Err(MinitensorError::shape_mismatch(
            grad_output.shape().dims().to_vec(),
            input.shape().dims().to_vec(),
        ));
    }
    let kernel = crate::ops::simd::F32Kernel::select();
    // SAFETY: `silu_backward` writes every element of each block.
    let out = unsafe {
        crate::ops::map::binary_map_blocks_threshold(
            saved,
            gout,
            crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
            crate::ops::map::PAR_CHUNK,
            |x, g, dst| op(kernel, x, g, dst),
        )
    };
    Ok(Tensor::new(
        Arc::new(TensorData::from_vec::<f32>(
            out,
            DataType::Float32,
            input.device(),
        )),
        input.shape().clone(),
        DataType::Float32,
        input.device(),
        false,
    ))
}

impl GradientFunction for SiluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx x*sigmoid(x) = sigmoid(x) * (1 + x*(1 - sigmoid(x))).
        //
        // float32 takes the vectorized kernel, which also gets `1 - sigmoid(x)`
        // from `1/(e + 1)` rather than by subtraction -- past x = 40 the
        // subtraction returns exactly zero.
        if self.input.dtype() == DataType::Float32 {
            let grad = kernel_backward_f32(
                &self.input,
                grad_output,
                crate::ops::simd::F32Kernel::silu_backward,
            )?;
            return Ok(single(self.input_id, grad));
        }
        let grad = activation_grad_f64(&self.input, grad_output, Activation::Silu)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for every activation in [`crate::ops::activation::units`].
///
/// Those units differ only in their chain rule, so this holds it as a kernel
/// rather than there being one struct per unit. The saved input is what every
/// one of them needs -- none is cheaper to differentiate from its output.
///
/// The kernel is a type parameter rather than a function pointer. Stored as a
/// pointer it was loaded and called indirectly once per element inside the
/// pool's workers, which kept the loop from being inlined or vectorized: the
/// chain rule of a clamp cost ten times the clamp.
pub struct ActivationUnitBackward<N, W> {
    pub input_id: TensorId,
    pub input: Tensor,
    pub name: &'static str,
    pub narrow: N,
    pub wide: W,
    pub params: UnitParams<f64>,
}

impl<N, W> GradientFunction for ActivationUnitBackward<N, W>
where
    N: Fn(f32, f32, UnitParams<f64>) -> f32 + Copy + Send + Sync,
    W: Fn(f64, f64, UnitParams<f64>) -> f64 + Copy + Send + Sync,
{
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        if self.input.dtype() == DataType::Float64
            && let Some(kind) = exact_unit(self.name, self.params)
        {
            let eps = self.params[0];
            let grad = if kind == Activation::Logit && !eps.is_nan() {
                clamped_logit_grad_f64(&self.input, grad_output, eps)?
            } else {
                activation_grad_f64(&self.input, grad_output, kind)?
            };
            return Ok(single(self.input_id, grad));
        }
        let params = self.params;
        let (narrow, wide) = (self.narrow, self.wide);
        let grad = unary_chain_grad(
            &self.input,
            grad_output,
            self.name,
            move |x: f32, gout: f32| narrow(x, gout, params),
            move |x: f64, gout: f64| wide(x, gout, params),
        )?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for Softsign activation
pub struct SoftsignBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}
impl GradientFunction for SoftsignBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx x/(1 + |x|) = 1 / (1 + |x|)^2, times `g` the float nearest
        // the exact product: in float32 from the float64 quotient, within two
        // ulps of it, beside a halfway point from the exact one.
        use crate::ops::activation::softsign_slope;
        let grad = unary_chain_grad(
            &self.input,
            grad_output,
            "Softsign",
            |x: f32, g: f32| {
                let (x, g) = (f64::from(x), f64::from(g));
                let root = 1.0 + x.abs();
                crate::ops::simd::narrowed_near(g / (root * root), || softsign_slope(x, g))
            },
            |x: f64, g: f64| softsign_slope(x, g),
        )?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for Softplus
pub struct SoftplusBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub beta: f64,
    pub threshold: f64,
}

/// Gradient function for Hardshrink
pub struct HardshrinkBackward {
    pub input_id: TensorId,
    pub mask: Vec<bool>,
}
impl GradientFunction for HardshrinkBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let mut grad_data = TensorData::zeros_on_device(
            grad_output.numel(),
            grad_output.dtype(),
            grad_output.device(),
        );

        match grad_output.dtype() {
            DataType::Float32 => {
                let go = grad_output.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from grad_output")
                })?;
                let grad_slice = grad_data.as_f32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f32 slice from grad_data",
                    )
                })?;
                mask_select_into(grad_slice, go, &self.mask);
            }
            DataType::Float64 => {
                let go = grad_output.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from grad_output")
                })?;
                let grad_slice = grad_data.as_f64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f64 slice from grad_data",
                    )
                })?;
                mask_select_into(grad_slice, go, &self.mask);
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "hardshrink backward only supported for floating point tensors",
                ));
            }
        }

        let grad_input = Tensor::new(
            Arc::new(grad_data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            grad_output.requires_grad(),
        );
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for ReLU
pub struct ReluBackward {
    pub input_id: TensorId,
    pub mask: Vec<bool>,
}
impl GradientFunction for ReluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let mut grad_data = TensorData::zeros_on_device(
            grad_output.numel(),
            grad_output.dtype(),
            grad_output.device(),
        );

        match grad_output.dtype() {
            DataType::Float32 => {
                let go = grad_output.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from grad_output")
                })?;
                let grad_slice = grad_data.as_f32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f32 slice from grad_data",
                    )
                })?;
                zip_mask_into(grad_slice, go, &self.mask, |g: f32, keep| {
                    // Multiply rather than select: a NaN gradient must stay
                    // NaN even where the mask is clear (NaN inputs are not
                    // `> 0`, and relu propagates NaN).
                    g * if keep { 1.0 } else { 0.0 }
                });
            }
            DataType::Float64 => {
                let go = grad_output.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from grad_output")
                })?;
                let grad_slice = grad_data.as_f64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f64 slice from grad_data",
                    )
                })?;
                zip_mask_into(grad_slice, go, &self.mask, |g: f64, keep| {
                    // Multiply rather than select: a NaN gradient must stay
                    // NaN even where the mask is clear (NaN inputs are not
                    // `> 0`, and relu propagates NaN).
                    g * if keep { 1.0 } else { 0.0 }
                });
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "ReLU backward only supported for floating point tensors",
                ));
            }
        }

        let grad_input = Tensor::new(
            Arc::new(grad_data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            grad_output.requires_grad(),
        );
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for LeakyReLU
pub struct LeakyReluBackward {
    pub input_id: TensorId,
    pub negative_slope: f64,
    pub mask: Vec<bool>,
}
impl GradientFunction for LeakyReluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let mut grad_data = TensorData::zeros_on_device(
            grad_output.numel(),
            grad_output.dtype(),
            grad_output.device(),
        );

        match grad_output.dtype() {
            DataType::Float32 => {
                let go = grad_output.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice from grad_output")
                })?;
                let grad_slice = grad_data.as_f32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f32 slice from grad_data",
                    )
                })?;
                // `g` times the slope as given, rounded to float32 once.
                let slope = self.negative_slope;
                zip_mask_into(grad_slice, go, &self.mask, |g: f32, keep| {
                    if keep {
                        g
                    } else {
                        crate::ops::util::product_f32(g, slope)
                    }
                });
            }
            DataType::Float64 => {
                let go = grad_output.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice from grad_output")
                })?;
                let grad_slice = grad_data.as_f64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f64 slice from grad_data",
                    )
                })?;
                let slope = self.negative_slope;
                zip_mask_into(
                    grad_slice,
                    go,
                    &self.mask,
                    |g: f64, keep| {
                        if keep { g } else { g * slope }
                    },
                );
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "LeakyReLU backward only supported for floating point tensors",
                ));
            }
        }

        let grad_input = Tensor::new(
            Arc::new(grad_data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            grad_output.requires_grad(),
        );
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for softmax. It keeps the input rather than the output:
/// each gradient is formed again from the input, as the float nearest its
/// exact value, which the rounded output could not give.
pub struct SoftmaxBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub dim: usize,
}
impl GradientFunction for SoftmaxBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = softmax_gradient(&self.input, grad_output, self.dim, None, false)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for masked softmax. It keeps the input rather than the
/// output, as [`SoftmaxBackward`] does, and the mask: a slice's gradient is
/// that of the softmax of its unmasked entries, and `+0` at a masked one,
/// which the output does not depend on.
pub struct MaskedSoftmaxBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub mask: Tensor,
    pub dim: usize,
}
impl GradientFunction for MaskedSoftmaxBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = softmax_gradient(&self.input, grad_output, self.dim, Some(&self.mask), false)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// `softmax`'s gradient in `input` along `dim`, or with `log` that of
/// `log_softmax`, against `grad_output`, and with `mask` that of the softmax
/// of the unmasked entries: each the float nearest its exact value; see
/// [`softmax_slopes`]. A 0-d input is a slice of one.
///
/// [`softmax_slopes`]: crate::ops::arithmetic::exact_sum::softmax_slopes
fn softmax_gradient(
    input: &Tensor,
    grad_output: &Tensor,
    dim: usize,
    mask: Option<&Tensor>,
    log: bool,
) -> Result<Tensor> {
    use crate::ops::activation::ShiftedExp;
    use crate::ops::arithmetic::exact_sum::softmax_slopes;
    let missing = || MinitensorError::internal_error("softmax backward: bad operands");
    let dims = input.shape().dims();
    let (n, after) = if dims.is_empty() {
        (1, 1)
    } else {
        (dims[dim], dims[dim + 1..].iter().product())
    };
    let mut grad_data = TensorData::zeros_on_device(input.numel(), input.dtype(), input.device());
    crate::ops::activation::with_mask(input, mask, |masked| {
        match grad_output.dtype() {
            DataType::Float32 => {
                let go = grad_output.data().as_f32_slice().ok_or_else(missing)?;
                let z = input.data().as_f32_slice().ok_or_else(missing)?;
                let out = grad_data.as_f32_slice_mut().ok_or_else(missing)?;
                let shifted = <f32 as ShiftedExp>::exp_shifted_into;
                softmax_slopes(z, go, out, (n, after), shifted, masked, log);
            }
            DataType::Float64 => {
                let go = grad_output.data().as_f64_slice().ok_or_else(missing)?;
                let z = input.data().as_f64_slice().ok_or_else(missing)?;
                let out = grad_data.as_f64_slice_mut().ok_or_else(missing)?;
                let shifted = <f64 as ShiftedExp>::exp_shifted_into;
                softmax_slopes(z, go, out, (n, after), shifted, masked, log);
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "Softmax backward only supported for floating point tensors",
                ));
            }
        }
        Ok(())
    })?;
    Ok(Tensor::new(
        Arc::new(grad_data),
        input.shape().clone(),
        input.dtype(),
        input.device(),
        grad_output.requires_grad(),
    ))
}
/// Gradient function for log-softmax. It keeps the input rather than the
/// output: each gradient is formed again from the input, as the float
/// nearest its exact value, which `exp` of the rounded output could not give.
pub struct LogSoftmaxBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub dim: usize,
}
impl GradientFunction for LogSoftmaxBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = softmax_gradient(&self.input, grad_output, self.dim, None, true)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for tanh
pub struct TanhBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}
impl GradientFunction for TanhBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx tanh(x) = sech^2(x) = 4t / (1 + t)^2 for t = e^(-2|x|), taken of
        // the input: as `1 - tanh^2` of the rounded output it was a difference
        // of two numbers near one -- thousands of ulps out from |x| = 5 and
        // zero from |x| = 19 in float64, 9 in float32, where it is not.
        if self.input.dtype() == DataType::Float32 {
            let grad = kernel_backward_f32(
                &self.input,
                grad_output,
                crate::ops::simd::F32Kernel::tanh_backward,
            )?;
            return Ok(single(self.input_id, grad));
        }
        let grad = activation_grad_f64(&self.input, grad_output, Activation::Tanh)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for sigmoid
pub struct SigmoidBackward {
    pub input_id: TensorId,
    pub input: Tensor,
}
impl GradientFunction for SigmoidBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // d/dx sigmoid(x) = sigmoid(x) sigmoid(-x) = t / (1 + t)^2 for
        // t = e^(-|x|), taken of the input: as `y (1 - y)` of the rounded
        // output it lost the digits of `1 - y` for large x, and was zero
        // from x = 37 in float64 where it is not.
        if self.input.dtype() == DataType::Float32 {
            let grad = kernel_backward_f32(
                &self.input,
                grad_output,
                crate::ops::simd::F32Kernel::sigmoid_backward,
            )?;
            return Ok(single(self.input_id, grad));
        }
        let grad = activation_grad_f64(&self.input, grad_output, Activation::Sigmoid)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for celu: `g` above zero and `g e^(x / alpha)` at and
/// below it, each the float nearest the exact product -- see
/// [`crate::ops::activation::celu`].
pub struct CeluBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub alpha: f64,
}
impl GradientFunction for CeluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let alpha = self.alpha;
        let kind = Activation::Celu { alpha };
        let grad = activation_chain_grad(&self.input, grad_output, kind, "celu", &move |x| {
            if x > 0.0 { 1.0 } else { (x / alpha).exp() }
        })?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for glu, `a σ(b)` of the halves of its input: `g σ(b)`
/// in `a` and `g a σ'(b)` in `b`, each the float nearest the exact product.
pub struct GluBackward {
    pub input_id: TensorId,
    /// The input, contiguous.
    pub input: Tensor,
    /// The length of each half's runs: the halved dimension's length times
    /// those of the dimensions after it.
    pub part: usize,
}
impl GradientFunction for GluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        use crate::ops::activation::{
            gate_slopes_f32, gate_values, gate_values_f32, join_halves, split_halves,
        };
        let grad_output = grad_output.contiguous()?;
        if 2 * grad_output.numel() != self.input.numel() {
            return Err(MinitensorError::shape_mismatch(
                grad_output.shape().dims().to_vec(),
                self.input.shape().dims().to_vec(),
            ));
        }
        let (input, part, device) = (self.input.data(), self.part, self.input.device());
        let data = if let (Some(x), Some(g)) =
            (input.as_f64_slice(), grad_output.data().as_f64_slice())
        {
            let (a, b) = split_halves(x, part);
            let slopes = crate::ops::arithmetic::exact_sum::gate_slopes(&b, g, &a);
            let joined = join_halves(&gate_values(&b, g), &slopes, part);
            TensorData::from_vec::<f64>(joined, DataType::Float64, device)
        } else if let (Some(x), Some(g)) = (input.as_f32_slice(), grad_output.data().as_f32_slice())
        {
            let (a, b) = split_halves(x, part);
            let joined = join_halves(&gate_values_f32(&b, g), &gate_slopes_f32(&b, g, &a), part);
            TensorData::from_vec::<f32>(joined, DataType::Float32, device)
        } else {
            return Err(MinitensorError::type_mismatch(
                format!("{:?}", self.input.dtype()),
                format!("{:?}", grad_output.dtype()),
            ));
        };
        let grad = Tensor::new(
            Arc::new(data),
            self.input.shape().clone(),
            self.input.dtype(),
            device,
            false,
        );
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient of [`crate::ops::attention::rope`]: the incoming gradient's pairs
/// of features turned back by each position's angles, each value rounded
/// once.
pub struct RopeBackward {
    pub input_id: TensorId,
    /// The input's last two dimensions, positions and features.
    pub seq: usize,
    pub dim: usize,
    pub base: f64,
    pub offset: usize,
}

impl GradientFunction for RopeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad_output = grad_output.contiguous()?;
        let data = crate::ops::attention::rotary_data(
            &grad_output,
            (self.seq, self.dim),
            (self.base, self.offset),
            true,
        )?;
        let grad = Tensor::new(
            Arc::new(data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            false,
        );
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

impl GradientFunction for MaskedLogSoftmaxBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = softmax_gradient(&self.input, grad_output, self.dim, Some(&self.mask), true)?;
        Ok(single(self.input_id, grad))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for masked log-softmax. It keeps the input rather than
/// the output, as [`LogSoftmaxBackward`] does, and the mask: a slice's
/// gradient is that of the log-softmax of its unmasked entries, and `+0` at
/// a masked one.
pub struct MaskedLogSoftmaxBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub mask: Tensor,
    pub dim: usize,
}
