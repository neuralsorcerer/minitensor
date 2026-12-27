// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `relu` and the units shaped like it, their smooth forms, and `logaddexp`,
//! which is one of a difference: each with a gradient of its own.

use super::*;
use crate::{
    autograd::{
        EluBackward, GeluBackward, HardshrinkBackward, LeakyReluBackward, LogAddExpBackward,
        NoGradGuard, PreluBackward, ReluBackward, SeluBackward, SiluBackward, SoftplusBackward,
        SoftsignBackward, manual_backward_needed, with_grad_fn,
    },
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            self,
            exact_sum::{Activation, SELU_ALPHA, SELU_SCALE},
            extended::Pair,
        },
        binary::BinaryOpKind,
        comparison,
        floats::takes_numbers,
        selection::where_op,
    },
    tensor::{DataType, Shape, Tensor},
};
use std::sync::Arc;

/// Numerically stable logaddexp with gradient support
pub fn logaddexp(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    // An integer beside a float32 result is evaluated with it in float64;
    // see `ops::util::widened_pair`.
    if let Some((lhs, rhs)) = crate::ops::util::widened_pair(lhs, rhs, BinaryOpKind::Div)? {
        return crate::ops::binary_math::logaddexp_widened(&lhs, &rhs);
    }
    if lhs.device() != rhs.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", lhs.device()),
            format!("{:?}", rhs.device()),
        ));
    }

    let requires_grad = lhs.requires_grad() || rhs.requires_grad();
    use crate::ops::binary::coerce_binary_operands;
    // A log of a sum of exponentials is a float whatever the operands were, so
    // the promotion is division's -- the same one `hypot`, `atan2` and the rest
    // of the float-valued binary family take. Promoting like `+` instead left
    // two integers landing on an integer dtype, which the kernel then had to
    // refuse: `logaddexp` was the only one of them that would not take a pair
    // of integers.
    let (lhs_cast, rhs_cast, result_dtype) = coerce_binary_operands(lhs, rhs, BinaryOpKind::Div)?;

    let lhs_tensor = match lhs_cast {
        std::borrow::Cow::Borrowed(t) => t.clone(),
        std::borrow::Cow::Owned(t) => t,
    };
    let rhs_tensor = match rhs_cast {
        std::borrow::Cow::Borrowed(t) => t.clone(),
        std::borrow::Cow::Owned(t) => t,
    };

    let output_shape = lhs_tensor.shape().broadcast_with(rhs_tensor.shape())?;
    let output_data = match result_dtype {
        DataType::Float32 => logaddexp_f32(&lhs_tensor, &rhs_tensor, &output_shape)?,
        DataType::Float64 => logaddexp_f64(&lhs_tensor, &rhs_tensor, &output_shape)?,
        _ => unreachable!(),
    };

    let output = Tensor::new(
        Arc::new(output_data),
        output_shape.clone(),
        result_dtype,
        lhs.device(),
        requires_grad,
    );

    if requires_grad {
        let grad_fn = Arc::new(LogAddExpBackward {
            lhs: lhs_tensor.detach(),
            rhs: rhs_tensor.detach(),
            input_ids: [lhs.id(), rhs.id()],
            input_shapes: [lhs.shape().dims().to_vec(), rhs.shape().dims().to_vec()],
            input_requires_grad: [lhs.requires_grad(), rhs.requires_grad()],
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Softplus activation function with gradient support
pub fn softplus(tensor: &Tensor, beta: f64, threshold: f64) -> Result<Tensor> {
    // Not `beta <= 0.0`, which a NaN beta passes.
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(MinitensorError::invalid_argument(format!(
            "softplus beta must be positive and finite, got {beta}"
        )));
    }
    // An infinite threshold is a setting -- never take the linear tail -- but
    // a NaN one compares false everywhere and is no threshold at all.
    if threshold.is_nan() {
        return Err(MinitensorError::invalid_argument(
            "softplus threshold must not be NaN",
        ));
    }

    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(
            tensor,
            &widened,
            softplus(&widened, beta, threshold),
            Activation::Softplus { beta, threshold },
        );
    }

    let output_data = match tensor.dtype() {
        DataType::Float32 => softplus_f32(tensor, beta, threshold)?,
        DataType::Float64 => softplus_f64(tensor, beta, threshold)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Softplus is only supported for floating point tensors",
            ));
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(SoftplusBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
            beta,
            threshold,
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// GELU activation function with optional tanh approximation
pub fn gelu(tensor: &Tensor, approximate: bool) -> Result<Tensor> {
    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(
            tensor,
            &widened,
            gelu(&widened, approximate),
            if approximate {
                Activation::GeluTanh
            } else {
                Activation::Gelu
            },
        );
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => gelu_f32(tensor, approximate)?,
        DataType::Float64 => gelu_f64(tensor, approximate)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "GELU is only supported for floating point tensors",
            ));
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(GeluBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
            approximate,
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// ELU activation function with configurable alpha
pub fn elu(tensor: &Tensor, alpha: f64) -> Result<Tensor> {
    // A NaN or infinite alpha makes every negative input NaN or infinite.
    if !alpha.is_finite() {
        return Err(MinitensorError::invalid_argument(format!(
            "elu requires a finite alpha, got {alpha}"
        )));
    }
    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(
            tensor,
            &widened,
            elu(&widened, alpha),
            Activation::Elu {
                alpha: Pair(alpha, 0.0),
                scale: Pair(1.0, 0.0),
            },
        );
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => elu_f32(tensor, alpha)?,
        DataType::Float64 => elu_f64(tensor, alpha)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "ELU is only supported for floating point tensors",
            ));
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(EluBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
            alpha,
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// SELU activation function.
pub fn selu(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and the widening is the one `mean` documents.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(
            tensor,
            &widened,
            selu(&widened),
            Activation::Elu {
                alpha: SELU_ALPHA,
                scale: SELU_SCALE,
            },
        );
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => selu_f32(tensor)?,
        DataType::Float64 => selu_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "SELU is only supported for floating point tensors",
            ));
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(SeluBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// SiLU (Swish) activation function with gradient support
pub fn silu(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and the widening is the one `mean` documents.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, silu(&widened), Activation::Silu);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => silu_f32(tensor)?,
        DataType::Float64 => silu_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "SiLU is only supported for floating point tensors",
            ));
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(SiluBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Softsign activation function with gradient support
pub fn softsign(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and the widening is the one `mean` documents.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        // `n / (1 + |n|)` above `m` is `n` above `m (1 + |n|)`.
        return crate::ops::util::narrowed_by(tensor, &widened, softsign(&widened), &|x, m| {
            crate::ops::util::product_order(m, 1.0 + x.abs(), x).reverse()
        });
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => softsign_f32(tensor)?,
        DataType::Float64 => softsign_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Softsign is only supported for floating point tensors",
            ));
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(SoftsignBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// ReLU activation function with gradient support
pub fn relu(tensor: &Tensor) -> Result<Tensor> {
    // The backward mask is only materialized when a gradient function will
    // actually be attached (mirrors `Tensor::new`'s grad gating), so pure
    // inference skips both the mask allocation and its fill pass.
    let store_mask = tensor.requires_grad() && crate::autograd::is_grad_enabled();

    // Perform ReLU based on data type while capturing mask of positive inputs
    let (output_data, mask) = match tensor.dtype() {
        DataType::Float32 => relu_f32(tensor, store_mask)?,
        DataType::Float64 => relu_f64(tensor, store_mask)?,
        DataType::Int32 => relu_i32(tensor, store_mask)?,
        DataType::Int64 => relu_i64(tensor, store_mask)?,
        DataType::Bool => {
            return Err(MinitensorError::invalid_operation(
                "ReLU function not supported for boolean tensors",
            ));
        }
    };

    // Create output tensor
    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    // Set up gradient function if needed
    if output.requires_grad() {
        let grad_fn = Arc::new(ReluBackward {
            input_id: tensor.id(),
            mask: mask.ok_or_else(|| {
                MinitensorError::internal_error(
                    "relu mask missing despite gradients being required",
                )
            })?,
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Hardshrink activation that thresholds values to zero within ``[-lambd, lambd]``
pub fn hardshrink(tensor: &Tensor, lambd: f64) -> Result<Tensor> {
    if lambd < 0.0 {
        return Err(MinitensorError::invalid_operation(
            "hardshrink requires lambd to be non-negative",
        ));
    }

    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, hardshrink(&widened, lambd));
    }

    // Gate the mask on the same condition `Tensor::new` uses for
    // `requires_grad`, so it is neither computed for inference nor missing
    // when the gradient function needs it (the bare `requires_grad()` check
    // used previously produced a stray mask under `no_grad`).
    let store_mask = tensor.requires_grad() && crate::autograd::is_grad_enabled();
    let (output_data, mask) = match tensor.dtype() {
        DataType::Float32 => hardshrink_f32(tensor, lambd, store_mask)?,
        DataType::Float64 => hardshrink_f64(tensor, lambd, store_mask)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "hardshrink is only supported for floating point tensors",
            ));
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(HardshrinkBackward {
            input_id: tensor.id(),
            mask: mask.ok_or_else(|| {
                MinitensorError::internal_error(
                    "hardshrink mask missing despite gradients being required",
                )
            })?,
        });

        with_grad_fn(output, grad_fn)
    } else {
        debug_assert!(mask.is_none());
        Ok(output)
    }
}

/// LeakyReLU activation function with gradient support
pub fn leaky_relu(tensor: &Tensor, negative_slope: f64) -> Result<Tensor> {
    // A NaN or infinite slope makes every negative input NaN or infinite.
    if !negative_slope.is_finite() {
        return Err(MinitensorError::invalid_argument(format!(
            "leaky_relu requires a finite negative_slope, got {negative_slope}"
        )));
    }
    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        // Below zero `slope n`, against `m` exactly; elsewhere `n` itself.
        return crate::ops::util::narrowed_by(
            tensor,
            &widened,
            leaky_relu(&widened, negative_slope),
            &|x, m| {
                if x < 0.0 {
                    crate::ops::util::product_order(negative_slope, x, m)
                } else {
                    x.partial_cmp(&m).unwrap_or(std::cmp::Ordering::Equal)
                }
            },
        );
    }

    // As with `relu`, only materialize the backward mask when a gradient
    // function will consume it.
    let store_mask = tensor.requires_grad() && crate::autograd::is_grad_enabled();

    // Perform LeakyReLU based on data type and capture mask of positive inputs
    let (output_data, mask) = match tensor.dtype() {
        DataType::Float32 => leaky_relu_f32(tensor, negative_slope, store_mask)?,
        DataType::Float64 => leaky_relu_f64(tensor, negative_slope, store_mask)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "LeakyReLU function only supported for floating point tensors",
            ));
        }
    };

    // Create output tensor
    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    // Set up gradient function if needed
    if output.requires_grad() {
        let grad_fn = Arc::new(LeakyReluBackward {
            input_id: tensor.id(),
            negative_slope,
            mask: mask.ok_or_else(|| {
                MinitensorError::internal_error(
                    "leaky_relu mask missing despite gradients being required",
                )
            })?,
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// `input` where it is positive and `weight input` elsewhere: a leaky
/// rectifier whose slope is a tensor of its own, broadcast against `input`,
/// that a gradient reaches.
///
/// The dtype is that of `input * weight`, and each value the one nearest the
/// exact product, an integer operand read as the whole number it is. At
/// exactly zero the slope in `input` is the weight, as [`leaky_relu`] takes
/// its own there.
pub fn prelu(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    if input.dtype() == DataType::Bool {
        return Err(takes_numbers("prelu"));
    }
    let recorded = manual_backward_needed(&[input, weight]);
    let (output, positive) = {
        let _guard = NoGradGuard::new();
        let zero = Tensor::zeros(Shape::scalar(), input.dtype(), input.device(), false);
        let positive = comparison::gt(input, &zero)?;
        let scaled = arithmetic::mul(input, weight)?;
        (where_op(&positive, input, &scaled)?, positive)
    };
    if !recorded {
        return Ok(output);
    }
    let node = PreluBackward {
        input: input.detach(),
        weight: weight.detach(),
        positive,
        input_ids: [input.id(), weight.id()],
        input_requires_grad: [input.requires_grad(), weight.requires_grad()],
    };
    with_grad_fn(output.requires_grad_(true), Arc::new(node))
}
