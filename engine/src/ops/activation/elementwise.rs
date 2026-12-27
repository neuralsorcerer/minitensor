// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Exponentials and logarithms, the error functions, circular and hyperbolic
//! functions and their inverses, `sigmoid` and `glu`: each takes a tensor's
//! elements one by one through a kernel of `kernels`, an integer one's in a
//! float dtype, and records its gradient.

use super::*;
use crate::autograd::with_grad_fn;

use crate::{
    autograd::{
        AcosBackward, AcoshBackward, AsinBackward, AsinhBackward, AtanBackward, AtanhBackward,
        CosBackward, CoshBackward, ErfBackward, ExpBackward, Expm1Backward, GluBackward,
        Log1pBackward, LogBackward, LogBaseBackward, SigmoidBackward, SinBackward, SinhBackward,
        TanBackward, TanhBackward,
    },
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::{Activation, activation_slopes, slope_f32_of},
    tensor::{DataType, Tensor, TensorData},
};
use std::sync::Arc;

// The map primitives live in `ops::map`; re-exported here so every file in the
// activation cluster picks them up through `use super::*`. Transcendentals use
// `unary_map_threshold` with `EXPENSIVE_PAR_THRESHOLD` rather than the default
// `unary_map`: their per-element cost repays the fixed parallel-region entry
// cost far sooner than a `relu`'s does.
pub(crate) use crate::ops::map::{
    EXPENSIVE_PAR_THRESHOLD, VECTOR_F32_PAR_THRESHOLD, unary_map, unary_map_blocks_threshold,
    unary_map_threshold,
};

/// Exponential function with gradient support
pub fn exp(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, exp(&widened), Activation::Exp);
    }
    // Create output tensor data
    let output_data = match tensor.dtype() {
        DataType::Float32 => exp_f32(tensor)?,
        DataType::Float64 => exp_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Exponential function only supported for floating point tensors",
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
        let grad_fn = Arc::new(ExpBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Natural logarithm function with gradient support
pub fn log(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, log(&widened), Activation::Ln);
    }
    // Create output tensor data
    let output_data = match tensor.dtype() {
        DataType::Float32 => log_f32(tensor)?,
        DataType::Float64 => log_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Logarithm function only supported for floating point tensors",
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
        let grad_fn = Arc::new(LogBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// log1p (log(1 + x)) function with gradient support
pub fn log1p(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, log1p(&widened), Activation::Ln1p);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => log1p_f32(tensor)?,
        DataType::Float64 => log1p_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "log1p is only supported for floating point tensors",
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
        let grad_fn = Arc::new(Log1pBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Base-2 logarithm with gradient support
pub fn log2(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, log2(&widened), Activation::Log2);
    }
    log_base(tensor, log2_f32, log2_f64, std::f64::consts::LN_2, "log2")
}

/// Base-10 logarithm with gradient support
pub fn log10(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, log10(&widened), Activation::Log10);
    }
    log_base(
        tensor,
        log10_f32,
        log10_f64,
        std::f64::consts::LN_10,
        "log10",
    )
}

/// Shared body for the fixed-base logarithms. They differ only in which kernel
/// runs and in the `ln(base)` their derivative divides by, so both are passed in
/// rather than re-derived from the constant.
fn log_base(
    tensor: &Tensor,
    kernel_f32: fn(&Tensor) -> Result<TensorData>,
    kernel_f64: fn(&Tensor) -> Result<TensorData>,
    ln_base: f64,
    name: &str,
) -> Result<Tensor> {
    let output_data = match tensor.dtype() {
        DataType::Float32 => kernel_f32(tensor)?,
        DataType::Float64 => kernel_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(format!(
                "{name} is only supported for floating point tensors"
            )));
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
        let grad_fn = Arc::new(LogBaseBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
            ln_base,
        });
        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Gauss error function with gradient support
pub fn erf(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, erf(&widened), Activation::Erf);
    }
    erf_family(tensor, false)
}

/// Complementary error function, `1 - erf(x)`, with gradient support.
///
/// Computed by a dedicated routine rather than as `1 - erf(x)`: once `erf(x)`
/// rounds to 1 that subtraction returns exactly 0 and every significant digit
/// of the tail is lost, which is precisely the regime `erfc` exists to serve.
pub fn erfc(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, erfc(&widened), Activation::Erfc);
    }
    erf_family(tensor, true)
}

fn erf_family(tensor: &Tensor, complementary: bool) -> Result<Tensor> {
    let output_data = match (tensor.dtype(), complementary) {
        (DataType::Float32, false) => erf_f32(tensor)?,
        (DataType::Float64, false) => erf_f64(tensor)?,
        (DataType::Float32, true) => erfc_f32(tensor)?,
        (DataType::Float64, true) => erfc_f64(tensor)?,
        (_, _) => {
            return Err(MinitensorError::invalid_operation(
                "erf is only supported for floating point tensors",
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
        let grad_fn = Arc::new(ErfBackward {
            input_id: tensor.id(),
            input: tensor.clone().detach(),
            complementary,
        });
        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// expm1 (exp(x) - 1) with gradient support
pub fn expm1(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, expm1(&widened), Activation::Expm1);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => expm1_f32(tensor)?,
        DataType::Float64 => expm1_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "expm1 is only supported for floating point tensors",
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
        let grad_fn = Arc::new(Expm1Backward {
            input_id: tensor.id(),
            input: tensor.detach(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Sine function with gradient support
pub fn sin(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, sin(&widened), Activation::Sin);
    }
    // Create output tensor data
    let output_data = match tensor.dtype() {
        DataType::Float32 => sin_f32(tensor)?,
        DataType::Float64 => sin_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Sine function only supported for floating point tensors",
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
        let grad_fn = Arc::new(SinBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Cosine function with gradient support
pub fn cos(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, cos(&widened), Activation::Cos);
    }
    // Create output tensor data
    let output_data = match tensor.dtype() {
        DataType::Float32 => cos_f32(tensor)?,
        DataType::Float64 => cos_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Cosine function only supported for floating point tensors",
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
        let grad_fn = Arc::new(CosBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Tangent function with gradient support
pub fn tan(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, tan(&widened), Activation::Tan);
    }
    // Create output tensor data
    let output_data = match tensor.dtype() {
        DataType::Float32 => tan_f32(tensor)?,
        DataType::Float64 => tan_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Tangent function only supported for floating point tensors",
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
        let grad_fn = Arc::new(TanBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Inverse sine function with gradient support
pub fn asin(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, asin(&widened), Activation::Asin);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => asin_f32(tensor)?,
        DataType::Float64 => asin_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Inverse sine only supported for floating point tensors",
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
        let grad_fn = Arc::new(AsinBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Inverse cosine function with gradient support
pub fn acos(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, acos(&widened), Activation::Acos);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => acos_f32(tensor)?,
        DataType::Float64 => acos_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Inverse cosine only supported for floating point tensors",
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
        let grad_fn = Arc::new(AcosBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Inverse tangent function with gradient support
pub fn atan(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, atan(&widened), Activation::Atan);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => atan_f32(tensor)?,
        DataType::Float64 => atan_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Inverse tangent only supported for floating point tensors",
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
        let grad_fn = Arc::new(AtanBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Hyperbolic sine with gradient support
pub fn sinh(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, sinh(&widened), Activation::Sinh);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => sinh_f32(tensor)?,
        DataType::Float64 => sinh_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "sinh is only supported for floating point tensors",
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
        let grad_fn = Arc::new(SinhBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Hyperbolic cosine with gradient support
pub fn cosh(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, cosh(&widened), Activation::Cosh);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => cosh_f32(tensor)?,
        DataType::Float64 => cosh_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "cosh is only supported for floating point tensors",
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
        let grad_fn = Arc::new(CoshBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Inverse hyperbolic sine with gradient support
pub fn asinh(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, asinh(&widened), Activation::Asinh);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => asinh_f32(tensor)?,
        DataType::Float64 => asinh_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "asinh is only supported for floating point tensors",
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
        let grad_fn = Arc::new(AsinhBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Inverse hyperbolic cosine with gradient support
pub fn acosh(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, acosh(&widened), Activation::Acosh);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => acosh_f32(tensor)?,
        DataType::Float64 => acosh_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "acosh is only supported for floating point tensors",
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
        let grad_fn = Arc::new(AcoshBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Inverse hyperbolic tangent with gradient support
pub fn atanh(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, atanh(&widened), Activation::Atanh);
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => atanh_f32(tensor)?,
        DataType::Float64 => atanh_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "atanh is only supported for floating point tensors",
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
        let grad_fn = Arc::new(AtanhBackward {
            input_id: tensor.id(),
            input: tensor.clone(),
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Hyperbolic tangent function with gradient support
pub fn tanh(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(tensor, &widened, tanh(&widened), Activation::Tanh);
    }
    // Create output tensor data
    let output_data = match tensor.dtype() {
        DataType::Float32 => tanh_f32(tensor)?,
        DataType::Float64 => tanh_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Tanh function only supported for floating point tensors",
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
        let grad_fn = Arc::new(TanhBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Sigmoid activation function with gradient support
pub fn sigmoid(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed_as(
            tensor,
            &widened,
            sigmoid(&widened),
            Activation::Sigmoid,
        );
    }
    // Create output tensor data
    let output_data = match tensor.dtype() {
        DataType::Float32 => sigmoid_f32(tensor)?,
        DataType::Float64 => sigmoid_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Sigmoid function only supported for floating point tensors",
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
        let grad_fn = Arc::new(SigmoidBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Gated Linear Unit (Dauphin et al., 2017). Splits `input` into two equal
/// halves `(a, b)` along `dim` and returns `a * sigmoid(b)`, each value the
/// float nearest the exact `a σ(b)`: a rounded `σ(b)` times `a` rounds twice.
/// This gating is the basis of the GLU-family feed-forward blocks (GEGLU,
/// SwiGLU) used throughout modern Transformers. The split dimension must have
/// even length.
pub fn glu(input: &Tensor, dim: isize) -> Result<Tensor> {
    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`. An int32's float32 result comes from
    // the exact integers, rounded once.
    let widened = crate::ops::util::widen_integer_input(input)?;
    let source = widened.as_ref().unwrap_or(input);
    if !matches!(source.dtype(), DataType::Float32 | DataType::Float64) {
        return Err(MinitensorError::invalid_operation(
            "glu only supports floating point tensors",
        ));
    }
    let dims = input.shape().dims();
    let ndim = dims.len() as isize;
    let axis = if dim < 0 { dim + ndim } else { dim };
    if axis < 0 || axis >= ndim {
        return Err(MinitensorError::invalid_argument(format!(
            "glu dim {} is out of range for a {}-dimensional tensor",
            dim, ndim
        )));
    }
    let axis = axis as usize;
    let size = dims[axis];
    if !size.is_multiple_of(2) {
        return Err(MinitensorError::invalid_argument(format!(
            "glu requires an even split dimension, but dim {} has length {}",
            dim, size
        )));
    }
    let mut out_dims = dims.to_vec();
    out_dims[axis] = size / 2;
    let part = out_dims[axis..].iter().product::<usize>();
    let source = source.detach().contiguous()?;
    let float32 = matches!(input.dtype(), DataType::Float32 | DataType::Int32);
    let device = input.device();
    let data = if let Some(x) = source.data().as_f64_slice() {
        let (a, b) = split_halves(x, part);
        if float32 {
            TensorData::from_vec::<f32>(gate_values_f32(&b, &a), DataType::Float32, device)
        } else {
            TensorData::from_vec::<f64>(gate_values(&b, &a), DataType::Float64, device)
        }
    } else {
        let x = source.data().as_f32_slice().ok_or_else(|| {
            MinitensorError::internal_error("Failed to get f32 slice from input tensor")
        })?;
        let (a, b) = split_halves(x, part);
        TensorData::from_vec::<f32>(gate_values_f32(&b, &a), DataType::Float32, device)
    };
    let dtype = if float32 {
        DataType::Float32
    } else {
        DataType::Float64
    };
    let output = Tensor::new(
        Arc::new(data),
        crate::tensor::Shape::new(out_dims),
        dtype,
        device,
        input.requires_grad(),
    );
    if !output.requires_grad() {
        return Ok(output);
    }
    let grad_fn = Arc::new(GluBackward {
        input_id: input.id(),
        input: source,
        part,
    });
    with_grad_fn(output, grad_fn)
}

/// The halves `(a, b)` of `data` split along glu's dimension: from each run of
/// `2 part` elements, the first `part` to `a` and the rest to `b`.
pub(crate) fn split_halves<T: Copy>(data: &[T], part: usize) -> (Vec<T>, Vec<T>) {
    let (mut a, mut b) = (Vec::with_capacity(data.len() / 2), Vec::new());
    b.reserve(data.len() / 2);
    if part > 0 {
        for run in data.chunks_exact(2 * part) {
            a.extend_from_slice(&run[..part]);
            b.extend_from_slice(&run[part..]);
        }
    }
    (a, b)
}

/// [`split_halves`] undone: each run of `part` of `a` followed by the same
/// run of `b`.
pub(crate) fn join_halves<T: Copy>(a: &[T], b: &[T], part: usize) -> Vec<T> {
    let mut joined = Vec::with_capacity(a.len() + b.len());
    if part > 0 {
        for (x, y) in a.chunks_exact(part).zip(b.chunks_exact(part)) {
            joined.extend_from_slice(x);
            joined.extend_from_slice(y);
        }
    }
    joined
}

/// `a σ(b)` for each gate value `b` and the value `a` it gates, the float64
/// nearest the exact product: `logsigmoid`'s slope at `-b`, which is `σ(b)`,
/// times `a`.
pub(crate) fn gate_values(gate: &[f64], other: &[f64]) -> Vec<f64> {
    let negated: Vec<f64> = gate.iter().map(|&b| -b).collect();
    activation_slopes(&negated, other, Activation::LogSigmoid)
}

/// [`gate_values`] to float32, for float32 halves or an int32's exact
/// float64s: the float64 `a σ(b)`, within a few ulps of the exact product,
/// narrowed where no float32 halfway point lies near it, and the exact
/// product's float32 where one does.
pub(crate) fn gate_values_f32<T: Copy + Into<f64> + Sync>(gate: &[T], other: &[T]) -> Vec<f32> {
    let fill = |out: &mut [std::mem::MaybeUninit<f32>]| {
        crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
            for (k, slot) in part.iter_mut().enumerate() {
                let (b, a): (f64, f64) = (gate[start + k].into(), other[start + k].into());
                let decay = (-b.abs()).exp();
                let share = if b < 0.0 { decay } else { 1.0 } / (1.0 + decay);
                slot.write(crate::ops::simd::narrowed_near(a * share, || {
                    slope_f32_of(-b, a, Activation::LogSigmoid)
                }));
            }
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(gate.len(), fill) }
}

/// glu's float32 gradient in its gate, `g a σ'(b)`: `g a` exact in float64,
/// and the float64 product, within a few ulps of the exact one, narrowed as
/// [`gate_values_f32`] narrows.
pub(crate) fn gate_slopes_f32(gate: &[f32], grad: &[f32], other: &[f32]) -> Vec<f32> {
    let fill = |out: &mut [std::mem::MaybeUninit<f32>]| {
        crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
            for (k, slot) in part.iter_mut().enumerate() {
                let i = start + k;
                let b = f64::from(gate[i]);
                let ga = f64::from(grad[i]) * f64::from(other[i]);
                let decay = (-b.abs()).exp();
                let d = 1.0 + decay;
                slot.write(crate::ops::simd::narrowed_near(
                    ga * (decay / (d * d)),
                    || slope_f32_of(b, ga, Activation::Sigmoid),
                ));
            }
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(gate.len(), fill) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::tensor::{Shape, TensorData};

    type TensorOp = fn(&Tensor) -> Result<Tensor>;

    fn f64_tensor(data: Vec<f64>, requires_grad: bool) -> Tensor {
        let len = data.len();
        Tensor::new(
            Arc::new(TensorData::from_vec_f64(data, Device::cpu())),
            Shape::new(vec![len]),
            DataType::Float64,
            Device::cpu(),
            requires_grad,
        )
    }

    #[test]
    fn test_log2_and_log10_match_the_natural_log_rescaled() {
        let values = vec![0.05, 0.5, 1.0, 2.0, 8.0, 1e6];
        let t = f64_tensor(values.clone(), false);

        for (got, &v) in log2(&t)
            .unwrap()
            .data()
            .as_f64_slice()
            .unwrap()
            .iter()
            .zip(values.iter())
        {
            assert!((got - v.log2()).abs() <= 1e-12 * v.log2().abs().max(1.0));
        }
        for (got, &v) in log10(&t)
            .unwrap()
            .data()
            .as_f64_slice()
            .unwrap()
            .iter()
            .zip(values.iter())
        {
            assert!((got - v.log10()).abs() <= 1e-12 * v.log10().abs().max(1.0));
        }
    }

    #[test]
    fn test_erfc_keeps_the_tail_that_one_minus_erf_loses() {
        // Beyond about x = 6 in f64, erf(x) rounds to 1 and `1 - erf(x)` is
        // exactly zero. The dedicated routine is the difference between an
        // answer and none.
        let t = f64_tensor(vec![6.0, 10.0, 20.0], false);
        let erf_values = erf(&t).unwrap();
        let erfc_values = erfc(&t).unwrap();

        for (&e, &c) in erf_values
            .data()
            .as_f64_slice()
            .unwrap()
            .iter()
            .zip(erfc_values.data().as_f64_slice().unwrap())
        {
            assert_eq!(1.0 - e, 0.0, "1 - erf no longer cancels; revisit this");
            assert!(c > 0.0, "erfc lost the tail: {c}");
        }
    }

    #[test]
    fn test_erf_saturates_and_propagates_nan() {
        let t = f64_tensor(vec![f64::NEG_INFINITY, 0.0, f64::INFINITY, f64::NAN], false);
        let e = erf(&t).unwrap();
        let e = e.data().as_f64_slice().unwrap();
        assert_eq!(&e[..3], &[-1.0, 0.0, 1.0]);
        assert!(e[3].is_nan());

        let c = erfc(&t).unwrap();
        let c = c.data().as_f64_slice().unwrap();
        assert_eq!(&c[..3], &[2.0, 1.0, 0.0]);
        assert!(c[3].is_nan());
    }

    #[test]
    fn test_gradients_match_central_differences() {
        /// name, the op under test, a scalar reference for it, sample points
        struct Case(&'static str, TensorOp, fn(f64) -> f64, &'static [f64]);

        const LOGS: &[f64] = &[0.3, 1.0, 2.5, 4.0];
        const ERFS: &[f64] = &[-2.0, -0.5, 0.0, 1.5];
        let cases = [
            Case("log2", log2, |v: f64| v.log2(), LOGS),
            Case("log10", log10, |v: f64| v.log10(), LOGS),
            Case("erf", erf, libm::erf, ERFS),
            Case("erfc", erfc, libm::erfc, ERFS),
        ];

        for Case(name, op, reference, values) in cases {
            let t = f64_tensor(values.to_vec(), true);
            let out = op(&t).unwrap();
            let seed = f64_tensor(vec![1.0; values.len()], false);
            let grads = crate::autograd::backward_collect(&out, Some(seed)).unwrap();
            let analytic = grads[&t.id()].data().as_f64_slice().unwrap();

            let h = 1e-6;
            for (i, &v) in values.iter().enumerate() {
                let central = (reference(v + h) - reference(v - h)) / (2.0 * h);
                assert!(
                    (analytic[i] - central).abs() < 1e-7,
                    "{name} at {v}: {} != {central}",
                    analytic[i]
                );
            }
        }
    }

    #[test]
    fn test_erfc_gradient_is_the_negation_of_erf() {
        // erfc = 1 - erf, so a dropped sign is the likely bug here and a
        // tolerance-based check alone would not pin it down.
        for &x in &[-1.0f64, 0.0, 1.5] {
            let a = f64_tensor(vec![x], true);
            let ga = crate::autograd::backward_collect(&erf(&a).unwrap(), None).unwrap();
            let b = f64_tensor(vec![x], true);
            let gb = crate::autograd::backward_collect(&erfc(&b).unwrap(), None).unwrap();

            let da = ga[&a.id()].data().as_f64_slice().unwrap()[0];
            let db = gb[&b.id()].data().as_f64_slice().unwrap()[0];
            assert!((da + db).abs() < 1e-15, "{da} is not the negation of {db}");
        }

        // d/dx erf(0) = 2/sqrt(pi)
        let origin = f64_tensor(vec![0.0], true);
        let grads = crate::autograd::backward_collect(&erf(&origin).unwrap(), None).unwrap();
        let slope = grads[&origin.id()].data().as_f64_slice().unwrap()[0];
        assert!((slope - 2.0 / std::f64::consts::PI.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn test_widens_an_integer_and_still_refuses_a_mask() {
        let ints = Tensor::new(
            Arc::new(TensorData::from_vec_i64(vec![1, 2], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Int64,
            Device::cpu(),
            false,
        );
        // None of these has an integer answer, so an `i64` widens to `f64`.
        for widened in [
            log2(&ints).unwrap(),
            log10(&ints).unwrap(),
            erf(&ints).unwrap(),
            erfc(&ints).unwrap(),
        ] {
            assert_eq!(widened.dtype(), DataType::Float64);
            assert_eq!(widened.shape().dims(), &[2]);
        }

        // A boolean has no width to take, and stays refused.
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
        assert!(log2(&mask).is_err());
        assert!(erf(&mask).is_err());
    }
}
