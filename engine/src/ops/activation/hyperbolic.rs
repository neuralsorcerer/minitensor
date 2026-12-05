// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::autograd::{MaskedLogSoftmaxBackward, MaskedSoftmaxBackward};
use crate::ops::arithmetic::exact_sum::{Activation, activation_values};
use crate::ops::simd::F32Kernel;
use crate::ops::util::check_dim;
use crate::{
    autograd::with_grad_fn,
    error::{MinitensorError, Result},
    tensor::{DataType, Tensor, TensorData},
};
use libm::{erf, erfc};
use std::mem::MaybeUninit;
use std::sync::Arc;

/// Masked softmax activation function with gradient support.
/// Masked positions are filled with zeros in the output.
pub fn masked_softmax(tensor: &Tensor, mask: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    if mask.dtype() != DataType::Bool {
        return Err(MinitensorError::invalid_operation(
            "masked_softmax mask must have bool dtype",
        ));
    }

    // The values widen if they are integers, as they do for `softmax`; the
    // mask stays boolean. See `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, masked_softmax(&widened, mask, dim));
    }

    if tensor.device() != mask.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", tensor.device()),
            format!("{:?}", mask.device()),
        ));
    }

    let broadcast_shape = mask.shape().broadcast_with(tensor.shape())?;
    if &broadcast_shape != tensor.shape() {
        return Err(MinitensorError::shape_mismatch(
            mask.shape().dims().to_vec(),
            tensor.shape().dims().to_vec(),
        ));
    }

    if tensor.ndim() == 0 {
        let mut output_data =
            TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());
        let mask_value = mask
            .data()
            .as_bool_slice()
            .ok_or_else(|| {
                MinitensorError::internal_error("Failed to get bool slice from mask tensor")
            })?
            .first()
            .copied()
            .unwrap_or(false);
        match tensor.dtype() {
            DataType::Float32 => {
                let value = tensor
                    .data()
                    .as_f32_slice()
                    .and_then(|values| values.first().copied())
                    .ok_or_else(|| {
                        MinitensorError::internal_error("A 0-d tensor without its value")
                    })?;
                let output_slice = output_data.as_f32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f32 slice from output data",
                    )
                })?;
                output_slice[0] = if mask_value {
                    0.0
                } else {
                    lone_share(value, false)
                };
            }
            DataType::Float64 => {
                let value = tensor
                    .data()
                    .as_f64_slice()
                    .and_then(|values| values.first().copied())
                    .ok_or_else(|| {
                        MinitensorError::internal_error("A 0-d tensor without its value")
                    })?;
                let output_slice = output_data.as_f64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f64 slice from output data",
                    )
                })?;
                output_slice[0] = if mask_value {
                    0.0
                } else {
                    lone_share(value, false)
                };
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "masked_softmax only supported for floating point tensors",
                ));
            }
        }

        let output = Tensor::new(
            Arc::new(output_data),
            tensor.shape().clone(),
            tensor.dtype(),
            tensor.device(),
            tensor.requires_grad(),
        );

        if output.requires_grad() {
            let grad_fn = Arc::new(MaskedSoftmaxBackward {
                input_id: tensor.id(),
                input: tensor.detach(),
                mask: mask.detach(),
                dim: 0,
            });

            return with_grad_fn(output, grad_fn);
        }

        return Ok(output);
    }

    let dim = dim.unwrap_or(tensor.ndim() - 1);

    check_dim(dim, tensor.ndim())?;

    let mut output_data =
        TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());

    match tensor.dtype() {
        DataType::Float32 | DataType::Float64 => {
            softmax_into(tensor, Some(mask), &mut output_data, dim, false)?
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "masked_softmax only supported for floating point tensors",
            ));
        }
    }

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(MaskedSoftmaxBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
            mask: mask.detach(),
            dim,
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Masked log-softmax activation function with gradient support.
/// Masked positions are filled with -inf in the output.
pub fn masked_log_softmax(tensor: &Tensor, mask: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    if mask.dtype() != DataType::Bool {
        return Err(MinitensorError::invalid_operation(
            "masked_log_softmax mask must have bool dtype",
        ));
    }

    // The values widen if they are integers, as they do for `softmax`; the
    // mask stays boolean. See `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, masked_log_softmax(&widened, mask, dim));
    }

    if tensor.device() != mask.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", tensor.device()),
            format!("{:?}", mask.device()),
        ));
    }

    let broadcast_shape = mask.shape().broadcast_with(tensor.shape())?;
    if &broadcast_shape != tensor.shape() {
        return Err(MinitensorError::shape_mismatch(
            mask.shape().dims().to_vec(),
            tensor.shape().dims().to_vec(),
        ));
    }

    if tensor.ndim() == 0 {
        let mut output_data =
            TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());
        let mask_value = mask
            .data()
            .as_bool_slice()
            .ok_or_else(|| {
                MinitensorError::internal_error("Failed to get bool slice from mask tensor")
            })?
            .first()
            .copied()
            .unwrap_or(false);
        match tensor.dtype() {
            DataType::Float32 => {
                let value = tensor
                    .data()
                    .as_f32_slice()
                    .and_then(|values| values.first().copied())
                    .ok_or_else(|| {
                        MinitensorError::internal_error("A 0-d tensor without its value")
                    })?;
                let output_slice = output_data.as_f32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f32 slice from output data",
                    )
                })?;
                output_slice[0] = if mask_value {
                    f32::NEG_INFINITY
                } else {
                    lone_share(value, true)
                };
            }
            DataType::Float64 => {
                let value = tensor
                    .data()
                    .as_f64_slice()
                    .and_then(|values| values.first().copied())
                    .ok_or_else(|| {
                        MinitensorError::internal_error("A 0-d tensor without its value")
                    })?;
                let output_slice = output_data.as_f64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f64 slice from output data",
                    )
                })?;
                output_slice[0] = if mask_value {
                    f64::NEG_INFINITY
                } else {
                    lone_share(value, true)
                };
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "masked_log_softmax only supported for floating point tensors",
                ));
            }
        }

        let output = Tensor::new(
            Arc::new(output_data),
            tensor.shape().clone(),
            tensor.dtype(),
            tensor.device(),
            tensor.requires_grad(),
        );

        if output.requires_grad() {
            let grad_fn = Arc::new(MaskedLogSoftmaxBackward {
                input_id: tensor.id(),
                input: tensor.detach(),
                mask: mask.detach(),
                dim: 0,
            });

            return with_grad_fn(output, grad_fn);
        }

        return Ok(output);
    }

    let dim = dim.unwrap_or(tensor.ndim() - 1);

    check_dim(dim, tensor.ndim())?;

    let mut output_data =
        TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());

    match tensor.dtype() {
        DataType::Float32 | DataType::Float64 => {
            softmax_into(tensor, Some(mask), &mut output_data, dim, true)?
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "masked_log_softmax only supported for floating point tensors",
            ));
        }
    }

    let output = Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        tensor.requires_grad(),
    );

    if output.requires_grad() {
        let grad_fn = Arc::new(MaskedLogSoftmaxBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
            mask: mask.detach(),
            dim,
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

// Helper functions for type-specific operations

/// Generates a float unary elementwise kernel: fetch the input slice for the
/// dtype and map `$f` element-wise into a fresh, fully-initialized buffer (no
/// zeroing pass; see `ops::map`). Only the mapping closure differs per
/// op.
///
/// A trailing `offer Op` first offers the whole input to the installed
/// provider as [`Ufunc::Op`](crate::ops::provider::Ufunc), and maps `$f` only
/// if it declines -- see `ops::provider` for which ones it takes and why.
macro_rules! float_unary_kernel {
    ($name:ident, $accessor:ident, $ty:ty, $dtype:ident, $tyname:literal, $f:expr
     $(, offer $op:ident)?) => {
        pub(crate) fn $name(tensor: &Tensor) -> Result<TensorData> {
            let input_data = tensor.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from input tensor"
                ))
            })?;
            let offered: Option<Vec<$ty>> = None;
            $(let offered = offered.or_else(|| {
                crate::ops::provider::offer_unary_f64(
                    crate::ops::provider::Ufunc::$op,
                    input_data,
                )
            });)?
            Ok(TensorData::from_vec::<$ty>(
                offered.unwrap_or_else(|| {
                    unary_map_threshold(input_data, EXPENSIVE_PAR_THRESHOLD, $f)
                }),
                DataType::$dtype,
                tensor.device(),
            ))
        }
    };
}

/// Same as [`float_unary_kernel!`] but for activations that take extra runtime
/// parameters (e.g. `alpha`, `beta`). The generated function exposes the
/// parameters after `output_data`, and the mapping closure captures them from
/// scope. Only usable when a single closure covers the whole tensor — kernels
/// that select between closures once (like `gelu`'s `approximate` branch) must
/// stay hand-written so the branch is not pushed into the per-element loop.
macro_rules! float_unary_kernel_param {
    ($name:ident, $accessor:ident, $ty:ty, $dtype:ident, $tyname:literal,
     ($($pname:ident : $pty:ty),* $(,)?), $f:expr) => {
        pub(crate) fn $name(
            tensor: &Tensor,
            $($pname: $pty),*
        ) -> Result<TensorData> {
            let input_data = tensor.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from input tensor"
                ))
            })?;
            Ok(TensorData::from_vec::<$ty>(
                unary_map_threshold(input_data, EXPENSIVE_PAR_THRESHOLD, $f),
                DataType::$dtype,
                tensor.device(),
            ))
        }
    };
}

/// A float32 tensor mapped through vectorized [`F32Kernel`] methods into fresh
/// storage, split across the pool above [`VECTOR_F32_PAR_THRESHOLD`].
///
/// # Safety
///
/// `op` must initialize every element of the output block it is handed. A
/// closure that is a call to one `F32Kernel` method does: each asserts that
/// its input and output blocks agree in length and writes the output in full.
pub(crate) unsafe fn map_f32_kernel(
    tensor: &Tensor,
    op: impl Fn(F32Kernel, &[f32], &mut [MaybeUninit<f32>]) + Send + Sync,
) -> Result<TensorData> {
    let input = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;
    let kernel = F32Kernel::select();
    // SAFETY: forwarded to the caller by this function's contract.
    let out = unsafe {
        unary_map_blocks_threshold(input, VECTOR_F32_PAR_THRESHOLD, |src, dst| {
            op(kernel, src, dst)
        })
    };
    Ok(TensorData::from_vec::<f32>(
        out,
        DataType::Float32,
        tensor.device(),
    ))
}

/// A float32 op that is exactly one [`F32Kernel`] method over the whole
/// tensor. The body can only be that call, which is what discharges
/// [`map_f32_kernel`]'s contract once here rather than at every op.
macro_rules! vector_f32 {
    ($(#[$meta:meta])* $name:ident, $method:ident $(, $arg:expr)*) => {
        $(#[$meta])*
        pub(crate) fn $name(tensor: &Tensor) -> Result<TensorData> {
            // SAFETY: one `F32Kernel` method call; see `map_f32_kernel`.
            unsafe {
                map_f32_kernel(tensor, |kernel, src, dst| kernel.$method(src, dst $(, $arg)*))
            }
        }
    };
}

// Every float32 routine in this file runs through `ops::simd::transcendental`,
// which computes in float64 and rounds once: the accuracy promoting to float64
// used to buy, at several times the speed, and in most cases bit-identical to
// the correctly rounded result on all 2^32 inputs (the module docs there list
// which, and by how much the scalar routines they replaced missed). Float64
// has nothing wider to promote to, so its routines stay scalar, each written
// against the ranges where the textbook identity loses digits.

float_unary_kernel!(exp_f64, as_f64_slice, f64, Float64, "f64", f64::exp);

vector_f32!(
    /// Vectorized; bit-identical to `(x as f64).exp() as f32` on all 2^32 inputs.
    exp_f32,
    exp
);

vector_f32!(
    /// Vectorized. Bit-identical to `(x as f64).ln() as f32` on all 2^32 float32
    /// inputs, where the `f32::ln` it replaces misrounds 416,909 of them.
    log_f32,
    log
);

float_unary_kernel!(log_f64, as_f64_slice, f64, Float64, "f64", f64::ln);

vector_f32!(
    /// Vectorized. The kernel handles `x <= -1` itself: `1 + x` is zero or
    /// negative there and `log_core` maps those to -inf and NaN.
    log1p_f32,
    log1p
);

float_unary_kernel!(log1p_f64, as_f64_slice, f64, Float64, "f64", |val: f64| {
    if val == -1.0 {
        f64::NEG_INFINITY
    } else if val < -1.0 {
        f64::NAN
    } else {
        val.ln_1p()
    }
}, offer Log1p);

vector_f32!(
    /// Vectorized. The real cube root as `exp(log|x| / 3)` with the sign put
    /// back -- see `ops::special::cbrt`.
    cbrt_f32,
    cbrt
);

vector_f32!(
    /// Vectorized. `2^x` as `exp(x * ln 2)` with the product formed in float64 --
    /// see `ops::special::exp2` for why that is the accurate spelling and not the
    /// naive one.
    exp2_f32,
    exp_scaled,
    std::f64::consts::LN_2
);

vector_f32!(
    /// Vectorized, through the same `log` kernel scaled by `1/ln(base)` before its
    /// single rounding. `log2f` and `log10f` are scalar, which left them 2-5x
    /// slower in float32 than the natural `log` beside them.
    log2_f32,
    log_scaled,
    std::f64::consts::LOG2_E
);

float_unary_kernel!(log2_f64, as_f64_slice, f64, Float64, "f64", f64::log2, offer Log2);

vector_f32!(
    /// `log` scaled by `1/ln 10`; see `log2_f32`.
    log10_f32,
    log_scaled,
    std::f64::consts::LOG10_E
);

float_unary_kernel!(log10_f64, as_f64_slice, f64, Float64, "f64", f64::log10, offer Log10);

vector_f32!(
    /// Vectorized -- see `ops::simd::transcendental`. Replaces `libm::erff`, which
    /// it beats on both counts: 9.1x faster, and 68 of the 2^32 float32 inputs
    /// misrounded by one ulp against `erff`'s 127.6 million.
    erf_f32,
    erf
);

float_unary_kernel!(erf_f64, as_f64_slice, f64, Float64, "f64", erf);

// erfc is not `1 - erf(x)`: for large x that subtraction cancels away every
// significant digit. The vectorized kernel does not form that subtraction --
// above |x| = 2 it reads the erfc branch of `erf_parts` directly -- so it keeps
// them for the same reason libm's dedicated routine does.
vector_f32!(erfc_f32, erfc);

float_unary_kernel!(erfc_f64, as_f64_slice, f64, Float64, "f64", erfc);

vector_f32!(
    /// Vectorized; bit-identical to the `expm1_promoted_f32` it replaces.
    expm1_f32,
    expm1
);

float_unary_kernel!(expm1_f64, as_f64_slice, f64, Float64, "f64", f64::exp_m1, offer Expm1);

vector_f32!(
    /// Vectorized; bit-identical to `(x as f64).sin() as f32` on all 2^32 inputs.
    sin_f32,
    sin
);

float_unary_kernel!(sin_f64, as_f64_slice, f64, Float64, "f64", f64::sin);

vector_f32!(
    /// Vectorized; bit-identical to `(x as f64).cos() as f32` on all 2^32 inputs.
    cos_f32,
    cos
);

float_unary_kernel!(cos_f64, as_f64_slice, f64, Float64, "f64", f64::cos);

vector_f32!(
    /// Vectorized; bit-identical to `(x as f64).tan() as f32` on all 2^32 inputs.
    /// Shares the reduction with `sin` and `cos`, so it costs a division more.
    tan_f32,
    tan
);

float_unary_kernel!(tan_f64, as_f64_slice, f64, Float64, "f64", f64::tan);

vector_f32!(
    /// Vectorized, sharing its reduction with `acos_f32`.
    asin_f32,
    asin
);

float_unary_kernel!(asin_f64, as_f64_slice, f64, Float64, "f64", f64::asin);

vector_f32!(
    /// Vectorized. Taken from `asin`'s reduction rather than as `pi/2 - asin(x)`,
    /// which cancels near `x = 1`.
    acos_f32,
    acos
);

float_unary_kernel!(acos_f64, as_f64_slice, f64, Float64, "f64", f64::acos);

vector_f32!(
    /// Vectorized. `f32::atan` is a `libm` call, so the scalar loop it replaces
    /// was the one arc function left running a lane at a time.
    atan_f32,
    atan
);

float_unary_kernel!(atan_f64, as_f64_slice, f64, Float64, "f64", f64::atan);

#[cfg(test)]
mod atanh_tests {
    use super::atanh_stable;

    /// Values from a 40-digit evaluation at the doubles listed, chosen to sit
    /// either side of the split at a half and to reach both tails.
    #[test]
    fn atanh_matches_a_high_precision_reference() {
        const CASES: [(f64, f64); 12] = [
            (1e-300, 1e-300),
            (1e-08, 1e-08),
            (0.25, 0.25541281188299536),
            (0.4999999, 0.5493060110007304),
            (0.5, 0.5493061443340549),
            (0.5000001, 0.549306277667397),
            (0.75, 0.9729550745276566),
            (0.9, 1.4722194895832204),
            (0.999, 3.8002011672501994),
            (0.99999, 6.1030338227611125),
            // `atanh(3/5)` is `ln 2` exactly: half the log of (8/5)/(2/5).
            (-0.6, -std::f64::consts::LN_2),
            (-0.95, -1.8317808230648227),
        ];
        for (x, want) in CASES {
            let got = atanh_stable(x);
            let relative = ((got - want) / want).abs();
            assert!(
                relative < 4e-16,
                "atanh({x}) = {got}, wanted {want} (relative {relative:e})"
            );
        }
    }

    /// The ends of the domain and past them, which the split has to answer
    /// before it divides by `1 - |x|`.
    #[test]
    fn atanh_answers_at_the_ends_of_its_domain() {
        assert_eq!(atanh_stable(1.0), f64::INFINITY);
        assert_eq!(atanh_stable(-1.0), f64::NEG_INFINITY);
        assert!(atanh_stable(1.0000001).is_nan());
        assert!(atanh_stable(-1.0000001).is_nan());
        assert!(atanh_stable(f64::NAN).is_nan());
        assert!(atanh_stable(f64::INFINITY).is_nan());
        // Signed zero survives, which the sign-at-the-end form is there for.
        assert_eq!(atanh_stable(0.0), 0.0);
        assert!(atanh_stable(-0.0).is_sign_negative());
        assert_eq!(atanh_stable(-0.0), 0.0);
    }

    /// Odd on both sides of the split, which a sign applied inside the branch
    /// rather than at the end would break.
    #[test]
    fn atanh_stays_odd_across_the_split() {
        for i in 1..1000 {
            let x = i as f64 * 1e-3;
            assert_eq!(
                atanh_stable(x).to_bits(),
                (-atanh_stable(-x)).to_bits(),
                "at {x}"
            );
        }
    }
}

vector_f32!(
    /// Vectorized; bit-identical to the `sinh_promoted_f32` it replaces.
    sinh_f32,
    sinh
);

float_unary_kernel!(sinh_f64, as_f64_slice, f64, Float64, "f64", f64::sinh, offer Sinh);

vector_f32!(
    /// Vectorized. Unlike its neighbours this replaces glibc's `coshf` rather
    /// than a promoted scalar, so it is an accuracy gain as well: see the module
    /// docs in `ops::simd::transcendental`.
    cosh_f32,
    cosh
);

float_unary_kernel!(cosh_f64, as_f64_slice, f64, Float64, "f64", f64::cosh, offer Cosh);

/// Above this the `x^2` in the exact form would overflow long before it
/// mattered: `asinh(a) - ln(2a)` is under `1/(4a^2)`, which at `2^28` is 3e-18
/// against a result near 20 -- two orders of magnitude below the float64
/// rounding already applied. Both float64 routines below switch here.
const INVERSE_HYPERBOLIC_LARGE: f64 = 268_435_456.0; // 2^28

/// Where float64 `acosh` stops being able to use the plain logarithm, measured
/// rather than derived -- see the arm that reads it. Exactly representable, so
/// the comparison has no rounding of its own.
const ACOSH_SHIFTED_BELOW: f64 = 1.125;

vector_f32!(
    /// Vectorized, and a correctness fix. See `ops::simd::transcendental`.
    asinh_f32,
    asinh
);

// `f64::asinh` forms `2x`, which is infinity for every `x > f64::MAX/2`, so it
// answers infinity where `asinh(f64::MAX)` is 710.5. Float64 has nothing wider
// to promote to, so the repair is the identity rather than the width, in the
// three ranges each identity is the accurate one.
//
// Odd, so only the magnitude is evaluated and the sign is restored at the
// end -- which is also what keeps `asinh(-0.0)` at `-0.0`. A NaN fails every
// comparison and reaches the last arm, where it stays a NaN.
float_unary_kernel!(asinh_f64, as_f64_slice, f64, Float64, "f64", |x: f64| {
    let a = x.abs();
    let y = if a > INVERSE_HYPERBOLIC_LARGE {
        // `asinh(a) - ln(2a)` is already below the rounding here.
        a.ln() + std::f64::consts::LN_2
    } else if a > 2.0 {
        // `ln(2a + 1/(a + sqrt(a^2+1)))`: the reciprocal is what `ln(2a)`
        // leaves out, and forming it this way never subtracts two close
        // numbers.
        (2.0 * a + 1.0 / (a + (a * a + 1.0).sqrt())).ln()
    } else {
        // `a + a^2/(1 + sqrt(1 + a^2))` is `a + sqrt(1 + a^2) - 1` without the
        // cancelling `- 1`, so it goes to zero with `a` and `ln_1p` is accurate
        // exactly there -- which `ln` is not, since `1 + a` rounds to 1 for
        // every `a` below the float64 epsilon and would answer zero.
        (a + a * a / (1.0 + (1.0 + a * a).sqrt())).ln_1p()
    };
    y.copysign(x)
}, offer Asinh);

vector_f32!(
    /// Vectorized, and a correctness fix. See `ops::simd::transcendental`.
    acosh_f32,
    acosh
);

// `f64::acosh` overflows the same way and at the same place. The domain is
// `[1, inf)` and the last arm is what enforces it: below `-2^26` the `- 1` is
// lost to rounding, `sqrt(x^2 - 1)` comes back as exactly `|x|`, and `x + |x|`
// is zero, which a logarithm reads as a legitimate argument. A NaN fails both
// comparisons and lands there too.
//
// Written around `t = x - 1` rather than around `x`. `acosh(1 + t)` is about
// `sqrt(2t)`, so for a small `t` the answer is enormously larger than the
// perturbation that produced it -- `x + sqrt(x^2 - 1)` is then `1 + sqrt(2t)`,
// and adding `sqrt(2t)` to one discards half the digits of the result before
// the logarithm ever sees it. Measured at `x = 1 + 2.2e-16`: 4e-9 relative,
// against 1e-16 for the form below. `t + sqrt(t(t+2))` goes to zero with `t`
// instead, and `ln_1p` is accurate exactly there.
//
// The float32 kernel can use the plain logarithm because it promotes: a
// float32 `x` next to one perturbs the float64 argument in its twelfth digit,
// and only seven survive the narrowing anyway. Float64 has nowhere to promote
// to, so it needs the identity instead.
float_unary_kernel!(acosh_f64, as_f64_slice, f64, Float64, "f64", |x: f64| {
    if x > INVERSE_HYPERBOLIC_LARGE {
        x.ln() + std::f64::consts::LN_2
    } else if x >= ACOSH_SHIFTED_BELOW {
        // Away from the edge nothing cancels and the plain `ln` is both
        // accurate and the cheap one -- `ln_1p` costs twice as much (9.9ms
        // against 19.7 over a million float64), so it is worth spending only
        // where it buys something. Measured against an 80-bit reference, the
        // two forms are within one ulp of each other above 1.125 and the plain
        // one falls apart below: 2.7 ulp against 1.6 just above, 4.8 against
        // 2.1 at 1.01, 3888 against 2.6 within a thousandth of the edge.
        (x + ((x - 1.0) * (x + 1.0)).sqrt()).ln()
    } else if x >= 1.0 {
        // `t(t+2)` is `(x-1)(x+1)` shifted; `x - 1` is exact near one by
        // Sterbenz, so `t` carries the whole perturbation.
        let t = x - 1.0;
        (t + (t * (t + 2.0)).sqrt()).ln_1p()
    } else {
        f64::NAN
    }
}, offer Acosh);

/// `atanh(x)`, split at a half so one logarithm serves both sides.
///
/// `0.5 * ln((1 + x) / (1 - x))` is the definition and the worst way to
/// evaluate it near zero: the ratio is near one and the logarithm keeps almost
/// nothing of the answer -- 1.1e-10 measured against a 40-digit reference,
/// where `libm`'s own routine manages 2.7e-15 and this 3.6e-16.
///
/// Below a half the argument goes to `log1p`, which is accurate about one
/// where `ln` is not; above it the ratio is far enough from one that the plain
/// logarithm is the better of the two. Writing it as the difference of two
/// `log1p`s needs no split at all and is a shade more accurate again, but it
/// is two logarithms rather than one and measured three times slower for it.
fn atanh_stable(x: f64) -> f64 {
    // Both branches take the magnitude and the sign goes on once at the end.
    // Written on `x` itself the two sides round differently -- `1 - x` against
    // `1 + x` -- and the function stops being exactly odd, which it is.
    let magnitude = x.abs();
    let value = if magnitude < 0.5 {
        // `2m/(1-m)` rather than `m/(1-m)` doubled: the halving outside cancels
        // against it and leaves `log1p` a single rounding of its argument.
        0.5 * (2.0 * magnitude / (1.0 - magnitude)).ln_1p()
    } else {
        0.5 * ((1.0 + magnitude) / (1.0 - magnitude)).ln()
    };
    // `copysign` and not a test on the sign, so `-0.0` comes back as `-0.0`.
    value.copysign(x)
}

vector_f32!(
    /// Vectorized, and correctly rounded like the float64 scalar it replaces.
    atanh_f32,
    atanh
);

float_unary_kernel!(atanh_f64, as_f64_slice, f64, Float64, "f64", atanh_stable, offer Atanh);

/// Vectorized. `log1p(exp(beta*x))/beta`, with the linear tail above
/// `threshold` selected per block rather than per element.
pub(crate) fn softplus_f32(tensor: &Tensor, beta: f32, threshold: f32) -> Result<TensorData> {
    let (beta, threshold) = (beta as f64, threshold as f64);
    // SAFETY: one `F32Kernel` method call; see `map_f32_kernel`.
    unsafe {
        map_f32_kernel(tensor, |kernel, src, dst| {
            kernel.softplus(src, dst, beta, threshold)
        })
    }
}

float_unary_kernel_param!(
    softplus_f64,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    (beta: f64, threshold: f64),
    |val: f64| {
        let scaled = beta * val;
        if scaled > threshold {
            val
        } else {
            // `max(v, 0) + log1p(exp(-|v|))`, whose exponential cannot
            // overflow; as `log1p(exp(v))` it was infinite past 709.
            let rising = if scaled > 0.0 { scaled } else { 0.0 };
            let decay = (-scaled.abs()).exp();
            let soft = rising + decay.ln_1p();
            // The rounding of `beta * x`, which the exponential turns into
            // `|beta * x|` ulps of the tail -- 29 at `beta = 0.7` -- taken
            // back out through softplus's slope, the logistic. Zero for a
            // `beta` of one, or of any power of two.
            let rounding = if scaled.abs() < 1e300 {
                crate::ops::simd::product_error::<false>(beta, val, scaled)
            } else {
                0.0
            };
            let slope = if scaled > 0.0 {
                1.0 / (1.0 + decay)
            } else {
                decay / (1.0 + decay)
            };
            (soft + rounding * slope) / beta
        }
    }
);

pub(crate) fn gelu_f32(tensor: &Tensor, approximate: bool) -> Result<TensorData> {
    // Both variants are vectorized (`ops::simd::transcendental`); the
    // `approximate` branch is selected once per block, not per element. Each
    // keeps the whole expression in float64 rather than rounding its
    // `erf`/`tanh` to float32 first, so both are more accurate than the scalar
    // `erff`/`tanhf` they replace as well as several times faster.
    // SAFETY: each arm is one `F32Kernel` method call; see `map_f32_kernel`.
    unsafe {
        map_f32_kernel(tensor, |kernel, src, dst| {
            if approximate {
                kernel.gelu_tanh(src, dst)
            } else {
                kernel.gelu_erf(src, dst)
            }
        })
    }
}

pub(crate) fn gelu_f64(tensor: &Tensor, approximate: bool) -> Result<TensorData> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // The `approximate` branch is selected once, outside the element loop.
    //
    // Both are written cancellation-free, as the float32 kernels are: GELU is
    // `x` times a factor that decays to zero as `x -> -inf`, and forming that
    // factor as `1 + erf` or `1 + tanh` destroys it just where `x` is largest.
    // `1 + erf(v)` is `erfc(-v)`, and `0.5*(1 + tanh(v))` is the logistic
    // `1/(1 + exp(-2v))`; both are exact expressions, not approximations.
    //
    // Both factors also take back the rounding of their own argument, which
    // the exponential in each turns into a relative error growing with `x^2`:
    // 1250 ulps at `x = -36` in the `erf` form, 294 at `-20` in the tanh one.
    // See `ops::gaussian`.
    let out = if approximate {
        unary_map_threshold(input_data, EXPENSIVE_PAR_THRESHOLD, |x: f64| {
            // At `-inf` the quotient is `-inf / inf`; the limit is 0.
            if x == f64::NEG_INFINITY {
                return -0.0;
            }
            // Where `tanh_cdf(x)` leaves float64's normal range; `u` is below
            // -350 only below -20.
            if x < -20.0
                && let Some((y, _)) = crate::ops::gaussian::gelu_tanh_far(x)
            {
                return y;
            }
            x * crate::ops::gaussian::tanh_cdf(x)
        })
    } else {
        unary_map_threshold(input_data, EXPENSIVE_PAR_THRESHOLD, |x: f64| {
            // At `-inf` the product is `-inf * 0`; the limit is 0.
            if x == f64::NEG_INFINITY {
                return -0.0;
            }
            // Where `Phi(x)` leaves float64's normal range.
            if x < crate::ops::gaussian::GELU_ERF_FAR {
                return crate::ops::gaussian::gelu_erf_far(x).0;
            }
            x * crate::ops::gaussian::standard_normal_cdf(x)
        })
    };
    Ok(TensorData::from_vec(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

/// `positive_scale * x` above zero and `negative_scale * expm1(x)` below,
/// through one vectorized kernel that forms both in float64 and narrows once.
///
/// Built on `expm1` rather than `exp(x) - 1`: near zero the subtraction
/// cancels every digit, and `elu(-1e-8)` in float32 came out as exactly 0.
/// The scalar `exp_m1` that fixes that is three times the cost of the
/// vectorized one.
fn scaled_expm1_unit_f32(
    tensor: &Tensor,
    positive_scale: f64,
    negative_scale: f64,
) -> Result<TensorData> {
    // Scaled in float64 before the one narrowing: scaling an `expm1` already
    // rounded to float32 rounded twice, and `selu` was an ulp out for an
    // eighth of its inputs.
    // SAFETY: the kernel writes every element of `dst`; see `map_f32_kernel`.
    unsafe {
        map_f32_kernel(tensor, |kernel, src, dst| {
            kernel.scaled_expm1(src, dst, positive_scale, negative_scale)
        })
    }
}

pub(crate) fn elu_f32(tensor: &Tensor, alpha: f64) -> Result<TensorData> {
    scaled_expm1_unit_f32(tensor, 1.0, alpha)
}

float_unary_kernel_param!(
    elu_f64,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    (alpha: f64),
    |x: f64| {
        // `exp_m1`, not `exp() - 1`: near zero the subtraction cancels every
        // digit, and `elu(-1e-8)` in float32 came out as exactly 0.
        if x > 0.0 { x } else { alpha * x.exp_m1() }
    }
);

pub(crate) fn selu_f32(tensor: &Tensor) -> Result<TensorData> {
    const ALPHA: f64 = 1.673_263_242_354_377_2;
    const SCALE: f64 = 1.050_700_987_355_480_5;
    scaled_expm1_unit_f32(tensor, SCALE, SCALE * ALPHA)
}

float_unary_kernel!(selu_f64, as_f64_slice, f64, Float64, "f64", |x: f64| {
    const ALPHA: f64 = 1.673_263_242_354_377_2;
    const SCALE: f64 = 1.050_700_987_355_480_5;
    if x > 0.0 {
        SCALE * x
    } else {
        // `exp_m1`, as for `elu`.
        SCALE * ALPHA * x.exp_m1()
    }
});

vector_f32!(
    /// Vectorized. Also fixes the negative tail: the scalar form was
    /// `x / (1 + exp(-x))`, and `exp(-x)` overflows float32 below about x = -89, so
    /// `silu(-100)` returned -0 where -3.72e-42 is representable.
    silu_f32,
    silu
);

vector_f32!(
    /// Vectorized, and evaluated in float64: the float32 ratio this replaces
    /// had an `exp(x)` gone subnormal below -87, and left the tail a quarter
    /// low by -103 and zero by -104.
    mish_f32,
    mish
);

/// `x σ(x)` in float64, each value the float nearest the exact one -- out to
/// the subnormals, and a negative zero at `-inf`, the limit; see
/// [`activation_values`].
pub(crate) fn silu_f64(tensor: &Tensor) -> Result<TensorData> {
    let input = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;
    Ok(TensorData::from_vec::<f64>(
        activation_values(input, Activation::Silu),
        DataType::Float64,
        tensor.device(),
    ))
}

float_unary_kernel!(softsign_f32, as_f32_slice, f32, Float32, "f32", |x: f32| {
    // `inf / inf` at either end; the limits are -1 and 1.
    if x.is_infinite() {
        return x.signum();
    }
    // In float64 and rounded once: in float32 the sum and the quotient each
    // rounded, and the answer was an ulp and a third out.
    let x = f64::from(x);
    (x / (1.0 + x.abs())) as f32
});

float_unary_kernel!(softsign_f64, as_f64_slice, f64, Float64, "f64", |x: f64| {
    // `inf / inf` at either end; the limits are -1 and 1. A zero is itself.
    if x.is_infinite() {
        return x.signum();
    }
    if x == 0.0 || x.is_nan() {
        return x;
    }
    softsign_quotient(x)
});

/// The float64 nearest `x / (1 + |x|)`, for a finite `x` that is not zero:
/// the denominator a two-sum's pair, settled by a bound, and the exact
/// quotient where it cannot say. In float64 the sum and the quotient each
/// rounded.
#[inline(never)]
fn softsign_quotient(x: f64) -> f64 {
    use crate::ops::arithmetic::exact_sum::{
        Carried, Product, ratio_of_products_once, ratio_settled,
    };
    let denominator = crate::ops::arithmetic::rounded_once::two_sum(1.0, x.abs());
    ratio_settled::<f64, false>(Carried::of(x, 0.0, 0.0), denominator).unwrap_or_else(|| {
        let term = |value: f64| Product::new([(value, 0.0), (1.0, 0.0), (1.0, 0.0)], false);
        ratio_of_products_once(&[term(x)], &[term(1.0), term(x.abs())])
    })
}
