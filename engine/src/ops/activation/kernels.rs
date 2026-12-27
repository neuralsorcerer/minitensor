// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The values of the elementwise functions: a kernel for each function and
//! dtype, from a tensor to the data of the result. The operations, which choose
//! among them and record the gradients, are in `elementwise`, `rectifiers` and
//! `units`, and those of the special functions in [`crate::ops::special`].

use super::*;
use crate::ops::arithmetic::exact_sum::{
    Activation, Carried, Output, Product, SELU_ALPHA, SELU_SCALE, activation_values,
    ratio_of_products_once, ratio_settled,
};
use crate::ops::arithmetic::extended::Pair;
use crate::ops::arithmetic::rounded_once::two_sum;
use crate::ops::simd::F32Kernel;
use crate::{
    error::{MinitensorError, Result},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::mem::MaybeUninit;

// Helper functions for type-specific operations

/// Generates a float unary elementwise kernel: fetch the input slice for the
/// dtype and map `$f` element-wise into a fresh, fully-initialized buffer (no
/// zeroing pass; see `ops::map`). Only the mapping closure differs per
/// op.
macro_rules! float_unary_kernel {
    ($name:ident, $accessor:ident, $ty:ty, $dtype:ident, $tyname:literal, $f:expr) => {
        pub(crate) fn $name(tensor: &Tensor) -> Result<TensorData> {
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
// which computes in float64 and narrows once, at several times the speed of
// promoting to float64; most are the float32 nearest the exact value on all
// 2^32 inputs, settling exactly the few whose float64 lies beside a float32
// halfway point (the module docs there list which, and by how much the scalar
// routines they replaced missed). Float64 has nothing wider to promote to: the
// exponentials, logarithms and hyperbolics here take pairs of floats and whole
// numbers instead, each value the float64 nearest the exact one, and the rest
// stay scalar, written against the ranges where the textbook identity loses
// digits.

/// `e^x` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn exp_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Exp)
}

vector_f32!(
    /// Vectorized; the float32 nearest `e^x` for every input.
    exp_f32,
    exp
);

vector_f32!(
    /// Vectorized; the float32 nearest `log(x)` for every input, where the
    /// `f32::ln` it replaces misrounds 416,909 of the 2^32.
    log_f32,
    log
);

/// `log(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn log_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Ln)
}

vector_f32!(
    /// Vectorized. The kernel handles `x <= -1` itself: `1 + x` is zero or
    /// negative there and `log_core` maps those to -inf and NaN.
    log1p_f32,
    log1p
);

/// `log(1 + x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn log1p_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Ln1p)
}

vector_f32!(
    /// Vectorized. The real cube root from a guess off the bits and two
    /// Halley steps in float64, with the sign put back -- see
    /// `ops::special::cbrt`; the float32 nearest the exact value on all 2^32
    /// inputs.
    cbrt_f32,
    cbrt
);

vector_f32!(
    /// Vectorized. `2^x` as `exp(x * ln 2)` with the product formed in float64 --
    /// see `ops::special::exp2` for why that is the accurate spelling and not the
    /// naive one -- and each value the float32 nearest the exact power.
    exp2_f32,
    exp2
);

vector_f32!(
    /// Vectorized, through the same `log` kernel scaled by `1/ln(base)` before its
    /// single rounding. `log2f` and `log10f` are scalar, which left them 2-5x
    /// slower in float32 than the natural `log` beside them.
    log2_f32,
    log_scaled,
    std::f64::consts::LOG2_E
);

/// `log2(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn log2_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Log2)
}

vector_f32!(
    /// `log` scaled by `1/ln 10`; see `log2_f32`.
    log10_f32,
    log_scaled,
    std::f64::consts::LOG10_E
);

/// `log10(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn log10_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Log10)
}

vector_f32!(
    /// Vectorized -- see `ops::simd::transcendental`. Replaces `libm::erff`, which
    /// it beats on both counts: 9.1x faster, and each value the float32 nearest
    /// the exact one, where `erff` misrounds 127.6 million of the 2^32.
    erf_f32,
    erf
);

/// `erf(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn erf_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Erf)
}

// erfc is not `1 - erf(x)`: for large x that subtraction cancels away every
// significant digit. The vectorized kernel does not form that subtraction --
// above |x| = 2 it reads the erfc branch of `erf_parts` directly -- and each
// value is the float32 nearest the exact one.
vector_f32!(erfc_f32, erfc);

/// `erfc(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn erfc_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Erfc)
}

vector_f32!(
    /// Vectorized; the float32 nearest `e^x - 1` for every input.
    expm1_f32,
    expm1
);

/// `e^x - 1` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn expm1_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Expm1)
}

vector_f32!(
    /// Vectorized; the float32 nearest the exact value on all 2^32 inputs.
    sin_f32,
    sin
);

/// `sin(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn sin_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Sin)
}

vector_f32!(
    /// Vectorized; the float32 nearest the exact value on all 2^32 inputs.
    cos_f32,
    cos
);

/// `cos(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn cos_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Cos)
}

vector_f32!(
    /// Vectorized; the float32 nearest the exact value on all 2^32 inputs.
    /// Shares the reduction with `sin` and `cos`, so it costs a division more.
    tan_f32,
    tan
);

/// `tan(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn tan_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Tan)
}

vector_f32!(
    /// Vectorized, sharing its reduction with `acos_f32`; the float32 nearest
    /// the exact value on all 2^32 inputs.
    asin_f32,
    asin
);

/// `asin(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn asin_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Asin)
}

vector_f32!(
    /// Vectorized. Taken from `asin`'s reduction rather than as `pi/2 - asin(x)`,
    /// which cancels near `x = 1`; the float32 nearest the exact value on all
    /// 2^32 inputs.
    acos_f32,
    acos
);

/// `acos(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn acos_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Acos)
}

vector_f32!(
    /// Vectorized. `f32::atan` is a `libm` call, so the scalar loop it replaces
    /// was the one arc function left running a lane at a time. The float32
    /// nearest the exact value on all 2^32 inputs.
    atan_f32,
    atan
);

/// `atan(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn atan_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Atan)
}

#[cfg(test)]
mod atanh_tests {
    use super::{Activation, activation_values};

    fn atanh_stable(x: f64) -> f64 {
        activation_values(&[x], Activation::Atanh)[0]
    }

    /// The doubles nearest a 40-digit evaluation at the doubles listed, from
    /// both tails and about a half.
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
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "atanh({x}) = {got}, wanted {want}"
            );
        }
    }

    /// The ends of the domain and past them, answered before anything divides
    /// by `1 - |x|`.
    #[test]
    fn atanh_answers_at_the_ends_of_its_domain() {
        assert_eq!(atanh_stable(1.0), f64::INFINITY);
        assert_eq!(atanh_stable(-1.0), f64::NEG_INFINITY);
        assert!(atanh_stable(1.0000001).is_nan());
        assert!(atanh_stable(-1.0000001).is_nan());
        assert!(atanh_stable(f64::NAN).is_nan());
        assert!(atanh_stable(f64::INFINITY).is_nan());
        // Signed zero survives.
        assert_eq!(atanh_stable(0.0), 0.0);
        assert!(atanh_stable(-0.0).is_sign_negative());
        assert_eq!(atanh_stable(-0.0), 0.0);
    }

    /// Odd, the sign applied at the end.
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
    /// Vectorized; the float32 nearest `sinh(x)` for every input.
    sinh_f32,
    sinh
);

/// `sinh(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn sinh_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Sinh)
}

vector_f32!(
    /// Vectorized. Unlike its neighbours this replaces glibc's `coshf` rather
    /// than a promoted scalar, so it is an accuracy gain as well: see the module
    /// docs in `ops::simd::transcendental`.
    cosh_f32,
    cosh
);

/// `cosh(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn cosh_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Cosh)
}

vector_f32!(
    /// Vectorized, and a correctness fix. See `ops::simd::transcendental`.
    asinh_f32,
    asinh
);

/// `asinh(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn asinh_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Asinh)
}

vector_f32!(
    /// Vectorized, and a correctness fix. See `ops::simd::transcendental`.
    acosh_f32,
    acosh
);

/// `acosh(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn acosh_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Acosh)
}

vector_f32!(
    /// Vectorized; the float32 nearest `atanh(x)` for every input.
    atanh_f32,
    atanh
);

/// `atanh(x)` of a float64 tensor, each value the float nearest the exact one.
pub(crate) fn atanh_f64(tensor: &Tensor) -> Result<TensorData> {
    activation_f64(tensor, Activation::Atanh)
}

pub(crate) fn logaddexp_f32(
    lhs: &Tensor,
    rhs: &Tensor,
    output_shape: &Shape,
) -> Result<TensorData> {
    let lhs_data = lhs.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from lhs tensor")
    })?;
    let rhs_data = rhs.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from rhs tensor")
    })?;

    // The vectorized kernel, broadcast or not, which took a million pairs from
    // 5.1ms of scalar `exp` and `ln_1p` to 1.15ms and rounds once from float64.
    let kernel = crate::ops::simd::F32Kernel::select();
    // SAFETY: the block closure is one `F32Kernel` method call, which writes
    // every element of the block it is handed.
    let out = unsafe {
        crate::ops::kernels::broadcast_binary_blocks(
            lhs_data,
            rhs_data,
            lhs.shape(),
            rhs.shape(),
            output_shape,
            crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
            move |a, b, out| kernel.logaddexp(a, b, out),
        )
    };
    Ok(TensorData::from_vec::<f32>(
        out,
        DataType::Float32,
        lhs.device(),
    ))
}

pub(crate) fn logaddexp_f64(
    lhs: &Tensor,
    rhs: &Tensor,
    output_shape: &Shape,
) -> Result<TensorData> {
    let lhs_data = lhs.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from lhs tensor")
    })?;
    let rhs_data = rhs.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from rhs tensor")
    })?;

    let out = crate::ops::kernels::broadcast_binary_map(
        lhs_data,
        rhs_data,
        lhs.shape(),
        rhs.shape(),
        output_shape,
        |a, b| crate::ops::arithmetic::exact_sum::logaddexp_of::<f64>(a, b, true),
    )?;
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        lhs.device(),
    ))
}

pub(crate) fn tanh_f32(tensor: &Tensor) -> Result<TensorData> {
    // Vectorized, each value the float32 nearest the exact one -- see
    // `ops::simd::transcendental`.
    // SAFETY: one `F32Kernel` method call; see `map_f32_kernel`.
    unsafe { map_f32_kernel(tensor, |kernel, src, dst| kernel.tanh(src, dst)) }
}

pub(crate) fn tanh_f64(tensor: &Tensor) -> Result<TensorData> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // Each value the float64 nearest the exact one, which neither the
    // platform's `tanh` nor the provider's is; see `activation_values`.
    let out = activation_values(input_data, Activation::Tanh);
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

pub(crate) fn sigmoid_f32(tensor: &Tensor) -> Result<TensorData> {
    // Vectorized -- see `ops::simd::transcendental`. `e/(e+1)` rather than the
    // branchy stable form, which needed a sign test per element.
    // SAFETY: one `F32Kernel` method call; see `map_f32_kernel`.
    unsafe { map_f32_kernel(tensor, |kernel, src, dst| kernel.sigmoid(src, dst)) }
}

pub(crate) fn sigmoid_f64(tensor: &Tensor) -> Result<TensorData> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // Each value the float64 nearest the exact one; see `activation_values`.
    let out = activation_values(input_data, Activation::Sigmoid);
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

pub(crate) fn relu_f32(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;

    // NaN propagates through ReLU; the backward mask marks strictly positive
    // inputs only. The mask is materialized only when the caller will attach
    // a gradient function (`store_mask`).
    let out = unary_map(
        input_data,
        |v: f32| if v.is_nan() || v > 0.0 { v } else { 0.0 },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f32| v > 0.0));
    Ok((
        TensorData::from_vec::<f32>(out, DataType::Float32, tensor.device()),
        mask,
    ))
}

pub(crate) fn relu_f64(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // NaN propagates through ReLU; the backward mask marks strictly positive
    // inputs only. The mask is materialized only when the caller will attach
    // a gradient function (`store_mask`).
    let out = unary_map(
        input_data,
        |v: f64| if v.is_nan() || v > 0.0 { v } else { 0.0 },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f64| v > 0.0));
    Ok((
        TensorData::from_vec::<f64>(out, DataType::Float64, tensor.device()),
        mask,
    ))
}

pub(crate) fn relu_i32(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_i32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get i32 slice from input tensor")
    })?;

    let out = unary_map(input_data, |v: i32| if v > 0 { v } else { 0 });
    let mask = store_mask.then(|| unary_map(input_data, |v: i32| v > 0));
    Ok((
        TensorData::from_vec::<i32>(out, DataType::Int32, tensor.device()),
        mask,
    ))
}

pub(crate) fn relu_i64(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_i64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get i64 slice from input tensor")
    })?;

    let out = unary_map(input_data, |v: i64| if v > 0 { v } else { 0 });
    let mask = store_mask.then(|| unary_map(input_data, |v: i64| v > 0));
    Ok((
        TensorData::from_vec::<i64>(out, DataType::Int64, tensor.device()),
        mask,
    ))
}

pub(crate) fn hardshrink_f32(
    tensor: &Tensor,
    lambd: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;

    // Phrase the dead-zone test as `-lambd <= v <= lambd` rather than its
    // finite-value complement `v > lambd || v < -lambd`. The two agree for
    // every finite input, but for NaN the complement is false on both sides
    // and would zero the NaN; testing the dead zone leaves NaN in the `else`
    // branch so it passes through, matching the rest of minitensor's
    // elementwise ops. Each float32 is compared with the float64 `lambd`
    // given: against its float32, a value that `lambd` had rounded onto
    // from below was zeroed where it lies outside the band.
    let inside = move |v: f32| {
        let wide = f64::from(v);
        wide >= -lambd && wide <= lambd
    };
    let out = unary_map(input_data, move |v: f32| if inside(v) { 0.0 } else { v });
    let mask = store_mask.then(|| unary_map(input_data, move |v: f32| !inside(v)));
    Ok((
        TensorData::from_vec::<f32>(out, DataType::Float32, tensor.device()),
        mask,
    ))
}

pub(crate) fn hardshrink_f64(
    tensor: &Tensor,
    lambd: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // See `hardshrink_f32`: test the dead zone directly so a NaN input passes
    // through instead of being zeroed by the finite-value complement.
    let out = unary_map(
        input_data,
        |v: f64| {
            if v >= -lambd && v <= lambd { 0.0 } else { v }
        },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f64| !(v >= -lambd && v <= lambd)));
    Ok((
        TensorData::from_vec::<f64>(out, DataType::Float64, tensor.device()),
        mask,
    ))
}

pub(crate) fn leaky_relu_f32(
    tensor: &Tensor,
    negative_slope: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;

    // Safe chunked maps replace the previous raw-pointer parallel loop; the
    // backward mask marks strictly positive inputs and is only materialized
    // when a gradient function will consume it.
    //
    // `> 0`, not `>= 0`: at exactly zero the derivative is the negative
    // slope, as in `relu_f32` right above, which has always
    // used the strict comparison. The forward is unaffected -- both branches
    // give zero at zero -- so only the gradient at the kink moves.
    let out = unary_map(
        input_data,
        // The slope as given, a float64, its product with `v` rounded to
        // float32 once: taken in float32, the slope was rounded first, and
        // `0.01` against its float32 moved a quarter of the products.
        move |v: f32| {
            if v > 0.0 {
                v
            } else {
                crate::ops::util::product_f32(v, negative_slope)
            }
        },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f32| v > 0.0));
    Ok((
        TensorData::from_vec::<f32>(out, DataType::Float32, tensor.device()),
        mask,
    ))
}

pub(crate) fn leaky_relu_f64(
    tensor: &Tensor,
    negative_slope: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // Safe chunked maps replace the previous raw-pointer parallel loop; the
    // backward mask marks strictly positive inputs and is only materialized
    // when a gradient function will consume it.
    //
    // `> 0`, not `>= 0`: at exactly zero the derivative is the negative
    // slope, as in `relu_f64` right above, which has always
    // used the strict comparison. The forward is unaffected -- both branches
    // give zero at zero -- so only the gradient at the kink moves.
    let out = unary_map(
        input_data,
        move |v: f64| {
            if v > 0.0 { v } else { negative_slope * v }
        },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f64| v > 0.0));
    Ok((
        TensorData::from_vec::<f64>(out, DataType::Float64, tensor.device()),
        mask,
    ))
}

/// Vectorized. `log1p(exp(beta*x))/beta`, each value the float32 nearest the
/// exact one, with the linear tail above `threshold` selected per block
/// rather than per element.
/// `softplus` of a float32 tensor with the float64 `beta` and `threshold`
/// given -- not their float32s, which answered for a different `beta` than
/// the gradient, and moved where the threshold falls.
pub(crate) fn softplus_f32(tensor: &Tensor, beta: f64, threshold: f64) -> Result<TensorData> {
    // SAFETY: one `F32Kernel` method call; see `map_f32_kernel`.
    unsafe {
        map_f32_kernel(tensor, |kernel, src, dst| {
            kernel.softplus(src, dst, beta, threshold)
        })
    }
}

/// `log(1 + e^(beta x)) / beta` in float64, and `x` itself where `beta x`
/// passes `threshold`: each value the float nearest the exact one, `beta x`
/// taken exactly; see [`activation_values`].
pub(crate) fn softplus_f64(tensor: &Tensor, beta: f64, threshold: f64) -> Result<TensorData> {
    activation_f64(tensor, Activation::Softplus { beta, threshold })
}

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
    // Either form, `x Φ(x)` or `x / (1 + e^-2u)`: each value the float
    // nearest the exact one; see `activation_values`.
    let kind = if approximate {
        Activation::GeluTanh
    } else {
        Activation::Gelu
    };
    activation_f64(tensor, kind)
}

/// `positive_scale * x` above zero and `negative_scale * expm1(x)` below,
/// through one vectorized kernel that forms both in float64 and narrows once,
/// a value beside a float32 halfway point from the exact one.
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

/// `x` above zero and `alpha (e^x - 1)` at and below it, in float64, each
/// value the float nearest the exact one; see [`activation_values`].
pub(crate) fn elu_f64(tensor: &Tensor, alpha: f64) -> Result<TensorData> {
    let (alpha, scale) = (Pair(alpha, 0.0), Pair(1.0, 0.0));
    activation_f64(tensor, Activation::Elu { alpha, scale })
}

pub(crate) fn selu_f32(tensor: &Tensor) -> Result<TensorData> {
    let (alpha, scale) = (SELU_ALPHA.0, SELU_SCALE.0);
    scaled_expm1_unit_f32(tensor, scale, scale * alpha)
}

/// `scale x` above zero and `scale alpha (e^x - 1)` at and below it, in
/// float64, each value the float nearest the exact one for the constants to
/// some 106 bits, not their float64 roundings, which left half the values an
/// ulp off; see [`activation_values`].
pub(crate) fn selu_f64(tensor: &Tensor) -> Result<TensorData> {
    let (alpha, scale) = (SELU_ALPHA, SELU_SCALE);
    activation_f64(tensor, Activation::Elu { alpha, scale })
}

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
    activation_f64(tensor, Activation::Silu)
}

/// `kind` of a float64 tensor, each value the float nearest the exact one;
/// see [`activation_values`].
pub(crate) fn activation_f64(tensor: &Tensor, kind: Activation) -> Result<TensorData> {
    let input = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;
    Ok(TensorData::from_vec::<f64>(
        activation_values(input, kind),
        DataType::Float64,
        tensor.device(),
    ))
}

float_unary_kernel!(softsign_f32, as_f32_slice, f32, Float32, "f32", |x: f32| {
    // `inf / inf` at either end; the limits are -1 and 1. A zero is itself.
    if x.is_infinite() {
        return x.signum();
    }
    if x == 0.0 || x.is_nan() {
        return x;
    }
    // In float64, within an ulp and a half of the exact quotient, and
    // narrowed once: in float32 the sum and the quotient each rounded, and
    // the answer was an ulp and a third out. Beside a float32 halfway point
    // the exact quotient's float32.
    let x = f64::from(x);
    crate::ops::simd::narrowed_near(x / (1.0 + x.abs()), || softsign_quotient(x))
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

/// The value nearest `x / (1 + |x|)`, for a finite `x` that is not zero:
/// the denominator a two-sum's pair, settled by a bound, and the exact
/// quotient where it cannot say. In float64 the sum and the quotient each
/// rounded.
#[inline(never)]
fn softsign_quotient<T: Output>(x: f64) -> T {
    let denominator = two_sum(1.0, x.abs());
    ratio_settled::<T, false>(Carried::of(x, 0.0, 0.0), denominator).unwrap_or_else(|| {
        let term = |value: f64| Product::new([(value, 0.0), (1.0, 0.0), (1.0, 0.0)], false);
        ratio_of_products_once(&[term(x)], &[term(1.0), term(x.abs())])
    })
}

/// `g / (1 + |x|)^2`, softsign's slope times `g`, the value nearest the
/// exact product: `1 + |x|` a two-sum's pair, its square and the quotient
/// carried and settled by a bound, and taken whole where it cannot say. A
/// NaN stays one; an infinite `x` takes the slope's limit, zero, and an
/// infinite or zero `g` is itself, the slope being positive.
#[inline(never)]
pub(crate) fn softsign_slope<T: Output>(x: f64, g: f64) -> T {
    if x.is_nan() || g.is_nan() {
        return T::narrow(x + g);
    }
    if x.is_infinite() {
        return T::narrow(g * 0.0);
    }
    if g == 0.0 || g.is_infinite() {
        return T::narrow(g);
    }
    let root = two_sum(1.0, x.abs());
    let numerator = Product::new([(g, 0.0), (1.0, 0.0), (1.0, 0.0)], false);
    let square = Product::new([root, root, (1.0, 0.0)], false);
    ratio_of_products_once(&[numerator], &[square])
}
