// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::autograd::EluBackward;
use crate::autograd::GeluBackward;
use crate::autograd::HardshrinkBackward;
use crate::autograd::LeakyReluBackward;
use crate::autograd::LogAddExpBackward;
use crate::autograd::LogSoftmaxBackward;
use crate::autograd::PowBackward;
use crate::autograd::PowBroadcast;
use crate::autograd::ReluBackward;
use crate::autograd::SeluBackward;
use crate::autograd::SiluBackward;
use crate::autograd::SoftmaxBackward;
use crate::autograd::SoftplusBackward;
use crate::autograd::SoftsignBackward;
use crate::ops::arithmetic::exact_product::{
    float32_powers, integer_power_of, is_whole, whole_exponent,
};
use crate::ops::binary::BinaryOpKind;
use crate::ops::util::check_dim;
use crate::{
    autograd::with_grad_fn,
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::{Activation, SELU_ALPHA, SELU_SCALE},
    ops::arithmetic::extended::Pair,
    tensor::{DataType, Tensor, TensorData},
};
use std::sync::Arc;

/// `base` raised to `exponent`, modulo 2^N for the integer dtypes.
///
/// Exact: an integer power is a chain of multiplications and each one wraps, so the result is the true power taken
/// modulo the width. Written as binary exponentiation over the whole exponent
/// rather than over a truncated `u32`, which would answer `1` for `2 ** 2^40`
/// where the true value is `0` modulo `2^64`.
///
/// The caller has already rejected a negative exponent, which has no integer
/// answer at all.
macro_rules! integer_pow {
    ($name:ident, $ty:ty) => {
        #[inline]
        fn $name(base: $ty, exponent: $ty) -> $ty {
            let mut result: $ty = 1;
            let mut factor = base;
            let mut remaining = exponent as u64;
            while remaining > 0 {
                if remaining & 1 == 1 {
                    result = result.wrapping_mul(factor);
                }
                remaining >>= 1;
                if remaining > 0 {
                    factor = factor.wrapping_mul(factor);
                }
            }
            result
        }
    };
}

integer_pow!(integer_pow_i32, i32);
integer_pow!(integer_pow_i64, i64);

/// Where a whole power is rounded: to the dtype it is computed in, or, for a
/// float32 result computed in float64 -- an integer beside a float32 --
/// straight to float32, held in float64 until the cast, which is then exact.
/// Rounded to float64 first, a power just past a float32 halfway point could
/// land on it and go to the even side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rounding {
    Own,
    Float32,
}

/// The power kernels of one float dtype.
///
/// A whole exponent is the value nearest the exact power, by
/// [`integer_power_of`]; so is any other, the general power. Float32's goes
/// through `ops::simd::transcendental`, which composes it from the `exp` and
/// `log` kernels in float64 -- see `pow_wide` there for why that is accurate
/// and why it would not be at float32 width -- and takes a lane beside a
/// float32 halfway point from the exact power. Float64's is
/// `arithmetic::exact_sum::pow_of`, from pairs of floats, and where those
/// do not settle it, exactly.
///
/// A trait rather than a `match` on the dtype because the caller is inside a
/// macro that has already chosen `$ty`; specializing on it here is what lets
/// one arm serve both widths.
trait PowKernels: Sized + Copy + Default + Send + Sync + Into<f64> {
    /// The general power over two equal-length slices, rounded as
    /// `rounding` says.
    fn general(base: &[Self], exponent: &[Self], rounding: Rounding) -> Vec<Self>;
    /// The general power of one base to each of a slice of exponents,
    /// rounded as `rounding` says.
    fn general_of_base(base: Self, exponent: &[Self], rounding: Rounding) -> Vec<Self>;
    /// `base[i] ** exponent`, for one exponent the whole slice shares.
    fn pow_by_scalar(base: &[Self], exponent: Self, rounding: Rounding) -> Vec<Self>;
    /// `out[i]`, for each `i` whose exponent `exponent(i)` is whole, the
    /// value nearest `base(i) ** exponent(i)`, rounded as `rounding` says;
    /// the rest of `out` as it was.
    fn whole_powers(
        base: impl Fn(usize) -> Self,
        exponent: impl Fn(usize) -> f64,
        out: &mut [Self],
        rounding: Rounding,
    );
}

/// `base[i] ** n` for one whole `n` the slice shares, rounded as `rounding`
/// says.
fn whole_powers_by<T: PowKernels>(base: &[T], n: f64, rounding: Rounding) -> Vec<T> {
    let mut out = vec![T::default(); base.len()];
    crate::ops::map::par_out_chunks_gated(
        &mut out,
        crate::ops::map::PAR_CHUNK,
        EXPENSIVE_PAR_THRESHOLD,
        &|first, part| T::whole_powers(|index| base[first + index], |_| n, part, rounding),
    );
    out
}

/// `x ** n` for a float32 `x` and `n` three or four: the square is exact in
/// float64 and the power a two-product's exact pair beside it, at most 96
/// bits. Rounded to odd at float64's last bit by the pair's sign -- the odd
/// neighbour on the side the rest lies, where the last bit is even and a
/// rest is left -- it narrows to the float32 nearest the power, without a
/// branch on the bits.
///
/// A zero comes out a zero of the power's sign, the error being zero; an
/// infinity or a NaN power is passed on as it is.
#[inline(always)]
fn small_power<const N: i64>(x: f32) -> f32 {
    let wide = f64::from(x);
    let square = wide * wide;
    let factor = if N == 3 { wide } else { square };
    let power = square * factor;
    let error = crate::ops::arithmetic::rounded_once::product_error(square, factor, power);
    let bits = power.to_bits();
    let bump = u64::from(error != 0.0) & !bits & 1;
    let outward = (error.to_bits() ^ bits) >> 63 == 0;
    let odd = if outward {
        bits.wrapping_add(bump)
    } else {
        bits.wrapping_sub(bump)
    };
    let rounded = if power.is_finite() {
        f64::from_bits(odd)
    } else {
        power
    };
    rounded as f32
}

/// Powers to the exponents `exponent`, each base read by `base_at`: the
/// value nearest the exact power where the exponent is whole, and the
/// general power, which `general` computes over the run, elsewhere. The
/// whole ones are written over the general ones, so that an element's power
/// is its own operands' alone, whatever the exponents beside it.
fn with_whole_powers<T: PowKernels>(
    exponent: &[T],
    base_at: impl Fn(usize) -> T + Sync,
    rounding: Rounding,
    general: impl FnOnce() -> Vec<T>,
) -> Vec<T> {
    use crate::ops::map::{SIMD_PAR_CHUNK, par_all_chunk, par_any_chunk};
    let all = par_all_chunk(exponent, SIMD_PAR_CHUNK, &|run| {
        run.iter().fold(true, |all, &y| all & is_whole(y.into()))
    });
    let mut out = if all {
        vec![T::default(); exponent.len()]
    } else {
        general()
    };
    let any = all
        || par_any_chunk(exponent, SIMD_PAR_CHUNK, &|run| {
            run.iter().fold(false, |any, &y| any | is_whole(y.into()))
        });
    if !any {
        return out;
    }
    crate::ops::map::par_out_chunks_gated(
        &mut out,
        crate::ops::map::PAR_CHUNK,
        EXPENSIVE_PAR_THRESHOLD,
        &|first, part| {
            T::whole_powers(
                |index| base_at(first + index),
                |index| exponent[first + index].into(),
                part,
                rounding,
            );
        },
    );
    out
}

/// `base[i] ** exponent[i]` over two equal-length slices.
fn pow_slice<T: PowKernels>(base: &[T], exponent: &[T], rounding: Rounding) -> Vec<T> {
    with_whole_powers(
        exponent,
        |index| base[index],
        rounding,
        || T::general(base, exponent, rounding),
    )
}

/// `base ** exponent[i]`, for one base the whole slice shares.
fn scalar_pow<T: PowKernels>(base: T, exponent: &[T], rounding: Rounding) -> Vec<T> {
    with_whole_powers(
        exponent,
        |_| base,
        rounding,
        || T::general_of_base(base, exponent, rounding),
    )
}

impl PowKernels for f32 {
    fn general(base: &[f32], exponent: &[f32], _: Rounding) -> Vec<f32> {
        let kernel = crate::ops::simd::F32Kernel::select();
        // SAFETY: `pow` writes every element of each block it is given.
        unsafe {
            crate::ops::map::binary_map_blocks_threshold(
                base,
                exponent,
                crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
                crate::ops::map::PAR_CHUNK,
                |x, y, out| kernel.pow(x, y, out),
            )
        }
    }

    fn general_of_base(base: f32, exponent: &[f32], _: Rounding) -> Vec<f32> {
        // `b ** y` is `exp(y * ln b)`, and `ln b` is a constant -- which makes
        // it the `exp` kernel scaled, with no logarithm per element. Only for
        // a base the logarithm answers for, and not `1`, where `ln b` is zero
        // and `1 ** inf` would come out of `exp(inf * 0)` as NaN instead of
        // as one.
        if base > 0.0 && base.is_finite() && base != 1.0 {
            let kernel = crate::ops::simd::F32Kernel::select();
            let base = f64::from(base);
            let ln_base =
                crate::ops::arithmetic::exact_sum::activation_values(&[base], Activation::Ln)[0];
            // SAFETY: `pow_base` writes every element of each block.
            return unsafe {
                crate::ops::map::unary_map_blocks_threshold(
                    exponent,
                    crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
                    |src, dst| kernel.pow_base(src, dst, base, ln_base),
                )
            };
        }
        // IEEE's table, which does not vary with `y` but at its sign, and a
        // negative base, whose whole powers are written over these.
        unary_map_threshold(exponent, EXPENSIVE_PAR_THRESHOLD, move |y: f32| {
            crate::ops::arithmetic::exact_sum::pow_value_f32(base, y)
        })
    }

    fn pow_by_scalar(base: &[f32], exponent: f32, _: Rounding) -> Vec<f32> {
        // A whole exponent is the float32 nearest the exact power: the cube
        // multiplied out in float32 rounded twice, and in float64 once and
        // then again to float32.
        if let Some(n) = whole_exponent(f64::from(exponent)) {
            if n == 3 {
                return unary_map(base, small_power::<3>);
            }
            if n == 4 {
                return unary_map(base, small_power::<4>);
            }
            return whole_powers_by(base, n as f64, Rounding::Own);
        }
        if exponent == 0.5 {
            return unary_map(base, square_root_power::<f32>);
        }
        if !exponent.is_finite() {
            // An infinite or NaN exponent has a table of answers rather than
            // a formula, and one that does not vary down the slice -- so it
            // is not worth a kernel, and `pow_const` refuses it.
            return unary_map_threshold(base, EXPENSIVE_PAR_THRESHOLD, move |x: f32| {
                crate::ops::arithmetic::exact_sum::pow_value_f32(x, exponent)
            });
        }
        let kernel = crate::ops::simd::F32Kernel::select();
        let wide = exponent as f64;
        // SAFETY: `pow_const` writes every element of each block it is given.
        unsafe {
            crate::ops::map::unary_map_blocks_threshold(
                base,
                crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
                |src, dst| kernel.pow_const(src, dst, wide),
            )
        }
    }

    fn whole_powers(
        base: impl Fn(usize) -> f32,
        exponent: impl Fn(usize) -> f64,
        out: &mut [f32],
        _: Rounding,
    ) {
        float32_powers(|index| f64::from(base(index)), exponent, out);
    }
}

impl PowKernels for f64 {
    fn general(base: &[f64], exponent: &[f64], rounding: Rounding) -> Vec<f64> {
        let power = general_power(rounding);
        crate::ops::map::binary_map(base, exponent, power)
    }

    fn general_of_base(base: f64, exponent: &[f64], rounding: Rounding) -> Vec<f64> {
        let power = general_power(rounding);
        unary_map_threshold(exponent, EXPENSIVE_PAR_THRESHOLD, move |y: f64| {
            power(base, y)
        })
    }

    fn pow_by_scalar(base: &[f64], exponent: f64, rounding: Rounding) -> Vec<f64> {
        if let Some(n) = whole_exponent(exponent) {
            // Rounded once rather than twice; see `cube_one` in the kernels.
            if n == 3 && rounding == Rounding::Own {
                let kernel = crate::ops::simd::F32Kernel::select();
                // SAFETY: `cube_f64` writes every element of each block.
                return unsafe {
                    crate::ops::map::unary_map_blocks_threshold(
                        base,
                        crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
                        |src, dst| kernel.cube_f64(src, dst),
                    )
                };
            }
            // Any other whole exponent: the value nearest the exact power,
            // which the transcendental one missed by an ulp one time in forty.
            return whole_powers_by(base, exponent, rounding);
        }
        // The square root rounds once. Rounded to float32 the general power
        // is, for a base an integer gives float64 and that may lie within a
        // float64 ulp of a float32 halfway point.
        if exponent == 0.5 && rounding == Rounding::Own {
            return unary_map(base, square_root_power::<f64>);
        }
        let power = general_power(rounding);
        unary_map_threshold(base, EXPENSIVE_PAR_THRESHOLD, move |x: f64| {
            power(x, exponent)
        })
    }

    fn whole_powers(
        base: impl Fn(usize) -> f64,
        exponent: impl Fn(usize) -> f64,
        out: &mut [f64],
        rounding: Rounding,
    ) {
        match rounding {
            Rounding::Own => {
                for (index, slot) in out.iter_mut().enumerate() {
                    if let Some(n) = whole_exponent(exponent(index)) {
                        *slot = integer_power_of::<f64>(base(index), n);
                    }
                }
            }
            Rounding::Float32 => float32_powers(base, exponent, out),
        }
    }
}

/// The float64 general power, rounded as `rounding` says: to the float64
/// nearest it, or for a float32 result straight to the float32 nearest it,
/// held in float64 until the cast.
fn general_power(rounding: Rounding) -> fn(f64, f64) -> f64 {
    match rounding {
        Rounding::Own => crate::ops::arithmetic::exact_sum::pow_of,
        Rounding::Float32 => {
            |x, y| f64::from(crate::ops::arithmetic::exact_sum::pow_rounded_f32(x, y))
        }
    }
}

/// `x ** 0.5`, which is the square root but at two IEEE answers: the root of
/// `-0` is `-0` where the power is `+0`, and the root of `-inf` is NaN where
/// the power is `+inf`. The square root is rounded once, which the composition
/// from `exp` and `log` is not, and costs a seventh as much.
///
/// Adding zero is what turns `-0` into `+0`; it leaves every other root as it
/// is, the NaN of a negative base included, which is the one `powf` gives.
#[inline]
fn square_root_power<T: num_traits::Float>(x: T) -> T {
    if x == T::neg_infinity() {
        T::infinity()
    } else {
        x.sqrt() + T::zero()
    }
}

/// Element-wise power with tensor exponent and gradient support
pub fn pow(base: &Tensor, exponent: &Tensor) -> Result<Tensor> {
    // Check device and dtype compatibility
    if base.device() != exponent.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", base.device()),
            format!("{:?}", exponent.device()),
        ));
    }

    // An integer beside a float32 result is evaluated with it in float64;
    // see `ops::util::widened_pair`. Its whole powers are rounded straight
    // to float32. Two integers keep an integer power.
    if let Some((base, exponent)) =
        crate::ops::util::widened_pair(base, exponent, BinaryOpKind::Pow)?
    {
        return powers(&base, &exponent, Rounding::Float32)?.astype(DataType::Float32);
    }
    powers(base, exponent, Rounding::Own)
}

/// [`pow`] of two operands on one device, its whole powers rounded as
/// `rounding` says.
fn powers(base: &Tensor, exponent: &Tensor, rounding: Rounding) -> Result<Tensor> {
    // Mixed dtypes promote here as they do for `+`, `*` and the rest: `**` is
    // arithmetic and the documented rule covers all of it. Refusing the pair
    // instead made `x ** y` the one operator that would not take an integer
    // beside a float.
    let (base, exponent, _) =
        crate::ops::binary::coerce_binary_operands(base, exponent, BinaryOpKind::Pow)?;
    let (base, exponent) = (base.as_ref(), exponent.as_ref());

    let base_shape = base.shape().clone();
    let exponent_shape = exponent.shape().clone();
    let base_numel = base_shape.numel();
    let exp_numel = exponent_shape.numel();

    // A one-element exponent is asked first, before a one-element base and
    // before a shape the two share: its forms are the exact ones -- the cube
    // rounded once, the half power as the square root -- and asked any other
    // way `tensor([x]) ** 3` and `tensor(x) ** 0.5` took the general power
    // instead, which is the platform's `pow`, and came back an ulp off on one
    // of them.
    let broadcast = if exp_numel == 1 {
        PowBroadcast::ExponentScalar
    } else if base_shape == exponent_shape {
        PowBroadcast::None
    } else if base_numel == 1 {
        PowBroadcast::BaseScalar
    } else {
        // General broadcasting: the powers of both operands laid out at the
        // broadcast shape, and the gradient taken from the operands as they
        // are, each broadcast one's the sum of its terms rounded once.
        let out_shape = base_shape.broadcast_with(&exponent_shape)?;
        let dims: Vec<isize> = out_shape.dims().iter().map(|&d| d as isize).collect();
        let spread = |t: &Tensor| t.detach().expand(dims.clone())?.contiguous();
        let values = powers(&spread(base)?, &spread(exponent)?, rounding)?;
        return with_pow_grad(values, (base, exponent), rounding);
    };

    let output_shape = match broadcast {
        PowBroadcast::None => base_shape.clone(),
        // A one-element operand still contributes its rank. `(1, 1) ** (3,)`
        // broadcasts to `(1, 3)`, not to `(3,)`, so taking the other operand's
        // shape verbatim dropped a dimension. Broadcasting cannot fail here --
        // every dimension of a one-element shape is 1 -- and it yields the
        // other operand's element count, so the scalar fast paths below still
        // produce exactly the right number of elements in the right order.
        PowBroadcast::BaseScalar | PowBroadcast::ExponentScalar => {
            base_shape.broadcast_with(&exponent_shape)?
        }
    };

    /// One dtype arm: the power over the operands for the detected
    /// broadcast form. Uses the shared map primitives, so `pow` now
    /// parallelizes above the same thresholds as the other element-wise ops
    /// (the previous hand-written loops were always sequential).
    macro_rules! pow_arm {
        ($accessor:ident, $ty:ty, $dtype:ident, $tyname:literal) => {{
            let b = base.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from base tensor"
                ))
            })?;
            let e = exponent.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from exponent tensor"
                ))
            })?;
            let out = match broadcast {
                PowBroadcast::None => pow_slice(b, e, rounding),
                PowBroadcast::BaseScalar => scalar_pow(b[0], e, rounding),
                PowBroadcast::ExponentScalar => {
                    let exp_val = e[0];
                    // The exponents that are one operation: `x * x` for
                    // `x**2` and a division for `x**-1`, each the value
                    // nearest the exact power, IEEE's special values
                    // included, in the dtype it is computed in -- for a
                    // float32 result computed in float64 they would round
                    // twice, and take the whole power instead. `x**3` is
                    // two operations; it is in `pow_by_scalar`, with the
                    // other exponents that have a cheaper exact form. The
                    // gradient is produced separately by `PowBackward`, so
                    // it is unchanged.
                    //
                    // `-1` matters beyond `x ** -1` being written directly:
                    // `reciprocal` is defined as `powf(x, -1.0)`, so every call
                    // to it was paying for a `libm` `powf` per element. The
                    // exponent is a runtime value here, which is why LLVM could
                    // not do this fold itself -- given the literal it does,
                    // which is exactly why the cost was invisible. That was
                    // 2.35ms per million float32 elements against 0.13ms for
                    // the division, an 18x tax on an op that is one
                    // instruction.
                    let own = rounding == Rounding::Own;
                    if exp_val == 2.0 && own {
                        unary_map(b, |x: $ty| x * x)
                    } else if exp_val == 1.0 {
                        unary_map(b, |x: $ty| x)
                    } else if exp_val == -1.0 && own {
                        unary_map(b, |x: $ty| 1.0 / x)
                    } else {
                        <$ty as PowKernels>::pow_by_scalar(b, exp_val, rounding)
                    }
                }
            };
            TensorData::from_vec::<$ty>(out, DataType::$dtype, base.device())
        }};
    }

    /// One integer dtype arm.
    ///
    /// A negative exponent is refused rather than rounded: `2 ** -1` is a half,
    /// which no integer dtype holds, and answering `0` would be a wrong answer
    /// rather than a missing one.
    macro_rules! integer_pow_arm {
        ($accessor:ident, $ty:ty, $dtype:ident, $tyname:literal, $power:ident) => {{
            let b = base.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from base tensor"
                ))
            })?;
            let e = exponent.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from exponent tensor"
                ))
            })?;
            // The sign of every exponent OR-ed together, which vectorizes;
            // a short-circuiting `any` is a branch per element.
            if e.iter().fold(0, |bits, &y| bits | y) < 0 {
                return Err(MinitensorError::invalid_operation(
                    "Integers cannot be raised to a negative power; cast the base \
                     to a floating point dtype first",
                ));
            }
            let out = match broadcast {
                PowBroadcast::None => {
                    crate::ops::map::binary_map(b, e, |x: $ty, y: $ty| $power(x, y))
                }
                PowBroadcast::BaseScalar => {
                    let base_val = b[0];
                    unary_map_threshold(e, EXPENSIVE_PAR_THRESHOLD, move |y: $ty| {
                        $power(base_val, y)
                    })
                }
                PowBroadcast::ExponentScalar => {
                    let exp_val = e[0];
                    // The same small-exponent folds the float arm takes, for
                    // the same reason: `x * x` is one instruction where the
                    // loop is a branch per bit of the exponent.
                    if exp_val == 2 {
                        unary_map(b, |x: $ty| x.wrapping_mul(x))
                    } else if exp_val == 1 {
                        unary_map(b, |x: $ty| x)
                    } else if exp_val == 0 {
                        unary_map(b, |_: $ty| 1 as $ty)
                    } else {
                        unary_map_threshold(b, EXPENSIVE_PAR_THRESHOLD, move |x: $ty| {
                            $power(x, exp_val)
                        })
                    }
                }
            };
            TensorData::from_vec::<$ty>(out, DataType::$dtype, base.device())
        }};
    }

    let output_data = match base.dtype() {
        DataType::Float32 => pow_arm!(as_f32_slice, f32, Float32, "f32"),
        DataType::Float64 => pow_arm!(as_f64_slice, f64, Float64, "f64"),
        DataType::Int32 => {
            integer_pow_arm!(as_i32_slice, i32, Int32, "i32", integer_pow_i32)
        }
        DataType::Int64 => {
            integer_pow_arm!(as_i64_slice, i64, Int64, "i64", integer_pow_i64)
        }
        // `x ** y` on two booleans is `x | !y`, which is a boolean, so the
        // only thing left is to say it in the dtype the promotion chose.
        DataType::Bool => {
            let b = base.data().as_bool_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get bool slice from base tensor")
            })?;
            let e = exponent.data().as_bool_slice().ok_or_else(|| {
                MinitensorError::internal_error("Failed to get bool slice from exponent tensor")
            })?;
            let out = match broadcast {
                PowBroadcast::None => crate::ops::map::binary_map(b, e, |x: bool, y: bool| x || !y),
                PowBroadcast::BaseScalar => {
                    let base_val = b[0];
                    unary_map(e, move |y: bool| base_val || !y)
                }
                PowBroadcast::ExponentScalar => {
                    let exp_val = e[0];
                    unary_map(b, move |x: bool| x || !exp_val)
                }
            };
            TensorData::from_vec::<bool>(out, DataType::Bool, base.device())
        }
    };

    let output = Tensor::new(
        Arc::new(output_data),
        output_shape,
        base.dtype(),
        base.device(),
        false,
    );
    with_pow_grad(output, (base, exponent), rounding)
}

/// `values`, the powers of `base` and `exponent`, with their gradient where
/// either operand asks for one: each rounded to float32 where `rounding`
/// says the operands are an integer widened beside a float32.
fn with_pow_grad(
    values: Tensor,
    (base, exponent): (&Tensor, &Tensor),
    rounding: Rounding,
) -> Result<Tensor> {
    if !(base.requires_grad() || exponent.requires_grad()) {
        return Ok(values);
    }
    let output = Tensor::new(
        values.data().clone(),
        values.shape().clone(),
        values.dtype(),
        values.device(),
        true,
    );
    let grad_fn = Arc::new(PowBackward {
        base: base.detach(),
        exponent: exponent.detach(),
        input_ids: [base.id(), exponent.id()],
        base_requires_grad: base.requires_grad(),
        exp_requires_grad: exponent.requires_grad(),
        narrowed: rounding == Rounding::Float32,
    });
    with_grad_fn(output, grad_fn)
}

/// Element-wise power with a float scalar exponent, and gradient support.
///
/// A float exponent, so a float base: the width has to come from somewhere and
/// this signature carries none. An integer base raised to an integer power goes
/// through [`pow`], which promotes and answers in the integer dtype.
pub fn powf(tensor: &Tensor, exponent: f64) -> Result<Tensor> {
    // A single-element exponent is enough: `pow` detects the scalar operand
    // and takes its ExponentScalar broadcast path, so there is no reason to
    // materialize (and later save for backward) a full-size constant tensor.
    // Tensors with zero or one element keep an exponent of their own shape so
    // the same-shape fast path (and the output shape) are unchanged for them.
    let exp_shape = if tensor.numel() <= 1 {
        tensor.shape().clone()
    } else {
        crate::tensor::Shape::new(vec![1])
    };
    let exp_numel = exp_shape.numel();
    let exp_data = match tensor.dtype() {
        DataType::Float32 => TensorData::from_vec(
            vec![exponent as f32; exp_numel],
            DataType::Float32,
            tensor.device(),
        ),
        DataType::Float64 => TensorData::from_vec(
            vec![exponent; exp_numel],
            DataType::Float64,
            tensor.device(),
        ),
        _ => {
            return Err(MinitensorError::invalid_operation(
                "A float exponent needs a floating point base; use `pow` with an \
                 integer exponent to raise an integer tensor",
            ));
        }
    };
    let exp_tensor = Tensor::new(
        Arc::new(exp_data),
        exp_shape,
        tensor.dtype(),
        tensor.device(),
        false,
    );
    pow(tensor, &exp_tensor)
}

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

/// Softmax activation function with gradient support
pub fn softmax(tensor: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, softmax(&widened, dim));
    }
    if tensor.ndim() == 0 {
        let mut output_data =
            TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());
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
                output_slice[0] = lone_share(value, false);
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
                output_slice[0] = lone_share(value, false);
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "Softmax function only supported for floating point tensors",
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
            let grad_fn = Arc::new(SoftmaxBackward {
                input_id: tensor.id(),
                input: tensor.detach(),
                dim: 0,
            });

            return with_grad_fn(output, grad_fn);
        }

        return Ok(output);
    }

    let dim = dim.unwrap_or(tensor.ndim() - 1);

    check_dim(dim, tensor.ndim())?;

    // Create output tensor data
    let mut output_data =
        TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());

    // Perform softmax based on data type
    match tensor.dtype() {
        DataType::Float32 | DataType::Float64 => {
            softmax_into(tensor, None, &mut output_data, dim, false)?
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Softmax function only supported for floating point tensors",
            ));
        }
    }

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
        let grad_fn = Arc::new(SoftmaxBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
            dim,
        });

        let mut output_with_grad = output;
        output_with_grad = with_grad_fn(output_with_grad, grad_fn)?;

        Ok(output_with_grad)
    } else {
        Ok(output)
    }
}

/// Log-Softmax activation function with gradient support
pub fn log_softmax(tensor: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    // An integer argument widens rather than being refused, as it does for
    // the rest of this family: none of these has an integer answer. See
    // `ops::util::widen_integer_input`.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        return crate::ops::util::narrowed(tensor, log_softmax(&widened, dim));
    }
    if tensor.ndim() == 0 {
        let mut output_data =
            TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());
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
                output_slice[0] = lone_share(value, true);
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
                output_slice[0] = lone_share(value, true);
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "LogSoftmax function only supported for floating point tensors",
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
            let grad_fn = Arc::new(LogSoftmaxBackward {
                input_id: tensor.id(),
                input: tensor.detach(),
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
            softmax_into(tensor, None, &mut output_data, dim, true)?
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "LogSoftmax function only supported for floating point tensors",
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
        let grad_fn = Arc::new(LogSoftmaxBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
            dim,
        });

        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}
