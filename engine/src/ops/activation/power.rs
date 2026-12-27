// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Powers: `pow` and `powf`, square roots and their reciprocals, and
//! `reciprocal`.

use super::*;
use crate::{
    autograd::{PowBackward, PowBroadcast, RsqrtBackward, SqrtBackward, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_product::{float32_powers, integer_power_of, is_whole, whole_exponent},
            exact_sum::Activation,
        },
        binary::BinaryOpKind,
    },
    tensor::{DataType, Tensor, TensorData},
};
use std::sync::Arc;

/// Square root function.
///
/// A dedicated op (rather than `x.powf(0.5)`) so the forward path uses the
/// hardware `sqrt`, which follows IEEE for the edge cases `powf` gets wrong:
/// `sqrt(-inf)` and `sqrt(x<0)` are NaN, `sqrt(-0.0)` is `-0.0`. Gradients flow
/// through [`SqrtBackward`].
pub fn sqrt(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        // `sqrt(n)` against a halfway point `m` is `n` against `m²`, which
        // has at most 50 bits and so is exact.
        return crate::ops::util::narrowed_by(tensor, &widened, sqrt(&widened), &|x, m| {
            x.partial_cmp(&(m * m)).unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => sqrt_f32(tensor)?,
        DataType::Float64 => sqrt_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Square root only supported for floating point tensors",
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
        let grad_fn = Arc::new(SqrtBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
        });
        return with_grad_fn(output, grad_fn);
    }

    Ok(output)
}

/// Reciprocal square root function.
///
/// Dedicated op for the same reason as [`sqrt`]: `1/sqrt(x)` gives the IEEE
/// results `powf(-0.5)` misses (`rsqrt(-inf)` is NaN, `rsqrt(-0.0)` is `-inf`).
/// Gradients flow through [`RsqrtBackward`].
pub fn rsqrt(tensor: &Tensor) -> Result<Tensor> {
    // An integer argument widens rather than being refused: none of these has
    // an integer answer, and refusing one would only make every caller cast first.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        // `1/sqrt(n)` above `m` is `n m²` below one.
        return crate::ops::util::narrowed_by(tensor, &widened, rsqrt(&widened), &|x, m| {
            crate::ops::util::product_order(x, m * m, 1.0).reverse()
        });
    }
    let output_data = match tensor.dtype() {
        DataType::Float32 => rsqrt_f32(tensor)?,
        DataType::Float64 => rsqrt_f64(tensor)?,
        _ => {
            return Err(MinitensorError::invalid_operation(
                "Reciprocal square root only supported for floating point tensors",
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
        let grad_fn = Arc::new(RsqrtBackward {
            input_id: tensor.id(),
            input: tensor.detach(),
        });
        return with_grad_fn(output, grad_fn);
    }

    Ok(output)
}

/// Element-wise reciprocal (1/x) with gradient support
pub fn reciprocal(tensor: &Tensor) -> Result<Tensor> {
    // `1/2` is a half, so an integer argument widens rather than being
    // refused. Reading it as integer division instead would answer 0 for every
    // magnitude above 1, a result nobody asking for a reciprocal wants; the
    // rest of this family widens too.
    if let Some(widened) = crate::ops::util::widen_integer_input(tensor)? {
        // `1/n` above `m` is `n m` below one for a positive `n`, above it for
        // a negative one.
        return crate::ops::util::narrowed_by(tensor, &widened, reciprocal(&widened), &|x, m| {
            let order = crate::ops::util::product_order(x, m, 1.0);
            if x > 0.0 { order.reverse() } else { order }
        });
    }
    match tensor.dtype() {
        DataType::Float32 | DataType::Float64 => powf(tensor, -1.0),
        _ => Err(MinitensorError::invalid_operation(
            "Reciprocal only supported for floating point tensors",
        )),
    }
}

// Helper functions for the new operations

fn sqrt_f32(tensor: &Tensor) -> Result<TensorData> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;
    let out = unary_map(input_data, |v: f32| v.sqrt());
    Ok(TensorData::from_vec::<f32>(
        out,
        DataType::Float32,
        tensor.device(),
    ))
}

fn sqrt_f64(tensor: &Tensor) -> Result<TensorData> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;
    let out = unary_map(input_data, |v: f64| v.sqrt());
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

fn rsqrt_f32(tensor: &Tensor) -> Result<TensorData> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;
    // The float32 root and reciprocal each round, and the two roundings left
    // results up to 1.43 ulp out. One Newton step in float64 corrects them:
    // with `e = 1 - x r^2`, the exact answer is `r (1 + e/2 + 3e^2/8 + ...)`,
    // and at this `e` (below 2^-21) the terms kept leave an error near 2^-53,
    // far finer than float32 can show -- so the one rounding at the end is
    // the only one that matters. Taking the root and the reciprocal in
    // float64 instead does the same, at twice the cost of this.
    //
    // That rounding could still fall the wrong side of a halfway point were
    // the exact answer within a few float64 ulps of one, and no positive
    // float32 has one that near: every one of them, checked against the
    // exact answer, comes out the float32 nearest it.
    let out = unary_map(input_data, |v: f32| {
        let estimate = v.sqrt().recip();
        let (x, r) = (f64::from(v), f64::from(estimate));
        // `r * r` is exact in float64; the one rounding is in `x * r^2`.
        let e = 1.0 - x * (r * r);
        let refined = r + r * e * (0.5 + 0.375 * e);
        // Zero, infinity and NaN are exact already, and the step would turn
        // `0 * inf` into NaN.
        if estimate.is_finite() && estimate > 0.0 {
            refined as f32
        } else {
            estimate
        }
    });
    Ok(TensorData::from_vec::<f32>(
        out,
        DataType::Float32,
        tensor.device(),
    ))
}

fn rsqrt_f64(tensor: &Tensor) -> Result<TensorData> {
    use std::mem::MaybeUninit;
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn block_fma(input: &[f64], out: &mut [MaybeUninit<f64>]) {
        rsqrt_f64_block::<true>(input, out);
    }
    let fill = |start: usize, block: &mut [MaybeUninit<f64>]| {
        let input = &input_data[start..start + block.len()];
        #[cfg(target_arch = "x86_64")]
        if crate::ops::simd::simd_capabilities().avx2_fma {
            // SAFETY: avx2 and fma were detected on this CPU.
            return unsafe { block_fma(input, block) };
        }
        rsqrt_f64_block::<false>(input, block);
    };
    // SAFETY: the chunks cover the output, and `fill` writes every element
    // of each.
    let out: Vec<f64> = unsafe {
        crate::ops::map::build_vec(input_data.len(), |spare| {
            crate::ops::map::par_out_chunks(spare, 1 << 14, &fill)
        })
    };
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

/// [`rsqrt_f64_lane`] over a block, with fused multiply-adds for the
/// two-products where `FMA`, and the few its bound leaves open decided by
/// [`rsqrt_f64_exact`].
#[inline(always)]
fn rsqrt_f64_block<const FMA: bool>(input: &[f64], out: &mut [std::mem::MaybeUninit<f64>]) {
    // Whether any was left open, gathered without a branch.
    let mut open = false;
    for (slot, &x) in out.iter_mut().zip(input) {
        let value = rsqrt_f64_lane::<FMA>(x);
        open |= value.is_nan() & (x > 0.0);
        slot.write(value);
    }
    if !open {
        return;
    }
    for (slot, &x) in out.iter_mut().zip(input) {
        // SAFETY: written above.
        let value = unsafe { slot.assume_init() };
        if value.is_nan() && x > 0.0 {
            slot.write(rsqrt_f64_exact(x));
        }
    }
}

/// The float64 nearest `1 / sqrt(x)`, or NaN where the bound cannot say it
/// for a positive finite `x`, which [`rsqrt_f64_exact`] then decides.
///
/// The root and the reciprocal each round, which left answers up to an ulp
/// out. With `r` their result, `e = 1 - x r²` is formed from two-products
/// -- `1 - x p` exact by Sterbenz's lemma, `x p`'s error and `x q` within
/// `2u` of `e` -- and `r + r e (1/2 + 3e/8)` is the answer to within
/// `2^-51 |e| + 2^-106` of `r`, the step's roundings and what it leaves out
/// with `|e|` under `2^-50`; the bound takes `2^-50 |e| + 2^-100`. Taken for `x` in `[2^-960, 2^960]`, where the
/// two-products are exact; zero, an infinity, NaN and a negative are as the
/// root and the reciprocal give them.
#[inline(always)]
fn rsqrt_f64_lane<const FMA: bool>(x: f64) -> f64 {
    use crate::ops::arithmetic::rounded_once::{product_error, two_sum};
    let error = |a: f64, b: f64, product: f64| {
        if FMA {
            a.mul_add(b, -product)
        } else {
            product_error(a, b, product)
        }
    };
    let estimate = x.sqrt().recip();
    let r = estimate;
    let p = r * r;
    let q = error(r, r, p);
    let xp = x * p;
    let e = ((1.0 - xp) - error(x, p, xp)) - x * q;
    let delta = r * e * (0.5 + 0.375 * e);
    let (value, rest) = two_sum(r, delta);
    let bound = r * (e.abs() * 2f64.powi(-50) + 2f64.powi(-100));
    // The gap to the float on the side toward zero, the smaller of the two.
    let inward = value - f64::from_bits(value.to_bits().wrapping_sub(1));
    let settled = rest.abs() + bound < inward * (0.5 - 2f64.powi(-40));
    let ordinary = (2f64.powi(-960)..=2f64.powi(960)).contains(&x);
    if !(estimate > 0.0 && estimate.is_finite()) {
        estimate
    } else if ordinary && settled {
        value
    } else {
        f64::NAN
    }
}

/// The float64 nearest `1 / sqrt(x)` for a positive finite `x`, decided
/// exactly.
///
/// `x = m 4^k` with `m` in `[1, 4)`, and the answer is `rsqrt(m) / 2^k`,
/// exactly, as it lies in the normal range. For `m` the step of
/// [`rsqrt_f64_lane`] gives a float, and the midpoint `y + s` toward the
/// rest of it is placed by the sign of `m (y + s)² - 1`, summed exactly
/// from eight float64 terms: `m y²` as two two-products of the halves of
/// `y²`, `2 m y s` from the two-product `m y` times the power of two `2s`,
/// `m s²` exactly, and `-1`. It is never zero: an answer on a midpoint
/// would need `m` to be one over the square of a 54-bit number.
#[cold]
#[inline(never)]
fn rsqrt_f64_exact(x: f64) -> f64 {
    use crate::ops::arithmetic::rounded_once::{product_error, two_sum};
    // `x = m · 2^(2k)`, `m` in `[1, 4)`, each power applied as two in range.
    let exponent = {
        let biased = ((x.to_bits() >> 52) & 0x7ff) as i32;
        if biased == 0 {
            let scaled = x * 2f64.powi(64);
            (((scaled.to_bits() >> 52) & 0x7ff) as i32) - 1023 - 64
        } else {
            biased - 1023
        }
    };
    let k = exponent.div_euclid(2);
    let power = |shift: i32| f64::from_bits(((shift + 1023) as u64) << 52);
    let (first, second) = (power(-k), power(-k));
    let m = x * first * second;
    let r = m.sqrt().recip();
    let p = r * r;
    let q = product_error(r, r, p);
    let mp = m * p;
    let e = ((1.0 - mp) - product_error(m, p, mp)) - m * q;
    let (y, rest) = two_sum(r, r * e * (0.5 + 0.375 * e));
    let neighbour = if rest > 0.0 {
        y.next_up()
    } else {
        y.next_down()
    };
    let s = (neighbour - y) * 0.5;
    let square = y * y;
    let square_low = product_error(y, y, square);
    let (a, b) = (m * square, m * square_low);
    let my = m * y;
    let terms = [
        a,
        product_error(m, square, a),
        b,
        product_error(m, square_low, b),
        my * (2.0 * s),
        product_error(m, y, my) * (2.0 * s),
        m * (s * s),
        -1.0,
    ];
    let below_one = crate::ops::arithmetic::exact_sum::is_negative(&terms);
    let (upper, lower) = if neighbour > y {
        (neighbour, y)
    } else {
        (y, neighbour)
    };
    let answer = if below_one { upper } else { lower };
    // Back by `2^k`, in the normal range.
    let back = power(k / 2) * power(k - k / 2);
    answer / back
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::vector;

    /// A positive finite float64 as an odd integer times a power of two.
    fn exact_parts(value: f64) -> (u128, i32) {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1 << 52) - 1);
        let (mut mantissa, mut power) = if exponent == 0 {
            (u128::from(fraction), -1074)
        } else {
            (u128::from(fraction | (1 << 52)), exponent - 1075)
        };
        let zeros = mantissa.trailing_zeros();
        mantissa >>= zeros;
        power += zeros as i32;
        (mantissa, power)
    }

    /// `bound^2 * x` against 1, decided exactly: `bound` a midpoint of two
    /// float32s and `x` a float32, so the product has at most 74 bits.
    fn squared_times_against_one(bound: f64, x: f32) -> std::cmp::Ordering {
        let (m, e) = exact_parts(bound);
        let (n, f) = exact_parts(f64::from(x));
        let product = m * m * n;
        let power = 2 * e + f;
        if power >= 0 {
            // An odd product times a non-negative power of two.
            (product, power).cmp(&(1, 0))
        } else if -power >= 127 {
            std::cmp::Ordering::Less
        } else {
            product.cmp(&(1u128 << (-power)))
        }
    }

    /// The exact midpoint of two neighbouring positive float64s, as an odd
    /// whole number times a power of two.
    fn midpoint_parts(a: f64, b: f64) -> (u128, i32) {
        let ((p, e), (q, f)) = (exact_parts(a), exact_parts(b));
        let least = e.min(f);
        let sum = (p << (e - least)) + (q << (f - least));
        let zeros = sum.trailing_zeros();
        (sum >> zeros, least - 1 + zeros as i32)
    }

    /// `bound^2 * x` against 1, decided exactly: `bound` a midpoint of two
    /// float64s, 54 bits, and `x` a float64, so the product has at most 161
    /// bits, taken in three 64-bit limbs.
    fn squared_times_against_one_f64((m, e): (u128, i32), x: f64) -> std::cmp::Ordering {
        let (n, f) = exact_parts(x);
        let square = m * m;
        let (low, high) = (square & u128::from(u64::MAX), square >> 64);
        let first = low * n;
        let second = high * n + (first >> 64);
        let limbs = [first as u64, second as u64, (second >> 64) as u64];
        let power = 2 * e + f;
        // The product is `limbs · 2^power`; one is `2^0`.
        let bits = |limbs: &[u64; 3]| {
            limbs.iter().rposition(|&limb| limb != 0).map_or(0, |top| {
                64 * top as i32 + 64 - limbs[top].leading_zeros() as i32
            })
        };
        let top = bits(&limbs) + power;
        if top != 1 {
            // The product's leading bit lies above or below one's.
            return top.cmp(&1);
        }
        // Leading bits level: the product is one only when it is a power of
        // two, and above it otherwise.
        let ones: u32 = limbs.iter().map(|limb| limb.count_ones()).sum();
        if ones == 1 {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Greater
        }
    }

    #[test]
    fn float64_rsqrt_is_correctly_rounded() {
        // A spread of positive float64 bit patterns, subnormals and both ends
        // of the range included, and the neighbours of powers of four.
        let mut inputs: Vec<f64> = (1..0x7ff0_0000_0000_0000_u64)
            .step_by(0x0000_3d09_0000_0f7b)
            .map(f64::from_bits)
            .collect();
        for power in -537..=511 {
            let four = 4f64.powi(power);
            inputs.extend([four, four.next_up(), four.next_down(), four * 2.0]);
        }
        inputs.extend([f64::MIN_POSITIVE, f64::from_bits(1), f64::MAX, 3.0, 0.5]);
        inputs.retain(|x| *x > 0.0 && x.is_finite());
        let output = rsqrt(&vector(inputs.clone())).unwrap();
        let answers = output.data().as_f64_slice().unwrap();
        for (&x, &r) in inputs.iter().zip(answers) {
            assert!(r.is_finite() && r > 0.0, "rsqrt({x:e}) = {r:e}");
            let (low, high) = (
                midpoint_parts(r.next_down(), r),
                midpoint_parts(r, r.next_up()),
            );
            assert!(
                squared_times_against_one_f64(low, x).is_le()
                    && squared_times_against_one_f64(high, x).is_ge(),
                "rsqrt({x:e}) = {r:e} is not the nearest float64"
            );
        }
    }

    #[test]
    fn float32_rsqrt_is_correctly_rounded() {
        // Every 4099th positive float32 bit pattern, subnormals included:
        // the exact `1 / sqrt(x)` must lie within half an ulp of the answer,
        // which is to say between the midpoints either side of it.
        let inputs: Vec<f32> = (1..0x7f80_0000_u32)
            .step_by(4099)
            .map(f32::from_bits)
            .collect();
        let output = rsqrt(&vector(inputs.clone())).unwrap();
        let answers = output.data().as_f32_slice().unwrap();
        for (&x, &r) in inputs.iter().zip(answers) {
            assert!(r.is_finite() && r > 0.0, "rsqrt({x:e}) = {r:e}");
            let below = f64::from(f32::from_bits(r.to_bits() - 1));
            let above = f64::from(f32::from_bits(r.to_bits() + 1));
            let (low, high) = ((below + f64::from(r)) / 2.0, (f64::from(r) + above) / 2.0);
            // `1 / sqrt(x)` is at least `low` when `low^2 * x <= 1`, and at
            // most `high` when `high^2 * x >= 1`.
            assert!(
                squared_times_against_one(low, x).is_le()
                    && squared_times_against_one(high, x).is_ge(),
                "rsqrt({x:e}) = {r:e} is not the nearest float32"
            );
        }
    }

    /// `reciprocal` takes a division rather than `powf(x, -1)`. The two must
    /// agree bit for bit, including where IEEE has something specific to say.
    #[test]
    fn reciprocal_matches_a_division_exactly() {
        let data: Vec<f32> = vec![
            1.0,
            -1.0,
            2.0,
            -2.0,
            0.5,
            -0.5,
            3.0,
            1e-30,
            1e30,
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
        ];
        let got = reciprocal(&vector(data.clone())).unwrap();
        for (&g, &x) in got.data().as_f32_slice().unwrap().iter().zip(&data) {
            let want = 1.0f32 / x;
            assert!(
                g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                "reciprocal({x}) = {g}, want {want}"
            );
        }
    }
}
