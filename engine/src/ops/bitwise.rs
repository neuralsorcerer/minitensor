// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Bit-level and truth-value element-wise operations.
//!
//! Two families live here because one is written in terms of the other. The
//! bitwise ops (`&`, `|`, `^`, `~`, `<<`, `>>`) act on the promoted integer or
//! boolean dtype and keep it. The logical ops accept any dtype, reduce each
//! operand to a truth value (`x != 0`, so NaN is true and -0.0 is false) and
//! hand the resulting booleans to the bitwise op with
//! the same truth table -- so `logical_and` adds no kernel of its own.
//!
//! None of these are differentiable: their outputs are integers or booleans,
//! which no gradient flows through.

use crate::{
    error::{MinitensorError, Result},
    ops::binary::{BinaryOpKind, coerce_and_broadcast},
    ops::kernels::broadcast_binary_arm,
    ops::map::unary_map,
    tensor::{DataType, Tensor, TensorData},
};
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Reports a float reaching a kernel that promotion should already have
/// rejected. Reachable only if the promotion table and this file disagree.
fn unexpected_float(op: &str, dtype: DataType) -> MinitensorError {
    MinitensorError::internal_error(format!(
        "{op} kernel reached with dtype {dtype}, which promotion should have rejected"
    ))
}

/// `&`, `|` or `^`.
#[derive(Clone, Copy, PartialEq)]
enum Bitwise {
    And,
    Or,
    Xor,
}

/// `&`, `|` or `^`, over the promoted dtype: one kernel a dtype for all three.
/// Each element takes all three and keeps the one the operation's mask, all
/// ones or none, picks, with no branch to stop the loop vectorizing.
#[inline(never)]
fn bitwise(lhs: &Tensor, rhs: &Tensor, op: Bitwise, name: &str) -> Result<Tensor> {
    let (lhs_cast, rhs_cast, dtype, output_shape) =
        coerce_and_broadcast(lhs, rhs, BinaryOpKind::Bitwise)?;
    let lhs_ref = lhs_cast.as_ref();
    let rhs_ref = rhs_cast.as_ref();
    let [and, or, xor] = [Bitwise::And, Bitwise::Or, Bitwise::Xor].map(|each| each == op);
    macro_rules! picked {
        ($accessor:ident, $tyname:literal, $mask:expr) => {{
            let [and, or, xor] = [and, or, xor].map($mask);
            broadcast_binary_arm!(
                lhs_ref,
                rhs_ref,
                &output_shape,
                $accessor,
                $tyname,
                move |a, b| (a & b & and) | ((a | b) & or) | ((a ^ b) & xor)
            )
        }};
    }
    let output_data = match dtype {
        DataType::Bool => picked!(as_bool_slice, "bool", |on: bool| on),
        DataType::Int32 => picked!(as_i32_slice, "i32", |on: bool| -i32::from(on)),
        DataType::Int64 => picked!(as_i64_slice, "i64", |on: bool| -i64::from(on)),
        float => return Err(unexpected_float(name, float)),
    };

    Ok(Tensor::new(
        Arc::new(output_data),
        output_shape,
        dtype,
        lhs.device(),
        false,
    ))
}

/// Element-wise bitwise AND, and logical AND for booleans.
pub fn bitwise_and(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    bitwise(lhs, rhs, Bitwise::And, "bitwise_and")
}

/// Element-wise bitwise OR, and logical OR for booleans.
pub fn bitwise_or(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    bitwise(lhs, rhs, Bitwise::Or, "bitwise_or")
}

/// Element-wise bitwise XOR, and logical XOR for booleans.
pub fn bitwise_xor(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    bitwise(lhs, rhs, Bitwise::Xor, "bitwise_xor")
}

/// Element-wise bitwise NOT (`~`): logical NOT for bool tensors, two's
/// complement NOT for integer tensors, rejected for floats.
pub fn bitwise_not(tensor: &Tensor) -> Result<Tensor> {
    /// Applies `!` for one dtype into a fresh buffer, parallel above
    /// `PAR_THRESHOLD`.
    macro_rules! not_arm {
        ($accessor:ident, $dtype:ident, $tyname:literal) => {{
            let input = tensor.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from tensor"
                ))
            })?;
            TensorData::from_vec(unary_map(input, |i| !i), DataType::$dtype, tensor.device())
        }};
    }

    let output_data = match tensor.dtype() {
        DataType::Bool => not_arm!(as_bool_slice, Bool, "bool"),
        DataType::Int32 => not_arm!(as_i32_slice, Int32, "i32"),
        DataType::Int64 => not_arm!(as_i64_slice, Int64, "i64"),
        DataType::Float32 | DataType::Float64 => {
            return Err(MinitensorError::invalid_operation(
                "Bitwise NOT only supported for boolean and integer tensors",
            ));
        }
    };

    Ok(Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        false,
    ))
}

/// The number of set bits in the *absolute value* of each element, as int32.
///
/// The absolute value is the right thing to count: the popcount of a
/// negative in two's complement is the width of the dtype less the count of its
/// magnitude minus one, which describes the storage rather than the number, and
/// would answer differently for the same value at int32 and int64.
///
/// `unsigned_abs` is what makes the most negative value answerable at all --
/// its magnitude is one past what the signed type can hold, so `abs` would
/// overflow on exactly the input a caller is least likely to have tried.
///
/// The count never exceeds 64, so the result is int32 whatever went in rather
/// than a small number carried at the input's width.
pub fn bitwise_count(tensor: &Tensor) -> Result<Tensor> {
    /// Counts one dtype into a fresh int32 buffer, parallel above
    /// `PAR_THRESHOLD`.
    macro_rules! count_arm {
        ($accessor:ident, $tyname:literal, $op:expr) => {{
            let input = tensor.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from tensor"
                ))
            })?;
            TensorData::from_vec(unary_map(input, $op), DataType::Int32, tensor.device())
        }};
    }

    let output_data = match tensor.dtype() {
        DataType::Bool => count_arm!(as_bool_slice, "bool", |v: bool| i32::from(v)),
        DataType::Int32 => count_arm!(as_i32_slice, "i32", |v: i32| v.unsigned_abs().count_ones()
            as i32),
        DataType::Int64 => count_arm!(as_i64_slice, "i64", |v: i64| v.unsigned_abs().count_ones()
            as i32),
        DataType::Float32 | DataType::Float64 => {
            return Err(MinitensorError::invalid_operation(
                "bitwise_count only supported for boolean and integer tensors",
            ));
        }
    };

    Ok(Tensor::new(
        Arc::new(output_data),
        tensor.shape().clone(),
        DataType::Int32,
        tensor.device(),
        false,
    ))
}

/// Generates the shift pair for one integer width.
///
/// Rust's `<<`/`>>` are undefined past the operand's width -- a panic in a
/// build with overflow checks, a silently masked count without them, which is
/// the same tensor answering two ways depending on how the caller compiled.
/// These take the limit of the operation instead: everything has been shifted
/// out, leaving zero, or for an arithmetic right shift of a negative value, the
/// sign bit smeared to -1.
///
/// A negative count is refused, but not necessarily before these run: the
/// block kernels below check the counts in the same pass that shifts by them
/// (see [`shift_blocks!`]). So a negative count must give *some* answer here
/// without panicking, and it does -- every operation is a wrapping one, and
/// the answer is thrown away with the rest of the output.
macro_rules! shift_fns {
    ($shl:ident, $shr:ident, $ty:ty, $unsigned:ty) => {
        // Written without branches so the loops below vectorize. The shift
        // itself masks the count to the width, and the counts at or past it
        // -- where the masked shift would be wrong -- are cleared by AND-ing
        // with the comparison's all-ones-or-zero. Clamping the count first and
        // selecting after, as this did, was two compares and two blends where
        // this is one of each, 5.4us against 4.5 for 16,384 int64 lanes.
        #[inline(always)]
        fn $shl(value: $ty, amount: $ty) -> $ty {
            let in_range = ((amount as $unsigned) < <$ty>::BITS as $unsigned) as $ty;
            value.wrapping_shl(amount as u32) & in_range.wrapping_neg()
        }

        // No select needed: an arithmetic shift by width - 1 is already what a
        // longer one saturates to, `-1` for a negative value and `0` otherwise.
        #[inline(always)]
        fn $shr(value: $ty, amount: $ty) -> $ty {
            value.wrapping_shr(amount.min(<$ty>::BITS as $ty - 1) as u32)
        }
    };
}

shift_fns!(shl_i32, shr_i32, i32, u32);
shift_fns!(shl_i64, shr_i64, i64, u64);

/// A shift over two equal-length runs, compiled a second time with AVX2.
///
/// A per-element shift count is one instruction with AVX2 (`vpsllvd`,
/// `vpsravd`) and has none before it, so the baseline x86-64 build shifted
/// one element at a time: 1.1ns an element where `&` takes 0.24. aarch64 has variable vector
/// shifts in its baseline, so there the plain loop vectorizes already.
///
/// Each block also returns the OR of every count it read, which is negative
/// exactly when one of them was: the check [`check_shift_amounts`] makes for
/// the broadcast path, folded into the pass that reads the counts anyway. Run
/// ahead as its own pass it was a second read of every count, 2.5us of a
/// 9.5us int64 shift at 16,384 elements; here it costs 0.1.
macro_rules! shift_blocks {
    ($name:ident, $ty:ty, $f:ident) => {
        fn $name(lhs: &[$ty], rhs: &[$ty], out: &mut [MaybeUninit<$ty>]) -> $ty {
            #[inline(always)]
            fn body(lhs: &[$ty], rhs: &[$ty], out: &mut [MaybeUninit<$ty>]) -> $ty {
                let n = out.len();
                let (lhs, rhs) = (&lhs[..n], &rhs[..n]);
                let mut counts = 0;
                for i in 0..n {
                    out[i].write($f(lhs[i], rhs[i]));
                    counts |= rhs[i];
                }
                counts
            }

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            fn body_avx2(lhs: &[$ty], rhs: &[$ty], out: &mut [MaybeUninit<$ty>]) -> $ty {
                body(lhs, rhs, out)
            }

            #[cfg(target_arch = "x86_64")]
            if crate::ops::simd::simd_capabilities().avx2 {
                // SAFETY: `detect` confirmed avx2 on this CPU.
                return unsafe { body_avx2(lhs, rhs, out) };
            }
            body(lhs, rhs, out)
        }
    };
}

shift_blocks!(shl_blocks_i32, i32, shl_i32);
shift_blocks!(shr_blocks_i32, i32, shr_i32);
shift_blocks!(shl_blocks_i64, i64, shl_i64);
shift_blocks!(shr_blocks_i64, i64, shr_i64);

/// A block shift kernel from [`shift_blocks!`]: it fills `out` and returns the
/// OR of the counts it read.
type ShiftBlocks<T> = fn(&[T], &[T], &mut [MaybeUninit<T>]) -> T;

/// A shift over two runs already the output's length, in blocks across the
/// pool above the arithmetic kernels' threshold, refusing the result if any
/// block read a negative count.
fn counted_shift_blocks<T: Copy + Default + PartialOrd + Send + Sync + 'static>(
    lhs: &[T],
    rhs: &[T],
    dtype: DataType,
    device: crate::device::Device,
    op: ShiftBlocks<T>,
    name: &str,
) -> Result<TensorData> {
    let negative = AtomicBool::new(false);
    // SAFETY: each block kernel writes every element of the block it is given.
    let out = unsafe {
        crate::ops::map::binary_map_blocks_threshold(
            lhs,
            rhs,
            crate::ops::map::SIMD_PAR_THRESHOLD,
            crate::ops::map::SIMD_PAR_CHUNK,
            |l, r, o| {
                if op(l, r, o) < T::default() {
                    negative.store(true, Ordering::Relaxed);
                }
            },
        )
    };
    if negative.load(Ordering::Relaxed) {
        return Err(negative_shift_counts(name));
    }
    Ok(TensorData::from_vec::<T>(out, dtype, device))
}

fn negative_shift_counts(op: &str) -> MinitensorError {
    MinitensorError::invalid_operation(format!("{op} requires non-negative shift counts"))
}

/// Rejects negative shift counts up front, so no element has to carry a
/// nonsense answer.
///
/// This walks the *un-broadcast* right-hand buffer, which is at most the size
/// of the output and usually far smaller, and it reads memory the kernel is
/// about to read anyway.
///
/// Asked as the sign of every count OR-ed together rather than as
/// `any(< 0)`: a short-circuiting `any` compiles to a compare and a branch per
/// element, and so, it turned out, does `min` over references -- 10.8us to
/// vet sixteen thousand counts for a shift that then took 2.3. An OR is one
/// vector instruction per block, and it is negative exactly when some count
/// is.
fn check_shift_amounts(amounts: &Tensor, op: &str) -> Result<()> {
    let negative = match amounts.dtype() {
        DataType::Int32 => {
            amounts
                .data()
                .as_i32_slice()
                .ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get i32 slice from rhs tensor")
                })?
                .iter()
                .fold(0, |bits, &v| bits | v)
                < 0
        }
        DataType::Int64 => {
            amounts
                .data()
                .as_i64_slice()
                .ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get i64 slice from rhs tensor")
                })?
                .iter()
                .fold(0, |bits, &v| bits | v)
                < 0
        }
        // A boolean shift count is 0 or 1, and a float never gets this far.
        _ => false,
    };

    if negative {
        return Err(negative_shift_counts(op));
    }
    Ok(())
}

/// One element-wise op over the promoted *integer* dtype -- no boolean arm,
/// because neither shifting a truth value nor taking its divisor means
/// anything.
///
/// The long form runs `$check` over the right-hand operand first, for the ops
/// that have a count they can refuse up front -- except where it takes the
/// operands whole through `$blocks32`/`$blocks64`, whose kernels make the same
/// check in the pass that shifts (see [`shift_blocks!`]).
macro_rules! integer_op {
    ($name:ident, $i32_fn:ident, $i64_fn:ident, $doc:literal) => {
        integer_op!(
            $name,
            $i32_fn,
            $i64_fn,
            $doc,
            |_rhs, _name| Ok(()),
            None,
            None
        );
    };
    // `$blocks32`/`$blocks64`, when given, take the operands whole when
    // neither is broadcast -- see `shift_blocks!`.
    ($name:ident, $i32_fn:ident, $i64_fn:ident, $doc:literal, $check:expr,
     $blocks32:expr, $blocks64:expr) => {
        #[doc = $doc]
        pub fn $name(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
            let (lhs_cast, rhs_cast, dtype, output_shape) =
                coerce_and_broadcast(lhs, rhs, BinaryOpKind::Shift)?;
            let lhs_ref = lhs_cast.as_ref();
            let rhs_ref = rhs_cast.as_ref();
            let check: fn(&Tensor, &str) -> Result<()> = $check;

            let whole = lhs_ref.shape().dims() == output_shape.dims()
                && rhs_ref.shape().dims() == output_shape.dims();
            let blocks32: Option<ShiftBlocks<i32>> = $blocks32;
            let blocks64: Option<ShiftBlocks<i64>> = $blocks64;
            let pair32 = lhs_ref
                .data()
                .as_i32_slice()
                .zip(rhs_ref.data().as_i32_slice());
            let pair64 = lhs_ref
                .data()
                .as_i64_slice()
                .zip(rhs_ref.data().as_i64_slice());

            let output_data = match (dtype, whole, blocks32, blocks64, pair32, pair64) {
                (DataType::Int32, true, Some(op), _, Some((a, b)), _) => {
                    counted_shift_blocks(a, b, dtype, lhs.device(), op, stringify!($name))?
                }
                (DataType::Int64, true, _, Some(op), _, Some((a, b))) => {
                    counted_shift_blocks(a, b, dtype, lhs.device(), op, stringify!($name))?
                }
                (DataType::Int32, ..) => {
                    check(rhs_ref, stringify!($name))?;
                    broadcast_binary_arm!(
                        lhs_ref,
                        rhs_ref,
                        &output_shape,
                        as_i32_slice,
                        "i32",
                        $i32_fn
                    )
                }
                (DataType::Int64, ..) => {
                    check(rhs_ref, stringify!($name))?;
                    broadcast_binary_arm!(
                        lhs_ref,
                        rhs_ref,
                        &output_shape,
                        as_i64_slice,
                        "i64",
                        $i64_fn
                    )
                }
                (other, ..) => return Err(unexpected_float(stringify!($name), other)),
            };

            Ok(Tensor::new(
                Arc::new(output_data),
                output_shape,
                dtype,
                lhs.device(),
                false,
            ))
        }
    };
}

integer_op!(
    bitwise_left_shift,
    shl_i32,
    shl_i64,
    "Element-wise left shift. Counts at or past the dtype's width give 0.",
    check_shift_amounts,
    Some(shl_blocks_i32),
    Some(shl_blocks_i64)
);
integer_op!(
    bitwise_right_shift,
    shr_i32,
    shr_i64,
    "Element-wise arithmetic right shift, preserving sign. Counts at or past \
     the dtype's width give 0 for non-negative values and -1 for negative ones.",
    check_shift_amounts,
    Some(shr_blocks_i32),
    Some(shr_blocks_i64)
);

/// The greatest common divisor and the least common multiple, at both integer
/// widths.
///
/// Taken on the magnitudes, which is what makes the answer non-negative for
/// negative operands: a common divisor of `-12` and `8` is a common divisor of
/// `12` and `8`, and the convention every library follows is to report the
/// positive one.
///
/// By Stein's binary algorithm rather than Euclid's: the common power of two
/// comes off in one trailing-zero count, and every step after it is a
/// subtraction and a shift where Euclid's is an integer division, twenty to
/// forty cycles apiece. The divisor is the same number either way.
macro_rules! divisor_fns {
    ($gcd:ident, $lcm:ident, $ty:ty) => {
        #[inline(always)]
        fn $gcd(a: $ty, b: $ty) -> $ty {
            // `unsigned_abs` rather than `abs`, so the most negative value --
            // whose magnitude has no representation as a signed integer --
            // does not overflow on the way in.
            let mut x = a.unsigned_abs();
            let mut y = b.unsigned_abs();
            if x == 0 || y == 0 {
                // Every integer divides zero, so the other one is the answer.
                x |= y;
            } else {
                let shared = (x | y).trailing_zeros();
                x >>= x.trailing_zeros();
                loop {
                    // Both odd from here: their difference is even, and the
                    // factors of two in it are not common to both.
                    y >>= y.trailing_zeros();
                    if x > y {
                        std::mem::swap(&mut x, &mut y);
                    }
                    y -= x;
                    if y == 0 {
                        break;
                    }
                }
                x <<= shared;
            }
            // The one magnitude that cannot come back is the most negative
            // value's, and it can only survive here as `gcd(MIN, 0)`; the
            // saturating cast reports the largest representable divisor rather
            // than wrapping to a negative one.
            if x > <$ty>::MAX as _ {
                <$ty>::MAX
            } else {
                x as $ty
            }
        }

        #[inline(always)]
        fn $lcm(a: $ty, b: $ty) -> $ty {
            let divisor = $gcd(a, b);
            if divisor == 0 {
                // Every multiple of zero is zero, so zero is the least of them.
                return 0;
            }
            // Divide before multiplying: the product of two operands can leave
            // the dtype even when their multiple does not.
            (a / divisor).wrapping_mul(b).wrapping_abs()
        }
    };
}

divisor_fns!(gcd_i32, lcm_i32, i32);
divisor_fns!(gcd_i64, lcm_i64, i64);

integer_op!(
    gcd,
    gcd_i32,
    gcd_i64,
    "Element-wise greatest common divisor, always non-negative. `gcd(x, 0)` \
     is the magnitude of `x`, since every integer divides zero."
);
integer_op!(
    lcm,
    lcm_i32,
    lcm_i64,
    "Element-wise least common multiple, always non-negative. `lcm(x, 0)` is \
     0, since zero is the least of the multiples of zero."
);

/// Reduces a tensor of any dtype to the truth values the logical ops operate
/// on: `x != 0`, which is exactly what a cast to `bool` already means here.
fn as_truth_values(tensor: &Tensor) -> Result<Tensor> {
    tensor.astype(DataType::Bool)
}

/// `logical_and`, `logical_or` and `logical_xor`: the bitwise op of the same
/// name applied to both operands' truth values.
macro_rules! logical_op {
    ($name:ident, $bitwise:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
            // The device check belongs before the casts so a mismatch is
            // reported as one rather than as a failure to allocate on the wrong
            // device.
            if lhs.device() != rhs.device() {
                return Err(MinitensorError::device_mismatch(
                    format!("{:?}", lhs.device()),
                    format!("{:?}", rhs.device()),
                ));
            }
            $bitwise(&as_truth_values(lhs)?, &as_truth_values(rhs)?)
        }
    };
}

logical_op!(
    logical_and,
    bitwise_and,
    "Element-wise logical AND over truth values, giving a boolean tensor."
);
logical_op!(
    logical_or,
    bitwise_or,
    "Element-wise logical OR over truth values, giving a boolean tensor."
);
logical_op!(
    logical_xor,
    bitwise_xor,
    "Element-wise logical XOR over truth values, giving a boolean tensor."
);

/// Element-wise logical NOT over truth values, giving a boolean tensor.
///
/// Unlike [`bitwise_not`] this accepts floats, because it asks whether each
/// element is zero rather than what its bits are.
pub fn logical_not(tensor: &Tensor) -> Result<Tensor> {
    bitwise_not(&as_truth_values(tensor)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        device::Device,
        tensor::{Shape, TensorData},
    };

    fn bool_tensor(data: Vec<bool>, shape: Vec<usize>) -> Tensor {
        Tensor::new(
            Arc::new(TensorData::from_vec_bool(data, Device::cpu())),
            Shape::new(shape),
            DataType::Bool,
            Device::cpu(),
            false,
        )
    }

    fn i32_tensor(data: Vec<i32>) -> Tensor {
        let len = data.len();
        Tensor::new(
            Arc::new(TensorData::from_vec_i32(data, Device::cpu())),
            Shape::new(vec![len]),
            DataType::Int32,
            Device::cpu(),
            false,
        )
    }

    fn i64_tensor(data: Vec<i64>) -> Tensor {
        let len = data.len();
        Tensor::new(
            Arc::new(TensorData::from_vec_i64(data, Device::cpu())),
            Shape::new(vec![len]),
            DataType::Int64,
            Device::cpu(),
            false,
        )
    }

    fn f32_tensor(data: Vec<f32>) -> Tensor {
        let len = data.len();
        Tensor::new(
            Arc::new(TensorData::from_vec_f32(data, Device::cpu())),
            Shape::new(vec![len]),
            DataType::Float32,
            Device::cpu(),
            false,
        )
    }

    fn bools(tensor: &Tensor) -> Vec<bool> {
        tensor.data().as_bool_slice().unwrap().to_vec()
    }

    fn i32s(tensor: &Tensor) -> Vec<i32> {
        tensor.data().as_i32_slice().unwrap().to_vec()
    }

    fn i64s(tensor: &Tensor) -> Vec<i64> {
        tensor.data().as_i64_slice().unwrap().to_vec()
    }

    /// The branchless shifts and their AVX2 block path against the branchy
    /// definition they replaced, over every count to well past the width and
    /// the values where a shift is most likely to go wrong. The operands are
    /// equal-shape and longer than a vector, so the block kernel runs.
    #[test]
    fn shifts_agree_with_the_branchy_definition_at_every_count() {
        macro_rules! check {
            ($ty:ty, $tensor:ident, $read:ident) => {{
                let bits = <$ty>::BITS as $ty;
                let values = [0, 1, -1, 5, -5, <$ty>::MAX, <$ty>::MIN, 0x55, -0x55];
                let (mut lhs, mut rhs) = (Vec::new(), Vec::new());
                for count in 0..=(bits + 16) {
                    for &value in &values {
                        lhs.push(value);
                        rhs.push(count);
                    }
                }
                let left = |v: $ty, c: $ty| {
                    if c >= bits {
                        0
                    } else {
                        v.wrapping_shl(c as u32)
                    }
                };
                let right = |v: $ty, c: $ty| {
                    if c >= bits {
                        if v < 0 { -1 } else { 0 }
                    } else {
                        v.wrapping_shr(c as u32)
                    }
                };
                let want_left: Vec<$ty> = lhs.iter().zip(&rhs).map(|(&v, &c)| left(v, c)).collect();
                let want_right: Vec<$ty> =
                    lhs.iter().zip(&rhs).map(|(&v, &c)| right(v, c)).collect();
                let (a, b) = ($tensor(lhs), $tensor(rhs));
                assert_eq!($read(&bitwise_left_shift(&a, &b).unwrap()), want_left);
                assert_eq!($read(&bitwise_right_shift(&a, &b).unwrap()), want_right);
            }};
        }
        check!(i32, i32_tensor, i32s);
        check!(i64, i64_tensor, i64s);
    }

    #[test]
    fn test_bitwise_truth_tables_over_booleans() {
        let a = bool_tensor(vec![false, false, true, true], vec![4]);
        let b = bool_tensor(vec![false, true, false, true], vec![4]);

        assert_eq!(
            bools(&bitwise_and(&a, &b).unwrap()),
            vec![false, false, false, true]
        );
        assert_eq!(
            bools(&bitwise_or(&a, &b).unwrap()),
            vec![false, true, true, true]
        );
        assert_eq!(
            bools(&bitwise_xor(&a, &b).unwrap()),
            vec![false, true, true, false]
        );
        assert_eq!(
            bools(&bitwise_not(&a).unwrap()),
            vec![true, true, false, false]
        );
    }

    #[test]
    fn test_bitwise_over_integers_including_negatives() {
        let a = i32_tensor(vec![0b1100, -1, 5]);
        let b = i32_tensor(vec![0b1010, 0b0110, -1]);

        assert_eq!(i32s(&bitwise_and(&a, &b).unwrap()), vec![0b1000, 0b0110, 5]);
        assert_eq!(i32s(&bitwise_or(&a, &b).unwrap()), vec![0b1110, -1, -1]);
        assert_eq!(
            i32s(&bitwise_xor(&a, &b).unwrap()),
            vec![0b0110, !0b0110, -6]
        );
    }

    #[test]
    fn test_bitwise_promotes_and_broadcasts() {
        // A boolean paired with an integer promotes to that integer dtype, and
        // the shapes broadcast like every other binary op.
        let mask = bool_tensor(vec![true, false], vec![2, 1]);
        let values = i64_tensor(vec![7, 8]);
        let result = bitwise_and(&mask, &values).unwrap();

        assert_eq!(result.dtype(), DataType::Int64);
        assert_eq!(result.shape().dims(), &[2, 2]);
        assert_eq!(i64s(&result), vec![1, 0, 0, 0]);
    }

    #[test]
    fn test_bitwise_rejects_floats() {
        let a = f32_tensor(vec![1.0, 2.0]);
        let b = i32_tensor(vec![1, 2]);
        for result in [
            bitwise_and(&a, &b),
            bitwise_or(&a, &b),
            bitwise_xor(&b, &a),
            bitwise_left_shift(&a, &b),
            bitwise_right_shift(&b, &a),
        ] {
            assert!(result.is_err());
        }
        assert!(bitwise_not(&a).is_err());
    }

    #[test]
    fn test_shifts_agree_with_multiplication_and_division() {
        let values = i32_tensor(vec![1, 3, -3, 0]);
        let by_two = i32_tensor(vec![2, 2, 2, 2]);

        assert_eq!(
            i32s(&bitwise_left_shift(&values, &by_two).unwrap()),
            vec![4, 12, -12, 0]
        );
        // An arithmetic right shift floors, so -3 >> 2 is -1, not 0.
        assert_eq!(
            i32s(&bitwise_right_shift(&values, &by_two).unwrap()),
            vec![0, 0, -1, 0]
        );
    }

    /// The equal-shape shift checks its counts in the same pass that shifts,
    /// block by block, so a negative count has to be caught wherever it
    /// sits: in a run short enough to take one block on the calling thread,
    /// and in the last block of one long enough to be split across the pool.
    #[test]
    fn a_negative_count_is_refused_from_any_block() {
        let par = crate::ops::map::SIMD_PAR_THRESHOLD;
        for len in [3, par + 5] {
            let mut counts32 = vec![1i32; len];
            let mut counts64 = vec![1i64; len];
            counts32[len - 1] = -1;
            counts64[len - 1] = -1;
            let (v32, c32) = (i32_tensor(vec![1; len]), i32_tensor(counts32));
            let (v64, c64) = (i64_tensor(vec![1; len]), i64_tensor(counts64));
            for result in [
                bitwise_left_shift(&v32, &c32),
                bitwise_right_shift(&v32, &c32),
                bitwise_left_shift(&v64, &c64),
                bitwise_right_shift(&v64, &c64),
            ] {
                let message = result.unwrap_err().to_string();
                assert!(message.contains("non-negative shift counts"), "{message}");
            }
            // And a run with none shifts, every block of it.
            let fine = bitwise_left_shift(&v64, &i64_tensor(vec![2; len])).unwrap();
            assert!(i64s(&fine).iter().all(|&v| v == 4));
        }
    }

    #[test]
    fn test_shift_counts_at_and_past_the_dtype_width() {
        // Rust's own `<<` is undefined here: a panic under overflow checks, a
        // masked count without them. Both widths must converge instead.
        let values = i32_tensor(vec![1, -1, 6]);
        let wide = i32_tensor(vec![32, 32, 99]);
        assert_eq!(
            i32s(&bitwise_left_shift(&values, &wide).unwrap()),
            vec![0, 0, 0]
        );
        assert_eq!(
            i32s(&bitwise_right_shift(&values, &wide).unwrap()),
            vec![0, -1, 0]
        );

        let values64 = i64_tensor(vec![1, -1]);
        let wide64 = i64_tensor(vec![64, 64]);
        assert_eq!(
            i64s(&bitwise_left_shift(&values64, &wide64).unwrap()),
            vec![0, 0]
        );
        assert_eq!(
            i64s(&bitwise_right_shift(&values64, &wide64).unwrap()),
            vec![0, -1]
        );
        // 63 is the last count that still moves a bit rather than clearing it.
        let edge = i64_tensor(vec![1, 1]);
        let sixty_three = i64_tensor(vec![63, 63]);
        assert_eq!(
            i64s(&bitwise_left_shift(&edge, &sixty_three).unwrap()),
            vec![i64::MIN, i64::MIN]
        );
    }

    #[test]
    fn test_negative_shift_counts_are_rejected() {
        let values = i32_tensor(vec![1, 2]);
        let counts = i32_tensor(vec![1, -1]);
        assert!(bitwise_left_shift(&values, &counts).is_err());
        assert!(bitwise_right_shift(&values, &counts).is_err());
    }

    #[test]
    fn test_shift_rejects_two_booleans_but_allows_a_mixed_pair() {
        let mask = bool_tensor(vec![true, false], vec![2]);
        assert!(bitwise_left_shift(&mask, &mask).is_err());

        let counts = i64_tensor(vec![3, 3]);
        let shifted = bitwise_left_shift(&mask, &counts).unwrap();
        assert_eq!(shifted.dtype(), DataType::Int64);
        assert_eq!(i64s(&shifted), vec![8, 0]);
    }

    #[test]
    fn test_logical_ops_reduce_any_dtype_to_truth_values() {
        // Every non-zero float is true, NaN included; -0.0 is false.
        let a = f32_tensor(vec![0.0, -0.0, 2.5, f32::NAN]);
        let b = f32_tensor(vec![1.0, 0.0, 0.0, 1.0]);

        assert_eq!(
            bools(&logical_and(&a, &b).unwrap()),
            vec![false, false, false, true]
        );
        assert_eq!(
            bools(&logical_or(&a, &b).unwrap()),
            vec![true, false, true, true]
        );
        assert_eq!(
            bools(&logical_xor(&a, &b).unwrap()),
            vec![true, false, true, false]
        );
        assert_eq!(
            bools(&logical_not(&a).unwrap()),
            vec![true, true, false, false]
        );
    }

    #[test]
    fn test_logical_ops_broadcast_and_mix_dtypes() {
        let mask = bool_tensor(vec![true, false], vec![2, 1]);
        let values = i32_tensor(vec![0, 5]);
        let result = logical_and(&mask, &values).unwrap();

        assert_eq!(result.dtype(), DataType::Bool);
        assert_eq!(result.shape().dims(), &[2, 2]);
        assert_eq!(bools(&result), vec![false, true, false, false]);
    }

    #[test]
    fn test_logical_and_bitwise_agree_on_booleans() {
        // The logical ops are defined as the bitwise ones over truth values, so
        // on boolean input the two must be indistinguishable.
        let a = bool_tensor(vec![false, false, true, true], vec![4]);
        let b = bool_tensor(vec![false, true, false, true], vec![4]);

        assert_eq!(
            bools(&logical_and(&a, &b).unwrap()),
            bools(&bitwise_and(&a, &b).unwrap())
        );
        assert_eq!(
            bools(&logical_or(&a, &b).unwrap()),
            bools(&bitwise_or(&a, &b).unwrap())
        );
        assert_eq!(
            bools(&logical_xor(&a, &b).unwrap()),
            bools(&bitwise_xor(&a, &b).unwrap())
        );
        assert_eq!(
            bools(&logical_not(&a).unwrap()),
            bools(&bitwise_not(&a).unwrap())
        );
    }

    #[test]
    fn test_empty_and_mismatched_shapes() {
        let empty = i32_tensor(vec![]);
        let result = bitwise_and(&empty, &empty).unwrap();
        assert_eq!(result.shape().dims(), &[0]);
        assert!(i32s(&result).is_empty());

        let a = i32_tensor(vec![1, 2, 3]);
        let b = i32_tensor(vec![1, 2]);
        assert!(bitwise_or(&a, &b).is_err());
        assert!(logical_or(&a, &b).is_err());
    }

    #[test]
    fn gcd_and_lcm_match_euclid_at_both_widths() {
        // Every sign pairing, plus the zeros, at i64 and i32.
        let pairs: [(i64, i64); 10] = [
            (12, 8),
            (-12, 8),
            (12, -8),
            (-12, -8),
            (0, 5),
            (5, 0),
            (0, 0),
            (17, 5),
            (270, 192),
            (1, 1),
        ];
        let expected_gcd = [4i64, 4, 4, 4, 5, 5, 0, 1, 6, 1];
        let expected_lcm = [24i64, 24, 24, 24, 0, 0, 0, 85, 8640, 1];

        let lhs: Vec<i64> = pairs.iter().map(|p| p.0).collect();
        let rhs: Vec<i64> = pairs.iter().map(|p| p.1).collect();
        let a = i64_tensor(lhs.clone());
        let b = i64_tensor(rhs.clone());
        assert_eq!(
            gcd(&a, &b).unwrap().data().as_i64_slice().unwrap(),
            &expected_gcd
        );
        assert_eq!(
            lcm(&a, &b).unwrap().data().as_i64_slice().unwrap(),
            &expected_lcm
        );

        let narrow_lhs: Vec<i32> = lhs.iter().map(|&v| v as i32).collect();
        let narrow_rhs: Vec<i32> = rhs.iter().map(|&v| v as i32).collect();
        let a = i32_tensor(narrow_lhs);
        let b = i32_tensor(narrow_rhs);
        let expected: Vec<i32> = expected_gcd.iter().map(|&v| v as i32).collect();
        assert_eq!(
            gcd(&a, &b).unwrap().data().as_i32_slice().unwrap(),
            &expected[..]
        );
    }

    /// Stein's algorithm has to find Euclid's divisor, every time: across
    /// signs, powers of two shared and not, the zeros and both extremes.
    #[test]
    fn the_binary_gcd_agrees_with_euclid() {
        fn euclid(a: i64, b: i64) -> u64 {
            let (mut x, mut y) = (a.unsigned_abs(), b.unsigned_abs());
            while y != 0 {
                (x, y) = (y, x % y);
            }
            x
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut values: Vec<i64> = vec![0, 1, -1, 2, -2, 48, -48, 1 << 40, i64::MAX, i64::MIN];
        for _ in 0..400 {
            let raw = next();
            // Mixed magnitudes, with a shared power of two now and then.
            values.push(((raw >> (raw % 60)) as i64) << (raw % 7));
        }
        let wide: Vec<(i64, i64)> = values
            .iter()
            .flat_map(|&a| values.iter().step_by(7).map(move |&b| (a, b)))
            .collect();
        for &(a, b) in &wide {
            let want = euclid(a, b).min(i64::MAX as u64) as i64;
            assert_eq!(gcd_i64(a, b), want, "gcd({a}, {b})");
            let (a32, b32) = (a as i32, b as i32);
            let want32 = euclid(a32 as i64, b32 as i64).min(i32::MAX as u64) as i32;
            assert_eq!(gcd_i32(a32, b32), want32, "gcd({a32}, {b32})");
        }
    }

    #[test]
    fn gcd_survives_the_value_with_no_positive_magnitude() {
        // `i64::MIN.abs()` overflows, so the magnitudes are taken unsigned.
        let a = i64_tensor(vec![i64::MIN, i64::MIN, i64::MIN]);
        let b = i64_tensor(vec![0, 2, i64::MIN]);
        let got = gcd(&a, &b).unwrap();
        let values = got.data().as_i64_slice().unwrap();
        // gcd(MIN, 0) is |MIN|, which no i64 can hold; the largest one is
        // reported instead of a wrapped negative.
        assert_eq!(values[0], i64::MAX);
        assert_eq!(values[1], 2);
        assert_eq!(values[2], i64::MAX);
        assert!(
            values.iter().all(|&v| v >= 0),
            "a divisor is never negative"
        );
    }

    #[test]
    fn gcd_and_lcm_broadcast_and_promote_like_the_shifts() {
        let a = i32_tensor(vec![12, 18]);
        let b = i64_tensor(vec![8]);
        let got = gcd(&a, &b).unwrap();
        assert_eq!(got.dtype(), DataType::Int64);
        assert_eq!(got.data().as_i64_slice().unwrap(), &[4, 2]);
    }

    #[test]
    fn gcd_and_lcm_refuse_floats_and_booleans() {
        let floats = Tensor::new(
            Arc::new(TensorData::from_vec_f64(vec![1.0, 2.0], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Float64,
            Device::cpu(),
            false,
        );
        let booleans = Tensor::new(
            Arc::new(TensorData::from_vec_bool(vec![true, false], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Bool,
            Device::cpu(),
            false,
        );
        assert!(gcd(&floats, &floats).is_err());
        assert!(lcm(&floats, &floats).is_err());
        // Two truth values have no divisors, the same reason they have no bits
        // to shift.
        assert!(gcd(&booleans, &booleans).is_err());
    }

    #[test]
    fn bitwise_count_counts_the_magnitude_not_the_representation() {
        // The same value at two widths has to give the same answer, which is
        // only true because the count is taken of the absolute value: the
        // two's complement of -3 has 31 set bits at int32 and 63 at int64.
        assert_eq!(
            i32s(&bitwise_count(&i32_tensor(vec![-8, -3, -1, 0, 1, 2, 7, 255])).unwrap()),
            vec![1, 2, 1, 0, 1, 1, 3, 8]
        );
        assert_eq!(
            i32s(&bitwise_count(&i64_tensor(vec![-8, -3, -1, 0, 1, 2, 7, 255])).unwrap()),
            vec![1, 2, 1, 0, 1, 1, 3, 8]
        );

        // The most negative value of each width: its magnitude is one past
        // what the signed type holds, so `abs` would overflow here and only
        // here. It is a single set bit.
        assert_eq!(
            i32s(&bitwise_count(&i32_tensor(vec![i32::MIN])).unwrap()),
            vec![1]
        );
        assert_eq!(
            i32s(&bitwise_count(&i64_tensor(vec![i64::MIN])).unwrap()),
            vec![1]
        );

        // A truth value is one bit, and floats have no bits to count.
        assert_eq!(
            i32s(&bitwise_count(&bool_tensor(vec![true, false], vec![2])).unwrap()),
            vec![1, 0]
        );
        assert!(bitwise_count(&f32_tensor(vec![1.0])).is_err());
    }

    #[test]
    fn bitwise_count_answers_int32_whatever_went_in() {
        // The count is at most 64, so carrying it at the input's width would
        // cost eight bytes an element to say nothing more.
        let counted = bitwise_count(&i64_tensor(vec![7, 15])).unwrap();
        assert_eq!(counted.dtype(), DataType::Int32);
        assert_eq!(counted.shape().dims(), &[2]);
        assert!(!counted.requires_grad());
    }

    #[test]
    fn lcm_divides_before_multiplying() {
        // The product of these two leaves i64; their least common multiple
        // does not, and only the ordering of the arithmetic keeps it.
        let a = i64_tensor(vec![4_000_000_000]);
        let b = i64_tensor(vec![6_000_000_000]);
        assert_eq!(
            lcm(&a, &b).unwrap().data().as_i64_slice().unwrap(),
            &[12_000_000_000]
        );
    }
}
