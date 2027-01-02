// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::{
    error::{MinitensorError, Result},
    tensor::{DataType, Shape, Tensor},
};
use std::borrow::Cow;

/// Binary operation kinds that influence dtype promotion rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOpKind {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Rem,
    Maximum,
    Minimum,
    /// `&`, `|`, `^`: integers and booleans only, result in the promoted dtype.
    Bitwise,
    /// `<<`, `>>`: integers only, result in the promoted dtype.
    Shift,
    /// `**`: promotes like the other arithmetic, integers included. Unlike
    /// subtraction and the remainders, every boolean result of `x ** y` is
    /// itself a boolean (`0 ** 0` is 1), so two booleans need no rejection.
    Pow,
}

/// The incoming gradient times one partial derivative, `g ∂out/∂lhs` or
/// `g ∂out/∂rhs` as a function of the two operands and `g`, rounded once,
/// at each width.
pub type ChainedPartial = (fn(f32, f32, f32) -> f32, fn(f64, f64, f64) -> f64);

/// [`ChainedPartial`]s for both operands: for an op whose partials its
/// backward pass would otherwise round and then multiply.
pub type ChainedPartials = [ChainedPartial; 2];

/// Cast the two operands using the promotion rules for the supplied binary operation.
pub fn coerce_binary_operands<'a>(
    lhs: &'a Tensor,
    rhs: &'a Tensor,
    op: BinaryOpKind,
) -> Result<(Cow<'a, Tensor>, Cow<'a, Tensor>, DataType)> {
    let result_dtype = result_dtype_for_binary_op(lhs.dtype(), rhs.dtype(), op)?;
    let lhs_cast = cast_tensor_to_dtype(lhs, result_dtype)?;
    let rhs_cast = cast_tensor_to_dtype(rhs, result_dtype)?;
    Ok((lhs_cast, rhs_cast, result_dtype))
}

/// The preamble every non-differentiable binary op shares: reject a device
/// mismatch, promote both operands to the result dtype, and work out the
/// broadcast output shape.
///
/// Differentiable ops keep their own copy because the graph bookkeeping they
/// interleave (the zero-element early return in particular) has to happen
/// between these steps.
pub fn coerce_and_broadcast<'a>(
    lhs: &'a Tensor,
    rhs: &'a Tensor,
    op: BinaryOpKind,
) -> Result<(Cow<'a, Tensor>, Cow<'a, Tensor>, DataType, Shape)> {
    if lhs.device() != rhs.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", lhs.device()),
            format!("{:?}", rhs.device()),
        ));
    }

    let (lhs_cast, rhs_cast, dtype) = coerce_binary_operands(lhs, rhs, op)?;
    let output_shape = lhs_cast.shape().broadcast_with(rhs_cast.shape())?;
    Ok((lhs_cast, rhs_cast, dtype, output_shape))
}

fn cast_tensor_to_dtype<'a>(tensor: &'a Tensor, dtype: DataType) -> Result<Cow<'a, Tensor>> {
    if tensor.dtype() == dtype {
        Ok(Cow::Borrowed(tensor))
    } else {
        Ok(Cow::Owned(tensor.astype(dtype)?))
    }
}

pub(crate) fn result_dtype_for_binary_op(
    lhs: DataType,
    rhs: DataType,
    op: BinaryOpKind,
) -> Result<DataType> {
    use BinaryOpKind::*;
    match op {
        Add | Mul | Maximum | Minimum | Pow => Ok(promote_arithmetic_dtype(lhs, rhs)),
        // These three are undefined only when the *result* would be boolean,
        // which happens exactly when both operands are. A bool paired with a
        // number promotes to that number's dtype and the operation is ordinary
        // arithmetic from there -- `count - mask` is the natural reading, and
        // what `+`, `*` and `/` already do here. Testing the
        // operands instead of the promoted type rejected those mixed pairs too.
        Sub => {
            let promoted = promote_arithmetic_dtype(lhs, rhs);
            if promoted == DataType::Bool {
                Err(MinitensorError::invalid_operation(
                    "Subtraction is not defined for two boolean tensors; use `ne` \
                     (logical xor) for the difference between them, or cast one \
                     operand to a numeric dtype first",
                ))
            } else {
                Ok(promoted)
            }
        }
        Div => Ok(promote_division_dtype(lhs, rhs)),
        // A bit pattern is what these operate on, so a float operand has
        // nothing to offer them.
        Bitwise => {
            reject_float_operand(lhs, rhs, "Bitwise AND, OR and XOR")?;
            Ok(promote_arithmetic_dtype(lhs, rhs))
        }
        // Shifting additionally needs somewhere for the shifted bits to go, and
        // a boolean has one bit. `mask << 1` promotes to whatever the shift
        // count is; only two booleans leave no integer result type.
        Shift => {
            reject_float_operand(lhs, rhs, "Bit shifts")?;
            let promoted = promote_arithmetic_dtype(lhs, rhs);
            if promoted == DataType::Bool {
                Err(MinitensorError::invalid_operation(
                    "Bit shifts are not defined for two boolean tensors; cast one \
                     operand to an integer dtype first",
                ))
            } else {
                Ok(promoted)
            }
        }
        // Unlike true division, floor division and remainder keep integer
        // operands integral (Python's semantics).
        FloorDiv | Rem => {
            let promoted = promote_arithmetic_dtype(lhs, rhs);
            if promoted == DataType::Bool {
                Err(MinitensorError::invalid_operation(
                    "Floor division and remainder are not defined for two boolean \
                     tensors; cast one operand to a numeric dtype first",
                ))
            } else {
                Ok(promoted)
            }
        }
    }
}

fn reject_float_operand(lhs: DataType, rhs: DataType, what: &str) -> Result<()> {
    if lhs.is_float() || rhs.is_float() {
        return Err(MinitensorError::invalid_operation(format!(
            "{what} are only defined for boolean and integer tensors, got {lhs} and {rhs}"
        )));
    }
    Ok(())
}

pub(crate) fn promote_arithmetic_dtype(lhs: DataType, rhs: DataType) -> DataType {
    use DataType::*;

    match (lhs, rhs) {
        (Bool, Bool) => Bool,
        (Bool, other) => other,
        (other, Bool) => other,
        (Float64, _) | (_, Float64) => Float64,
        (Float32, _) | (_, Float32) => Float32,
        (Int64, _) | (_, Int64) => Int64,
        (Int32, Int32) => Int32,
    }
}

/// The dtype of `lhs / rhs`, which is always a float.
///
/// A float operand decides it, as it does for the other arithmetic: an integer
/// takes the float's width. Two integers widen the way every other op with a
/// real answer widens them -- `int32` to `float32`, `int64` to `float64`, the
/// width `mean` gives -- so `x.sum() / n` and `x.mean()` land in the same dtype.
/// Dividing two `int64` tensors into `float32` lost every integer above 2^24
/// that `mean` of the same values kept.
pub(crate) fn promote_division_dtype(lhs: DataType, rhs: DataType) -> DataType {
    use DataType::*;
    match (lhs, rhs) {
        (Float64, _) | (_, Float64) => Float64,
        (Float32, _) | (_, Float32) => Float32,
        (Int64, _) | (_, Int64) => Float64,
        _ => Float32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_promote_arithmetic_types() {
        assert_eq!(
            promote_arithmetic_dtype(DataType::Int32, DataType::Float32),
            DataType::Float32
        );
        assert_eq!(
            promote_arithmetic_dtype(DataType::Int32, DataType::Int64),
            DataType::Int64
        );
        assert_eq!(
            promote_arithmetic_dtype(DataType::Bool, DataType::Int32),
            DataType::Int32
        );
        assert_eq!(
            promote_arithmetic_dtype(DataType::Bool, DataType::Bool),
            DataType::Bool
        );
    }

    #[test]
    fn test_promote_division_types() {
        assert_eq!(
            promote_division_dtype(DataType::Int32, DataType::Int32),
            DataType::Float32
        );
        assert_eq!(
            promote_division_dtype(DataType::Float64, DataType::Int64),
            DataType::Float64
        );
        // Two integers widen by width, as `mean` does; a float operand wins.
        assert_eq!(
            promote_division_dtype(DataType::Int64, DataType::Int64),
            DataType::Float64
        );
        assert_eq!(
            promote_division_dtype(DataType::Int32, DataType::Int64),
            DataType::Float64
        );
        assert_eq!(
            promote_division_dtype(DataType::Int64, DataType::Float32),
            DataType::Float32
        );
        assert_eq!(
            promote_division_dtype(DataType::Bool, DataType::Bool),
            DataType::Float32
        );
    }

    #[test]
    fn test_floor_div_and_rem_keep_integers_and_reject_bool() {
        // Unlike true division, // and % keep integer operands integral.
        assert_eq!(
            result_dtype_for_binary_op(DataType::Int64, DataType::Int64, BinaryOpKind::FloorDiv)
                .unwrap(),
            DataType::Int64
        );
        assert_eq!(
            result_dtype_for_binary_op(DataType::Int32, DataType::Int32, BinaryOpKind::Rem)
                .unwrap(),
            DataType::Int32
        );
        assert_eq!(
            result_dtype_for_binary_op(DataType::Int64, DataType::Float32, BinaryOpKind::FloorDiv)
                .unwrap(),
            DataType::Float32
        );
        // A boolean paired with a number promotes and divides like that number;
        // only two booleans have no result type to land in.
        assert_eq!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Int32, BinaryOpKind::FloorDiv)
                .unwrap(),
            DataType::Int32
        );
        assert_eq!(
            result_dtype_for_binary_op(DataType::Float32, DataType::Bool, BinaryOpKind::Rem)
                .unwrap(),
            DataType::Float32
        );
        assert!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Bool, BinaryOpKind::FloorDiv)
                .is_err()
        );
        assert!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Bool, BinaryOpKind::Rem).is_err()
        );
    }

    #[test]
    fn test_bitwise_and_shift_promotion() {
        // `&`, `|`, `^` promote like `+` over the dtypes they accept.
        assert_eq!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Bool, BinaryOpKind::Bitwise)
                .unwrap(),
            DataType::Bool
        );
        assert_eq!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Int32, BinaryOpKind::Bitwise)
                .unwrap(),
            DataType::Int32
        );
        assert_eq!(
            result_dtype_for_binary_op(DataType::Int32, DataType::Int64, BinaryOpKind::Bitwise)
                .unwrap(),
            DataType::Int64
        );
        // Shifts agree with them everywhere a result type exists...
        assert_eq!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Int64, BinaryOpKind::Shift)
                .unwrap(),
            DataType::Int64
        );
        // ...and part company only on two booleans, which have no bits to move.
        assert!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Bool, BinaryOpKind::Shift)
                .is_err()
        );
        // Floats are out for both.
        for float in [DataType::Float32, DataType::Float64] {
            for kind in [BinaryOpKind::Bitwise, BinaryOpKind::Shift] {
                assert!(result_dtype_for_binary_op(float, DataType::Int64, kind).is_err());
                assert!(result_dtype_for_binary_op(DataType::Int64, float, kind).is_err());
            }
        }
    }

    #[test]
    fn test_sub_rejects_only_two_booleans() {
        // `mask - mask` has no numeric result type, but `count - mask` does.
        // Guarding on the operand dtypes
        // instead of the promoted one rejected the mixed pairs as well, even
        // though `+`, `*` and `/` accepted exactly the same operands.
        assert!(
            result_dtype_for_binary_op(DataType::Bool, DataType::Bool, BinaryOpKind::Sub).is_err()
        );
        for other in [
            DataType::Int32,
            DataType::Int64,
            DataType::Float32,
            DataType::Float64,
        ] {
            assert_eq!(
                result_dtype_for_binary_op(DataType::Bool, other, BinaryOpKind::Sub).unwrap(),
                other
            );
            assert_eq!(
                result_dtype_for_binary_op(other, DataType::Bool, BinaryOpKind::Sub).unwrap(),
                other
            );
            // and it agrees with the other arithmetic operators on those pairs
            assert_eq!(
                result_dtype_for_binary_op(other, DataType::Bool, BinaryOpKind::Sub).unwrap(),
                result_dtype_for_binary_op(other, DataType::Bool, BinaryOpKind::Add).unwrap()
            );
        }
    }
}
