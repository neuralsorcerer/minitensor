// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Tensors of numbers by the type of their elements, and in float64 and back.
//!
//! A kernel built for each float dtype is called for a tensor's own through
//! [`with_float_type`]. One built once for every dtype reads its operands as
//! the float64s that hold them -- an integer past 2^53 as the two whose sum it
//! is -- rounds each result to the float dtype by the [`Nearest`] it is handed,
//! and gives it as a float64 again.

use crate::{
    device::Device,
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_sum::{Nearest, Reals},
            extended::Pair,
            rounded_once::{Target, split_int64},
        },
        map::{SIMD_PAR_CHUNK, par_all_chunk},
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

/// Evaluates `$body`, a [`Result`], with `$ty` standing for the type of the
/// elements a tensor of the float `$dtype` has: an internal error of any other
/// dtype, which a caller has seen to by then.
macro_rules! with_float_type {
    ($dtype:expr, $ty:ident => $body:expr) => {
        match $dtype {
            $crate::tensor::DataType::Float32 => {
                type $ty = f32;
                $body
            }
            $crate::tensor::DataType::Float64 => {
                type $ty = f64;
                $body
            }
            other @ ($crate::tensor::DataType::Int32
            | $crate::tensor::DataType::Int64
            | $crate::tensor::DataType::Bool) => Err($crate::ops::floats::not_float(other)),
        }
    };
}
pub(crate) use with_float_type;

pub(crate) use crate::ops::arithmetic::exact_sum::Floats;

/// The error of taking a tensor of `dtype` for one of floats.
#[cold]
pub(crate) fn not_float(dtype: DataType) -> MinitensorError {
    MinitensorError::internal_error(format!("a float tensor was expected, got one of {dtype}"))
}

impl<'a> Floats<'a> {
    /// The values of a contiguous float `tensor`.
    pub(crate) fn of(tensor: &'a Tensor) -> Result<Self> {
        let data = tensor.data();
        let narrow = data.as_f32_slice().map(Self::Narrow);
        (narrow.or_else(|| data.as_f64_slice().map(Self::Wide)))
            .ok_or_else(|| MinitensorError::internal_error("a tensor without its float slice"))
    }
}

/// The values of a contiguous tensor of numbers, integers among them.
#[derive(Clone, Copy)]
pub(crate) enum Numbers<'a> {
    Floats(Floats<'a>),
    Int32(&'a [i32]),
    Int64(&'a [i64]),
}

impl<'a> Numbers<'a> {
    pub(crate) fn of(tensor: &'a Tensor) -> Result<Self> {
        match tensor.dtype() {
            DataType::Int32 => tensor.values().map(Self::Int32),
            DataType::Int64 => tensor.values().map(Self::Int64),
            DataType::Float32 | DataType::Float64 => Floats::of(tensor).map(Self::Floats),
            DataType::Bool => Err(MinitensorError::internal_error(
                "a tensor of numbers was expected, got one of booleans",
            )),
        }
    }

    fn len(self) -> usize {
        match self {
            Self::Floats(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Int64(values) => values.len(),
        }
    }

    /// The number at `place`, exactly: the float64 nearest it and what that
    /// leaves.
    #[inline(always)]
    pub(crate) fn at(self, place: usize) -> Pair {
        match self {
            Self::Floats(values) => Pair(values.at(place), 0.0),
            Self::Int32(values) => Pair(f64::from(values[place]), 0.0),
            Self::Int64(values) => {
                let (high, low) = split_int64(values[place]);
                Pair(high, low)
            }
        }
    }

    /// The numbers at `places`, each exactly.
    pub(crate) fn span(self, places: Range<usize>) -> Held<'a> {
        let (high, low) = match self {
            Self::Floats(values) => (values.span(places), None),
            Self::Int32(values) => (values[places].iter().map(|&v| f64::from(v)).collect(), None),
            Self::Int64(values) => {
                let parts = values[places].iter().map(|&v| split_int64(v));
                let past = parts.clone().any(|(_, low)| low != 0.0);
                (
                    parts.clone().map(|(high, _)| high).collect(),
                    past.then(|| parts.map(|(_, low)| low).collect()),
                )
            }
        };
        Held { high, low }
    }

    /// Every number, each exactly.
    pub(crate) fn all(self) -> Held<'a> {
        self.span(0..self.len())
    }
}

/// Numbers of a tensor in float64, each exactly: what a kernel takes as
/// [`Reals`].
pub(crate) struct Held<'a> {
    high: Cow<'a, [f64]>,
    low: Option<Vec<f64>>,
}

impl Held<'_> {
    /// The float64 nearest each number, and what these leave of the numbers
    /// where some are not float64s themselves.
    pub(crate) fn parts(&self) -> (&[f64], Option<&[f64]>) {
        (&self.high, self.low.as_deref())
    }
}

impl<'a> From<&'a Held<'_>> for Reals<'a> {
    fn from(held: &'a Held<'_>) -> Self {
        let (high, low) = held.parts();
        Self::of(high, low)
    }
}

/// The float dtype `op`, a function whose answer is a real number, gives it in
/// for numbers of `dtype`: float32 for an int32 as for a float32, and float64
/// for an int64. Booleans, which are no numbers, are refused.
pub(crate) fn real_dtype(op: &str, dtype: DataType) -> Result<DataType> {
    match dtype {
        DataType::Float32 | DataType::Int32 => Ok(DataType::Float32),
        DataType::Float64 | DataType::Int64 => Ok(DataType::Float64),
        DataType::Bool => Err(takes_numbers(op)),
    }
}

/// The error of `op`, which takes numbers, for a tensor of booleans.
#[cold]
pub(crate) fn takes_numbers(op: &str) -> MinitensorError {
    MinitensorError::invalid_operation(format!(
        "{op}() takes a tensor of numbers, got one of booleans"
    ))
}

/// The numbers of `tensor`, outside the graph, as floats of `dtype` where each
/// of them is sure to be one -- floats of its width at the most, and integers
/// less than 2^24 from zero for float32, or 2^53 for float64 -- and otherwise,
/// with one among them that may not be, as they are: for a kernel that takes
/// [`Numbers`], or integers by how far they lie apart ([`depth_below`]).
pub(crate) fn floats_where_exact(tensor: &Tensor, dtype: DataType) -> Result<Tensor> {
    let narrow = is_narrow(dtype);
    let digits = if narrow {
        f32::MANTISSA_DIGITS
    } else {
        f64::MANTISSA_DIGITS
    };
    // Whether each value `v` has `0 <= v + 2^digits < 2^(digits + 1)`: whether
    // no bit above those is set in any of the sums, wrapped where they must.
    macro_rules! within {
        ($signed:ty, $bits:ty) => {
            par_all_chunk(tensor.values::<$signed>()?, SIMD_PAR_CHUNK, &|block| {
                let sums = (block.iter()).map(|&v| v.wrapping_add(1 << digits) as $bits);
                sums.fold(0, |all, sum| all | sum) >> (digits + 1) == 0
            })
        };
    }
    let exact = match tensor.dtype() {
        DataType::Float32 => true,
        DataType::Float64 => !narrow,
        DataType::Int32 => !narrow || within!(i32, u32),
        DataType::Int64 => within!(i64, u64),
        DataType::Bool => false,
    };
    let numbers = tensor.detach();
    if exact && numbers.dtype() != dtype {
        numbers.astype(dtype)
    } else {
        Ok(numbers)
    }
}

/// How far an integer lies below `top`, the largest of those it is among: past
/// an `i64` as a difference of two, but a `u64`.
pub(crate) fn depth_below(top: i64, value: i64) -> u64 {
    top.wrapping_sub(value) as u64
}

/// The number up to which each whole one is a float of `T`.
pub(crate) fn exact_up_to<T: Target>() -> u64 {
    1 << T::DIGITS
}

/// Minus `depth`, or minus the number up to which each whole one is a `T`
/// ([`exact_up_to`]) where it lies past that: the exponent of an integer that far
/// below the largest, whose own is zero. The exponential of either is as much a
/// nothing beside one.
pub(crate) fn exponent_at<T: Target>(depth: u64) -> T {
    T::narrow(-(depth.min(exact_up_to::<T>()) as f64))
}

/// Whether a float `dtype` is the one narrower than float64. Any other counts
/// as float64, whose elements a kernel built once for both reads and gives.
fn is_narrow(dtype: DataType) -> bool {
    match dtype {
        DataType::Float32 => true,
        DataType::Float64 | DataType::Int32 | DataType::Int64 | DataType::Bool => false,
    }
}

/// How a kernel built once for both dtypes rounds to a float `dtype`.
pub(crate) fn nearest_for(dtype: DataType) -> Nearest {
    if is_narrow(dtype) {
        Nearest::of::<f32>()
    } else {
        Nearest::of::<f64>()
    }
}

/// `value` as a float `dtype` holds it.
pub(crate) fn in_dtype(value: f64, dtype: DataType) -> f64 {
    if is_narrow(dtype) {
        f64::from(value as f32)
    } else {
        value
    }
}

/// `values`, each one the float `dtype` holds, as a tensor of that dtype.
#[inline(never)]
pub(crate) fn float_tensor(
    values: Vec<f64>,
    shape: Shape,
    (dtype, device): (DataType, Device),
) -> Result<Tensor> {
    let data = Arc::new(TensorData::from_vec_f64(values, device));
    Tensor::new(data, shape, DataType::Float64, device, false).astype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorElement;
    use crate::test_support::tensor_of;

    /// The dtype `values` come back in as floats of `dtype`.
    fn taken<I: TensorElement>(values: &[I], dtype: DataType) -> DataType {
        let integers = tensor_of(values.to_vec(), vec![values.len()], false);
        floats_where_exact(&integers, dtype).unwrap().dtype()
    }

    /// Integers become floats where every one of them is sure to be one, and
    /// stay as they are where any may not be, wherever among them it stands.
    #[test]
    fn integers_become_floats_where_each_is_one() {
        use DataType::{Float32, Float64, Int32, Int64};
        let (single, double) = (1i32 << 24, 1i64 << 53);
        assert_eq!(taken(&[0, single - 1, -single], Float32), Float32);
        for past in [single + 1, -single - 1, i32::MIN, i32::MAX] {
            assert_eq!(taken(&[1, 2, past], Float32), Int32, "{past}");
            assert_eq!(taken(&[1, 2, past], Float64), Float64, "{past}");
        }
        assert_eq!(taken(&[0, double - 1, -double], Float64), Float64);
        for past in [double + 1, -double - 1, i64::MIN, i64::MAX] {
            assert_eq!(taken(&[past, 1, 2], Float64), Int64, "{past}");
        }
        let mut many = vec![7i64; 300_000];
        assert_eq!(taken(&many, Float64), Float64);
        many[299_999] = double + 1;
        assert_eq!(taken(&many, Float64), Int64);
        // What a float of the dtype does not hold is left as it is too.
        assert_eq!(taken(&[1.5f32], Float64), Float64);
        assert_eq!(taken(&[1.5f64], Float32), Float64);
        assert_eq!(taken(&[true], Float32), DataType::Bool);
    }

    /// Both parts of a number together are the number, wherever float64 rounds
    /// it.
    #[test]
    fn a_number_past_float64_keeps_what_rounding_leaves() {
        let past = (1i64 << 53) + 1;
        let longs = vec![0, -7, past, -past, i64::MAX, i64::MIN, i64::MIN + 1];
        let tensor = tensor_of(longs.clone(), vec![longs.len()], false);
        let numbers = Numbers::of(&tensor).unwrap();
        let all = numbers.all();
        let (high, low) = all.parts();
        for (place, &value) in longs.iter().enumerate() {
            let number = numbers.at(place);
            assert_eq!(number.0 as i128 + number.1 as i128, i128::from(value));
            assert_eq!(number, Pair(value as f64, low.unwrap()[place]));
            assert_eq!(high[place], number.0);
        }
        // Of those that are floats there is nothing left.
        assert!(numbers.span(0..2).parts().1.is_none());
    }

    #[test]
    fn the_depth_of_an_integer_is_exact_however_far() {
        let deepest = depth_below(i64::MAX, i64::MIN);
        assert_eq!((deepest, depth_below(-3, -10)), (u64::MAX, 7));
        assert_eq!((exponent_at::<f32>(7), exponent_at::<f64>(7)), (-7.0, -7.0));
        let single = 1u64 << 24;
        assert_eq!(
            (exact_up_to::<f32>(), exact_up_to::<f64>()),
            (single, 1 << 53)
        );
        assert_eq!(exponent_at::<f32>(single - 1), 1.0 - single as f32);
        assert_eq!(exponent_at::<f32>(single + 1), -(single as f32));
        assert_eq!(exponent_at::<f64>(deepest), -(2f64.powi(53)));
    }
}
