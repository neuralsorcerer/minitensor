// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Float tensors in float64 and back: what a kernel built once for both
//! dtypes takes and gives.
//!
//! Such a kernel reads its operands as the float64s that hold them, rounds
//! each result to the dtype by the [`Nearest`] it is handed, and gives it as
//! a float64 again.

use crate::{
    device::Device,
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::Nearest,
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

/// The values of a contiguous float tensor.
#[derive(Clone, Copy)]
pub(crate) enum Floats<'a> {
    Narrow(&'a [f32]),
    Wide(&'a [f64]),
}

impl<'a> Floats<'a> {
    pub(crate) fn of(tensor: &'a Tensor) -> Result<Self> {
        let data = tensor.data();
        let narrow = data.as_f32_slice().map(Self::Narrow);
        (narrow.or_else(|| data.as_f64_slice().map(Self::Wide)))
            .ok_or_else(|| MinitensorError::internal_error("a tensor without its float slice"))
    }

    /// The values at `places` in float64, float64s as they lie.
    pub(crate) fn span(self, places: Range<usize>) -> Cow<'a, [f64]> {
        match self {
            Self::Narrow(values) => values[places].iter().map(|&v| f64::from(v)).collect(),
            Self::Wide(values) => Cow::Borrowed(&values[places]),
        }
    }

    /// Every value in float64, float64s as they lie.
    pub(crate) fn all(self) -> Cow<'a, [f64]> {
        let len = match self {
            Self::Narrow(values) => values.len(),
            Self::Wide(values) => values.len(),
        };
        self.span(0..len)
    }
}

/// How a kernel built once for both dtypes rounds to a float `dtype`.
pub(crate) fn nearest_for(dtype: DataType) -> Nearest {
    if dtype == DataType::Float32 {
        Nearest::of::<f32>()
    } else {
        Nearest::of::<f64>()
    }
}

/// `value` as a float `dtype` holds it.
pub(crate) fn held(value: f64, dtype: DataType) -> f64 {
    if dtype == DataType::Float32 {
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
