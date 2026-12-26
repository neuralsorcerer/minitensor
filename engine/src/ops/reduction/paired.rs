// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Two tensors read slice beside slice.

use super::runs_impl::slabs_of;
use crate::{
    error::{MinitensorError, Result},
    tensor::{DataType, Shape, Tensor},
};

/// Two tensors of one shape and float dtype made contiguous, how they lie along
/// `dim`, as [`slabs_of`] has it, and their shape without it: that of the pairs
/// of slices.
pub(super) fn paired_slices(
    a: &Tensor,
    b: &Tensor,
    dim: usize,
    name: &str,
) -> Result<([Tensor; 2], [usize; 2], Shape)> {
    check_pair(a, b, name)?;
    if a.shape() != b.shape() || dim >= a.ndim() {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} takes two tensors of one shape and an axis of it, got {:?}, {:?} and \
             axis {dim}",
            a.shape().dims(),
            b.shape().dims()
        )));
    }
    let mut kept = a.shape().dims().to_vec();
    kept.remove(dim);
    let pair = [a.contiguous()?, b.contiguous()?];
    Ok((pair, slabs_of(a, dim), Shape::new(kept)))
}

/// An error unless `a` and `b` are tensors of one float dtype on one device.
fn check_pair(a: &Tensor, b: &Tensor, name: &str) -> Result<()> {
    if a.dtype() != b.dtype() || !matches!(a.dtype(), DataType::Float32 | DataType::Float64) {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} takes two float32 or two float64 tensors, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        )));
    }
    if a.device() != b.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", a.device()),
            format!("{:?}", b.device()),
        ));
    }
    Ok(())
}
