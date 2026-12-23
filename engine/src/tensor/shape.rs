// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::error::{MinitensorError, Result};
use crate::tensor::dtype::DataType;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Tensor shape representation
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    #[inline(always)]
    fn dim_from_right(dims: &[usize], ndim: usize, index_from_right: usize) -> usize {
        if index_from_right < ndim {
            dims[ndim - 1 - index_from_right]
        } else {
            1
        }
    }

    /// Create a new shape from dimensions
    #[inline(always)]
    pub fn new(dims: Vec<usize>) -> Self {
        Self { dims }
    }

    /// Create a scalar shape (0 dimensions)
    #[inline(always)]
    pub fn scalar() -> Self {
        Self { dims: vec![] }
    }

    /// Get the number of dimensions
    #[inline(always)]
    pub fn ndim(&self) -> usize {
        self.dims.len()
    }

    /// Get the total number of elements.
    ///
    /// The product is computed with checked arithmetic in every build
    /// profile: a silently wrapped element count would under-allocate
    /// storage while indexing code still trusts the individual dimensions,
    /// turning an absurd shape into out-of-bounds reads/writes instead of a
    /// clean failure.
    #[inline(always)]
    pub fn numel(&self) -> usize {
        self.dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .unwrap_or_else(|| {
                panic!(
                    "tensor shape {:?} has more elements than usize can represent",
                    self.dims
                )
            })
    }

    /// The element count, or an error where [`Self::numel`] would panic.
    ///
    /// `numel` panics deliberately: a wrapped count would under-allocate
    /// storage that indexing still trusts, so it is the last line of defence.
    /// It is the wrong answer for a caller that can report a problem, though,
    /// and `nn.DenseLayer(10**12, 10**12)` reached it straight from Python.
    #[inline]
    pub fn try_numel(&self) -> Result<usize> {
        self.dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                MinitensorError::invalid_operation(format!(
                    "tensor shape {:?} has more elements than usize can represent",
                    self.dims
                ))
            })
    }

    /// Get the size of a specific dimension
    #[inline(always)]
    pub fn size(&self, dim: usize) -> Result<usize> {
        self.dims
            .get(dim)
            .copied()
            .ok_or_else(|| MinitensorError::dim_out_of_range(dim as isize, self.dims.len()))
    }

    /// Get all dimensions as a slice
    #[inline(always)]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Check if this is a scalar shape
    #[inline(always)]
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Check if shapes are compatible for broadcasting
    #[inline(always)]
    pub fn is_broadcastable_with(&self, other: &Shape) -> bool {
        let self_ndim = self.ndim();
        let other_ndim = other.ndim();
        let max_ndim = self_ndim.max(other_ndim);

        // Compare dimensions from right to left (broadcasting rules)
        for i in 0..max_ndim {
            // Get dimension from the right (i=0 is rightmost)
            let self_dim = Self::dim_from_right(&self.dims, self_ndim, i);
            let other_dim = Self::dim_from_right(&other.dims, other_ndim, i);

            // Broadcasting rule: dimensions must be equal, or one must be 1
            if self_dim != other_dim && self_dim != 1 && other_dim != 1 {
                return false;
            }
        }

        true
    }

    /// Compute the broadcasted shape with another shape
    #[inline(always)]
    pub fn broadcast_with(&self, other: &Shape) -> Result<Shape> {
        self.broadcast_with_dtype(other, DataType::Bool)
    }

    /// [`Self::broadcast_with`], told what the result will be made of.
    ///
    /// A broadcast is the one shape operation whose result can dwarf both of
    /// its inputs -- `x[:, None] * y[None, :]` on two 50,000-element vectors is
    /// 20 GB of `float64` from 800 KB of input -- and the allocation that
    /// follows aborts the process rather than failing. Asking here, where every
    /// broadcasting operation agrees on its result shape, covers all of them.
    ///
    /// The dtype matters because the count alone is not the size. Checking at
    /// one byte per element, which is all `broadcast_with` can assume, passes a
    /// 2.5-billion-element result that is 2.5 GB as `bool` and 20 GB as
    /// `float64`; the second aborted. Callers that know what they are about to
    /// allocate should say so. Where exactly the allocator starts refusing is
    /// the host's business -- a page file changes it -- but the factor of eight
    /// between those two figures is not.
    pub fn broadcast_with_dtype(&self, other: &Shape, dtype: DataType) -> Result<Shape> {
        let self_ndim = self.ndim();
        let other_ndim = other.ndim();
        let max_ndim = self_ndim.max(other_ndim);
        let mut result_dims = Vec::with_capacity(max_ndim);

        for i in 0..max_ndim {
            let self_dim = Self::dim_from_right(&self.dims, self_ndim, i);
            let other_dim = Self::dim_from_right(&other.dims, other_ndim, i);

            let result_dim = if self_dim == other_dim {
                self_dim
            } else if self_dim == 1 {
                other_dim
            } else if other_dim == 1 {
                self_dim
            } else {
                return Err(MinitensorError::shape_mismatch_explained(
                    self.dims.clone(),
                    other.dims.clone(),
                    format!(
                        "shapes {:?} and {:?} do not broadcast: aligned from the right, \
                         dimension -{} is {self_dim} in one and {other_dim} in the other, and \
                         two sizes broadcast only when they are equal or one of them is 1",
                        self.dims,
                        other.dims,
                        i + 1
                    ),
                ));
            };

            result_dims.push(result_dim);
        }

        result_dims.reverse();
        let broadcast = Shape::new(result_dims);

        crate::tensor::TensorData::ensure_allocatable(broadcast.try_numel()?, dtype)?;
        Ok(broadcast)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Shape({:?})", self.dims)
    }
}

impl From<Vec<usize>> for Shape {
    #[inline(always)]
    fn from(dims: Vec<usize>) -> Self {
        Self::new(dims)
    }
}

impl From<&[usize]> for Shape {
    #[inline(always)]
    fn from(dims: &[usize]) -> Self {
        Self::new(dims.to_vec())
    }
}

/// Memory strides for tensor data layout
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Strides {
    strides: Vec<usize>,
}

impl Strides {
    /// Create new strides from a vector
    #[inline(always)]
    pub fn new(strides: Vec<usize>) -> Self {
        Self { strides }
    }

    /// Create contiguous strides from a shape
    #[inline(always)]
    pub fn from_shape(shape: &Shape) -> Self {
        let mut strides = Vec::with_capacity(shape.ndim());
        let mut stride = 1usize;
        // A shape with a zero in it has no elements for a stride to address,
        // so the products are allowed to saturate there: `[0, 2**62, 3, 3]`
        // is a legitimate empty weight, and overflowing on its unused strides
        // was a panic.
        let empty = shape.dims().contains(&0);

        for &dim in shape.dims().iter().rev() {
            strides.push(stride);
            stride = match stride.checked_mul(dim) {
                Some(next) => next,
                None if empty => usize::MAX,
                None => panic!(
                    "tensor shape {:?} has more elements than usize can represent",
                    shape.dims()
                ),
            };
        }

        strides.reverse();
        Self { strides }
    }

    /// How far a contiguous operand of `shape` moves on along each of the
    /// `rank` axes it is broadcast to: its strides, and nothing along an axis
    /// it lacks or has one place on.
    pub(crate) fn broadcast(shape: &Shape, rank: usize) -> Self {
        let mut strides = Self::from_shape(shape).strides;
        for (stride, &extent) in strides.iter_mut().zip(shape.dims()) {
            if extent == 1 {
                *stride = 0;
            }
        }
        strides.splice(0..0, std::iter::repeat_n(0, rank - shape.ndim()));
        Self { strides }
    }

    /// Get the strides as a slice
    #[inline(always)]
    pub fn as_slice(&self) -> &[usize] {
        &self.strides
    }

    /// Check if the strides represent a contiguous layout
    #[inline(always)]
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        if self.strides.len() != shape.ndim() {
            return false;
        }

        let mut expected_stride = 1;
        for (i, &dim) in shape.dims().iter().enumerate().rev() {
            if self.strides[i] != expected_stride {
                return false;
            }
            expected_stride *= dim;
        }

        true
    }

    /// Compute the linear index from multi-dimensional indices
    #[inline(always)]
    pub fn linear_index(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.strides.len(),
            "indices length {} must match strides length {}",
            indices.len(),
            self.strides.len()
        );
        indices
            .iter()
            .zip(self.strides.iter())
            .map(|(&idx, &stride)| idx * stride)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_broadcast_operand_stays_where_it_has_one_place() {
        let steps = |dims: &[usize], rank| {
            let strides = Strides::broadcast(&Shape::new(dims.to_vec()), rank);
            strides.as_slice().to_vec()
        };
        assert_eq!(steps(&[2, 3, 4], 3), [12, 4, 1]);
        assert_eq!(steps(&[1, 3, 1], 5), [0, 0, 0, 1, 0]);
        assert_eq!(steps(&[], 2), [0, 0]);
        assert_eq!(steps(&[5], 1), [1]);
    }

    #[test]
    fn test_shape_creation() {
        let shape = Shape::new(vec![2, 3, 4]);
        assert_eq!(shape.ndim(), 3);
        assert_eq!(shape.numel(), 24);
        assert_eq!(shape.size(0).unwrap(), 2);
        assert_eq!(shape.size(1).unwrap(), 3);
        assert_eq!(shape.size(2).unwrap(), 4);
        assert!(!shape.is_scalar());

        let scalar = Shape::scalar();
        assert_eq!(scalar.ndim(), 0);
        assert_eq!(scalar.numel(), 1);
        assert!(scalar.is_scalar());
    }

    #[test]
    #[should_panic(expected = "more elements than usize can represent")]
    fn test_numel_overflow_panics() {
        // A wrapped product would report a tiny element count for an absurd
        // shape and let downstream code under-allocate storage.
        let shape = Shape::new(vec![usize::MAX, 2]);
        let _ = shape.numel();
    }

    #[test]
    #[should_panic(expected = "more elements than usize can represent")]
    fn test_strides_overflow_panics() {
        let shape = Shape::new(vec![usize::MAX, 4, 2]);
        let _ = Strides::from_shape(&shape);
    }

    #[test]
    fn test_broadcasting() {
        let shape1 = Shape::new(vec![3, 1]);
        let shape2 = Shape::new(vec![1, 4]);

        assert!(shape1.is_broadcastable_with(&shape2));

        let broadcasted = shape1.broadcast_with(&shape2).unwrap();
        assert_eq!(broadcasted.dims(), &[3, 4]);
    }

    #[test]
    fn test_strides() {
        let shape = Shape::new(vec![2, 3, 4]);
        let strides = Strides::from_shape(&shape);

        assert_eq!(strides.as_slice(), &[12, 4, 1]);
        assert!(strides.is_contiguous(&shape));

        let linear_idx = strides.linear_index(&[1, 2, 3]);
        assert_eq!(linear_idx, 12 + 2 * 4 + 3);
    }

    #[test]
    fn test_broadcasting_incompatible() {
        let shape1 = Shape::new(vec![2, 3]);
        let shape2 = Shape::new(vec![3, 4]);
        assert!(!shape1.is_broadcastable_with(&shape2));
        assert!(shape1.broadcast_with(&shape2).is_err());
    }

    #[test]
    fn test_size_out_of_bounds() {
        let shape = Shape::new(vec![2, 3]);
        assert!(shape.size(2).is_err());
    }

    #[test]
    fn test_non_contiguous_and_mismatched_strides() {
        let shape = Shape::new(vec![2, 3]);
        let bad = Strides::new(vec![2, 1]);
        assert!(!bad.is_contiguous(&shape));
        let mismatched = Strides::new(vec![1]);
        assert!(!mismatched.is_contiguous(&shape));
    }

    #[test]
    fn test_scalar_strides_behavior() {
        let shape = Shape::scalar();
        let strides = Strides::from_shape(&shape);
        assert!(strides.as_slice().is_empty());
        assert!(strides.is_contiguous(&shape));
        assert_eq!(strides.linear_index(&[]), 0);
    }

    #[test]
    fn test_broadcast_with_scalar_shape() {
        let scalar = Shape::scalar();
        let other = Shape::new(vec![2, 3]);
        assert!(scalar.is_broadcastable_with(&other));
        let broadcasted = scalar.broadcast_with(&other).unwrap();
        assert_eq!(broadcasted.dims(), &[2, 3]);
    }

    #[test]
    fn test_broadcast_different_dimensions() {
        let shape1 = Shape::new(vec![1, 2, 3]);
        let shape2 = Shape::new(vec![3]);
        assert!(shape1.is_broadcastable_with(&shape2));
        let broadcasted = shape1.broadcast_with(&shape2).unwrap();
        assert_eq!(broadcasted.dims(), &[1, 2, 3]);
    }

    #[test]
    fn test_numel_with_zero_dim() {
        let shape = Shape::new(vec![2, 0, 4]);
        assert_eq!(shape.numel(), 0);
    }

    #[test]
    fn test_broadcasting_with_zero_dim() {
        let shape1 = Shape::new(vec![2, 0, 4]);
        let shape2 = Shape::new(vec![1, 0, 1]);
        assert!(shape1.is_broadcastable_with(&shape2));
        let broadcasted = shape1.broadcast_with(&shape2).unwrap();
        assert_eq!(broadcasted.dims(), &[2, 0, 4]);

        let shape3 = Shape::new(vec![2, 2, 4]);
        assert!(!shape1.is_broadcastable_with(&shape3));
        assert!(shape1.broadcast_with(&shape3).is_err());
    }
}
