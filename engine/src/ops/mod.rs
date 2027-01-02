// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The operations on tensors, a module to each family of them, over what the
//! families share:
//!
//! | modules | what they hold |
//! |---|---|
//! | `arithmetic` | sums, differences, products and quotients elementwise, and beside them the kernels whose results are rounded once |
//! | `simd`, `kernels`, `gaussian` | loops built for wide registers, those written once for every dtype, and the normal distribution |
//! | `map`, `order`, `norm_order` | how work is shared out, how values sort, and the order of a norm |
//! | `floats`, `binary`, `util` | operands as floats, the dtype two of them meet in, and small helpers |
//! | `provider` | the kernels of a faster library, where there is one |
//!
//! None of these takes anything from a family. The compiler holds nobody to
//! that, two modules of one crate being free to take from each other:
//! `tests/test_kernels_stand_below_the_operations.py` does. What they take from
//! [`crate::autograd`], to record a gradient, lies outside it, and may end in a
//! family all the same: a gradient is made with the operations there are.

pub mod activation;
pub mod affine_grid;
pub mod arithmetic;
pub mod attention;
pub mod binary;
pub mod binary_math;
pub mod bitwise;
pub mod comparison;
pub mod conv;
pub mod domains;
pub mod einsum;
pub(crate) mod floats;
pub(crate) mod gaussian;
pub mod grid_sample;
pub mod interpolate;
pub(crate) mod kernels;
pub mod linalg;
pub mod loss;
pub(crate) mod map;
pub mod minmax;
pub(crate) mod norm_order;
pub mod normalization;
pub(crate) mod order;
pub mod pooling;
pub mod provider;
pub mod reduction;
pub mod search;
pub mod selection;
pub mod shape_ops;
pub mod simd;
pub mod special;
pub mod unique;
pub(crate) mod util;

// Re-export common operations
pub use activation::*;
pub use arithmetic::*;
pub use attention::*;
pub use binary_math::*;
pub use bitwise::*;
pub use comparison::*;
pub use conv::*;
pub use einsum::*;
pub use interpolate::*;
pub use linalg::*;
pub use loss::*;
pub use minmax::*;
pub use normalization::*;
pub use pooling::*;
pub use reduction::*;
pub use search::*;
pub use selection::*;
pub use shape_ops::*;
pub use simd::*;
pub use special::*;
pub use unique::*;

// Exported so the Python bindings resolve `dim` arguments the same way the
// engine does, and report a bad one with the same message.
pub use util::{normalize_dim, normalize_dim_named};
