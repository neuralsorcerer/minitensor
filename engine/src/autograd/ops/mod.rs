// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Gradient functions recorded by tensor operations, one module per operation
//! family, mirroring the forward clusters in [`crate::ops`]:
//!
//! | module          | covers                                                  |
//! |-----------------|---------------------------------------------------------|
//! | `activation`    | relu/gelu/silu/…, sigmoid, tanh                         |
//! | `arithmetic`    | +,-,*,/,pow, transcendentals, abs/clamp                 |
//! | `core`          | the graph itself, plus the ops it needs to run backward |
//! | `linalg`        | dot, vecdot, solve, the decompositions                  |
//! | `loss`          | MSE, MAE, Huber, BCE, KL, focal                         |
//! | `operand`       | what one of several operands gathers, rounded once      |
//! | `pooling`       | conv2d, max/avg pool                                    |
//! | `reduction`     | sum, mean, prod, cum*, logsumexp, norm                  |
//! | `shape`         | reshape, expand, concat, index/gather/scatter, repeat   |
//!
//! Each `Backward` type is declared in the same module as its
//! [`GradientFunction`] impl. Everything public is re-exported up to
//! `crate::autograd`, so callers keep using `crate::autograd::X` and the
//! grouping stays free to change.
//!
//! A node that keeps what only its forward pass can read -- the runs of an
//! extremum, the plan of a distance, the rows of a normalization or a cross
//! entropy -- is private to the module of [`crate::ops`] that records it, beside
//! the kernel that made it.

mod activation;
mod arithmetic;
mod core;
mod linalg;
mod loss;
mod operand;
mod pooling;
mod reduction;
mod shape;
#[cfg(test)]
mod tests;

pub use self::activation::*;
pub use self::arithmetic::*;
pub use self::core::*;
pub use self::linalg::*;
pub use self::loss::*;
pub(crate) use self::operand::*;
pub use self::pooling::*;
pub use self::reduction::*;
pub use self::shape::*;
