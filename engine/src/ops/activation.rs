// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Functions of a tensor's elements one by one, the activations of a network
//! among them, and the softmax family over its slices.
//!
//! | module | what it holds |
//! |---|---|
//! | `elementwise` | exponentials and logarithms, the error functions, circular and hyperbolic functions and their inverses, `sigmoid` and `glu` |
//! | `power` | `pow` and `powf`, square roots and reciprocals |
//! | `rounding` | magnitudes and signs, clipping, what stands in for a NaN, and rounding to a whole number or a decimal place |
//! | `rectifiers` | `relu` and the units shaped like it, their smooth forms, and `logaddexp` |
//! | `units` | the units that share one skeleton: `mish`, `hardtanh`, `celu` and others |
//! | `kernels` | the values of the functions of `elementwise`, `rectifiers` and `units`, for a tensor of each dtype |
//! | `softmax` | each entry's share of its slice's exponentials, and its logarithm |

#[path = "activation/elementwise.rs"]
mod elementwise_impl;
#[path = "activation/kernels.rs"]
mod kernels_impl;
#[path = "activation/power.rs"]
mod power_impl;
#[path = "activation/rectifiers.rs"]
mod rectifiers_impl;
#[path = "activation/rounding.rs"]
mod rounding_impl;
#[path = "activation/softmax.rs"]
mod softmax_impl;
#[path = "activation/units.rs"]
pub mod units;

pub use self::elementwise_impl::*;
pub(crate) use self::kernels_impl::*;
pub use self::power_impl::*;
pub use self::rectifiers_impl::*;
pub use self::rounding_impl::*;
pub use self::softmax_impl::*;
pub use self::units::*;

#[cfg(test)]
#[path = "activation/tests.rs"]
mod tests;
