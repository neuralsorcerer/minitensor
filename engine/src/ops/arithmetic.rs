// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Element-wise arithmetic, and beside it the kernels whose results are rounded
//! once, on which every family of operations stands.
//!
//! | modules | what they hold |
//! |---|---|
//! | `extended` | arithmetic on pairs of floats, their exponentials and their logarithms |
//! | `exact_sum` | sums carried with a bound, and taken in whole numbers where that settles nothing; and over them a module to each function made of sums |
//! | `exact_product` | products and powers carried the same way |
//! | `rounded_once`, `close` | an integer beside a float, and whether two numbers are close, by the numbers they hold |
//! | `slope_zeros` | the slopes of the smooth units about their zeros |
//! | `elementwise`, `fused`, `angle`, `difference_of_products`, `evenly_spaced`, `stencil` | the operations on tensors over those, the loops they need no exactness for in `ops::kernels` |
//!
//! `ops::floats`, which reads operands of any dtype for the kernels, stands on
//! every row but the last: none of those takes anything from it.

#[path = "arithmetic/angle.rs"]
mod angle;
#[path = "arithmetic/close.rs"]
pub(crate) mod close;
#[path = "arithmetic/difference_of_products.rs"]
mod difference_of_products;
#[path = "arithmetic/elementwise.rs"]
mod elementwise_impl;
#[path = "arithmetic/evenly_spaced.rs"]
mod evenly_spaced;
#[path = "arithmetic/exact_product.rs"]
pub(crate) mod exact_product;
#[path = "arithmetic/exact_sum.rs"]
pub(crate) mod exact_sum;

pub(crate) mod extended;
#[path = "arithmetic/fused.rs"]
mod fused;
#[path = "arithmetic/rounded_once.rs"]
pub(crate) mod rounded_once;
#[path = "arithmetic/slope_zeros.rs"]
pub(crate) mod slope_zeros;
#[path = "arithmetic/stencil.rs"]
mod stencil;

pub use self::angle::{deg2rad, rad2deg};
pub use self::difference_of_products::difference_of_products;
pub use self::elementwise_impl::*;
pub use self::evenly_spaced::{
    evenly_spaced_data, evenly_spaced_point, stepped_data, stepped_point,
};
pub use self::fused::{add_scaled, addcdiv, addcmul, lerp};
pub use self::stencil::finite_differences;
