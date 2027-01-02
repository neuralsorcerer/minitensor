// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

#[path = "loss/classification.rs"]
mod classification_impl;
#[path = "loss/cross_entropy.rs"]
mod cross_entropy_impl;
#[path = "loss/margin.rs"]
mod margin_impl;
#[path = "loss/operands.rs"]
mod operands_impl;
#[path = "loss/regression.rs"]
mod regression_impl;
#[path = "loss/sequence.rs"]
mod sequence_impl;

pub use self::classification_impl::*;
pub use self::cross_entropy_impl::*;
pub use self::margin_impl::*;
pub use self::operands_impl::*;
pub use self::regression_impl::*;
pub use self::sequence_impl::*;
