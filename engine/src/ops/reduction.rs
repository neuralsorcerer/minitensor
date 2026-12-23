// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

#[path = "reduction/argminmax.rs"]
mod argminmax_impl;
#[path = "reduction/boolean.rs"]
mod boolean_impl;
#[path = "reduction/core.rs"]
mod core_impl;
#[path = "reduction/cosine.rs"]
mod cosine_impl;
#[path = "reduction/covariance.rs"]
mod covariance_impl;
#[path = "reduction/distance.rs"]
mod distance_impl;
#[path = "reduction/elements.rs"]
mod elements_impl;
#[path = "reduction/integral.rs"]
mod integral_impl;
#[path = "reduction/logsumexp.rs"]
mod logsumexp_impl;
#[path = "reduction/minmax_indices.rs"]
mod minmax_indices_impl;
#[path = "reduction/nan_minmax.rs"]
mod nan_minmax_impl;
#[path = "reduction/nan_stats.rs"]
mod nan_stats_impl;
#[path = "reduction/norm.rs"]
mod norm_impl;
#[path = "reduction/normalize.rs"]
mod normalize_impl;
#[path = "reduction/quantile.rs"]
mod quantile_impl;
#[path = "reduction/range.rs"]
mod range_impl;
#[path = "reduction/runs.rs"]
mod runs_impl;
#[path = "reduction/scan.rs"]
mod scan_impl;
#[path = "reduction/sort.rs"]
mod sort_impl;
#[path = "reduction/sum_prod.rs"]
mod sum_prod_impl;
#[path = "reduction/topk.rs"]
mod topk_impl;
#[path = "reduction/walk.rs"]
mod walk_impl;

pub(crate) use self::argminmax_impl::*;
pub use self::boolean_impl::*;
pub(crate) use self::core_impl::*;
pub use self::cosine_impl::cosine_slices;
pub(crate) use self::cosine_impl::{cosine_embedding_slices, cosine_gradient_slices};
pub use self::covariance_impl::covariance_matrix;
pub use self::distance_impl::{distance, pair_distances};
pub use self::integral_impl::trapezoid_integral;
pub use self::logsumexp_impl::*;
pub(crate) use self::minmax_indices_impl::*;
pub(crate) use self::nan_minmax_impl::*;
pub use self::nan_stats_impl::*;
pub use self::norm_impl::*;
pub use self::normalize_impl::{normalized_gradient_slices, normalized_slices};
pub use self::quantile_impl::{
    QuantileInterpolation, QuantileRule, median, nanmedian, nanquantile, nanquantiles, quantile,
    quantiles,
};
pub(crate) use self::range_impl::*;
pub use self::scan_impl::*;
pub use self::sort_impl::*;
pub use self::sum_prod_impl::*;
pub use self::topk_impl::topk;
