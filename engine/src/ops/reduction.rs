// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! What a tensor's elements come to over some of its axes: sums, products and
//! means, extrema and quantiles, norms and distances, and the running and the
//! sorted forms of them.
//!
//! A module takes only from those above it here, or before it in its row:
//!
//! | modules | what they hold |
//! |---|---|
//! | `core`, `runs` | the axes a caller names, and the runs of elements a reduction over them reads |
//! | `elements`, `numbers`, `paired`, `walk` | elements of any dtype as keys, those that are not NaN, two tensors read slice beside slice, and the places where two broadcast layouts meet |
//! | `fold`, `whole`, `greatest`, `ties` | an axis folded into one element: wrapping integers, extrema, and where the gradient of an element read goes |
//! | `sum`, `variance`, `weighted`, `logsumexp`, `quantile`, `sort`, `topk`, `scan`, `covariance`, `cosine`, `normalize`, `integral` | a reduction each: those of floats on the kernels of [`crate::ops::arithmetic`] that round it once, and `sort` and `topk` on the keys of [`crate::ops::order`] |
//! | `product`, `mean`, `boolean`, `extrema`, `nan_stats`, `norm`, `distance` | those that take one of the others as a part |
//!
//! `_impl` ends their names since `core` alone would be the crate, and `sum` or
//! `norm` reads as the function it holds.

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
#[path = "reduction/extrema.rs"]
mod extrema_impl;
#[path = "reduction/fold.rs"]
mod fold_impl;
#[path = "reduction/greatest.rs"]
mod greatest_impl;
#[path = "reduction/integral.rs"]
mod integral_impl;
#[path = "reduction/logsumexp.rs"]
mod logsumexp_impl;
#[path = "reduction/mean.rs"]
mod mean_impl;
#[path = "reduction/nan_stats.rs"]
mod nan_stats_impl;
#[path = "reduction/norm.rs"]
mod norm_impl;
#[path = "reduction/normalize.rs"]
mod normalize_impl;
#[path = "reduction/numbers.rs"]
mod numbers_impl;
#[path = "reduction/paired.rs"]
mod paired_impl;
#[path = "reduction/product.rs"]
mod product_impl;
#[path = "reduction/quantile.rs"]
mod quantile_impl;
#[path = "reduction/runs.rs"]
mod runs_impl;
#[path = "reduction/scan.rs"]
mod scan_impl;
#[path = "reduction/sort.rs"]
mod sort_impl;
#[path = "reduction/sum.rs"]
mod sum_impl;
#[cfg(test)]
#[path = "reduction/tests.rs"]
mod tests;
#[path = "reduction/ties.rs"]
mod ties_impl;
#[path = "reduction/topk.rs"]
mod topk_impl;
#[path = "reduction/variance.rs"]
mod variance_impl;
#[path = "reduction/walk.rs"]
mod walk_impl;
#[path = "reduction/weighted.rs"]
mod weighted_impl;
#[path = "reduction/whole.rs"]
mod whole_impl;

pub use self::boolean_impl::{all, any, count_nonzero, masked_select, nonzero};
pub use self::cosine_impl::cosine_slices;
pub(crate) use self::cosine_impl::{cosine_embedding_slices, cosine_gradient_slices};
pub use self::covariance_impl::covariance_matrix;
pub use self::distance_impl::{distance, pair_distances};
pub use self::extrema_impl::{
    amax, amin, argmax, argmin, max, max_with_indices, min, min_with_indices, nanamax, nanamin,
    nanargmax, nanargmin, nanmax, nanmax_with_indices, nanmin, nanmin_with_indices,
};
pub use self::integral_impl::trapezoid_integral;
pub use self::logsumexp_impl::logsumexp;
pub(crate) use self::logsumexp_impl::softmax_times;
pub use self::mean_impl::mean;
pub use self::nan_stats_impl::{nanmean, nanprod, nanstd, nansum, nanvar};
pub use self::norm_impl::norm;
pub(crate) use self::norm_impl::norm_gradient;
pub use self::normalize_impl::{normalized_gradient_slices, normalized_slices};
pub(crate) use self::product_impl::products_of_others;
pub use self::product_impl::{cumprod, cumprod_backward, prod};
pub use self::quantile_impl::{
    QuantileInterpolation, QuantileRule, median, nanmedian, nanquantile, nanquantiles, quantile,
    quantiles,
};
pub(crate) use self::scan_impl::logcumsumexp_backward;
pub use self::scan_impl::{cummax, cummin, cumsum, cumsum_backward, logcumsumexp};
pub use self::sort_impl::{argsort, sort};
pub use self::sum_impl::sum;
pub use self::topk_impl::topk;
pub use self::variance_impl::{Dispersion, std, var};
pub use self::weighted_impl::{weighted_deviations, weighted_mean, weighted_shares};
pub use crate::ops::norm_order::Limit;
