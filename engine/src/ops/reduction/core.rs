// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! What reductions share: the axes a caller names, and the checks of what they
//! are given.

use crate::{
    error::{MinitensorError, Result},
    ops::util::normalize_dim,
};
use smallvec::SmallVec;

/// Axes of a tensor, or a number for each: in place, and not in an allocation
/// of their own, for as many as a tensor often has.
pub(super) type Axes = SmallVec<[usize; 6]>;

/// The axes a reduction over `dims` takes, numbered from the first, in order
/// and each once: every one for `None`. A scalar has none to name, and an
/// empty list reduces nothing.
pub(super) fn reduced_axes(dims: Option<Vec<isize>>, ndim: usize) -> Result<Axes> {
    let Some(dims) = dims else {
        return Ok((0..ndim).collect());
    };
    let axes = dims.into_iter().map(|dim| normalize_dim(dim, ndim));
    let mut axes = axes.collect::<Result<Axes>>()?;
    axes.sort_unstable();
    axes.dedup();
    Ok(axes)
}

/// The axes an order statistic over `dims` takes: [`reduced_axes`], except
/// that a scalar is a slice of one element here, as it is to `sort` and
/// `topk`, whose axis goes by 0 and -1.
pub(super) fn sliced_axes(dims: Option<Vec<isize>>, ndim: usize) -> Result<Axes> {
    if ndim > 0 {
        return reduced_axes(dims, ndim);
    }
    for dim in dims.into_iter().flatten() {
        normalize_dim(dim, 1)?;
    }
    Ok(Axes::new())
}

/// The one axis named, as the list it is, or none for all of them.
pub(super) fn single_axis(dim: Option<isize>) -> Option<Vec<isize>> {
    dim.map(|dim| vec![dim])
}

/// The error of `op`, which takes numbers, for a tensor of booleans.
#[cold]
pub(super) fn takes_numbers(op: &str) -> MinitensorError {
    MinitensorError::invalid_operation(format!(
        "{op}() takes a tensor of numbers, got one of booleans"
    ))
}

/// Reject an empty reduction for an operation that has no identity element.
///
/// `sum` and `prod` can answer for an empty input because they have identities
/// (0 and 1). `max`, `median` and friends cannot, and a sentinel is worse than
/// no answer: the int64 `max` of nothing is `i64::MIN`, which is also a
/// perfectly ordinary value, so the caller cannot tell the two apart. Raising
/// is the only honest answer.
///
/// `op` names the operation so the message points at what the caller actually
/// called -- this used to be hardcoded to `median`, which is how `nanquantile`
/// came to report a `median()` error.
pub(crate) fn ensure_non_empty(numel: usize, op: &str) -> Result<()> {
    if numel == 0 {
        Err(MinitensorError::invalid_argument(format!(
            "{op}() does not support empty tensors"
        )))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod core_tests {
    use super::*;

    /// Negative axes count from the end, and the list comes out in order,
    /// each axis once; no list is every axis.
    #[test]
    fn axes_come_in_order_and_once() {
        let axes = |dims| reduced_axes(dims, 3).unwrap().into_vec();
        assert_eq!(axes(Some(vec![2, -1, 0, 2, -3])), [0, 2]);
        assert_eq!(axes(None), [0, 1, 2]);
        assert!(axes(Some(vec![])).is_empty());
        for outside in [3, -4] {
            assert!(reduced_axes(Some(vec![outside]), 3).is_err());
        }
    }

    /// Only an order statistic takes a scalar's one element for a slice with
    /// an axis; to either an empty list is no axes.
    #[test]
    fn a_scalars_axis_is_a_slices_alone() {
        for (dims, reduces, slices) in [
            (None, true, true),
            (Some(vec![]), true, true),
            (Some(vec![0]), false, true),
            (Some(vec![-1, 0]), false, true),
            (Some(vec![1]), false, false),
            (Some(vec![0, -2]), false, false),
        ] {
            assert_eq!(reduced_axes(dims.clone(), 0).is_ok(), reduces, "{dims:?}");
            match sliced_axes(dims.clone(), 0) {
                Ok(axes) => assert!(slices && axes.is_empty(), "{dims:?}"),
                Err(_) => assert!(!slices, "{dims:?}"),
            }
        }
        for dims in [None, Some(vec![-1, 0, -1])] {
            assert_eq!(reduced_axes(dims.clone(), 2).unwrap().as_slice(), [0, 1]);
            assert_eq!(sliced_axes(dims, 2).unwrap().as_slice(), [0, 1]);
        }
    }

    #[test]
    fn test_ensure_non_empty_guard() {
        assert!(ensure_non_empty(0, "median").is_err());
        assert!(ensure_non_empty(1, "median").is_ok());
    }
}
