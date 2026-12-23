// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::{
    error::{MinitensorError, Result},
    ops::{map::unary_map, util::normalize_dim},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

/// Reduce several axes at once, by bringing them together and reducing the one
/// axis they become.
///
/// `reduce` takes a tensor and one axis and reduces it away. Everything around
/// that call is shape work on `permute` and `reshape`, both of which carry
/// gradients, so a reduction written for one axis reaches several without a
/// second backward being written for it -- and the gradient it gets is the
/// one-axis gradient over the whole group, which is what reducing those axes
/// together means.
///
/// The axes are gathered rather than reduced one after another because those
/// are two different reductions. Folding `amax` axis by axis splits a tie
/// within each axis and then again between the partial winners, so
/// `[[3, 3], [3, 1]]` reduced over both axes sends a quarter, a quarter and a
/// half to three elements that are equally the maximum. Gathering them first
/// gives each a third, which is what an even split over the ties means.
///
/// Nothing is copied when the axes are already at the end in order, which is
/// the common case (`dim=(-2, -1)`): the permutation is then the identity and
/// the reshape is a view.
pub(crate) fn reduce_gathered_dims<F>(
    tensor: &Tensor,
    dims: &[usize],
    keepdim: bool,
    reduce: F,
) -> Result<Tensor>
where
    F: FnOnce(&Tensor, usize) -> Result<Tensor>,
{
    let shape = tensor.shape().dims().to_vec();
    let kept: Vec<usize> = (0..tensor.ndim()).filter(|d| !dims.contains(d)).collect();

    let order: Vec<isize> = kept
        .iter()
        .chain(dims.iter())
        .map(|&d| d as isize)
        .collect();
    let moved = crate::ops::shape_ops::permute(tensor, order)?;

    let mut gathered: Vec<usize> = kept.iter().map(|&d| shape[d]).collect();
    gathered.push(dims.iter().map(|&d| shape[d]).product());
    let grouped = crate::ops::shape_ops::reshape(&moved, Shape::new(gathered))?;

    let reduced = reduce(&grouped, kept.len())?;
    if !keepdim {
        // `kept` is ascending, so the surviving axes are already in the order
        // the input had them in.
        return Ok(reduced);
    }
    let mut with_ones = shape;
    for &d in dims {
        with_ones[d] = 1;
    }
    crate::ops::shape_ops::reshape(&reduced, Shape::new(with_ones))
}

/// Let a reduction written for one axis take a list of them.
///
/// `axis_op` is the one-axis reduction, called with the `dim` it would have
/// been called with before. A list of several axes is answered by gathering
/// them (see [`reduce_gathered_dims`]) and reducing the one axis they become,
/// so the reduction itself does not learn about lists and its gradient
/// arrives through the shape ops that did the gathering.
pub(crate) fn reduce_over_dims<F>(
    tensor: &Tensor,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    axis_op: F,
) -> Result<Tensor>
where
    F: Fn(&Tensor, Option<isize>, bool) -> Result<Tensor>,
{
    match normalize_reduction_dims(dim, tensor.ndim())?.as_deref() {
        None => axis_op(tensor, None, keepdim),
        Some([d]) => axis_op(tensor, Some(*d as isize), keepdim),
        Some(dims) => reduce_gathered_dims(tensor, dims, keepdim, |grouped, axis| {
            axis_op(grouped, Some(axis as isize), false)
        }),
    }
}

/// Resolve a reduction's `dim` list: negatives counted from the end, sorted,
/// duplicates dropped.
///
/// Sorting matters beyond tidiness -- callers that remove axes from the output
/// shape walk the list in reverse, which only removes the right axes if it is
/// ascending. Deduplicating matters for the same reason: `sum(dim=[0, 0])`
/// would otherwise drop two axes.
pub(crate) fn normalize_reduction_dims(
    dims: Option<Vec<isize>>,
    ndim: usize,
) -> Result<Option<Vec<usize>>> {
    Ok(match dims {
        Some(dims) => {
            let mut normalized = Vec::with_capacity(dims.len());
            for d in dims {
                normalized.push(normalize_dim(d, ndim)?);
            }
            normalized.sort_unstable();
            normalized.dedup();
            // Naming every axis is the same request as naming none of them,
            // and the two took different routes: the whole-tensor reductions
            // are a single pass, where reducing one axis at a time is a pass
            // per axis with a full-size intermediate between them. `sum([0])`
            // of a four-million-element vector cost 0.86ms against 0.33 for
            // `sum()` of the same tensor, and `norm`, which always names its
            // axes, paid it every time.
            //
            // A rank-zero tensor is left alone: it has no axes, so an empty
            // list there means "reduce nothing" rather than "reduce all".
            if ndim > 0 && normalized.len() == ndim {
                None
            } else {
                Some(normalized)
            }
        }
        None => None,
    })
}

/// The axes a reduction over `dims` takes, in order: every one for `None`. A
/// scalar has none to name, and an empty list reduces nothing.
pub(super) fn reduced_axes(dims: Option<Vec<isize>>, ndim: usize) -> Result<Vec<usize>> {
    Ok(normalize_reduction_dims(dims, ndim)?.unwrap_or_else(|| (0..ndim).collect()))
}

/// The axes an order statistic over `dims` takes: [`reduced_axes`], except
/// that a scalar is a slice of one element here, as it is to `sort` and
/// `topk`, whose axis goes by 0 and -1.
pub(super) fn sliced_axes(dims: Option<Vec<isize>>, ndim: usize) -> Result<Vec<usize>> {
    if ndim > 0 {
        return reduced_axes(dims, ndim);
    }
    for dim in dims.into_iter().flatten() {
        normalize_dim(dim, 1)?;
    }
    Ok(Vec::new())
}

pub(crate) fn non_nan_mask(tensor: &Tensor) -> Result<Tensor> {
    // Plain element map, so it goes through the shared `unary_map` pipeline
    // rather than a hand-written `par_iter_mut().zip(..)` — which handed rayon
    // one work item per element for a single `is_nan` test.
    let mask: Vec<bool> = match tensor.dtype() {
        DataType::Float32 => {
            let data = tensor
                .data()
                .as_f32_slice()
                .ok_or_else(|| MinitensorError::internal_error("Failed to get f32 slice"))?;
            unary_map(data, |v: f32| !v.is_nan())
        }
        DataType::Float64 => {
            let data = tensor
                .data()
                .as_f64_slice()
                .ok_or_else(|| MinitensorError::internal_error("Failed to get f64 slice"))?;
            unary_map(data, |v: f64| !v.is_nan())
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "nan reductions are only supported for floating point tensors",
            ));
        }
    };

    Ok(Tensor::new(
        Arc::new(TensorData::from_vec_bool(mask, tensor.device())),
        tensor.shape().clone(),
        DataType::Bool,
        tensor.device(),
        false,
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

/// Two tensors of one shape and float dtype made contiguous, and the
/// length of `dim`, the extent after it and the shape without it.
pub(super) fn paired_slices(
    a: &Tensor,
    b: &Tensor,
    dim: usize,
    name: &str,
) -> Result<(Tensor, Tensor, usize, usize, Vec<usize>)> {
    check_pair(a, b, name)?;
    if a.shape() != b.shape() || dim >= a.ndim() {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} takes two tensors of one shape and an axis of it, got {:?}, {:?} and \
             axis {dim}",
            a.shape().dims(),
            b.shape().dims()
        )));
    }
    let (a, b) = (a.contiguous()?, b.contiguous()?);
    let dims = a.shape().dims();
    let (len, inner) = (dims[dim], dims[dim + 1..].iter().product::<usize>());
    let mut kept = dims.to_vec();
    kept.remove(dim);
    Ok((a, b, len, inner, kept))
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

#[cfg(test)]
mod core_tests {
    use super::*;
    use crate::Device;

    #[test]
    fn test_normalize_reduction_dims_sorts_dedups_and_supports_negative_dims() {
        let dims = Some(vec![2, -1, 0, 2, -3]);
        let normalized = normalize_reduction_dims(dims, 3).unwrap();
        assert_eq!(normalized, Some(vec![0, 2]));
        assert_eq!(normalize_reduction_dims(None, 3).unwrap(), None);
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
            assert_eq!(reduced_axes(dims.clone(), 2).unwrap(), [0, 1]);
            assert_eq!(sliced_axes(dims, 2).unwrap(), [0, 1]);
        }
    }

    #[test]
    fn test_normalize_reduction_dims_rejects_out_of_range() {
        assert!(normalize_reduction_dims(Some(vec![3]), 3).is_err());
        assert!(normalize_reduction_dims(Some(vec![-4]), 3).is_err());
    }

    #[test]
    fn test_non_nan_mask_for_float_tensors_and_invalid_dtype() {
        let f32_tensor = Tensor::new(
            Arc::new(TensorData::from_vec_f32(
                vec![1.0, f32::NAN, -2.0],
                Device::cpu(),
            )),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let mask = non_nan_mask(&f32_tensor).unwrap();
        assert_eq!(mask.dtype(), DataType::Bool);
        assert_eq!(mask.data().as_bool_slice().unwrap(), &[true, false, true],);

        let f64_tensor = Tensor::new(
            Arc::new(TensorData::from_vec_f64(
                vec![f64::NAN, 4.0, 0.0],
                Device::cpu(),
            )),
            Shape::new(vec![3]),
            DataType::Float64,
            Device::cpu(),
            false,
        );
        let f64_mask = non_nan_mask(&f64_tensor).unwrap();
        assert_eq!(
            f64_mask.data().as_bool_slice().unwrap(),
            &[false, true, true],
        );

        let bool_tensor = Tensor::new(
            Arc::new(TensorData::from_vec_bool(vec![true, false], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Bool,
            Device::cpu(),
            false,
        );
        assert!(non_nan_mask(&bool_tensor).is_err());
    }

    #[test]
    fn test_ensure_non_empty_guard() {
        assert!(ensure_non_empty(0, "median").is_err());
        assert!(ensure_non_empty(1, "median").is_ok());
    }
}
