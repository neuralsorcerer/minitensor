// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Softmax cross entropy, against one class index a row or a score for each
//! class: the loss and its gradients, each taken from the logits themselves
//! and rounded once.

use super::*;
use crate::{
    autograd::{CrossEntropyLossBackward, is_grad_enabled, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_sum::{
                Element, Mass, Output, Reduce, Smoothing, dense_entropy_slopes, entropy_losses,
                entropy_slopes,
            },
            rounded_once::two_sum,
        },
        floats::{Floats, float_tensor, nearest_for, with_float_type},
    },
    tensor::{DataType, Shape, Tensor},
};
use std::sync::Arc;

/// How a cross entropy weighs its targets: by default each row alike, and its
/// target whole.
#[derive(Clone, Copy, Default)]
pub struct TargetSettings<'a> {
    /// A weight for each class, which scales every row of that class; for class
    /// indices only, and read at the dtype of the loss.
    pub weight: Option<&'a Tensor>,
    /// The class index whose rows are left out whole, whatever their logits
    /// hold; nothing to a score for each class.
    pub ignore_index: Option<i64>,
    /// The `ε` in `[0, 1]` of each row's target that is spread evenly over the
    /// `C` classes, the row trained against `(1 - ε) t_c + ε / C`.
    pub label_smoothing: f64,
}

/// What a cross entropy is taken against.
pub(crate) enum EntropyTargets {
    /// A class for each row.
    Classes(RowClasses),
    /// A score for each class of each row, in the logits' dtype, and the label
    /// smoothing.
    Scores(Tensor, f64),
}

/// Each row's part in a cross entropy against class indices.
pub(crate) struct RowClasses {
    /// Each row's class, one past the classes for a row left out, which takes
    /// no part at all, whatever its logits hold.
    classes: Vec<usize>,
    /// Each row's weight: its class's, and zero for a row left out. None where
    /// each row weighs one.
    weights: Vec<f64>,
    /// The weights' total, the exact sum of a pair.
    total: (f64, f64),
    /// Label smoothing's targets, where it spreads some of each row's.
    smoothing: Option<Smoothing>,
}

/// Cross entropy between `predictions`, a row of logits over the last axis for
/// each sample, and `targets`: a class index for each row or a score for each
/// class. See [`cross_entropy_with`].
pub fn cross_entropy_loss(
    predictions: &Tensor,
    targets: &Tensor,
    reduction: &str,
) -> Result<Tensor> {
    let last = predictions.ndim().saturating_sub(1);
    cross_entropy(predictions, targets, reduction, last)
}

/// [`cross_entropy_with`] each row alike and its target whole.
pub fn cross_entropy(
    input: &Tensor,
    target: &Tensor,
    reduction: &str,
    dim: usize,
) -> Result<Tensor> {
    let loss = cross_entropy_with(input, target, reduction, dim, TargetSettings::default())?;
    loss.ok_or_else(|| MinitensorError::internal_error("cross_entropy: a count is exact"))
}

/// Cross entropy between the logits `input`, their classes along `dim`, and
/// `target`, weighed as `settings` say: against a class index for each row its
/// `-log p_t` times its weight, and against a score for each class `Σ_c t_c
/// (-log p_c)`; for a sum their total, and for a mean that over the weights'
/// total, or the count of rows. The loss and each gradient, in the logits and
/// in the scores, is the float nearest its exact value from the logits.
///
/// Scores meet the logits as every loss's target meets its predictions, the
/// wider float deciding; a class index is one whatever its dtype.
///
/// None where the weights' total is not the exact sum of a pair of floats,
/// which the caller composes instead.
pub fn cross_entropy_with(
    input: &Tensor,
    target: &Tensor,
    reduction: &str,
    dim: usize,
    settings: TargetSettings<'_>,
) -> Result<Option<Tensor>> {
    check_reduction(reduction, false)?;
    let smoothing = settings.label_smoothing;
    if !(0.0..=1.0).contains(&smoothing) {
        return Err(MinitensorError::invalid_argument(format!(
            "cross_entropy label_smoothing must be in [0, 1], got {smoothing}"
        )));
    }
    let (logits, targets) = class_rows(input, target, dim)?;
    let (logits, targets) = classification_operands(&logits, &targets)?;
    let dense = targets.ndim() == logits.ndim();
    let against = if !dense {
        match row_classes(&targets, settings, logits.size(1)?, logits.dtype())? {
            Some(rows) => EntropyTargets::Classes(rows),
            None => return Ok(None),
        }
    } else if settings.weight.is_some() {
        return Err(MinitensorError::invalid_operation(
            "cross_entropy weighs classes beside class-index targets only",
        ));
    } else {
        EntropyTargets::Scores(targets.detach().contiguous()?, smoothing)
    };
    let rows = logits.detach().contiguous()?;
    let mut loss = entropy_loss(&rows, &against, reduction)?;
    // A score can be learned as the logits are -- a soft label that another
    // model gives, say -- and a gradient left out would read to an optimizer
    // as a target that was never used. A class index cannot.
    let wanted = [logits.requires_grad(), dense && targets.requires_grad()];
    if is_grad_enabled() && wanted.contains(&true) {
        let ids = [logits.id(), targets.id()].into_iter().zip(wanted);
        let node = CrossEntropyLossBackward {
            wanted,
            input_ids: ids
                .filter_map(|(id, wanted)| wanted.then_some(id))
                .collect(),
            mean: reduction == "mean",
            logits: rows,
            targets: against,
        };
        loss = with_grad_fn(loss.requires_grad_(true), Arc::new(node))?;
    }
    if reduction == "none" {
        // One loss for each position, in `input`'s shape without its classes.
        let mut dims = input.shape().dims().to_vec();
        dims.remove(dim);
        loss = reshaped(loss, dims)?;
    }
    Ok(Some(loss))
}

/// The loss of the rows of `logits` against `targets`: each row's for `"none"`,
/// and otherwise their sum, for a mean over the weights' total or the count of
/// rows (see [`entropy_losses`]).
fn entropy_loss(logits: &Tensor, targets: &EntropyTargets, reduction: &str) -> Result<Tensor> {
    let (rows, classes) = (logits.size(0)?, logits.size(1)?);
    let scores;
    let (mass, total) = match targets {
        EntropyTargets::Classes(rows) => {
            let mass = match &rows.smoothing {
                Some(smoothing) => Mass::Smoothed(&rows.classes, smoothing),
                None => Mass::Index(&rows.classes, &rows.weights),
            };
            (mass, rows.total)
        }
        EntropyTargets::Scores(given, smoothing) => {
            scores = Floats::of(given)?.all();
            (
                Mass::Dense(&scores, classes, *smoothing),
                (rows as f64, 0.0),
            )
        }
    };
    let (dtype, device) = (logits.dtype(), logits.device());
    let none = reduction == "none";
    let values = if classes == 0 || rows == 0 {
        // Each row's loss a sum of nothing, and a mean over nothing NaN.
        let mean_of_none = reduction == "mean" && total.0 == 0.0;
        let value = if mean_of_none { f64::NAN } else { 0.0 };
        vec![value; if none { rows } else { 1 }]
    } else {
        let reduce = match reduction {
            "none" => Reduce::None,
            "sum" => Reduce::Sum,
            _ => Reduce::Mean(total),
        };
        let nearest = nearest_for(dtype);
        entropy_losses(Floats::of(logits)?, classes, &mass, reduce, &nearest)
    };
    let shape = if none { vec![rows] } else { Vec::new() };
    float_tensor(values, Shape::new(shape), (dtype, device))
}

/// The gradients of [`cross_entropy_with`] in the rows of `logits` and in the
/// scores for each class, those `wanted`, for the incoming gradients
/// `grad_output`, one for every row or one a row, each over the weights' total
/// or the count of rows for a `mean`: in the logits `(T p_c - t_c) g`, `T` a
/// row's sum of targets, and in the scores `-log p_c g`, each the float nearest
/// its exact value (see [`entropy_slopes`] and [`dense_entropy_slopes`]).
pub(crate) fn cross_entropy_gradients(
    logits: &Tensor,
    targets: &EntropyTargets,
    grad_output: &Tensor,
    mean: bool,
    wanted: [bool; 2],
) -> Result<[Option<Tensor>; 2]> {
    let (rows, classes) = (logits.size(0)?, logits.size(1)?);
    let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
    let flows = match flows.values::<f64>()? {
        [] => &[0.0][..],
        flows => flows,
    };
    let (shape, device) = (logits.shape(), logits.device());
    with_float_type!(logits.dtype(), T => {
        let z = logits.values::<T>()?;
        let [by_logit, by_score] = match targets {
            EntropyTargets::Classes(rows) => [index_slopes(z, classes, rows, flows, mean), Vec::new()],
            EntropyTargets::Scores(scores, smoothing) => {
                let count = if mean { rows.max(1) as f64 } else { 1.0 };
                let scores = scores.values::<T>()?;
                dense_entropy_slopes(z, scores, classes, flows, count, wanted, *smoothing)
            }
        };
        let tensor = |values: Vec<T>| Tensor::from_vec(values, shape.clone(), device);
        Ok([
            wanted[0].then(|| tensor(by_logit)),
            wanted[1].then(|| tensor(by_score)),
        ])
    })
}

/// Each logit's slope against class indices, `(p_c - [c = t]) g w` for a row's
/// weight `w`, over the weights' total for a `mean`: `+0 g` for a row left out,
/// whatever its logits made of it, and NaN for any other of a mean whose
/// weights come to nothing.
fn index_slopes<T: Element + Output>(
    logits: &[T],
    classes: usize,
    rows: &RowClasses,
    flows: &[f64],
    mean: bool,
) -> Vec<T> {
    let count = if mean { rows.total } else { (1.0, 0.0) };
    // Under label smoothing each row's weight lies within its targets.
    let weights = match rows.smoothing {
        Some(_) => &[][..],
        None => &rows.weights[..],
    };
    let upstream = (flows, weights);
    let smoothing = rows.smoothing.as_ref();
    let mut slopes = entropy_slopes(logits, classes, &rows.classes, upstream, count, smoothing);
    for (r, slopes) in slopes.chunks_mut(classes.max(1)).enumerate() {
        if rows.classes[r] == classes {
            let g = flows[if flows.len() == 1 { 0 } else { r }];
            slopes.fill(T::narrow(0.0 * g));
        } else if count.0 == 0.0 {
            slopes.fill(T::narrow(f64::NAN));
        }
    }
    slopes
}

/// What each row takes part with (see [`RowClasses`]) as `settings` have it, its
/// class's weight read at the logits' `dtype`; None where the weights' total, of
/// the rows or of the classes a target is spread over, is not the exact sum of a
/// pair of floats, as one of weights a NaN or an infinity is not.
fn row_classes(
    targets: &Tensor,
    settings: TargetSettings<'_>,
    classes: usize,
    dtype: DataType,
) -> Result<Option<RowClasses>> {
    let of_class = match settings.weight {
        Some(weight) if weight.ndim() != 1 || weight.numel() != classes => {
            return Err(MinitensorError::invalid_argument(format!(
                "cross_entropy expects one weight per class ({classes}), got {:?}",
                weight.shape().dims()
            )));
        }
        Some(weight) => {
            let weight = weight.detach().astype(dtype)?.astype(DataType::Float64)?;
            Some(weight.contiguous()?.values::<f64>()?.to_vec())
        }
        None => None,
    };
    let rows = class_indices(targets, classes, settings.ignore_index)?;
    let weight = |&class: &usize| match &of_class {
        _ if class == classes => 0.0,
        Some(weights) => weights[class],
        None => 1.0,
    };
    let weights: Vec<f64> = if of_class.is_some() || rows.contains(&classes) {
        rows.iter().map(weight).collect()
    } else {
        Vec::new()
    };
    let total = if weights.is_empty() {
        Some((rows.len() as f64, 0.0))
    } else {
        exact_total(&weights)
    };
    let Some(total) = total else {
        return Ok(None);
    };
    let smoothing = if settings.label_smoothing == 0.0 {
        None
    } else {
        let spread = match &of_class {
            Some(weights) => exact_total(weights),
            None => Some((classes as f64, 0.0)),
        };
        let Some(spread) = spread else {
            return Ok(None);
        };
        let epsilon = settings.label_smoothing;
        Some(Smoothing::new(epsilon, classes, of_class, spread))
    };
    Ok(Some(RowClasses {
        classes: rows,
        weights,
        total,
        smoothing,
    }))
}

/// The exact sum of `values` as a pair, or None where no pair is found to be it:
/// the leading part's errors add up in the trailing one, exactly while each of
/// its own additions is.
fn exact_total(values: &[f64]) -> Option<(f64, f64)> {
    let (mut high, mut low) = (0.0f64, 0.0f64);
    for &value in values {
        let (sum, error) = two_sum(high, value);
        let (trailing, lost) = two_sum(low, error);
        if lost != 0.0 {
            return None;
        }
        (high, low) = (sum, trailing);
    }
    Some(two_sum(high, low))
}

/// `input` with its class axis `dim` moved last and the rest flattened into
/// rows, and `target` flattened to match.
fn class_rows(input: &Tensor, target: &Tensor, dim: usize) -> Result<(Tensor, Tensor)> {
    let ndim = input.ndim();
    if dim >= ndim {
        return Err(MinitensorError::dim_out_of_range_with_context(
            dim as isize,
            ndim,
            "cross_entropy: dim (the class axis)",
        ));
    }
    check_cross_entropy_target(input, target, dim)?;
    let dense = target.ndim() == ndim;

    // Move class dimension to the end using successive transposes
    let (mut logits, mut targets) = (input.clone(), target.clone());
    for i in dim..ndim - 1 {
        logits = logits.transpose(i as isize, (i + 1) as isize)?;
        if dense {
            targets = targets.transpose(i as isize, (i + 1) as isize)?;
        }
    }

    // Flatten all but the class dimension
    let rows: usize = logits.shape().dims()[..ndim - 1].iter().product();
    let flat = vec![rows, input.size(dim)?];
    let targets = reshaped(targets, if dense { flat.clone() } else { vec![rows] })?;
    Ok((reshaped(logits, flat)?, targets))
}

/// `tensor` in the shape `dims`, itself where it has that already.
fn reshaped(tensor: Tensor, dims: Vec<usize>) -> Result<Tensor> {
    if tensor.shape().dims() == dims {
        Ok(tensor)
    } else {
        tensor.reshape(Shape::new(dims))
    }
}

/// Check the target against the input before anything reshapes either of them.
///
/// The forward below flattens both operands down to two dimensions and lets
/// the reshape fail if they disagree, which reported a mismatch between two
/// element *counts*: 4 predictions against 5 class indices came out as
/// "Shape mismatch: expected [5], got [4]", naming the target count as the
/// expectation and mentioning neither tensor's actual shape. With the class
/// axis anywhere but last the numbers stop resembling the input at all --
/// `(2, 3, 10)` against `(2, 4)` reported "expected [8], got [20]".
fn check_cross_entropy_target(input: &Tensor, target: &Tensor, dim: usize) -> Result<()> {
    let input_dims = input.shape().dims();
    let target_dims = target.shape().dims();
    let classes = input_dims[dim];

    // Dense targets carry a score per class and match the input exactly.
    if target.ndim() == input.ndim() {
        if target_dims == input_dims {
            return Ok(());
        }
        return Err(MinitensorError::invalid_argument_with_suggestion(
            format!(
                "cross_entropy: a target with the same rank as the input holds one \
                 score per class and must match it exactly, but the input is \
                 {input_dims:?} and the target is {target_dims:?}"
            ),
            format!(
                "Give a target of shape {input_dims:?}, or one rank lower holding class indices"
            ),
        ));
    }

    // Class-index targets carry one entry per prediction, so they are the
    // input's shape with the class axis taken out.
    let expected: Vec<usize> = input_dims
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (i != dim).then_some(d))
        .collect();
    if target.ndim() + 1 == input.ndim() && target_dims == expected.as_slice() {
        return Ok(());
    }
    Err(MinitensorError::invalid_argument_with_suggestion(
        format!(
            "cross_entropy: the input is {input_dims:?} with {classes} classes on \
             dim {dim}, so class-index targets must have shape {expected:?}, but the \
             target is {target_dims:?}"
        ),
        format!(
            "Pass one class index per prediction (shape {expected:?}), or a full score \
             per class (shape {input_dims:?}). `dim` selects the class axis and \
             defaults to 1"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        autograd::backward_collect,
        test_support::{tensor_of, vector},
    };

    /// Six rows of two logits.
    fn logits(shape: &[usize]) -> Tensor {
        let values = (0..12).map(|i| f64::from(i * i % 7) / 4.0).collect();
        tensor_of(values, shape.to_vec(), true)
    }

    const CLASSES: [i64; 6] = [0, 1, 1, 0, 1, 0];

    #[test]
    fn a_mean_and_its_gradient_are_over_the_rows_whatever_the_rank() {
        let scores: Vec<f64> = CLASSES
            .iter()
            .flat_map(|&class| [0, 1].map(|c| if c == class { 0.75 } else { 0.25 }))
            .collect();
        let taken = |rows: &[usize]| {
            let shape = [rows, &[2]].concat();
            [
                tensor_of(CLASSES.to_vec(), rows.to_vec(), false),
                tensor_of(scores.clone(), shape.clone(), false),
            ]
            .map(|targets| {
                let logits = logits(&shape);
                let loss = cross_entropy_loss(&logits, &targets, "mean").unwrap();
                let slopes = &backward_collect(&loss, None).unwrap()[&logits.id()];
                assert_eq!(slopes.shape(), logits.shape());
                let of = |tensor: &Tensor| tensor.values::<f64>().unwrap().to_vec();
                (of(&loss), of(slopes))
            })
        };
        assert_eq!(taken(&[2, 3]), taken(&[6]));
    }

    #[test]
    fn a_total_that_no_pair_of_floats_is_is_left_to_the_caller() {
        let targets = vector(CLASSES.to_vec());
        for (weight, settled) in [([1e30, 1.0], true), ([1.0, f64::INFINITY], false)] {
            let settings = TargetSettings {
                weight: Some(&vector(weight.to_vec())),
                ..Default::default()
            };
            let loss = cross_entropy_with(&logits(&[6, 2]), &targets, "mean", 1, settings);
            assert_eq!(loss.unwrap().is_some(), settled, "{weight:?}");
        }
        assert_eq!(exact_total(&[1e30, 1.0]), Some((1e30, 1.0)));
        assert_eq!(exact_total(&[1e30, 1.0, 1e-30]), None);
    }

    #[test]
    fn a_class_index_is_one_whatever_its_dtype() {
        let settings = TargetSettings {
            weight: Some(&vector(vec![0.1f32, 2.5])),
            ignore_index: Some(-100),
            label_smoothing: 0.1,
        };
        let loss = |targets: &Tensor| {
            let loss = cross_entropy_with(&logits(&[6, 2]), targets, "mean", 1, settings);
            loss.unwrap().unwrap().values::<f64>().unwrap().to_vec()
        };
        let classes = [0, 1, 1, -100, 1, 0];
        let expected = loss(&vector(classes.map(i64::from).to_vec()));
        assert!(expected[0].is_finite());
        assert_eq!(loss(&vector(classes.to_vec())), expected);
        assert_eq!(loss(&vector(classes.map(|c| c as f32).to_vec())), expected);
        assert_eq!(loss(&vector(classes.map(f64::from).to_vec())), expected);
        for class in [0.5, f64::NAN, 2.0, -1.0] {
            let targets = vector([0.0, 1.0, 1.0, class, 1.0, 0.0].to_vec());
            let refused = cross_entropy_with(&logits(&[6, 2]), &targets, "mean", 1, settings);
            assert!(refused.is_err(), "{class}");
        }
    }
}
