// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Softmax cross entropy, against one class index a row or a score for each
//! class: the loss and its gradients, each taken from the logits themselves
//! and rounded once.

use super::classification_impl::{class_indices, classification_operands};
use super::operands_impl::check_reduction;
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, is_grad_enabled, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::{
            Element, Mass, Output, Reduce, Smoothing, WeightTotal, dense_entropy_slopes,
            entropy_losses, entropy_slopes,
        },
        floats::{Floats, float_tensor, nearest_for, with_float_type},
    },
    tensor::{DataType, Shape, Tensor},
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::sync::Arc;

/// How a cross entropy weighs its targets: by default each row alike, and its
/// target whole.
#[derive(Clone, Copy, Debug, Default)]
pub struct CrossEntropySettings<'a> {
    /// A weight for each class, which scales every row of that class; for class
    /// indices only, read at the dtype of the loss, and held fixed: one that
    /// asks for a gradient is refused while gradients are recorded.
    pub weight: Option<&'a Tensor>,
    /// The class index whose rows are left out whole, whatever their logits
    /// hold; nothing to a score for each class.
    pub ignore_index: Option<i64>,
    /// The `ε` in `[0, 1]` of each row's target that is spread evenly over the
    /// `C` classes, the row trained against `(1 - ε) t_c + ε / C`.
    pub label_smoothing: f64,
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
    let settings = CrossEntropySettings::default();
    cross_entropy_with(input, target, reduction, dim, settings)
}

/// Cross entropy between the logits `input`, their classes along `dim`, and
/// `target`, weighed as `settings` say: against a class index for each row its
/// `-log p_t` times its weight, and against a score for each class `Σ_c t_c
/// (-log p_c)`; for a sum their total, and for a mean that over the weights'
/// total, or the count of rows. The loss and each gradient, in the logits and
/// in the scores, is the float nearest its exact value from the logits, the
/// weights' total taken exactly: a mean over weights that cancel is an
/// infinity, or NaN, and its gradients are NaN.
///
/// Scores meet the logits as every loss's target meets its predictions, the
/// wider float deciding; a class index is one whatever its dtype.
pub fn cross_entropy_with(
    input: &Tensor,
    target: &Tensor,
    reduction: &str,
    dim: usize,
    settings: CrossEntropySettings<'_>,
) -> Result<Tensor> {
    check_reduction(reduction, false)?;
    let smoothing = settings.label_smoothing;
    if !(0.0..=1.0).contains(&smoothing) {
        return Err(MinitensorError::invalid_argument(format!(
            "cross_entropy label_smoothing must be in [0, 1], got {smoothing}"
        )));
    }
    if dim >= input.ndim() {
        return Err(MinitensorError::dim_out_of_range_with_context(
            dim as isize,
            input.ndim(),
            "cross_entropy: dim (the class axis)",
        ));
    }
    let hint = ", or a score for each class in the input's shape; `dim` selects the class axis \
                and defaults to 1";
    let (input, target) = classification_operands("cross_entropy", input, target, (dim, hint))?;
    let (logits, given) = class_rows(&input, &target, dim)?;
    let dense = given.ndim() == logits.ndim();
    let targets = if !dense {
        Targets::Classes(row_classes(&given, settings, &logits)?)
    } else if settings.weight.is_some() {
        return Err(MinitensorError::invalid_operation(
            "cross_entropy weighs classes beside class-index targets only",
        ));
    } else {
        Targets::Scores {
            scores: given.detach().contiguous()?,
            smoothing,
        }
    };
    // A score can be learned as the logits are -- a soft label that another
    // model gives, say -- and a gradient left out would read to an optimizer
    // as a target that was never used. A class index cannot.
    let wanted = [
        logits.requires_grad().then(|| logits.id()),
        (dense && given.requires_grad()).then(|| given.id()),
    ];
    let node = CrossEntropyLossBackward {
        input_ids: wanted.into_iter().flatten().collect(),
        wanted,
        mean: reduction == "mean",
        logits: logits.detach().contiguous()?,
        targets,
    };
    let mut loss = node.loss(reduction)?;
    if is_grad_enabled() && !node.input_ids.is_empty() {
        loss = with_grad_fn(loss.requires_grad_(true), Arc::new(node))?;
    }
    if reduction == "none" {
        // One loss for each position, in `input`'s shape without its classes.
        let mut dims = input.shape().dims().to_vec();
        dims.remove(dim);
        loss = reshaped(loss, dims)?;
    }
    Ok(loss)
}

/// What a cross entropy is taken against.
enum Targets {
    /// A class for each row.
    Classes(RowClasses),
    /// A score for each class of each row, in the loss's dtype, and the label
    /// smoothing.
    Scores { scores: Tensor, smoothing: f64 },
}

/// Each row's part in a cross entropy against class indices.
struct RowClasses {
    /// Each row's class, one past the classes for a row left out, which takes
    /// no part at all, whatever its logits hold.
    classes: Vec<usize>,
    /// Each row's weight: its class's, and zero for a row left out. None where
    /// each row weighs one.
    weights: Option<Vec<f64>>,
    /// The weights' total, or the count of rows that weigh one.
    total: WeightTotal,
    /// Label smoothing's targets, where it spreads some of each row's.
    smoothing: Option<Smoothing>,
}

/// What each row takes part with (see [`RowClasses`]) as `settings` have it, its
/// class's weight read at the dtype of the `logits`, the loss's.
fn row_classes(
    targets: &Tensor,
    settings: CrossEntropySettings<'_>,
    logits: &Tensor,
) -> Result<RowClasses> {
    let classes = logits.size(1)?;
    let of_class = (settings.weight)
        .map(|weight| class_weights(weight, classes, logits.dtype()))
        .transpose()?;
    let rows = class_indices("cross_entropy", targets, classes, settings.ignore_index)?;
    // How many rows there are of each class, and last of those left out.
    let mut counts = vec![0; classes + 1];
    for &class in &rows {
        counts[class] += 1;
    }
    let counted = || (counts[..classes].iter().enumerate()).filter(|&(_, &count)| count != 0);
    let total = match &of_class {
        Some(weights) => {
            WeightTotal::of(counted().map(|(class, &count)| (count as f64, weights[class])))
        }
        None => WeightTotal::count(counted().map(|(_, count)| count).sum()),
    };
    let weight = |&class: &usize| match &of_class {
        _ if class == classes => 0.0,
        Some(weights) => weights[class],
        None => 1.0,
    };
    let weighed = of_class.is_some() || counts[classes] != 0;
    let weights = weighed.then(|| rows.iter().map(weight).collect());
    let epsilon = settings.label_smoothing;
    Ok(RowClasses {
        classes: rows,
        weights,
        total,
        smoothing: (epsilon != 0.0).then(|| Smoothing::new(epsilon, classes, of_class)),
    })
}

/// The `weight` of each of the `classes`, at the loss's `dtype`.
fn class_weights(weight: &Tensor, classes: usize, dtype: DataType) -> Result<Vec<f64>> {
    if weight.ndim() != 1 || weight.numel() != classes {
        return Err(MinitensorError::invalid_argument(format!(
            "cross_entropy expects one weight per class ({classes}), got {:?}",
            weight.shape().dims()
        )));
    }
    if weight.requires_grad() && is_grad_enabled() {
        return Err(MinitensorError::invalid_argument_with_suggestion(
            "cross_entropy takes its class weights as they are, and would leave out the gradient \
             that this weight asks for",
            "Detach the weight to hold it fixed, or weigh the losses of \"none\" by it",
        ));
    }
    let weight = weight.detach().astype(dtype)?.astype(DataType::Float64)?;
    Ok(weight.contiguous()?.values::<f64>()?.to_vec())
}

/// A cross entropy's operands, from which its loss is taken and, as its
/// gradient function, each gradient.
struct CrossEntropyLossBackward {
    /// The logits and the scores, each where it takes a gradient; class indices
    /// never do.
    wanted: [Option<TensorId>; 2],
    /// Those of them that do.
    input_ids: SmallVec<[TensorId; 2]>,
    /// Whether the loss is the rows' mean.
    mean: bool,
    /// The logits, in rows.
    logits: Tensor,
    targets: Targets,
}

impl CrossEntropyLossBackward {
    /// The loss of the rows: each row's for `"none"`, and otherwise their sum,
    /// for a mean over the weights' total or the count of rows (see
    /// [`entropy_losses`]).
    fn loss(&self, reduction: &str) -> Result<Tensor> {
        let (rows, classes) = (self.logits.size(0)?, self.logits.size(1)?);
        let (scores, count);
        let (mass, total) = match &self.targets {
            Targets::Classes(rows) => {
                let mass = match &rows.smoothing {
                    Some(smoothing) => Mass::Smoothed(&rows.classes, smoothing),
                    None => Mass::Index(&rows.classes, rows.weights.as_deref().unwrap_or_default()),
                };
                (mass, &rows.total)
            }
            Targets::Scores {
                scores: given,
                smoothing,
            } => {
                scores = Floats::of(given)?.all();
                count = WeightTotal::count(rows);
                (Mass::Dense(&scores, classes, *smoothing), &count)
            }
        };
        let like = (self.logits.dtype(), self.logits.device());
        let none = reduction == "none";
        let values = if classes == 0 || rows == 0 {
            // Each row's loss a sum of nothing, and a mean over nothing NaN.
            let value = if self.mean && total.is_zero() {
                f64::NAN
            } else {
                0.0
            };
            vec![value; if none { rows } else { 1 }]
        } else {
            let reduce = match reduction {
                "none" => Reduce::None,
                "sum" => Reduce::Sum,
                _ => Reduce::Mean(total),
            };
            let nearest = nearest_for(like.0);
            entropy_losses(Floats::of(&self.logits)?, classes, &mass, reduce, &nearest)
        };
        let shape = if none { vec![rows] } else { Vec::new() };
        float_tensor(values, Shape::new(shape), like)
    }

    /// The gradients in the rows of logits and in the scores for each class,
    /// those wanted, for the incoming gradients `grad_output`, one for every row
    /// or one a row: in the logits `(T p_c - t_c) g`, `T` a row's sum of
    /// targets, and in the scores `-log p_c g`, over the weights' total or the
    /// count of rows for a mean, each the float nearest its exact value (see
    /// [`entropy_slopes`] and [`dense_entropy_slopes`]).
    fn gradients(&self, grad_output: &Tensor) -> Result<[Option<Tensor>; 2]> {
        let (rows, classes) = (self.logits.size(0)?, self.logits.size(1)?);
        let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
        let flows = match flows.values::<f64>()? {
            [] => &[0.0][..],
            flows => flows,
        };
        let wanted = self.wanted.map(|id| id.is_some());
        with_float_type!(self.logits.dtype(), T => {
            let z = self.logits.values::<T>()?;
            let [by_logit, by_score] = match &self.targets {
                Targets::Classes(rows) => {
                    [index_slopes(z, classes, rows, flows, self.mean), Vec::new()]
                }
                Targets::Scores { scores, smoothing } => {
                    let count = if self.mean { rows.max(1) } else { 1 };
                    let scores = scores.values::<T>()?;
                    dense_entropy_slopes(z, scores, classes, flows, count, wanted, *smoothing)
                }
            };
            let tensor = |values: Vec<T>| {
                Tensor::from_vec(values, self.logits.shape().clone(), self.logits.device())
            };
            Ok([
                wanted[0].then(|| tensor(by_logit)),
                wanted[1].then(|| tensor(by_score)),
            ])
        })
    }
}

impl GradientFunction for CrossEntropyLossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        for answered in self.wanted.into_iter().zip(self.gradients(grad_output)?) {
            if let (Some(id), Some(grad)) = answered {
                accumulate_grad(&mut gradients, id, grad)?;
            }
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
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
    let one = WeightTotal::count(1);
    let count = if mean { &rows.total } else { &one };
    // Under label smoothing each row's weight lies within its targets.
    let weights = match (&rows.smoothing, &rows.weights) {
        (None, Some(weights)) => &weights[..],
        _ => &[],
    };
    let mut slopes = if count.is_zero() {
        vec![T::narrow(f64::NAN); logits.len()]
    } else {
        let (upstream, smoothing) = ((flows, weights), rows.smoothing.as_ref());
        entropy_slopes(logits, classes, &rows.classes, upstream, count, smoothing)
    };
    for (r, slopes) in slopes.chunks_mut(classes.max(1)).enumerate() {
        if rows.classes[r] == classes {
            let g = flows[if flows.len() == 1 { 0 } else { r }];
            slopes.fill(T::narrow(0.0 * g));
        }
    }
    slopes
}

/// `input` with its class axis `dim` moved last and the rest flattened into
/// rows, and `target`, checked against it, flattened to match.
fn class_rows(input: &Tensor, target: &Tensor, dim: usize) -> Result<(Tensor, Tensor)> {
    let ndim = input.ndim();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        autograd::{NoGradGuard, backward_collect},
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

    /// The mean over `rows` of the classes `0..C` in turn, whose logits are
    /// `logits`, under `weights`, smoothed by `epsilon`, and its slopes.
    fn weighed(logits: &[f64], rows: usize, weights: &[f64], epsilon: f64) -> (f64, Vec<f64>) {
        let classes = weights.len();
        let logits = (0..rows).flat_map(|_| logits.to_vec()).collect();
        let logits = tensor_of::<f64>(logits, vec![rows, classes], true);
        let targets = vector::<i64>((0..rows).map(|row| (row % classes) as i64).collect());
        let settings = CrossEntropySettings {
            weight: Some(&vector(weights.to_vec())),
            label_smoothing: epsilon,
            ..Default::default()
        };
        let loss = cross_entropy_with(&logits, &targets, "mean", 1, settings).unwrap();
        let slopes = &backward_collect(&loss, None).unwrap()[&logits.id()];
        let slopes = slopes.values::<f64>().unwrap().to_vec();
        (loss.values::<f64>().unwrap()[0], slopes)
    }

    #[test]
    fn a_mean_is_over_the_weights_exact_total() {
        let (max, step) = (f64::MAX, 2f64.powi(970));
        let sets = [
            [1e30, 1.0, 1e-30],
            [2f64.powi(1000), 1.0, 2f64.powi(-1000)],
            [max, max, max],
            [max, max / 2.0, 1.0],
            [-step, -(max - 2.0 * step), -2.5 * step],
            [1.0, -1.0, 2f64.powi(-900)],
        ];
        for (weights, epsilon) in sets.iter().flat_map(|set| [(set, 0.0), (set, 0.1)]) {
            // Alike logits make each class's loss `log 3` and each probability a
            // third, so that the weights leave their mean no trace.
            let (loss, slopes) = weighed(&[0.5; 3], 6, weights, epsilon);
            assert_eq!(loss, 3f64.ln(), "{weights:?} {epsilon}");
            assert!(slopes.iter().all(|slope| slope.is_finite()));
            // The weights' scale divides out.
            let logits = [0.25, -1.5, 3.0];
            let scaled = weights.map(|weight| weight * 2f64.powi(-60));
            if scaled.map(|weight| weight * 2f64.powi(60)) == *weights {
                let expected = weighed(&logits, 4, &scaled, epsilon);
                let taken = weighed(&logits, 4, weights, epsilon);
                assert_eq!(taken, expected, "{weights:?} {epsilon}");
                assert!(taken.0.is_finite());
            }
        }
    }

    #[test]
    fn a_mean_over_weights_that_cancel_has_no_slope() {
        for epsilon in [0.0, 0.25] {
            let (loss, slopes) = weighed(&[1.0, 0.0, 0.0], 3, &[1.0, -3.0, 2.0], epsilon);
            assert_eq!(loss, f64::NEG_INFINITY, "{epsilon}");
            assert!(slopes.iter().all(|slope| slope.is_nan()), "{epsilon}");
            let (loss, slopes) = weighed(&[1.0, 0.0, 0.0], 3, &[0.0; 3], epsilon);
            assert!(loss.is_nan() && slopes.iter().all(|slope| slope.is_nan()));
        }
    }

    #[test]
    fn a_weight_that_asks_for_a_gradient_is_refused_where_it_would_get_none() {
        let weight = tensor_of(vec![0.5, 1.5], vec![2], true);
        let settings = CrossEntropySettings {
            weight: Some(&weight),
            ..Default::default()
        };
        let targets = vector(CLASSES.to_vec());
        let loss = || cross_entropy_with(&logits(&[6, 2]), &targets, "mean", 1, settings);
        let error = loss().unwrap_err().to_string();
        assert!(
            error.contains("gradient that this weight asks for"),
            "{error}"
        );
        let _guard = NoGradGuard::new();
        assert!(loss().is_ok());
    }

    #[test]
    fn a_class_index_is_one_whatever_its_dtype() {
        let settings = CrossEntropySettings {
            weight: Some(&vector(vec![0.1f32, 2.5])),
            ignore_index: Some(-100),
            label_smoothing: 0.1,
        };
        let taken =
            |targets: &Tensor| cross_entropy_with(&logits(&[6, 2]), targets, "mean", 1, settings);
        let loss = |targets: Tensor| taken(&targets).unwrap().values::<f64>().unwrap()[0];
        let classes = [0, 1, 1, -100, 1, 0];
        let expected = loss(vector(classes.map(i64::from).to_vec()));
        assert!(expected.is_finite());
        assert_eq!(loss(vector(classes.to_vec())), expected);
        assert_eq!(loss(vector(classes.map(|c| c as f32).to_vec())), expected);
        assert_eq!(loss(vector(classes.map(f64::from).to_vec())), expected);
        let refused = [
            (0.5, "0.5 is not a whole number"),
            (f64::NAN, "NaN is not a whole number"),
            (2.0, "2 is out of range"),
            (-1.0, "-1 is negative"),
        ];
        for (class, why) in refused {
            let targets = vector([0.0, 1.0, 1.0, class, 1.0, 0.0].to_vec());
            let error = taken(&targets).unwrap_err().to_string();
            let expected = format!("class index {why}, for a target of 2 classes");
            assert!(error.contains(&expected), "{error}");
        }
    }
}
