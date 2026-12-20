// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Gradient functions for the loss operations in [`crate::ops::loss`].

use super::*;
use crate::{
    error::{MinitensorError, Result},
    ops::{arithmetic, reduction},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Gradient function for the regression losses of the difference alone --
/// squared, absolute, Huber, smooth-L1 and log-cosh -- each gradient the
/// float nearest `s(p - t) g / n` in the predictions and its negative in the
/// targets, `s` the term's slope and `n` the count for a mean; see
/// [`crate::ops::loss::regression_gradients`].
pub(crate) struct RegressionLossBackward {
    pub input_ids: [TensorId; 2],
    /// Which of [predictions, targets] need a gradient.
    pub input_requires_grad: [bool; 2],
    pub slope: crate::ops::arithmetic::exact_sum::Slope,
    /// Whether the loss is the terms' mean.
    pub mean: bool,
    pub predictions: Tensor,
    pub targets: Tensor,
}

impl GradientFunction for RegressionLossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let [by_prediction, by_target] = crate::ops::loss::regression_gradients(
            (&self.predictions, &self.targets),
            grad_output,
            self.slope,
            self.mean,
            self.input_requires_grad,
        )?;
        if let Some(grad) = by_target {
            accumulate_grad(&mut gradients, self.input_ids[1], grad)?;
        }
        if let Some(grad) = by_prediction {
            accumulate_grad(&mut gradients, self.input_ids[0], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }

    fn name(&self) -> &'static str {
        use crate::ops::arithmetic::exact_sum::Slope;
        match self.slope {
            Slope::Squared => "MSELossBackward",
            Slope::Absolute => "MAELossBackward",
            Slope::Huber(_) => "HuberLossBackward",
            Slope::Smooth(_) => "SmoothL1LossBackward",
            Slope::Tanh => "LogCoshLossBackward",
        }
    }
}
/// Each row's part in a cross entropy against class indices with class
/// weights or an ignored index: its class, or one past the classes for a row
/// whose target is the one ignored, which takes no part at all, whatever its
/// logits hold; its target's weight, zero for an ignored row; and the
/// weights' total, the exact sum of a pair.
pub(crate) struct RowWeights {
    pub targets: Vec<usize>,
    pub weights: Vec<f64>,
    pub total: (f64, f64),
    /// Label smoothing's targets, where it spreads some of each row's.
    pub smoothing: Option<crate::ops::arithmetic::exact_sum::Smoothing>,
}

/// Gradient function for Cross Entropy loss
pub struct CrossEntropyLossBackward {
    pub predictions_shape: Vec<usize>,
    pub targets_shape: Vec<usize>,
    /// The inputs a gradient is produced for: the logits when they require
    /// one, and dense targets when they do. Class indices never do.
    pub input_ids: Vec<TensorId>,
    pub predictions_id: Option<TensorId>,
    pub targets_id: Option<TensorId>,
    pub reduction: String,
    /// The logits themselves, kept whenever a gradient is taken: both are
    /// formed from them, rounded once (see [`entropy_slopes`] and
    /// [`dense_entropy_slopes`]).
    ///
    /// [`entropy_slopes`]: crate::ops::arithmetic::exact_sum::entropy_slopes
    /// [`dense_entropy_slopes`]: crate::ops::arithmetic::exact_sum::dense_entropy_slopes
    pub logits: Option<Tensor>,
    /// Dense targets: scores per class, or a one-hot of the float class
    /// indices that take the dense path.
    pub targets: Option<Tensor>,
    /// Class indices, when that is what the caller passed: the gradient is
    /// then `softmax - one_hot` times the incoming gradient, taken from
    /// `logits` row by row and rounded once, without a one-hot or the five
    /// full-size passes -- a class-axis sum, a broadcast multiply, a
    /// subtract, a scalar multiply and the incoming gradient's -- the general
    /// formula takes.
    pub target_indices: Option<Tensor>,
    /// Each row's weight, where the classes are weighted or one is ignored.
    pub(crate) rows: Option<RowWeights>,
    /// The label smoothing of dense targets, `ε`: each row trained against
    /// `(1 - ε) t_c + ε / C`.
    pub(crate) smoothing: f64,
}

impl GradientFunction for CrossEntropyLossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(self.input_ids.len());

        let Some(logits) = &self.logits else {
            return Ok(gradients);
        };
        if let Some(indices) = &self.target_indices {
            let Some(predictions_id) = self.predictions_id else {
                return Ok(gradients);
            };
            let grad = index_cross_entropy_slopes(
                logits,
                indices,
                grad_output,
                &self.predictions_shape,
                &self.reduction,
                self.rows.as_ref(),
            )?;
            accumulate_grad(&mut gradients, predictions_id, grad)?;
            return Ok(gradients);
        }
        let targets = self.targets.as_ref().ok_or_else(|| {
            MinitensorError::internal_error("cross_entropy backward: no targets saved")
        })?;
        let ids = [self.predictions_id, self.targets_id];
        let grads = dense_cross_entropy_slopes(
            logits,
            targets,
            grad_output,
            (&self.predictions_shape, &self.reduction),
            ids.map(|id| id.is_some()),
            self.smoothing,
        )?;
        for (id, grad) in ids.into_iter().zip(grads) {
            if let (Some(id), Some(grad)) = (id, grad) {
                accumulate_grad(&mut gradients, id, grad)?;
            }
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}
/// Cross entropy's gradient in its logits against class indices: each row's
/// `softmax(z) - one_hot(index)` times its incoming gradient, over the batch
/// for a mean, rounded once (see [`entropy_slopes`]). An index outside the
/// classes takes no part.
///
/// With `rows`, each row's incoming gradient is times its weight, and a mean
/// is over the weights' total, both exactly, NaN where the total is zero; an
/// ignored row's gradient is `+0 · g`.
///
/// [`entropy_slopes`]: crate::ops::arithmetic::exact_sum::entropy_slopes
fn index_cross_entropy_slopes(
    logits: &Tensor,
    indices: &Tensor,
    grad_output: &Tensor,
    shape: &[usize],
    reduction: &str,
    rows: Option<&RowWeights>,
) -> Result<Tensor> {
    use crate::ops::activation::ShiftedExp;
    use crate::ops::arithmetic::exact_sum::entropy_slopes;
    let missing = || MinitensorError::internal_error("cross_entropy backward: bad operands");
    let classes = *shape.last().unwrap_or(&1);
    let indices = indices.contiguous()?;
    let place = |index: i64| {
        usize::try_from(index)
            .ok()
            .filter(|&index| index < classes)
            .unwrap_or(classes)
    };
    let targets: Vec<usize> = match indices.dtype() {
        _ if rows.is_some() => rows.map_or_else(Vec::new, |rows| rows.targets.clone()),
        DataType::Int32 => indices
            .data()
            .as_i32_slice()
            .ok_or_else(missing)?
            .iter()
            .map(|&index| place(i64::from(index)))
            .collect(),
        DataType::Int64 => indices
            .data()
            .as_i64_slice()
            .ok_or_else(missing)?
            .iter()
            .map(|&index| place(index))
            .collect(),
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "cross_entropy backward: class indices of {other:?}"
            )));
        }
    };
    // `mean` averages over the rows; the incoming gradient is one for all of
    // them, or one a row for `none`.
    let mean = reduction == "mean";
    let mut count = if mean {
        (shape.first().copied().unwrap_or(1).max(1) as f64, 0.0)
    } else {
        (1.0, 0.0)
    };
    let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
    let flows = flows.data().as_f64_slice().ok_or_else(missing)?;
    let flows = if flows.is_empty() { &[0.0][..] } else { flows };
    let incoming = |r: usize| flows[if flows.len() == 1 { 0 } else { r }];
    // Each row's weight beside its incoming gradient, a factor of its own,
    // or under label smoothing within its targets.
    let smoothing = rows.and_then(|rows| rows.smoothing.as_ref());
    let weights: &[f64] = match rows {
        Some(rows) => {
            if mean {
                count = rows.total;
            }
            if smoothing.is_some() {
                &[]
            } else {
                &rows.weights
            }
        }
        None => &[],
    };
    let z = logits.contiguous()?;
    let (dtype, device) = (z.dtype(), z.device());
    let data = match dtype {
        DataType::Float32 => {
            let z = z.data().as_f32_slice().ok_or_else(missing)?;
            let shifted = <f32 as ShiftedExp>::exp_shifted_into;
            let mut values = entropy_slopes(
                z,
                classes,
                &targets,
                (flows, weights),
                count,
                shifted,
                smoothing,
            );
            set_aside(&mut values, classes, rows, mean, incoming);
            TensorData::from_vec(values, dtype, device)
        }
        DataType::Float64 => {
            let z = z.data().as_f64_slice().ok_or_else(missing)?;
            let shifted = <f64 as ShiftedExp>::exp_shifted_into;
            let mut values = entropy_slopes(
                z,
                classes,
                &targets,
                (flows, weights),
                count,
                shifted,
                smoothing,
            );
            set_aside(&mut values, classes, rows, mean, incoming);
            TensorData::from_vec(values, dtype, device)
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "CrossEntropy backward only supports floating point tensors",
            ));
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        Shape::new(shape.to_vec()),
        dtype,
        device,
        false,
    ))
}

/// An ignored row's slopes, `+0 · g`, whatever its logits made of them; and
/// over a total weight of zero a mean's, NaN, for each row that is kept.
fn set_aside<T: crate::ops::arithmetic::exact_sum::Output>(
    values: &mut [T],
    classes: usize,
    rows: Option<&RowWeights>,
    mean: bool,
    incoming: impl Fn(usize) -> f64,
) {
    let Some(rows) = rows else {
        return;
    };
    for (r, slopes) in values.chunks_mut(classes.max(1)).enumerate() {
        let value = if rows.targets[r] >= classes {
            0.0 * incoming(r)
        } else if mean && rows.total.0 == 0.0 {
            f64::NAN
        } else {
            continue;
        };
        slopes.fill(T::narrow(value));
    }
}

/// Cross entropy's gradients against dense targets, from the logits: in the
/// logits `(T p_c - t_c) g` for `T` a row's sum of targets, in the targets
/// `-log p_c g`, over the batch for a mean, each rounded once (see
/// [`dense_entropy_slopes`]); a gradient not `wanted` is not taken.
///
/// [`dense_entropy_slopes`]: crate::ops::arithmetic::exact_sum::dense_entropy_slopes
fn dense_cross_entropy_slopes(
    logits: &Tensor,
    targets: &Tensor,
    grad_output: &Tensor,
    (shape, reduction): (&[usize], &str),
    wanted: [bool; 2],
    smoothing: f64,
) -> Result<[Option<Tensor>; 2]> {
    use crate::ops::activation::ShiftedExp;
    use crate::ops::arithmetic::exact_sum::dense_entropy_slopes;
    let missing = || MinitensorError::internal_error("cross_entropy backward: bad operands");
    let classes = *shape.last().unwrap_or(&1);
    // `mean` averages over the samples; the incoming gradient is one for all
    // of them, or one a sample for `none`.
    let count = if reduction == "mean" {
        shape.first().copied().unwrap_or(1).max(1) as f64
    } else {
        1.0
    };
    let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
    let flows = flows.data().as_f64_slice().ok_or_else(missing)?;
    let flows = if flows.is_empty() { &[0.0][..] } else { flows };
    let z = logits.contiguous()?;
    let t = targets.astype(z.dtype())?.contiguous()?;
    let (dtype, device) = (z.dtype(), z.device());
    let grads = match dtype {
        DataType::Float32 => {
            let (z, t) = (
                z.data().as_f32_slice().ok_or_else(missing)?,
                t.data().as_f32_slice().ok_or_else(missing)?,
            );
            let shifted = <f32 as ShiftedExp>::exp_shifted_into;
            dense_entropy_slopes(z, t, classes, flows, count, shifted, wanted, smoothing)
                .map(|values| TensorData::from_vec(values, dtype, device))
        }
        DataType::Float64 => {
            let (z, t) = (
                z.data().as_f64_slice().ok_or_else(missing)?,
                t.data().as_f64_slice().ok_or_else(missing)?,
            );
            let shifted = <f64 as ShiftedExp>::exp_shifted_into;
            dense_entropy_slopes(z, t, classes, flows, count, shifted, wanted, smoothing)
                .map(|values| TensorData::from_vec(values, dtype, device))
        }
        _ => {
            return Err(MinitensorError::invalid_operation(
                "CrossEntropy backward only supports floating point tensors",
            ));
        }
    };
    let mut grads = grads.into_iter();
    Ok(wanted.map(|want| {
        let data = grads.next().expect("two gradients");
        want.then(|| {
            Tensor::new(
                Arc::new(data),
                Shape::new(shape.to_vec()),
                dtype,
                device,
                false,
            )
        })
    }))
}

/// Gradient function for Binary Cross Entropy loss
pub struct BCELossBackward {
    pub predictions_shape: Vec<usize>,
    pub targets_shape: Vec<usize>,
    /// The predictions', the targets' and, where there is one, the weight's.
    pub input_ids: Vec<TensorId>,
    /// Which of [predictions, targets, weight] actually need a gradient;
    /// each is computed only when it does.
    pub input_requires_grad: [bool; 3],
    pub reduction: String,
    pub predictions: Tensor,
    pub targets: Tensor,
    /// The weight spread to the predictions' shape, and its own shape.
    pub weight: Option<(Tensor, Shape)>,
}
impl GradientFunction for BCELossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);
        let count = if self.reduction == "mean" {
            self.predictions.numel().max(1) as f64
        } else {
            1.0
        };
        let [prediction, target, by_weight] = self.input_requires_grad;
        let [by_prediction, by_target] = bce_gradients(
            &self.predictions,
            &self.targets,
            self.weight.as_ref().map(|(spread, _)| spread),
            grad_output,
            count,
            [prediction, target],
        )?;
        if let Some(grad) = by_target {
            accumulate_grad(&mut gradients, self.input_ids[1], grad)?;
        }
        if let Some(grad) = by_prediction {
            accumulate_grad(&mut gradients, self.input_ids[0], grad)?;
        }
        if let (true, Some((_, shape))) = (by_weight, &self.weight) {
            let grad =
                bce_weight_gradient(&self.predictions, &self.targets, grad_output, count, shape)?;
            accumulate_grad(&mut gradients, self.input_ids[2], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// The gradient of a binary cross entropy's weight, of `shape`: for each of
/// its values `Σ term g / count` over the terms it scales -- one where it has
/// the predictions' shape, and where it broadcasts every term along the axes
/// it spreads over -- the float nearest the exact total, each group of terms
/// gathered and summed as the loss sums them; see
/// `arithmetic::exact_sum::bce_losses`.
fn bce_weight_gradient(
    predictions: &Tensor,
    targets: &Tensor,
    grad_output: &Tensor,
    count: f64,
    shape: &Shape,
) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::{Element, Output, bce_losses};
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
    let missing = || MinitensorError::internal_error("binary_cross_entropy: a float operand");
    let flows = flows.data().as_f64_slice().ok_or_else(missing)?;
    fn grouped<T: Element + Output>(
        (p, t): (&[T], &[T]),
        flows: &[f64],
        count: f64,
        (dims, shape): (&[usize], &Shape),
    ) -> Vec<T> {
        weight_gradient(
            dims,
            shape,
            (flows, count),
            &|order, scale, divisor| match order {
                None => bce_losses((p, t), Some(scale), divisor),
                Some(order) => bce_losses(
                    (&gathered(p, order), &gathered(t, order)),
                    Some(scale),
                    divisor,
                ),
            },
        )
    }
    let layout = (p.shape().dims(), shape);
    let (dtype, device) = (p.dtype(), p.device());
    let data = match dtype {
        DataType::Float32 => {
            let (x, y) = (p.data().as_f32_slice(), t.data().as_f32_slice());
            let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
            TensorData::from_vec(grouped((x, y), flows, count, layout), dtype, device)
        }
        _ => {
            let (x, y) = (p.data().as_f64_slice(), t.data().as_f64_slice());
            let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
            TensorData::from_vec(grouped((x, y), flows, count, layout), dtype, device)
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        shape.clone(),
        dtype,
        device,
        false,
    ))
}

/// The gradient of `binary_cross_entropy_with_logits`'s weight, of `shape`,
/// as [`bce_weight_gradient`] takes a binary cross entropy's: each value's
/// `Σ term g / count` over the terms it scales, the float nearest its exact
/// total; see `arithmetic::exact_sum::logit_losses`.
fn logit_weight_gradient(
    (logits, targets, pos_weight): (&Tensor, &Tensor, Option<&Tensor>),
    grad_output: &Tensor,
    count: f64,
    shape: &Shape,
) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::{Element, Output, logit_losses};
    let (x, t) = (logits.contiguous()?, targets.contiguous()?);
    let w = pos_weight.map(Tensor::contiguous).transpose()?;
    let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
    let missing =
        || MinitensorError::internal_error("binary_cross_entropy_with_logits: a float operand");
    let flows = flows.data().as_f64_slice().ok_or_else(missing)?;
    fn grouped<T: Element + Output>(
        (x, t, w): (&[T], &[T], Option<&[T]>),
        flows: &[f64],
        count: f64,
        (dims, shape): (&[usize], &Shape),
    ) -> Vec<T> {
        weight_gradient(dims, shape, (flows, count), &|order, scale, divisor| {
            let Some(order) = order else {
                return logit_losses((x, t, w), Some(scale), divisor);
            };
            let (x, t) = (gathered(x, order), gathered(t, order));
            let w = w.map(|w| gathered(w, order));
            logit_losses((&x, &t, w.as_deref()), Some(scale), divisor)
        })
    }
    let layout = (x.shape().dims(), shape);
    let (dtype, device) = (x.dtype(), x.device());
    macro_rules! gradient {
        ($slice:ident) => {{
            let (a, b) = (x.data().$slice(), t.data().$slice());
            let (a, b) = (a.ok_or_else(missing)?, b.ok_or_else(missing)?);
            let c = match &w {
                Some(w) => Some(w.data().$slice().ok_or_else(missing)?),
                None => None,
            };
            TensorData::from_vec(grouped((a, b, c), flows, count, layout), dtype, device)
        }};
    }
    let data = match dtype {
        DataType::Float32 => gradient!(as_f32_slice),
        _ => gradient!(as_f64_slice),
    };
    Ok(Tensor::new(
        Arc::new(data),
        shape.clone(),
        dtype,
        device,
        false,
    ))
}

/// The values at the places `order` gives.
fn gathered<T: Copy>(values: &[T], order: &[usize]) -> Vec<T> {
    order.iter().map(|&i| values[i]).collect()
}

/// For a weight of `shape` that scales the terms of a tensor of `dims`, each
/// of its values' total `Σ term g / count` over the terms it scales, `g` the
/// incoming gradients `flows`, one for all or one a term: `losses` takes the
/// terms -- all of them in order where it is given no places, and otherwise
/// those at the places given -- each times its incoming gradient over a
/// divisor, and with a further divisor their total over it. Where the
/// weight has the tensor's shape each value has one term; otherwise each
/// value's terms are gathered and totalled together.
#[allow(clippy::type_complexity)]
fn weight_gradient<T: Copy>(
    dims: &[usize],
    shape: &Shape,
    (flows, count): (&[f64], f64),
    losses: &dyn Fn(Option<&[usize]>, (&[f64], f64), Option<f64>) -> Vec<T>,
) -> Vec<T> {
    let places = weight_places(dims, shape.dims());
    let groups = shape.numel();
    if groups == places.len() && places.iter().enumerate().all(|(i, &at)| i == at) {
        return losses(None, (flows, count), None);
    }
    // Each group's terms side by side, in the order they come.
    let mut starts = vec![0usize; groups + 1];
    for &at in &places {
        starts[at + 1] += 1;
    }
    for group in 0..groups {
        starts[group + 1] += starts[group];
    }
    let mut order = vec![0usize; places.len()];
    let mut next = starts.clone();
    for (i, &at) in places.iter().enumerate() {
        order[next[at]] = i;
        next[at] += 1;
    }
    (0..groups)
        .map(|group| {
            let order = &order[starts[group]..starts[group + 1]];
            let flows = if flows.len() == 1 {
                flows.to_vec()
            } else {
                gathered(flows, order)
            };
            losses(Some(order), (&flows, 1.0), Some(count))[0]
        })
        .collect()
}

/// For each element of a tensor of `dims`, row by row, where the value of a
/// weight of shape `weight` that broadcasts to it lies in the weight.
fn weight_places(dims: &[usize], weight: &[usize]) -> Vec<usize> {
    let offset = dims.len() - weight.len();
    // The weight's stride along each axis, zero where it is broadcast.
    let mut strides = vec![0usize; dims.len()];
    let mut stride = 1;
    for (axis, &size) in weight.iter().enumerate().rev() {
        if size != 1 {
            strides[offset + axis] = stride;
        }
        stride *= size;
    }
    let numel: usize = dims.iter().product();
    let mut index = vec![0usize; dims.len()];
    let mut places = Vec::with_capacity(numel);
    for _ in 0..numel {
        places.push(index.iter().zip(&strides).map(|(i, s)| i * s).sum());
        for axis in (0..dims.len()).rev() {
            index[axis] += 1;
            if index[axis] < dims[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    places
}

/// Binary cross entropy's gradients at `predictions` against `targets`, times
/// the incoming gradient -- one value, or one an element -- and over `count`:
/// the derivative of the forward as it takes the loss, each logarithm floored
/// at -100. See `arithmetic::exact_sum::bce_slopes`, which rounds each once.
///
/// In the prediction it is `(p - t) / (p (1 - p))` where neither logarithm is
/// floored, and where one is, the other term's alone: `-t / p` or
/// `(1 - t) / (1 - p)`. Its denominator was clamped at `1e-12`, which is no
/// derivative of the forward: a float32 prediction of `1e-15` against a target
/// of 0 had a slope of `0.001` where it is 1, and against 1 one of `-1e12`
/// where it is `-1e15` -- which through a sigmoid left a confidently wrong
/// logit of -40 with `-4e-6` of the `-1` it moves the loss by.
///
/// In the target it is `log((1 - p) / p)`, each logarithm floored, and near a
/// half `log1p((1 - 2p) / p)`, where the two logarithms all but cancel.
fn bce_gradients(
    predictions: &Tensor,
    targets: &Tensor,
    weight: Option<&Tensor>,
    grad_output: &Tensor,
    count: f64,
    wanted: [bool; 2],
) -> Result<[Option<Tensor>; 2]> {
    use crate::ops::arithmetic::exact_sum::bce_slopes;
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
    let missing = || MinitensorError::internal_error("binary_cross_entropy: a float operand");
    let flows = flows.data().as_f64_slice().ok_or_else(missing)?;
    let weights = weight.map(|w| w.astype(DataType::Float64)).transpose()?;
    let weights = (weights.as_ref())
        .map(|w| w.data().as_f64_slice().ok_or_else(missing))
        .transpose()?;
    let (dtype, device) = (p.dtype(), p.device());
    let mut out = [None, None];
    for (which, slot) in out.iter_mut().enumerate() {
        if !wanted[which] {
            continue;
        }
        let of_target = which == 1;
        let data = match dtype {
            DataType::Float32 => {
                let (x, y) = (p.data().as_f32_slice(), t.data().as_f32_slice());
                let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
                let slopes = bce_slopes((x, y), flows, weights, count, of_target);
                TensorData::from_vec(slopes, dtype, device)
            }
            DataType::Float64 => {
                let (x, y) = (p.data().as_f64_slice(), t.data().as_f64_slice());
                let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
                let slopes = bce_slopes((x, y), flows, weights, count, of_target);
                TensorData::from_vec(slopes, dtype, device)
            }
            other => {
                return Err(MinitensorError::invalid_operation(format!(
                    "binary_cross_entropy needs floating-point inputs, got {other:?}"
                )));
            }
        };
        *slot = Some(Tensor::new(
            Arc::new(data),
            predictions.shape().clone(),
            dtype,
            device,
            false,
        ));
    }
    Ok(out)
}

/// Gradient function for binary cross entropy computed from logits.
///
/// The whole point of fusing the sigmoid into the loss is that this gradient
/// has a closed form that never saturates: `(1 - t) s(x) - w t s(-x)` in the
/// logit, `w` the positive class's weight and each sigmoid of its own sign,
/// and `-x + (w - 1) softplus(-x)` in the target, each rounded once (see
/// [`bce_logit_gradients`]). Going through `sigmoid` and then
/// `binary_cross_entropy` instead takes the slope from a rounded `s(x)`,
/// exactly one past 17 in float32, and a confidently wrong logit's gradient,
/// near one in size, is lost.
pub struct BCEWithLogitsLossBackward {
    /// The logits', the targets' and, where there is one, the weight's.
    pub input_ids: Vec<TensorId>,
    /// Which of [logits, targets, weight] actually need a gradient; each is
    /// computed only when it does.
    pub input_requires_grad: [bool; 3],
    pub reduction: String,
    pub logits: Tensor,
    pub targets: Tensor,
    /// Already broadcast to the logits' shape by the forward pass, so the
    /// backward is a flat elementwise walk.
    pub pos_weight: Option<Tensor>,
    /// The weight spread to the logits' shape, and its own shape.
    pub weight: Option<(Tensor, Shape)>,
}
impl GradientFunction for BCEWithLogitsLossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(3);
        let count = if self.reduction == "mean" {
            self.logits.numel() as f64
        } else {
            1.0
        };
        let operands = (&self.logits, &self.targets, self.pos_weight.as_ref());
        let [logit, target, by_weight] = self.input_requires_grad;
        let spread = self.weight.as_ref().map(|(spread, _)| spread);
        let grads = bce_logit_gradients(operands, spread, grad_output, count, [logit, target])?;
        for (&id, grad) in self.input_ids.iter().zip(grads) {
            if let Some(grad) = grad {
                accumulate_grad(&mut gradients, id, grad)?;
            }
        }
        if let (true, Some((_, shape))) = (by_weight, &self.weight) {
            let grad = logit_weight_gradient(operands, grad_output, count, shape)?;
            accumulate_grad(&mut gradients, self.input_ids[2], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// The gradients of `binary_cross_entropy_with_logits` in its logits and
/// targets, those `wanted`: each term's slope -- `(1 - t) s(x) - w t s(-x)`
/// in the logit and `-x + (w - 1) softplus(-x)` in the target -- times the
/// incoming gradient and the term's `weight` over `count`, rounded once (see
/// [`logit_slopes`]).
///
/// [`logit_slopes`]: crate::ops::arithmetic::exact_sum::logit_slopes
fn bce_logit_gradients(
    (logits, targets, pos_weight): (&Tensor, &Tensor, Option<&Tensor>),
    weight: Option<&Tensor>,
    grad_output: &Tensor,
    count: f64,
    wanted: [bool; 2],
) -> Result<[Option<Tensor>; 2]> {
    use crate::ops::arithmetic::exact_sum::logit_slopes;
    let (x, t) = (logits.contiguous()?, targets.contiguous()?);
    let w = pos_weight.map(Tensor::contiguous).transpose()?;
    let flows = grad_output.astype(DataType::Float64)?.contiguous()?;
    let missing =
        || MinitensorError::internal_error("binary_cross_entropy_with_logits: a float operand");
    let flows = flows.data().as_f64_slice().ok_or_else(missing)?;
    let weights = weight.map(|v| v.astype(DataType::Float64)).transpose()?;
    let weights = (weights.as_ref())
        .map(|v| v.data().as_f64_slice().ok_or_else(missing))
        .transpose()?;
    let (dtype, device) = (x.dtype(), x.device());
    let mut out = [None, None];
    for (which, slot) in out.iter_mut().enumerate() {
        if !wanted[which] {
            continue;
        }
        let of_target = which == 1;
        macro_rules! slopes {
            ($slice:ident) => {{
                let (x, t) = (x.data().$slice(), t.data().$slice());
                let (x, t) = (x.ok_or_else(missing)?, t.ok_or_else(missing)?);
                let w = match &w {
                    Some(w) => Some(w.data().$slice().ok_or_else(missing)?),
                    None => None,
                };
                let values = logit_slopes((x, t, w), (flows, weights), count, of_target);
                TensorData::from_vec(values, dtype, device)
            }};
        }
        let data = match dtype {
            DataType::Float32 => slopes!(as_f32_slice),
            DataType::Float64 => slopes!(as_f64_slice),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "binary_cross_entropy_with_logits requires floating point tensors",
                ));
            }
        };
        *slot = Some(Tensor::new(
            Arc::new(data),
            logits.shape().clone(),
            dtype,
            device,
            false,
        ));
    }
    Ok(out)
}

/// Gradient function for KL Divergence loss
pub struct KLDivLossBackward {
    pub predictions_shape: Vec<usize>,
    pub targets_shape: Vec<usize>,
    pub input_ids: [TensorId; 2],
    /// Which of [predictions, targets] actually need a gradient. Targets
    /// almost never do, so their gradient chain is skipped entirely.
    pub input_requires_grad: [bool; 2],
    pub reduction: String,
    pub predictions: Tensor,
    pub targets: Tensor,
}
impl KLDivLossBackward {
    /// The divisor the forward pass applied, so the gradient is scaled by the
    /// same amount. Reading it off `reduction` rather than assuming `numel` is
    /// what keeps `mean` and `batchmean` from silently disagreeing with the
    /// forward, as they did when this hard-coded `numel` for `mean` while the
    /// forward divided by the batch size.
    fn reduction_divisor(&self) -> Option<f64> {
        match self.reduction.as_str() {
            "mean" => Some((self.predictions.numel().max(1)) as f64),
            "batchmean" => Some(crate::ops::loss::kl_div_batch_size(&self.predictions)),
            _ => None,
        }
    }
}

impl GradientFunction for KLDivLossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let divisor = self.reduction_divisor().unwrap_or(1.0);
        let [by_prediction, by_target] = crate::ops::loss::kl_gradients(
            (&self.predictions, &self.targets),
            grad_output,
            divisor,
            self.input_requires_grad,
        )?;
        if let Some(grad) = by_prediction {
            accumulate_grad(&mut gradients, self.input_ids[0], grad)?;
        }
        if let Some(grad) = by_target {
            accumulate_grad(&mut gradients, self.input_ids[1], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for Focal loss
pub struct FocalLossBackward {
    pub predictions_shape: Vec<usize>,
    pub targets_shape: Vec<usize>,
    pub input_ids: [TensorId; 2],
    /// Which of [predictions, targets] actually need a gradient; each is
    /// computed only when it does. Class indices never do.
    pub input_requires_grad: [bool; 2],
    pub alpha: f64,
    pub gamma: f64,
    pub reduction: String,
    /// The logits, from which the backward forms each row's probabilities
    /// again; see [`crate::ops::loss::focal_values`].
    pub logits: Tensor,
    pub targets: Tensor,
}
impl GradientFunction for FocalLossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        use crate::ops::loss::{Focal, focal_values};
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        // Per sample, FL = alpha * sum_j t_j f(p_j) with f(p) = -(1 - p)^gamma
        // ln p over the class axis, for targets that are one-hot or any
        // distribution over the classes, `p` the softmax of the logits. Its
        // incoming gradient is one value per sample after `"none"`, and one
        // for them all after `"sum"`, or after `"mean"` divided by their
        // count.
        let classes = self.predictions_shape.last().copied().unwrap_or(1).max(1);
        let samples = self.predictions_shape.iter().product::<usize>() / classes;
        let up: Vec<f64> = match grad_output.dtype() {
            DataType::Float32 => grad_output
                .contiguous()?
                .data()
                .as_f32_slice()
                .map(|g| g.iter().map(|&v| f64::from(v)).collect())
                .unwrap_or_default(),
            DataType::Float64 => grad_output
                .contiguous()?
                .data()
                .as_f64_slice()
                .map(<[f64]>::to_vec)
                .unwrap_or_default(),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "focal_loss requires floating point tensors",
                ));
            }
        };
        // The mean's count is the values' divisor, so that each is rounded
        // once rather than after a quotient rounded already.
        let divisor = match self.reduction.as_str() {
            "mean" if up.len() == 1 => samples.max(1) as f64,
            _ => 1.0,
        };
        let params = (self.alpha, self.gamma);
        let (logits, targets) = (&self.logits, &self.targets);
        if self.input_requires_grad[1] {
            let grad = focal_values(logits, targets, params, &up, divisor, Focal::Targets)?;
            accumulate_grad(&mut gradients, self.input_ids[1], grad)?;
        }
        if self.input_requires_grad[0] {
            let grad = focal_values(logits, targets, params, &up, divisor, Focal::Logits)?;
            accumulate_grad(&mut gradients, self.input_ids[0], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for the CTC loss.
///
/// The forward-backward pass already produced the exact gradient of the loss
/// with respect to `log_probs`, with the reduction's per-sample scaling folded
/// in, so nothing is recomputed here. What is left is the upstream factor --
/// and for `"none"` that is one number per batch element, which has to meet the
/// *batch* axis of a `(steps, batch, classes)` gradient rather than the last
/// axis that broadcasting from the right would line it up with.
pub struct CtcLossBackward {
    pub input_id: TensorId,
    pub reduction: String,
    pub gradient: Tensor,
}

impl GradientFunction for CtcLossBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let scaled = if self.reduction == "none" {
            let batch = grad_output.numel();
            let lined_up =
                crate::ops::shape_ops::reshape(grad_output, Shape::new(vec![1, batch, 1]))?;
            arithmetic::mul(&self.gradient, &lined_up)?
        } else {
            arithmetic::mul(&self.gradient, grad_output)?
        };
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, scaled)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `cosine_similarity`, and for each pair's term of
/// `cosine_embedding_loss` with `weights`: of the cosine `c = a . b / (A B)`, `A` and `B`
/// the operands' norms each floored at `floor`, which moves with `a` by
/// `(b - (a . b / |a|^2) a) / (A B)` where `a`'s norm is above the floor and
/// by `b / (A B)` where it is not -- and with `b` the same way round. Taken
/// in `reduction::cosine_gradient_slices`, the difference whole: as
/// `b / (A B) - c a / A^2` in the operands' dtype it was two terms that all
/// but cancel for operands that lie almost along each other.
pub struct CosineSimilarityBackward {
    /// The operands broadcast to one shape.
    pub a: Tensor,
    pub b: Tensor,
    /// What each pair's cosine gradient is taken times besides the incoming
    /// gradient: none for the cosine itself, and for `cosine_embedding_loss`
    /// -1 where a pair is similar, 1 where a dissimilar pair's cosine is
    /// above the margin and 0 where its term is flat.
    pub weights: Option<Vec<f64>>,
    /// What the incoming gradient is divided by: a mean's count of pairs,
    /// and one for anything else, divided exactly inside each slope.
    pub count: u64,
    pub axis: usize,
    pub floor: f64,
    /// The operands' own shapes, which their gradients are summed back to.
    pub shapes: [Shape; 2],
    pub input_ids: [TensorId; 2],
    pub input_requires_grad: [bool; 2],
}

impl GradientFunction for CosineSimilarityBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);
        let grad_output = grad_output.contiguous()?;
        let mut up: Vec<f64> = match grad_output.dtype() {
            DataType::Float32 => grad_output
                .data()
                .as_f32_slice()
                .map(|g| g.iter().map(|&v| f64::from(v)).collect())
                .unwrap_or_default(),
            _ => grad_output
                .data()
                .as_f64_slice()
                .map(<[f64]>::to_vec)
                .unwrap_or_default(),
        };
        let pairs = self.a.numel() / self.a.size(self.axis)?.max(1);
        if up.len() == 1 && pairs != 1 {
            up = vec![up[0]; pairs];
        }
        if let Some(weights) = &self.weights {
            for (g, &w) in up.iter_mut().zip(weights) {
                *g *= w;
            }
        }
        for which in 0..2 {
            if !self.input_requires_grad[which] {
                continue;
            }
            let full = reduction::cosine_gradient_slices(
                &self.a,
                &self.b,
                (&up, self.count),
                self.axis,
                self.floor,
                which,
            )?;
            let grad = reduce_gradient_for_broadcasting(&full, &self.shapes[which])?;
            accumulate_grad(&mut gradients, self.input_ids[which], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}
