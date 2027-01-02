// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::autograd::with_grad_fn;
use std::borrow::Cow;

use crate::ops::arithmetic::exact_sum::Slope;
use crate::{
    autograd::{
        BCELossBackward, BCEWithLogitsLossBackward, FocalLossBackward, KLDivLossBackward,
        NoGradGuard, RegressionLossBackward, manual_backward_needed,
    },
    error::{MinitensorError, Result},
    ops::{
        activation::abs as activation_abs,
        arithmetic::sub,
        floats::{Floats, Numbers, float_tensor, nearest_for},
        reduction::{mean, sum},
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

/// Mean Squared Error (MSE) loss function
///
/// Computes the mean squared error between predictions and targets:
/// MSE = (1/n) * Σ(predictions - targets)², the float nearest the exact
/// value, as is the sum, and each unreduced square.
///
/// # Arguments
/// * `predictions` - Model predictions tensor
/// * `targets` - Ground truth targets tensor
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
///
/// # Returns
/// * `Result<Tensor>` - The computed MSE loss
pub fn mse_loss(predictions: &Tensor, targets: &Tensor, reduction: &str) -> Result<Tensor> {
    // Validate inputs
    let (predictions, targets) = difference_operands(predictions, targets)?;
    let (predictions, targets) = (predictions.as_ref(), targets.as_ref());

    let needs_grad = manual_backward_needed(&[predictions, targets]);

    // Analytical backward below, so the primitive subtract/multiply/reduce
    // graph is not recorded as well -- see [`manual_backward_needed`].
    let loss = {
        let _guard = NoGradGuard::new();

        // The loss is the float nearest the exact value: each square of an
        // exact difference, or their mean or sum, rounded once.
        match reduction {
            "mean" | "sum" => exact_difference_loss(predictions, targets, false, reduction)?,
            "none" => squared_differences(predictions, targets)?,
            _ => return Err(invalid_reduction(reduction, false)),
        }
    };
    if !needs_grad {
        return Ok(loss);
    }
    regression_backward(loss, (predictions, targets), Slope::Squared, reduction)
}

/// Mean Absolute Error (MAE) loss function
///
/// Computes the mean absolute error between predictions and targets:
/// MAE = (1/n) * Σ|predictions - targets|, the float nearest the exact
/// value, as is the sum.
///
/// # Arguments
/// * `predictions` - Model predictions tensor
/// * `targets` - Ground truth targets tensor
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
///
/// # Returns
/// * `Result<Tensor>` - The computed MAE loss
pub fn mae_loss(predictions: &Tensor, targets: &Tensor, reduction: &str) -> Result<Tensor> {
    // Validate inputs
    let (predictions, targets) = difference_operands(predictions, targets)?;
    let (predictions, targets) = (predictions.as_ref(), targets.as_ref());

    // The forward is computed on detached data (the gradient is provided by
    // the analytical backward from the operands), so gate on the inputs and
    // enable grad on the loss explicitly.
    let needs_grad = manual_backward_needed(&[predictions, targets]);

    let loss = {
        let _guard = NoGradGuard::new();

        // The mean or sum is of the exact magnitudes, rounded once, and each
        // unreduced magnitude that of a difference rounded once already.
        match reduction {
            "mean" | "sum" => exact_difference_loss(predictions, targets, true, reduction)?,
            "none" => activation_abs(&sub(predictions, targets)?.detach())?,
            _ => return Err(invalid_reduction(reduction, false)),
        }
    };
    if !needs_grad {
        return Ok(loss);
    }
    regression_backward(loss, (predictions, targets), Slope::Absolute, reduction)
}
/// Refuse a value outside `[0, 1]` where binary cross entropy reads a
/// probability. A NaN is let through: it makes the loss NaN, which is how a
/// diverged model shows up in every loss here.
///
/// Out of range, the loss has no meaning and does not say so: a prediction of
/// 1.5 for a target of 1 scored -0.405, a loss below zero, so an output layer
/// missing its sigmoid trained against an objective that rewarded leaving the
/// unit interval.
fn ensure_probabilities(tensor: &Tensor, what: &str) -> Result<()> {
    let tensor = tensor.contiguous()?;
    // NaN is let through on purpose: it is no claim about the unit interval,
    // and it reaches the loss as NaN, as a NaN does everywhere else.
    let inside = match tensor.dtype() {
        DataType::Float32 => tensor.data().as_f32_slice().is_none_or(|values| {
            values
                .iter()
                .all(|&v| v.is_nan() || (0.0..=1.0).contains(&v))
        }),
        DataType::Float64 => tensor.data().as_f64_slice().is_none_or(|values| {
            values
                .iter()
                .all(|&v| v.is_nan() || (0.0..=1.0).contains(&v))
        }),
        _ => true,
    };
    if inside {
        Ok(())
    } else {
        Err(MinitensorError::invalid_argument(format!(
            "binary_cross_entropy requires every {what} to lie in [0, 1]; for \
             unbounded scores use binary_cross_entropy_with_logits"
        )))
    }
}

/// Reject a negative entry in a tensor of probabilities for `kl_div`.
///
/// A probability is never below zero, and the logarithm the divergence takes
/// has no value there. It used to be read as a probability of exactly zero --
/// the log of a non-positive value was taken to be `-inf` -- so a negative
/// prediction reported an infinite divergence: a plausible-looking answer to
/// a question that had none. NaN is let through, and reaches the loss as NaN.
fn ensure_non_negative_probabilities(tensor: &Tensor, what: &str) -> Result<()> {
    let tensor = tensor.contiguous()?;
    let negative = match tensor.dtype() {
        DataType::Float32 => tensor
            .data()
            .as_f32_slice()
            .and_then(|values| values.iter().copied().find(|&v| v < 0.0))
            .map(f64::from),
        DataType::Float64 => tensor
            .data()
            .as_f64_slice()
            .and_then(|values| values.iter().copied().find(|&v| v < 0.0)),
        _ => None,
    };
    match negative {
        Some(value) => Err(MinitensorError::invalid_argument(format!(
            "kl_div takes probabilities, and the {what} holds {value}; a \
             probability is never negative"
        ))),
        None => Ok(()),
    }
}

/// Binary Cross Entropy loss function
///
/// Computes the binary cross entropy loss between predictions and targets:
/// BCE = -Σ(targets * log_tensor(predictions) + (1 - targets) * log_tensor(1 - predictions))
///
/// # Arguments
/// * `predictions` - Model predictions tensor (probabilities between 0 and 1)
/// * `targets` - Ground truth targets tensor (0 or 1)
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
///
/// # Returns
/// * `Result<Tensor>` - The computed BCE loss
pub fn binary_cross_entropy_loss(
    predictions: &Tensor,
    targets: &Tensor,
    reduction: &str,
) -> Result<Tensor> {
    binary_cross_entropy_weighted(predictions, targets, None, reduction)
}

/// [`binary_cross_entropy_loss`] with each term times `weight`, a tensor
/// that broadcasts to the predictions' shape (see [`spread_weight`]): each
/// weighted term, and for a sum or a mean their total, the float nearest its
/// exact value, the weight taken inside the kernel rather than times the term
/// rounded; so is each gradient, the weight's too -- over the terms each of
/// its values scales, where it broadcasts, and in its own dtype.
pub fn binary_cross_entropy_weighted(
    predictions: &Tensor,
    targets: &Tensor,
    weight: Option<&Tensor>,
    reduction: &str,
) -> Result<Tensor> {
    // Validate inputs
    let (predictions, targets) = loss_operands(predictions, targets)?;
    let (predictions, targets) = (predictions.as_ref(), targets.as_ref());
    ensure_probabilities(predictions, "prediction")?;
    ensure_probabilities(targets, "target")?;
    let spread = weight
        .map(|weight| spread_weight("binary_cross_entropy", "weight", weight, predictions))
        .transpose()?;

    let mut grads = vec![predictions, targets];
    grads.extend(weight);
    let needs_grad = manual_backward_needed(&grads);

    // Analytical backward below, so the primitive graph is not recorded as
    // well -- see [`manual_backward_needed`].
    let loss = {
        let _guard = NoGradGuard::new();

        // BCE: -w [targets * log(predictions) + (1 - targets) * log(1 - predictions)],
        // each term and for a sum or a mean their total the float nearest its
        // exact value; see [`bce_values`]. The logs are clamped to >= -100 so
        // a saturated prediction (exactly 0 or 1) yields a finite loss instead
        // of +inf, and `log(1 - p)` is of the exact `1 - p`: rounded first,
        // for a small prediction against a target of 0 -- a loss near `p` --
        // the rounding was most of the answer.
        bce_values(predictions, targets, spread.as_ref(), reduction)?
    };

    // Set up gradient function if needed
    if needs_grad {
        let mut input_ids = vec![predictions.id(), targets.id()];
        input_ids.extend(weight.map(|weight| weight.id()));
        let grad_fn = Arc::new(BCELossBackward {
            predictions_shape: predictions.shape().dims().to_vec(),
            targets_shape: targets.shape().dims().to_vec(),
            input_ids,
            input_requires_grad: [
                predictions.requires_grad(),
                targets.requires_grad(),
                weight.is_some_and(|weight| weight.requires_grad()),
            ],
            reduction: reduction.to_string(),
            predictions: predictions.clone().detach(),
            targets: targets.clone().detach(),
            weight: spread.zip(weight.map(|weight| weight.shape().clone())),
        });

        let mut loss_with_grad = loss.requires_grad_(true);
        loss_with_grad = with_grad_fn(loss_with_grad, grad_fn)?;

        Ok(loss_with_grad)
    } else {
        Ok(loss)
    }
}

/// `binary_cross_entropy`'s values: each term, times its weight where there
/// is one, or for a sum or a mean their total over the count, the float
/// nearest its exact value; see `arithmetic::exact_sum::bce_losses`. A mean
/// over no terms is NaN.
fn bce_values(
    predictions: &Tensor,
    targets: &Tensor,
    weight: Option<&Tensor>,
    reduction: &str,
) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::bce_losses;
    let divisor = match reduction {
        "none" => None,
        "sum" => Some(1.0),
        "mean" => Some(predictions.numel() as f64),
        _ => return Err(invalid_reduction(reduction, false)),
    };
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let (dtype, device) = (p.dtype(), p.device());
    let missing = || MinitensorError::internal_error("binary_cross_entropy: a float slice");
    let weights = weight
        .map(|weight| weight.astype(DataType::Float64))
        .transpose()?;
    let weights = (weights.as_ref())
        .map(|weights| weights.data().as_f64_slice().ok_or_else(missing))
        .transpose()?;
    let scale = weights.map(|weights| (weights, 1.0));
    let data = match dtype {
        DataType::Float32 => {
            let x = p.data().as_f32_slice().ok_or_else(missing)?;
            let y = t.data().as_f32_slice().ok_or_else(missing)?;
            TensorData::from_vec(bce_losses((x, y), scale, divisor), dtype, device)
        }
        DataType::Float64 => {
            let x = p.data().as_f64_slice().ok_or_else(missing)?;
            let y = t.data().as_f64_slice().ok_or_else(missing)?;
            TensorData::from_vec(bce_losses((x, y), scale, divisor), dtype, device)
        }
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "binary_cross_entropy needs floating-point inputs, got {other:?}"
            )));
        }
    };
    let shape = if divisor.is_some() {
        Shape::scalar()
    } else {
        p.shape().clone()
    };
    Ok(Tensor::new(Arc::new(data), shape, dtype, device, false))
}

/// Binary cross entropy computed directly from logits.
///
/// Mathematically this equals `binary_cross_entropy(sigmoid(logits), targets)`,
/// but the two are not interchangeable in floating point. Splitting the sigmoid
/// out lets it saturate — in f32 `sigmoid(-30)` rounds to `9.36e-14` and
/// `sigmoid(-90)` to exactly `0` — and the logarithm that follows then has to be
/// clamped to keep the loss finite. The clamp rescues the loss value but not its
/// derivative: at a logit of -30 against a target of 1, the gradient should be
/// -1 (the largest signal the loss can produce, from a confident and completely
/// wrong prediction), yet the split path returns about -0.09, and beyond -50 it
/// returns 0. Training stalls precisely on the examples it most needs to learn
/// from.
///
/// Fusing the sigmoid in keeps every intermediate in range, so the loss needs no
/// clamp and the gradient stays exact at any logit magnitude. Each term, and
/// each sum and mean, is the float nearest its exact value; see
/// `bce_with_logits_values`.
///
/// # Arguments
/// * `logits` - Unnormalized scores; **not** probabilities
/// * `targets` - Ground truth in [0, 1]
/// * `pos_weight` - Optional weight for the positive class, broadcast against
///   `targets`. A value above 1 trades precision for recall, which is the usual
///   reason to reach for it on an imbalanced dataset.
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
pub fn binary_cross_entropy_with_logits_loss(
    logits: &Tensor,
    targets: &Tensor,
    pos_weight: Option<&Tensor>,
    reduction: &str,
) -> Result<Tensor> {
    binary_cross_entropy_with_logits_weighted(logits, targets, (pos_weight, None), reduction)
}

/// [`binary_cross_entropy_with_logits_loss`] with a `weight` as well, which
/// scales each element's whole term and broadcasts to the logits' shape (see
/// [`spread_weight`]): each weighted term, and each sum and mean, is the float
/// nearest its exact value, the weight taken inside the kernel -- a mean
/// still divides by the count of terms. So are the gradients, in the
/// weight's the terms it scales times their incoming gradients over the
/// count, in its own dtype; see `BCEWithLogitsLossBackward`.
pub fn binary_cross_entropy_with_logits_weighted(
    logits: &Tensor,
    targets: &Tensor,
    (pos_weight, weight): (Option<&Tensor>, Option<&Tensor>),
    reduction: &str,
) -> Result<Tensor> {
    let (logits, targets) = loss_operands(logits, targets)?;
    let (logits, targets) = (logits.as_ref(), targets.as_ref());
    let op = "binary_cross_entropy_with_logits";
    // Spread up front, so that the forward kernel and the backward both see
    // flat, aligned buffers rather than re-deriving the mapping.
    let pos_weight = pos_weight
        .map(|w| spread_weight(op, "pos_weight", w, logits))
        .transpose()?;
    let spread = weight
        .map(|w| spread_weight(op, "weight", w, logits))
        .transpose()?;

    let divisor = match reduction {
        "none" => None,
        "sum" => Some(1.0),
        "mean" => Some(logits.numel() as f64),
        _ => return Err(invalid_reduction(reduction, false)),
    };
    let logits_detached = logits.detach();
    let targets_detached = targets.detach();
    let loss = bce_with_logits_values(
        &logits_detached,
        &targets_detached,
        (pos_weight.as_ref(), spread.as_ref()),
        divisor,
    )?;

    // The forward runs on detached data (the exact gradient comes from
    // BCEWithLogitsLossBackward), so gate on the inputs and turn grad back on
    // explicitly rather than letting it propagate.
    let wanted = [
        logits.requires_grad(),
        targets.requires_grad(),
        weight.is_some_and(|weight| weight.requires_grad()),
    ];
    if wanted.contains(&true) && crate::autograd::is_grad_enabled() {
        let mut input_ids = vec![logits.id(), targets.id()];
        input_ids.extend(weight.map(|weight| weight.id()));
        let grad_fn = Arc::new(BCEWithLogitsLossBackward {
            input_ids,
            input_requires_grad: wanted,
            reduction: reduction.to_string(),
            logits: logits_detached,
            targets: targets_detached,
            pos_weight,
            weight: spread.zip(weight.map(|weight| weight.shape().clone())),
        });

        let loss_with_grad = loss.requires_grad_(true);
        with_grad_fn(loss_with_grad, grad_fn)
    } else {
        Ok(loss)
    }
}

/// Kullback-Leibler divergence loss function
///
/// Computes KL divergence between target and prediction distributions:
/// KL(target || prediction) = Σ target * (log_tensor(target) - log_tensor(prediction))
/// Divisor for the `batchmean` reduction: the leading dimension, or 1 for a
/// single distribution stored as a 1-D tensor.
pub(crate) fn kl_div_batch_size(predictions: &Tensor) -> f64 {
    match predictions.shape().dims() {
        [batch, _rest @ ..] if !_rest.is_empty() => (*batch).max(1) as f64,
        _ => 1.0,
    }
}

/// `kl_div`'s loss for targets `t` and predictions `p` of one shape: each
/// term `t log(t / p)` for `"none"`, and otherwise their total over the
/// divisor of the reduction -- one, the count of terms, or the batch for
/// `"batchmean"` -- each the float nearest its exact value; see
/// `arithmetic::exact_sum::kl_losses`. A mean over no terms is NaN.
fn kl_values(targets: &Tensor, predictions: &Tensor, reduction: &str) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::kl_losses;
    let divisor = match reduction {
        "none" => None,
        "sum" => Some(1.0),
        "mean" => Some(predictions.numel() as f64),
        "batchmean" => Some(match predictions.shape().dims() {
            [batch, rest @ ..] if !rest.is_empty() => *batch as f64,
            _ => 1.0,
        }),
        _ => return Err(invalid_reduction(reduction, true)),
    };
    let (t, p) = (targets.contiguous()?, predictions.contiguous()?);
    let (dtype, device) = (p.dtype(), p.device());
    let missing = || MinitensorError::internal_error("kl_div operands are not the loss's dtype");
    let data = match dtype {
        DataType::Float32 => {
            let x = t.data().as_f32_slice().ok_or_else(missing)?;
            let y = p.data().as_f32_slice().ok_or_else(missing)?;
            TensorData::from_vec(kl_losses(x, y, divisor), dtype, device)
        }
        DataType::Float64 => {
            let x = t.data().as_f64_slice().ok_or_else(missing)?;
            let y = p.data().as_f64_slice().ok_or_else(missing)?;
            TensorData::from_vec(kl_losses(x, y, divisor), dtype, device)
        }
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "kl_div needs floating-point inputs, got {other:?}"
            )));
        }
    };
    let shape = if divisor.is_some() {
        Shape::scalar()
    } else {
        p.shape().clone()
    };
    Ok(Tensor::new(Arc::new(data), shape, dtype, device, false))
}

/// `kl_div`'s gradients, in its predictions where `wanted[0]` and in its
/// targets where `wanted[1]`, the reduction having divided by `divisor`:
/// `-t g / (p n)` and `(1 + log(t / p)) g / n`, `g` the incoming gradient,
/// one value or one a term. The first is the float nearest its exact value
/// where the incoming gradient shares the operands' dtype, and so is the
/// second; see `arithmetic::exact_sum::kl_target_slopes`. A zero target's term is zero
/// whatever the prediction, and so is its gradient in the prediction, signed
/// as `-t g` signs it: it was `-(0 / 0)` against a zero prediction, NaN.
pub(crate) fn kl_gradients(
    (predictions, targets): (&Tensor, &Tensor),
    grad_output: &Tensor,
    divisor: f64,
    wanted: [bool; 2],
) -> Result<[Option<Tensor>; 2]> {
    use crate::ops::arithmetic::exact_sum::{Element, Output, divisor_slopes, kl_target_slopes};
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let upstream = grad_output.contiguous()?;
    let (dtype, device, n) = (p.dtype(), p.device(), p.numel());
    if upstream.numel() != 1 && upstream.numel() != n {
        return Err(MinitensorError::shape_mismatch(
            p.shape().dims().to_vec(),
            upstream.shape().dims().to_vec(),
        ));
    }
    let same = upstream.dtype() == dtype;
    // The incoming gradient's values in float64, where the target's gradient
    // or another dtype needs them.
    let flows = if wanted[1] || !same {
        let wide = upstream.astype(DataType::Float64)?;
        Floats::of(&wide)?.all().into_owned()
    } else {
        Vec::new()
    };
    /// The two gradients' values for operands of one float dtype.
    fn slopes<T: Element + Output>(
        (p, t): (&[T], &[T]),
        same: Option<&[T]>,
        (flows, divisor, wanted): (&[f64], f64, [bool; 2]),
    ) -> [Option<Vec<T>>; 2] {
        let flow = |i: usize| match same {
            Some(g) => g[if g.len() == 1 { 0 } else { i }].wide(),
            None => flows[if flows.len() == 1 { 0 } else { i }],
        };
        let by_prediction = wanted[0].then(|| {
            let mut values = match same {
                Some(g) => {
                    let g: Cow<'_, [T]> = if g.len() == 1 {
                        Cow::Owned(vec![g[0]; t.len()])
                    } else {
                        Cow::Borrowed(g)
                    };
                    divisor_slopes((t, &g), (p, Some(divisor)), 1)
                }
                // An incoming gradient of another dtype, as its values.
                None => (0..t.len())
                    .map(|i| T::narrow(-(t[i].wide() * flow(i)) / (p[i].wide() * divisor)))
                    .collect(),
            };
            for (i, value) in values.iter_mut().enumerate() {
                if t[i].wide() == 0.0 {
                    *value = T::narrow(-(t[i].wide() * flow(i)));
                }
            }
            values
        });
        let by_target = wanted[1].then(|| kl_target_slopes((t, p), flows, divisor));
        [by_prediction, by_target]
    }
    let missing = || MinitensorError::internal_error("kl_div backward: a float slice");
    let values = match dtype {
        DataType::Float32 => {
            let (x, y) = (p.data().as_f32_slice(), t.data().as_f32_slice());
            let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
            let g = same.then(|| upstream.data().as_f32_slice()).flatten();
            slopes((x, y), g, (&flows, divisor, wanted))
                .map(|values| values.map(|values| TensorData::from_vec(values, dtype, device)))
        }
        DataType::Float64 => {
            let (x, y) = (p.data().as_f64_slice(), t.data().as_f64_slice());
            let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
            let g = same.then(|| upstream.data().as_f64_slice()).flatten();
            slopes((x, y), g, (&flows, divisor, wanted))
                .map(|values| values.map(|values| TensorData::from_vec(values, dtype, device)))
        }
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "kl_div needs floating-point inputs, got {other:?}"
            )));
        }
    };
    let shape = p.shape().clone();
    Ok(values.map(|data| {
        data.map(|data| Tensor::new(Arc::new(data), shape.clone(), dtype, device, false))
    }))
}

pub fn kl_div_loss(predictions: &Tensor, targets: &Tensor, reduction: &str) -> Result<Tensor> {
    // Validate inputs
    let (predictions, targets) = loss_operands(predictions, targets)?;
    let (predictions, targets) = (predictions.as_ref(), targets.as_ref());
    ensure_non_negative_probabilities(predictions, "input")?;
    ensure_non_negative_probabilities(targets, "target")?;

    let needs_grad = manual_backward_needed(&[predictions, targets]);

    // Analytical backward below, so the primitive graph is not recorded as
    // well -- see [`manual_backward_needed`].
    let loss = {
        let _guard = NoGradGuard::new();

        // Each term `t log(t / p)`, and for a reduction their total over its
        // divisor, the float nearest its exact value; see [`kl_values`].
        //
        // A zero in the target makes that product `0 * -inf`, which is NaN, and
        // one NaN term takes the whole reduction with it. A zero-probability
        // class is an ordinary thing to ask for -- a one-hot target is nothing
        // but zeros and a one -- so `kl_div` against one returned NaN rather
        // than a loss. The term is defined as zero there, which is also its
        // limit as the target goes to zero, so the result is taken as zero
        // rather than the logarithm being nudged away from the singularity --
        // a zero *and* a zero prediction at the same position included.
        //
        // `mean` is the element-wise mean, as it is for every other loss here.
        // It used to divide by the batch dimension instead -- `batchmean` --
        // while [`KLDivLossBackward`] divided by the
        // element count, so forward and backward disagreed by a factor of
        // `numel / batch` (4x for a 3x4 input) whenever there was more than one
        // column. `batchmean` is now spelled out, and scales its gradient to match.
        kl_values(targets, predictions, reduction)?
    };

    // Set up gradient function if needed
    if needs_grad {
        let grad_fn = Arc::new(KLDivLossBackward {
            predictions_shape: predictions.shape().dims().to_vec(),
            targets_shape: targets.shape().dims().to_vec(),
            input_ids: [predictions.id(), targets.id()],
            input_requires_grad: [predictions.requires_grad(), targets.requires_grad()],
            reduction: reduction.to_string(),
            predictions: predictions.clone().detach(),
            targets: targets.clone().detach(),
        });

        let mut loss_with_grad = loss.requires_grad_(true);
        loss_with_grad = with_grad_fn(loss_with_grad, grad_fn)?;

        Ok(loss_with_grad)
    } else {
        Ok(loss)
    }
}

/// Focal loss function for handling class imbalance
///
/// Computes the focal loss, which is a modified cross entropy loss:
/// FL = -α * (1 - p_t)^γ * log(p_t)
/// where p_t is the predicted probability for the true class, summed over the
/// classes against a distribution target. Each value -- a sample's loss, or
/// their sum or mean -- is the one of the logits' dtype nearest the exact one;
/// see [`focal_values`].
///
/// # Arguments
/// * `predictions` - Model predictions (logits) tensor
/// * `targets` - Ground truth targets tensor
/// * `alpha` - Weighting factor for rare class (typically 0.25)
/// * `gamma` - Focusing parameter (typically 2.0)
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
///
/// # Returns
/// * `Result<Tensor>` - The computed focal loss
pub fn focal_loss(
    predictions: &Tensor,
    targets: &Tensor,
    alpha: f64,
    gamma: f64,
    reduction: &str,
) -> Result<Tensor> {
    let (predictions, targets) = classification_operands(predictions, targets)?;
    let (predictions, targets) = (predictions.as_ref(), targets.as_ref());
    let targets_one_hot = class_scores(targets, predictions)?;

    check_focal_parameters(alpha, gamma)?;

    // A distribution target that asks for a gradient gets one, as
    // `cross_entropy_with` gives it.
    let dense = targets.ndim() == predictions.ndim();
    let input_requires_grad = [
        predictions.requires_grad(),
        dense && targets.requires_grad(),
    ];
    let needs_grad = crate::autograd::is_grad_enabled() && input_requires_grad.contains(&true);

    // Analytical backward below, so the primitive graph is not recorded as
    // well -- see [`manual_backward_needed`].
    let loss = {
        let _guard = NoGradGuard::new();
        // One value per sample, the sum over its classes, as for
        // cross_entropy: `"none"` returns them, and `"mean"` averages over
        // samples -- each reduction the value nearest its exact one, not a
        // sum or a mean of values rounded already. Returning the per-class
        // terms instead made `focal_loss(.., "none").mean()` a
        // `1 / num_classes` of `focal_loss(.., "mean")`.
        let dims = predictions.shape().dims();
        let samples = dims[..dims.len().saturating_sub(1)]
            .iter()
            .product::<usize>();
        let (what, divisor) = match reduction {
            "none" => (Focal::Rows, 1.0),
            "sum" => (Focal::Total, 1.0),
            "mean" => (Focal::Total, samples as f64),
            _ => return Err(invalid_reduction(reduction, false)),
        };
        let params = (alpha, gamma);
        focal_values(predictions, &targets_one_hot, params, &[1.0], divisor, what)?
    };

    // Set up gradient function if needed
    if needs_grad {
        let grad_fn = Arc::new(FocalLossBackward {
            predictions_shape: predictions.shape().dims().to_vec(),
            targets_shape: targets_one_hot.shape().dims().to_vec(),
            input_ids: [predictions.id(), targets.id()],
            input_requires_grad,
            alpha,
            gamma,
            reduction: reduction.to_string(),
            logits: predictions.detach(),
            targets: targets_one_hot,
        });

        let mut loss_with_grad = loss.requires_grad_(true);
        loss_with_grad = with_grad_fn(loss_with_grad, grad_fn)?;

        Ok(loss_with_grad)
    } else {
        Ok(loss)
    }
}

/// Huber loss function for robust regression
///
/// Combines MSE and MAE for robust regression:
/// - For |x| <= delta: 0.5 * x²
/// - For |x| > delta: delta * (|x| - 0.5 * delta)
///
/// Each term is the float nearest its exact value for the exact difference,
/// and so are the sum and the mean; `delta` is read at the operands' width.
///
/// # Arguments
/// * `predictions` - Model predictions tensor
/// * `targets` - Ground truth targets tensor
/// * `delta` - Threshold for switching between MSE and MAE behavior
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
///
/// # Returns
/// * `Result<Tensor>` - The computed Huber loss
pub fn huber_loss(
    predictions: &Tensor,
    targets: &Tensor,
    delta: f64,
    reduction: &str,
) -> Result<Tensor> {
    check_huber_delta(delta)?;
    huber_shaped(predictions, targets, (delta, false), reduction)
}

/// Smooth L1 loss.
///
/// `SmoothL1(x) = 0.5 * x² / beta` for `|x| < beta`, else `|x| - 0.5 * beta`.
///
/// Related to [`huber_loss`] by `huber(x, delta) == delta * smooth_l1(x, beta =
/// delta)`; the two coincide only at `1.0`. Each term is the float nearest
/// its exact value -- the Huber term over `beta` without a rounding between
/// -- and so are the sum and the mean.
///
/// # Arguments
/// * `predictions` - Model predictions tensor
/// * `targets` - Ground truth targets tensor
/// * `beta` - Threshold below which the loss is quadratic (finite, at least
///   zero; at zero there is no quadratic region and this is `mae_loss`)
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
pub fn smooth_l1_loss(
    predictions: &Tensor,
    targets: &Tensor,
    beta: f64,
    reduction: &str,
) -> Result<Tensor> {
    check_smooth_l1_beta(beta)?;
    // The quadratic region shrinks to nothing as `beta` goes to zero and the
    // loss becomes `|x - y|` exactly: the limit, taken directly rather than
    // dividing by zero -- as it is for a `beta` the operands' width holds
    // only as a zero.
    let common = crate::ops::binary::promote_division_dtype(predictions.dtype(), targets.dtype());
    let narrow = common == DataType::Float32 && beta as f32 == 0.0;
    if beta == 0.0 || narrow {
        return mae_loss(predictions, targets, reduction);
    }
    huber_shaped(predictions, targets, (beta, true), reduction)
}

/// A Huber-shaped loss: each term the Huber term with `delta`, over `delta`
/// where `smooth`, the float nearest its exact value, as are their sum and
/// mean, and so is each gradient.
fn huber_shaped(
    predictions: &Tensor,
    targets: &Tensor,
    (delta, smooth): (f64, bool),
    reduction: &str,
) -> Result<Tensor> {
    let (predictions, targets) = difference_operands(predictions, targets)?;
    let (predictions, targets) = (predictions.as_ref(), targets.as_ref());

    // The forward is computed on detached data, and the gradient provided by
    // the analytical backward; see [`manual_backward_needed`].
    let needs_grad = manual_backward_needed(&[predictions, targets]);
    let loss = {
        let _guard = NoGradGuard::new();
        huber_values(predictions, targets, (delta, smooth), reduction)?
    };
    if !needs_grad {
        return Ok(loss);
    }
    let slope = if smooth {
        Slope::Smooth(delta)
    } else {
        Slope::Huber(delta)
    };
    regression_backward(loss, (predictions, targets), slope, reduction)
}

/// `loss` with the backward of a regression loss of `slope` attached, which
/// keeps the operands rather than their rounded difference.
fn regression_backward(
    loss: Tensor,
    (predictions, targets): (&Tensor, &Tensor),
    slope: Slope,
    reduction: &str,
) -> Result<Tensor> {
    let grad_fn = Arc::new(RegressionLossBackward {
        input_ids: [predictions.id(), targets.id()],
        input_requires_grad: [predictions.requires_grad(), targets.requires_grad()],
        slope,
        mean: reduction == "mean",
        predictions: predictions.detach(),
        targets: targets.detach(),
    });
    with_grad_fn(loss.requires_grad_(true), grad_fn)
}

/// A regression loss's gradients, in its predictions where `wanted[0]` and in
/// its targets where `wanted[1]`: each the float nearest `s(p - t) g / n` --
/// `s` the term's slope, `g` the incoming gradient, one value or one a term,
/// and `n` the count for a `mean` -- and its negative. A float32 loss reads
/// its limit at float32, as its forward does.
pub(crate) fn regression_gradients(
    (predictions, targets): (&Tensor, &Tensor),
    grad_output: &Tensor,
    slope: Slope,
    mean: bool,
    wanted: [bool; 2],
) -> Result<[Option<Tensor>; 2]> {
    use crate::ops::arithmetic::exact_sum::regression_slopes;
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let upstream = grad_output.contiguous()?;
    let (dtype, device, n) = (p.dtype(), p.device(), p.numel());
    if upstream.numel() != 1 && upstream.numel() != n {
        return Err(MinitensorError::shape_mismatch(
            p.shape().dims().to_vec(),
            upstream.shape().dims().to_vec(),
        ));
    }
    let count = if mean { n as f64 } else { 1.0 };
    // A float32 loss reads its limit at float32.
    let slope = match (slope, dtype) {
        (Slope::Huber(delta), DataType::Float32) => Slope::Huber(f64::from(delta as f32)),
        (Slope::Smooth(beta), DataType::Float32) => Slope::Smooth(f64::from(beta as f32)),
        (other, _) => other,
    };
    let missing = || MinitensorError::internal_error("loss backward: a float slice");
    let floats = |tensor: &Tensor| tensor.dtype() == dtype;
    let data = match dtype {
        // The operands as they are, where they share the predictions' dtype.
        DataType::Float32 if floats(&t) && floats(&upstream) => {
            let (x, y) = (p.data().as_f32_slice(), t.data().as_f32_slice());
            let g = upstream.data().as_f32_slice().ok_or_else(missing)?;
            let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
            let out: Vec<f32> = regression_slopes(x, (y, None), g, slope, count);
            TensorData::from_vec(out, dtype, device)
        }
        DataType::Float64 if floats(&t) && floats(&upstream) => {
            let (x, y) = (p.data().as_f64_slice(), t.data().as_f64_slice());
            let g = upstream.data().as_f64_slice().ok_or_else(missing)?;
            let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
            let out: Vec<f64> = regression_slopes(x, (y, None), g, slope, count);
            TensorData::from_vec(out, dtype, device)
        }
        // Otherwise in float64: an integer target as its parts, and an
        // incoming gradient of another dtype as its values.
        _ => {
            let (x, target) = (Floats::of(&p)?.all(), Numbers::of(&t)?.all());
            let upstream = upstream.astype(DataType::Float64)?;
            let (targets, g) = (target.parts(), Floats::of(&upstream)?.all());
            if dtype == DataType::Float32 {
                let out: Vec<f32> = regression_slopes(&x, targets, &g, slope, count);
                TensorData::from_vec(out, dtype, device)
            } else {
                let out: Vec<f64> = regression_slopes(&x, targets, &g, slope, count);
                TensorData::from_vec(out, dtype, device)
            }
        }
    };
    let grad = Tensor::new(Arc::new(data), p.shape().clone(), dtype, device, false);
    let by_target = if wanted[1] {
        Some(crate::ops::arithmetic::neg(&grad)?)
    } else {
        None
    };
    Ok([wanted[0].then_some(grad), by_target])
}

/// Log-cosh loss for robust regression: `log(cosh(p - t))` of the exact
/// difference, an integer target's included, each term and for a sum or a
/// mean their total the float nearest its exact value; see [`log_cosh_values`].
/// The gradient, `tanh(p - t)` times the incoming gradient and over the
/// count for a mean, is the float nearest it where a bound settles it; see
/// `regression_gradients`.
///
/// It was `|d| + log1p(exp(-2|d|)) - log 2`, which is right where the
/// difference is large and cancels where it is small: the loss there is near
/// `d^2 / 2` and came out with the error of a number near `log 2`, tens of
/// thousands of ulps.
///
/// # Arguments
/// * `predictions` - Model predictions tensor
/// * `targets` - Ground truth targets tensor
/// * `reduction` - How to reduce the loss ("mean", "sum", or "none")
pub fn log_cosh_loss(predictions: &Tensor, targets: &Tensor, reduction: &str) -> Result<Tensor> {
    let (predictions, targets) = difference_operands(predictions, targets)?;
    let (predictions, targets) = (predictions.as_ref(), targets.as_ref());
    let needs_grad = manual_backward_needed(&[predictions, targets]);
    let loss = {
        let _guard = NoGradGuard::new();
        log_cosh_values(predictions, targets, reduction)?
    };
    if !needs_grad {
        return Ok(loss);
    }
    regression_backward(loss, (predictions, targets), Slope::Tanh, reduction)
}

/// `log_cosh_loss`'s values: each term, or for a sum or a mean their total
/// over the count, the float nearest its exact value; see
/// `arithmetic::exact_sum::log_cosh_losses`. The predictions are widened to
/// float64, and an integer target is taken as its float64 parts, exactly.
/// A mean over no terms is NaN.
fn log_cosh_values(predictions: &Tensor, targets: &Tensor, reduction: &str) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::log_cosh_losses;
    let divisor = match reduction {
        "none" => None,
        "sum" => Some(1.0),
        "mean" => Some(predictions.numel() as f64),
        _ => return Err(invalid_reduction(reduction, false)),
    };
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let (x, target) = (Floats::of(&p)?.all(), Numbers::of(&t)?.all());
    let target = target.parts();
    let (dtype, device) = (p.dtype(), p.device());
    let data = if dtype == DataType::Float32 {
        TensorData::from_vec(log_cosh_losses::<f32>(&x, target, divisor), dtype, device)
    } else {
        TensorData::from_vec(log_cosh_losses::<f64>(&x, target, divisor), dtype, device)
    };
    let shape = if divisor.is_some() {
        Shape::scalar()
    } else {
        p.shape().clone()
    };
    Ok(Tensor::new(Arc::new(data), shape, dtype, device, false))
}

// Helper functions

/// The float nearest the exact `Σ (p - t)²`, or with `taxicab` `Σ |p - t|`,
/// for `"sum"`, or that over the element count for `"mean"`, as a 0-d tensor
/// of the predictions' float dtype; see
/// `arithmetic::exact_sum::difference_total`. An integer target is taken
/// exactly, beside the predictions widened to float64.
fn exact_difference_loss(
    predictions: &Tensor,
    targets: &Tensor,
    taxicab: bool,
    reduction: &str,
) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::{difference_total, integer_difference_total};
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let count = if reduction == "mean" { p.numel() } else { 1 };
    let missing = || MinitensorError::internal_error("loss: a typed slice");
    let data = match (p.dtype(), t.dtype()) {
        (DataType::Float32, DataType::Float32) => {
            let (a, b) = (p.data().as_f32_slice(), t.data().as_f32_slice());
            let (a, b) = (a.ok_or_else(missing)?, b.ok_or_else(missing)?);
            let value: f32 = difference_total(a, b, taxicab, count);
            TensorData::from_vec(vec![value], DataType::Float32, p.device())
        }
        (DataType::Float64, DataType::Float64) => {
            let (a, b) = (p.data().as_f64_slice(), t.data().as_f64_slice());
            let (a, b) = (a.ok_or_else(missing)?, b.ok_or_else(missing)?);
            let value: f64 = difference_total(a, b, taxicab, count);
            TensorData::from_vec(vec![value], DataType::Float64, p.device())
        }
        (DataType::Float32, DataType::Int32 | DataType::Int64) => {
            let (wide, target) = (Floats::of(&p)?.all(), Numbers::of(&t)?.all());
            let (highs, lows) = target.parts();
            let value: f32 = integer_difference_total(&wide, highs, lows, taxicab, count);
            TensorData::from_vec(vec![value], DataType::Float32, p.device())
        }
        (DataType::Float64, DataType::Int32 | DataType::Int64) => {
            let (wide, target) = (Floats::of(&p)?.all(), Numbers::of(&t)?.all());
            let (highs, lows) = target.parts();
            let value: f64 = integer_difference_total(&wide, highs, lows, taxicab, count);
            TensorData::from_vec(vec![value], DataType::Float64, p.device())
        }
        (prediction, target) => {
            return Err(MinitensorError::invalid_operation(format!(
                "loss takes float predictions beside float or integer targets, got \
                 {prediction:?} and {target:?}"
            )));
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        Shape::scalar(),
        p.dtype(),
        p.device(),
        false,
    ))
}

/// Each `(p - t)²`, the float nearest the square of the exact difference;
/// see `arithmetic::exact_sum::squared_differences`. An integer target is
/// taken exactly, as by [`exact_difference_loss`].
fn squared_differences(predictions: &Tensor, targets: &Tensor) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::{integer_squared_differences, squared_differences};
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let missing = || MinitensorError::internal_error("loss: a typed slice");
    let data = match (p.dtype(), t.dtype()) {
        (DataType::Float32, DataType::Float32) => {
            let (a, b) = (p.data().as_f32_slice(), t.data().as_f32_slice());
            let (a, b) = (a.ok_or_else(missing)?, b.ok_or_else(missing)?);
            let out: Vec<f32> = squared_differences(a, b);
            TensorData::from_vec(out, DataType::Float32, p.device())
        }
        (DataType::Float64, DataType::Float64) => {
            let (a, b) = (p.data().as_f64_slice(), t.data().as_f64_slice());
            let (a, b) = (a.ok_or_else(missing)?, b.ok_or_else(missing)?);
            let out: Vec<f64> = squared_differences(a, b);
            TensorData::from_vec(out, DataType::Float64, p.device())
        }
        (DataType::Float32, DataType::Int32 | DataType::Int64) => {
            let (wide, target) = (Floats::of(&p)?.all(), Numbers::of(&t)?.all());
            let (highs, lows) = target.parts();
            let out: Vec<f32> = integer_squared_differences(&wide, highs, lows);
            TensorData::from_vec(out, DataType::Float32, p.device())
        }
        (DataType::Float64, DataType::Int32 | DataType::Int64) => {
            let (wide, target) = (Floats::of(&p)?.all(), Numbers::of(&t)?.all());
            let (highs, lows) = target.parts();
            let out: Vec<f64> = integer_squared_differences(&wide, highs, lows);
            TensorData::from_vec(out, DataType::Float64, p.device())
        }
        (prediction, target) => {
            return Err(MinitensorError::invalid_operation(format!(
                "loss takes float predictions beside float or integer targets, got \
                 {prediction:?} and {target:?}"
            )));
        }
    };
    Ok(Tensor::new(
        Arc::new(data),
        p.shape().clone(),
        p.dtype(),
        p.device(),
        false,
    ))
}

/// The terms of a Huber-shaped loss of `predictions - targets`, with
/// `delta` read at the predictions' width, for `"none"`, or their sum or
/// mean as a 0-d tensor: each the float nearest its exact value; see
/// `arithmetic::exact_sum::huber_terms`. An integer target is taken exactly,
/// as by [`exact_difference_loss`].
fn huber_values(
    predictions: &Tensor,
    targets: &Tensor,
    (delta, smooth): (f64, bool),
    reduction: &str,
) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::Output;
    use crate::ops::arithmetic::exact_sum::{Huber, huber_terms, huber_total};
    /// The terms, or their total over the count a reduction divides by.
    fn values<T: Output>(
        (x, y, lows): (&[f64], &[f64], Option<&[f64]>),
        huber: Huber,
        reduction: &str,
    ) -> Vec<T> {
        match reduction {
            "none" => huber_terms(x, y, lows, huber),
            "mean" => vec![huber_total(x, y, lows, huber, x.len())],
            _ => vec![huber_total(x, y, lows, huber, 1)],
        }
    }
    if !matches!(reduction, "none" | "mean" | "sum") {
        return Err(invalid_reduction(reduction, false));
    }
    let (p, t) = (predictions.contiguous()?, targets.contiguous()?);
    let (x, target) = (Floats::of(&p)?.all(), Numbers::of(&t)?.all());
    let (y, lows) = target.parts();
    let operands = (&x[..], y, lows);
    let data = if p.dtype() == DataType::Float32 {
        let delta = f64::from(delta as f32);
        let terms = values::<f32>(operands, Huber { delta, smooth }, reduction);
        TensorData::from_vec(terms, p.dtype(), p.device())
    } else {
        let terms = values::<f64>(operands, Huber { delta, smooth }, reduction);
        TensorData::from_vec(terms, p.dtype(), p.device())
    };
    let shape = if reduction == "none" {
        p.shape().clone()
    } else {
        Shape::scalar()
    };
    Ok(Tensor::new(
        Arc::new(data),
        shape,
        p.dtype(),
        p.device(),
        false,
    ))
}

/// Refuse a NaN or infinite loss hyperparameter.
///
/// Neither is a setting: a NaN margin or eps made every loss NaN, and an
/// infinite one made it infinite or, for `gamma`, silently zero -- a training
/// run that went wrong at its first step with nothing to say why. The same rule
/// optimizer hyperparameters follow.
pub(crate) fn check_finite_parameter(loss: &str, name: &str, value: f64) -> Result<()> {
    if value.is_finite() {
        return Ok(());
    }
    Err(MinitensorError::invalid_argument(format!(
        "{loss} requires a finite {name}, got {value}"
    )))
}

/// Refuse a Huber `delta` that is not positive and finite.
///
/// `delta <= 0.0` alone is false for NaN, which then propagated through every
/// comparison and returned an all-NaN loss instead of an error.
pub fn check_huber_delta(delta: f64) -> Result<()> {
    if delta.is_finite() && delta > 0.0 {
        return Ok(());
    }
    Err(MinitensorError::invalid_argument(format!(
        "huber_loss requires a positive, finite delta, got {delta}"
    )))
}

/// Refuse a smooth-L1 `beta` that is not finite and at least zero. Zero is
/// the `mae_loss` limit, which `smooth_l1_loss` takes directly.
pub fn check_smooth_l1_beta(beta: f64) -> Result<()> {
    if beta.is_finite() && beta >= 0.0 {
        return Ok(());
    }
    Err(MinitensorError::invalid_argument(format!(
        "smooth_l1_loss requires a finite, non-negative beta, got {beta}"
    )))
}

pub(crate) use crate::ops::arithmetic::exact_sum::Focal;

/// Focal loss over tensors: `logits` and `targets` of one shape and dtype,
/// the classes along the last axis, `up` one incoming gradient for every
/// sample or one for each, and `divisor` what the values are over -- the
/// samples' count for a mean, and otherwise one. Each value is the one of
/// the logits' dtype nearest the exact one; see
/// [`crate::ops::arithmetic::exact_sum::focal_values`].
pub(crate) fn focal_values(
    logits: &Tensor,
    targets: &Tensor,
    params: (f64, f64),
    up: &[f64],
    divisor: f64,
    what: Focal,
) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::focal_values as exact;
    let (logits, targets) = (logits.contiguous()?, targets.contiguous()?);
    let dims = logits.shape().dims();
    let (leading, classes) = dims.split_at(dims.len().saturating_sub(1));
    let (samples, classes) = (
        leading.iter().product::<usize>(),
        classes.first().copied().unwrap_or(1),
    );
    if up.len() != 1 && up.len() != samples {
        return Err(MinitensorError::internal_error(format!(
            "focal_loss: {} incoming gradients for {samples} samples",
            up.len()
        )));
    }
    let shape = match what {
        Focal::Rows => Shape::new(leading.to_vec()),
        Focal::Total => Shape::new(Vec::new()),
        Focal::Logits | Focal::Targets => logits.shape().clone(),
    };
    let (dtype, device) = (logits.dtype(), logits.device());
    if !dtype.is_float() {
        return Err(MinitensorError::invalid_operation(
            "focal_loss requires floating point tensors",
        ));
    }
    let nearest = nearest_for(dtype);
    let operands = (Floats::of(&logits)?, Floats::of(&targets)?);
    let rows = (samples, classes);
    let values = exact(operands, rows, params, up, divisor, what, &nearest);
    float_tensor(values, shape, (dtype, device))
}

/// Refuse focal loss settings outside their range: `alpha` in `(0, 1]` and
/// `gamma` finite and at least zero.
///
/// `alpha` scales every class's term alike, so `1` is no weighting at all and
/// is as valid as any smaller value. The range checks were written so a NaN
/// compared false against both bounds and passed them.
pub fn check_focal_parameters(alpha: f64, gamma: f64) -> Result<()> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(MinitensorError::invalid_argument(format!(
            "focal_loss requires alpha in (0, 1], got {alpha}"
        )));
    }
    if !(gamma.is_finite() && gamma >= 0.0) {
        return Err(MinitensorError::invalid_argument(format!(
            "focal_loss requires a finite, non-negative gamma, got {gamma}"
        )));
    }
    Ok(())
}

/// Applies a loss's `reduction` through the ordinary differentiable ops, for
/// the losses whose gradients come from autograd rather than from a
/// hand-written node.
pub(crate) fn reduce_loss(values: Tensor, reduction: &str) -> Result<Tensor> {
    match reduction {
        "mean" => mean(&values, None, false),
        "sum" => sum(&values, None, false),
        "none" => Ok(values),
        _ => Err(invalid_reduction(reduction, false)),
    }
}

/// Whether a loss recognises this reduction mode, asked before any work.
///
/// The reducers above find out by trying, which is the right time for them but
/// the wrong time for a constructor: a loss *module* stores its mode and does
/// not reduce anything until its first forward, so `MSELoss("men")` used to
/// build happily and fail a training step later, where `mse_loss(..., "men")`
/// refused at the call. Same list, asked earlier.
pub fn check_reduction(reduction: &str, batchmean: bool) -> Result<()> {
    let recognised =
        matches!(reduction, "mean" | "sum" | "none") || (batchmean && reduction == "batchmean");
    if recognised {
        Ok(())
    } else {
        Err(invalid_reduction(reduction, batchmean))
    }
}

/// The one message for a reduction mode a loss does not recognise. Shared so
/// the wording cannot drift between the losses that reduce here and `ctc_loss`,
/// which validates its mode up front as well (its own reduction is
/// length-normalised per sample).
pub(crate) fn invalid_reduction(reduction: &str, batchmean: bool) -> MinitensorError {
    let modes = if batchmean {
        "'mean', 'batchmean', 'sum', or 'none'"
    } else {
        "'mean', 'sum', or 'none'"
    };
    MinitensorError::invalid_operation(format!(
        "Invalid reduction mode: {reduction}. Must be {modes}"
    ))
}

/// The two operands of a loss, checked and at the float dtype they promote to.
///
/// The predictions are a model's activations and must be floats, as they must
/// for every layer-shaped op. The targets may be of any dtype and meet the
/// predictions as arithmetic meets them: the wider float decides, and an
/// integer or bool target takes the predictions' width. Requiring the two
/// dtypes to match refused a float32 prediction against float64 targets, and
/// every integer target -- `binary_cross_entropy(p, [1, 0])` included --
/// though each is plain arithmetic. The casts are differentiable, so the
/// gradient reaches each operand at its own dtype.
pub(super) fn loss_operands<'a>(
    predictions: &'a Tensor,
    targets: &'a Tensor,
) -> Result<(Cow<'a, Tensor>, Cow<'a, Tensor>)> {
    operands(predictions, targets, false)
}

/// [`loss_operands`] for a loss of the difference alone, which leaves an
/// int32 or int64 target as it is: `predictions - targets` then rounds the
/// exact difference once, where the cast rounded the target first -- past
/// 2^24 for float32 predictions, and past 2^53 for float64 ones -- and a
/// target one above a prediction could lose nothing.
fn difference_operands<'a>(
    predictions: &'a Tensor,
    targets: &'a Tensor,
) -> Result<(Cow<'a, Tensor>, Cow<'a, Tensor>)> {
    operands(predictions, targets, true)
}

fn operands<'a>(
    predictions: &'a Tensor,
    targets: &'a Tensor,
    keep_integer_targets: bool,
) -> Result<(Cow<'a, Tensor>, Cow<'a, Tensor>)> {
    // Check device compatibility
    if predictions.device() != targets.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", predictions.device()),
            format!("{:?}", targets.device()),
        ));
    }

    // Check shape compatibility
    if predictions.shape() != targets.shape() {
        return Err(MinitensorError::shape_mismatch(
            predictions.shape().dims().to_vec(),
            targets.shape().dims().to_vec(),
        ));
    }

    if !predictions.dtype().is_float() {
        return Err(MinitensorError::invalid_operation(format!(
            "Loss functions require floating point predictions, got {}",
            predictions.dtype()
        )));
    }
    let common = crate::ops::binary::promote_division_dtype(predictions.dtype(), targets.dtype());
    let cast = |tensor: &'a Tensor| -> Result<Cow<'a, Tensor>> {
        Ok(if tensor.dtype() == common {
            Cow::Borrowed(tensor)
        } else {
            Cow::Owned(tensor.astype(common)?)
        })
    };
    let integer = matches!(targets.dtype(), DataType::Int32 | DataType::Int64);
    let targets = if keep_integer_targets && integer {
        Cow::Borrowed(targets)
    } else {
        cast(targets)?
    };
    Ok((cast(predictions)?, targets))
}

/// A `weight` of a loss's terms -- `op`'s, `what` it calls it -- spread over
/// `terms`, the predictions: a coefficient of the loss, as `delta` and `beta`
/// are elsewhere, so that it may be of any dtype and is read at the one the
/// loss is computed in.
fn spread_weight(op: &str, what: &str, weight: &Tensor, terms: &Tensor) -> Result<Tensor> {
    if weight.device() != terms.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", terms.device()),
            format!("{:?}", weight.device()),
        ));
    }
    let dims = terms.shape().dims();
    if weight.shape().broadcast_with(terms.shape()).ok().as_ref() != Some(terms.shape()) {
        return Err(MinitensorError::invalid_argument(format!(
            "{op} takes a {what} that broadcasts to the predictions' shape {dims:?}, got \
             one of shape {:?}",
            weight.shape().dims()
        )));
    }
    let dims = dims.iter().map(|&d| d as isize).collect();
    let weight = weight.detach().astype(terms.dtype())?;
    weight.expand(dims)?.contiguous()
}
