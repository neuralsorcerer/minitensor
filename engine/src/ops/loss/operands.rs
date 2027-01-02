// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! What the losses share, beneath all of them: their operands, checked and at
//! the dtype the loss is computed in, the checks of their parameters, and how
//! they are reduced.

use crate::{
    error::{MinitensorError, Result},
    ops::{
        binary::promote_division_dtype,
        reduction::{mean, sum},
    },
    tensor::{DataType, Tensor},
};
use std::borrow::Cow;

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
pub(super) fn difference_operands<'a>(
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
    check_predictions(predictions, targets)?;
    if predictions.shape() != targets.shape() {
        return Err(MinitensorError::shape_mismatch(
            predictions.shape().dims().to_vec(),
            targets.shape().dims().to_vec(),
        ));
    }

    let common = promote_division_dtype(predictions.dtype(), targets.dtype());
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

/// Refuse operands on two devices, and predictions that are not floats, as a
/// model's activations must be for every layer-shaped op.
pub(super) fn check_predictions(predictions: &Tensor, targets: &Tensor) -> Result<()> {
    if predictions.device() != targets.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", predictions.device()),
            format!("{:?}", targets.device()),
        ));
    }
    if !predictions.dtype().is_float() {
        return Err(MinitensorError::invalid_operation(format!(
            "Loss functions require floating point predictions, got {}",
            predictions.dtype()
        )));
    }
    Ok(())
}

/// A `weight` of a loss's terms -- `op`'s, `what` it calls it -- spread over
/// `terms`, the predictions: a coefficient of the loss, as `delta` and `beta`
/// are elsewhere, so that it may be of any dtype and is read at the one the
/// loss is computed in.
pub(super) fn spread_weight(
    op: &str,
    what: &str,
    weight: &Tensor,
    terms: &Tensor,
) -> Result<Tensor> {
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

/// Whether a loss recognises this reduction mode, asked before any work.
///
/// [`reduce_loss`] finds out by trying, which is the right time for it but the
/// wrong time for a constructor: a loss *module* stores its mode and does not
/// reduce anything until its first forward, so `MSELoss("men")` used to build
/// happily and fail a training step later, where `mse_loss(..., "men")` refused
/// at the call. Same list, asked earlier.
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
