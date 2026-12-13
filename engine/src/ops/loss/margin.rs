// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Similarity, margin and count losses.
//!
//! Unlike the losses in `regression.rs`, these are written as compositions of
//! ordinary tensor ops and let autograd record the whole computation. Each one
//! is a handful of element-wise steps around an existing primitive, so a
//! hand-written backward node would be a second derivation of arithmetic that
//! is already differentiated -- two places to be wrong instead of one, for a
//! forward that costs a few passes over a batch-sized tensor.
//!
//! The cosine is the exception, and the Poisson terms, the margin terms and
//! the triplet's distances: rounded once, each is one kernel rather than a
//! composition, and records its own backward.

use std::sync::Arc;

use super::regression_impl::manual_backward_needed;
use crate::ops::arithmetic::exact_sum::{Poisson, poisson_losses, poisson_slopes};
use crate::{
    autograd::{CosineSimilarityBackward, NoGradGuard, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        activation::relu,
        arithmetic::{add, sub},
        loss::{check_finite_parameter, invalid_reduction, reduce_loss},
        reduction::norm,
        util::create_scalar_tensor,
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};

/// A scalar of the same dtype and device as `like`, ready to broadcast.
fn scalar(value: f64, like: &Tensor) -> Result<Tensor> {
    create_scalar_tensor(value, like.dtype(), like.device())
}

/// Rejects the dtypes and device pairings none of these losses can work on.
/// The operands of one of these, on one device and at the float dtype they
/// promote to. The first `inputs` are a model's activations and must be
/// floats, as they must for every layer-shaped op; the rest are labels or
/// counts of any dtype. They meet as arithmetic meets them -- the wider float
/// decides, and an integer label takes its width -- where an integer label of
/// `1` or `-1` used to fail further in, and a float32 input against a float64
/// target kept the narrower width or was refused.
fn float_operands<const N: usize>(
    name: &str,
    inputs: usize,
    operands: [&Tensor; N],
) -> Result<[Tensor; N]> {
    let first = operands[0];
    for other in &operands[1..] {
        if other.device() != first.device() {
            return Err(MinitensorError::device_mismatch(
                format!("{:?}", first.device()),
                format!("{:?}", other.device()),
            ));
        }
    }
    if let Some(integer) = operands[..inputs].iter().find(|t| !t.dtype().is_float()) {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} requires floating point tensors, got {}",
            integer.dtype()
        )));
    }
    // Promoted as arithmetic first and made a float last: widening the first
    // operand on its own would take an int64 to float64 before it met the
    // float32 that decides the width.
    let joint = operands[1..].iter().fold(first.dtype(), |dtype, other| {
        crate::ops::binary::promote_arithmetic_dtype(dtype, other.dtype())
    });
    let common = crate::ops::binary::promote_division_dtype(joint, joint);
    let mut converted = Vec::with_capacity(N);
    for operand in operands {
        converted.push(if operand.dtype() == common {
            operand.clone()
        } else {
            operand.astype(common)?
        });
    }
    Ok(converted
        .try_into()
        .unwrap_or_else(|_| unreachable!("one tensor per operand")))
}

/// Rejects operands of a loss whose shapes differ.
///
/// Each of these losses pairs its operands element by element, and they were
/// broadcast into one another instead: an input of shape `(n, 1)` against a
/// target of `(n,)` became `(n, n)`, every prediction scored against every
/// target, and the mean of that came back as the loss -- a plausible number,
/// and a wrong one, with nothing to say so.
fn check_same_shape(name: &str, operands: &[(&str, &Tensor)]) -> Result<()> {
    let (first_name, first) = operands[0];
    for &(other_name, other) in &operands[1..] {
        if other.shape() != first.shape() {
            return Err(MinitensorError::invalid_argument(format!(
                "{name} pairs `{first_name}` and `{other_name}` element by element, \
                 so they must have the same shape, but `{first_name}` is {:?} and \
                 `{other_name}` is {:?}",
                first.shape().dims(),
                other.shape().dims()
            )));
        }
    }
    Ok(())
}

/// Broadcasts two operands to their common shape, so a reduction over one of
/// them counts the same elements the product does.
fn align(lhs: &Tensor, rhs: &Tensor) -> Result<(Tensor, Tensor, Shape)> {
    let shape = lhs.shape().broadcast_with(rhs.shape())?;
    let dims: Vec<isize> = shape.dims().iter().map(|&d| d as isize).collect();
    Ok((lhs.expand(dims.clone())?, rhs.expand(dims)?, shape))
}

/// Cosine of the angle between `x1` and `x2` along `dim`.
///
/// Each norm is floored at `eps` on its own rather than their product being
/// floored once: that is what keeps a zero vector paired with a long one from
/// reporting a similarity far outside `[-1, 1]`.
///
/// Each cosine is the float nearest the exact dot over the exact floored
/// norms, `eps` as the dtype holds it; see
/// `arithmetic::exact_sum::cosine`. Formed from ordinary operations -- each
/// operand over its own norm, and their products summed -- every step
/// rounded on its own, and one cosine in four or so of a few hundred random
/// pairs was an ulp or more out. The gradient is the quotient's, taken in
/// [`CosineSimilarityBackward`].
pub fn cosine_similarity(x1: &Tensor, x2: &Tensor, dim: isize, eps: f64) -> Result<Tensor> {
    let [x1, x2] = float_operands("cosine_similarity", 2, [x1, x2])?;
    let (x1, x2) = (&x1, &x2);
    // Spelled out rather than as `!(eps > 0.0)`: NaN compares false either way
    // round, and it is no more a floor than a negative is.
    if !(eps.is_finite() && eps > 0.0) {
        return Err(MinitensorError::invalid_argument(format!(
            "cosine_similarity requires a finite, positive eps, got {eps}"
        )));
    }

    let needs_grad = manual_backward_needed(&[x1, x2]);
    let (a, b, axis, cosine) = {
        let _guard = NoGradGuard::new();
        let (a, b, shape) = align(x1, x2)?;
        let axis = crate::ops::normalize_dim(dim, shape.ndim())?;
        let cosine = crate::ops::reduction::cosine_slices(&a, &b, axis, eps)?;
        (a, b, axis, cosine)
    };
    if !needs_grad {
        return Ok(cosine);
    }
    let grad_fn = Arc::new(CosineSimilarityBackward {
        a: a.detach(),
        b: b.detach(),
        weights: None,
        count: 1,
        axis,
        floor: eps,
        shapes: [x1.shape().clone(), x2.shape().clone()],
        input_ids: [x1.id(), x2.id()],
        input_requires_grad: [x1.requires_grad(), x2.requires_grad()],
    });
    with_grad_fn(cosine.requires_grad_(true), grad_fn)
}

/// `||x1 - x2||_p` along the last dimension, the distance the triplet loss
/// measures with.
///
/// `eps` is added before the norm: at two identical points the p-norm's derivative is undefined, and the shift
/// moves the evaluation off that point instead of returning NaN for a
/// perfectly good pair.
fn pairwise_distance(x1: &Tensor, x2: &Tensor, p: f64, eps: f64) -> Result<Tensor> {
    let shifted = add(&sub(x1, x2)?, &scalar(eps, x1)?)?;
    let axis = shifted.ndim().saturating_sub(1) as isize;
    norm(&shifted, p, Some(vec![axis]), false)
}

/// `max(0, -target * (x1 - x2) + margin)`.
///
/// `target` is `+1` where `x1` should rank higher and `-1` where `x2` should,
/// so the loss is zero exactly when the ranking is right by at least `margin`.
/// Each term, and for a sum or a mean their total, is the float nearest its
/// exact value, `margin` taken as given; see
/// `arithmetic::exact_sum::ranking_losses`. So is each gradient, `-target`,
/// `target` and `x2 - x1` where the term counts -- above zero exactly --
/// times the incoming gradient over the divisor; see [`RankingBackward`].
pub fn margin_ranking_loss(
    x1: &Tensor,
    x2: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: &str,
) -> Result<Tensor> {
    let [x1, x2, target] = float_operands("margin_ranking_loss", 2, [x1, x2, target])?;
    let (x1, x2, target) = (&x1, &x2, &target);
    check_finite_parameter("margin_ranking_loss", "margin", margin)?;
    check_same_shape(
        "margin_ranking_loss",
        &[("input1", x1), ("input2", x2), ("target", target)],
    )?;
    let divisor = divisor_of(reduction, x1.numel())?;
    let needs_grad = manual_backward_needed(&[x1, x2, target]);
    let (a, b, y) = (x1.contiguous()?, x2.contiguous()?, target.contiguous()?);
    let loss = margin_values(&[&a, &b, &y], Margin::Ranking(margin), divisor)?;
    if !needs_grad {
        return Ok(loss);
    }
    let grad_fn = Arc::new(RankingBackward {
        operands: [a.detach(), b.detach(), y.detach()],
        margin,
        divisor,
        input_ids: [x1.id(), x2.id(), target.id()],
        input_requires_grad: [
            x1.requires_grad(),
            x2.requires_grad(),
            target.requires_grad(),
        ],
    });
    with_grad_fn(loss.requires_grad_(true), grad_fn)
}

/// `x` where `target` is `+1`, `max(0, margin - x)` where it is `-1`.
///
/// `x` is a distance, so a similar pair is penalised by how far apart it is
/// and a dissimilar one by how much closer than `margin` it has come. A
/// target other than one counts as a dissimilar pair. Each term, and for a
/// sum or a mean their total, is the float nearest its exact value, `margin`
/// taken as given; see `arithmetic::exact_sum::hinge_losses`. So is each
/// gradient in the input, the incoming gradient where the target is one and
/// its negative where `margin` is above the input, over the divisor; see
/// [`HingeBackward`].
pub fn hinge_embedding_loss(
    input: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: &str,
) -> Result<Tensor> {
    let [input, target] = float_operands("hinge_embedding_loss", 1, [input, target])?;
    let (input, target) = (&input, &target);
    check_finite_parameter("hinge_embedding_loss", "margin", margin)?;
    check_same_shape(
        "hinge_embedding_loss",
        &[("input", input), ("target", target)],
    )?;
    let divisor = divisor_of(reduction, input.numel())?;
    let needs_grad = manual_backward_needed(&[input]);
    let (x, y) = (input.contiguous()?, target.contiguous()?);
    let loss = margin_values(&[&x, &y], Margin::Hinge(margin), divisor)?;
    if !needs_grad {
        return Ok(loss);
    }
    let grad_fn = Arc::new(HingeBackward {
        input: x.detach(),
        target: y.detach(),
        margin,
        divisor,
        input_ids: [input.id()],
    });
    with_grad_fn(loss.requires_grad_(true), grad_fn)
}

/// The divisor of a reduction: none for `"none"`, one for `"sum"`, and the
/// count of terms for `"mean"`.
fn divisor_of(reduction: &str, count: usize) -> Result<Option<f64>> {
    match reduction {
        "none" => Ok(None),
        "sum" => Ok(Some(1.0)),
        "mean" => Ok(Some(count as f64)),
        _ => Err(invalid_reduction(reduction, false)),
    }
}

/// Which margin loss [`margin_values`] takes, with its margin.
#[derive(Clone, Copy)]
enum Margin {
    Hinge(f64),
    Ranking(f64),
    Soft,
}

/// A margin loss's values over its contiguous operands, at the first one's
/// dtype: each term for no divisor, in that operand's shape, and otherwise
/// their total over it, a scalar; see `arithmetic::exact_sum::hinge_losses`
/// and `ranking_losses`.
#[inline(never)]
fn margin_values(operands: &[&Tensor], loss: Margin, divisor: Option<f64>) -> Result<Tensor> {
    use crate::ops::arithmetic::exact_sum::{hinge_losses, ranking_losses, soft_margin_losses};
    let like = operands[0];
    let values = (operands.iter())
        .map(|operand| wide_values(operand))
        .collect::<Result<Vec<_>>>()?;
    let (dtype, device) = (like.dtype(), like.device());
    let data = match (loss, dtype == DataType::Float32) {
        (Margin::Hinge(margin), true) => {
            let terms = hinge_losses::<f32>((&values[0], &values[1]), margin, divisor);
            TensorData::from_vec(terms, dtype, device)
        }
        (Margin::Hinge(margin), false) => {
            let terms = hinge_losses::<f64>((&values[0], &values[1]), margin, divisor);
            TensorData::from_vec(terms, dtype, device)
        }
        (Margin::Ranking(margin), true) => {
            let operands = (&values[0][..], &values[1][..], &values[2][..]);
            TensorData::from_vec(
                ranking_losses::<f32>(operands, margin, divisor),
                dtype,
                device,
            )
        }
        (Margin::Soft, true) => {
            let terms = soft_margin_losses::<f32>((&values[0], &values[1]), divisor);
            TensorData::from_vec(terms, dtype, device)
        }
        (Margin::Soft, false) => {
            let terms = soft_margin_losses::<f64>((&values[0], &values[1]), divisor);
            TensorData::from_vec(terms, dtype, device)
        }
        (Margin::Ranking(margin), false) => {
            let operands = (&values[0][..], &values[1][..], &values[2][..]);
            TensorData::from_vec(
                ranking_losses::<f64>(operands, margin, divisor),
                dtype,
                device,
            )
        }
    };
    let shape = if divisor.is_some() {
        Shape::scalar()
    } else {
        like.shape().clone()
    };
    Ok(Tensor::new(Arc::new(data), shape, dtype, device, false))
}

/// Each `s(p - t) g`, over the count of terms where `mean`, for the pieces
/// `p` and `t` of each term, the operands' values or zero or one, `s` the
/// slope of `slope` and `g` one incoming gradient for every term or each
/// term's own, rounded once; see `regression_gradients`.
#[inline(never)]
fn piecewise_slopes(
    like: &Tensor,
    grad_output: &Tensor,
    (slope, mean): (crate::ops::arithmetic::exact_sum::Slope, bool),
    (p, t): (Vec<f64>, Vec<f64>),
) -> Result<Tensor> {
    // The pieces are values of the operands' dtype, which takes them exactly.
    let piece = |values: Vec<f64>| in_dtype(values, like.shape().clone(), like);
    let pieces = (&piece(p)?, &piece(t)?);
    let flowing = grad_output.astype(like.dtype())?;
    let [grad, _] =
        super::regression_impl::regression_gradients(pieces, &flowing, slope, mean, [true, false])?;
    grad.ok_or_else(|| MinitensorError::internal_error("a margin loss's gradient"))
}

/// `values`, float64s that the dtype of `like` holds exactly, as a tensor of
/// that dtype, on its device, of `shape`.
#[inline(never)]
fn in_dtype(values: Vec<f64>, shape: Shape, like: &Tensor) -> Result<Tensor> {
    let device = like.device();
    let data = Arc::new(TensorData::from_vec_f64(values, device));
    Tensor::new(data, shape, DataType::Float64, device, false).astype(like.dtype())
}

/// The values of three contiguous operands in float64.
#[inline(never)]
fn wide_rows([a, b, c]: &[Tensor; 3]) -> Result<[Vec<f64>; 3]> {
    Ok([wide_values(a)?, wide_values(b)?, wide_values(c)?])
}

/// `tensor`'s values in float64.
fn wide_values(tensor: &Tensor) -> Result<Vec<f64>> {
    let missing = || MinitensorError::internal_error("a margin loss: a float operand");
    Ok(match tensor.dtype() {
        DataType::Float32 => (tensor.data().as_f32_slice().ok_or_else(missing)?.iter())
            .map(|&v| f64::from(v))
            .collect(),
        _ => tensor.data().as_f64_slice().ok_or_else(missing)?.to_vec(),
    })
}

/// The gradient of [`hinge_embedding_loss`] in its input: the incoming
/// gradient where the target is one, its negative where `margin` is above
/// the input, and nothing elsewhere -- over the divisor for a sum or a mean
/// -- each the float nearest its exact value.
pub struct HingeBackward {
    /// The operands, contiguous, in their dtype.
    input: Tensor,
    target: Tensor,
    margin: f64,
    divisor: Option<f64>,
    input_ids: [crate::autograd::TensorId; 1],
}

impl crate::autograd::GradientFunction for HingeBackward {
    fn backward(
        &self,
        grad_output: &Tensor,
    ) -> Result<rustc_hash::FxHashMap<crate::autograd::TensorId, Tensor>> {
        use crate::ops::arithmetic::exact_sum::Slope;
        let (x, y) = (wide_values(&self.input)?, wide_values(&self.target)?);
        let margin = self.margin;
        // The sign of `p - t` is the slope: one, minus one or nothing.
        let p = (x.iter().zip(&y))
            .map(|(&x, &y)| {
                if y == 1.0 {
                    1.0
                } else if margin > x {
                    -1.0
                } else {
                    0.0
                }
            })
            .collect();
        let slope = (Slope::Absolute, self.divisor.is_some_and(|d| d != 1.0));
        let grad = piecewise_slopes(&self.input, grad_output, slope, (p, vec![0.0; x.len()]))?;
        let mut gradients = rustc_hash::FxHashMap::default();
        crate::autograd::accumulate_grad(&mut gradients, self.input_ids[0], grad)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[crate::autograd::TensorId] {
        &self.input_ids
    }
}

/// The gradients of [`margin_ranking_loss`] where a term counts: `-target`
/// in the first input, `target` in the second and `x2 - x1` in the target,
/// each times the incoming gradient over the divisor for a sum or a mean,
/// and the float nearest its exact value.
pub struct RankingBackward {
    /// The operands, contiguous, in their dtype.
    operands: [Tensor; 3],
    margin: f64,
    divisor: Option<f64>,
    input_ids: [crate::autograd::TensorId; 3],
    input_requires_grad: [bool; 3],
}

impl crate::autograd::GradientFunction for RankingBackward {
    fn backward(
        &self,
        grad_output: &Tensor,
    ) -> Result<rustc_hash::FxHashMap<crate::autograd::TensorId, Tensor>> {
        use crate::ops::arithmetic::exact_sum::{Slope, ranking_active};
        let a = wide_values(&self.operands[0])?;
        let b = wide_values(&self.operands[1])?;
        let y = wide_values(&self.operands[2])?;
        let active: Vec<bool> = (0..a.len())
            .map(|i| ranking_active(a[i], b[i], y[i], self.margin))
            .collect();
        let mean = self.divisor.is_some_and(|d| d != 1.0);
        let mut gradients = rustc_hash::FxHashMap::default();
        for index in 0..3 {
            if !self.input_requires_grad[index] {
                continue;
            }
            // The slope as `p - t`, exactly: `-y`, `y`, or `x2 - x1`.
            let pieces = (0..a.len())
                .map(|i| match (active[i], index) {
                    (false, _) => (0.0, 0.0),
                    (true, 0) => (0.0, y[i]),
                    (true, 1) => (y[i], 0.0),
                    (true, _) => (b[i], a[i]),
                })
                .unzip();
            let slope = (Slope::Huber(f64::INFINITY), mean);
            let grad = piecewise_slopes(&self.operands[index], grad_output, slope, pieces)?;
            crate::autograd::accumulate_grad(&mut gradients, self.input_ids[index], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[crate::autograd::TensorId] {
        &self.input_ids
    }
}

/// `1 - cos(x1, x2)` where `target` is `+1`, `max(0, cos(x1, x2) - margin)`
/// where it is `-1`. The first is formed from the part of one input at right
/// angles to the other, and cancels nothing where they lie almost along each
/// other.
pub fn cosine_embedding_loss(
    x1: &Tensor,
    x2: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: &str,
) -> Result<Tensor> {
    let [x1, x2, target] = float_operands("cosine_embedding_loss", 2, [x1, x2, target])?;
    let (x1, x2, target) = (&x1, &x2, &target);
    if !(-1.0..=1.0).contains(&margin) {
        return Err(MinitensorError::invalid_argument(format!(
            "cosine_embedding_loss requires margin in [-1, 1], got {margin}"
        )));
    }

    check_same_shape("cosine_embedding_loss", &[("input1", x1), ("input2", x2)])?;
    // A cosine is an angle between vectors, and a 0-d input has no feature
    // axis to hold one; asked for its axis, the shape had none to remove.
    if x1.ndim() == 0 {
        return Err(MinitensorError::invalid_argument(
            "cosine_embedding_loss compares vectors of features, and its inputs are 0-d",
        ));
    }

    // The similarity runs along the feature axis, which is the last one for a
    // 1-D input and the second for the usual `(batch, features)`.
    let dim: usize = if x1.ndim() <= 1 { 0 } else { 1 };
    // One target per pair: the inputs' shape without that axis. A target
    // shaped like anything else was broadcast against the similarities.
    let mut pairs = x1.shape().dims().to_vec();
    pairs.remove(dim);
    if target.shape().dims() != pairs.as_slice() {
        return Err(MinitensorError::invalid_argument(format!(
            "cosine_embedding_loss takes one target per pair of inputs, so for \
             inputs of shape {:?} the target must have shape {pairs:?}, but it is {:?}",
            x1.shape().dims(),
            target.shape().dims()
        )));
    }
    // Each pair's term -- or for a sum or a mean their total -- and the
    // factor its cosine's gradient takes in it, each rounded once, with the
    // count the total is taken over.
    let floor = 1e-8;
    let count = divisor_of(reduction, pairs.iter().product())?.map(|divisor| divisor as u64);
    let needs_grad = manual_backward_needed(&[x1, x2]);
    let (a, b, loss, weights) = {
        let _guard = NoGradGuard::new();
        let (a, b, _) = align(x1, x2)?;
        let (loss, weights) = crate::ops::reduction::cosine_embedding_slices(
            &a,
            &b,
            target,
            dim,
            (floor, margin),
            count,
        )?;
        (a, b, loss, weights)
    };
    if !needs_grad {
        return Ok(loss);
    }
    let grad_fn = Arc::new(CosineSimilarityBackward {
        a: a.detach(),
        b: b.detach(),
        weights: Some(weights),
        count: count.unwrap_or(1),
        axis: dim,
        floor,
        shapes: [x1.shape().clone(), x2.shape().clone()],
        input_ids: [x1.id(), x2.id()],
        input_requires_grad: [x1.requires_grad(), x2.requires_grad()],
    });
    with_grad_fn(loss.requires_grad_(true), grad_fn)
}

/// `max(0, d(anchor, positive) - d(anchor, negative) + margin)`.
///
/// With `swap`, the negative distance becomes the smaller of
/// `d(anchor, negative)` and `d(positive, negative)`: if the positive is the
/// one closer to the negative, that is the violation worth penalising, and
/// ignoring it lets a triplet look satisfied while the classes still overlap.
/// A tie keeps the anchor's.
///
/// For the 1-, 2- and largest-difference distances, each term, and for a
/// sum or a mean their total, is the float nearest its exact value, each
/// difference `x - y + eps` taken exactly; see
/// `arithmetic::exact_sum::triplet_losses`. So is each gradient, where the
/// term is above zero exactly, and nothing elsewhere: the incoming gradient
/// over the divisor times each distance's slope, a largest difference's
/// shared among the places it is taken at; see [`TripletBackward`]. Another
/// `p` takes its distances as `norm` takes them.
pub fn triplet_margin_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    margin: f64,
    p: f64,
    eps: f64,
    swap: bool,
    reduction: &str,
) -> Result<Tensor> {
    let [anchor, positive, negative] =
        float_operands("triplet_margin_loss", 3, [anchor, positive, negative])?;
    let (anchor, positive, negative) = (&anchor, &positive, &negative);
    check_same_shape(
        "triplet_margin_loss",
        &[
            ("anchor", anchor),
            ("positive", positive),
            ("negative", negative),
        ],
    )?;
    // An infinite `p` is the max-norm, a distance like any other; NaN is not.
    if p.is_nan() || p <= 0.0 {
        return Err(MinitensorError::invalid_argument(format!(
            "triplet_margin_loss requires a positive norm order p, got {p}"
        )));
    }
    check_finite_parameter("triplet_margin_loss", "margin", margin)?;
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(MinitensorError::invalid_argument(format!(
            "triplet_margin_loss requires a finite, non-negative eps, got {eps}"
        )));
    }

    use crate::ops::arithmetic::exact_sum::{Measure, Triplet};
    let measure = match p {
        1.0 => Some(Measure::Taxicab),
        2.0 => Some(Measure::Euclidean),
        f64::INFINITY => Some(Measure::Largest),
        _ => None,
    };
    if let Some(measure) = measure {
        let triplet = Triplet {
            margin,
            shift: eps,
            measure,
            swap,
        };
        // A row of each operand a term: the last axis, or a 0-d operand's
        // one value.
        let width = anchor.shape().dims().last().copied().unwrap_or(1);
        let mut terms = anchor.shape().dims().to_vec();
        terms.pop();
        let rows = terms.iter().product::<usize>();
        let count = divisor_of(reduction, rows)?.map(|divisor| divisor as u64);
        let needs_grad = manual_backward_needed(&[anchor, positive, negative]);
        let [a, b, c] = [anchor, positive, negative];
        let operands = [a.contiguous()?, b.contiguous()?, c.contiguous()?];
        let [x, y, z] = &wide_rows(&operands)?;
        let losses = crate::ops::arithmetic::exact_sum::triplet_losses(
            triplet,
            [x, y, z],
            (rows, width),
            count,
            nearest_of(anchor.dtype()),
        );
        let shape = if count.is_some() {
            Shape::scalar()
        } else {
            Shape::new(terms)
        };
        let loss = in_dtype(losses, shape, anchor)?;
        if !needs_grad {
            return Ok(loss);
        }
        let [a, b, c] = operands;
        let grad_fn = Arc::new(TripletBackward {
            operands: [a.detach(), b.detach(), c.detach()],
            triplet,
            layout: (rows, width),
            count,
            input_ids: [anchor.id(), positive.id(), negative.id()],
            input_requires_grad: [
                anchor.requires_grad(),
                positive.requires_grad(),
                negative.requires_grad(),
            ],
        });
        return with_grad_fn(loss.requires_grad_(true), grad_fn);
    }

    let to_positive = pairwise_distance(anchor, positive, p, eps)?;
    let mut to_negative = pairwise_distance(anchor, negative, p, eps)?;
    if swap {
        let positive_to_negative = pairwise_distance(positive, negative, p, eps)?;
        to_negative = crate::ops::minmax::minimum(&to_negative, &positive_to_negative)?;
    }

    let gap = add(
        &sub(&to_positive, &to_negative)?,
        &scalar(margin, &to_positive)?,
    )?;
    reduce_loss(relu(&gap)?, reduction)
}

/// How a value is rounded to `dtype`, float32 or float64.
fn nearest_of(dtype: DataType) -> crate::ops::arithmetic::exact_sum::Nearest {
    use crate::ops::arithmetic::exact_sum::Nearest;
    if dtype == DataType::Float32 {
        Nearest::of::<f32>()
    } else {
        Nearest::of::<f64>()
    }
}

/// The gradients of [`triplet_margin_loss`] for the 1-, 2- and
/// largest-difference distances: where a term is above zero exactly, the
/// incoming gradient over the divisor times each distance's slope in each
/// operand -- `(x - y + eps) / D` for the 2-distance, the difference's sign
/// for the 1-distance, and for the largest difference its sign shared among
/// the places it is taken at -- summed, each the float nearest its exact
/// value; see `arithmetic::exact_sum::triplet_slopes`.
pub struct TripletBackward {
    /// The operands, contiguous, in their dtype.
    operands: [Tensor; 3],
    triplet: crate::ops::arithmetic::exact_sum::Triplet,
    /// The terms, and the width of the rows each takes.
    layout: (usize, usize),
    /// The divisor of a sum or a mean.
    count: Option<u64>,
    input_ids: [crate::autograd::TensorId; 3],
    input_requires_grad: [bool; 3],
}

impl crate::autograd::GradientFunction for TripletBackward {
    fn backward(
        &self,
        grad_output: &Tensor,
    ) -> Result<rustc_hash::FxHashMap<crate::autograd::TensorId, Tensor>> {
        let like = &self.operands[0];
        let [x, y, z] = &wide_rows(&self.operands)?;
        let grad = wide_values(&grad_output.contiguous()?)?;
        let slopes = crate::ops::arithmetic::exact_sum::triplet_slopes(
            self.triplet,
            [x, y, z],
            self.layout,
            (&grad, self.count.unwrap_or(1)),
            self.input_requires_grad,
            nearest_of(like.dtype()),
        );
        let mut gradients = rustc_hash::FxHashMap::default();
        for (index, slopes) in slopes.into_iter().enumerate() {
            if self.input_requires_grad[index] {
                let grad = in_dtype(slopes, like.shape().clone(), like)?;
                crate::autograd::accumulate_grad(&mut gradients, self.input_ids[index], grad)?;
            }
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[crate::autograd::TensorId] {
        &self.input_ids
    }
}

/// `log(1 + exp(-target * input))`, the smooth hinge, for a `target` of `+1`
/// or `-1` -- and of any other value, as the formula has it. Each term, and
/// for a sum or a mean their total, is the float nearest its exact value,
/// `max(-s, 0) + log1p(e^-|s|)` for `s` the exact product, so that a margin
/// far either way keeps its digits; see
/// `arithmetic::exact_sum::soft_margin_losses`. So is each gradient; see
/// [`SoftMarginBackward`].
pub fn soft_margin_loss(input: &Tensor, target: &Tensor, reduction: &str) -> Result<Tensor> {
    let [input, target] = float_operands("soft_margin_loss", 1, [input, target])?;
    let (input, target) = (&input, &target);
    check_same_shape("soft_margin_loss", &[("input", input), ("target", target)])?;
    let divisor = divisor_of(reduction, input.numel())?;
    let needs_grad = manual_backward_needed(&[input, target]);
    let (x, y) = (input.contiguous()?, target.contiguous()?);
    let loss = margin_values(&[&x, &y], Margin::Soft, divisor)?;
    if !needs_grad {
        return Ok(loss);
    }
    let grad_fn = Arc::new(SoftMarginBackward {
        operands: [x.detach(), y.detach()],
        divisor,
        input_ids: [input.id(), target.id()],
        input_requires_grad: [input.requires_grad(), target.requires_grad()],
    });
    with_grad_fn(loss.requires_grad_(true), grad_fn)
}

/// The gradients of [`soft_margin_loss`]: `-target σ(-s)` in the input and
/// `-input σ(-s)` in the target, `s` their product and `σ(-s) = 1 / (1 +
/// e^s)`, times the incoming gradient over the divisor for a sum or a mean,
/// each the float nearest its exact value; see
/// `arithmetic::exact_sum::soft_margin_slopes`.
pub struct SoftMarginBackward {
    /// The operands, contiguous, in their dtype.
    operands: [Tensor; 2],
    divisor: Option<f64>,
    input_ids: [crate::autograd::TensorId; 2],
    input_requires_grad: [bool; 2],
}

impl crate::autograd::GradientFunction for SoftMarginBackward {
    fn backward(
        &self,
        grad_output: &Tensor,
    ) -> Result<rustc_hash::FxHashMap<crate::autograd::TensorId, Tensor>> {
        use crate::ops::arithmetic::exact_sum::soft_margin_slopes;
        let (x, y) = (
            wide_values(&self.operands[0])?,
            wide_values(&self.operands[1])?,
        );
        let upstream = wide_values(&grad_output.contiguous()?)?;
        let count = self.divisor.unwrap_or(1.0);
        let like = &self.operands[0];
        let (dtype, device) = (like.dtype(), like.device());
        let mut gradients = rustc_hash::FxHashMap::default();
        for (index, of_target) in [(0, false), (1, true)] {
            if !self.input_requires_grad[index] {
                continue;
            }
            let operands = (&x[..], &y[..]);
            let data = if dtype == DataType::Float32 {
                let slopes = soft_margin_slopes::<f32>(operands, &upstream, count, of_target);
                TensorData::from_vec(slopes, dtype, device)
            } else {
                let slopes = soft_margin_slopes::<f64>(operands, &upstream, count, of_target);
                TensorData::from_vec(slopes, dtype, device)
            };
            let grad = Tensor::new(Arc::new(data), like.shape().clone(), dtype, device, false);
            crate::autograd::accumulate_grad(&mut gradients, self.input_ids[index], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[crate::autograd::TensorId] {
        &self.input_ids
    }
}

/// The negative log-likelihood of a Poisson observation.
///
/// `log_input` says whether `input` is the log of the rate (the usual case,
/// and the numerically kind one) or the rate itself. `full` adds the Stirling
/// term that makes the result an actual log-likelihood rather than one short
/// of a constant; it changes no gradient in `input`, since it depends only on
/// `target`. Each term, Stirling's included, and for a sum or a mean their
/// total, is the float nearest its exact value; see
/// `arithmetic::exact_sum::poisson_losses`, and so is each gradient; see
/// [`PoissonBackward`].
pub fn poisson_nll_loss(
    input: &Tensor,
    target: &Tensor,
    log_input: bool,
    full: bool,
    eps: f64,
    reduction: &str,
) -> Result<Tensor> {
    let [input, target] = float_operands("poisson_nll_loss", 1, [input, target])?;
    let (input, target) = (&input, &target);
    check_same_shape("poisson_nll_loss", &[("input", input), ("target", target)])?;
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(MinitensorError::invalid_argument(format!(
            "poisson_nll_loss requires a finite, non-negative eps, got {eps}"
        )));
    }

    ensure_counts(target)?;
    let divisor = match reduction {
        "none" => None,
        "sum" => Some(1.0),
        "mean" => Some(input.numel() as f64),
        _ => return Err(invalid_reduction(reduction, false)),
    };
    poisson_terms(
        input,
        target,
        Poisson {
            log_input,
            full,
            eps,
        },
        divisor,
    )
}

/// Each Poisson term, `exp(x) - t x` for a log-rate and `x - t log(x + eps)`
/// for a rate with Stirling's term beside it where asked, or with a divisor
/// their total over it, the float nearest its exact value; see
/// `arithmetic::exact_sum::poisson_losses`. With its gradient,
/// [`PoissonBackward`].
fn poisson_terms(
    input: &Tensor,
    target: &Tensor,
    poisson: Poisson,
    divisor: Option<f64>,
) -> Result<Tensor> {
    let needs_grad = manual_backward_needed(&[input, target]);
    let (x, t) = (input.contiguous()?, target.contiguous()?);
    let (dtype, device) = (x.dtype(), x.device());
    let missing = || MinitensorError::internal_error("poisson_nll_loss: a float operand");
    let data = match dtype {
        DataType::Float32 => {
            let values = x.data().as_f32_slice().ok_or_else(missing)?;
            let counts = t.data().as_f32_slice().ok_or_else(missing)?;
            TensorData::from_vec(
                poisson_losses(values, counts, poisson, divisor),
                dtype,
                device,
            )
        }
        DataType::Float64 => {
            let values = x.data().as_f64_slice().ok_or_else(missing)?;
            let counts = t.data().as_f64_slice().ok_or_else(missing)?;
            TensorData::from_vec(
                poisson_losses(values, counts, poisson, divisor),
                dtype,
                device,
            )
        }
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "poisson_nll_loss needs floating-point inputs, got {other:?}"
            )));
        }
    };
    let shape = if divisor.is_some() {
        Shape::scalar()
    } else {
        input.shape().clone()
    };
    let terms = Tensor::new(Arc::new(data), shape, dtype, device, false);
    if !needs_grad {
        return Ok(terms);
    }
    let grad_fn = Arc::new(PoissonBackward {
        input: x.detach(),
        target: t.detach(),
        poisson,
        divisor,
        input_ids: [input.id(), target.id()],
        input_requires_grad: [input.requires_grad(), target.requires_grad()],
    });
    with_grad_fn(terms.requires_grad_(true), grad_fn)
}

/// The gradient of [`poisson_terms`]: in the input `g` times `exp(x) - t`, or
/// `1 - t / (x + eps)`, and in the target `-g x` or `-g log(x + eps)`, with
/// Stirling's `log t + 1 / (2 t)` beside it for a count above one where it
/// was asked for; for a sum or a mean the incoming gradient is the same for
/// every term, over the divisor. Each is the float nearest its exact value;
/// see `arithmetic::exact_sum::poisson_slopes`.
pub struct PoissonBackward {
    /// The operands, contiguous, in their dtype.
    input: Tensor,
    target: Tensor,
    poisson: Poisson,
    divisor: Option<f64>,
    input_ids: [crate::autograd::TensorId; 2],
    input_requires_grad: [bool; 2],
}

impl crate::autograd::GradientFunction for PoissonBackward {
    fn backward(
        &self,
        grad_output: &Tensor,
    ) -> Result<rustc_hash::FxHashMap<crate::autograd::TensorId, Tensor>> {
        let missing = || MinitensorError::internal_error("poisson_nll_loss: a float operand");
        let mut gradients = rustc_hash::FxHashMap::default();
        let flowing = grad_output.astype(DataType::Float64)?.contiguous()?;
        let upstream = flowing.data().as_f64_slice().ok_or_else(missing)?;
        let count = self.divisor.unwrap_or(1.0);
        let (dtype, device) = (self.input.dtype(), self.input.device());
        for (index, of_target) in [(0, false), (1, true)] {
            if !self.input_requires_grad[index] {
                continue;
            }
            let operands = (self.input.data(), self.target.data());
            let data = if dtype == DataType::Float32 {
                let x = operands.0.as_f32_slice().ok_or_else(missing)?;
                let t = operands.1.as_f32_slice().ok_or_else(missing)?;
                let slopes = poisson_slopes((x, t), upstream, self.poisson, count, of_target);
                TensorData::from_vec(slopes, dtype, device)
            } else {
                let x = operands.0.as_f64_slice().ok_or_else(missing)?;
                let t = operands.1.as_f64_slice().ok_or_else(missing)?;
                let slopes = poisson_slopes((x, t), upstream, self.poisson, count, of_target);
                TensorData::from_vec(slopes, dtype, device)
            };
            let shape = self.input.shape().clone();
            let grad = Tensor::new(Arc::new(data), shape, dtype, device, false);
            crate::autograd::accumulate_grad(&mut gradients, self.input_ids[index], grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[crate::autograd::TensorId] {
        &self.input_ids
    }
}

/// Refuse a negative Poisson target.
///
/// A count below zero has no likelihood, yet the loss is finite there -- the
/// log-rate form is linear in `target` -- so it trained toward an optimum that
/// means nothing. A NaN passes through, as it does in every loss.
fn ensure_counts(target: &Tensor) -> Result<()> {
    let target = target.contiguous()?;
    let negative = match target.dtype() {
        DataType::Float32 => target
            .data()
            .as_f32_slice()
            .is_some_and(|values| values.iter().any(|&v| v < 0.0)),
        DataType::Float64 => target
            .data()
            .as_f64_slice()
            .is_some_and(|values| values.iter().any(|&v| v < 0.0)),
        _ => false,
    };
    if negative {
        Err(MinitensorError::invalid_argument(
            "poisson_nll_loss requires every target to be a count, at least 0",
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        autograd::backward_collect,
        device::Device,
        tensor::{DataType, TensorData},
    };
    use std::sync::Arc;

    fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        Tensor::new(
            Arc::new(TensorData::from_vec_f64(data, Device::cpu())),
            Shape::new(shape),
            DataType::Float64,
            Device::cpu(),
            false,
        )
    }

    fn wide(t: &Tensor) -> Vec<f64> {
        t.contiguous()
            .unwrap()
            .data()
            .as_f64_slice()
            .unwrap()
            .to_vec()
    }

    fn close(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= 1e-12 * w.abs().max(1.0),
                "{got:?} vs {want:?}"
            );
        }
    }

    #[test]
    fn cosine_similarity_matches_the_definition_and_stays_in_range() {
        let a = tensor(vec![1.0, 0.0, 3.0, 4.0], vec![2, 2]);
        let b = tensor(vec![0.0, 1.0, 6.0, 8.0], vec![2, 2]);
        // Orthogonal, then parallel.
        close(
            &wide(&cosine_similarity(&a, &b, 1, 1e-8).unwrap()),
            &[0.0, 1.0],
        );

        // A zero vector has no direction; flooring each norm on its own keeps
        // the answer at zero rather than sending it to 1/eps.
        let zero = tensor(vec![0.0, 0.0], vec![1, 2]);
        let long = tensor(vec![3.0, 4.0], vec![1, 2]);
        let got = wide(&cosine_similarity(&zero, &long, 1, 1e-8).unwrap());
        assert_eq!(got, vec![0.0]);
    }

    #[test]
    fn cosine_similarity_broadcasts_one_vector_against_a_batch() {
        let batch = tensor(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![3, 2]);
        let query = tensor(vec![1.0, 0.0], vec![1, 2]);
        let got = wide(&cosine_similarity(&batch, &query, 1, 1e-8).unwrap());
        close(&got, &[1.0, 0.0, 1.0 / std::f64::consts::SQRT_2]);
    }

    #[test]
    fn margin_ranking_loss_is_zero_once_the_order_is_right_by_the_margin() {
        let x1 = tensor(vec![3.0, 0.0, 1.0], vec![3]);
        let x2 = tensor(vec![1.0, 1.0, 1.0], vec![3]);
        let target = tensor(vec![1.0, 1.0, -1.0], vec![3]);

        // margin 0: only the pair ranked the wrong way costs anything.
        close(
            &wide(&margin_ranking_loss(&x1, &x2, &target, 0.0, "none").unwrap()),
            &[0.0, 1.0, 0.0],
        );
        // margin 1.5: the first pair is ahead by 2, so it is still free; the
        // third ties and now costs the margin.
        close(
            &wide(&margin_ranking_loss(&x1, &x2, &target, 1.5, "none").unwrap()),
            &[0.0, 2.5, 1.5],
        );
    }

    #[test]
    fn hinge_embedding_loss_penalises_each_label_from_its_own_side() {
        let distances = tensor(vec![0.2, 0.2, 2.0, 2.0], vec![4]);
        let target = tensor(vec![1.0, -1.0, 1.0, -1.0], vec![4]);
        // margin 1: a similar pair pays its distance; a dissimilar one pays
        // what it lacks of the margin, and nothing once it is past it.
        close(
            &wide(&hinge_embedding_loss(&distances, &target, 1.0, "none").unwrap()),
            &[0.2, 0.8, 2.0, 0.0],
        );
    }

    #[test]
    fn cosine_embedding_loss_pulls_and_pushes() {
        let x1 = tensor(vec![1.0, 0.0, 1.0, 0.0], vec![2, 2]);
        let x2 = tensor(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);

        // Identical pair labelled similar: no loss. Orthogonal pair labelled
        // dissimilar with margin 0: also none, since the cosine is already 0.
        let target = tensor(vec![1.0, -1.0], vec![2]);
        close(
            &wide(&cosine_embedding_loss(&x1, &x2, &target, 0.0, "none").unwrap()),
            &[0.0, 0.0],
        );

        // Swap the labels and both are wrong: 1 - cos = 1 for the orthogonal
        // pair, cos - margin = 1 for the identical one.
        let target = tensor(vec![-1.0, 1.0], vec![2]);
        close(
            &wide(&cosine_embedding_loss(&x1, &x2, &target, 0.0, "none").unwrap()),
            &[1.0, 1.0],
        );
    }

    #[test]
    fn triplet_margin_loss_measures_the_gap_and_swaps_when_asked() {
        // anchor at the origin, positive at distance 1, negative at distance 2.
        let anchor = tensor(vec![0.0, 0.0], vec![1, 2]);
        let positive = tensor(vec![1.0, 0.0], vec![1, 2]);
        let negative = tensor(vec![2.0, 0.0], vec![1, 2]);

        // Gap is 1 - 2 = -1, so margin 1 leaves exactly zero and margin 2 costs 1.
        let loss = |margin, swap| {
            wide(
                &triplet_margin_loss(
                    &anchor, &positive, &negative, margin, 2.0, 0.0, swap, "none",
                )
                .unwrap(),
            )[0]
        };
        assert!(loss(1.0, false).abs() < 1e-12);
        close(&[loss(2.0, false)], &[1.0]);

        // The positive is only 1 away from the negative, closer than the
        // anchor is. With `swap` that is the distance used, and the triplet
        // that looked satisfied now costs the margin.
        close(&[loss(1.0, true)], &[1.0]);
    }

    #[test]
    fn soft_margin_loss_is_the_smooth_hinge_and_survives_large_margins() {
        let input = tensor(vec![0.0, 2.0, -2.0], vec![3]);
        let target = tensor(vec![1.0, 1.0, 1.0], vec![3]);
        let got = wide(&soft_margin_loss(&input, &target, "none").unwrap());
        for (i, &x) in [0.0f64, 2.0, -2.0].iter().enumerate() {
            let want = (1.0 + (-x).exp()).ln();
            assert!((got[i] - want).abs() < 1e-12);
        }

        // A confidently wrong sample: the exponential in the definition
        // overflows, and the loss converges on the linear tail.
        let input = tensor(vec![-800.0], vec![1]);
        let target = tensor(vec![1.0], vec![1]);
        close(
            &wide(&soft_margin_loss(&input, &target, "none").unwrap()),
            &[800.0],
        );
    }

    #[test]
    fn poisson_nll_loss_takes_the_rate_either_way_round() {
        let rate = tensor(vec![1.0, 2.0, 4.0], vec![3]);
        let target = tensor(vec![0.0, 1.0, 3.0], vec![3]);

        // Given the rate directly.
        let got = wide(&poisson_nll_loss(&rate, &target, false, false, 1e-8, "none").unwrap());
        for (i, (&r, &t)) in [1.0f64, 2.0, 4.0].iter().zip(&[0.0, 1.0, 3.0]).enumerate() {
            let want = r - t * (r + 1e-8).ln();
            assert!((got[i] - want).abs() < 1e-9, "{} vs {want}", got[i]);
        }

        // Given its logarithm, which is the same likelihood.
        let log_rate = tensor(vec![0.0, 2.0_f64.ln(), 4.0_f64.ln()], vec![3]);
        let got = wide(&poisson_nll_loss(&log_rate, &target, true, false, 1e-8, "none").unwrap());
        for (i, (&r, &t)) in [1.0f64, 2.0, 4.0].iter().zip(&[0.0, 1.0, 3.0]).enumerate() {
            let want = r - t * r.ln();
            assert!((got[i] - want).abs() < 1e-12, "{} vs {want}", got[i]);
        }
    }

    #[test]
    fn the_stirling_term_is_added_only_above_one_and_changes_no_gradient() {
        let rate = tensor(vec![1.0, 1.0, 1.0], vec![3]).requires_grad_(true);
        let target = tensor(vec![0.0, 1.0, 5.0], vec![3]);

        let short = wide(&poisson_nll_loss(&rate, &target, true, false, 0.0, "none").unwrap());
        let full = wide(&poisson_nll_loss(&rate, &target, true, true, 0.0, "none").unwrap());
        // log(0!) and log(1!) are both zero, so only the last sample moves.
        assert_eq!(short[0], full[0]);
        assert_eq!(short[1], full[1]);
        let want = 5.0 * 5.0_f64.ln() - 5.0 + 0.5 * (std::f64::consts::TAU * 5.0).ln();
        assert!((full[2] - short[2] - want).abs() < 1e-12);

        // It depends only on the target, so the gradient is untouched.
        //
        // Each pass gets its own leaf: the graph is global and lives until it
        // is cleared, so two backward passes from one leaf would accumulate
        // into the same slot and report twice the gradient.
        let grad_of = |full_term| {
            let rate = tensor(vec![1.0, 1.0, 1.0], vec![3]).requires_grad_(true);
            let out = poisson_nll_loss(&rate, &target, true, full_term, 0.0, "sum").unwrap();
            let seed = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
            wide(
                backward_collect(&out, Some(seed))
                    .unwrap()
                    .get(&rate.id())
                    .unwrap(),
            )
        };
        assert_eq!(grad_of(false), grad_of(true));
    }

    #[test]
    fn gradients_match_central_differences() {
        let eps = 1e-6;
        let base = vec![0.3, -0.7, 1.4, 0.9];
        let other = tensor(vec![0.5, 0.2, -1.1, 0.4], vec![2, 2]);
        let target = tensor(vec![1.0, -1.0], vec![2]);
        let flat_target = tensor(vec![1.0, -1.0, 1.0, -1.0], vec![2, 2]);
        let counts = tensor(vec![0.0, 2.0, 1.0, 3.0], vec![2, 2]);

        /// One loss under test: its name, and the call with every operand but
        /// the one being differentiated already bound.
        type BoundLoss<'a> = (&'a str, Box<dyn Fn(&Tensor) -> Result<Tensor> + 'a>);

        let cases: Vec<BoundLoss> = vec![
            (
                "margin_ranking",
                Box::new(|t: &Tensor| margin_ranking_loss(t, &other, &flat_target, 0.5, "sum")),
            ),
            (
                "hinge_embedding",
                Box::new(|t: &Tensor| hinge_embedding_loss(t, &flat_target, 1.0, "sum")),
            ),
            (
                "cosine_embedding",
                Box::new(|t: &Tensor| cosine_embedding_loss(t, &other, &target, 0.2, "sum")),
            ),
            (
                "triplet",
                Box::new(|t: &Tensor| {
                    triplet_margin_loss(t, &other, &flat_target, 1.0, 2.0, 1e-6, false, "sum")
                }),
            ),
            (
                "soft_margin",
                Box::new(|t: &Tensor| soft_margin_loss(t, &flat_target, "sum")),
            ),
            (
                "poisson",
                Box::new(|t: &Tensor| poisson_nll_loss(t, &counts, true, false, 0.0, "sum")),
            ),
        ];

        for (name, build) in cases {
            let input = tensor(base.clone(), vec![2, 2]).requires_grad_(true);
            let out = build(&input).unwrap();
            let seed = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
            let analytic = wide(
                backward_collect(&out, Some(seed))
                    .unwrap()
                    .get(&input.id())
                    .unwrap(),
            );

            for i in 0..base.len() {
                let mut up = base.clone();
                let mut down = base.clone();
                up[i] += eps;
                down[i] -= eps;
                let f = |v: Vec<f64>| wide(&build(&tensor(v, vec![2, 2])).unwrap())[0];
                let numeric = (f(up) - f(down)) / (2.0 * eps);
                assert!(
                    (analytic[i] - numeric).abs() <= 1e-4 * (1.0 + numeric.abs()),
                    "{name} d/dx[{i}]: analytic {}, numeric {numeric}",
                    analytic[i]
                );
            }
        }
    }

    #[test]
    fn reductions_agree_with_each_other() {
        let x1 = tensor(vec![3.0, 0.0, 1.0, 2.0], vec![4]);
        let x2 = tensor(vec![1.0, 1.0, 1.0, 1.0], vec![4]);
        let target = tensor(vec![1.0, 1.0, -1.0, -1.0], vec![4]);

        let none = wide(&margin_ranking_loss(&x1, &x2, &target, 0.5, "none").unwrap());
        let summed = wide(&margin_ranking_loss(&x1, &x2, &target, 0.5, "sum").unwrap())[0];
        let averaged = wide(&margin_ranking_loss(&x1, &x2, &target, 0.5, "mean").unwrap())[0];

        assert!((summed - none.iter().sum::<f64>()).abs() < 1e-12);
        assert!((averaged - summed / none.len() as f64).abs() < 1e-12);
        assert!(margin_ranking_loss(&x1, &x2, &target, 0.5, "batchmean").is_err());
    }

    #[test]
    fn invalid_arguments_are_rejected() {
        let a = tensor(vec![1.0, 2.0], vec![1, 2]);
        assert!(cosine_similarity(&a, &a, 0, 0.0).is_err());
        assert!(cosine_similarity(&a, &a, 5, 1e-8).is_err());
        assert!(cosine_embedding_loss(&a, &a, &a, 2.0, "mean").is_err());
        assert!(triplet_margin_loss(&a, &a, &a, 1.0, 0.0, 1e-6, false, "mean").is_err());
        assert!(poisson_nll_loss(&a, &a, true, false, -1.0, "mean").is_err());

        let ints = Tensor::new(
            Arc::new(TensorData::from_vec_i64(vec![1, 2], Device::cpu())),
            Shape::new(vec![1, 2]),
            DataType::Int64,
            Device::cpu(),
            false,
        );
        assert!(cosine_similarity(&ints, &ints, 1, 1e-8).is_err());
        assert!(soft_margin_loss(&ints, &ints, "mean").is_err());
    }
}
