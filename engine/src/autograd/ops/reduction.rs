// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::{
    error::Result,
    ops::{
        arithmetic::exact_sum::over_count,
        floats::with_float_type,
        map::{binary_map, unary_map},
        norm_order::Order,
        reduction,
        selection::where_op,
        shape_ops::reshape,
        util::create_scalar_tensor,
    },
    tensor::{Shape, Tensor},
};
use rustc_hash::FxHashMap;

/// `grad`, one value for each slice of an input of `input_shape` over the axes
/// `dims`, with those axes at extent one: broadcast, it lies beside the
/// input's elements.
fn beside_input(grad: &Tensor, input_shape: &[usize], dims: &[usize]) -> Result<Tensor> {
    let mut shape = input_shape.to_vec();
    for &d in dims {
        shape[d] = 1;
    }
    reshape(grad, Shape::new(shape))
}

/// `grad`, one value for each slice of an input of `input_shape` over the axes
/// `dims`, for every element of the slice: the gradient of a sum, whose
/// elements each contribute once.
fn repeated_over(grad: &Tensor, input_shape: &[usize], dims: &[usize]) -> Result<Tensor> {
    let shape = input_shape.iter().map(|&d| d as isize).collect();
    beside_input(grad, input_shape, dims)?
        .expand(shape)?
        .contiguous()
}

/// `grad`, broadcast to the shape of `kept`, where `kept` holds, and zero
/// where it does not: a NaN a reduction skipped takes nothing of a gradient,
/// an infinite one or a NaN included, which times a zero would be NaN.
fn kept_only(kept: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let zero = create_scalar_tensor(0.0, grad.dtype(), grad.device())?;
    where_op(kept, grad, &zero)
}

/// Gradient function for sum reduction
pub struct SumBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    /// The axes summed over.
    pub dims: Vec<usize>,
}

impl GradientFunction for SumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let gradient = repeated_over(grad_output, &self.input_shape, &self.dims)?;
        Ok(FxHashMap::from_iter([(self.input_id, gradient)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for NaN-aware sum reduction
pub struct NanSumBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    /// The axes summed over.
    pub dims: Vec<usize>,
    /// Which of the input's values were summed, those that are not NaN: as
    /// booleans, in its shape.
    pub kept: Tensor,
}

impl GradientFunction for NanSumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = beside_input(grad_output, &self.input_shape, &self.dims)?;
        let gradient = kept_only(&self.kept, &grad)?;
        Ok(FxHashMap::from_iter([(self.input_id, gradient)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for a mean: the output's gradient over the count, rounded
/// once, for each element averaged.
pub struct MeanBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    /// The axes averaged over.
    pub dims: Vec<usize>,
    /// How many elements each mean is of.
    pub count: u64,
}

impl GradientFunction for MeanBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = grad_output.contiguous()?;
        let shares = with_float_type!(grad.dtype(), T => {
            let shares = unary_map(grad.values::<T>()?, |g| over_count(g, self.count));
            Ok(Tensor::from_vec(shares, grad.shape().clone(), grad.device()))
        })?;
        let gradient = repeated_over(&shares, &self.input_shape, &self.dims)?;
        Ok(FxHashMap::from_iter([(self.input_id, gradient)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for NaN-aware mean reduction
pub struct NanMeanBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    /// The axes averaged over.
    pub dims: Vec<usize>,
    /// Which of the input's values were averaged, those that are not NaN: as
    /// booleans, in its shape.
    pub kept: Tensor,
    /// How many values of each slice are not NaN, as int64, in the shape of
    /// the mean.
    pub count: Tensor,
}

impl GradientFunction for NanMeanBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let (grad, counts) = (grad_output.contiguous()?, self.count.contiguous()?);
        // Over a count of zero there is no share, and no value kept to take it.
        let shares = with_float_type!(grad.dtype(), T => {
            let (g, counts) = (grad.values::<T>()?, counts.values::<i64>()?);
            let share = |g, count: i64| over_count(g, count.unsigned_abs());
            let shares = binary_map(g, counts, share);
            Ok(Tensor::from_vec(shares, grad.shape().clone(), grad.device()))
        })?;
        let grad = beside_input(&shares, &self.input_shape, &self.dims)?;
        let gradient = kept_only(&self.kept, &grad)?;
        Ok(FxHashMap::from_iter([(self.input_id, gradient)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for product reduction: each element's slope is the
/// product of the others in its slice, the float nearest the exact one (see
/// `exact_product::products_of_others`), times the output's gradient.
///
/// It was the whole product, rounded, over the element, with zeros taken
/// apart: two roundings, and where the whole product left the range the
/// slopes went with it -- `prod([1e300, 1e300])` had slopes of infinity and
/// `prod([1e-300, 1e-300])` of zero, where each is the other factor.
pub struct ProdBackward {
    pub input: Tensor,
    pub input_id: TensorId,
    /// The axes multiplied over.
    pub dims: Vec<usize>,
}

impl GradientFunction for ProdBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // The incoming gradient, one value for each slice, is one more
        // factor of each product of the others.
        let gradient = reduction::products_of_others(&self.input, &self.dims, grad_output)?;
        Ok(FxHashMap::from_iter([(self.input_id, gradient)]))
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for cumulative sum operation
pub struct CumsumBackward {
    pub input_id: TensorId,
    pub dim: usize,
}

impl GradientFunction for CumsumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let grad_input = reduction::cumsum_backward(grad_output, self.dim)?;
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for cumulative product operation
pub struct CumprodBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub dim: usize,
}

impl GradientFunction for CumprodBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let grad_input = reduction::cumprod_backward(&self.input, grad_output, self.dim)?;
        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient of `logsumexp`: the output's gradient, repeated over the axes
/// reduced away, times the softmax of the input over them, each product
/// rounded once; see `reduction::softmax_times`.
///
/// The softmax is taken whole, as `softmax` takes it, rather than as
/// `exp(x - logsumexp(x))`: that difference rounds into the exponent, and over
/// a slice that is `-inf` throughout it is NaN where the softmax, and so the
/// slope, is zero.
pub struct LogSumExpBackward {
    pub input_id: TensorId,
    /// The input, detached.
    pub input: Tensor,
    /// The axes reduced.
    pub dims: Vec<usize>,
}

impl GradientFunction for LogSumExpBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = reduction::softmax_times(&self.input, &self.dims, grad_output)?;
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient of [`crate::ops::reduction::logcumsumexp`].
///
/// `d(y_k)/d(x_i)` is `exp(x_i - y_k)` for every `k >= i`, so an element takes a
/// sum over the outputs from its own on, rounded once. It is formed from the
/// input alone: the outputs the forward left are rounded.
pub struct LogcumsumexpBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    pub dim: usize,
}

impl GradientFunction for LogcumsumexpBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);
        gradients.insert(
            self.input_id,
            reduction::logcumsumexp_backward(&self.input, grad_output, self.dim)?,
        );
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for [`crate::ops::reduction::norm`].
///
/// For a finite order `p > 0` the derivative is
///
/// ```text
/// d||x||_p / dx_i = sign(x_i) * (|x_i| / ||x||_p)^(p - 1)
/// ```
///
/// written with the ratio inside the power rather than as
/// `|x_i|^(p-1) / ||x||^(p-1)`: the ratio is bounded by 1, so neither half can
/// overflow on its own for large `p` or large inputs. Each entry is the float
/// nearest `g` times it, `g` the incoming gradient: for `p = 1` the exact
/// `g sign(x_i)`, and for any other order taken from the exact entries and
/// their exact norm (see `ops::reduction::norm_gradient`).
///
/// Two points are genuinely undefined rather than merely awkward, and both are
/// resolved deliberately:
///
/// * At `x = 0` the p-norm has a corner and no derivative. The gradient is
///   reported as 0 (the subgradient of least magnitude). Composing this out of
///   `sqrt(sum(x*x))` instead yields `0/0` = NaN, which then poisons every
///   parameter it touches — a weight-decay term on a freshly zeroed parameter
///   is enough to trigger it. For an order below one each entry of zero is
///   such a corner, steep without bound either side, and takes 0 too, where
///   `0 * inf` made it NaN; and so is a slice whose least magnitude is 0 for
///   `p = -inf`.
/// * For `p = ±inf` the norm depends only on the extreme entries, so the
///   gradient is zero elsewhere. When several entries tie, the gradient is
///   split equally among them, matching the min/max reductions in this crate.
///
/// The slope at a NaN entry is NaN for every order, as its sign is: a zero
/// there would hide what made the norm NaN.
pub struct NormBackward {
    pub input_id: TensorId,
    pub input: Tensor,
    /// The norm, kept at reduced rank so it broadcasts back over the input.
    pub norm: Tensor,
    pub(crate) order: Order,
    /// The axes reduced.
    pub dims: Vec<usize>,
    pub keepdim_shape: Shape,
}

impl GradientFunction for NormBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        if self.input.numel() == 0 {
            gradients.insert(
                self.input_id,
                Tensor::zeros(
                    self.input.shape().clone(),
                    self.input.dtype(),
                    self.input.device(),
                    false,
                ),
            );
            return Ok(gradients);
        }

        // grad_output arrives at the output's rank; restore the reduced rank so
        // it lines up with the input before broadcasting.
        let grad = grad_output.reshape(self.keepdim_shape.clone())?;
        let values = [&self.norm, &grad];
        let grad_input = reduction::norm_gradient(&self.input, values, &self.dims, self.order)?;

        gradients.insert(self.input_id, grad_input);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
