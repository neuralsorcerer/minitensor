// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The gradients of the layer, group and RMS norms: of each from the saved
//! input, whose statistics are taken again.

use super::*;
use crate::{
    error::Result,
    ops::{
        arithmetic::exact_sum::{round_pair, standardized_slopes},
        floats::with_float_type,
        reduction,
    },
    tensor::{Shape, Tensor},
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Gradient function for layer normalization: the input's and the weight's
/// from the saved input, each row's statistics taken again; see
/// [`standardized_gradients`].
pub struct LayerNormBackward {
    pub input_ids: SmallVec<[TensorId; 3]>,
    pub input_id: TensorId,
    pub weight_id: Option<TensorId>,
    pub bias_id: Option<TensorId>,
    /// The input, contiguous.
    pub input: Tensor,
    /// The weight as given, `normalized_shape` wide.
    pub weight: Option<Tensor>,
    pub normalized_shape: Vec<usize>,
    pub axis_start: usize,
    pub element_count: usize,
    pub eps: f64,
    pub input_requires_grad: bool,
    pub weight_requires_grad: bool,
    pub bias_requires_grad: bool,
}

/// The input's and the weight's gradients of a standardization of each
/// `norm`-wide row of `input` -- less its mean where `centred`, then times
/// `weight` -- under `grad`, whichever `wanted` asks for: each input gradient
/// the value nearest its exact one, from statistics carried as pairs of
/// float64s and in whole numbers where those cannot settle it, and each of
/// the weight's the sum of `g y` over the values it weighs, `y` a pair,
/// rounded once. The weight is `period` rows of a value for each run of
/// `run` columns, row `r` taking row `r % period`: a row's own columns for
/// `layer_norm`, and a channel's positions in each group for `group_norm`.
///
/// They were formed in the dtype from the standardized values and inverse
/// root the forward saved, each rounded, as `r (gh - mean(gh) - y mean(gh
/// y))`: terms that all but cancel wherever the upstream gradient lies near
/// the span of one and `y`, and so kept only their roundings there. A
/// float32 gradient was 13 ulps out on ordinary data and two million near
/// that span, a float64 one 74 and fifteen million.
pub(crate) fn standardized_gradients(
    input: &Tensor,
    grad: &Tensor,
    weight: Option<&Tensor>,
    layout: (usize, usize, usize),
    (eps, centred): (f64, bool),
    wanted: [bool; 2],
) -> Result<[Option<Tensor>; 2]> {
    let grad = grad.contiguous()?;
    let weight = weight.map(|w| w.contiguous()).transpose()?;
    let [of_input, of_weight] = wanted;
    with_float_type!(input.dtype(), T => {
        let weights = weight.as_ref().map(|w| w.values::<T>()).transpose()?;
        let mut slopes = vec![T::default(); if of_input { input.numel() } else { 0 }];
        let weight_slopes = standardized_slopes::<T, T>(
            input.values()?,
            grad.values()?,
            weights,
            layout,
            (eps, centred),
            of_input.then_some(slopes.as_mut_slice()),
            of_weight,
        );
        let input_grad =
            of_input.then(|| Tensor::from_vec(slopes, input.shape().clone(), input.device()));
        let weight_grad = weight.as_ref().filter(|_| of_weight).map(|weight| {
            let mut slopes: Vec<T> = weight_slopes.into_iter().map(round_pair).collect();
            // A weight over no values has a gradient of nothing.
            slopes.resize(weight.numel(), T::default());
            Tensor::from_vec(slopes, weight.shape().clone(), input.device())
        });
        Ok([input_grad, weight_grad])
    })
}

impl GradientFunction for LayerNormBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let grad_output = grad_output.detach();

        let want_weight = self.weight_requires_grad && self.weight_id.is_some();
        if self.input_requires_grad || want_weight {
            let [input_grad, weight_grad] = standardized_gradients(
                &self.input,
                &grad_output,
                self.weight.as_ref(),
                (self.element_count, 1, 1),
                (self.eps, true),
                [self.input_requires_grad, want_weight],
            )?;
            if let Some(grad) = input_grad {
                accumulate_grad(&mut gradients, self.input_id, grad)?;
            }
            if let (Some(grad), Some(weight_id)) = (weight_grad, self.weight_id) {
                accumulate_grad(&mut gradients, weight_id, grad)?;
            } else if want_weight && let Some(weight_id) = self.weight_id {
                // A weight with nothing to normalize over, whose gradient is
                // a sum of nothing.
                let zero = Tensor::zeros(
                    Shape::new(self.normalized_shape.clone()),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                );
                accumulate_grad(&mut gradients, weight_id, zero)?;
            }
        }

        if self.bias_requires_grad
            && let Some(bias_id) = self.bias_id
        {
            let mut grad_bias = grad_output.clone();
            if self.axis_start > 0 {
                let axes: Vec<isize> = (0..self.axis_start).map(|d| d as isize).collect();
                grad_bias = reduction::sum(&grad_bias, Some(axes), false)?;
            }
            if grad_bias.shape().dims() != self.normalized_shape.as_slice() {
                grad_bias = grad_bias.view(Shape::new(self.normalized_shape.clone()))?;
            }
            accumulate_grad(&mut gradients, bias_id, grad_bias)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for group normalization: the input's and the weight's
/// from the saved input, each group's statistics taken again; see
/// [`standardized_gradients`]. The bias's is each channel's `Σ g`.
pub struct GroupNormBackward {
    pub input_ids: SmallVec<[TensorId; 3]>,
    pub input_id: TensorId,
    pub weight_id: Option<TensorId>,
    pub bias_id: Option<TensorId>,
    /// The input, contiguous.
    pub input: Tensor,
    /// The weight as given, a value a channel.
    pub weight: Option<Tensor>,
    pub bias_shape: Option<Shape>,
    /// Each group's values, the number of groups and each channel's
    /// positions.
    pub layout: (usize, usize, usize),
    pub eps: f64,
    pub input_requires_grad: bool,
    pub weight_requires_grad: bool,
    pub bias_requires_grad: bool,
}

impl GradientFunction for GroupNormBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let grad_output = grad_output.detach();
        let want_weight = self.weight_requires_grad && self.weight_id.is_some();
        if self.input_requires_grad || want_weight {
            let [input_grad, weight_grad] = standardized_gradients(
                &self.input,
                &grad_output,
                self.weight.as_ref(),
                self.layout,
                (self.eps, true),
                [self.input_requires_grad, want_weight],
            )?;
            if let Some(grad) = input_grad {
                accumulate_grad(&mut gradients, self.input_id, grad)?;
            }
            if let (Some(grad), Some(weight_id)) = (weight_grad, self.weight_id) {
                accumulate_grad(&mut gradients, weight_id, grad)?;
            }
        }
        if let (true, Some(bias_id), Some(shape)) =
            (self.bias_requires_grad, self.bias_id, &self.bias_shape)
        {
            let (channels, spatial) = (shape.numel(), self.layout.2);
            let images = grad_output.numel() / (channels * spatial).max(1);
            let grad = grad_output.view(Shape::new(vec![images, channels, spatial]))?;
            let sums = reduction::sum(&grad, Some(vec![0, 2]), false)?;
            accumulate_grad(&mut gradients, bias_id, sums.view(shape.clone())?)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient of RMSNorm, `y = x r w` with `r = 1 / sqrt(mean(x^2) + eps)`:
/// the input's and the weight's from the saved input, each row's mean square
/// taken again; see [`standardized_gradients`], which takes it not centred.
pub struct RmsNormBackward {
    pub input_ids: SmallVec<[TensorId; 2]>,
    pub input_id: TensorId,
    pub weight_id: Option<TensorId>,
    pub input: Tensor,
    pub weight: Option<Tensor>,
    pub normalized_shape: Vec<usize>,
    pub element_count: usize,
    pub eps: f64,
    pub input_requires_grad: bool,
    pub weight_requires_grad: bool,
}

impl GradientFunction for RmsNormBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let want_weight = self.weight_requires_grad && self.weight_id.is_some();
        let [input_grad, weight_grad] = standardized_gradients(
            &self.input,
            &grad_output.detach(),
            self.weight.as_ref(),
            (self.element_count, 1, 1),
            (self.eps, false),
            [self.input_requires_grad, want_weight],
        )?;
        if let Some(grad) = input_grad {
            accumulate_grad(&mut gradients, self.input_id, grad)?;
        }
        if let Some(weight_id) = self.weight_id {
            let grad = match weight_grad {
                Some(grad) => Some(grad),
                // A weight with nothing to normalize over.
                None if want_weight => Some(Tensor::zeros(
                    Shape::new(self.normalized_shape.clone()),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                )),
                None => None,
            };
            if let Some(grad) = grad {
                accumulate_grad(&mut gradients, weight_id, grad)?;
            }
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}
