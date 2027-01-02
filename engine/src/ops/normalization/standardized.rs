// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Rows of values standardized over themselves, then times a weight and plus a
//! bias: the layer, group, instance and RMS norms, and the batch norm under a
//! batch's own statistics. They differ in what a row is and in which of its
//! values share a parameter, which a [`Layout`] says; one forward and one
//! gradient serve them all.

use super::operands::{Recorded, Wanted, exchanged, in_float64, widest};
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{Floats, standardized_rows, standardized_slopes},
        floats::with_float_type,
    },
    tensor::{Shape, Tensor},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Which values of an input make a row, and which values of its rows share a
/// weight and a bias.
#[derive(Clone, Copy)]
pub(super) struct Layout {
    /// The values of a row.
    norm: usize,
    /// How many rows have parameters of their own: the one after them takes
    /// the first's again.
    period: usize,
    /// How many of a row's values, side by side, share a parameter.
    run: usize,
    /// The input as samples, channels and positions, where a row is a channel
    /// over every sample; None where the rows lie one after the other.
    across: Option<[usize; 3]>,
}

impl Layout {
    /// Every `norm` values in turn, a parameter to each of them.
    pub(super) fn trailing(norm: usize) -> Self {
        Self {
            norm,
            period: 1,
            run: 1,
            across: None,
        }
    }

    /// Each sample's channels in `groups` rows of as many, a parameter to each
    /// channel.
    pub(super) fn grouped([_, channels, positions]: [usize; 3], groups: usize) -> Self {
        Self {
            norm: channels / groups * positions,
            period: groups,
            run: positions,
            across: None,
        }
    }

    /// Each channel over every sample, a parameter to each channel.
    pub(super) fn by_channel(dims: [usize; 3]) -> Self {
        let [samples, channels, positions] = dims;
        Self {
            norm: samples * positions,
            period: channels,
            run: samples * positions,
            across: Some(dims),
        }
    }

    /// The values of `tensor`, laid out as the input is, row after row.
    fn rows(&self, tensor: &Tensor) -> Result<Tensor> {
        match self.across {
            Some(dims) => exchanged(tensor, dims),
            None => tensor.contiguous(),
        }
    }

    /// `rows`, the values of a tensor of `shape` row after row, as that tensor.
    fn set_back(&self, rows: &Tensor, shape: &Shape) -> Result<Tensor> {
        match self.across {
            Some([samples, channels, positions]) => {
                exchanged(rows, [channels, samples, positions])?.view(shape.clone())
            }
            None => rows.view(shape.clone()),
        }
    }

    /// How many of the input's values, side by side in it, share a parameter.
    fn side_by_side(&self) -> usize {
        self.across.map_or(self.run, |[_, _, positions]| positions)
    }

    /// The layout as the kernels take it.
    fn shape(&self) -> (usize, usize, usize) {
        (self.norm, self.period, self.run)
    }
}

/// The rows of an input, to be standardized: each divided by the root of its
/// mean square plus `eps`, less its mean before where `centred`.
pub(super) struct Rows<'a> {
    input: &'a Tensor,
    values: Tensor,
    layout: Layout,
    eps: f64,
    centred: bool,
}

impl<'a> Rows<'a> {
    /// The rows `layout` finds in a float `input`.
    pub(super) fn of(
        input: &'a Tensor,
        layout: Layout,
        (eps, centred): (f64, bool),
    ) -> Result<Self> {
        let values = layout.rows(&input.detach())?;
        Ok(Self {
            input,
            values,
            layout,
            eps,
            centred,
        })
    }

    /// The input's values, row after row, outside the graph.
    pub(super) fn values(&self) -> &Tensor {
        &self.values
    }

    /// Every row standardized, then times the weight plus the bias: each output
    /// the value nearest its exact one, of the widest dtype among the operands;
    /// see [`standardized_rows`].
    pub(super) fn standardized(
        &self,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (input, layout) = (self.input, self.layout);
        let operands = [Some(input), weight, bias];
        let weights = weight.map(in_float64).transpose()?;
        let biases = bias.map(in_float64).transpose()?;
        let parameters = (
            weights.as_ref().map(Tensor::values).transpose()?,
            biases.as_ref().map(Tensor::values).transpose()?,
        );
        let rows = with_float_type!(widest(&operands), T => {
            let mut out = vec![T::default(); input.numel()];
            standardized_rows::<T>(
                Floats::of(&self.values)?,
                layout.shape(),
                parameters,
                (self.eps, self.centred),
                &mut out,
            );
            Ok(Tensor::from_vec(out, self.values.shape().clone(), input.device()))
        })?;
        let output = layout.set_back(&rows, input.shape())?;
        let Some(operands) = Recorded::of(operands) else {
            return Ok(output);
        };
        let node = StandardizedBackward {
            operands,
            input: input.detach(),
            // A weight that is no float is kept as it was read.
            weight: match weight {
                Some(weight) if weight.dtype().is_float() => Some(weight.detach()),
                _ => weights,
            },
            layout,
            eps: self.eps,
            centred: self.centred,
        };
        with_grad_fn(output.requires_grad_(true), Arc::new(node))
    }
}

/// The gradient of [`Rows::standardized`]: the input's and the weight's from
/// the input, each row's statistics taken again (see [`standardized_slopes`]),
/// and the bias's from the incoming gradient alone, each element rounded once
/// and to its own operand's dtype.
///
/// They were formed in the dtype from the standardized values and the inverse
/// root the forward saved, each rounded, as `r (gh - mean(gh) - y mean(gh
/// y))`: terms that all but cancel wherever the upstream gradient lies near
/// the span of one and `y`, and so kept only their roundings there. A float32
/// gradient was 13 ulps out on ordinary data and two million near that span, a
/// float64 one 74 and fifteen million.
struct StandardizedBackward {
    operands: Recorded,
    input: Tensor,
    /// The weight, a tensor of floats.
    weight: Option<Tensor>,
    layout: Layout,
    eps: f64,
    centred: bool,
}

impl StandardizedBackward {
    /// The gradients of the input and of the weight under `grad`, of each that
    /// asks for one.
    fn slopes(&self, grad: &Tensor) -> Result<[Option<Tensor>; 2]> {
        let (layout, [input, weight, _]) = (self.layout, &self.operands.wanted);
        let (rows, grad) = (layout.rows(&self.input)?, layout.rows(grad)?);
        let weights = self.weight.as_ref().map(Tensor::contiguous).transpose()?;
        let (of_input, of_weight) = with_float_type!(rows.dtype(), T => {
            let mut slopes = vec![T::default(); input.as_ref().map_or(0, |_| rows.numel())];
            let of_weight = standardized_slopes::<T>(
                (Floats::of(&rows)?, Floats::of(&grad)?),
                weights.as_ref().map(Floats::of).transpose()?,
                layout.shape(),
                (self.eps, self.centred),
                input.is_some().then_some(slopes.as_mut_slice()),
                weight.as_ref().map(Wanted::nearest),
            );
            let of_input = input.as_ref().map(|_| {
                Tensor::from_vec(slopes, rows.shape().clone(), rows.device())
            });
            Ok((of_input, of_weight))
        })?;
        let of_input = of_input.map(|slopes| layout.set_back(&slopes, self.input.shape()));
        let of_weight = weight.as_ref().map(|weight| weight.gradient(of_weight));
        Ok([of_input.transpose()?, of_weight.transpose()?])
    }
}

impl GradientFunction for StandardizedBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let grad = grad_output.detach();
        let [input, weight, bias] = &self.operands.wanted;
        if input.is_some() || weight.is_some() {
            let slopes = self.slopes(&grad)?;
            for (operand, slopes) in [input, weight].into_iter().zip(slopes) {
                if let (Some(operand), Some(slopes)) = (operand, slopes) {
                    accumulate_grad(&mut gradients, operand.id, slopes)?;
                }
            }
        }
        if let Some(bias) = bias {
            let sums = bias.summed(&grad, self.layout.side_by_side())?;
            accumulate_grad(&mut gradients, bias.id, sums)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.operands.ids
    }
}
