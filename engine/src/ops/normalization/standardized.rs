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

use super::operands::{Input, Parameters, Recorded, Wanted, exchanged, in_float64};
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{
            Floats, RowShape, Standardization, Standardized, standardized_rows, standardized_slopes,
        },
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
    rows: RowShape,
    /// The input as samples, channels and positions, where a row is a channel
    /// over every sample; None where the rows lie one after the other.
    across: Option<[usize; 3]>,
}

impl Layout {
    /// Every `width` values in turn, a parameter to each of them.
    pub(super) fn trailing(width: usize) -> Self {
        let rows = RowShape {
            width,
            period: 1,
            run: 1,
        };
        Self { rows, across: None }
    }

    /// Each sample's channels in `groups` rows of as many, a parameter to each
    /// channel; no groups of no channels have rows of nothing.
    pub(super) fn grouped([_, channels, positions]: [usize; 3], groups: usize) -> Self {
        let rows = RowShape {
            width: channels.checked_div(groups).unwrap_or(0) * positions,
            period: groups,
            run: positions,
        };
        Self { rows, across: None }
    }

    /// Each channel over every sample, a parameter to each channel.
    pub(super) fn by_channel(dims: [usize; 3]) -> Self {
        let [samples, channels, positions] = dims;
        let rows = RowShape {
            width: samples * positions,
            period: channels,
            run: samples * positions,
        };
        Self {
            rows,
            across: Some(dims),
        }
    }

    /// The values of `tensor`, laid out as the input is, row after row.
    fn in_rows(&self, tensor: &Tensor) -> Result<Tensor> {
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
        (self.across).map_or(self.rows.run, |[_, _, positions]| positions)
    }
}

/// The rows of an input, and what each is to be standardized by.
pub(super) struct Rows<'a> {
    input: &'a Input<'a>,
    values: Tensor,
    layout: Layout,
    by: Standardization,
}

impl<'a> Rows<'a> {
    /// The rows `layout` finds in `input`.
    pub(super) fn of(input: &'a Input<'a>, layout: Layout, by: Standardization) -> Result<Self> {
        let values = layout.in_rows(&input.values)?;
        Ok(Self {
            input,
            values,
            layout,
            by,
        })
    }

    /// The input's values, row after row.
    pub(super) fn values(&self) -> &Tensor {
        &self.values
    }

    /// Every row standardized, then times the weight plus the bias: each output
    /// the value nearest its exact one, of the widest dtype among the operands;
    /// see [`standardized_rows`].
    pub(super) fn standardized(&self, parameters: Parameters<'_>) -> Result<Tensor> {
        let (input, layout) = (self.input, self.layout);
        let Parameters { weight, bias } = parameters;
        let weights = weight.map(in_float64).transpose()?;
        let biases = bias.map(in_float64).transpose()?;
        let rows = with_float_type!(input.dtype_beside(&[weight, bias]), T => {
            let mut out = vec![T::default(); self.values.numel()];
            standardized_rows::<T>(
                Floats::of(&self.values)?,
                layout.rows,
                self.by,
                weights.as_ref().map(Tensor::values).transpose()?,
                biases.as_ref().map(Tensor::values).transpose()?,
                &mut out,
            );
            Ok(Tensor::from_vec(out, self.values.shape().clone(), self.values.device()))
        })?;
        let output = layout.set_back(&rows, input.values.shape())?;
        let Some(operands) = Recorded::of(input, parameters) else {
            return Ok(output);
        };
        let node = StandardizedBackward {
            operands,
            input: input.values.clone(),
            // A weight that is no float is kept as it was read.
            weight: match weight {
                Some(weight) if weight.dtype().is_float() => Some(weight.detach()),
                _ => weights,
            },
            layout,
            by: self.by,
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
    by: Standardization,
}

impl StandardizedBackward {
    /// The gradients of the input and of the weight under `grad`, of each that
    /// asks for one.
    fn slopes(&self, grad: &Tensor) -> Result<[Option<Tensor>; 2]> {
        let (layout, [input, weight, _]) = (self.layout, &self.operands.wanted);
        let (rows, grad) = (layout.in_rows(&self.input)?, layout.in_rows(grad)?);
        let weights = self.weight.as_ref().map(Tensor::contiguous).transpose()?;
        let of = Standardized {
            input: Floats::of(&rows)?,
            grad: Floats::of(&grad)?,
            weight: weights.as_ref().map(Floats::of).transpose()?,
            rows: layout.rows,
            by: self.by,
        };
        let rounding = weight.as_ref().map(Wanted::nearest);
        let (of_input, of_weight) = with_float_type!(rows.dtype(), T => {
            let mut slopes = input.as_ref().map(|_| vec![T::default(); rows.numel()]);
            let of_weight = standardized_slopes::<T>(&of, slopes.as_deref_mut(), rounding);
            let as_rows = |slopes| Tensor::from_vec(slopes, rows.shape().clone(), rows.device());
            Ok((slopes.map(as_rows), of_weight))
        })?;
        let of_input = of_input.map(|slopes| layout.set_back(&slopes, self.input.shape()));
        let of_weight = (weight.as_ref().zip(of_weight)).map(|(weight, of)| weight.gradient(of));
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
