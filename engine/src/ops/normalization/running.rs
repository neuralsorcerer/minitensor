// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Running statistics: a mean and a variance to each channel, left by the
//! batches before. An evaluation takes them in place of its batch's own, and a
//! training step moves them towards those.

use super::operands::{Input, Named, Parameters, Recorded, Wanted, exchanged, in_float64};
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{
            Channel, Floats, Given, Output, given_values, given_weight_slope, running_update,
        },
        floats::{float_tensor, nearest_for, with_float_type},
        map::{par_map_indexed, par_out_chunks},
    },
    tensor::{DataType, Tensor},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// The running statistics a normalization is given, each where there is one:
/// tensors of a value to each channel.
pub(super) struct Buffers<'a> {
    pub(super) mean: Option<&'a mut Tensor>,
    pub(super) var: Option<&'a mut Tensor>,
}

impl Buffers<'_> {
    pub(super) fn named(&self) -> [Named<'_>; 2] {
        [
            ("running_mean", self.mean.as_deref()),
            ("running_var", self.var.as_deref()),
        ]
    }

    /// The mean and the variance, where both are given.
    pub(super) fn both(&self) -> Option<[&Tensor; 2]> {
        Some([self.mean.as_deref()?, self.var.as_deref()?])
    }

    /// Refuses a buffer that a training step of `op` is not to write into, as a
    /// pending backward pass still reads it. Asked before anything is computed,
    /// so that the refusal of one leaves the other as it was.
    pub(super) fn check_writable(&self, op: &str) -> Result<()> {
        (self.named().into_iter())
            .filter_map(|(_, buffer)| buffer)
            .try_for_each(|buffer| buffer.ensure_not_consumed_by_graph(op))
    }

    /// Moves the buffers there are to `(1 - momentum) old + momentum new`, from
    /// `rows`, a tensor of each channel's values in turn: `new` is their mean,
    /// and the mean over the `runs` equal runs they come in of each one's
    /// variance over its count less one. Each is the value nearest its exact
    /// one, of its buffer's dtype; see [`running_update`].
    ///
    /// A buffer is written in place, which an array it shares its memory with
    /// sees. One of integers holds no such average, and a tensor of `dtype`, in
    /// which the input is answered, replaces it. A batch of nothing says nothing,
    /// and leaves the buffers as they were: the NaN of a mean over no values
    /// stayed in them for good.
    pub(super) fn update(
        self,
        rows: &Tensor,
        runs: usize,
        momentum: f64,
        dtype: DataType,
    ) -> Result<()> {
        if rows.numel() == 0 {
            return Ok(());
        }
        let buffers = [self.mean, self.var];
        let dtypes = buffers.each_ref().map(|buffer| {
            let held = buffer.as_deref()?.dtype();
            Some(if held.is_float() { held } else { dtype })
        });
        // Of a buffer there is not, nothing is asked: it is rounded as the
        // other one is.
        let Some(either) = dtypes[0].or(dtypes[1]) else {
            return Ok(());
        };
        let nearest = dtypes.map(|dtype| nearest_for(dtype.unwrap_or(either)));
        let channels = rows.size(0)?;
        let old = |buffer: &Option<&mut Tensor>| match buffer {
            Some(buffer) => Ok(in_float64(buffer)?.values::<f64>()?.to_vec()),
            None => Ok(vec![0.0; channels]),
        };
        let (means, vars) = (old(&buffers[0])?, old(&buffers[1])?);
        let (values, count) = (Floats::of(rows)?, rows.numel() / channels);
        let moved = par_map_indexed(channels, &|c| {
            let values = values.span(c * count..(c + 1) * count);
            let old = [(means[c], nearest[0]), (vars[c], nearest[1])];
            running_update(&values, old, momentum, runs)
        });
        for (nth, (buffer, dtype)) in buffers.into_iter().zip(dtypes).enumerate() {
            let (Some(buffer), Some(dtype)) = (buffer, dtype) else {
                continue;
            };
            let values = moved.iter().map(|moved| moved[nth]).collect();
            let new = float_tensor(values, buffer.shape().clone(), (dtype, buffer.device()))?;
            if buffer.dtype() == dtype {
                buffer.copy_(&new)?;
            } else {
                *buffer = new;
            }
        }
        Ok(())
    }
}

/// Each value `x` of `input`, of `dims` samples, channels and positions, as
/// `w (x - mean) / sqrt(var + eps) + b`, with the mean, variance, weight and bias
/// of its channel: the value nearest its exact one, of the widest dtype among the
/// operands; see [`given_values`].
///
/// Formed in float64 as `(x - mean) * inv_std * w + b`, a float64 output was
/// up to 16 ulps out, and where the bias all but cancels the product, 7.6e15.
pub(super) fn evaluated(
    input: &Input<'_>,
    dims: [usize; 3],
    [mean, var]: [&Tensor; 2],
    parameters: Parameters<'_>,
    eps: f64,
) -> Result<Tensor> {
    let Parameters { weight, bias } = parameters;
    let dtype = input.dtype_beside(&[Some(mean), Some(var), weight, bias]);
    let numbers = |operand: &Tensor| Ok(in_float64(operand)?.values::<f64>()?.to_vec());
    let numbers_or = |operand: Option<&Tensor>, nothing: f64| {
        operand.map_or_else(|| Ok(vec![nothing; dims[1]]), numbers)
    };
    let (means, vars) = (numbers(mean)?, numbers(var)?);
    // No weight is a weight of one, and no bias one of negative zero, the two
    // that change nothing: a positive zero would turn a negative one positive.
    let (weights, biases) = (numbers_or(weight, 1.0)?, numbers_or(bias, -0.0)?);
    let channels: Vec<Channel> = (0..dims[1])
        .map(|c| Channel {
            mean: means[c],
            var: vars[c],
            eps,
            weight: weights[c],
            bias: biases[c],
        })
        .collect();
    let givens: Vec<Given> = channels.iter().copied().map(Given::new).collect();
    let output = given_tensor(&input.values, dims, &givens, dtype)?;
    let Some(operands) = Recorded::of(input, parameters) else {
        return Ok(output);
    };
    let node = EvaluatedBackward {
        // Only the weight's gradient reads it.
        input: operands.wanted[1].is_some().then(|| input.values.clone()),
        operands,
        dims,
        channels,
    };
    with_grad_fn(output.requires_grad_(true), Arc::new(node))
}

/// The least elements a task of an evaluation covers.
const TASK_ELEMENTS: usize = 1 << 15;

/// The most of a run an evaluation takes at a time: what float32s are read into,
/// where a float64 is made of them, stays in the nearest cache.
const PIECE: usize = 1 << 10;

/// Each of `values`, floats of `dims` samples, channels and positions, under its
/// channel's of `givens`: a tensor of `dtype`.
fn given_tensor(
    values: &Tensor,
    dims: [usize; 3],
    givens: &[Given],
    dtype: DataType,
) -> Result<Tensor> {
    let values = values.contiguous()?;
    let floats = Floats::of(&values)?;
    with_float_type!(dtype, T => {
        let mut out = vec![T::default(); values.numel()];
        if !out.is_empty() {
            given_layout::<T>(floats, dims, givens, &mut out);
        }
        Ok(Tensor::from_vec(out, values.shape().clone(), values.device()))
    })
}

/// [`given_tensor`] into `out`, in place: a row of one value a channel at a
/// time, or at most [`PIECE`] of a run of one channel's values.
///
/// A task is [`TASK_ELEMENTS`] whatever the runs are, so it takes whole ones, or
/// part of one that is longer: a run a task left a `[1, 3, 1024, 1024]` batch
/// three tasks for four threads. Every element is written on its own, so where
/// the runs are cut does not move an answer.
fn given_layout<T: Output>(
    x: Floats<'_>,
    [_, channels, positions]: [usize; 3],
    givens: &[Given],
    out: &mut [T],
) {
    if positions == 1 {
        let per_task = TASK_ELEMENTS.div_ceil(channels) * channels;
        par_out_chunks(out, per_task, &|first, chunk| {
            let mut room = Vec::new();
            for (k, row) in chunk.chunks_mut(channels).enumerate() {
                let at = first + k * channels;
                given_values(x.part(at..at + row.len()), givens, row, &mut room);
            }
        });
        return;
    }
    let per_task = if positions >= TASK_ELEMENTS {
        TASK_ELEMENTS
    } else {
        TASK_ELEMENTS.div_ceil(positions) * positions
    };
    par_out_chunks(out, per_task, &|first, chunk| {
        let mut room = Vec::new();
        // The channel is carried along rather than recovered for each run,
        // which with short ones was two divisions every few elements.
        let mut c = (first / positions) % channels;
        let mut run_end = (first / positions + 1) * positions;
        let (mut at, end) = (first, first + chunk.len());
        while at < end {
            let stop = run_end.min(end).min(at + PIECE);
            let given = std::slice::from_ref(&givens[c]);
            let cells = &mut chunk[at - first..stop - first];
            given_values(x.part(at..stop), given, cells, &mut room);
            at = stop;
            if at == run_end {
                run_end += positions;
                c = if c + 1 == channels { 0 } else { c + 1 };
            }
        }
    });
}

/// The gradient of [`evaluated`], to which its statistics are constants: the
/// input's, `w g / sqrt(var + eps)`, has no value of the input in it, the
/// weight's is `Σ g (x - mean) / sqrt(var + eps)` and the bias's `Σ g`. Each
/// element is rounded once and to its own operand's dtype.
struct EvaluatedBackward {
    operands: Recorded,
    /// The input, where the weight asks for a gradient.
    input: Option<Tensor>,
    /// The input's samples, channels and positions.
    dims: [usize; 3],
    channels: Vec<Channel>,
}

impl EvaluatedBackward {
    /// What a gradient is taken by that is itself a value of each channel,
    /// standardized and weighted, `of` what is changed of it.
    fn givens(&self, of: impl Fn(Channel) -> Channel) -> Vec<Given> {
        (self.channels.iter().copied())
            .map(|channel| Given::new(of(channel)))
            .collect()
    }

    /// The input's gradient under `grad`, of `dtype`.
    fn of_input(&self, grad: &Tensor, dtype: DataType) -> Result<Tensor> {
        let givens = self.givens(|channel| Channel {
            mean: 0.0,
            bias: -0.0,
            ..channel
        });
        given_tensor(grad, self.dims, &givens, dtype)
    }

    /// The gradient of the weight under `grad`, `input` being what the output
    /// was taken of.
    fn of_weight(&self, grad: &Tensor, input: &Tensor, weight: &Wanted) -> Result<Tensor> {
        let [samples, channels, positions] = self.dims;
        let givens = self.givens(|channel| Channel {
            weight: 1.0,
            bias: -0.0,
            ..channel
        });
        let (rows, grads) = (exchanged(input, self.dims)?, exchanged(grad, self.dims)?);
        let (x, g) = (Floats::of(&rows)?, Floats::of(&grads)?);
        let (count, nearest) = (samples * positions, weight.nearest());
        weight.gradient(par_map_indexed(channels, &|c| {
            let at = c * count..(c + 1) * count;
            given_weight_slope(&x.span(at.clone()), &g.span(at), &givens[c], nearest)
        }))
    }
}

impl GradientFunction for EvaluatedBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let grad = grad_output.detach();
        let [input, weight, bias] = &self.operands.wanted;
        if let Some(input) = input {
            let slopes = self.of_input(&grad, input.id.dtype())?;
            accumulate_grad(&mut gradients, input.id, slopes)?;
        }
        if let (Some(weight), Some(input)) = (weight, &self.input) {
            let slopes = self.of_weight(&grad, input, weight)?;
            accumulate_grad(&mut gradients, weight.id, slopes)?;
        }
        if let Some(bias) = bias {
            let [_, _, positions] = self.dims;
            accumulate_grad(&mut gradients, bias.id, bias.summed(&grad, positions)?)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.operands.ids
    }
}
