// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Running statistics: a mean and a variance to each channel, left by the
//! batches before. An evaluation takes them in place of its batch's own, and a
//! training step moves them towards those.

use super::operands::{
    Recorded, Wanted, exchanged, in_float64, samples_channels_positions, widest,
};
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, with_grad_fn},
    error::Result,
    ops::{
        arithmetic::exact_sum::{
            Element, Floats, Given, Output, given_values, given_weight_slope, running_update,
        },
        floats::{float_tensor, nearest_for, with_float_type},
        map::{par_map_indexed, par_out_chunks},
        util::{decide_halfway, narrowed_values},
    },
    tensor::{DataType, Tensor},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Moves the buffers there are of each channel's mean and variance to
/// `(1 - m) old + m new`, from `rows`, each channel's values in turn: `new` is
/// their mean, and the mean over the `runs` equal runs they come in of each
/// one's variance over its count less one. Each is the value nearest its exact
/// one, of its buffer's dtype; see [`running_update`].
///
/// An integer buffer, which holds no such average, takes the dtype of the
/// rows. A batch of nothing says nothing, and leaves the buffers as they were:
/// the NaN of a mean over no values stayed in them for good.
pub(super) fn update(
    rows: &Tensor,
    channels: usize,
    buffers: [Option<&mut Tensor>; 2],
    momentum: f64,
    runs: usize,
) -> Result<()> {
    if rows.numel() == 0 {
        return Ok(());
    }
    let left_in = |buffer: &Tensor| match buffer.dtype() {
        float @ (DataType::Float32 | DataType::Float64) => float,
        DataType::Int32 | DataType::Int64 | DataType::Bool => rows.dtype(),
    };
    let dtypes = buffers
        .each_ref()
        .map(|buffer| buffer.as_deref().map(left_in));
    // Of a buffer there is not, nothing is asked: it is rounded as the other
    // one is.
    let Some(either) = dtypes[0].or(dtypes[1]) else {
        return Ok(());
    };
    let nearest = dtypes.map(|dtype| nearest_for(dtype.unwrap_or(either)));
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
    for (nth, buffer) in buffers.into_iter().enumerate() {
        if let (Some(buffer), Some(dtype)) = (buffer, dtypes[nth]) {
            let values = moved.iter().map(|moved| moved[nth]).collect();
            *buffer = float_tensor(values, buffer.shape().clone(), (dtype, buffer.device()))?;
        }
    }
    Ok(())
}

/// Each value `x` of `input` as `w (x - mean) / sqrt(var + eps) + b`, with the
/// mean, variance, weight and bias of its channel: the value nearest its exact
/// one, of the widest dtype among the operands; see [`given_values`].
///
/// Formed in float64 as `(x - mean) * inv_std * w + b`, a float64 output was
/// up to 16 ulps out, and where the bias all but cancels the product, 7.6e15.
pub(super) fn evaluated(
    input: &Tensor,
    [mean, var]: [&Tensor; 2],
    [weight, bias]: [Option<&Tensor>; 2],
    eps: f64,
) -> Result<Tensor> {
    let dtype = widest(&[Some(input), Some(mean), Some(var), weight, bias]);
    let dims = samples_channels_positions(input);
    let numbers = |operand: &Tensor| Ok(in_float64(operand)?.values::<f64>()?.to_vec());
    let numbers_or = |operand: Option<&Tensor>, nothing: f64| {
        operand.map_or_else(|| Ok(vec![nothing; dims[1]]), numbers)
    };
    // No weight is a weight of one, and no bias one of negative zero, the two
    // that change nothing: a positive zero would turn a negative one positive.
    let (shift, channels) = (
        numbers_or(bias, -0.0)?,
        Channels {
            mean: numbers(mean)?,
            var: numbers(var)?,
            weight: numbers_or(weight, 1.0)?,
            eps,
        },
    );
    let givens = channels.givens(|c| (channels.mean[c], channels.weight[c], shift[c]));
    let output = given_tensor(&input.detach().astype(dtype)?, dims, &givens)?;
    let Some(operands) = Recorded::of([Some(input), weight, bias]) else {
        return Ok(output);
    };
    let node = EvaluatedBackward {
        // Only the weight's gradient reads it.
        input: operands.wanted[1].is_some().then(|| input.detach()),
        operands,
        dims,
        channels,
    };
    with_grad_fn(output.requires_grad_(true), Arc::new(node))
}

/// What an evaluation takes from each channel, in float64.
struct Channels {
    mean: Vec<f64>,
    var: Vec<f64>,
    weight: Vec<f64>,
    eps: f64,
}

impl Channels {
    /// Every channel's map of a value `x` to `w (x - m) / sqrt(var + eps) + b`,
    /// with the `m`, `w` and `b` that `of` gives for it.
    fn givens(&self, of: impl Fn(usize) -> (f64, f64, f64)) -> Vec<Given> {
        let given = |(c, &var): (usize, &f64)| {
            let (mean, weight, bias) = of(c);
            Given::new(mean, var, self.eps, (weight, bias))
        };
        self.var.iter().enumerate().map(given).collect()
    }
}

/// The least elements a task of an evaluation covers.
const TASK_ELEMENTS: usize = 1 << 15;

/// Each of `values`, a float tensor of samples, channels and positions, under
/// its channel's of `givens`: a tensor of its dtype.
fn given_tensor(values: &Tensor, dims: [usize; 3], givens: &[Given]) -> Result<Tensor> {
    let values = values.contiguous()?;
    with_float_type!(values.dtype(), T => {
        let mut out = vec![T::default(); values.numel()];
        if !out.is_empty() {
            given_layout::<T>(values.values()?, dims, givens, &mut out);
        }
        Ok(Tensor::from_vec(out, values.shape().clone(), values.device()))
    })
}

/// [`given_tensor`] into `out`, in place: a row of one value a channel at a
/// time, or a run of one channel's values.
///
/// A task is [`TASK_ELEMENTS`] whatever the runs are, so it takes whole ones, or
/// part of one that is longer: a run a task left a `[1, 3, 1024, 1024]` batch
/// three tasks for four threads. Every element is written on its own, so where
/// the runs are cut does not move an answer.
fn given_layout<T: Element + Output>(
    x: &[T],
    [_, channels, positions]: [usize; 3],
    givens: &[Given],
    out: &mut [T],
) {
    if positions == 1 {
        let per_task = TASK_ELEMENTS.div_ceil(channels) * channels;
        par_out_chunks(out, per_task, &|first, chunk| {
            for (k, row) in chunk.chunks_mut(channels).enumerate() {
                let at = first + k * channels;
                given_values(&x[at..at + row.len()], givens, row);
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
        // The channel is carried along rather than recovered for each run,
        // which with short ones was two divisions every few elements.
        let mut c = (first / positions) % channels;
        let mut run_end = (first / positions + 1) * positions;
        let (mut at, end) = (first, first + chunk.len());
        while at < end {
            let stop = run_end.min(end);
            let given = std::slice::from_ref(&givens[c]);
            given_values(&x[at..stop], given, &mut chunk[at - first..stop - first]);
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
    channels: Channels,
}

impl EvaluatedBackward {
    /// The input's gradient under `grad`, of `dtype`.
    fn of_input(&self, grad: &Tensor, dtype: DataType) -> Result<Tensor> {
        let givens = (self.channels).givens(|c| (0.0, self.channels.weight[c], -0.0));
        let slopes = given_tensor(grad, self.dims, &givens)?;
        if slopes.dtype() == dtype {
            return Ok(slopes);
        }
        // A float32 input beside a wider operand, under a gradient as wide.
        let grad = grad.contiguous()?;
        let (wide, g) = (slopes.values::<f64>()?, grad.values::<f64>()?);
        let (mut narrow, halfway) = narrowed_values(wide);
        if halfway {
            let [_, channels, positions] = self.dims;
            let given = |place: usize| &givens[place / positions % channels];
            decide_halfway(&mut narrow, wide, &|place| {
                given(place).exact::<f32>(g[place])
            });
        }
        Ok(Tensor::from_vec(
            narrow,
            slopes.shape().clone(),
            slopes.device(),
        ))
    }

    /// The gradient of the weight under `grad`, `input` being what the output
    /// was taken of.
    fn of_weight(&self, grad: &Tensor, input: &Tensor, weight: &Wanted) -> Result<Tensor> {
        let [samples, channels, positions] = self.dims;
        let givens = (self.channels).givens(|c| (self.channels.mean[c], 1.0, -0.0));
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
