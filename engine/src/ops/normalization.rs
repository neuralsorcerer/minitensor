// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Normalizations: values less a mean and over a root of a mean square, then
//! times a weight and plus a bias.
//!
//! Each output is the value nearest its exact one, of the widest float dtype
//! among the operands it is formed from; so is each gradient, of its own
//! operand's dtype, and what a training step leaves in a running buffer, of the
//! buffer's. An operand of another dtype than the input's is read as it is,
//! except by [`layer_norm`] and [`rms_norm`], which refuse one. [`group_norm`]
//! and [`instance_norm`] take integers too, answered in float32 for an int32 and
//! in float64 for an int64.
//!
//! | module | what it holds |
//! |---|---|
//! | `operands` | the input, the parameters and their checks, and which of them ask for a gradient |
//! | `standardized` | rows of values standardized over themselves, and their gradient |
//! | `running` | running statistics: moved by a batch, and taken in place of its own |

mod operands;
mod running;
mod standardized;

use self::{
    operands::{Input, Parameters, exchanged},
    running::Buffers,
    standardized::{Layout, Rows},
};
use crate::error::{MinitensorError, Result};
use crate::ops::arithmetic::exact_sum::Standardization;
use crate::tensor::Tensor;

/// Refuse an `eps` that is negative or not finite.
///
/// `eps` is added to a variance before its square root, so a negative one
/// takes the root of a negative number wherever a feature varies less than it:
/// `LayerNorm(eps=-1)` answered NaN for every input of small spread. NaN or
/// infinity is never a stabilizer either. Zero is allowed; it asks for no
/// stabilization, and a constant row then divides by zero, as asked.
pub fn check_eps(op: &str, eps: f64) -> Result<()> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(MinitensorError::invalid_argument(format!(
            "{op} requires eps to be finite and non-negative, got {eps}"
        )))
    }
}

/// Refuse a running-statistics `momentum` outside `[0, 1]`.
///
/// The running estimate is `(1 - momentum) * running + momentum * batch`, an
/// average only while `momentum` is in `[0, 1]`: at 2 it doubles the batch's
/// share and subtracts the history, and the estimate diverges.
pub fn check_momentum(op: &str, momentum: f64) -> Result<()> {
    if (0.0..=1.0).contains(&momentum) {
        Ok(())
    } else {
        Err(MinitensorError::invalid_argument(format!(
            "{op} requires momentum to lie in [0, 1], got {momentum}"
        )))
    }
}

/// Batch normalization of a `[N, C, ...]` input: each channel standardized over
/// the batch and every position, or by running statistics, then times its
/// channel's weight and plus its bias.
///
/// * `running_mean`, `running_var` - a value to each channel, as `weight` and
///   `bias` hold, in any shape. In `training` each that is given is moved to
///   `(1 - momentum) old + momentum new` by the batch's own statistics, in
///   place; an evaluation given both normalizes by them instead of by those.
/// * `eps` - added to the variance under the root.
///
/// `running_var` is moved by the *unbiased* variance, although the
/// normalization itself takes the biased one: the divisor that makes a good
/// estimate of the population's variance is not the one that makes this batch
/// have a variance of one.
///
/// It was a chain of tensor operations -- a mean, a subtraction, a product, a
/// second mean, a sum with `eps`, a square root, a division, the weight and the
/// bias -- each rounding, allocating and walking a tensor the size of the
/// input, with the backward composed from all of theirs.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm(
    input: &Tensor,
    running_mean: Option<&mut Tensor>,
    running_var: Option<&mut Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> Result<Tensor> {
    check_eps("batch_norm", eps)?;
    check_momentum("batch_norm", momentum)?;
    let input = Input::of_floats("batch_norm", input)?;
    let dims = input.samples_channels_positions()?;
    let [_, channels, _] = dims;
    let parameters = Parameters { weight, bias };
    let buffers = Buffers {
        mean: running_mean,
        var: running_var,
    };
    input.check_per_channel(channels, parameters.named())?;
    input.check_per_channel(channels, buffers.named())?;
    if let (false, Some(statistics)) = (training, buffers.both()) {
        return running::evaluated(&input, dims, statistics, parameters, eps);
    }
    // One value per channel has no spread to normalize by: every output came
    // back exactly zero, whatever the input, and the running variance was
    // pulled toward zero, which inflates every later output in eval mode.
    if channels > 0 && input.values.numel() == channels {
        return Err(MinitensorError::invalid_argument(format!(
            "batch_norm needs more than one value per channel to compute batch \
             statistics, and this input of shape {:?} has one; use a larger \
             batch, or evaluation mode with running statistics",
            input.values.shape().dims()
        )));
    }
    let by = Standardization::about_mean(eps);
    let rows = Rows::of(&input, Layout::by_channel(dims), by)?;
    if !training {
        return rows.standardized(parameters);
    }
    buffers.check_writable(input.op)?;
    let output = rows.standardized(parameters)?;
    buffers.update(rows.values(), 1, momentum, input.dtype)?;
    Ok(output)
}

/// Layer normalization: the values along the last dimensions, which are to be
/// `normalized_shape`, standardized together, then times `weight` and plus
/// `bias`, each of that shape and of the input's dtype.
pub fn layer_norm(
    input: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    check_eps("layer_norm", eps)?;
    let input = Input::of_floats("layer_norm", input)?;
    let parameters = Parameters { weight, bias };
    let layout = trailing(&input, normalized_shape, parameters)?;
    Rows::of(&input, layout, Standardization::about_mean(eps))?.standardized(parameters)
}

/// Group normalization of a `[N, C, ...]` input: each sample's channels in
/// `groups` runs of `C / groups`, each run -- its channels at every position
/// -- standardized over itself, and then each value times its channel's
/// weight plus its bias. `weight` and `bias` hold a value to each channel, in
/// any shape. [`instance_norm`] is this with a group per channel.
///
/// It was `layer_norm` over each run and then the weight and bias as tensor
/// operations, the standardized value rounded before they were applied:
/// where the bias all but cancels the product, that rounding was what was
/// left, 1.2e9 ulps out in float32 and 3.7e17 in float64, and ordinary
/// outputs were up to 11 ulps out.
pub fn group_norm(
    input: &Tensor,
    groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    check_eps("group_norm", eps)?;
    let input = Input::of_numbers("group_norm", input)?;
    let dims = input.samples_channels_positions()?;
    let [_, channels, _] = dims;
    if groups == 0 {
        return Err(MinitensorError::invalid_argument(
            "group_norm requires at least one group, got 0",
        ));
    }
    if !channels.is_multiple_of(groups) {
        return Err(MinitensorError::invalid_argument(format!(
            "group_norm needs the channel count ({channels}) to divide by the number of \
             groups ({groups})"
        )));
    }
    let parameters = Parameters { weight, bias };
    input.check_per_channel(channels, parameters.named())?;
    let by = Standardization::about_mean(eps);
    Rows::of(&input, Layout::grouped(dims, groups), by)?.standardized(parameters)
}

/// Instance normalization of a `[N, C, ...]` input with an axis of positions or
/// more: each channel of each sample standardized over its positions, or by
/// running statistics, then times its channel's weight and plus its bias.
///
/// * `running_mean`, `running_var` - a value to each channel, as `weight` and
///   `bias` hold, in any shape. With `use_input_stats` each that is given is moved
///   in place to `(1 - momentum) old + momentum new`: `new` is the mean of the
///   channel's values, and the mean over the samples of each one's *unbiased*
///   variance. Without, both are needed, and the input is normalized by them.
/// * `eps` - added to the variance under the root.
#[allow(clippy::too_many_arguments)]
pub fn instance_norm(
    input: &Tensor,
    running_mean: Option<&mut Tensor>,
    running_var: Option<&mut Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    use_input_stats: bool,
    momentum: f64,
    eps: f64,
) -> Result<Tensor> {
    check_eps("instance_norm", eps)?;
    check_momentum("instance_norm", momentum)?;
    if input.ndim() < 3 {
        return Err(MinitensorError::invalid_argument(format!(
            "instance_norm expects a batch, a channel and at least one position axis, got {} \
             dimensions",
            input.ndim()
        )));
    }
    let input = Input::of_numbers("instance_norm", input)?;
    let dims = input.samples_channels_positions()?;
    let [samples, channels, positions] = dims;
    let parameters = Parameters { weight, bias };
    let buffers = Buffers {
        mean: running_mean,
        var: running_var,
    };
    input.check_per_channel(channels, parameters.named())?;
    input.check_per_channel(channels, buffers.named())?;
    if !use_input_stats {
        let Some(statistics) = buffers.both() else {
            return Err(MinitensorError::invalid_argument(
                "instance_norm without input statistics needs both running_mean and running_var",
            ));
        };
        return running::evaluated(&input, dims, statistics, parameters, eps);
    }
    // One position has no spread, and its unbiased variance is `0 / 0`: folded
    // into the buffer it was NaN for good.
    if buffers.var.is_some() && positions == 1 {
        return Err(MinitensorError::invalid_argument(format!(
            "instance_norm needs more than one position per channel to update running_var, \
             and this input of shape {:?} has one",
            input.values.shape().dims()
        )));
    }
    buffers.check_writable(input.op)?;
    let by = Standardization::about_mean(eps);
    let output = Rows::of(&input, Layout::grouped(dims, channels), by)?.standardized(parameters)?;
    let by_channel = exchanged(&input.values, dims)?;
    buffers.update(&by_channel, samples, momentum, input.dtype)?;
    Ok(output)
}

/// Root-mean-square normalization (RMSNorm): the values along the last
/// dimensions, which are to be `normalized_shape`, over the root of their mean
/// square, then times `weight`, of that shape and of the input's dtype.
///
/// RMSNorm (Zhang & Sennrich, 2019) drops LayerNorm's mean subtraction and bias:
///
/// ```text
/// rms_norm(x) = x / sqrt(mean(x², over normalized dims) + eps) * weight
/// ```
///
/// It is the normalization used by LLaMA, Mistral, Gemma, Qwen and most modern
/// large language models: cheaper than LayerNorm (no mean/variance, no re-
/// centering) while matching or improving training stability.
pub fn rms_norm(
    input: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    check_eps("rms_norm", eps)?;
    let input = Input::of_floats("rms_norm", input)?;
    let parameters = Parameters { weight, bias: None };
    let layout = trailing(&input, normalized_shape, parameters)?;
    Rows::of(&input, layout, Standardization::about_zero(eps))?.standardized(parameters)
}

/// How the layer and the RMS norm take an input: the values along its last
/// dimensions, which are to be `normalized_shape`, together. Its parameters are
/// of that shape too, and of the input's dtype.
fn trailing(
    input: &Input<'_>,
    normalized_shape: &[usize],
    parameters: Parameters<'_>,
) -> Result<Layout> {
    let (op, dims) = (input.op, input.values.shape().dims());
    if normalized_shape.is_empty() {
        return Err(MinitensorError::invalid_argument(format!(
            "{op} requires normalized_shape to contain at least one dimension"
        )));
    }
    let Some(leading) = dims.len().checked_sub(normalized_shape.len()) else {
        return Err(MinitensorError::invalid_argument(format!(
            "{op} takes a normalized_shape of at most the input's {} dimensions, got {}",
            dims.len(),
            normalized_shape.len()
        )));
    };
    if dims[leading..] != *normalized_shape {
        return Err(MinitensorError::shape_mismatch_with_context(
            normalized_shape.to_vec(),
            dims[leading..].to_vec(),
            format!("the last dimensions of the input of {op}, which are to be normalized_shape"),
        ));
    }
    input.check_alike(normalized_shape, parameters.named())?;
    Ok(Layout::trailing(normalized_shape.iter().product()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd;
    use crate::tensor::DataType::{Float32, Float64, Int32};
    use crate::test_support::tensor_of;

    /// Two samples of two channels at two positions: over both samples the
    /// channels' means are 4 and 14 and their variances 5.
    fn batch() -> Vec<f32> {
        vec![1.0, 3.0, 17.0, 11.0, 5.0, 7.0, 13.0, 15.0]
    }

    /// An operand of another dtype than the input's widens the output where it
    /// is the wider, and each gradient has its own operand's dtype and shape.
    #[test]
    fn each_operand_keeps_its_own_dtype() {
        let input = tensor_of(batch(), vec![2, 2, 2], true);
        let weight = tensor_of(vec![2.0f64, 0.5], vec![2], true);
        let bias = tensor_of(vec![1.0f32, -1.0], vec![2], true);
        let (weights, biases) = (Some(&weight), Some(&bias));
        let trained = batch_norm(&input, None, None, weights, biases, true, 0.5, 4.0).unwrap();
        // `(x - m) / sqrt(5 + 4)`, twice and halved, plus one and less one.
        let (a, b) = (
            [-1.0, 1.0 / 3.0, 5.0 / 3.0, 3.0],
            [-0.5, -1.5, -7.0 / 6.0, -5.0 / 6.0],
        );
        assert_eq!(
            trained.values::<f64>().unwrap(),
            [a[0], a[1], b[0], b[1], a[2], a[3], b[2], b[3]]
        );
        let mut mean = tensor_of(vec![4.0f32, 14.0], vec![2], false);
        let mut var = tensor_of(vec![4.0f32, 16.0], vec![2], false);
        let (means, vars) = (Some(&mut mean), Some(&mut var));
        let given = batch_norm(&input, means, vars, weights, biases, false, 0.5, 0.0).unwrap();
        assert_eq!(
            given.values::<f64>().unwrap(),
            [-2.0, 0.0, -0.625, -1.375, 2.0, 4.0, -1.125, -0.875]
        );
        // Of two values, each stands a standard deviation from the mean.
        let grouped = group_norm(&input, 2, weights, biases, 0.0).unwrap();
        assert_eq!(
            grouped.values::<f64>().unwrap(),
            [-1.0, 3.0, -0.5, -1.5, -1.0, 3.0, -1.5, -0.5]
        );
        for (nth, output) in [trained, given, grouped].into_iter().enumerate() {
            let grads = autograd::backward_collect(&output.sum(None, false).unwrap(), None);
            let grads = grads.unwrap();
            for (operand, dtype) in [(&input, Float32), (&weight, Float64), (&bias, Float32)] {
                let grad = &grads[&operand.id()];
                assert_eq!((grad.dtype(), grad.shape()), (dtype, operand.shape()));
            }
            // The passes' gradients add up on the operands.
            let sums = [4.0 * (nth + 1) as f32; 2];
            assert_eq!(grads[&bias.id()].values::<f32>().unwrap(), sums);
        }
    }

    /// A buffer is moved in its own dtype, alone or beside the other, and an
    /// integer one in the input's; a batch of nothing moves none.
    #[test]
    fn each_buffer_is_moved_in_its_own_dtype() {
        let input = tensor_of(batch(), vec![2, 2, 2], false);
        let mut mean = tensor_of(vec![0.0f64, 2.0], vec![2], false);
        let mut var = tensor_of(vec![0i32, 4], vec![2], false);
        let step = |input: &Tensor, mean: Option<&mut Tensor>, var: Option<&mut Tensor>| {
            batch_norm(input, mean, var, None, None, true, 0.75, 1e-5).unwrap()
        };
        assert_eq!(
            step(&input, Some(&mut mean), Some(&mut var)).dtype(),
            Float32
        );
        assert_eq!(mean.values::<f64>().unwrap(), [3.0, 11.0]);
        // Of squares over three rather than four.
        assert_eq!(var.values::<f32>().unwrap(), [5.0, 6.0]);
        step(&input, Some(&mut mean), None);
        assert_eq!(mean.values::<f64>().unwrap(), [3.75, 13.25]);
        let empty = tensor_of(Vec::<f32>::new(), vec![0, 2, 2], false);
        step(&empty, Some(&mut mean), Some(&mut var));
        assert_eq!(mean.values::<f64>().unwrap(), [3.75, 13.25]);
        assert_eq!(var.values::<f32>().unwrap(), [5.0, 6.0]);

        // By each sample's positions the variances are twice 2, and 18 and 2.
        let mut var = tensor_of(vec![1i32, 2], vec![2, 1], false);
        assert_eq!(var.dtype(), Int32);
        instance_norm(&input, None, Some(&mut var), None, None, true, 0.5, 1e-5).unwrap();
        assert_eq!(var.values::<f32>().unwrap(), [1.5, 6.0]);
        assert_eq!(var.shape().dims(), [2, 1]);
    }

    /// Operands without a value: a weight that met none has a gradient of
    /// nothing, in its own shape.
    #[test]
    fn a_batch_of_nothing_has_gradients_of_nothing() {
        for (shape, groups) in [(vec![0, 2, 3], 1), (vec![3, 2, 0], 2)] {
            let input = tensor_of(Vec::<f32>::new(), shape, true);
            let weight = tensor_of(vec![1.5f64, 2.5], vec![2, 1], true);
            let bias = tensor_of(vec![1.5f32, 2.5], vec![1, 2], true);
            let output = group_norm(&input, groups, Some(&weight), Some(&bias), 1e-5).unwrap();
            assert_eq!((output.dtype(), output.shape()), (Float64, input.shape()));
            let grads = autograd::backward_collect(&output.sum(None, false).unwrap(), None);
            let grads = grads.unwrap();
            assert_eq!(grads[&weight.id()].values::<f64>().unwrap(), [0.0, 0.0]);
            assert_eq!(grads[&weight.id()].shape(), weight.shape());
            assert_eq!(grads[&bias.id()].values::<f32>().unwrap(), [0.0, 0.0]);
            assert_eq!(grads[&bias.id()].shape(), bias.shape());
            assert_eq!(grads[&input.id()].shape(), input.shape());
        }
    }

    #[test]
    fn test_layer_norm_forward_zero_mean_unit_var() {
        let input = tensor_of(vec![1.0f32, 2.0, 3.0, -1.0, 0.0, 4.0], vec![2, 3], false);
        let result = layer_norm(&input, &[3], None, None, 1e-5).unwrap();
        let data = result.data().as_f32_slice().unwrap();

        for row in 0..2 {
            let start = row * 3;
            let slice = &data[start..start + 3];
            let mean: f32 = slice.iter().sum::<f32>() / 3.0;
            assert!(mean.abs() < 1e-5);
            let var: f32 = slice
                .iter()
                .map(|v| {
                    let diff = *v - mean;
                    diff * diff
                })
                .sum::<f32>()
                / 3.0;
            assert!((var - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_layer_norm_backward_matches_manual_gradients() {
        let input_vals = vec![1.2f32, -0.5, 2.0, 0.7, -1.3, 0.25];
        let weight_vals = vec![1.5f32, 0.75, -0.25];
        let bias_vals = vec![0.1f32, -0.2, 0.05];

        let input = tensor_of(input_vals.clone(), vec![2, 3], true);
        let weight = tensor_of(weight_vals.clone(), vec![3], true);
        let bias = tensor_of(bias_vals.clone(), vec![3], true);

        let result = layer_norm(&input, &[3], Some(&weight), Some(&bias), 1e-5).unwrap();
        let ones = Tensor::ones(
            result.shape().clone(),
            result.dtype(),
            result.device(),
            false,
        );
        let grads = autograd::backward_collect(&result, Some(ones)).unwrap();

        let grad_input = grads.get(&input.id()).unwrap();
        let grad_weight = grads.get(&weight.id()).unwrap();
        let grad_bias = grads.get(&bias.id()).unwrap();

        let mut expected_input_grad = vec![0.0f32; input_vals.len()];
        let mut expected_weight_grad = vec![0.0f32; weight_vals.len()];
        let mut expected_bias_grad = vec![0.0f32; bias_vals.len()];
        let eps = 1e-5f32;
        let m = 3.0f32;

        for row in 0..2 {
            let start = row * 3;
            let x = &input_vals[start..start + 3];
            let mean = x.iter().sum::<f32>() / m;
            let centered: Vec<f32> = x.iter().map(|v| *v - mean).collect();
            let var = centered.iter().map(|v| v * v).sum::<f32>() / m;
            let inv_std = 1.0 / (var + eps).sqrt();
            let normalized: Vec<f32> = centered.iter().map(|v| v * inv_std).collect();

            let grad_output = [1.0f32; 3];
            let grad_output_hat: Vec<f32> = grad_output
                .iter()
                .zip(weight_vals.iter())
                .map(|(g, w)| g * *w)
                .collect();

            let sum_grad = grad_output_hat.iter().sum::<f32>();
            let sum_grad_norm = grad_output_hat
                .iter()
                .zip(normalized.iter())
                .map(|(g, n)| g * n)
                .sum::<f32>();

            for i in 0..3 {
                let numerator = grad_output_hat[i] * m - sum_grad - normalized[i] * sum_grad_norm;
                expected_input_grad[start + i] += numerator * inv_std / m;
                expected_weight_grad[i] += grad_output[i] * normalized[i];
                expected_bias_grad[i] += grad_output[i];
            }
        }

        let input_grad_vals = grad_input.data().as_f32_slice().unwrap();
        let weight_grad_vals = grad_weight.data().as_f32_slice().unwrap();
        let bias_grad_vals = grad_bias.data().as_f32_slice().unwrap();

        for (actual, expected) in input_grad_vals.iter().zip(expected_input_grad.iter()) {
            assert!((actual - expected).abs() < 1e-5);
        }

        for (actual, expected) in weight_grad_vals.iter().zip(expected_weight_grad.iter()) {
            assert!((actual - expected).abs() < 1e-5);
        }

        for (actual, expected) in bias_grad_vals.iter().zip(expected_bias_grad.iter()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}
