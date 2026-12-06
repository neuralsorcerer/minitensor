// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::Layer;
use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::{Element, Output},
    random,
    tensor::{Tensor, TensorData},
};
use rand::RngExt;
use std::sync::Arc;

/// Which of `count` mask entries to keep, each with probability `keep`:
/// one `u64` drawn for each entry, kept below `keep · 2^64` -- the draws
/// `Bernoulli::new(keep)` and its `sample` make -- a block of draws at a
/// time, and the choices made apart from them, where they vectorize: in one
/// loop with the draw a coin flip compiled to a branch however it was
/// written, mispredicting about every other entry.
fn keep_mask(count: usize, keep: f64) -> Vec<bool> {
    if keep >= 1.0 {
        return vec![true; count];
    }
    if keep <= 0.0 {
        return vec![false; count];
    }
    let threshold = (keep * 2f64.powi(64)) as u64;
    let mut mask = vec![false; count];
    let mut draws = [0u64; 64];
    random::with_rng(|rng| {
        for block in mask.chunks_mut(draws.len()) {
            let draws = &mut draws[..block.len()];
            for draw in draws.iter_mut() {
                *draw = rng.random::<u64>();
            }
            for (kept, &draw) in block.iter_mut().zip(draws.iter()) {
                *kept = draw < threshold;
            }
        }
    });
    mask
}

/// What a kept value is divided by, `1 - p`, exactly, and its reciprocal.
#[derive(Clone, Copy)]
struct Keep {
    /// `1 - p` as a two-sum's pair, which holds it exactly.
    divisor: (f64, f64),
    /// `1 / (1 - p)` as a pair within `2^-103` of the exact one, relative to
    /// it.
    reciprocal: (f64, f64),
}

impl Keep {
    fn of(p: f64) -> Self {
        let divisor = crate::ops::arithmetic::rounded_once::two_sum(1.0, -p);
        let first = 1.0 / divisor.0;
        // `1 - first · d` with `d = 1 - p` exactly: the first part's
        // remainder is exact, a quotient rounded to nearest, and the second's
        // product rounds once, some `2^-105` of it. With that `r`,
        // `1 / d = first / (1 - r)`, and `first (1 + r)` falls short of it by
        // `first r²`, under `2^-104` of it.
        let rest = first.mul_add(-divisor.0, 1.0) - first * divisor.1;
        Self {
            divisor,
            reciprocal: (first, first * rest),
        }
    }
}

/// `x / (1 - p)` as the value of `T` nearest it, from the reciprocal's pair
/// where its bound settles it, and whether it did: a zero, an infinity and
/// NaN are themselves, and a magnitude so small or so large that the
/// product's error may leave float64's range is left to the whole numbers.
#[inline(always)]
fn kept_lane<T: Output, const FMA: bool>(x: f64, keep: &Keep) -> (T, bool) {
    use crate::ops::arithmetic::extended::error_of;
    let (high, low) = keep.reciprocal;
    let head = x * high;
    let tail = error_of::<FMA>(x, high, head) + x * low;
    let (value, rest) = crate::ops::arithmetic::rounded_once::two_sum(head, tail);
    // The reciprocal's error and the tail's two roundings, a few `2^-106`
    // of the quotient in all.
    let (rounded, clear) = T::settle_lanes(value, rest, value.abs() * 2f64.powi(-100));
    let ordinary = (x.abs() >= 2f64.powi(-960)) & (value.abs() <= 2f64.powi(990));
    let special = (x == 0.0) | !x.is_finite();
    let rounded = if special { T::narrow(x) } else { rounded };
    (rounded, special | (clear & ordinary))
}

/// Each of `values` where `mask` keeps it over `1 - p`, the value nearest
/// the exact quotient, and where it drops it times zero, into `out`.
#[inline(always)]
fn kept_block<T: Element + Output, const FMA: bool>(
    values: &[T],
    mask: &[bool],
    keep: &Keep,
    out: &mut [T],
) {
    use crate::ops::arithmetic::exact_sum::{Product, ratio_of_products_once};
    let mut open = false;
    for ((slot, &value), &kept) in out.iter_mut().zip(values).zip(mask) {
        let x = value.wide();
        let (quotient, clear) = kept_lane::<T, FMA>(x, keep);
        *slot = if kept { quotient } else { T::narrow(x * 0.0) };
        open |= kept & !clear;
    }
    if !open {
        return;
    }
    let one = (1.0, 0.0);
    let divisor = [Product::new([keep.divisor, one, one], false)];
    for ((slot, &value), &kept) in out.iter_mut().zip(values).zip(mask) {
        let x = value.wide();
        if kept && !kept_lane::<T, FMA>(x, keep).1 {
            *slot =
                ratio_of_products_once::<T>(&[Product::new([(x, 0.0), one, one], false)], &divisor);
        }
    }
}

/// [`kept_block`] over every value, a block to a task, in the widest build
/// the CPU runs.
fn kept_values<T: Element + Output>(values: &[T], mask: &[bool], keep: &Keep) -> Vec<T> {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn fused<T: Element + Output>(values: &[T], mask: &[bool], keep: &Keep, out: &mut [T]) {
        kept_block::<T, true>(values, mask, keep, out);
    }
    let mut out = vec![T::narrow(0.0); values.len()];
    crate::ops::map::par_out_chunks(&mut out, 1 << 14, &|start, block| {
        let span = start..start + block.len();
        let (values, mask) = (&values[span.clone()], &mask[span]);
        #[cfg(target_arch = "x86_64")]
        if crate::ops::simd::simd_capabilities().avx2_fma {
            // SAFETY: avx2 and fma were detected on this CPU.
            return unsafe { fused(values, mask, keep, block) };
        }
        kept_block::<T, { cfg!(target_arch = "aarch64") }>(values, mask, keep, block);
    });
    out
}

/// `tensor`, contiguous and float32 or float64, kept or dropped by `mask`
/// and divided by `1 - p` where kept.
fn kept_data(tensor: &Tensor, mask: &[bool], keep: &Keep) -> Result<TensorData> {
    let tensor = tensor.contiguous()?;
    let device = tensor.device();
    if let Some(values) = tensor.data().as_f32_slice() {
        return Ok(TensorData::from_vec_f32(
            kept_values(values, mask, keep),
            device,
        ));
    }
    if let Some(values) = tensor.data().as_f64_slice() {
        return Ok(TensorData::from_vec_f64(
            kept_values(values, mask, keep),
            device,
        ));
    }
    Err(MinitensorError::invalid_argument(
        "Dropout only supports floating point tensors".to_string(),
    ))
}

/// `input` with the elements `mask` drops times zero and the rest divided by
/// `1 - p`, each the float nearest the exact quotient -- not times `1 / (1 -
/// p)`, which rounds that reciprocal and then the product, and for float32
/// rounded `1 - p` to float32 first. `mask` holds one entry for each run of
/// `run` elements; the gradient is the incoming one divided and dropped
/// alike.
fn dropped(input: &Tensor, p: f64, mask: Vec<bool>, run: usize) -> Result<Tensor> {
    let mask: Vec<bool> = if run == 1 {
        mask
    } else {
        mask.into_iter()
            .flat_map(|kept| std::iter::repeat_n(kept, run))
            .collect()
    };
    let keep = Keep::of(p);
    let data = kept_data(input, &mask, &keep)?;
    let output = Tensor::new(
        Arc::new(data),
        input.shape().clone(),
        input.dtype(),
        input.device(),
        false,
    );
    if !(input.requires_grad() && crate::autograd::is_grad_enabled()) {
        return Ok(output);
    }
    let grad_fn = Arc::new(DropoutBackward {
        mask,
        keep,
        input_ids: [input.id()],
    });
    crate::autograd::with_grad_fn(output.requires_grad_(true), grad_fn)
}

/// [`dropped`]'s gradient: the incoming one kept or dropped by the same
/// mask, divided by `1 - p` where kept and rounded once.
struct DropoutBackward {
    mask: Vec<bool>,
    keep: Keep,
    input_ids: [crate::autograd::TensorId; 1],
}

impl crate::autograd::GradientFunction for DropoutBackward {
    fn backward(
        &self,
        grad_output: &Tensor,
    ) -> Result<rustc_hash::FxHashMap<crate::autograd::TensorId, Tensor>> {
        let data = kept_data(grad_output, &self.mask, &self.keep)?;
        let gradient = Tensor::new(
            Arc::new(data),
            grad_output.shape().clone(),
            grad_output.dtype(),
            grad_output.device(),
            false,
        );
        let mut gradients = rustc_hash::FxHashMap::default();
        gradients.insert(self.input_ids[0], gradient);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[crate::autograd::TensorId] {
        &self.input_ids
    }
}

/// Dropout layer for regularization
///
/// During training, randomly zeroes some of the elements of the input tensor
/// with probability p using samples from a Bernoulli distribution. Each channel
/// will be zeroed out independently on every forward call.
///
/// This has proven to be an effective technique for regularization and preventing
/// the co-adaptation of neurons as described in the paper "Improving neural networks
/// by preventing co-adaptation of feature detectors".
#[derive(Clone)]
pub struct Dropout {
    p: f64,
    training: bool,
}

impl Dropout {
    /// Create a new Dropout layer
    ///
    /// # Arguments
    /// * `p` - Probability of an element to be zeroed. Default: 0.5
    pub fn new(p: Option<f64>) -> Result<Self> {
        let p = p.unwrap_or(0.5);

        if !(0.0..=1.0).contains(&p) {
            return Err(MinitensorError::invalid_argument(format!(
                "Dropout probability must be between 0 and 1, got {}",
                p
            )));
        }

        Ok(Self { p, training: true })
    }

    /// Get the dropout probability
    pub fn p(&self) -> f64 {
        self.p
    }

    /// Check if in training mode
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Set training mode
    pub fn train(&mut self) {
        self.training = true;
    }

    /// Set evaluation mode
    pub fn eval(&mut self) {
        self.training = false;
    }
}

impl Layer for Dropout {
    crate::nn::layer::cloneable_layer!();

    fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        if !self.training || self.p == 0.0 {
            // During evaluation or when p=0, return input unchanged
            return Ok(input.clone());
        }

        // `p = 1` drops everything through the same mask as any other `p`,
        // which is all zeros there. A fresh tensor of zeros instead claimed
        // `requires_grad` with nothing behind it: backward stopped at it, and
        // the input was left with no gradient rather than a zero one.
        let mask = keep_mask(input.numel(), 1.0 - self.p);
        dropped(input, self.p, mask, 1)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![] // No learnable parameters
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![] // No learnable parameters
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }
}

/// 2D Dropout layer
///
/// Randomly zero out entire channels (a channel is a 2D feature map,
/// e.g., the j-th channel of the i-th sample in the batched input is a 2D tensor).
/// Each channel will be zeroed out independently on every forward call with
/// probability p using samples from a Bernoulli distribution.
#[derive(Clone)]
pub struct Dropout2d {
    p: f64,
    training: bool,
}

impl Dropout2d {
    /// Create a new Dropout2d layer
    ///
    /// # Arguments
    /// * `p` - Probability of a channel to be zeroed. Default: 0.5
    pub fn new(p: Option<f64>) -> Result<Self> {
        let p = p.unwrap_or(0.5);

        if !(0.0..=1.0).contains(&p) {
            return Err(MinitensorError::invalid_argument(format!(
                "Dropout probability must be between 0 and 1, got {}",
                p
            )));
        }

        Ok(Self { p, training: true })
    }

    /// Get the dropout probability
    pub fn p(&self) -> f64 {
        self.p
    }

    /// Check if in training mode
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Set training mode
    pub fn train(&mut self) {
        self.training = true;
    }

    /// Set evaluation mode
    pub fn eval(&mut self) {
        self.training = false;
    }
}

impl Layer for Dropout2d {
    crate::nn::layer::cloneable_layer!();

    fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        // Validate input dimensions - expect 4D tensor [N, C, H, W]
        if input.ndim() != 4 {
            return Err(MinitensorError::invalid_operation(
                "Dropout2d expects 4D input tensor with shape [batch_size, channels, height, width]",
            ));
        }

        if !self.training || self.p == 0.0 {
            // During evaluation or when p=0, return input unchanged
            return Ok(input.clone());
        }

        // `p = 1` drops everything through the same mask as any other `p`,
        // which is all zeros there. A fresh tensor of zeros instead claimed
        // `requires_grad` with nothing behind it: backward stopped at it, and
        // the input was left with no gradient rather than a zero one.
        // One entry for each channel of each sample, kept or dropped with
        // all of its positions.
        let channels = input.size(0)? * input.size(1)?;
        let mask = keep_mask(channels, 1.0 - self.p);
        dropped(input, self.p, mask, input.size(2)? * input.size(3)?)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![] // No learnable parameters
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![] // No learnable parameters
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::tensor::{DataType, Shape};

    #[test]
    fn test_dropout_creation() {
        let dropout = Dropout::new(Some(0.3)).unwrap();
        assert_eq!(dropout.p(), 0.3);
        assert!(dropout.is_training());
        assert_eq!(dropout.parameters().len(), 0);

        let dropout_default = Dropout::new(None).unwrap();
        assert_eq!(dropout_default.p(), 0.5);
    }

    #[test]
    fn test_dropout_invalid_probability() {
        let result = Dropout::new(Some(-0.1));
        assert!(result.is_err());

        let result = Dropout::new(Some(1.5));
        assert!(result.is_err());
    }

    #[test]
    fn test_dropout_training_mode() {
        let mut dropout = Dropout::new(Some(0.5)).unwrap();

        assert!(dropout.is_training());

        dropout.eval();
        assert!(!dropout.is_training());

        dropout.train();
        assert!(dropout.is_training());
    }

    #[test]
    fn test_dropout_forward() {
        let mut dropout = Dropout::new(Some(0.5)).unwrap();
        let input = Tensor::ones(
            Shape::new(vec![2, 3, 4]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        // Test training mode
        dropout.train();
        let output_train = dropout.forward(&input).unwrap();
        assert_eq!(output_train.shape(), input.shape());

        // Test evaluation mode
        dropout.eval();
        let output_eval = dropout.forward(&input).unwrap();
        assert_eq!(output_eval.shape(), input.shape());
    }

    #[test]
    fn test_dropout_edge_cases() {
        let input = Tensor::ones(
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        // Test p=0 (no dropout)
        let mut dropout_zero = Dropout::new(Some(0.0)).unwrap();
        dropout_zero.train();
        let output = dropout_zero.forward(&input).unwrap();
        assert_eq!(output.shape(), input.shape());
        let in_data = input.data().as_f32_slice().unwrap();
        let out_data = output.data().as_f32_slice().unwrap();
        assert_eq!(in_data, out_data);

        // Test p=1 (complete dropout)
        let mut dropout_one = Dropout::new(Some(1.0)).unwrap();
        dropout_one.train();
        let output = dropout_one.forward(&input).unwrap();
        assert_eq!(output.shape(), input.shape());
        let out_data = output.data().as_f32_slice().unwrap();
        assert!(out_data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn full_dropout_hands_back_a_zero_gradient() {
        // p = 1 used to return a fresh zeros tensor flagged `requires_grad`
        // with no graph behind it, so backward never reached the input.
        let shapes = [vec![2, 3], vec![2, 3, 2, 2]];
        for (layer, dims) in [0usize, 1].into_iter().zip(shapes) {
            let input = Tensor::ones(Shape::new(dims), DataType::Float32, Device::cpu(), true);
            let output = if layer == 0 {
                Dropout::new(Some(1.0)).unwrap().forward(&input).unwrap()
            } else {
                Dropout2d::new(Some(1.0)).unwrap().forward(&input).unwrap()
            };
            assert!(
                output
                    .data()
                    .as_f32_slice()
                    .unwrap()
                    .iter()
                    .all(|&v| v == 0.0)
            );
            let seed = Tensor::ones(
                output.shape().clone(),
                output.dtype(),
                output.device(),
                false,
            );
            let grads = crate::autograd::backward_collect(&output, Some(seed)).unwrap();
            let grad = grads.get(&input.id()).expect("the input has a gradient");
            assert!(
                grad.data()
                    .as_f32_slice()
                    .unwrap()
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }
    }

    #[test]
    fn test_dropout2d_creation() {
        let dropout2d = Dropout2d::new(Some(0.3)).unwrap();
        assert_eq!(dropout2d.p(), 0.3);
        assert!(dropout2d.is_training());
        assert_eq!(dropout2d.parameters().len(), 0);

        let dropout2d_default = Dropout2d::new(None).unwrap();
        assert_eq!(dropout2d_default.p(), 0.5);
    }

    #[test]
    fn test_dropout2d_forward_shape_validation() {
        let mut dropout2d = Dropout2d::new(Some(0.5)).unwrap();

        // Test with correct 4D input
        let input_4d = Tensor::ones(
            Shape::new(vec![2, 3, 8, 8]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let output = dropout2d.forward(&input_4d).unwrap();
        assert_eq!(output.shape(), input_4d.shape());

        // Test with incorrect dimensions
        let input_3d = Tensor::ones(
            Shape::new(vec![2, 3, 8]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let result = dropout2d.forward(&input_3d);
        assert!(result.is_err());
    }

    #[test]
    fn test_dropout2d_training_mode() {
        let mut dropout2d = Dropout2d::new(Some(0.5)).unwrap();
        let input = Tensor::ones(
            Shape::new(vec![2, 3, 8, 8]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        // Test training mode
        dropout2d.train();
        let output_train = dropout2d.forward(&input).unwrap();
        assert_eq!(output_train.shape(), input.shape());

        // Test evaluation mode
        dropout2d.eval();
        let output_eval = dropout2d.forward(&input).unwrap();
        assert_eq!(output_eval.shape(), input.shape());
    }

    #[test]
    fn test_dropout2d_edge_cases() {
        let input = Tensor::ones(
            Shape::new(vec![1, 2, 4, 4]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        // p = 0 should return identical input
        let mut no_dropout = Dropout2d::new(Some(0.0)).unwrap();
        let output = no_dropout.forward(&input).unwrap();
        assert_eq!(output.shape(), input.shape());
        let out_data = output.data().as_f32_slice().unwrap();
        let in_data = input.data().as_f32_slice().unwrap();
        assert_eq!(out_data, in_data);

        // p = 1 should return all zeros
        let mut full_dropout = Dropout2d::new(Some(1.0)).unwrap();
        let output = full_dropout.forward(&input).unwrap();
        let data = output.data().as_f32_slice().unwrap();
        assert!(data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_dropout_scaling_expectation() {
        let mut dropout = Dropout::new(Some(0.25)).unwrap();
        dropout.train();
        let input = Tensor::ones(
            Shape::new(vec![10_000]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let output = dropout.forward(&input).unwrap();
        let data = output.data().as_f32_slice().unwrap();
        let mean: f32 = data.iter().sum::<f32>() / data.len() as f32;
        // Expected mean should remain close to 1.0 after scaling
        assert!((mean - 1.0).abs() < 0.1);
    }
}
