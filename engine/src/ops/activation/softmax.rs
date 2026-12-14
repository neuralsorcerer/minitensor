// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::error::MinitensorError;
use crate::error::Result;
use crate::ops::arithmetic::rounded_once::power_of_two;
use crate::ops::map::par_out_chunks_gated;
use crate::ops::util::{accurate_indexed_sum, broadcast_mask_index, pairwise_fold_vectors};
use crate::tensor::DataType;
use crate::tensor::Shape;
use crate::tensor::Strides;
use crate::tensor::Tensor;
use crate::tensor::TensorData;

use crate::ops::arithmetic::exact_sum::{
    Activation, Output, activation_values, softmax_row_values, softmax_values,
};
use crate::ops::arithmetic::rounded_once::two_sum;

use num_traits::Float;

/// The `exp(x - shift)` pass, which is where `softmax` spends about half of
/// its time.
///
/// It is behind a trait because the two float types answer it very
/// differently: float32 has a vectorized kernel for it and float64 has only
/// `libm`. Over four million elements the scalar loop measures 13.0 ms
/// against the kernel's 1.1 ms, which is worth one dispatch at the top of a
/// slice. The shift cannot be folded away -- it is what stops `exp`
/// overflowing on a large input -- so the kernel takes it rather than leaving
/// a subtraction behind for a scalar loop to do.
///
/// The terms come back in float64 whatever the type, the difference under
/// each taken exactly, and stay there until the result rounds, once.
pub(crate) trait ShiftedExp: Float {
    /// Elements below which a softmax over this type runs on the calling
    /// thread: the threshold of the `exp` kernel it spends its time in.
    const SPLIT_THRESHOLD: usize;

    /// `out[i] = exp(input[i] - shift)` in float64, for every element of
    /// `out`. `input` and `out` are the same length.
    fn exp_shifted_into(input: &[Self], shift: Self, out: &mut [f64]);

    /// `out[i] = exp(input[i] - shift[i])` in float64, for every element of
    /// `out`: a shift per element rather than one for the slice, which is
    /// what reducing a non-last axis needs, where each column has its own
    /// maximum. All three are the same length.
    fn exp_diff_into(input: &[Self], shift: &[Self], out: &mut [f64]);

    /// The value in float64, where a softmax's total is carried.
    fn wide(self) -> f64;

    /// A float64 result rounded to this type, once.
    fn narrow(value: f64) -> Self;

    /// The values themselves, where they are float64.
    fn as_wide(values: &[Self]) -> Option<&[f64]>;

    /// Whether a total of this type's terms carries each addition's error: a
    /// float64 softmax's total is every probability's denominator, and its
    /// error is theirs, where a float32 one's is 29 bits below the rounding
    /// that follows.
    const CARRIES: bool;

    /// The total of a slice's terms; see [`Self::CARRIES`].
    #[inline(always)]
    fn total(terms: &[f64]) -> f64 {
        if Self::CARRIES {
            carried_sum(terms)
        } else {
            accurate_indexed_sum(terms.len(), 0.0f64, |k| terms[k])
        }
    }
}

/// A float64 sum that carries each addition's error beside it, to be added
/// back once at the end.
#[derive(Clone, Copy, Default)]
pub(crate) struct CarriedSum {
    sum: f64,
    carry: f64,
}

impl CarriedSum {
    #[inline(always)]
    pub(crate) fn add(&mut self, term: f64) {
        let (sum, error) = two_sum(self.sum, term);
        self.sum = sum;
        self.carry += error;
    }

    #[inline(always)]
    pub(crate) fn value(self) -> f64 {
        self.sum + self.carry
    }
}

/// The sum of `terms` with each addition's error carried, in four chains so
/// that the additions do not wait on one another.
pub(crate) fn carried_sum(terms: &[f64]) -> f64 {
    let mut chains = [CarriedSum::default(); 4];
    let (blocks, tail) = terms.as_chunks::<4>();
    for block in blocks {
        for (chain, &t) in chains.iter_mut().zip(block) {
            chain.add(t);
        }
    }
    for (chain, &t) in chains.iter_mut().zip(tail) {
        chain.add(t);
    }
    let mut total = CarriedSum::default();
    for chain in chains {
        total.add(chain.sum);
        total.carry += chain.carry;
    }
    total.value()
}

impl ShiftedExp for f32 {
    const SPLIT_THRESHOLD: usize = crate::ops::map::VECTOR_F32_PAR_THRESHOLD;

    fn exp_shifted_into(input: &[f32], shift: f32, out: &mut [f64]) {
        crate::ops::simd::F32Kernel::select().exp_shifted_wide(input, out, f64::from(shift));
    }

    fn exp_diff_into(input: &[f32], shift: &[f32], out: &mut [f64]) {
        crate::ops::simd::F32Kernel::select().exp_diff_wide(input, shift, out);
    }

    #[inline(always)]
    fn wide(self) -> f64 {
        f64::from(self)
    }

    #[inline(always)]
    fn narrow(value: f64) -> f32 {
        value as f32
    }

    fn as_wide(_: &[f32]) -> Option<&[f64]> {
        None
    }

    const CARRIES: bool = false;
}

impl ShiftedExp for f64 {
    const SPLIT_THRESHOLD: usize = crate::ops::map::EXPENSIVE_PAR_THRESHOLD;

    fn exp_shifted_into(input: &[f64], shift: f64, out: &mut [f64]) {
        for (o, &v) in out.iter_mut().zip(input.iter()) {
            *o = exp_difference(v, shift);
        }
    }

    fn exp_diff_into(input: &[f64], shift: &[f64], out: &mut [f64]) {
        for ((o, &x), &m) in out.iter_mut().zip(input).zip(shift) {
            *o = exp_difference(x, m);
        }
    }

    #[inline(always)]
    fn wide(self) -> f64 {
        self
    }

    #[inline(always)]
    fn narrow(value: f64) -> f64 {
        value
    }

    fn as_wide(values: &[f64]) -> Option<&[f64]> {
        Some(values)
    }

    const CARRIES: bool = true;
}

/// `exp(v - m)` of the exact difference: the difference as a two-sum's pair
/// `d + e`, and `exp(d)` moved by the tail, `exp(d) e`. Rounded first, the
/// difference took its error into the exponent, and that is `|v - m|` ulps
/// of the answer -- 24 of a float64 softmax's small terms at a spread of 30.
/// Where the difference or its exponential is not finite there is no tail to
/// add, and the exponential is the answer.
#[inline(always)]
pub(crate) fn exp_difference(v: f64, m: f64) -> f64 {
    let (d, e) = two_sum(v, -m);
    let x = d.exp();
    if e.is_finite() && x.is_finite() {
        x + x * e
    } else {
        x
    }
}

/// `(v - m) - offset`, a log-probability, of the exact values: both
/// differences as two-sums' pairs and their tails added to the one rounding.
/// Rounded in turn they put two roundings on a log-probability near zero --
/// the maximum's, where `v - m` is nothing and the offset is all of it.
#[inline(always)]
pub(crate) fn less_offset(v: f64, m: f64, offset: f64) -> f64 {
    let (d, e) = two_sum(v, -m);
    let (s, t) = two_sum(d, -offset);
    let tail = t + e;
    if tail.is_finite() { s + tail } else { s }
}

pub(crate) fn logaddexp_f32(
    lhs: &Tensor,
    rhs: &Tensor,
    output_shape: &Shape,
) -> Result<TensorData> {
    let lhs_data = lhs.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from lhs tensor")
    })?;
    let rhs_data = rhs.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from rhs tensor")
    })?;

    // The vectorized kernel, broadcast or not, which took a million pairs from
    // 5.1ms of scalar `exp` and `ln_1p` to 1.15ms and rounds once from float64.
    let kernel = crate::ops::simd::F32Kernel::select();
    // SAFETY: the block closure is one `F32Kernel` method call, which writes
    // every element of the block it is handed.
    let out = unsafe {
        crate::ops::kernels::broadcast_binary_blocks(
            lhs_data,
            rhs_data,
            lhs.shape(),
            rhs.shape(),
            output_shape,
            crate::ops::map::VECTOR_F32_PAR_THRESHOLD,
            move |a, b, out| kernel.logaddexp(a, b, out),
        )
    };
    Ok(TensorData::from_vec::<f32>(
        out,
        DataType::Float32,
        lhs.device(),
    ))
}

pub(crate) fn logaddexp_f64(
    lhs: &Tensor,
    rhs: &Tensor,
    output_shape: &Shape,
) -> Result<TensorData> {
    let lhs_data = lhs.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from lhs tensor")
    })?;
    let rhs_data = rhs.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from rhs tensor")
    })?;

    let out = crate::ops::kernels::broadcast_binary_map(
        lhs_data,
        rhs_data,
        lhs.shape(),
        rhs.shape(),
        output_shape,
        |a, b| crate::ops::arithmetic::exact_sum::logaddexp_of::<f64>(a, b, true),
    )?;
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        lhs.device(),
    ))
}

pub(crate) fn tanh_f32(tensor: &Tensor) -> Result<TensorData> {
    // Vectorized, each value the float32 nearest the exact one -- see
    // `ops::simd::transcendental`.
    // SAFETY: one `F32Kernel` method call; see `map_f32_kernel`.
    unsafe { map_f32_kernel(tensor, |kernel, src, dst| kernel.tanh(src, dst)) }
}

pub(crate) fn tanh_f64(tensor: &Tensor) -> Result<TensorData> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // Each value the float64 nearest the exact one, which neither the
    // platform's `tanh` nor the provider's is; see `activation_values`.
    let out = activation_values(input_data, Activation::Tanh);
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

pub(crate) fn sigmoid_f32(tensor: &Tensor) -> Result<TensorData> {
    // Vectorized -- see `ops::simd::transcendental`. `e/(e+1)` rather than the
    // branchy stable form, which needed a sign test per element.
    // SAFETY: one `F32Kernel` method call; see `map_f32_kernel`.
    unsafe { map_f32_kernel(tensor, |kernel, src, dst| kernel.sigmoid(src, dst)) }
}

pub(crate) fn sigmoid_f64(tensor: &Tensor) -> Result<TensorData> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // Each value the float64 nearest the exact one; see `activation_values`.
    let out = activation_values(input_data, Activation::Sigmoid);
    Ok(TensorData::from_vec::<f64>(
        out,
        DataType::Float64,
        tensor.device(),
    ))
}

pub(crate) fn relu_f32(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;

    // NaN propagates through ReLU; the backward mask marks strictly positive
    // inputs only. The mask is materialized only when the caller will attach
    // a gradient function (`store_mask`).
    let out = unary_map(
        input_data,
        |v: f32| if v.is_nan() || v > 0.0 { v } else { 0.0 },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f32| v > 0.0));
    Ok((
        TensorData::from_vec::<f32>(out, DataType::Float32, tensor.device()),
        mask,
    ))
}

pub(crate) fn relu_f64(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // NaN propagates through ReLU; the backward mask marks strictly positive
    // inputs only. The mask is materialized only when the caller will attach
    // a gradient function (`store_mask`).
    let out = unary_map(
        input_data,
        |v: f64| if v.is_nan() || v > 0.0 { v } else { 0.0 },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f64| v > 0.0));
    Ok((
        TensorData::from_vec::<f64>(out, DataType::Float64, tensor.device()),
        mask,
    ))
}

pub(crate) fn relu_i32(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_i32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get i32 slice from input tensor")
    })?;

    let out = unary_map(input_data, |v: i32| if v > 0 { v } else { 0 });
    let mask = store_mask.then(|| unary_map(input_data, |v: i32| v > 0));
    Ok((
        TensorData::from_vec::<i32>(out, DataType::Int32, tensor.device()),
        mask,
    ))
}

pub(crate) fn relu_i64(
    tensor: &Tensor,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_i64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get i64 slice from input tensor")
    })?;

    let out = unary_map(input_data, |v: i64| if v > 0 { v } else { 0 });
    let mask = store_mask.then(|| unary_map(input_data, |v: i64| v > 0));
    Ok((
        TensorData::from_vec::<i64>(out, DataType::Int64, tensor.device()),
        mask,
    ))
}

pub(crate) fn hardshrink_f32(
    tensor: &Tensor,
    lambd: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;

    // Phrase the dead-zone test as `-lambd <= v <= lambd` rather than its
    // finite-value complement `v > lambd || v < -lambd`. The two agree for
    // every finite input, but for NaN the complement is false on both sides
    // and would zero the NaN; testing the dead zone leaves NaN in the `else`
    // branch so it passes through, matching the rest of minitensor's
    // elementwise ops. Each float32 is compared with the float64 `lambd`
    // given: against its float32, a value that `lambd` had rounded onto
    // from below was zeroed where it lies outside the band.
    let inside = move |v: f32| {
        let wide = f64::from(v);
        wide >= -lambd && wide <= lambd
    };
    let out = unary_map(input_data, move |v: f32| if inside(v) { 0.0 } else { v });
    let mask = store_mask.then(|| unary_map(input_data, move |v: f32| !inside(v)));
    Ok((
        TensorData::from_vec::<f32>(out, DataType::Float32, tensor.device()),
        mask,
    ))
}

pub(crate) fn hardshrink_f64(
    tensor: &Tensor,
    lambd: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // See `hardshrink_f32`: test the dead zone directly so a NaN input passes
    // through instead of being zeroed by the finite-value complement.
    let out = unary_map(
        input_data,
        |v: f64| {
            if v >= -lambd && v <= lambd { 0.0 } else { v }
        },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f64| !(v >= -lambd && v <= lambd)));
    Ok((
        TensorData::from_vec::<f64>(out, DataType::Float64, tensor.device()),
        mask,
    ))
}

pub(crate) fn leaky_relu_f32(
    tensor: &Tensor,
    negative_slope: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f32_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f32 slice from input tensor")
    })?;

    // Safe chunked maps replace the previous raw-pointer parallel loop; the
    // backward mask marks strictly positive inputs and is only materialized
    // when a gradient function will consume it.
    //
    // `> 0`, not `>= 0`: at exactly zero the derivative is the negative
    // slope, as in `relu_f32` right above, which has always
    // used the strict comparison. The forward is unaffected -- both branches
    // give zero at zero -- so only the gradient at the kink moves.
    let out = unary_map(
        input_data,
        // The slope as given, a float64, its product with `v` rounded to
        // float32 once: taken in float32, the slope was rounded first, and
        // `0.01` against its float32 moved a quarter of the products.
        move |v: f32| {
            if v > 0.0 {
                v
            } else {
                crate::ops::util::product_f32(v, negative_slope)
            }
        },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f32| v > 0.0));
    Ok((
        TensorData::from_vec::<f32>(out, DataType::Float32, tensor.device()),
        mask,
    ))
}

pub(crate) fn leaky_relu_f64(
    tensor: &Tensor,
    negative_slope: f64,
    store_mask: bool,
) -> Result<(TensorData, Option<Vec<bool>>)> {
    let input_data = tensor.data().as_f64_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get f64 slice from input tensor")
    })?;

    // Safe chunked maps replace the previous raw-pointer parallel loop; the
    // backward mask marks strictly positive inputs and is only materialized
    // when a gradient function will consume it.
    //
    // `> 0`, not `>= 0`: at exactly zero the derivative is the negative
    // slope, as in `relu_f64` right above, which has always
    // used the strict comparison. The forward is unaffected -- both branches
    // give zero at zero -- so only the gradient at the kink moves.
    let out = unary_map(
        input_data,
        move |v: f64| {
            if v > 0.0 { v } else { negative_slope * v }
        },
    );
    let mask = store_mask.then(|| unary_map(input_data, |v: f64| v > 0.0));
    Ok((
        TensorData::from_vec::<f64>(out, DataType::Float64, tensor.device()),
        mask,
    ))
}

/// The softmax, or with `log` the log-softmax, of a slice of one value, as
/// a 0-d tensor's is taken: NaN for NaN, none of the mass for `-inf`, as a
/// slice of `-inf` has none, and all of it otherwise.
pub(crate) fn lone_share<T: Float>(v: T, log: bool) -> T {
    if v.is_nan() {
        v
    } else if v == T::neg_infinity() {
        if log { v } else { T::zero() }
    } else if log {
        T::zero()
    } else {
        T::one()
    }
}

/// How many entries of a slice are `+inf`, and whether it holds a NaN.
///
/// A slice whose maximum is `+inf` has no shift that makes its exponentials
/// finite: `inf - inf` is NaN, and the whole slice came back NaN. Its softmax
/// is the limit instead -- see [`infinite_slice_value`]. A slice whose maximum
/// is `-inf` has no total, and is settled the same way.
#[inline]
pub(crate) fn infinite_slice_parts<T: Float>(values: impl Iterator<Item = T>) -> (usize, bool) {
    let mut infinities = 0;
    let mut nan = false;
    for v in values {
        if v == T::infinity() {
            infinities += 1;
        } else if v.is_nan() {
            nan = true;
        }
    }
    (infinities, nan)
}

/// The total of a slice's `exp(x - max)`, split for its logarithm: how many
/// of the terms are exactly one -- the maximum's own always is -- and the sum
/// of the rest.
///
/// A log-softmax is `x - max - log(total)`, and the total of a slice with one
/// dominant entry is `1 + rest` for a small `rest`. Taken whole, its logarithm
/// keeps only the digits of `rest` that survived being added to one, and
/// `x - (max + log(total))` cancels the rest away for the maximum's own entry:
/// the float32 log-probability of a confident prediction was 7% off, and every
/// cross-entropy built on it, and the float64 one 5e-9. `log1p(rest)` keeps
/// them, and `(x - max) - log1p(rest)` subtracts nothing that cancels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExpTotal<T> {
    /// How many terms are exactly one.
    pub(crate) ones: T,
    /// The sum of the others.
    pub(crate) rest: T,
}

impl<T: Float> ExpTotal<T> {
    pub(crate) fn zero() -> Self {
        Self {
            ones: T::zero(),
            rest: T::zero(),
        }
    }

    /// The whole total.
    pub(crate) fn sum(self) -> T {
        self.ones + self.rest
    }

    /// `log` of the whole total: `log1p(rest)` over a single unit term, the
    /// case where taking the total first loses digits. Over several the total
    /// is at least two and its logarithm loses nothing.
    pub(crate) fn ln(self) -> T {
        if self.ones == T::one() {
            log1p_of_rest(self.rest)
        } else {
            self.sum().ln()
        }
    }
}

/// The first position of `target` in `values`, found a block at a time: each
/// block is tested whole, which vectorizes, and only the one that holds it is
/// searched. Element by element, the early exit kept the test scalar, and on
/// rows of 64 it cost a fifth of a `logsumexp`.
#[inline]
pub(crate) fn first_position<T: Float>(values: &[T], target: T) -> Option<usize> {
    const BLOCK: usize = 16;
    for (index, block) in values.chunks(BLOCK).enumerate() {
        if block.iter().fold(false, |found, &v| found | (v == target)) {
            return block
                .iter()
                .position(|&v| v == target)
                .map(|at| index * BLOCK + at);
        }
    }
    None
}

/// `log(1 + rest)`, through `log1p` where that keeps digits -- a `rest` below
/// one, where `1 + rest` rounds part of it away -- and as the logarithm of the
/// sum above, where the sum is at least two and a logarithm of it is at least
/// `log 2`: the rounding of `1 + rest` moves it by under an ulp, and the call
/// costs half of `log1p`'s, once a row.
#[inline]
pub(crate) fn log1p_of_rest<T: Float>(rest: T) -> T {
    if rest < T::one() {
        rest.ln_1p()
    } else {
        (T::one() + rest).ln()
    }
}

impl<T: Float> std::ops::Add for ExpTotal<T> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            ones: self.ones + other.ones,
            rest: self.rest + other.rest,
        }
    }
}

/// Rows are batched until one call of the exponential kernel covers at least
/// this many elements.
pub(crate) const EXP_GROUP: usize = 512;
/// The rounding chain each column accumulator lane is held to.
pub(crate) const EXP_BLOCK_ROWS: usize = 128;

/// Fold lanes laid out `cols` to a row back down to one value per column.
#[inline(always)]
pub(crate) fn lanes_to_columns<T: Copy>(
    lanes: &[T],
    cols: usize,
    merge: impl Fn(T, T) -> T,
) -> Vec<T> {
    let mut columns = lanes[..cols].to_vec();
    for tile in lanes[cols..].chunks_exact(cols) {
        for (c, &v) in columns.iter_mut().zip(tile) {
            *c = merge(*c, v);
        }
    }
    columns
}

/// `exp(x - shift[column])` over a row-major `(rows, cols)` block, in float64,
/// written to `out` when there is one, and the column sums of it.
///
/// A column whose shift is `-inf` is all `-inf` (or empty) and gets zeros,
/// which then drop out of its sum -- the contiguous paths' negative-infinity
/// short-circuit.
///
/// The exponentials go through the vectorized kernel a group of rows at a
/// time, the shift tiled to match: one kernel call per `EXP_GROUP` elements
/// however narrow the rows, where a call per row of three would cost more
/// than the arithmetic. The sums are computed in the pass that writes the
/// exponentials -- each `exp` computed once, stored, and added; splitting the
/// two apart cost `softmax(dim=0)` of a 500000x3 tensor 64% when recomputing
/// and 26% when reading the stored value back -- and each accumulator lane
/// runs `EXP_BLOCK_ROWS` additions before the blocks fold pairwise.
///
/// This replaced a scalar `exp` per element in the column paths of `softmax`,
/// `log_softmax` and `logsumexp`.
pub(crate) fn exp_columns_into<T: ShiftedExp, const SPLIT: bool>(
    input: &[T],
    out: Option<&mut [f64]>,
    shift: &[T],
    cols: usize,
) -> Vec<ExpTotal<f64>> {
    // The float64 lanes are half the width of the float32 ones; built with
    // AVX2 they are as wide again, as `last_axis_rows` is built.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn avx2<T: ShiftedExp, const SPLIT: bool>(
        input: &[T],
        out: Option<&mut [f64]>,
        shift: &[T],
        cols: usize,
    ) -> Vec<ExpTotal<f64>> {
        exp_columns_body::<T, SPLIT>(input, out, shift, cols)
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { avx2::<T, SPLIT>(input, out, shift, cols) };
    }
    exp_columns_body::<T, SPLIT>(input, out, shift, cols)
}

#[inline(always)]
fn exp_columns_body<T: ShiftedExp, const SPLIT: bool>(
    input: &[T],
    mut out: Option<&mut [f64]>,
    shift: &[T],
    cols: usize,
) -> Vec<ExpTotal<f64>> {
    let group = EXP_GROUP.div_ceil(cols) * cols;
    let shifts = tiled(shift, group);
    let dead: Vec<usize> = (0..cols)
        .filter(|&a| shift[a] == T::neg_infinity())
        .collect();
    let mut spare = if out.is_none() {
        vec![0.0f64; group]
    } else {
        Vec::new()
    };
    let block_len = group * EXP_BLOCK_ROWS;
    let blocks: Vec<Vec<ExpTotal<f64>>> = input
        .chunks(block_len)
        .enumerate()
        .map(|(b, block)| {
            let mut lanes = vec![0.0f64; group];
            let mut carries = vec![0.0f64; if T::CARRIES { group } else { 0 }];
            // A block's count is at most `EXP_BLOCK_ROWS`.
            let mut units = vec![0.0f64; if SPLIT { group } else { 0 }];
            for (g, part) in block.chunks(group).enumerate() {
                let n = part.len();
                let at = b * block_len + g * group;
                let terms: &mut [f64] = match out.as_deref_mut() {
                    Some(out) => &mut out[at..at + n],
                    None => &mut spare[..n],
                };
                // A single column is a contiguous run under one shift.
                if cols == 1 {
                    T::exp_shifted_into(part, shift[0], terms);
                } else {
                    T::exp_diff_into(part, &shifts[..n], terms);
                }
                if !dead.is_empty() {
                    for row in terms.chunks_exact_mut(cols) {
                        for &a in &dead {
                            row[a] = 0.0;
                        }
                    }
                }
                // A term of one is the maximum's, counted apart; see
                // `ExpTotal`.
                let rest = |t: f64| if SPLIT && t == 1.0 { 0.0 } else { t };
                if T::CARRIES {
                    for ((lane, carry), &t) in lanes.iter_mut().zip(carries.iter_mut()).zip(&*terms)
                    {
                        let (sum, error) = two_sum(*lane, rest(t));
                        *lane = sum;
                        *carry += error;
                    }
                } else {
                    for (lane, &t) in lanes.iter_mut().zip(terms.iter()) {
                        *lane += rest(t);
                    }
                }
                if SPLIT {
                    for (unit, &t) in units.iter_mut().zip(&*terms) {
                        *unit += if t == 1.0 { 1.0 } else { 0.0 };
                    }
                }
            }
            let rest = if T::CARRIES {
                carried_columns(&lanes, &carries, cols)
            } else {
                lanes_to_columns(&lanes, cols, |a, b| a + b)
            };
            let ones = if SPLIT {
                lanes_to_columns(&units, cols, |a, b| a + b)
            } else {
                vec![0.0; cols]
            };
            ones.into_iter()
                .zip(rest)
                .map(|(ones, rest)| ExpTotal { ones, rest })
                .collect()
        })
        .collect();
    if blocks.is_empty() {
        vec![ExpTotal::zero(); cols]
    } else {
        pairwise_fold_vectors(blocks, |a, b| a + b)
    }
}

/// [`lanes_to_columns`] for lanes whose additions' errors were carried beside
/// them, `carries`: the lanes meet with their errors carried too, and each
/// column's carry is added back once.
fn carried_columns(lanes: &[f64], carries: &[f64], cols: usize) -> Vec<f64> {
    let mut sums = lanes[..cols].to_vec();
    let mut errors = carries[..cols].to_vec();
    for (tile, carry) in lanes[cols..]
        .chunks_exact(cols)
        .zip(carries[cols..].chunks_exact(cols))
    {
        for (((sum, error), &v), &c) in sums.iter_mut().zip(errors.iter_mut()).zip(tile).zip(carry)
        {
            let (s, e) = two_sum(*sum, v);
            *sum = s;
            *error += e + c;
        }
    }
    sums.iter().zip(&errors).map(|(s, e)| s + e).collect()
}

/// `values` repeated to `len`, a whole number of times; borrowed where it is
/// that long already.
pub(crate) fn tiled<U: Copy>(values: &[U], len: usize) -> std::borrow::Cow<'_, [U]> {
    if values.len() == len {
        std::borrow::Cow::Borrowed(values)
    } else {
        std::borrow::Cow::Owned(values.iter().copied().cycle().take(len).collect())
    }
}

/// The largest value in `values` that is not NaN, or `-inf` if there is none.
///
/// Across eight lanes, so the comparison vectorizes: one running maximum is a
/// chain of dependent compare-and-selects, and on a softmax over rows of 64 it
/// cost more than the exponentials. The maximum of a set does not depend on
/// the order it is taken in, so this is the value the single chain found.
#[inline]
pub(crate) fn slice_max<T: Float>(values: &[T]) -> T {
    const LANES: usize = 8;
    let mut lanes = [T::neg_infinity(); LANES];
    let (blocks, tail) = values.as_chunks::<LANES>();
    for block in blocks {
        for (lane, &v) in lanes.iter_mut().zip(block) {
            if v > *lane {
                *lane = v;
            }
        }
    }
    let mut max_val = T::neg_infinity();
    for &v in lanes.iter().chain(tail) {
        if v > max_val {
            max_val = v;
        }
    }
    max_val
}

/// Rows of `len` one task of a last-axis softmax takes: enough that a task is
/// at least [`EXP_GROUP`] elements, so a short row is not a call of its own.
fn rows_per_task(len: usize) -> usize {
    EXP_GROUP.div_ceil(len.max(1))
}

/// Runs `run` with what says of each position of `input` whether `mask`
/// leaves it out of its slice -- nothing, without a mask -- a mask of another
/// shape mapped onto `input` as a broadcast of it.
pub(crate) fn with_mask<R>(
    input: &Tensor,
    mask: Option<&Tensor>,
    run: impl FnOnce(Option<&(dyn Fn(usize) -> bool + Sync)>) -> Result<R>,
) -> Result<R> {
    let Some(mask) = mask else {
        return run(None);
    };
    let data = mask.data().as_bool_slice().ok_or_else(|| {
        MinitensorError::internal_error("Failed to get bool slice from mask tensor")
    })?;
    let (dims, mask_dims) = (input.shape().dims(), mask.shape().dims());
    let strides = (mask_dims != dims).then(|| {
        (
            Strides::from_shape(input.shape()),
            Strides::from_shape(mask.shape()),
        )
    });
    let is_masked = |index: usize| match &strides {
        Some((out_strides, mask_strides)) => {
            data[broadcast_mask_index(
                index,
                dims,
                out_strides.as_slice(),
                mask_dims,
                mask_strides.as_slice(),
            )]
        }
        None => data[index],
    };
    run(Some(&is_masked))
}

/// `softmax`, or with `log` `log_softmax`, of `tensor` along `dim` into
/// `output`, each slice of what `mask` leaves in where there is one: every
/// value the float nearest its exact value (see [`softmax_values`]). A
/// float32 slice along the last axis, with no mask, is taken first in
/// float64 alone (see [`last_axis_rows`]).
pub(crate) fn softmax_into(
    tensor: &Tensor,
    mask: Option<&Tensor>,
    output: &mut TensorData,
    dim: usize,
    log: bool,
) -> Result<()> {
    if tensor.numel() == 0 {
        return Ok(());
    }
    let missing = || MinitensorError::internal_error("softmax: no data of the tensor's dtype");
    let dims = tensor.shape().dims();
    let (n, after) = (dims[dim], dims[dim + 1..].iter().product::<usize>());
    with_mask(tensor, mask, |masked| {
        match tensor.dtype() {
            DataType::Float32 => {
                let z = tensor.data().as_f32_slice().ok_or_else(missing)?;
                let out = output.as_f32_slice_mut().ok_or_else(missing)?;
                if after == 1 {
                    let rows = mask
                        .map(|mask| MaskRows::new(tensor, mask, dim))
                        .transpose()?;
                    let threshold = <f32 as ShiftedExp>::SPLIT_THRESHOLD;
                    par_out_chunks_gated(out, rows_per_task(n) * n, threshold, &|at, values| {
                        let span = &z[at..at + values.len()];
                        last_axis_rows(span, values, n, log, rows.as_ref().map(|rows| (rows, at)));
                    });
                } else {
                    let shifted = <f32 as ShiftedExp>::exp_shifted_into;
                    softmax_values(z, out, (n, after), shifted, masked, log);
                }
            }
            DataType::Float64 => {
                let z = tensor.data().as_f64_slice().ok_or_else(missing)?;
                let out = output.as_f64_slice_mut().ok_or_else(missing)?;
                let shifted = <f64 as ShiftedExp>::exp_shifted_into;
                softmax_values(z, out, (n, after), shifted, masked, log);
            }
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "softmax and log_softmax take floating point tensors",
                ));
            }
        }
        Ok(())
    })
}

/// `softmax`, or with `log` `log_softmax`, of each float32 row of `len` in
/// `input` into the same row of `out`: in float64, each row's exponentials
/// from the exact differences and carried into their sum, a run of rows in
/// one call built with AVX2 where the CPU has it. Each value is certified to
/// be the float32 nearest its exact value by a bound on what float64 lost,
/// 2^-46 of it and what the floor at `e^-700` adds; a row with one that is
/// not -- a halfway point within reach, a NaN, an infinite largest entry --
/// is taken again by [`softmax_row_values`]. Rounded in float64 and then
/// narrowed, a log-probability whose `v - max` was a float32 halfway point
/// lost the logarithm below it to the first rounding: a tenth of the
/// log-probabilities of logits spread over hundreds were an ulp out.
///
/// Under a mask, each row's entries left out are taken as `-inf`, which has
/// no share either, and set to theirs once the row is done: none, `-inf` for
/// `log`, whatever the rest are, NaN among them.
fn last_axis_rows(
    input: &[f32],
    out: &mut [f32],
    len: usize,
    log: bool,
    mask: Option<(&MaskRows<'_>, usize)>,
) {
    type Rows<'a, 'b> = Option<(&'a MaskRows<'b>, usize)>;
    #[inline(always)]
    fn body(input: &[f32], out: &mut [f32], len: usize, log: bool, mask: Rows<'_, '_>) {
        let mut terms = vec![0.0f64; len];
        let mut kept = if mask.is_some() {
            vec![0.0f32; len]
        } else {
            Vec::new()
        };
        let none = if log { f32::NEG_INFINITY } else { 0.0 };
        for (r, (row, values)) in input
            .chunks_exact(len)
            .zip(out.chunks_exact_mut(len))
            .enumerate()
        {
            let left_out = mask.map(|(rows, at)| rows.row(at + r * len));
            let row = match left_out {
                Some((data, base, step)) => {
                    for (k, (cell, &v)) in kept.iter_mut().zip(row).enumerate() {
                        *cell = if data[base + k * step] {
                            f32::NEG_INFINITY
                        } else {
                            v
                        };
                    }
                    &kept[..]
                }
                None => row,
            };
            let top = slice_max(row);
            if !(top.is_finite() && certified_row(row, values, top, &mut terms, log)) {
                let shifted = <f32 as ShiftedExp>::exp_shifted_into;
                softmax_row_values(row, values, shifted, log);
            }
            if let Some((data, base, step)) = left_out {
                for (k, cell) in values.iter_mut().enumerate() {
                    if data[base + k * step] {
                        *cell = none;
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn body_avx2(input: &[f32], out: &mut [f32], len: usize, log: bool, mask: Rows<'_, '_>) {
        body(input, out, len, log, mask)
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { body_avx2(input, out, len, log, mask) };
    }
    body(input, out, len, log, mask)
}

/// A mask's entries for the rows of a softmax along an axis past which every
/// axis is of one entry: each row's first, found once a row, and the step
/// from one to the next, zero where the mask is broadcast along that axis. Found for each entry, a
/// broadcast mask's index took a division a dimension: on eight by eight
/// heads of 256 by 256 scores under one `[256, 256]` mask, that was most of
/// the time.
pub(crate) struct MaskRows<'a> {
    data: &'a [bool],
    dims: &'a [usize],
    mask_dims: &'a [usize],
    strides: Option<(Strides, Strides)>,
    step: usize,
}

impl<'a> MaskRows<'a> {
    /// For rows along `dim`, past which every axis is of one entry.
    fn new(input: &'a Tensor, mask: &'a Tensor, dim: usize) -> Result<Self> {
        let data = mask.data().as_bool_slice().ok_or_else(|| {
            MinitensorError::internal_error("Failed to get bool slice from mask tensor")
        })?;
        let (dims, mask_dims) = (input.shape().dims(), mask.shape().dims());
        let strides = (mask_dims != dims).then(|| {
            (
                Strides::from_shape(input.shape()),
                Strides::from_shape(mask.shape()),
            )
        });
        // A shorter mask lines up with the input from the right; one of a
        // single entry along `dim`, or none, serves the whole row.
        let step = match &strides {
            None => 1,
            Some((_, mask_strides)) => match dim.checked_sub(dims.len() - mask_dims.len()) {
                Some(axis) if mask_dims[axis] > 1 => mask_strides.as_slice()[axis],
                _ => 0,
            },
        };
        Ok(Self {
            data,
            dims,
            mask_dims,
            strides,
            step,
        })
    }

    /// The mask, the index of the entry of the row that starts at `start`,
    /// and the step along it.
    #[inline]
    fn row(&self, start: usize) -> (&'a [bool], usize, usize) {
        let base = match &self.strides {
            Some((out_strides, mask_strides)) => broadcast_mask_index(
                start,
                self.dims,
                out_strides.as_slice(),
                self.mask_dims,
                mask_strides.as_slice(),
            ),
            None => start,
        };
        (self.data, base, self.step)
    }
}

/// One row of [`last_axis_rows`] whose largest entry `top` is finite: true
/// where every value is certified, and false where the row is to be taken
/// again.
#[inline(always)]
fn certified_row(row: &[f32], out: &mut [f32], top: f32, terms: &mut [f64], log: bool) -> bool {
    let m = f64::from(top);
    <f32 as ShiftedExp>::exp_shifted_into(row, top, terms);
    // Each difference's trailing part put back to first order; below
    // `e^-700` an exponential is floored there, at most that much too large.
    let floor = 2f64.powi(-1009);
    let mut floored = 0usize;
    for (term, &v) in terms.iter_mut().zip(row) {
        let (high, low) = two_sum(f64::from(v), -m);
        if high >= -700.0 {
            *term *= 1.0 + low;
        } else if high != f64::NEG_INFINITY {
            floored += 1;
        }
    }
    let excess = floored as f64 * floor;
    if log {
        // `(v - m) - log1p(R)`, `R` the others' sum, as a two-sum's pair:
        // all but `log1p(R)` exact.
        let at = first_position(row, top);
        let lead = at.map_or(0.0, |c| std::mem::take(&mut terms[c]));
        let offset = carried_sum(terms).ln_1p();
        if let Some(c) = at {
            terms[c] = lead;
        }
        for (cell, &v) in out.iter_mut().zip(row) {
            let (high, low) = two_sum(f64::from(v), -m);
            if high == f64::NEG_INFINITY {
                *cell = f32::NEG_INFINITY;
                continue;
            }
            let (sum, first) = two_sum(high, -offset);
            let (value, second) = two_sum(sum, low);
            let bound = 2f64.powi(-46) * offset + excess + 2f64.powi(-104) * value.abs();
            // Where `v - m` is itself halfway between two float32s, the
            // logarithm of more than one, which another entry makes it, just
            // past it.
            let reach = offset * (1.0 + 2f64.powi(-46)) + excess;
            let beside = || {
                (offset + excess > 0.0)
                    .then(|| <f32 as Output>::beside_halfway(high, low, reach, false))
                    .flatten()
            };
            match certified(value, first + second, bound).or_else(beside) {
                Some(narrow) => *cell = narrow,
                None => return false,
            }
        }
    } else {
        let reciprocal = 1.0 / carried_sum(terms);
        for ((cell, &term), &v) in out.iter_mut().zip(terms.iter()).zip(row) {
            // Below `e^-700` a share is a zero of float32.
            if f64::from(v) - m < -700.0 {
                *cell = 0.0;
                continue;
            }
            let share = term * reciprocal;
            let bound = share * (2f64.powi(-46) + excess) + power_of_two(-1070);
            match certified(share, 0.0, bound) {
                Some(narrow) => *cell = narrow,
                None => return false,
            }
        }
    }
    true
}

/// The float32 nearest every number within `bound` of `value + rest`, a
/// two-sum's pair, where that is one value: the lanes' test first, which
/// nearly always settles it, and a halfway point `value` past which `rest`
/// lies.
#[inline(always)]
fn certified(value: f64, rest: f64, bound: f64) -> Option<f32> {
    let (narrow, clear) = <f32 as Output>::settle_lanes(value, rest, bound);
    if clear {
        Some(narrow)
    } else {
        <f32 as Output>::past_halfway(value, rest, bound)
    }
}
