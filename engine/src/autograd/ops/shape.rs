// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::{Scatter, add_scattered, add_scattered_rows},
    ops::map::{PAR_CHUNK, par_out_chunks},
    ops::reduction,
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::sync::Arc;

/// Write `grad_out[i]` where `mask[i]` is set and `0` elsewhere.
///
/// This is the *select* form used by hardshrink: a cleared mask yields an
/// exact zero, discarding any NaN in the incoming gradient. Kernels that must
/// propagate NaN (ReLU) multiply by the mask via [`zip_mask_into`] instead.
///
/// Chunked so it stays on the calling thread for small gradients and
/// vectorises inside each chunk; replaces the raw-pointer parallel loops these
/// kernels used to hand-roll (which laundered pointers through `usize` to
/// cross the rayon closure boundary).
pub(super) fn mask_select_into<T: Copy + Default + Send + Sync>(
    out: &mut [T],
    grad_out: &[T],
    mask: &[bool],
) {
    zip_mask_into(
        out,
        grad_out,
        mask,
        |g, keep| if keep { g } else { T::default() },
    );
}

/// Generalisation of [`mask_select_into`] for masks that scale rather than
/// replace the gradient (ReLU, leaky ReLU).
pub(super) fn zip_mask_into<T, F>(out: &mut [T], grad_out: &[T], mask: &[bool], op: F)
where
    T: Copy + Send + Sync,
    F: Fn(T, bool) -> T + Send + Sync,
{
    debug_assert_eq!(out.len(), grad_out.len());
    debug_assert_eq!(out.len(), mask.len());
    let apply = |out: &mut [T], grad_out: &[T], mask: &[bool]| {
        for ((o, &g), &m) in out.iter_mut().zip(grad_out.iter()).zip(mask.iter()) {
            *o = op(g, m);
        }
    };
    if out.len() < PAR_THRESHOLD {
        apply(out, grad_out, mask);
    } else {
        par_out_chunks(out, PAR_CHUNK, &|start, o| {
            let span = start..start + o.len();
            apply(o, &grad_out[span.clone()], &mask[span]);
        });
    }
}

/// Scatter-add `grad_output` back to the source positions selected along `dim`.
///
/// `indices[i]` is the source position (along `dim`) that produced output row `i`
/// for every outer/inner coordinate. This is the shared backward for
/// `index_select` and `slice` (and, transitively, `narrow`/`flip`/`roll`).
/// A source position selected several times receives the sum of the rows it
/// produced, each value the one nearest that sum exactly: rounded once
/// however many rows there were, where adding them a row at a time rounded
/// at each.
fn index_select_backward_grad(
    grad_output: &Tensor,
    input_shape: &[usize],
    dim: usize,
    indices: &[usize],
) -> Result<Tensor> {
    let numel: usize = input_shape.iter().product();
    let mut grad_data =
        TensorData::zeros_on_device(numel, grad_output.dtype(), grad_output.device());

    let dim_size = input_shape[dim];
    let inner: usize = input_shape[dim + 1..].iter().product();
    let out_dim = indices.len();

    if numel != 0 && out_dim != 0 && inner != 0 {
        macro_rules! fill {
            ($slice:ident, $mut_slice:ident) => {{
                let go = grad_output.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to read grad_output for index backward")
                })?;
                let gi = grad_data.$mut_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to write grad for index backward")
                })?;
                add_scattered_rows(gi, go, inner, dim_size, indices);
            }};
        }

        match grad_output.dtype() {
            DataType::Float32 => fill!(as_f32_slice, as_f32_slice_mut),
            DataType::Float64 => fill!(as_f64_slice, as_f64_slice_mut),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "index/slice backward only supported for floating point tensors",
                ));
            }
        }
    }

    Ok(Tensor::new(
        Arc::new(grad_data),
        Shape::new(input_shape.to_vec()),
        grad_output.dtype(),
        grad_output.device(),
        false,
    ))
}

/// Scatter-add `grad_output` back to the input positions named by a full `index`
/// tensor (`gather` backward, which `sort`'s along a dim is too). The
/// `index` slice is laid out identically to `grad_output`; entry `index[..]` is
/// the source coordinate along `dim`. A position several entries name receives
/// the sum of their gradients, rounded once from the exact one.
fn gather_backward_grad(
    grad_output: &Tensor,
    input_shape: &[usize],
    dim: usize,
    index: &[i64],
) -> Result<Tensor> {
    let numel: usize = input_shape.iter().product();
    let mut grad_data =
        TensorData::zeros_on_device(numel, grad_output.dtype(), grad_output.device());

    let dim_size = input_shape[dim];
    let inner: usize = input_shape[dim + 1..].iter().product();
    // The index tensor shares `grad_output`'s shape, so the output extent along
    // `dim` is read directly from it.
    let out_dim = grad_output.shape().dims()[dim];

    if numel != 0 && !index.is_empty() && inner != 0 {
        let in_chunk = dim_size * inner;
        let out_chunk = out_dim * inner;

        macro_rules! fill {
            ($slice:ident, $mut_slice:ident) => {{
                let go = grad_output.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to read grad_output for gather backward",
                    )
                })?;
                let gi = grad_data.$mut_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to write grad for gather backward")
                })?;
                let shape = Scatter {
                    chunk: in_chunk,
                    rows: out_dim,
                    inner,
                    own: true,
                    mean: false,
                };
                add_scattered(gi, shape, |o, i, j| {
                    let pos = o * out_chunk + i * inner + j;
                    (index[pos] as usize * inner + j, go[pos])
                });
            }};
        }

        match grad_output.dtype() {
            DataType::Float32 => fill!(as_f32_slice, as_f32_slice_mut),
            DataType::Float64 => fill!(as_f64_slice, as_f64_slice_mut),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "gather backward only supported for floating point tensors",
                ));
            }
        }
    }

    Ok(Tensor::new(
        Arc::new(grad_data),
        Shape::new(input_shape.to_vec()),
        grad_output.dtype(),
        grad_output.device(),
        false,
    ))
}

/// Gradient function for `index_select` and `slice` (source indices along `dim`).
pub struct IndexSelectBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    pub dim: usize,
    pub indices: Vec<usize>,
}

impl GradientFunction for IndexSelectBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad_input =
            index_select_backward_grad(grad_output, &self.input_shape, self.dim, &self.indices)?;
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for an output that takes none of its input's values --
/// an empty selection, a zero-length slice -- so the input's gradient through
/// it is zero everywhere.
///
/// Zero is still a gradient. These outputs used to be fresh leaves that only
/// claimed `requires_grad`, so backward stopped at them and an input reached
/// only through one was left with no gradient at all -- which an optimizer
/// reads as "skip this parameter", not "step it by zero".
pub struct NothingTakenBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    pub dtype: DataType,
    pub device: crate::device::Device,
}

impl GradientFunction for NothingTakenBackward {
    fn backward(&self, _grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let zeros = Tensor::zeros(
            Shape::new(self.input_shape.clone()),
            self.dtype,
            self.device,
            false,
        );
        let mut gradients = FxHashMap::default();
        gradients.insert(self.input_id, zeros);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// An empty result of an operation over `input`, of shape `shape`, joined to
/// the graph through [`NothingTakenBackward`] when `input` needs a gradient.
pub(crate) fn empty_result_of(input: &Tensor, shape: Shape) -> Result<Tensor> {
    let requires_grad = input.requires_grad();
    let output = Tensor::new(
        Arc::new(TensorData::zeros_on_device(
            0,
            input.dtype(),
            input.device(),
        )),
        shape,
        input.dtype(),
        input.device(),
        requires_grad,
    );
    if !requires_grad {
        return Ok(output);
    }
    with_grad_fn(
        output,
        Arc::new(NothingTakenBackward {
            input_id: input.id(),
            input_shape: input.shape().dims().to_vec(),
            dtype: input.dtype(),
            device: input.device(),
        }),
    )
}

/// Gradient function for `gather`, and for `sort`, whose values are those at
/// its indices. `topk` and `median` along a dim gather theirs.
pub struct GatherBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    pub dim: usize,
    pub index: Vec<i64>,
}

impl GradientFunction for GatherBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad_input =
            gather_backward_grad(grad_output, &self.input_shape, self.dim, &self.index)?;
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `concatenate` (and, transitively, `cat`/`stack`/`roll`).
pub struct ConcatBackward {
    pub input_ids: SmallVec<[TensorId; 4]>,
    pub sizes: SmallVec<[usize; 4]>,
    pub dim: usize,
    /// Which inputs actually need a gradient; frozen inputs skip their
    /// slice extraction.
    pub input_requires_grad: SmallVec<[bool; 4]>,
}

impl GradientFunction for ConcatBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        let mut offset = 0usize;
        for ((&id, &size), &needs_grad) in self
            .input_ids
            .iter()
            .zip(self.sizes.iter())
            .zip(self.input_requires_grad.iter())
        {
            if needs_grad {
                let grad_slice =
                    crate::ops::shape_ops::narrow(grad_output, self.dim as isize, offset, size)?;
                accumulate_grad(&mut gradients, id, grad_slice)?;
            }
            offset += size;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for `roll`: rolling is a bijection, so the gradient is the
/// input rolled back by the negated shifts. Computed with a dedicated node rather
/// than by composing `slice`/`concatenate`, because `roll`'s flatten path builds
/// a storage-sharing view whose gradient edges cannot be composed safely.
pub struct RollBackward {
    pub input_id: TensorId,
    pub shifts: Vec<isize>,
    pub dims: Option<Vec<isize>>,
}

impl GradientFunction for RollBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let neg: Vec<isize> = self.shifts.iter().map(|s| -s).collect();
        let grad_input = crate::ops::shape_ops::roll(grad_output, &neg, self.dims.as_deref())?;
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `flip`.
///
/// Reversing an axis is its own inverse, so the gradient is the same flip
/// applied to the incoming one. Carried as a single node because `flip` fills
/// its output directly; going through one `index_select` per dimension, as it
/// used to, left a gradient edge per dimension as well.
pub struct FlipBackward {
    pub input_id: TensorId,
    pub dims: Vec<isize>,
}

impl GradientFunction for FlipBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad_input = crate::ops::shape_ops::flip(grad_output, &self.dims)?;
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `repeat` (tiling): sum the gradient over the tiled copies.
pub struct RepeatBackward {
    pub input_id: TensorId,
    pub input_shape: Vec<usize>,
    pub repeats: Vec<usize>,
}

impl GradientFunction for RepeatBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // `repeat` may prepend leading singleton axes; align the input rank to the
        // repeat/output rank, tile every axis, then sum the tiled copies back down.
        let out_ndim = self.repeats.len();
        let pad = out_ndim - self.input_shape.len();
        let mut aligned = vec![1usize; pad];
        aligned.extend_from_slice(&self.input_shape);

        // View grad_output as (rep_0, in_0, rep_1, in_1, ...) then sum the rep axes.
        let mut split_shape = Vec::with_capacity(2 * out_ndim);
        for axis in 0..out_ndim {
            split_shape.push(self.repeats[axis]);
            split_shape.push(aligned[axis]);
        }
        let reshaped = crate::ops::shape_ops::reshape(grad_output, Shape::new(split_shape))?;
        let rep_axes: Vec<isize> = (0..out_ndim).map(|axis| (2 * axis) as isize).collect();
        let summed = reduction::sum(&reshaped, Some(rep_axes), false)?;
        let grad_input =
            crate::ops::shape_ops::reshape(&summed, Shape::new(self.input_shape.clone()))?;

        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Whether assigning a value into `target` has to be recorded as a new tensor
/// rather than written into it unrecorded.
///
/// Written in place, an assignment into a tensor computed from others left that
/// tensor's node as it was: the gradient still reached the old values where the
/// assignment had replaced them, and none reached the value. A leaf that
/// requires a gradient is still written in place and not recorded -- that is
/// how a parameter is initialised or loaded, and why every handle to it sees
/// the write -- as is anything written while gradients are off, and an integer
/// target, which can carry no gradient to split.
pub fn records_assignment(target: &Tensor, value_requires_grad: bool) -> bool {
    is_grad_enabled()
        && target.dtype().is_float()
        && !(target.requires_grad() && target.is_leaf())
        && (value_requires_grad || target.requires_grad())
}

/// The tensors an assignment is replayed on to learn where it writes: a probe
/// shaped like `target` holding -1, and the flat position of every element of
/// `value`, shaped like `value`.
///
/// Assigning the second into the first with the same key leaves each position
/// of the probe holding the element of the value it received, with whatever
/// broadcasting and repetition the real assignment applies -- a position named
/// twice holds the later write -- and -1 where nothing was written.
pub fn assignment_probe(target: &Tensor, value: &Tensor) -> (Tensor, Tensor) {
    let probe = Tensor::new(
        Arc::new(TensorData::from_vec(
            vec![-1i64; target.numel()],
            DataType::Int64,
            target.device(),
        )),
        target.shape().clone(),
        DataType::Int64,
        target.device(),
        false,
    );
    let elements = Tensor::new(
        Arc::new(TensorData::from_vec(
            (0..value.numel() as i64).collect::<Vec<i64>>(),
            DataType::Int64,
            value.device(),
        )),
        value.shape().clone(),
        DataType::Int64,
        value.device(),
        false,
    );
    (probe, elements)
}

/// Record `result` as the assignment of `value` into `target`.
///
/// `result` is the assignment carried out on a detached copy of `target`, so it
/// has an identity of its own and `target` keeps its node: whatever was computed
/// from the old values still has them. `probe` is the first of
/// [`assignment_probe`]'s tensors after the same assignment was replayed on it.
pub fn record_assignment(
    target: &Tensor,
    value: &Tensor,
    probe: &Tensor,
    result: Tensor,
) -> Result<Tensor> {
    let slots = probe.data().as_i64_slice().ok_or_else(|| {
        MinitensorError::internal_error("an assignment probe must be an int64 tensor")
    })?;
    let written = slots
        .iter()
        .enumerate()
        .filter_map(|(position, &element)| (element >= 0).then_some((position, element as usize)))
        .collect();
    let target_id = target.requires_grad().then(|| target.id());
    let value_part = value
        .requires_grad()
        .then(|| (value.id(), value.shape().clone(), value.dtype()));
    let input_ids = target_id
        .into_iter()
        .chain(value_part.as_ref().map(|(id, _, _)| *id))
        .collect();
    let grad_fn = Arc::new(AssignBackward {
        input_ids,
        target: target_id,
        value: value_part,
        shape: result.shape().clone(),
        written,
    });
    with_grad_fn(result.requires_grad_(true), grad_fn)
}

/// Gradient function for an assignment into a tensor; see [`record_assignment`].
///
/// The result's gradient splits between the two inputs by position. Where the
/// assignment wrote, it goes to the element of the value that position holds --
/// summed where one element was broadcast to several positions -- and none goes
/// to the target, whose old value there no longer reaches the result. Everywhere
/// else it goes to the target unchanged.
pub struct AssignBackward {
    input_ids: SmallVec<[TensorId; 2]>,
    target: Option<TensorId>,
    value: Option<(TensorId, Shape, DataType)>,
    shape: Shape,
    /// `(position in the result, element of the value it holds)` for every
    /// position the assignment wrote.
    written: Vec<(usize, usize)>,
}

impl GradientFunction for AssignBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = grad_output.contiguous()?;
        let (dtype, device) = (grad.dtype(), grad.device());
        let tensor = |data: TensorData, shape: &Shape| {
            Tensor::new(Arc::new(data), shape.clone(), dtype, device, false)
        };
        let mut gradients = FxHashMap::default();

        macro_rules! split {
            ($ty:ty, $slice:ident) => {{
                let flowing = grad.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to read grad_output for assignment")
                })?;
                if let Some(target) = self.target {
                    let mut kept = flowing.to_vec();
                    for &(position, _) in &self.written {
                        kept[position] = 0.0;
                    }
                    let kept = tensor(TensorData::from_vec(kept, dtype, device), &self.shape);
                    accumulate_grad(&mut gradients, target, kept)?;
                }
                if let Some((value, shape, value_dtype)) = &self.value {
                    // An element broadcast to several positions receives the
                    // sum of their gradients, rounded once.
                    let mut received = vec![0.0 as $ty; shape.numel()];
                    let scatter = Scatter {
                        chunk: received.len(),
                        rows: self.written.len(),
                        inner: 1,
                        own: true,
                        mean: false,
                    };
                    add_scattered(&mut received, scatter, |_, i, _| {
                        let (position, element) = self.written[i];
                        (element, flowing[position])
                    });
                    let received = tensor(TensorData::from_vec(received, dtype, device), shape);
                    accumulate_grad(&mut gradients, *value, received.astype(*value_dtype)?)?;
                }
            }};
        }

        match dtype {
            DataType::Float32 => split!(f32, as_f32_slice),
            DataType::Float64 => split!(f64, as_f64_slice),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "assignment backward only supported for floating point tensors",
                ));
            }
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for basic indexing (`tensor[...]` via [`Tensor::index`]).
///
/// The backward writes the gradient back through the forward's own copy plan,
/// run by run, into zeros. Assumes contiguous input storage, which always holds
/// at the Python boundary where indexing is applied.
pub struct IndexBackward {
    pub input_id: TensorId,
    pub input_shape: Shape,
    pub(crate) plan: crate::tensor::SelectionPlan,
}

impl GradientFunction for IndexBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut grad_data = TensorData::zeros_on_device(
            self.input_shape.numel(),
            grad_output.dtype(),
            grad_output.device(),
        );

        macro_rules! scatter {
            ($slice:ident, $mut_slice:ident) => {{
                let go = grad_output.data().$slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to read grad_output for index backward")
                })?;
                let gi = grad_data.$mut_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to write grad for index backward")
                })?;
                self.plan.scatter(go, gi);
            }};
        }

        match grad_output.dtype() {
            DataType::Float32 => scatter!(as_f32_slice, as_f32_slice_mut),
            DataType::Float64 => scatter!(as_f64_slice, as_f64_slice_mut),
            _ => {
                return Err(MinitensorError::invalid_operation(
                    "index backward only supported for floating point tensors",
                ));
            }
        }

        let grad_input = Tensor::new(
            Arc::new(grad_data),
            self.input_shape.clone(),
            grad_output.dtype(),
            grad_output.device(),
            false,
        );
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for `scatter_add`, and for a scattered sum that leaves
/// the destination's own value out.
///
/// `out = input.clone(); out[index] += src`, so the input passes its gradient
/// through untouched — every original value still contributes exactly once —
/// while each source element collects the gradient at the slot it was added to.
/// Duplicate indices need no special handling: addition is linear, so several
/// sources landing on one slot all see that slot's gradient.
///
/// A sum that does not count the destination itself holds only what arrived
/// wherever anything did, so the input's value there no longer reaches the
/// result and its gradient there is zero: `replaced` marks those slots.
pub struct ScatterAddBackward {
    /// [input, src]. Both must be listed: the engine walks this to reach each
    /// operand's own grad_fn, so omitting `src` silently truncates the graph
    /// whenever `src` is computed rather than a leaf.
    pub input_ids: [TensorId; 2],
    /// Which of [input, src] need a gradient; each half is skipped when frozen.
    pub input_requires_grad: [bool; 2],
    pub src_shape: Shape,
    pub dim: usize,
    pub indices: Vec<i64>,
    /// For a sum that left the destination's own value out: per slot, a
    /// writer that reached it, or `usize::MAX` for a slot nothing reached.
    pub replaced: Option<Vec<usize>>,
}

impl GradientFunction for ScatterAddBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();

        if self.input_requires_grad[0] {
            let kept = match &self.replaced {
                Some(writers) => crate::ops::shape_ops::mask_overwritten(grad_output, writers)?,
                None => grad_output.clone(),
            };
            accumulate_grad(&mut gradients, self.input_ids[0], kept)?;
        }

        if self.input_requires_grad[1] {
            let dims = grad_output.shape().dims();
            let inner: usize = dims[self.dim + 1..].iter().product();
            let src_grad = crate::ops::shape_ops::gather_grad_for_src(
                grad_output,
                &self.src_shape,
                inner,
                dims[self.dim],
                self.src_shape.dims()[self.dim],
                &self.indices,
                None,
            )?;
            accumulate_grad(&mut gradients, self.input_ids[1], src_grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for `scatter`.
///
/// Overwriting, unlike accumulating, severs the dependency: a slot that was
/// written no longer depends on the input's original value there, and when two
/// indices name the same slot only the surviving writer affected the output.
/// `winners` records which one that was, so both halves of the gradient stay
/// exact even with duplicate indices.
pub struct ScatterBackward {
    /// [input, src]; see [`ScatterAddBackward`] on why both belong here.
    pub input_ids: [TensorId; 2],
    pub input_requires_grad: [bool; 2],
    pub src_shape: Shape,
    pub dim: usize,
    pub inner: usize,
    pub input_dim: usize,
    pub index_dim: usize,
    pub indices: Vec<i64>,
    /// Per destination slot, the index-axis position that wrote it last, or
    /// `usize::MAX` where nothing did.
    pub winners: Vec<usize>,
}

impl GradientFunction for ScatterBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();

        if self.input_requires_grad[0] {
            let masked = crate::ops::shape_ops::mask_overwritten(grad_output, &self.winners)?;
            accumulate_grad(&mut gradients, self.input_ids[0], masked)?;
        }

        if self.input_requires_grad[1] {
            let src_grad = crate::ops::shape_ops::gather_grad_for_src(
                grad_output,
                &self.src_shape,
                self.inner,
                self.input_dim,
                self.index_dim,
                &self.indices,
                Some(&self.winners),
            )?;
            accumulate_grad(&mut gradients, self.input_ids[1], src_grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

pub(crate) fn repeat_interleave_backward_impl(
    grad_output: &Tensor,
    input_shape: &[usize],
    repeats: &[usize],
    dim: usize,
) -> Result<Tensor> {
    if dim >= input_shape.len() {
        return Err(MinitensorError::dim_out_of_range(
            dim as isize,
            input_shape.len(),
        ));
    }

    let dim_size = input_shape[dim];
    if repeats.len() != dim_size {
        return Err(MinitensorError::invalid_operation(
            "repeat_interleave backward: repeats must match input dimension size".to_string(),
        ));
    }

    let grad_shape_vec = input_shape.to_vec();
    let grad_shape = Shape::new(grad_shape_vec.clone());
    let numel = grad_shape.numel();
    let dtype = grad_output.dtype();
    let device = grad_output.device();
    let total_repeats: usize = repeats.iter().sum();

    let inner: usize = if dim + 1 >= input_shape.len() {
        1
    } else {
        input_shape[dim + 1..].iter().product()
    };
    let outer: usize = if dim == 0 {
        1
    } else {
        input_shape[..dim].iter().product()
    };

    if numel == 0 || total_repeats == 0 || inner == 0 || outer == 0 {
        return Ok(Tensor::zeros(
            Shape::new(grad_shape_vec),
            dtype,
            device,
            false,
        ));
    }

    let output_dims = grad_output.shape().dims();
    if output_dims.len() != input_shape.len() || output_dims[dim] != total_repeats {
        return Err(MinitensorError::shape_mismatch(
            input_shape.to_vec(),
            output_dims.to_vec(),
        ));
    }

    macro_rules! repeat_interleave_backward_impl_inner {
        ($ty:ty, $slice:ident, $from_vec:ident) => {{
            let src = grad_output.data().$slice().ok_or_else(|| {
                MinitensorError::invalid_operation(
                    "repeat_interleave backward: gradient tensor must be contiguous".to_string(),
                )
            })?;
            let mut dst = vec![<$ty>::default(); numel];
            let chunk = total_repeats * inner;
            let span = dim_size * inner;
            par_out_chunks(&mut dst, span, &|start, dst_chunk| {
                let mut src_offset = (start / span) * chunk;
                for (i, &rep) in repeats.iter().enumerate() {
                    if rep == 0 {
                        continue;
                    }
                    let dst_start = i * inner;
                    let dst_slice = &mut dst_chunk[dst_start..dst_start + inner];
                    for _ in 0..rep {
                        let src_slice = &src[src_offset..src_offset + inner];
                        dst_slice.iter_mut().zip(src_slice.iter()).for_each(
                            |(dst_val, &src_val)| {
                                *dst_val += src_val;
                            },
                        );
                        src_offset += inner;
                    }
                }
            });
            TensorData::$from_vec(dst, device)
        }};
    }

    // A float element repeated several times receives the sum of its
    // copies' gradients, rounded once: its copies are the rows that reach it.
    macro_rules! summed_copies {
        ($ty:ty, $slice:ident, $from_vec:ident) => {{
            let src = grad_output.data().$slice().ok_or_else(|| {
                MinitensorError::invalid_operation(
                    "repeat_interleave backward: gradient tensor must be contiguous".to_string(),
                )
            })?;
            let row_of: Vec<usize> = repeats
                .iter()
                .enumerate()
                .flat_map(|(row, &copies)| std::iter::repeat_n(row, copies))
                .collect();
            let mut dst = vec![<$ty>::default(); numel];
            add_scattered_rows(&mut dst, src, inner, dim_size, &row_of);
            TensorData::$from_vec(dst, device)
        }};
    }

    let data = match dtype {
        DataType::Float32 => summed_copies!(f32, as_f32_slice, from_vec_f32),
        DataType::Float64 => summed_copies!(f64, as_f64_slice, from_vec_f64),
        DataType::Int32 => repeat_interleave_backward_impl_inner!(i32, as_i32_slice, from_vec_i32),
        DataType::Int64 => repeat_interleave_backward_impl_inner!(i64, as_i64_slice, from_vec_i64),
        DataType::Bool => {
            return Ok(Tensor::zeros(grad_shape, dtype, device, false));
        }
    };

    Ok(Tensor::new(
        Arc::new(data),
        grad_shape,
        dtype,
        device,
        false,
    ))
}
/// Gradient function for expand operation which reduces broadcasted gradients
pub struct ExpandBackward {
    pub input_shape: Vec<usize>,
    pub input_id: TensorId,
}
impl GradientFunction for ExpandBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let shape = Shape::new(self.input_shape.clone());
        let grad_input = reduce_gradient_for_broadcasting(grad_output, &shape)?;
        gradients.insert(self.input_id, grad_input);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for reshape operation
/// Gradient of [`crate::ops::shape_ops::pad`].
///
/// Padding sends each output position to an input position or to nothing, so
/// the gradient sends each output gradient back the same way -- and *adds*,
/// because reflect and replicate send many output positions to one input. A
/// replicated edge that was copied five times has five gradients arriving at
/// it, and dropping four of them would be a silent under-count of exactly the
/// elements padding touched. Constant padding is the case where nothing
/// accumulates: its map is injective and the positions with no source
/// contribute nothing at all.
///
/// The map is the one the forward built, carried here rather than rebuilt, so
/// the two cannot disagree about where anything came from.
pub struct PadBackward {
    pub input_shape: Vec<usize>,
    /// The same walk the forward used, kept rather than a position-per-element
    /// map: the map was sixteen bytes an *output* element and stayed alive in
    /// the graph, which on a padded four-million-element tensor was 64MB held
    /// for the length of a backward pass.
    pub plan: crate::ops::shape_ops::PadPlan,
    pub input_id: TensorId,
    pub ids: [TensorId; 1],
}

impl GradientFunction for PadBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        let shape = Shape::new(self.input_shape.clone());
        let numel = shape.numel();
        let grad = grad_output.contiguous()?;
        let mut data =
            crate::tensor::TensorData::zeros_on_device(numel, grad.dtype(), grad.device());

        // Serial: the scatter is many-to-one, so parallel writers would race on
        // the shared edge elements. It is one pass over the padded tensor.
        macro_rules! scatter {
            ($accessor:ident, $accessor_mut:ident) => {{
                let src = grad.data().$accessor().ok_or_else(|| {
                    MinitensorError::internal_error("pad backward: unexpected gradient dtype")
                })?;
                let dst = data.$accessor_mut().ok_or_else(|| {
                    MinitensorError::internal_error("pad backward: unexpected output dtype")
                })?;
                self.plan.gather(src, dst);
            }};
        }

        match grad.dtype() {
            crate::tensor::DataType::Float32 => scatter!(as_f32_slice, as_f32_slice_mut),
            crate::tensor::DataType::Float64 => scatter!(as_f64_slice, as_f64_slice_mut),
            other => {
                return Err(MinitensorError::internal_error(format!(
                    "pad backward: {other:?} tensors carry no gradient"
                )));
            }
        }

        let grad_input = Tensor::new(
            std::sync::Arc::new(data),
            shape,
            grad.dtype(),
            grad.device(),
            false,
        );
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.ids
    }
}

pub struct ReshapeBackward {
    pub input_shape: Vec<usize>,
    pub input_id: TensorId,
}
impl GradientFunction for ReshapeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // Reshape gradient: reshape back to original shape
        let original_shape = Shape::new(self.input_shape.clone());
        let grad_input = crate::ops::shape_ops::reshape(grad_output, original_shape)?;
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}
/// Gradient function for a dtype conversion between two float types.
///
/// A cast is the identity on values, so its gradient is the identity too --
/// carried back to whatever precision the input was held in. Only float-to-float
/// conversions get one: an integer or bool result cannot carry a gradient at
/// all, and [`Tensor::astype`] marks those as not requiring one rather than
/// producing a tensor that claims to and then delivers nothing.
pub struct AstypeBackward {
    pub input_id: TensorId,
    pub input_dtype: DataType,
}
impl GradientFunction for AstypeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);
        accumulate_grad(
            &mut gradients,
            self.input_id,
            grad_output.astype(self.input_dtype)?,
        )?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for repeat_interleave operation
pub struct RepeatInterleaveBackward {
    pub input_shape: Vec<usize>,
    pub repeats: Vec<usize>,
    pub input_id: TensorId,
    pub dim: usize,
}
impl GradientFunction for RepeatInterleaveBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad_input = repeat_interleave_backward_impl(
            grad_output,
            &self.input_shape,
            &self.repeats,
            self.dim,
        )?;

        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient of [`crate::ops::scatter_reduce`] for the four reductions that
/// `scatter` and `scatter_add` do not cover.
///
/// All four need to know what arrived where, which the forward does not keep,
/// so they share one recomputation rather than four near-copies of the same
/// walk. The input tensor is kept because `prod` and the extrema need to know
/// what the destination held, not merely what it ended up as.
pub struct ScatterReduceBackward {
    pub input_ids: [TensorId; 2],
    pub input_requires_grad: [bool; 2],
    pub input: Tensor,
    pub src: Tensor,
    pub output: Tensor,
    pub layout: crate::ops::ScatterLayout,
    pub outer: usize,
    pub reduce: crate::ops::Reduction,
    pub include_self: bool,
}

impl GradientFunction for ScatterReduceBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let (for_input, for_src) = crate::ops::scatter_reduce_backward(
            &self.input,
            &self.src,
            &self.output,
            grad_output,
            &self.layout,
            self.outer,
            self.reduce,
            self.include_self,
            self.input_requires_grad,
        )?;
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);
        if let Some(gradient) = for_input {
            accumulate_grad(&mut gradients, self.input_ids[0], gradient)?;
        }
        if let Some(gradient) = for_src {
            accumulate_grad(&mut gradients, self.input_ids[1], gradient)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}
