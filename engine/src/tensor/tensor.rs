// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The core `Tensor` type: its fields, constructors, and the method impls
//! grouped by concern (core metadata and autograd storage, math ops, indexing,
//! dtype casts, and formatting). Kept in one module so every method retains
//! access to `Tensor`'s private fields; everything public is re-exported up to
//! `crate::tensor`.

pub use crate::tensor::dtype::{DataType, TensorElement};
pub use crate::tensor::shape::{Shape, Strides};
pub use crate::tensor::storage::{DataMut, TensorData};

use crate::ops::map::{
    BINARY_PAR_THRESHOLD as CAST_PAR_THRESHOLD, PAR_CHUNK, PAR_THRESHOLD, par_any_chunk,
    par_out_chunks, unary_map, unary_map_threshold,
};
use crate::{
    autograd::{self, GradientFunction, IdentityBackward, TensorId},
    device::Device,
    error::{MinitensorError, Result},
    ops::{
        arithmetic::add,
        reduction::{QuantileInterpolation, QuantileRule},
    },
};

use std::{borrow::Cow, mem::MaybeUninit, sync::Arc};

// ===== core: struct definition, constructors, autograd storage =====
/// Core tensor structure for minitensor.
///
/// # Layout invariant
///
/// A tensor's storage always holds its elements in contiguous logical
/// (row-major) order. Every kernel in the engine relies on this: they fetch
/// `data().as_*_slice()` and index it directly, and several size their work
/// from the buffer length rather than the shape. A non-contiguous view would
/// therefore not merely be slow — it would silently read the wrong elements.
///
/// Operations that would otherwise produce a strided view ([`Self::expand`])
/// materialise it instead. If a stride-aware execution path is ever added,
/// [`Self::contiguous`] is the choke point that must be threaded through the
/// kernels first.
#[derive(Clone)]
pub struct Tensor {
    /// Tensor data storage
    data: Arc<TensorData>,
    /// Tensor shape (dimensions)
    shape: Shape,
    /// Memory strides for each dimension. See the layout invariant above:
    /// these are always the contiguous strides for `shape`.
    strides: Strides,
    /// Data type of tensor elements
    dtype: DataType,
    /// Device where tensor is stored
    device: Device,
    /// Whether this tensor requires gradient computation
    requires_grad: bool,
    /// Gradient function for automatic differentiation
    grad_fn: Option<Arc<dyn GradientFunction>>,
    /// Stored gradient for this tensor
    grad: Option<Arc<Tensor>>,
    /// Unique identifier for this tensor
    tensor_id: TensorId,
}

/// Releasing a gradient chain without recursing down it.
///
/// A tensor owns its `grad_fn`, the `grad_fn` owns the tensors it saved, and
/// each of those owns its own `grad_fn`: a graph is a chain of ownership as
/// long as the computation. Dropping the head dropped the whole chain
/// recursively, one set of stack frames per operation, so a loop of a hundred
/// thousand multiplies ran fine forward and backward and then crashed the
/// interpreter when its result was released.
///
/// Instead, a dropped tensor hands its `grad_fn` to a per-thread queue, and
/// the outermost drop on the thread empties it in a loop. Releasing one queued
/// function drops the tensors it saved, which only queue their own functions
/// and return, so the stack stays one level deep however long the chain is.
/// Tensors with no `grad_fn` -- everything built outside recording -- never
/// touch the queue.
mod chain_release {
    use crate::autograd::GradientFunction;
    use std::cell::{Cell, RefCell};
    use std::sync::Arc;

    struct Queue {
        pending: RefCell<Vec<Arc<dyn GradientFunction>>>,
        draining: Cell<bool>,
    }

    thread_local! {
        static QUEUE: Queue = const {
            Queue {
                pending: RefCell::new(Vec::new()),
                draining: Cell::new(false),
            }
        };
    }

    pub(super) fn release(grad_fn: Arc<dyn GradientFunction>) {
        release_all(std::iter::once(grad_fn));
    }

    pub(super) fn release_all(grad_fns: impl IntoIterator<Item = Arc<dyn GradientFunction>>) {
        let mut grad_fns = grad_fns.into_iter().peekable();
        if grad_fns.peek().is_none() {
            return;
        }
        // During thread teardown the queue may already be gone. The closure is
        // then dropped unrun, taking the functions with it: an ordinary drop,
        // which is the only option left and still releases the chain.
        let _ = QUEUE.try_with(move |queue| {
            queue.pending.borrow_mut().extend(grad_fns);
            if queue.draining.replace(true) {
                // An outer drop on this thread is emptying the queue already.
                return;
            }
            loop {
                // Popped in its own statement so the borrow has ended before
                // the drop, which may push more.
                let next = queue.pending.borrow_mut().pop();
                match next {
                    Some(function) => drop(function),
                    None => break,
                }
            }
            queue.draining.set(false);
        });
    }
}

#[cfg(test)]
mod chain_release_tests {
    use super::*;

    #[test]
    fn a_long_gradient_chain_is_released_without_recursing_down_it() {
        // Two hundred thousand multiplies, each saving the one before it. On a
        // test thread's 2MB stack the recursive drop this replaces overflowed
        // well before the end of the chain.
        let leaf = Tensor::ones(Shape::new(vec![1]), DataType::Float32, Device::cpu(), true);
        let scale = Tensor::ones(Shape::new(vec![1]), DataType::Float32, Device::cpu(), false);
        let mut head = leaf.clone();
        for _ in 0..200_000 {
            head = crate::ops::arithmetic::mul(&head, &scale).unwrap();
        }
        drop(head);
        crate::autograd::clear_graph().unwrap();
    }
}

/// Drop gradient functions through the queue a tensor's own drop uses, so a
/// long chain of them is released without recursing down it.
pub(crate) fn release_grad_fns(grad_fns: impl IntoIterator<Item = Arc<dyn GradientFunction>>) {
    chain_release::release_all(grad_fns);
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if let Some(grad_fn) = self.grad_fn.take() {
            chain_release::release(grad_fn);
        }
    }
}

/// Index specification for tensor slicing and indexing
#[derive(Clone, Copy, Debug)]
pub enum TensorIndex {
    /// Select a single index along the dimension
    Index(usize),
    /// Select a range with optional step (step defaults to 1)
    Slice {
        start: usize,
        end: usize,
        step: usize,
    },
}

/// How to copy a basic-indexing selection out of a contiguous tensor.
///
/// A selection's trailing dimensions are very often contiguous in the source --
/// a row slice `x[a:b]` takes whole rows, `x[:, :k]` takes a prefix of each --
/// so the copy runs in blocks of `contig` elements and only the leading
/// dimensions need walking. Those are walked with an odometer, advanced by
/// addition.
///
/// The previous form recomputed every element's source index from scratch, with
/// a division and a modulo per dimension. For a 2000x256 row slice that is two
/// million integer divisions to move two megabytes, and it made `x[a:b]` 14x
/// slower than the `narrow` that produces exactly the same tensor.
pub(crate) struct SelectionPlan {
    /// Elements per run.
    contig: usize,
    /// Source-index step between consecutive elements of a run: 1 when the
    /// run is a contiguous block, more when the innermost selected axis is
    /// stepped over or is not the source's innermost -- `x[:, ::2]`, `x[:, 5]`.
    inner_step: usize,
    /// Number of runs, i.e. the product of the leading (walked) dimensions.
    runs: usize,
    /// Sizes of the walked dimensions, outermost first.
    outer_dims: Vec<usize>,
    /// Source-index increment for one step along each walked dimension.
    outer_steps: Vec<usize>,
    /// Source index of the first run.
    base: usize,
}

impl SelectionPlan {
    pub(crate) fn new(
        shape_dims: &[usize],
        strides: &[usize],
        offset: usize,
        out_dims: &[usize],
        orig_dim_map: &[usize],
        starts: &[usize],
        steps: &[usize],
    ) -> Self {
        let ndim_out = out_dims.len();

        // Grow the contiguous run from the innermost output dimension outwards.
        // A dimension joins it if it is unit-step and sits immediately inside
        // the dimension already taken, `expected_orig` tracking the latter --
        // an integer-indexed dimension in between breaks adjacency, so the run
        // always covers a suffix of the original dimensions.
        //
        // A partially selected dimension can still join, but ends the run. It
        // is safe to include because everything already in the run is selected
        // whole (that is what the trailing break enforces), so the dimension's
        // slabs are the entire inner extent and therefore adjacent in memory:
        // a contiguous range of them is one block. This is what turns a row
        // slice like `x[100:2100]` into a single copy rather than one per row.
        // A *second* partial dimension would not be contiguous, and the break
        // is what stops the run before reaching one.
        let mut contig = 1usize;
        let mut run_dims = 0usize;
        let mut expected_orig = shape_dims.len();
        for j in (0..ndim_out).rev() {
            let od = orig_dim_map[j];
            if steps[j] != 1 || od + 1 != expected_orig {
                break;
            }
            contig *= out_dims[j];
            expected_orig = od;
            run_dims += 1;
            if out_dims[j] != shape_dims[od] {
                break;
            }
        }

        // Where not even the innermost output dimension is contiguous, it is
        // still a run -- a strided one. Taken one element at a time, as runs
        // of one, `x[:, ::2]` of a 2048x2048 float32 matrix made four million
        // one-element copies.
        let mut inner_step = 1;
        if run_dims == 0 && ndim_out > 0 {
            let j = ndim_out - 1;
            contig = out_dims[j];
            inner_step = steps[j] * strides[orig_dim_map[j]];
            run_dims = 1;
        }

        // Every selection's start contributes a fixed offset; only the walked
        // dimensions then move.
        let mut base = offset;
        for j in 0..ndim_out {
            base += starts[j] * strides[orig_dim_map[j]];
        }

        let walked = ndim_out - run_dims;
        let outer_dims = out_dims[..walked].to_vec();
        let outer_steps = (0..walked)
            .map(|j| steps[j] * strides[orig_dim_map[j]])
            .collect();
        let runs = outer_dims.iter().product();

        Self {
            contig,
            inner_step,
            runs,
            outer_dims,
            outer_steps,
            base,
        }
    }

    /// Source index of the run at position `run`, plus the odometer reading
    /// that produced it, so a walk can continue from there by addition alone.
    ///
    /// This is the only place a division happens, and it runs once per parallel
    /// band rather than once per run.
    fn seek(&self, run: usize) -> (usize, Vec<usize>) {
        let mut coord = vec![0usize; self.outer_dims.len()];
        let mut rem = run;
        let mut src = self.base;
        for j in (0..self.outer_dims.len()).rev() {
            let size = self.outer_dims[j];
            coord[j] = rem % size;
            rem /= size;
            src += coord[j] * self.outer_steps[j];
        }
        (src, coord)
    }

    /// Copy the runs that fill `output`, starting from run index `first`.
    #[inline]
    fn copy_runs<T: Copy>(&self, input: &[T], output: &mut [MaybeUninit<T>], first: usize) {
        let (mut src, mut coord) = self.seek(first);
        for dst in output.chunks_mut(self.contig) {
            if self.inner_step != 1 {
                let column = input[src..].iter().step_by(self.inner_step);
                for (slot, &value) in dst.iter_mut().zip(column) {
                    slot.write(value);
                }
            } else if self.contig < 8 {
                // A call to `memcpy` costs more than a short run's copy.
                for (slot, &value) in dst.iter_mut().zip(&input[src..src + self.contig]) {
                    slot.write(value);
                }
            } else {
                dst.write_copy_of_slice(&input[src..src + self.contig]);
            }
            self.advance(&mut coord, &mut src);
        }
    }

    /// Step the odometer to the next run, moving `src` with it.
    #[inline]
    fn advance(&self, coord: &mut [usize], src: &mut usize) {
        for j in (0..coord.len()).rev() {
            coord[j] += 1;
            *src += self.outer_steps[j];
            if coord[j] < self.outer_dims[j] {
                break;
            }
            *src -= coord[j] * self.outer_steps[j];
            coord[j] = 0;
        }
    }

    /// The selection's gradient: `grad` written back to the positions the
    /// selection read, in `input`, which the caller has zeroed.
    ///
    /// A basic selection reads each position at most once -- every step is
    /// positive and an integer index removes its dimension -- so the runs are
    /// written rather than accumulated. Each run goes back as a block, where
    /// the gradient used to recompute every element's position with a
    /// division and a modulo per dimension.
    pub(crate) fn scatter<T: Copy>(&self, grad: &[T], input: &mut [T]) {
        if self.contig == 0 || self.runs == 0 {
            return;
        }
        let (mut dst, mut coord) = self.seek(0);
        for run in grad.chunks(self.contig) {
            if self.inner_step != 1 {
                let column = input[dst..].iter_mut().step_by(self.inner_step);
                for (slot, &value) in column.zip(run) {
                    *slot = value;
                }
            } else if run.len() < 8 {
                for (slot, &value) in input[dst..dst + run.len()].iter_mut().zip(run) {
                    *slot = value;
                }
            } else {
                input[dst..dst + run.len()].copy_from_slice(run);
            }
            self.advance(&mut coord, &mut dst);
        }
    }

    /// The selection, into a fresh buffer of `numel` elements.
    ///
    /// Written once. The buffer used to be zeroed first and then overwritten,
    /// which for `x[1:]` of a 2048x2048 float32 matrix was a 16MB memset in
    /// front of the 16MB copy.
    fn gather<T: Copy + Send + Sync>(&self, input: &[T], numel: usize) -> Vec<T> {
        // SAFETY: every path writes every element: the runs tile the output
        // exactly, and a single contiguous run is copied whole, in one piece
        // or in chunks that tile it.
        unsafe {
            crate::ops::map::build_vec::<T, _>(numel, |output| {
                if self.contig == 0 || self.runs == 0 {
                    return;
                }
                // One contiguous run is the whole selection as a single block,
                // split across the pool like any other large copy: `x[1:]` of
                // that matrix took 2.4ms on one core, against 1.4 for `clone`.
                if self.runs == 1 && self.inner_step == 1 {
                    let block = &input[self.base..self.base + self.contig];
                    if output.len() < PAR_THRESHOLD {
                        output.write_copy_of_slice(block);
                    } else {
                        let chunk = (block.len() / crate::parallel::current_num_threads().max(1))
                            .max(1 << 16);
                        par_out_chunks(output, chunk, &|start, dst| {
                            dst.write_copy_of_slice(&block[start..start + dst.len()]);
                        });
                    }
                    return;
                }

                if output.len() < PAR_THRESHOLD {
                    self.copy_runs(input, output, 0);
                    return;
                }

                // One strided run -- `x[::2]` of a vector -- is split the same
                // way: the bands below are whole runs, so a single run went to
                // one core however long it was, and took seven times the
                // contiguous `x[1:]` of the same length.
                if self.runs == 1 {
                    let step = self.inner_step;
                    let chunk =
                        (self.contig / crate::parallel::current_num_threads().max(1)).max(1 << 16);
                    par_out_chunks(output, chunk, &|start, dst| {
                        let column = input[self.base + start * step..].iter().step_by(step);
                        for (slot, &value) in dst.iter_mut().zip(column) {
                            slot.write(value);
                        }
                    });
                    return;
                }

                // Hand each task a band of whole runs. Seeding its odometer
                // costs one decomposition; every run after that is reached by
                // addition.
                let bands = crate::parallel::current_num_threads().max(1);
                let per_band = self.runs.div_ceil(bands).max(1);
                let band_width = per_band * self.contig;
                par_out_chunks(output, band_width, &|start, dst| {
                    self.copy_runs(input, dst, (start / band_width) * per_band)
                });
            })
        }
    }
}

impl Tensor {
    /// Create a new tensor with the given data, shape, and properties
    #[inline(always)]
    pub fn new(
        data: Arc<TensorData>,
        shape: Shape,
        dtype: DataType,
        device: Device,
        requires_grad: bool,
    ) -> Self {
        let strides = Strides::from_shape(&shape);
        Self {
            data,
            shape,
            strides,
            dtype,
            device,
            // While grad recording is disabled (`no_grad`), newly created
            // tensors never require gradients. Callers that genuinely need a
            // trainable leaf inside a no-grad scope can opt back in with
            // `requires_grad_(true)`, which expresses explicit intent and is
            // not gated. Only a float can carry a gradient at all; see
            // `requires_grad_`.
            requires_grad: requires_grad && dtype.is_float() && autograd::is_grad_enabled(),
            grad_fn: None,
            grad: None,
            tensor_id: TensorId::new(dtype),
        }
    }

    /// A tensor of `values` in `shape`, outside the graph.
    #[inline(always)]
    pub(crate) fn from_vec<T: TensorElement>(values: Vec<T>, shape: Shape, device: Device) -> Self {
        debug_assert_eq!(values.len(), shape.numel(), "values for {shape:?}");
        let data = TensorData::from_vec(values, T::DTYPE, device);
        Self::new(Arc::new(data), shape, T::DTYPE, device, false)
    }

    /// Create a tensor with uninitialized data
    #[inline(always)]
    pub fn empty(shape: Shape, dtype: DataType, device: Device, requires_grad: bool) -> Self {
        let data = Arc::new(TensorData::uninitialized_on_device(
            shape.numel(),
            dtype,
            device,
        ));
        Self::new(data, shape, dtype, device, requires_grad)
    }

    /// Create a tensor filled with zeros
    #[inline(always)]
    pub fn zeros(shape: Shape, dtype: DataType, device: Device, requires_grad: bool) -> Self {
        let data = Arc::new(TensorData::zeros_on_device(shape.numel(), dtype, device));
        Self::new(data, shape, dtype, device, requires_grad)
    }

    /// Create a tensor filled with ones
    #[inline(always)]
    pub fn ones(shape: Shape, dtype: DataType, device: Device, requires_grad: bool) -> Self {
        let data = Arc::new(TensorData::ones_on_device(shape.numel(), dtype, device));
        Self::new(data, shape, dtype, device, requires_grad)
    }

    /// Get the tensor's shape
    #[inline(always)]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Get the tensor's strides
    #[inline(always)]
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Get the tensor's data type
    #[inline(always)]
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    /// Get the tensor's device
    #[inline(always)]
    pub fn device(&self) -> Device {
        self.device
    }

    /// Check if this tensor requires gradients
    #[inline(always)]
    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    /// Get the tensor's unique ID
    #[inline(always)]
    pub fn id(&self) -> TensorId {
        self.tensor_id
    }

    /// Get the number of dimensions
    #[inline(always)]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    /// Get the total number of elements
    #[inline(always)]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Get the size of a specific dimension
    #[inline(always)]
    pub fn size(&self, dim: usize) -> Result<usize> {
        self.shape.size(dim)
    }

    /// Check if the tensor is contiguous in memory
    #[inline(always)]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape)
    }

    /// Get a reference to the tensor data
    #[inline(always)]
    pub fn data(&self) -> &Arc<TensorData> {
        &self.data
    }

    /// The elements of a contiguous tensor of `T`, in row-major order: what a
    /// kernel reads once its caller has seen to the dtype and the layout, and
    /// an internal error where it has not.
    #[inline(always)]
    pub(crate) fn values<T: TensorElement>(&self) -> Result<&[T]> {
        (self.data.as_slice())
            .filter(|_| self.is_contiguous())
            .ok_or_else(|| self.misread(T::DTYPE))
    }

    /// The error of reading a tensor as a contiguous one of `wanted`.
    #[cold]
    fn misread(&self, wanted: DataType) -> MinitensorError {
        let layout = if self.is_contiguous() {
            "contiguous"
        } else {
            "strided"
        };
        MinitensorError::internal_error(format!(
            "a contiguous {wanted} tensor in the CPU's memory was expected, got a {layout} {} one on {}",
            self.dtype, self.device
        ))
    }

    /// Get mutable access to the tensor data.
    ///
    /// Non-leaf tensors (and tensors that do not require gradients) get
    /// copy-on-write semantics: if the storage is shared, it is cloned first
    /// so in-place mutation cannot corrupt other tensors or saved autograd
    /// state.
    ///
    /// Leaf tensors that require gradients (i.e. parameters) are mutated in
    /// place even when the storage is shared, so that optimizer updates stay
    /// visible through every handle to the parameter. That path goes through the
    /// storage layer's interior mutability (see [`DataMut`]) instead of
    /// fabricating a `&mut TensorData` from the shared `Arc`.
    #[inline(always)]
    pub(crate) fn data_mut(&mut self) -> DataMut<'_> {
        let needs_detach = self.grad_fn.is_some() || !self.requires_grad;
        if needs_detach {
            if Arc::get_mut(&mut self.data).is_none() {
                let cloned = self.data.as_ref().clone_data();
                self.data = Arc::new(cloned);
            }
            return DataMut::Unique(
                Arc::get_mut(&mut self.data).expect("Tensor data should be uniquely owned"),
            );
        }
        // Take the exclusive path whenever the storage is uniquely owned.
        if Arc::get_mut(&mut self.data).is_some() {
            return DataMut::Unique(Arc::get_mut(&mut self.data).expect("uniqueness just checked"));
        }
        DataMut::Shared(self.data.as_ref())
    }

    /// Mutable access that writes through shared storage whether or not this
    /// tensor requires a gradient.
    ///
    /// For a layer's parameter, which every handle to it -- an optimizer's
    /// among them -- has to keep seeing. `data_mut` gives a frozen parameter
    /// storage of its own on its first write, and a handle taken before that
    /// then updates storage the layer no longer reads once it is unfrozen.
    /// The caller upholds [`DataMut`]'s contract, including that no pending
    /// backward pass reads the old values.
    pub(crate) fn data_mut_through(&mut self) -> DataMut<'_> {
        debug_assert!(self.grad_fn.is_none(), "only a leaf is written through");
        if Arc::get_mut(&mut self.data).is_some() {
            return DataMut::Unique(Arc::get_mut(&mut self.data).expect("uniqueness just checked"));
        }
        DataMut::Shared(self.data.as_ref())
    }

    /// Whether a write into this tensor's storage would be seen through nothing
    /// else: no other tensor or export holds it, and it is not the memory of an
    /// array, which shares it through a single handle.
    pub(crate) fn is_alone_in_storage(&self) -> bool {
        Arc::strong_count(&self.data) == 1 && !self.data.is_foreign()
    }

    /// Create a deep copy of the tensor data while preserving autograd history.
    #[inline]
    pub fn deep_clone(&self) -> Result<Self> {
        let data = Arc::new(self.data.as_ref().clone_data());
        let mut cloned = Tensor::new(
            data,
            self.shape.clone(),
            self.dtype,
            self.device,
            self.requires_grad,
        );

        if self.requires_grad {
            let grad_fn = Arc::new(IdentityBackward {
                input_id: self.tensor_id,
            });
            cloned = autograd::with_grad_fn(cloned, grad_fn)?;
        }

        Ok(cloned)
    }

    /// Gather a strided view over this tensor's storage into a fresh
    /// contiguous buffer.
    ///
    /// `dims`/`strides` describe the view in elements; a stride of 0 repeats
    /// the element, which is how [`Self::expand`] materialises broadcast axes.
    /// Every output element is written exactly once (no zeroing pass) and the
    /// walk parallelises above the map threshold.
    fn gather_view(&self, dims: &[usize], strides: &[usize], context: &str) -> Result<TensorData> {
        if !self.device.is_cpu() {
            return Err(MinitensorError::invalid_operation(format!(
                "{context} currently supports only CPU tensors"
            )));
        }

        macro_rules! gather_arm {
            ($accessor:ident, $ty:ty, $label:literal) => {{
                let src = self.data.$accessor().ok_or_else(|| {
                    MinitensorError::invalid_operation(format!(
                        "failed to access {} data for {context}",
                        $label
                    ))
                })?;
                TensorData::from_vec::<$ty>(
                    crate::ops::map::strided_gather(src, dims, strides),
                    self.dtype,
                    self.device,
                )
            }};
        }

        Ok(match self.dtype {
            DataType::Float32 => gather_arm!(as_f32_slice, f32, "float32"),
            DataType::Float64 => gather_arm!(as_f64_slice, f64, "float64"),
            DataType::Int32 => gather_arm!(as_i32_slice, i32, "int32"),
            DataType::Int64 => gather_arm!(as_i64_slice, i64, "int64"),
            DataType::Bool => gather_arm!(as_bool_slice, bool, "bool"),
        })
    }

    /// Materialise the tensor into a contiguous layout.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() && self.data.is_contiguous() {
            return Ok(self.clone());
        }

        let output_data = self.gather_view(
            self.shape.dims(),
            self.strides.as_slice(),
            "contiguous copy",
        )?;

        let mut output = Tensor::new(
            Arc::new(output_data),
            self.shape.clone(),
            self.dtype,
            self.device,
            self.requires_grad,
        );

        // The materialized copy passes gradients straight through to the
        // source tensor (identity backward).
        if self.requires_grad {
            let grad_fn = Arc::new(IdentityBackward {
                input_id: self.tensor_id,
            });
            output = autograd::with_grad_fn(output, grad_fn)?;
        }

        Ok(output)
    }
    /// Set the gradient function for this tensor.
    ///
    /// While grad recording is disabled (`no_grad` scopes and the backward
    /// executor), attaching a gradient function is a no-op so operation
    /// outputs stay leaves; this mirrors the gating in
    /// [`autograd::add_to_graph`], keeping the tensor's metadata and the
    /// graph consistent. Clearing (`None`) is always honoured.
    #[inline(always)]
    pub fn set_grad_fn(&mut self, grad_fn: Option<Arc<dyn GradientFunction>>) {
        if grad_fn.is_some() && !autograd::is_grad_enabled() {
            return;
        }
        self.grad_fn = grad_fn;
    }

    /// Get the gradient function for this tensor
    #[inline(always)]
    pub fn grad_fn(&self) -> Option<&Arc<dyn GradientFunction>> {
        self.grad_fn.as_ref()
    }

    /// Enable gradient computation for this tensor
    #[inline(always)]
    ///
    /// Only a float tensor can require a gradient. An integer or bool one is
    /// left not requiring one, the rule a cast to those dtypes already
    /// follows: marked, it was tracked by some operations and not others, so
    /// `x * x` handed back an integer gradient, `x * 0.5` a result with no
    /// history, and `x ** 2` failed inside the backward pass.
    pub fn requires_grad_(mut self, requires_grad: bool) -> Self {
        self.requires_grad = requires_grad && self.dtype.is_float();
        self
    }

    /// Assign a fresh tensor identifier and clear autograd metadata.
    #[inline(always)]
    pub(crate) fn refresh_autograd_metadata(&mut self) {
        self.tensor_id = TensorId::new(self.dtype);
        self.grad_fn = None;
        self.grad = None;
    }

    /// Get the gradient for this tensor
    #[inline(always)]
    pub fn grad(&self) -> Option<&Arc<Tensor>> {
        self.grad.as_ref()
    }

    /// Get mutable access to the gradient if uniquely owned
    #[inline(always)]
    pub fn grad_mut(&mut self) -> Option<&mut Tensor> {
        self.grad.as_mut().and_then(|g| std::sync::Arc::get_mut(g))
    }

    /// Set the gradient for this tensor
    #[inline(always)]
    pub fn set_grad(&mut self, grad: Option<Tensor>) {
        self.grad = grad.map(Arc::new);
    }

    /// Accumulate gradient for this tensor
    #[inline]
    pub fn accumulate_grad(&mut self, grad: Tensor) -> Result<()> {
        match &self.grad {
            Some(existing) => {
                let sum = add(existing.as_ref(), &grad)?;
                self.grad = Some(Arc::new(sum));
            }
            None => {
                self.grad = Some(Arc::new(grad));
            }
        }
        Ok(())
    }

    /// Clear the gradient for this tensor.
    ///
    /// Only this tensor's gradient is affected — both the copy stored on the
    /// tensor and its entry in the global gradient map. (Earlier versions
    /// wiped every gradient on the thread, so zeroing one tensor silently
    /// cleared unrelated models' gradients.)
    ///
    /// A gradient that exists is zeroed; one that does not is not created.
    /// An optimizer skips a parameter with no gradient and applies one it
    /// finds, so a zero made here for a parameter the next backward pass never
    /// reached -- a frozen layer, an unused branch -- was applied as if that
    /// pass had produced it, and weight decay shrank a parameter that took no
    /// part in the step.
    #[inline(always)]
    pub fn zero_grad(&mut self, set_to_none: bool) {
        autograd::clear_gradient(self);
        if set_to_none {
            self.grad = None;
            return;
        }

        // Replaced by zeros rather than zeroed in place, so anything else
        // holding the old gradient keeps the values it had.
        let Some(existing) = &self.grad else {
            return;
        };
        let zeros = Tensor::zeros(
            existing.shape.clone(),
            existing.dtype,
            existing.device,
            false,
        );
        self.grad = Some(Arc::new(zeros));
    }

    /// Check if this tensor has a gradient
    #[inline(always)]
    pub fn has_grad(&self) -> bool {
        self.grad.is_some()
    }

    /// Perform backward pass from this tensor
    pub fn backward(&self, gradient: Option<Tensor>) -> Result<()> {
        use crate::autograd;

        // If no gradient is provided, create a gradient of ones for scalar tensors
        let grad = match gradient {
            Some(g) => g,
            None => {
                if self.numel() != 1 {
                    return Err(MinitensorError::gradient_error_with_suggestion(
                        format!(
                            "Gradient can only be implicitly created for scalar tensors, and this one has {} elements",
                            self.numel()
                        ),
                        "Reduce it to a scalar first (for example with .sum()), or pass backward() a gradient of the same shape",
                        None,
                    ));
                }
                // Create a tensor of ones with the same shape as self
                Self::ones(self.shape.clone(), self.dtype, self.device, false)
            }
        };

        // Perform backward pass through the computation graph
        autograd::backward(self, Some(grad))
    }
}

impl Tensor {
    /// Create a view of this tensor with a new shape.
    ///
    /// The tensor must be contiguous: a view only reinterprets the existing
    /// buffer, and re-striding a non-contiguous tensor (e.g. the result of
    /// `expand`) would silently associate the new shape with storage that does
    /// not contain the tensor's logical elements. Use [`Self::reshape`] to get
    /// an automatic copy in that case.
    #[inline(always)]
    pub fn view(&self, new_shape: Shape) -> Result<Self> {
        if new_shape.numel() != self.numel() {
            return Err(MinitensorError::shape_mismatch_explained(
                vec![self.numel()],
                vec![new_shape.numel()],
                format!(
                    "a tensor of shape {:?} holds {} elements and cannot be viewed as {:?}, \
                     which holds {}",
                    self.shape.dims(),
                    self.numel(),
                    new_shape.dims(),
                    new_shape.numel()
                ),
            ));
        }

        if !self.is_contiguous() {
            return Err(MinitensorError::invalid_operation(
                "view is not supported for non-contiguous tensors; call contiguous() or reshape() instead",
            ));
        }

        let mut tensor = self.clone();
        tensor.strides = Strides::from_shape(&new_shape);
        tensor.shape = new_shape;
        Ok(tensor)
    }

    /// Reshape the tensor to a new shape.
    ///
    /// Returns a zero-copy view when the tensor is contiguous and materialises
    /// a contiguous copy otherwise. Autograd-aware: a `ReshapeBackward` node is
    /// recorded when the tensor requires grad, so gradients flow back to the
    /// original shape. (A bare [`Self::view`] would keep the input's identity
    /// and grad function, silently routing the caller's gradient into the
    /// *pre-reshape* node — which is how the multi-dim `cross_entropy` wrapper,
    /// `flatten_all`, `squeeze`, and `unsqueeze` used to drop/misroute the
    /// backward pass. The backward pass itself runs under `NoGradGuard`, so this
    /// records nothing when called from inside a gradient kernel.)
    #[inline(always)]
    pub fn reshape(&self, new_shape: Shape) -> Result<Self> {
        crate::ops::shape_ops::reshape(self, new_shape)
    }

    /// Flatten the tensor into a one-dimensional view.
    /// This operation avoids data copies when possible.
    #[inline(always)]
    pub fn flatten_all(&self) -> Result<Self> {
        let len = self.numel();
        self.reshape(Shape::new(vec![len]))
    }

    /// Alias for [`flatten_all`](Self::flatten_all) for backward compatibility.
    #[inline(always)]
    pub fn ravel(&self) -> Result<Self> {
        self.flatten_all()
    }

    /// Transpose two dimensions of the tensor
    #[inline(always)]
    pub fn transpose(&self, dim0: isize, dim1: isize) -> Result<Self> {
        use crate::ops::linalg::transpose;
        transpose(self, dim0, dim1)
    }

    /// Permute tensor dimensions
    #[inline(always)]
    pub fn permute(&self, dims: Vec<isize>) -> Result<Self> {
        use crate::ops::shape_ops::permute;
        permute(self, dims)
    }
}

// ===== math operation methods =====
impl Tensor {
    /// Unary negation
    #[inline(always)]
    pub fn neg(&self) -> Result<Self> {
        use crate::ops::arithmetic::neg;
        neg(self)
    }

    /// Add two tensors element-wise
    #[inline(always)]
    pub fn add(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::arithmetic::add;
        add(self, other)
    }

    /// Element-wise maximum
    #[inline(always)]
    pub fn maximum(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::minmax::maximum;
        maximum(self, other)
    }

    /// Element-wise minimum
    #[inline(always)]
    pub fn minimum(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::minmax::minimum;
        minimum(self, other)
    }

    /// Select elements from self or other based on a boolean condition tensor
    #[inline(always)]
    pub fn where_select(&self, condition: &Tensor, other: &Tensor) -> Result<Self> {
        use crate::ops::selection::where_op;
        where_op(condition, self, other)
    }

    /// Fill elements specified by `mask` with values from `value`.
    #[inline(always)]
    pub fn masked_fill(&self, mask: &Tensor, value: &Tensor) -> Result<Self> {
        crate::ops::selection::masked_fill(self, mask, value)
    }

    /// Fill elements specified by `mask` with a scalar.
    #[inline(always)]
    pub fn masked_fill_scalar(&self, mask: &Tensor, value: f64) -> Result<Self> {
        crate::ops::selection::masked_fill_scalar(self, mask, value)
    }

    /// Dot product between two 1D tensors
    #[inline(always)]
    pub fn dot(&self, other: &Tensor) -> Result<Self> {
        crate::ops::linalg::dot(self, other)
    }

    /// Matrix multiplication
    #[inline(always)]
    pub fn matmul(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::linalg::matmul;
        matmul(self, other)
    }

    /// Batched matrix multiplication specialised for 3D tensors
    #[inline(always)]
    pub fn bmm(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::linalg::bmm;
        bmm(self, other)
    }

    /// Upper triangular part of the tensor's last two dimensions
    #[inline(always)]
    pub fn triu(&self, diagonal: i64) -> Result<Self> {
        use crate::ops::linalg::triu;
        triu(self, diagonal)
    }

    /// Lower triangular part of the tensor's last two dimensions
    #[inline(always)]
    pub fn tril(&self, diagonal: i64) -> Result<Self> {
        use crate::ops::linalg::tril;
        tril(self, diagonal)
    }

    /// Extract a diagonal along two dimensions.
    #[inline(always)]
    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        use crate::ops::linalg::diagonal;
        diagonal(self, offset, dim1, dim2)
    }

    /// Sum the diagonal elements along two dimensions.
    #[inline(always)]
    pub fn trace(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        use crate::ops::linalg::trace;
        trace(self, offset, dim1, dim2)
    }

    /// Sum reduction
    #[inline(always)]
    pub fn sum(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::sum;
        sum(self, dim, keepdim)
    }

    /// NaN-aware sum reduction
    #[inline(always)]
    pub fn nansum(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nansum;
        nansum(self, dim, keepdim)
    }

    /// Log-sum-exp reduction
    #[inline(always)]
    pub fn logsumexp(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::logsumexp;
        logsumexp(self, dim, keepdim)
    }

    /// Vector p-norm reduction
    #[inline(always)]
    pub fn norm(&self, p: f64, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::norm;
        norm(self, p, dim, keepdim)
    }

    /// Product reduction
    #[inline(always)]
    pub fn prod(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::prod;
        prod(self, dim, keepdim)
    }

    /// NaN-aware product reduction
    #[inline(always)]
    pub fn nanprod(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nanprod;
        nanprod(self, dim, keepdim)
    }

    /// Mean reduction
    #[inline(always)]
    pub fn mean(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::mean;
        mean(self, dim, keepdim)
    }

    /// NaN-aware mean reduction
    #[inline(always)]
    pub fn nanmean(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nanmean;
        nanmean(self, dim, keepdim)
    }

    /// Logical all reduction
    #[inline(always)]
    pub fn all(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::all;
        all(self, dim, keepdim)
    }

    /// Logical any reduction
    #[inline(always)]
    pub fn any(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::any;
        any(self, dim, keepdim)
    }

    /// Pad each axis, innermost first. See `ops::shape_ops::pad`.
    pub fn pad(&self, padding: &[usize], mode: &str, value: f64) -> Result<Self> {
        let mode = crate::ops::shape_ops::PadMode::from_name(mode)?;
        crate::ops::shape_ops::pad(self, padding, mode, value)
    }

    /// Indices of every element that counts as true, one row each.
    pub fn nonzero(&self) -> Result<Self> {
        crate::ops::reduction::nonzero(self)
    }

    /// How many elements count as true.
    pub fn count_nonzero(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        crate::ops::reduction::count_nonzero(self, dim, keepdim)
    }

    /// The values a boolean mask selects, as a 1-D tensor.
    pub fn masked_select(&self, mask: &Self) -> Result<Self> {
        crate::ops::reduction::masked_select(self, mask)
    }

    /// Cumulative sum along a dimension
    #[inline(always)]
    pub fn cumsum(&self, dim: isize) -> Result<Self> {
        use crate::ops::reduction::cumsum;
        cumsum(self, dim)
    }

    /// Cumulative product along a dimension
    #[inline(always)]
    pub fn cumprod(&self, dim: isize) -> Result<Self> {
        use crate::ops::reduction::cumprod;
        cumprod(self, dim)
    }

    /// Maximum value
    #[inline(always)]
    pub fn max(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::max;
        max(self, dim, keepdim)
    }

    /// NaN-aware maximum value
    #[inline(always)]
    pub fn nanmax(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nanmax;
        nanmax(self, dim, keepdim)
    }

    /// Minimum value
    #[inline(always)]
    pub fn min(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::min;
        min(self, dim, keepdim)
    }

    /// NaN-aware minimum value
    #[inline(always)]
    pub fn nanmin(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nanmin;
        nanmin(self, dim, keepdim)
    }

    /// Largest value over any set of dimensions, without the index
    #[inline(always)]
    pub fn amax(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        crate::ops::reduction::amax(self, dim, keepdim)
    }

    /// Smallest value over any set of dimensions, without the index
    #[inline(always)]
    pub fn amin(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        crate::ops::reduction::amin(self, dim, keepdim)
    }

    /// Like `amax`, ignoring NaN
    #[inline(always)]
    pub fn nanamax(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        crate::ops::reduction::nanamax(self, dim, keepdim)
    }

    /// Like `amin`, ignoring NaN
    #[inline(always)]
    pub fn nanamin(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        crate::ops::reduction::nanamin(self, dim, keepdim)
    }

    /// Argument of maximum value
    #[inline(always)]
    pub fn argmax(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::argmax;
        argmax(self, dim, keepdim)
    }

    /// Argument of minimum value
    #[inline(always)]
    pub fn argmin(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::argmin;
        argmin(self, dim, keepdim)
    }

    /// NaN-aware argument of maximum value
    #[inline(always)]
    pub fn nanargmax(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nanargmax;
        nanargmax(self, dim, keepdim)
    }

    /// NaN-aware argument of minimum value
    #[inline(always)]
    pub fn nanargmin(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nanargmin;
        nanargmin(self, dim, keepdim)
    }

    /// Maximum values and their indices along a dimension
    #[inline(always)]
    pub fn max_with_indices(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        use crate::ops::reduction::max_with_indices;
        max_with_indices(self, dim, keepdim)
    }

    /// NaN-aware maximum values and their indices along a dimension
    #[inline(always)]
    pub fn nanmax_with_indices(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        use crate::ops::reduction::nanmax_with_indices;
        nanmax_with_indices(self, dim, keepdim)
    }

    /// Minimum values and their indices along a dimension
    #[inline(always)]
    pub fn min_with_indices(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        use crate::ops::reduction::min_with_indices;
        min_with_indices(self, dim, keepdim)
    }

    /// NaN-aware minimum values and their indices along a dimension
    #[inline(always)]
    pub fn nanmin_with_indices(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        use crate::ops::reduction::nanmin_with_indices;
        nanmin_with_indices(self, dim, keepdim)
    }

    /// Median value (optionally along a dimension)
    #[inline(always)]
    pub fn median(&self, dim: Option<isize>, keepdim: bool) -> Result<(Self, Option<Self>)> {
        use crate::ops::reduction::median;
        median(self, dim, keepdim)
    }

    /// Quantile reduction, asked for and read as `rule` says
    #[inline(always)]
    pub fn quantile(
        &self,
        q: f64,
        dim: Option<Vec<isize>>,
        keepdim: bool,
        rule: impl Into<QuantileRule>,
    ) -> Result<Self> {
        use crate::ops::reduction::quantile;
        quantile(self, q, dim, keepdim, rule)
    }

    /// Quantile reduction that ignores NaN values
    #[inline(always)]
    pub fn nanquantile(
        &self,
        q: f64,
        dim: Option<Vec<isize>>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        use crate::ops::reduction::nanquantile;
        nanquantile(self, q, dim, keepdim, interpolation)
    }

    /// Median reduction that ignores NaN values
    #[inline(always)]
    pub fn nanmedian(&self, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Self> {
        use crate::ops::reduction::nanmedian;
        nanmedian(self, dim, keepdim)
    }

    /// Several quantiles at once, along an axis of their own in front
    #[inline(always)]
    pub fn quantiles(
        &self,
        qs: &[f64],
        dim: Option<Vec<isize>>,
        keepdim: bool,
        rule: impl Into<QuantileRule>,
    ) -> Result<Self> {
        use crate::ops::reduction::quantiles;
        quantiles(self, qs, dim, keepdim, rule)
    }

    /// Batched quantile reduction that ignores NaN values
    #[inline(always)]
    pub fn nanquantiles(
        &self,
        qs: &[f64],
        dim: Option<Vec<isize>>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        use crate::ops::reduction::nanquantiles;
        nanquantiles(self, qs, dim, keepdim, interpolation)
    }

    /// Top-k values and indices along a dimension
    #[inline(always)]
    pub fn topk(
        &self,
        k: usize,
        dim: Option<isize>,
        largest: bool,
        sorted: bool,
    ) -> Result<(Self, Self)> {
        use crate::ops::reduction::topk;
        topk(self, k, dim, largest, sorted)
    }

    /// Sort tensor values along a dimension
    #[inline(always)]
    pub fn sort(&self, dim: Option<isize>, descending: bool, stable: bool) -> Result<(Self, Self)> {
        use crate::ops::reduction::sort;
        sort(self, dim, descending, stable)
    }

    /// Indices that would sort the tensor along a dimension
    #[inline(always)]
    pub fn argsort(&self, dim: Option<isize>, descending: bool, stable: bool) -> Result<Self> {
        use crate::ops::reduction::argsort;
        argsort(self, dim, descending, stable)
    }

    /// Element-wise equality comparison
    #[inline(always)]
    pub fn eq(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::comparison::eq;
        eq(self, other)
    }

    /// Element-wise inequality comparison
    pub fn ne(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::comparison::ne;
        ne(self, other)
    }

    /// Element-wise less-than comparison
    #[inline(always)]
    pub fn lt(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::comparison::lt;
        lt(self, other)
    }

    /// Element-wise less-than-or-equal comparison
    #[inline(always)]
    pub fn le(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::comparison::le;
        le(self, other)
    }

    /// Element-wise greater-than comparison
    #[inline(always)]
    pub fn gt(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::comparison::gt;
        gt(self, other)
    }

    /// Element-wise greater-than-or-equal comparison
    #[inline(always)]
    pub fn ge(&self, other: &Tensor) -> Result<Self> {
        use crate::ops::comparison::ge;
        ge(self, other)
    }

    /// Standard deviation, `unbiased` taking one from the count it divides by;
    /// see [`Dispersion`](crate::ops::reduction::Dispersion) to take another
    /// number.
    #[inline(always)]
    pub fn std(&self, dim: Option<Vec<isize>>, keepdim: bool, unbiased: bool) -> Result<Self> {
        use crate::ops::reduction::std;
        std(self, dim, keepdim, unbiased)
    }

    /// Variance, `unbiased` taking one from the count it divides by; see
    /// [`Dispersion`](crate::ops::reduction::Dispersion) to take another
    /// number.
    #[inline(always)]
    pub fn var(&self, dim: Option<Vec<isize>>, keepdim: bool, unbiased: bool) -> Result<Self> {
        use crate::ops::reduction::var;
        var(self, dim, keepdim, unbiased)
    }

    /// NaN-aware standard deviation
    #[inline(always)]
    pub fn nanstd(&self, dim: Option<Vec<isize>>, keepdim: bool, unbiased: bool) -> Result<Self> {
        use crate::ops::reduction::nanstd;
        nanstd(self, dim, keepdim, unbiased)
    }

    /// NaN-aware variance
    #[inline(always)]
    pub fn nanvar(&self, dim: Option<Vec<isize>>, keepdim: bool, unbiased: bool) -> Result<Self> {
        use crate::ops::reduction::nanvar;
        nanvar(self, dim, keepdim, unbiased)
    }

    /// Exponential function
    #[inline(always)]
    pub fn exp(&self) -> Result<Self> {
        use crate::ops::activation::exp;
        exp(self)
    }

    /// Natural logarithm
    #[inline(always)]
    pub fn log(&self) -> Result<Self> {
        use crate::ops::activation::log;
        log(self)
    }

    /// Base-2 logarithm
    #[inline(always)]
    pub fn log2(&self) -> Result<Self> {
        use crate::ops::activation::log2;
        log2(self)
    }

    /// Base-10 logarithm
    #[inline(always)]
    pub fn log10(&self) -> Result<Self> {
        use crate::ops::activation::log10;
        log10(self)
    }

    /// Gauss error function
    #[inline(always)]
    pub fn erf(&self) -> Result<Self> {
        use crate::ops::activation::erf;
        erf(self)
    }

    /// Complementary error function
    #[inline(always)]
    pub fn erfc(&self) -> Result<Self> {
        use crate::ops::activation::erfc;
        erfc(self)
    }

    /// Inverse error function
    #[inline(always)]
    pub fn erfinv(&self) -> Result<Self> {
        use crate::ops::special::erfinv;
        erfinv(self)
    }

    /// Base-2 exponential, `2^x`
    #[inline(always)]
    pub fn exp2(&self) -> Result<Self> {
        use crate::ops::special::exp2;
        exp2(self)
    }

    /// Normalized sinc, `sin(pi x) / (pi x)`
    #[inline(always)]
    pub fn sinc(&self) -> Result<Self> {
        use crate::ops::special::sinc;
        sinc(self)
    }

    /// Log of the absolute value of the gamma function
    #[inline(always)]
    pub fn lgamma(&self) -> Result<Self> {
        use crate::ops::special::lgamma;
        lgamma(self)
    }

    /// Digamma, the logarithmic derivative of the gamma function
    #[inline(always)]
    pub fn digamma(&self) -> Result<Self> {
        use crate::ops::special::digamma;
        digamma(self)
    }

    /// The `order`-th derivative of `digamma`
    #[inline(always)]
    pub fn polygamma(&self, order: i64) -> Result<Self> {
        use crate::ops::special::polygamma;
        polygamma(order, self)
    }

    /// Modified Bessel function of the first kind, order zero
    #[inline(always)]
    pub fn i0(&self) -> Result<Self> {
        use crate::ops::special::i0;
        i0(self)
    }

    /// Modified Bessel function of the first kind, order one
    #[inline(always)]
    pub fn i1(&self) -> Result<Self> {
        use crate::ops::special::i1;
        i1(self)
    }

    /// `exp(-|x|)` times `i0`
    #[inline(always)]
    pub fn i0e(&self) -> Result<Self> {
        use crate::ops::special::i0e;
        i0e(self)
    }

    /// `exp(-|x|)` times `i1`
    #[inline(always)]
    pub fn i1e(&self) -> Result<Self> {
        use crate::ops::special::i1e;
        i1e(self)
    }

    /// `exp(x**2)` times `erfc`
    #[inline(always)]
    pub fn erfcx(&self) -> Result<Self> {
        use crate::ops::special::erfcx;
        erfcx(self)
    }

    /// Inverse of `sigmoid`, optionally clamping the input away from 0 and 1
    #[inline(always)]
    pub fn logit(&self, eps: Option<f64>) -> Result<Self> {
        use crate::ops::special::logit;
        logit(self, eps)
    }

    /// log1p (log(1 + x))
    #[inline(always)]
    pub fn log1p(&self) -> Result<Self> {
        use crate::ops::activation::log1p;
        log1p(self)
    }

    /// expm1 (exp(x) - 1)
    #[inline(always)]
    pub fn expm1(&self) -> Result<Self> {
        use crate::ops::activation::expm1;
        expm1(self)
    }

    /// Sine function
    #[inline(always)]
    pub fn sin(&self) -> Result<Self> {
        use crate::ops::activation::sin;
        sin(self)
    }

    /// Cosine function
    #[inline(always)]
    pub fn cos(&self) -> Result<Self> {
        use crate::ops::activation::cos;
        cos(self)
    }

    /// Tangent function
    #[inline(always)]
    pub fn tan(&self) -> Result<Self> {
        use crate::ops::activation::tan;
        tan(self)
    }

    /// Inverse sine function
    #[inline(always)]
    pub fn asin(&self) -> Result<Self> {
        use crate::ops::activation::asin;
        asin(self)
    }

    /// Inverse cosine function
    #[inline(always)]
    pub fn acos(&self) -> Result<Self> {
        use crate::ops::activation::acos;
        acos(self)
    }

    /// Inverse tangent function
    #[inline(always)]
    pub fn atan(&self) -> Result<Self> {
        use crate::ops::activation::atan;
        atan(self)
    }

    /// Hyperbolic sine
    #[inline(always)]
    pub fn sinh(&self) -> Result<Self> {
        use crate::ops::activation::sinh;
        sinh(self)
    }

    /// Hyperbolic cosine
    #[inline(always)]
    pub fn cosh(&self) -> Result<Self> {
        use crate::ops::activation::cosh;
        cosh(self)
    }

    /// Inverse hyperbolic sine
    #[inline(always)]
    pub fn asinh(&self) -> Result<Self> {
        use crate::ops::activation::asinh;
        asinh(self)
    }

    /// Inverse hyperbolic cosine
    #[inline(always)]
    pub fn acosh(&self) -> Result<Self> {
        use crate::ops::activation::acosh;
        acosh(self)
    }

    /// Inverse hyperbolic tangent
    #[inline(always)]
    pub fn atanh(&self) -> Result<Self> {
        use crate::ops::activation::atanh;
        atanh(self)
    }

    /// Hyperbolic tangent
    #[inline(always)]
    pub fn tanh(&self) -> Result<Self> {
        use crate::ops::activation::tanh;
        tanh(self)
    }

    /// Sigmoid activation
    #[inline(always)]
    pub fn sigmoid(&self) -> Result<Self> {
        use crate::ops::activation::sigmoid;
        sigmoid(self)
    }

    /// Softplus activation
    #[inline(always)]
    pub fn softplus(&self, beta: f64, threshold: f64) -> Result<Self> {
        use crate::ops::activation::softplus;
        softplus(self, beta, threshold)
    }

    /// GELU activation
    #[inline(always)]
    pub fn gelu(&self, approximate: bool) -> Result<Self> {
        use crate::ops::activation::gelu;
        gelu(self, approximate)
    }

    /// ELU activation
    #[inline(always)]
    pub fn elu(&self, alpha: f64) -> Result<Self> {
        use crate::ops::activation::elu;
        elu(self, alpha)
    }

    /// LeakyReLU activation: `x` where positive, `negative_slope * x` below.
    #[inline(always)]
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Self> {
        use crate::ops::activation::leaky_relu;
        leaky_relu(self, negative_slope)
    }

    /// SELU activation
    #[inline(always)]
    pub fn selu(&self) -> Result<Self> {
        use crate::ops::activation::selu;
        selu(self)
    }

    /// SiLU activation
    #[inline(always)]
    pub fn silu(&self) -> Result<Self> {
        use crate::ops::activation::silu;
        silu(self)
    }

    /// Softsign activation
    #[inline(always)]
    pub fn softsign(&self) -> Result<Self> {
        use crate::ops::activation::softsign;
        softsign(self)
    }

    /// ReLU activation
    #[inline(always)]
    pub fn relu(&self) -> Result<Self> {
        use crate::ops::activation::relu;
        relu(self)
    }

    /// Hardshrink activation
    #[inline(always)]
    pub fn hardshrink(&self, lambd: f64) -> Result<Self> {
        use crate::ops::activation::hardshrink;
        hardshrink(self, lambd)
    }

    /// `sigmoid` replaced by three straight lines: 0 below -3, 1 above 3, `x/6 + 1/2` between.
    #[inline(always)]
    pub fn hardsigmoid(&self) -> Result<Self> {
        crate::ops::activation::hardsigmoid(self)
    }

    /// `x * hardsigmoid(x)`: `silu` with the exponential replaced by three straight lines.
    #[inline(always)]
    pub fn hardswish(&self) -> Result<Self> {
        crate::ops::activation::hardswish(self)
    }

    /// `x - tanh(x)`, what `tanh` leaves behind.
    #[inline(always)]
    pub fn tanhshrink(&self) -> Result<Self> {
        crate::ops::activation::tanhshrink(self)
    }

    /// `x * tanh(softplus(x))`: smooth, non-monotonic, and keeps a small negative tail.
    #[inline(always)]
    pub fn mish(&self) -> Result<Self> {
        crate::ops::activation::mish(self)
    }

    /// `log(sigmoid(x))`, evaluated as `-softplus(-x)` so it stays exact where the direct form underflows.
    #[inline(always)]
    pub fn logsigmoid(&self) -> Result<Self> {
        crate::ops::activation::logsigmoid(self)
    }

    /// `hardtanh` on `[0, 6]`: the clipped ReLU that quantized networks use.
    #[inline(always)]
    pub fn relu6(&self) -> Result<Self> {
        crate::ops::activation::relu6(self)
    }

    /// `x` clamped to `[min_val, max_val]`, with no gradient outside them.
    #[inline(always)]
    pub fn hardtanh(&self, min_val: f64, max_val: f64) -> Result<Self> {
        crate::ops::activation::hardtanh(self, min_val, max_val)
    }

    /// `x` where it exceeds `threshold`, `value` everywhere else.
    #[inline(always)]
    pub fn threshold(&self, threshold: f64, value: f64) -> Result<Self> {
        crate::ops::activation::threshold(self, threshold, value)
    }

    /// Shrinks each element towards zero by `lambd`, flattening `[-lambd, lambd]`.
    #[inline(always)]
    pub fn softshrink(&self, lambd: f64) -> Result<Self> {
        crate::ops::activation::softshrink(self, lambd)
    }

    /// `elu` rescaled so its slope is continuous at zero for every `alpha`.
    #[inline(always)]
    pub fn celu(&self, alpha: f64) -> Result<Self> {
        crate::ops::activation::celu(self, alpha)
    }

    /// `softmax` of the negated input: favours the smallest element.
    #[inline(always)]
    pub fn softmin(&self, dim: Option<usize>) -> Result<Self> {
        crate::ops::activation::softmin(self, dim)
    }

    /// Softmax activation
    #[inline(always)]
    pub fn softmax(&self, dim: Option<usize>) -> Result<Self> {
        use crate::ops::activation::softmax;
        softmax(self, dim)
    }

    /// Log-Softmax activation
    #[inline(always)]
    pub fn log_softmax(&self, dim: Option<usize>) -> Result<Self> {
        use crate::ops::activation::log_softmax;
        log_softmax(self, dim)
    }

    /// `softmax` over the entries where `mask` is false: one where it is true is
    /// left out, and comes out 0.
    #[inline(always)]
    pub fn masked_softmax(&self, mask: &Tensor, dim: Option<usize>) -> Result<Self> {
        use crate::ops::activation::masked_softmax;
        masked_softmax(self, mask, dim)
    }

    /// `log_softmax` over the entries where `mask` is false: one where it is true
    /// is left out, and comes out `-inf`.
    #[inline(always)]
    pub fn masked_log_softmax(&self, mask: &Tensor, dim: Option<usize>) -> Result<Self> {
        use crate::ops::activation::masked_log_softmax;
        masked_log_softmax(self, mask, dim)
    }
}

// ===== indexing and slicing methods =====
impl Tensor {
    /// Squeeze dimensions of size 1
    #[inline(always)]
    pub fn squeeze(&self) -> Result<Self> {
        let new_dims: Vec<usize> = self
            .shape
            .dims()
            .iter()
            .filter(|&&dim| dim != 1)
            .copied()
            .collect();

        let new_shape = Shape::new(new_dims);
        self.reshape(new_shape)
    }

    /// Squeeze specific dimension if it has size 1. Negative indices are supported.
    #[inline(always)]
    pub fn squeeze_dim(&self, dim: isize) -> Result<Self> {
        let ndim = self.ndim() as isize;
        let given = dim;
        let dim = if dim < 0 { dim + ndim } else { dim };

        if dim < 0 || dim >= ndim {
            return Err(MinitensorError::dim_out_of_range(given, ndim as usize));
        }

        let dim = dim as usize;

        if self.shape.dims()[dim] != 1 {
            return Ok(self.clone());
        }

        let mut new_dims = self.shape.dims().to_vec();
        new_dims.remove(dim);
        let new_shape = Shape::new(new_dims);
        self.reshape(new_shape)
    }

    /// Add dimension of size 1. Negative indices are supported.
    #[inline(always)]
    pub fn unsqueeze(&self, dim: isize) -> Result<Self> {
        let ndim = self.ndim() as isize;
        let given = dim;
        let dim = if dim < 0 { dim + ndim + 1 } else { dim };

        if dim < 0 || dim > ndim {
            return Err(MinitensorError::dim_out_of_range(
                given,
                (ndim + 1) as usize,
            ));
        }

        let dim = dim as usize;

        let mut new_dims = self.shape.dims().to_vec();
        new_dims.insert(dim, 1);
        let new_shape = Shape::new(new_dims);
        self.reshape(new_shape)
    }

    /// Expand size-1 (and new leading) dimensions to the requested sizes, none
    /// among them.
    ///
    /// Broadcast axes are **materialised**: every kernel in the engine reads
    /// tensor storage in contiguous logical order, so handing back a stride-0
    /// view would make each downstream operation read the wrong elements — and
    /// for the kernels that size their work from the buffer, the wrong *number*
    /// of elements (`x.expand(...) + y` silently produced a truncated result).
    /// When no axis actually broadcasts, the storage is shared as before and
    /// this stays allocation-free.
    pub fn expand(&self, dims: Vec<isize>) -> Result<Self> {
        let orig_dims = self.shape.dims();
        let orig_strides = self.strides.as_slice();
        let n_orig = orig_dims.len();
        let n_new = dims.len();

        if n_new < n_orig {
            return Err(MinitensorError::invalid_operation(
                "cannot expand to fewer dimensions".to_string(),
            ));
        }

        let mut new_dims = vec![0usize; n_new];
        let mut new_strides = vec![0usize; n_new];

        for i in 0..n_new {
            let size_spec = dims[n_new - 1 - i];
            if size_spec < -1 {
                return Err(MinitensorError::invalid_operation(
                    "invalid negative dimension".to_string(),
                ));
            }

            let orig_idx_opt = if i < n_orig {
                Some(n_orig - 1 - i)
            } else {
                None
            };
            let orig_dim = orig_idx_opt.map(|idx| orig_dims[idx]).unwrap_or(1);
            let orig_stride = orig_idx_opt.map(|idx| orig_strides[idx]).unwrap_or(0);

            let target = if size_spec == -1 {
                orig_dim
            } else {
                size_spec as usize
            };

            if let Some(idx) = orig_idx_opt {
                if target == orig_dim {
                    new_dims[n_new - 1 - i] = target;
                    new_strides[n_new - 1 - i] = orig_stride;
                } else if orig_dim == 1 {
                    new_dims[n_new - 1 - i] = target;
                    new_strides[n_new - 1 - i] = 0;
                } else {
                    return Err(MinitensorError::invalid_operation(format!(
                        "cannot expand dimension {} from {} to {}",
                        idx, orig_dim, target
                    )));
                }
            } else {
                if size_spec == -1 {
                    return Err(MinitensorError::invalid_operation(
                        "the size -1 is not allowed for a new leading dimension".to_string(),
                    ));
                }
                // New leading dimensions broadcast with stride 0.
                new_dims[n_new - 1 - i] = target;
                new_strides[n_new - 1 - i] = 0;
            }
        }

        // The requested sizes are each valid on their own but may multiply past
        // `usize`. `Shape::numel` catches that with a panic -- deliberately, so
        // a wrapped count can never under-allocate storage -- but the panic is
        // meant as a last line of defence, not as what `x.expand([2**32, 2**32])`
        // returns to a Python caller. `reshape` rejects its own dimensions this
        // way; this does the same for `expand`, whose `-1` entries are only
        // resolved here and so cannot be checked where the argument is parsed.
        if new_dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .is_none()
        {
            return Err(MinitensorError::invalid_operation(format!(
                "expand to {new_dims:?} has more elements than this platform can represent"
            )));
        }

        let new_shape = Shape::new(new_dims);
        let broadcasts = new_shape.dims() != orig_dims;
        // Only the broadcasting case needs a new buffer; otherwise the existing
        // (already contiguous) storage is exactly the result.
        let data = if broadcasts {
            Arc::new(self.gather_view(new_shape.dims(), &new_strides, "expand")?)
        } else {
            Arc::clone(&self.data)
        };

        let mut tensor = Self::new(data, new_shape, self.dtype, self.device, self.requires_grad);

        if tensor.requires_grad {
            let grad_fn = Arc::new(crate::autograd::ExpandBackward {
                input_shape: orig_dims.to_vec(),
                input_id: self.id(),
            });
            tensor = autograd::with_grad_fn(tensor, grad_fn)?;
        }

        Ok(tensor)
    }

    /// Repeat tensor according to `repeats` along each dimension
    #[inline(always)]
    pub fn repeat(&self, repeats: Vec<usize>) -> Result<Self> {
        crate::ops::shape_ops::repeat(self, &repeats)
    }

    /// Flatten tensor from `start_dim` to `end_dim`
    pub fn flatten(&self, start_dim: isize, end_dim: isize) -> Result<Self> {
        let ndim = self.ndim() as isize;

        let start = if start_dim < 0 {
            start_dim + ndim
        } else {
            start_dim
        };
        let end = if end_dim < 0 { end_dim + ndim } else { end_dim };

        if start < 0 || start >= ndim {
            return Err(MinitensorError::dim_out_of_range(start_dim, ndim as usize));
        }
        if end < 0 || end >= ndim {
            return Err(MinitensorError::dim_out_of_range(end_dim, ndim as usize));
        }
        if start > end {
            return Err(MinitensorError::invalid_argument(
                "start_dim must be less than or equal to end_dim",
            ));
        }

        self.flatten_range(start as usize, end as usize)
    }

    /// Flatten tensor from start_dim to end_dim
    #[inline(always)]
    pub fn flatten_range(&self, start_dim: usize, end_dim: usize) -> Result<Self> {
        if start_dim >= self.ndim() || end_dim >= self.ndim() || start_dim > end_dim {
            return Err(MinitensorError::invalid_argument(
                "Invalid dimension range for flatten",
            ));
        }

        let dims = self.shape.dims();
        let mut new_dims = Vec::new();

        // Add dimensions before start_dim
        new_dims.extend_from_slice(&dims[..start_dim]);

        // Compute flattened dimension size
        let flattened_size: usize = dims[start_dim..=end_dim].iter().product();
        new_dims.push(flattened_size);

        // Add dimensions after end_dim
        if end_dim + 1 < dims.len() {
            new_dims.extend_from_slice(&dims[end_dim + 1..]);
        }

        let new_shape = Shape::new(new_dims);
        self.reshape(new_shape)
    }
}

impl Tensor {
    /// Basic tensor indexing and slicing
    #[inline(always)]
    pub fn index(&self, indices: &[TensorIndex]) -> Result<Self> {
        if indices.len() > self.ndim() {
            return Err(MinitensorError::invalid_argument(
                "Too many indices for tensor",
            ));
        }

        let shape_dims = self.shape.dims();
        let strides = self.strides.as_slice();
        let mut offset = 0usize;
        let mut out_dims = Vec::new();
        let mut orig_dim_map = Vec::new();
        let mut starts = Vec::new();
        let mut steps: Vec<usize> = Vec::new();

        for i in 0..self.ndim() {
            let dim_size = shape_dims[i];
            let idx = indices.get(i).cloned().unwrap_or(TensorIndex::Slice {
                start: 0,
                end: dim_size,
                step: 1,
            });
            match idx {
                TensorIndex::Index(pos) => {
                    if pos >= dim_size {
                        return Err(MinitensorError::index_error(pos as isize, i, dim_size));
                    }
                    offset += pos * strides[i];
                }
                TensorIndex::Slice { start, end, step } => {
                    if end > dim_size {
                        return Err(MinitensorError::index_error(end as isize, i, dim_size));
                    }
                    // An inverted range selects nothing -- `x[2:1]` is empty,
                    // not an error. This used to reject it, reporting a
                    // perfectly in-bounds `end` as an out-of-bounds index.
                    let size = if end <= start {
                        0
                    } else {
                        (end - start).div_ceil(step)
                    };
                    out_dims.push(size);
                    orig_dim_map.push(i);
                    starts.push(start);
                    steps.push(step);
                }
            }
        }

        if out_dims.is_empty() {
            let mut result_data = TensorData::zeros_on_device(1, self.dtype, self.device);
            match self.dtype {
                DataType::Float32 => {
                    let input = self
                        .data
                        .as_f32_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected f32 data"))?;
                    result_data.as_f32_slice_mut().unwrap()[0] = input[offset];
                }
                DataType::Float64 => {
                    let input = self
                        .data
                        .as_f64_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected f64 data"))?;
                    result_data.as_f64_slice_mut().unwrap()[0] = input[offset];
                }
                DataType::Int32 => {
                    let input = self
                        .data
                        .as_i32_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected i32 data"))?;
                    result_data.as_i32_slice_mut().unwrap()[0] = input[offset];
                }
                DataType::Int64 => {
                    let input = self
                        .data
                        .as_i64_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected i64 data"))?;
                    result_data.as_i64_slice_mut().unwrap()[0] = input[offset];
                }
                DataType::Bool => {
                    let input = self
                        .data
                        .as_bool_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected bool data"))?;
                    result_data.as_bool_slice_mut().unwrap()[0] = input[offset];
                }
            }
            let output = Tensor::new(
                Arc::new(result_data),
                Shape::scalar(),
                self.dtype,
                self.device,
                self.requires_grad,
            );
            let plan = SelectionPlan::new(shape_dims, strides, offset, &[], &[], &[], &[]);
            return self.wrap_index_grad(output, plan);
        }

        let out_shape = Shape::new(out_dims.clone());
        let plan = SelectionPlan::new(
            shape_dims,
            strides,
            offset,
            &out_dims,
            &orig_dim_map,
            &starts,
            &steps,
        );

        let numel = out_shape.numel();
        macro_rules! gather_arm {
            ($accessor:ident, $tyname:literal) => {{
                let input = self.data.$accessor().ok_or_else(|| {
                    MinitensorError::internal_error(concat!("Expected ", $tyname, " data"))
                })?;
                TensorData::from_vec(plan.gather(input, numel), self.dtype, self.device)
            }};
        }

        let result_data = match self.dtype {
            DataType::Float32 => gather_arm!(as_f32_slice, "f32"),
            DataType::Float64 => gather_arm!(as_f64_slice, "f64"),
            DataType::Int32 => gather_arm!(as_i32_slice, "i32"),
            DataType::Int64 => gather_arm!(as_i64_slice, "i64"),
            DataType::Bool => gather_arm!(as_bool_slice, "bool"),
        };

        let output = Tensor::new(
            Arc::new(result_data),
            out_shape,
            self.dtype,
            self.device,
            self.requires_grad,
        );
        self.wrap_index_grad(output, plan)
    }

    /// Attach an [`IndexBackward`] gradient function to a freshly indexed tensor.
    ///
    /// `plan` is the one the forward copied with, so the gradient goes back to
    /// exactly the positions that were read. Gradient tracking is only wired
    /// for floating-point, contiguous inputs, which is always the case at the
    /// Python boundary where indexing is applied.
    fn wrap_index_grad(&self, output: Tensor, plan: SelectionPlan) -> Result<Tensor> {
        if !self.requires_grad || !self.dtype.is_float() || !self.is_contiguous() {
            return Ok(output);
        }
        let grad_fn = Arc::new(crate::autograd::IndexBackward {
            input_id: self.tensor_id,
            input_shape: self.shape.clone(),
            plan,
        });
        let output = autograd::with_grad_fn(output, grad_fn)?;
        Ok(output)
    }

    /// Assign values to tensor slice
    #[inline(always)]
    pub fn index_assign(&mut self, indices: &[TensorIndex], value: &Tensor) -> Result<()> {
        // `t[i] = v` writes through the same shared storage as `fill_`/`copy_`,
        // so it carries the same hazard and needs the same refusal.
        self.ensure_not_consumed_by_graph("index assignment")?;
        if indices.len() > self.ndim() {
            return Err(MinitensorError::invalid_argument(
                "Too many indices for tensor",
            ));
        }
        // The write at the end of this function reads `value` through the
        // destination's own accessor -- one dtype, one slice type -- so a
        // value of any other dtype has no slice there to read. Refusing here
        // is what turns that into a returned error: it used to reach the
        // accessor and take the process down with it.
        if value.dtype() != self.dtype {
            return Err(MinitensorError::type_mismatch(
                format!("{:?}", self.dtype),
                format!("{:?}", value.dtype()),
            ));
        }
        if value.device() != self.device {
            return Err(MinitensorError::device_mismatch(
                format!("{:?}", self.device),
                format!("{:?}", value.device()),
            ));
        }

        let shape_dims = self.shape.dims().to_vec();
        // Owned so the later `self.data_mut()` can take its whole-struct
        // mutable borrow.
        let strides = self.strides.as_slice().to_vec();
        let mut offset = 0usize;
        let mut out_dims = Vec::new();
        let mut orig_dim_map = Vec::new();
        let mut starts = Vec::new();
        let mut steps: Vec<usize> = Vec::new();

        for i in 0..self.ndim() {
            let dim_size = shape_dims[i];
            let idx = indices.get(i).cloned().unwrap_or(TensorIndex::Slice {
                start: 0,
                end: dim_size,
                step: 1,
            });
            match idx {
                TensorIndex::Index(pos) => {
                    if pos >= dim_size {
                        return Err(MinitensorError::index_error(pos as isize, i, dim_size));
                    }
                    offset += pos * strides[i];
                }
                TensorIndex::Slice { start, end, step } => {
                    if end > dim_size {
                        return Err(MinitensorError::index_error(end as isize, i, dim_size));
                    }
                    // An inverted range selects nothing -- `x[2:1]` is empty,
                    // not an error. This used to reject it, reporting a
                    // perfectly in-bounds `end` as an out-of-bounds index.
                    let size = if end <= start {
                        0
                    } else {
                        (end - start).div_ceil(step)
                    };
                    out_dims.push(size);
                    orig_dim_map.push(i);
                    starts.push(start);
                    steps.push(step);
                }
            }
        }

        let out_shape = Shape::new(out_dims.clone());

        // Match the value against the selection by *shape*, right-aligned --
        // the way `t[mask] = value` already did.
        //
        // Comparing element counts instead was wrong in both directions. It
        // rejected real broadcasts, so `t[0] = row` could not fill a block with
        // one row. Worse, it accepted any value with the same count whatever its
        // shape and then wrote it in flat order, so assigning a transposed block
        // -- `t[0] = m.T` with `m` shaped `(4, 3)` into a `(3, 4)` selection --
        // silently stored the wrong arrangement, which has to raise.
        //
        // `value_strides` carries the result: stride 0 for a dimension being
        // broadcast, so the same element is read for every coordinate along it.
        let value_dims = value.shape().dims();
        let out_rank = out_dims.len();
        let value_rank = value_dims.len();
        let describe = || {
            MinitensorError::invalid_argument(format!(
                "cannot assign a value of shape {:?} to a selection of shape {:?}: \
                 the value's dimensions must match the selection's from the right, \
                 or be 1 to broadcast",
                value_dims, out_dims
            ))
        };
        // A value may carry more dimensions than the selection as long as the
        // extra leading ones are 1; those are stripped rather than refused.
        if value_rank > out_rank && value_dims[..value_rank - out_rank].iter().any(|&d| d != 1) {
            return Err(describe());
        }
        let mut value_strides = vec![0usize; out_rank];
        let mut acc = 1usize;
        for k in 0..value_rank.min(out_rank) {
            let j = value_rank - 1 - k;
            let out_j = out_rank - 1 - k;
            if value_dims[j] == out_dims[out_j] {
                value_strides[out_j] = acc;
            } else if value_dims[j] != 1 {
                return Err(describe());
            }
            acc *= value_dims[j];
        }

        // Use the same rule every other in-place write obeys rather than a
        // second, stricter one: `data_mut` copies when the storage is shared
        // *and* the tensor is detached or non-leaf, but writes through shared
        // storage for a leaf parameter. Copying unconditionally here meant an
        // assignment to a tensor from `parameters()` silently updated a private
        // copy while the layer kept its old weights -- the write appeared to
        // succeed and changed nothing.
        // A value over this tensor's own storage is copied before the write,
        // for the reason `copy_` and the masked scatter in `ops::selection`
        // give: for a leaf that requires grad `data_mut` writes through the
        // shared buffer, and the loop below would then hold a `&mut` and a `&`
        // to the same memory. With the broadcast rules checked above, such a
        // value can only be the whole tensor in its own order, so the answer
        // would come out right -- but it would come out of undefined
        // behaviour, and the copy is only paid in this case.
        let aliased;
        let value = if Arc::ptr_eq(&self.data, &value.data) {
            aliased = value.deep_clone()?;
            &aliased
        } else {
            value
        };

        let dtype = self.dtype;
        let data = self.data_mut();

        // The selection is walked a row at a time along its innermost axis.
        // Unravelling every element's coordinates -- a division and a
        // remainder per axis, per element -- made `t[...] = v` on a million
        // floats take twelve times `copy_`. Only the outer coordinates are
        // unravelled now, once a row, and a row is then a plain copy where the
        // destination and the value both run contiguously along it, a fill
        // where the value is broadcast along it, and a strided loop otherwise.
        let numel = out_shape.numel();
        let rank = out_dims.len();
        let (inner, dst_first, dst_step, val_step) = match rank.checked_sub(1) {
            Some(last) => (
                out_dims[last],
                starts[last] * strides[orig_dim_map[last]],
                steps[last] * strides[orig_dim_map[last]],
                value_strides[last],
            ),
            None => (1, 0, 1, 1),
        };
        let row_start = |row: usize| {
            let mut rem = row;
            let mut dst = offset + dst_first;
            let mut val = 0;
            for j in (0..rank.saturating_sub(1)).rev() {
                let coord = rem % out_dims[j];
                rem /= out_dims[j];
                dst += (starts[j] + coord * steps[j]) * strides[orig_dim_map[j]];
                val += coord * value_strides[j];
            }
            (dst, val)
        };

        // One arm per dtype, and the walk written once inside them: the index
        // arithmetic is the only part that could be wrong.
        macro_rules! scatter_arm {
            ($read:ident, $write:ident) => {{
                let slice = data.$write().unwrap();
                let val_slice = value.data().$read().unwrap();
                if numel > 0 {
                    for row in 0..numel / inner {
                        let (dst, val) = row_start(row);
                        if dst_step == 1 && val_step == 1 {
                            copy_elements(
                                &mut slice[dst..dst + inner],
                                &val_slice[val..val + inner],
                            );
                        } else if val_step == 0 {
                            let fill = val_slice[val];
                            for c in 0..inner {
                                slice[dst + c * dst_step] = fill;
                            }
                        } else {
                            for c in 0..inner {
                                slice[dst + c * dst_step] = val_slice[val + c * val_step];
                            }
                        }
                    }
                }
            }};
        }

        match dtype {
            DataType::Float32 => scatter_arm!(as_f32_slice, as_f32_slice_mut),
            DataType::Float64 => scatter_arm!(as_f64_slice, as_f64_slice_mut),
            DataType::Int32 => scatter_arm!(as_i32_slice, as_i32_slice_mut),
            DataType::Int64 => scatter_arm!(as_i64_slice, as_i64_slice_mut),
            DataType::Bool => scatter_arm!(as_bool_slice, as_bool_slice_mut),
        }
        Ok(())
    }
}

/// `dst.copy_from_slice(src)`, split across the pool once the copy is large
/// enough to be worth it.
///
/// One core moves memory at a fraction of what the machine can: a million
/// floats took about 0.35 ms through `copy_`, nearly three times the parallel
/// kernel that had produced them. The chunks are whole cache-friendly blocks,
/// so the split costs nothing a single copy would not.
fn copy_elements<T: Copy + Send + Sync>(dst: &mut [T], src: &[T]) {
    // A copy is all memory traffic, so a block wants to be far larger than
    // the arithmetic kernels' chunk before a worker is worth waking for it.
    const COPY_CHUNK: usize = 1 << 15;
    if dst.len() < PAR_THRESHOLD {
        dst.copy_from_slice(src);
        return;
    }
    crate::ops::map::par_out_chunks(dst, COPY_CHUNK, &|start, block| {
        block.copy_from_slice(&src[start..start + block.len()]);
    });
}

impl Tensor {
    /// `t[..., positions, ...] = value` along `axis`, with every other axis
    /// taken whole: the same write as one basic assignment per position, done
    /// in one pass in storage order.
    ///
    /// One assignment per position walked the tensor once per position, and
    /// along any axis but the first each walk touched a fresh cache line per
    /// element: `m[:, idx] = 1` over 512 of a 1024 by 1024 matrix's columns
    /// took 6 ms. Here each run of `inner` elements is written once, outer
    /// block by outer block, which is the order the storage is laid out in.
    /// `value` is lined up against the selection -- this tensor's shape with
    /// `axis` as long as `positions` -- from the right, and a position named
    /// twice keeps the last write.
    pub fn index_assign_along(
        &mut self,
        axis: usize,
        positions: &[usize],
        value: &Tensor,
    ) -> Result<()> {
        self.ensure_not_consumed_by_graph("index assignment")?;
        if value.dtype() != self.dtype {
            return Err(MinitensorError::type_mismatch(
                format!("{:?}", self.dtype),
                format!("{:?}", value.dtype()),
            ));
        }
        if value.device() != self.device {
            return Err(MinitensorError::device_mismatch(
                format!("{:?}", self.device),
                format!("{:?}", value.device()),
            ));
        }
        let dims = self.shape.dims().to_vec();
        let Some(&extent) = dims.get(axis) else {
            return Err(MinitensorError::invalid_argument(format!(
                "index assignment along axis {axis} of a {}-d tensor",
                dims.len()
            )));
        };
        if let Some(&bad) = positions.iter().find(|&&position| position >= extent) {
            return Err(MinitensorError::index_error(bad as isize, axis, extent));
        }
        let outer: usize = dims[..axis].iter().product();
        let inner: usize = dims[axis + 1..].iter().product();
        let count = positions.len();
        if outer == 0 || inner == 0 || count == 0 {
            return Ok(());
        }
        let mut selection = dims;
        selection[axis] = count;
        let selection = Shape::new(selection);

        // One value fills every position; anything else is laid out at the
        // selection's shape first, so each run reads straight off it. A value
        // over this tensor's own storage is read from a copy, since the write
        // would otherwise change it under the read.
        let single = value.numel() == 1;
        let laid_out;
        let source = if single {
            value
        } else {
            if !matches!(value.shape().broadcast_with(&selection), Ok(ref fits) if *fits == selection)
            {
                return Err(MinitensorError::invalid_argument(format!(
                    "cannot broadcast a value of shape {:?} into the selection of shape {:?}",
                    value.shape().dims(),
                    selection.dims()
                )));
            }
            let dims: Vec<isize> = selection.dims().iter().map(|&d| d as isize).collect();
            laid_out = if Arc::ptr_eq(&self.data, &value.data) {
                value.deep_clone()?.expand(dims)?.contiguous()?
            } else {
                value.expand(dims)?.contiguous()?
            };
            &laid_out
        };

        // Outer blocks never overlap, so they split across the pool, enough of
        // them to a task to be worth the hand-off.
        let block_len = extent * inner;
        let per_task = ((1usize << 15) / (count * inner)).max(1);
        let dtype = self.dtype;
        let data = self.data_mut();
        macro_rules! along_arm {
            ($read:ident, $write:ident) => {{
                let dst = data.$write().unwrap();
                let src = source.data().$read().unwrap();
                crate::ops::map::par_out_chunks(dst, block_len * per_task, &|start, blocks| {
                    let first = start / block_len;
                    for (offset, row) in blocks.chunks_exact_mut(block_len).enumerate() {
                        let block = first + offset;
                        let values = &src[(block * count * inner).min(src.len() - 1)..];
                        if inner == 1 {
                            // One element a position: a store each, without
                            // a slice and a call around it.
                            if single {
                                for &position in positions {
                                    row[position] = src[0];
                                }
                            } else {
                                for (&position, &value) in positions.iter().zip(values) {
                                    row[position] = value;
                                }
                            }
                            continue;
                        }
                        for (step, &position) in positions.iter().enumerate() {
                            let run = &mut row[position * inner..(position + 1) * inner];
                            if single {
                                run.fill(src[0]);
                            } else {
                                run.copy_from_slice(&values[step * inner..(step + 1) * inner]);
                            }
                        }
                    }
                });
            }};
        }
        match dtype {
            DataType::Float32 => along_arm!(as_f32_slice, as_f32_slice_mut),
            DataType::Float64 => along_arm!(as_f64_slice, as_f64_slice_mut),
            DataType::Int32 => along_arm!(as_i32_slice, as_i32_slice_mut),
            DataType::Int64 => along_arm!(as_i64_slice, as_i64_slice_mut),
            DataType::Bool => along_arm!(as_bool_slice, as_bool_slice_mut),
        }
        Ok(())
    }
}

impl Tensor {
    /// Generates one of the whole-tensor float queries (`has_nan`, `has_inf`).
    ///
    /// Parallel above [`PAR_THRESHOLD`], and short-circuiting: `par_iter().any`
    /// stops the other workers once one of them finds a hit, so the answer for
    /// a tensor that does contain one arrives without reading the rest.
    /// Both predicates are taken as generic closures, not `fn` pointers.
    /// The distinction is not cosmetic: a `fn(f32) -> bool` parameter
    /// instantiates the generic once for the pointer type and leaves an
    /// indirect call in the loop, which nothing can vectorize or inline
    /// through. A closure type is unique per call site, so `is_nan` lands
    /// inside the loop body. See [`Self::float_predicate`] for what that was
    /// worth when measured.
    fn any_float<F32, F64>(&self, test_f32: F32, test_f64: F64) -> bool
    where
        F32: Fn(f32) -> bool + Sync,
        F64: Fn(f64) -> bool + Sync,
    {
        #[inline(always)]
        fn scan<T: Copy + Sync>(data: &[T], test: impl Fn(T) -> bool + Sync) -> bool {
            if data.len() < PAR_THRESHOLD {
                data.iter().any(|&x| test(x))
            } else {
                par_any_chunk(data, PAR_CHUNK, &|chunk| chunk.iter().any(|&x| test(x)))
            }
        }
        match self.dtype {
            DataType::Float32 => self.data.as_f32_slice().is_some_and(|d| scan(d, test_f32)),
            DataType::Float64 => self.data.as_f64_slice().is_some_and(|d| scan(d, test_f64)),
            // Integer and boolean types can be neither NaN nor infinite.
            _ => false,
        }
    }

    /// Check if tensor contains NaN values
    pub fn has_nan(&self) -> bool {
        self.any_float(|x: f32| x.is_nan(), |x: f64| x.is_nan())
    }

    /// Check if tensor contains infinite values
    pub fn has_inf(&self) -> bool {
        self.any_float(|x: f32| x.is_infinite(), |x: f64| x.is_infinite())
    }

    /// Generates one of the element-wise float predicates.
    ///
    /// All three used to allocate a zero-filled buffer and then overwrite every
    /// element of it -- two passes over the output, which is the cost
    /// `ops::map` exists to remove -- and then walk it on a single thread
    /// whatever the size. They go through `unary_map` now, like every other
    /// cheap unary op: each element written once, and the work spread above
    /// `PAR_THRESHOLD`. Over a million float32 elements that is 254us -> 74us.
    ///
    /// `non_float` is the answer for the dtypes that cannot hold the value in
    /// question at all -- false for NaN and infinity, true for finiteness.
    ///
    /// The predicates are generic closures rather than `fn` pointers for the
    /// reason given on [`Self::any_float`], and the difference is most of the
    /// operation: over a million float32 elements, `isnan` through a function
    /// pointer measured 443us -- *worse* than the sequential loop it replaced,
    /// because an indirect call per element costs more than the parallelism
    /// saves -- against 102us once the predicate could be inlined.
    fn float_predicate<F32, F64>(
        &self,
        test_f32: F32,
        test_f64: F64,
        non_float: bool,
    ) -> Result<Tensor>
    where
        F32: Fn(f32) -> bool + Send + Sync,
        F64: Fn(f64) -> bool + Send + Sync,
    {
        let output = match self.dtype {
            DataType::Float32 => {
                let input = self
                    .data
                    .as_f32_slice()
                    .ok_or_else(|| MinitensorError::internal_error("Expected f32 data"))?;
                TensorData::from_vec::<bool>(
                    unary_map(input, test_f32),
                    DataType::Bool,
                    self.device,
                )
            }
            DataType::Float64 => {
                let input = self
                    .data
                    .as_f64_slice()
                    .ok_or_else(|| MinitensorError::internal_error("Expected f64 data"))?;
                TensorData::from_vec::<bool>(
                    unary_map(input, test_f64),
                    DataType::Bool,
                    self.device,
                )
            }
            _ => TensorData::from_vec::<bool>(
                vec![non_float; self.numel()],
                DataType::Bool,
                self.device,
            ),
        };

        Ok(Tensor::new(
            Arc::new(output),
            self.shape.clone(),
            DataType::Bool,
            self.device,
            false,
        ))
    }

    /// Element-wise check for NaN values
    pub fn isnan(&self) -> Result<Tensor> {
        self.float_predicate(|x: f32| x.is_nan(), |x: f64| x.is_nan(), false)
    }

    /// Element-wise sign bit: whether each element carries it.
    ///
    /// Not `self < 0`. Negative zero is not less than zero and does carry the
    /// bit, and telling the two zeros apart is the only reason to ask -- so
    /// the float arms read the bit rather than comparing. An integer has no
    /// bit to read that is not its sign, and a `bool` has no sign at all.
    ///
    /// One pass. Composed out of `copysign` and a comparison, as this used to
    /// be, it was two of them and a buffer the size of the input in between.
    pub fn signbit(&self) -> Result<Tensor> {
        let output = match self.dtype {
            DataType::Float32 => TensorData::from_vec::<bool>(
                unary_map(
                    self.data
                        .as_f32_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected f32 data"))?,
                    |x: f32| x.is_sign_negative(),
                ),
                DataType::Bool,
                self.device,
            ),
            DataType::Float64 => TensorData::from_vec::<bool>(
                unary_map(
                    self.data
                        .as_f64_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected f64 data"))?,
                    |x: f64| x.is_sign_negative(),
                ),
                DataType::Bool,
                self.device,
            ),
            DataType::Int32 => TensorData::from_vec::<bool>(
                unary_map(
                    self.data
                        .as_i32_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected i32 data"))?,
                    |x: i32| x < 0,
                ),
                DataType::Bool,
                self.device,
            ),
            DataType::Int64 => TensorData::from_vec::<bool>(
                unary_map(
                    self.data
                        .as_i64_slice()
                        .ok_or_else(|| MinitensorError::internal_error("Expected i64 data"))?,
                    |x: i64| x < 0,
                ),
                DataType::Bool,
                self.device,
            ),
            DataType::Bool => {
                TensorData::from_vec::<bool>(vec![false; self.numel()], DataType::Bool, self.device)
            }
        };

        Ok(Tensor::new(
            Arc::new(output),
            self.shape.clone(),
            DataType::Bool,
            self.device,
            false,
        ))
    }

    /// Element-wise check for infinite values
    pub fn isinf(&self) -> Result<Tensor> {
        self.float_predicate(|x: f32| x.is_infinite(), |x: f64| x.is_infinite(), false)
    }

    /// Element-wise check for finite values
    pub fn isfinite(&self) -> Result<Tensor> {
        // Integer and boolean values are always finite.
        self.float_predicate(|x: f32| x.is_finite(), |x: f64| x.is_finite(), true)
    }

    /// Get the maximum value in the tensor
    #[inline(always)]
    pub fn max_value(&self) -> Option<f64> {
        match self.dtype {
            DataType::Float32 => self
                .data
                .as_f32_slice()?
                .iter()
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|&x| x as f64),
            DataType::Float64 => self
                .data
                .as_f64_slice()?
                .iter()
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .copied(),
            DataType::Int32 => self.data.as_i32_slice()?.iter().max().map(|&x| x as f64),
            DataType::Int64 => self.data.as_i64_slice()?.iter().max().map(|&x| x as f64),
            DataType::Bool => self
                .data
                .as_bool_slice()?
                .iter()
                .max()
                .map(|&x| if x { 1.0 } else { 0.0 }),
        }
    }

    /// Get the minimum value in the tensor
    #[inline(always)]
    pub fn min_value(&self) -> Option<f64> {
        match self.dtype {
            DataType::Float32 => self
                .data
                .as_f32_slice()?
                .iter()
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|&x| x as f64),
            DataType::Float64 => self
                .data
                .as_f64_slice()?
                .iter()
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .copied(),
            DataType::Int32 => self.data.as_i32_slice()?.iter().min().map(|&x| x as f64),
            DataType::Int64 => self.data.as_i64_slice()?.iter().min().map(|&x| x as f64),
            DataType::Bool => self
                .data
                .as_bool_slice()?
                .iter()
                .min()
                .map(|&x| if x { 1.0 } else { 0.0 }),
        }
    }

    /// Get memory usage in bytes
    #[inline(always)]
    pub fn memory_usage_bytes(&self) -> usize {
        let element_size = match self.dtype {
            DataType::Float32 => 4,
            DataType::Float64 => 8,
            DataType::Int32 => 4,
            DataType::Int64 => 8,
            DataType::Bool => 1,
        };
        self.numel() * element_size
    }

    /// Get the stride information
    pub fn stride(&self) -> &Strides {
        &self.strides
    }

    /// Check if this tensor is a leaf node in the computation graph
    #[inline(always)]
    pub fn is_leaf(&self) -> bool {
        self.grad_fn.is_none()
    }
}

// ===== dtype cast, comparison helpers, and conversions =====
impl Tensor {
    /// Solve a linear system `AX = B` for `X` where `self` provides `A`.
    pub fn solve(&self, rhs: &Self) -> Result<Self> {
        use crate::ops::linalg::solve;
        solve(self, rhs)
    }

    /// Determinant of each square matrix in the stack.
    pub fn det(&self) -> Result<Self> {
        crate::ops::linalg::det(self)
    }

    /// `(sign, log|det|)`, the determinant in the form that does not overflow.
    pub fn slogdet(&self) -> Result<(Self, Self)> {
        crate::ops::linalg::slogdet(self)
    }

    /// Inverse of each square matrix in the stack.
    pub fn inv(&self) -> Result<Self> {
        crate::ops::linalg::inv(self)
    }

    /// Cholesky factor of each symmetric positive-definite matrix in the stack.
    pub fn cholesky(&self, upper: bool) -> Result<Self> {
        crate::ops::linalg::cholesky(self, upper)
    }

    /// Eigenvalues and eigenvectors of each symmetric matrix in the stack.
    pub fn eigh(&self) -> Result<(Self, Self)> {
        crate::ops::linalg::eigh(self)
    }

    /// The eigenvalues alone, ascending.
    pub fn eigvalsh(&self) -> Result<Self> {
        crate::ops::linalg::eigvalsh(self)
    }

    /// The Moore-Penrose pseudo-inverse of each matrix in the stack.
    pub fn pinv(&self, rcond: Option<f64>) -> Result<Self> {
        crate::ops::linalg::pinv(self, rcond)
    }

    /// How many singular values of each matrix are above the tolerance.
    pub fn matrix_rank(&self, tol: Option<f64>) -> Result<Self> {
        crate::ops::linalg::matrix_rank(self, tol)
    }

    /// The 2-norm condition number of each matrix.
    pub fn cond(&self) -> Result<Self> {
        crate::ops::linalg::cond(self)
    }

    /// The least-squares solution of `self @ x = other`.
    pub fn lstsq(&self, other: &Self, rcond: Option<f64>) -> Result<Self> {
        crate::ops::linalg::lstsq(self, other, rcond)
    }

    /// `self` raised to an integer matrix power.
    pub fn matrix_power(&self, power: i64) -> Result<Self> {
        crate::ops::linalg::matrix_power(self, power)
    }

    /// A tensor whose diagonal is `self`: the inverse of `diagonal`.
    pub fn diag_embed(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        crate::ops::linalg::diag_embed(self, offset, dim1, dim2)
    }

    /// A matrix from a vector, or a matrix's diagonal.
    pub fn diag(&self, offset: isize) -> Result<Self> {
        crate::ops::linalg::diag(self, offset)
    }

    /// `(U, s, V^T)` for each matrix in the stack, with `A = U @ diag(s) @ V^T`.
    pub fn svd(&self, full_matrices: bool) -> Result<(Self, Self, Self)> {
        crate::ops::linalg::svd(self, full_matrices)
    }

    /// The singular values alone, descending.
    pub fn svdvals(&self) -> Result<Self> {
        crate::ops::linalg::svdvals(self)
    }

    /// `(Q, R)` for each matrix in the stack, with `A = Q @ R`.
    pub fn qr(&self, mode: crate::ops::linalg::QrMode) -> Result<(Self, Self)> {
        crate::ops::linalg::qr(self, mode)
    }

    /// The packed `LU` of each matrix in the stack, with its row exchanges.
    pub fn lu_factor(&self) -> Result<(Self, Self)> {
        crate::ops::linalg::lu_factor(self)
    }

    /// `(P, L, U)` for each matrix in the stack, with `A = P @ L @ U`.
    pub fn lu(&self) -> Result<(Self, Self, Self)> {
        crate::ops::linalg::lu(self)
    }

    /// Solve `A X = other` from the factorisation `lu_factor` produced.
    pub fn lu_solve(&self, pivots: &Self, other: &Self) -> Result<Self> {
        crate::ops::linalg::lu_solve(self, pivots, other)
    }

    /// Solve `self X = other` for triangular `self`.
    pub fn solve_triangular(
        &self,
        other: &Self,
        upper: bool,
        left: bool,
        unitriangular: bool,
    ) -> Result<Self> {
        crate::ops::linalg::solve_triangular(self, other, upper, left, unitriangular)
    }

    /// Solve `A X = self` from the Cholesky factor of `A`.
    pub fn cholesky_solve(&self, factor: &Self, upper: bool) -> Result<Self> {
        crate::ops::linalg::cholesky_solve(self, factor, upper)
    }

    /// Layer normalization
    #[inline(always)]
    pub fn layer_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f64,
    ) -> Result<Self> {
        use crate::ops::normalization::layer_norm;
        layer_norm(self, normalized_shape, weight, bias, eps)
    }

    /// Root-mean-square layer normalization (RMSNorm).
    pub fn rms_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
        eps: f64,
    ) -> Result<Self> {
        use crate::ops::normalization::rms_norm;
        rms_norm(self, normalized_shape, weight, eps)
    }

    /// Absolute value
    #[inline(always)]
    pub fn abs(&self) -> Result<Self> {
        use crate::ops::activation::abs;
        abs(self)
    }

    /// Element-wise sign (returns -1, 0, or 1 for each value).
    #[inline(always)]
    pub fn sign(&self) -> Result<Self> {
        use crate::ops::activation::sign;
        sign(self)
    }

    /// Clip tensor values to the provided range.
    #[inline(always)]
    pub fn clip(&self, min_val: Option<f64>, max_val: Option<f64>) -> Result<Self> {
        if let (Some(min), Some(max)) = (min_val, max_val)
            && min > max
        {
            return Err(MinitensorError::invalid_argument(format!(
                "clip minimum {min} cannot be greater than maximum {max}",
            )));
        }

        use crate::ops::activation::clip;
        clip(self, min_val, max_val)
    }

    /// Alias for [`Tensor::clip`].
    #[inline(always)]
    pub fn clamp(&self, min_val: Option<f64>, max_val: Option<f64>) -> Result<Self> {
        self.clip(min_val, max_val)
    }

    /// Clamp tensor values to be no smaller than `min_val`.
    #[inline(always)]
    pub fn clamp_min(&self, min_val: f64) -> Result<Self> {
        self.clip(Some(min_val), None)
    }

    /// Clamp tensor values to be no larger than `max_val`.
    #[inline(always)]
    pub fn clamp_max(&self, max_val: f64) -> Result<Self> {
        self.clip(None, Some(max_val))
    }

    /// Replace NaN with `nan`, positive infinity with `posinf` or dtype max,
    /// and negative infinity with `neginf` or dtype min.
    #[inline(always)]
    pub fn nan_to_num(&self, nan: f64, posinf: Option<f64>, neginf: Option<f64>) -> Result<Self> {
        use crate::ops::activation::nan_to_num;
        nan_to_num(self, nan, posinf, neginf)
    }

    /// Round tensor values to a specific number of decimal places.
    #[inline(always)]
    pub fn round(&self, decimals: i32) -> Result<Self> {
        use crate::ops::activation::round;
        round(self, decimals)
    }

    /// Floor tensor values element-wise.
    #[inline(always)]
    pub fn floor(&self) -> Result<Self> {
        use crate::ops::activation::floor;
        floor(self)
    }

    /// Ceil tensor values element-wise.
    #[inline(always)]
    pub fn ceil(&self) -> Result<Self> {
        use crate::ops::activation::ceil;
        ceil(self)
    }

    /// Angle of `(other, self)` from the positive x-axis.
    #[inline(always)]
    pub fn atan2(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::atan2(self, other)
    }

    /// The real cube root, element-wise.
    pub fn cbrt(&self) -> Result<Self> {
        crate::ops::special::cbrt(self)
    }

    /// Element-wise larger of two tensors, ignoring a NaN in either.
    pub fn fmax(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::fmax(self, other)
    }

    /// Element-wise smaller of two tensors, ignoring a NaN in either.
    pub fn fmin(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::fmin(self, other)
    }

    /// `self * 2^other`; exact for an integer `other`. See
    /// [`crate::ops::binary_math::ldexp`].
    #[inline(always)]
    pub fn ldexp(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::ldexp(self, other)
    }

    /// `log2(2^self + 2^other)` without forming either power.
    #[inline(always)]
    pub fn logaddexp2(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::logaddexp2(self, other)
    }

    /// `sqrt(self^2 + other^2)` without forming either square.
    #[inline(always)]
    pub fn hypot(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::hypot(self, other)
    }

    /// Magnitude of `self` with the sign of `other`.
    #[inline(always)]
    pub fn copysign(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::copysign(self, other)
    }

    /// `self * log(other)`, taken as zero wherever `self` is zero.
    #[inline(always)]
    pub fn xlogy(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::xlogy(self, other)
    }

    /// The unit step of `self`, taking the value `other` at exactly zero.
    #[inline(always)]
    pub fn heaviside(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::heaviside(self, other)
    }

    /// The next representable value after `self` towards `other`.
    #[inline(always)]
    pub fn nextafter(&self, other: &Self) -> Result<Self> {
        crate::ops::binary_math::nextafter(self, other)
    }

    /// Remainder carrying the dividend's sign, as C's `fmod` does.
    #[inline(always)]
    pub fn fmod(&self, other: &Self) -> Result<Self> {
        crate::ops::arithmetic::fmod(self, other)
    }

    /// Element-wise greatest common divisor, always non-negative.
    #[inline(always)]
    pub fn gcd(&self, other: &Self) -> Result<Self> {
        crate::ops::bitwise::gcd(self, other)
    }

    /// Element-wise least common multiple, always non-negative.
    #[inline(always)]
    pub fn lcm(&self, other: &Self) -> Result<Self> {
        crate::ops::bitwise::lcm(self, other)
    }

    /// Round tensor values towards zero element-wise.
    #[inline(always)]
    pub fn trunc(&self) -> Result<Self> {
        use crate::ops::activation::trunc;
        trunc(self)
    }

    /// Fractional part of each element, `x - trunc(x)`.
    #[inline(always)]
    pub fn frac(&self) -> Result<Self> {
        use crate::ops::activation::frac;
        frac(self)
    }

    /// Square root
    #[inline(always)]
    pub fn sqrt(&self) -> Result<Self> {
        use crate::ops::activation::sqrt;
        sqrt(self)
    }

    pub fn rsqrt(&self) -> Result<Self> {
        use crate::ops::activation::rsqrt;
        rsqrt(self)
    }

    /// Element-wise reciprocal (1/x).
    #[inline(always)]
    pub fn reciprocal(&self) -> Result<Self> {
        use crate::ops::activation::reciprocal;
        reciprocal(self)
    }

    /// Raise tensor elements to a scalar power
    #[inline(always)]
    pub fn powf(&self, exponent: f64) -> Result<Self> {
        use crate::ops::activation::powf;
        powf(self, exponent)
    }

    /// Numerically stable logaddexp
    #[inline(always)]
    pub fn logaddexp(&self, other: &Tensor) -> Result<Self> {
        crate::ops::binary_math::logaddexp(self, other)
    }

    /// Element-wise power with another tensor
    pub fn pow(&self, exponent: &Tensor) -> Result<Self> {
        use crate::ops::activation::pow;
        pow(self, exponent)
    }

    /// Move tensor to device.
    ///
    /// Only a no-op move is currently possible, since CPU is the only device
    /// tensors can live on (see [`Device::is_available`]). Anything else is
    /// refused: overwriting the device field without copying the buffer -- the
    /// previous behaviour -- left `self.device` disagreeing with the device
    /// recorded in the storage layout, so the tensor read as a GPU tensor to
    /// some call sites and a CPU tensor to others, and every operation on it
    /// failed with an internal error.
    #[inline(always)]
    pub fn to(&self, device: Device) -> Result<Self> {
        if self.device == device {
            return Ok(self.clone());
        }

        Err(MinitensorError::not_implemented(format!(
            "moving a tensor from {} to {} is not supported; only CPU tensors can be created and operated on",
            self.device, device
        )))
    }

    /// Convert tensor to a different data type
    #[inline(always)]
    pub fn astype(&self, dtype: DataType) -> Result<Self> {
        if self.dtype == dtype {
            return Ok(self.clone());
        }
        self.converted(dtype)
    }

    /// [`Self::astype`] to a dtype other than this tensor's: a pass over
    /// every element, out of line, so that only the test of the dtype is
    /// copied into each of the many places that convert.
    #[inline(never)]
    fn converted(&self, dtype: DataType) -> Result<Self> {
        // Non-contiguous storage (e.g. `expand` views) must be materialized
        // first so the stored element count matches the logical shape. The
        // previous zip-based fill silently zero-padded the tail in that case.
        if !(self.is_contiguous() && self.data.is_contiguous()) {
            return self.contiguous()?.astype(dtype);
        }

        // Cast `src` into a fresh buffer for the target dtype (no zeroing
        // pass). `cast_num!` covers numeric sources (`as` casts, `!= 0` for
        // bool targets); the bool source arm maps to 0/1 explicitly.
        macro_rules! cast_num {
            ($src:expr, $sty:ty) => {{
                let src = $src.ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get source slice from tensor data")
                })?;
                match dtype {
                    DataType::Float32 => TensorData::from_vec::<f32>(
                        unary_map_threshold(src, CAST_PAR_THRESHOLD, |v: $sty| v as f32),
                        dtype,
                        self.device,
                    ),
                    DataType::Float64 => TensorData::from_vec::<f64>(
                        unary_map_threshold(src, CAST_PAR_THRESHOLD, |v: $sty| v as f64),
                        dtype,
                        self.device,
                    ),
                    DataType::Int32 => TensorData::from_vec::<i32>(
                        unary_map_threshold(src, CAST_PAR_THRESHOLD, |v: $sty| v as i32),
                        dtype,
                        self.device,
                    ),
                    DataType::Int64 => TensorData::from_vec::<i64>(
                        unary_map_threshold(src, CAST_PAR_THRESHOLD, |v: $sty| v as i64),
                        dtype,
                        self.device,
                    ),
                    DataType::Bool => TensorData::from_vec::<bool>(
                        unary_map_threshold(src, CAST_PAR_THRESHOLD, |v: $sty| v != 0 as $sty),
                        dtype,
                        self.device,
                    ),
                }
            }};
        }

        let new_data =
            match self.dtype {
                DataType::Float32 => cast_num!(self.data.as_f32_slice(), f32),
                DataType::Float64 => cast_num!(self.data.as_f64_slice(), f64),
                DataType::Int32 => cast_num!(self.data.as_i32_slice(), i32),
                DataType::Int64 => cast_num!(self.data.as_i64_slice(), i64),
                DataType::Bool => {
                    let src = self.data.as_bool_slice().ok_or_else(|| {
                        MinitensorError::internal_error("Failed to get bool slice from tensor data")
                    })?;
                    match dtype {
                        DataType::Float32 => {
                            TensorData::from_vec::<f32>(
                                unary_map_threshold(src, CAST_PAR_THRESHOLD, |v: bool| {
                                    if v { 1.0 } else { 0.0 }
                                }),
                                dtype,
                                self.device,
                            )
                        }
                        DataType::Float64 => {
                            TensorData::from_vec::<f64>(
                                unary_map_threshold(src, CAST_PAR_THRESHOLD, |v: bool| {
                                    if v { 1.0 } else { 0.0 }
                                }),
                                dtype,
                                self.device,
                            )
                        }
                        DataType::Int32 => TensorData::from_vec::<i32>(
                            unary_map_threshold(
                                src,
                                CAST_PAR_THRESHOLD,
                                |v: bool| {
                                    if v { 1 } else { 0 }
                                },
                            ),
                            dtype,
                            self.device,
                        ),
                        DataType::Int64 => TensorData::from_vec::<i64>(
                            unary_map_threshold(
                                src,
                                CAST_PAR_THRESHOLD,
                                |v: bool| {
                                    if v { 1 } else { 0 }
                                },
                            ),
                            dtype,
                            self.device,
                        ),
                        DataType::Bool => unreachable!("same-dtype cast returns early"),
                    }
                }
            };

        // A cast is the identity on values, so it is differentiable -- but only
        // between float dtypes. An integer or bool result cannot carry a
        // gradient, so it is marked as not requiring one; propagating the flag
        // regardless produced a tensor that reported `requires_grad = true` and
        // then had nothing behind it.
        //
        // That gap was not confined to callers writing `astype` themselves.
        // Binary operands are coerced to a common dtype through here, so an
        // `f32` parameter added to an `f64` constant was promoted and silently
        // lost its gradient entirely -- the whole point of the promotion being
        // that the caller did not have to think about it.
        let track = self.requires_grad
            && self.dtype.is_float()
            && dtype.is_float()
            && autograd::is_grad_enabled();

        let mut output = Tensor::new(
            Arc::new(new_data),
            self.shape.clone(),
            dtype,
            self.device,
            track,
        );

        if track {
            let grad_fn = Arc::new(autograd::AstypeBackward {
                input_id: self.id(),
                input_dtype: self.dtype,
            });
            output = autograd::with_grad_fn(output, grad_fn)?;
        }
        Ok(output)
    }
}

impl Tensor {
    /// Refuse an in-place write that a live backward pass would read.
    ///
    /// `data_mut` copies on write for every tensor except a leaf that requires
    /// grad, where it writes through on purpose so that a `layer.weight` handle
    /// updates the layer. The gap is a leaf that is *also* held as an operand by
    /// a live backward node: writing through it changes what the backward reads,
    /// which silently produces a gradient for some *other* tensor computed from
    /// the new value. `(a * b).sum()` followed by `a.fill_(99)` yielded `99` for
    /// `b`'s gradient instead of `a`'s forward value.
    ///
    /// Non-leaves are unaffected -- they copy on write -- and so is the ordinary
    /// case of writing a parameter before any forward has consumed it, which is
    /// how weights get initialized. This is the same hazard that kept `+=` off
    /// the Python surface.
    pub(crate) fn ensure_not_consumed_by_graph(&self, op: &str) -> Result<()> {
        if self.requires_grad
            && self.grad_fn.is_none()
            && crate::autograd::is_consumed_by_live_graph(self)
        {
            return Err(MinitensorError::invalid_operation(format!(
                "{op} would modify a tensor that a pending backward pass still needs; \
                 call backward() or clear_autograd_graph() first, or mutate a detached copy"
            )));
        }
        Ok(())
    }

    /// Copy `source`'s values into this tensor, keeping its dtype and device.
    ///
    /// A source that requires a gradient is recorded when the copy is (see
    /// [`autograd::records_assignment`]): this tensor becomes the source cast to
    /// its dtype, so the gradient reaches the source. Written unrecorded, the
    /// copy cut the source out of the graph, and a backward pass through this
    /// tensor gave the source no gradient at all.
    pub fn copy_(&mut self, source: &Tensor) -> Result<()> {
        self.ensure_not_consumed_by_graph("copy_")?;
        if source.requires_grad() && autograd::records_assignment(self, true) {
            if self.shape != *source.shape() {
                return Err(MinitensorError::invalid_argument(format!(
                    "copy_ expected source with shape {:?}, but received {:?}",
                    self.shape.dims(),
                    source.shape().dims()
                )));
            }
            if !self.device.is_cpu() || source.device() != self.device {
                return Err(MinitensorError::invalid_operation(
                    "copy_ currently supports only CPU tensors".to_string(),
                ));
            }
            *self = source.deep_clone()?.astype(self.dtype)?;
            return Ok(());
        }
        self.write_values_from(source, false)?;
        self.refresh_autograd_metadata();
        if self.requires_grad {
            autograd::add_to_graph(self, None)?;
        }
        Ok(())
    }

    /// [`Self::copy_`] of a tensor the caller owns outright, adopting its
    /// storage instead of copying from it when nothing could tell the two
    /// apart.
    ///
    /// That is when this tensor is alone in its storage, so no other tensor,
    /// view or array would see a write into it, and `source` is in its own, so
    /// nothing else would come to share it; when the two agree in dtype, shape
    /// and device; and when the write is not one autograd records. An in-place
    /// operator's result is such a source, and copying it cost a serial pass
    /// over memory the parallel kernel had just filled -- `x += 1` on a million
    /// floats took four times `x + 1`. Anything else is written by `copy_`,
    /// which reaches shared storage.
    pub fn adopt_or_copy_(&mut self, source: Tensor) -> Result<()> {
        self.ensure_not_consumed_by_graph("an in-place operation")?;
        let recorded = source.requires_grad() && autograd::records_assignment(self, true);
        let adoptable = !recorded
            && source.dtype == self.dtype
            && source.shape == self.shape
            && source.device == self.device
            && source.is_alone_in_storage()
            && self.is_alone_in_storage();
        if !adoptable {
            return self.copy_(&source);
        }
        self.data = source.data.clone();
        self.refresh_autograd_metadata();
        if self.requires_grad {
            autograd::add_to_graph(self, None)?;
        }
        Ok(())
    }

    /// `copy_`'s write, without the new identity `copy_` gives its target.
    ///
    /// Loading a state dict writes values into a layer's parameters and must
    /// leave each one the tensor it was: an optimizer keys a parameter by its
    /// identity, and a new one would leave it stepping a tensor the layer no
    /// longer holds. The caller is responsible for the check `copy_` makes
    /// first, that no pending backward pass still reads the old values.
    ///
    /// `through` writes into shared storage even when this tensor does not
    /// require a gradient (see [`Self::data_mut_through`]); otherwise the
    /// write follows `data_mut`.
    pub(crate) fn write_values_from(&mut self, source: &Tensor, through: bool) -> Result<()> {
        if self.shape != *source.shape() {
            return Err(MinitensorError::invalid_argument(format!(
                "copy_ expected source with shape {:?}, but received {:?}",
                self.shape.dims(),
                source.shape().dims()
            )));
        }

        if !self.device.is_cpu() {
            return Err(MinitensorError::invalid_operation(
                "copy_ currently supports only CPU tensors".to_string(),
            ));
        }

        // A tensor copied onto its own storage is already what it would become,
        // and it has to be answered here rather than by the copy below. For a
        // leaf that requires grad, `data_mut` writes through the shared buffer
        // instead of detaching it, so the source slice and the destination
        // slice would be the same memory -- a `&mut` and a `&` to one buffer,
        // which `copy_from_slice` is entitled to assume cannot happen. Equal
        // shapes over one buffer mean the same elements in the same order,
        // because a tensor's storage is always its contiguous layout, so this is
        // exactly the case where the copy changes nothing.
        if Arc::ptr_eq(&self.data, &source.data) {
            return Ok(());
        }

        let mut prepared: Cow<'_, Tensor> = Cow::Borrowed(source);

        if prepared.dtype() != self.dtype {
            prepared = Cow::Owned(prepared.astype(self.dtype)?);
        }

        if prepared.device() != self.device {
            prepared = Cow::Owned(prepared.to(self.device)?);
        }

        if !prepared.is_contiguous() {
            prepared = Cow::Owned(prepared.contiguous()?);
        }

        if !self.is_contiguous() {
            return Err(MinitensorError::invalid_operation(
                "copy_ currently requires the destination tensor to be contiguous".to_string(),
            ));
        }

        let dtype = self.dtype;
        {
            let dst_data = if through {
                self.data_mut_through()
            } else {
                self.data_mut()
            };
            match dtype {
                DataType::Float32 => {
                    let dst = dst_data.as_f32_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable float32 slice for copy_".to_string(),
                        )
                    })?;
                    let src = prepared.data().as_f32_slice().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to access float32 source data for copy_".to_string(),
                        )
                    })?;
                    copy_elements(dst, src);
                }
                DataType::Float64 => {
                    let dst = dst_data.as_f64_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable float64 slice for copy_".to_string(),
                        )
                    })?;
                    let src = prepared.data().as_f64_slice().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to access float64 source data for copy_".to_string(),
                        )
                    })?;
                    copy_elements(dst, src);
                }
                DataType::Int32 => {
                    let dst = dst_data.as_i32_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable int32 slice for copy_".to_string(),
                        )
                    })?;
                    let src = prepared.data().as_i32_slice().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to access int32 source data for copy_".to_string(),
                        )
                    })?;
                    copy_elements(dst, src);
                }
                DataType::Int64 => {
                    let dst = dst_data.as_i64_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable int64 slice for copy_".to_string(),
                        )
                    })?;
                    let src = prepared.data().as_i64_slice().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to access int64 source data for copy_".to_string(),
                        )
                    })?;
                    copy_elements(dst, src);
                }
                DataType::Bool => {
                    let dst = dst_data.as_bool_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable bool slice for copy_".to_string(),
                        )
                    })?;
                    let src = prepared.data().as_bool_slice().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to access bool source data for copy_".to_string(),
                        )
                    })?;
                    copy_elements(dst, src);
                }
            }
        }
        Ok(())
    }

    /// Fill the tensor in-place with ``value`` converted to the tensor dtype.
    pub fn fill_(&mut self, value: f64) -> Result<()> {
        self.ensure_not_consumed_by_graph("fill_")?;
        if !self.device.is_cpu() {
            return Err(MinitensorError::invalid_operation(
                "fill_ currently supports only CPU tensors".to_string(),
            ));
        }

        if !self.is_contiguous() {
            return Err(MinitensorError::invalid_operation(
                "fill_ currently requires contiguous tensors".to_string(),
            ));
        }

        let dtype = self.dtype;
        {
            let data = self.data_mut();
            match dtype {
                DataType::Float32 => {
                    let slice = data.as_f32_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable float32 slice for fill_".to_string(),
                        )
                    })?;
                    slice.fill(value as f32);
                }
                DataType::Float64 => {
                    let slice = data.as_f64_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable float64 slice for fill_".to_string(),
                        )
                    })?;
                    slice.fill(value);
                }
                DataType::Int32 => {
                    let slice = data.as_i32_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable int32 slice for fill_".to_string(),
                        )
                    })?;
                    slice.fill(value as i32);
                }
                DataType::Int64 => {
                    let slice = data.as_i64_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable int64 slice for fill_".to_string(),
                        )
                    })?;
                    slice.fill(value as i64);
                }
                DataType::Bool => {
                    let slice = data.as_bool_slice_mut().ok_or_else(|| {
                        MinitensorError::internal_error(
                            "failed to obtain mutable bool slice for fill_".to_string(),
                        )
                    })?;
                    slice.fill(value != 0.0);
                }
            }
        }

        self.refresh_autograd_metadata();
        if self.requires_grad {
            autograd::add_to_graph(self, None)?;
        }

        Ok(())
    }
}

impl Tensor {
    /// Detach tensor from computation graph
    #[inline(always)]
    pub fn detach(&self) -> Self {
        let mut detached = self.clone();
        detached.requires_grad = false;
        // A fresh identity, not just cleared metadata. The graph keys every
        // gradient by `TensorId`, so a detached tensor that kept its source's
        // id is the *same variable* to the tape however its own fields read:
        // `x.detach().requires_grad_(true)` registered a leaf under x's id, and
        // a backward through it accumulated into x's gradient slot. Training a
        // "frozen copy" wrote into the parameter it was copied from, and
        // `zero_grad` on one cleared the other.
        //
        // `detach_inplace` has always called this; only the by-value form did
        // not, so the two spellings of the same operation disagreed.
        detached.refresh_autograd_metadata();
        detached
    }

    /// Detach tensor from the computation graph in-place
    #[inline(always)]
    pub fn detach_inplace(&mut self) {
        self.requires_grad = false;
        self.refresh_autograd_metadata();
    }

    /// Check if tensors are approximately equal
    #[inline(always)]
    pub fn allclose(&self, other: &Tensor, rtol: f64, atol: f64) -> bool {
        self.allclose_with_equal_nan(other, rtol, atol, false)
    }

    /// Check if tensors are approximately equal, optionally treating NaNs at
    /// matching positions as equal: whether every element of
    /// [`crate::ops::comparison::isclose`] is, broadcast as it broadcasts.
    /// Tensors that cannot be broadcast together are not close.
    pub fn allclose_with_equal_nan(
        &self,
        other: &Tensor,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> bool {
        crate::ops::comparison::allclose(self, other, rtol, atol, equal_nan).unwrap_or(false)
    }

    /// Check if tensors are exactly equal
    #[inline(always)]
    pub fn array_equal(&self, other: &Tensor) -> bool {
        if self.shape != other.shape || self.dtype != other.dtype {
            return false;
        }

        // Byte comparison, but only for the dtypes whose bytes and values agree.
        //
        // Floats are not among them, in *both* directions: two NaNs share a bit
        // pattern and are not equal, and `+0.0` and `-0.0` differ in bits and
        // are. Running floats through here made `array_equal` disagree with the
        // library's own `eq`, which says exactly the opposite of both.
        //
        // `allclose_with_equal_nan` above already guards its byte path this way.
        if !self.dtype.is_float()
            && self.device.is_cpu()
            && other.device.is_cpu()
            && self.is_contiguous()
            && other.is_contiguous()
            && let (Some(a), Some(b)) = (self.data.as_bytes(), other.data.as_bytes())
        {
            return a == b;
        }

        // Slice equality, not a parallel element-by-element scan. `[T] == [T]`
        // compares with exactly the same semantics (NaN never equals NaN either
        // way) and lowers to a vectorized compare -- or a plain `memcmp` for the
        // integer and boolean dtypes -- where the parallel version handed rayon
        // one work item per element to run a single `==` behind a closure.
        macro_rules! arm {
            ($accessor:ident) => {
                match (self.data.$accessor(), other.data.$accessor()) {
                    (Some(mine), Some(theirs)) => mine == theirs,
                    _ => false,
                }
            };
        }
        match self.dtype {
            DataType::Float32 => arm!(as_f32_slice),
            DataType::Float64 => arm!(as_f64_slice),
            DataType::Int32 => arm!(as_i32_slice),
            DataType::Int64 => arm!(as_i64_slice),
            DataType::Bool => arm!(as_bool_slice),
        }
    }
}

// ===== formatting and tests =====
impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("device", &self.device)
            .field("requires_grad", &self.requires_grad)
            .field("tensor_id", &self.tensor_id)
            .field("has_grad_fn", &self.grad_fn.is_some())
            .field("has_grad", &self.grad.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::storage::TensorData;
    use crate::test_support::tensor_of;

    #[test]
    fn test_tensor_creation() {
        let shape = Shape::new(vec![2, 3]);
        let data = Arc::new(TensorData::zeros(shape.numel(), DataType::Float32));
        let tensor = Tensor::new(data, shape.clone(), DataType::Float32, Device::cpu(), false);

        assert_eq!(tensor.shape(), &shape);
        assert_eq!(tensor.dtype(), DataType::Float32);
        assert_eq!(tensor.device(), Device::cpu());
        assert!(!tensor.requires_grad());
        assert_eq!(tensor.ndim(), 2);
        assert_eq!(tensor.numel(), 6);
    }

    #[test]
    fn to_refuses_moves_it_cannot_perform() {
        let shape = Shape::new(vec![2, 3]);
        let data = Arc::new(TensorData::zeros(shape.numel(), DataType::Float32));
        let tensor = Tensor::new(data, shape, DataType::Float32, Device::cpu(), false);

        // A no-op move is the only supported one.
        let same = tensor.to(Device::cpu()).unwrap();
        assert_eq!(same.device(), Device::cpu());

        // Relabelling instead of copying would leave `device()` disagreeing
        // with the device recorded in the storage layout, and every accessor
        // reads the latter.
        for target in [Device::cuda(Some(0)), Device::metal(), Device::opencl(None)] {
            let err = tensor.to(target).unwrap_err();
            assert!(
                err.to_string().contains(&target.to_string()),
                "error should name the requested device: {err}"
            );
            assert_eq!(tensor.device(), Device::cpu(), "source must be untouched");
        }
    }

    #[test]
    fn test_tensor_view() {
        let shape = Shape::new(vec![2, 3]);
        let data = Arc::new(TensorData::zeros(shape.numel(), DataType::Float32));
        let tensor = Tensor::new(data, shape, DataType::Float32, Device::cpu(), false);

        let new_shape = Shape::new(vec![3, 2]);
        let reshaped = tensor.view(new_shape.clone()).unwrap();
        assert_eq!(reshaped.shape(), &new_shape);
        assert_eq!(reshaped.numel(), 6);
    }

    #[test]
    fn test_tensor_zeros_and_ones() {
        let shape = Shape::new(vec![2, 3]);

        let zeros = Tensor::zeros(shape.clone(), DataType::Float32, Device::cpu(), false);
        assert_eq!(zeros.shape(), &shape);
        assert_eq!(zeros.dtype(), DataType::Float32);
        assert!(!zeros.requires_grad());

        let ones = Tensor::ones(shape.clone(), DataType::Float32, Device::cpu(), true);
        assert_eq!(ones.shape(), &shape);
        assert_eq!(ones.dtype(), DataType::Float32);
        assert!(ones.requires_grad());
    }

    #[test]
    fn test_gradient_management() {
        let shape = Shape::new(vec![2, 2]);
        let mut tensor = Tensor::zeros(shape.clone(), DataType::Float32, Device::cpu(), true);

        // Initially no gradient
        assert!(!tensor.has_grad());
        assert!(tensor.grad().is_none());

        // Set a gradient
        let grad = Tensor::ones(shape.clone(), DataType::Float32, Device::cpu(), false);
        tensor.set_grad(Some(grad));
        assert!(tensor.has_grad());
        assert!(tensor.grad().is_some());

        // Clear gradient (should zero it in place)
        tensor.zero_grad(false);
        assert!(tensor.has_grad());
        let expected = Tensor::zeros(shape.clone(), DataType::Float32, Device::cpu(), false);
        assert!(tensor.grad().unwrap().allclose(&expected, 1e-6, 1e-6));
    }

    #[test]
    fn test_gradient_accumulation() {
        let shape = Shape::new(vec![2, 2]);
        let mut tensor = Tensor::zeros(shape.clone(), DataType::Float32, Device::cpu(), true);

        let grad1 = Tensor::ones(shape.clone(), DataType::Float32, Device::cpu(), false);
        let grad2 = Tensor::ones(shape.clone(), DataType::Float32, Device::cpu(), false);

        // Accumulate first gradient
        tensor.accumulate_grad(grad1).unwrap();
        assert!(tensor.has_grad());

        // Accumulate second gradient (should replace for now)
        tensor.accumulate_grad(grad2).unwrap();
        assert!(tensor.has_grad());
    }

    #[test]
    fn test_backward_scalar_tensor() {
        let shape = Shape::new(vec![1]);
        let tensor = Tensor::ones(shape, DataType::Float32, Device::cpu(), true);

        // This should work for scalar tensors and produce a gradient
        let result = tensor.backward(None);
        assert!(result.is_ok());
    }

    #[test]
    fn test_backward_non_scalar_error() {
        let tensor = Tensor::ones(Shape::new(vec![2]), DataType::Float32, Device::cpu(), true);
        let result = tensor.backward(None);
        assert!(result.is_err());
    }

    #[test]
    fn test_isnan_isinf_isfinite() {
        let data = vec![0.0f32, f32::NAN, f32::INFINITY, -5.0];
        let shape = Shape::new(vec![4]);
        let tensor = Tensor::new(
            Arc::new(TensorData::from_vec_f32(data.clone(), Device::cpu())),
            shape.clone(),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let isnan = tensor.isnan().unwrap();
        let isinf = tensor.isinf().unwrap();
        let isfinite = tensor.isfinite().unwrap();

        let isnan_data = isnan.data().as_bool_slice().unwrap();
        let isinf_data = isinf.data().as_bool_slice().unwrap();
        let isfinite_data = isfinite.data().as_bool_slice().unwrap();

        assert_eq!(isnan_data, &[false, true, false, false]);
        assert_eq!(isinf_data, &[false, false, true, false]);
        assert_eq!(isfinite_data, &[true, false, false, true]);
        assert_eq!(isnan.shape(), &shape);
    }

    #[test]
    fn test_clamp() {
        let data = vec![-2.0f32, -0.5, 0.5, 2.0];
        let shape = Shape::new(vec![4]);
        let tensor = Tensor::new(
            Arc::new(TensorData::from_vec_f32(data.clone(), Device::cpu())),
            shape.clone(),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let clamped = tensor.clamp(Some(-1.0), Some(1.0)).unwrap();
        let clamped_data = clamped.data().as_f32_slice().unwrap();
        assert_eq!(clamped_data, &[-1.0, -0.5, 0.5, 1.0]);
        assert_eq!(clamped.shape(), &shape);
    }

    #[test]
    fn test_astype() {
        let data = vec![1.5f32, -2.3];
        let shape = Shape::new(vec![2]);
        let tensor = Tensor::new(
            Arc::new(TensorData::from_vec_f32(data.clone(), Device::cpu())),
            shape.clone(),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let casted = tensor.astype(DataType::Float64).unwrap();
        let casted_data = casted.data().as_f64_slice().unwrap();
        assert!((casted_data[0] - 1.5).abs() < 1e-6);
        assert!((casted_data[1] - (-2.3)).abs() < 1e-6);
        assert_eq!(casted.shape(), &shape);

        let casted_int = tensor.astype(DataType::Int32).unwrap();
        let casted_int_data = casted_int.data().as_i32_slice().unwrap();
        assert_eq!(casted_int_data, &[1, -2]);
        assert_eq!(casted_int.shape(), &shape);

        let casted_bool = tensor.astype(DataType::Bool).unwrap();
        let casted_bool_data = casted_bool.data().as_bool_slice().unwrap();
        assert_eq!(casted_bool_data, &[true, true]);
    }

    #[test]
    fn test_astype_from_bool() {
        let data = vec![true, false, true];
        let shape = Shape::new(vec![3]);
        let tensor = Tensor::new(
            Arc::new(TensorData::from_vec_bool(data.clone(), Device::cpu())),
            shape.clone(),
            DataType::Bool,
            Device::cpu(),
            false,
        );

        let to_float = tensor.astype(DataType::Float32).unwrap();
        assert_eq!(to_float.data().as_f32_slice().unwrap(), &[1.0, 0.0, 1.0]);

        let to_int = tensor.astype(DataType::Int64).unwrap();
        assert_eq!(to_int.data().as_i64_slice().unwrap(), &[1, 0, 1]);
    }

    #[test]
    fn test_add_scalar_broadcasting() {
        let a = Tensor::ones(
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let scalar = Tensor::ones(Shape::scalar(), DataType::Float32, Device::cpu(), false);
        let result = a.add(&scalar).unwrap();
        assert_eq!(result.data().as_f32_slice().unwrap(), &[2.0; 6]);
        assert_eq!(result.shape(), &Shape::new(vec![2, 3]));
    }

    #[test]
    fn test_add_incompatible_shapes_error() {
        let a = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let b = Tensor::ones(
            Shape::new(vec![3, 1]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        assert!(a.add(&b).is_err());
    }

    #[test]
    fn test_view_shape_mismatch_error() {
        let shape = Shape::new(vec![2, 2]);
        let data = Arc::new(TensorData::zeros(shape.numel(), DataType::Float32));
        let tensor = Tensor::new(data, shape, DataType::Float32, Device::cpu(), false);
        let bad_shape = Shape::new(vec![3, 1]);
        assert!(tensor.view(bad_shape).is_err());
    }

    #[test]
    fn test_expanded_tensor_is_contiguous_and_viewable() {
        let data = TensorData::from_vec_f32(vec![1.0, 2.0, 3.0], Device::cpu());
        let tensor = Tensor::new(
            Arc::new(data),
            Shape::new(vec![1, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let expanded = tensor.expand(vec![4, 3]).unwrap();
        // `expand` materializes broadcast axes, so its result carries all 12
        // logical elements. When it handed back a stride-0 view instead, this
        // storage held only 3 and every consumer read the wrong data.
        assert!(expanded.is_contiguous());
        assert_eq!(expanded.data().numel(), 12);

        let flat = expanded.view(Shape::new(vec![12])).unwrap();
        assert_eq!(
            flat.data().as_f32_slice().unwrap(),
            &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn an_extent_of_one_expands_to_none() {
        let row = tensor_of(vec![1.0f32, 2.0, 3.0], vec![1, 3], true);
        for (dims, want) in [
            (vec![0, 3], vec![0, 3]),
            (vec![0, -1], vec![0, 3]),
            (vec![2, 0, 3], vec![2, 0, 3]),
            (vec![0, 1, 3], vec![0, 1, 3]),
        ] {
            let none = row.expand(dims).unwrap();
            assert_eq!(none.shape().dims(), &want[..]);
            assert_eq!(none.data().numel(), 0);
            let grads = crate::autograd::backward_collect(&none, Some(none.detach())).unwrap();
            let grad = grads.get(&row.id()).expect("the row's gradient");
            assert_eq!(grad.shape().dims(), &[1, 3]);
            // Gradients add up on a leaf, and these are all of nothing.
            assert_eq!(grad.data().as_f32_slice().unwrap(), &[0.0; 3]);
        }
        // An extent that is not one is no other, none included.
        assert!(row.expand(vec![1, 0]).is_err());
    }

    #[test]
    fn test_contiguous_participates_in_autograd() {
        // `contiguous()` materializes a copy but must keep gradient flow to
        // the source (identity backward). Regression test: the producer-buffer
        // rewrite once dropped the IdentityBackward attachment, which only the
        // Python differential suite caught.
        let data = TensorData::from_vec_f32(vec![1.0, 2.0, 3.0], Device::cpu());
        let tensor = Tensor::new(
            Arc::new(data),
            Shape::new(vec![1, 3]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let expanded = tensor.expand(vec![2, 3]).unwrap();
        let materialized = expanded.contiguous().unwrap();
        assert!(materialized.requires_grad());
        assert!(materialized.grad_fn().is_some());

        let loss = crate::ops::reduction::sum(&materialized, None, false).unwrap();
        let grads = crate::autograd::backward_collect(&loss, None).unwrap();
        let grad = grads.get(&tensor.id()).expect("source tensor gradient");
        // Each source element is broadcast into 2 rows, so its gradient is 2.
        assert_eq!(grad.data().as_f32_slice().unwrap(), &[2.0, 2.0, 2.0]);
    }

    #[test]
    fn test_contiguous_matches_strided_view_values() {
        // transpose().contiguous() must gather through the view's strides.
        let data = TensorData::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Device::cpu());
        let tensor = Tensor::new(
            Arc::new(data),
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let transposed = tensor.transpose(0, 1).unwrap();
        assert_eq!(
            transposed.data().as_f32_slice().unwrap(),
            &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn test_reshape_materializes_non_contiguous_tensor() {
        let data = TensorData::from_vec_f32(vec![1.0, 2.0, 3.0], Device::cpu());
        let tensor = Tensor::new(
            Arc::new(data),
            Shape::new(vec![1, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let expanded = tensor.expand(vec![4, 3]).unwrap();
        let reshaped = expanded.reshape(Shape::new(vec![12])).unwrap();
        assert_eq!(reshaped.shape().dims(), &[12]);
        // Storage must now really contain all 12 broadcast elements.
        assert_eq!(reshaped.data().numel(), 12);
        assert_eq!(
            reshaped.data().as_f32_slice().unwrap(),
            &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        );

        // The ops-layer reshape must materialise as well.
        let via_op = crate::ops::shape_ops::reshape(&expanded, Shape::new(vec![12])).unwrap();
        assert_eq!(via_op.data().numel(), 12);
        assert_eq!(
            via_op.data().as_f32_slice().unwrap(),
            &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn test_reshape_scalar_to_vector() {
        let scalar = Tensor::ones(Shape::scalar(), DataType::Float32, Device::cpu(), false);
        let reshaped = scalar.reshape(Shape::new(vec![1])).unwrap();
        assert_eq!(reshaped.shape().dims(), &[1]);
        assert_eq!(reshaped.data().as_f32_slice().unwrap(), &[1.0]);
    }

    #[test]
    fn test_transpose_basic() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor = Tensor::new(
            Arc::new(TensorData::from_vec_f32(data, Device::cpu())),
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let transposed = tensor.transpose(0, 1).unwrap();
        assert_eq!(transposed.shape().dims(), &[3, 2]);
        assert_eq!(
            transposed.data().as_f32_slice().unwrap(),
            &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn test_transpose_out_of_bounds() {
        let tensor = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        assert!(tensor.transpose(0, 2).is_err());
    }

    #[test]
    fn test_transpose_same_dim_noop() {
        let tensor = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let transposed = tensor.transpose(1, 1).unwrap();
        assert_eq!(transposed.data().as_f32_slice().unwrap(), &[1.0; 4]);
        assert_eq!(transposed.shape().dims(), &[2, 2]);
    }

    #[test]
    fn test_astype_multiple_conversions() {
        let base = Tensor::new(
            Arc::new(TensorData::from_vec_f32(
                vec![1.5, -2.0, 0.0],
                Device::cpu(),
            )),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let as_i32 = base.astype(DataType::Int32).unwrap();
        assert_eq!(as_i32.data().as_i32_slice().unwrap(), &[1, -2, 0]);

        let as_bool = as_i32.astype(DataType::Bool).unwrap();
        assert_eq!(
            as_bool.data().as_bool_slice().unwrap(),
            &[true, true, false]
        );

        let as_f64 = as_bool.astype(DataType::Float64).unwrap();
        assert_eq!(as_f64.data().as_f64_slice().unwrap(), &[1.0, 1.0, 0.0]);
    }

    #[test]
    fn test_astype_parallel_large_buffer() {
        let size = 2048;
        let data: Vec<f32> = (0..size).map(|v| v as f32).collect();
        let tensor = Tensor::new(
            Arc::new(TensorData::from_vec_f32(data, Device::cpu())),
            Shape::new(vec![size]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let converted = tensor.astype(DataType::Int32).unwrap();
        let expected: Vec<i32> = (0..size).map(|v| v as i32).collect();
        assert_eq!(
            converted.data().as_i32_slice().unwrap(),
            expected.as_slice()
        );
    }

    #[test]
    fn test_array_equal_fast_path() {
        let t1 = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 2.0, 3.0], Device::cpu())),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let t2 = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 2.0, 3.0], Device::cpu())),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        assert!(t1.array_equal(&t2));
        assert!(t1.allclose(&t2, 0.0, 0.0));
    }

    #[test]
    fn test_array_equal_mismatch() {
        let t1 = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 2.0], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let t2 = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 2.1], Device::cpu())),
            Shape::new(vec![2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        assert!(!t1.array_equal(&t2));
        assert!(!t1.allclose(&t2, 1e-5, 1e-5));
    }

    #[test]
    fn test_array_equal_zero_sized() {
        let empty1 = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![], Device::cpu())),
            Shape::new(vec![0]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let empty2 = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![], Device::cpu())),
            Shape::new(vec![0]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        assert!(empty1.array_equal(&empty2));
    }

    #[test]
    fn test_deep_clone_independent_storage() {
        let shape = Shape::new(vec![2, 2]);
        let data = Arc::new(TensorData::from_vec_f32(
            vec![1.0, 2.0, 3.0, 4.0],
            Device::cpu(),
        ));
        let tensor = Tensor::new(data, shape.clone(), DataType::Float32, Device::cpu(), false);

        let mut cloned = tensor.deep_clone().unwrap();
        {
            let slice = cloned.data_mut().as_f32_slice_mut().unwrap();
            slice[0] = 42.0;
        }

        let original_slice = tensor.data().as_f32_slice().unwrap();
        assert_eq!(original_slice, &[1.0, 2.0, 3.0, 4.0]);
        let cloned_slice = cloned.data().as_f32_slice().unwrap();
        assert_eq!(cloned_slice, &[42.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_deep_clone_preserves_gradients() {
        let shape = Shape::new(vec![3]);
        let data = Arc::new(TensorData::from_vec_f32(
            vec![1.0, -2.0, 3.0],
            Device::cpu(),
        ));
        let mut tensor = Tensor::new(data, shape.clone(), DataType::Float32, Device::cpu(), true);
        tensor.zero_grad(true);

        let cloned = tensor.deep_clone().unwrap();
        assert!(cloned.requires_grad());

        let grad = Tensor::new(
            Arc::new(TensorData::from_vec_f32(
                vec![0.5, -1.0, 2.0],
                Device::cpu(),
            )),
            shape,
            DataType::Float32,
            Device::cpu(),
            false,
        );
        cloned.backward(Some(grad.clone())).unwrap();

        let accumulated = autograd::get_gradient(&tensor).expect("gradient should be set");
        assert!(accumulated.allclose(&grad, 1e-6, 1e-6));
    }

    #[test]
    fn test_expand_materialises_broadcast_axes() {
        let base = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 2.0], Device::cpu())),
            Shape::new(vec![2, 1]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let expanded = base
            .expand(vec![2isize, 3isize])
            .expect("expand should succeed");
        assert_eq!(expanded.shape().dims(), &[2, 3]);
        let values = expanded
            .data()
            .as_f32_slice()
            .expect("materialised data should be accessible")
            .to_vec();
        assert_eq!(values, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);

        // Already contiguous, so `contiguous()` is a free hand-back rather
        // than a second copy.
        let contiguous = expanded.contiguous().expect("contiguous should succeed");
        assert!(Arc::ptr_eq(expanded.data(), contiguous.data()));
    }

    /// `index_assign` follows the same rule as every other in-place write:
    /// shared storage is written through for a leaf parameter, and copied for
    /// anything detached or non-leaf.
    #[test]
    fn test_index_assign_writes_through_shared_leaf_storage() {
        use crate::device::Device;

        let mut param = Tensor::zeros(
            Shape::new(vec![3]),
            DataType::Float64,
            Device::cpu(),
            true, // leaf parameter: requires_grad, no grad_fn
        );
        // A second handle on the same storage, as `parameters()` produces.
        let handle = param.clone();

        param
            .index_assign(
                &[TensorIndex::Index(1)],
                &Tensor::ones(Shape::new(vec![1]), DataType::Float64, Device::cpu(), false),
            )
            .unwrap();

        // The other handle sees it, because they share one buffer.
        assert_eq!(handle.data().as_f64_slice().unwrap(), &[0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_index_assign_copies_for_detached_storage() {
        use crate::device::Device;

        let source = Tensor::zeros(Shape::new(vec![3]), DataType::Float64, Device::cpu(), true);
        // Detaching clears requires_grad, which selects the copy-on-write path.
        let mut detached = source.detach();

        detached
            .index_assign(
                &[TensorIndex::Index(1)],
                &Tensor::ones(Shape::new(vec![1]), DataType::Float64, Device::cpu(), false),
            )
            .unwrap();

        assert_eq!(detached.data().as_f64_slice().unwrap(), &[0.0, 1.0, 0.0]);
        assert_eq!(source.data().as_f64_slice().unwrap(), &[0.0, 0.0, 0.0]);
    }

    /// The write reads the value through the destination's accessor, so a
    /// value of another dtype has no slice there to read. That used to reach
    /// an `unwrap` on `None` and abort the process; it is an error now, and
    /// the destination is left as it was.
    #[test]
    fn test_index_assign_refuses_a_value_of_another_dtype() {
        use crate::device::Device;

        for dtype in [DataType::Float32, DataType::Int64, DataType::Bool] {
            let mut destination =
                Tensor::zeros(Shape::new(vec![3]), DataType::Float64, Device::cpu(), false);
            let value = Tensor::ones(Shape::new(vec![1]), dtype, Device::cpu(), false);

            let refused = destination.index_assign(&[TensorIndex::Index(1)], &value);

            assert!(refused.is_err(), "{dtype:?} was accepted");
            let message = refused.unwrap_err().to_string();
            assert!(
                message.contains("expected Float64"),
                "the destination is the dtype expected, got: {message}"
            );
            assert_eq!(destination.data().as_f64_slice().unwrap(), &[0.0, 0.0, 0.0]);
        }
    }
}

#[cfg(test)]
mod float_predicate_tests {
    use super::*;
    use crate::device::Device;

    fn tensor_f32(data: Vec<f32>) -> Tensor {
        let shape = Shape::new(vec![data.len()]);
        Tensor::new(
            Arc::new(TensorData::from_vec::<f32>(
                data,
                DataType::Float32,
                Device::cpu(),
            )),
            shape,
            DataType::Float32,
            Device::cpu(),
            false,
        )
    }

    fn tensor_i64(data: Vec<i64>) -> Tensor {
        let shape = Shape::new(vec![data.len()]);
        Tensor::new(
            Arc::new(TensorData::from_vec::<i64>(
                data,
                DataType::Int64,
                Device::cpu(),
            )),
            shape,
            DataType::Int64,
            Device::cpu(),
            false,
        )
    }

    const SPECIALS: [f32; 7] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1.0,
        -1.5,
    ];

    /// The three predicates partition every float: exactly one of "NaN",
    /// "infinite" and "finite" holds for each. Checked below the parallel
    /// threshold and above it, at a length that leaves a partial chunk.
    #[test]
    fn the_predicates_partition_every_float() {
        for len in [SPECIALS.len(), PAR_THRESHOLD + 37] {
            let data: Vec<f32> = (0..len).map(|i| SPECIALS[i % SPECIALS.len()]).collect();
            let t = tensor_f32(data.clone());
            let nan = t.isnan().unwrap();
            let inf = t.isinf().unwrap();
            let fin = t.isfinite().unwrap();
            let (nan, inf, fin) = (
                nan.data().as_bool_slice().unwrap().to_vec(),
                inf.data().as_bool_slice().unwrap().to_vec(),
                fin.data().as_bool_slice().unwrap().to_vec(),
            );
            assert_eq!(nan.len(), len);
            for i in 0..len {
                let x = data[i];
                assert_eq!(nan[i], x.is_nan(), "isnan({x}) at {i}, len {len}");
                assert_eq!(inf[i], x.is_infinite(), "isinf({x}) at {i}, len {len}");
                assert_eq!(fin[i], x.is_finite(), "isfinite({x}) at {i}, len {len}");
                assert_eq!(
                    nan[i] as u8 + inf[i] as u8 + fin[i] as u8,
                    1,
                    "{x} answered to {} of the three",
                    nan[i] as u8 + inf[i] as u8 + fin[i] as u8
                );
            }
        }
    }

    /// A dtype that cannot hold NaN or infinity answers the whole set at once:
    /// nothing is NaN, nothing is infinite, everything is finite.
    #[test]
    fn exact_dtypes_are_entirely_finite() {
        let t = tensor_i64(vec![i64::MIN, -1, 0, 1, i64::MAX]);
        assert_eq!(
            t.isnan().unwrap().data().as_bool_slice().unwrap(),
            &[false; 5]
        );
        assert_eq!(
            t.isinf().unwrap().data().as_bool_slice().unwrap(),
            &[false; 5]
        );
        assert_eq!(
            t.isfinite().unwrap().data().as_bool_slice().unwrap(),
            &[true; 5]
        );
        assert!(!t.has_nan());
        assert!(!t.has_inf());
    }

    /// `has_nan`/`has_inf` short-circuit across the parallel split, so the
    /// position of the one hit must not matter -- including when it is the very
    /// last element, which a worker other than the first has to find.
    #[test]
    fn the_whole_tensor_queries_find_a_hit_anywhere() {
        for len in [8usize, PAR_THRESHOLD + 5] {
            for &pos in &[0usize, 1, len / 2, len - 1] {
                let mut data = vec![1.0f32; len];
                data[pos] = f32::NAN;
                let t = tensor_f32(data.clone());
                assert!(t.has_nan(), "NaN at {pos} of {len}");
                assert!(!t.has_inf(), "no inf expected, {pos} of {len}");

                data[pos] = f32::NEG_INFINITY;
                let t = tensor_f32(data);
                assert!(t.has_inf(), "inf at {pos} of {len}");
                assert!(!t.has_nan(), "no NaN expected, {pos} of {len}");
            }
            assert!(!tensor_f32(vec![1.0; len]).has_nan());
            assert!(!tensor_f32(vec![1.0; len]).has_inf());
        }
    }

    /// An empty tensor has no hits and produces no elements.
    #[test]
    fn empty_tensors_answer_emptily() {
        let t = tensor_f32(Vec::new());
        assert!(!t.has_nan());
        assert!(!t.has_inf());
        assert!(
            t.isnan()
                .unwrap()
                .data()
                .as_bool_slice()
                .unwrap()
                .is_empty()
        );
        assert!(
            t.isfinite()
                .unwrap()
                .data()
                .as_bool_slice()
                .unwrap()
                .is_empty()
        );
    }

    /// `copy_` from a tensor over the same storage. For a leaf that requires
    /// grad `data_mut` writes through the shared buffer rather than detaching
    /// it, so without the early return the destination and source slices
    /// handed to `copy_from_slice` would be one buffer. The answer is the
    /// values unchanged, in both the shared-storage case and the ordinary one.
    #[test]
    fn copying_a_tensor_onto_its_own_storage_changes_nothing() {
        for requires_grad in [false, true] {
            let mut target = tensor_f32(vec![1.5, -2.0, 3.25, 0.0]);
            target.requires_grad = requires_grad;
            let source = target.clone();
            assert!(Arc::ptr_eq(&target.data, &source.data));
            target.copy_(&source).unwrap();
            assert_eq!(
                target.data().as_f32_slice().unwrap(),
                &[1.5, -2.0, 3.25, 0.0],
                "requires_grad = {requires_grad}"
            );
        }
    }

    /// `index_assign` from a value over the same storage: the whole tensor
    /// into itself, which is the only shape such a value can take and still
    /// pass the broadcast check. For a leaf that requires grad this is the
    /// write-through path, where the value is now copied before the write.
    #[test]
    fn assigning_a_tensor_into_itself_changes_nothing() {
        for requires_grad in [false, true] {
            let mut target = tensor_f32(vec![1.5, -2.0, 3.25, 0.0]);
            target.requires_grad = requires_grad;
            let value = target.clone();
            target
                .index_assign(
                    &[TensorIndex::Slice {
                        start: 0,
                        end: 4,
                        step: 1,
                    }],
                    &value,
                )
                .unwrap();
            assert_eq!(
                target.data().as_f32_slice().unwrap(),
                &[1.5, -2.0, 3.25, 0.0],
                "requires_grad = {requires_grad}"
            );
        }
    }
}
