// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic::exact_sum::Summed,
    ops::floats::{float_tensor, nearest_for, with_float_type},
    ops::map::binary_map,
    ops::{arithmetic, linalg, minmax, reduction, selection},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) use crate::ops::map::PAR_THRESHOLD;

/// Unique identifier for tensors in the computation graph
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(usize);

impl TensorId {
    /// Create a new unique tensor ID
    pub fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        Self(COUNTER.fetch_add(1, Ordering::Relaxed))
    }
}

impl Default for TensorId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for TensorId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TensorId({})", self.0)
    }
}

/// Trait for gradient functions in the computation graph
pub trait GradientFunction: Send + Sync {
    /// Compute gradients for inputs given the output gradient
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>>;

    /// Get the input tensor IDs that this function depends on
    fn input_ids(&self) -> &[TensorId];

    /// Name of the gradient function used for debugging and introspection
    fn name(&self) -> &'static str {
        let full = std::any::type_name::<Self>();
        match full.rsplit("::").next() {
            Some(name) => name,
            None => full,
        }
    }

    /// Let go of the gradient functions before this one, once a backward pass
    /// that does not retain the graph has used them. Only the links
    /// [`with_grad_fn`] adds hold any; a function's own saved tensors are its
    /// business.
    fn release_upstream(&self) {}
}

pub use crate::autograd::graph::{BackwardStep, ComputationGraph, execute_backward_plan};

// Thread-local computation graph to avoid cross-test interference
thread_local! {
    static GLOBAL_GRAPH: std::cell::RefCell<ComputationGraph> =
        std::cell::RefCell::new(ComputationGraph::new());
}

thread_local! {
    static GRAPH_CONSUMED: Cell<bool> = const { Cell::new(false) };
}

// Thread-local gradient recording mode. While disabled, `add_to_graph` is a
// no-op, so tensor operations do not record autograd nodes. The backward pass
// disables recording while it executes gradient kernels; previously this was
// enforced only by the accident that the graph happened to be borrowed, which
// silently dropped registrations instead of making the policy explicit.
thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Query whether autograd recording is currently enabled on this thread.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|flag| flag.get())
}

/// Whether an operation that records one gradient node of its own, written by
/// hand, is to record it: recording is on, and one of `inputs`, the tensors it
/// differentiates with respect to, asks for a gradient.
///
/// An operation whose forward is made of others must run those with recording
/// *off* ([`NoGradGuard`]): once its own node is on the result, the nodes they
/// would have recorded are no longer reachable from it, so a backward pass
/// never walks them and `release_saved_subgraph` never releases them. They and
/// every tensor they saved would then sit in the graph until something cleared
/// the whole thing. With recording off the result does not ask for a gradient
/// on its own, which is what this decides instead: call it *before* opening
/// the guard, then mark the finished result with `requires_grad_(true)`.
pub(crate) fn manual_backward_needed(inputs: &[&Tensor]) -> bool {
    is_grad_enabled() && inputs.iter().any(|t| t.requires_grad())
}

/// Enable or disable autograd recording on this thread, returning the
/// previous state. Building block for user-facing `no_grad()` /
/// `enable_grad()` context managers.
pub fn set_grad_enabled(enabled: bool) -> bool {
    GRAD_ENABLED.with(|flag| flag.replace(enabled))
}

/// RAII guard that disables autograd recording for its lifetime.
///
/// Used internally by the backward pass; also usable as a building block for a
/// user-facing `no_grad` mode.
pub struct NoGradGuard {
    prev: bool,
}

impl NoGradGuard {
    pub fn new() -> Self {
        let prev = GRAD_ENABLED.with(|flag| flag.replace(false));
        Self { prev }
    }
}

impl Default for NoGradGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        GRAD_ENABLED.with(|flag| flag.set(prev));
    }
}

/// Add a tensor and its gradient function to the global computation graph
pub fn add_to_graph(tensor: &Tensor, grad_fn: Option<Arc<dyn GradientFunction>>) -> Result<()> {
    if !is_grad_enabled() {
        return Ok(());
    }
    GLOBAL_GRAPH.with(|graph| {
        graph
            .borrow_mut()
            .add_tensor_with_grad_req(tensor.id(), grad_fn, tensor.requires_grad());
    });
    reset_graph_consumed();
    Ok(())
}

/// Record `grad_fn` as the operation that produced `output`, and hand the
/// output back.
///
/// Every differentiable op ends the same two steps: set the gradient function
/// on the output, and add the node to the graph — the same `Arc` in both.
/// Written out at each of the seventy-odd call sites, they are two steps that
/// have to agree, and doing only the first is not a compile error. It produces
/// a tensor that reports `requires_grad` with nothing behind it, which a
/// backward pass then walks straight past: the parameter simply receives no
/// gradient, and an optimizer skips it in silence.
///
/// Taking the output by value is what makes the pair inseparable — there is no
/// half-attached tensor to hold.
///
/// The output owns the node, linked to the nodes before it (see
/// [`ComputationGraph::record`]);
/// the graph only records where to find it.
pub fn with_grad_fn(mut output: Tensor, grad_fn: Arc<dyn GradientFunction>) -> Result<Tensor> {
    if !is_grad_enabled() {
        output.set_grad_fn(Some(grad_fn));
        return Ok(output);
    }
    let requires_grad = output.requires_grad();
    let linked = GLOBAL_GRAPH.with(|graph| {
        graph
            .borrow_mut()
            .record(output.id(), grad_fn, requires_grad)
    });
    output.set_grad_fn(Some(linked));
    reset_graph_consumed();
    Ok(output)
}

fn implicit_gradient(tensor: &Tensor, grad_output: Option<Tensor>) -> Result<Tensor> {
    match grad_output {
        Some(g) => Ok(g),
        None => {
            if tensor.numel() != 1 {
                return Err(MinitensorError::gradient_error_with_suggestion(
                    format!(
                        "Gradient can only be implicitly created for scalar tensors, and this one has {} elements",
                        tensor.numel()
                    ),
                    "Reduce it to a scalar first (for example with .sum()), or pass backward() a gradient of the same shape",
                    None,
                ));
            }
            Ok(Tensor::ones(
                tensor.shape().clone(),
                tensor.dtype(),
                tensor.device(),
                false,
            ))
        }
    }
}

/// Perform backward pass from the given tensor using the global computation
/// graph. Gradients are stored in the graph and can be read individually with
/// [`get_gradient`]; nothing is cloned on this path.
///
/// The graph is only borrowed to plan the pass and to store the results, so
/// gradient kernels run without holding the thread-local borrow.
pub fn backward(tensor: &Tensor, grad_output: Option<Tensor>) -> Result<()> {
    let grad = implicit_gradient(tensor, grad_output)?;

    let plan = GLOBAL_GRAPH.with(|graph| {
        let graph = graph.borrow();
        if !graph.contains_tensor(tensor.id()) && is_graph_consumed() {
            return Err(MinitensorError::gradient_error_with_suggestion(
                "Computation graph for this tensor has already been freed",
                "Re-run the forward pass or call backward(retain_graph=True)",
                None,
            ));
        }
        // A tensor that was recorded but has no live node here has a history
        // this pass cannot walk. Walking nothing used to succeed, leaving every
        // `.grad` at `None` -- which an optimizer reads as "not used by this
        // loss" and skips in silence.
        if tensor.grad_fn().is_some() && !graph.contains_live(tensor.id()) {
            return Err(MinitensorError::gradient_error_with_suggestion(
                "This tensor's autograd graph is not on this thread: an earlier backward \
                 released it, clear_autograd_graph() cleared it, or another thread recorded \
                 it (each thread records its own graph)",
                "Run the forward pass again, on the thread that calls backward()",
                None,
            ));
        }
        graph.plan_backward(tensor.id())
    })?;

    let gradients = {
        // Gradient kernels must not record new autograd nodes.
        let _guard = NoGradGuard::new();
        execute_backward_plan(&plan, tensor.id(), grad)?
    };

    // Accumulate into the stored gradients (`.grad` adds up across backward
    // passes until `zero_grad`). The guard keeps the in-place
    // accumulation adds from trying to re-borrow the graph or record nodes.
    let _guard = NoGradGuard::new();
    GLOBAL_GRAPH.with(|graph| graph.borrow_mut().accumulate_gradients(gradients))?;
    Ok(())
}

/// Perform a backward pass and return a snapshot of every gradient computed.
///
/// This clones the full gradient map and exists for tests and diagnostics;
/// production code should call [`backward`] and read the gradients it needs
/// via [`get_gradient`].
pub fn backward_collect(
    tensor: &Tensor,
    grad_output: Option<Tensor>,
) -> Result<FxHashMap<TensorId, Tensor>> {
    backward(tensor, grad_output)?;
    Ok(GLOBAL_GRAPH.with(|graph| graph.borrow().gradients_snapshot()))
}

/// Whether a live backward node still needs this tensor's current values.
///
/// Backward nodes keep their operands by `Arc`, so a leaf that requires grad
/// shares storage with every node that consumed it. That sharing is deliberate
/// -- it is what lets a `layer.weight` handle write through to the layer -- but
/// it means mutating such a leaf between the forward and the backward silently
/// changes what the backward reads. Callers of in-place mutators use this to
/// refuse instead.
pub fn is_consumed_by_live_graph(tensor: &Tensor) -> bool {
    GLOBAL_GRAPH.with(|graph| graph.borrow().has_dependents(tensor.id()))
}

/// Release the autograd nodes (and the tensors they saved for backward)
/// reachable from `tensor`. Stored gradients remain available. Called by the
/// bindings after a non-retaining backward pass so saved activations are freed
/// immediately rather than at the next optimizer step.
pub fn release_saved_subgraph(tensor: &Tensor) {
    let released =
        GLOBAL_GRAPH.with(|graph| graph.borrow_mut().release_saved_subgraph(tensor.id()));
    // After the borrow: unlinking can drop the pass's history, and dropping
    // can reach user code (a Python `Function`'s context) that records again.
    for function in &released {
        function.release_upstream();
    }
}

/// Get the gradient for a tensor from the last backward pass
pub fn get_gradient(tensor: &Tensor) -> Option<Tensor> {
    GLOBAL_GRAPH.with(|graph| graph.borrow().get_gradient(tensor.id()).cloned())
}

/// Clear all stored gradients in the global computation graph
pub fn zero_gradients() {
    GLOBAL_GRAPH.with(|graph| graph.borrow_mut().zero_grad());
}

/// Remove the stored gradient for a single tensor from the global graph,
/// returning it. Also the "take" half of a read-modify-write on a stored
/// gradient (see [`set_gradient`]) — taking it out first keeps the mutation
/// from having to copy on write.
pub fn clear_gradient(tensor: &Tensor) -> Option<Tensor> {
    GLOBAL_GRAPH.with(|graph| graph.borrow_mut().remove_gradient(tensor.id()))
}

/// Store `grad` as the gradient for `tensor` in the global graph, replacing
/// any gradient already recorded for it.
///
/// This is an overwrite, not an accumulation: it exists so in-place gradient
/// transforms (gradient clipping, custom scaling) can write their result back
/// to the map that [`get_gradient`] and the optimizers read from.
pub fn set_gradient(tensor: &Tensor, grad: Tensor) {
    GLOBAL_GRAPH.with(|graph| graph.borrow_mut().set_gradient(tensor.id(), grad));
}

/// Clear the global computation graph
pub fn clear_graph() -> Result<()> {
    GLOBAL_GRAPH.with(|graph| {
        *graph.borrow_mut() = ComputationGraph::new();
    });
    reset_graph_consumed();
    Ok(())
}

/// How many nodes the global graph currently holds, and how many gradients it
/// has stored.
///
/// This is the way to see how much the autograd graph is holding. A node lives
/// as long as some tensor can still backpropagate through it, so a count that
/// climbs across iterations means results are being kept -- appended to a
/// list, say -- each holding the history that produced it. Released nodes are
/// swept before counting.
pub fn graph_size() -> (usize, usize) {
    GLOBAL_GRAPH.with(|graph| {
        let mut graph = graph.borrow_mut();
        graph.sweep();
        (graph.num_nodes(), graph.num_gradients())
    })
}

#[cfg(test)]
pub(crate) fn graph_node_count() -> usize {
    graph_size().0
}

/// Every entry the graph holds, released nodes included: what has been
/// recorded, rather than what is still alive.
#[cfg(test)]
pub(crate) fn graph_entry_count() -> usize {
    GLOBAL_GRAPH.with(|graph| graph.borrow().num_nodes())
}

/// How many gradients the graph currently stores. Used by the test that holds
/// the line on repeated backward passes not growing it without bound.
#[cfg(test)]
pub(crate) fn graph_gradient_count() -> usize {
    graph_size().1
}

/// Mark the computation graph as consumed after a backward pass completes.
pub fn mark_graph_consumed() {
    GRAPH_CONSUMED.with(|flag| flag.set(true));
}

/// Reset the consumed flag so that future backward passes are permitted.
pub fn reset_graph_consumed() {
    GRAPH_CONSUMED.with(|flag| flag.set(false));
}

/// Query whether the active computation graph has already been consumed.
pub fn is_graph_consumed() -> bool {
    GRAPH_CONSUMED.with(|flag| flag.get())
}

/// Helper function to reduce gradients for broadcasting
pub(crate) fn reduce_gradient_for_broadcasting(
    grad_output: &Tensor,
    target_shape: &Shape,
) -> Result<Tensor> {
    if grad_output.shape() == target_shape {
        return Ok(grad_output.clone());
    }

    let grad_dims = grad_output.shape().dims();
    let target_dims = target_shape.dims();
    if target_dims.len() > grad_dims.len() {
        return Err(MinitensorError::BroadcastError {
            shape1: grad_dims.to_vec(),
            shape2: target_dims.to_vec(),
            suggestion: Some(
                "Ensure the target shape has no more dimensions than the gradient output."
                    .to_string(),
            ),
            context: Some("reduce_gradient_for_broadcasting".to_string()),
        });
    }
    let extra = grad_dims.len() - target_dims.len();

    // Use a stack-allocated small vector and pre-allocate enough capacity to
    // hold all potential broadcast axes. This avoids repeated reallocations for
    // higher dimensional tensors.
    let mut axes_to_sum: SmallVec<[usize; 8]> = SmallVec::with_capacity(grad_dims.len());
    axes_to_sum.extend(0..extra);
    for i in 0..target_dims.len() {
        let gdim = grad_dims[extra + i];
        let tdim = target_dims[i];
        if tdim == 1 {
            if gdim != 1 {
                axes_to_sum.push(extra + i);
            }
        } else if gdim != tdim {
            return Err(MinitensorError::BroadcastError {
                shape1: grad_dims.to_vec(),
                shape2: target_dims.to_vec(),
                suggestion: Some(
                    "Ensure each target dimension is 1 or matches the gradient dimension."
                        .to_string(),
                ),
                context: Some("reduce_gradient_for_broadcasting".to_string()),
            });
        }
    }

    if axes_to_sum.is_empty() {
        return Ok(grad_output.clone());
    }

    let mut axes = Vec::with_capacity(axes_to_sum.len());
    for axis in axes_to_sum {
        axes.push(axis as isize);
    }
    let mut grad = reduction::sum(grad_output, Some(axes), true)?;

    if grad.shape() != target_shape {
        grad = grad.view(target_shape.clone())?;
    }

    Ok(grad)
}

/// Build the gradient of a unary element-wise operation from one saved operand
/// and the incoming gradient.
///
/// Every such gradient has the same shape: dispatch on the float dtype, fetch
/// the two slices, walk them in lockstep, and write `f(saved[i],
/// grad_output[i])` into a fresh buffer. Spelling that out per operation cost
/// ~70 lines of identical boilerplate each, and left the walk sequential over a
/// buffer that `TensorData::uninitialized_on_device` had just `memset` to zero.
/// Routing it through [`binary_map`](crate::ops::map::binary_map) writes every
/// output element exactly once (no zeroing pass) and parallelizes above the
/// binary threshold.
///
/// `saved` is whichever operand the local derivative is expressed in — the
/// input for SiLU/GELU/softplus/softsign, the output for ELU/SELU — so the
/// caller keeps that choice. The two closures let each dtype compute in its own
/// precision instead of promoting f32 work to f64.
pub(crate) fn unary_chain_grad<F32Op, F64Op>(
    saved: &Tensor,
    grad_output: &Tensor,
    op: &str,
    f32_op: F32Op,
    f64_op: F64Op,
) -> Result<Tensor>
where
    F32Op: Fn(f32, f32) -> f32 + Send + Sync,
    F64Op: Fn(f64, f64) -> f64 + Send + Sync,
{
    // The zipped loops this replaces truncated to the shorter operand, so a
    // mismatched gradient silently produced a partly-zero result instead of an
    // error. Element-wise ops always hand back a gradient shaped like their
    // output, so this only fires on a genuine bug.
    if grad_output.numel() != saved.numel() {
        return Err(MinitensorError::shape_mismatch(
            grad_output.shape().dims().to_vec(),
            saved.shape().dims().to_vec(),
        ));
    }
    if grad_output.dtype() != saved.dtype() {
        return Err(MinitensorError::type_mismatch(
            format!("{:?}", saved.dtype()),
            format!("{:?}", grad_output.dtype()),
        ));
    }

    macro_rules! chain_arm {
        ($accessor:ident, $ty:ty, $variant:ident, $tyname:literal, $f:expr) => {{
            let saved_slice = saved.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from saved tensor"
                ))
            })?;
            let grad_slice = grad_output.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from grad_output tensor"
                ))
            })?;
            TensorData::from_vec::<$ty>(
                crate::ops::map::binary_map(saved_slice, grad_slice, $f),
                DataType::$variant,
                saved.device(),
            )
        }};
    }

    let data = match saved.dtype() {
        DataType::Float32 => chain_arm!(as_f32_slice, f32, Float32, "f32", f32_op),
        DataType::Float64 => chain_arm!(as_f64_slice, f64, Float64, "f64", f64_op),
        _ => {
            return Err(MinitensorError::invalid_operation(format!(
                "{op} backward only supports floating point tensors"
            )));
        }
    };

    Ok(Tensor::new(
        Arc::new(data),
        saved.shape().clone(),
        saved.dtype(),
        saved.device(),
        false,
    ))
}

// Gradient function implementations for common operations

/// Accumulate a gradient contribution for `input_id` into `gradients`.
///
/// A single backward pass may produce more than one gradient for the same input
/// when a tensor is used as several operands of one operation (`x * x`, `x + x`,
/// `x.matmul(x)`, `pow(x, x)`, ...). The gradients returned by a
/// [`GradientFunction`] are keyed by [`TensorId`], so a plain `insert` would let
/// the later contribution silently overwrite the earlier one and halve (or worse)
/// the gradient. Summing on collision matches the mathematically correct result
/// and mirrors the cross-node accumulation performed by the graph itself.
#[inline]
pub(crate) fn accumulate_grad(
    gradients: &mut FxHashMap<TensorId, Tensor>,
    input_id: TensorId,
    grad: Tensor,
) -> Result<()> {
    use std::collections::hash_map::Entry;
    match gradients.entry(input_id) {
        Entry::Occupied(mut existing) => {
            arithmetic::add_inplace(existing.get_mut(), &grad)?;
        }
        Entry::Vacant(slot) => {
            slot.insert(grad);
        }
    }
    Ok(())
}

/// Gradient function for any op whose derivative is 1: the incoming gradient
/// reaches the input unchanged.
///
/// That is `clone` and `detach`-free copies, and also `frac`, whose only
/// non-linear part (`trunc`) is a step function with zero derivative.
pub struct IdentityBackward {
    pub input_id: TensorId,
}

impl GradientFunction for IdentityBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);
        // The buffer, not a copy of it. This used to deep-clone, which is a
        // full copy of the gradient at every `clone` in a graph and buys
        // nothing: the only thing that writes into a gradient already in the
        // map is `add_inplace`, which refuses to write into a shared buffer
        // and produces a new tensor instead. Every other pass-through in the
        // engine -- `AddBackward` on same-shaped operands, the `keepdim`
        // branch of a reduction -- has always handed back a shared clone for
        // exactly that reason.
        gradients.insert(self.input_id, grad_output.clone());
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for addition operation
pub struct AddBackward {
    pub input_shapes: [Vec<usize>; 2],
    pub input_ids: [TensorId; 2],
    /// Which inputs actually need a gradient; contributions for frozen
    /// inputs are skipped entirely (no broadcast reduction, no map entry).
    pub input_requires_grad: [bool; 2],
}

impl GradientFunction for AddBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        // For addition, gradients flow through unchanged, but broadcasting must
        // be undone. Inputs that do not require a gradient are skipped.
        if self.input_requires_grad[0] {
            let lhs_shape = Shape::new(self.input_shapes[0].clone());
            let lhs_grad = reduce_gradient_for_broadcasting(grad_output, &lhs_shape)?;
            accumulate_grad(&mut gradients, self.input_ids[0], lhs_grad)?;
        }
        if self.input_requires_grad[1] {
            let rhs_shape = Shape::new(self.input_shapes[1].clone());
            let rhs_grad = reduce_gradient_for_broadcasting(grad_output, &rhs_shape)?;
            accumulate_grad(&mut gradients, self.input_ids[1], rhs_grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for subtraction operation
pub struct SubBackward {
    pub input_shapes: [Vec<usize>; 2],
    pub input_ids: [TensorId; 2],
    /// Which inputs actually need a gradient (see [`AddBackward`]).
    pub input_requires_grad: [bool; 2],
}

impl GradientFunction for SubBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        if self.input_requires_grad[0] {
            let lhs_shape = Shape::new(self.input_shapes[0].clone());
            let lhs_grad = reduce_gradient_for_broadcasting(grad_output, &lhs_shape)?;
            accumulate_grad(&mut gradients, self.input_ids[0], lhs_grad)?;
        }
        if self.input_requires_grad[1] {
            let rhs_shape = Shape::new(self.input_shapes[1].clone());
            let rhs_base = reduce_gradient_for_broadcasting(grad_output, &rhs_shape)?;
            let rhs_grad = arithmetic::neg(&rhs_base)?;
            accumulate_grad(&mut gradients, self.input_ids[1], rhs_grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for multiplication operation
pub struct MulBackward {
    pub lhs: Tensor,
    pub rhs: Tensor,
    pub input_ids: [TensorId; 2],
    /// Which inputs actually need a gradient (see [`AddBackward`]).
    pub input_requires_grad: [bool; 2],
}

impl GradientFunction for MulBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        // One tensor times itself: a function of its own, with one slope.
        if self.input_ids[0] == self.input_ids[1] && self.input_requires_grad[0] {
            gradients.insert(self.input_ids[0], square_slope(&self.lhs, grad_output)?);
            return Ok(gradients);
        }

        // d/dx(x*y) = y and d/dy(x*y) = x; skip frozen inputs entirely.
        let sides = [(&self.lhs, &self.rhs), (&self.rhs, &self.lhs)];
        for (side, (operand, other)) in sides.into_iter().enumerate() {
            if !self.input_requires_grad[side] {
                continue;
            }
            let grad = factor_gradient(grad_output, &other.detach(), operand.shape())?;
            accumulate_grad(&mut gradients, self.input_ids[side], grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// The gradient of a product in the factor of `shape` beside `other`: the
/// incoming gradient times `other`, and for a factor broadcast the sum of
/// that over the positions it was read at, each rounded once.
pub(crate) fn factor_gradient(
    grad_output: &Tensor,
    other: &Tensor,
    shape: &Shape,
) -> Result<Tensor> {
    if let Some(grad) = gathered_gradient(grad_output, other, Gathered::Factor, shape)? {
        return Ok(grad);
    }
    let term = arithmetic::mul(grad_output, other)?;
    reduce_gradient_for_broadcasting(&term, shape)
}

/// `2 x g`, the slope of `x * x` times the incoming gradient, rounded once:
/// the two taken with whichever factor it cannot carry past the floats while
/// the product is one. As two terms `x g` added, each was rounded on its own,
/// which among the subnormals leaves their sum off by one.
fn square_slope(x: &Tensor, grad_output: &Tensor) -> Result<Tensor> {
    fn doubled<F: num_traits::Float>(x: F, g: F) -> F {
        if x.abs() < F::one() {
            (x + x) * g
        } else {
            x * (g + g)
        }
    }
    with_float_type!(grad_output.dtype(), T => {
        let slopes = binary_map(x.values::<T>()?, grad_output.values::<T>()?, doubled::<T>);
        Ok(Tensor::from_vec(slopes, x.shape().clone(), x.device()))
    })
}

/// What an operand's gradient gathers in [`gathered_gradient`].
#[derive(Clone, Copy)]
enum Gathered<'a> {
    /// A factor's: the dot of the incoming gradient with the other factor.
    Factor,
    /// A divisor's: minus that dot with the numerator over its square.
    Divisor(&'a Tensor),
    /// A modulus' divisor's: minus the incoming gradient times the whole
    /// quotient, the floored one where the flag is set.
    Modulus(&'a Tensor, bool),
    /// A binary op's operand's, the other `other` beside this second one:
    /// the sum of the op's slope in the second operand, where the first
    /// flag is set, or in the first, times the incoming gradient -- rounded
    /// to float32 where the second is, the op's float64 being that of an
    /// integer widened beside a float32.
    Summed(&'a Tensor, Summed, bool, bool),
}

/// The gradient of a binary op in the operand of `shape` -- the second
/// where `second`, and otherwise the first -- that it broadcast: each
/// element the sum of the op's slope times `grad_output` over the positions
/// it was read at, rounded once, to float32 where `narrow` though held in
/// the float64 of an integer widened beside a float32, and there for every
/// element, broadcast or not. None where the gradient is not a float, and
/// for an operand not broadcast otherwise.
pub(crate) fn summed_gradient(
    grad_output: &Tensor,
    (lhs, rhs): (&Tensor, &Tensor),
    (summed, second, narrow): (Summed, bool, bool),
    shape: &Shape,
) -> Result<Option<Tensor>> {
    gathered_gradient(
        grad_output,
        lhs,
        Gathered::Summed(rhs, summed, second, narrow),
        shape,
    )
}

/// The gradient of a product, a quotient, a modulus or a binary op in an
/// operand of `shape` that they broadcast, each element of it gathered from
/// the positions it was read at and rounded once: for a factor, the dot of
/// `grad_output` with the `other` factor; for a divisor, which is one value
/// at all of them, minus that dot with the numerator `other` over its
/// square, or for a modulus minus the incoming gradient times the exact
/// whole quotient of `other` by it; and for a binary op, the sum of its
/// slope's terms.
///
/// The operands may be of any dtype the gradient's float holds: an integer,
/// or a float32 beside a float64 gradient, is read exactly, and an integer
/// too long for one float as the floats that sum to it -- a factor and a
/// numerator as parts that each position gathers over too, a modulus'
/// dividend as both at once, a divisor in whole numbers. None where the
/// gradient is not a float, an operand is a float64 beside a float32
/// gradient, a binary op's operand is an int64 past 2^53, and for a factor
/// or a binary op's operand not broadcast, whose terms are each rounded once
/// already.
#[inline(never)]
fn gathered_gradient(
    grad_output: &Tensor,
    other: &Tensor,
    kind: Gathered<'_>,
    shape: &Shape,
) -> Result<Option<Tensor>> {
    use crate::ops::arithmetic::exact_sum::{
        divisor_slopes, dot_f32, dot_f64, group_dots, modulus_slopes, summed_slopes,
    };
    let third = match kind {
        Gathered::Factor => None,
        Gathered::Divisor(third) | Gathered::Modulus(third, _) | Gathered::Summed(third, ..) => {
            Some(third)
        }
    };
    // A divisor of either kind is one value at all the positions it gathers.
    let divides = matches!(kind, Gathered::Divisor(_) | Gathered::Modulus(..));
    let (dtype, device) = (grad_output.dtype(), grad_output.device());
    let single = dtype == DataType::Float32;
    let held = |tensor: &Tensor| !(single && tensor.dtype() == DataType::Float64);
    let narrow = matches!(kind, Gathered::Summed(.., true));
    let broadcast = grad_output.shape() != shape;
    let mut dims = grad_output.shape().dims().to_vec();
    if !(dtype.is_float() && shape.dims().len() <= dims.len() && held(other))
        || !(third.is_none_or(held) && (broadcast || divides || narrow))
    {
        return Ok(None);
    }
    // A factor or a numerator of another dtype as floats of the gradient's
    // that sum to each value: more than one, on an axis before the others
    // that each element of `shape` gathers over as well.
    let (other, parts) = match kind {
        Gathered::Factor | Gathered::Divisor(_) if other.dtype() != dtype => {
            exact_parts(other, dtype, dims.len())?
        }
        _ => (other.clone(), 1),
    };
    if parts > 1 {
        dims.insert(0, parts);
    }
    // The axes `shape` keeps first, in their order, and those it broadcasts
    // over last, so that each of its elements gathers from one run.
    let extra = dims.len() - shape.dims().len();
    let summed = |axis: usize| axis < extra || (shape.dims()[axis - extra] == 1 && dims[axis] != 1);
    let axes = 0..dims.len();
    let order: Vec<isize> = (axes.clone().filter(|&axis| !summed(axis)))
        .chain(axes.clone().filter(|&axis| summed(axis)))
        .map(|axis| axis as isize)
        .collect();
    let run = axes
        .filter(|&axis| summed(axis))
        .map(|axis| dims[axis])
        .product();
    let full: Vec<isize> = dims.iter().map(|&dim| dim as isize).collect();
    let moved = order
        .iter()
        .enumerate()
        .any(|(axis, &from)| from != axis as isize);
    let lay = |tensor: &Tensor| {
        let tensor = tensor.expand(full.clone())?;
        if moved {
            tensor.permute(order.clone())?.contiguous()
        } else {
            tensor.contiguous()
        }
    };
    let groups = shape.numel();
    let bad = || MinitensorError::internal_error("broadcast gradient: a float slice");
    // A laid-out operand's float64s and how many parts they take.
    let float64s = |tensor: &Tensor| exact_parts(&lay(tensor)?, DataType::Float64, 0);
    let values = match kind {
        Gathered::Factor | Gathered::Divisor(_) => {
            let (g, b) = (lay(grad_output)?, lay(&other)?);
            let y = match third {
                Some(y) => Some(y.astype(dtype)?.contiguous()?),
                None => None,
            };
            macro_rules! arm {
                ($slice:ident, $dot:ident) => {{
                    let (g, b) = (
                        g.data().$slice().ok_or_else(bad)?,
                        b.data().$slice().ok_or_else(bad)?,
                    );
                    let values = match &y {
                        Some(y) => {
                            divisor_slopes((g, b), (y.data().$slice().ok_or_else(bad)?, None), run)
                        }
                        None => group_dots((g, b), (run, groups), $dot),
                    };
                    TensorData::from_vec(values, dtype, device)
                }};
            }
            let data = if single {
                arm!(as_f32_slice, dot_f32)
            } else {
                arm!(as_f64_slice, dot_f64)
            };
            let gradient = Tensor::new(Arc::new(data), shape.clone(), dtype, device, false);
            return Ok(Some(gradient));
        }
        Gathered::Modulus(divisor, floored) => {
            let ((g, _), (x, _)) = (float64s(grad_output)?, float64s(&other)?);
            let (y, _) = exact_parts(&divisor.contiguous()?, DataType::Float64, 0)?;
            let (g, x, y) = (g.data(), x.data(), y.data());
            let (Some(g), Some(x), Some(y)) =
                (g.as_f64_slice(), x.as_f64_slice(), y.as_f64_slice())
            else {
                return Err(bad());
            };
            // A dividend past what a float64 holds is its float64 and, after
            // those, the rest.
            let dividends = x.split_at(g.len());
            modulus_slopes((g, dividends), y, (run, floored), nearest_for(dtype))
        }
        Gathered::Summed(second_operand, summed, second, narrow) => {
            let quotient = matches!(summed, Summed::Quotient(_));
            let ((g, _), (b, split)) = (float64s(grad_output)?, float64s(second_operand)?);
            // A quotient's slope reads its divisor alone: an int64 past 2^53
            // as its float64 and the rest, the first operand's place.
            let (a, whole) = if quotient {
                (b.clone(), 1)
            } else {
                float64s(&other)?
            };
            let (g, a, b) = (g.data(), a.data(), b.data());
            let (Some(g), Some(a), Some(b)) =
                (g.as_f64_slice(), a.as_f64_slice(), b.as_f64_slice())
            else {
                return Err(bad());
            };
            let (a, b, summed) = match (whole, split) {
                (1, 1) if quotient => (b, b, Summed::Quotient(false)),
                (1, 1) => (a, b, summed),
                (1, 2) if quotient => (&b[g.len()..], &b[..g.len()], Summed::Quotient(true)),
                _ => return Ok(None),
            };
            let nearest = nearest_for(if narrow { DataType::Float32 } else { dtype });
            summed_slopes((g, a, b), (run, groups), (summed, second), nearest)
        }
    };
    // Each value the float of the gradient's width nearest it, or for one
    // narrowed float32's.
    float_tensor(values, shape.clone(), (dtype, device)).map(Some)
}

/// `tensor`'s values as floats of `dtype` that sum to each exactly, and how
/// many parts that takes: a float as itself, which `dtype` holds, and an
/// integer as the nearest float, then the nearest to what that lacks, and
/// so on to nothing, at most three. Two or more parts are stacked on a new
/// first axis, with axes of length one after it where the tensor's own are
/// fewer than `rank`.
fn exact_parts(tensor: &Tensor, dtype: DataType, rank: usize) -> Result<(Tensor, usize)> {
    if tensor.dtype().is_float() {
        return Ok((tensor.astype(dtype)?, 1));
    }
    let whole = tensor.astype(DataType::Int64)?.contiguous()?;
    let values = (whole.data().as_i64_slice())
        .ok_or_else(|| MinitensorError::internal_error("broadcast gradient: an integer slice"))?;
    let mut rest: Vec<i128> = values.iter().map(|&value| i128::from(value)).collect();
    let (mut parts, mut count) = (Vec::with_capacity(rest.len()), 0);
    loop {
        // Each the float nearest what is left, which it then takes out
        // exactly: whole floats this size are whole numbers.
        for left in &mut rest {
            let part = if dtype == DataType::Float32 {
                *left as f32 as f64
            } else {
                *left as f64
            };
            *left -= part as i128;
            parts.push(part);
        }
        count += 1;
        if rest.iter().all(|&left| left == 0) {
            break;
        }
    }
    let own = tensor.shape().dims();
    let dims = if count == 1 {
        own.to_vec()
    } else {
        let ones = std::iter::repeat_n(1, rank.saturating_sub(own.len()));
        std::iter::once(count)
            .chain(ones)
            .chain(own.iter().copied())
            .collect()
    };
    let device = tensor.device();
    let data = TensorData::from_vec(parts, DataType::Float64, device);
    let parts = Tensor::new(
        Arc::new(data),
        Shape::new(dims),
        DataType::Float64,
        device,
        false,
    );
    Ok((parts.astype(dtype)?, count))
}

/// Gradient function for division operation
pub struct DivBackward {
    pub lhs: Tensor,
    pub rhs: Tensor,
    pub input_ids: [TensorId; 2],
    /// Which inputs actually need a gradient (see [`AddBackward`]).
    pub input_requires_grad: [bool; 2],
}

impl GradientFunction for DivBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        let rhs = self.rhs.detach();

        // d/dx(x/y) = 1/y  =>  grad_x = grad / y, and where x broadcast the
        // sum of those quotients over the positions it was read at, rounded
        // once.
        if self.input_requires_grad[0] {
            let quotients = (Summed::Quotient(false), false, false);
            let shape = self.lhs.shape();
            let lhs_grad = match summed_gradient(grad_output, (&rhs, &rhs), quotients, shape)? {
                Some(grad) => grad,
                None => {
                    let grad_over_rhs = arithmetic::div(grad_output, &rhs)?;
                    reduce_gradient_for_broadcasting(&grad_over_rhs, shape)?
                }
            };
            accumulate_grad(&mut gradients, self.input_ids[0], lhs_grad)?;
        }

        // d/dy(x/y) = -x/y^2, rounded once however y broadcasts.
        if self.input_requires_grad[1] {
            let lhs = self.lhs.detach();
            let rhs_grad = match gathered_gradient(
                grad_output,
                &lhs,
                Gathered::Divisor(&rhs),
                self.rhs.shape(),
            )? {
                Some(grad) => grad,
                None => {
                    let grad_over_rhs = arithmetic::div(grad_output, &rhs)?;
                    let lhs_over_rhs = arithmetic::div(&lhs, &rhs)?;
                    let term = arithmetic::neg(&arithmetic::mul(&grad_over_rhs, &lhs_over_rhs)?)?;
                    reduce_gradient_for_broadcasting(&term, self.rhs.shape())?
                }
            };
            accumulate_grad(&mut gradients, self.input_ids[1], rhs_grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for the Python-style remainder operation
pub struct RemainderBackward {
    pub lhs: Tensor,
    pub rhs: Tensor,
    pub input_ids: [TensorId; 2],
    /// Which inputs actually need a gradient (see [`AddBackward`]).
    pub input_requires_grad: [bool; 2],
    /// Whether the forward floored its quotient, as `remainder` does, or
    /// truncated it, as `fmod`. The two ops agree on `d/dx` and differ only
    /// here.
    pub floored: bool,
}

impl GradientFunction for RemainderBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(2);

        // rem(x, y) = x - q(x/y) * y with the quotient locally constant, so
        // d/dx = 1 and d/dy = -q.
        if self.input_requires_grad[0] {
            let lhs_grad = reduce_gradient_for_broadcasting(grad_output, self.lhs.shape())?;
            accumulate_grad(&mut gradients, self.input_ids[0], lhs_grad)?;
        }
        // Each element of the divisor's gradient is minus the sum of the
        // incoming gradient times the exact whole quotient, rounded once
        // however the divisor broadcasts: the gradient has the output's
        // dtype, a float that holds either operand's.
        if self.input_requires_grad[1] {
            let (lhs, rhs) = (self.lhs.detach(), self.rhs.detach());
            let kind = Gathered::Modulus(&rhs, self.floored);
            let rhs_grad = gathered_gradient(grad_output, &lhs, kind, self.rhs.shape())?
                .ok_or_else(|| {
                    MinitensorError::internal_error("modulus gradient: not the output's dtype")
                })?;
            accumulate_grad(&mut gradients, self.input_ids[1], rhs_grad)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for boolean-mask indexing (`masked_index`)
pub struct MaskedIndexBackward {
    /// The (contiguous, detached) boolean mask that produced the selection.
    pub mask: Tensor,
    pub input_shape: crate::tensor::Shape,
    /// Elements per selected block (product of the trailing input dims).
    pub inner: usize,
    pub input_id: TensorId,
}

impl GradientFunction for MaskedIndexBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();

        // Scatter the selected blocks back to their positions; unselected
        // positions receive zero.
        let mut grad_input = Tensor::zeros(
            self.input_shape.clone(),
            grad_output.dtype(),
            grad_output.device(),
            false,
        );
        let mask_slice = self.mask.data().as_bool_slice().ok_or_else(|| {
            crate::error::MinitensorError::internal_error("Failed to get bool slice from mask")
        })?;
        let grad_c = grad_output.contiguous()?;

        macro_rules! scatter_arm {
            ($accessor:ident, $accessor_mut:ident, $tyname:literal) => {{
                let src = grad_c.data().$accessor().ok_or_else(|| {
                    crate::error::MinitensorError::internal_error(concat!(
                        "Failed to get ",
                        $tyname,
                        " slice from gradient"
                    ))
                })?;
                let dst = grad_input.data_mut().$accessor_mut().ok_or_else(|| {
                    crate::error::MinitensorError::internal_error(concat!(
                        "Failed to get mutable ",
                        $tyname,
                        " slice for input gradient"
                    ))
                })?;
                let mut k = 0usize;
                for (blk, &selected) in mask_slice.iter().enumerate() {
                    if selected {
                        dst[blk * self.inner..(blk + 1) * self.inner]
                            .copy_from_slice(&src[k * self.inner..(k + 1) * self.inner]);
                        k += 1;
                    }
                }
            }};
        }

        if self.inner > 0 {
            match grad_output.dtype() {
                crate::tensor::DataType::Float32 => {
                    scatter_arm!(as_f32_slice, as_f32_slice_mut, "f32")
                }
                crate::tensor::DataType::Float64 => {
                    scatter_arm!(as_f64_slice, as_f64_slice_mut, "f64")
                }
                dtype => {
                    return Err(crate::error::MinitensorError::invalid_operation(format!(
                        "masked_index backward not supported for {dtype:?} gradients"
                    )));
                }
            }
        }

        accumulate_grad(&mut gradients, self.input_id, grad_input)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for where/select operation
pub struct WhereBackward {
    pub condition: Tensor,
    pub input_shape: Vec<usize>,
    pub other_shape: Vec<usize>,
    pub input_requires_grad: bool,
    pub other_requires_grad: bool,
    pub input_ids: [TensorId; 2],
}

impl GradientFunction for WhereBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(self.input_requires_grad as usize + self.other_requires_grad as usize);

        let mut zero_tensor: Option<Tensor> = None;

        if self.input_requires_grad {
            let zeros = zero_tensor.get_or_insert_with(|| {
                Tensor::zeros(
                    grad_output.shape().clone(),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                )
            });
            let selected = selection::where_op(&self.condition, grad_output, zeros)?;
            let reduced =
                reduce_gradient_for_broadcasting(&selected, &Shape::new(self.input_shape.clone()))?;
            accumulate_grad(&mut gradients, self.input_ids[0], reduced)?;
        }

        if self.other_requires_grad {
            let zeros = zero_tensor.get_or_insert_with(|| {
                Tensor::zeros(
                    grad_output.shape().clone(),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                )
            });
            let selected = selection::where_op(&self.condition, zeros, grad_output)?;
            let reduced =
                reduce_gradient_for_broadcasting(&selected, &Shape::new(self.other_shape.clone()))?;
            accumulate_grad(&mut gradients, self.input_ids[1], reduced)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient of [`crate::ops::linalg::diag_embed`].
///
/// The forward writes its input along a diagonal and zeros everywhere else, so
/// the gradient is whatever landed on that diagonal and nothing else -- which
/// is [`crate::ops::linalg::diagonal`] itself. The two operations are each
/// other's derivative, which is what a permutation of elements into a larger
/// zeroed tensor always gives.
pub struct DiagEmbedBackward {
    pub offset: isize,
    pub dim1: isize,
    pub dim2: isize,
    pub input_id: TensorId,
    pub ids: [TensorId; 1],
}

impl GradientFunction for DiagEmbedBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);
        let grad = crate::ops::linalg::diagonal(grad_output, self.offset, self.dim1, self.dim2)?;
        accumulate_grad(&mut gradients, self.input_id, grad)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.ids
    }
}

/// Gradient function for diagonal extraction.
pub struct DiagonalBackward {
    pub input_shape: Vec<usize>,
    pub input_strides: Vec<usize>,
    pub input_dtype: DataType,
    pub dim1: usize,
    pub dim2: usize,
    pub offset: isize,
    pub input_requires_grad: bool,
    pub input_id: TensorId,
}

impl GradientFunction for DiagonalBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();

        if !self.input_requires_grad {
            return Ok(gradients);
        }

        if grad_output.dtype() != self.input_dtype {
            return Err(MinitensorError::type_mismatch(
                format!("{:?}", grad_output.dtype()),
                format!("{:?}", self.input_dtype),
            ));
        }

        let spec = linalg::compute_diagonal_spec(
            &self.input_shape,
            &self.input_strides,
            self.dim1,
            self.dim2,
            self.offset,
        )?;

        if grad_output.shape().dims() != spec.output_dims {
            return Err(MinitensorError::shape_mismatch(
                grad_output.shape().dims().to_vec(),
                spec.output_dims.clone(),
            ));
        }

        let numel = self.input_shape.iter().product();
        let mut grad_data =
            TensorData::zeros_on_device(numel, self.input_dtype, grad_output.device());

        match self.input_dtype {
            DataType::Float32 => {
                let grad_out = grad_output.data().as_f32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f32 slice for diagonal backward")
                })?;
                let grad_in = grad_data.as_f32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f32 slice for diagonal backward",
                    )
                })?;
                linalg::diagonal_scatter(
                    grad_out,
                    grad_in,
                    &self.input_shape,
                    &self.input_strides,
                    &spec,
                );
            }
            DataType::Float64 => {
                let grad_out = grad_output.data().as_f64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get f64 slice for diagonal backward")
                })?;
                let grad_in = grad_data.as_f64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable f64 slice for diagonal backward",
                    )
                })?;
                linalg::diagonal_scatter(
                    grad_out,
                    grad_in,
                    &self.input_shape,
                    &self.input_strides,
                    &spec,
                );
            }
            DataType::Int32 => {
                let grad_out = grad_output.data().as_i32_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get i32 slice for diagonal backward")
                })?;
                let grad_in = grad_data.as_i32_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable i32 slice for diagonal backward",
                    )
                })?;
                linalg::diagonal_scatter(
                    grad_out,
                    grad_in,
                    &self.input_shape,
                    &self.input_strides,
                    &spec,
                );
            }
            DataType::Int64 => {
                let grad_out = grad_output.data().as_i64_slice().ok_or_else(|| {
                    MinitensorError::internal_error("Failed to get i64 slice for diagonal backward")
                })?;
                let grad_in = grad_data.as_i64_slice_mut().ok_or_else(|| {
                    MinitensorError::internal_error(
                        "Failed to get mutable i64 slice for diagonal backward",
                    )
                })?;
                linalg::diagonal_scatter(
                    grad_out,
                    grad_in,
                    &self.input_shape,
                    &self.input_strides,
                    &spec,
                );
            }
            DataType::Bool => {
                return Err(MinitensorError::invalid_operation(
                    "diagonal backward is not defined for bool tensors",
                ));
            }
        }

        let grad_tensor = Tensor::new(
            Arc::new(grad_data),
            Shape::new(self.input_shape.clone()),
            self.input_dtype,
            grad_output.device(),
            false,
        );
        gradients.insert(self.input_id, grad_tensor);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for triangular masking operations (triu/tril)
pub struct TriangularBackward {
    pub input_shape: Vec<usize>,
    pub diagonal: isize,
    pub upper: bool,
    pub input_requires_grad: bool,
    pub input_id: TensorId,
}

impl GradientFunction for TriangularBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();

        if self.input_requires_grad {
            if grad_output.shape().dims() != self.input_shape {
                return Err(MinitensorError::shape_mismatch(
                    grad_output.shape().dims().to_vec(),
                    self.input_shape.clone(),
                ));
            }

            let grad_data = linalg::apply_triangular_mask(grad_output, self.diagonal, self.upper)?;
            let grad = Tensor::new(
                Arc::new(grad_data),
                grad_output.shape().clone(),
                grad_output.dtype(),
                grad_output.device(),
                false,
            );
            gradients.insert(self.input_id, grad);
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for element-wise maximum operation
pub struct MaximumBackward {
    pub lhs: Tensor,
    pub rhs: Tensor,
    pub input_shapes: [Vec<usize>; 2],
    pub input_requires_grad: [bool; 2],
    pub input_ids: [TensorId; 2],
}

impl GradientFunction for MaximumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(self.input_requires_grad.iter().filter(|&&b| b).count());

        if !self.input_requires_grad[0] && !self.input_requires_grad[1] {
            return Ok(gradients);
        }

        let mask = minmax::maximum_backward_mask(&self.lhs, &self.rhs)?;
        let mut zeros: Option<Tensor> = None;

        if self.input_requires_grad[0] {
            let zero = zeros.get_or_insert_with(|| {
                Tensor::zeros(
                    grad_output.shape().clone(),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                )
            });
            let selected = minmax::select_with_mask(&mask, grad_output, zero)?;
            let reduced = reduce_gradient_for_broadcasting(
                &selected,
                &Shape::new(self.input_shapes[0].clone()),
            )?;
            accumulate_grad(&mut gradients, self.input_ids[0], reduced)?;
        }

        if self.input_requires_grad[1] {
            let zero = zeros.get_or_insert_with(|| {
                Tensor::zeros(
                    grad_output.shape().clone(),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                )
            });
            let selected = minmax::select_with_mask(&mask, zero, grad_output)?;
            let reduced = reduce_gradient_for_broadcasting(
                &selected,
                &Shape::new(self.input_shapes[1].clone()),
            )?;
            accumulate_grad(&mut gradients, self.input_ids[1], reduced)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for element-wise minimum operation
pub struct MinimumBackward {
    pub lhs: Tensor,
    pub rhs: Tensor,
    pub input_shapes: [Vec<usize>; 2],
    pub input_requires_grad: [bool; 2],
    pub input_ids: [TensorId; 2],
}

impl GradientFunction for MinimumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(self.input_requires_grad.iter().filter(|&&b| b).count());

        if !self.input_requires_grad[0] && !self.input_requires_grad[1] {
            return Ok(gradients);
        }

        let mask = minmax::minimum_backward_mask(&self.lhs, &self.rhs)?;
        let mut zeros: Option<Tensor> = None;

        if self.input_requires_grad[0] {
            let zero = zeros.get_or_insert_with(|| {
                Tensor::zeros(
                    grad_output.shape().clone(),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                )
            });
            let selected = minmax::select_with_mask(&mask, grad_output, zero)?;
            let reduced = reduce_gradient_for_broadcasting(
                &selected,
                &Shape::new(self.input_shapes[0].clone()),
            )?;
            accumulate_grad(&mut gradients, self.input_ids[0], reduced)?;
        }

        if self.input_requires_grad[1] {
            let zero = zeros.get_or_insert_with(|| {
                Tensor::zeros(
                    grad_output.shape().clone(),
                    grad_output.dtype(),
                    grad_output.device(),
                    false,
                )
            });
            let selected = minmax::select_with_mask(&mask, zero, grad_output)?;
            let reduced = reduce_gradient_for_broadcasting(
                &selected,
                &Shape::new(self.input_shapes[1].clone()),
            )?;
            accumulate_grad(&mut gradients, self.input_ids[1], reduced)?;
        }

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Gradient function for negation
pub struct NegBackward {
    pub input_id: TensorId,
}

impl GradientFunction for NegBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);
        let grad = arithmetic::neg(grad_output)?;
        gradients.insert(self.input_id, grad);
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Gradient function for transpose operation
pub struct TransposeBackward {
    pub dims: Vec<usize>,
    pub input_id: TensorId,
}

impl GradientFunction for TransposeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut gradients = FxHashMap::default();
        gradients.reserve(1);

        // Transpose gradient: transpose back. Support both simple swaps and
        // arbitrary dimension permutations by applying the inverse permutation.
        let grad_input = if self.dims.len() == 2 {
            crate::ops::linalg::transpose(
                grad_output,
                self.dims[0] as isize,
                self.dims[1] as isize,
            )?
        } else {
            let mut inverse = vec![0; self.dims.len()];
            for (i, &d) in self.dims.iter().enumerate() {
                inverse[d] = i;
            }
            let mut grad = grad_output.clone();
            let mut current: Vec<usize> = (0..inverse.len()).collect();
            for i in 0..inverse.len() {
                let j = current
                    .iter()
                    .position(|&x| x == inverse[i])
                    .expect("invalid permutation");
                if i != j {
                    grad = crate::ops::linalg::transpose(&grad, i as isize, j as isize)?;
                    current.swap(i, j);
                }
            }
            grad
        };

        gradients.insert(self.input_id, grad_input);

        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

#[cfg(test)]
mod with_grad_fn_tests {
    use super::*;
    use crate::device::Device;
    use crate::ops::arithmetic::{add, mul};
    use crate::tensor::{DataType, Shape};

    fn leaf(v: f32, requires_grad: bool) -> Tensor {
        let mut t = Tensor::zeros(
            Shape::new(vec![2]),
            DataType::Float32,
            Device::cpu(),
            requires_grad,
        );
        t.data_mut().as_f32_slice_mut().unwrap().fill(v);
        t
    }

    /// The property [`with_grad_fn`] exists to hold: a differentiable output
    /// carries *both* a gradient function and a node in the graph. Setting one
    /// without the other is not a compile error, and the tensor it produces
    /// claims `requires_grad` while a backward pass walks straight past it --
    /// so the parameter silently receives nothing.
    ///
    /// Every op in the engine goes through this one function now, so checking
    /// a representative few checks the shape of all of them.
    #[test]
    fn a_differentiable_output_has_both_a_function_and_a_node() {
        let a = leaf(2.0, true);
        let b = leaf(3.0, false);

        for (name, out) in [("add", add(&a, &b).unwrap()), ("mul", mul(&a, &b).unwrap())] {
            assert!(out.requires_grad(), "{name} lost requires_grad");
            assert!(out.grad_fn().is_some(), "{name} has no gradient function");
            assert!(
                is_in_graph(out.id()),
                "{name} has a gradient function but no graph node"
            );
        }
    }

    /// An output that needs no gradient gets neither, and in particular does
    /// not leave a node behind: the graph should not grow for constants.
    #[test]
    fn a_constant_output_records_nothing() {
        clear_graph();
        let a = leaf(2.0, false);
        let b = leaf(3.0, false);
        let out = add(&a, &b).unwrap();
        assert!(!out.requires_grad());
        assert!(out.grad_fn().is_none());
        assert!(!is_in_graph(out.id()));
    }

    /// Under `no_grad` nothing is recorded even for inputs that do require
    /// gradients -- the guard is what makes an inference loop stay flat.
    #[test]
    fn no_grad_records_no_node() {
        clear_graph();
        let a = leaf(2.0, true);
        let b = leaf(3.0, true);
        let out = {
            let _guard = NoGradGuard::new();
            add(&a, &b).unwrap()
        };
        assert!(!is_in_graph(out.id()), "a node was recorded under no_grad");
    }

    fn is_in_graph(id: TensorId) -> bool {
        GLOBAL_GRAPH.with(|g| g.borrow().contains_tensor(id))
    }

    fn clear_graph() {
        GLOBAL_GRAPH.with(|g| *g.borrow_mut() = crate::autograd::ComputationGraph::new());
    }
}
