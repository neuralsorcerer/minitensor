// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

pub mod examples;

use crate::{
    autograd::{GradientFunction, NoGradGuard, TensorId, accumulate_grad, with_grad_fn},
    device::Device,
    error::{MinitensorError, Result},
    tensor::{DataType, Tensor},
};
use rustc_hash::FxHashMap;
use std::sync::{Arc, RwLock};

// Type aliases to keep function signatures manageable and avoid repeated
// complex trait bounds that hurt compile times and readability.
type ForwardFn = Arc<dyn Fn(&[&Tensor]) -> Result<Tensor> + Send + Sync>;
type BackwardFn =
    Arc<dyn Fn(&BackwardContext) -> Result<FxHashMap<TensorId, Tensor>> + Send + Sync>;
type ValidateFn = Arc<dyn Fn(&[&Tensor]) -> Result<()> + Send + Sync>;

/// What a custom operation's backward pass knows about the forward call it is
/// differentiating.
///
/// The saved `inputs` and `output` are what make a correct derivative
/// expressible: anything non-linear needs the values it was evaluated at, and
/// without them a backward function can only return constants or pass
/// `grad_output` straight through. Saving them costs no copies — tensors share
/// their storage — but it does keep those buffers alive until the graph is
/// released, which is the usual price of autograd.
pub struct BackwardContext<'a> {
    /// Gradient flowing into the operation's output.
    pub grad_output: &'a Tensor,
    /// The inputs the forward pass received, in order.
    pub inputs: &'a [Tensor],
    /// The value the forward pass produced. Useful when a derivative is cheaper
    /// in terms of the output, as in `sigmoid'(x) = y(1 - y)`.
    pub output: &'a Tensor,
    /// An identifier for each input, in the same order as `inputs`. Returned
    /// gradients are keyed by these, each of its input's shape and dtype. No
    /// two are the same, so a tensor given twice takes both its gradients,
    /// added.
    pub input_ids: &'a [TensorId],
}

impl BackwardContext<'_> {
    /// The `i`th input, if the operation received one.
    pub fn input(&self, i: usize) -> Option<&Tensor> {
        self.inputs.get(i)
    }

    /// Shape of the `i`th input, as dimensions.
    pub fn input_shape(&self, i: usize) -> Option<&[usize]> {
        self.inputs.get(i).map(|t| t.shape().dims())
    }

    /// Data type of the `i`th input.
    pub fn input_dtype(&self, i: usize) -> Option<DataType> {
        self.inputs.get(i).map(|t| t.dtype())
    }

    /// Device of the `i`th input.
    pub fn input_device(&self, i: usize) -> Option<Device> {
        self.inputs.get(i).map(|t| t.device())
    }
}

/// Trait for custom operations that can be registered with the system
pub trait CustomOp: Send + Sync {
    /// The name of the operation (must be unique)
    fn name(&self) -> &str;

    /// Validate input tensors before execution
    fn validate_inputs(&self, inputs: &[&Tensor]) -> Result<()>;

    /// Execute the forward pass of the operation
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor>;

    /// Create a gradient function for the backward pass
    fn create_gradient_function(
        &self,
        inputs: &[&Tensor],
        output: &Tensor,
    ) -> Option<Arc<dyn GradientFunction>>;

    /// Get the expected number of input tensors
    fn num_inputs(&self) -> usize;
}

/// Registry for custom operations
pub struct CustomOpRegistry {
    operations: RwLock<FxHashMap<String, Arc<dyn CustomOp>>>,
}

impl CustomOpRegistry {
    /// Create a new custom operation registry
    pub fn new() -> Self {
        Self {
            operations: RwLock::new(FxHashMap::default()),
        }
    }

    /// Register a custom operation
    pub fn register(&self, op: Arc<dyn CustomOp>) -> Result<()> {
        let name = op.name().to_string();

        // Validate operation name
        if name.is_empty() {
            return Err(MinitensorError::invalid_argument(
                "Operation name cannot be empty",
            ));
        }

        let mut ops = self.operations.write().map_err(|_| {
            MinitensorError::internal_error("Failed to acquire registry write lock")
        })?;

        // Check for duplicate names
        if ops.contains_key(&name) {
            return Err(MinitensorError::invalid_argument(format!(
                "Operation '{}' is already registered",
                name
            )));
        }

        ops.insert(name, op);
        Ok(())
    }

    /// Register a custom operation unless one with the same name is already
    /// present, returning whether it was inserted.
    ///
    /// [`Self::register`] rejects duplicates so that a genuine name collision
    /// in user code is caught. This variant is for callers that are
    /// (re)installing a known set and cannot know which members already exist
    /// — see [`crate::custom_ops::examples::register_example_ops`]. The check
    /// and the insert share one write lock, so concurrent callers cannot both
    /// decide the name is free.
    pub fn register_if_absent(&self, op: Arc<dyn CustomOp>) -> Result<bool> {
        let name = op.name().to_string();

        if name.is_empty() {
            return Err(MinitensorError::invalid_argument(
                "Operation name cannot be empty",
            ));
        }

        let mut ops = self.operations.write().map_err(|_| {
            MinitensorError::internal_error("Failed to acquire registry write lock")
        })?;

        if ops.contains_key(&name) {
            return Ok(false);
        }

        ops.insert(name, op);
        Ok(true)
    }

    /// Unregister a custom operation
    pub fn unregister(&self, name: &str) -> Result<()> {
        let mut ops = self.operations.write().map_err(|_| {
            MinitensorError::internal_error("Failed to acquire registry write lock")
        })?;

        if ops.remove(name).is_none() {
            return Err(MinitensorError::invalid_argument(format!(
                "Operation '{}' is not registered",
                name
            )));
        }

        Ok(())
    }

    /// Get a registered operation by name
    pub fn get(&self, name: &str) -> Result<Arc<dyn CustomOp>> {
        let ops = self
            .operations
            .read()
            .map_err(|_| MinitensorError::internal_error("Failed to acquire registry read lock"))?;

        ops.get(name).cloned().ok_or_else(|| {
            MinitensorError::invalid_argument(format!("Operation '{}' is not registered", name))
        })
    }

    /// List all registered operation names
    pub fn list_operations(&self) -> Result<Vec<String>> {
        let ops = self
            .operations
            .read()
            .map_err(|_| MinitensorError::internal_error("Failed to acquire registry read lock"))?;

        Ok(ops.keys().cloned().collect())
    }

    /// Check if an operation is registered
    pub fn is_registered(&self, name: &str) -> Result<bool> {
        let ops = self
            .operations
            .read()
            .map_err(|_| MinitensorError::internal_error("Failed to acquire registry read lock"))?;

        Ok(ops.contains_key(name))
    }

    /// Execute a registered custom operation
    pub fn execute(&self, name: &str, inputs: &[&Tensor]) -> Result<Tensor> {
        execute_op(self.get(name)?.as_ref(), inputs)
    }
}

/// Run one custom operation and put its node on the graph.
///
/// Split out of [`CustomOpRegistry::execute`] so an operation can be executed
/// without being in a registry at all. A named operation is one a caller looks
/// up later; an operation built for a single call site -- what
/// `minitensor.autograd.Function` compiles to -- has nobody to look it up, and
/// making it pick a globally unique name to run once is a namespace it does
/// not want to be in and a hash lookup it does not need to pay for.
pub fn execute_op(op: &dyn CustomOp, inputs: &[&Tensor]) -> Result<Tensor> {
    op.validate_inputs(inputs)?;

    let output = op.forward(inputs)?;

    // Set up gradient tracking if any input requires gradients -- and if this
    // thread is recording at all. `no_grad()` has to reach here the way it
    // reaches every built-in: `Tensor::new` gates `requires_grad` on
    // `is_grad_enabled`, but the flag below is set with `requires_grad_`, which
    // is deliberately *not* gated because it is how a caller states explicit
    // intent. Used here it stated the caller's intent for them, and the result
    // was a tensor that claimed to be differentiable while `add_to_graph`
    // quietly declined to record it. `backward()` through such an output
    // returned success and no gradient at all, where the same code written with
    // a built-in raises. A training step that wrapped a custom operation in
    // `no_grad` by accident simply stopped learning, and said nothing.
    let requires_grad = inputs.iter().any(|t| t.requires_grad());
    if requires_grad && crate::autograd::is_grad_enabled() {
        // The node registered below is keyed by the output's `TensorId`, and
        // until this point that id is whatever the forward happened to hand
        // back. Two ways that is not an identity this graph can key by, and
        // both of them end at the same error message:
        //
        // A forward may legitimately return one of its own inputs -- an
        // identity, a straight-through estimator, a clamp that found nothing
        // to clamp. Then the output id *is* an input id, the node lists itself
        // among its own inputs, and the backward walk reports a cycle in a
        // graph the caller wrote nothing cyclic into.
        //
        // A forward inside a dynamically loaded plugin allocates from that
        // library's own copy of the engine, whose id counter is a separate
        // `static` starting again at zero. Those ids are unrelated to this
        // process's and collide with them on no pattern a caller could see:
        // whether a plugin operation worked came down to how many tensors
        // happened to have been built before it ran, so the same op passed or
        // failed depending on what else the test file did first.
        //
        // Minting the identity here, before anything keys anything by it,
        // closes both. The clone is a refcount bump; the buffer is shared, and
        // only the identity is new.
        let mut output = output.clone();
        output.refresh_autograd_metadata();
        if let Some(grad_fn) = op.create_gradient_function(inputs, &output) {
            // `with_grad_fn`, not `add_to_graph`: the node has to go *on
            // the output* as well as into the graph, and doing only the
            // second leaves a tensor the walk treats as a leaf --
            // `backward()` reached it, found no gradient function, and
            // stopped, so the custom gradient never ran and the inputs came
            // back with none.
            //
            // The flag is set first for the same reason. A forward that
            // supplies its own gradient computes the value with recording
            // *off*, since the operations inside it are an implementation
            // detail rather than the graph, so the tensor it hands back
            // carries no flag of its own. It is differentiable because this
            // node says so, and the flag has to say so too.
            return with_grad_fn(output.requires_grad_(true), grad_fn);
        }
    }

    Ok(output)
}

impl Default for CustomOpRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Global custom operation registry
static GLOBAL_REGISTRY: std::sync::LazyLock<Arc<CustomOpRegistry>> =
    std::sync::LazyLock::new(|| Arc::new(CustomOpRegistry::new()));

/// Handle to the process-wide custom operation registry
///
/// Subsystems that need to own a registry reference — the plugin manager above
/// all — must take it from here rather than building their own, so that
/// everything they register lands in the one namespace the `*_custom_op`
/// functions and the Python bindings read from.
pub fn global_registry() -> Arc<CustomOpRegistry> {
    Arc::clone(&GLOBAL_REGISTRY)
}

/// Register a custom operation globally
pub fn register_custom_op(op: Arc<dyn CustomOp>) -> Result<()> {
    GLOBAL_REGISTRY.register(op)
}

/// Register a custom operation globally unless the name is already taken,
/// returning whether it was inserted. See
/// [`CustomOpRegistry::register_if_absent`].
pub fn register_custom_op_if_absent(op: Arc<dyn CustomOp>) -> Result<bool> {
    GLOBAL_REGISTRY.register_if_absent(op)
}

/// Unregister a custom operation globally
pub fn unregister_custom_op(name: &str) -> Result<()> {
    GLOBAL_REGISTRY.unregister(name)
}

/// Execute a custom operation globally
pub fn execute_custom_op(name: &str, inputs: &[&Tensor]) -> Result<Tensor> {
    GLOBAL_REGISTRY.execute(name, inputs)
}

/// List all registered custom operations
pub fn list_custom_ops() -> Result<Vec<String>> {
    GLOBAL_REGISTRY.list_operations()
}

/// Check if a custom operation is registered
pub fn is_custom_op_registered(name: &str) -> Result<bool> {
    GLOBAL_REGISTRY.is_registered(name)
}

/// Gradient function for custom operations
pub struct CustomOpBackward {
    pub op_name: String,
    /// An identifier for every input, in order, as the backward is handed
    /// them: it keys its answers by these, and the positions have to line up
    /// with [`inputs`](Self::inputs) whether or not a gradient flows anywhere.
    /// Each is the input's own, or for a tensor given again one made for that
    /// position, so that it takes an answer for each.
    pub saved_input_ids: Vec<TensorId>,
    /// The subset of `saved_input_ids` whose tensors asked for a gradient --
    /// the operation's edges in the graph, and the filter on what its backward
    /// returns.
    ///
    /// A backward is written for the operation, not for one call of it, so it
    /// answers for every input; a frozen input's answer is arithmetic nobody
    /// asked for. A built-in operation does not put an edge to a frozen input
    /// either, and one that did would hand that tensor a `.grad` the rest of
    /// the library never gives it.
    pub input_ids: Vec<TensorId>,
    /// Inputs saved from the forward pass, so the backward function can
    /// evaluate a derivative at the point it was computed.
    pub inputs: Vec<Tensor>,
    /// Output saved from the forward pass.
    pub output: Tensor,
    pub backward_fn: BackwardFn,
}

impl GradientFunction for CustomOpBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let mut answers = (self.backward_fn)(&BackwardContext {
            grad_output,
            inputs: &self.inputs,
            output: &self.output,
            input_ids: &self.saved_input_ids,
        })?;
        let mut gradients = FxHashMap::default();
        gradients.reserve(self.input_ids.len());
        for (position, input) in self.saved_input_ids.iter().zip(&self.inputs) {
            let Some(gradient) = answers.remove(position) else {
                continue;
            };
            let name = &self.op_name;
            if gradient.shape() != input.shape() {
                return Err(MinitensorError::invalid_operation(format!(
                    "custom op '{name}': its backward returned a gradient of shape {:?} \
                     for an input of shape {:?}",
                    gradient.shape().dims(),
                    input.shape().dims()
                )));
            }
            if gradient.dtype() != input.dtype() {
                return Err(MinitensorError::invalid_operation(format!(
                    "custom op '{name}': its backward returned a {} gradient for a {} input",
                    gradient.dtype(),
                    input.dtype()
                )));
            }
            if self.input_ids.contains(&input.id()) {
                accumulate_grad(&mut gradients, input.id(), gradient)?;
            }
        }
        // An answer under any other identifier would be dropped, and an input
        // go without the gradient meant for it.
        if !answers.is_empty() {
            return Err(MinitensorError::invalid_operation(format!(
                "custom op '{}': its backward returned a gradient under an identifier that is \
                 none of `BackwardContext::input_ids`",
                self.op_name
            )));
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// Builder for creating custom operations with validation
pub struct CustomOpBuilder {
    name: String,
    num_inputs: usize,
    forward_fn: Option<ForwardFn>,
    backward_fn: Option<BackwardFn>,
    validate_fn: Option<ValidateFn>,
}

impl CustomOpBuilder {
    /// Create a new custom operation builder
    pub fn new(name: &str, num_inputs: usize) -> Self {
        Self {
            name: name.to_string(),
            num_inputs,
            forward_fn: None,
            backward_fn: None,
            validate_fn: None,
        }
    }

    /// Set the forward function
    pub fn forward<F>(mut self, f: F) -> Self
    where
        F: Fn(&[&Tensor]) -> Result<Tensor> + Send + Sync + 'static,
    {
        self.forward_fn = Some(Arc::new(f));
        self
    }

    /// Set the backward function
    ///
    /// The closure receives a [`BackwardContext`] carrying the incoming
    /// gradient along with the inputs and output saved from the forward pass,
    /// and returns a gradient per input keyed by
    /// [`input_ids`](BackwardContext::input_ids), in that input's shape and
    /// dtype. Omitting an input's entry means no gradient flows to it; a
    /// gradient of another shape or dtype, or under another identifier, is an
    /// error naming the operation.
    pub fn backward<F>(mut self, f: F) -> Self
    where
        F: Fn(&BackwardContext) -> Result<FxHashMap<TensorId, Tensor>> + Send + Sync + 'static,
    {
        self.backward_fn = Some(Arc::new(f));
        self
    }

    /// Set the validation function
    pub fn validate<F>(mut self, f: F) -> Self
    where
        F: Fn(&[&Tensor]) -> Result<()> + Send + Sync + 'static,
    {
        self.validate_fn = Some(Arc::new(f));
        self
    }

    /// Build the custom operation
    pub fn build(self) -> Result<Arc<dyn CustomOp>> {
        let forward_fn = self
            .forward_fn
            .ok_or_else(|| MinitensorError::invalid_argument("Forward function is required"))?;

        Ok(Arc::new(BuiltCustomOp {
            name: self.name,
            num_inputs: self.num_inputs,
            forward_fn,
            backward_fn: self.backward_fn,
            validate_fn: self.validate_fn,
        }))
    }
}

/// Built custom operation from the builder
struct BuiltCustomOp {
    name: String,
    num_inputs: usize,
    forward_fn: ForwardFn,
    backward_fn: Option<BackwardFn>,
    validate_fn: Option<ValidateFn>,
}

impl CustomOp for BuiltCustomOp {
    fn name(&self) -> &str {
        &self.name
    }

    fn validate_inputs(&self, inputs: &[&Tensor]) -> Result<()> {
        // Check number of inputs
        if inputs.len() != self.num_inputs {
            return Err(MinitensorError::invalid_argument(format!(
                "Operation '{}' expects {} inputs, got {}",
                self.name,
                self.num_inputs,
                inputs.len()
            )));
        }

        // Run custom validation if provided
        if let Some(validate_fn) = &self.validate_fn {
            validate_fn(inputs)?;
        }

        Ok(())
    }

    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor> {
        if self.backward_fn.is_none() {
            // No backward of its own, so the operation is differentiable only
            // through whatever its forward composes. That has to record.
            return (self.forward_fn)(inputs);
        }
        // With a backward of its own, what the forward does internally is an
        // implementation detail. Recording it would put a second path to the
        // same gradient in the graph, and leave a node nothing can reach once
        // `execute_op` keys the operation's own node by a fresh id.
        //
        // The guard belongs here rather than at either call site because it has
        // to take effect in whichever copy of this crate owns the operation. A
        // plugin links its own, with its own thread-local graph, so a guard the
        // host installs does not reach the plugin's forward: every op a Rust
        // plugin ran was recording into a graph that `clear_autograd_graph()`
        // cannot see and nothing ever emptied -- 7.9 MB per 20,000 calls, where
        // the same operation run in-process retained nothing.
        let _guard = NoGradGuard::new();
        (self.forward_fn)(inputs)
    }

    fn create_gradient_function(
        &self,
        inputs: &[&Tensor],
        output: &Tensor,
    ) -> Option<Arc<dyn GradientFunction>> {
        if let Some(backward_fn) = &self.backward_fn {
            let mut saved_input_ids: Vec<TensorId> = Vec::with_capacity(inputs.len());
            for input in inputs {
                let mut id = input.id();
                while saved_input_ids.contains(&id) {
                    id = TensorId::new(input.dtype());
                }
                saved_input_ids.push(id);
            }
            let input_ids: Vec<TensorId> = inputs
                .iter()
                .filter(|t| t.requires_grad())
                .map(|t| t.id())
                .collect();
            // Cloning a tensor shares its storage, so saving the forward values
            // costs a refcount rather than a copy.
            let saved_inputs: Vec<Tensor> = inputs.iter().map(|t| (*t).clone()).collect();

            Some(Arc::new(CustomOpBackward {
                op_name: self.name.clone(),
                saved_input_ids,
                input_ids,
                inputs: saved_inputs,
                output: output.clone(),
                backward_fn: backward_fn.clone(),
            }))
        } else {
            None
        }
    }

    fn num_inputs(&self) -> usize {
        self.num_inputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        tensor::Shape,
        test_support::{tensor_of, vector},
    };

    /// A forward with a backward of its own must not record what it composes.
    ///
    /// The operation's own node is the only one that should reach the graph.
    /// Recording the internals too leaves a node nothing can reach, and in a
    /// dynamically loaded plugin -- whose copy of this crate has its own
    /// thread-local graph that `clear_graph` never sees -- leaves it forever.
    #[test]
    fn a_forward_with_its_own_backward_does_not_record_what_it_composes() {
        let op = CustomOpBuilder::new("guarded", 1)
            .forward(|inputs| crate::ops::arithmetic::mul(inputs[0], inputs[0]))
            .backward(|ctx| {
                let mut gradients = FxHashMap::default();
                if let Some(&id) = ctx.input_ids.first() {
                    gradients.insert(id, ctx.grad_output.clone());
                }
                Ok(gradients)
            })
            .build()
            .unwrap();

        let x = Tensor::ones(Shape::new(vec![2]), DataType::Float32, Device::cpu(), true);

        crate::autograd::clear_graph().unwrap();
        let before = crate::autograd::graph_entry_count();
        let _output = execute_op(op.as_ref(), &[&x]).unwrap();
        // Entries rather than live nodes: an internal node would be released
        // with the tensor the forward dropped, but recording it is the fault.
        let added = crate::autograd::graph_entry_count() - before;

        // The input's placeholder and the operation's own node, and nothing
        // from the multiply inside the forward.
        assert_eq!(
            added, 2,
            "expected the input and the op's node; the forward's internals recorded too"
        );
        crate::autograd::clear_graph().unwrap();
    }

    /// Without a backward the operation is differentiable only through what it
    /// composes, so that has to record.
    #[test]
    fn a_forward_with_no_backward_still_records_what_it_composes() {
        let op = CustomOpBuilder::new("unguarded", 1)
            .forward(|inputs| crate::ops::arithmetic::mul(inputs[0], inputs[0]))
            .build()
            .unwrap();

        let x = Tensor::ones(Shape::new(vec![2]), DataType::Float32, Device::cpu(), true);

        crate::autograd::clear_graph().unwrap();
        let before = crate::autograd::graph_size().0;
        let output = execute_op(op.as_ref(), &[&x]).unwrap();
        assert!(crate::autograd::graph_size().0 > before);
        assert!(
            output.grad_fn().is_some(),
            "composition is the only gradient this op has; it must be recorded"
        );
        crate::autograd::clear_graph().unwrap();
    }

    /// `no_grad` governs a custom operation the way it governs a built-in.
    ///
    /// The flag used to be set with `requires_grad_`, which is deliberately
    /// ungated, so the output claimed to be differentiable while the graph had
    /// declined to record it -- and a backward through it succeeded while
    /// producing nothing.
    #[test]
    fn no_grad_leaves_a_custom_op_output_undifferentiable() {
        let op = CustomOpBuilder::new("under_no_grad", 1)
            .forward(|inputs| crate::ops::arithmetic::mul(inputs[0], inputs[0]))
            .backward(|ctx| {
                let mut gradients = FxHashMap::default();
                if let Some(&id) = ctx.input_ids.first() {
                    gradients.insert(id, ctx.grad_output.clone());
                }
                Ok(gradients)
            })
            .build()
            .unwrap();

        let x = Tensor::ones(Shape::new(vec![2]), DataType::Float32, Device::cpu(), true);

        crate::autograd::clear_graph().unwrap();
        let (output, added) = {
            let _guard = NoGradGuard::new();
            let before = crate::autograd::graph_size().0;
            let output = execute_op(op.as_ref(), &[&x]).unwrap();
            let added = crate::autograd::graph_size().0 - before;
            (output, added)
        };

        assert!(
            !output.requires_grad(),
            "no_grad must reach a custom op as it reaches a built-in"
        );
        assert!(output.grad_fn().is_none(), "and leave no gradient function");
        assert_eq!(added, 0, "and put nothing on the graph");

        // Outside the guard the same op is differentiable again.
        let output = execute_op(op.as_ref(), &[&x]).unwrap();
        assert!(output.requires_grad());
        assert!(output.grad_fn().is_some());
        crate::autograd::clear_graph().unwrap();
    }

    #[test]
    fn test_custom_op_registry() {
        let registry = CustomOpRegistry::new();

        // Create a simple custom operation
        let op = CustomOpBuilder::new("test_add", 2)
            .forward(|inputs| {
                // Simple addition operation
                crate::ops::arithmetic::add(inputs[0], inputs[1])
            })
            .build()
            .unwrap();

        // Register the operation
        registry.register(op).unwrap();

        // Check if it's registered
        assert!(registry.is_registered("test_add").unwrap());

        // List operations
        let ops = registry.list_operations().unwrap();
        assert!(ops.contains(&"test_add".to_string()));

        // Unregister the operation
        registry.unregister("test_add").unwrap();
        assert!(!registry.is_registered("test_add").unwrap());
    }

    #[test]
    fn test_backward_can_differentiate_a_nonlinear_operation() {
        // The backward function used to receive only shapes, dtypes and devices,
        // so anything non-linear could return constants or pass `grad_output`
        // through, but never its actual derivative. With the forward inputs
        // saved, `d(x^3)/dx = 3x^2` is expressible — check it against central
        // differences, as the custom-op docs tell authors to do.
        let registry = CustomOpRegistry::new();
        let op = CustomOpBuilder::new("test_cube", 1)
            .forward(|inputs| {
                let sq = crate::ops::arithmetic::mul(inputs[0], inputs[0])?;
                crate::ops::arithmetic::mul(&sq, inputs[0])
            })
            .backward(|ctx| {
                let mut gradients = FxHashMap::default();
                let (Some(&id), Some(x)) = (ctx.input_ids.first(), ctx.input(0)) else {
                    return Ok(gradients);
                };
                // 3x^2, without needing a scalar-constant helper.
                let sq = crate::ops::arithmetic::mul(x, x)?;
                let two_sq = crate::ops::arithmetic::add(&sq, &sq)?;
                let dydx = crate::ops::arithmetic::add(&two_sq, &sq)?;
                gradients.insert(id, crate::ops::arithmetic::mul(ctx.grad_output, &dydx)?);
                Ok(gradients)
            })
            .build()
            .unwrap();
        registry.register(op).unwrap();

        let values = [-1.75f32, -0.5, 0.25, 2.0];
        let x = Tensor::new(
            Arc::new(crate::tensor::TensorData::from_vec_f32(
                values.to_vec(),
                Device::cpu(),
            )),
            Shape::new(vec![values.len()]),
            DataType::Float32,
            Device::cpu(),
            true,
        );

        let y = registry.execute("test_cube", &[&x]).unwrap();
        let forward = y.data().as_f32_slice().unwrap();
        for (i, v) in values.iter().enumerate() {
            assert!((forward[i] - v * v * v).abs() < 1e-5, "cube at {v}");
        }

        let loss = crate::ops::reduction::sum(&y, None, false).unwrap();
        loss.backward(None).unwrap();
        let grad = crate::autograd::get_gradient(&x).expect("input gradient");
        let grad = grad.data().as_f32_slice().unwrap();

        // d(sum of x^3)/dx_i = 3 x_i^2, compared against central differences.
        let h = 1e-2f32;
        for (i, v) in values.iter().enumerate() {
            let numeric = ((v + h).powi(3) - (v - h).powi(3)) / (2.0 * h);
            assert!(
                (grad[i] - numeric).abs() <= 1e-3 * numeric.abs().max(1.0),
                "gradient at {v}: analytic {} vs numeric {numeric}",
                grad[i]
            );
        }
    }

    #[test]
    fn test_backward_receives_the_forward_output() {
        // `output` is saved too, so derivatives are also expressible in terms of
        // the value the forward pass produced.
        let registry = CustomOpRegistry::new();
        let op = CustomOpBuilder::new("test_output_visible", 1)
            .forward(|inputs| crate::ops::arithmetic::mul(inputs[0], inputs[0]))
            .backward(|ctx| {
                let mut gradients = FxHashMap::default();
                if let Some(&id) = ctx.input_ids.first() {
                    // Hand back the output itself so the test can observe it.
                    gradients.insert(id, ctx.output.clone());
                }
                Ok(gradients)
            })
            .build()
            .unwrap();
        registry.register(op).unwrap();

        let x = Tensor::new(
            Arc::new(crate::tensor::TensorData::from_vec_f32(
                vec![2.0, 3.0],
                Device::cpu(),
            )),
            Shape::new(vec![2]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let y = registry.execute("test_output_visible", &[&x]).unwrap();
        let loss = crate::ops::reduction::sum(&y, None, false).unwrap();
        loss.backward(None).unwrap();
        let grad = crate::autograd::get_gradient(&x).expect("input gradient");
        assert_eq!(grad.data().as_f32_slice().unwrap(), &[4.0, 9.0]);
    }

    #[test]
    fn test_a_frozen_input_is_not_handed_a_gradient() {
        // A backward is written for the operation, so it answers for every
        // input -- it cannot know that this call froze one. The answer for a
        // frozen input used to be accumulated onto that tensor, giving it a
        // `.grad` no built-in operation would put there.
        let registry = CustomOpRegistry::new();
        let op = CustomOpBuilder::new("test_frozen", 2)
            .forward(|inputs| crate::ops::arithmetic::mul(inputs[0], inputs[1]))
            .backward(|ctx| {
                let mut gradients = FxHashMap::default();
                for (slot, &id) in ctx.input_ids.iter().enumerate() {
                    let other = ctx.input(1 - slot).expect("both inputs saved");
                    gradients.insert(id, crate::ops::arithmetic::mul(ctx.grad_output, other)?);
                }
                Ok(gradients)
            })
            .build()
            .unwrap();
        registry.register(op).unwrap();

        let make = |values: Vec<f32>, requires_grad: bool| {
            Tensor::new(
                Arc::new(crate::tensor::TensorData::from_vec_f32(
                    values,
                    Device::cpu(),
                )),
                Shape::new(vec![2]),
                DataType::Float32,
                Device::cpu(),
                requires_grad,
            )
        };
        let frozen = make(vec![1.0, 2.0], false);
        let learned = make(vec![3.0, 4.0], true);

        let y = registry
            .execute("test_frozen", &[&frozen, &learned])
            .unwrap();
        crate::ops::reduction::sum(&y, None, false)
            .unwrap()
            .backward(None)
            .unwrap();

        let grad = crate::autograd::get_gradient(&learned).expect("learned gradient");
        assert_eq!(grad.data().as_f32_slice().unwrap(), &[1.0, 2.0]);
        assert!(crate::autograd::get_gradient(&frozen).is_none());
    }

    #[test]
    fn a_tensor_given_twice_takes_the_answers_for_both_positions() {
        let op = CustomOpBuilder::new("times", 2)
            .forward(|inputs| crate::ops::arithmetic::mul(inputs[0], inputs[1]))
            .backward(|ctx| {
                let mut gradients = FxHashMap::default();
                for (slot, &id) in ctx.input_ids.iter().enumerate() {
                    let other = ctx.input(1 - slot).expect("both inputs saved");
                    gradients.insert(id, crate::ops::arithmetic::mul(ctx.grad_output, other)?);
                }
                Ok(gradients)
            })
            .build()
            .unwrap();
        let x = tensor_of(vec![3.0f32, -0.5], vec![2], true);
        let square = execute_op(op.as_ref(), &[&x, &x]).unwrap();
        let ones = Some(vector(vec![1.0f32; 2]));
        let gradients = crate::autograd::backward_collect(&square, ones).unwrap();
        assert_eq!(gradients[&x.id()].values::<f32>().unwrap(), [6.0, -1.0]);
    }

    #[test]
    fn an_answer_of_another_shape_or_dtype_is_refused() {
        for (answer, said) in [
            (vector(vec![1.0f32; 3]), "a gradient of shape [3]"),
            (
                vector(vec![1.0f64; 2]),
                "a float64 gradient for a float32 input",
            ),
        ] {
            let op = CustomOpBuilder::new("answers", 1)
                .forward(|inputs| Ok(inputs[0].clone()))
                .backward(move |ctx| {
                    let mut gradients = FxHashMap::default();
                    gradients.insert(ctx.input_ids[0], answer.clone());
                    Ok(gradients)
                })
                .build()
                .unwrap();
            let x = tensor_of(vec![3.0f32, -0.5], vec![2], true);
            let y = execute_op(op.as_ref(), &[&x]).unwrap();
            let ones = Some(vector(vec![1.0f32; 2]));
            let refused = crate::autograd::backward_collect(&y, ones).unwrap_err();
            assert!(refused.to_string().contains(said), "{refused}");
        }
    }

    /// Keyed by a copy's identifier, say, an answer is meant for some input and
    /// would reach none.
    #[test]
    fn an_answer_for_none_of_the_inputs_is_refused() {
        let op = CustomOpBuilder::new("astray", 1)
            .forward(|inputs| Ok(inputs[0].clone()))
            .backward(|ctx| {
                let astray = ctx.inputs[0].detach().id();
                Ok(FxHashMap::from_iter([(astray, ctx.grad_output.clone())]))
            })
            .build()
            .unwrap();
        let x = tensor_of(vec![3.0f32, -0.5], vec![2], true);
        let y = execute_op(op.as_ref(), &[&x]).unwrap();
        let ones = Some(vector(vec![1.0f32; 2]));
        let refused = crate::autograd::backward_collect(&y, ones).unwrap_err();
        let said = refused.to_string();
        assert!(
            said.contains("astray") && said.contains("input_ids"),
            "{said}"
        );
    }

    #[test]
    fn test_custom_op_builder() {
        let op = CustomOpBuilder::new("test_mul", 2)
            .forward(|inputs| crate::ops::arithmetic::mul(inputs[0], inputs[1]))
            .validate(|inputs| {
                if inputs[0].shape() != inputs[1].shape() {
                    return Err(MinitensorError::shape_mismatch(
                        inputs[0].shape().dims().to_vec(),
                        inputs[1].shape().dims().to_vec(),
                    ));
                }
                Ok(())
            })
            .build()
            .unwrap();

        assert_eq!(op.name(), "test_mul");
        assert_eq!(op.num_inputs(), 2);
    }

    #[test]
    fn test_global_registry() {
        let op = CustomOpBuilder::new("global_test", 1)
            .forward(|inputs| Ok(inputs[0].clone()))
            .build()
            .unwrap();

        register_custom_op(op).unwrap();
        assert!(is_custom_op_registered("global_test").unwrap());

        let ops = list_custom_ops().unwrap();
        assert!(ops.contains(&"global_test".to_string()));

        unregister_custom_op("global_test").unwrap();
        assert!(!is_custom_op_registered("global_test").unwrap());
    }
}
