// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::{
    autograd::{
        ConcatBackward, GatherBackward, IndexSelectBackward, RepeatBackward, ReshapeBackward,
        manual_backward_needed, with_grad_fn,
    },
    device::Device,
    error::{MinitensorError, Result},
    ops::map::{PAR_THRESHOLD, build_vec, outputs_per_task, par_out_chunks, par_out_chunks_sized},
    tensor::{DataType, Shape, Tensor, TensorData, TensorElement},
};
use smallvec::{SmallVec, smallvec};
use std::sync::Arc;

pub(crate) use crate::ops::util::{normalize_dim, normalize_dim_named};

fn empty_tensor(shape: Shape, dtype: DataType, device: Device, requires_grad: bool) -> Tensor {
    Tensor::new(
        Arc::new(TensorData::zeros_on_device(0, dtype, device)),
        shape,
        dtype,
        device,
        requires_grad,
    )
}

fn checked_repeat_dim(size: usize, repeat: usize) -> Result<usize> {
    size.checked_mul(repeat).ok_or_else(|| {
        MinitensorError::invalid_operation(
            "repeat output dimensions exceed supported size".to_string(),
        )
    })
}

fn checked_repeat_numel(dims: &[usize]) -> Result<usize> {
    if dims.is_empty() {
        return Ok(1);
    }

    dims.iter().try_fold(1usize, |numel, &dim| {
        numel.checked_mul(dim).ok_or_else(|| {
            MinitensorError::invalid_operation(
                "repeat output dimensions exceed supported size".to_string(),
            )
        })
    })
}

fn attach_repeat_backward(mut output: Tensor, input: &Tensor, repeats: &[usize]) -> Result<Tensor> {
    if input.requires_grad() && input.dtype().is_float() && crate::autograd::is_grad_enabled() {
        output.refresh_autograd_metadata();
        let output = output.requires_grad_(true);
        let grad_fn = Arc::new(RepeatBackward {
            input_id: input.id(),
            input_shape: input.shape().dims().to_vec(),
            repeats: repeats.to_vec(),
        });
        with_grad_fn(output, grad_fn)
    } else {
        Ok(output)
    }
}

/// Reshape operation with gradient support
pub fn reshape(tensor: &Tensor, new_shape: Shape) -> Result<Tensor> {
    // Check if the total number of elements matches
    if tensor.numel() != new_shape.numel() {
        return Err(MinitensorError::shape_mismatch_explained(
            vec![tensor.numel()],
            vec![new_shape.numel()],
            format!(
                "a tensor of shape {:?} holds {} elements and cannot be reshaped to {:?}, \
                 which holds {}; one dimension may be -1 to have it inferred",
                tensor.shape().dims(),
                tensor.numel(),
                new_shape.dims(),
                new_shape.numel()
            ),
        ));
    }

    // Reinterpret the buffer when possible; materialise a contiguous copy for
    // non-contiguous inputs (e.g. results of `expand`) so the new shape always
    // describes real storage. The copy is made outside of autograd because the
    // ReshapeBackward node attached below already routes gradients straight to
    // the original tensor.
    // Under `no_grad`, the output must not claim to be tracked. Neither path
    // below gates on grad mode by itself: `view` clones the input (flag and
    // all), and `requires_grad_` deliberately ignores grad mode so that marking
    // a leaf trainable inside `no_grad` still works. Propagating the flag
    // through it therefore produced a tensor with `requires_grad = true` and a
    // `grad_fn`, but no graph node -- `add_to_graph` gates correctly -- so the
    // result looked tracked and back-propagated to nothing.
    let track = tensor.requires_grad() && crate::autograd::is_grad_enabled();
    let mut reshaped = if tensor.is_contiguous() {
        tensor.view(new_shape.clone())?.requires_grad_(track)
    } else {
        tensor
            .detach()
            .contiguous()?
            .view(new_shape.clone())?
            .requires_grad_(track)
    };
    reshaped.refresh_autograd_metadata();

    // Set up gradient function if needed
    if reshaped.requires_grad() {
        let grad_fn = Arc::new(ReshapeBackward {
            input_shape: tensor.shape().dims().to_vec(),
            input_id: tensor.id(),
        });

        reshaped = with_grad_fn(reshaped, grad_fn)?;

        Ok(reshaped)
    } else {
        Ok(reshaped)
    }
}

/// This wrapper performs validation and inference for a single ``-1``
/// dimension before delegating to [`reshape`].
pub fn reshape_with_inference(tensor: &Tensor, dims: Vec<isize>) -> Result<Tensor> {
    let mut out_dims = Vec::with_capacity(dims.len());
    let mut inferred_index: Option<usize> = None;
    let mut known_product: usize = 1;

    for (index, &dim) in dims.iter().enumerate() {
        if dim == -1 {
            if inferred_index.is_some() {
                return Err(MinitensorError::invalid_operation(
                    "can only specify one -1 dimension in reshape".to_string(),
                ));
            }
            inferred_index = Some(index);
            out_dims.push(0);
            continue;
        }

        if dim < 0 {
            return Err(MinitensorError::invalid_operation(format!(
                "reshape dimensions must be non-negative, or -1 for the one to infer, \
                 got {dims:?}"
            )));
        }

        let dim_usize = dim as usize;
        known_product = known_product.checked_mul(dim_usize).ok_or_else(|| {
            MinitensorError::invalid_operation("reshape dimensions exceed supported size")
        })?;
        out_dims.push(dim_usize);
    }

    let total_elements = tensor.numel();
    if let Some(index) = inferred_index {
        if known_product == 0 {
            return Err(MinitensorError::invalid_operation(
                "cannot reshape tensor with -1 and 0 dimensions".to_string(),
            ));
        }

        if !total_elements.is_multiple_of(known_product) {
            return Err(MinitensorError::invalid_operation(format!(
                "cannot reshape a tensor of shape {:?} to {dims:?}: its {total_elements} \
                 elements are not a whole number of the {known_product} the other \
                 dimensions hold, so there is no size for the -1",
                tensor.shape().dims()
            )));
        }

        out_dims[index] = total_elements / known_product;
    } else if known_product != total_elements {
        return Err(MinitensorError::shape_mismatch_explained(
            vec![total_elements],
            vec![known_product],
            format!(
                "a tensor of {total_elements} elements cannot be reshaped to {out_dims:?}, \
                 which holds {known_product}; one dimension may be -1 to have it inferred"
            ),
        ));
    }

    reshape(tensor, Shape::new(out_dims))
}

/// Squeeze operation - remove dimensions of size 1.
///
/// Routed through [`reshape`] so the result is a first-class differentiable node
/// (the plain `Tensor::squeeze` view shares the input's id and would attribute a
/// wrongly-shaped gradient to it).
pub fn squeeze(tensor: &Tensor, dim: Option<isize>) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    let new_dims: Vec<usize> = match dim {
        None => dims.iter().copied().filter(|&d| d != 1).collect(),
        Some(d) => {
            let d = normalize_dim(d, tensor.ndim())?;
            if dims[d] != 1 {
                // A non-unit axis remains untouched.
                dims.to_vec()
            } else {
                let mut v = dims.to_vec();
                v.remove(d);
                v
            }
        }
    };
    reshape(tensor, Shape::new(new_dims))
}

/// Drop each of `dims` that has size 1, as [`squeeze`] does for one.
///
/// A non-unit axis among them is kept, the rule for a single axis, and an axis
/// named twice is dropped once -- the dimensions are a set, as the reductions
/// take theirs.
pub fn squeeze_dims(tensor: &Tensor, dims: &[isize]) -> Result<Tensor> {
    let shape = tensor.shape().dims();
    let mut drop = vec![false; shape.len()];
    for &dim in dims {
        let axis = normalize_dim(dim, tensor.ndim())?;
        drop[axis] = shape[axis] == 1;
    }
    let kept: Vec<usize> = shape
        .iter()
        .zip(&drop)
        .filter(|&(_, &dropped)| !dropped)
        .map(|(&size, _)| size)
        .collect();
    reshape(tensor, Shape::new(kept))
}

/// Unsqueeze operation - add a dimension of size 1. See [`squeeze`] for why this
/// goes through [`reshape`] rather than the view-based `Tensor::unsqueeze`.
pub fn unsqueeze(tensor: &Tensor, dim: isize) -> Result<Tensor> {
    // An axis may be inserted one past the last, so `unsqueeze` accepts a
    // range one wider than the tensor's rank: `[-(ndim + 1), ndim]`.
    let d = normalize_dim(dim, tensor.ndim() + 1)?;
    let mut new_dims = tensor.shape().dims().to_vec();
    new_dims.insert(d, 1);
    reshape(tensor, Shape::new(new_dims))
}

/// Flatten dimensions `start_dim..=end_dim` into one. Routed through [`reshape`]
/// so gradients flow (see [`squeeze`]).
pub fn flatten(tensor: &Tensor, start_dim: isize, end_dim: isize) -> Result<Tensor> {
    // A scalar has no axes to name, but flattening one still means something:
    // the single value as a length-one vector. Refusing it made `flatten`,
    // `ravel` and everything built on them -- `repeat_interleave` of a scalar
    // among them -- the only shape moves that would not take a 0-d tensor,
    // while `reshape`, `tile`, `unsqueeze` and `atleast_1d` all did.
    //
    // The two dims are still checked: `0` and `-1` are the only positions a
    // 0-d tensor has, and anything else is the mistake the error is for.
    if tensor.ndim() == 0 {
        for (dim, name) in [
            (start_dim, "flatten: start_dim"),
            (end_dim, "flatten: end_dim"),
        ] {
            if dim != 0 && dim != -1 {
                normalize_dim_named(dim, 0, name)?;
            }
        }
        return reshape(tensor, Shape::new(vec![1]));
    }
    let start = normalize_dim_named(start_dim, tensor.ndim(), "flatten: start_dim")?;
    let end = normalize_dim_named(end_dim, tensor.ndim(), "flatten: end_dim")?;
    if start > end {
        return Err(MinitensorError::invalid_argument(
            "start_dim must be less than or equal to end_dim",
        ));
    }

    let dims = tensor.shape().dims();
    let mut new_dims = dims[..start].to_vec();
    new_dims.push(dims[start..=end].iter().product());
    new_dims.extend_from_slice(&dims[end + 1..]);
    reshape(tensor, Shape::new(new_dims))
}

/// Permute tensor dimensions according to `dims`
pub fn permute(tensor: &Tensor, dims: Vec<isize>) -> Result<Tensor> {
    let ndim = tensor.ndim();

    // Validate number of dimensions
    if dims.len() != ndim {
        return Err(MinitensorError::invalid_operation(
            "dims must match number of dimensions".to_string(),
        ));
    }

    // Normalise negative dimensions and validate range, then check that they
    // form a permutation -- by marking each axis seen, where sorting a copy
    // and comparing it against a collected range cost two allocations on
    // every `.T`.
    let mut normalized: SmallVec<[usize; 8]> = SmallVec::with_capacity(ndim);
    for &d in &dims {
        normalized.push(normalize_dim(d, ndim)?);
    }
    let mut seen: SmallVec<[bool; 8]> = smallvec![false; ndim];
    for &axis in &normalized {
        if std::mem::replace(&mut seen[axis], true) {
            return Err(MinitensorError::invalid_operation(
                "dims must be a permutation of dimensions".to_string(),
            ));
        }
    }

    // A permutation that leaves the elements where they are is a relabelling.
    // Checked here as well as inside `transpose` because the decomposition
    // below is a sequence of swaps, and a free permutation does not have to
    // decompose into free swaps. The identity is the tensor itself, as a
    // transpose of an axis with itself is.
    if crate::ops::util::preserves_memory_order(tensor.shape().dims(), &normalized) {
        if normalized
            .iter()
            .enumerate()
            .all(|(position, &axis)| position == axis)
        {
            return Ok(tensor.clone());
        }
        let dims = tensor.shape().dims();
        let permuted: Vec<usize> = normalized.iter().map(|&axis| dims[axis]).collect();
        return reshape(tensor, Shape::new(permuted));
    }

    // Apply sequence of transposes to achieve the permutation, the first
    // straight from the input rather than from a clone of it.
    let mut result: Option<Tensor> = None;
    let mut current: SmallVec<[usize; 8]> = (0..ndim).collect();
    for i in 0..ndim {
        let target = normalized[i];
        let j = current.iter().position(|&x| x == target).unwrap();
        if i != j {
            let from = result.as_ref().unwrap_or(tensor);
            result = Some(from.transpose(i as isize, j as isize)?);
            current.swap(i, j);
        }
    }

    Ok(result.unwrap_or_else(|| tensor.clone()))
}

/// Move tensor dimensions to new positions, keeping relative order of other dims
pub fn movedim(tensor: &Tensor, source: &[isize], destination: &[isize]) -> Result<Tensor> {
    let ndim = tensor.ndim();

    if source.len() != destination.len() {
        return Err(MinitensorError::invalid_operation(
            "movedim: source and destination must have the same length".to_string(),
        ));
    }

    let mut src_seen = vec![false; ndim];
    // The axis moved to each place, where one is.
    let mut moved: Vec<Option<usize>> = vec![None; ndim];

    for (&s, &d) in source.iter().zip(destination.iter()) {
        let s = normalize_dim_named(s, ndim, "movedim: source")?;
        if src_seen[s] {
            return Err(MinitensorError::invalid_operation(
                "movedim: duplicate dimensions in source".to_string(),
            ));
        }
        src_seen[s] = true;
        let d = normalize_dim_named(d, ndim, "movedim: destination")?;
        if moved[d].is_some() {
            return Err(MinitensorError::invalid_operation(
                "movedim: duplicate dimensions in destination".to_string(),
            ));
        }
        moved[d] = Some(s);
    }

    // The others fill the places left, in the order they had.
    let mut rest = (0..ndim).filter(|&axis| !src_seen[axis]);
    let order = (moved.into_iter())
        .filter_map(|axis| axis.or_else(|| rest.next()))
        .map(|axis| axis as isize)
        .collect();
    permute(tensor, order)
}

/// Concatenate tensors along a specified dimension
/// How much of the output one task of [`concatenate`] fills.
///
/// The copy used to be chunked by the output's *concatenated block* -- one
/// task per position along the axes outside `dim`. That is plenty of tasks
/// when `dim` is an inner axis and exactly one when it is axis 0, which is the
/// common call: `cat` of two 16MB float32 matrices along dimension 0 ran on a
/// single core at 17.9ms, while the same tensors along dimension 1 took 6.9ms
/// because that shape happened to split.
///
/// Sizing the task by the output instead makes the split independent of which
/// axis is being joined. Four tasks per thread rather than one, so a late or
/// slow task cannot leave a whole core idle at the end; and a floor, because
/// these are memcpys and short ones do not reach streaming speed. Below the
/// floor the whole output is one task and nothing is handed to rayon.
fn concat_task_len(numel: usize) -> usize {
    const MIN_TASK: usize = 1 << 14;
    let threads = crate::parallel::current_num_threads().max(1);
    numel.div_ceil(threads * 4).max(MIN_TASK)
}

pub fn concatenate(tensors: &[&Tensor], dim: isize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(MinitensorError::invalid_operation(
            "Cannot concatenate empty list of tensors",
        ));
    }

    // Mixed dtypes join at their common dtype -- the one arithmetic between
    // them gives -- as `append` and the other joins already did: an index
    // tensor next to a float one is an ordinary thing to concatenate, and
    // refusing it made `cat` and every `stack` the odd ones out. `astype` is a
    // recorded operation, so each operand still gets its gradient back in its
    // own dtype.
    let common = tensors
        .iter()
        .skip(1)
        .fold(tensors[0].dtype(), |acc, tensor| {
            crate::ops::binary::promote_arithmetic_dtype(acc, tensor.dtype())
        });
    if tensors.iter().any(|tensor| tensor.dtype() != common) {
        let promoted = tensors
            .iter()
            .map(|tensor| {
                if tensor.dtype() == common {
                    Ok((*tensor).clone())
                } else {
                    tensor.astype(common)
                }
            })
            .collect::<Result<Vec<Tensor>>>()?;
        let refs: Vec<&Tensor> = promoted.iter().collect();
        return concatenate(&refs, dim);
    }

    let first_tensor = tensors[0];

    // Validate that all tensors have the same number of dimensions
    for tensor in tensors.iter().skip(1) {
        if tensor.ndim() != first_tensor.ndim() {
            return Err(MinitensorError::shape_mismatch_explained(
                vec![first_tensor.ndim()],
                vec![tensor.ndim()],
                format!(
                    "concatenation joins tensors of one rank, but the first is {:?} \
                     and another is {:?}; stack adds a new dimension instead",
                    first_tensor.shape().dims(),
                    tensor.shape().dims()
                ),
            ));
        }

        // Check device compatibility
        if tensor.device() != first_tensor.device() {
            return Err(MinitensorError::device_mismatch(
                format!("{:?}", first_tensor.device()),
                format!("{:?}", tensor.device()),
            ));
        }
    }

    // Validate concatenation dimension
    let dim = normalize_dim(dim, first_tensor.ndim())?;

    // Validate that all dimensions except the concatenation dimension match
    for tensor in tensors.iter().skip(1) {
        for (i, (&size1, &size2)) in first_tensor
            .shape()
            .dims()
            .iter()
            .zip(tensor.shape().dims().iter())
            .enumerate()
        {
            if i != dim && size1 != size2 {
                return Err(MinitensorError::shape_mismatch_explained(
                    first_tensor.shape().dims().to_vec(),
                    tensor.shape().dims().to_vec(),
                    format!(
                        "concatenating along dimension {dim} needs every other dimension to \
                         match, but dimension {i} is {size1} in {:?} and {size2} in {:?}",
                        first_tensor.shape().dims(),
                        tensor.shape().dims()
                    ),
                ));
            }
        }
    }

    if !first_tensor.device().is_cpu() {
        return Err(MinitensorError::invalid_operation(
            "concatenate currently supports only CPU tensors",
        ));
    }

    // Compute output shape
    let mut output_shape = first_tensor.shape().dims().to_vec();
    output_shape[dim] = tensors.iter().map(|t| t.shape().dims()[dim]).sum();
    let output_shape_obj = Shape::new(output_shape);

    let dtype = first_tensor.dtype();
    let device = first_tensor.device();
    // The result is the sum of the inputs along `dim`, so it can be far larger
    // than any one of them: twenty billion-element tensors concatenated is
    // 80 GB, and that allocation aborted the process rather than failing.
    TensorData::ensure_allocatable(output_shape_obj.try_numel()?, dtype)?;
    let requires_grad = tensors.iter().any(|t| t.requires_grad());

    let dims = first_tensor.shape().dims();
    let inner: usize = dims[dim + 1..].iter().product();
    let _outer: usize = dims[..dim].iter().product();

    // An empty result still records the node, so each input gets its
    // (empty or zero-width) share of the gradient rather than none at all.
    let attach_grad = |output: Tensor| -> Result<Tensor> {
        if requires_grad && dtype.is_float() {
            let grad_fn = Arc::new(ConcatBackward {
                input_ids: tensors.iter().map(|t| t.id()).collect(),
                sizes: tensors.iter().map(|t| t.shape().dims()[dim]).collect(),
                dim,
                input_requires_grad: tensors.iter().map(|t| t.requires_grad()).collect(),
            });
            return with_grad_fn(output, grad_fn);
        }
        Ok(output)
    };

    if output_shape_obj.numel() == 0 {
        let data = TensorData::zeros_on_device(0, dtype, device);
        return attach_grad(Tensor::new(
            Arc::new(data),
            output_shape_obj,
            dtype,
            device,
            requires_grad,
        ));
    }

    macro_rules! concat_impl {
        ($ty:ty, $slice:ident, $from_vec:ident) => {{
            let mut sources: Vec<&[$ty]> = Vec::with_capacity(tensors.len());
            let mut dim_sizes: Vec<usize> = Vec::with_capacity(tensors.len());
            for t in tensors {
                let src = t.data().$slice().ok_or_else(|| {
                    MinitensorError::invalid_operation("Tensor data access failed for concatenate")
                })?;
                sources.push(src);
                dim_sizes.push(t.shape().dims()[dim]);
            }
            let src_strides: Vec<usize> = dim_sizes.iter().map(|&d| d * inner).collect();

            let block = output_shape_obj.dims()[dim] * inner;
            let numel = output_shape_obj.numel();
            let task = concat_task_len(numel);
            // SAFETY: the chunks tile the output, and the walk below advances
            // `written` by exactly what it copies until the chunk is full, so
            // every element is written once.
            let out = unsafe {
                build_vec::<$ty, _>(numel, |spare| {
                    let bytes = std::mem::size_of_val(spare);
                    par_out_chunks_sized(spare, task, bytes, &|start, out_chunk| {
                        let mut written = 0usize;
                        while written < out_chunk.len() {
                            // Where this lands: which repeat of the
                            // concatenated axis, and how far into it.
                            let global = start + written;
                            let o = global / block;
                            let mut offset = global % block;
                            // `>=`, not `>`: an offset landing exactly on a
                            // boundary belongs to the *next* source, and a
                            // zero-width input has to be stepped over. Getting
                            // that wrong leaves `take` at zero, which does not
                            // return a wrong answer -- it hangs.
                            let mut s = 0;
                            while offset >= src_strides[s] {
                                offset -= src_strides[s];
                                s += 1;
                            }
                            let take = (src_strides[s] - offset).min(out_chunk.len() - written);
                            debug_assert!(take > 0, "concatenate would not advance");
                            let src_start = o * src_strides[s] + offset;
                            out_chunk[written..written + take]
                                .write_copy_of_slice(&sources[s][src_start..src_start + take]);
                            written += take;
                        }
                    });
                })
            };
            TensorData::$from_vec(out, device)
        }};
    }

    let data = match dtype {
        DataType::Float32 => concat_impl!(f32, as_f32_slice, from_vec_f32),
        DataType::Float64 => concat_impl!(f64, as_f64_slice, from_vec_f64),
        DataType::Int32 => concat_impl!(i32, as_i32_slice, from_vec_i32),
        DataType::Int64 => concat_impl!(i64, as_i64_slice, from_vec_i64),
        DataType::Bool => concat_impl!(bool, as_bool_slice, from_vec_bool),
    };

    let output = Tensor::new(
        Arc::new(data),
        output_shape_obj,
        dtype,
        device,
        requires_grad,
    );

    attach_grad(output)
}

/// Repeat `tensor` according to `repeats` along each dimension.
pub fn repeat(tensor: &Tensor, repeats: &[usize]) -> Result<Tensor> {
    if repeats.len() < tensor.ndim() {
        return Err(MinitensorError::invalid_operation(
            "number of dimensions of repeat dims can not be smaller than number of dimensions of tensor",
        ));
    }

    // Tile on a detached view so the intermediate per-dimension copies never
    // create graph nodes; a single RepeatBackward maps the final result straight
    // back to the original input.
    let mut result = tensor.detach();

    if repeats.len() > result.ndim() {
        let mut new_shape = vec![1; repeats.len() - result.ndim()];
        new_shape.extend_from_slice(result.shape().dims());
        result = result.reshape(Shape::new(new_shape))?;
    }

    if repeats.contains(&0) {
        let mut out_shape = result.shape().dims().to_vec();
        for (dim, &rep) in repeats.iter().enumerate() {
            out_shape[dim] = checked_repeat_dim(out_shape[dim], rep)?;
        }

        let output = empty_tensor(
            Shape::new(out_shape),
            result.dtype(),
            result.device(),
            false,
        );
        return attach_repeat_backward(output, tensor, repeats);
    }

    for (dim, &rep) in repeats.iter().enumerate() {
        if rep == 1 {
            continue;
        }
        let dims = result.shape().dims().to_vec();
        let dim_size = dims[dim];
        let inner: usize = dims[dim + 1..].iter().product();
        let repeated_dim = checked_repeat_dim(dim_size, rep)?;
        let chunk_size = checked_repeat_dim(repeated_dim, inner)?;
        let src_chunk_size = checked_repeat_dim(dim_size, inner)?;
        let mut output_shape = dims.clone();
        output_shape[dim] = repeated_dim;
        let output_numel = checked_repeat_numel(&output_shape)?;
        let output_shape_obj = Shape::new(output_shape);

        let dtype = result.dtype();
        let device = result.device();
        let requires_grad = result.requires_grad();

        if output_numel == 0 {
            result = empty_tensor(output_shape_obj, dtype, device, requires_grad);
            continue;
        }

        macro_rules! repeat_impl {
            ($ty:ty, $slice:ident, $from_vec:ident) => {{
                let src = result.data().$slice().ok_or_else(|| {
                    MinitensorError::invalid_operation("Tensor data access failed for repeat")
                })?;
                // SAFETY: the chunks tile the output and `rep * src_chunk_size`
                // is exactly one chunk, so every element is written once.
                let out = unsafe {
                    build_vec::<$ty, _>(output_numel, |spare| {
                        par_out_chunks(spare, chunk_size, &|start, out_chunk| {
                            let src_start = (start / chunk_size) * src_chunk_size;
                            let src_chunk = &src[src_start..src_start + src_chunk_size];
                            for r in 0..rep {
                                let dst_start = r * src_chunk_size;
                                out_chunk[dst_start..dst_start + src_chunk_size]
                                    .write_copy_of_slice(src_chunk);
                            }
                        });
                    })
                };
                TensorData::$from_vec(out, device)
            }};
        }

        let data = match dtype {
            DataType::Float32 => repeat_impl!(f32, as_f32_slice, from_vec_f32),
            DataType::Float64 => repeat_impl!(f64, as_f64_slice, from_vec_f64),
            DataType::Int32 => repeat_impl!(i32, as_i32_slice, from_vec_i32),
            DataType::Int64 => repeat_impl!(i64, as_i64_slice, from_vec_i64),
            DataType::Bool => repeat_impl!(bool, as_bool_slice, from_vec_bool),
        };

        result = Tensor::new(
            Arc::new(data),
            output_shape_obj,
            dtype,
            device,
            requires_grad,
        );
    }

    attach_repeat_backward(result, tensor, repeats)
}

/// Whether every one of `positions` lies in `0..limit`.
///
/// One unsigned comparison an element -- a negative position reads as a huge
/// one -- folded without stopping, so each block is a straight vector loop.
/// The short-circuiting `all` this replaces branched on every element: at
/// 16,384 positions the check took more of `index_select` than the gather.
/// Blocks still stop early, and stay on the calling thread below the fold
/// threshold.
///
/// Compiled three times. A 64-bit compare is SSE4.2 and the x86-64 baseline
/// stops at SSE2, where it is emulated; AVX2 has the signed one, and AVX-512
/// the unsigned one, into a mask. Over 16,384 positions the check took 5.4us
/// on the baseline, 3.7 with AVX2 and 2.3 with AVX-512 -- a third of the
/// whole `index_select` before.
fn all_positions_below(positions: &[i64], limit: usize) -> bool {
    #[inline(always)]
    fn fits(block: &[i64], limit: u64) -> bool {
        block
            .iter()
            .fold(true, |fits, &position| fits & ((position as u64) < limit))
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn fits_avx2(block: &[i64], limit: u64) -> bool {
        fits(block, limit)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    fn fits_avx512(block: &[i64], limit: u64) -> bool {
        fits(block, limit)
    }

    let limit = limit as u64;
    #[cfg(target_arch = "x86_64")]
    let caps = crate::ops::simd::simd_capabilities();
    crate::ops::map::par_all_chunk(positions, crate::ops::map::PAR_CHUNK, &|block| {
        #[cfg(target_arch = "x86_64")]
        {
            if caps.avx512bw {
                // SAFETY: the AVX-512 subsets named above were detected.
                return unsafe { fits_avx512(block, limit) };
            }
            if caps.avx2 {
                // SAFETY: avx2 was detected on this CPU.
                return unsafe { fits_avx2(block, limit) };
            }
        }
        fits(block, limit)
    })
}

/// Indexing operation - select elements along specified dimensions
///
/// The positions arrive as `i64` because that is the width they are already in
/// -- an index tensor's own buffer, which the caller can hand over without
/// copying it. Narrowing them to `usize` first cost more than the selection:
/// converting a million of them allocated twice and walked the array three
/// more times, 9.1 ns per element against the 2.6 the same gather costs
/// through `gather`, which takes its index as a tensor.
pub fn index_select(tensor: &Tensor, dim: isize, indices: &[i64]) -> Result<Tensor> {
    let dim = normalize_dim(dim, tensor.ndim())?;

    let dim_size = tensor.shape().dims()[dim];

    // Validate indices. In parallel, because this is a full pass over an array
    // that may be larger than the tensor being selected from.
    //
    // Asked as `any` and answered as a serial scan. `find_first` looks like the
    // way to name the offending position deterministically, and it costs eight
    // times as much to find nothing: preserving the order of the answer makes
    // rayon split finely and keep a shared bound that every worker consults.
    // A million positions took 5.4 ms to check where `any` takes 0.7. Here the
    // parallel pass only decides *whether* there is a bad position, and the
    // serial scan that names the first one runs on the path where there is
    // something to name.
    //
    // Chunked, so the predicate inlines over a block rather than being handed
    // to rayon one element at a time, and serial below the fold threshold:
    // as a per-element `par_iter` it woke the pool on every call, and at
    // sixteen thousand positions the check cost 150us of a 160us selection.
    let limit = dim_size as i64;
    let in_range = |&idx: &i64| (0..limit).contains(&idx);
    if !all_positions_below(indices, dim_size) {
        let bad = indices
            .iter()
            .find(|idx| !in_range(idx))
            .copied()
            .unwrap_or(0);
        return Err(MinitensorError::index_error(bad as isize, dim, dim_size));
    }

    if !tensor.device().is_cpu() {
        return Err(MinitensorError::invalid_operation(
            "index_select currently supports only CPU tensors",
        ));
    }

    // Compute output shape
    let mut output_shape = tensor.shape().dims().to_vec();
    output_shape[dim] = indices.len();
    let output_shape_obj = Shape::new(output_shape);

    let dtype = tensor.dtype();
    let device = tensor.device();
    let requires_grad = tensor.requires_grad();

    if output_shape_obj.numel() == 0 {
        return crate::autograd::empty_result_of(tensor, output_shape_obj);
    }

    let dims = tensor.shape().dims();
    let inner: usize = dims[dim + 1..].iter().product();
    // One output row is one selected index's `inner` elements, and rows are
    // independent of each other. Cutting by outer position instead meant a
    // selection along the first axis -- which has one -- copied its whole
    // output on a single core: 100000 rows of 512 floats took 167ms.
    let rows_per_task = outputs_per_task(inner);
    let selected = indices.len();

    macro_rules! index_impl {
        ($ty:ty, $slice:ident, $from_vec:ident) => {{
            let src = tensor.data().$slice().ok_or_else(|| {
                MinitensorError::invalid_operation("Tensor data access failed for index_select")
            })?;
            // SAFETY: the chunks tile the output, and each covers exactly one
            // run of `inner` per selected index, so every element is written.
            let out = unsafe {
                build_vec::<$ty, _>(output_shape_obj.numel(), |spare| {
                    let bytes = std::mem::size_of_val(spare);
                    par_out_chunks_sized(
                        spare,
                        rows_per_task * inner,
                        bytes,
                        &|start, out_chunk| {
                            // A chunk starts on a row boundary because its width is
                            // a whole number of rows; row `r` of the output is
                            // outer position `r / selected` and selected index
                            // `r % selected`. Both are found once for the chunk and
                            // then stepped, rather than divided out per row.
                            let row = start / inner;
                            let mut outer = row / selected;
                            let mut chosen = row % selected;
                            if inner == 1 {
                                // One element per row, so the slice copy the other
                                // branch makes is a whole `memcpy` call to move
                                // four bytes. Taken a run at a time -- the part of
                                // the chunk inside one outer block -- as a zip of
                                // the output against the indices, reading from
                                // that block's slice: stepping two counters and
                                // testing for the wrap on every element, with the
                                // shape re-read each time, cost 2.2ns an element
                                // whatever the index pattern.
                                let block = dims[dim];
                                let mut written = 0;
                                while written < out_chunk.len() {
                                    let take = (selected - chosen).min(out_chunk.len() - written);
                                    let from = &src[outer * block..(outer + 1) * block];
                                    for (slot, &at) in out_chunk[written..written + take]
                                        .iter_mut()
                                        .zip(&indices[chosen..chosen + take])
                                    {
                                        slot.write(from[at as usize]);
                                    }
                                    written += take;
                                    chosen += take;
                                    if chosen == selected {
                                        chosen = 0;
                                        outer += 1;
                                    }
                                }
                                return;
                            }
                            for piece in out_chunk.chunks_mut(inner) {
                                let source =
                                    outer * dims[dim] * inner + indices[chosen] as usize * inner;
                                piece.write_copy_of_slice(&src[source..source + inner]);
                                chosen += 1;
                                if chosen == selected {
                                    chosen = 0;
                                    outer += 1;
                                }
                            }
                        },
                    );
                })
            };
            TensorData::$from_vec(out, device)
        }};
    }

    let data = match dtype {
        DataType::Float32 => index_impl!(f32, as_f32_slice, from_vec_f32),
        DataType::Float64 => index_impl!(f64, as_f64_slice, from_vec_f64),
        DataType::Int32 => index_impl!(i32, as_i32_slice, from_vec_i32),
        DataType::Int64 => index_impl!(i64, as_i64_slice, from_vec_i64),
        DataType::Bool => index_impl!(bool, as_bool_slice, from_vec_bool),
    };

    let output = Tensor::new(
        Arc::new(data),
        output_shape_obj,
        dtype,
        device,
        requires_grad,
    );

    if requires_grad && dtype.is_float() {
        // Checked against the axis above, so the narrowing is sound; the
        // backward wants them as offsets and only a tracked selection pays for
        // the conversion.
        let grad_fn = Arc::new(IndexSelectBackward {
            input_id: tensor.id(),
            input_shape: tensor.shape().dims().to_vec(),
            dim,
            indices: indices.iter().map(|&idx| idx as usize).collect(),
        });
        return with_grad_fn(output, grad_fn);
    }

    Ok(output)
}

/// Gather operation - collect elements along a dimension using an index tensor
pub fn gather(tensor: &Tensor, dim: isize, index: &Tensor) -> Result<Tensor> {
    let dim = normalize_dim(dim, tensor.ndim())?;

    if index.ndim() != tensor.ndim() {
        return Err(MinitensorError::invalid_operation(
            "gather index tensor must have the same number of dimensions as input",
        ));
    }

    // An int32 position is as good as an int64 one, and every other op that
    // takes positions -- `index_select`, `take`, `take_along_dim`, `embedding`
    // -- already took it; refusing it here meant an index array of any
    // narrower width, which widens to int32, could not gather.
    let widened;
    let index = if index.dtype() == DataType::Int32 {
        widened = index.astype(DataType::Int64)?;
        &widened
    } else {
        index
    };
    if index.dtype() != DataType::Int64 {
        return Err(MinitensorError::invalid_operation(
            "gather indices must be integers",
        ));
    }

    let input_dims = tensor.shape().dims();
    let index_dims = index.shape().dims();

    // Validate shapes except at gather dimension
    for (i, (&idx_d, &in_d)) in index_dims.iter().zip(input_dims.iter()).enumerate() {
        if i != dim && idx_d != in_d {
            return Err(MinitensorError::shape_mismatch(
                input_dims.to_vec(),
                index_dims.to_vec(),
            ));
        }
    }

    let dim_size = input_dims[dim];

    // Validate indices: asked as a chunked `all`, which stays on the calling
    // thread below the fold threshold and stops early either way, and
    // answered by a serial scan only when there is an offender to name --
    // the same split `index_select` makes, for the same reason.
    let idx_slice = index
        .data()
        .as_i64_slice()
        .ok_or_else(|| MinitensorError::invalid_operation("gather indices must be int64"))?;
    let in_range = |&v: &i64| v >= 0 && (v as usize) < dim_size;
    if !all_positions_below(idx_slice, dim_size) {
        let bad = idx_slice
            .iter()
            .copied()
            .find(|v| !in_range(v))
            .unwrap_or(0);
        return Err(MinitensorError::index_error(bad as isize, dim, dim_size));
    }

    if !tensor.device().is_cpu() {
        return Err(MinitensorError::invalid_operation(
            "gather currently supports only CPU tensors",
        ));
    }

    let inner = input_dims[dim + 1..].iter().product();
    gathered(
        tensor,
        [dim_size, inner],
        idx_slice,
        Shape::new(index_dims.to_vec()),
    )
}

/// The elements of `tensor` at the places `index` along one of its axes. The
/// `layout` is the extent of that axis and how many elements the axes after it
/// hold; `index` is laid out as the tensor is but along that axis, each of it
/// below the extent. They come in `shape`, which holds as many, and the
/// gradient of each goes back to where it was read.
pub(crate) fn gathered(
    tensor: &Tensor,
    layout: [usize; 2],
    index: &[i64],
    shape: Shape,
) -> Result<Tensor> {
    if index.is_empty() {
        return crate::autograd::empty_result_of(tensor, shape);
    }
    debug_assert!(
        index.iter().all(|&place| (place as usize) < layout[0]),
        "a place past the end of its axis is one of the next slab's"
    );
    let output = match tensor.dtype() {
        DataType::Float32 => gathered_values::<f32>(tensor, layout, index, shape),
        DataType::Float64 => gathered_values::<f64>(tensor, layout, index, shape),
        DataType::Int32 => gathered_values::<i32>(tensor, layout, index, shape),
        DataType::Int64 => gathered_values::<i64>(tensor, layout, index, shape),
        DataType::Bool => gathered_values::<bool>(tensor, layout, index, shape),
    }?;
    with_gathered_grad(output, tensor, layout, index)
}

/// `values`, the elements of `tensor` that [`gathered`] reads for the same
/// `layout` and `index`, with the gradient of that.
pub(crate) fn with_gathered_grad(
    values: Tensor,
    tensor: &Tensor,
    layout: [usize; 2],
    index: &[i64],
) -> Result<Tensor> {
    if !(tensor.dtype().is_float() && manual_backward_needed(&[tensor])) {
        return Ok(values);
    }
    let grad_fn = Arc::new(GatherBackward {
        input_id: tensor.id(),
        input_shape: tensor.shape().dims().to_vec(),
        layout,
        index: index.to_vec(),
    });
    with_grad_fn(values.requires_grad_(true), grad_fn)
}

/// [`gathered`] of one element or more of the tensor's own dtype, `T`,
/// outside the graph.
fn gathered_values<T: TensorElement>(
    tensor: &Tensor,
    [len, inner]: [usize; 2],
    index: &[i64],
    shape: Shape,
) -> Result<Tensor> {
    let src = tensor.values::<T>()?;
    // What each of the `outer` blocks holds, and what it gives.
    let block = len * inner;
    let chunk_size = index.len() / (src.len() / block);
    // Cut wherever the split falls, not one *outer* position per task: a
    // gather along the first axis has one of those however large the tensor
    // is, so `gather` of a million elements out of four million ran on a
    // single core. Every output position carries its own source -- the index at
    // the same flat position, and the column it sits in -- so any cut works.
    //
    // SAFETY: the chunks tile the output and the body writes every element of
    // the one it is given.
    let out = unsafe {
        build_vec::<T, _>(index.len(), |spare| {
            // The places may lie anywhere: what they cost to read goes by what
            // they are read from.
            let bytes = std::mem::size_of_val(src);
            par_out_chunks_sized(spare, MOVE_CHUNK, bytes, &|start, out_chunk| {
                // Where the chunk starts, found once: its outer block and its
                // column within a row. The walk then steps them, a run at a
                // time, where dividing them out of the position for every
                // element cost two integer divisions each.
                let mut outer = start / chunk_size;
                let mut at = start;
                let end = start + out_chunk.len();
                if inner == 1 {
                    // Along the last axis -- the usual
                    // `take_along_axis(x, i, -1)` -- a run is the rest of one
                    // outer row: a zip of the output against the indices,
                    // reading that row of the source.
                    while at < end {
                        let stop = ((outer + 1) * chunk_size).min(end);
                        let from = &src[outer * block..(outer + 1) * block];
                        for (slot, &row) in out_chunk[at - start..stop - start]
                            .iter_mut()
                            .zip(&index[at..stop])
                        {
                            slot.write(from[row as usize]);
                        }
                        at = stop;
                        outer += 1;
                    }
                    return;
                }
                let mut column = at % inner;
                while at < end {
                    // The rest of one row of `inner` columns, all in the same
                    // outer block.
                    let stop = (at + inner - column).min(end);
                    let base = outer * block + column;
                    for (k, (slot, &row)) in out_chunk[at - start..stop - start]
                        .iter_mut()
                        .zip(&index[at..stop])
                        .enumerate()
                    {
                        slot.write(src[base + row as usize * inner + k]);
                    }
                    at = stop;
                    column = 0;
                    if at % chunk_size == 0 {
                        outer += 1;
                    }
                }
            });
        })
    };
    Ok(Tensor::from_vec(out, shape, tensor.device()))
}

/// How much of a slice's or a gather's output one task moves.
///
/// Pure data movement, so the block wants to be long enough that the task
/// bookkeeping disappears against the copy and short enough that a few
/// thousand of them still fill every core. The same length the other
/// movement kernels use.
const MOVE_CHUNK: usize = 8192;

/// Slicing operation - select a contiguous range of elements
pub fn slice(tensor: &Tensor, dim: isize, start: usize, end: usize, step: usize) -> Result<Tensor> {
    let dim = normalize_dim(dim, tensor.ndim())?;

    let dim_size = tensor.shape().dims()[dim];

    if start > dim_size || end > dim_size {
        return Err(MinitensorError::invalid_operation(format!(
            "Invalid slice range: start={}, end={}, dim_size={}",
            start, end, dim_size
        )));
    }

    // An inverted range selects nothing. Clamping
    // here rather than erroring also keeps the `end - start` below from
    // underflowing `usize`.
    let end = end.max(start);

    if step == 0 {
        return Err(MinitensorError::invalid_operation(
            "Slice step cannot be zero",
        ));
    }

    if !tensor.device().is_cpu() {
        return Err(MinitensorError::invalid_operation(
            "slice currently supports only CPU tensors",
        ));
    }

    // Compute output shape
    let mut output_shape = tensor.shape().dims().to_vec();
    output_shape[dim] = (end - start).div_ceil(step);
    let output_shape_obj = Shape::new(output_shape);

    let dtype = tensor.dtype();
    let device = tensor.device();
    let requires_grad = tensor.requires_grad();

    if output_shape_obj.numel() == 0 {
        return crate::autograd::empty_result_of(tensor, output_shape_obj);
    }

    let dims = tensor.shape().dims();
    let inner: usize = dims[dim + 1..].iter().product();
    let count = output_shape_obj.dims()[dim];
    let outer_stride = dims[dim] * inner;
    // One output block per position in the dimensions ahead of `dim`. Every
    // block is exactly this long because the output has the same leading dims.
    let block = count * inner;

    macro_rules! slice_impl {
        ($ty:ty, $slice:ident, $from_vec:ident) => {{
            let src = tensor.data().$slice().ok_or_else(|| {
                MinitensorError::invalid_operation("Tensor data access failed for slice")
            })?;
            // The chunk is cut wherever the split lands, not on a block
            // boundary: the split *was* one block per task, and a slice along
            // the first axis has exactly one block however large the tensor is,
            // so `narrow` of a four-million-element vector copied 16MB on a
            // single core -- 3.6ms against 1.3 for a plain clone of the same
            // bytes. Both the block and the position within it are recoverable
            // from the output offset, so any cut works.
            let fill = |position: usize, out_chunk: &mut [std::mem::MaybeUninit<$ty>]| {
                let mut written = 0usize;
                while written < out_chunk.len() {
                    let at = position + written;
                    let o = at / block;
                    let within = at % block;
                    let take = (block - within).min(out_chunk.len() - written);
                    if step == 1 {
                        // A unit step selects a run that is contiguous with
                        // everything beneath it, so the whole of what is left
                        // of this block is a single copy. Copying it as `count`
                        // runs of `inner` instead cost an order of magnitude
                        // whenever `inner` was 1 -- which is every slice along
                        // the last dimension, and every slice of a 1-D tensor.
                        let src_start = o * outer_stride + start * inner + within;
                        out_chunk[written..written + take]
                            .write_copy_of_slice(&src[src_start..src_start + take]);
                    } else {
                        // A strided step selects runs of `inner`, and a cut may
                        // land inside one.
                        let mut done = 0usize;
                        while done < take {
                            let offset = within + done;
                            let i = offset / inner;
                            let r = offset % inner;
                            let run = (inner - r).min(take - done);
                            let src_start = o * outer_stride + (start + i * step) * inner + r;
                            out_chunk[written + done..written + done + run]
                                .write_copy_of_slice(&src[src_start..src_start + run]);
                            done += run;
                        }
                    }
                    written += take;
                }
            };
            // SAFETY: the chunks tile the output, and `fill` walks its chunk to
            // the end, writing every element exactly once.
            let out = unsafe {
                build_vec::<$ty, _>(output_shape_obj.numel(), |spare| {
                    let bytes = std::mem::size_of_val(spare);
                    par_out_chunks_sized(spare, MOVE_CHUNK, bytes, &fill);
                })
            };
            TensorData::$from_vec(out, device)
        }};
    }

    let data = match dtype {
        DataType::Float32 => slice_impl!(f32, as_f32_slice, from_vec_f32),
        DataType::Float64 => slice_impl!(f64, as_f64_slice, from_vec_f64),
        DataType::Int32 => slice_impl!(i32, as_i32_slice, from_vec_i32),
        DataType::Int64 => slice_impl!(i64, as_i64_slice, from_vec_i64),
        DataType::Bool => slice_impl!(bool, as_bool_slice, from_vec_bool),
    };

    let output = Tensor::new(
        Arc::new(data),
        output_shape_obj,
        dtype,
        device,
        requires_grad,
    );

    if requires_grad && dtype.is_float() {
        // A slice selects source positions `start, start+step, ...` along `dim`;
        // its backward scatters the gradient back to exactly those positions.
        let indices: Vec<usize> = (0..count).map(|i| start + i * step).collect();
        let grad_fn = Arc::new(IndexSelectBackward {
            input_id: tensor.id(),
            input_shape: tensor.shape().dims().to_vec(),
            dim,
            indices,
        });
        return with_grad_fn(output, grad_fn);
    }

    Ok(output)
}

/// Narrow tensor along a dimension starting at `start` for `length` elements
pub fn narrow(tensor: &Tensor, dim: isize, start: usize, length: usize) -> Result<Tensor> {
    let dim = normalize_dim(dim, tensor.ndim())?;
    let dim_size = tensor.shape().dims()[dim];

    if start > dim_size {
        return Err(MinitensorError::index_error(start as isize, dim, dim_size));
    }
    if start + length > dim_size {
        return Err(MinitensorError::invalid_argument(format!(
            "narrow: start {start} plus length {length} runs past the end of \
             dimension {dim}, which has size {dim_size}"
        )));
    }

    if length == 0 {
        let mut out_shape = tensor.shape().dims().to_vec();
        out_shape[dim] = 0;
        return crate::autograd::empty_result_of(tensor, Shape::new(out_shape));
    }

    slice(tensor, dim as isize, start, start + length, 1)
}

/// Flip tensor elements along specified dimensions.
/// Copy `tensor` with every reversed dimension applied in a single pass.
///
/// `flipped[d]` says whether dimension `d` is reversed. A flip is an index
/// remapping just as a roll is -- output position `i` along a reversed
/// dimension reads input position `size - 1 - i` -- so all of the dimensions
/// resolve while copying once. Reversing them one at a time built a whole
/// intermediate tensor per dimension, since each went through `index_select`:
/// `flip([0, 1])` on a 4096x1024 f32 tensor took 11.70 ms against a plain
/// contiguous copy of the same tensor at 1.39 ms.
///
/// The copy goes a row at a time, a row being the last dimension and therefore
/// contiguous: it is a `memcpy` when that dimension is not reversed and an
/// element-wise reverse when it is, and the leading dimensions cost only the
/// arithmetic that locates the source row.
fn flip_rows(tensor: &Tensor, flipped: &[bool]) -> Result<Tensor> {
    if !tensor.device().is_cpu() {
        return Err(MinitensorError::invalid_operation(
            "flip currently supports only CPU tensors",
        ));
    }

    let dims = tensor.shape().dims();
    let last = dims.len() - 1;
    let row_len = dims[last];
    let dtype = tensor.dtype();
    let device = tensor.device();

    // Strides of the dimensions ahead of the last, counted in rows.
    let mut row_strides = vec![0usize; last];
    let mut acc = 1usize;
    for d in (0..last).rev() {
        row_strides[d] = acc;
        acc *= dims[d];
    }
    let leading_flipped = flipped[..last].iter().any(|&f| f);
    let reverse_row = flipped[last];

    // Output row `r` decodes to leading indices `i_d`; it copies from the row at
    // the same indices with the reversed ones mirrored.
    let source_row = |r: usize| -> usize {
        if !leading_flipped {
            return r;
        }
        let mut source = 0;
        let mut rest = r;
        for d in 0..last {
            let stride = row_strides[d];
            let i = rest / stride;
            rest %= stride;
            source += if flipped[d] { dims[d] - 1 - i } else { i } * stride;
        }
        source
    };

    macro_rules! flip_impl {
        ($ty:ty, $slice:ident, $from_vec:ident) => {{
            let src = tensor.data().$slice().ok_or_else(|| {
                MinitensorError::internal_error("Tensor data access failed for flip")
            })?;
            // Output elements `start..start + piece.len()`, a row segment at a
            // time. A piece may begin or end part way through a row, which is
            // what lets one long row -- every 1-D flip -- split across the
            // pool; cut only between rows, a million-element `flipud` ran on
            // one core.
            let fill = |start: usize, piece: &mut [std::mem::MaybeUninit<$ty>]| {
                let mut done = 0;
                while done < piece.len() {
                    let at = start + done;
                    let (row, column) = (at / row_len, at % row_len);
                    let take = (row_len - column).min(piece.len() - done);
                    let base = source_row(row) * row_len;
                    let dst = &mut piece[done..done + take];
                    if reverse_row {
                        // Output columns `column..column + take` read source
                        // columns `row_len - 1 - column` downwards.
                        let segment = &src[base + row_len - column - take..base + row_len - column];
                        for (slot, value) in dst.iter_mut().zip(segment.iter().rev()) {
                            slot.write(*value);
                        }
                    } else {
                        dst.write_copy_of_slice(&src[base + column..base + column + take]);
                    }
                    done += take;
                }
            };
            // SAFETY: `fill` writes every element of the piece it is given,
            // and the pieces tile the output.
            let out = unsafe {
                build_vec::<$ty, _>(src.len(), |spare| {
                    if spare.len() < PAR_THRESHOLD {
                        fill(0, spare);
                    } else {
                        let piece = (256 << 10) / std::mem::size_of::<$ty>().max(1);
                        crate::parallel::for_each_chunk_mut(spare, piece, &fill);
                    }
                })
            };
            TensorData::$from_vec(out, device)
        }};
    }

    let data = match dtype {
        DataType::Float32 => flip_impl!(f32, as_f32_slice, from_vec_f32),
        DataType::Float64 => flip_impl!(f64, as_f64_slice, from_vec_f64),
        DataType::Int32 => flip_impl!(i32, as_i32_slice, from_vec_i32),
        DataType::Int64 => flip_impl!(i64, as_i64_slice, from_vec_i64),
        DataType::Bool => flip_impl!(bool, as_bool_slice, from_vec_bool),
    };

    Ok(Tensor::new(
        Arc::new(data),
        tensor.shape().clone(),
        dtype,
        device,
        tensor.requires_grad(),
    ))
}

pub fn flip(tensor: &Tensor, dims: &[isize]) -> Result<Tensor> {
    let ndim = tensor.ndim();
    let mut flipped = vec![false; ndim];
    let mut normalized = Vec::with_capacity(dims.len());
    for &d in dims {
        let dim = normalize_dim(d, ndim)?;
        if flipped[dim] {
            return Err(MinitensorError::invalid_operation(
                "dims must be unique".to_string(),
            ));
        }
        flipped[dim] = true;
        normalized.push(d);
    }

    // Nothing to reverse, or nothing to reverse it in.
    if normalized.is_empty() || tensor.numel() == 0 {
        return Ok(tensor.clone());
    }

    // Fill the output directly on a detached view, so the copy leaves no
    // gradient edges of its own; one `FlipBackward` inverts the whole thing.
    let track_grad =
        tensor.requires_grad() && tensor.dtype().is_float() && crate::autograd::is_grad_enabled();
    let base = if track_grad {
        tensor.detach()
    } else {
        tensor.clone()
    };
    let output = flip_rows(&base, &flipped)?;

    if track_grad {
        let mut output = output;
        output.refresh_autograd_metadata();
        let output = output.requires_grad_(true);
        let grad_fn = Arc::new(crate::autograd::FlipBackward {
            input_id: tensor.id(),
            dims: normalized,
        });
        return with_grad_fn(output, grad_fn);
    }

    Ok(output)
}

/// Roll tensor elements along specified dimensions with wrap-around
pub fn roll(tensor: &Tensor, shifts: &[isize], dims: Option<&[isize]>) -> Result<Tensor> {
    // Compute the roll on a detached view so the internal slice/concatenate steps
    // (which flatten to a storage-sharing view in the `dims == None` case) never
    // build gradient edges; a single RollBackward inverts the whole operation.
    let track_grad =
        tensor.requires_grad() && tensor.dtype().is_float() && crate::autograd::is_grad_enabled();
    let base = if track_grad {
        tensor.detach()
    } else {
        tensor.clone()
    };
    let output = roll_forward(&base, shifts, dims)?;

    if track_grad {
        let mut output = output;
        output.refresh_autograd_metadata();
        let output = output.requires_grad_(true);
        let grad_fn = Arc::new(crate::autograd::RollBackward {
            input_id: tensor.id(),
            shifts: shifts.to_vec(),
            dims: dims.map(|d| d.to_vec()),
        });
        return with_grad_fn(output, grad_fn);
    }

    Ok(output)
}

/// Copy `tensor` with every rolled dimension applied in a single pass.
///
/// `shifts[d]` is the shift already reduced into `0..dims[d]`, and the shape is
/// unchanged, so the output buffer can be filled directly. Rolling one
/// dimension at a time meant a whole intermediate tensor per dimension, each
/// built as slice + slice + concatenate -- three allocations and three passes
/// apiece. A roll is only an index remapping, so all of the dimensions can be
/// resolved while copying once.
///
/// The copy goes a row at a time, a row being the last dimension and therefore
/// contiguous: the innermost dimension costs two `memcpy`s per row (one when it
/// is not rolled, since the wrapped part is then empty) and the rest cost only
/// the arithmetic that locates the source row.
fn roll_rows(tensor: &Tensor, shifts: &[usize]) -> Result<Tensor> {
    if !tensor.device().is_cpu() {
        return Err(MinitensorError::invalid_operation(
            "roll currently supports only CPU tensors",
        ));
    }

    let dims = tensor.shape().dims();
    let last = dims.len() - 1;
    let row_len = dims[last];
    let dtype = tensor.dtype();
    let device = tensor.device();

    // Strides of the dimensions ahead of the last, counted in rows.
    let mut row_strides = vec![0usize; last];
    let mut acc = 1usize;
    for d in (0..last).rev() {
        row_strides[d] = acc;
        acc *= dims[d];
    }
    let leading_rolled = shifts[..last].iter().any(|&k| k != 0);

    // Within a row the element at `split` becomes the first. An unrolled last
    // dimension gives `split == row_len`, which makes the wrapped part empty
    // and leaves a single whole-row copy.
    let split = row_len - shifts[last];
    let head = row_len - split;

    // Output row `r` decodes to leading indices `i_d`; it copies from the row
    // at the same indices stepped back by their own shifts.
    let source_row = |r: usize| -> usize {
        if !leading_rolled {
            return r;
        }
        let mut source = 0;
        let mut rest = r;
        for d in 0..last {
            let stride = row_strides[d];
            let i = rest / stride;
            rest %= stride;
            let k = shifts[d];
            source += if i >= k { i - k } else { i + dims[d] - k } * stride;
        }
        source
    };

    macro_rules! roll_impl {
        ($ty:ty, $slice:ident, $from_vec:ident) => {{
            let src = tensor.data().$slice().ok_or_else(|| {
                MinitensorError::invalid_operation("Tensor data access failed for roll")
            })?;
            // Output elements `start..start + piece.len()`, a row segment at a
            // time, cut like `flip_rows`' so one long row still splits. Within
            // a row, output columns below `head` read from `split` on and the
            // rest from the row's start, so a segment is at most two copies.
            let fill = |start: usize, piece: &mut [std::mem::MaybeUninit<$ty>]| {
                let mut done = 0;
                while done < piece.len() {
                    let at = start + done;
                    let (row, mut column) = (at / row_len, at % row_len);
                    let end = done + (row_len - column).min(piece.len() - done);
                    let base = source_row(row) * row_len;
                    while done < end {
                        let (from, run) = if column < head {
                            (base + split + column, (head - column).min(end - done))
                        } else {
                            (base + column - head, end - done)
                        };
                        piece[done..done + run].write_copy_of_slice(&src[from..from + run]);
                        done += run;
                        column += run;
                    }
                }
            };
            // SAFETY: `fill` writes every element of the piece it is given,
            // and the pieces tile the output.
            let out = unsafe {
                build_vec::<$ty, _>(src.len(), |spare| {
                    if spare.len() < PAR_THRESHOLD {
                        fill(0, spare);
                    } else {
                        let piece = (256 << 10) / std::mem::size_of::<$ty>().max(1);
                        crate::parallel::for_each_chunk_mut(spare, piece, &fill);
                    }
                })
            };
            TensorData::$from_vec(out, device)
        }};
    }

    let data = match dtype {
        DataType::Float32 => roll_impl!(f32, as_f32_slice, from_vec_f32),
        DataType::Float64 => roll_impl!(f64, as_f64_slice, from_vec_f64),
        DataType::Int32 => roll_impl!(i32, as_i32_slice, from_vec_i32),
        DataType::Int64 => roll_impl!(i64, as_i64_slice, from_vec_i64),
        DataType::Bool => roll_impl!(bool, as_bool_slice, from_vec_bool),
    };

    Ok(Tensor::new(
        Arc::new(data),
        tensor.shape().clone(),
        dtype,
        device,
        tensor.requires_grad(),
    ))
}

fn roll_forward(tensor: &Tensor, shifts: &[isize], dims: Option<&[isize]>) -> Result<Tensor> {
    if let Some(dims) = dims {
        if shifts.len() != dims.len() {
            return Err(MinitensorError::invalid_operation(
                "shifts and dims must have the same length".to_string(),
            ));
        }

        // Reduce every shift into its own dimension first, so that one pass can
        // apply all of them. Repeating a dimension accumulates, which is what
        // rolling it twice in succession did.
        let mut by_dim = vec![0usize; tensor.ndim()];
        let mut any = false;
        for (&shift, &dim) in shifts.iter().zip(dims.iter()) {
            let dim = normalize_dim(dim, tensor.ndim())?;
            let size = tensor.shape().dims()[dim] as isize;
            if size == 0 {
                continue;
            }
            let k = (((shift % size) + size) % size) as usize;
            by_dim[dim] = (by_dim[dim] + k) % size as usize;
            any |= by_dim[dim] != 0;
        }

        // Nothing to move: no shift survived reduction, or there is no data to
        // move in the first place.
        if !any || tensor.numel() == 0 {
            return Ok(tensor.clone());
        }
        roll_rows(tensor, &by_dim)
    } else {
        if shifts.len() != 1 {
            return Err(MinitensorError::invalid_operation(
                "shifts must contain a single value when dims is None".to_string(),
            ));
        }
        let shift = shifts[0];
        let flat = tensor.flatten_all()?;
        let size = flat.shape().dims()[0] as isize;
        if size == 0 {
            return flat.reshape(tensor.shape().clone());
        }
        let k = ((shift % size) + size) % size;
        if k == 0 {
            return flat.reshape(tensor.shape().clone());
        }
        // A flat roll is a roll of the one dimension the buffer already has.
        roll_rows(&flat, &[k as usize])?.reshape(tensor.shape().clone())
    }
}

/// Specification of repeat counts accepted by [`super::repeat_interleave`].
#[derive(Clone, Copy)]
pub enum RepeatInterleaveSpec<'a> {
    /// A single repeat value applied to every element along ``dim``.
    Scalar(usize),
    /// Explicit repeat counts provided as a slice.
    Slice(&'a [usize]),
    /// Repeat counts provided as a tensor (must contain integer data).
    Tensor(&'a Tensor),
}

fn collect_repeats_from_values<I>(len: usize, values: I) -> Result<Vec<usize>>
where
    I: IntoIterator<Item = i64>,
{
    let mut out = Vec::with_capacity(len);
    for value in values {
        if value < 0 {
            return Err(MinitensorError::invalid_operation(
                "repeat_interleave: repeats must be non-negative".to_string(),
            ));
        }
        out.push(value as usize);
    }
    Ok(out)
}

pub(crate) fn collect_repeats_from_tensor(tensor: &Tensor, dim_size: usize) -> Result<Vec<usize>> {
    if !tensor.device().is_cpu() {
        return Err(MinitensorError::invalid_operation(
            "repeat_interleave: repeats tensor must reside on CPU".to_string(),
        ));
    }

    // One count for the whole axis, as a one-element list of counts is: the
    // binding reads a tensor directly now rather than as a Python sequence,
    // and the two spellings must mean the same thing.
    if tensor.numel() == 1 && dim_size != 1 {
        let single = collect_repeats_from_tensor(tensor, 1)?;
        return Ok(vec![single[0]; dim_size]);
    }
    if tensor.numel() != dim_size {
        return Err(MinitensorError::invalid_operation(
            "repeat_interleave: repeats tensor must have the same number of elements as the selected dimension"
                .to_string(),
        ));
    }

    match tensor.dtype() {
        DataType::Bool => {
            let slice = tensor.data().as_bool_slice().ok_or_else(|| {
                MinitensorError::invalid_operation(
                    "repeat_interleave: repeats tensor must be contiguous".to_string(),
                )
            })?;
            Ok(slice.iter().map(|&value| usize::from(value)).collect())
        }
        DataType::Int32 => {
            let slice = tensor.data().as_i32_slice().ok_or_else(|| {
                MinitensorError::invalid_operation(
                    "repeat_interleave: repeats tensor must be contiguous".to_string(),
                )
            })?;
            collect_repeats_from_values(slice.len(), slice.iter().map(|&value| value as i64))
        }
        DataType::Int64 => {
            let slice = tensor.data().as_i64_slice().ok_or_else(|| {
                MinitensorError::invalid_operation(
                    "repeat_interleave: repeats tensor must be contiguous".to_string(),
                )
            })?;
            collect_repeats_from_values(slice.len(), slice.iter().copied())
        }
        other => Err(MinitensorError::type_mismatch(
            "integral tensor",
            format!("{:?}", other),
        )),
    }
}

#[cfg(test)]
mod reshape_tests {
    use super::*;

    #[test]
    fn reshape_with_inference_rejects_overflowing_known_product() {
        let tensor = Tensor::zeros(Shape::new(vec![1]), DataType::Float32, Device::cpu(), false);

        let result = reshape_with_inference(&tensor, vec![isize::MAX, isize::MAX, -1]);

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("reshape dimensions exceed supported size")
        );
    }

    #[test]
    fn reshape_with_inference_rejects_multiple_inferred_dimensions() {
        let tensor = Tensor::zeros(Shape::new(vec![4]), DataType::Float32, Device::cpu(), false);

        let result = reshape_with_inference(&tensor, vec![-1, -1]);

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("can only specify one -1 dimension in reshape")
        );
    }

    #[test]
    fn reshape_with_inference_rejects_invalid_negative_dimension() {
        let tensor = Tensor::zeros(Shape::new(vec![1]), DataType::Float32, Device::cpu(), false);

        let result = reshape_with_inference(&tensor, vec![-2, 1]);

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("must be non-negative, or -1")
        );
    }

    #[test]
    fn reshape_with_inference_rejects_overflowing_shape_without_inference() {
        let tensor = Tensor::zeros(Shape::new(vec![1]), DataType::Float32, Device::cpu(), false);

        let result = reshape_with_inference(&tensor, vec![isize::MAX, isize::MAX]);

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("reshape dimensions exceed supported size")
        );
    }

    #[test]
    fn reshape_with_inference_rejects_zero_dimension_with_inference() {
        let tensor = Tensor::zeros(Shape::new(vec![0]), DataType::Float32, Device::cpu(), false);

        let result = reshape_with_inference(&tensor, vec![-1, 0]);

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("cannot reshape tensor with -1 and 0 dimensions")
        );
    }

    #[test]
    fn reshape_with_inference_no_inference_shape_mismatch() {
        let tensor = Tensor::zeros(Shape::new(vec![5]), DataType::Float32, Device::cpu(), false);

        let result = reshape_with_inference(&tensor, vec![2, 2]);

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Shape mismatch"));
    }

    #[test]
    fn reshape_with_inference_no_inference_shape_match() {
        let tensor = Tensor::zeros(Shape::new(vec![6]), DataType::Float32, Device::cpu(), false);

        let result = reshape_with_inference(&tensor, vec![2, 3]);

        assert!(result.is_ok());
        assert_eq!(
            result.expect("reshape should succeed").shape().dims(),
            &[2, 3]
        );
    }

    #[test]
    fn reshape_with_inference_infers_single_negative_dimension() {
        let tensor = Tensor::zeros(
            Shape::new(vec![12]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let reshaped = reshape_with_inference(&tensor, vec![3, -1]).expect("reshape should work");

        assert_eq!(reshaped.shape().dims(), &[3, 4]);
    }

    #[test]
    fn slice_treats_an_inverted_range_as_empty() {
        // `end < start` selects nothing. It cannot
        // simply fall through to the size computation either: `end - start` is
        // `usize` arithmetic, so an unclamped inverted range would underflow
        // rather than produce a small result.
        let tensor = Tensor::zeros(
            Shape::new(vec![4, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        for (start, end) in [(3usize, 1usize), (2, 0), (4, 0), (1, 1)] {
            let sliced = slice(&tensor, 0, start, end, 1)
                .unwrap_or_else(|err| panic!("slice({start}, {end}) failed: {err}"));
            assert_eq!(sliced.shape().dims(), &[0, 3], "slice({start}, {end})");
            assert_eq!(sliced.numel(), 0);
        }

        // Bounds that exceed the dimension are still rejected.
        assert!(slice(&tensor, 0, 0, 5, 1).is_err());
        assert!(slice(&tensor, 0, 5, 5, 1).is_err());
    }
}

#[cfg(test)]
mod uninit_fill_tests {
    use super::*;
    use crate::device::Device;

    /// A value that never appears in any test input, so a slot the kernel
    /// failed to write would have to come back as something else.
    const SENTINEL: i64 = i64::MIN;

    fn t(data: Vec<i64>, shape: Vec<usize>) -> Tensor {
        let shape = Shape::new(shape);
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

    fn out(t: &Tensor) -> Vec<i64> {
        t.data().as_i64_slice().unwrap().to_vec()
    }

    /// Every kernel here writes into raw, uninitialized capacity, so "did it
    /// write all of it" is a soundness question and not only a correctness one.
    /// A slot left untouched holds whatever the allocator last had there.
    ///
    /// These inputs are all distinct positive integers, so any output element
    /// that is not one of them -- zero included -- is a slot that was missed.
    /// The awkward shapes are the point: an odd `inner`, a `dim_size` that does
    /// not divide the output, and a stepped slice whose runs do not tile a
    /// chunk.
    #[test]
    fn every_movement_kernel_fills_its_whole_output() {
        let shapes: &[Vec<usize>] = &[
            vec![7],
            vec![3, 5],
            vec![2, 3, 5],
            vec![5, 1, 3],
            vec![1, 7],
        ];
        for shape in shapes {
            let n: usize = shape.iter().product();
            let src = t((1..=n as i64).collect(), shape.clone());
            let ndim = shape.len();

            let check = |label: &str, produced: &Tensor| {
                for (i, &v) in out(produced).iter().enumerate() {
                    assert!(
                        v >= 1 && v <= n as i64,
                        "{label} {shape:?}: element {i} is {v}, which is not one of \
                         the {n} inputs -- that slot was never written"
                    );
                }
                assert_ne!(produced.numel(), 0, "{label} {shape:?} produced nothing");
            };

            for dim in 0..ndim {
                check("cat", &concatenate(&[&src, &src], dim as isize).unwrap());
                check("flip", &flip(&src, &[dim as isize]).unwrap());
                check("roll", &roll(&src, &[3], Some(&[dim as isize])).unwrap());

                let idx: Vec<i64> = (0..shape[dim] as i64).rev().collect();
                check(
                    "index_select",
                    &index_select(&src, dim as isize, &idx).unwrap(),
                );

                // Unit and non-unit steps take different paths inside `slice`.
                for step in 1..=3usize {
                    check(
                        "slice",
                        &slice(&src, dim as isize, 0, shape[dim], step).unwrap(),
                    );
                }
            }

            let reps: Vec<usize> = (0..ndim).map(|i| i % 2 + 2).collect();
            check("repeat", &repeat(&src, &reps).unwrap());
        }
    }

    /// `SENTINEL` exists to make the intent above explicit even though the
    /// range check is what does the work; this keeps it referenced rather than
    /// leaving a constant nothing reads.
    #[test]
    fn a_value_outside_the_input_range_is_detectable() {
        let one = t(vec![SENTINEL], vec![1]);
        assert_eq!(out(&flip(&one, &[0]).unwrap()), vec![SENTINEL]);
    }
}
