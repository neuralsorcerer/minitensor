// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Affine products, `alpha · (lhs @ rhs) + beta · addend`: what `matmul` gives
//! of floats, every dense layer, `addmm` and `baddbmm`.
//!
//! Each entry is the float nearest its exact value, and so is each element of a
//! gradient, whatever the operands broadcast along: see [`AffineProduct`].

use crate::{
    autograd::{
        Gathered, GradientFunction, TensorId, accumulate_grad, manual_backward_needed,
        operand_gradient, with_grad_fn,
    },
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{add, mul},
        linalg::{Taken, exact_entry_f32, matmul, rounded_products, validate_matmul_shapes},
        provider::Storage,
        shape_ops::reshape,
        util::{create_scalar_tensor, decide_halfway, narrowed_values},
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use smallvec::{SmallVec, smallvec};
use std::{borrow::Cow, sync::Arc};

/// `input @ weight^T + bias`.
///
/// `weight` is `[out_features, in_features]`, the layout every checkpoint of
/// this library already uses. Composing this out of
/// `transpose` and `matmul` therefore copies the whole weight matrix on every
/// forward pass -- and then, because the backward differentiates that
/// transpose, copies it again to get `grad_input` and once more to carry the
/// weight gradient back through it. Four full-size copies of a matrix per layer
/// per training step, none of which move any information.
///
/// A GEMM does not need them. Its operands are addressed by row and column
/// stride, so a `[out, in]` matrix *is* a `[in, out]` one with the strides
/// swapped, and `matrixmultiply` packs its operands either way. So the forward
/// takes the weight transposed by stride, and the gradients are two more
/// products of the same operands:
///
/// ```text
/// out        = input @ weight^T
/// grad_input = grad  @ weight            (no transpose at all)
/// grad_weight = grad^T @ input
/// grad_bias  = grad summed over the batch
/// ```
///
/// The bias is added to each exact dot before the one rounding, in whatever
/// shape it broadcasts to the product from.
pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if input.ndim() < 2 {
        return Err(MinitensorError::invalid_operation(
            "linear expects an input with at least 2 dimensions",
        ));
    }
    if weight.ndim() != 2 {
        return Err(MinitensorError::invalid_operation(
            "linear expects a 2-dimensional weight",
        ));
    }
    if input.dtype() != weight.dtype() {
        return Err(MinitensorError::type_mismatch(
            format!("{:?}", input.dtype()),
            format!("{:?}", weight.dtype()),
        ));
    }
    check_devices(input, weight)?;
    if !input.dtype().is_float() {
        return Err(MinitensorError::invalid_operation(
            "linear only supports floating point tensors",
        ));
    }
    let in_features = input.shape().dims()[input.ndim() - 1];
    let weight_dims = weight.shape().dims();
    if weight_dims[1] != in_features {
        return Err(MinitensorError::shape_mismatch(
            vec![weight_dims[0], in_features],
            weight_dims.to_vec(),
        ));
    }

    // A bias of whole numbers is added as arithmetic adds one.
    let (addend, whole) = match bias {
        Some(bias) if bias.dtype().is_float() => (Some((bias, 1.0)), None),
        other => (None, other),
    };
    let product = AffineProduct {
        factors: [input, weight],
        stored: Storage::Transposed,
        alpha: 1.0,
        addend,
    }
    .evaluate()?;
    match whole {
        Some(bias) => add(&product, bias),
        None => Ok(product),
    }
}

/// `beta · input + alpha · (mat1 @ mat2)`, `input` broadcasting with the product
/// as an operand of `+` does: `addmm` for two matrices, and `baddbmm` for two
/// stacks of them.
///
/// The scales are numbers as arithmetic has them beside a tensor, tensors of no
/// dimensions. Of float operands, the matrices of one width, each entry is the
/// float nearest its exact value at the wider float of the three, where the
/// product, the two scalings and the sum composed rounded at each. Integers, and
/// a scale that asks for a gradient, is not finite, or is a number no float64
/// holds, take that composed form.
pub fn affine_product(
    input: &Tensor,
    mat1: &Tensor,
    mat2: &Tensor,
    beta: &Tensor,
    alpha: &Tensor,
) -> Result<Tensor> {
    check_devices(mat1, mat2)?;
    let (left, right) = (mat1.shape().dims(), mat2.shape().dims());
    let fits = match (left, right) {
        ([_, _], [_, _]) => true,
        ([first, _, _], [second, _, _]) => first == second,
        _ => false,
    };
    if !fits {
        return Err(MinitensorError::shape_mismatch_explained(
            left.to_vec(),
            right.to_vec(),
            format!(
                "an affine product takes two matrices, or two stacks of as many, got shapes \
                 {left:?} and {right:?}"
            ),
        ));
    }
    validate_matmul_shapes(left, right)?;
    let width = [input, mat1, mat2].map(Tensor::dtype);
    if width.iter().all(|dtype| dtype.is_float()) && mat1.dtype() == mat2.dtype() {
        let wide = width.contains(&DataType::Float64);
        if let (Some(beta), Some(alpha)) = (scale_of(beta, wide), scale_of(alpha, wide)) {
            return AffineProduct {
                factors: [mat1, mat2],
                stored: Storage::RowMajor,
                alpha,
                addend: Some((input, beta)),
            }
            .evaluate();
        }
    }
    add(&mul(input, beta)?, &mul(&matmul(mat1, mat2)?, alpha)?)
}

/// The number `scale` is, where a product takes it before its one rounding: a
/// finite one that a float64 holds, asks for no gradient and leaves the result,
/// a float64 where `wide`, its dtype.
fn scale_of(scale: &Tensor, wide: bool) -> Option<f64> {
    if scale.ndim() != 0 || scale.requires_grad() {
        return None;
    }
    let data = scale.data();
    let value = match scale.dtype() {
        DataType::Float32 => f64::from(data.as_f32_slice()?[0]),
        DataType::Float64 if wide => data.as_f64_slice()?[0],
        DataType::Float64 => return None,
        DataType::Int32 => f64::from(data.as_i32_slice()?[0]),
        DataType::Int64 => {
            let whole = data.as_i64_slice()?[0];
            let value = whole as f64;
            (value as i128 == i128::from(whole)).then_some(value)?
        }
        DataType::Bool => f64::from(data.as_bool_slice()?[0]),
    };
    value.is_finite().then_some(value)
}

fn check_devices(first: &Tensor, second: &Tensor) -> Result<()> {
    if first.device() != second.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", first.device()),
            format!("{:?}", second.device()),
        ));
    }
    Ok(())
}

/// `alpha · (lhs @ rhs) + beta · addend` of matrices, or of stacks of them whose
/// batch axes broadcast.
///
/// Every entry is one dot, scaled and added to exactly before it is rounded, in
/// the wider of the factors' dtype and the addend's. A factor shared along an
/// axis takes the gradient of all the positions it was read at in one rounding
/// too: the axis is laid beside the one the product contracts.
pub(crate) struct AffineProduct<'a> {
    /// The factors, of one float dtype and of matrices that fit each other.
    pub(crate) factors: [&'a Tensor; 2],
    /// How the right one is stored: [`Storage::Transposed`] where the tensor is
    /// the factor's transpose, as a dense layer's weight is.
    pub(crate) stored: Storage,
    /// A finite number, and so is the addend's scale.
    pub(crate) alpha: f64,
    /// What is added and its scale: a float of either width, which broadcasts
    /// with the product as an operand of `+` does.
    pub(crate) addend: Option<(&'a Tensor, f64)>,
}

/// A few axes, or the lengths of them.
type Axes = SmallVec<[usize; 6]>;

/// The rows, the length of each dot and the columns of the product of matrices
/// of the dimensions `left` and `right`, the right one stored as `stored` says.
fn matrix_sizes(left: &[usize], right: &[usize], stored: Storage) -> [usize; 3] {
    let columns = match stored {
        Storage::RowMajor => right[right.len() - 1],
        Storage::Transposed => right[right.len() - 2],
    };
    [left[left.len() - 2], left[left.len() - 1], columns]
}

/// Whether `dims` are those of one matrix, alone in its batch.
fn is_one_matrix(dims: &[usize]) -> bool {
    dims[..dims.len() - 2].iter().all(|&length| length == 1)
}

/// The batch axes of two operands of a matrix product, broadcast.
pub(crate) fn batch_shape(left: &[usize], right: &[usize]) -> Result<Shape> {
    let batch = |dims: &[usize]| Shape::new(dims[..dims.len() - 2].to_vec());
    batch(left)
        .broadcast_with(&batch(right))
        .map_err(|_| MinitensorError::shape_mismatch(left.to_vec(), right.to_vec()))
}

/// The matrices of `operand` at each place of `batch`, contiguous: repeated along
/// the axes it is broadcast over, or `operand` itself where there are none.
pub(crate) fn across_batches<'a>(operand: &'a Tensor, batch: &[usize]) -> Result<Cow<'a, Tensor>> {
    let dims = operand.shape().dims();
    let (own, matrix) = dims.split_at(dims.len() - 2);
    if own == batch && operand.is_contiguous() {
        return Ok(Cow::Borrowed(operand));
    }
    let target = [batch, matrix].concat();
    let operand = operand.detach();
    Ok(Cow::Owned(
        if is_one_matrix(dims) && batch.iter().all(|&d| d == 1) {
            operand.contiguous()?.view(Shape::new(target))?
        } else {
            let target = target.into_iter().map(|length| length as isize).collect();
            operand.expand(target)?.contiguous()?
        },
    ))
}

impl AffineProduct<'_> {
    pub(crate) fn evaluate(&self) -> Result<Tensor> {
        let [lhs, rhs] = self.factors;
        let (left, right) = (lhs.shape().dims(), rhs.shape().dims());
        let [m, k, n] = matrix_sizes(left, right, self.stored);
        let mut shape = batch_shape(left, right)?.dims().to_vec();
        shape.extend([m, n]);
        let mut shape = Shape::new(shape);
        let mut width = lhs.dtype();
        if let Some((addend, _)) = self.addend {
            check_devices(lhs, addend)?;
            if addend.dtype() == DataType::Float64 {
                width = DataType::Float64;
            }
            if *addend.shape() != shape {
                shape = shape.broadcast_with_dtype(addend.shape(), width)?;
            }
            if !shape.dims().ends_with(&[m, n]) {
                return self.spread(shape);
            }
        }

        let batch = &shape.dims()[..shape.ndim() - 2];
        let count: usize = batch.iter().product();
        // One matrix on the right multiplies every row of the batch, in one
        // product: packed once, and not repeated for each.
        let one = is_one_matrix(right);
        let (sizes, first_row) = if one {
            ((1, count * m, k, n), 0)
        } else {
            ((count, m, k, n), batch.len())
        };
        let lhs_read = across_batches(lhs, batch)?;
        let rhs_read = across_batches(
            rhs,
            if one {
                &right[..right.len() - 2]
            } else {
                batch
            },
        )?;
        // A factor is held by a wider float as it is.
        let (lhs_read, rhs_read) = (widened(&lhs_read, width)?, widened(&rhs_read, width)?);
        let laid = match self.addend {
            Some((addend, _)) => Some(laid_out(addend, &shape, first_row, width)?),
            None => None,
        };
        let taken = match (&laid, self.addend) {
            (Some((values, steps)), Some((_, beta))) => Some(Taken {
                alpha: self.alpha,
                beta,
                addend: Some((&**values.data(), *steps)),
            }),
            _ => scaled(self.alpha),
        };
        let mut data = TensorData::try_zeros_on_device(shape.numel(), width, lhs.device())?;
        rounded_products(
            sizes,
            (&**lhs_read.data(), Storage::RowMajor),
            (&**rhs_read.data(), self.stored),
            taken,
            &mut data,
        )?;

        let asks = |tensor: &Tensor| manual_backward_needed(&[tensor]);
        let wanted = [asks(lhs), asks(rhs)];
        let addend = self.addend.filter(|(addend, _)| asks(addend));
        let recorded = wanted.contains(&true) || addend.is_some();
        let node = recorded.then(|| {
            let mut input_ids = smallvec![lhs.id(), rhs.id()];
            input_ids.extend(addend.map(|(addend, _)| addend.id()));
            AffineProductBackward {
                factors: [lhs.detach(), rhs.detach()],
                stored: self.stored,
                alpha: self.alpha,
                addend: addend.map(|(addend, beta)| (addend.shape().clone(), beta)),
                shape: shape.clone(),
                wanted,
                input_ids,
            }
        });
        let output = Tensor::new(Arc::new(data), shape, width, lhs.device(), recorded);
        match node {
            Some(node) => with_grad_fn(output, Arc::new(node)),
            None => Ok(output),
        }
    }

    /// [`Self::evaluate`] of a product whose addend has more rows or columns than
    /// it, where it has one: `shape` is the result's. Each of those is a product
    /// of its own then, along an axis of the batch -- one for each row, or one for
    /// each entry.
    fn spread(&self, shape: Shape) -> Result<Tensor> {
        let (left, right) = (
            self.factors[0].shape().dims(),
            self.factors[1].shape().dims(),
        );
        let [_, _, n] = matrix_sizes(left, right, self.stored);
        let by_entry = shape.dims()[shape.ndim() - 1] != n;
        // `ones` axes of one before the last `from_end` of the tensor's own.
        let with_ones = |tensor: &Tensor, from_end: usize, ones: usize| {
            let mut dims = tensor.shape().dims().to_vec();
            let at = dims.len() - from_end;
            dims.splice(at..at, std::iter::repeat_n(1, ones));
            reshape(tensor, Shape::new(dims))
        };
        let (ones, of_lhs, of_addend) = if by_entry { (2, 1, 0) } else { (1, 2, 1) };
        let factors = [
            with_ones(self.factors[0], of_lhs, ones)?,
            with_ones(self.factors[1], 2, ones)?,
        ];
        let addend = match self.addend {
            Some((addend, beta)) => Some((with_ones(addend, of_addend, ones)?, beta)),
            None => None,
        };
        let product = AffineProduct {
            factors: [&factors[0], &factors[1]],
            addend: addend.as_ref().map(|(addend, beta)| (addend, *beta)),
            ..*self
        };
        reshape(&product.evaluate()?, shape)
    }
}

/// What takes each dot times `alpha`, and nothing where that is one.
fn scaled<'a>(alpha: f64) -> Option<Taken<'a>> {
    (alpha != 1.0).then_some(Taken {
        alpha,
        beta: 0.0,
        addend: None,
    })
}

/// `tensor` in `dtype`, which holds its values, detached where that is another.
fn widened<'a>(tensor: &'a Tensor, dtype: DataType) -> Result<Cow<'a, Tensor>> {
    Ok(if tensor.dtype() == dtype {
        Cow::Borrowed(tensor)
    } else {
        Cow::Owned(tensor.detach().astype(dtype)?)
    })
}

/// The values of `addend` in `dtype`, and the steps through them from one product
/// of `shape` to the next, from a row to the next and from a column to the next:
/// the axes of `shape` from `first_row` to the last but one are rows, and those
/// before them products.
fn laid_out(
    addend: &Tensor,
    shape: &Shape,
    first_row: usize,
    dtype: DataType,
) -> Result<(Tensor, [usize; 3])> {
    let steps = |addend: &Tensor| {
        let (own, full) = (addend.shape().dims(), shape.dims());
        let absent = full.len() - own.len();
        let (mut steps, mut passed, mut stride) = ([0; 3], [1; 3], 1);
        for axis in (0..full.len()).rev() {
            let length = if axis < absent { 1 } else { own[axis - absent] };
            if full[axis] != 1 {
                let step = if length == 1 { 0 } else { stride };
                let along = match axis {
                    _ if axis + 1 == full.len() => 2,
                    _ if axis >= first_row => 1,
                    _ => 0,
                };
                if passed[along] == 1 {
                    steps[along] = step;
                } else if step != steps[along] * passed[along] {
                    return None;
                }
                passed[along] *= full[axis];
            }
            stride *= length;
        }
        Some(steps)
    };
    let values = addend.detach().astype(dtype)?.contiguous()?;
    if let Some(steps) = steps(&values) {
        return Ok((values, steps));
    }
    // Rows that do not lie evenly apart are repeated where they are read.
    let target = shape.dims().iter().map(|&length| length as isize).collect();
    let values = values.expand(target)?.contiguous()?;
    let steps = steps(&values).ok_or_else(|| {
        MinitensorError::internal_error("an addend of every position lies evenly")
    })?;
    Ok((values, steps))
}

/// The gradient of an [`AffineProduct`].
struct AffineProductBackward {
    /// The factors as they were given, their batch axes not broadcast.
    factors: [Tensor; 2],
    stored: Storage,
    alpha: f64,
    /// The addend's shape and its scale, where it takes a gradient.
    addend: Option<(Shape, f64)>,
    /// The result's.
    shape: Shape,
    /// Which factors take one.
    wanted: [bool; 2],
    /// The factors', then the addend's where it takes a gradient.
    input_ids: SmallVec<[TensorId; 3]>,
}

impl AffineProductBackward {
    /// The gradient of the left factor, `alpha · g @ rhs^T`, for `side` 0 and of
    /// the right one, `alpha · lhs^T @ g`, for 1 -- or the transpose of that where
    /// the factor is stored so -- as a product that reads the others where they
    /// lie.
    ///
    /// A factor shared along a batch axis was read at each of its places, and its
    /// gradient is the sum over them: the axis moves beside the one the product
    /// contracts, which leaves each element one dot, rounded once.
    fn factor_gradient(&self, grad_output: &Tensor, side: usize) -> Result<Tensor> {
        use Storage::{RowMajor, Transposed};
        let (operand, other) = (&self.factors[side], &self.factors[1 - side]);
        let dims = self.shape.dims();
        let (row, column) = (dims.len() - 2, dims.len() - 1);
        let batch = &dims[..row];
        let lengths = operand.shape().dims();
        let absent = dims.len() - lengths.len();
        let (own, shared): (Axes, Axes) = (0..row).partition(|&axis| {
            batch[axis] == 1 || (axis >= absent && lengths[axis - absent] == batch[axis])
        });
        // One matrix on the right met every row of the batch, in one product.
        let one = side == 0 && is_one_matrix(other.shape().dims());
        let places: Axes = (0..row)
            .map(|axis| match one && own.contains(&axis) {
                true => 1,
                false => batch[axis],
            })
            .collect();

        // The axes laid as the product takes them: a shared one after the rows,
        // beside the columns, or before the rows.
        let after: Axes = (own.iter().copied().chain([row]))
            .chain(shared.iter().copied())
            .chain([column])
            .collect();
        let before: Axes = (own.iter().chain(&shared).copied())
            .chain([row, column])
            .collect();
        let (of_grad, of_other) = match (side, self.stored) {
            (0, RowMajor) => (&after, &after),
            (0, Transposed) => (&after, &before),
            _ => (&before, &before),
        };
        let grad = arranged(grad_output, of_grad)?;
        let other = arranged(across_batches(other, &places)?.as_ref(), of_other)?;
        let other = widened(&other, grad.dtype())?;

        let count = |axes: &[usize]| axes.iter().map(|&axis| batch[axis]).product::<usize>();
        let (own, shared) = (count(&own), count(&shared));
        let [left, right] = &self.factors;
        let [m, k, n] = matrix_sizes(left.shape().dims(), right.shape().dims(), self.stored);
        let (products, rows) = if one { (1, own * m) } else { (own, m) };
        let (g, x) = (&**grad.data(), &**other.data());
        let (sizes, lhs, rhs) = match (side, self.stored) {
            (0, RowMajor) => (
                (products, rows, shared * n, k),
                (g, RowMajor),
                (x, Transposed),
            ),
            (0, Transposed) => (
                (products, rows, shared * n, k),
                (g, RowMajor),
                (x, RowMajor),
            ),
            (_, RowMajor) => ((own, k, shared * m, n), (x, Transposed), (g, RowMajor)),
            (_, Transposed) => ((own, n, shared * m, k), (g, Transposed), (x, RowMajor)),
        };
        let (width, device) = (grad.dtype(), grad.device());
        let mut data = TensorData::zeros_on_device(operand.numel(), width, device);
        rounded_products(sizes, lhs, rhs, scaled(self.alpha), &mut data)?;
        let shape = operand.shape().clone();
        if operand.dtype() == width {
            return Ok(Tensor::new(Arc::new(data), shape, width, device, false));
        }

        // A float32 factor under a float64 result: an element whose float64 lies
        // halfway between two float32s is taken to one of them from its dot.
        let wide = doubles(&data)?;
        let (mut narrow, halfway) = narrowed_values(wide);
        if halfway {
            let (lhs, rhs) = ((doubles(lhs.0)?, lhs.1), (doubles(rhs.0)?, rhs.1));
            decide_halfway(&mut narrow, wide, &|place| {
                exact_entry_f32(sizes, lhs, rhs, self.alpha, place)
            });
        }
        Ok(Tensor::from_vec(narrow, shape, device))
    }
}

/// The float64s `data` holds.
fn doubles(data: &TensorData) -> Result<&[f64]> {
    data.as_f64_slice()
        .ok_or_else(|| MinitensorError::internal_error("a product in float64 holds no float64s"))
}

/// `tensor` with its axes in `order`, contiguous.
fn arranged(tensor: &Tensor, order: &[usize]) -> Result<Tensor> {
    if order.is_sorted() {
        return tensor.contiguous();
    }
    let order = order.iter().map(|&axis| axis as isize).collect();
    tensor.permute(order)?.contiguous()
}

impl GradientFunction for AffineProductBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        // The products read the incoming gradient by the shapes, and it is
        // whatever the node after this one produced, a custom one included.
        if *grad_output.shape() != self.shape {
            return Err(MinitensorError::shape_mismatch(
                self.shape.dims().to_vec(),
                grad_output.shape().dims().to_vec(),
            ));
        }
        let mut gradients = FxHashMap::default();
        for side in 0..2 {
            if self.wanted[side] {
                let grad = self.factor_gradient(grad_output, side)?;
                accumulate_grad(&mut gradients, self.input_ids[side], grad)?;
            }
        }
        if let (Some((shape, beta)), Some(&id)) = (&self.addend, self.input_ids.get(2)) {
            let beta_read = create_scalar_tensor(*beta, DataType::Float64, grad_output.device())?;
            let gathered = match *beta {
                1.0 => Gathered::Term,
                _ => Gathered::Factor(&beta_read),
            };
            let grad = operand_gradient(grad_output, gathered, shape, id.dtype())?;
            accumulate_grad(&mut gradients, id, grad)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ops::arithmetic::exact_sum::exact_terms, test_support::tensor_of};

    /// Values of many sizes, with few enough bits that sums of products of them
    /// often lie halfway between two float32s.
    fn values(seed: u64, count: usize) -> Vec<f64> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..count)
            .map(|_| {
                let (bits, power) = (next() % 4096, next() % 24);
                let value = bits as f64 * 2f64.powi(power as i32 - 24);
                if next() % 2 == 0 { value } else { -value }
            })
            .collect()
    }

    fn of_dtype(values: &[f64], shape: &[usize], dtype: DataType) -> Tensor {
        match dtype {
            DataType::Float32 => {
                let narrow = values.iter().map(|&v| v as f32).collect();
                tensor_of::<f32>(narrow, shape.to_vec(), true)
            }
            _ => tensor_of::<f64>(values.to_vec(), shape.to_vec(), true),
        }
    }

    fn doubles_of(tensor: &Tensor) -> Vec<f64> {
        let wide = tensor.detach().astype(DataType::Float64).unwrap();
        wide.data().as_f64_slice().unwrap().to_vec()
    }

    /// Where the element of an operand of `dims` that position `at` of `shape`
    /// reads lies, among its own; the last axes of both are matched.
    fn place(at: &[usize], dims: &[usize]) -> usize {
        let absent = at.len() - dims.len();
        dims.iter().enumerate().fold(0, |place, (axis, &length)| {
            place * length + if length == 1 { 0 } else { at[axis + absent] }
        })
    }

    fn nearest(terms: &[(f64, f64, f64)], dtype: DataType) -> f64 {
        match dtype {
            DataType::Float32 => f64::from(exact_terms::<f32>(terms, 0.0)),
            _ => exact_terms::<f64>(terms, 0.0),
        }
    }

    /// The exact terms of every entry and of every element of the three gradients,
    /// by the definition: one position of the result after another.
    fn check(
        [left, right, added]: [(&[usize], DataType); 3],
        stored: Storage,
        (alpha, beta): (f64, f64),
        seed: u64,
    ) {
        let drawn = |k: u64, (shape, dtype): (&[usize], DataType)| {
            let values = values(3 * seed + k, shape.iter().product());
            of_dtype(&values, shape, dtype)
        };
        let (lhs, rhs, addend) = (drawn(0, left), drawn(1, right), drawn(2, added));
        let output = AffineProduct {
            factors: [&lhs, &rhs],
            stored,
            alpha,
            addend: Some((&addend, beta)),
        }
        .evaluate()
        .unwrap();
        let shape = output.shape().dims().to_vec();
        let (count, rank) = (output.numel(), shape.len());
        let grad = of_dtype(&values(3 * seed + 7, count), &shape, output.dtype()).detach();
        let (l, r, c, g) = (
            doubles_of(&lhs),
            doubles_of(&rhs),
            doubles_of(&addend),
            doubles_of(&grad),
        );
        let [_, k, _] = matrix_sizes(left.0, right.0, stored);
        let mut of_entries = vec![Vec::new(); count];
        let mut of_lhs = vec![Vec::new(); l.len()];
        let mut of_rhs = vec![Vec::new(); r.len()];
        let mut of_addend = vec![Vec::new(); c.len()];
        for entry in 0..count {
            let mut at = vec![0; rank];
            let mut rest = entry;
            for axis in (0..rank).rev() {
                at[axis] = rest % shape[axis];
                rest /= shape[axis];
            }
            let (i, j) = (at[rank - 2], at[rank - 1]);
            let batch = &at[..rank - 2];
            let c_place = place(&at, added.0);
            of_entries[entry].push((beta, c[c_place], 1.0));
            of_addend[c_place].push((beta, g[entry], 1.0));
            for term in 0..k {
                let l_place = place(&[batch, &[i, term]].concat(), left.0);
                let pair = match stored {
                    Storage::RowMajor => [term, j],
                    Storage::Transposed => [j, term],
                };
                let r_place = place(&[batch, &pair].concat(), right.0);
                of_entries[entry].push((alpha, l[l_place], r[r_place]));
                of_lhs[l_place].push((alpha, g[entry], r[r_place]));
                of_rhs[r_place].push((alpha, g[entry], l[l_place]));
            }
        }
        // The node itself, unless the result is a reshape of a product's: then
        // the whole graph, whose leaves these are.
        crate::autograd::backward(&output, Some(grad)).unwrap();
        let gradient = |tensor: &Tensor| crate::autograd::get_gradient(tensor).unwrap();
        let what = format!("{left:?} {right:?} {added:?} {stored:?} {alpha} {beta}");
        for (name, got, terms) in [
            ("entries", output.detach(), of_entries),
            ("lhs", gradient(&lhs), of_lhs),
            ("rhs", gradient(&rhs), of_rhs),
            ("addend", gradient(&addend), of_addend),
        ] {
            let dtype = got.dtype();
            let want: Vec<f64> = terms.iter().map(|terms| nearest(terms, dtype)).collect();
            assert_eq!(doubles_of(&got), want, "{name} of {what}");
        }
        assert_eq!(gradient(&lhs).dtype(), left.1);
        assert_eq!(gradient(&rhs).dtype(), right.1);
        assert_eq!(gradient(&addend).dtype(), added.1);
    }

    /// Matrices, stacks, and factors and addends that each lack axes the others
    /// have: rows and columns the product has one of included.
    const SHAPES: [[&[usize]; 3]; 17] = [
        [&[2, 3], &[3, 4], &[2, 4]],
        [&[2, 3], &[3, 4], &[4]],
        [&[2, 3], &[3, 4], &[2, 1]],
        [&[2, 3], &[3, 4], &[]],
        [&[5, 2, 3], &[5, 3, 4], &[5, 1, 4]],
        [&[5, 2, 3], &[3, 4], &[5, 2, 4]],
        [&[5, 2, 3], &[3, 4], &[5, 1, 1]],
        [&[2, 3], &[5, 3, 4], &[5, 1, 4]],
        [&[2, 1, 2, 3], &[4, 3, 2], &[4, 1, 2]],
        [&[2, 1, 2, 3], &[1, 3, 2], &[3, 1, 2]],
        [&[2, 3], &[3, 2], &[3, 2, 2]],
        [&[2, 2, 2, 3], &[3, 2], &[2, 1, 2, 1]],
        [&[1, 3], &[3, 2], &[4, 2]],
        [&[2, 1, 3], &[3, 2], &[4, 1]],
        [&[2, 3], &[3, 1], &[5]],
        [&[1, 3], &[3, 1], &[2, 3, 4]],
        [&[2, 2, 3], &[2, 3, 1], &[2, 1, 4]],
    ];

    #[test]
    fn every_entry_and_every_gradient_is_rounded_once_whatever_broadcasts() {
        use DataType::{Float32, Float64};
        for (seed, [left, right, added]) in SHAPES.into_iter().enumerate() {
            let mut turned = right.to_vec();
            let rank = turned.len();
            turned.swap(rank - 2, rank - 1);
            for (of_factors, of_addend) in [
                (Float32, Float32),
                (Float32, Float64),
                (Float64, Float32),
                (Float64, Float64),
            ] {
                for (stored, right) in [
                    (Storage::RowMajor, right),
                    (Storage::Transposed, &turned[..]),
                ] {
                    for (k, scales) in [(1.0, 1.0), (-0.75, 16_777_217.0)].into_iter().enumerate() {
                        let operands =
                            [(left, of_factors), (right, of_factors), (added, of_addend)];
                        check(operands, stored, scales, (4 * seed + k) as u64);
                    }
                }
            }
        }
    }

    /// A float32 factor under a float64 addend: an element of its gradient whose
    /// float64 lies halfway between two float32s goes where its exact value is.
    #[test]
    fn a_narrow_factor_is_decided_from_its_dot_at_a_halfway_point() {
        let (one, tiny) = (1.0 + 2f64.powi(-24), 2f64.powi(-90));
        for (beside, want) in [(tiny, 1.0 + 2f32.powi(-23)), (-tiny, 1.0), (0.0, 1.0)] {
            let lhs = tensor_of(vec![1.0f32], vec![1, 1], true);
            let rhs = tensor_of(vec![1.0f32, 1.0], vec![1, 2], true);
            let addend = tensor_of(vec![0.0f64], vec![1, 1], true);
            let output = AffineProduct {
                factors: [&lhs, &rhs],
                stored: Storage::RowMajor,
                alpha: 1.0,
                addend: Some((&addend, 1.0)),
            }
            .evaluate()
            .unwrap();
            assert_eq!(output.dtype(), DataType::Float64);
            let grad = tensor_of(vec![one, beside], vec![1, 2], false);
            crate::autograd::backward(&output, Some(grad)).unwrap();
            let got = crate::autograd::get_gradient(&lhs).unwrap();
            assert_eq!(got.data().as_f32_slice().unwrap(), &[want], "{beside}");
            crate::autograd::clear_graph().unwrap();
        }
    }

    #[test]
    fn nothing_to_multiply_leaves_the_addend() {
        let empty = |shape: &[usize]| tensor_of::<f32>(Vec::new(), shape.to_vec(), true);
        let addend = tensor_of(vec![1.5f32, -2.0], vec![2], true);
        let output = affine_product(
            &addend,
            &empty(&[3, 0]),
            &empty(&[0, 2]),
            &tensor_of(vec![2i64], vec![], false),
            &tensor_of(vec![0.5f32], vec![], false),
        )
        .unwrap();
        let rows = [3.0, -4.0].repeat(3);
        assert_eq!(output.data().as_f32_slice().unwrap(), &rows[..]);
        let none = matmul(&empty(&[0, 3]), &empty(&[3, 0])).unwrap();
        assert_eq!(none.shape().dims(), &[0, 0]);
    }

    /// The scales the product takes before its rounding, and those it leaves to
    /// the operations it is composed of.
    #[test]
    fn a_scale_is_read_as_arithmetic_reads_it() {
        let whole = |value: i64| tensor_of(vec![value], vec![], false);
        let wide = |value: f64| tensor_of(vec![value], vec![], false);
        assert_eq!(scale_of(&whole(16_777_217), false), Some(16_777_217.0));
        assert_eq!(scale_of(&whole((1 << 53) + 1), true), None);
        assert_eq!(scale_of(&whole(i64::MIN), true), Some(-(2f64.powi(63))));
        assert_eq!(scale_of(&wide(0.1), true), Some(0.1));
        // A float64 tensor makes the result one.
        assert_eq!(scale_of(&wide(0.5), false), None);
        assert_eq!(scale_of(&wide(f64::INFINITY), true), None);
        assert_eq!(scale_of(&tensor_of(vec![0.5f32], vec![], true), true), None);
        assert_eq!(
            scale_of(&tensor_of(vec![0.5f32], vec![1], false), true),
            None
        );
    }
}
