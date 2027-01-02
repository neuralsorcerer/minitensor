// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The gradient an operation owes one of several operands: what its slope makes
//! of the incoming gradient, summed over the positions the operand was read at,
//! each element rounded once and to the operand's own dtype.
//!
//! An operation on a float32 and a float64 answers in float64, and is handed a
//! gradient of that dtype, while the float32 it read takes one of its own. Its
//! elements are gathered in float64 by the kernels a float64 operand's are, and
//! narrowed: the float32 nearest a float64 is the one nearest the exact value
//! behind it, unless that float64 lies halfway between two float32s. Such an
//! element is gathered once more, from its own run of positions and straight to
//! float32.

use super::core::{TensorId, accumulate_grad};
use crate::{
    error::{MinitensorError, Result},
    ops::arithmetic::{
        self,
        exact_sum::{
            Nearest, Summed, divisor_slopes, dot_f32, dot_f64, exact_dot_to, exact_negated_ratio,
            group_dots, modulus_slopes, sum_to, summed_slope, summed_slopes,
        },
    },
    ops::binary::{ChainedPartial, ChainedPartials},
    ops::floats::{float_tensor, nearest_for, with_float_type},
    ops::map::ternary_map,
    ops::reduction,
    ops::util::{decide_halfway, narrowed_values, product_f32},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::sync::Arc;

/// What an operand's gradient gathers from the incoming gradient `g`, at each
/// position the operand was read at.
///
/// The tensors named here broadcast with `g`, and may be of any dtype: they are
/// read exactly, an integer too long for one float as the few that sum to it.
#[derive(Clone, Copy)]
pub(crate) enum Gathered<'a> {
    /// `g` itself, of an operand that is added.
    Term,
    /// `g` times `other`, of an operand that `other` multiplies.
    Factor { other: &'a Tensor },
    /// `g` over `divisor`, of an operand that is divided by it.
    Numerator { divisor: &'a Tensor },
    /// `-g numerator / divisor²`, of the divisor itself, which is given in its
    /// own shape.
    Divisor {
        numerator: &'a Tensor,
        divisor: &'a Tensor,
    },
    /// `g` times the slope of a binary operation at its two operands, in one of
    /// them.
    Slope {
        operands: [&'a Tensor; 2],
        /// Whether that is the second.
        second: bool,
        /// `g` times each slope at one position.
        at: ChainedPartials,
        /// The kernel that sums either over several.
        over: Summed,
    },
}

impl<'a> Gathered<'a> {
    /// The tensors read beside `g`.
    fn others(self) -> [Option<&'a Tensor>; 2] {
        match self {
            Gathered::Term => [None, None],
            Gathered::Factor { other } => [Some(other), None],
            Gathered::Numerator { divisor } => [Some(divisor), None],
            Gathered::Divisor { numerator, divisor } => [Some(numerator), Some(divisor)],
            Gathered::Slope { operands, .. } => operands.map(Some),
        }
    }
}

/// Adds to `gradients` the one of the operand `id` of `shape`; see
/// [`operand_gradient`].
pub(crate) fn gather_into(
    gradients: &mut FxHashMap<TensorId, Tensor>,
    id: TensorId,
    shape: &Shape,
    grad_output: &Tensor,
    gathered: Gathered<'_>,
) -> Result<()> {
    let grad = operand_gradient(id, shape, grad_output, gathered)?;
    accumulate_grad(gradients, id, grad)
}

/// The gradients of products of two `operands`, or of sums of them, for those
/// `wanted`: each is the other operand times `grad_output`, which is of a shape
/// that broadcasts along an axis summed over, and for an operand that was itself
/// broadcast the sum of that over the positions it was read at.
pub(crate) fn product_gradients(
    grad_output: &Tensor,
    operands: [&Tensor; 2],
    ids: [TensorId; 2],
    wanted: [bool; 2],
) -> Result<FxHashMap<TensorId, Tensor>> {
    let mut gradients = FxHashMap::default();
    gradients.reserve(2);
    for side in 0..2 {
        if wanted[side] {
            let (shape, other) = (operands[side].shape(), operands[1 - side]);
            let gathered = Gathered::Factor { other };
            gather_into(&mut gradients, ids[side], shape, grad_output, gathered)?;
        }
    }
    Ok(gradients)
}

/// The gradient of the operand `id` of `shape`, in its own dtype: what
/// `gathered` names, summed over the positions the operand was read at, each
/// element rounded once.
pub(crate) fn operand_gradient(
    id: TensorId,
    shape: &Shape,
    grad_output: &Tensor,
    gathered: Gathered<'_>,
) -> Result<Tensor> {
    let dtype = id.dtype();
    let mut positions = grad_output.shape().clone();
    let mut width = grad_output.dtype();
    for other in gathered.others().into_iter().flatten() {
        if *other.shape() != positions {
            positions = positions.broadcast_with(other.shape())?;
        }
        if other.dtype() == DataType::Float64 {
            width = DataType::Float64;
        }
    }
    if dtype == DataType::Float64 {
        width = dtype;
    }
    // Every float there is here, `width` holds.
    let gathering = Gathering {
        grad: grad_output.astype(width)?.contiguous()?,
        gathered,
        positions,
        shape,
    };
    let values = gathering.values()?;
    // The incoming gradient as it is has not been rounded yet.
    if width == dtype || (matches!(gathered, Gathered::Term) && gathering.once()) {
        return values.astype(dtype);
    }
    let wide = values.values::<f64>()?;
    let (mut narrow, halfway) = narrowed_values(wide);
    if halfway {
        gathering.decide(&mut narrow, wide)?;
    }
    Ok(Tensor::from_vec(narrow, shape.clone(), values.device()))
}

/// One operand's gradient, being gathered.
struct Gathering<'a> {
    /// The incoming gradient, in a dtype that holds every float read here.
    grad: Tensor,
    gathered: Gathered<'a>,
    /// The shape of the positions read, which all broadcast to.
    positions: Shape,
    /// The operand's own.
    shape: &'a Shape,
}

impl Gathering<'_> {
    /// Whether each element of the operand was read at one position.
    fn once(&self) -> bool {
        self.positions == *self.shape
    }

    /// The gradient, each element the value of the incoming one's dtype nearest
    /// the exact one.
    fn values(&self) -> Result<Tensor> {
        let (grad, shape, once) = (&self.grad, self.shape, self.once());
        let (dtype, device) = (grad.dtype(), grad.device());
        match self.gathered {
            Gathered::Term => reduce_gradient_for_broadcasting(grad, shape),
            // Read once, each element is what one operation gives, a zero with
            // the sign it takes there.
            Gathered::Factor { other } if once => arithmetic::mul(grad, other),
            Gathered::Numerator { divisor } if once => arithmetic::div(grad, divisor),
            Gathered::Slope {
                operands,
                at,
                second,
                ..
            } if once => chained_slopes(grad, operands, at[usize::from(second)]),
            Gathered::Factor { other } => {
                let Products { grad, other, run } = self.products(other)?;
                let runs = (run, shape.numel());
                let shape = shape.clone();
                Ok(if dtype == DataType::Float32 {
                    let dots = group_dots((grad.values()?, other.values()?), runs, dot_f32);
                    Tensor::from_vec(dots, shape, device)
                } else {
                    let dots = group_dots((grad.values()?, other.values()?), runs, dot_f64);
                    Tensor::from_vec(dots, shape, device)
                })
            }
            Gathered::Divisor { numerator, divisor } => {
                let Products { grad, other, run } = self.products(numerator)?;
                let divisor = divisor.astype(dtype)?.contiguous()?;
                with_float_type!(dtype, T => {
                    let products = (grad.values::<T>()?, other.values::<T>()?);
                    let slopes = divisor_slopes(products, (divisor.values()?, None), run);
                    Ok(Tensor::from_vec(slopes, shape.clone(), device))
                })
            }
            Gathered::Numerator { divisor } => self.quotients(divisor)?.summed(shape, dtype),
            Gathered::Slope {
                operands,
                over,
                second,
                ..
            } => self.slopes(operands, (over, second))?.summed(shape, dtype),
        }
    }

    /// Puts into `narrow`, the float32s nearest the float64s [`Self::values`]
    /// gives as `wide`, the one nearest the exact element at each place where
    /// `wide` lies halfway between two.
    fn decide(&self, narrow: &mut [f32], wide: &[f64]) -> Result<()> {
        match self.gathered {
            Gathered::Term => {
                let layout = Layout::new(self.positions.dims(), self.shape)?;
                let grad = layout.lay(&self.grad)?;
                let g = grad.values::<f64>()?;
                decide_halfway(narrow, wide, &|place| sum_to(&g[span(place, layout.run)]));
            }
            Gathered::Factor { other } => {
                let Products { grad, other, run } = self.products(other)?;
                let (g, x) = (grad.values::<f64>()?, other.values::<f64>()?);
                decide_halfway(narrow, wide, &|place| match run {
                    1 => product_f32(g[place], x[place]),
                    _ => {
                        let at = span(place, run);
                        exact_dot_to(g[at.clone()].iter().copied().zip(x[at].iter().copied()))
                    }
                });
            }
            Gathered::Divisor { numerator, divisor } => {
                let Products { grad, other, run } = self.products(numerator)?;
                let divisor = divisor.astype(DataType::Float64)?.contiguous()?;
                let (g, x) = (grad.values::<f64>()?, other.values::<f64>()?);
                let y = divisor.values::<f64>()?;
                decide_halfway(narrow, wide, &|place| {
                    let (at, y) = (span(place, run), y[place]);
                    exact_negated_ratio(&g[at.clone()], &x[at], (y, y))
                });
            }
            Gathered::Numerator { divisor } => self.quotients(divisor)?.decide(narrow, wide)?,
            Gathered::Slope {
                operands,
                over,
                second,
                ..
            } => (self.slopes(operands, (over, second))?).decide(narrow, wide)?,
        }
        Ok(())
    }

    /// The incoming gradient and `other` laid out for the sums of their
    /// products.
    fn products(&self, other: &Tensor) -> Result<Products> {
        let mut dims = self.positions.dims().to_vec();
        let (other, parts) = exact_parts(other, self.grad.dtype(), dims.len())?;
        // The floats an integer is the sum of stand on an axis of their own,
        // which each element sums over as well.
        if parts > 1 {
            dims.insert(0, parts);
        }
        let layout = Layout::new(&dims, self.shape)?;
        Ok(Products {
            grad: layout.lay(&self.grad)?,
            other: layout.lay(&other)?,
            run: layout.run,
        })
    }

    /// The incoming gradient and `operands` laid out for the sums `how` takes.
    fn slopes(&self, [first, second]: [&Tensor; 2], how: (Summed, bool)) -> Result<SlopeTerms> {
        let layout = Layout::new(self.positions.dims(), self.shape)?;
        let doubles = |tensor: &Tensor| layout.lay(tensor)?.astype(DataType::Float64);
        Ok(SlopeTerms {
            grad: doubles(&self.grad)?,
            operands: [(doubles(first)?, 0), (doubles(second)?, 0)],
            how,
            run: layout.run,
        })
    }

    /// The incoming gradient and `divisor` laid out for the sums of their
    /// quotients.
    ///
    /// A divisor too long for one float64 is its float64s and, after them, what
    /// those lack: the second operand and the first. One that is not is both.
    fn quotients(&self, divisor: &Tensor) -> Result<SlopeTerms> {
        let layout = Layout::new(self.positions.dims(), self.shape)?;
        let grad = layout.lay(&self.grad)?.astype(DataType::Float64)?;
        let (parts, count) = exact_parts(&layout.lay(divisor)?, DataType::Float64, 0)?;
        let lacking = (count - 1) * grad.numel();
        Ok(SlopeTerms {
            grad,
            operands: [(parts.clone(), lacking), (parts, 0)],
            how: (Summed::Quotient(count > 1), false),
            run: layout.run,
        })
    }
}

/// The incoming gradient and what it is multiplied by, laid out: each element
/// of the operand takes the next `run` products.
struct Products {
    grad: Tensor,
    other: Tensor,
    run: usize,
}

/// The incoming gradients and the two operands beside them.
type Terms<'a> = (&'a [f64], (&'a [f64], &'a [f64]));

/// The float64s that sums of slopes are taken of, laid out: each element of
/// the operand takes the next `run` terms, as `how` forms them.
struct SlopeTerms {
    grad: Tensor,
    /// Each operand, and where among its values the ones beside `grad` begin.
    operands: [(Tensor, usize); 2],
    /// The kernel, and whether the slope is the one in the second operand.
    how: (Summed, bool),
    run: usize,
}

impl SlopeTerms {
    /// The incoming gradient, and the two operands beside it.
    fn read(&self) -> Result<Terms<'_>> {
        let grad: &[f64] = self.grad.values()?;
        let [(first, from), (second, start)] = &self.operands;
        let (first, second): (&[f64], &[f64]) = (first.values()?, second.values()?);
        let count = grad.len();
        Ok((grad, (&first[*from..][..count], &second[*start..][..count])))
    }

    /// The sums, each the value of `dtype` nearest the exact one.
    fn summed(&self, shape: &Shape, dtype: DataType) -> Result<Tensor> {
        let (g, (a, b)) = self.read()?;
        let runs = (self.run, shape.numel());
        let sums = summed_slopes((g, a, b), runs, self.how, nearest_for(dtype));
        float_tensor(sums, shape.clone(), (dtype, self.grad.device()))
    }

    /// See [`Gathering::decide`].
    fn decide(&self, narrow: &mut [f32], wide: &[f64]) -> Result<()> {
        let (g, (a, b)) = self.read()?;
        let nearest = Nearest::of::<f32>();
        decide_halfway(narrow, wide, &|place| {
            let at = span(place, self.run);
            let operands = (&a[at.clone()], &b[at.clone()]);
            summed_slope(&g[at], operands, self.how, nearest) as f32
        });
        Ok(())
    }
}

/// The places the element `place` takes of runs of `run`.
fn span(place: usize, run: usize) -> std::ops::Range<usize> {
    place * run..(place + 1) * run
}

/// Positions in the order an operand's elements take them: the axes it keeps
/// first, as they come, and those it was broadcast over last.
struct Layout {
    dims: Vec<isize>,
    /// The axes in that order, where it is another than their own.
    order: Option<Vec<isize>>,
    /// The positions each element was read at, one after the other.
    run: usize,
}

impl Layout {
    /// Of positions of `dims`, for an operand of `shape`.
    fn new(dims: &[usize], shape: &Shape) -> Result<Self> {
        let own = shape.dims();
        let Some(extra) = dims.len().checked_sub(own.len()) else {
            return Err(MinitensorError::internal_error(format!(
                "an operand of shape {own:?} read at positions of shape {dims:?}"
            )));
        };
        let (over, kept): (Vec<usize>, Vec<usize>) = (0..dims.len())
            .partition(|&axis| axis < extra || (own[axis - extra] == 1 && dims[axis] != 1));
        let run = over.iter().map(|&axis| dims[axis]).product();
        let order: Vec<isize> = (kept.into_iter().chain(over))
            .map(|axis| axis as isize)
            .collect();
        Ok(Self {
            dims: dims.iter().map(|&dim| dim as isize).collect(),
            order: (!order.is_sorted()).then_some(order),
            run,
        })
    }

    /// `tensor`, which broadcasts to the positions, at each of them.
    fn lay(&self, tensor: &Tensor) -> Result<Tensor> {
        let spread = tensor.expand(self.dims.clone())?;
        match &self.order {
            Some(order) => spread.permute(order.clone())?.contiguous(),
            None => spread.contiguous(),
        }
    }
}

/// The gradient in its divisor of `fmod`, or where `floored` of `remainder`:
/// minus the incoming one times the exact whole quotient, summed over the
/// positions the divisor was read at and rounded once, to the divisor's dtype.
pub(crate) fn modulus_gradient(
    grad_output: &Tensor,
    dividend: &Tensor,
    divisor: &Tensor,
    floored: bool,
) -> Result<Tensor> {
    let (shape, dtype) = (divisor.shape(), divisor.dtype());
    let layout = Layout::new(grad_output.shape().dims(), shape)?;
    let grad = layout.lay(grad_output)?.astype(DataType::Float64)?;
    let (dividend, _) = exact_parts(&layout.lay(dividend)?, DataType::Float64, 0)?;
    let divisor = divisor.astype(DataType::Float64)?.contiguous()?;
    let g = grad.values::<f64>()?;
    // The dividends' float64s and, where those do not hold them, what they
    // lack.
    let dividends = dividend.values::<f64>()?.split_at(g.len());
    let run = (layout.run, floored);
    let slopes = modulus_slopes((g, dividends), divisor.values()?, run, nearest_for(dtype));
    float_tensor(slopes, shape.clone(), (dtype, divisor.device()))
}

/// `at(a, b, g)` at each position of `grad`, the operands `a` and `b` read
/// exactly in its dtype.
fn chained_slopes(
    grad: &Tensor,
    [first, second]: [&Tensor; 2],
    (narrow, wide): ChainedPartial,
) -> Result<Tensor> {
    let (shape, dtype, device) = (grad.shape().clone(), grad.dtype(), grad.device());
    let dims: Vec<isize> = shape.dims().iter().map(|&dim| dim as isize).collect();
    let spread =
        |tensor: &Tensor| (tensor.astype(dtype)?.expand(dims.clone())).and_then(|t| t.contiguous());
    let (a, b) = (spread(first)?, spread(second)?);
    Ok(if dtype == DataType::Float32 {
        let slopes = ternary_map(a.values()?, b.values()?, grad.values()?, narrow);
        Tensor::from_vec(slopes, shape, device)
    } else {
        let slopes = ternary_map(a.values()?, b.values()?, grad.values()?, wide);
        Tensor::from_vec(slopes, shape, device)
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::binary_math::POW_SLOPES;
    use crate::{tensor::TensorElement, test_support::tensor_of};

    /// `2^-24`: half the gap between one and the float32 above it.
    const HALF_GAP: f64 = f32::EPSILON as f64 / 2.0;
    /// `2^-27`.
    const NUDGE: f64 = HALF_GAP / 8.0;
    const ABOVE_ONE: f32 = 1.0 + f32::EPSILON;

    fn doubles(values: &[f64], shape: &[usize]) -> Tensor {
        tensor_of(values.to_vec(), shape.to_vec(), false)
    }

    /// The gradient `gathered` makes for an operand of `shape` and of `T`.
    fn gradient<T: TensorElement>(
        grad: &Tensor,
        gathered: Gathered<'_>,
        shape: &[usize],
    ) -> Vec<T> {
        let shape = Shape::new(shape.to_vec());
        let id = TensorId::new(T::DTYPE);
        let grad = operand_gradient(id, &shape, grad, gathered).unwrap();
        assert_eq!((grad.shape(), grad.dtype()), (&shape, T::DTYPE));
        grad.values::<T>().unwrap().to_vec()
    }

    /// `g x²`'s slope in `x`, or in its exponent.
    fn power<'a>(operands: [&'a Tensor; 2], second: bool) -> Gathered<'a> {
        Gathered::Slope {
            operands,
            second,
            at: POW_SLOPES,
            over: Summed::Pow,
        }
    }

    /// Pairs whose product's float64 lies halfway between two float32s, the
    /// product itself beside it, on the side of `1 + 2^-23` each time: above
    /// `1 + 2^-24`, which goes to one, and below `1 + 3 2^-24`, which goes to
    /// `1 + 2^-22`.
    fn beside_halfway() -> [(f64, f64); 2] {
        let below = 1.0 + 3.0 * HALF_GAP;
        let pairs = [
            (1.0 + HALF_GAP + f64::EPSILON, 1.0 - f64::EPSILON / 2.0),
            (below + below * NUDGE, 1.0 - NUDGE),
        ];
        assert_eq!(
            pairs.map(|(g, x)| (g * x) as f32),
            [1.0, ABOVE_ONE + f32::EPSILON]
        );
        pairs
    }

    /// `values` at the first of two positions along `axis`, and zeros at the
    /// other: what an operand read at both gathers as if read at the first.
    fn beside_zeros(values: &[f64], axis: usize) -> Tensor {
        let count = values.len();
        let mut laid = vec![0.0; 2 * count];
        for (index, &value) in values.iter().enumerate() {
            laid[if axis == 0 { index } else { 2 * index }] = value;
        }
        let shape = if axis == 0 { [2, count] } else { [count, 2] };
        doubles(&laid, &shape)
    }

    #[test]
    fn an_element_halfway_between_two_float32s_goes_to_the_exact_values_side() {
        let pairs = beside_halfway();
        let (g, x): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
        let half: Vec<f64> = g.iter().map(|g| g / 2.0).collect();
        let (factor, ones) = (doubles(&x, &[2]), doubles(&[1.0; 2], &[2]));
        let two = doubles(&[2.0], &[]);
        // `(1 + 2^-24) y + 2^-76` over `y`.
        let divisor = doubles(&[1.5 + NUDGE / 2.0 - f64::EPSILON], &[]);
        let dividend = [1.5 + 1.5 * HALF_GAP + NUDGE / 2.0; 2];
        let kinds = [
            (&g[..], Gathered::Factor { other: &factor }, 1.0),
            (
                &g[..],
                Gathered::Divisor {
                    numerator: &factor,
                    divisor: &ones,
                },
                -1.0,
            ),
            (&half[..], power([&factor, &two], false), 1.0),
            (
                &dividend[..],
                Gathered::Numerator { divisor: &divisor },
                1.0,
            ),
        ];
        for (g, gathered, sign) in kinds {
            let expected = vec![sign * ABOVE_ONE; 2];
            let grad = doubles(g, &[2]);
            let once = gradient::<f32>(&grad, gathered, &[2]);
            assert_eq!(once, expected, "read once");
            // The operand's axis last, and first.
            let shared = gradient::<f32>(&beside_zeros(g, 0), gathered, &[2]);
            assert_eq!(shared, expected, "shared by the rows");
        }
        // Read across columns, the operands beside it stand in rows too.
        let (column, ones) = (doubles(&x, &[2, 1]), doubles(&[1.0; 2], &[2, 1]));
        for (g, gathered, sign) in [
            (&g[..], Gathered::Factor { other: &column }, 1.0),
            (
                &g[..],
                Gathered::Divisor {
                    numerator: &column,
                    divisor: &ones,
                },
                -1.0,
            ),
            (&half[..], power([&column, &two], false), 1.0),
            (
                &dividend[..],
                Gathered::Numerator { divisor: &divisor },
                1.0,
            ),
        ] {
            let grad = beside_zeros(g, 1);
            let shared = gradient::<f32>(&grad, gathered, &[2, 1]);
            assert_eq!(shared, vec![sign * ABOVE_ONE; 2], "shared by the columns");
        }
    }

    #[test]
    fn a_sum_halfway_between_two_float32s_is_decided_by_what_float64_leaves_out() {
        let tiny = HALF_GAP.powi(4);
        let rows = [
            [1.0, HALF_GAP, tiny],
            [1.0, HALF_GAP, -tiny],
            [1.0, HALF_GAP, 0.0],
        ];
        let expected = [ABOVE_ONE, 1.0, 1.0];
        let laid = doubles(&rows.concat(), &[3, 3]);
        let across = gradient::<f32>(&laid, Gathered::Term, &[3, 1]);
        assert_eq!(across, expected);
        let turned = laid.permute(vec![1, 0]).unwrap().contiguous().unwrap();
        let down = gradient::<f32>(&turned, Gathered::Term, &[3]);
        assert_eq!(down, expected);
        // The same sums as products with ones, over and under them.
        let ones = doubles(&[1.0; 3], &[3]);
        for gathered in [
            Gathered::Factor { other: &ones },
            Gathered::Numerator { divisor: &ones },
            power([&ones, &ones], false),
        ] {
            let sums = gradient::<f32>(&laid, gathered, &[3, 1]);
            assert_eq!(sums, expected);
        }
        let column = doubles(&[1.0; 3], &[3, 1]);
        let gathered = Gathered::Divisor {
            numerator: &ones,
            divisor: &column,
        };
        let sums = gradient::<f32>(&laid, gathered, &[3, 1]);
        assert_eq!(sums, expected.map(|sum| -sum));
    }

    #[test]
    fn a_float32_operand_takes_the_float64_ones_gradient_in_its_own_dtype() {
        let mut state = 7u64;
        let mut draw = |shape: &[usize]| {
            let values: Vec<f64> = (0..shape.iter().product())
                .map(|index| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
                    // A zero of either sign now and then.
                    match index % 7 {
                        5 => 0.0 * (unit - 0.5),
                        _ => 4.0 * unit - 2.0,
                    }
                })
                .collect();
            doubles(&values, shape)
        };
        // The positions, and the shapes that broadcast to them.
        for (positions, shapes) in [
            (
                vec![4, 3],
                vec![
                    vec![4, 3],
                    vec![3],
                    vec![4, 1],
                    vec![1, 3],
                    vec![],
                    vec![1, 1],
                ],
            ),
            (
                vec![2, 3, 5],
                vec![vec![2, 1, 5], vec![3, 1], vec![1, 3, 1], vec![1]],
            ),
            (vec![0, 3], vec![vec![1, 3], vec![0, 1], vec![]]),
        ] {
            for shape in &shapes {
                for other in &shapes {
                    let together = Shape::new(shape.clone())
                        .broadcast_with(&Shape::new(other.clone()))
                        .unwrap();
                    if together.dims() != positions {
                        continue;
                    }
                    let (grad, operand, beside) = (draw(&positions), draw(shape), draw(other));
                    for gathered in [
                        Gathered::Term,
                        Gathered::Factor { other: &beside },
                        Gathered::Numerator { divisor: &beside },
                        Gathered::Divisor {
                            numerator: &beside,
                            divisor: &operand,
                        },
                        power([&operand, &beside], false),
                        power([&beside, &operand], true),
                    ] {
                        let wide = gradient::<f64>(&grad, gathered, shape);
                        let narrow = gradient::<f32>(&grad, gathered, shape);
                        for (wide, narrow) in wide.into_iter().zip(narrow) {
                            let same = narrow.to_bits() == (wide as f32).to_bits();
                            assert!(
                                same || wide.is_nan() && narrow.is_nan(),
                                "{wide:e} {narrow:e}"
                            );
                        }
                    }
                }
            }
        }
    }
}
