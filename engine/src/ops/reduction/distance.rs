// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Distances between rows, each rounded once, and slices over their norms.
//!
//! A distance was the norm of the difference, and the difference was rounded
//! before the norm saw it: between rows of a hundred normal values, one
//! float64 2-distance in five and nearly half the 1-distances were not the
//! float nearest the exact one. A distance of any order is now the float
//! nearest the exact value of the exact differences, and each entry of its
//! gradient the float nearest its own exact value. The 1- and the 2-distance
//! have a kernel of their own, `arithmetic::exact_sum::distance`; any other
//! order takes the norm's, `order_norm` there, handed each difference as the
//! pair of floats it is rather than rounded.
//!
//! The operands are broadcast where they are read and not before. One that is
//! put to several places moves by the sum of the distances' slopes there, and
//! that sum is what is rounded: of an expanded operand each slope would be, and
//! their float sum again ([`Rows::slope_sums`]).

use super::norm_impl::{NormRows, TASK, norm_slope_tensor};
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, manual_backward_needed, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_sum::{
                self, Against, Crossing, Element, Entries, Nearest, Norm, Output, Spread, cosine,
                count_normalized_slopes, exactly_normalized, extreme_normalized_slopes,
                lp_normalized, lp_normalized_slopes, normalized, normalized_slopes, order_norm,
                order_slope_sums,
            },
            neg,
        },
        floats::{Floats, float_tensor, held, nearest_for},
        map::{PAR_THRESHOLD, par_out_chunks, par_out_chunks_gated},
        norm_order::Order,
    },
    tensor::{DataType, Shape, Strides, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Pairs of rows named at a time.
const RUN: usize = 256;

/// The places of a few axes, the last of them fastest, and beside each place
/// where two layouts stand, each moving by a step of its own along each axis.
struct Walk {
    axes: Vec<(usize, [usize; 2])>,
}

impl Walk {
    /// Over axes of these extents and steps, any that one step takes both
    /// layouts through made one.
    fn over(axes: impl Iterator<Item = (usize, [usize; 2])>) -> Self {
        let mut joined: Vec<(usize, [usize; 2])> = Vec::new();
        for (extent, steps) in axes.filter(|&(extent, _)| extent != 1) {
            match joined.last_mut() {
                Some((outer, last)) if *last == steps.map(|step| step * extent) => {
                    *outer *= extent;
                    *last = steps;
                }
                _ => joined.push((extent, steps)),
            }
        }
        Self { axes: joined }
    }

    /// Of an operand of extents `own` broadcast to `full`, which `steps` move
    /// along: the walk over the axes that are its own, and the one over those
    /// it is broadcast along.
    fn split(own: &[usize], full: &[usize], steps: [&[usize]; 2]) -> [Self; 2] {
        [false, true].map(|across| {
            let axes = (0..full.len()).filter(|&axis| (own[axis] != full[axis]) == across);
            Self::over(axes.map(|axis| (full[axis], steps.map(|steps| steps[axis]))))
        })
    }

    fn len(&self) -> usize {
        self.axes.iter().map(|&(extent, _)| extent).product()
    }

    /// Where the layouts stand at the place `index`.
    fn at(&self, mut index: usize) -> [usize; 2] {
        let mut stands = [0; 2];
        for &(extent, steps) in self.axes.iter().rev() {
            let along = index % extent;
            index /= extent;
            for (stand, step) in stands.iter_mut().zip(steps) {
                *stand += along * step;
            }
        }
        stands
    }

    /// Where they stand at the place `start` and each one after it.
    fn from(&self, start: usize) -> impl Iterator<Item = [usize; 2]> {
        let (extent, steps) = self.axes.last().copied().unwrap_or((1, [0; 2]));
        let (mut index, mut stands, mut left) = (start, [0; 2], 0);
        std::iter::from_fn(move || {
            if left == 0 {
                stands = self.at(index);
                left = extent - index % extent;
            }
            let found = stands;
            index += 1;
            left -= 1;
            for (stand, step) in stands.iter_mut().zip(steps) {
                *stand += step;
            }
            Some(found)
        })
    }

    /// Where they stand at every place.
    fn all(&self) -> impl Iterator<Item = [usize; 2]> {
        self.from(0).take(self.len())
    }
}

/// Refuses an operand of a distance that holds no floats.
fn check_float(operand: &Tensor) -> Result<()> {
    if operand.dtype().is_float() {
        return Ok(());
    }
    Err(MinitensorError::invalid_operation(format!(
        "a distance is taken between floating point tensors, got {:?}",
        operand.dtype()
    )))
}

/// Two operands broadcast against each other, a row of either being its last
/// few axes: what a distance is taken between.
struct Rows {
    /// The operands, contiguous and of the wider dtype of the two, broadcast
    /// along a row's axes and no others.
    values: [Tensor; 2],
    /// Their own extents, of one rank with ones in front.
    own: [Vec<usize>; 2],
    /// How many rows each moves on by along each axis before a row's.
    steps: [Vec<usize>; 2],
    /// The axes before a row's as they are broadcast, which are the
    /// distances', and a row's.
    lead: Shape,
    row: Shape,
}

impl Rows {
    /// `a` and `b` as rows over their last `row_axes` axes.
    fn of(a: &Tensor, b: &Tensor, row_axes: usize) -> Result<Self> {
        check_float(a)?;
        check_float(b)?;
        if a.device() != b.device() {
            return Err(MinitensorError::device_mismatch(
                format!("{:?}", a.device()),
                format!("{:?}", b.device()),
            ));
        }
        let rank = a.ndim().max(b.ndim());
        let Some(split) = rank.checked_sub(row_axes) else {
            return Err(MinitensorError::dim_out_of_range(
                -(row_axes as isize),
                rank,
            ));
        };
        let dtype = if a.dtype() == b.dtype() {
            a.dtype()
        } else {
            DataType::Float64
        };
        let own = [a, b].map(|operand| {
            let mut extents = vec![1; rank - operand.ndim()];
            extents.extend(operand.shape().dims());
            extents
        });
        // Each part apart, as no tensor of all the axes is ever made; shapes
        // that do not broadcast are named whole.
        let part = |of: fn(&[usize], usize) -> &[usize]| {
            let [a_part, b_part] = [0, 1].map(|which| Shape::new(of(&own[which], split).to_vec()));
            (a_part.broadcast_with_dtype(&b_part, dtype))
                .or_else(|error| a.shape().broadcast_with(b.shape()).and(Err(error)))
        };
        let (lead, row) = (part(|own, at| &own[..at])?, part(|own, at| &own[at..])?);
        let steps = [0, 1].map(|which| {
            let lead = &own[which][..split];
            let strides = Strides::from_shape(&Shape::new(lead.to_vec()));
            (strides.as_slice().iter().zip(lead))
                .map(|(&step, &extent)| if extent == 1 { 0 } else { step })
                .collect()
        });
        let spread = |operand: &Tensor, own: &[usize]| {
            let dims = [&own[..split], row.dims()].concat();
            if row.numel() == 0 {
                let shape = Shape::new(dims);
                return Ok(Tensor::zeros(shape, dtype, operand.device(), false));
            }
            let dims = dims.into_iter().map(|extent| extent as isize).collect();
            let operand = operand.detach().astype(dtype)?;
            operand.expand(dims)?.contiguous()
        };
        Ok(Self {
            values: [spread(a, &own[0])?, spread(b, &own[1])?],
            own,
            steps,
            lead,
            row,
        })
    }

    fn dtype(&self) -> DataType {
        self.values[0].dtype()
    }

    /// The rows of either operand that each distance is between.
    fn pairs(&self) -> Walk {
        let (lead, [a, b]) = (self.lead.dims(), &self.steps);
        let [pairs, _] = Walk::split(lead, lead, [a, b]);
        pairs
    }

    /// The distances of `order`, every difference shifted by `shift`.
    fn distances(&self, order: Order, shift: f64) -> Result<Tensor> {
        let pairs = self.pairs();
        let name = |start: usize, names: &mut [[usize; 2]]| {
            for (name, pair) in names.iter_mut().zip(pairs.from(start)) {
                *name = pair;
            }
        };
        let [a, b] = &self.values;
        measured([a, b], self.row.numel(), (order, shift), &self.lead, &name)
    }

    /// Whether the operand `which` is broadcast along any axis.
    fn broadcasts(&self, which: usize) -> bool {
        self.own[which] != [self.lead.dims(), self.row.dims()].concat()
    }

    /// The slopes of [`Rows::distances`] in the differences at `grad`, laid
    /// out as an operand that is not broadcast and rounded to its dtype: the
    /// gradient in the first operand, and in the second its negative.
    fn slopes(
        &self,
        (order, shift): (Order, f64),
        grad: &Tensor,
        operand: &Tensor,
    ) -> Result<Tensor> {
        let ([a, b], pairs) = (&self.values, self.pairs());
        let rows = NormRows {
            a,
            b: Some(b),
            shift,
            width: self.row.numel(),
            at: &|row| pairs.at(row),
        };
        norm_slope_tensor(
            &rows,
            grad,
            order,
            (operand.shape().clone(), operand.dtype()),
        )
    }

    /// The gradient of [`Rows::distances`] at `grad` in the operand `which`,
    /// broadcast along some axes: each entry the float of its dtype nearest
    /// the exact sum over the places it is put to.
    fn slope_sums(
        &self,
        which: usize,
        (order, shift): (Order, f64),
        grad: &Tensor,
        operand: &Tensor,
    ) -> Result<Tensor> {
        let (lead, row) = (self.lead.dims(), self.row.dims());
        let (own_lead, own_row) = self.own[which].split_at(lead.len());
        let (places, coordinates) = (
            Strides::from_shape(&self.lead),
            Strides::from_shape(&self.row),
        );
        // The other operand's rows and the distances' places, and the
        // coordinates of a row that each float of this one's stands at.
        let steps = [&self.steps[1 - which][..], places.as_slice()];
        let [rows, across] = Walk::split(own_lead, lead, steps);
        let [floats, copies] = Walk::split(own_row, row, [coordinates.as_slice(); 2]);
        let spread = Spread::of(
            (floats.all())
                .flat_map(|[k, _]| copies.all().map(move |[step, _]| k + step))
                .collect(),
            floats.len(),
        );
        let others = |row: usize| {
            let [other, at] = rows.at(row);
            (across.all())
                .map(|[step, place]| Against {
                    row: other + step,
                    place: at + place,
                })
                .collect()
        };
        let crossing = Crossing {
            x: &Floats::of(&self.values[which])?.all(),
            y: &Floats::of(&self.values[1 - which])?.all(),
            rows: rows.len(),
            width: self.row.numel(),
            shift: if which == 0 { shift } else { -shift },
            grad: &Floats::of(grad)?.all(),
            spread: &spread,
            others: &others,
            others_per_row: across.len(),
        };
        let slopes = order_slope_sums(&crossing, order, nearest_for(operand.dtype()));
        let like = (operand.dtype(), operand.device());
        float_tensor(slopes, operand.shape().clone(), like)
    }
}

/// The distance of order `p`, any a norm has, between each pair of rows of
/// float tensors `a` and `b`, every difference shifted by `shift`, which is
/// read as the wider dtype holds it. A row is the last `row_axes` axes, or a
/// single entry for none of them; the operands are broadcast against each
/// other, and the result, of that dtype, has the axes before a row's.
///
/// Each distance is the float nearest its exact value, and so is each entry
/// of the gradient, in its operand's own dtype, over all the places the
/// operand is broadcast to: see [`Rows`]. Rows that coincide add nothing to
/// it. Order zero counts the differences that are not zero, and a count does
/// not move with what it counts: there is no gradient to record.
pub fn distance(a: &Tensor, b: &Tensor, p: f64, shift: f64, row_axes: usize) -> Result<Tensor> {
    let order = Order::of(p)?;
    let rows = Rows::of(a, b, row_axes)?;
    let shift = held(shift, rows.dtype());
    let distances = rows.distances(order, shift)?;
    if order == Order::Count || !manual_backward_needed(&[a, b]) {
        return Ok(distances);
    }
    let backward = DistanceBackward {
        input_ids: [a.id(), b.id()],
        needed: [a.requires_grad(), b.requires_grad()],
        operands: [a.detach(), b.detach()],
        measure: (order, shift),
        row_axes,
    };
    with_grad_fn(distances.requires_grad_(true), Arc::new(backward))
}

/// The gradient of [`distance`].
struct DistanceBackward {
    input_ids: [TensorId; 2],
    needed: [bool; 2],
    operands: [Tensor; 2],
    /// The order and the shift.
    measure: (Order, f64),
    row_axes: usize,
}

impl GradientFunction for DistanceBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let [a, b] = &self.operands;
        let rows = Rows::of(a, b, self.row_axes)?;
        let grad = grad_output.astype(rows.dtype())?.contiguous()?;
        let mut gradients = FxHashMap::default();
        // The slopes in the differences, which both operands may move by.
        let mut slopes: Option<Tensor> = None;
        for (which, operand) in self.operands.iter().enumerate() {
            if !self.needed[which] {
                continue;
            }
            let gradient = if rows.broadcasts(which) {
                rows.slope_sums(which, self.measure, &grad, operand)?
            } else {
                let known = slopes
                    .take()
                    .filter(|known| known.dtype() == operand.dtype());
                let known = match known {
                    Some(known) => known.reshape(operand.shape().clone())?,
                    None => rows.slopes(self.measure, &grad, operand)?,
                };
                slopes = Some(known.clone());
                if which == 0 { known } else { neg(&known)? }
            };
            accumulate_grad(&mut gradients, self.input_ids[which], gradient)?;
        }
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }
}

/// The pairs of `n` rows, each of a row and one after it, ordered by the
/// first of the two and then by the second: a place for each.
#[derive(Clone, Copy)]
struct RowPairs {
    n: usize,
}

impl RowPairs {
    fn count(self) -> usize {
        self.n * self.n.saturating_sub(1) / 2
    }

    /// The rows of the pair at `place`, found from how many come after it:
    /// the last row that is a first has one pair, the one before it two.
    fn at(self, place: usize) -> [usize; 2] {
        let after = self.count() - 1 - place;
        let back = ((8 * after + 1).isqrt() - 1) / 2;
        let along = after - back * (back + 1) / 2;
        [self.n - 2 - back, self.n - 1 - along]
    }

    /// The rows of each pair from `place` on, into `names`.
    fn name(self, place: usize, names: &mut [[usize; 2]]) {
        let mut pair = self.at(place);
        for name in names {
            *name = pair;
            pair[1] += 1;
            if pair[1] == self.n {
                pair = [pair[0] + 1, pair[0] + 2];
            }
        }
    }

    /// The place of the pair that two rows are, in either order.
    fn place(self, one: usize, other: usize) -> usize {
        let (first, second) = (one.min(other), one.max(other));
        first * self.n - first * (first + 1) / 2 + (second - first - 1)
    }
}

/// The distance of order `p`, any a norm has, between each pair of rows of
/// the float matrix `points`, laid out as [`RowPairs`] orders them.
///
/// Each distance is the float nearest its exact value, and so is each entry
/// of the gradient, over all the pairs its row is in; as [`distance`] has it.
pub fn pair_distances(points: &Tensor, p: f64) -> Result<Tensor> {
    let order = Order::of(p)?;
    check_float(points)?;
    let &[n, width] = points.shape().dims() else {
        return Err(MinitensorError::invalid_operation(format!(
            "pair_distances takes a matrix of rows, got {} dimensions",
            points.ndim()
        )));
    };
    let pairs = RowPairs { n };
    let name = |place: usize, names: &mut [[usize; 2]]| pairs.name(place, names);
    let rows = points.detach().contiguous()?;
    let shape = Shape::new(vec![pairs.count()]);
    let distances = measured([&rows, &rows], width, (order, 0.0), &shape, &name)?;
    if order == Order::Count || !manual_backward_needed(&[points]) {
        return Ok(distances);
    }
    let backward = PairDistanceBackward {
        input_id: points.id(),
        points: rows,
        order,
    };
    with_grad_fn(distances.requires_grad_(true), Arc::new(backward))
}

/// The gradient of [`pair_distances`].
struct PairDistanceBackward {
    input_id: TensorId,
    /// The rows, contiguous.
    points: Tensor,
    order: Order,
}

impl GradientFunction for PairDistanceBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let points = &self.points;
        let (dtype, dims) = (points.dtype(), points.shape().dims());
        let (n, width) = (dims[0], dims[1]);
        let grad = grad_output.astype(dtype)?.contiguous()?;
        let values = Floats::of(points)?.all();
        // Every other row, and where its pair with this one stands.
        let pairs = RowPairs { n };
        let others = |row: usize| {
            (0..n)
                .filter(|&other| other != row)
                .map(|other| Against {
                    row: other,
                    place: pairs.place(row, other),
                })
                .collect()
        };
        let crossing = Crossing {
            x: &values,
            y: &values,
            rows: n,
            width,
            shift: 0.0,
            grad: &Floats::of(&grad)?.all(),
            spread: &Spread::whole(width),
            others: &others,
            others_per_row: n.saturating_sub(1),
        };
        let slopes = order_slope_sums(&crossing, self.order, nearest_for(dtype));
        let like = (dtype, points.device());
        let mut gradients = FxHashMap::default();
        gradients.insert(
            self.input_id,
            float_tensor(slopes, points.shape().clone(), like)?,
        );
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

/// Names the rows of two operands that each of a run of distances is between,
/// from the place of the first on.
type Pairing<'a> = dyn Fn(usize, &mut [[usize; 2]]) + Sync + 'a;

/// The distances of `order` between rows `width` long of contiguous `a` and
/// `b`, tensors of one float dtype, every difference shifted by `shift`: laid
/// out as `shape`, each between the rows `pairing` names.
fn measured(
    [a, b]: [&Tensor; 2],
    width: usize,
    (order, shift): (Order, f64),
    shape: &Shape,
    pairing: &Pairing<'_>,
) -> Result<Tensor> {
    let (dtype, device) = (a.dtype(), a.device());
    let layout = (shape.numel(), width);
    let euclidean = match order {
        Order::Taxicab => false,
        Order::Euclidean => true,
        _ => {
            let (x, y, nearest) = (
                Floats::of(a)?.all(),
                Floats::of(b)?.all(),
                nearest_for(dtype),
            );
            let distances = each_pair((&x, &y), layout, pairing, |x, y| {
                order_norm(Entries::between(x, y, shift), order, nearest)
            });
            return float_tensor(distances, shape.clone(), (dtype, device));
        }
    };
    let missing = || MinitensorError::internal_error("a distance operand without its float slice");
    let data = if dtype == DataType::Float32 {
        let (x, y) = (a.data().as_f32_slice(), b.data().as_f32_slice());
        let operands = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
        let distances = each_pair(operands, layout, pairing, |x, y| {
            exact_sum::distance::<f32, f32>(x, y, euclidean, shift)
        });
        TensorData::from_vec_f32(distances, device)
    } else {
        let (x, y) = (a.data().as_f64_slice(), b.data().as_f64_slice());
        let operands = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
        let distances = each_pair(operands, layout, pairing, |x, y| {
            exact_sum::distance::<f64, f64>(x, y, euclidean, shift)
        });
        TensorData::from_vec_f64(distances, device)
    };
    Ok(Tensor::new(
        Arc::new(data),
        shape.clone(),
        dtype,
        device,
        false,
    ))
}

/// `count` values, each what `between` makes of the rows `width` long of `a`
/// and `b` that `pairing` names.
fn each_pair<T: Sync, U: Clone + Default + Send>(
    (a, b): (&[T], &[T]),
    (count, width): (usize, usize),
    pairing: &Pairing<'_>,
    between: impl Fn(&[T], &[T]) -> U + Sync,
) -> Vec<U> {
    let mut out = vec![U::default(); count];
    let per_task = (TASK / width.max(1)).max(1);
    par_out_chunks(&mut out, per_task, &|start, block| {
        let mut names = [[0; 2]; RUN];
        for (run, slots) in block.chunks_mut(RUN).enumerate() {
            let names = &mut names[..slots.len()];
            pairing(start + run * RUN, names);
            for (slot, &mut [i, j]) in slots.iter_mut().zip(names) {
                *slot = between(&a[i * width..][..width], &b[j * width..][..width]);
            }
        }
    });
    out
}

/// Each slice of float `tensor` along `dim` over the greater of its
/// `p`-norm, for an order `p` above zero, zero, or an infinity of either
/// sign, and `eps` -- `eps` as the dtype holds it -- each element the float
/// nearest the exact quotient; or with `capped`, each slice whose norm
/// exceeds `eps`, which is not negative, times `eps` over its norm, and any
/// other as it is. See `arithmetic::exact_sum::normalized` for the 1- and
/// the 2-norm, `exactly_normalized` for zero and the infinities -- the count
/// of entries that are not zero, the largest and the least magnitude -- and
/// `lp_normalized` for any other. With it, whether each slice was taken over
/// its norm, `tensor`'s shape with one place along `dim`. No gradient:
/// `normalize` and `renorm` give it.
pub fn normalized_slices(
    tensor: &Tensor,
    p: f64,
    dim: usize,
    eps: f64,
    capped: bool,
) -> Result<(Tensor, Tensor)> {
    let order = Order::of(p)?;
    if dim >= tensor.ndim() || (capped && (eps.is_nan() || eps < 0.0)) {
        return Err(MinitensorError::invalid_operation(format!(
            "normalized_slices takes one of the {} axes, and a cap that is a number not below \
             zero; got axis {dim} and {eps}",
            tensor.ndim()
        )));
    }
    let tensor = tensor.contiguous()?;
    let dims = tensor.shape().dims();
    let (len, inner) = (dims[dim], dims[dim + 1..].iter().product::<usize>());
    let missing = || MinitensorError::internal_error("normalized_slices: a float slice");
    let mut data =
        TensorData::uninitialized_on_device(tensor.numel(), tensor.dtype(), tensor.device());
    // One flag a slice, empty slices included.
    let mut kept = dims.to_vec();
    kept[dim] = 1;
    let mut over = vec![false; kept.iter().product()];
    let setting = (len, inner, order, eps, capped);
    match tensor.dtype() {
        DataType::Float32 => {
            let values = tensor.data().as_f32_slice().ok_or_else(missing)?;
            let out = data.as_f32_slice_mut().ok_or_else(missing)?;
            over_norms(values, out, &mut over, setting);
        }
        DataType::Float64 => {
            let values = tensor.data().as_f64_slice().ok_or_else(missing)?;
            let out = data.as_f64_slice_mut().ok_or_else(missing)?;
            over_norms(values, out, &mut over, setting);
        }
        other => {
            return Err(MinitensorError::invalid_operation(format!(
                "normalized_slices takes a float32 or float64 tensor, got {other:?}"
            )));
        }
    }
    let over = Tensor::new(
        Arc::new(TensorData::from_vec_bool(over, tensor.device())),
        Shape::new(kept),
        DataType::Bool,
        tensor.device(),
        false,
    );
    let quotients = Tensor::new(
        Arc::new(data),
        tensor.shape().clone(),
        tensor.dtype(),
        tensor.device(),
        false,
    );
    Ok((quotients, over))
}

/// [`normalized_slices`] of `values` laid out `[outer, len, inner]`, along
/// the middle axis, into `out`, laid out the same, and whether each slice
/// was taken over its norm into `over`: whole slices to a task, each
/// gathered where it is not side by side.
fn over_norms<T: Element + Output>(
    values: &[T],
    out: &mut [T],
    over: &mut [bool],
    (len, inner, order, eps, capped): (usize, usize, Order, f64, bool),
) {
    if values.is_empty() || len == 0 {
        return;
    }
    let slab = len * inner;
    let slices = values.len() / len;
    let per_task = (TASK / len).max(1);
    let (parts, flags) = (
        crate::parallel::Parts::of(out),
        crate::parallel::Parts::of(over),
    );
    let nearest = Nearest::of::<T>();
    // A slice over its norm: a count or a magnitude, exact in float64; of
    // another order, in float64 where it has a largest magnitude to scale by
    // and a cap in range; else as the 1- and 2-norm take it, which is the
    // same for every finite order there.
    let one = |values: &[T], out: &mut [T], scratch: &mut [Vec<f64>; 3]| {
        let [wide, quotients, scratch] = scratch;
        let taken = match order {
            Order::Taxicab | Order::Euclidean => None,
            Order::Count | Order::Power(_) | Order::Extreme(_) => {
                wide.clear();
                wide.extend(values.iter().map(|v| v.wide()));
                quotients.clear();
                quotients.resize(values.len(), 0.0);
                let floor = (eps, capped);
                if let Order::Power(p) = order {
                    lp_normalized(wide, quotients, p, floor, nearest)
                } else {
                    let norm = exact_norm(wide, order);
                    Some(exactly_normalized(wide, quotients, norm, floor, nearest))
                }
            }
        };
        let Some(taken) = taken else {
            let taxicab = order == Order::Taxicab;
            return normalized(values, out, taxicab, eps, capped, scratch);
        };
        for (slot, &value) in out.iter_mut().zip(quotients.iter()) {
            *slot = T::narrow(value);
        }
        taken
    };
    let task = |index: usize| {
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let (mut row, mut normal) = (Vec::new(), Vec::new());
        for slice in index * per_task..((index + 1) * per_task).min(slices) {
            let base = slice / inner * slab + slice % inner;
            let taken = if inner == 1 {
                // SAFETY: the slice's places are its own, inside `out`.
                let out = unsafe { std::slice::from_raw_parts_mut(parts.start().add(base), len) };
                one(&values[base..base + len], out, &mut scratch)
            } else {
                row.clear();
                row.extend((0..len).map(|k| values[base + k * inner]));
                normal.clear();
                normal.resize(len, T::narrow(0.0));
                let taken = one(&row, &mut normal, &mut scratch);
                for (k, &value) in normal.iter().enumerate() {
                    // SAFETY: as above, a place at a time.
                    unsafe { *parts.start().add(base + k * inner) = value };
                }
                taken
            };
            // SAFETY: the slice's flag is its own, inside `over`.
            unsafe { *flags.start().add(slice) = taken };
        }
    };
    let tasks = slices.div_ceil(per_task);
    // A few nanoseconds an element: worth a thread at an eighth of what a
    // plain map waits for.
    if values.len() < crate::ops::map::PAR_THRESHOLD / 8 {
        (0..tasks).for_each(task);
    } else {
        crate::parallel::for_each_task(tasks, &task);
    }
}

/// The norm of a slice for an order that makes it a float itself, a count of
/// the entries or one of their magnitudes.
fn exact_norm(x: &[f64], order: Order) -> f64 {
    order_norm(Entries::of(x), order, Nearest::of::<f64>())
}

/// The cosine of the angle between each pair of corresponding slices of `a`
/// and `b` along `dim`, each norm floored at `eps` -- as the dtype holds it,
/// and no floor where that is not positive -- each the float nearest the
/// exact cosine; see `arithmetic::exact_sum::cosine`. `a` and `b` share a
/// shape and a float dtype; the result drops `dim`. No gradient:
/// `cosine_similarity` gives it.
pub fn cosine_slices(a: &Tensor, b: &Tensor, dim: usize, eps: f64) -> Result<Tensor> {
    let (a, b, len, inner, kept) = cosine_operands(a, b, dim, "cosine_slices")?;
    let count = kept.iter().product::<usize>();
    let missing = || MinitensorError::internal_error("cosine_slices: a float slice");
    let mut data = TensorData::uninitialized_on_device(count, a.dtype(), a.device());
    if a.dtype() == DataType::Float32 {
        let (x, y) = (a.data().as_f32_slice(), b.data().as_f32_slice());
        let out = data.as_f32_slice_mut().ok_or_else(missing)?;
        over_pairs(
            x.ok_or_else(missing)?,
            y.ok_or_else(missing)?,
            out,
            len,
            inner,
            eps,
        );
    } else {
        let (x, y) = (a.data().as_f64_slice(), b.data().as_f64_slice());
        let out = data.as_f64_slice_mut().ok_or_else(missing)?;
        over_pairs(
            x.ok_or_else(missing)?,
            y.ok_or_else(missing)?,
            out,
            len,
            inner,
            eps,
        );
    }
    Ok(Tensor::new(
        Arc::new(data),
        Shape::new(kept),
        a.dtype(),
        a.device(),
        false,
    ))
}

/// Each pair's term of `cosine_embedding_loss` along `dim` -- or for a
/// `count` their total over it, a scalar -- and the factor its cosine's
/// gradient takes in it: where its target is one, `1 - cos` and -1;
/// elsewhere `max(0, cos - margin)`, and 1 where that lies above zero
/// exactly -- zero where it does not, NaN where the cosine is. Each norm is
/// floored at `eps` as the dtype holds it, as [`cosine_slices`] floors it.
/// Each term, and a total, is the float nearest its exact value; see
/// `arithmetic::exact_sum::embedding_losses`. `a` and `b` share a shape and
/// a float dtype, and `target` has the terms', which drops `dim`.
pub(crate) fn cosine_embedding_slices(
    a: &Tensor,
    b: &Tensor,
    target: &Tensor,
    dim: usize,
    (eps, margin): (f64, f64),
    count: Option<u64>,
) -> Result<(Tensor, Vec<f64>)> {
    use crate::ops::arithmetic::exact_sum::{Embedding, embedding_losses};
    let (a, b, len, inner, kept) = cosine_operands(a, b, dim, "cosine_embedding_slices")?;
    let pairs = kept.iter().product::<usize>();
    let target = target.contiguous()?;
    let target = Floats::of(&target)?.all();
    if target.len() != pairs {
        return Err(MinitensorError::internal_error(
            "cosine_embedding_slices: one target a pair of slices",
        ));
    }
    let (x, y) = (Floats::of(&a)?.all(), Floats::of(&b)?.all());
    let (x, y) = (rows_of(&x, (len, inner)), rows_of(&y, (len, inner)));
    let floor = held(eps, a.dtype());
    let embedding = Embedding {
        margin,
        floor: if floor > 0.0 { floor } else { 0.0 },
    };
    let nearest = nearest_for(a.dtype());
    let (values, weights) =
        embedding_losses(embedding, (&x, &y), &target, (pairs, len), count, nearest);
    let shape = if count.is_some() {
        Shape::scalar()
    } else {
        Shape::new(kept)
    };
    let terms = float_tensor(values, shape, (a.dtype(), a.device()))?;
    Ok((terms, weights))
}

/// `values` laid out `[outer, len, inner]` as the rows along `len`, one
/// after another, `[outer, inner, len]`.
fn rows_of(values: &[f64], (len, inner): (usize, usize)) -> Vec<f64> {
    if inner == 1 {
        return values.to_vec();
    }
    let mut rows = Vec::with_capacity(values.len());
    for block in values.chunks(len * inner) {
        for i in 0..inner {
            rows.extend((0..len).map(|k| block[k * inner + i]));
        }
    }
    rows
}

/// The gradient of the cosine of each pair of slices of `a` and `b` along
/// `dim` -- in `a` where `which` is 0 and in `b` where it is 1 -- times
/// `grad`, one value a pair, over `count`, laid out as the cosines are: for
/// `a` it is `F (b - (a . b / |a|^2) a) / (A B)`, `F` the incoming gradient
/// over the count and `A` and `B` the norms floored at `eps`, and `F b /
/// (A B)` where `a`'s norm is under its floor and so does not move the
/// cosine's denominator. Each is the float nearest its exact value, the
/// difference formed whole where as `b / (A B) - c a / A^2` it was two
/// terms that all but cancel for slices that lie almost along each other;
/// see `arithmetic::exact_sum::cosine_row_slopes`. The result has `a`'s
/// shape.
pub(crate) fn cosine_gradient_slices(
    a: &Tensor,
    b: &Tensor,
    (grad, count): (&[f64], u64),
    dim: usize,
    eps: f64,
    which: usize,
) -> Result<Tensor> {
    let (a, b, len, inner, kept) = cosine_operands(a, b, dim, "cosine_gradient_slices")?;
    if grad.len() != kept.iter().product::<usize>() {
        return Err(MinitensorError::internal_error(
            "cosine_gradient_slices: one incoming gradient a pair of slices",
        ));
    }
    let missing = || MinitensorError::internal_error("cosine_gradient_slices: a float slice");
    let mut data = TensorData::uninitialized_on_device(a.numel(), a.dtype(), a.device());
    if a.dtype() == DataType::Float32 {
        let (x, y) = (a.data().as_f32_slice(), b.data().as_f32_slice());
        let out = data.as_f32_slice_mut().ok_or_else(missing)?;
        let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
        gradient_pairs(x, y, (grad, count), out, (len, inner), eps, which);
    } else {
        let (x, y) = (a.data().as_f64_slice(), b.data().as_f64_slice());
        let out = data.as_f64_slice_mut().ok_or_else(missing)?;
        let (x, y) = (x.ok_or_else(missing)?, y.ok_or_else(missing)?);
        gradient_pairs(x, y, (grad, count), out, (len, inner), eps, which);
    }
    Ok(Tensor::new(
        Arc::new(data),
        a.shape().clone(),
        a.dtype(),
        a.device(),
        false,
    ))
}

/// The gradient of [`normalized_slices`]' quotients in their input `x` at an
/// incoming `grad` of its shape, each slice along `dim` taken by its flag in
/// `over`, laid out as the forward returned them: a slice taken over its
/// `p`-norm moves by `scale (g - d (x . g) / |x|) / |x|`, for `d` the norm's
/// own slopes -- its direction `x / |x|` for the 2-norm, its signs for the
/// 1-norm, `sign(x) (|x| / |x|_p)^(p - 1)` for another finite order above
/// zero, the signs of the entries of the largest or least magnitude over
/// their count, zero at any other, for an infinity, and none for zero --
/// and any other by `g / under`: `scale` one and `under` the floor for
/// `normalize`, and the cap and one for `renorm`, each as the dtype holds
/// it. A zero slice taken over its norm, with no floor, moves by NaN, as its
/// quotients are NaN.
///
/// Each slope of a slice taken over its norm is the value of the dtype
/// nearest its exact value, an exact zero `+0`: see
/// `arithmetic::exact_sum::normalized_slopes`, `extreme_normalized_slopes`,
/// `count_normalized_slopes` and `lp_normalized_slopes`. As `g - d (x . g) /
/// |x|` in the dtype it was two terms that all but cancel for an incoming
/// gradient almost along `d`. `g / under` is rounded once, and an infinite
/// incoming gradient is taken as `unbounded_slope` says, or for zero and the
/// infinities as those two say.
pub fn normalized_gradient_slices(
    x: &Tensor,
    grad: &Tensor,
    over: &Tensor,
    p: f64,
    dim: usize,
    (scale, under): (f64, f64),
) -> Result<Tensor> {
    let order = Order::of(p)?;
    let (x, grad, len, inner, kept) = cosine_operands(x, grad, dim, "normalized_gradient_slices")?;
    let over = over.contiguous()?;
    let flags = over.data().as_bool_slice();
    let missing =
        || MinitensorError::internal_error("normalized_gradient_slices: one flag a slice");
    let flags = flags
        .filter(|f| f.len() == kept.iter().product::<usize>())
        .ok_or_else(missing)?;
    let mut data = TensorData::uninitialized_on_device(x.numel(), x.dtype(), x.device());
    let setting = (len, inner, order, scale, under);
    if x.dtype() == DataType::Float32 {
        let (values, g) = (x.data().as_f32_slice(), grad.data().as_f32_slice());
        let out = data.as_f32_slice_mut().ok_or_else(missing)?;
        normalized_gradient_pairs(
            values.ok_or_else(missing)?,
            g.ok_or_else(missing)?,
            flags,
            out,
            setting,
        );
    } else {
        let (values, g) = (x.data().as_f64_slice(), grad.data().as_f64_slice());
        let out = data.as_f64_slice_mut().ok_or_else(missing)?;
        normalized_gradient_pairs(
            values.ok_or_else(missing)?,
            g.ok_or_else(missing)?,
            flags,
            out,
            setting,
        );
    }
    Ok(Tensor::new(
        Arc::new(data),
        x.shape().clone(),
        x.dtype(),
        x.device(),
        false,
    ))
}

/// [`normalized_gradient_slices`] of `x` and `grad` laid out
/// `[outer, len, inner]` into `out`, laid out as they are, `over` laid out
/// `[outer, inner]`.
fn normalized_gradient_pairs<T: Element + Output>(
    x: &[T],
    grad: &[T],
    over: &[bool],
    out: &mut [T],
    (len, inner, order, scale, under): (usize, usize, Order, f64, f64),
) {
    let (scale, under) = (T::narrow(scale).widen(), T::narrow(under).widen());
    let nearest = Nearest::of::<T>();
    let block = len * inner;
    if block == 0 {
        return;
    }
    // Whole `[len, inner]` blocks to a task, enough of them to be worth one.
    let batch = (TASK / block).max(1);
    par_out_chunks_gated(out, batch * block, PAR_THRESHOLD / 8, &|start, o| {
        let mut room = vec![0.0f64; 3 * len];
        let (xs, rest) = room.split_at_mut(len);
        let (gs, slope) = rest.split_at_mut(len);
        let mut scratch = (Vec::new(), Vec::new());
        for (j, o) in o.chunks_mut(block).enumerate() {
            let outer = start / block + j;
            let at = outer * block;
            for i in 0..inner {
                for k in 0..len {
                    xs[k] = x[at + i + k * inner].wide();
                    gs[k] = grad[at + i + k * inner].wide();
                }
                let slice @ (values, flows) = (&*xs, &*gs);
                if !over[outer * inner + i] {
                    // Divided by the floor, or by one: rounded once.
                    for (slot, &value) in slope.iter_mut().zip(flows) {
                        *slot = value / under;
                    }
                } else {
                    let endless = |v: &f64| !v.is_finite();
                    match order {
                        Order::Count => {
                            let count = exact_norm(values, order);
                            count_normalized_slopes(flows, count, scale, nearest, slope);
                        }
                        Order::Extreme(_) => {
                            let (norm, scratch) = (exact_norm(values, order), &mut scratch);
                            extreme_normalized_slopes(slice, norm, scale, nearest, scratch, slope);
                        }
                        _ if scale.is_nan() || values.iter().chain(flows).any(endless) => {
                            unbounded_slope(values, flows, scale, slope);
                        }
                        // A zero slice with no floor: its quotients are zero
                        // over zero.
                        _ if values.iter().all(|&v| v == 0.0) => slope.fill(f64::NAN),
                        Order::Taxicab => {
                            let (norm, scratch) = (Norm::Taxicab, &mut scratch);
                            normalized_slopes(slice, norm, scale, nearest, scratch, slope);
                        }
                        Order::Euclidean => {
                            let (norm, scratch) = (Norm::Euclidean, &mut scratch);
                            normalized_slopes(slice, norm, scale, nearest, scratch, slope);
                        }
                        Order::Power(p) => {
                            let scratch = &mut scratch;
                            lp_normalized_slopes(slice, p, scale, nearest, scratch, slope);
                        }
                    }
                }
                for (k, &value) in slope.iter().enumerate() {
                    o[i + k * inner] = T::narrow(value);
                }
            }
        }
    });
}

/// The slopes of [`normalized_gradient_slices`] for a slice taken over its
/// norm where `x` or `g` is not finite: NaN where either holds a NaN, `x` an
/// infinity or the cap is zero, and otherwise -- `g` holding infinities --
/// each entry the sum of its row of the slope times `g` as float sums take
/// it: an infinity where the infinite entries' terms share a sign, NaN where
/// they do not or one meets a zero of the slope. For any finite order above
/// zero the slope is `-sign(x_j) sign(x_k)` times a positive number off its
/// diagonal, and positive on it while the slice holds an entry that is not
/// zero beside `x_j`.
#[inline(never)]
fn unbounded_slope(x: &[f64], g: &[f64], scale: f64, out: &mut [f64]) {
    let unknown = scale.is_nan() || scale <= 0.0;
    if unknown || x.iter().any(|v| !v.is_finite()) || g.iter().any(|v| v.is_nan()) {
        out.fill(f64::NAN);
        return;
    }
    let sign = |v: f64| i32::from(v > 0.0) - i32::from(v < 0.0);
    let nonzero = x.iter().filter(|&&v| v != 0.0).count();
    // The infinite entries of `g` by the sign of `x` times theirs: against,
    // beside a zero, along.
    let mut infinite = [0usize; 3];
    for (&v, &w) in x.iter().zip(g) {
        if w.is_infinite() {
            infinite[(sign(v) * sign(w) + 1) as usize] += 1;
        }
    }
    for ((slot, &v), &w) in out.iter_mut().zip(x).zip(g) {
        let s = sign(v);
        let mut others = infinite;
        if w.is_infinite() {
            others[(s * sign(w) + 1) as usize] -= 1;
        }
        let [against, beside, along] = others;
        // Each other infinite entry's term has the sign `-s` along `x` and
        // `s` against it, and meets a zero beside a zero of `x`.
        let mut nan = beside > 0 || (s == 0 && against + along > 0);
        let (mut up, mut down) = (
            (along > 0 && s < 0) || (against > 0 && s > 0),
            (along > 0 && s > 0) || (against > 0 && s < 0),
        );
        if w.is_infinite() {
            if nonzero > usize::from(v != 0.0) {
                up |= w > 0.0;
                down |= w < 0.0;
            } else {
                nan = true;
            }
        }
        *slot = if nan || (up && down) {
            f64::NAN
        } else if up {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
}

/// Two tensors of one shape and float dtype made contiguous, and the
/// length of `dim`, the extent after it and the shape without it.
fn cosine_operands(
    a: &Tensor,
    b: &Tensor,
    dim: usize,
    name: &str,
) -> Result<(Tensor, Tensor, usize, usize, Vec<usize>)> {
    check_operands(a, b, name)?;
    if a.shape() != b.shape() || dim >= a.ndim() {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} takes two tensors of one shape and an axis of it, got {:?}, {:?} and \
             axis {dim}",
            a.shape().dims(),
            b.shape().dims()
        )));
    }
    let (a, b) = (a.contiguous()?, b.contiguous()?);
    let dims = a.shape().dims();
    let (len, inner) = (dims[dim], dims[dim + 1..].iter().product::<usize>());
    let mut kept = dims.to_vec();
    kept.remove(dim);
    Ok((a, b, len, inner, kept))
}

/// [`cosine_gradient_slices`] of `a` and `b` laid out `[outer, len, inner]`
/// into `out`, laid out as they are, `grad` laid out `[outer, inner]`.
fn gradient_pairs<T: Element + Output>(
    a: &[T],
    b: &[T],
    (grad, count): (&[f64], u64),
    out: &mut [T],
    (len, inner): (usize, usize),
    eps: f64,
    which: usize,
) {
    use crate::ops::arithmetic::exact_sum::cosine_row_slopes;
    let floor = T::narrow(eps).widen();
    let floor = if floor > 0.0 { floor } else { 0.0 };
    let nearest = Nearest::of::<T>();
    let block = len * inner;
    if block == 0 {
        return;
    }
    // Whole `[len, inner]` blocks to a task, enough of them to be worth one.
    let batch = (TASK / block).max(1);
    par_out_chunks_gated(out, batch * block, PAR_THRESHOLD / 8, &|start, o| {
        let mut room = vec![0.0f64; 3 * len];
        let (x, rest) = room.split_at_mut(len);
        let (y, slope) = rest.split_at_mut(len);
        for (j, o) in o.chunks_mut(block).enumerate() {
            let outer = start / block + j;
            let at = outer * block;
            for i in 0..inner {
                let g = grad[outer * inner + i];
                for k in 0..len {
                    x[k] = a[at + i + k * inner].wide();
                    y[k] = b[at + i + k * inner].wide();
                }
                cosine_row_slopes((x, y), floor, (g, count), which, nearest, slope);
                for (k, &value) in slope.iter().enumerate() {
                    o[i + k * inner] = T::narrow(value);
                }
            }
        }
    });
}

/// [`cosine_slices`] of `a` and `b` laid out `[outer, len, inner]`, along
/// the middle axis, into `out`, laid out `[outer, inner]`: whole pairs of
/// slices to a task, each gathered where it is not side by side.
fn over_pairs<T: Element + Output>(
    a: &[T],
    b: &[T],
    out: &mut [T],
    len: usize,
    inner: usize,
    eps: f64,
) {
    if out.is_empty() {
        return;
    }
    let mut scratch = (Vec::new(), Vec::new());
    if len == 0 {
        // Empty slices, every cosine the same one.
        out.fill(cosine::<T, T>(&[], &[], eps, &mut scratch));
        return;
    }
    let slices = out.len();
    let per_task = (TASK / len).max(1);
    let parts = crate::parallel::Parts::of(out);
    let task = |index: usize| {
        let mut scratch = (Vec::new(), Vec::new());
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for slice in index * per_task..((index + 1) * per_task).min(slices) {
            let base = slice / inner * len * inner + slice % inner;
            let value = if inner == 1 {
                let span = base..base + len;
                cosine(&a[span.clone()], &b[span], eps, &mut scratch)
            } else {
                left.clear();
                left.extend((0..len).map(|k| a[base + k * inner]));
                right.clear();
                right.extend((0..len).map(|k| b[base + k * inner]));
                cosine(&left, &right, eps, &mut scratch)
            };
            // SAFETY: each slice's cosine has its own place inside `out`.
            unsafe { *parts.start().add(slice) = value };
        }
    };
    let tasks = slices.div_ceil(per_task);
    // A few nanoseconds an element: worth a thread at an eighth of what a
    // plain map waits for.
    if a.len() < crate::ops::map::PAR_THRESHOLD / 8 {
        (0..tasks).for_each(task);
    } else {
        crate::parallel::for_each_task(tasks, &task);
    }
}

/// An error unless `a` and `b` are tensors of one float dtype on one device.
fn check_operands(a: &Tensor, b: &Tensor, name: &str) -> Result<()> {
    if a.dtype() != b.dtype() || !matches!(a.dtype(), DataType::Float32 | DataType::Float64) {
        return Err(MinitensorError::invalid_operation(format!(
            "{name} takes two float32 or two float64 tensors, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        )));
    }
    if a.device() != b.device() {
        return Err(MinitensorError::device_mismatch(
            format!("{:?}", a.device()),
            format!("{:?}", b.device()),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn each_pair_of_rows_has_one_place() {
        for n in 0..24 {
            let pairs = RowPairs { n };
            let all: Vec<_> = (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| [i, j]))
                .collect();
            assert_eq!(pairs.count(), all.len());
            for (place, &[i, j]) in all.iter().enumerate() {
                assert_eq!(pairs.at(place), [i, j]);
                assert_eq!((pairs.place(i, j), pairs.place(j, i)), (place, place));
                let mut named = vec![[0; 2]; (all.len() - place).min(9)];
                pairs.name(place, &mut named);
                assert_eq!(named, all[place..][..named.len()]);
            }
        }
        // As many as a tensor could ever hold the distances of.
        let pairs = RowPairs { n: 1 << 24 };
        let count = pairs.count();
        for place in [0, pairs.n - 2, pairs.n - 1, count / 2, count - 2, count - 1] {
            let [i, j] = pairs.at(place);
            assert!(i < j && j < pairs.n);
            assert_eq!(pairs.place(i, j), place);
        }
    }

    #[test]
    fn a_distance_between_whole_numbers_is_refused_by_name() {
        let whole = Tensor::new(
            Arc::new(TensorData::from_vec_i64(vec![1, 2, 3, 4], Device::cpu())),
            Shape::new(vec![2, 2]),
            DataType::Int64,
            Device::cpu(),
            false,
        );
        let float = whole.astype(DataType::Float32).expect("a cast");
        let refused = |taken: Result<Tensor>| taken.expect_err("no float").to_string();
        for error in [
            refused(pair_distances(&whole, 2.0)),
            refused(distance(&float, &whole, 2.0, 0.0, 1)),
        ] {
            assert!(error.contains("between floating point tensors"), "{error}");
        }
    }
}
