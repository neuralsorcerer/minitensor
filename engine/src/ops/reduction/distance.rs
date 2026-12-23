// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Distances between rows, each rounded once.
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
use super::walk_impl::Walk;
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, manual_backward_needed, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_sum::{self, Against, Crossing, Entries, Spread, order_norm, order_slope_sums},
            neg,
        },
        floats::{Floats, float_tensor, held, nearest_for},
        map::par_out_chunks,
        norm_order::Order,
    },
    tensor::{DataType, Shape, Strides, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Pairs of rows named at a time.
const RUN: usize = 256;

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
            let lead = Shape::new(own[which][..split].to_vec());
            Strides::broadcast(&lead, split).as_slice().to_vec()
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
