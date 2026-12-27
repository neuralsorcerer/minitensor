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
//! An integer is taken for the number it is, not for the float nearest it: rows
//! that differ in the last place of a large one are a distance of one apart.
//! Small ones are floats as they are, and take the float kernels
//! ([`floats_where_exact`]); others take that of every order.
//!
//! The operands are broadcast where they are read and not before. One that is
//! put to several places moves by the sum of the distances' slopes there, and
//! that sum is what is rounded: of an expanded operand each slope would be, and
//! their float sum again ([`Rows::slope_sums`]).

use super::{
    norm_impl::{NormRows, norm_slope_tensor},
    walk_impl::Walk,
};
use crate::{
    autograd::{GradientFunction, TensorId, accumulate_grad, manual_backward_needed, with_grad_fn},
    error::{MinitensorError, Result},
    ops::{
        arithmetic::{
            exact_sum::{
                self, Against, Crossing, Element, Entries, Output, Reals, Spread, order_norm,
                order_slope_sums,
            },
            neg,
        },
        floats::{
            Floats, Numbers, float_tensor, floats_where_exact, in_dtype, nearest_for, real_dtype,
            with_float_type,
        },
        map::{outputs_per_task, par_out_chunks},
        norm_order::Order,
    },
    tensor::{DataType, Shape, Strides, Tensor},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Pairs of rows named at a time.
const RUN: usize = 256;

/// The dtype of the distances that `op` takes between rows of `operands`: the
/// widest of those their real answers have, booleans being no numbers to have
/// one.
fn distance_dtype(op: &str, operands: &[&Tensor]) -> Result<DataType> {
    let mut widest = DataType::Float32;
    for operand in operands {
        let dtype = real_dtype(op, operand.dtype())?;
        if dtype == DataType::Float64 {
            widest = dtype;
        }
    }
    Ok(widest)
}

/// Two operands broadcast against each other, a row of either being its last
/// few axes: what a distance is taken between.
struct Rows {
    /// The operands, contiguous and broadcast along a row's axes and no
    /// others: floats of the distances' dtype, or integers where one of them is
    /// no such float.
    values: [Tensor; 2],
    /// The distances' dtype.
    dtype: DataType,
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
        let dtype = distance_dtype("distance", &[a, b])?;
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
            floats_where_exact(operand, dtype)?
                .expand(dims)?
                .contiguous()
        };
        Ok(Self {
            values: [spread(a, &own[0])?, spread(b, &own[1])?],
            dtype,
            own,
            steps,
            lead,
            row,
        })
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
        let like = (&self.lead, self.dtype);
        measured([a, b], self.row.numel(), (order, shift), like, &name)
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
        let others_rows = Numbers::of(&self.values[1 - which])?.all();
        let crossing = Crossing {
            x: &Floats::of(&self.values[which])?.all(),
            y: (&others_rows).into(),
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
/// tensors `a` and `b`, floats or integers, every difference shifted by
/// `shift`. Its dtype is the wider of the two operands', an int32 counting as
/// float32 and an int64 as float64, and `shift` is read as it holds it. A row
/// is the last `row_axes` axes, or a single entry for none of them; the
/// operands are broadcast against each other, and the result has the axes
/// before a row's.
///
/// Each distance is the float nearest its exact value, and so is each entry
/// of the gradient, in its operand's own dtype, over all the places the
/// operand is broadcast to: see [`Rows`]. Rows that coincide add nothing to
/// it. Order zero counts the differences that are not zero, and a count does
/// not move with what it counts: there is no gradient to record.
pub fn distance(a: &Tensor, b: &Tensor, p: f64, shift: f64, row_axes: usize) -> Result<Tensor> {
    let order = Order::of(p)?;
    let rows = Rows::of(a, b, row_axes)?;
    let shift = in_dtype(shift, rows.dtype);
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
        let grad = grad_output.astype(rows.dtype)?.contiguous()?;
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
/// the matrix `points`, of floats or of integers, laid out as [`RowPairs`]
/// orders them.
///
/// Each distance is the float nearest its exact value, and so is each entry
/// of the gradient, over all the pairs its row is in; as [`distance`] has it.
pub fn pair_distances(points: &Tensor, p: f64) -> Result<Tensor> {
    let order = Order::of(p)?;
    let dtype = distance_dtype("pair_distances", &[points])?;
    let &[n, width] = points.shape().dims() else {
        return Err(MinitensorError::invalid_operation(format!(
            "pair_distances takes a matrix of rows, got {} dimensions",
            points.ndim()
        )));
    };
    let pairs = RowPairs { n };
    let name = |place: usize, names: &mut [[usize; 2]]| pairs.name(place, names);
    let rows = floats_where_exact(points, dtype)?.contiguous()?;
    let shape = Shape::new(vec![pairs.count()]);
    let distances = measured([&rows; 2], width, (order, 0.0), (&shape, dtype), &name)?;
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
            y: (&values).into(),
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

/// The distances of `order` between rows `width` long of two contiguous
/// `operands`, every difference shifted by `shift`: laid out as `shape` in a
/// float `dtype`, that of each operand but for one of integers that are not all
/// such floats, and each between the rows `pairing` names.
fn measured(
    operands: [&Tensor; 2],
    width: usize,
    (order, shift): (Order, f64),
    (shape, dtype): (&Shape, DataType),
    pairing: &Pairing<'_>,
) -> Result<Tensor> {
    let (layout, device) = ((shape.numel(), width), operands[0].device());
    let row = |at: usize| at * width..(at + 1) * width;
    let floats = operands.iter().all(|operand| operand.dtype() == dtype);
    if floats && matches!(order, Order::Taxicab | Order::Euclidean) {
        /// The 1- or the 2-distance of each pair of rows of floats.
        fn of_floats<T: Element + Output + Default>(
            operands: [&Tensor; 2],
            layout: (usize, usize),
            (order, shift): (Order, f64),
            pairing: &Pairing<'_>,
        ) -> Result<Vec<T>> {
            let [x, y] = [operands[0].values::<T>()?, operands[1].values::<T>()?];
            let (width, euclidean) = (layout.1, order == Order::Euclidean);
            Ok(each_pair(layout, pairing, |[i, j]| {
                let (x, y) = (&x[i * width..][..width], &y[j * width..][..width]);
                exact_sum::distance::<T, T>(x, y, euclidean, shift)
            }))
        }
        return with_float_type!(dtype, T => {
            let distances = of_floats::<T>(operands, layout, (order, shift), pairing)?;
            Ok(Tensor::from_vec(distances, shape.clone(), device))
        });
    }
    let [x, y] = [
        Numbers::of(operands[0])?.all(),
        Numbers::of(operands[1])?.all(),
    ];
    let (x, y, nearest) = (Reals::from(&x), Reals::from(&y), nearest_for(dtype));
    let distances = each_pair(layout, pairing, |[i, j]| {
        order_norm(
            Entries::between(x.span(row(i)), y.span(row(j)), shift),
            order,
            nearest,
        )
    });
    float_tensor(distances, shape.clone(), (dtype, device))
}

/// `count` values, each what `between` makes of the two rows `width` long that
/// `pairing` names.
fn each_pair<U: Clone + Default + Send>(
    (count, width): (usize, usize),
    pairing: &Pairing<'_>,
    between: impl Fn([usize; 2]) -> U + Sync,
) -> Vec<U> {
    let mut out = vec![U::default(); count];
    par_out_chunks(&mut out, outputs_per_task(width), &|start, block| {
        let mut names = [[0; 2]; RUN];
        for (run, slots) in block.chunks_mut(RUN).enumerate() {
            let names = &mut names[..slots.len()];
            pairing(start + run * RUN, names);
            for (slot, &mut rows) in slots.iter_mut().zip(names) {
                *slot = between(rows);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ops::shape_ops::index_select, test_support::tensor_of};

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

    /// The distances of whole numbers are those of the numbers themselves, in
    /// float32 for int32s and in float64 where an operand is of int64s, though
    /// no float of that dtype holds them; and booleans are none.
    #[test]
    fn whole_numbers_are_taken_as_they_are() {
        let (single, double) = (1i32 << 24, 1i64 << 53);
        let narrow = tensor_of(vec![single + 1, single, 3, 4], vec![2, 2], false);
        let wide = tensor_of(vec![double + 1, double, 3, 4], vec![2, 2], false);
        let origin = tensor_of(vec![0i32, 0], vec![1, 2], false);
        for (order, one, other) in [
            (1.0, 1.0, 7.0),
            (2.0, 1.0, 5.0),
            (3.0, 1.0, 4.497_941_445_275_415),
        ] {
            for (tensor, dtype) in [(&narrow, DataType::Float32), (&wide, DataType::Float64)] {
                let base = index_select(tensor, 1, &[1, 1]).unwrap();
                let apart = distance(tensor, &base, order, 0.0, 0).unwrap();
                assert_eq!(apart.dtype(), dtype);
                let read = |tensor: &Tensor| {
                    let tensor = tensor.astype(DataType::Float64).unwrap();
                    tensor.values::<f64>().unwrap().to_vec()
                };
                assert_eq!(read(&apart), [one, 0.0, 1.0, 0.0], "{order}");
                let far = distance(tensor, &origin, order, 0.0, 1).unwrap();
                assert_eq!(read(&far)[1], in_dtype(other, dtype), "{order}");
            }
        }
        let refused = |taken: Result<Tensor>| taken.expect_err("no number").to_string();
        let truths = tensor_of(vec![true, false], vec![1, 2], false);
        for (op, error) in [
            ("pair_distances", refused(pair_distances(&truths, 2.0))),
            ("distance", refused(distance(&narrow, &truths, 2.0, 0.0, 1))),
        ] {
            let refusal = format!("{op}() takes a tensor of numbers, got one of booleans");
            assert!(error.ends_with(&refusal), "{error}");
        }
    }
}
