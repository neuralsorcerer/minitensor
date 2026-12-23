// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Quantiles and medians, read from the elements they lie between.
//!
//! A quantile of `n` numbers lies at the position `q (n - 1)` among them in
//! order: on one of them, or between two neighbours. A selection finds those
//! as entries, an order key above a place ([`Entry`]), so it is one selection
//! for every dtype, in the order `sort` gives: the two zeros equal, the first
//! of equal elements first. Their places are all that leaves it. The value is
//! read there, the point between the two rounded once and the elements of an
//! integer tensor taken exactly, and there the gradient goes back.

use super::{
    core_impl::{ensure_non_empty, sliced_axes},
    elements_impl::{Elements, Keys},
    runs_impl::Runs,
};
use crate::{
    autograd::{
        GradientFunction, TensorId, accumulate_grad, distribute_selection_grad,
        manual_backward_needed, with_grad_fn,
    },
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::{Output, exact_dot_to, lerp_of, weighted_quotient},
        floats::{Floats, float_tensor},
        map::par_out_chunks,
        order::{Entry, ranked, sorts_in_parallel},
        shape_ops::gather,
    },
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Elements a task takes at least.
const TASK: usize = 1 << 13;

/// The most ranks found by one selection after another; for more, the run is
/// sorted. Over a million float32 a selection takes a tenth of a sort, and
/// each doubling of the ranks another pass over what is left, so that the
/// two meet at a few hundred, and lie close together well to either side.
const SELECTED: usize = 64;

/// What a quantile between two elements is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantileInterpolation {
    /// The point between the two where the position lies.
    Linear,
    /// The lower one.
    Lower,
    /// The upper one.
    Higher,
    /// The point halfway between them.
    Midpoint,
    /// The one nearer to the position, and halfway the one of even rank.
    Nearest,
}

/// How quantiles are asked for, and how one is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantileRule {
    /// What a quantile between two elements is.
    pub interpolation: QuantileInterpolation,
    /// Whether a NaN is passed over, or is every quantile of its slice.
    pub skips_nan: bool,
    /// Whether `q` is out of 100, or out of 1.
    pub percent: bool,
}

impl From<QuantileInterpolation> for QuantileRule {
    /// Quantiles out of 1, each NaN where its slice holds one.
    fn from(interpolation: QuantileInterpolation) -> Self {
        Self {
            interpolation,
            skips_nan: false,
            percent: false,
        }
    }
}

impl QuantileRule {
    /// Quantiles out of 1 of the numbers, NaN passed over.
    pub fn of_numbers(interpolation: QuantileInterpolation) -> Self {
        Self {
            skips_nan: true,
            ..interpolation.into()
        }
    }
}

/// The elements a quantile is read from and how far from the lower to the
/// upper it lies: 0 where the lower is all of it, and NaN where there was no
/// number to read, `lower` then being the first NaN. The elements are named
/// by their rank among a run's numbers or by their place in the run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Reading {
    lower: usize,
    upper: usize,
    share: f64,
}

impl Reading {
    /// The one element at `lower`.
    fn alone(lower: usize) -> Self {
        Self {
            lower,
            upper: lower,
            share: 0.0,
        }
    }

    /// The ranks the `q`-th quantile of `count` numbers is read from.
    ///
    /// Its position is the float64 nearest `q (count - 1)`, as the
    /// definition takes it: the float64 `q` is a decimal's neighbour, and
    /// its exact product with the count lies a hair to one side of a whole
    /// number that the decimal's is -- the 0.1 quantile of eleven values a
    /// hair past the second -- where the rounded one lies on it. How far it
    /// lies past the rank below it is then exact.
    ///
    /// In percent it is the float64 nearest `q (count - 1) / 100`. A whole
    /// percent is a float64, where the hundredth of it is a neighbour's: the
    /// 29th percentile of a hundred and one values is the 30th of them, and
    /// 0.29 times a hundred lies below it.
    fn of(q: f64, count: usize, rule: QuantileRule) -> Self {
        let last = count - 1;
        let position = if rule.percent {
            weighted_quotient([(last as u64, q)].iter().copied(), 100)
        } else {
            q * last as f64
        };
        let share = position.fract();
        let lower = position as usize;
        if share == 0.0 {
            return Self::alone(lower);
        }
        let between = |share| Self {
            lower,
            upper: lower + 1,
            share,
        };
        match rule.interpolation {
            QuantileInterpolation::Linear => between(share),
            QuantileInterpolation::Midpoint => between(0.5),
            QuantileInterpolation::Lower => Self::alone(lower),
            QuantileInterpolation::Higher => Self::alone(lower + 1),
            QuantileInterpolation::Nearest if share == 0.5 => Self::alone(lower + lower % 2),
            QuantileInterpolation::Nearest => Self::alone(lower + usize::from(share > 0.5)),
        }
    }

    /// The number read, `run` being where its elements' run begins.
    fn value<T: Output>(self, elements: Elements, run: usize) -> T {
        if self.share.is_nan() {
            return T::narrow(f64::NAN);
        }
        let (lower, lower_rest) = elements.exact(run + self.lower);
        if self.share == 0.0 {
            return T::narrow(lower);
        }
        let (upper, upper_rest) = elements.exact(run + self.upper);
        if lower == upper && lower_rest == upper_rest {
            return T::narrow(lower);
        }
        // All that lies between a number and an infinity is that infinity,
        // and between the two infinities there is no value.
        if !(lower.is_finite() && upper.is_finite()) {
            return T::narrow(lower + upper);
        }
        if lower_rest == 0.0 && upper_rest == 0.0 {
            return lerp_of::<T, false>(lower, upper, self.share);
        }
        exact_dot_to(
            [
                (lower, 1.0),
                (lower_rest, 1.0),
                (upper, self.share),
                (upper_rest, self.share),
                (-lower, self.share),
                (-lower_rest, self.share),
            ]
            .into_iter(),
        )
    }
}

/// The readings of the quantiles `qs` of `count` numbers, by rank, and every
/// rank they name, once each and in order.
struct Ranked<'a> {
    qs: &'a [f64],
    rule: QuantileRule,
    count: usize,
    readings: Vec<Reading>,
    ranks: Vec<usize>,
}

impl<'a> Ranked<'a> {
    /// Those of no numbers yet.
    fn new(qs: &'a [f64], rule: QuantileRule) -> Self {
        Self {
            qs,
            rule,
            count: 0,
            readings: Vec::with_capacity(qs.len()),
            ranks: Vec::with_capacity(2 * qs.len()),
        }
    }

    /// Makes them those of `count` numbers, one or more, which they already
    /// are where the last run had as many.
    fn rank(&mut self, count: usize) {
        if self.count == count {
            return;
        }
        self.count = count;
        self.readings.clear();
        let readings = self.qs.iter().map(|&q| Reading::of(q, count, self.rule));
        self.readings.extend(readings);
        self.ranks.clear();
        let ranks = self.readings.iter().flat_map(|r| [r.lower, r.upper]);
        self.ranks.extend(ranks);
        self.ranks.sort_unstable();
        self.ranks.dedup();
    }
}

/// The `q`-th quantile of `tensor` over the axes `dim`, over all of it for
/// `None`: over several axes the quantile of all their elements together.
///
/// It is the float nearest the exact value, float32 for an int32 tensor and
/// float64 for an int64 one, whose elements are taken exactly. A NaN makes
/// the quantiles of its slice NaN unless `rule` passes it over, and so does
/// having no number to read; those have no gradient, there being none they
/// were read from. An infinity beside a number is all that lies between the
/// two.
///
/// Where `rule` is a [`QuantileInterpolation`] alone, `q` is out of 1 and a
/// NaN counts.
pub fn quantile(
    tensor: &Tensor,
    q: f64,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    rule: impl Into<QuantileRule>,
) -> Result<Tensor> {
    let rule = rule.into();
    rule.quantiles(tensor, &[q], false, dim, keepdim)
}

/// Several quantiles from one selection, along an axis of their own in front
/// of those left. See [`quantile`].
pub fn quantiles(
    tensor: &Tensor,
    qs: &[f64],
    dim: Option<Vec<isize>>,
    keepdim: bool,
    rule: impl Into<QuantileRule>,
) -> Result<Tensor> {
    let rule = rule.into();
    rule.quantiles(tensor, qs, true, dim, keepdim)
}

/// [`quantile`] of the numbers, NaN passed over; NaN where there are none.
pub fn nanquantile(
    tensor: &Tensor,
    q: f64,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    interpolation: QuantileInterpolation,
) -> Result<Tensor> {
    let rule = QuantileRule::of_numbers(interpolation);
    quantile(tensor, q, dim, keepdim, rule)
}

/// [`quantiles`] of the numbers, NaN passed over; NaN where there are none.
pub fn nanquantiles(
    tensor: &Tensor,
    qs: &[f64],
    dim: Option<Vec<isize>>,
    keepdim: bool,
    interpolation: QuantileInterpolation,
) -> Result<Tensor> {
    let rule = QuantileRule::of_numbers(interpolation);
    quantiles(tensor, qs, dim, keepdim, rule)
}

/// The quantiles `qs` of every run of `keys`, which hold `runs.count` runs
/// of `runs.len` elements one after another.
struct Selection<'a> {
    keys: Keys<'a>,
    runs: &'a Runs,
    qs: &'a [f64],
    rule: QuantileRule,
}

impl Selection<'_> {
    /// What each quantile of each run is read from, by place: the quantiles
    /// of the first run, then those of the next.
    fn readings(&self) -> Vec<Reading> {
        let mut readings = vec![Reading::alone(0); self.runs.count * self.qs.len()];
        if self.keys.fit_u64(self.runs.len) {
            self.fill::<u64>(&mut readings);
        } else {
            self.fill::<u128>(&mut readings);
        }
        readings
    }

    fn fill<E: Entry>(&self, readings: &mut [Reading]) {
        let each = self.qs.len();
        par_out_chunks(
            readings,
            self.runs.per_task(TASK) * each,
            &|start, block| {
                let mut entries: Vec<E> = Vec::with_capacity(self.runs.len);
                let mut ranked = Ranked::new(self.qs, self.rule);
                for (run, readings) in (start / each..).zip(block.chunks_mut(each)) {
                    self.read(run, &mut entries, &mut ranked, readings);
                }
            },
        );
    }

    /// The readings of the run numbered `run`, `entries` and `ranked` being
    /// what the last one of the same task leaves.
    fn read<E: Entry>(
        &self,
        run: usize,
        entries: &mut Vec<E>,
        ranked: &mut Ranked,
        readings: &mut [Reading],
    ) {
        let len = self.runs.len;
        let nans = self.keys.pack(run * len, len, entries);
        if nans == len || nans > 0 && !self.rule.skips_nan {
            // No number is any of its quantiles, whose place is the first
            // NaN's.
            let nan = self.keys.nan_key();
            let first = entries.iter().position(|entry| Some(entry.key()) == nan);
            readings.fill(Reading {
                share: f64::NAN,
                ..Reading::alone(first.unwrap_or(0))
            });
            return;
        }
        // In order, every NaN stands behind the numbers.
        ranked.rank(len - nans);
        if ranked.ranks.len() <= SELECTED {
            select(entries, 0, &ranked.ranks);
        } else if self.runs.count == 1 && sorts_in_parallel(size_of_val(&entries[..])) {
            crate::parallel::sort_unstable(entries);
        } else {
            entries.sort_unstable();
        }
        for (reading, by_rank) in readings.iter_mut().zip(&ranked.readings) {
            *reading = Reading {
                lower: entries[by_rank.lower].position(),
                upper: entries[by_rank.upper].position(),
                share: by_rank.share,
            };
        }
    }
}

/// Puts the entry of every rank in `ranks` at its own index, `entries` being
/// the ones from rank `first` on.
///
/// The middle rank first: a selection leaves every lower rank before it and
/// every higher one behind, so that each doubling of the ranks takes one
/// more pass over the entries, where a selection of its own for each would
/// take as many as there are ranks.
fn select<E: Entry>(entries: &mut [E], first: usize, ranks: &[usize]) {
    let (lower, upper) = ranks.split_at(ranks.len() / 2);
    if let Some((&rank, upper)) = upper.split_first() {
        let (below, _, above) = entries.select_nth_unstable(rank - first);
        select(below, first, lower);
        select(above, rank + 1, upper);
    }
}

impl QuantileRule {
    /// The name its quantiles go by, for their errors.
    fn name(self) -> &'static str {
        match (self.percent, self.skips_nan) {
            (false, false) => "quantile",
            (false, true) => "nanquantile",
            (true, false) => "percentile",
            (true, true) => "nanpercentile",
        }
    }

    /// An error unless `qs` holds a value, and each lies in the range a
    /// quantile is asked for in.
    fn check(self, qs: &[f64]) -> Result<()> {
        let (name, whole) = (self.name(), if self.percent { 100.0 } else { 1.0 });
        if qs.is_empty() {
            return Err(MinitensorError::invalid_argument(format!(
                "{name}() expected at least one value of q"
            )));
        }
        match qs.iter().find(|q| !(0.0..=whole).contains(*q)) {
            Some(q) => Err(MinitensorError::invalid_argument(format!(
                "{name}() expected q in [0, {whole}], got {q}"
            ))),
            None => Ok(()),
        }
    }

    /// The quantiles `qs` of `tensor` over the axes `dim`, along an axis of
    /// their own in front of those left where `stacked`.
    ///
    /// Each is the float nearest its exact value, float32 for an int32
    /// tensor and float64 for an int64 one, whose elements are taken
    /// exactly.
    fn quantiles(
        self,
        tensor: &Tensor,
        qs: &[f64],
        stacked: bool,
        dim: Option<Vec<isize>>,
        keepdim: bool,
    ) -> Result<Tensor> {
        let name = self.name();
        let runs = Runs::over(tensor.shape(), &sliced_axes(dim, tensor.ndim())?);
        ensure_non_empty(runs.len, name)?;
        self.check(qs)?;
        let dtype = match tensor.dtype() {
            DataType::Float32 | DataType::Int32 => DataType::Float32,
            DataType::Float64 | DataType::Int64 => DataType::Float64,
            DataType::Bool => {
                return Err(MinitensorError::invalid_operation(format!(
                    "{name}() takes a tensor of numbers, got one of booleans"
                )));
            }
        };
        let rows = runs.rows(tensor)?;
        let elements = Elements::of(&rows)?;
        let readings = Selection {
            keys: Keys::of(elements),
            runs: &runs,
            qs,
            rule: self,
        }
        .readings();
        let device = tensor.device();
        let values = if dtype == DataType::Float32 {
            TensorData::from_vec_f32(values(&readings, elements, &runs), device)
        } else {
            TensorData::from_vec_f64(values(&readings, elements, &runs), device)
        };
        let mut shape = runs.output_shape(keepdim);
        if stacked {
            shape = Shape::new([&[qs.len()], shape.dims()].concat());
        }
        let values = Tensor::new(Arc::new(values), shape, dtype, device, false);
        if !(tensor.dtype().is_float() && manual_backward_needed(&[tensor])) {
            return Ok(values);
        }
        let backward = QuantileBackward {
            input_id: tensor.id(),
            readings,
            runs,
        };
        with_grad_fn(values.requires_grad_(true), Arc::new(backward))
    }
}

/// The number each of `readings` reads among `elements`, every run's first
/// quantile and then every run's next.
fn values<T: Output>(readings: &[Reading], elements: Elements, runs: &Runs) -> Vec<T> {
    let each = readings.len() / runs.count.max(1);
    let mut values = vec![T::narrow(0.0); readings.len()];
    par_out_chunks(&mut values, TASK, &|start, block| {
        for (offset, value) in block.iter_mut().enumerate() {
            let (quantile, run) = ((start + offset) / runs.count, (start + offset) % runs.count);
            *value = readings[run * each + quantile].value(elements, run * runs.len);
        }
    });
    values
}

/// The gradient of quantiles: each run's elements move the quantiles read
/// from them by the shares they have in them, and no other element does.
struct QuantileBackward {
    input_id: TensorId,
    /// What each quantile of each run was read from, run after run.
    readings: Vec<Reading>,
    runs: Runs,
}

impl GradientFunction for QuantileBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let grad = grad_output.contiguous()?;
        let (flows, dtype, device) = (Floats::of(&grad)?.all(), grad.dtype(), grad.device());
        let slopes = if dtype == DataType::Float32 {
            TensorData::from_vec_f32(self.slopes(&flows), device)
        } else {
            TensorData::from_vec_f64(self.slopes(&flows), device)
        };
        let shape = Shape::new(vec![self.runs.count, self.runs.len]);
        let rows = Tensor::new(Arc::new(slopes), shape, dtype, device, false);
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, self.runs.restored(&rows)?)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

impl QuantileBackward {
    /// The gradient of every element, run after run, at `flows`, the
    /// quantiles' own.
    fn slopes<T: Output>(&self, flows: &[f64]) -> Vec<T> {
        let Self { readings, runs, .. } = self;
        let each = readings.len() / runs.count.max(1);
        let mut slopes = vec![T::narrow(0.0); runs.count * runs.len];
        par_out_chunks(
            &mut slopes,
            runs.per_task(TASK) * runs.len,
            &|start, block| {
                let mut shares = Vec::with_capacity(2 * each);
                let mut order = Vec::with_capacity(2 * each);
                for (offset, slopes) in block.chunks_mut(runs.len).enumerate() {
                    let run = start / runs.len + offset;
                    shares.clear();
                    for (quantile, reading) in readings[run * each..][..each].iter().enumerate() {
                        let flow = flows[quantile * runs.count + run];
                        shares.extend(Share::both(reading, flow));
                    }
                    order.clear();
                    order.extend(0..shares.len());
                    // The two elements of one quantile are different ones.
                    if each > 1 {
                        order = ranked(order, &|a, b| shares[a].place.cmp(&shares[b].place));
                    }
                    for same in order.chunk_by(|&a, &b| shares[a].place == shares[b].place) {
                        slopes[shares[same[0]].place] = match same {
                            &[one] => shares[one].slope(),
                            _ => Share::total(same.iter().map(|&share| shares[share])),
                        };
                    }
                }
            },
        );
        slopes
    }
}

/// What an element takes of a quantile's gradient `flow`: `share` of it, or
/// what that leaves of it where `rest`.
#[derive(Clone, Copy)]
struct Share {
    place: usize,
    flow: f64,
    share: f64,
    rest: bool,
}

impl Share {
    /// What the elements of `reading` take of `flow`; there are none where it
    /// read no number.
    fn both(reading: &Reading, flow: f64) -> impl Iterator<Item = Self> {
        let &Reading {
            lower,
            upper,
            share,
        } = reading;
        let of = |place, rest| Self {
            place,
            flow,
            share,
            rest,
        };
        let lower = (!share.is_nan()).then(|| of(lower, true));
        let upper = (share > 0.0).then(|| of(upper, false));
        lower.into_iter().chain(upper)
    }

    /// Whether any part of the flow is the flow itself: a share being more
    /// than nothing and the rest more than nothing too, of an infinity, a
    /// NaN and a zero each is that.
    fn whole(self) -> bool {
        self.flow == 0.0 || !self.flow.is_finite() || self.share == 0.0
    }

    /// The share alone, rounded once.
    fn slope<T: Output>(self) -> T {
        if self.whole() {
            T::narrow(self.flow)
        } else if self.rest {
            lerp_of::<T, false>(self.flow, 0.0, self.share)
        } else {
            lerp_of::<T, false>(0.0, self.flow, self.share)
        }
    }

    /// The sum of the shares, rounded once: a zero is negative where every
    /// share is a negative zero.
    fn total<T: Output>(shares: impl Iterator<Item = Self> + Clone) -> T {
        if shares
            .clone()
            .all(|s| s.flow == 0.0 && s.flow.is_sign_negative())
        {
            return T::narrow(-0.0);
        }
        exact_dot_to(shares.flat_map(|s| {
            let part = if s.rest { -s.flow } else { s.flow };
            let whole = (s.rest || s.whole()).then_some((s.flow, 1.0));
            let part = (!s.whole()).then_some((part, s.share));
            whole.into_iter().chain(part)
        }))
    }
}

/// The place in its run of each run's median: a row for each, of one.
///
/// The median is the number of rank `(n - 1) / 2`, the lower of the middle
/// two where there are two of them, so that it always is one of the
/// elements, and has a place. Where there is none it is the first NaN's.
fn median_places(rows: &Tensor, runs: &Runs, skips_nan: bool) -> Result<Tensor> {
    let readings = Selection {
        keys: Keys::of(Elements::of(rows)?),
        runs,
        qs: &[0.5],
        rule: QuantileRule {
            skips_nan,
            ..QuantileInterpolation::Lower.into()
        },
    }
    .readings();
    let places = readings
        .iter()
        .map(|reading| reading.lower as i64)
        .collect();
    let data = TensorData::from_vec_i64(places, rows.device());
    let shape = Shape::new(vec![runs.count, 1]);
    let (data, dtype) = (Arc::new(data), DataType::Int64);
    Ok(Tensor::new(data, shape, dtype, rows.device(), false))
}

/// The median of `tensor` over one axis, or over all of it.
///
/// Of an even count it is the **lower** of the two middle values, not what
/// lies between them: over an axis the place of the element is reported
/// beside it, and a point between two elements has none. `quantile(0.5)` is
/// the other definition. A NaN in a slice is its median, and the place that
/// of the first of them, so that gathering at the places gives the values in
/// every case. A scalar is its own median, and stands at place 0 along the
/// axis 0 or -1 it is taken to have.
///
/// Over an axis the gradient goes to the element named; over all of the
/// tensor, where none is, every element equal to the median takes an equal
/// part of it.
pub fn median(
    tensor: &Tensor,
    dim: Option<isize>,
    keepdim: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let axes = sliced_axes(dim.map(|d| vec![d]), tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    ensure_non_empty(runs.len, "median")?;
    if tensor.ndim() == 0 {
        let first = Tensor::zeros(Shape::scalar(), DataType::Int64, tensor.device(), false);
        return Ok((tensor.clone(), dim.map(|_| first)));
    }
    let Some(dim) = dim else {
        return Ok((shared_median(tensor, runs, keepdim, false)?, None));
    };
    let shape = runs.output_shape(keepdim);
    let places = median_places(&runs.rows(tensor)?, &runs, false)?;
    let along = places.reshape(runs.output_shape(true))?;
    let mut values = gather(tensor, dim, &along)?;
    if !keepdim {
        values = values.reshape(shape.clone())?;
    }
    Ok((values, Some(places.reshape(shape)?)))
}

/// The median of the numbers of `tensor`, NaN passed over, over one axis,
/// several, or all of it.
///
/// Of an even count the lower of the two middle values, as [`median`]'s is.
/// It takes a list of axes where `median` cannot because it reports no
/// place, which over several axes would be one along none of them; every
/// element equal to the median takes an equal part of its gradient. Of no
/// number at all it is NaN, which an integer tensor cannot say: there an
/// empty slice is refused.
pub fn nanmedian(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let runs = Runs::over(tensor.shape(), &sliced_axes(dim, tensor.ndim())?);
    if !tensor.dtype().is_float() {
        ensure_non_empty(runs.len, "nanmedian")?;
    }
    shared_median(tensor, runs, keepdim, true)
}

/// The median of each of `runs`, its gradient shared among the elements
/// equal to it.
fn shared_median(tensor: &Tensor, runs: Runs, keepdim: bool, skips_nan: bool) -> Result<Tensor> {
    let shape = runs.output_shape(keepdim);
    let values = if runs.len == 0 {
        let nans = vec![f64::NAN; shape.numel()];
        float_tensor(nans, shape, (tensor.dtype(), tensor.device()))?
    } else {
        let rows = runs.rows(tensor)?;
        gather(&rows, 1, &median_places(&rows, &runs, skips_nan)?)?.reshape(shape)?
    };
    if !(tensor.dtype().is_float() && manual_backward_needed(&[tensor])) {
        return Ok(values);
    }
    let backward = MedianBackward {
        input_id: tensor.id(),
        input: tensor.detach(),
        medians: values.detach(),
        runs,
        skips_nan,
    };
    with_grad_fn(values.requires_grad_(true), Arc::new(backward))
}

/// The gradient of medians that name no element.
struct MedianBackward {
    input_id: TensorId,
    input: Tensor,
    medians: Tensor,
    runs: Runs,
    skips_nan: bool,
}

impl GradientFunction for MedianBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
        let Self { input, runs, .. } = self;
        let gradient = if input.numel() == 0 {
            Tensor::zeros(input.shape().clone(), input.dtype(), input.device(), false)
        } else {
            let each = Shape::new(vec![runs.count, 1]);
            let medians = self.medians.reshape(each.clone())?;
            let grad = grad_output.reshape(each)?;
            let rows = runs.rows(input)?;
            let slopes =
                distribute_selection_grad(&rows, &medians, &grad, Some(1), self.skips_nan)?;
            runs.restored(&slopes)?
        };
        let mut gradients = FxHashMap::default();
        accumulate_grad(&mut gradients, self.input_id, gradient)?;
        Ok(gradients)
    }

    fn input_ids(&self) -> &[TensorId] {
        std::slice::from_ref(&self.input_id)
    }
}

#[cfg(test)]
mod tests {
    use super::QuantileInterpolation::*;
    use super::*;
    use crate::device::Device;

    fn floats(values: &[f64], dims: &[usize]) -> Tensor {
        let data = Arc::new(TensorData::from_vec_f64(values.to_vec(), Device::cpu()));
        let shape = Shape::new(dims.to_vec());
        Tensor::new(data, shape, DataType::Float64, Device::cpu(), false)
    }

    fn read(tensor: &Tensor) -> Vec<f64> {
        tensor.data().as_f64_slice().unwrap().to_vec()
    }

    /// What `mode` gives at `q` between two `values`.
    fn between(values: [f64; 2], q: f64, mode: QuantileInterpolation) -> f64 {
        read(&quantile(&floats(&values, &[2]), q, None, false, mode).unwrap())[0]
    }

    /// The gradient of `input` at `flow`, that of `output`.
    fn slopes(input: &Tensor, output: &Tensor, flow: &[f64]) -> Vec<f64> {
        let flow = floats(flow, output.shape().dims());
        let node = output.grad_fn().expect("a gradient is recorded");
        read(&node.backward(&flow).unwrap()[&input.id()])
    }

    #[test]
    fn each_mode_reads_its_own_elements() {
        for (mode, q, value) in [
            (Linear, 0.25, 1.5),
            (Lower, 0.25, 1.0),
            (Higher, 0.25, 3.0),
            (Midpoint, 0.25, 2.0),
            (Nearest, 0.25, 1.0),
            (Nearest, 0.75, 3.0),
            // Halfway, the one of even rank.
            (Nearest, 0.5, 1.0),
        ] {
            assert_eq!(between([1.0, 3.0], q, mode), value, "{mode:?} at {q}");
        }
        // On an element it is that one.
        for mode in [Linear, Lower, Higher, Midpoint, Nearest] {
            assert_eq!(between([3.0, 1.0], 0.0, mode), 1.0, "{mode:?}");
            assert_eq!(between([3.0, 1.0], 1.0, mode), 3.0, "{mode:?}");
        }
        let three = floats(&[5.0, 1.0, 3.0], &[3]);
        let nearest = quantile(&three, 0.75, None, false, Nearest).unwrap();
        assert_eq!(read(&nearest), [5.0]);
    }

    /// A percentile lies where its exact position rounds to, not where a
    /// hundredth of it, rounded, puts it: every whole percent of a hundred
    /// and one numbers is one of them.
    #[test]
    fn a_percentile_lies_at_its_own_position() {
        let percent = |interpolation: QuantileInterpolation| QuantileRule {
            percent: true,
            ..interpolation.into()
        };
        for q in 0..=100u32 {
            for mode in [Linear, Lower, Higher, Midpoint, Nearest] {
                let reading = Reading::of(q.into(), 101, percent(mode));
                assert_eq!(reading, Reading::alone(q as usize), "{mode:?}");
            }
        }
        // Between two of them, as far as it is past the lower: exactly, and
        // to the float64 nearest where that is none.
        let reading = Reading::of(12.5, 4, percent(Linear));
        assert_eq!((reading.lower, reading.upper, reading.share), (0, 1, 0.375));
        let reading = Reading::of(5.0, 4, percent(Linear));
        assert_eq!((reading.lower, reading.upper, reading.share), (0, 1, 0.15));
        assert_eq!(Reading::of(77.7, 1, percent(Linear)), Reading::alone(0));
    }

    /// Beside an infinity all that lies between is that infinity, and between
    /// the two there is nothing.
    #[test]
    fn an_infinite_end_is_all_that_lies_between() {
        let inf = f64::INFINITY;
        for mode in [Linear, Midpoint] {
            assert_eq!(between([-inf, 1.0], 0.5, mode), -inf);
            assert_eq!(between([2.0, inf], 0.5, mode), inf);
            assert_eq!(between([inf, inf], 0.5, mode), inf);
            assert_eq!(between([-inf, -inf], 0.5, mode), -inf);
            assert_eq!(between([1.0, inf], 0.0, mode), 1.0);
            assert_eq!(between([-inf, 1.0], 1.0, mode), 1.0);
            assert!(between([-inf, inf], 0.5, mode).is_nan());
        }
    }

    /// No step on the way from one number to another leaves the range.
    #[test]
    fn numbers_a_range_apart_are_divided_in_range() {
        let top = f64::MAX;
        assert_eq!(between([-top, top], 0.5, Linear), 0.0);
        assert_eq!(between([-top, top], 0.75, Linear), top * 0.5);
        assert_eq!(between([top, top], 0.5, Midpoint), top);
        assert_eq!(between([top * 0.75, top], 0.5, Midpoint), top * 0.875);
    }

    /// Against the exact sixteenths between integers of every size: an
    /// element past 2^53 is taken whole, and what lies between two rounded
    /// once, for int32 to float32.
    #[test]
    fn integers_are_read_exactly() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2_000 {
            let len = 1 + (next() % 9) as usize;
            let values: Vec<i64> = (0..len).map(|_| next() as i64 >> (next() % 60)).collect();
            let narrow: Vec<i32> = values.iter().map(|&v| (v >> 32) as i32).collect();
            let sixteenths = (next() % 17) as usize;
            // The position in sixteenths is whole, and so is the quantile.
            let position = sixteenths * (len - 1);
            let (rank, past) = (position / 16, (position % 16) as i128);
            let exact = |values: &[i64]| {
                let mut values = values.to_vec();
                values.sort_unstable();
                let (lower, upper) = (values[rank], values[(rank + 1).min(len - 1)]);
                16 * i128::from(lower) + past * (i128::from(upper) - i128::from(lower))
            };
            let q = sixteenths as f64 / 16.0;
            let quantile = |data, dtype| {
                let shape = Shape::new(vec![len]);
                let tensor = Tensor::new(Arc::new(data), shape, dtype, Device::cpu(), false);
                quantile(&tensor, q, None, false, Linear).unwrap()
            };
            let wide = quantile(
                TensorData::from_vec_i64(values.clone(), Device::cpu()),
                DataType::Int64,
            );
            let expected = exact(&values) as f64 / 16.0;
            assert_eq!(read(&wide), [expected], "{values:?} at {q}");
            let wide = narrow.iter().map(|&v| v.into()).collect::<Vec<i64>>();
            let expected = exact(&wide) as f32 / 16.0;
            let single = quantile(
                TensorData::from_vec_i32(narrow, Device::cpu()),
                DataType::Int32,
            );
            let single = single.data().as_f32_slice().unwrap();
            assert_eq!(single, [expected], "{wide:?} at {q}");
        }
    }

    /// Of elements equal as numbers, the two zeros among them, the first is
    /// read first, by a value and by its gradient.
    #[test]
    fn equal_elements_are_read_as_they_stand() {
        for (values, zero) in [([-0.0, 0.0, 1.0], -0.0f64), ([0.0, -0.0, 1.0], 0.0)] {
            let input = floats(&values, &[3]).requires_grad_(true);
            let least = quantile(&input, 0.0, None, false, Linear).unwrap();
            assert_eq!(read(&least)[0].to_bits(), zero.to_bits(), "{values:?}");
            assert_eq!(slopes(&input, &least, &[2.0]), [2.0, 0.0, 0.0]);
            let (middle, place) = median(&input, Some(0), false).unwrap();
            assert_eq!(place.unwrap().data().as_i64_slice().unwrap(), [1]);
            assert_eq!(read(&middle)[0].to_bits(), values[1].to_bits());
        }
    }

    /// An element that several quantiles are read from takes the sum of its
    /// shares of their gradients, rounded once, and one that none is read
    /// from takes nothing, whatever the gradient.
    #[test]
    fn shares_of_several_quantiles_are_summed_once() {
        let ulp = f64::EPSILON;
        let input = floats(&[4.0, 1.0, 2.0, 9.0], &[4]).requires_grad_(true);
        let thirds = [1.0 / 3.0; 3];
        let same = quantiles(&input, &thirds, None, false, Linear).unwrap();
        assert_eq!(read(&same), [2.0; 3]);
        // One after another they would all but the first be lost in rounding.
        let flow = [1.0, 0.5 * ulp, 0.25 * ulp];
        assert_eq!(slopes(&input, &same, &flow), [0.0, 0.0, 1.0 + ulp, 0.0]);
        assert_eq!(
            slopes(&input, &same, &[f64::INFINITY; 3]),
            [0.0, 0.0, f64::INFINITY, 0.0]
        );
        // Shares of two, a half and a quarter of the way from 2 to 4.
        let apart = quantiles(&input, &[0.5, 1.25 / 3.0], None, false, Linear).unwrap();
        assert_eq!(read(&apart), [3.0, 2.5]);
        assert_eq!(slopes(&input, &apart, &[8.0, 4.0]), [5.0, 0.0, 7.0, 0.0]);
        // A zero keeps its sign where every share of it is one of its own.
        let zeros = slopes(&input, &apart, &[-0.0, -0.0]);
        assert!(zeros[0].is_sign_negative() && zeros[2].is_sign_negative());
        let zeros = slopes(&input, &apart, &[-0.0, 0.0]);
        assert!(zeros.iter().all(|zero| zero.is_sign_positive()));
    }

    /// A NaN is every quantile of its run, which then has no gradient, and
    /// its median, read at the first of them. Passed over, the numbers left
    /// are read, and of none there is NaN.
    #[test]
    fn a_nan_is_read_or_passed_over() {
        let nan = f64::NAN;
        let input = floats(&[3.0, nan, 1.0, nan, nan, nan], &[2, 3]).requires_grad_(true);
        let rows = Some(vec![1]);
        let all = quantile(&input, 0.5, rows.clone(), false, Linear).unwrap();
        assert!(read(&all).iter().all(|value| value.is_nan()));
        assert_eq!(slopes(&input, &all, &[1.0, 1.0]), [0.0; 6]);
        let (middle, places) = median(&input, Some(1), false).unwrap();
        assert!(read(&middle).iter().all(|value| value.is_nan()));
        assert_eq!(places.unwrap().data().as_i64_slice().unwrap(), [1, 0]);

        let numbers = nanquantile(&input, 0.5, rows.clone(), false, Linear).unwrap();
        assert_eq!(read(&numbers)[0], 2.0);
        assert!(read(&numbers)[1].is_nan());
        let shares = slopes(&input, &numbers, &[4.0, 1.0]);
        assert_eq!(shares, [2.0, 0.0, 2.0, 0.0, 0.0, 0.0]);
        let middle = nanmedian(&input, rows, true).unwrap();
        assert_eq!(
            (middle.shape().dims(), read(&middle)[0]),
            (&[2, 1][..], 1.0)
        );
    }

    /// Over an axis a median is an element and has a place, the lower of two;
    /// over the whole tensor it has none.
    #[test]
    fn a_median_over_an_axis_has_a_place() {
        let input = floats(&[1.0, 3.0, 2.0, 4.0, 6.0, 5.0], &[3, 2]);
        for (dim, values, places, shape) in [
            (0, vec![2.0, 4.0], vec![1, 1], [1, 2].as_slice()),
            (-1, vec![1.0, 2.0, 5.0], vec![0, 0, 1], &[3, 1]),
        ] {
            for keepdim in [true, false] {
                let (median, place) = median(&input, Some(dim), keepdim).unwrap();
                let place = place.unwrap();
                assert_eq!(read(&median), values, "{dim}");
                assert_eq!(place.data().as_i64_slice().unwrap(), places, "{dim}");
                let kept = if keepdim { shape } else { &[values.len()][..] };
                assert_eq!(median.shape().dims(), kept, "{dim}");
                assert_eq!(place.shape().dims(), kept, "{dim}");
            }
        }
        let (all, place) = median(&input, None, false).unwrap();
        assert_eq!((read(&all), all.ndim()), (vec![3.0], 0));
        assert!(place.is_none());
        let (all, _) = median(&input, None, true).unwrap();
        assert_eq!(all.shape().dims(), [1, 1]);
    }

    /// A scalar is a slice of its one element: every order statistic of it,
    /// along the axis 0 or -1 a slice has or over no axes, which is the
    /// element itself and takes all of the gradient.
    #[test]
    fn a_scalar_is_its_own_quantiles() {
        let scalar = floats(&[3.0], &[]).requires_grad_(true);
        for dims in [None, Some(vec![0]), Some(vec![-1]), Some(vec![])] {
            for keepdim in [false, true] {
                let one = quantile(&scalar, 0.3, dims.clone(), keepdim, Linear).unwrap();
                assert_eq!((read(&one), one.ndim()), (vec![3.0], 0), "{dims:?}");
                assert_eq!(slopes(&scalar, &one, &[2.0]), [2.0], "{dims:?}");
                let two = quantiles(&scalar, &[0.0, 1.0], dims.clone(), keepdim, Linear).unwrap();
                assert_eq!(two.shape().dims(), [2], "{dims:?}");
                let middle = nanmedian(&scalar, dims.clone(), keepdim).unwrap();
                assert_eq!((read(&middle), middle.ndim()), (vec![3.0], 0), "{dims:?}");
            }
        }
        for dim in [0, -1] {
            let (middle, place) = median(&scalar, Some(dim), true).unwrap();
            let place = place.unwrap();
            assert_eq!((read(&middle), middle.ndim()), (vec![3.0], 0));
            assert_eq!(place.data().as_i64_slice().unwrap(), [0]);
            assert_eq!(place.ndim(), 0);
        }
        assert!(median(&scalar, None, false).unwrap().1.is_none());
        assert!(median(&scalar, Some(1), false).is_err());
        assert!(quantile(&scalar, 0.5, Some(vec![-2]), false, Linear).is_err());
    }

    /// Several quantiles stand along an axis of their own in front of those
    /// left, and a single one asked for as several does too.
    #[test]
    fn several_quantiles_have_an_axis_in_front() {
        let input = floats(&[1.0, 3.0, 2.0, 4.0, 6.0, 5.0], &[2, 3]);
        for (dims, keepdim, shape) in [
            (Some(vec![1]), true, vec![2, 2, 1]),
            (Some(vec![1]), false, vec![2, 2]),
            (Some(vec![0]), true, vec![2, 1, 3]),
            (None, true, vec![2, 1, 1]),
            (None, false, vec![2]),
        ] {
            let both = quantiles(&input, &[0.5, 0.25], dims.clone(), keepdim, Linear).unwrap();
            assert_eq!(both.shape().dims(), shape, "{dims:?}");
            let each: Vec<f64> = [0.5, 0.25]
                .iter()
                .flat_map(|&q| read(&quantile(&input, q, dims.clone(), keepdim, Linear).unwrap()))
                .collect();
            assert_eq!(read(&both), each, "{dims:?}");
        }
        let rows = quantiles(&input, &[0.5, 0.25], Some(vec![1]), false, Linear).unwrap();
        assert_eq!(read(&rows), [2.0, 5.0, 1.5, 4.5]);
        let one = quantiles(&input, &[0.5], None, false, Linear).unwrap();
        assert_eq!((one.shape().dims(), read(&one)[0]), (&[1][..], 3.5));
    }

    /// Only what is reduced to one has to hold something.
    #[test]
    fn only_the_reduced_axes_have_to_hold_something() {
        let empty = floats(&[], &[3, 0, 2]);
        for (dim, held) in [
            (None, false),
            (Some(1), false),
            (Some(-2), false),
            (Some(0), true),
            (Some(2), true),
            (Some(3), false),
        ] {
            assert_eq!(median(&empty, dim, false).is_ok(), held, "{dim:?}");
            let dims = dim.map(|d| vec![d]);
            let quantile = quantile(&empty, 0.5, dims, false, Linear);
            assert_eq!(quantile.is_ok(), held, "{dim:?}");
        }
        let none = nanmedian(&empty, Some(vec![1]), false).unwrap();
        assert_eq!(none.shape().dims(), [3, 2]);
        assert!(read(&none).iter().all(|value| value.is_nan()));
    }

    /// Quantiles enough that the run is sorted for them are those that a
    /// selection finds one at a time, over long runs and short ones.
    #[test]
    fn a_sort_reads_what_a_selection_does() {
        let count = 3 * 997;
        let values: Vec<f64> = (0..count).map(|i| ((i * 7919) % 499) as f64).collect();
        let input = floats(&values, &[3, 997]);
        let qs: Vec<f64> = (0..150).map(|i| f64::from(i) / 149.0).collect();
        for dims in [None, Some(vec![1]), Some(vec![0])] {
            let sorted = quantiles(&input, &qs, dims.clone(), false, Linear).unwrap();
            let each = sorted.numel() / qs.len();
            for (sorted, &q) in read(&sorted).chunks(each).zip(&qs).step_by(7) {
                let selected = quantile(&input, q, dims.clone(), false, Linear).unwrap();
                assert_eq!(sorted, read(&selected), "{dims:?} at {q}");
            }
        }
    }
}
