// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Asking which values are there, and which is there most.
//!
//! `unique` collapses a tensor to the distinct values in it, `unique_consecutive`
//! collapses only adjacent runs, and `mode` reports the value that occurs most
//! often along an axis. All three are the same walk over runs of equal elements;
//! `unique` sorts first so that equal values become adjacent, `mode` sorts and
//! keeps the longest run instead of all of them, and `unique_consecutive` does
//! not sort at all.
//!
//! None of it composes. Counting distinct values needs either a sort or a hash,
//! and no arrangement of the arithmetic and reduction operations here performs
//! either.
//!
//! ## What equality means here
//!
//! `PartialOrd` is not enough, and this is the whole numerical content of the
//! module. `NaN` is not ordered against anything, so a comparison sort over raw
//! `partial_cmp` has no defined result; and `NaN != NaN`, so a run detector over
//! `==` would emit every `NaN` in the input as its own distinct value. Both are
//! fixed by one comparison that puts `NaN` after every number and calls it equal
//! to itself -- which is what makes `unique([nan, 1.0, nan])` answer
//! `[1.0, nan]` rather than `[1.0, nan, nan]`.
//!
//! None of these is differentiable. `unique` returns a subset of its input, and
//! which subset changes discontinuously as values collide; `mode` returns a
//! value that jumps to another as counts cross. There is no derivative to hand
//! back, so they detach.

use crate::ops::order::{
    Entry, bool_key, float_key32, float_key64, int_key32, int_key64, pack32, pack64,
    sorts_in_parallel,
};
use crate::{
    error::{MinitensorError, Result},
    ops::map::{outputs_per_task, par_out_chunks2},
    ops::util::normalize_dim,
    tensor::{DataType, Shape, Tensor, TensorData},
};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::Arc;

/// An element that can be put in a total order even when its type cannot.
trait Orderable: Copy + PartialOrd {
    /// Whether this value is outside the ordering its own type provides.
    fn unordered(self) -> bool {
        false
    }
}

impl Orderable for f32 {
    fn unordered(self) -> bool {
        self.is_nan()
    }
}
impl Orderable for f64 {
    fn unordered(self) -> bool {
        self.is_nan()
    }
}
impl Orderable for i32 {}
impl Orderable for i64 {}
impl Orderable for bool {}
// The keys themselves, so [`walk_runs`] can find runs of equal values in a
// lane that was ordered by key rather than by value -- equal keys and equal
// values are the same runs, since the key folds `NaN` together and both zeros
// together exactly as [`compare`] does.
impl Orderable for u32 {}
impl Orderable for u64 {}

/// The total order the sorting and the run detection both use.
///
/// `NaN` sorts after every number and equals itself. Neither is what floating
/// point says; both are what a caller asking "which values are in here" means.
fn compare<T: Orderable>(left: T, right: T) -> Ordering {
    match (left.unordered(), right.unordered()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => left.partial_cmp(&right).unwrap_or(Ordering::Equal),
    }
}

/// Walk the runs of equal values in `values`, handing each to `visit` as the
/// half-open range it occupies.
///
/// The one piece of machinery all three operations are made of. On a sorted
/// slice a run is every occurrence of a value; on an unsorted one it is only
/// the adjacent occurrences, which is exactly the difference between `unique`
/// and `unique_consecutive`.
fn walk_runs<T: Orderable, F: FnMut(usize, usize)>(values: &[T], mut visit: F) {
    let mut start = 0;
    while start < values.len() {
        let mut stop = start + 1;
        while stop < values.len() && compare(values[start], values[stop]) == Ordering::Equal {
            stop += 1;
        }
        visit(start, stop);
        start = stop;
    }
}

/// Build a tensor of `int64` from a vector.
fn indices_tensor(values: Vec<i64>, shape: Shape, device: crate::device::Device) -> Result<Tensor> {
    let mut data = TensorData::zeros_on_device(values.len(), DataType::Int64, device);
    if !values.is_empty() {
        let slice = data
            .as_i64_slice_mut()
            .ok_or_else(|| MinitensorError::internal_error("unique: output is not int64"))?;
        slice.copy_from_slice(&values);
    }
    Ok(Tensor::new(
        Arc::new(data),
        shape,
        DataType::Int64,
        device,
        false,
    ))
}

/// The distinct values, and whichever of the three extras was asked for: where
/// each first occurred, which distinct value each input element was, and how
/// many times each occurred -- in that order.
pub type UniqueParts = (Tensor, Option<Tensor>, Option<Tensor>, Option<Tensor>);

/// What a caller asked to be told, beyond the values themselves.
#[derive(Clone, Copy, Default)]
pub struct UniqueWanted {
    /// Where each distinct value first occurred in the input.
    pub index: bool,
    pub inverse: bool,
    pub counts: bool,
}

/// The distinct values of `tensor`, ascending, with `NaN` last and collapsed.
///
/// The input is flattened: this is a question about which values occur, not
/// about where. `inverse` gives, for every element of the input and in its
/// shape, the position of its value in the output -- so indexing the output by
/// it rebuilds the input. `counts` gives how many times each distinct value
/// occurred.
pub fn unique(tensor: &Tensor, wanted: UniqueWanted) -> Result<UniqueParts> {
    run_lengths(tensor, wanted, true)
}

/// The distinct values of *adjacent* runs, in the order they appear.
///
/// Nothing is sorted, so a value that recurs after something else appears
/// again. This is the operation you want after a sort you did yourself, or on a
/// sequence where the order carries meaning -- run-length encoding a label
/// sequence, for instance, where `unique` would destroy the very thing being
/// encoded.
pub fn unique_consecutive(tensor: &Tensor, wanted: UniqueWanted) -> Result<UniqueParts> {
    run_lengths(tensor, wanted, false)
}

/// Both flavours of `unique`, which differ only in whether the walk is over the
/// input or over its sorted order.
///
/// Every dtype is walked as its order key (see `order::float_key32` and its
/// neighbours): an integer of the dtype's own width that sorts as the values
/// do and folds together exactly the values the comparison here calls equal,
/// `-0.0` with `0.0` and every NaN with every other. So a run of equal values
/// is a run of equal keys, and two widths of walk serve the five dtypes.
///
/// A key cannot say which member of a folded group the input held, so each
/// distinct value is the first occurrence of its group, read back out of the
/// input: the zero reported is `-0.0` if a `-0.0` came first, and the NaN
/// carries the first NaN's own bits.
fn run_lengths(tensor: &Tensor, wanted: UniqueWanted, sorted: bool) -> Result<UniqueParts> {
    let contiguous = tensor.contiguous()?;
    let data = contiguous.data();
    let device = tensor.device();
    let missing = || MinitensorError::internal_error("unique: dtype does not match the input");
    let (values, extras) = match tensor.dtype() {
        DataType::Float32 => {
            let input = data.as_f32_slice().ok_or_else(missing)?;
            let (firsts, extras) = runs(
                input.iter().map(|&v| float_key32(v)).collect(),
                wanted,
                sorted,
            );
            let values = float_values(firsts, input, |key: u32| {
                f32::from_bits(if key >> 31 == 1 {
                    key ^ (1 << 31)
                } else {
                    !key
                })
            });
            (
                TensorData::from_vec::<f32>(values, DataType::Float32, device),
                extras,
            )
        }
        DataType::Float64 => {
            let input = data.as_f64_slice().ok_or_else(missing)?;
            let (firsts, extras) = runs(
                input.iter().map(|&v| float_key64(v)).collect(),
                wanted,
                sorted,
            );
            let values = float_values(firsts, input, |key: u64| {
                f64::from_bits(if key >> 63 == 1 {
                    key ^ (1 << 63)
                } else {
                    !key
                })
            });
            (
                TensorData::from_vec::<f64>(values, DataType::Float64, device),
                extras,
            )
        }
        DataType::Int32 => {
            let input = data.as_i32_slice().ok_or_else(missing)?;
            let (firsts, extras) = runs(
                input.iter().map(|&v| int_key32(v)).collect(),
                wanted,
                sorted,
            );
            let values = firsts.read(input, |key| (key ^ (1 << 31)) as i32);
            (
                TensorData::from_vec::<i32>(values, DataType::Int32, device),
                extras,
            )
        }
        DataType::Int64 => {
            let input = data.as_i64_slice().ok_or_else(missing)?;
            let (firsts, extras) = runs(
                input.iter().map(|&v| int_key64(v)).collect(),
                wanted,
                sorted,
            );
            let values = firsts.read(input, |key| (key ^ (1 << 63)) as i64);
            (
                TensorData::from_vec::<i64>(values, DataType::Int64, device),
                extras,
            )
        }
        DataType::Bool => {
            let input = data.as_bool_slice().ok_or_else(missing)?;
            let (firsts, extras) =
                runs(input.iter().map(|&v| bool_key(v)).collect(), wanted, sorted);
            let values = firsts.read(input, |key| key != 0);
            (
                TensorData::from_vec::<bool>(values, DataType::Bool, device),
                extras,
            )
        }
    };
    let (first, inverse, counts) = extras;
    let distinct = Shape::new(vec![values.len()]);
    let values = Tensor::new(
        Arc::new(values),
        distinct.clone(),
        tensor.dtype(),
        device,
        false,
    );
    let index = first
        .map(|first| indices_tensor(first, distinct.clone(), device))
        .transpose()?;
    let inverse = inverse
        .map(|inverse| indices_tensor(inverse, tensor.shape().clone(), device))
        .transpose()?;
    let counts = counts
        .map(|counts| indices_tensor(counts, distinct, device))
        .transpose()?;
    Ok((values, index, inverse, counts))
}

/// Where each distinct value first occurred, which distinct value each input
/// element was, and how many times each occurred: whichever was asked for.
type Extras = (Option<Vec<i64>>, Option<Vec<i64>>, Option<Vec<i64>>);

/// The first element of each run: where it sat in the input, when the walk
/// knows, and its key otherwise.
enum Firsts<K> {
    At(Vec<usize>),
    Keyed(Vec<K>),
}

impl<K: Copy> Firsts<K> {
    /// Each run's value: read out of the input where its position is known,
    /// and rebuilt from its key by `unkey` where it is not.
    fn read<T: Copy>(self, input: &[T], unkey: impl Fn(K) -> T) -> Vec<T> {
        match self {
            Firsts::At(positions) => positions.iter().map(|&at| input[at]).collect(),
            Firsts::Keyed(keys) => keys.iter().map(|&key| unkey(key)).collect(),
        }
    }
}

/// The distinct floats, as [`Firsts::read`] gives them -- except that a value
/// rebuilt from a key is that key's one stand-in, where the key folded several
/// values together, so the zero and the NaN are then made the first zero and
/// the first NaN of the input, bit for bit.
fn float_values<T: num_traits::Float, K: Copy>(
    firsts: Firsts<K>,
    input: &[T],
    unkey: impl Fn(K) -> T,
) -> Vec<T> {
    let rebuilt = matches!(firsts, Firsts::Keyed(_));
    let mut values = firsts.read(input, unkey);
    if rebuilt {
        let zero = values.partition_point(|&value| value < T::zero());
        if values.get(zero).is_some_and(|value| value.is_zero())
            && let Some(&first) = input.iter().find(|value| value.is_zero())
        {
            values[zero] = first;
        }
        if let Some(last) = values.last_mut().filter(|value| value.is_nan())
            && let Some(&first) = input.iter().find(|value| value.is_nan())
        {
            *last = first;
        }
    }
    values
}

/// An order key of one of the two widths.
trait Key: Copy + Ord + Send + Sync {
    /// The runs of `keys` once sorted with their positions: where each run
    /// first occurred, and what `wanted` asks for.
    fn positioned(keys: &[Self], wanted: UniqueWanted) -> (Vec<usize>, Extras);
}

impl Key for u32 {
    fn positioned(keys: &[u32], wanted: UniqueWanted) -> (Vec<usize>, Extras) {
        // Eight bytes an entry while every position fits below the key, as in
        // the tensor sort; sixteen past that.
        if keys.len() <= u32::MAX as usize {
            positioned_runs(
                keys.iter()
                    .zip(0..)
                    .map(|(&key, at)| pack32(key, at))
                    .collect(),
                wanted,
            )
        } else {
            let entries = keys
                .iter()
                .zip(0..)
                .map(|(&key, at)| pack64(u64::from(key), at));
            positioned_runs(entries.collect(), wanted)
        }
    }
}

impl Key for u64 {
    fn positioned(keys: &[u64], wanted: UniqueWanted) -> (Vec<usize>, Extras) {
        positioned_runs(
            keys.iter()
                .zip(0..)
                .map(|(&key, at)| pack64(key, at))
                .collect(),
            wanted,
        )
    }
}

/// The runs of `keys` -- in input order, or sorted -- as each run's first
/// element and whatever `wanted` asks for.
///
/// Sorting puts equal values next to each other, which is the only thing
/// separating this from the consecutive form. Positions go through the sort
/// only where an index or the inverse map is wanted, since nothing else reads
/// them: sorting a permutation that is then discarded cost `unique` over two
/// million floats ten times what sorting the keys themselves does.
fn runs<K: Key>(mut keys: Vec<K>, wanted: UniqueWanted, sorted: bool) -> (Firsts<K>, Extras) {
    if sorted && (wanted.index || wanted.inverse) {
        let (firsts, extras) = K::positioned(&keys, wanted);
        return (Firsts::At(firsts), extras);
    }
    if sorted {
        if sorts_in_parallel(std::mem::size_of_val(keys.as_slice())) {
            crate::parallel::install(|| keys.par_sort_unstable());
        } else {
            keys.sort_unstable();
        }
    }
    let count = keys.len();
    let mut starts = Vec::new();
    let mut counts = Vec::new();
    let mut inverse = vec![0i64; if wanted.inverse { count } else { 0 }];
    let mut start = 0;
    while start < count {
        let mut stop = start + 1;
        while stop < count && keys[stop] == keys[start] {
            stop += 1;
        }
        if wanted.inverse {
            inverse[start..stop].fill(starts.len() as i64);
        }
        // A tensor of all-distinct values has one count per element, which
        // is a buffer the size of the input to build and throw away when
        // nobody asked for the counts.
        if wanted.counts {
            counts.push((stop - start) as i64);
        }
        starts.push(start);
        start = stop;
    }
    let index = wanted
        .index
        .then(|| starts.iter().map(|&at| at as i64).collect());
    let extras = (
        index,
        wanted.inverse.then_some(inverse),
        wanted.counts.then_some(counts),
    );
    if sorted {
        (
            Firsts::Keyed(starts.iter().map(|&at| keys[at]).collect()),
            extras,
        )
    } else {
        (Firsts::At(starts), extras)
    }
}

/// The runs of `entries` -- keys packed above their positions, as the tensor
/// sort packs them -- once sorted: where each run first occurred, and what
/// `wanted` asks for.
///
/// The position below the key orders a run's members by where they sat, so
/// the first entry of a run is its first occurrence, and no two entries tie:
/// the answer is the same however the sort happens to split.
fn positioned_runs<E: Entry>(mut entries: Vec<E>, wanted: UniqueWanted) -> (Vec<usize>, Extras) {
    if sorts_in_parallel(std::mem::size_of_val(entries.as_slice())) {
        crate::parallel::sort_unstable_by(&mut entries, E::cmp);
    } else {
        entries.sort_unstable();
    }
    let count = entries.len();
    let mut firsts = Vec::new();
    let mut counts = Vec::new();
    let mut inverse = vec![0i64; if wanted.inverse { count } else { 0 }];
    let mut start = 0;
    while start < count {
        let key = entries[start].key();
        let mut stop = start + 1;
        while stop < count && entries[stop].key() == key {
            stop += 1;
        }
        if wanted.inverse {
            for entry in &entries[start..stop] {
                inverse[entry.position()] = firsts.len() as i64;
            }
        }
        if wanted.counts {
            counts.push((stop - start) as i64);
        }
        firsts.push(entries[start].position());
        start = stop;
    }
    let index = wanted
        .index
        .then(|| firsts.iter().map(|&at| at as i64).collect());
    (
        firsts,
        (
            index,
            wanted.inverse.then_some(inverse),
            wanted.counts.then_some(counts),
        ),
    )
}

/// The value occurring most often along `dim`, and where it is.
///
/// Ties go to the smaller value, and the index reported is the *first* position
/// along `dim` holding it. Both are choices rather than consequences -- a tie
/// has no natural winner and a repeated value has no natural occurrence -- so
/// both are fixed here and tested, which is better than leaving them to fall out
/// of whatever the sort happened to do.
pub fn mode(tensor: &Tensor, dim: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
    if tensor.ndim() == 0 {
        return Err(MinitensorError::invalid_operation(
            "mode requires a tensor with at least one dimension",
        ));
    }
    let axis = normalize_dim(dim, tensor.ndim())?;
    let dims = tensor.shape().dims().to_vec();
    let width = dims[axis];
    if width == 0 {
        return Err(MinitensorError::invalid_operation(
            "mode: the axis being reduced is empty, so there is no value to report",
        ));
    }

    // The axis being reduced goes last, which leaves the others in their
    // original order and makes each lane contiguous. An index along the axis is
    // unchanged by that move, so the answer needs no translating back.
    let mut order: Vec<isize> = (0..tensor.ndim() as isize)
        .filter(|&d| d != axis as isize)
        .collect();
    order.push(axis as isize);
    let arranged = crate::ops::shape_ops::permute(tensor, order)?.contiguous()?;
    let lanes = tensor.numel() / width;

    let mut reduced: Vec<usize> = dims.clone();
    reduced.remove(axis);
    let value_shape = Shape::new(if keepdim {
        let mut kept = dims.clone();
        kept[axis] = 1;
        kept
    } else {
        reduced.clone()
    });

    let device = tensor.device();
    let mut values = TensorData::zeros_on_device(lanes, tensor.dtype(), device);
    let mut positions = vec![0i64; lanes];

    // One long lane has nothing to spread across lanes, so it is sorted inside
    // itself instead -- the same choice the tensor sort makes, and for the same
    // reason: `mode` of a two-million-element vector is one output, so the band
    // split below hands the whole sort to a single core. That took 248ms.
    let spread = lanes < crate::parallel::current_num_threads();

    macro_rules! reduce {
        ($accessor:ident, $accessor_mut:ident, $key:expr) => {{
            let source = arranged.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error("mode: dtype does not match the input")
            })?;
            let out = values.$accessor_mut().ok_or_else(|| {
                MinitensorError::internal_error("mode: dtype does not match the output")
            })?;
            let key = $key;
            // One lane is one output, and each sorts a copy of its own row:
            // the lanes never touch, so they are handed out a band at a time
            // sized by what one of them costs.
            par_out_chunks2(
                out,
                &mut positions,
                outputs_per_task(width),
                &|start, values_chunk, positions_chunk| {
                    let mut lane = Vec::with_capacity(width);
                    for (offset, (value_out, position_out)) in values_chunk
                        .iter_mut()
                        .zip(positions_chunk.iter_mut())
                        .enumerate()
                    {
                        let index = start + offset;
                        let row = &source[index * width..(index + 1) * width];
                        // Ordered by key rather than by value: the runs are the
                        // same ones, and an integer comparison has none of the
                        // branches the value comparison needs.
                        lane.clear();
                        lane.extend(row.iter().copied().map(key));
                        if spread && sorts_in_parallel(std::mem::size_of_val(lane.as_slice())) {
                            crate::parallel::install(|| lane.par_sort_unstable());
                        } else {
                            lane.sort_unstable();
                        }

                        // Ascending, so the first run of maximal length is the
                        // one holding the smallest of the tied values.
                        let (mut best, mut longest) = (lane[0], 0usize);
                        walk_runs(&lane, |from, to| {
                            if to - from > longest {
                                longest = to - from;
                                best = lane[from];
                            }
                        });
                        // Read the value back out of the row rather than
                        // inverting the key: a key folds every `NaN` together
                        // and both zeros together, and the caller's own bits
                        // are the answer.
                        let at = row
                            .iter()
                            .position(|value| key(*value) == best)
                            .unwrap_or(0);
                        *value_out = row[at];
                        *position_out = at as i64;
                    }
                },
            );
        }};
    }
    match tensor.dtype() {
        DataType::Float32 => reduce!(as_f32_slice, as_f32_slice_mut, float_key32),
        DataType::Float64 => reduce!(as_f64_slice, as_f64_slice_mut, float_key64),
        DataType::Int32 => reduce!(as_i32_slice, as_i32_slice_mut, int_key32),
        DataType::Int64 => reduce!(as_i64_slice, as_i64_slice_mut, int_key64),
        DataType::Bool => reduce!(as_bool_slice, as_bool_slice_mut, bool_key),
    }

    Ok((
        Tensor::new(
            Arc::new(values),
            value_shape.clone(),
            tensor.dtype(),
            device,
            false,
        ),
        indices_tensor(positions, value_shape, device)?,
    ))
}
