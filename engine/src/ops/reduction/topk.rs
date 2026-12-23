// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The largest or the smallest few elements along an axis, and where they are.
//!
//! An element goes through the selection as its order key above its position
//! ([`Entry`]), the key complemented where the largest are asked for, so that
//! what is wanted are the least entries: NaN above every number, and ties by
//! the first position whichever end is asked for. No kernel sees an element's
//! own type, only one of the two widths of an entry. The values are then what
//! gathering at the positions gives, and so is their gradient.

use super::{
    elements_impl::{Elements, Keys},
    runs_impl::Runs,
};
use crate::{
    error::{MinitensorError, Result},
    ops::{map::par_out_chunks, order::Entry, shape_ops::gather, util::normalize_dim},
    tensor::{DataType, Shape, Tensor, TensorData},
};
use std::sync::Arc;

/// The most bytes of entries a scan keeps: what the second level of cache of
/// most machines holds.
const HEAP: usize = 256 << 10;

/// Elements a task takes at least.
const TASK: usize = 1 << 13;

/// The `k` largest elements of each slice of `tensor` along `dim`, the last
/// axis for `None`, or its `k` smallest, and their positions in the slice.
///
/// They come in order, the first of equal ones first, where `sorted` asks for
/// it, and in no particular one otherwise. A NaN is above every number: the
/// first of the largest and the last of the smallest. A scalar is a slice of
/// one element.
pub fn topk(
    tensor: &Tensor,
    k: usize,
    dim: Option<isize>,
    largest: bool,
    sorted: bool,
) -> Result<(Tensor, Tensor)> {
    let line;
    let tensor = if tensor.ndim() == 0 {
        line = tensor.reshape(Shape::new(vec![1]))?;
        &line
    } else {
        tensor
    };
    let axis = normalize_dim(dim.unwrap_or(-1), tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &[axis]);
    if k > runs.len {
        return Err(MinitensorError::invalid_argument(format!(
            "topk() takes at most the {} elements of dimension {axis}, got k = {k}",
            runs.len
        )));
    }
    let mut places = vec![0i64; runs.count * k];
    if !places.is_empty() {
        let rows = runs.rows(tensor)?;
        let mut keys = Keys::of(Elements::of(&rows)?);
        if largest {
            keys = keys.descending();
        }
        let selection = Selection {
            keys,
            runs: &runs,
            k,
            sorted,
        };
        if keys.fit_u64(runs.len) {
            selection.places::<u64>(&mut places);
        } else {
            selection.places::<u128>(&mut places);
        }
    }
    let places = Tensor::new(
        Arc::new(TensorData::from_vec_i64(places, tensor.device())),
        Shape::new(vec![runs.count, k]),
        DataType::Int64,
        tensor.device(),
        false,
    );
    let mut dims = tensor.shape().dims().to_vec();
    dims[axis] = k;
    let indices = Runs::over(&Shape::new(dims), &[axis]).restored(&places)?;
    Ok((gather(tensor, axis as isize, &indices)?, indices))
}

/// A selection of the `k` least keys of each run.
struct Selection<'a> {
    keys: Keys<'a>,
    runs: &'a Runs,
    k: usize,
    sorted: bool,
}

impl Selection<'_> {
    /// The positions of each run's, `k` of them after those of the run before.
    ///
    /// A scan that keeps the best `k` so far reads the run once and writes
    /// nothing else, and past the first few thousand elements hardly one more
    /// is kept. That wins while what it keeps stays in cache and is a small
    /// part of the run; past that every element is packed, and the `k`
    /// least are selected.
    fn places<E: Entry>(&self, out: &mut [i64]) {
        let Self { runs, k, .. } = *self;
        let scans = k * size_of::<E>() <= HEAP && k * 8 <= runs.len;
        par_out_chunks(out, runs.per_task(TASK) * k, &|start, block| {
            let mut entries: Vec<E> = Vec::with_capacity(if scans { k } else { runs.len });
            for (run, places) in (start / k..).zip(block.chunks_mut(k)) {
                if scans {
                    self.scan(run * runs.len, &mut entries);
                } else {
                    self.select(run * runs.len, &mut entries);
                }
                for (place, entry) in places.iter_mut().zip(&entries) {
                    *place = entry.position() as i64;
                }
            }
        });
    }

    /// The `k` least entries of the run that begins at `first`, in order,
    /// from one pass over it: the greatest of those kept stands first of
    /// them, for the next element to be set against.
    fn scan<E: Entry>(&self, first: usize, kept: &mut Vec<E>) {
        self.keys.pack(first, self.k, kept);
        for root in (0..self.k / 2).rev() {
            sift_down(kept, root);
        }
        self.keys
            .blocks(first, self.k..self.runs.len, |from, keys| {
                let mut most = kept[0].key();
                for (place, &key) in (from..).zip(keys) {
                    // One with the same key stands after it.
                    if key < most {
                        kept[0] = E::pack(key, place);
                        sift_down(kept, 0);
                        most = kept[0].key();
                    }
                }
            });
        kept.sort_unstable();
    }

    /// The `k` least entries of the run that begins at `first`, selected from
    /// them all.
    fn select<E: Entry>(&self, first: usize, entries: &mut Vec<E>) {
        self.keys.pack(first, self.runs.len, entries);
        if self.k < self.runs.len {
            entries.select_nth_unstable(self.k - 1);
            entries.truncate(self.k);
        }
        if self.sorted {
            entries.sort_unstable();
        }
    }
}

/// Puts the entry at `root` in its place below, in a heap whose every entry
/// is above the two after it.
fn sift_down<E: Entry>(heap: &mut [E], mut root: usize) {
    loop {
        let left = 2 * root + 1;
        let Some(children) = heap.get(left..) else {
            return;
        };
        let greater = match *children {
            [a, b, ..] => left + usize::from(b > a),
            [_] => left,
            [] => return,
        };
        if heap[greater] <= heap[root] {
            return;
        }
        heap.swap(root, greater);
        root = greater;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use std::cmp::Ordering;

    fn tensor(data: TensorData, dtype: DataType, dims: &[usize]) -> Tensor {
        let shape = Shape::new(dims.to_vec());
        Tensor::new(Arc::new(data), shape, dtype, Device::cpu(), false)
    }

    /// The positions sorting `values` by `compare` and then by position puts
    /// first, the greatest first where `largest`.
    fn first_of<T: Copy>(
        values: &[T],
        k: usize,
        largest: bool,
        compare: fn(T, T) -> Ordering,
    ) -> Vec<i64> {
        let mut places: Vec<usize> = (0..values.len()).collect();
        places.sort_by(|&a, &b| {
            let order = compare(values[a], values[b]);
            if largest { order.reverse() } else { order }
        });
        places[..k].iter().map(|&place| place as i64).collect()
    }

    /// The order the documentation gives a float: NaN of any sign above every
    /// number and equal to any other NaN, the two zeros equal.
    fn float_order(a: f64, b: f64) -> Ordering {
        (a.is_nan().cmp(&b.is_nan())).then(a.partial_cmp(&b).unwrap_or(Ordering::Equal))
    }

    fn positions(values: &Tensor, k: usize, largest: bool, sorted: bool) -> Vec<i64> {
        let (_, places) = topk(values, k, Some(0), largest, sorted).unwrap();
        places.data().as_i64_slice().unwrap().to_vec()
    }

    /// Every corner of the float order, several of each, by a scan that keeps
    /// the best few and by a selection of them all.
    #[test]
    fn the_answer_is_a_stable_sorts_first_few() {
        let corners = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7f80_0001),
        ];
        let narrow: Vec<f32> = (0..700)
            .map(|i| corners[i * i % 31 % corners.len()])
            .collect();
        let wide: Vec<f64> = narrow.iter().map(|&value| value.into()).collect();
        let whole: Vec<i32> = (0..700)
            .map(|i| [i32::MIN, -7, 0, 7, i32::MAX][i * i % 5])
            .collect();
        let long: Vec<i64> = whole.iter().map(|&v| i64::from(v) << 31 | 1).collect();
        let truth: Vec<bool> = whole.iter().map(|&v| v > 0).collect();
        let cpu = Device::cpu();
        let floats = tensor(
            TensorData::from_vec_f32(narrow, cpu),
            DataType::Float32,
            &[700],
        );
        let doubles = tensor(
            TensorData::from_vec_f64(wide.clone(), cpu),
            DataType::Float64,
            &[700],
        );
        let ints = tensor(
            TensorData::from_vec_i32(whole.clone(), cpu),
            DataType::Int32,
            &[700],
        );
        let longs = tensor(
            TensorData::from_vec_i64(long.clone(), cpu),
            DataType::Int64,
            &[700],
        );
        let bools = tensor(
            TensorData::from_vec_bool(truth.clone(), cpu),
            DataType::Bool,
            &[700],
        );
        for k in [1, 3, 87, 88, 300, 699, 700] {
            for largest in [false, true] {
                let expected = first_of(&wide, k, largest, float_order);
                assert_eq!(
                    positions(&floats, k, largest, true),
                    expected,
                    "float32 {k} {largest}"
                );
                assert_eq!(
                    positions(&doubles, k, largest, true),
                    expected,
                    "float64 {k} {largest}"
                );
                let expected = first_of(&whole, k, largest, |a, b| a.cmp(&b));
                assert_eq!(
                    positions(&ints, k, largest, true),
                    expected,
                    "int32 {k} {largest}"
                );
                let expected = first_of(&long, k, largest, |a, b| a.cmp(&b));
                assert_eq!(
                    positions(&longs, k, largest, true),
                    expected,
                    "int64 {k} {largest}"
                );
                let expected = first_of(&truth, k, largest, |a, b| a.cmp(&b));
                assert_eq!(
                    positions(&bools, k, largest, true),
                    expected,
                    "bool {k} {largest}"
                );
            }
        }
    }

    /// Unsorted, the same elements in some order; and each slice its own,
    /// whether its axis is the first, the last or one between.
    #[test]
    fn a_slice_along_any_axis_has_its_own_answer() {
        for [outer, len, inner] in [[1, 41, 12], [3, 41, 4], [12, 41, 1]] {
            let values: Vec<f64> = (0..outer * len * inner)
                .map(|i| ((i * 37) % 101) as f64)
                .collect();
            let data = TensorData::from_vec_f64(values.clone(), Device::cpu());
            let all = tensor(data, DataType::Float64, &[outer, len, inner]);
            for (k, sorted) in [(1, true), (5, true), (30, true), (5, false), (30, false)] {
                let (taken, places) = topk(&all, k, Some(1), true, sorted).unwrap();
                assert_eq!(taken.shape().dims(), [outer, k, inner]);
                assert_eq!(places.shape().dims(), [outer, k, inner]);
                let taken = taken.data().as_f64_slice().unwrap().to_vec();
                let places = places.data().as_i64_slice().unwrap().to_vec();
                for o in 0..outer {
                    for i in 0..inner {
                        let slice: Vec<f64> = (0..len)
                            .map(|d| values[(o * len + d) * inner + i])
                            .collect();
                        let mut own: Vec<i64> =
                            (0..k).map(|j| places[(o * k + j) * inner + i]).collect();
                        for (j, &place) in own.iter().enumerate() {
                            assert_eq!(taken[(o * k + j) * inner + i], slice[place as usize]);
                        }
                        let mut expected = first_of(&slice, k, true, float_order);
                        if !sorted {
                            own.sort_unstable();
                            expected.sort_unstable();
                        }
                        assert_eq!(own, expected, "{o} {i} {k} {sorted}");
                    }
                }
            }
        }
    }

    /// The axis is the last unless one is named, a scalar is a slice of one,
    /// and no slice gives more than it holds.
    #[test]
    fn a_slice_gives_no_more_than_it_holds() {
        let cpu = Device::cpu();
        let data = TensorData::from_vec_f64(vec![1.0, 3.0, 2.0, 4.0, -1.0, 5.0], cpu);
        let all = tensor(data, DataType::Float64, &[2, 3]);
        let (taken, places) = topk(&all, 2, None, true, true).unwrap();
        assert_eq!(taken.data().as_f64_slice().unwrap(), [3.0, 2.0, 5.0, 4.0]);
        assert_eq!(places.data().as_i64_slice().unwrap(), [1, 2, 2, 0]);
        let (none, _) = topk(&all, 0, None, true, true).unwrap();
        assert_eq!(none.shape().dims(), [2, 0]);
        for (k, dim) in [(4, None), (4, Some(1)), (3, Some(0)), (1, Some(2))] {
            assert!(topk(&all, k, dim, true, true).is_err(), "{k} {dim:?}");
        }

        let scalar = tensor(
            TensorData::from_vec_f64(vec![7.0], cpu),
            DataType::Float64,
            &[],
        );
        for dim in [None, Some(0), Some(-1)] {
            for k in [0, 1] {
                let (taken, places) = topk(&scalar, k, dim, false, true).unwrap();
                assert_eq!(taken.data().as_f64_slice().unwrap(), &[7.0][..k]);
                assert_eq!(places.data().as_i64_slice().unwrap(), &[0][..k]);
            }
            assert!(topk(&scalar, 2, dim, false, true).is_err());
        }
        assert!(topk(&scalar, 1, Some(1), false, true).is_err());
    }
}
