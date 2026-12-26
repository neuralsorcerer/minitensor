// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The elements of a tensor of any dtype, as the numbers they are and as
//! their order keys: the one place a selection meets their type.

use crate::{
    error::{MinitensorError, Result},
    ops::{
        map::{FOLD_PAR_BYTES, SIMD_PAR_CHUNK, par_out_chunks_mapped},
        order::{Entry, bool_key, fits32, float_key32, float_key64, int_key32, int_key64},
    },
    tensor::{DataType, Tensor},
};
use std::{mem::MaybeUninit, ops::Range};

/// Elements of whole runs to a task that selects among them, or a little fewer.
pub(super) const SELECTION_TASK: usize = 1 << 13;

/// How many keys are read at a time.
const BLOCK: usize = 256;

/// The elements of a contiguous tensor, by their dtype.
#[derive(Clone, Copy)]
pub(super) enum Elements<'a> {
    Float32(&'a [f32]),
    Float64(&'a [f64]),
    Int32(&'a [i32]),
    Int64(&'a [i64]),
    Bool(&'a [bool]),
}

impl<'a> Elements<'a> {
    pub(super) fn of(tensor: &'a Tensor) -> Result<Self> {
        let data = tensor.data();
        match tensor.dtype() {
            DataType::Float32 => data.as_f32_slice().map(Self::Float32),
            DataType::Float64 => data.as_f64_slice().map(Self::Float64),
            DataType::Int32 => data.as_i32_slice().map(Self::Int32),
            DataType::Int64 => data.as_i64_slice().map(Self::Int64),
            DataType::Bool => data.as_bool_slice().map(Self::Bool),
        }
        .ok_or_else(|| MinitensorError::internal_error("a tensor is not of its own dtype"))
    }

    /// The number at `place`, exactly: the float64 nearest it, and what that
    /// leaves of it, which is nothing but for an int64 past `2^53`.
    pub(super) fn exact(self, place: usize) -> (f64, f64) {
        match self {
            Self::Float32(values) => (values[place].into(), 0.0),
            Self::Float64(values) => (values[place], 0.0),
            Self::Int32(values) => (values[place].into(), 0.0),
            Self::Int64(values) => {
                // The float64 is within 2^10 of the value, and may be 2^63,
                // which no int64 is.
                let high = values[place] as f64;
                (high, (i128::from(values[place]) - high as i128) as f64)
            }
            Self::Bool(values) => (u8::from(values[place]).into(), 0.0),
        }
    }
}

/// [`Elements`] as their order keys, read a block at a time.
#[derive(Clone, Copy)]
pub(super) struct Keys<'a> {
    elements: Elements<'a>,
    /// The bits every key is flipped in: none of them, or all of them, so
    /// that the greatest element has the least key.
    flip: u64,
}

impl<'a> Keys<'a> {
    /// The keys of `elements`, the least element's the least.
    pub(super) fn of(elements: Elements<'a>) -> Self {
        Self { elements, flip: 0 }
    }

    /// The keys in the opposite order, the greatest element's the least.
    pub(super) fn descending(self) -> Self {
        let every = if self.is_narrow() {
            u64::from(u32::MAX)
        } else {
            u64::MAX
        };
        let flip = self.flip ^ every;
        Self { flip, ..self }
    }

    /// Whether every key is below `2^32`.
    fn is_narrow(self) -> bool {
        !matches!(self.elements, Elements::Float64(_) | Elements::Int64(_))
    }

    /// Whether an [`Entry`] of a slice of `len` elements fits a `u64`, its
    /// key and its place 32 bits each; a `u128` takes any.
    pub(super) fn fit_u64(self, len: usize) -> bool {
        self.is_narrow() && fits32(len)
    }

    /// The key of every NaN, which no number has, where an element can be one.
    pub(super) fn nan_key(self) -> Option<u64> {
        match self.elements {
            Elements::Float32(_) => Some(u64::from(u32::MAX) ^ self.flip),
            Elements::Float64(_) => Some(u64::MAX ^ self.flip),
            _ => None,
        }
    }

    /// Gives `each` the keys of the elements at `places` of the slice that
    /// begins at `first`: a block of them at a time, after the place of the
    /// block's first.
    pub(super) fn blocks(
        self,
        first: usize,
        places: Range<usize>,
        mut each: impl FnMut(usize, &[u64]),
    ) {
        let mut block = [const { MaybeUninit::uninit() }; BLOCK];
        for from in places.clone().step_by(BLOCK) {
            let room = &mut block[..BLOCK.min(places.end - from)];
            each(from, self.read(first + from, room));
        }
    }

    /// The keys of the elements from `first` on, as many as `room` takes.
    fn read(self, first: usize, room: &mut [MaybeUninit<u64>]) -> &[u64] {
        #[inline(always)]
        fn each<T: Copy>(values: &[T], room: &mut [MaybeUninit<u64>], key: impl Fn(T) -> u64) {
            for (slot, &value) in room.iter_mut().zip(values) {
                slot.write(key(value));
            }
        }
        let flip = self.flip;
        let places = first..first + room.len();
        match self.elements {
            Elements::Float32(values) => each(&values[places], room, |value| {
                u64::from(float_key32(value)) ^ flip
            }),
            Elements::Float64(values) => {
                each(&values[places], room, |value| float_key64(value) ^ flip)
            }
            Elements::Int32(values) => each(&values[places], room, |value| {
                u64::from(int_key32(value)) ^ flip
            }),
            Elements::Int64(values) => each(&values[places], room, |value| int_key64(value) ^ flip),
            Elements::Bool(values) => each(&values[places], room, |value| {
                u64::from(bool_key(value)) ^ flip
            }),
        }
        // SAFETY: `each` was given as many values as there are slots, and has
        // written the key of one to every slot.
        unsafe { &*(room as *const [MaybeUninit<u64>] as *const [u64]) }
    }

    /// Leaves in `entries` those of the slice of `len` elements that begins
    /// at `first`, in the order they stand in, and gives how many are NaN.
    /// An `E` has to take them; see [`Keys::fit_u64`].
    ///
    /// A long slice's are packed across the pool: the room for them is a
    /// fresh mapping, every page of which faults on its first write, and on
    /// one core that cost as much as half the sort of them.
    pub(super) fn pack<E: Entry>(self, first: usize, len: usize, entries: &mut Vec<E>) -> usize {
        let nan = self.nan_key();
        let pack = |start: usize, room: &mut [MaybeUninit<E>]| {
            let mut nans = 0;
            self.blocks(first, start..start + room.len(), |from, keys| {
                if let Some(nan) = nan {
                    nans += keys.iter().filter(|&&key| key == nan).count();
                }
                let room = &mut room[from - start..][..keys.len()];
                for ((place, &key), slot) in (from..).zip(keys).zip(room) {
                    slot.write(E::pack(key, place));
                }
            });
            nans
        };
        entries.clear();
        entries.reserve(len);
        let room = &mut entries.spare_capacity_mut()[..len];
        let nans = if size_of_val(room) < FOLD_PAR_BYTES {
            pack(0, room)
        } else {
            par_out_chunks_mapped(room, SIMD_PAR_CHUNK, &pack)
                .into_iter()
                .sum()
        };
        // SAFETY: the chunks are a partition of the room, and `pack` writes
        // an entry to every slot of the one it is given.
        unsafe { entries.set_len(len) };
        nans
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        device::Device,
        tensor::{Shape, TensorData},
    };
    use std::{cmp::Ordering, sync::Arc};

    fn tensor(data: TensorData, dtype: DataType, count: usize) -> Tensor {
        let shape = Shape::new(vec![count]);
        Tensor::new(Arc::new(data), shape, dtype, Device::cpu(), false)
    }

    /// Every element of a slice is packed above its own place, whether one
    /// thread packs it or many, and in either order; and its NaNs are
    /// counted.
    #[test]
    fn a_slice_is_packed_in_place_order() {
        fn check<E: Entry>(tensor: &Tensor, value: impl Fn(usize) -> f64) {
            let count = tensor.numel();
            let mut entries: Vec<E> = Vec::new();
            for first in [0, 3] {
                let all = count - first;
                for (len, largest) in [(1, false), (300, true), (all, false), (all, true)] {
                    let mut keys = Keys::of(Elements::of(tensor).unwrap());
                    if largest {
                        keys = keys.descending();
                    }
                    let nans = keys.pack(first, len, &mut entries);
                    let at = |place: usize| value(first + place);
                    let expected = (0..len).filter(|&place| at(place).is_nan()).count();
                    assert_eq!((entries.len(), nans), (len, expected));
                    for (place, entry) in entries.iter().enumerate() {
                        assert_eq!(entry.position(), place);
                    }
                    entries.sort_unstable();
                    let order = |a: f64, b: f64| {
                        let order = a.partial_cmp(&b).unwrap_or(a.is_nan().cmp(&b.is_nan()));
                        if largest { order.reverse() } else { order }
                    };
                    for pair in entries.windows(2) {
                        let (a, b) = (pair[0].position(), pair[1].position());
                        let order = order(at(a), at(b)).then(a.cmp(&b));
                        assert_eq!(order, Ordering::Less, "{first} {len} {largest}");
                    }
                }
            }
        }
        let count = FOLD_PAR_BYTES / size_of::<u64>() + 5;
        let value = |place: usize| match place * 7919 % 1009 {
            0 => f64::NAN,
            1 => -0.0,
            2 => f64::NEG_INFINITY,
            other => (other as f64 - 500.0) / 8.0,
        };
        let cpu = Device::cpu();
        let wide: Vec<f64> = (0..count).map(value).collect();
        let narrow = wide.iter().map(|&value| value as f32).collect();
        let whole = |place: usize| (place * 7919 % 1009) as f64 - 500.0;
        let ints: Vec<i32> = (0..count).map(|place| whole(place) as i32).collect();
        let longs = ints.iter().map(|&value| value.into()).collect();
        let truth = |place: usize| f64::from(u8::from(whole(place) > 0.0));
        let truths = (0..count).map(|place| truth(place) > 0.0).collect();
        let doubles = TensorData::from_vec_f64(wide, cpu);
        check::<u128>(&tensor(doubles, DataType::Float64, count), value);
        let floats = tensor(
            TensorData::from_vec_f32(narrow, cpu),
            DataType::Float32,
            count,
        );
        check::<u64>(&floats, value);
        check::<u128>(&floats, value);
        let ints = TensorData::from_vec_i32(ints, cpu);
        check::<u64>(&tensor(ints, DataType::Int32, count), whole);
        let longs = TensorData::from_vec_i64(longs, cpu);
        check::<u128>(&tensor(longs, DataType::Int64, count), whole);
        let truths = TensorData::from_vec_bool(truths, cpu);
        check::<u64>(&tensor(truths, DataType::Bool, count), truth);
    }

    /// The width a slice's entries take follows from its dtype and its length.
    #[test]
    fn an_entry_of_four_byte_elements_fits_eight() {
        let cpu = Device::cpu();
        let fits = |data, dtype, len| {
            let tensor = tensor(data, dtype, 1);
            let keys = Keys::of(Elements::of(&tensor).unwrap());
            assert_eq!(keys.fit_u64(len), keys.descending().fit_u64(len));
            keys.fit_u64(len)
        };
        assert!(fits(
            TensorData::from_vec_f32(vec![1.0], cpu),
            DataType::Float32,
            1 << 20
        ));
        assert!(fits(
            TensorData::from_vec_i32(vec![1], cpu),
            DataType::Int32,
            u32::MAX as usize
        ));
        assert!(!fits(
            TensorData::from_vec_bool(vec![true], cpu),
            DataType::Bool,
            u32::MAX as usize + 1
        ));
        assert!(!fits(
            TensorData::from_vec_f64(vec![1.0], cpu),
            DataType::Float64,
            1
        ));
        assert!(!fits(
            TensorData::from_vec_i64(vec![1], cpu),
            DataType::Int64,
            1
        ));
    }

    /// Both halves of a number together are the number, wherever float64
    /// rounds it.
    #[test]
    fn a_number_past_float64_keeps_what_rounding_leaves() {
        let longs = vec![
            0,
            -7,
            (1 << 53) + 1,
            -(1 << 53) - 1,
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
        ];
        let data = TensorData::from_vec_i64(longs.clone(), Device::cpu());
        let tensor = tensor(data, DataType::Int64, longs.len());
        let elements = Elements::of(&tensor).unwrap();
        for (place, &value) in longs.iter().enumerate() {
            let (high, rest) = elements.exact(place);
            assert_eq!(high as i128 + rest as i128, i128::from(value));
            assert_eq!(high, value as f64);
        }
    }
}
