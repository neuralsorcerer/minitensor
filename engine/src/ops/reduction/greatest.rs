// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The greatest or the least of runs and of columns of elements, and where it
//! stands, of all of one or of each prefix: the kernels of every extremum, a
//! whole tensor being one run.
//!
//! It is always the first element that nothing is past, or the first NaN where
//! that is it, so that a value and a place name the same one: of zeros of both
//! signs the first, however many threads looked.

use super::fold_impl::{ColumnFold, each_slab, fold_runs, join, rows_in_order};
use crate::{
    ops::{
        map::{
            FOLD_PAR_BYTES, outputs_per_task, par_map_indexed, par_out_chunks,
            par_out_chunks_sized, par_out_chunks2,
        },
        simd::simd_capabilities,
        util::first_place,
    },
    tensor::TensorElement,
};

/// Which extremum is looked for, and what a NaN is to it.
#[derive(Clone, Copy)]
pub(super) struct Extremum {
    /// Whether it is the least, and otherwise the greatest.
    pub(super) least: bool,
    /// Whether a NaN is passed over. It is the extremum of whatever it lies
    /// among otherwise, and in either case that of nothing but NaN.
    pub(super) skips_nan: bool,
}

/// A dtype an extremum is taken of.
pub(super) trait Ordered: TensorElement + PartialOrd + Default {
    /// What mirrors a value, or leaves it as it is.
    type Mask: Copy + Send + Sync;
    /// The least value, where a search for the greatest starts.
    const LEAST: Self;
    /// The extremum of nothing but NaN, in a dtype that has it.
    const NAN: Option<Self>;

    /// The mask that mirrors where `least`, and changes nothing otherwise.
    fn mask(least: bool) -> Self::Mask;

    /// The value `mask` makes of this one. Every comparison of mirrored values
    /// is the opposite one of the values, so the greatest of them, mirrored
    /// back, is the least, and the same element is found as by a loop of the
    /// least's own.
    fn mirrored(self, mask: Self::Mask) -> Self;

    /// The greatest number of `run` mirrored by `mask`, [`Self::LEAST`] where
    /// it has none, and whether it holds a NaN.
    fn greatest(run: &[Self], mask: Self::Mask) -> (Self, bool);

    /// [`Extremum::take_row`], by a loop built for the CPU at hand.
    fn take_row(extrema: &mut [Self], row: &[Self], sought: Extremum) {
        sought.take_row(extrema, row);
    }
}

/// Only NaN is not equal to itself.
#[allow(clippy::eq_op)]
#[inline(always)]
fn is_nan<T: PartialEq + Copy>(value: T) -> bool {
    value != value
}

/// [`Ordered::greatest`] of floats, a `run` of `LANES` of them or more, that
/// many at a time: with a single greatest each comparison waits for the last,
/// and none of it vectorizes. The NaN are told apart by lanes of their own, a
/// comparison with one being false, and without a branch.
#[inline(always)]
fn greatest_in_lanes<T: Ordered, const LANES: usize>(run: &[T], mask: T::Mask) -> (T, bool) {
    #[inline(always)]
    fn take<T: Ordered, const LANES: usize>(
        (greatest, nans): (&mut [T; LANES], &mut [u32; LANES]),
        block: &[T; LANES],
        mask: T::Mask,
    ) {
        for lane in 0..LANES {
            let value = block[lane].mirrored(mask);
            if value > greatest[lane] {
                greatest[lane] = value;
            }
            nans[lane] |= u32::from(is_nan(value));
        }
    }
    let (mut greatest, mut nans) = ([T::LEAST; LANES], [0; LANES]);
    let (blocks, rest) = run.as_chunks::<LANES>();
    for block in blocks {
        take((&mut greatest, &mut nans), block, mask);
    }
    // What is left is taken with as much of the block before as fills one: it
    // changes nothing to take an element twice.
    if !rest.is_empty()
        && let Some(last) = run.last_chunk::<LANES>()
    {
        take((&mut greatest, &mut nans), last, mask);
    }
    let mut width = LANES / 2;
    while width > 0 {
        for lane in 0..width {
            if greatest[lane + width] > greatest[lane] {
                greatest[lane] = greatest[lane + width];
            }
            nans[lane] |= nans[lane + width];
        }
        width /= 2;
    }
    (greatest[0], nans[0] != 0)
}

/// [`greatest_in_lanes`] of a run of any length, one of fewer than `LANES` an
/// element after another.
#[inline(always)]
fn greatest_of_few<T: Ordered, const LANES: usize>(run: &[T], mask: T::Mask) -> (T, bool) {
    if run.len() >= LANES {
        return greatest_in_lanes::<T, LANES>(run, mask);
    }
    let (mut greatest, mut nan) = (T::LEAST, false);
    for value in run {
        let value = value.mirrored(mask);
        if value > greatest {
            greatest = value;
        }
        nan |= is_nan(value);
    }
    (greatest, nan)
}

/// A function built a second time for the wider registers of a CPU that has
/// `$feature`, whose build it takes on one.
///
/// Only what is inlined into the body is built again: what it calls has to be
/// `#[inline(always)]`.
macro_rules! built_wider {
    (has "avx") => { simd_capabilities().avx };
    (has "avx2") => { simd_capabilities().avx2 };
    ($feature:tt: fn $name:ident($($arg:ident: $ty:ty),*) $(-> $out:ty)? $body:block) => {
        fn $name($($arg: $ty),*) $(-> $out)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = $feature)]
                fn wide($($arg: $ty),*) $(-> $out)? $body
                if built_wider!(has $feature) {
                    // SAFETY: the CPU has the feature the build is for.
                    return unsafe { wide($($arg),*) };
                }
            }
            $body
        }
    };
}

/// A float is mirrored by a product with -1, which is exact, keeps a NaN one,
/// and vectorizes with the comparison.
///
/// The lanes are those each dtype measured fastest with: enough of them to
/// keep the comparisons from waiting for one another, and few enough to stay
/// in registers. A run of fewer elements goes by `$few` of them, in a build of
/// its own, as the compiler makes less of either loop beside the other.
macro_rules! ordered_float {
    ($ty:ident, $lanes:literal, $few:literal) => {
        impl Ordered for $ty {
            type Mask = $ty;
            const LEAST: Self = <$ty>::NEG_INFINITY;
            const NAN: Option<Self> = Some(<$ty>::NAN);
            #[inline(always)]
            fn mask(least: bool) -> $ty {
                if least { -1.0 } else { 1.0 }
            }
            #[inline(always)]
            fn mirrored(self, mask: $ty) -> Self {
                self * mask
            }
            fn greatest(run: &[$ty], mask: $ty) -> ($ty, bool) {
                built_wider! { "avx": fn long(run: &[$ty], mask: $ty) -> ($ty, bool) {
                    greatest_in_lanes::<$ty, $lanes>(run, mask)
                } }
                built_wider! { "avx": fn short(run: &[$ty], mask: $ty) -> ($ty, bool) {
                    greatest_of_few::<$ty, $few>(run, mask)
                } }
                if run.len() < $lanes {
                    short(run, mask)
                } else {
                    long(run, mask)
                }
            }
            built_wider! { "avx": fn take_row(extrema: &mut [$ty], row: &[$ty], sought: Extremum) {
                sought.take_row(extrema, row);
            } }
        }
    };
}

/// An integer is mirrored by its complement, which nothing overflows. The
/// greatest of integers is the same in whatever order they are compared, and
/// a loop over them one the compiler finds the lanes of by itself.
macro_rules! ordered_int {
    ($ty:ident) => {
        impl Ordered for $ty {
            type Mask = $ty;
            const LEAST: Self = <$ty>::MIN;
            const NAN: Option<Self> = None;
            #[inline(always)]
            fn mask(least: bool) -> $ty {
                -<$ty>::from(least)
            }
            #[inline(always)]
            fn mirrored(self, mask: $ty) -> Self {
                self ^ mask
            }
            built_wider! { "avx2": fn greatest(run: &[$ty], mask: $ty) -> ($ty, bool) {
                let greatest = run.iter().fold(<$ty>::MIN, |greatest, &v| greatest.max(v ^ mask));
                (greatest, false)
            } }
            built_wider! { "avx2": fn take_row(extrema: &mut [$ty], row: &[$ty], sought: Extremum) {
                sought.take_row(extrema, row);
            } }
        }
    };
}

ordered_float!(f32, 16, 4);
ordered_float!(f64, 8, 2);
ordered_int!(i32);
ordered_int!(i64);

impl Ordered for bool {
    type Mask = bool;
    const LEAST: Self = false;
    const NAN: Option<Self> = None;
    #[inline(always)]
    fn mask(least: bool) -> bool {
        least
    }
    #[inline(always)]
    fn mirrored(self, mask: bool) -> Self {
        self ^ mask
    }
    /// The first `true` settles it.
    fn greatest(run: &[Self], mask: bool) -> (Self, bool) {
        (first_place(run, |value| value != mask).is_some(), false)
    }
}

/// The row of the first element equal to `extremum`, or as it is a NaN, down
/// the column that starts `elements`, each row `width` on from the last; the
/// first row where there is none.
fn row_of<T: Ordered>(extremum: T, elements: &[T], width: usize) -> usize {
    let is_it = |&v: &T| v == extremum || is_nan(v) && is_nan(extremum);
    (elements.iter().step_by(width).position(is_it)).unwrap_or(0)
}

/// The extremum so far of each column of `rows`, `inner` wide, and its row,
/// into `values` and `places`, a row of them for each: where the one above
/// `yields` to the element, that element.
#[inline(always)]
fn run_down<T: Copy>(
    rows: &[T],
    inner: usize,
    (values, places): (&mut [T], &mut [i64]),
    yields: impl Fn(T, T) -> bool,
) {
    if inner == 1 {
        // One column, whose extremum stays in a register.
        let (mut extremum, mut place) = (rows[0], 0);
        for (row, &value) in rows.iter().enumerate() {
            if yields(extremum, value) {
                (extremum, place) = (value, row as i64);
            }
            (values[row], places[row]) = (extremum, place);
        }
        return;
    }
    values[..inner].copy_from_slice(&rows[..inner]);
    places[..inner].fill(0);
    for (row, elements) in rows.chunks_exact(inner).enumerate().skip(1) {
        let above = (row - 1) * inner;
        let (so_far, values) = values[above..][..2 * inner].split_at_mut(inner);
        let (found, places) = places[above..][..2 * inner].split_at_mut(inner);
        for column in 0..inner {
            let (extremum, value) = (so_far[column], elements[column]);
            let past = yields(extremum, value);
            values[column] = if past { value } else { extremum };
            places[column] = if past { row as i64 } else { found[column] };
        }
    }
}

/// Runs fewer than this many are searched in pieces of `PIECE` elements each
/// across the pool, where they are long enough.
const FEW_RUNS: usize = 64;
const PIECE: usize = 1 << 14;

/// Elements in a tile of a slab, whose columns' extrema are taken together, and
/// the fewest rows of one. Fewer elements are hardly worth a task; and a column
/// is searched in one of its tiles, down rows that lie apart.
const TILE: usize = 8192;
const TILE_ROWS: usize = 16;

impl Extremum {
    /// The greatest, a NaN counting as greater than any number, and the
    /// least, a NaN counting as less.
    pub(super) const MAX: Self = Self {
        least: false,
        skips_nan: false,
    };
    pub(super) const MIN: Self = Self {
        least: true,
        skips_nan: false,
    };

    /// This of the numbers, a NaN being none.
    pub(super) const fn of_numbers(self) -> Self {
        Self {
            skips_nan: true,
            ..self
        }
    }

    /// Whether `a`, the extremum so far, is no longer it once `b` comes after:
    /// where `b` is past it, or is a NaN that counts, or is the first number
    /// where no NaN does.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    #[inline(always)]
    fn yields<T: Ordered>(self, a: T, b: T) -> bool {
        // No comparison with a NaN holds, so that a NaN on either side passes
        // the first test and leaves the second to ask which one stands.
        let past = if self.least { !(b >= a) } else { !(b <= a) };
        past & !is_nan(if self.skips_nan { b } else { a })
    }

    /// The extremum of `a` and of `b`, where `b` comes after it.
    #[inline(always)]
    fn of_two<T: Ordered>(self, a: T, b: T) -> T {
        if self.yields(a, b) { b } else { a }
    }

    /// Takes each element of `row` into the extremum of its column so far.
    #[inline(always)]
    fn take_row<T: Ordered>(self, extrema: &mut [T], row: &[T]) {
        // A loop for each kind, which is then asked of no element.
        let (max, min) = (Self::MAX, Self::MIN);
        match (self.least, self.skips_nan && T::NAN.is_some()) {
            (false, false) => join(extrema, row, |a, b| max.of_two(a, b)),
            (true, false) => join(extrema, row, |a, b| min.of_two(a, b)),
            (false, true) => join(extrema, row, |a, b| max.of_numbers().of_two(a, b)),
            (true, true) => join(extrema, row, |a, b| min.of_numbers().of_two(a, b)),
        }
    }

    /// The extremum of nothing, which every element is past or yields to.
    fn of_none<T: Ordered>(self) -> T {
        match T::NAN {
            Some(nan) if self.skips_nan => nan,
            _ => T::LEAST.mirrored(T::mask(self.least)),
        }
    }

    /// The place of the first element of `run` that is its extremum, of whose
    /// numbers `greatest` is the greatest and which holds a NaN where `nan`,
    /// both as [`Ordered::greatest`] gives them; none where nothing in it can
    /// be.
    ///
    /// The search is a pass of its own, for a value known by then and while the
    /// run is still in cache: places carried beside the values are a third set
    /// of lanes, for which there are too few registers.
    fn place<T: Ordered>(self, run: &[T], (greatest, nan): (T, bool)) -> Option<usize> {
        if nan && !self.skips_nan {
            return first_place(run, is_nan);
        }
        let extremum = greatest.mirrored(T::mask(self.least));
        first_place(run, |value| value == extremum)
    }

    /// [`Extremum::place`] of a run by itself.
    fn place_in<T: Ordered>(self, run: &[T]) -> Option<usize> {
        self.place(run, T::greatest(run, T::mask(self.least)))
    }

    /// The extremum of a `run` of one element or more.
    fn of_run<T: Ordered>(self, run: &[T]) -> T {
        let mask = T::mask(self.least);
        let (greatest, nan) = T::greatest(run, mask);
        // Of zeros, of NaNs and of nothing but NaN it is the first, which only
        // a search can tell; any other value is the same wherever it stands.
        let hides = greatest == T::default() || nan && (!self.skips_nan || greatest == T::LEAST);
        if T::NAN.is_some() && hides {
            run[self.place(run, (greatest, nan)).unwrap_or(0)]
        } else {
            greatest.mirrored(mask)
        }
    }

    /// The extremum of each column of `input`, laid out `[outer, len, inner]`
    /// with a `len` of one or more, along its middle axis.
    pub(super) fn values<T: Ordered>(self, input: &[T], [len, inner]: [usize; 2]) -> Vec<T> {
        debug_assert!(len > 0, "no extremum of nothing");
        let mut out = vec![T::default(); input.len() / len];
        let of_none = self.of_none();
        if inner == 1 {
            let (of_run, of_two) = (|run: &[T]| self.of_run(run), |a, b| self.of_two(a, b));
            fold_runs(input, &mut out, len, of_none, &of_run, &of_two);
            for (run, extremum) in input.chunks_exact(len).zip(&mut out) {
                self.settle_ties(run, std::slice::from_mut(extremum), true);
            }
            return out;
        }
        let take = |extrema: &mut [T], row: &[T]| T::take_row(extrema, row, self);
        let columns = ColumnFold {
            of_none,
            take: &take,
            merge: &take,
            settled: None,
        };
        each_slab(
            input,
            &mut out,
            [len, inner],
            FOLD_PAR_BYTES,
            &|slab, extrema, lanes, spread| {
                columns.totals(slab, extrema, lanes, spread);
                self.settle_ties(slab, extrema, rows_in_order(inner));
            },
        );
        out
    }

    /// Makes each of `extrema`, of the columns of `slab`, the first of the
    /// elements equal to it where it may be another: of zeros of both signs or
    /// of NaNs, as any other elements that are equal are the same.
    ///
    /// It is the first already where a column was taken `in_order`; but for one
    /// of nothing but NaN that are passed over, for which [`Self::of_none`]
    /// stands.
    fn settle_ties<T: Ordered>(self, slab: &[T], extrema: &mut [T], in_order: bool) {
        if T::NAN.is_none() || in_order && !self.skips_nan {
            return;
        }
        let inner = extrema.len();
        for (column, extremum) in extrema.iter_mut().enumerate() {
            if is_nan(*extremum) || !in_order && *extremum == T::default() {
                let row = row_of(*extremum, &slab[column..], inner);
                *extremum = slab[row * inner + column];
            }
        }
    }

    /// The place along the middle axis of `input`, laid out `[outer, len,
    /// inner]` with a `len` of one or more, of the extremum of each column: 0
    /// where a NaN is passed over and there is nothing else.
    pub(super) fn places<T: Ordered>(self, input: &[T], [len, inner]: [usize; 2]) -> Vec<i64> {
        debug_assert!(len > 0, "no place in nothing");
        let mut out = vec![0; input.len() / len];
        if inner == 1 {
            self.places_in_runs(input, len, &mut out);
            return out;
        }
        each_slab(
            input,
            &mut out,
            [len, inner],
            FOLD_PAR_BYTES,
            &|slab, out, scratch, spread| {
                self.places_in_columns(slab, out, scratch, spread);
            },
        );
        out
    }

    /// The extremum of each column of `input`, laid out `[outer, len, inner]`,
    /// down to each of its rows, and the row that one is in: what
    /// [`Extremum::values`] and [`Extremum::places`] are of the rows so far.
    pub(super) fn running<T: Ordered>(
        self,
        input: &[T],
        [len, inner]: [usize; 2],
    ) -> (Vec<T>, Vec<i64>) {
        // A loop for each kind, which is then asked of no element.
        let (least, greatest) = (
            Self {
                least: true,
                ..self
            },
            Self {
                least: false,
                ..self
            },
        );
        let slab = len * inner;
        let (mut values, mut places) = (vec![T::default(); input.len()], vec![0; input.len()]);
        let task = outputs_per_task(slab) * slab;
        par_out_chunks2(&mut values, &mut places, task, &|start, values, places| {
            let slabs = input[start..][..values.len()].chunks_exact(slab);
            let out = values
                .chunks_exact_mut(slab)
                .zip(places.chunks_exact_mut(slab));
            for (rows, out) in slabs.zip(out) {
                if self.least {
                    run_down(rows, inner, out, |a, b| least.yields(a, b));
                } else {
                    run_down(rows, inner, out, |a, b| greatest.yields(a, b));
                }
            }
        });
        (values, places)
    }

    /// [`Extremum::places`] of runs of `len` elements, one after another.
    fn places_in_runs<T: Ordered>(self, input: &[T], len: usize, out: &mut [i64]) {
        let bytes = std::mem::size_of_val(input);
        let place = |found: Option<usize>| found.unwrap_or(0) as i64;
        if out.len() > FEW_RUNS || bytes < FOLD_PAR_BYTES || len <= PIECE {
            par_out_chunks_sized(out, outputs_per_task(len), bytes, &|start, out| {
                for (run, slot) in input[start * len..].chunks_exact(len).zip(out) {
                    *slot = place(self.place_in(run));
                }
            });
            return;
        }
        let pieces = len.div_ceil(PIECE);
        let found = par_map_indexed(out.len() * pieces, &|task| {
            let (run, start) = (task / pieces, task % pieces * PIECE);
            let run = &input[run * len..][..len];
            let piece = &run[start..(start + PIECE).min(len)];
            self.place_in(piece).map(|place| start + place)
        });
        let runs = input.chunks_exact(len).zip(found.chunks_exact(pieces));
        for ((run, found), slot) in runs.zip(out) {
            *slot = place(found.iter().flatten().copied().reduce(|best, place| {
                if self.yields(run[best], run[place]) {
                    place
                } else {
                    best
                }
            }));
        }
    }

    /// [`Extremum::places`] of the columns of one slab, rows as wide as `out`,
    /// across the pool where `spread`. The scratch is for the extrema of its
    /// tiles, and for rows folded several side by side.
    ///
    /// The slab is cut into tiles, and the extrema of each one's columns are
    /// taken in a pass over it in the order it lies in. A column's own is that
    /// of the first of its tiles to have it, and only there is it searched for
    /// its place: a few thousand reads for all of them, not a second pass.
    fn places_in_columns<T: Ordered>(
        self,
        slab: &[T],
        out: &mut [i64],
        (extrema, lanes): &mut (Vec<T>, Vec<T>),
        spread: bool,
    ) {
        let (inner, len) = (out.len(), slab.len() / out.len());
        let take = |extrema: &mut [T], row: &[T]| T::take_row(extrema, row, self);
        let columns = ColumnFold {
            of_none: self.of_none(),
            take: &take,
            merge: &take,
            settled: None,
        };
        let bands = if spread {
            inner.div_ceil(TILE / TILE_ROWS)
        } else {
            1
        };
        let width = inner.div_ceil(bands);
        // A column is searched among its tiles and then in one of them: the
        // fewest reads where a tile has as many rows as there are tiles.
        let rows = (TILE.div_ceil(width)).max(TILE_ROWS).max(len.isqrt());
        let (blocks, stride) = (len.div_ceil(rows), bands * width);
        extrema.clear();
        extrema.resize(blocks * stride, columns.of_none);
        let fold = |start: usize, extrema: &mut [T], lanes: &mut Vec<T>| {
            let (block, first) = (start / stride * rows * inner, start % stride);
            let block = &slab[block..slab.len().min(block + rows * inner)];
            if bands == 1 {
                return columns.totals(block, extrema, lanes, false);
            }
            for row in block.chunks_exact(inner) {
                take(extrema, &row[first..]);
            }
        };
        if spread {
            let fold = |start, extrema: &mut [T]| fold(start, extrema, &mut Vec::new());
            par_out_chunks(extrema, width, &fold);
        } else {
            for (nth, extrema) in extrema.chunks_exact_mut(width).enumerate() {
                fold(nth * width, extrema, lanes);
            }
        }
        let extrema = &*extrema;
        let search = |start: usize, out: &mut [i64]| {
            let of_block = |block: usize| &extrema[block * stride + start..][..out.len()];
            let mut joined = Vec::new();
            let found = if blocks == 1 {
                of_block(0)
            } else {
                joined.extend_from_slice(of_block(0));
                for block in 1..blocks {
                    take(&mut joined, of_block(block));
                }
                &joined
            };
            let places: Vec<i64> = (start..)
                .zip(found)
                .map(|(column, &extremum)| {
                    let above = row_of(extremum, &extrema[column..], stride) * rows;
                    let below = row_of(extremum, &slab[above * inner + column..], inner);
                    (above + below) as i64
                })
                .collect();
            out.copy_from_slice(&places);
        };
        if spread {
            par_out_chunks(out, width, &search);
        } else {
            search(0, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The place of the extremum of `values` up to each of them, found an
    /// element after another.
    fn by_one<T: Ordered>(values: &[T], sought: Extremum) -> Vec<usize> {
        let mut best = 0;
        let places = values.iter().enumerate().map(|(place, &value)| {
            let other = values[best];
            let past = if sought.least {
                value < other
            } else {
                value > other
            };
            // A NaN is past every number, or every number past one.
            let [nan, number] = if sought.skips_nan {
                [other, value]
            } else {
                [value, other]
            };
            if past || is_nan(nan) && !is_nan(number) {
                best = place;
            }
            best
        });
        places.collect()
    }

    /// A value's bits, which tell a zero's sign and one NaN from another.
    trait Bits: Ordered {
        fn bits(self) -> u64;
    }

    macro_rules! bits {
        ($($ty:ident: $of:expr),*) => {
            $(impl Bits for $ty {
                fn bits(self) -> u64 {
                    $of(self)
                }
            })*
        };
    }
    bits!(
        f32: |v: f32| v.to_bits().into(),
        f64: f64::to_bits,
        i32: |v: i32| v as u64,
        i64: |v: i64| v as u64,
        bool: u64::from
    );

    /// NaNs that differ from one another, and from a computed one.
    fn nan32(i: usize) -> f32 {
        f32::from_bits(0xffc0_0001 + (i as u32 & 0xffff))
    }
    fn nan64(i: usize) -> f64 {
        f64::from_bits(0xfff8_0000_0000_0001 + i as u64)
    }

    /// Layouts folded on one thread, and ones shared out: a long run, several,
    /// a slab of many rows, one of few and many slabs.
    const SMALL: &[[usize; 3]] = &[
        [1, 1, 1],
        [7, 3, 1],
        [40, 33, 1],
        [2, 700, 1],
        [1, 5, 4],
        [3, 200, 33],
        [6, 17, 9],
        [2, 9, 70],
    ];
    const LARGE: &[[usize; 3]] = &[
        [1, 600_000, 1],
        [70, 9000, 1],
        [1, 9000, 70],
        [2, 11, 30_000],
        [90, 11, 640],
    ];

    /// The place of every extremum of `of(i)` in each of `layouts`, of whole
    /// columns and of each prefix of them, is that which a look at each element
    /// in turn gives, and its value the element there, to the bit.
    fn agrees<T: Bits>(layouts: &[[usize; 3]], of: impl Fn(usize) -> T) {
        for &[outer, len, inner] in layouts {
            let input: Vec<T> = (0..outer * len * inner).map(&of).collect();
            for least in [false, true] {
                for skips_nan in [false, true] {
                    let sought = Extremum { least, skips_nan };
                    let places = sought.places(&input, [len, inner]);
                    let values = sought.values(&input, [len, inner]);
                    let (running, rows) = sought.running(&input, [len, inner]);
                    for (at, (&place, value)) in places.iter().zip(values).enumerate() {
                        let (slab, column) = (at / inner, at % inner);
                        let first = slab * len * inner + column;
                        let of_row = |row: usize| first + row * inner;
                        let column: Vec<T> = (0..len).map(|row| input[of_row(row)]).collect();
                        let want = by_one(&column, sought);
                        let case = || format!("{outer} {len} {inner} {least} {skips_nan}: {at}");
                        assert_eq!(place, want[len - 1] as i64, "{}", case());
                        assert_eq!(value.bits(), column[want[len - 1]].bits(), "{}", case());
                        for (row, &want) in want.iter().enumerate() {
                            let (value, place) = (running[of_row(row)], rows[of_row(row)]);
                            assert_eq!(place, want as i64, "{} {row}", case());
                            assert_eq!(value.bits(), column[want].bits(), "{} {row}", case());
                        }
                    }
                }
            }
        }
    }

    /// A number from 0 to 1012 for each `i`, as if at random.
    fn scattered(i: usize) -> i64 {
        ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as i64 % 1013
    }

    #[test]
    fn extrema_of_every_dtype_are_the_elements_own() {
        agrees(SMALL, |i| scattered(i) as i32 - 500);
        agrees(SMALL, |i| (scattered(i) - 500) << 40);
        agrees(SMALL, |i| scattered(i) == 7);
        agrees(SMALL, |i| scattered(i) != 7);
        agrees(SMALL, |i| scattered(i) as f32 - 500.0);
        agrees(SMALL, |i| scattered(i) as f64 - 500.0);
    }

    /// Zeros of both signs are equal, and the first stands for them.
    #[test]
    fn of_zeros_the_first_is_the_extremum() {
        for other in [-1.0, 1.0] {
            agrees(SMALL, |i| [0.0f32, -0.0, other][scattered(i) as usize % 3]);
            agrees(SMALL, |i| {
                [0.0, -0.0, f64::from(other)][scattered(i) as usize % 3]
            });
        }
    }

    /// However a tensor is shared out, the first of the elements is found
    /// that are the extremum, a NaN or a number.
    #[test]
    fn extrema_do_not_depend_on_the_cut() {
        agrees(LARGE, |i| scattered(i) as i32);
        agrees(LARGE, |i| match scattered(i * 31) + scattered(i) {
            n if n < 9 => nan32(i),
            n => n as f32,
        });
        agrees(LARGE, |i| match scattered(i * 31) + scattered(i) {
            n if n < 9 => nan64(i),
            n => n.min(1700) as f64,
        });
        agrees(LARGE, |i| [0.0f32, -0.0, -1.0][scattered(i) as usize % 3]);
        agrees(LARGE, nan32);
        agrees(LARGE, nan64);
    }

    /// With NaN among them, few and many, and infinities, one NaN is the
    /// extremum where it counts and none is where it does not.
    #[test]
    fn a_nan_counts_or_is_passed_over() {
        for every in [2, 3, 50, 1000] {
            agrees(SMALL, |i| match scattered(i) {
                n if n % every == 0 => nan32(i),
                n if n % 5 == 1 => f32::NEG_INFINITY,
                n if n % 5 == 2 => f32::INFINITY,
                n => n as f32,
            });
            agrees(SMALL, |i| match scattered(i) {
                n if n % every != 0 => nan64(i),
                n => n as f64,
            });
        }
        agrees(SMALL, nan32);
        agrees(SMALL, nan64);
        agrees(SMALL, |_| f64::NEG_INFINITY);
        agrees(SMALL, |i| [nan64(i), f64::INFINITY][i % 2]);
    }

    /// The least and the greatest value of a dtype are found as any other.
    #[test]
    fn the_ends_of_a_dtype_are_values() {
        agrees(SMALL, |i| {
            [i32::MIN, i32::MAX][usize::from(scattered(i) > 900)]
        });
        agrees(SMALL, |i| {
            [i64::MIN, i64::MAX][usize::from(scattered(i) > 5)]
        });
        agrees(SMALL, |_| i32::MAX);
        agrees(SMALL, |_| i64::MIN);
    }
}
