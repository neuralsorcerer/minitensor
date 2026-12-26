// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Folding an axis into one element, for reductions whose steps give the same
//! answer in whatever order they are taken: sums and products of integers,
//! which wrap, and extrema.
//!
//! A fold is two loops, one that takes a row of elements into the totals of
//! their columns and one that folds a run of them, and both are called through
//! pointers. So how the work is cut and shared out is built once for each two
//! dtypes, whatever the fold, and the loops can be built for the widest
//! registers of the CPU at hand.

use crate::ops::map::{
    FOLD_PAR_BYTES, TASK, items_per_task, outputs_per_task, par_fold_chunks, par_map_indexed,
    par_out_chunks, par_out_chunks_sized,
};

/// Fewer runs or slabs than this are each spread across the pool; as many or
/// more go to it whole. A slab is not cut into fewer bands of rows either.
pub(super) const FEW: usize = 4;

/// Rows narrower than this many elements are folded several at a time, a row
/// of a few being too short for a loop over it to vectorize.
const NARROW_ROW: usize = 64;

/// Whether the rows of a slab `cols` wide are taken in order, so that of two
/// elements of a column the first is always taken before the second.
pub(super) fn rows_in_order(cols: usize) -> bool {
    cols >= NARROW_ROW
}

/// The fewest rows to a band of them, and how many bands to aim for.
const ROWS_PER_BAND: usize = 256;

const BANDS_OF_ROWS: usize = 64;

/// The fewest columns to a band of them: a cache line of float32s and more, so
/// that no two bands write to one. And the most: totals enough to fill the
/// first level of cache, where each row finds them.
const COLUMNS_PER_BAND: usize = 64;

const MOST_COLUMNS: usize = 4096;

/// How much is read, in whole rows, before the pool is asked to share out a
/// slab whose totals may settle first: a small part of the least one it is
/// asked for.
const FIRST_BYTES: usize = FOLD_PAR_BYTES / 32;

/// How many elements, in whole rows, are taken at the least before it is asked
/// again whether the totals have settled: enough that asking costs little
/// beside them, where the rows are short.
const ASKED_AGAIN: usize = 512;

/// How many columns a task takes of a slab `cols` wide that is cut by columns.
fn column_band(cols: usize) -> usize {
    let threads = crate::parallel::current_num_threads().max(1);
    (cols.div_ceil(threads)).clamp(COLUMNS_PER_BAND, MOST_COLUMNS)
}

/// What a slab is reduced by: it is given the slab, its part of the output, a
/// scratch of its task's own, and whether to spread the slab across the pool.
type OfSlab<'a, I, O, S> = &'a (dyn Fn(&[I], &mut [O], &mut S, bool) + Sync);

/// Has `of_slab` make the part of `out` that each slab of `input` is reduced
/// to, `input` being laid out `[outer, len, inner]` and `out` `[outer, inner]`:
/// across the pool from `shared_from` bytes of input on, in tasks of a part of
/// that, and slabs without an element passed over. It is told to spread a slab
/// where there are too few of them to share out whole.
pub(super) fn each_slab<I: Sync, O: Send, S: Default>(
    input: &[I],
    out: &mut [O],
    [len, inner]: [usize; 2],
    shared_from: usize,
    of_slab: OfSlab<'_, I, O, S>,
) {
    let slab = len * inner;
    if slab == 0 {
        return;
    }
    let shared = size_of_val(input) >= shared_from;
    let of_slabs = |input: &[I], out: &mut [O], spread: bool| {
        let mut scratch = S::default();
        for (slab, out) in input.chunks_exact(slab).zip(out.chunks_exact_mut(inner)) {
            of_slab(slab, out, &mut scratch, spread);
        }
    };
    if out.len() < FEW * inner {
        return of_slabs(input, out, shared);
    }
    if !shared {
        return of_slabs(input, out, false);
    }
    let task = (shared_from / size_of::<I>() / FEW).min(TASK);
    par_out_chunks(out, items_per_task(task, slab) * inner, &|start, out| {
        of_slabs(&input[start * len..], out, false);
    });
}

/// Takes each element of a row into the total of its own column, as many as
/// there are of both.
pub(super) type TakeRow<'a, A, I> = &'a (dyn Fn(&mut [A], &[I]) + Sync);

/// Whether totals are ones that no other row can change.
pub(super) type Settled<'a, A> = &'a (dyn Fn(&[A]) -> bool + Sync);

/// The fold of each column of a slab into a total.
pub(super) struct ColumnFold<'a, A, I> {
    /// The total of no elements.
    pub(super) of_none: A,
    /// What takes a row of elements into the totals of the rows above it.
    pub(super) take: TakeRow<'a, A, I>,
    /// What takes the totals of other rows into them.
    pub(super) merge: TakeRow<'a, A, A>,
    /// For a fold whose totals may settle before its rows end: whether they
    /// have, all of them.
    pub(super) settled: Option<Settled<'a, A>>,
}

impl<A: Copy + Send + Sync, I: Sync> ColumnFold<'_, A, I> {
    /// The total of each column of each slab of `input` into `out`, laid out as
    /// for [`each_slab`]; slabs without an element leave theirs as they are.
    pub(super) fn over(&self, input: &[I], out: &mut [A], layout: [usize; 2]) {
        each_slab(
            input,
            out,
            layout,
            FOLD_PAR_BYTES,
            &|slab, totals, lanes, spread| self.totals(slab, totals, lanes, spread),
        );
    }

    /// The totals of the columns of `slab`, rows as wide as `totals`: across
    /// the pool where `spread`. `lanes` is scratch.
    ///
    /// The slab is read a row after another, in the order it lies in memory:
    /// down one column at a time every read is a row from the last, and none
    /// of it vectorizes.
    pub(super) fn totals(&self, slab: &[I], totals: &mut [A], lanes: &mut Vec<A>, spread: bool) {
        totals.fill(self.of_none);
        let first = match self.settled {
            _ if !spread => slab.len(),
            // A few rows often settle all of it, and cost less to read than
            // the rest does to share out.
            Some(_) => {
                let row = size_of_val(slab) * totals.len() / slab.len();
                (FIRST_BYTES.div_ceil(row) * totals.len()).min(slab.len())
            }
            None => 0,
        };
        let (first, rest) = slab.split_at(first);
        if !self.take_rows(first, totals, lanes) && !rest.is_empty() {
            self.take_across_pool(rest, totals);
        }
    }

    /// Takes the rows of `slab` into `totals` across the pool: in bands of
    /// rows where there are enough of them, and in bands of columns otherwise.
    fn take_across_pool(&self, slab: &[I], totals: &mut [A]) {
        let cols = totals.len();
        let rows = slab.len() / cols;
        let band = rows.div_ceil(BANDS_OF_ROWS).max(ROWS_PER_BAND);
        if rows.div_ceil(band) < FEW {
            par_out_chunks(totals, column_band(cols), &|start, totals| {
                self.until_settled(slab, cols, totals, &mut |rows, totals| {
                    rows.chunks(cols)
                        .for_each(|row| (self.take)(totals, &row[start..]));
                });
            });
            return;
        }
        let of_band = |nth: usize| {
            let rows = nth * band..((nth + 1) * band).min(rows);
            let mut totals = vec![self.of_none; cols];
            let rows = &slab[rows.start * cols..rows.end * cols];
            self.take_rows(rows, &mut totals, &mut Vec::new());
            totals
        };
        for band in par_map_indexed(rows.div_ceil(band), &of_band) {
            (self.merge)(totals, &band);
        }
    }

    /// Takes the rows of `slab` into `totals` on this thread, and gives whether
    /// they have settled.
    ///
    /// The rows are taken in order where [`rows_in_order`] says so. Narrower
    /// ones are taken side by side, as rows of [`NARROW_ROW`] or so, into totals
    /// of their own, `lanes`.
    fn take_rows(&self, slab: &[I], totals: &mut [A], lanes: &mut Vec<A>) -> bool {
        let cols = totals.len();
        let width = NARROW_ROW.div_ceil(cols) * cols;
        self.until_settled(slab, cols, totals, &mut |rows, totals| {
            if rows_in_order(cols) || rows.len() <= width {
                rows.chunks(cols).for_each(|row| (self.take)(totals, row));
                return;
            }
            lanes.clear();
            lanes.resize(width, self.of_none);
            rows.chunks(width).for_each(|row| (self.take)(lanes, row));
            lanes
                .chunks_exact(cols)
                .for_each(|lane| (self.merge)(totals, lane));
        })
    }

    /// Has `take` take the rows of `slab`, `cols` wide, into `totals`, in
    /// order, and gives whether they have settled.
    ///
    /// All of them are taken at once, but for a fold whose totals may settle:
    /// then one is, which is often all it takes, a few more, and from there on
    /// twice as many as the last time until they have. The asking costs little
    /// beside the rows, and past the first few, fewer of them are read in vain
    /// than had to be.
    fn until_settled(
        &self,
        slab: &[I],
        cols: usize,
        totals: &mut [A],
        take: &mut dyn FnMut(&[I], &mut [A]),
    ) -> bool {
        let Some(settled) = self.settled else {
            take(slab, totals);
            return false;
        };
        let few = ASKED_AGAIN.div_ceil(cols) * cols;
        let (mut rest, mut next) = (slab, cols);
        while !rest.is_empty() {
            let (rows, after) = rest.split_at(next.min(rest.len()));
            take(rows, totals);
            if settled(totals) {
                return true;
            }
            (rest, next) = (after, (next * 2).max(few));
        }
        false
    }
}

/// Takes each of `values` into the total at its own place, by `combine`: the
/// loop a [`TakeRow`] is.
#[inline(always)]
pub(super) fn join<A: Copy, V: Copy>(totals: &mut [A], values: &[V], combine: impl Fn(A, V) -> A) {
    for (total, &value) in totals.iter_mut().zip(values) {
        *total = combine(*total, value);
    }
}

/// Folds each run of `len` elements of `input`, one or more of them, into its
/// own place in `out`, the runs lying one after another: `of_run` takes a run,
/// or a piece of one, `merge` joins what it makes of two pieces side by side,
/// and `of_none` is what it makes of none.
pub(super) fn fold_runs<I: Sync, A: Copy + Send + Sync>(
    input: &[I],
    out: &mut [A],
    len: usize,
    of_none: A,
    of_run: &(dyn Fn(&[I]) -> A + Sync),
    merge: &(dyn Fn(A, A) -> A + Sync),
) {
    debug_assert!(len > 0 && input.len() == out.len() * len);
    if out.len() < FEW {
        for (run, slot) in input.chunks_exact(len).zip(out) {
            *slot = par_fold_chunks(run, PIECE, of_none, &|_, piece| of_run(piece), merge);
        }
        return;
    }
    let bytes = std::mem::size_of_val(input);
    par_out_chunks_sized(out, outputs_per_task(len), bytes, &|start, out| {
        for (run, slot) in input[start * len..].chunks_exact(len).zip(out) {
            *slot = of_run(run);
        }
    });
}

/// How many elements of a run a task takes, where one is spread across the
/// pool.
const PIECE: usize = 8192;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    fn numbers(count: usize) -> Vec<i64> {
        (0..count as i64)
            .map(|i| (i * 7919 + 13) % 1009 - 500)
            .collect()
    }

    /// Slabs narrow and wide, of a few rows and of many, one, several and
    /// enough to share out.
    const SLABS: &[[usize; 3]] = &[
        [1, 3, 5],
        [1, 1, 70],
        [3, 65, 2],
        [5, 9, 64],
        [6, 40, 3],
        [1, 700, 500],
        [2, 5000, 60],
        [1, 90_000, 3],
        [1, 40, 9000],
        [70, 100, 50],
    ];

    /// Each total is that of its own column, however a slab is cut.
    #[test]
    fn every_cut_folds_each_column() {
        for &[outer, len, inner] in SLABS {
            let values = numbers(outer * len * inner);
            let add = |totals: &mut [i64], row: &[i64]| join(totals, row, |a, b| a + b);
            let sums = ColumnFold {
                of_none: 0,
                take: &add,
                merge: &add,
                settled: None,
            };
            let mut out = vec![7; outer * inner];
            sums.over(&values, &mut out, [len, inner]);
            for (at, &total) in out.iter().enumerate() {
                let (slab, column) = (at / inner, at % inner);
                let column = values[slab * len * inner..][..len * inner][column..].iter();
                let want: i64 = column.step_by(inner).sum();
                assert_eq!(total, want, "{outer} {len} {inner} at {at}");
            }
        }
    }

    /// A fold whose totals settle gives what it would by reading every row,
    /// whether all of them do in the first, some near the end or some not at
    /// all; and where the first row settles them no other is read.
    #[test]
    fn a_fold_stops_where_its_totals_settle() {
        for &[outer, len, inner] in SLABS {
            // The row that settles each column, past the last for one that
            // stays open.
            let kinds: [&dyn Fn(usize) -> usize; 3] =
                [&|_| 0, &|at| at * 7919 % len, &|at| at * 7919 % (len + 1)];
            for (kind, settles_at) in kinds.into_iter().enumerate() {
                let mut values = vec![0i64; outer * len * inner];
                let mut want = vec![false; outer * inner];
                for (at, want) in want.iter_mut().enumerate() {
                    let row = settles_at(at);
                    *want = row < len;
                    if *want {
                        values[(at / inner * len + row) * inner + at % inner] = 1;
                    }
                }
                let read = AtomicUsize::new(0);
                let take = |any: &mut [bool], row: &[i64]| {
                    read.fetch_add(any.len().min(row.len()), Relaxed);
                    join(any, row, |any, value| any | (value != 0));
                };
                let any = ColumnFold {
                    of_none: false,
                    take: &take,
                    merge: &|any: &mut [bool], row: &[bool]| join(any, row, |a, b| a | b),
                    settled: Some(&|any| any.iter().all(|&any| any)),
                };
                let mut out = vec![true; outer * inner];
                any.over(&values, &mut out, [len, inner]);
                assert!(out == want, "{outer} {len} {inner} {kind}");
                let read = read.into_inner();
                assert!(read <= values.len(), "{outer} {len} {inner} {kind}");
                if kind == 0 {
                    assert_eq!(read, out.len(), "{outer} {len} {inner}");
                }
            }
        }
    }
}
