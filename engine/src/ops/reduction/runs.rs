// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The runs a reduction reads: the elements it reduces to one, side by side,
//! and how they lie in a tensor.

use super::core_impl::Axes;
use crate::{
    device::Device,
    error::Result,
    ops::map::{items_per_task, par_out_chunks},
    tensor::{Shape, Tensor, TensorElement},
};
use std::{borrow::Cow, ops::Range};

pub(super) use crate::ops::map::TASK;

/// Elements of whole runs to a task where what is done is a pass or two over
/// them in vector lanes, four times the ordinary [`TASK`].
pub(super) const LIGHT_TASK: usize = 4 * TASK;

/// Elements of whole runs to a task where each of them costs as much as a pair
/// of floats carried through some tens of operations, a quarter of the
/// ordinary [`TASK`].
pub(super) const HEAVY_TASK: usize = TASK / 4;

/// How `tensor` lies along `axis`: as slabs of `len` rows each, a row being the
/// `inner` elements side by side.
pub(super) fn slabs_of(tensor: &Tensor, axis: usize) -> [usize; 2] {
    let dims = tensor.shape().dims();
    [dims[axis], dims[axis + 1..].iter().product()]
}

/// A reduction over some axes of a tensor, as the runs it reads. With the
/// axes it keeps first and those it reduces behind them, each in their own
/// order, a run is one slice. Which axes a caller's `dim` names is for
/// `reduced_axes` and `sliced_axes` to say.
pub(super) struct Runs {
    /// The tensor's shape.
    dims: Axes,
    /// Its axes, the kept ones and then the reduced.
    order: Axes,
    /// How many are kept.
    kept: usize,
    /// How many runs there are, and how long each of them is.
    pub(super) count: usize,
    pub(super) len: usize,
}

impl Runs {
    /// The runs of a reduction of a tensor of `shape` over its axes numbered
    /// `axes`. Over none of them, each element is a run of its own.
    pub(super) fn over(shape: &Shape, axes: &[usize]) -> Self {
        let dims = Axes::from_slice(shape.dims());
        debug_assert!(
            axes.iter().all(|&d| d < dims.len()),
            "axes {axes:?} of {dims:?}"
        );
        let mut order = Axes::with_capacity(dims.len());
        order.extend((0..dims.len()).filter(|d| !axes.contains(d)));
        let kept = order.len();
        order.extend((0..dims.len()).filter(|d| axes.contains(d)));
        let extent = |axes: &[usize]| axes.iter().map(|&d| dims[d]).product();
        let (count, len) = (extent(&order[..kept]), extent(&order[kept..]));
        Self {
            dims,
            order,
            kept,
            count,
            len,
        }
    }

    /// The axes reduced, in order.
    pub(super) fn axes(&self) -> &[usize] {
        &self.order[self.kept..]
    }

    /// The shape of what the reduction gives, a reduced axis staying at
    /// extent one where `keepdim`.
    pub(super) fn output_shape(&self, keepdim: bool) -> Shape {
        if !keepdim {
            let kept = &self.order[..self.kept];
            return Shape::new(kept.iter().map(|&d| self.dims[d]).collect());
        }
        let mut dims = self.dims.to_vec();
        for &d in self.axes() {
            dims[d] = 1;
        }
        Shape::new(dims)
    }

    /// The reduction as steps, for one that may be taken so: over each block
    /// of its axes that are side by side, the last first, of what the steps
    /// before have left of the tensor. Each is the layout it reads, `[before,
    /// len, after]`: `before` slabs of `after` runs beside one another, of
    /// `len` elements each. Over no axis there is none to take.
    pub(super) fn steps(&self) -> impl Iterator<Item = [usize; 3]> {
        let blocks = self.axes().chunk_by(|a, b| a + 1 == *b).rev();
        blocks.map(|block| {
            let (first, end) = (block[0], block[0] + block.len());
            let kept = self.order[..self.kept].iter().filter(|&&d| d >= end);
            [
                self.dims[..first].iter().product(),
                self.dims[first..end].iter().product(),
                kept.map(|&d| self.dims[d]).product(),
            ]
        })
    }

    /// The runs in the tensor as it stands, where it reduces axes side by
    /// side: the one of [`Runs::steps`] it is. Over no axis each element is a
    /// run.
    pub(super) fn block(&self) -> Option<[usize; 3]> {
        let axes = self.axes();
        let Some((&first, &last)) = axes.first().zip(axes.last()) else {
            return Some([self.count, 1, 1]);
        };
        let extent = |dims: &[usize]| dims.iter().product();
        let (before, after) = (&self.dims[..first], &self.dims[last + 1..]);
        (last - first + 1 == axes.len()).then(|| [extent(before), self.len, extent(after)])
    }

    /// Whether the reduced axes are the last as they stand.
    fn in_place(&self) -> bool {
        self.order.is_sorted()
    }

    /// `tensor`'s elements run after run: a row for each, contiguous, and
    /// outside the graph.
    pub(super) fn rows(&self, tensor: &Tensor) -> Result<Tensor> {
        let mut rows = tensor.detach();
        if !self.in_place() {
            rows = rows.permute(self.order.iter().map(|&d| d as isize).collect())?;
        }
        (rows.contiguous()?).reshape(Shape::new(vec![self.count, self.len]))
    }

    /// Where run number `run` lies among the elements as [`Runs::rows`] lays
    /// them.
    pub(super) fn span(&self, run: usize) -> Range<usize> {
        run * self.len..(run + 1) * self.len
    }

    /// `rows`, laid out as [`Runs::rows`] lays the tensor's elements, in the
    /// tensor's own shape.
    pub(super) fn restored(&self, rows: &Tensor) -> Result<Tensor> {
        let moved = self.order.iter().map(|&d| self.dims[d]).collect();
        let moved = rows.reshape(Shape::new(moved))?;
        if self.in_place() {
            return Ok(moved);
        }
        let mut back = vec![0; self.order.len()];
        for (place, &d) in self.order.iter().enumerate() {
            back[d] = place as isize;
        }
        moved.permute(back)?.contiguous()
    }

    /// `tensor` with its runs beside one another, and how many are: itself
    /// where it reduces axes side by side, and otherwise [`Runs::rows`], where
    /// each is on its own.
    pub(super) fn columns<'a>(&self, tensor: &'a Tensor) -> Result<(Cow<'a, Tensor>, usize)> {
        match self.block() {
            Some([_, _, after]) => Ok((Cow::Borrowed(tensor), after)),
            None => Ok((Cow::Owned(self.rows(tensor)?), 1)),
        }
    }

    /// `columns`, laid out as [`Runs::columns`] lays the tensor's elements,
    /// in the tensor's own shape.
    pub(super) fn restored_columns(&self, columns: &Tensor) -> Result<Tensor> {
        match self.block() {
            Some(_) => columns.reshape(Shape::new(self.dims.to_vec())),
            None => self.restored(columns),
        }
    }

    /// Has `write` fill every run's part of `out` -- equal parts, in the order
    /// of the runs -- given the run's number: across the pool, in tasks of
    /// `per_task` elements of the runs or a little fewer, and one run at the
    /// least, each with a scratch of its own from `scratch`.
    pub(super) fn share<T: Send, S>(
        &self,
        out: &mut [T],
        per_task: usize,
        scratch: impl Fn() -> S + Sync,
        write: impl Fn(usize, &mut [T], &mut S) + Sync,
    ) {
        let width = out.len() / self.count.max(1);
        debug_assert_eq!(out.len(), width * self.count, "{} runs", self.count);
        let task = items_per_task(per_task, self.len) * width;
        par_out_chunks(out, task, &|start, parts| {
            let mut scratch = scratch();
            for (run, part) in (start / width..).zip(parts.chunks_exact_mut(width)) {
                write(run, part, &mut scratch);
            }
        });
    }

    /// `of` each run, by its number, shared out as [`Runs::share`] does.
    pub(super) fn map<S: Default, T: Clone + Default + Send>(
        &self,
        per_task: usize,
        of: impl Fn(usize, &mut S) -> T + Sync,
    ) -> Vec<T> {
        let mut out = vec![T::default(); self.count];
        self.share(&mut out, per_task, S::default, |run, slot, scratch| {
            slot[0] = of(run, scratch)
        });
        out
    }

    /// A tensor in the shape of the one reduced and on `device`, a run's
    /// elements as `write` leaves them, given its number: shared out as
    /// [`Runs::share`] does.
    pub(super) fn fill<S: Default, T: TensorElement + Default>(
        &self,
        per_task: usize,
        device: Device,
        write: impl Fn(usize, &mut [T], &mut S) + Sync,
    ) -> Result<Tensor> {
        let mut out = vec![T::default(); self.count * self.len];
        self.share(&mut out, per_task, S::default, write);
        let rows = Shape::new(vec![self.count, self.len]);
        self.restored(&Tensor::from_vec(out, rows, device))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tensor_of;

    fn counting(dims: &[usize]) -> Tensor {
        let count: usize = dims.iter().product();
        tensor_of((0..count as i64).collect(), dims.to_vec(), false)
    }

    fn read(tensor: &Tensor) -> &[i64] {
        tensor.values().unwrap()
    }

    /// The runs over any axes, in any order named, hold what indexing the
    /// tensor over them gives, and go back to where they came from.
    #[test]
    fn runs_hold_the_reduced_elements_and_go_back() {
        let tensor = counting(&[2, 3, 4]);
        for (axes, count, len, reduced, kept) in [
            (vec![0, 1, 2], 1, 24, vec![], vec![1, 1, 1]),
            (vec![1], 8, 3, vec![2, 4], vec![2, 1, 4]),
            (vec![2, 0], 3, 8, vec![3], vec![1, 3, 1]),
            (vec![0], 12, 2, vec![3, 4], vec![1, 3, 4]),
            (vec![], 24, 1, vec![2, 3, 4], vec![2, 3, 4]),
        ] {
            let runs = Runs::over(tensor.shape(), &axes);
            assert_eq!((runs.count, runs.len), (count, len), "{axes:?}");
            assert_eq!(runs.output_shape(false).dims(), reduced, "{axes:?}");
            assert_eq!(runs.output_shape(true).dims(), kept, "{axes:?}");
            let rows = runs.rows(&tensor).unwrap();
            assert_eq!(rows.shape().dims(), [count, len], "{axes:?}");
            let back = runs.restored(&rows).unwrap();
            assert_eq!(back.shape(), tensor.shape(), "{axes:?}");
            assert_eq!(read(&back), read(&tensor), "{axes:?}");
        }
        let runs = Runs::over(tensor.shape(), &[0, 2]);
        let rows = runs.rows(&tensor).unwrap();
        assert_eq!(read(&rows)[runs.span(0)], [0, 1, 2, 3, 12, 13, 14, 15]);
        assert_eq!(read(&rows)[runs.span(2)], [8, 9, 10, 11, 20, 21, 22, 23]);
    }

    /// Beside one another the runs are the tensor's own columns where it
    /// reduces axes side by side, and rows otherwise; either goes back.
    #[test]
    fn runs_beside_one_another_go_back() {
        let tensor = counting(&[2, 3, 4]);
        for (axes, after, shape) in [
            (vec![0], 12, vec![2, 3, 4]),
            (vec![1], 4, vec![2, 3, 4]),
            (vec![1, 2], 1, vec![2, 3, 4]),
            (vec![0, 2], 1, vec![3, 8]),
            (vec![], 1, vec![2, 3, 4]),
        ] {
            let runs = Runs::over(tensor.shape(), &axes);
            let (columns, beside) = runs.columns(&tensor).unwrap();
            assert_eq!(beside, after, "{axes:?}");
            assert_eq!(columns.shape().dims(), shape, "{axes:?}");
            let back = runs.restored_columns(&columns).unwrap();
            assert_eq!(back.shape(), tensor.shape(), "{axes:?}");
            assert_eq!(read(&back), read(&tensor), "{axes:?}");
        }
    }

    /// Axes side by side are a block of the tensor as it stands, as no axis
    /// is, and others are not: those are reduced a block at a time, each of
    /// what is left.
    #[test]
    fn axes_side_by_side_are_a_block() {
        let shape = Shape::new(vec![2, 3, 4, 5]);
        for (axes, block) in [
            (vec![0], Some([1, 2, 60])),
            (vec![2, 1], Some([2, 12, 5])),
            (vec![3], Some([24, 5, 1])),
            (vec![0, 1, 2, 3], Some([1, 120, 1])),
            (vec![0, 2], None),
            (vec![], Some([120, 1, 1])),
        ] {
            assert_eq!(Runs::over(&shape, &axes).block(), block, "{axes:?}");
        }
        let steps = |axes: &[usize]| Runs::over(&shape, axes).steps().collect::<Vec<_>>();
        assert_eq!(steps(&[0, 2, 3]), [[6, 20, 1], [1, 2, 3]]);
        assert_eq!(steps(&[0, 2]), [[6, 4, 5], [1, 2, 15]]);
        assert_eq!(steps(&[1, 3]), [[24, 5, 1], [2, 3, 4]]);
        assert!(steps(&[]).is_empty());
    }

    /// A scalar is a run of one element, over the none it has.
    #[test]
    fn a_scalar_is_a_run_of_one() {
        let scalar = counting(&[]);
        let runs = Runs::over(scalar.shape(), &[]);
        assert_eq!((runs.count, runs.len), (1, 1));
        assert_eq!(runs.output_shape(true).ndim(), 0);
        let back = runs.restored(&runs.rows(&scalar).unwrap()).unwrap();
        assert_eq!(back.ndim(), 0);
    }

    /// Every run is taken once, by its number, in tasks smaller than a run or
    /// of many, each of which keeps its scratch from one to the next.
    #[test]
    fn every_run_is_shared_out_once() {
        let tensor = counting(&[50, 3, 40]);
        let runs = Runs::over(tensor.shape(), &[0, 2]);
        let rows = runs.rows(&tensor).unwrap();
        let rows = read(&rows);
        for per_task in [1, 5000, 1 << 20] {
            let sums = runs.map(per_task, |run, seen: &mut Vec<usize>| {
                assert!(!seen.contains(&run));
                seen.push(run);
                rows[runs.span(run)].iter().sum::<i64>()
            });
            let sum = |run| rows[runs.span(run)].iter().sum::<i64>();
            assert_eq!(sums, [sum(0), sum(1), sum(2)]);
            let negated = runs.fill(per_task, tensor.device(), |run, out, _: &mut ()| {
                for (slot, value) in out.iter_mut().zip(&rows[runs.span(run)]) {
                    *slot = -value;
                }
            });
            let negated = negated.unwrap();
            assert_eq!(negated.shape(), tensor.shape());
            assert!((read(&negated).iter().zip(read(&tensor))).all(|(a, b)| *a == -b));
        }
        let empty = Runs::over(&Shape::new(vec![0, 3]), &[1]);
        assert!(empty.map(1, |_, _: &mut ()| 1i64).is_empty());
        let none = Runs::over(&Shape::new(vec![2, 0]), &[1]);
        assert_eq!(none.map(1, |run, _: &mut ()| run), [0, 1]);
    }
}
