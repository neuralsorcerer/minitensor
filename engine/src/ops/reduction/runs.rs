// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The runs a reduction reads: the elements it reduces to one, side by side.

use crate::{
    error::Result,
    tensor::{Shape, Tensor},
};

/// A reduction over some axes of a tensor, as the runs it reads. With the
/// axes it keeps first and those it reduces behind them, each in their own
/// order, a run is one slice. Which axes a caller's `dim` names is for
/// `reduced_axes` and `sliced_axes` to say.
pub(super) struct Runs {
    /// The tensor's shape.
    dims: Vec<usize>,
    /// Its axes, the kept ones and then the reduced.
    order: Vec<usize>,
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
        let dims = shape.dims().to_vec();
        let (mut order, reduced): (Vec<usize>, Vec<usize>) =
            (0..dims.len()).partition(|d| !axes.contains(d));
        let kept = order.len();
        order.extend(reduced);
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

    /// How many whole runs a task of `elements` or a little fewer takes.
    pub(super) fn per_task(&self, elements: usize) -> usize {
        (elements / self.len.max(1)).max(1)
    }

    /// The shape of what the reduction gives, a reduced axis staying at
    /// extent one where `keepdim`.
    pub(super) fn output_shape(&self, keepdim: bool) -> Shape {
        if !keepdim {
            let kept = &self.order[..self.kept];
            return Shape::new(kept.iter().map(|&d| self.dims[d]).collect());
        }
        let mut dims = self.dims.clone();
        for &d in self.axes() {
            dims[d] = 1;
        }
        Shape::new(dims)
    }

    /// The runs in the tensor as it stands, where it reduces axes side by
    /// side: `[before, len, after]`, `before` blocks of `after` runs beside
    /// one another.
    pub(super) fn block(&self) -> Option<[usize; 3]> {
        let (&first, &last) = (self.axes().first()?, self.axes().last()?);
        let extent = |dims: &[usize]| dims.iter().product();
        (last - first + 1 == self.axes().len()).then(|| {
            let after = extent(&self.dims[last + 1..]);
            [extent(&self.dims[..first]), self.len, after]
        })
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{device::Device, tensor::TensorData};
    use std::sync::Arc;

    fn counting(dims: &[usize]) -> Tensor {
        let count: usize = dims.iter().product();
        let data = TensorData::from_vec_f64((0..count).map(|v| v as f64).collect(), Device::cpu());
        let shape = Shape::new(dims.to_vec());
        let dtype = crate::tensor::DataType::Float64;
        Tensor::new(Arc::new(data), shape, dtype, Device::cpu(), false)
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
            assert_eq!(
                back.data().as_f64_slice(),
                tensor.data().as_f64_slice(),
                "{axes:?}"
            );
        }
        let runs = Runs::over(tensor.shape(), &[0, 2]);
        let rows = runs.rows(&tensor).unwrap();
        let first = &rows.data().as_f64_slice().unwrap()[..8];
        assert_eq!(first, [0.0, 1.0, 2.0, 3.0, 12.0, 13.0, 14.0, 15.0]);
    }

    /// Axes side by side are a block of the tensor as it stands, others are
    /// not, and no axis is none.
    #[test]
    fn axes_side_by_side_are_a_block() {
        let shape = Shape::new(vec![2, 3, 4, 5]);
        for (axes, block) in [
            (vec![0], Some([1, 2, 60])),
            (vec![2, 1], Some([2, 12, 5])),
            (vec![3], Some([24, 5, 1])),
            (vec![0, 1, 2, 3], Some([1, 120, 1])),
            (vec![0, 2], None),
            (vec![], None),
        ] {
            assert_eq!(Runs::over(&shape, &axes).block(), block, "{axes:?}");
        }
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
}
