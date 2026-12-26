// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The extrema of a tensor: the values over any axes, the places along one,
//! and both. A NaN is the extremum of any slice it is in, or is passed over.

use super::{
    boolean_impl::truths,
    core_impl::{ensure_non_empty, reduced_axes, single_axis},
    greatest_impl::{Extremum, Ordered},
    numbers_impl::holds_nan,
    runs_impl::Runs,
    ties_impl::{elements_at, with_tied_grad},
};
use crate::{
    autograd::empty_result_of,
    error::{MinitensorError, Result},
    ops::util::normalize_dim,
    tensor::{DataType, Tensor},
};
use std::borrow::Cow;

/// The largest element of `tensor`, or of each slice of it along `dim`; a
/// slice without one is refused.
///
/// A NaN in a slice is its largest. The gradient is shared evenly among the
/// elements equal to it; that of [`max_with_indices`] goes to the one it
/// names.
pub fn max(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    extremum(tensor, single_axis(dim), keepdim, Extremum::MAX, "max")
}

/// The smallest element of `tensor`, or of each slice of it along `dim`. See
/// [`max`].
pub fn min(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    extremum(tensor, single_axis(dim), keepdim, Extremum::MIN, "min")
}

/// The largest number of `tensor`, or of each slice of it along `dim`: a NaN
/// is passed over, and the largest of nothing else is NaN.
pub fn nanmax(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    let largest = Extremum::MAX.of_numbers();
    extremum(tensor, single_axis(dim), keepdim, largest, "nanmax")
}

/// The smallest number of `tensor`, or of each slice of it along `dim`. See
/// [`nanmax`].
pub fn nanmin(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    let smallest = Extremum::MIN.of_numbers();
    extremum(tensor, single_axis(dim), keepdim, smallest, "nanmin")
}

/// The largest element of `tensor`, or of each slice of it over any set of
/// axes: [`max`] of a list of them. The place of an element is one along a
/// single axis, which is why [`max_with_indices`] takes one alone.
pub fn amax(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    extremum(tensor, dim, keepdim, Extremum::MAX, "amax")
}

/// The smallest element over any set of axes: [`min`] of a list of them.
pub fn amin(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    extremum(tensor, dim, keepdim, Extremum::MIN, "amin")
}

/// The largest number over any set of axes, NaN passed over: [`nanmax`] of a
/// list of them.
pub fn nanamax(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let largest = Extremum::MAX.of_numbers();
    extremum(tensor, dim, keepdim, largest, "nanamax")
}

/// The smallest number over any set of axes, NaN passed over: [`nanmin`] of a
/// list of them.
pub fn nanamin(tensor: &Tensor, dim: Option<Vec<isize>>, keepdim: bool) -> Result<Tensor> {
    let smallest = Extremum::MIN.of_numbers();
    extremum(tensor, dim, keepdim, smallest, "nanamin")
}

/// The largest element of each slice along `dim`, and its place in it: the
/// first where several are equal, a NaN where there is one. The gradient goes
/// to the element there.
pub fn max_with_indices(tensor: &Tensor, dim: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
    with_places(tensor, dim, keepdim, Extremum::MAX, "max")
}

/// The smallest element of each slice along `dim`, and its place in it. See
/// [`max_with_indices`].
pub fn min_with_indices(tensor: &Tensor, dim: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
    with_places(tensor, dim, keepdim, Extremum::MIN, "min")
}

/// The largest number of each slice along `dim`, NaN passed over, and its
/// place in it: a NaN, at place 0, of a slice of nothing else.
pub fn nanmax_with_indices(tensor: &Tensor, dim: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
    let largest = Extremum::MAX.of_numbers();
    with_places(tensor, dim, keepdim, largest, "nanmax")
}

/// The smallest number of each slice along `dim`, NaN passed over, and its
/// place in it. See [`nanmax_with_indices`].
pub fn nanmin_with_indices(tensor: &Tensor, dim: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
    let smallest = Extremum::MIN.of_numbers();
    with_places(tensor, dim, keepdim, smallest, "nanmin")
}

/// The place of the first largest element of each slice along `dim`, or of
/// the whole tensor laid flat; a NaN's where there is one.
pub fn argmax(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    places_alone(tensor, dim, keepdim, Extremum::MAX, "argmax")
}

/// The place of the first smallest element. See [`argmax`].
pub fn argmin(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    places_alone(tensor, dim, keepdim, Extremum::MIN, "argmin")
}

/// The place of the first largest number along `dim`, or of the whole tensor
/// laid flat, NaN passed over; an error where a slice is nothing else.
pub fn nanargmax(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    let largest = Extremum::MAX.of_numbers();
    places_alone(tensor, dim, keepdim, largest, "nanargmax")
}

/// The place of the first smallest number. See [`nanargmax`].
pub fn nanargmin(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Result<Tensor> {
    let smallest = Extremum::MIN.of_numbers();
    places_alone(tensor, dim, keepdim, smallest, "nanargmin")
}

/// The extremum `sought` of each slice of `tensor` over `dims`: the first of
/// its elements that is it, though the gradient is shared evenly among all
/// that are equal to it. An error of `name`'s where a slice has no element.
fn extremum(
    tensor: &Tensor,
    dims: Option<Vec<isize>>,
    keepdim: bool,
    sought: Extremum,
    name: &str,
) -> Result<Tensor> {
    if dims.as_ref().is_some_and(Vec::is_empty) {
        // Over no axis each element is its own extremum.
        return Ok(tensor.clone());
    }
    let axes = reduced_axes(dims, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &axes);
    ensure_non_empty(runs.len, name)?;
    if runs.count == 0 {
        return empty_result_of(tensor, runs.output_shape(keepdim));
    }
    let values = extrema_of(tensor, &runs, keepdim, sought)?;
    with_tied_grad(values, tensor, runs, sought.skips_nan)
}

/// The extremum `sought` of each of `runs` of `tensor`, of one element or more,
/// each axis reduced staying at extent one where `keepdim`: no gradient.
pub(super) fn extrema_of(
    tensor: &Tensor,
    runs: &Runs,
    keepdim: bool,
    sought: Extremum,
) -> Result<Tensor> {
    fn values_of<T: Ordered>(tensor: &Tensor, runs: &Runs, sought: Extremum) -> Result<Vec<T>> {
        let mut values = Cow::Borrowed(tensor.values::<T>()?);
        // The first element that is it over all the axes is the first of those
        // that are the first over the later ones.
        for [_, len, after] in runs.steps() {
            values = Cow::Owned(sought.values(&values, [len, after]));
        }
        Ok(values.into_owned())
    }
    let (shape, device) = (runs.output_shape(keepdim), tensor.device());
    Ok(match tensor.dtype() {
        DataType::Float32 => {
            Tensor::from_vec(values_of::<f32>(tensor, runs, sought)?, shape, device)
        }
        DataType::Float64 => {
            Tensor::from_vec(values_of::<f64>(tensor, runs, sought)?, shape, device)
        }
        DataType::Int32 => Tensor::from_vec(values_of::<i32>(tensor, runs, sought)?, shape, device),
        DataType::Int64 => Tensor::from_vec(values_of::<i64>(tensor, runs, sought)?, shape, device),
        // The largest is whether any is true, and the least whether all are:
        // a search that ends where one settles it.
        DataType::Bool => truths(tensor, runs, keepdim, sought.least)?,
    })
}

/// The place of the extremum `sought` in each of `runs` of `tensor`, of one
/// element or more.
fn places_of(tensor: &Tensor, runs: &Runs, sought: Extremum) -> Result<Vec<i64>> {
    let (columns, after) = runs.columns(tensor)?;
    let layout = [runs.len, after];
    Ok(match tensor.dtype() {
        DataType::Float32 => sought.places::<f32>(columns.values()?, layout),
        DataType::Float64 => sought.places::<f64>(columns.values()?, layout),
        DataType::Int32 => sought.places::<i32>(columns.values()?, layout),
        DataType::Int64 => sought.places::<i64>(columns.values()?, layout),
        DataType::Bool => sought.places::<bool>(columns.values()?, layout),
    })
}

/// The extremum `sought` of each slice of `tensor` along `dim`, with its
/// place: the element there, to which its gradient goes. An error of `name`'s
/// where a slice has no element.
fn with_places(
    tensor: &Tensor,
    dim: isize,
    keepdim: bool,
    sought: Extremum,
    name: &str,
) -> Result<(Tensor, Tensor)> {
    let axis = normalize_dim(dim, tensor.ndim())?;
    let runs = Runs::over(tensor.shape(), &[axis]);
    ensure_non_empty(runs.len, name)?;
    elements_at(tensor, &runs, places_of(tensor, &runs, sought)?, keepdim)
}

/// The place alone, or that in the whole of `tensor` laid flat where `dim` is
/// none. An error of `name`'s where a slice has no element, or none that
/// counts.
fn places_alone(
    tensor: &Tensor,
    dim: Option<isize>,
    keepdim: bool,
    sought: Extremum,
    name: &str,
) -> Result<Tensor> {
    let runs = Runs::over(
        tensor.shape(),
        &reduced_axes(single_axis(dim), tensor.ndim())?,
    );
    ensure_non_empty(runs.len, name)?;
    let places = places_of(tensor, &runs, sought)?;
    if !sought.skips_nan {
        let shape = runs.output_shape(keepdim);
        return Ok(Tensor::from_vec(places, shape, tensor.device()));
    }
    let (numbers, places) = elements_at(&tensor.detach(), &runs, places, keepdim)?;
    // The place given for a slice of nothing but NaN is one of theirs.
    if holds_nan(&numbers) {
        return Err(MinitensorError::invalid_operation(format!(
            "{name}(): a slice of all-NaN values has no index to report"
        )));
    }
    Ok(places)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        autograd::backward_collect,
        test_support::{tensor_of, vector},
    };

    const NAN: f64 = f64::NAN;

    fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        tensor_of(data, shape, false)
    }

    fn at(places: &Tensor) -> Vec<i64> {
        places.values().unwrap().to_vec()
    }

    /// The values and bits of a float64 tensor.
    fn bits(tensor: &Tensor) -> Vec<u64> {
        tensor
            .values::<f64>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    #[test]
    fn nanargmax_and_nanargmin_skip_nan() {
        // The extreme sits next to a NaN in both directions, so a reduction
        // that let NaN win or lose would be visible.
        let t = tensor(vec![1.0, NAN, 9.0, NAN, -4.0], vec![5]);
        assert_eq!(at(&nanargmax(&t, None, false).unwrap()), vec![2]);
        assert_eq!(at(&nanargmin(&t, None, false).unwrap()), vec![4]);

        let rows = tensor(vec![NAN, 1.0, 2.0, 7.0, NAN, 3.0], vec![2, 3]);
        assert_eq!(at(&nanargmax(&rows, Some(1), false).unwrap()), vec![2, 0]);
        assert_eq!(at(&nanargmin(&rows, Some(1), false).unwrap()), vec![1, 2]);
    }

    #[test]
    fn nanargmax_still_reports_an_infinity_that_was_really_there() {
        // The least number there is, and still one: a NaN passed over is not
        // mistaken for it, nor it for a NaN.
        let t = tensor(vec![f64::NEG_INFINITY, NAN], vec![2]);
        assert_eq!(at(&nanargmax(&t, None, false).unwrap()), vec![0]);

        let t = tensor(vec![f64::INFINITY, 1.0, NAN], vec![3]);
        assert_eq!(at(&nanargmax(&t, None, false).unwrap()), vec![0]);
        assert_eq!(at(&nanargmin(&t, None, false).unwrap()), vec![1]);
    }

    #[test]
    fn a_nan_is_never_the_index_reported() {
        // The substitution this used to do pushed NaN to -inf, which made it
        // indistinguishable from an -inf that was there: `nanargmax` then
        // named index 0, a NaN. Skipping answers 1, the first index that
        // holds a number.
        let t = tensor(
            vec![NAN, f64::NEG_INFINITY, NAN, f64::NEG_INFINITY],
            vec![4],
        );
        assert_eq!(at(&nanargmax(&t, None, false).unwrap()), vec![1]);

        let t = tensor(vec![NAN, f64::INFINITY, NAN, f64::INFINITY], vec![4]);
        assert_eq!(at(&nanargmin(&t, None, false).unwrap()), vec![1]);

        // The same data reduced along a dim has to agree with it: one library
        // giving two answers for one question is worse than either answer.
        let rows = tensor(
            vec![NAN, f64::NEG_INFINITY, NAN, f64::NEG_INFINITY],
            vec![2, 2],
        );
        assert_eq!(at(&nanargmax(&rows, Some(1), false).unwrap()), vec![1, 1]);
        let rows = tensor(vec![NAN, f64::INFINITY, NAN, f64::INFINITY], vec![2, 2]);
        assert_eq!(at(&nanargmin(&rows, Some(1), false).unwrap()), vec![1, 1]);
    }

    #[test]
    fn an_index_among_nothing_but_nan_is_refused() {
        let all_nan = tensor(vec![NAN, NAN], vec![2]);
        assert!(nanargmax(&all_nan, None, false).is_err());
        assert!(nanargmin(&all_nan, None, false).is_err());

        // One all-NaN row among good ones is enough to refuse.
        let rows = tensor(vec![1.0, 2.0, NAN, NAN], vec![2, 2]);
        assert!(nanargmax(&rows, Some(1), false).is_err());
        // ...but the same data reduced the other way has a finite entry in
        // every slice, so it answers.
        assert_eq!(at(&nanargmax(&rows, Some(0), false).unwrap()), vec![0, 0]);
    }

    /// Of the values equal to the extremum, the two zeros among them, the
    /// first is the one reported, and of several NaNs the first: whatever the
    /// axes, by the values alone and by those with their places.
    #[test]
    fn an_extremum_is_the_first_element_that_is_one() {
        let other = f64::from_bits(NAN.to_bits() | 1);
        let rows = [
            [-0.0, 0.0, -1.0, -0.0],
            [0.0, -0.0, -1.0, 0.0],
            [1.0, other, NAN, 2.0],
        ];
        let firsts = [-0.0, 0.0, other].map(f64::to_bits);
        let t = tensor(rows.concat(), vec![3, 4]);
        assert_eq!(bits(&amax(&t, Some(vec![1]), false).unwrap()), firsts);
        assert_eq!(bits(&max(&t, Some(1), false).unwrap()), firsts);
        let (values, places) = max_with_indices(&t, 1, false).unwrap();
        assert_eq!(
            (bits(&values), at(&places)),
            (firsts.to_vec(), vec![0, 0, 1])
        );
        // Over axes with another between them, the first in the order of the
        // elements: a zero of the first slab before one of the second.
        let apart = tensor(
            vec![-1.0, 5.0, 0.0, 5.0, -0.0, 5.0, 0.0, 5.0],
            vec![2, 2, 2],
        );
        let largest = amax(&apart, Some(vec![0, 1]), false).unwrap();
        assert_eq!(bits(&largest), [0.0, 5.0].map(f64::to_bits));
        let largest = amax(&apart, Some(vec![0, 2]), false).unwrap();
        assert_eq!(bits(&largest), [5.0, 5.0].map(f64::to_bits));
        let columns = tensor(
            vec![-0.0, 3.0, 0.0, -2.0, -0.0, 0.0, 0.0, 1.0],
            vec![2, 2, 2],
        );
        let least = amin(&columns, Some(vec![0, 2]), false).unwrap();
        assert_eq!(bits(&least), [-0.0, -2.0].map(f64::to_bits));
    }

    /// A slice of no elements has no extremum, and an error names the function
    /// asked for; a tensor with no slices has nothing to report, and that is
    /// its answer.
    #[test]
    fn a_slice_of_nothing_is_refused_by_name() {
        let empty = tensor(vec![], vec![2, 0]);
        for (named, refused) in [
            ("max()", max(&empty, Some(1), false).unwrap_err()),
            ("nanmin()", nanmin(&empty, None, false).unwrap_err()),
            ("amin()", amin(&empty, Some(vec![0, 1]), false).unwrap_err()),
            (
                "nanargmax()",
                nanargmax(&empty, Some(-1), false).unwrap_err(),
            ),
        ] {
            assert!(refused.to_string().contains(named), "{named}: {refused}");
        }
        let none = amax(&empty, Some(vec![0]), true).unwrap();
        assert_eq!(none.shape().dims(), [1, 0]);
        let (values, places) = min_with_indices(&empty, 0, false).unwrap();
        assert_eq!((values.numel(), at(&places)), (0, vec![]));
    }

    /// Of integers and booleans no element is a NaN, and one of each dtype
    /// comes back as it was.
    #[test]
    fn every_dtype_has_extrema() {
        let ints = vector(vec![2i64, 5, i64::MAX, i64::MIN, 3]);
        assert_eq!(at(&nanargmax(&ints, None, false).unwrap()), [2]);
        assert_eq!(at(&nanargmin(&ints, None, true).unwrap()), [3]);
        assert_eq!(at(&nanmax(&ints, None, false).unwrap()), [i64::MAX]);
        assert_eq!(at(&min(&ints, None, false).unwrap()), [i64::MIN]);
        let truth = tensor_of(vec![false, true, false, false], vec![2, 2], false);
        let any = amax(&truth, Some(vec![1]), false).unwrap();
        assert_eq!(any.values::<bool>().unwrap(), [true, false]);
        let all = amin(&truth, None, false).unwrap();
        assert_eq!(all.values::<bool>().unwrap(), [false]);
    }

    /// The gradient of the values alone is shared by all that are equal to
    /// one, over all the axes at once; that of a value with its place goes to
    /// the element there.
    #[test]
    fn a_tie_shares_the_gradient_unless_a_place_is_named() {
        let slopes = |of: &dyn Fn(&Tensor) -> Tensor| {
            let t = tensor_of(vec![3.0, 1.0, 3.0, 2.0, 3.0, 3.0], vec![2, 3], true);
            let out = of(&t);
            let seed = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
            let grads = backward_collect(&out, Some(seed)).unwrap();
            let slopes = grads.get(&t.id()).unwrap();
            slopes.values::<f64>().unwrap().to_vec()
        };
        let whole = slopes(&|t| amax(t, None, false).unwrap());
        assert_eq!(whole, [0.25, 0.0, 0.25, 0.0, 0.25, 0.25]);
        let rows = slopes(&|t| max(t, Some(1), false).unwrap());
        assert_eq!(rows, [0.5, 0.0, 0.5, 0.0, 0.5, 0.5]);
        let named = slopes(&|t| max_with_indices(t, 1, false).unwrap().0);
        assert_eq!(named, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    }
}
