// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The first pass of a float32 result, in plain float64.
//!
//! Float64 has 29 bits more than a float32 to spare, so a result formed in it
//! with the roundings as they come nearly always lies clear of every point
//! halfway between two float32s, and a bound on what the roundings can have
//! moved it says when it does. The analysis is written here once, for the rows a
//! layer standardizes, for their gradients, for statistics that are given and for
//! the running ones:
//!
//! * a mean is the quotient of a carried sum, within a few units of its own last
//!   place of the exact one ([`Mean`]);
//! * the sum of the squared deviations is a carried sum too, each square rounded
//!   twice ([`squared_deviations`]);
//! * the inverse root is within half the relative error of what it is taken of,
//!   and its own two roundings, of the exact one ([`inverse_root`]);
//! * an output rounds once an operation from there ([`Scaled`]);
//! * and it is settled where both ends of its interval round alike ([`settled`]).
//!
//! Every bound is grown by [`MARGIN`], which covers the roundings of the bound's
//! own arithmetic.

use super::super::{Element, Output, two_sum};
use super::{Affine, Over, Row, Standardization};

/// How far a rounding to float64 moves a value at the most, relative to it.
pub(super) const UNIT: f64 = f64::EPSILON / 2.0;

/// What a bound is grown by, for the roundings of its own arithmetic.
pub(super) const MARGIN: f64 = 1.0 + 1.0 / (1u64 << 20) as f64;

/// A mean in float64, and what is known of how far the exact one is from it.
#[derive(Clone, Copy, Default)]
pub(super) struct Mean {
    pub(super) value: f64,
    /// The exact mean is within `bound` of `value + rest`.
    pub(super) rest: f64,
    pub(super) bound: f64,
}

impl Mean {
    /// The mean of `values`, all finite; None where it lies too far out to be
    /// bounded, and of none of them.
    #[inline(always)]
    pub(super) fn of(values: &[f64]) -> Option<Self> {
        let total = <f64 as Element>::block(values);
        let (value, rest, bound, ordinary) = total.quotient_parts::<false>(values.len() as f64);
        (ordinary || value == 0.0).then_some(Self { value, rest, bound })
    }

    /// How far the exact mean can be from `value`.
    #[inline(always)]
    pub(super) fn error(&self) -> f64 {
        (self.rest.abs() + self.bound) * MARGIN
    }
}

/// The sum of the squared deviations of `row` from its mean, and how far the
/// exact one can be from it, `squares` room for as many values as the row has.
///
/// Each square is within `3 2^-53` of itself, and the sum is carried; off the
/// exact mean `μ` the squares add up to `n (m - μ)^2` less than off `m`.
#[inline(always)]
pub(super) fn squared_deviations(row: &[f64], mean: &Mean, squares: &mut [f64]) -> (f64, f64) {
    for (square, &x) in squares.iter_mut().zip(row) {
        let d = x - mean.value;
        *square = d * d;
    }
    let total = <f64 as Element>::block(squares);
    let (sum, _) = two_sum(total.sum, total.error);
    let (n, off) = (row.len() as f64, mean.error());
    (sum, 4.0 * UNIT * sum + total.slack + n * off * off)
}

/// `1 / sqrt(square)`, and how far the inverse root of any number within
/// `error` of `square` can be from it, relative to it: half the relative error of
/// the square, and the roundings of the root and of the quotient. None unless
/// the square is a positive number that the error is small beside.
#[inline(always)]
pub(super) fn inverse_root(square: f64, error: f64) -> Option<(f64, f64)> {
    if !(square > 0.0 && square.is_finite() && error <= square * 2f64.powi(-30)) {
        return None;
    }
    let share = error / square;
    let relative = (0.5 * share * (1.0 + share) + 2.0 * UNIT) * MARGIN;
    Some((1.0 / square.sqrt(), relative))
}

/// The map of each value `x` to `z = (x - centre) factor`, which comes out
/// within `fixed + rate |x - centre| + UNIT |z|` of the exact number.
#[derive(Clone, Copy)]
pub(super) struct Scaled {
    centre: f64,
    factor: f64,
    fixed: f64,
    rate: f64,
}

impl Scaled {
    /// About a centre that is within `off` of the exact one, by a factor that is
    /// within `relative` of the exact one relative to it: the deviation is then
    /// within `off` and its own rounding.
    #[inline(always)]
    pub(super) fn new((centre, off): (f64, f64), (factor, relative): (f64, f64)) -> Self {
        Self {
            centre,
            factor,
            fixed: factor * (1.0 + relative) * off * MARGIN,
            rate: factor * (relative + UNIT * (1.0 + relative)) * MARGIN,
        }
    }

    /// `w z + b` for `x`, and how far the exact number can be from it: `|w|`
    /// times what bounds `z`, and the product's rounding and the sum's.
    #[inline(always)]
    pub(super) fn output(&self, x: f64, weight: f64, bias: f64) -> (f64, f64) {
        let d = x - self.centre;
        let z = d * self.factor;
        let p = z * weight;
        let y = p + bias;
        let bound = (weight.abs() * (self.fixed + self.rate * d.abs() + UNIT * z.abs())
            + UNIT * (p.abs() + y.abs()))
            * MARGIN
            + 4.0 * UNIT * y.abs();
        (y, bound)
    }
}

/// The value of `T` nearest every number within `bound` of `y`, and whether
/// there is one: both ends of the interval round to it, and so, rounding being
/// monotonic, does every number between them. The ends round themselves, which
/// `bound` is to allow for with four units of `y`; a zero's sign counts; and a
/// NaN, such as an infinite weight makes of a `z` rounded to zero, settles
/// nothing.
///
/// A pass over a row gathers what this leaves open, `open |= !known`: as
/// `clear &= known` the compiler does not lay the loop out lane by lane.
#[inline(always)]
pub(super) fn settled<T: Output>(y: f64, bound: f64) -> (T, bool) {
    let (low, high) = (y - bound, y + bound);
    let value = T::narrow(high);
    let alike = T::narrow(low).widen().to_bits() == value.widen().to_bits();
    (value, alike & !high.is_nan())
}

/// What a row's values are taken less, and the deviations times.
pub(super) struct Statistics {
    pub(super) mean: Mean,
    /// The factor, within `relative` of the exact one relative to it.
    pub(super) scale: f64,
    pub(super) relative: f64,
}

impl Statistics {
    /// Those a row is standardized by, `squares` room for as many values as it
    /// has: None where one cannot be bounded.
    #[inline(always)]
    pub(super) fn of(row: &[f64], by: Standardization, squares: &mut [f64]) -> Option<Self> {
        let n = row.len() as f64;
        let mean = by.mean(row)?;
        let (sum, off) = squared_deviations(row, &mean, squares);
        // The quotient and the floor's sum round once each.
        let square = sum / n + by.eps;
        let error = off / n * MARGIN + 2.0 * UNIT * square;
        let (scale, relative) = inverse_root(square, error)?;
        Some(Self {
            mean,
            scale,
            relative,
        })
    }

    /// Those of a spread's gradient; see [`Over::Spread`].
    #[inline(always)]
    fn spread(row: &[f64], (ddof, root): (usize, bool), squares: &mut [f64]) -> Option<Self> {
        let mean = Mean::of(row)?;
        let free = row.len() as f64 - ddof as f64;
        let (scale, relative) = if root {
            let (sum, off) = squared_deviations(row, &mean, squares);
            let square = sum * free;
            inverse_root(square, off * free * MARGIN + UNIT * square)?
        } else {
            (2.0 / free, UNIT * MARGIN)
        };
        Some(Self {
            mean,
            scale,
            relative,
        })
    }

    /// Each of `row` by these statistics, times its weight and plus its bias,
    /// into `out`: whether every one is settled.
    #[inline(always)]
    fn outputs<T: Output>(&self, row: &[f64], affine: Affine<'_>, out: &mut [T]) -> bool {
        let centre = (self.mean.value, self.mean.error());
        let scaled = Scaled::new(centre, (self.scale, self.relative));
        // A loop for each kind of parameter, so that none is tested or looked up
        // through an option for each value.
        let len = row.len();
        match affine {
            Affine::Constant(weight, bias) => each(row, scaled, |_| weight, |_| bias, out),
            Affine::Each(Some(w), Some(b)) => {
                let (w, b) = (&w[..len], &b[..len]);
                each(row, scaled, |i| w[i], |i| b[i], out)
            }
            Affine::Each(Some(w), None) => {
                let w = &w[..len];
                each(row, scaled, |i| w[i], |_| -0.0, out)
            }
            Affine::Each(None, Some(b)) => {
                let b = &b[..len];
                each(row, scaled, |_| 1.0, |i| b[i], out)
            }
            Affine::Identity | Affine::Each(None, None) => {
                each(row, scaled, |_| 1.0, |_| -0.0, out)
            }
        }
    }
}

/// Each of `row` through `scaled`, with the weight and the bias at its place,
/// into `out`: whether every one is settled.
#[inline(always)]
fn each<T: Output>(
    row: &[f64],
    scaled: Scaled,
    weight: impl Fn(usize) -> f64,
    bias: impl Fn(usize) -> f64,
    out: &mut [T],
) -> bool {
    let mut open = false;
    for (i, (cell, &x)) in out.iter_mut().zip(row).enumerate() {
        let (y, bound) = scaled.output(x, weight(i), bias(i));
        let (value, known) = settled(y, bound);
        *cell = value;
        open |= !known;
    }
    !open
}

/// The outputs of a row of finite values for a float32 result, `squares` room
/// for as many: whether every one is settled. In the widest build the CPU runs:
/// built with AVX2 it holds four float64s to a register, and Rust neither fuses
/// nor reorders the arithmetic, so every value and bound is the same to the bit.
pub(super) fn plain_row<T: Output>(
    row: &[f64],
    squares: &mut [f64],
    shape: &Row<'_>,
    out: &mut [T],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::simd::simd_capabilities().avx2_fma {
        // SAFETY: avx2 and fma were detected on this CPU.
        return unsafe { plain_row_avx2(row, squares, shape, out) };
    }
    plain_row_lanes(row, squares, shape, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn plain_row_avx2<T: Output>(
    row: &[f64],
    squares: &mut [f64],
    shape: &Row<'_>,
    out: &mut [T],
) -> bool {
    plain_row_lanes(row, squares, shape, out)
}

#[inline(always)]
fn plain_row_lanes<T: Output>(
    row: &[f64],
    squares: &mut [f64],
    shape: &Row<'_>,
    out: &mut [T],
) -> bool {
    let statistics = match shape.over {
        Over::Floored(by) => Statistics::of(row, by, squares),
        Over::Spread { ddof, root } => Statistics::spread(row, (ddof, root), squares),
    };
    statistics.is_some_and(|statistics| statistics.outputs(row, shape.affine, out))
}
