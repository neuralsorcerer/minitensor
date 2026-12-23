// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The rounding to a dtype, as functions a kernel is handed.
//!
//! A kernel that works in float64 whatever its operands' dtype differs from
//! one dtype to the other only where it rounds. Handed those steps it is
//! built once, and gives each value as a float64, which holds it exactly.

use super::carried::finish;
use super::{Carried, Exact, Output, Total, over_floor, two_sum};
use crate::ops::arithmetic::extended::Pair;

/// How a kernel rounds to the dtype asked for: each value the one nearest,
/// held as a float64.
#[derive(Clone, Copy)]
pub(crate) struct Nearest {
    /// The value nearest every number within a bound of a pair, where that is
    /// one value; see `Output::settle`.
    pub(super) settle: fn(f64, f64, f64) -> Option<f64>,
    /// The value nearest every number within `bound 2^power` of a pair times
    /// `2^power`, where that is one value: [`finish`].
    pub(super) finish: fn(Pair, f64, i32) -> Option<f64>,
    /// The value nearest an exact total over a whole number.
    pub(super) exact: fn(Total, u64) -> f64,
    /// The value nearest a float64.
    pub(super) narrow: fn(f64) -> f64,
    /// The value nearest a quotient of two exact totals.
    pub(super) quotient: Quotient,
    /// The value nearest the root of one, neither total negative.
    pub(super) root: Root,
    /// The value nearest a float over another: [`over_floor`].
    pub(super) over: fn(f64, f64) -> f64,
}

impl Nearest {
    pub(crate) fn of<T: Output>() -> Self {
        Self {
            settle: |value, rest, bound| T::settle(value, rest, bound).map(T::widen),
            finish: |w, bound, power| finish::<T>(w, bound, power).map(T::widen),
            exact: |total, count| match count {
                1 => total.rounded::<T>().widen(),
                _ => total.divided::<T>(count).widen(),
            },
            narrow: |value| T::narrow(value).widen(),
            quotient: rounding::<T>(),
            root: root_rounding::<T>(),
            over: |value, floor| over_floor::<T>(value, floor).widen(),
        }
    }

    /// The value nearest a carried total over a whole number `count`, when its
    /// bound says which it is.
    pub(super) fn divided(&self, total: Carried, count: u64) -> Option<f64> {
        let nothing = total.sum == 0.0 && total.error == 0.0 && total.slack == 0.0;
        if count == 1 || nothing {
            let (value, rest) = two_sum(total.sum, total.error);
            return (self.settle)(value, rest, total.slack);
        }
        let (value, rest, bound, ordinary) = total.quotient_parts::<false>(count as f64);
        ordinary.then(|| (self.settle)(value, rest, bound))?
    }

    /// The even one of two values with none between them, `low` below `high`:
    /// what the point halfway between them is taken to. The lower of any
    /// others.
    pub(super) fn even(&self, low: f64, high: f64) -> f64 {
        midpoint((low, high), self.quotient).map_or(low, |(_, even)| even)
    }
}

/// A total in whole numbers rounded to an output dtype, widened.
pub(super) type Quotient = fn(Total, Total) -> f64;

/// The [`Quotient`] that rounds to `T`: one build of a slow path serves
/// both float widths, given this.
pub(super) fn rounding<T: Output>() -> Quotient {
    |numerator, divisor| numerator.quotient::<T>(divisor).widen()
}

/// The root of a quotient of totals, both not negative, rounded to an
/// output dtype and widened.
pub(super) type Root = fn(Total, Total) -> f64;

/// The [`Root`] that rounds to `T`.
pub(super) fn root_rounding<T: Output>() -> Root {
    |numerator, divisor| numerator.quotient_root::<T>(divisor).widen()
}

/// The point halfway between two values of the dtype `round` rounds to that
/// have none between them, `low` below `high`: two floats whose sum it is, and
/// the value it rounds to, the even one of the two. An infinite value stands
/// where the next power of two past the other would, which is where the dtype
/// begins to round to it; the two zeros meet at `+0`. Nothing for values
/// further apart.
pub(super) fn midpoint((low, high): (f64, f64), round: Quotient) -> Option<([(f64, i32); 2], f64)> {
    // Half of each, an infinite one's the power of two at or below the other,
    // which is the largest float where they are neighbours.
    let half = |end: f64, other: f64| {
        if end.is_finite() {
            return (end, -1);
        }
        let top = |other: Exact| other.exponent + 63 - other.magnitude.leading_zeros() as i32;
        (1f64.copysign(end), Exact::float(other).map_or(0, top))
    };
    let ends = [half(low, high), half(high, low)];
    let sum = ends.map(|(end, at)| ([end, 1.0, 1.0, 1.0], at));
    let value = round(Total::of_scaled(&sum), Total::of_scaled(&[([1.0; 4], 0)]));
    let either = [low, high].map(f64::to_bits).contains(&value.to_bits());
    either.then_some((ends, value))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Halfway points of each dtype, at one, at its least float and at its
    /// largest, and pairs beside them.
    #[test]
    fn each_dtype_rounds_at_its_own_halfway_points() {
        let least = [f64::from(f32::from_bits(1)), f64::from_bits(1)];
        let ulp = [f64::from(f32::EPSILON), f64::EPSILON];
        for (of, nearest) in [Nearest::of::<f32>(), Nearest::of::<f64>()]
            .iter()
            .enumerate()
        {
            let (up, half) = (1.0 + ulp[of], ulp[of] / 2.0);
            let finish = |high: f64, low: f64| (nearest.finish)(Pair(high, low), 1e-30, 0);
            assert_eq!(finish(1.0, 0.0), Some(1.0));
            let (above, below) = (half * 1.25, half * 0.75);
            assert_eq!(
                finish(1.0 + above - above % ulp[1], above % ulp[1]),
                Some(up)
            );
            assert_eq!(
                finish(1.0 + below - below % ulp[1], below % ulp[1]),
                Some(1.0)
            );
            // On one, a bound says nothing; an exact total goes to the even.
            let on = |parts: [f64; 2]| Total::of_wide(parts).expect("finite parts");
            assert_eq!((nearest.exact)(on([1.0, half]), 1), 1.0);
            assert_eq!((nearest.exact)(on([up, half]), 1), 1.0 + 2.0 * ulp[of]);
            assert_eq!((nearest.exact)(on([3.0, 3.0 * half]), 3), 1.0);
            assert_eq!(
                (nearest.quotient)(on([3.0, 3.0 * half]), on([3.0, 0.0])),
                1.0
            );
            assert_eq!((nearest.over)(3.0 * least[of], 2.0), 2.0 * least[of]);
            // Three carried over three, and nothing where a bound reaches a
            // halfway point.
            let carried = |error: f64, slack: f64| Carried {
                sum: 3.0,
                error,
                slack,
            };
            assert_eq!(nearest.divided(carried(0.0, 1e-30), 3), Some(1.0));
            assert_eq!(nearest.divided(carried(0.0, 0.0), 1), Some(3.0));
            assert_eq!(nearest.divided(carried(3.0 * half, 1e-30), 3), None);
            assert_eq!(nearest.divided(Carried::default(), 7), Some(0.0));
            assert_eq!((nearest.root)(on([9.0, 0.0]), on([4.0, 0.0])), 1.5);
            // The even one of two neighbours, either side of zero.
            let next = up + ulp[of];
            assert_eq!((nearest.even(1.0, up), nearest.even(up, next)), (1.0, next));
            assert_eq!(nearest.even(-next, -up), -next);
            assert_eq!(nearest.even(0.0, least[of]), 0.0);
        }
        let single = Nearest::of::<f32>();
        assert_eq!(
            (single.finish)(Pair(1.0 + 2f64.powi(-24), 0.0), 1e-30, 0),
            None
        );
        assert_eq!((single.narrow)(f64::MAX), f64::INFINITY);
        assert_eq!((single.narrow)(-1e-60).to_bits(), (-0f64).to_bits());
    }
}
