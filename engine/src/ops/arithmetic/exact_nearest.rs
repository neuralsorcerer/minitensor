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

use super::divergence::{Quotient, Root, midpoint, root_rounding, rounding};
use super::softmax::finish;
use super::{Output, Total, over_floor};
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

    /// The even one of two values with none between them, `low` below `high`:
    /// what the point halfway between them is taken to. The lower of any
    /// others.
    pub(super) fn even(&self, low: f64, high: f64) -> f64 {
        midpoint((low, high), self.quotient).map_or(low, |(_, even)| even)
    }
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
