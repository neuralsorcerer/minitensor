// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The order of a norm or of a distance, read once, and what a slice over its
//! norm is held to.

use crate::error::{MinitensorError, Result};
use std::cmp::Ordering;

/// Which of a slice's magnitudes its norm of an infinite order is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extreme {
    Largest,
    Least,
}

/// The order `p` of a norm `(Σ |x|^p)^(1 / p)`, by the rule its value takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Order {
    /// Zero: how many entries are not zero, which does not move with them.
    Count,
    /// One: the sum of the magnitudes.
    Taxicab,
    /// Two: the root of the sum of the squares.
    Euclidean,
    /// Any other finite order above zero.
    Power(f64),
    /// An infinity: the largest magnitude, or for minus infinity the least.
    Extreme(Extreme),
}

impl Order {
    /// The order `p` names: an error for NaN and for a finite number below
    /// zero, which no norm has.
    pub(crate) fn of(p: f64) -> Result<Self> {
        Ok(match p {
            0.0 => Self::Count,
            1.0 => Self::Taxicab,
            2.0 => Self::Euclidean,
            f64::INFINITY => Self::Extreme(Extreme::Largest),
            f64::NEG_INFINITY => Self::Extreme(Extreme::Least),
            _ if p > 0.0 => Self::Power(p),
            _ if p.is_nan() => {
                return Err(MinitensorError::invalid_operation(
                    "norm order p must not be NaN",
                ));
            }
            _ => {
                return Err(MinitensorError::invalid_operation(format!(
                    "norm order p must be positive, 0, or +/-inf, got {p}"
                )));
            }
        })
    }
}

/// What a slice over its norm is held to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    /// The least any slice is taken over: one whose norm is below it is taken
    /// over this instead.
    Floor(f64),
    /// The most a slice's norm comes out as: one whose norm is above it is
    /// scaled back to it, and any other left as it is.
    Cap(f64),
}

impl Limit {
    /// The limit with its number as `round` gives it.
    pub(crate) fn rounded(self, round: impl Fn(f64) -> f64) -> Self {
        match self {
            Self::Floor(floor) => Self::Floor(round(floor)),
            Self::Cap(cap) => Self::Cap(round(cap)),
        }
    }

    /// The number a slice's norm is held against.
    pub(crate) fn number(self) -> f64 {
        match self {
            Self::Floor(number) | Self::Cap(number) => number,
        }
    }

    /// What a slice taken over its norm is taken times: the cap, or one.
    pub(crate) fn scale(self) -> f64 {
        match self {
            Self::Floor(_) => 1.0,
            Self::Cap(cap) => cap,
        }
    }

    /// What any other slice is taken over: the floor, or one.
    pub(crate) fn divisor(self) -> f64 {
        match self {
            Self::Floor(floor) => floor,
            Self::Cap(_) => 1.0,
        }
    }

    /// Whether a slice is taken over its norm where that stands to the limit's
    /// number as `norm` says: above it, or for a floor at it.
    pub(crate) fn divides_by_norm(self, norm: Ordering) -> bool {
        norm.is_gt() || (norm.is_eq() && matches!(self, Self::Floor(_)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_norm_at_the_limit_is_over_a_floor_and_under_a_cap() {
        let (floor, cap) = (Limit::Floor(2.0), Limit::Cap(2.0));
        for (norm, over) in [
            (Ordering::Less, [false, false]),
            (Ordering::Equal, [true, false]),
            (Ordering::Greater, [true, true]),
        ] {
            let taken = [floor, cap].map(|limit| limit.divides_by_norm(norm));
            assert_eq!(taken, over, "{norm:?}");
        }
        assert_eq!([floor.scale(), floor.divisor()], [1.0, 2.0]);
        assert_eq!([cap.scale(), cap.divisor()], [2.0, 1.0]);
        let halved = [floor, cap].map(|limit| limit.rounded(|number| number / 2.0));
        assert_eq!(halved, [Limit::Floor(1.0), Limit::Cap(1.0)]);
    }

    #[test]
    fn each_number_names_one_order_or_none() {
        let of = |p: f64| Order::of(p).ok();
        assert_eq!(
            (of(0.0), of(-0.0)),
            (Some(Order::Count), Some(Order::Count))
        );
        assert_eq!(
            (of(1.0), of(2.0)),
            (Some(Order::Taxicab), Some(Order::Euclidean))
        );
        for p in [f64::from_bits(1), 0.5, 1f64.next_up(), 3.0, f64::MAX] {
            assert_eq!(of(p), Some(Order::Power(p)));
        }
        assert_eq!(of(f64::INFINITY), Some(Order::Extreme(Extreme::Largest)));
        assert_eq!(of(f64::NEG_INFINITY), Some(Order::Extreme(Extreme::Least)));
        for p in [f64::NAN, -1.0, -f64::from_bits(1), f64::MIN] {
            assert_eq!(of(p), None, "{p}");
        }
    }
}
