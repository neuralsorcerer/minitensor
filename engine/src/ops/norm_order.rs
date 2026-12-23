// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The order of a norm or of a distance, read once.

use crate::error::{MinitensorError, Result};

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

#[cfg(test)]
mod tests {
    use super::*;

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
