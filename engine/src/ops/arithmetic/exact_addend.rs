// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The terms a gradient is a sum of, each as near as pairs of floats have
//! it, and their sum rounded once where their bounds say to what.

use super::nearest::Nearest;
use super::{Total, power_of_two};
use crate::ops::arithmetic::extended::Pair;
use std::cmp::Ordering;

/// How far below the largest of a sum's powers of two a term is moved: what
/// lies further below it, which leaves nothing of a pair, the sum's slack
/// covers.
const DEEPEST: i64 = -2000;

/// A number within `bound` of `pair`, both times `2^power`.
#[derive(Clone, Copy)]
pub(super) struct Near {
    pub(super) pair: Pair,
    pub(super) bound: f64,
    pub(super) power: i64,
}

impl Near {
    /// The value nearest the number, where the bound says which that is: past
    /// 2^16 either way, a zero or an infinity whatever the rest.
    pub(super) fn finished(self, nearest: Nearest) -> Option<f64> {
        let power = self.power.clamp(-65_536, 65_536) as i32;
        (nearest.finish)(self.pair, self.bound, power)
    }
}

/// A term, as far as pairs of floats have it.
#[derive(Clone, Copy)]
pub(super) enum Addend {
    /// Exactly this float, an infinity or NaN among them.
    Exact(f64),
    /// A number a pair is near.
    Near(Near),
    /// A finite number no pair holds, which is taken in whole numbers.
    Open,
}

/// A positive finite float as `s 2^k`, `s` from one to two.
pub(super) fn split(x: f64) -> (f64, i32) {
    let (x, extra) = if x < f64::MIN_POSITIVE {
        (x * 2f64.powi(64), -64)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let power = (bits >> 52) as i32 - 1023;
    (
        f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52)),
        power + extra,
    )
}

/// `x 2^k`, exactly where it stays normal, for `k` down to -2000.
pub(super) fn scaled(x: f64, k: i32) -> f64 {
    x * power_of_two(k / 2) * power_of_two(k - k / 2)
}

/// The sum of `terms` as one, at the largest of their powers of two, so that
/// none falls among the subnormals but what lies too far below that to count;
/// none for no terms.
pub(super) fn added(terms: &[Near]) -> Option<Near> {
    let at = terms.iter().map(|near| near.power).max()?;
    let (mut sum, mut slack, mut size) = (Pair(0.0, 0.0), 0.0, 0.0);
    for &Near { pair, bound, power } in terms {
        let below = (power - at).max(DEEPEST) as i32;
        let moved = Pair(scaled(pair.0, below), scaled(pair.1, below));
        sum = sum.add(moved);
        slack += scaled(bound, below);
        size += moved.0.abs();
    }
    // What the moves leave among the subnormals or drop, and each addition's
    // rounding, under 2^-104 of all the terms' sizes.
    let count = terms.len() as f64;
    Some(Near {
        pair: sum,
        bound: slack + count * (power_of_two(-1060) + size * 2f64.powi(-104)),
        power: at,
    })
}

/// The value nearest the exact sum of the floats `exact`, all finite, and of
/// `terms`, where their bounds say which it is.
///
/// The terms are added apart from the floats: so the digits of what they come
/// to are not lost below those of a sum that they move by very little, off a
/// halfway point perhaps, nor to one that cancels.
#[cold]
#[inline(never)]
pub(super) fn beside(exact: &[f64], terms: &[Near], nearest: Nearest) -> Option<f64> {
    let sum = added(terms).filter(|sum| sum.bound.is_finite())?;
    if Total::of_wide(exact.iter().copied()).ok()?.order() == Ordering::Equal {
        return sum.finished(nearest);
    }
    // The floats' sum and every halfway point are multiples of 2^-1075: what
    // is less than that tells the side of one, however much less it is.
    let at = sum.power.clamp(-1200, 2100) as i32;
    let end = |side: f64| {
        let near = [sum.pair.0, sum.pair.1, side * sum.bound].map(|part| (part, at));
        let parts: Vec<_> = (exact.iter().map(|&value| (value, 0)))
            .chain(near)
            .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
            .collect();
        (nearest.exact)(Total::of_scaled(&parts), 1)
    };
    let (low, high) = (end(-1.0), end(1.0));
    (low.to_bits() == high.to_bits()).then_some(low)
}

/// The value nearest the exact sum of `terms`, where they are all exact or
/// their bounds say which it is: `+0` for an exact zero, and beside a term
/// that is not finite what the float sum of those makes.
pub(super) fn gathered(terms: &[Addend], nearest: Nearest) -> Option<f64> {
    let exact = || {
        terms.iter().filter_map(|term| match term {
            Addend::Exact(value) => Some(*value),
            _ => None,
        })
    };
    if exact().count() == terms.len() || exact().any(|value| !value.is_finite()) {
        let total = Total::of_wide(exact());
        return Some(total.map_or_else(nearest.narrow, |total| (nearest.exact)(total, 1)));
    }
    let mut near = Vec::with_capacity(terms.len());
    for term in terms {
        match *term {
            Addend::Exact(0.0) => {}
            Addend::Exact(value) => {
                let (s, power) = split(value.abs());
                near.push(Near {
                    pair: Pair(s.copysign(value), 0.0),
                    bound: 0.0,
                    power: i64::from(power),
                });
            }
            Addend::Near(term) => near.push(term),
            Addend::Open => return None,
        }
    }
    added(&near)?.finished(nearest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(value: f64, bound: f64, power: i64) -> Near {
        Near {
            pair: Pair(value, 0.0),
            bound,
            power,
        }
    }

    #[test]
    fn a_sum_is_given_only_where_its_bounds_say_which() {
        let nearest = Nearest::of::<f64>();
        let sum = |terms: &[Addend]| gathered(terms, nearest);
        // Exact terms, whatever they cancel to.
        assert_eq!(sum(&[]).map(f64::to_bits), Some(0));
        let cancelled = sum(&[Addend::Exact(-1.0), Addend::Exact(1.0)]);
        assert_eq!(cancelled.map(f64::to_bits), Some(0));
        let whole = [1e300, 1.0, -1e300].map(Addend::Exact);
        assert_eq!(sum(&whole), Some(1.0));
        // A pair beside them, at a power of its own.
        let beside = |value, bound, power| {
            let term = Addend::Near(near(value, bound, power));
            sum(&[Addend::Exact(1.0), term])
        };
        assert_eq!(beside(1.5, 1e-30, -1), Some(1.75));
        assert_eq!(beside(1.0, 0.0, -53), None);
        let pairs = [1.0, -1.0].map(|value| Addend::Near(near(value, 1e-30, 0)));
        assert_eq!(sum(&pairs), None);
        assert_eq!(sum(&[Addend::Exact(1.0), Addend::Open]), None);
        // Terms that are not finite, as float64 adds them.
        let endless = [Addend::Exact(f64::INFINITY), Addend::Open];
        assert_eq!(sum(&endless), Some(f64::INFINITY));
        let against = [f64::INFINITY, f64::NEG_INFINITY].map(Addend::Exact);
        assert!(sum(&against).is_some_and(f64::is_nan));
    }

    /// Floats that meet a halfway point or cancel, and pairs far below them.
    #[test]
    fn what_lies_beside_an_exact_sum_tells_however_far_below() {
        let (nearest, half) = (Nearest::of::<f64>(), 2f64.powi(-53));
        let up = 1.0 + f64::EPSILON;
        for power in [-60, -1100, -3000, -1 << 40] {
            let sum = |exact: &[f64], w: f64| beside(exact, &[near(w, 1e-28, power)], nearest);
            for sign in [1.0, -1.0] {
                let floats = [sign, sign * half];
                assert_eq!(sum(&floats, sign), Some(sign * up), "2^{power}");
                assert_eq!(sum(&floats, -sign), Some(sign), "2^{power}");
                // Off the point, whatever the bound holds.
                assert_eq!(sum(&[sign], 0.0), Some(sign), "2^{power}");
                // On it, nothing says which.
                assert_eq!(sum(&floats, 0.0), None, "2^{power}");
                let vanished = sum(&[1.0, -1.0], sign * 1.5).map(f64::to_bits);
                let value = scaled(1.5 * sign, power.max(-2000) as i32);
                assert_eq!(vanished, Some(value.to_bits()), "2^{power}");
            }
            assert_eq!(sum(&[1.0, -1.0], 0.0), None, "2^{power}");
        }
        // The least subnormals, and a sum past the largest float.
        let least = f64::from_bits(1);
        let below = |w: f64| beside(&[least], &[near(w, 1e-28, -1075)], nearest);
        assert_eq!((below(0.99), below(1.01)), (Some(least), Some(2.0 * least)));
        assert_eq!((below(-0.99), below(-1.01)), (Some(least), Some(0.0)));
        let past = beside(&[f64::MAX, f64::MAX], &[near(1.0, 0.5, 0)], nearest);
        assert_eq!(past, Some(f64::INFINITY));
        // A bound past every float says nothing.
        let endless = near(1.0, f64::INFINITY, 0);
        assert_eq!(beside(&[1.0], &[endless], nearest), None);
        assert_eq!(beside(&[1.0], &[], nearest), None);
    }

    #[test]
    fn a_vanished_sum_keeps_its_sign() {
        let nearest = Nearest::of::<f64>();
        for power in (-3000..-1090).step_by(7).chain([-70_000, i64::MIN / 4]) {
            for sign in [1.0, -1.0] {
                let value = near(1.5 * sign, 1e-30, power).finished(nearest);
                assert_eq!(
                    value.map(f64::to_bits),
                    Some((0.0 * sign).to_bits()),
                    "2^{power}"
                );
            }
        }
        let past = near(-1.5, 1e-30, 70_000).finished(nearest);
        assert_eq!(past, Some(f64::NEG_INFINITY));
    }

    #[test]
    fn floats_split_into_a_significand_and_a_power() {
        for x in [1.0, 1.75, 3e-320, f64::from_bits(1), f64::MAX, 0.1] {
            let (s, power) = split(x);
            assert!((1.0..2.0).contains(&s));
            assert_eq!(scaled(s, power), x);
        }
    }
}
