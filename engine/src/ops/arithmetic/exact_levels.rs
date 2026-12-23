// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Totals settled level by level: the last resort of the kernels whose
//! answers take a logarithm, an exponential or another number no sum of
//! products holds.
//!
//! Each level takes those numbers to as many limbs as [`LIMBS`] says, puts the
//! total at both ends of what they may lack, and settles where the ends round
//! alike. A total no level settles lies on the halfway point between two
//! values.

use super::nearest::{Quotient, midpoint};
use super::wide::{LIMBS, Wide, log_2_wide};
use super::{Products, Total, fold};

/// What [`settled_total`] hands its parts to: a positive number to `l`
/// limbs, the factors it is taken at, each with a power of two, and the
/// sizes of those factors with theirs, against which what it may lack is
/// measured.
pub(super) type Put<'a> = dyn FnMut(&Wide, &[(f64, i32)], &[(f64, i32)]) + 'a;

/// How a total between two values may be settled other than by more limbs:
/// from the two, and whether no level is left.
pub(super) type Decide<'a> = dyn Fn((f64, f64), bool) -> Option<f64> + 'a;

/// How far below one an exponential among a total's parts is taken: past
/// this `y`, `e^-y` stands at `e^-FARTHEST`, below 2^-23636. A sum of
/// products of four floats is on a halfway point or further from one than
/// that, so that either exponential leaves it on the same side.
pub(super) const FARTHEST: f64 = 16_384.0;

#[cfg(test)]
thread_local! {
    /// How many totals this thread has taken level by level: a kernel's
    /// bounds are to leave few of its answers to that.
    pub(super) static LEVELLED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The total `exact + c log 2 + Σ f W` over `divisor`, rounded by
/// `quotient`, in whole numbers: `exact` a sum of exact products, `c` the
/// sum of `multiple`'s and `size` that of its terms' sizes, and the `W`
/// positive numbers `wides(l, put)` hands to `put` taken to `l` limbs,
/// within some 2^-(64 l - 88) of themselves, each with its factors `f` and
/// their sizes. A part that is a float belongs in `exact`: as one of the
/// `W` it hides, by what it may lack, another too small for the last level.
///
/// At each level the total is taken at both ends of what the `W` and
/// `log 2` may lack, 2^-(64 l - 96) of each in size, and settled where the
/// ends round alike; past the last level, some four thousand bits, it is
/// taken to lie on the halfway point between the two they round to
/// ([`midpoint`]).
/// Gathered as one multiple, `log 2` cancels exactly where whole multiples of
/// it do, so that such a total is an exact `+0`.
pub(super) fn settled_total(
    exact: &Products,
    pieces: (&Products, &Products),
    wides: &dyn Fn(usize, &mut Put<'_>),
    divisor: f64,
    quotient: Quotient,
) -> f64 {
    let divisor = [([divisor, 1.0, 1.0, 1.0], 0)];
    settled_ratio(exact, pieces, wides, &divisor, quotient)
}

/// [`settled_total`] over a divisor that is itself a sum of exact products,
/// which is not zero.
pub(super) fn settled_ratio(
    exact: &Products,
    pieces: (&Products, &Products),
    wides: &dyn Fn(usize, &mut Put<'_>),
    divisor: &Products,
    quotient: Quotient,
) -> f64 {
    settled_ratio_or(exact, pieces, wides, divisor, quotient, &|_, _| None)
}

/// [`settled_ratio`], where at a level past the first whose ends round apart
/// -- a total on the halfway point between two values, or near it -- `decide`
/// may settle it by other means from the values the ends round to, `low` and
/// `high`, asked once for each two it meets, and at the last level, which it
/// is told of, again: the value it gives, or the next level where it gives
/// none.
pub(super) fn settled_ratio_or(
    exact: &Products,
    (multiple, size): (&Products, &Products),
    wides: &dyn Fn(usize, &mut Put<'_>),
    divisor: &Products,
    quotient: Quotient,
    decide: &Decide<'_>,
) -> f64 {
    #[cfg(test)]
    LEVELLED.with(|taken| taken.set(taken.get() + 1));
    let pieces = |terms: &Products| Total::of_scaled(terms).pieces();
    let (exact, multiple, size) = (pieces(exact), pieces(multiple), pieces(size));
    let divisor = Total::of_scaled(divisor);
    let mut asked = None;
    for (level, &l) in LIMBS.iter().enumerate() {
        let reach = 96 - 64 * l as i32;
        // The total at the parts, and what they may lack, in size.
        let mut middle: Vec<_> = (exact.iter())
            .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place))
            .collect();
        let mut spread = Vec::new();
        let mut put = |wide: &Wide, signed: &[(f64, i32)], sizes: &[(f64, i32)]| {
            for (part, place) in wide.parts(1.0, 0) {
                for &(factor, at) in signed {
                    middle.push(([factor, part, 1.0, 1.0], place + at));
                }
                for &(factor, at) in sizes {
                    spread.push(([factor, part, 1.0, 1.0], place + at + reach));
                }
            }
            fold(&mut middle);
            fold(&mut spread);
        };
        put(&log_2_wide(l), &multiple, &size);
        wides(l, &mut put);
        let (middle, spread) = (pieces(&middle), pieces(&spread));
        let end = |side: f64| {
            let parts: Vec<_> = (middle.iter().map(|&(part, place)| (part, place)))
                .chain(spread.iter().map(|&(part, place)| (side * part, place)))
                .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
                .collect();
            quotient(Total::of_scaled(&parts), divisor.clone())
        };
        let (low, high) = (end(-1.0), end(1.0));
        if low.to_bits() == high.to_bits() {
            return low;
        }
        let last = level + 1 == LIMBS.len();
        if level > 0 && (last || asked != Some((low.to_bits(), high.to_bits()))) {
            asked = Some((low.to_bits(), high.to_bits()));
            if let Some(value) = decide((low, high), last) {
                return value;
            }
        }
        if last {
            return midpoint((low, high), quotient).map_or_else(|| end(0.0), |(_, value)| value);
        }
    }
    unreachable!("the last level returns")
}
