// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Totals settled level by level: the last resort of the kernels whose
//! answers take a logarithm, an exponential or another number no sum of
//! products holds.
//!
//! Each level takes those numbers to as many limbs as [`LIMBS`] says, or as a
//! kernel names ([`settled_at_levels`]), puts the total at both ends of what
//! they may lack, and settles where the ends round alike. A total no level
//! settles lies on the halfway point between two values, unless its kernel
//! knows to which side of it.

use super::nearest::{Quotient, midpoint};
use super::wide::{LIMBS, Wide, exp_neg, log_2_wide, reciprocal};
use super::{Products, Total, fold};
use crate::ops::order::ranked;
use std::cmp::Ordering;

/// What [`settled_total`] hands its parts to: a positive number to `l`
/// limbs, the factors it is taken at, each with a power of two, and the
/// sizes of those factors with theirs, against which what it may lack is
/// measured.
pub(super) type Put<'a> = dyn FnMut(&Wide, &[(f64, i32)], &[(f64, i32)]) + 'a;

/// How a total between two values may be settled other than by more limbs:
/// from the two, and whether no level is left.
pub(super) type Decide<'a> = dyn Fn((f64, f64), bool) -> Option<f64> + 'a;

/// Where a number lies against another that no count of limbs tells it from, as
/// its kernel knows otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    Below,
    Above,
    Unknown,
}

/// How far below one an exponential among a total's parts is taken: past
/// this `y`, `e^-y` stands at `e^-FARTHEST`, below 2^-23636. A sum of
/// products of four floats is on a halfway point or further from one than
/// that, so that either exponential leaves it on the same side.
pub(super) const FARTHEST: f64 = 16_384.0;

/// A part of a total that no product holds: the key of the number it is, two
/// floats, and the exact product it takes that at, with a power of two.
pub(super) type Keyed = ((f64, f64), ([f64; 4], i32));

/// The parts at one key: what they take the number at in all, as floats of
/// its sign, each with a power of two.
pub(super) type Gathered = ((f64, f64), Vec<(f64, i32)>);

/// `parts` with their factors at each key added exactly, which may cancel:
/// the keys left, in order.
pub(super) fn gathered(parts: &[Keyed]) -> Vec<Gathered> {
    // A zero of either sign is one key.
    gathered_by(parts, &|(a, below_a), (b, below_b)| {
        ((a + 0.0).total_cmp(&(b + 0.0))).then((below_a + 0.0).total_cmp(&(below_b + 0.0)))
    })
}

/// [`gathered`] for keys that are one number where `compare` finds them equal,
/// in the order it puts them in.
pub(super) fn gathered_by(
    parts: &[Keyed],
    compare: &dyn Fn((f64, f64), (f64, f64)) -> Ordering,
) -> Vec<Gathered> {
    let compare = |a: usize, b: usize| compare(parts[a].0, parts[b].0);
    let order = ranked((0..parts.len()).collect(), &compare);
    (order.chunk_by(|&a, &b| compare(a, b).is_eq()))
        .map(|level| {
            let factors: Vec<_> = level.iter().map(|&part| parts[part].1).collect();
            (parts[level[0]].0, Total::of_scaled(&factors).pieces())
        })
        .filter(|(_, factors)| !factors.is_empty())
        .collect()
}

/// How far above one an exponential's logarithm lies at most in a total: past
/// it, beyond any float times any other by far, only its size against the
/// others' matters.
pub(super) const HIGHEST: f64 = 1_048_576.0;

/// How deep an exponential `e^-y` lies: the size of `y`, and whether that is
/// below zero.
pub(super) type Depth = (Wide, bool);

/// `e^-y` to `l` limbs for the depth `y` of each of a total's exponentials
/// that has one, as far down as says on which side of a halfway point they
/// leave the total. Where the least lies past [`FARTHEST`], or below zero past
/// [`HIGHEST`], it is taken there; and the others as far beyond it as they
/// are, at most [`FARTHEST`]. They keep their order and so, at factors
/// [`gathered`] at each depth, their total its sign.
///
/// It is their first order that decides. Where that cancels exactly, as
/// shares in base two whole distances apart can, and whole powers of a
/// rational base past the range they are taken in whole, the total stays on
/// its halfway point and goes to even, though the next order lies to one
/// side of it.
pub(super) fn decays(depths: Vec<Option<Depth>>, l: usize) -> Vec<Option<Wide>> {
    let less = |(a, below): &Depth, (b, under): &Depth| -> Depth {
        if below != under {
            return (a.plus(b, false, l), *below);
        }
        let (apart, nearer) = a.apart(b, l);
        (apart, nearer != *below)
    };
    let least = |a, b| if less(a, b).1 { a } else { b };
    let Some(least) = depths.iter().flatten().reduce(least).cloned() else {
        return vec![None; depths.len()];
    };
    let farthest = Wide::of(FARTHEST);
    let limit = Wide::of(if least.1 { HIGHEST } else { FARTHEST });
    let first = if least.0.exceeds(&limit) {
        (limit, least.1)
    } else {
        least.clone()
    };
    let decay = |depth: &Depth| {
        let (beyond, _) = less(depth, &least);
        let beyond = if beyond.exceeds(&farthest) {
            farthest.clone()
        } else {
            beyond
        };
        let (y, below) = less(&first, &(beyond, true));
        let w = exp_neg(&y, l);
        if below { reciprocal(&w, l) } else { w }
    };
    let decay = |depth: &Option<Depth>| depth.as_ref().map(decay);
    depths.iter().map(decay).collect()
}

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

/// [`settled_total`] of `exact + Σ f W` over one, at the levels `limbs`
/// rather than [`LIMBS`]: for a kernel whose answers in doubt take more than
/// the first of those hold, or some of them more than the last. What the last
/// of them leaves in doubt lies to that `side` of the point between the two
/// values it may round to.
pub(super) fn settled_at_levels(
    limbs: &[usize],
    exact: &Products,
    wides: &dyn Fn(usize, &mut Put<'_>),
    quotient: Quotient,
    side: Side,
) -> f64 {
    let one = [([1.0; 4], 0)];
    let decide = |(low, high): (f64, f64), last: bool| match side {
        Side::Below if last => Some(low),
        Side::Above if last => Some(high),
        _ => None,
    };
    levelled(limbs, exact, (&[], &[]), wides, &one, quotient, &decide)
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
    pieces: (&Products, &Products),
    wides: &dyn Fn(usize, &mut Put<'_>),
    divisor: &Products,
    quotient: Quotient,
    decide: &Decide<'_>,
) -> f64 {
    levelled(&LIMBS, exact, pieces, wides, divisor, quotient, decide)
}

/// [`settled_ratio_or`] at the levels `limbs`.
fn levelled(
    limbs: &[usize],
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
    for (level, &l) in limbs.iter().enumerate() {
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
        let last = level + 1 == limbs.len();
        if last || level > 0 && asked != Some((low.to_bits(), high.to_bits())) {
            asked = Some((low.to_bits(), high.to_bits()));
            if let Some(value) = decide((low, high), last) {
                return value;
            }
        }
        if last && low.is_sign_negative() && high.is_sign_positive() {
            return 0.0;
        }
        if last {
            return midpoint((low, high), quotient).map_or_else(|| end(0.0), |(_, value)| value);
        }
    }
    unreachable!("the last level returns")
}
