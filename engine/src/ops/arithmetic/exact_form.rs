// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! A norm's exact powers, and with them the values it scales that lie on a
//! halfway point.
//!
//! A norm can be a float, or lie with a value it scales exactly on the
//! halfway point between two, where no number of digits says which way to
//! round: a whole order's `N^p` is the exact `Σ |x|^p`, and wherever the
//! magnitudes are one factor times powers of rationals -- a level slice,
//! perfect squares for an order of one half -- some whole power of the norm
//! is exact. There each value close to a halfway point is set against it
//! exactly ([`halfway`]), and on it taken to the even neighbour.

use super::divergence::{Quotient, midpoint};
use super::entries::Entries;
use super::{Exact, Total};
use crate::ops::arithmetic::extended::Pair;
use std::cmp::Ordering;

/// Entries whose powers are added at a time.
const CHUNK: usize = 4096;

/// A piece of a number: a float at a power of two, as [`Total::pieces`]
/// gives it.
pub(super) type Piece = (f64, i32);

/// A number in pieces: their sum.
pub(super) type Pieces = Vec<Piece>;

/// A sum of pieces as an exact total.
pub(super) fn total(list: &[Piece]) -> Total {
    let terms: Vec<_> = (list.iter())
        .map(|&(piece, at)| ([piece, 1.0, 1.0, 1.0], at))
        .collect();
    Total::of_scaled(&terms)
}

/// The product of two sums in pieces, exactly in pieces.
pub(super) fn product(a: &[Piece], b: &[Piece]) -> Pieces {
    let terms: Vec<_> = (a.iter())
        .flat_map(|&(x, at)| (b.iter()).map(move |&(y, place)| ([x, y, 1.0, 1.0], at + place)))
        .collect();
    Total::of_scaled(&terms).pieces()
}

/// A sum in pieces to a whole power `k` at least one, exactly in pieces, by
/// squaring.
pub(super) fn power_of(base: &[Piece], mut k: u32) -> Pieces {
    let mut square = base.to_vec();
    let mut out: Option<Pieces> = None;
    loop {
        if k & 1 == 1 {
            out = Some(out.map_or_else(|| square.clone(), |done| product(&done, &square)));
        }
        k >>= 1;
        if k == 0 {
            return out.unwrap_or(square);
        }
        square = product(&square, &square);
    }
}

/// How two sums in pieces stand, exactly.
pub(super) fn compare(a: &[Piece], b: &[Piece]) -> Ordering {
    let mut list = a.to_vec();
    list.extend(b.iter().map(|&(piece, at)| (-piece, at)));
    total(&list).order()
}

/// A number's magnitude, from pieces of one sign.
pub(super) fn size(list: &[Piece]) -> Pieces {
    list.iter().map(|&(piece, at)| (piece.abs(), at)).collect()
}

/// A sum in pieces, not zero, as a pair at a power of two within 2^-105 of
/// it: the float nearest it over its top piece's place, and the float
/// nearest what that leaves.
pub(super) fn leading(pieces: &[Piece]) -> (Pair, i32) {
    let shift = pieces.last().map_or(0, |&(_, at)| at);
    let mut list: Vec<_> = pieces
        .iter()
        .map(|&(piece, at)| (piece, at - shift))
        .collect();
    let high: f64 = total(&list).rounded();
    list.push((-high, 0));
    (Pair(high, total(&list).rounded()), shift)
}

/// `Σ t^k` over numbers in pieces, for a whole `k` at least one: each power
/// exact, and the sum gathered a chunk at a time.
fn powers(roots: &[Pieces], k: u32) -> Pieces {
    let mut chunks = Vec::new();
    for chunk in roots.chunks(CHUNK) {
        let each: Vec<_> = (chunk.iter()).flat_map(|t| power_of(t, k)).collect();
        chunks.extend(total(&each).pieces());
    }
    total(&chunks).pieces()
}

/// Entries whose magnitudes are each `b t^(2^E)` for an order `p = M 2^-E`,
/// one `b` and each `t` exact, so that `N^p = b^p T` for `T = Σ t^M` and
/// `N^M = b^M T^(2^E)`: where they are level, each `t` one and `b` their
/// magnitude for any order; for a whole order to sixteen, `t = |x|` and `b =
/// 1`; and for an order whose `M` is at most sixteen and `2^E` at most 64,
/// where each is a float and over the largest the `2^E`-th power of a
/// rational.
pub(super) struct Form {
    /// Each entry's `t`, nothing at an entry of zero.
    pub(super) roots: Vec<Pieces>,
    /// `M`, one for level entries of any other order.
    pub(super) order: u32,
    /// `T`.
    pub(super) sum: Pieces,
    /// `N^M`, where `M` and `2^E` are each at most 64.
    pub(super) power: Option<Pieces>,
}

/// A float other than zero as `o 2^e` in size, `o` an odd whole number.
fn odd(v: f64) -> (u64, i32) {
    let exact = Exact::float(v).expect("a finite value");
    let zeros = exact.magnitude.trailing_zeros();
    (exact.magnitude >> zeros, exact.exponent + zeros as i32)
}

/// The greatest common divisor of two whole numbers.
pub(super) fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `b` and each `t` of a [`Form`] whose magnitudes over the one at `top` are
/// `2^E`-th powers of rationals: `(o / o_m) 2^(power - power_m)` for the odd
/// parts of the floats, which in lowest terms are such powers themselves, the
/// powers of two apart by a multiple of `2^E`; `t` is then the numerator's
/// root times `Δ` over the denominator's, for `Δ` the least common multiple
/// of those.
fn rational(x: Entries<'_>, top: usize, e: i32) -> Option<(Pieces, Vec<Pieces>)> {
    let root = |n: u64| {
        let r = (0..e).fold(n as f64, |r, _| r.sqrt()).round() as u64;
        (r.checked_pow(1 << e) == Some(n)).then_some(r)
    };
    let m = x.single(top)?;
    let (o_m, power_m) = odd(m);
    let mut taken = Vec::with_capacity(x.len());
    let mut delta = 1;
    for k in 0..x.len() {
        let v = x.single(k)?;
        if v == 0.0 {
            taken.push((0, 1, 0));
            continue;
        }
        let (o, power) = odd(v);
        let common = gcd(o, o_m);
        let (numerator, denominator) = (root(o / common)?, root(o_m / common)?);
        if (power - power_m) % (1 << e) != 0 {
            return None;
        }
        delta = delta / gcd(delta, denominator) * denominator;
        taken.push((numerator, denominator, (power - power_m) >> e));
    }
    let roots = (taken.iter())
        .map(|&(numerator, below, shift)| match numerator {
            0 => Vec::new(),
            _ => vec![((numerator * (delta / below)) as f64, shift)],
        })
        .collect();
    Some((vec![(m / delta.pow(1 << e) as f64, 0)], roots))
}

impl Form {
    /// The [`Form`] of finite entries for an order `p`, their largest
    /// magnitude the one at `top`, where they have one.
    pub(super) fn of(x: Entries<'_>, p: f64, top: usize) -> Option<Self> {
        let ratio = (0..7)
            .map(|e| (p * f64::from(1u32 << e), e))
            .find(|(whole, _)| whole.fract() == 0.0)
            .filter(|&(whole, _)| whole <= 64.0)
            .map(|(whole, e)| (whole as u32, e));
        let zero = |k: usize| x.at(k).0 == 0.0;
        let level = (0..x.len()).all(|k| zero(k) || x.level(k, top));
        let one = vec![(1.0, 0)];
        let (base, roots) = match ratio {
            _ if level => {
                let root = |k| if zero(k) { Vec::new() } else { one.clone() };
                (x.pieces(top), (0..x.len()).map(root).collect())
            }
            Some((order, 0)) if order <= 16 => (one, (0..x.len()).map(|k| x.pieces(k)).collect()),
            Some((order, e)) if order <= 16 => rational(x, top, e)?,
            _ => return None,
        };
        let order = ratio.map_or(1, |(order, _)| order);
        let sum = powers(&roots, order);
        let power =
            ratio.map(|(order, e)| product(&power_of(&base, order), &power_of(&sum, 1 << e)));
        Some(Self {
            roots,
            order,
            sum,
            power,
        })
    }
}

/// How a norm `N` stands in a value that two numbers `a` and `b` make with it.
#[derive(Clone, Copy)]
pub(super) enum NormAs {
    /// `a N / b`.
    Factor,
    /// `a / (b N)`.
    Divisor,
}

/// The value that `a` and `b`, in pieces, make with a norm that stands in it
/// as `norm` says, rounded by `round`, for a slice whose [`Form`] gives `N^M`,
/// where the ends of a level past the first round to `low` and `high`: for
/// ends that are neighbours, the value set against the halfway point `h`
/// between them as `N^M |a|^M` against `|h b|^M`, or `|a|^M` against `N^M |h
/// b|^M`, each exact, and the even one where it lies on it. Nothing for any
/// other, which a later level brings closer.
pub(super) fn halfway(
    form: &Form,
    (a, b): (&[Piece], &[Piece]),
    norm: NormAs,
    round: Quotient,
    (low, high): (f64, f64),
) -> Option<f64> {
    let power = form.power.as_ref()?;
    let (ends, even) = midpoint((low, high), round)?;
    let h = total(&ends).pieces();
    let above = h.first()?.0 > 0.0;
    let mut left = power_of(&size(a), form.order);
    let mut right = power_of(&product(&size(&h), &size(b)), form.order);
    let beside = match norm {
        NormAs::Factor => &mut left,
        NormAs::Divisor => &mut right,
    };
    *beside = product(power, beside);
    Some(match compare(&left, &right) {
        Ordering::Equal => even,
        order if (order == Ordering::Greater) == above => high,
        _ => low,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::divergence::rounding;

    /// `N^M` for the form of a slice whose first entry is the largest, as the
    /// float it is.
    fn power(x: &[f64], p: f64) -> Option<f64> {
        let form = Form::of(Entries::of(x), p, 0)?;
        let power = form.power?;
        let whole: f64 = total(&power).rounded();
        assert_eq!(compare(&power, &[(whole, 0)]), Ordering::Equal);
        Some(whole)
    }

    #[test]
    fn a_form_holds_the_norms_exact_power() {
        // `(1 + 2 + 3)^2`, and that of eighths of cubes.
        assert_eq!(power(&[9.0, 1.0, -4.0, 0.0], 0.5), Some(36.0));
        assert_eq!(power(&[4.0, 3.0], 2.0), Some(25.0));
        assert_eq!(power(&[2.0, 1.0, 1.0], 3.0), Some(10.0));
        // `N^3 = (8 + 1)^2` for an order of one and a half over squares.
        assert_eq!(power(&[4.0, 1.0], 1.5), Some(81.0));
        // Rationals: `9 / 25` of the largest.
        assert_eq!(power(&[25.0, 9.0], 0.5), Some(64.0));
        // Level entries, of an order that is no power of two's fraction, or
        // past what a sum of powers is written out for.
        assert_eq!(power(&[3.0, -3.0], 33.0), Some(2.0 * 3f64.powi(33)));
        assert!(power(&[3.0, 2.0], 0.5).is_none());
        assert!(power(&[3.0, 2.0], 17.0).is_none());
        assert!(
            Form::of(Entries::of(&[3.0, -3.0]), 0.3, 0).is_some_and(|form| {
                form.power.is_none() && compare(&form.sum, &[(2.0, 0)]) == Ordering::Equal
            })
        );
    }

    #[test]
    fn a_value_is_set_against_the_halfway_point_exactly() {
        // `v / N` for `N = 5`: `v` ten times a halfway point over two.
        let form = Form::of(Entries::of(&[4.0, 3.0]), 2.0, 0).expect("a whole order");
        let (low, high) = (1.0, 1f64.next_up());
        let half = [(5.0, 0), (5.0 * f64::EPSILON, -1)];
        let (one, round) = ([(1.0, 0)], rounding::<f64>());
        let at = |more: f64| {
            let mut a = half.to_vec();
            a.push((more, 0));
            let a = total(&a).pieces();
            halfway(&form, (&a, &one), NormAs::Divisor, round, (low, high))
        };
        assert_eq!(at(0.0), Some(low));
        assert_eq!((at(1e-300), at(-1e-300)), (Some(high), Some(low)));
        // Two values with others between them say nothing.
        let ends = (low, high.next_up());
        let wide = halfway(&form, (&half, &one), NormAs::Divisor, round, ends);
        assert_eq!(wide, None);
        // Below zero, `N` times.
        let a = [(-0.2, 0)];
        let near = -0.2f64 * 5.0;
        let ends = (near.next_down(), near);
        let times = halfway(&form, (&a, &one), NormAs::Factor, round, ends);
        assert_eq!(times, Some(near));
    }

    #[test]
    fn pieces_multiply_and_lead_exactly() {
        let a = total(&[(1.0, 0), (1.0, -500)]).pieces();
        let square = product(&a, &a);
        assert_eq!(compare(&square, &power_of(&a, 2)), Ordering::Equal);
        assert_eq!(
            compare(&square, &[(1.0, 0), (1.0, -499)]),
            Ordering::Greater
        );
        let ((high, low), at) = {
            let (pair, at) = leading(&square);
            ((pair.0, pair.1), at)
        };
        assert_eq!(high * 2f64.powi(at), 1.0);
        assert_eq!(low * 2f64.powi(at), 2f64.powi(-499));
        assert_eq!((gcd(12, 18), gcd(0, 7), gcd(7, 0)), (6, 7, 7));
    }
}
