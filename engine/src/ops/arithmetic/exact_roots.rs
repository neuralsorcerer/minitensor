// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Sums of exact numbers over the roots of others, rounded once.
//!
//! The slopes of a 2-norm, of a distance and of a standardized row each have
//! the root of an exact number below them, and one that several rows share
//! adds up terms `n_j / sqrt(s_j)` over different roots. Such a sum has no
//! whole number to round from, but every one of its terms has as many digits as
//! are asked for: [`Roots::sum`] takes more until both ends of what they
//! leave open round alike.
//!
//! Digits alone never tell a sum that is exactly nothing, or exactly
//! halfway between two values, from one that nearly is. So the terms over one
//! root are added first, in whole numbers, where one that cancels is seen to;
//! and a sum that comes to one root alone, as any does whose rows spread
//! alike, is rounded as the root of a quotient of whole numbers.

use super::nearest::Nearest;
use super::wide::{LIMBS, Wide, inverse_root};
use super::{Total, shifted, trimmed};
use rustc_hash::FxHashMap;

/// Exact squares above zero, one to a term, whose roots the terms of
/// [`Roots::sum`] stand over.
pub(super) struct Roots {
    /// Where each term's square stands among `squares`; none for a term that
    /// adds nothing.
    places: Vec<Option<usize>>,
    /// The squares, each different one once.
    squares: Vec<Total>,
    /// The inverse roots of `squares`, at each level of [`LIMBS`] a sum has
    /// asked for.
    levels: Vec<Vec<Wide>>,
}

impl Roots {
    /// The roots of the terms' squares, none for a term that adds nothing.
    #[cold]
    #[inline(never)]
    pub(super) fn of(given: Vec<Option<Total>>) -> Self {
        let mut squares = Vec::new();
        let mut known: FxHashMap<(Vec<u64>, i32), usize> = FxHashMap::default();
        let mut place = |square: Total| {
            // One number has one key: its limbs counted from a whole multiple
            // of 64, without the zeros at either end.
            let (_, limbs, least) = square.difference();
            let bits = least.rem_euclid(64);
            let moved = shifted(&limbs, bits as usize);
            let (limbs, least) = trimmed(&moved, least - bits);
            *(known.entry((limbs.to_vec(), least))).or_insert_with(|| {
                squares.push(Total::of_magnitude(limbs.to_vec(), least));
                squares.len() - 1
            })
        };
        let places = (given.into_iter()).map(|square| square.map(&mut place));
        Self {
            places: places.collect(),
            squares,
            levels: Vec::new(),
        }
    }

    /// The value nearest `Σ_j n_j / sqrt(s_j)` over `count`, for the exact
    /// `n_j` that `of(j)` gives for each term with a square: `+0` for a sum
    /// that cancels.
    ///
    /// Each term is taken within a relative `2^-(64 l - 6)` of itself at `l`
    /// limbs, the positive and the negative ones added apart. Past the last
    /// level, which only a sum over several roots that lies on a halfway point
    /// or on zero needs, the sum is taken to lie there: to the even one of the
    /// two values it is between, or to `+0`.
    #[cold]
    #[inline(never)]
    pub(super) fn sum(&mut self, of: &dyn Fn(usize) -> Total, count: u64, nearest: Nearest) -> f64 {
        let mut over = vec![Vec::new(); self.squares.len()];
        for (term, place) in self.places.iter().enumerate() {
            if let Some(place) = *place {
                over[place].extend(of(term).pieces());
            }
        }
        let sums: Vec<(usize, Total)> = (over.into_iter().map(Total::of_pieces).enumerate())
            .filter(|(_, sum)| sum.below_zero().is_some())
            .collect();
        match &sums[..] {
            [] => return 0.0,
            [(place, sum)] => {
                let count = count as f64;
                let below = self.squares[*place].times(&Total::of_terms(&[(count, count, 1.0)]));
                let size = (nearest.root)(sum.times(sum), below);
                return if sum.order().is_lt() { -size } else { size };
            }
            _ => {}
        }
        let bits = i64::from(usize::BITS - sums.len().leading_zeros());
        let sums: Vec<_> = (sums.into_iter())
            .map(|(place, sum)| (place, sum.difference()))
            .collect();
        let (mut low, mut high) = (0.0, 0.0);
        for (level, &l) in LIMBS.iter().enumerate() {
            if self.levels.len() == level {
                let roots = self.squares.iter().map(|square| inverse_root(square, l));
                self.levels.push(roots.collect());
            }
            let (mut up, mut down) = (Wide::of(0.0), Wide::of(0.0));
            for (place, (negative, limbs, least)) in &sums {
                let size = Wide::cut(limbs, i64::from(*least), l + 1);
                let side = if *negative { &mut down } else { &mut up };
                *side = side.plus(
                    &size.times(&self.levels[level][*place], l + 1),
                    false,
                    l + 1,
                );
            }
            if count > 1 {
                (up, down) = (up.over(count, l + 1), down.over(count, l + 1));
            }
            // What the sums' and their terms' cuts may leave out.
            let reach = 64 * (l as i64 - 1) - 8 - bits;
            [low, high] = [-1.0, 1.0].map(|side| {
                let parts = (up.parts(1.0, 0))
                    .chain(down.parts(-1.0, 0))
                    .chain(up.parts(side, -reach))
                    .chain(down.parts(side, -reach));
                (nearest.exact)(Total::of_pieces(parts), 1)
            });
            if low.to_bits() == high.to_bits() {
                return low;
            }
        }
        if low == 0.0 && high == 0.0 {
            return 0.0;
        }
        nearest.even(low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact sum of `values`.
    fn whole(values: &[f64]) -> Total {
        Total::of_wide(values.iter().copied()).expect("finite values")
    }

    /// `Σ n / sqrt(s)` over `count` in each dtype, float32's first.
    fn sums(terms: &[(&[f64], f64)], count: u64) -> [f64; 2] {
        [Nearest::of::<f32>(), Nearest::of::<f64>()].map(|nearest| {
            let squares = terms.iter().map(|&(_, square)| Some(whole(&[square])));
            let of = |term: usize| whole(terms[term].0);
            Roots::of(squares.collect()).sum(&of, count, nearest)
        })
    }

    #[test]
    fn a_number_told_in_different_ways_is_one_root() {
        let products = |x: f64, y: f64| Total::of_products([(x, y)]).expect("finite factors");
        let roots = Roots::of(vec![
            Some(whole(&[2.0])),
            None,
            Some(products(0.25, 8.0)),
            Some(whole(&[1.0, 3.0, -2.0])),
            Some(Total::of_terms(&[(2.0, 0.5, 2.0)])),
            Some(whole(&[2f64.powi(65)])),
            Some(whole(&[2.0, 2f64.powi(-1000)])),
        ]);
        let places = [Some(0), None, Some(0), Some(0), Some(0), Some(1), Some(2)];
        assert_eq!(roots.places, places);
        assert_eq!(roots.squares.len(), 3);
    }

    /// Terms over one root that cancel leave `+0` at once, and what is left of
    /// them is rounded once, a tie to the even value.
    #[test]
    fn a_sum_over_one_root_is_rounded_as_the_root_of_a_quotient() {
        let zeros = |sums: [f64; 2]| sums.map(f64::to_bits) == [0, 0];
        assert!(zeros(sums(&[], 1)));
        assert!(zeros(sums(&[(&[0.0], 2.0), (&[-0.0], 3.0)], 5)));
        assert!(zeros(sums(
            &[(&[0.1], 2.0), (&[-0.3], 2.0), (&[0.3, -0.1], 2.0)],
            3
        )));
        assert_eq!(sums(&[(&[5.0], 9.0), (&[-2.0], 9.0)], 1), [1.0; 2]);
        assert_eq!(sums(&[(&[-7.0], 4.0), (&[-2.0], 4.0)], 3), [-1.5; 2]);
        let half = [2f64.powi(-24), 2f64.powi(-53)];
        for (of, &half) in half.iter().enumerate() {
            let near = |rest: f64| sums(&[(&[3.0, 3.0 * half, rest], 9.0)], 1)[of];
            assert_eq!(near(0.0), 1.0);
            assert_eq!(near(2f64.powi(-900)), 1.0 + 2.0 * half);
            assert_eq!(near(-2f64.powi(-900)), 1.0);
        }
    }

    /// Sums over different roots: known to more digits than a value has, one
    /// that nearly cancels, and those only the last level gives up on.
    #[test]
    fn a_sum_over_several_roots_is_rounded_once() {
        let known: f64 = 1.284_457_050_376_173_2;
        let both = sums(&[(&[1.0], 2.0), (&[1.0], 3.0)], 1);
        assert_eq!(both, [f64::from(known as f32), known]);
        // 1 / sqrt(2) - 1 / sqrt(2 + 2^-200) is 2^-201 / (2 sqrt 2), but for a
        // relative 2^-201 or so.
        let squares = [vec![2.0], vec![2.0, 2f64.powi(-200)]];
        let nearest = Nearest::of::<f64>();
        let mut roots = Roots::of(squares.map(|parts| Some(whole(&parts))).to_vec());
        let apart = |term: usize| whole(&[if term == 0 { 1.0 } else { -1.0 }]);
        let expected = 2f64.powi(-203) * std::f64::consts::SQRT_2;
        assert_eq!(roots.sum(&apart, 1, nearest), expected);
        assert_eq!(roots.sum(&apart, 2, nearest), expected / 2.0);
        // Roots with a whole ratio: nothing left, and a halfway point.
        let nothing = sums(&[(&[-1.0], 2.0), (&[2.0], 8.0)], 1);
        assert_eq!(nothing.map(f64::to_bits), [0, 0]);
        let tie = |up: f64, half: f64| sums(&[(&[up], 1.0), (&[2.0 * half], 4.0)], 1);
        let (single, double) = (2f64.powi(-24), 2f64.powi(-53));
        assert_eq!(tie(1.0, single)[0], 1.0);
        assert_eq!(tie(1.0, double)[1], 1.0);
        assert_eq!(tie(1.0 + 2.0 * double, double)[1], 1.0 + 4.0 * double);
    }
}
