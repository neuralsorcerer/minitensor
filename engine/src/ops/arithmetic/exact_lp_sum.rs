// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Sums over rows of the p-norms' slopes, for orders other than 0, 1, 2 and
//! the infinities, each rounded once.
//!
//! A row moves with its distance from each of several others, by the sum of
//! the slopes. Each slope is a pair within a bound ([`Row::addend`]), and
//! their sum is settled by its own. At the rows' largest magnitudes a slope
//! is its gradient but for what the other entries leave of it, for a large
//! order next to nothing; where such gradients cancel, or come to a halfway
//! point, they are added exactly and what is left of them apart
//! ([`Row::apart`]).
//!
//! Where neither can say, the sum is formed in whole numbers. There terms
//! that cancel exactly must be seen to, as those of a point halfway between
//! two others do: no number of digits parts their sum from zero. Two rows
//! whose entries are one set of magnitudes up to a factor move by the same
//! power at entries that are one share of each ([`Whole::order`]), so that
//! their gradients are added first, and exactly ([`Grouped::sum`]).

use super::Total;
use super::addend::{Addend, beside, gathered};
use super::entries::CrossedRow;
use super::form::Pieces;
use super::lp::Row;
use super::lp_total::{Power, exact_slope};
use super::lp_whole::{Among, Whole};
use super::nearest::Nearest;
use crate::ops::map::par_out_chunks;
use crate::ops::order::ranked;
use std::cell::OnceCell;
use std::cmp::Ordering;

/// Slopes that a task adds up at least.
const TASK: usize = 1 << 13;

/// A slope that a sum holds: which of the rows it is of, and the place of the
/// entry in it.
type Place = (usize, usize);

/// Each float's sum of the slopes at which the p-norms of a row's differences
/// from those it is crossed with move, for a finite order `p` above zero other
/// than one, into `out`: the value nearest it, `+0` for an exact zero, a row
/// that coincides adding nothing.
pub(super) fn lp_slope_sums(crossed: CrossedRow<'_>, p: f64, nearest: Nearest, out: &mut [f64]) {
    let CrossedRow { x, others, spread } = crossed;
    let rows: Vec<_> = (others.iter())
        .map(|other| Row::new(other.differences(x), other.g, p))
        .collect();
    let each = (rows.len() * x.len() / out.len().max(1)).max(1);
    par_out_chunks(out, TASK.div_ceil(each), &|start, slots| {
        let grouped = Grouped::new(&rows);
        let (mut places, mut addends) = (Vec::with_capacity(each), Vec::with_capacity(each));
        for (index, slot) in slots.iter_mut().enumerate() {
            places.clear();
            for row in 0..rows.len() {
                places.extend(spread.places(start + index).iter().map(|&k| (row, k)));
            }
            addends.clear();
            addends.extend(places.iter().map(|&(row, k)| rows[row].addend(k)));
            *slot = gathered(&addends, nearest)
                .or_else(|| apart_sum(&rows, &places, &addends, nearest))
                .unwrap_or_else(|| grouped.sum(&places, &addends, nearest));
        }
    });
}

/// The value nearest the sum of the slopes at `places` of `rows`, `addends` as
/// pairs have them, where the bounds say which it is once each at an entry
/// level with its row's largest is taken apart.
#[cold]
#[inline(never)]
fn apart_sum(
    rows: &[Row<'_>],
    places: &[Place],
    addends: &[Addend],
    nearest: Nearest,
) -> Option<f64> {
    let (mut exact, mut near) = (Vec::new(), Vec::new());
    for (&(row, k), addend) in places.iter().zip(addends) {
        match *addend {
            Addend::Exact(value) => exact.push(value),
            Addend::Near(slope) => match rows[row].apart(k) {
                Some((value, rest)) => {
                    exact.push(value);
                    near.push(rest);
                }
                None => near.push(slope),
            },
            Addend::Open => return None,
        }
    }
    beside(&exact, &near, nearest)
}

/// Rows in whole numbers, each taken when a sum first asks for it, and which
/// of them are one up to a factor.
struct Grouped<'r, 'a> {
    rows: &'r [Row<'a>],
    wholes: Vec<OnceCell<Option<Whole<'a>>>>,
    classes: OnceCell<Vec<usize>>,
}

impl<'r, 'a> Grouped<'r, 'a> {
    fn new(rows: &'r [Row<'a>]) -> Self {
        Self {
            rows,
            wholes: rows.iter().map(|_| OnceCell::new()).collect(),
            classes: OnceCell::new(),
        }
    }

    /// A row in whole numbers; none where its norm is none to scale by.
    fn whole(&self, row: usize) -> Option<&Whole<'a>> {
        (self.wholes[row])
            .get_or_init(|| self.rows[row].whole())
            .as_ref()
    }

    /// How two rows stand by their proportions ([`Whole::order`]), any that
    /// has none to go by as itself alone.
    fn order(&self, a: usize, b: usize, among: Among) -> Ordering {
        let known = |row: usize| self.whole(row).filter(|whole| whole.exact());
        match (known(a), known(b)) {
            (Some(first), Some(second)) => first.order(second, among).unwrap_or(Ordering::Equal),
            (first, second) => (first.is_some(), a).cmp(&(second.is_some(), b)),
        }
    }

    /// How two entries stand over their rows' largest, of rows that are one
    /// row or have proportions to go by.
    fn share_order(&self, (row, k): Place, (other, j): Place) -> Ordering {
        if row == other {
            return self.rows[row].x.order(k, j);
        }
        match (self.whole(row), self.whole(other)) {
            (Some(first), Some(second)) => first.share_order(k, second, j),
            _ => Ordering::Equal,
        }
    }

    /// For each row one that is the same up to a factor, and the same one for
    /// all that are.
    fn classes(&self) -> &[usize] {
        self.classes.get_or_init(|| {
            let order = |a: usize, b: usize| self.order(a, b, Among::All);
            let mut classes = vec![0; self.rows.len()];
            for class in ranked((0..self.rows.len()).collect(), &order)
                .chunk_by(|&a, &b| order(a, b).is_eq())
            {
                for &row in class {
                    classes[row] = class[0];
                }
            }
            classes
        })
    }

    /// The value nearest the exact sum of the slopes at `places`, `addends` as
    /// pairs have them: the exact ones as they are, and of the others each set
    /// that is one power times gradients of its own, those added exactly and
    /// the set left out where they come to nothing ([`exact_slope`]).
    ///
    /// A set is of rows that are one up to a factor, any of which stands for
    /// all; and sets whose rows are one but for entries that no level sees are
    /// one term.
    #[cold]
    #[inline(never)]
    fn sum(&self, places: &[Place], addends: &[Addend], nearest: Nearest) -> f64 {
        let (mut exact, mut open) = (Vec::new(), Vec::new());
        for (&place, addend) in places.iter().zip(addends) {
            match *addend {
                Addend::Exact(value) => exact.push(value),
                _ => open.push(place),
            }
        }
        let classes = self.classes();
        let order = |a: usize, b: usize| {
            let (a, b) = (open[a], open[b]);
            (classes[a.0].cmp(&classes[b.0])).then_with(|| self.share_order(a, b))
        };
        let mut sets: Vec<(Place, Pieces)> = Vec::new();
        for set in ranked((0..open.len()).collect(), &order).chunk_by(|&a, &b| order(a, b).is_eq())
        {
            let gradients = set.iter().map(|&place| {
                let (row, k) = open[place];
                self.rows[row].signed(k)
            });
            let sum = Total::of_wide(gradients)
                .expect("finite gradients")
                .pieces();
            if !sum.is_empty() {
                sets.push((open[set[0]], sum));
            }
        }
        let order = |a: usize, b: usize| {
            let (a, b) = (sets[a].0, sets[b].0);
            (self.order(a.0, b.0, Among::Seen)).then_with(|| self.share_order(a, b))
        };
        let terms = ranked((0..sets.len()).collect(), &order)
            .chunk_by(|&a, &b| order(a, b).is_eq())
            .map(|alike| {
                let row = |&set: &usize| {
                    let ((row, k), c) = &sets[set];
                    let whole = self.whole(*row).expect("a largest magnitude");
                    (whole, *k, c.clone())
                };
                Power::slope(alike.iter().map(row).collect())
            })
            .collect();
        exact_slope(&exact, terms, nearest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::entries::{Other, Spread};

    /// The sums of each float's slopes, the floats as `spread` has them.
    fn spread_sums(x: &[f64], others: &[(&[f64], f64)], spread: &Spread, p: f64) -> Vec<f64> {
        let others: Vec<_> = (others.iter())
            .map(|&(row, g)| Other {
                row: row.into(),
                shift: 0.0,
                g,
            })
            .collect();
        let mut out = vec![f64::NAN; spread.floats()];
        let crossed = CrossedRow {
            x,
            others: &others,
            spread,
        };
        lp_slope_sums(crossed, p, Nearest::of::<f64>(), &mut out);
        out
    }

    fn sums(x: &[f64], others: &[(&[f64], f64)], p: f64) -> Vec<f64> {
        spread_sums(x, others, &Spread::whole(x.len()), p)
    }

    fn bits(sums: Vec<f64>) -> Vec<u64> {
        sums.into_iter().map(f64::to_bits).collect()
    }

    /// Two rows that cancel but for entries no level sees leave more than a
    /// third moves by, and of the other sign: of `2^-6400` and `-2^-9370`
    /// the first tells the side of zero and of a halfway point.
    #[test]
    fn what_rows_that_cancel_leave_outweighs_a_slope_below_it() {
        let far = [-0.25, 1.375, 0.375];
        let (first, second) = ([1.375, -0.875, 2.125], [1.375, 0.625, 2.125]);
        let rows = [(&far[..], 1.0), (&first[..], 1.0), (&second[..], -1.0)];
        let flipped = rows.map(|(row, g)| (row, -g));
        assert_eq!(bits(sums(&[0.0; 3], &rows, 5000.0))[2], 0);
        let below = sums(&[0.0; 3], &flipped, 5000.0)[2];
        assert_eq!(below.to_bits(), (-0.0f64).to_bits());
        let (alone, half) = ([0.0, 0.0, -1.0], f64::EPSILON / 2.0);
        for (rows, want) in [(rows, 1.0 + 2.0 * half), (flipped, 1.0)] {
            let rows = [&rows[..], &[(&alone[..], 1.0), (&alone[..], half)]].concat();
            assert_eq!(sums(&[0.0; 3], &rows, 5000.0)[2], want);
        }
    }

    #[test]
    fn rows_that_are_multiples_of_one_have_their_gradients_added_first() {
        let x = [1.0, 2.0, -0.5];
        let row = |scale: f64| [x[0] - 0.25 * scale, x[1] + 0.5 * scale, x[2] - scale];
        let (near, far, across) = (row(1.0), row(4.0), row(-2.0));
        for p in [0.5, 1.5, 3.0, 40.0, 1e4] {
            let mirrored = sums(&x, &[(&near, 1.0), (&across, 1.0)], p);
            assert_eq!(bits(mirrored), [0; 3], "order {p}");
            let level = sums(&x, &[(&near, 1.0), (&far, -1.0)], p);
            assert_eq!(bits(level), [0; 3], "order {p}");
            // `0.1 + 0.2 - 0.3`, of the floats those are, is `2^-55`.
            let left = sums(&x, &[(&near, 0.1), (&across, 0.3), (&far, 0.2)], p);
            let want = sums(&x, &[(&near, 2f64.powi(-55))], p);
            assert_eq!(bits(left), bits(want), "order {p}");
        }
    }

    /// Many rows of two proportions, their factors not powers of two and
    /// their entries in several orders: each proportion's gradients come to
    /// nothing, or to a float that is then all there is.
    #[test]
    fn rows_of_a_few_proportions_are_added_apart() {
        let factors = [1.0, 3.0, -5.0, 7.0, -11.0, 13.0];
        let ends = [1.0, 1e-20, -1.0, 0.25, 1e-20, 0.5];
        // An entry too small for any level to see, of one proportion alone.
        let bases: [[f64; 4]; 2] = [[8.0, 2.0, 1.0, 0.0], [8.0, 1.0, 2.0, 2f64.powi(-900)]];
        let rows: Vec<[f64; 4]> = (bases.iter())
            .flat_map(|base| factors.map(|factor| base.map(|v| v * factor)))
            .collect();
        for p in [1.5, 3.0, 7.25, 100.0] {
            // At the first entry every factor's sign turns its gradient.
            let held = |base: usize, g: f64| {
                let others: Vec<(&[f64], f64)> = (rows.chunks(6).nth(base).expect("six rows"))
                    .iter()
                    .zip(ends)
                    .map(|(row, end)| (&row[..], end * g))
                    .collect();
                others
            };
            let along: f64 = (factors.iter().zip(ends))
                .map(|(factor, end)| -factor.signum() * end)
                .sum();
            assert_eq!(along, -2.75);
            let once: [(&[f64], f64); 2] = [(&bases[0], 2.75), (&bases[1], 2.75)];
            let all: Vec<_> = held(0, 1.0).into_iter().chain(held(1, 1.0)).collect();
            assert_eq!(
                sums(&[0.0; 4], &all, p),
                sums(&[0.0; 4], &once, p),
                "order {p}"
            );
            let none: Vec<_> = held(0, 1.0).into_iter().chain(held(0, -1.0)).collect();
            assert_eq!(bits(sums(&[0.0; 4], &none, p)), [0; 4], "order {p}");
        }
    }

    #[test]
    fn rows_are_told_apart_by_what_a_halfway_point_leaves() {
        // Gradients at each row's largest entry that add to halfway between
        // one and the next float, or cancel: what the other entry takes of
        // each tells, however little.
        let (one, half) = (1.0, f64::EPSILON / 2.0);
        let (near, far): (&[f64], &[f64]) = (&[-1.0, -0.5], &[-1.0, -0.25]);
        for p in [100.0, 1000.0, 1e5, 1e12] {
            let slope = |g: f64, h: f64| sums(&[0.0, 0.0], &[(near, g), (far, h)], p)[0];
            assert_eq!(slope(one + 2.0 * half, half), one + 2.0 * half, "order {p}");
            assert_eq!(slope(one, -half / 2.0), one - half, "order {p}");
            let left = slope(one, -one);
            assert!(left <= 0.0 && left.is_sign_negative(), "order {p}: {left}");
            assert!(slope(-one, one).is_sign_positive(), "order {p}");
        }
    }

    /// One float at several of a row's coordinates: its slopes there are one
    /// sum, whatever they cancel to.
    #[test]
    fn a_float_at_several_coordinates_moves_by_their_sum() {
        let both = Spread::of(vec![0, 1, 2, 3], 2);
        for p in [0.5, 1.5, 3.0, 40.0, 1e4] {
            // Across from each other, and shifted past that by one bit.
            let level: &[f64] = &[-0.3, 0.3, 0.7, 0.1];
            let row = sums(&[0.0; 4], &[(level, 1.0)], p);
            let sum = spread_sums(&[0.0; 4], &[(level, 1.0)], &both, p);
            assert_eq!(sum[0].to_bits(), 0, "order {p}");
            let apart = row[2] + row[3] - sum[1];
            assert!(apart.abs() <= f64::EPSILON * sum[1].abs(), "order {p}");
        }
        // `3² + 4² = 5²`: at an order of three the slopes of a 3 and a 4
        // cancel that of a 5 opposite them.
        let one = Spread::of(vec![0, 1, 2], 1);
        let sides: &[f64] = &[-3.0, -4.0, 5.0];
        assert_eq!(
            bits(spread_sums(&[0.0; 3], &[(sides, 0.7)], &one, 3.0)),
            [0]
        );
    }
}
