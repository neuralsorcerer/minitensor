// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The triplet margin loss's terms, their total and its gradients, each
//! rounded once.
//!
//! A term is `max(0, D(a, p) - D_n + margin)`, `D` a distance between rows of
//! the differences `x - y + shift` and `D_n` the anchor's `D(a, n)` -- or with
//! `swap` the smaller of it and the positive's `D(p, n)`. Formed from
//! operations, the differences, the distances, the gap, the margin and the
//! hinge each rounded on their own, half the terms and a third of the slopes
//! were not the float nearest the exact value. Here each distance is carried
//! as `distance` carries one: the 1-distance and the largest difference as
//! exact sums of floats, the 2-distance as a pair rooted from the exact
//! squares; and the gap settled by its bound. Where that cannot say, the gap
//! is formed in whole numbers: exactly for the 1-distance and the largest
//! difference, and for the 2-distance as roots to more limbs until both ends
//! round alike, a gap against a value decided by squaring twice. Whether the
//! term counts, and which distance is the negative one, are decided exactly.
//! The gradients are the sums the distances' own take, each rounded once: the
//! incoming gradient over the count times each distance's slope, where the
//! term is above zero exactly.

use super::divergence::midpoint;
use super::entries::{CrossedRow, Entries, Other, Spread, difference, sign_of};
use super::extreme::extreme_slope_sums;
use super::nearest::Nearest;
use super::norm::{euclidean_slope_sums, inverse_root, settled, squares_total};
use super::taxicab::taxicab_slope_sums;
use super::wide::{LIMBS, Wide};
use super::{Carried, Total, distance_part, product_of, root_parts, shifted, subtract, two_sum};
use crate::ops::map::par_out_chunks;
use crate::ops::norm_order::Extreme;
use std::cmp::Ordering::{self, Equal, Greater, Less};

/// The distance between rows a triplet measures with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Measure {
    /// The sum of the differences' magnitudes.
    Taxicab,
    /// The root of the sum of their squares.
    Euclidean,
    /// The largest of their magnitudes.
    Largest,
}

/// A triplet loss: its margin, the shift each difference takes, its
/// distance, and whether the negative distance is the smaller of the
/// anchor's and the positive's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Triplet {
    pub(crate) margin: f64,
    pub(crate) shift: f64,
    pub(crate) measure: Measure,
    pub(crate) swap: bool,
}

/// One row of each operand: the anchor, the positive and the negative.
type Rows<'a> = [&'a [f64]; 3];

/// A term that counts: its anchor, its positive, and the two rows its
/// negative distance is between.
type Active<'a> = (&'a [f64], &'a [f64], (&'a [f64], &'a [f64]));

/// What a row's gap `D(a, p) - D_n + margin` is known to be.
struct Gap {
    /// Whether `D_n` is the positive's distance rather than the anchor's.
    swapped: bool,
    /// The gap's exact sign; none for NaN.
    sign: Option<Ordering>,
    /// The gap carried, within its slack, where pairs carry it.
    carried: Option<Carried>,
    /// For a row with an operand that is not finite, the formula's gap: NaN
    /// or an infinity.
    special: Option<f64>,
}

/// What a row adds to a total.
#[derive(Clone, Copy)]
enum Part {
    Nothing,
    /// A term past the pairs: its gap carried, and whether it is swapped.
    Carried(Carried, bool),
    /// A term the pairs do not carry.
    Exact(bool),
    /// A term that is NaN or infinite.
    Special(f64),
}

impl Triplet {
    /// Row `i` of each operand, `width` long.
    fn rows(operands: Rows<'_>, width: usize, i: usize) -> Rows<'_> {
        operands.map(|operand| &operand[i * width..][..width])
    }

    /// The row's gap, as far as its pairs say -- its sign, and which distance
    /// is the negative one, always exactly.
    fn gap(&self, rows: Rows) -> Gap {
        if !rows.iter().all(|row| row.iter().all(|v| v.is_finite())) {
            return self.special_gap(rows);
        }
        if self.measure == Measure::Euclidean {
            self.euclidean_gap(rows)
        } else {
            self.linear_gap(rows)
        }
    }

    /// [`Triplet::gap`] of a row with an operand that is not finite: as the
    /// formula has it, the negative distance the smaller of the two, NaN
    /// where either is.
    #[cold]
    #[inline(never)]
    fn special_gap(&self, [a, p, n]: Rows) -> Gap {
        let distance = |x: &[f64], y: &[f64]| {
            let d = x.iter().zip(y).map(|(&u, &v)| u - v + self.shift);
            match self.measure {
                Measure::Taxicab => d.map(f64::abs).sum::<f64>(),
                Measure::Euclidean => d.map(|d| d * d).sum::<f64>().sqrt(),
                Measure::Largest => {
                    (d.map(f64::abs)).fold(
                        0.0,
                        |most: f64, d| if d.is_nan() || d > most { d } else { most },
                    )
                }
            }
        };
        let (positive, mut negative) = (distance(a, p), distance(a, n));
        let mut swapped = false;
        if self.swap {
            let other = distance(p, n);
            swapped = other < negative;
            if swapped || other.is_nan() {
                negative = other;
            }
        }
        let gap = positive - negative + self.margin;
        Gap {
            swapped,
            sign: gap.partial_cmp(&0.0),
            carried: None,
            special: Some(gap),
        }
    }

    /// [`Triplet::gap`] for the 2-distance: each distance a pair rooted from
    /// its squares carried as `distance` carries them, each sign the pairs
    /// leave open decided in whole numbers.
    fn euclidean_gap(&self, [a, p, n]: Rows) -> Gap {
        let shift = self.shift;
        // The squares carried, with room for what `distance` allows them;
        // none where a difference is past float64's range.
        let squared = |x: &[f64], y: &[f64]| {
            let part = distance_part(x, y, true, shift);
            part.finite.then(|| Carried {
                slack: part.carried.slack
                    + part.loose * (1.0 + 2f64.powi(-50))
                    + 4.0 * x.len() as f64 * f64::from_bits(1),
                ..part.carried
            })
        };
        let mut negative = (a, n, squared(a, n));
        let mut swapped = false;
        if self.swap {
            let other = squared(p, n);
            // `D(p, n) < D(a, n)`, of their exact squares.
            let order = (other.zip(negative.2))
                .and_then(|(other, anchor)| carried_sign(other.merge(negated(anchor))))
                .unwrap_or_else(|| {
                    // Both in limbs from one least place.
                    let limbs = |total: Total| total.difference().1;
                    compare(&limbs(squares(p, n, shift)), &limbs(squares(a, n, shift)))
                });
            if order == Less {
                (swapped, negative) = (true, (p, n, other));
            }
        }
        let root = |carried: Option<Carried>, x: &[f64], y: &[f64]| {
            let (value, rest, bound, ordinary) = root_parts::<false>(carried?);
            if ordinary {
                return Some(Carried {
                    sum: value,
                    error: rest,
                    slack: bound,
                });
            }
            // A distance of exactly zero.
            let zero = x
                .iter()
                .zip(y)
                .all(|(&u, &v)| difference(u, v, shift).0 == 0.0);
            zero.then(Carried::default)
        };
        let margin = Carried {
            sum: self.margin,
            ..Carried::default()
        };
        let carried = (root(squared(a, p), a, p).zip(root(negative.2, negative.0, negative.1)))
            .map(|(up, down)| up.merge(negated(down)).merge(margin));
        let sign = carried.and_then(carried_sign).unwrap_or_else(|| {
            let first = squares(a, p, shift);
            let second = squares(negative.0, negative.1, shift);
            let margin = Total::of_wide([self.margin]).expect("a finite margin");
            gap_sign(&first, &second, margin)
        });
        Gap {
            swapped,
            sign: Some(sign),
            carried,
            special: None,
        }
    }

    /// [`Triplet::gap`] for the 1-distance and the largest difference: each
    /// distance an exact sum of floats, carried, and in whole numbers where
    /// the carried sums leave a sign open.
    fn linear_gap(&self, [a, p, n]: Rows) -> Gap {
        let mut negative = (a, n, self.linear(a, n));
        let mut swapped = false;
        if self.swap {
            let other = self.linear(p, n);
            let order = (other.zip(negative.2))
                .and_then(|(other, anchor)| carried_sign(other.merge_tracked(negated(anchor))))
                .unwrap_or_else(|| self.exact_sign(&[(p, n, 1.0), (a, n, -1.0)], 0.0));
            if order == Less {
                (swapped, negative) = (true, (p, n, other));
            }
        }
        let margin = Carried {
            sum: self.margin,
            ..Carried::default()
        };
        let carried = (self.linear(a, p).zip(negative.2))
            .map(|(up, down)| up.merge_tracked(negated(down)).merge_tracked(margin));
        let sign = carried.and_then(carried_sign).unwrap_or_else(|| {
            let pairs = [(a, p, 1.0), (negative.0, negative.1, -1.0)];
            self.exact_sign(&pairs, self.margin)
        });
        Gap {
            swapped,
            sign: Some(sign),
            carried,
            special: None,
        }
    }

    /// A 1-distance or a largest difference, carried; none where a
    /// difference's sign is open or a difference is past float64's range.
    fn linear(&self, x: &[f64], y: &[f64]) -> Option<Carried> {
        if self.measure == Measure::Taxicab {
            let part = distance_part(x, y, false, self.shift);
            return (part.finite && !part.unsure).then_some(part.carried);
        }
        let mut parts = Vec::with_capacity(3);
        self.linear_parts(x, y, 1.0, &mut parts);
        Some(parts.into_iter().fold(Carried::default(), |total, sum| {
            total.merge_tracked(Carried {
                sum,
                ..Carried::default()
            })
        }))
    }

    /// The finite floats whose exact sum is `sign D(x, y)`, onto `parts`.
    fn linear_parts(&self, x: &[f64], y: &[f64], sign: f64, parts: &mut Vec<f64>) {
        let shift = self.shift;
        let mut push = |k: usize, along: f64| {
            let factor = sign * along;
            if factor != 0.0 {
                parts.extend([factor * x[k], -factor * y[k], factor * shift]);
            }
        };
        if self.measure == Measure::Taxicab {
            for k in 0..x.len() {
                push(k, sign_of(x[k], y[k], shift));
            }
        } else if let Ok(k) = Entries::between(x, y, shift).extreme(Extreme::Largest) {
            push(k, sign_of(x[k], y[k], shift));
        }
    }

    /// The exact sign of `extra` and each `sign D(x, y)` of `pairs`, summed.
    #[cold]
    #[inline(never)]
    fn exact_sign(&self, pairs: &[(&[f64], &[f64], f64)], extra: f64) -> Ordering {
        let mut parts = vec![extra];
        for &(x, y, sign) in pairs {
            self.linear_parts(x, y, sign, &mut parts);
        }
        let total = Total::of_wide(parts.iter().copied());
        total.expect("finite parts").order()
    }

    /// The row's term `max(0, gap)`, rounded as `nearest` says.
    fn term(&self, rows: Rows, nearest: Nearest) -> f64 {
        let gap = self.gap(rows);
        match (gap.special, gap.sign) {
            (Some(special), _) if special > 0.0 || special.is_nan() => (nearest.narrow)(special),
            (None, Some(Greater)) => (gap.carried)
                .and_then(|total| settled(total, 1, nearest))
                .unwrap_or_else(|| {
                    let [a, p, n] = rows;
                    let negative = if gap.swapped { (p, n) } else { (a, n) };
                    self.exact_total(&[(a, p, negative)], 1, nearest)
                }),
            _ => 0.0,
        }
    }

    /// The terms' total over `count`, rounded as `nearest` says: NaN for the
    /// mean of none, NaN or an infinity where a term is, and otherwise the
    /// carried terms settled by their bound, or in whole numbers.
    fn total(
        &self,
        operands: Rows,
        (rows, width): (usize, usize),
        count: u64,
        nearest: Nearest,
    ) -> f64 {
        if count == 0 {
            return f64::NAN;
        }
        let mut parts = vec![Part::Nothing; rows];
        par_out_chunks(
            &mut parts,
            (16_384 / width.max(1)).max(1),
            &|start, slots| {
                for (i, slot) in slots.iter_mut().enumerate() {
                    let gap = self.gap(Self::rows(operands, width, start + i));
                    *slot = match (gap.special, gap.sign) {
                        (Some(special), _) if special > 0.0 || special.is_nan() => {
                            Part::Special(special)
                        }
                        (None, Some(Greater)) => match gap.carried {
                            Some(carried) => Part::Carried(carried, gap.swapped),
                            None => Part::Exact(gap.swapped),
                        },
                        _ => Part::Nothing,
                    };
                }
            },
        );
        let mut special = 0.0;
        let mut total = Carried::default();
        let mut exact = false;
        for part in &parts {
            match *part {
                Part::Special(value) => special += value,
                Part::Carried(carried, _) if self.measure == Measure::Euclidean => {
                    total = total.merge(carried);
                }
                Part::Carried(carried, _) => total = total.merge_tracked(carried),
                Part::Exact(_) => exact = true,
                Part::Nothing => {}
            }
        }
        if special != 0.0 {
            return (nearest.narrow)(special);
        }
        let settled = if exact {
            None
        } else {
            settled(total, count, nearest)
        };
        settled.unwrap_or_else(|| {
            let active: Vec<_> = (parts.iter().enumerate())
                .filter_map(|(i, part)| match *part {
                    Part::Carried(_, swapped) | Part::Exact(swapped) => {
                        let [a, p, n] = Self::rows(operands, width, i);
                        Some((a, p, if swapped { (p, n) } else { (a, n) }))
                    }
                    _ => None,
                })
                .collect();
            self.exact_total(&active, count, nearest)
        })
    }

    /// The total of the terms of `active` rows -- each the anchor, the
    /// positive and the pair the negative distance is between, each term
    /// above zero -- over `count`, in whole numbers, rounded as `nearest`
    /// says. The exact gaps of the 1-distance or the largest difference are
    /// summed. For the 2-distance each root is taken to more limbs until
    /// both ends of what a level leaves round alike, a term's low end below
    /// zero adding nothing; one term that comes to neighbouring values is
    /// the one on its side of the halfway point between them, decided
    /// exactly, and a total past the last level, which only an exact halfway
    /// point needs, the even one of the two.
    #[cold]
    #[inline(never)]
    fn exact_total(&self, active: &[Active], count: u64, nearest: Nearest) -> f64 {
        if self.measure != Measure::Euclidean {
            let mut parts = Vec::new();
            for &(a, p, (x, y)) in active {
                parts.push(self.margin);
                self.linear_parts(a, p, 1.0, &mut parts);
                self.linear_parts(x, y, -1.0, &mut parts);
            }
            let total = Total::of_wide(parts.iter().copied()).expect("finite parts");
            return (nearest.exact)(total, count);
        }
        let shift = self.shift;
        let squares: Vec<_> = (active.iter())
            .map(|&(a, p, (x, y))| (squares(a, p, shift), squares(x, y, shift)))
            .collect();
        let (mut low, mut high) = (0.0, 0.0);
        for &l in &LIMBS {
            let reach = 64 * (l as i64 - 1) - 8;
            let (mut lows, mut highs) = (Vec::new(), Vec::new());
            for (first, second) in &squares {
                // `sqrt(A) - sqrt(B) + margin` from roots each within
                // `2^-(64 l - 8)` of itself.
                let (up, down) = (root_wide(first, l), root_wide(second, l));
                let [from, to] = [-1.0, 1.0].map(|side| {
                    let parts = (up.parts(1.0, 0))
                        .chain(down.parts(-1.0, 0))
                        .chain(up.parts(side, -reach))
                        .chain(down.parts(side, -reach));
                    let parts = parts.map(|(part, power)| ([part, 1.0, 1.0, 1.0], power));
                    parts
                        .chain([([self.margin, 1.0, 1.0, 1.0], 0)])
                        .collect::<Vec<_>>()
                });
                if Total::of_scaled(&from).order() == Greater {
                    lows.extend(from);
                }
                highs.extend(to);
            }
            [low, high] =
                [lows, highs].map(|parts| (nearest.exact)(Total::of_scaled(&parts), count));
            if low.to_bits() == high.to_bits() {
                return low;
            }
            if let [(first, second)] = &squares[..]
                && let Some((halfway, even)) = midpoint((low, high), nearest.quotient)
            {
                // The margin less `count` times the point halfway between.
                let mut rest = vec![([self.margin, 1.0, 1.0, 1.0], 0)];
                rest.extend(halfway.map(|(end, at)| ([-(count as f64), end, 1.0, 1.0], at)));
                return match gap_sign(first, second, Total::of_scaled(&rest)) {
                    Greater => high,
                    Less => low,
                    Equal => even,
                };
            }
        }
        nearest.even(low, high)
    }

    /// The row's slopes in each operand `wanted` at `g`, over `count`, into
    /// `slots`, the three rows one after another, `whole` the coordinates of a
    /// row: NaN where the gap is, nothing where the term is not above zero,
    /// and otherwise each a sum of the distances' slopes rounded once.
    fn row_slopes(
        &self,
        rows: Rows,
        (g, count): (f64, u64),
        (wanted, whole): ([bool; 3], &Spread),
        nearest: Nearest,
        slots: &mut [f64],
    ) {
        let gap = self.gap(rows);
        match gap.sign {
            None => return slots.fill(f64::NAN),
            Some(Greater) => {}
            Some(_) => return,
        }
        let [a, p, n] = rows;
        let (shift, width) = (self.shift, a.len());
        let other = |row, shift, g| Other { row, shift, g };
        for (index, slot) in slots.chunks_mut(width).enumerate() {
            if !wanted[index] {
                continue;
            }
            // The term moves with an operand as `g` times each distance it is
            // in moves with it: `D(x, y)` by `(x - y + shift) / D` in `x`.
            let others = match (index, gap.swapped) {
                // Where the positive is the negative, the anchor's two
                // slopes cancel exactly.
                (0, false) if p == n => continue,
                (0, false) => vec![other(p, shift, g), other(n, shift, -g)],
                (0, true) => vec![other(p, shift, g)],
                (1, false) => vec![other(a, -shift, g)],
                (1, true) => vec![other(a, -shift, g), other(n, shift, -g)],
                (_, false) => vec![other(a, -shift, -g)],
                (_, true) => vec![other(p, -shift, -g)],
            };
            let crossed = CrossedRow {
                x: rows[index],
                others: &others,
                spread: whole,
            };
            match self.measure {
                Measure::Taxicab => taxicab_slope_sums(crossed, count, nearest, slot),
                Measure::Euclidean => euclidean_slope_sums(crossed, count, nearest, slot),
                Measure::Largest => {
                    extreme_slope_sums(crossed, Extreme::Largest, count, nearest, slot);
                }
            }
        }
    }
}

/// Each row's term `max(0, D(a, p) - D_n + margin)` of the `[rows, width]`
/// operands, rounded as `nearest` says -- or with a `count` their total
/// over it, one value: whole rows to a task.
pub(crate) fn triplet_losses(
    triplet: Triplet,
    operands: Rows,
    (rows, width): (usize, usize),
    count: Option<u64>,
    nearest: Nearest,
) -> Vec<f64> {
    if let Some(count) = count {
        return vec![triplet.total(operands, (rows, width), count, nearest)];
    }
    let mut out = vec![0.0; rows];
    par_out_chunks(&mut out, (16_384 / width.max(1)).max(1), &|start, slots| {
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = triplet.term(Triplet::rows(operands, width, start + i), nearest);
        }
    });
    out
}

/// The slopes of each row's term in the anchor, the positive and the
/// negative -- those `wanted`, the others left empty -- at `grad`, one
/// incoming gradient for each row or one for all, over `count`: each the
/// value nearest it, as `nearest` rounds; whole rows to a task.
pub(crate) fn triplet_slopes(
    triplet: Triplet,
    operands: Rows,
    (rows, width): (usize, usize),
    (grad, count): (&[f64], u64),
    wanted: [bool; 3],
    nearest: Nearest,
) -> [Vec<f64>; 3] {
    if width == 0 {
        return [Vec::new(), Vec::new(), Vec::new()];
    }
    let (span, whole) = (3 * width, Spread::whole(width));
    let mut joint = vec![0.0; rows * span];
    par_out_chunks(
        &mut joint,
        (16_384 / span).max(1) * span,
        &|start, block| {
            for (j, slots) in block.chunks_mut(span).enumerate() {
                let i = start / span + j;
                let g = grad[if grad.len() == 1 { 0 } else { i }];
                let rows = Triplet::rows(operands, width, i);
                triplet.row_slopes(rows, (g, count), (wanted, &whole), nearest, slots);
            }
        },
    );
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for (index, slot) in out.iter_mut().enumerate() {
        if wanted[index] {
            let rows = joint.chunks(width).skip(index).step_by(3);
            *slot = rows.flatten().copied().collect();
        }
    }
    out
}

/// A carried total's negative.
fn negated(total: Carried) -> Carried {
    Carried {
        sum: -total.sum,
        error: -total.error,
        slack: total.slack,
    }
}

/// The sign of the exact total a carried one stands for, where its slack
/// says.
fn carried_sign(total: Carried) -> Option<Ordering> {
    let (value, _) = two_sum(total.sum, total.error);
    if value == 0.0 && total.slack == 0.0 {
        return Some(Equal);
    }
    // The pair's low part is under `2^-53` of its high one.
    (value.abs() * (1.0 - 2f64.powi(-50)) > total.slack).then(|| value.total_cmp(&0.0))
}

/// The exact sum of the squares of `x - y + shift`, every operand finite.
fn squares(x: &[f64], y: &[f64], shift: f64) -> Total {
    squares_total(x.len(), &|k| [x[k], -y[k], shift])
}

/// `sqrt(square)` for an exact `square` that is not negative, to `l` limbs
/// within a relative `2^-(64 l - 8)` of itself: the square times its inverse
/// root.
fn root_wide(square: &Total, l: usize) -> Wide {
    let (_, limbs, least) = square.clone().difference();
    if limbs.iter().all(|&limb| limb == 0) {
        return Wide::of(0.0);
    }
    Wide::cut(limbs, i64::from(least), l + 1).times(&inverse_root(square, l), l + 1)
}

/// The sign of `sqrt(A) - sqrt(B) + c`, `A` and `B` the exact `first` and
/// `second`, neither negative, in whole numbers, by squaring twice: for `c`
/// above zero the sign of `2c sqrt(A) - X`, `X = B - A - c²`, and for `c`
/// below zero that of `Y - 2|c| sqrt(B)`, `Y = A - B - c²`, each that of the
/// difference of their squares where both sides are positive; for `c` zero
/// that of `A - B`.
fn gap_sign(first: &Total, second: &Total, c: Total) -> Ordering {
    let magnitude = |total: &Total| {
        let (_, limbs, least) = total.clone().difference();
        (limbs, least)
    };
    let ((a, a_least), (b, b_least)) = (magnitude(first), magnitude(second));
    let (c_negative, c, c_least) = c.difference();
    let zero = |limbs: &[u64]| limbs.iter().all(|&limb| limb == 0);
    // Magnitudes from `2^least` moved onto a common `2^to`.
    let at = |limbs: &[u64], least: i32, to: i32| shifted(limbs, (least - to) as usize);
    let order = |(p, p_least): (Vec<u64>, i32), (q, q_least): (Vec<u64>, i32)| {
        let to = p_least.min(q_least);
        compare(&at(&p, p_least, to), &at(&q, q_least, to))
    };
    if zero(&c) {
        return order((a, a_least), (b, b_least));
    }
    let square = product_of(&c, &c);
    let to = a_least.min(b_least).min(2 * c_least);
    // `X`, or `Y`, by its sign and magnitude: the root `c` stands beside,
    // `A` or `B`, against the other's square and `c²`.
    let ((beside, beside_least), (other, other_least)) = if c_negative {
        ((&b, b_least), (&a, a_least))
    } else {
        ((&a, a_least), (&b, b_least))
    };
    let left = at(other, other_least, to);
    let right = sum_of(&at(beside, beside_least, to), &at(&square, 2 * c_least, to));
    let sign = compare(&left, &right);
    let (mut difference, smaller) = if sign == Less {
        (right, left)
    } else {
        (left, right)
    };
    subtract(&mut difference, &smaller);
    let squared = (product_of(&difference, &difference), 2 * to);
    // `4c²` times the root's square.
    let scaled = (product_of(&square, beside), 2 * c_least + beside_least + 2);
    match (c_negative, sign) {
        (false, Less) => Greater,
        (false, Equal) if zero(beside) => Equal,
        (false, Equal) => Greater,
        (false, Greater) => order(scaled, squared),
        (true, Less) => Less,
        (true, Equal) if zero(beside) => Equal,
        (true, Equal) => Less,
        (true, Greater) => order(squared, scaled),
    }
}

/// The order of two magnitudes in limbs, the shorter read as zero-extended.
fn compare(a: &[u64], b: &[u64]) -> Ordering {
    let limb = |limbs: &[u64], index: usize| limbs.get(index).copied().unwrap_or(0);
    (0..a.len().max(b.len()))
        .rev()
        .map(|index| limb(a, index).cmp(&limb(b, index)))
        .find(|order| order.is_ne())
        .unwrap_or(Equal)
}

/// The sum of two magnitudes in limbs.
fn sum_of(a: &[u64], b: &[u64]) -> Vec<u64> {
    let limb = |limbs: &[u64], index: usize| limbs.get(index).copied().unwrap_or(0);
    let mut carry = false;
    (0..=a.len().max(b.len()))
        .map(|index| {
            let (sum, first) = limb(a, index).overflowing_add(limb(b, index));
            let (sum, second) = sum.overflowing_add(u64::from(carry));
            carry = first || second;
            sum
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `sign(sqrt(a) - sqrt(b) + c)` for whole numbers: exactly where it may
    /// be zero -- both roots whole, or `c` zero -- and otherwise from
    /// float64, which holds an irrational gap of numbers this size well clear
    /// of zero.
    fn expected(a: u64, b: u64, c: i64) -> Ordering {
        let (root_a, root_b) = (a.isqrt(), b.isqrt());
        if root_a * root_a == a && root_b * root_b == b {
            return (root_a as i64 - root_b as i64 + c).cmp(&0);
        }
        if c == 0 {
            return a.cmp(&b);
        }
        let gap = (a as f64).sqrt() - (b as f64).sqrt() + c as f64;
        assert!(gap.abs() > 1e-9, "too close to call: {a} {b} {c}");
        gap.total_cmp(&0.0)
    }

    fn total(value: u64) -> Total {
        Total::of_wide([value as f64]).expect("finite")
    }

    #[test]
    fn the_sign_of_a_gap_between_roots_is_exact() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        for round in 0..20_000 {
            let (a, b, c) = if round % 2 == 0 {
                // Whole roots, the gap at zero or a step either side of it.
                let (x, y) = (next(300), next(300));
                let c = y as i64 - x as i64 + next(3) as i64 - 1;
                (x * x, y * y, c)
            } else {
                (next(5000), next(5000), next(121) as i64 - 60)
            };
            // `c` split in two floats, as a halfway point is.
            let parts = Total::of_wide([c as f64 + 0.5, -0.5]);
            let got = gap_sign(&total(a), &total(b), parts.expect("finite"));
            assert_eq!(got, expected(a, b, c), "{a} {b} {c}");
        }
    }
}
