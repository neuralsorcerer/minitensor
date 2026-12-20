// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `cosine_embedding_loss`'s terms and their total, and the cosine's slopes,
//! each rounded once.
//!
//! A term is `1 - cos(a, b)` for a similar pair and `max(0, cos(a, b) -
//! margin)` for a dissimilar one, the cosine the dot over the norms, each
//! held up by a floor. Formed in float64 and rounded, half the float64
//! terms were an ulp off, and their total, a sum of rounded terms, a third
//! of the time; so were half the float64 slopes. Here the cosine is carried
//! as `cosine` carries it -- the dot and the sums of squares as pairs, each
//! norm rooted from them, and the quotient within a bound -- and `1 - cos`
//! for a cosine of a half or more is `(|a|²|b|² - dot²) / (|a|²|b|² + dot
//! |a| |b|)`, the numerator the pairs' difference: what the cosine lacks of
//! one, whole, where one less the rounded cosine cancelled it away. A slope
//! is `F (b - (dot / |a|²) a) / (A B)` for `F` the incoming gradient over the
//! count, the difference formed whole from a pair `dot / |a|²`.
//!
//! The carried sums' bounds grow with the row's length, and cancellation
//! -- a dot near zero, or a slope's difference between nearly parallel
//! rows -- magnifies them. Where they leave a term or a slope open, the
//! dot and the sums of squares are formed in whole numbers, once for the
//! row: the same pairs are taken again from them, each within a rounding of
//! its low part; a slope is formed as `F (b_k |a|² - dot a_k) / (|a|² A B)`
//! from three floats of each sum, its products split exactly; and `1 -
//! cos` takes its numerator `|a|²|b|² - dot²` exactly, from the sums'
//! pieces -- the halves of their limbs, a few floats however long the row.
//! Where even those cannot say, the value is formed in whole numbers: `1 /
//! (A B)` to more limbs until both ends of what a level leaves round alike,
//! times the pieces of the exact sums, a dissimilar term's low end below
//! zero adding nothing.

use super::norm::{LIMBS, Nearest, even, inverse_root, settled};
use super::regression::in_range;
use super::wide::Wide;
use super::{
    Carried, Cosine, Exact, Measured, Scaled, Total, add_shifted, binary_exponent, edges, measured,
    rounded_at, two_sum,
};
use crate::ops::arithmetic::extended::{Pair, error_of};
use crate::ops::map::par_out_chunks;
use std::cmp::Ordering::{self, Equal, Greater, Less};

/// A cosine embedding loss: its margin, and the floor each norm is held up
/// by, as the dtype holds it -- zero for none.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Embedding {
    pub(crate) margin: f64,
    pub(crate) floor: f64,
}

/// What a pair adds to a total.
#[derive(Clone, Copy)]
enum Part {
    /// An exact zero.
    Nothing,
    /// Its term, carried within its slack, and above zero.
    Carried(Carried),
    /// A term the pairs do not carry, or a dissimilar one whose sign they
    /// leave open.
    Exact,
    /// A NaN term.
    Special,
}

/// A pair a total takes in whole numbers: its rows, whether it is similar,
/// and its part.
type Row<'a> = (&'a [f64], &'a [f64], bool, Part);

/// An exact value carried as itself.
fn exactly(value: f64) -> Carried {
    Carried {
        sum: value,
        error: 0.0,
        slack: 0.0,
    }
}

impl Embedding {
    /// What the pairs say of the term of `a` and `b`, similar where
    /// `similar`: the carried sums' pairs first, and where they leave it
    /// open the pairs again from the sums in whole numbers.
    fn part(&self, (a, b): (&[f64], &[f64]), similar: bool, scratch: &mut Scratch) -> Part {
        let carried = match measured(a, b, self.floor, scratch) {
            Measured::Exactly(cosine) if cosine.is_nan() => return Part::Special,
            Measured::Exactly(_) => {
                // A cosine of zero: one for a similar pair, `-margin` for a
                // dissimilar one, exactly.
                let value = if similar { 1.0 } else { -self.margin };
                return if value > 0.0 {
                    Part::Carried(exactly(value))
                } else {
                    Part::Nothing
                };
            }
            Measured::Long => return Part::Exact,
            Measured::Carried(scaled) => {
                let (lost, below) = edges(a, b, self.floor);
                scaled.quotient::<false>(lost, self.floor, below)
            }
        };
        if let Some(cosine) = carried {
            match self.decided((a, b), &cosine, similar) {
                Part::Exact => {}
                part => return part,
            }
        }
        let sums = Sums::of(a, b, self.floor);
        let Some(rescaled) = sums.rescaled(a, b) else {
            return Part::Exact;
        };
        match self.decided((a, b), &rescaled.cosine, similar) {
            Part::Exact if similar => {
                exact_complement(&sums, &rescaled).map_or(Part::Exact, Part::Carried)
            }
            part => part,
        }
    }

    /// What a cosine's pairs say of the term: `1 - cos` or `cos - margin`
    /// where their bounds settle it, and else what [`Embedding::aligned`]
    /// says.
    fn decided(&self, rows: (&[f64], &[f64]), cosine: &Cosine, similar: bool) -> Part {
        let part = if similar {
            complement(cosine).map_or(Part::Exact, Part::Carried)
        } else {
            self.excess(cosine)
        };
        match part {
            Part::Exact => self.aligned(rows, cosine, similar),
            part => part,
        }
    }

    /// `cos - margin` carried, where its sign is clear: itself above zero,
    /// and nothing below it.
    fn excess(&self, cosine: &Cosine) -> Part {
        let (q, r) = cosine.value;
        let (sum, rounding) = two_sum(q, -self.margin);
        let error = rounding + r;
        let slack = q.abs() * cosine.bound * (1.0 + 2f64.powi(-50)) + error.abs() * 2f64.powi(-52);
        let clear = sum.abs() * (1.0 - 2f64.powi(-50)) - error.abs() > slack;
        match (clear, sum > 0.0) {
            (true, true) => Part::Carried(Carried { sum, error, slack }),
            (true, false) => Part::Nothing,
            _ => Part::Exact,
        }
    }

    /// The part of a pair the pairs leave open, where it lies exactly along
    /// one line and neither floor holds a norm up: its cosine one or minus
    /// one, and the term from that exactly. A pair of identical rows is the
    /// common one, whose `1 - cos` is zero.
    fn aligned(&self, rows: (&[f64], &[f64]), cosine: &Cosine, similar: bool) -> Part {
        if cosine.floored[0] || cosine.floored[1] {
            return Part::Exact;
        }
        let Some(sign) = parallel(rows) else {
            return Part::Exact;
        };
        let (sum, error) = if similar {
            two_sum(1.0, -sign)
        } else {
            two_sum(sign, -self.margin)
        };
        if sum > 0.0 {
            Part::Carried(Carried {
                sum,
                error,
                slack: 0.0,
            })
        } else {
            Part::Nothing
        }
    }

    /// The pair's term, rounded as `nearest` says.
    fn term(&self, rows: (&[f64], &[f64]), similar: bool, nearest: Nearest) -> f64 {
        let mut scratch = Scratch::default();
        match self.part(rows, similar, &mut scratch) {
            Part::Nothing => 0.0,
            Part::Special => (nearest.narrow)(f64::NAN),
            Part::Carried(carried) => settled(carried, 1, nearest).unwrap_or_else(|| {
                self.exact_total(&[(rows.0, rows.1, similar, Part::Exact)], 1, nearest)
            }),
            Part::Exact => self.exact_total(&[(rows.0, rows.1, similar, Part::Exact)], 1, nearest),
        }
    }

    /// The pair's term at both ends of what `1 / (A B)`, to `l` limbs, may
    /// lack, as scaled products of floats: `1 - dot / (A B)`, or `dot /
    /// (A B) - margin`, with the dot as the pieces of its whole number; each
    /// end clipped at zero, so that a dissimilar term whose end lies below
    /// it adds nothing.
    fn ends(&self, similar: bool, sums: &Sums, l: usize) -> Ends {
        let (lead, sign) = if similar {
            (1.0, -1.0)
        } else {
            (-self.margin, 1.0)
        };
        let mut common = vec![([lead, 1.0, 1.0, 1.0], 0)];
        let mut errors = Vec::new();
        let dot = pieces(&sums.dot);
        if let Some(&(first, _)) = dot.first() {
            let inverse =
                inverse_root(&sums.length(0), l).times(&inverse_root(&sums.length(1), l), l + 1);
            let reach = 64 * (l as i64 - 1) - 8;
            let magnitude = first.signum();
            for (part, place) in inverse.parts(1.0, 0) {
                common.extend(
                    dot.iter()
                        .map(|&(piece, at)| ([part, piece, sign, 1.0], place + at)),
                );
            }
            for (part, place) in inverse.parts(magnitude, -reach) {
                errors.extend(
                    dot.iter()
                        .map(|&(piece, at)| ([part, piece, 1.0, 1.0], place + at)),
                );
            }
        }
        [-1.0, 1.0].map(|side| {
            let mut end = common.clone();
            end.extend(
                errors
                    .iter()
                    .map(|&([p, x, y, s], place)| ([p, x, y, s * side], place)),
            );
            if order_of(Total::of_scaled(&end)) == Greater {
                end
            } else {
                Vec::new()
            }
        })
    }

    /// The total of the terms of `rows` over `count`, in whole numbers,
    /// rounded as `nearest` says: first with the carried terms as what
    /// their slack leaves either side of them, and then each term from
    /// `1 / (A B)` to more limbs until both ends of what a level leaves
    /// round alike; past the last level, which only an exact halfway point
    /// needs, the even one of the two.
    #[cold]
    #[inline(never)]
    fn exact_total(&self, rows: &[Row], count: u64, nearest: Nearest) -> f64 {
        let sums: Vec<Option<Sums>> = (rows.iter())
            .map(|&(a, b, _, part)| {
                matches!(part, Part::Carried(_) | Part::Exact).then(|| Sums::of(a, b, self.floor))
            })
            .collect();
        let mixed = rows.iter().any(|row| matches!(row.3, Part::Carried(_)))
            && rows.iter().any(|row| matches!(row.3, Part::Exact));
        let steps = (mixed.then_some((LIMBS[0], true)).into_iter())
            .chain(LIMBS.iter().map(|&l| (l, false)));
        let (mut low, mut high) = (0.0, 0.0);
        for (l, carried) in steps {
            let (mut lows, mut highs) = (Vec::new(), Vec::new());
            for (&(_, _, similar, part), sums) in rows.iter().zip(&sums) {
                match (part, sums) {
                    (Part::Carried(c), _) if carried => {
                        for (side, out) in [(-1.0, &mut lows), (1.0, &mut highs)] {
                            out.extend(
                                [c.sum, c.error, side * c.slack].map(|v| ([v, 1.0, 1.0, 1.0], 0)),
                            );
                        }
                    }
                    (_, Some(sums)) => {
                        let [from, to] = self.ends(similar, sums, l);
                        lows.extend(from);
                        highs.extend(to);
                    }
                    _ => {}
                }
            }
            [low, high] =
                [lows, highs].map(|parts| (nearest.exact)(Total::of_scaled(&parts), count));
            if low.to_bits() == high.to_bits() {
                return low;
            }
        }
        even(low, high, nearest.plain)
    }

    /// Whether a dissimilar pair's term is above zero, exactly: its ends
    /// to more limbs until both lie on one side of zero, and zero past the
    /// last level, where only an exact zero leaves them.
    #[cold]
    #[inline(never)]
    fn active(&self, rows: (&[f64], &[f64])) -> bool {
        let sums = Sums::of(rows.0, rows.1, self.floor);
        for &l in &LIMBS {
            let [from, to] = self.ends(false, &sums, l);
            if !from.is_empty() {
                return true;
            }
            if to.is_empty() {
                return false;
            }
        }
        false
    }
}

/// Room for two rows scaled into range.
type Scratch = (Vec<f64>, Vec<f64>);

/// The two ends of a term as scaled products of floats.
type Ends = [Vec<([f64; 4], i32)>; 2];

/// A pair's sums in whole numbers: the dot, each row's sum of squares, and
/// whether the floor holds each norm up -- the sum of squares below the
/// floor's square, exactly.
struct Sums {
    dot: Total,
    squares: [Total; 2],
    floored: [bool; 2],
    floor: f64,
}

impl Sums {
    fn of(a: &[f64], b: &[f64], floor: f64) -> Self {
        let products = |x: &[f64], y: &[f64]| {
            Total::of_products(x.iter().copied().zip(y.iter().copied())).expect("finite values")
        };
        let squares = [products(a, a), products(b, b)];
        let floored = std::array::from_fn(|which| {
            floor > 0.0 && {
                let mut rest = squares[which].clone();
                take(&mut rest, floor, floor);
                rest.difference().0
            }
        });
        Self {
            dot: products(a, b),
            squares,
            floored,
            floor,
        }
    }

    /// The square of a row's length: of its norm, or of the floor that
    /// holds the norm up.
    fn length(&self, which: usize) -> Total {
        if self.floored[which] {
            Total::of_products(std::iter::once((self.floor, self.floor))).expect("a finite floor")
        } else {
            self.squares[which].clone()
        }
    }

    /// The cosine's pairs from these sums, each the nearest pair to its sum
    /// with the rows scaled as each one's largest magnitude comes into `[1,
    /// 2)`: what [`Scaled::quotient`] makes of them, with the scales.
    fn rescaled(&self, a: &[f64], b: &[f64]) -> Option<Rescaled> {
        let [(left, first), (right, second)] = [a, b].map(power_into);
        let scaled = Scaled {
            dot: carried_of(&self.dot, left + right),
            squares: [
                carried_of(&self.squares[0], 2 * left),
                carried_of(&self.squares[1], 2 * right),
            ],
            scales: [first, second],
        };
        let cosine = scaled.quotient::<false>(0.0, self.floor, |which| self.floored[which])?;
        Some(Rescaled {
            cosine,
            powers: [left, right],
            scales: scaled.scales,
        })
    }
}

/// The cosine's pairs from a pair's sums in whole numbers, and the powers
/// of two its rows were scaled by, as exponents and as the two factors each
/// was applied as.
struct Rescaled {
    cosine: Cosine,
    powers: [i32; 2],
    scales: [(f64, f64); 2],
}

/// The power of two that brings the largest magnitude of `row` into `[1,
/// 2)`, and the two floats in the normal range it is applied as; none for
/// a row of zeros.
pub(super) fn power_into(row: &[f64]) -> (i32, (f64, f64)) {
    let largest = row
        .iter()
        .fold(0f64, |largest, value| largest.max(value.abs()));
    if largest == 0.0 {
        return (0, (1.0, 1.0));
    }
    let power = -binary_exponent(largest);
    let factor = |power: i32| f64::from_bits(((power + 1023) as u64) << 52);
    (power, (factor(power / 2), factor(power - power / 2)))
}

/// `total` times two to `power` as three floats -- the float nearest it,
/// and each next the float nearest what those before leave -- and how far
/// the three may lie from it: a rounding of the third, and the least
/// subnormal.
fn parts_of(total: &Total, power: i32) -> ([f64; 3], f64) {
    let mut rest = Total {
        least: total.least + power,
        ..total.clone()
    };
    let mut parts = [0.0; 3];
    for (index, part) in parts.iter_mut().enumerate() {
        let (negative, limbs, least) = rest.clone().difference();
        *part = rounded_at::<f64>(negative, &limbs, false, least);
        if index < 2 {
            take(&mut rest, *part, 1.0);
        }
    }
    (parts, parts[2].abs() * 2f64.powi(-53) + f64::from_bits(1))
}

/// `total` times two to `power` as a carried pair: the first two of
/// [`parts_of`], within the third and its bound.
fn carried_of(total: &Total, power: i32) -> Carried {
    let ([sum, error, third], slack) = parts_of(total, power);
    Carried {
        sum,
        error,
        slack: third.abs() + slack,
    }
}

/// Takes the product of `x` and `y`, both finite, from `total` exactly: a
/// product whose least set bit lies at or above the total's least bit, as
/// a float nearest a sum of the total's does.
fn take(total: &mut Total, x: f64, y: f64) {
    let (Some(x), Some(y)) = (Exact::float(x), Exact::float(y)) else {
        return;
    };
    let mut magnitude = u128::from(x.magnitude) * u128::from(y.magnitude);
    if magnitude == 0 {
        return;
    }
    let mut place = x.exponent + y.exponent;
    // Zeros below the total's least bit, dropped.
    let zeros = ((total.least - place).max(0) as u32).min(magnitude.trailing_zeros());
    magnitude >>= zeros;
    place += zeros as i32;
    debug_assert!(place >= total.least);
    let limbs = if x.negative != y.negative {
        &mut total.positive
    } else {
        &mut total.negative
    };
    add_shifted(limbs, magnitude, (place - total.least) as usize);
}

/// A sum's value as the halves of its limbs: floats of at most 32 bits,
/// signed as the sum is, each with the power of two it stands at.
pub(super) fn pieces(total: &Total) -> Vec<(f64, i32)> {
    let (negative, limbs, least) = total.clone().difference();
    let sign = if negative { -1.0 } else { 1.0 };
    let mut out = Vec::new();
    for (index, &limb) in limbs.iter().enumerate() {
        for (half, bits) in [(0, limb & 0xFFFF_FFFF), (32, limb >> 32)] {
            if bits != 0 {
                out.push((sign * bits as f64, least + 64 * index as i32 + half));
            }
        }
    }
    out
}

/// The exact sign of a sum in whole numbers.
fn order_of(total: Total) -> Ordering {
    let (negative, limbs, _) = total.difference();
    if negative {
        Less
    } else if limbs.iter().any(|&limb| limb != 0) {
        Greater
    } else {
        Equal
    }
}

/// Whether `a` and `b` lie exactly along one line, neither of them zero:
/// the sign of the multiple that takes one to the other, where every pair
/// of products compared, `a_k b_j` against `a_j b_k`, is exact -- zero for
/// a zero entry, else far enough inside the range for its error to be split
/// off exactly. A product of two entries lost below the range is not.
fn parallel((a, b): (&[f64], &[f64])) -> Option<f64> {
    let j = a.iter().position(|&x| x != 0.0)?;
    let (aj, bj) = (a[j], b[j]);
    if bj == 0.0 {
        return None;
    }
    let exact =
        |p: f64, entry: f64| entry == 0.0 || (2f64.powi(-960)..=2f64.powi(960)).contains(&p.abs());
    for (&x, &y) in a.iter().zip(b) {
        let (p, q) = (x * bj, aj * y);
        if !(exact(p, x) && exact(q, y))
            || p != q
            || error_of::<false>(x, bj, p) != error_of::<false>(aj, y, q)
        {
            return None;
        }
    }
    Some(if (aj > 0.0) == (bj > 0.0) { 1.0 } else { -1.0 })
}

/// `1 - cos` carried: one less the cosine's pair for a cosine below a half,
/// where nothing cancels, and above it [`lagrange`]'s quotient, for norms
/// neither floor holds up. `None` where that cannot say.
fn complement(cosine: &Cosine) -> Option<Carried> {
    let (q, r) = cosine.value;
    if q < 0.5 {
        let (sum, rounding) = two_sum(1.0, -q);
        let error = rounding - r;
        let slack = q.abs() * cosine.bound * (1.0 + 2f64.powi(-50)) + error.abs() * 2f64.powi(-52);
        return Some(Carried { sum, error, slack });
    }
    if cosine.floored[0] || cosine.floored[1] {
        return None;
    }
    lagrange(cosine, None)
}

/// `1 - cos = (|a|²|b|² - dot²) / (|a|²|b|² + dot |a| |b|)` for a positive
/// dot, carried: the numerator the difference of two pairs, whose slacks
/// and roundings it takes whole, and so within some `2^-100` of the
/// products' size, which beside a numerator `2 (1 - cos)` times as large
/// leaves a bound of some `2^-100 / (1 - cos)` -- under `2^-40` for a
/// cosine short of one by `2^-59`. Each pair product and sum is within
/// `2^-102` of its size, and the quotient within `2^-100` of its own; the
/// room below takes `2^-100` and `2^-99` for them. Every operand is held
/// inside `[2^-480, 2^480]`, so that no product leaves the range or its
/// splits the normal floats. An `exact` numerator, a pair within its bound,
/// takes the place of the difference.
fn lagrange(cosine: &Cosine, exact: Option<(Pair, f64)>) -> Option<Carried> {
    let [(s1, s2, ss), (t1, t2, st)] = cosine.squares;
    let (d1, d2, sd) = cosine.dot;
    let [(n1, n2, ba), (m1, m2, bb)] = cosine.lengths;
    let inside = |v: f64| (2f64.powi(-480)..=2f64.powi(480)).contains(&v.abs());
    if !(inside(s1) && inside(t1) && inside(d1) && inside(n1) && inside(m1)) {
        return None;
    }
    let size = |x: Pair| x.0.abs() + x.1.abs();
    let room = 2f64.powi(-100);
    let p = Pair(s1, s2).mul::<false>(Pair(t1, t2));
    let l = Pair(n1, n2).mul::<false>(Pair(m1, m2));
    let dl = Pair(d1, d2).mul::<false>(l);
    let d = p.add(dl);
    let (ps, ls, dls) = (size(p), size(l), size(dl));
    let bp = ps * room + (t1.abs() + t2.abs()) * ss + (s1.abs() + s2.abs()) * st + ss * st;
    let (n, bn) = exact.unwrap_or_else(|| {
        let q = Pair(d1, d2).mul::<false>(Pair(d1, d2));
        let qs = size(q);
        let bq = qs * room + sd * (2.0 * (d1.abs() + d2.abs()) + sd);
        (p.add(q.neg()), bp + bq + (ps + qs) * room)
    });
    let bl = ls * (room + (ba / n1 + bb / m1) * (1.0 + 2f64.powi(-40))) + ba * bb;
    let bdl = dls * room + sd * ls + (d1.abs() + d2.abs() + sd) * bl;
    let bd = bp + bdl + (ps + dls) * room;
    let (nn, dd) = (
        n.0.abs() * (1.0 - 2f64.powi(-50)),
        d.0.abs() * (1.0 - 2f64.powi(-50)),
    );
    if !(n.0 > 0.0 && d.0 > 0.0 && bn <= nn * 2f64.powi(-40) && bd <= dd * 2f64.powi(-40)) {
        return None;
    }
    let v = n.div::<false>(d);
    let relative = (bn / nn + bd / dd) * (1.0 + 2f64.powi(-38)) + 2f64.powi(-99);
    let (sum, error) = two_sum(v.0, v.1);
    let slack = (sum.abs() + error.abs()) * relative;
    Some(Carried { sum, error, slack })
}

/// `1 - cos` carried as [`lagrange`] carries it, its numerator `|a|²|b|² -
/// dot²` formed exactly from the pieces of the sums in whole numbers and
/// taken to a pair: for a similar pair whose cosine lies so near one that
/// the pairs' difference cannot say what it lacks, with norms neither
/// floor holds up.
fn exact_complement(sums: &Sums, rescaled: &Rescaled) -> Option<Carried> {
    let cosine = &rescaled.cosine;
    if cosine.floored[0] || cosine.floored[1] || cosine.value.0 < 0.5 {
        return None;
    }
    let [left, right] = [&sums.squares[0], &sums.squares[1]].map(pieces);
    let dot = pieces(&sums.dot);
    let mut terms = Vec::with_capacity(left.len() * right.len() + dot.len() * dot.len());
    for &(x, i) in &left {
        terms.extend(right.iter().map(|&(y, j)| ([x, y, 1.0, 1.0], i + j)));
    }
    for &(x, i) in &dot {
        terms.extend(dot.iter().map(|&(y, j)| ([-x, y, 1.0, 1.0], i + j)));
    }
    let [first, second] = rescaled.powers;
    let ([n1, n2, third], bound) = parts_of(&Total::of_scaled(&terms), 2 * (first + second));
    lagrange(cosine, Some((Pair(n1, n2), third.abs() + bound)))
}

/// Each term of a cosine embedding loss over `rows` pairs of rows `width`
/// long laid one after another -- similar where its target is one -- or
/// for a `count` their total over it, rounded as `nearest` says: NaN for
/// the mean of none, NaN where a term is. With each pair's weight in the
/// gradient: -1 for a similar pair, 1 for a dissimilar one whose term lies
/// above zero exactly, 0 for one whose term is zero, NaN for a NaN term.
pub(crate) fn embedding_losses(
    embedding: Embedding,
    (a, b): (&[f64], &[f64]),
    targets: &[f64],
    (rows, width): (usize, usize),
    count: Option<u64>,
    nearest: Nearest,
) -> (Vec<f64>, Vec<f64>) {
    let row = |i: usize| (&a[i * width..][..width], &b[i * width..][..width]);
    let mut parts = vec![Part::Nothing; rows];
    par_out_chunks(
        &mut parts,
        (16_384 / width.max(1)).max(1),
        &|start, slots| {
            let mut scratch = Scratch::default();
            for (i, slot) in slots.iter_mut().enumerate() {
                let r = start + i;
                *slot = embedding.part(row(r), targets[r] == 1.0, &mut scratch);
            }
        },
    );
    let weights: Vec<f64> = (parts.iter().enumerate())
        .map(|(r, part)| match part {
            Part::Special => f64::NAN,
            _ if targets[r] == 1.0 => -1.0,
            Part::Carried(_) => 1.0,
            Part::Exact if embedding.active(row(r)) => 1.0,
            _ => 0.0,
        })
        .collect();
    let Some(count) = count else {
        let mut terms = vec![0.0; rows];
        par_out_chunks(
            &mut terms,
            (16_384 / width.max(1)).max(1),
            &|start, slots| {
                for (i, slot) in slots.iter_mut().enumerate() {
                    let r = start + i;
                    *slot = match parts[r] {
                        Part::Nothing => 0.0,
                        Part::Special => (nearest.narrow)(f64::NAN),
                        Part::Carried(carried) => settled(carried, 1, nearest)
                            .unwrap_or_else(|| embedding.term(row(r), targets[r] == 1.0, nearest)),
                        Part::Exact => embedding.term(row(r), targets[r] == 1.0, nearest),
                    };
                }
            },
        );
        return (terms, weights);
    };
    if count == 0 {
        return (vec![(nearest.narrow)(f64::NAN)], weights);
    }
    if parts.iter().any(|part| matches!(part, Part::Special)) {
        return (vec![(nearest.narrow)(f64::NAN)], weights);
    }
    let mut total = Carried::default();
    let mut exact = false;
    for part in &parts {
        match *part {
            Part::Carried(carried) => total = total.merge(carried),
            Part::Exact => exact = true,
            _ => {}
        }
    }
    let value = if exact {
        None
    } else {
        settled(total, count, nearest)
    };
    let value = value.unwrap_or_else(|| {
        let active: Vec<Row> = (parts.iter().enumerate())
            .filter(|(_, part)| matches!(part, Part::Carried(_) | Part::Exact))
            .map(|(r, &part)| {
                let (x, y) = row(r);
                (x, y, targets[r] == 1.0, part)
            })
            .collect();
        embedding.exact_total(&active, count, nearest)
    });
    (vec![value], weights)
}

/// Each slope of the cosine of `a` and `b` in `a` -- or in `b`, for `which`
/// one -- times `g` over `count`, into `out`, rounded as `nearest` says:
/// `F (b - (dot / |a|²) a) / (A B)` for `F = g / count`, or `F b / (A B)`
/// where `a`'s norm lies below its floor, which then does not move the
/// cosine's denominator. A zero `g` gives zeros; one that is not finite,
/// or an operand that is not, the formula's values in float64.
///
/// The carried sums' pairs settle most slopes; the sums in whole numbers,
/// formed once for the row where they leave some open, give the pairs
/// again within a rounding of their low parts, and those settle nearly all
/// the rest; a slope left past both is formed from `1 / (A B)` to more
/// limbs, times the pieces of the exact sums. An `F` past `2^±900` takes
/// every slope the last way: a pair formed from it would hold its low part
/// among the subnormals, or overflow splitting it.
pub(crate) fn cosine_row_slopes(
    (a, b): (&[f64], &[f64]),
    floor: f64,
    (g, count): (f64, u64),
    which: usize,
    nearest: Nearest,
    out: &mut [f64],
) {
    if g == 0.0 {
        return out.fill(0.0);
    }
    let finite = g.is_finite() && a.iter().chain(b).all(|v| v.is_finite());
    if !finite {
        return plain_slopes((a, b), floor, g / count as f64, which, nearest, out);
    }
    let mut slots: Vec<usize> = (0..out.len()).collect();
    let mut scratch = Scratch::default();
    let factor = Pair(g, 0.0).div::<false>(Pair(count as f64, 0.0));
    let ranged = in_range(factor.0);
    match measured(a, b, floor, &mut scratch) {
        Measured::Exactly(cosine) if cosine.is_nan() => return out.fill(f64::NAN),
        Measured::Carried(scaled) if ranged => {
            let (lost, below) = edges(a, b, floor);
            if let Some(cosine) = scaled.quotient::<false>(lost, floor, below) {
                let pairs = (&cosine, scaled.scales);
                slots = pair_slopes(pairs, (a, b), factor, which, nearest, out, &slots);
            }
        }
        _ => {}
    }
    if slots.is_empty() {
        return;
    }
    let sums = Sums::of(a, b, floor);
    if ranged && let Some(rescaled) = sums.rescaled(a, b) {
        let pairs = (&rescaled, &sums);
        slots = triple_slopes(pairs, (a, b), factor, which, nearest, out, &slots);
    }
    if !slots.is_empty() {
        exact_slot_slopes((a, b), &sums, (g, count), which, nearest, out, &slots);
    }
}

/// The slopes of [`cosine_row_slopes`] at `slots` from a cosine's pairs and
/// `factor`, `F` as a pair, the rows taken at the `scales` the pairs were,
/// each rounded where its bound settles it -- every slope zero for rows
/// exactly along one line -- and the slots the bounds leave open.
fn pair_slopes(
    (cosine, scales): (&Cosine, [(f64, f64); 2]),
    (a, b): (&[f64], &[f64]),
    factor: Pair,
    which: usize,
    nearest: Nearest,
    out: &mut [f64],
    slots: &[usize],
) -> Vec<usize> {
    // Each row was scaled by a power of two, taken as two factors in the
    // range, before the cosine's pairs were taken from it.
    let (this, other) = if which == 0 { (a, b) } else { (b, a) };
    let (this_scale, other_scale) = (scales[which], scales[1 - which]);
    let scaled = |v: f64, (first, second): (f64, f64)| v * first * second;
    let [(n1, n2, ba), (m1, m2, bb)] = cosine.lengths;
    let lengths = Pair(n1, n2).mul::<false>(Pair(m1, m2));
    let length_bound = (ba / n1 + bb / m1) * (1.0 + 2f64.powi(-40)) + 2f64.powi(-100);
    // `dot / |this|²` as a pair, and how far it may lie from the exact one.
    let multiple = (!cosine.floored[which]).then(|| {
        let (d1, d2, sd) = cosine.dot;
        let (s1, s2, ss) = cosine.squares[which];
        let q = Pair(d1, d2).div::<false>(Pair(s1, s2));
        let off = (sd + (q.0.abs() + q.1.abs()) * ss) / (s1 * (1.0 - 2f64.powi(-50)))
            * (1.0 + 2f64.powi(-40))
            + (q.0.abs() + q.1.abs()) * 2f64.powi(-100);
        (q, off)
    });
    if multiple.is_some() && parallel((this, other)).is_some() {
        // `other` is a multiple of `this`, and nothing of it lies at right
        // angles: every slope is zero.
        out.fill(0.0);
        return Vec::new();
    }
    let mut unsettled = Vec::new();
    for &k in slots {
        // The entries as the pairs took them.
        let (x, y) = (scaled(this[k], this_scale), scaled(other[k], other_scale));
        let (r, bound) = match multiple {
            None => (Pair(y, 0.0), 0.0),
            Some((q, off)) => {
                let p = q.0 * x;
                let e = error_of::<false>(q.0, x, p);
                let (h, low) = two_sum(y, -p);
                let tail = (low - e) - q.1 * x;
                let (r1, r2) = two_sum(h, tail);
                let bound =
                    x.abs() * off + (low.abs() + e.abs() + 2.0 * (q.1 * x).abs()) * 2f64.powi(-52);
                (Pair(r1, r2), bound)
            }
        };
        let size = r.0.abs() * (1.0 - 2f64.powi(-50));
        let small = |v: f64| v != 0.0 && v.abs() < 2f64.powi(-900);
        // An entry the scaling took below the normal range may have lost
        // bits: those slots are left to the sums in whole numbers.
        let lost = small(x) || small(y) || small(p_of(&multiple, x));
        if r.0 == 0.0 || bound > size * 2f64.powi(-40) || lost {
            unsettled.push(k);
            continue;
        }
        // `F r / L` times the scale `this` was taken at, which brings the
        // scaled lengths back to its own.
        let slope = factor.mul::<false>(r).div::<false>(lengths);
        let relative = (bound / size + length_bound) * (1.0 + 2f64.powi(-38)) + 2f64.powi(-98);
        let (value, rest) = two_sum(scaled(slope.0, this_scale), scaled(slope.1, this_scale));
        let ordinary =
            (2f64.powi(-960)..=2f64.powi(960)).contains(&value.abs()) && in_range(slope.0);
        match ordinary
            .then(|| (nearest.settle)(value, rest, value.abs() * relative))
            .flatten()
        {
            Some(settled) => out[k] = settled,
            None => unsettled.push(k),
        }
    }
    unsettled
}

/// The slopes of [`cosine_row_slopes`] at `slots` as `F N / (|a|² A B)`,
/// `F` as the pair `factor` and `N = b_k |a|² - dot a_k`, from the sums in
/// whole numbers: `|a|²` and the dot each taken to three floats, scaled as
/// the cosine's pairs were, each product of an entry with one of them split
/// exactly -- the third's rounded -- and `N` their total carried, within the
/// three floats' bounds.
/// Each slope is rounded where its bound settles it; the slots the bounds
/// leave open are returned. A norm the floor holds up leaves them all.
fn triple_slopes(
    (rescaled, sums): (&Rescaled, &Sums),
    (a, b): (&[f64], &[f64]),
    factor: Pair,
    which: usize,
    nearest: Nearest,
    out: &mut [f64],
    slots: &[usize],
) -> Vec<usize> {
    let cosine = &rescaled.cosine;
    if cosine.floored[which] {
        return slots.to_vec();
    }
    let (this, other) = if which == 0 { (a, b) } else { (b, a) };
    if parallel((this, other)).is_some() {
        // As in `pair_slopes`: every slope is zero.
        out.fill(0.0);
        return Vec::new();
    }
    let powers = rescaled.powers;
    let (squares, square_bound) = parts_of(&sums.squares[which], 2 * powers[which]);
    let (dot, dot_bound) = parts_of(&sums.dot, powers[0] + powers[1]);
    let (this_scale, other_scale) = (rescaled.scales[which], rescaled.scales[1 - which]);
    let scaled = |v: f64, (first, second): (f64, f64)| v * first * second;
    // `|a|² A B` as a pair, and its bound.
    let [(n1, n2, ba), (m1, m2, bb)] = cosine.lengths;
    let (s1, s2, ss) = cosine.squares[which];
    let denominator = Pair(s1, s2)
        .mul::<false>(Pair(n1, n2))
        .mul::<false>(Pair(m1, m2));
    let denominator_bound =
        (ss / s1 + ba / n1 + bb / m1) * (1.0 + 2f64.powi(-40)) + 3.0 * 2f64.powi(-100);
    let ordinary = |v: f64| (2f64.powi(-900)..=2f64.powi(900)).contains(&v.abs());
    let mut unsettled = Vec::new();
    for &k in slots {
        // The entries as the pairs took them.
        let (x, y) = (scaled(this[k], this_scale), scaled(other[k], other_scale));
        let products = [(y, squares[0]), (-x, dot[0]), (y, squares[1]), (-x, dot[1])];
        // An exact zero, or a product whose error splits off exactly.
        let clear = (products.iter()).all(|&(u, v)| u == 0.0 || v == 0.0 || ordinary(u * v));
        let [lead, other_lead, low, other_low] = products.map(|(u, v)| u * v);
        // The leading products, which cancel where the rows lie nearly
        // along one line, first and exactly, so that every merge after them
        // rounds at the size of what is left.
        let (sum, error) = two_sum(lead, other_lead);
        let mut total = exactly(sum).merge(exactly(error));
        for (&(u, v), p) in products.iter().zip([lead, other_lead, low, other_low]) {
            total = total.merge(exactly(error_of::<false>(u, v, p)));
        }
        let (third, fourth) = (y * squares[2], -x * dot[2]);
        for part in [low, other_low, third, fourth] {
            total = total.merge(exactly(part));
        }
        let slack = (total.slack
            + (third.abs() + fourth.abs()) * 2f64.powi(-52)
            + 2.0 * f64::from_bits(1)
            + y.abs() * square_bound
            + x.abs() * dot_bound)
            * (1.0 + 2f64.powi(-50));
        let (r1, r2) = two_sum(total.sum, total.error);
        let size = r1.abs() * (1.0 - 2f64.powi(-50));
        if !clear || r1 == 0.0 || slack > size * 2f64.powi(-40) {
            unsettled.push(k);
            continue;
        }
        // `F N / (|a|² A B)` times the scale `this` was taken at, as in
        // `pair_slopes`.
        let slope = factor.mul::<false>(Pair(r1, r2)).div::<false>(denominator);
        let relative = (slack / size + denominator_bound) * (1.0 + 2f64.powi(-38)) + 2f64.powi(-98);
        let (value, rest) = two_sum(scaled(slope.0, this_scale), scaled(slope.1, this_scale));
        let ordinary =
            (2f64.powi(-960)..=2f64.powi(960)).contains(&value.abs()) && in_range(slope.0);
        match ordinary
            .then(|| (nearest.settle)(value, rest, value.abs() * relative))
            .flatten()
        {
            Some(settled) => out[k] = settled,
            None => unsettled.push(k),
        }
    }
    unsettled
}

/// `q x` for the multiple of [`cosine_row_slopes`], zero without one.
fn p_of(multiple: &Option<(Pair, f64)>, x: f64) -> f64 {
    multiple.map_or(0.0, |(q, _)| q.0 * x)
}

/// [`cosine_row_slopes`] in plain float64, for a gradient or an operand that
/// is not finite: the formula's infinities and NaNs.
#[cold]
#[inline(never)]
fn plain_slopes(
    (a, b): (&[f64], &[f64]),
    floor: f64,
    factor: f64,
    which: usize,
    nearest: Nearest,
    out: &mut [f64],
) {
    let (this, other) = if which == 0 { (a, b) } else { (b, a) };
    let squares = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let (st, so) = (squares(this), squares(other));
    let dot: f64 = this.iter().zip(other).map(|(x, y)| x * y).sum();
    let (lt, lo) = (st.sqrt().max(floor), so.sqrt().max(floor));
    let moving = st.sqrt() > floor;
    for ((slot, &x), &y) in out.iter_mut().zip(this).zip(other) {
        let r = if moving { y - dot / st * x } else { y };
        *slot = (nearest.narrow)(factor * r / (lt * lo));
    }
}

/// The slopes of [`cosine_row_slopes`] at `slots`, in whole numbers: `g N
/// W` over `count`, for `N = b_k |a|² - dot a_k` and `W = 1 / (|a|² A B)`
/// -- or `N = b_k` and `W = 1 / (A B)` where the floor holds `a`'s norm up
/// or the dot is exactly zero -- `N` from the pieces of the exact sums and
/// `W` to more limbs until both ends of what a level leaves round alike;
/// past the last level the even one of the two.
#[cold]
#[inline(never)]
fn exact_slot_slopes(
    (a, b): (&[f64], &[f64]),
    sums: &Sums,
    (g, count): (f64, u64),
    which: usize,
    nearest: Nearest,
    out: &mut [f64],
    slots: &[usize],
) {
    let (this, other) = if which == 0 { (a, b) } else { (b, a) };
    let dot = pieces(&sums.dot);
    let whole = sums.floored[which] || dot.is_empty();
    let squares = if whole {
        Vec::new()
    } else {
        pieces(&sums.squares[which])
    };
    let sign = g.signum();
    let mut inverses: Vec<(usize, Wide)> = Vec::new();
    let mut inverse = |l: usize| -> Wide {
        if let Some((_, w)) = inverses.iter().find(|(level, _)| *level == l) {
            return w.clone();
        }
        let own = inverse_root(&sums.length(which), l);
        let mut w = own.times(&inverse_root(&sums.length(1 - which), l), l + 1);
        if !whole {
            // The length is the norm itself: `1 / |a|²` twice more.
            w = w.times(&own, l + 1).times(&own, l + 1);
        }
        let w = w.times(&Wide::of(g.abs()), l + 1);
        inverses.push((l, w.clone()));
        w
    };
    for &k in slots {
        // `N`, as products of three floats at powers of two.
        let numerator: Vec<([f64; 3], i32)> = if whole {
            vec![([other[k], 1.0, 1.0], 0)]
        } else {
            (squares
                .iter()
                .map(|&(piece, at)| ([other[k], piece, 1.0], at)))
            .chain(dot.iter().map(|&(piece, at)| ([-this[k], piece, 1.0], at)))
            .collect()
        };
        let exact: Vec<([f64; 4], i32)> = (numerator.iter())
            .map(|&([p, q, r], at)| ([p, q, r, 1.0], at))
            .collect();
        let direction = match order_of(Total::of_scaled(&exact)) {
            Equal => {
                out[k] = 0.0;
                continue;
            }
            Greater => 1.0,
            Less => -1.0,
        };
        let (mut low, mut high) = (0.0, 0.0);
        let mut done = false;
        for &l in &LIMBS {
            let w = inverse(l);
            let reach = 64 * (l as i64 - 1) - 8;
            let mut common = Vec::new();
            for (part, place) in w.parts(sign, 0) {
                common.extend(
                    (numerator.iter()).map(|&([p, q, r], at)| ([part, p, q, r], place + at)),
                );
            }
            let mut errors = Vec::new();
            for (part, place) in w.parts(direction * sign, -reach) {
                errors.extend(
                    (numerator.iter()).map(|&([p, q, r], at)| ([part, p, q, r], place + at)),
                );
            }
            [low, high] = [-1.0, 1.0].map(|side| {
                let mut end = common.clone();
                end.extend(
                    errors
                        .iter()
                        .map(|&([w, p, q, r], place)| ([w * side, p, q, r], place)),
                );
                (nearest.exact)(Total::of_scaled(&end), count)
            });
            if low.to_bits() == high.to_bits() {
                out[k] = low;
                done = true;
                break;
            }
        }
        if !done {
            out[k] = even(low.min(high), low.max(high), nearest.plain);
        }
    }
}
