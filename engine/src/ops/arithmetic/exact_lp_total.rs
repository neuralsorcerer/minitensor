// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Totals over the p-norms of slices in whole numbers, each rounded once,
//! where a pair of floats does not say which value is nearest.
//!
//! A norm, an entry over one, a slope, and a sum of slopes over rows are each
//! `(Σ exact + Σ c e^-(a f + b u)) / divisor`: `f = log(m / |x|)` an entry's
//! fall from the largest magnitude `m` of its slice, `u = log(N / m)`, and
//! the rest exact. Each is taken to more limbs until the ends of what it may
//! lack round alike.
//!
//! A total on a halfway point never does, and one that is on it but for what
//! no level sees does not either: beside a one, an entry of `10^-300` leaves
//! the norm of order ten above it by a part in `10^3001`, and with it a sum
//! of two slopes that is halfway between two floats without it to one side of
//! that point. There the part of the total that is known is set against the
//! point exactly, or at the last level taken to lie on it, and the sign of
//! all it lacks tells the side ([`Powers::side`]).

use super::form::{NormAs, Piece, Pieces, halfway, power_of, product, size, total};
use super::levels::{Put, settled_ratio_or};
use super::lp_whole::{BASE, LOST, MARGIN, Whole, near};
use super::nearest::{Nearest, Quotient, midpoint};
use super::wide::{LIMBS, Wide, exp_neg, exp_up, expm1_series, log1p_wide_any, reciprocal};
use super::{Products, Total, two_sum};
use crate::ops::arithmetic::extended::{LN_2, LOG2_E, Pair};
use std::cmp::Ordering;

/// How far a term may fall, or rise, and still be written out in a total:
/// `e^(2^20)` takes some 190 kilobytes.
const WRITTEN: f64 = (1u64 << 20) as f64;

/// What lies `e^-SEEN` below the largest term of a total or closer moves the
/// total by more than the last level's ends lie apart, 2^-4064 of each term.
const SEEN: f64 = 2800.0;
const _: () = assert!(SEEN * LOG2_E.0 < 64.0 * LIMBS[LIMBS.len() - 1] as f64 - 96.0);

/// Two to minus this times what a level's ends lie apart for each term: more
/// than the entries that `u` leaves out move a term by, `e^-LOST` of it each,
/// at every level and for any number of them.
const LEFT: i32 = 190;
const _: () = {
    let last = 64 * LIMBS[LIMBS.len() - 1] as i32 - 96;
    assert!(LOST * LOG2_E.0 > (last + LEFT + 40) as f64);
};

/// No multiple of a fall or of `u`, and one of it.
pub(super) const NONE: Pair = Pair(0.0, 0.0);
pub(super) const ONCE: Pair = Pair(1.0, 0.0);

/// A divisor of one.
pub(super) const UNIT: ([f64; 4], i32) = ([1.0; 4], 0);

/// An exponent `down - up`, neither half negative.
struct Exponent {
    down: Wide,
    up: Wide,
}

impl Exponent {
    fn zero() -> Self {
        let [down, up] = [0.0, 0.0].map(Wide::of);
        Self { down, up }
    }

    /// With `factor` times `value` added.
    fn with(mut self, factor: Pair, value: &Wide, l: usize) -> Self {
        let (half, factor) = if factor.0 < 0.0 {
            (&mut self.up, factor.neg())
        } else {
            (&mut self.down, factor)
        };
        *half = half.plus(&value.times(&Wide::pair(factor, 0, l), l), false, l);
        self
    }

    fn less(&self, other: &Self, l: usize) -> Self {
        Self {
            down: self.down.plus(&other.up, false, l),
            up: self.up.plus(&other.down, false, l),
        }
    }

    /// Its size, and whether it is below zero.
    fn parts(&self, l: usize) -> (Wide, bool) {
        self.down.apart(&self.up, l)
    }

    /// The float64 near it.
    fn float(&self, l: usize) -> f64 {
        let (y, below) = self.parts(l);
        if below { -near(&y) } else { near(&y) }
    }

    /// `e^-(down - up)`.
    fn power(&self, l: usize) -> Wide {
        let (y, below) = self.parts(l);
        let power = if below { exp_up } else { exp_neg };
        power(&y, l)
    }
}

/// `e^v - 1` for a `v` of any size to be written out, as close relative to
/// itself as `v` is.
fn grown(v: &Wide, l: usize) -> Wide {
    if v.top() <= 0 {
        expm1_series(v, l)
    } else {
        exp_up(v, l).plus(&Wide::of(1.0), true, l)
    }
}

/// `log |c|` for a sum in pieces, from the topmost one, which is at least
/// half of it.
fn log_size(c: &[Piece]) -> f64 {
    c.last().map_or(f64::NEG_INFINITY, |&(piece, at)| {
        piece.abs().ln() + f64::from(at) * LN_2.0
    })
}

/// The sign of a total, for [`settled_ratio_or`] to settle.
fn signum(total: Total, _: Total) -> f64 {
    f64::from(total.order() as i8)
}

/// A term `c e^-(a f + b u)` of a total over the norm of `whole`: `f` the
/// fall of the entry at `k`, and `by` the exact `a` and `b`.
pub(super) struct Power<'a> {
    whole: &'a Whole<'a>,
    k: usize,
    by: (Pair, Pair),
    /// The sum of what each row has of the term: nothing, where they cancel.
    c: Pieces,
    /// The rows whose terms are one but for what the entries that `u` leaves
    /// out move each by, and the `c` of each.
    rows: Vec<(&'a Whole<'a>, Pieces)>,
}

impl<'a> Power<'a> {
    pub(super) fn new(whole: &'a Whole<'a>, k: usize, by: (Pair, Pair), c: Pieces) -> Self {
        let rows = vec![(whole, c.clone())];
        Self {
            whole,
            k,
            by,
            c,
            rows,
        }
    }

    /// `(|x_k| / N)^(p - 1)` times the sum of the factors of `rows`, each
    /// beside its row and the entry's place `k` there: rows whose powers are
    /// one but for what the entries that `u` leaves out move each by.
    pub(super) fn slope(rows: Vec<(&'a Whole<'a>, usize, Pieces)>) -> Self {
        let (whole, k, _) = rows[0];
        let (high, low) = two_sum(whole.p, -1.0);
        let less = Pair(high, low);
        let all: Pieces = (rows.iter())
            .flat_map(|(.., c)| c.iter().copied())
            .collect();
        Self {
            whole,
            k,
            by: (less, less),
            c: total(&all).pieces(),
            rows: rows.into_iter().map(|(whole, _, c)| (whole, c)).collect(),
        }
    }

    fn exponent(&self, l: usize) -> Exponent {
        let (a, b) = self.by;
        let still = Exponent::zero();
        let fallen = if a.0 == 0.0 {
            still
        } else {
            still.with(a, &self.whole.fall(self.k, l), l)
        };
        fallen.with(b, &self.whole.rise(l), l)
    }

    /// Whether `a f` is zero, so that the term is `c` but for what `u` moves
    /// it by.
    fn level(&self) -> bool {
        self.by.0.0 == 0.0 || self.whole.x.level(self.k, self.whole.top)
    }
}

/// How much of a term the known part of a total holds.
enum Held {
    /// Nothing of it.
    Nothing,
    /// Its `c`.
    Factor,
    /// All but the parts its entries make whose `fall` is past this.
    Down(f64),
}

/// A part of a total that the known one lacks: a `c e^-y / p` of its own, `p`
/// the norms' order.
#[derive(Clone, Copy)]
struct Part {
    /// Which term it is of.
    term: usize,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    /// The term itself.
    Term,
    /// What `u` moves a term by that is its `c` without: `c (e^-(b u) - 1)`.
    Moved,
    /// What the entry at a place of one of the term's rows, left out of `u`,
    /// moves that row's by: `-c b / p` times the term's power and `e^-(p (f +
    /// u))` for its own fall. It adds a `p`th of that to `u`, too little for
    /// the square to count.
    Entry { row: usize, place: usize },
}

/// Parts of a total, each with its `y - log |c|` as near as a float64 has it:
/// how far it lies below one.
type Lacking = Vec<(f64, Part)>;

/// A total `(Σ exact + Σ terms) / divisor` over norms of one order, the
/// divisor above zero.
pub(super) struct Powers<'a> {
    pub(super) exact: Vec<([f64; 4], i32)>,
    pub(super) terms: Vec<Power<'a>>,
    pub(super) divisor: Vec<([f64; 4], i32)>,
}

/// From two values the ends of a level round to, the point between them in
/// pieces, and the values below it, on it and above it; none where they have
/// others between them.
type Between<'a> = dyn Fn(f64, f64) -> Option<(Pieces, [f64; 3])> + 'a;

impl<'a> Powers<'a> {
    /// `c / N` over `divisor / m`, `N` the norm of `whole` and `m` its
    /// largest magnitude: `c e^-u / divisor`.
    pub(super) fn over(whole: &'a Whole<'a>, c: Pieces, divisor: Vec<([f64; 4], i32)>) -> Self {
        Self {
            exact: Vec::new(),
            terms: vec![Power::new(whole, whole.top, (NONE, ONCE), c)],
            divisor,
        }
    }

    /// The total as `round` rounds it. `decide` may tell by other means which
    /// of the two values that a level's ends round to it takes.
    pub(super) fn rounded(&self, round: Quotient, decide: &dyn Fn(f64, f64) -> Option<f64>) -> f64 {
        let between = |low, high| {
            let (ends, even) = midpoint((low, high), round)?;
            Some((ends.to_vec(), [low, even, high]))
        };
        self.settled(round, &between, decide)
    }

    /// The total's sign.
    pub(super) fn sign(&self) -> Ordering {
        let between = |_, _| Some((Vec::new(), [-1.0, 0.0, 1.0]));
        let sign = self.settled(signum, &between, &|_, _| None);
        sign.total_cmp(&0.0)
    }

    /// The total as `round` gives it: at each level from its terms' powers;
    /// between two values that `between` parts, as `decide` tells, or by the
    /// side of the point between them that it lies on -- told by what the
    /// terms' exact factors lack of it where they meet the point, and at the
    /// last level by what no level sees.
    ///
    /// A term that cannot be written out leaves of the total an infinity, or
    /// where none can the exact part and the side of it that it lies on.
    fn settled(
        &self,
        round: Quotient,
        between: &Between<'_>,
        decide: &dyn Fn(f64, f64) -> Option<f64>,
    ) -> f64 {
        let exponents: Vec<_> = (self.terms.iter())
            .map(|term| term.exponent(BASE).float(BASE))
            .collect();
        let there = || {
            self.terms
                .iter()
                .zip(&exponents)
                .filter(|(term, _)| !term.c.is_empty())
        };
        let risen = there().any(|(_, &y)| y < -WRITTEN);
        if risen || there().all(|(_, &y)| y > WRITTEN) {
            let sign = f64::from(self.side(&exponents, &|_| Held::Nothing) as i8);
            if risen && sign != 0.0 {
                return f64::INFINITY * sign;
            }
            // Moved by less than any value's last bit.
            let mut total = self.exact.clone();
            let moved = |&([a, b, c, d], at): &([f64; 4], i32)| ([sign * a, b, c, d], at - 2200);
            total.extend(self.divisor.iter().map(moved));
            return round(Total::of_scaled(&total), Total::of_scaled(&self.divisor));
        }
        let wides = |l: usize, put: &mut Put<'_>| {
            let l = l + MARGIN;
            let written = |(_, y): &(&Power<'_>, &f64)| **y <= WRITTEN;
            for (term, _) in self.terms.iter().zip(&exponents).filter(written) {
                let mut sizes = size(&term.c);
                if term.rows.len() > 1 {
                    // Rows whose factors cancel leave what the entries that
                    // `u` leaves out move each by, beside which `c` may be
                    // little or nothing.
                    for (_, c) in &term.rows {
                        sizes.extend(size(c).into_iter().map(|(piece, at)| (piece, at - LEFT)));
                    }
                }
                put(&term.exponent(l).power(l), &term.c, &sizes);
            }
        };
        let settle = |(low, high): (f64, f64), last: bool| {
            if let Some(value) = decide(low, high) {
                return Some(value);
            }
            let (point, values) = between(low, high)?;
            let side = if self.meets(&point) {
                let held = |term: usize| match self.terms[term].level() {
                    true => Held::Factor,
                    false => Held::Nothing,
                };
                self.side(&exponents, &held)
            } else if last {
                let own = |term: usize| self.part(term, Kind::Term, exponents[term]).0;
                let least = (0..exponents.len()).map(own).fold(f64::INFINITY, f64::min);
                let held = |term: usize| match own(term) <= least + SEEN {
                    true => Held::Down(least + SEEN),
                    false => Held::Nothing,
                };
                self.side(&exponents, &held)
            } else {
                return None;
            };
            Some(values[(side as i8 + 1) as usize])
        };
        let none: (&Products, &Products) = (&[], &[]);
        settled_ratio_or(&self.exact, none, &wides, &self.divisor, round, &settle)
    }

    /// Whether the exact part and the factors `c` of the terms that are those
    /// but for what `u` moves them by come to `point` times the divisor.
    fn meets(&self, point: &[Piece]) -> bool {
        let of = |sign: f64, list: Pieces| {
            (list.into_iter()).map(move |(piece, at)| ([sign * piece, 1.0, 1.0, 1.0], at))
        };
        let mut terms = self.exact.clone();
        for term in self.terms.iter().filter(|term| term.level()) {
            terms.extend(of(1.0, term.c.clone()));
        }
        let divisor = Total::of_scaled(&self.divisor).pieces();
        terms.extend(of(-1.0, product(point, &divisor)));
        Total::of_scaled(&terms).order() == Ordering::Equal
    }

    /// A term's part of `kind`, with how far it lies below one for its `y`.
    fn part(&self, term: usize, kind: Kind, y: f64) -> (f64, Part) {
        let part = Part { term, kind };
        (y - log_size(&self.factor(&part)), part)
    }

    /// The parts that the entries of a term with an exponent of `y` make, of
    /// those that `wanted` keeps by an entry's `p f` and its part's own fall.
    fn entries(&self, term: usize, y: f64, wanted: &dyn Fn(f64, f64) -> bool) -> Lacking {
        let power = &self.terms[term];
        let y = y + power.whole.p * near(&power.whole.rise(BASE));
        let mut parts = Lacking::new();
        for (row, (whole, _)) in power.rows.iter().enumerate() {
            let (from, _) = self.part(term, Kind::Entry { row, place: 0 }, y);
            parts.extend(
                (whole.scaled_falls().iter().enumerate())
                    .filter(|&(_, &fall)| wanted(fall, from + fall))
                    .map(|(place, &fall)| {
                        let kind = Kind::Entry { row, place };
                        (from + fall, Part { term, kind })
                    }),
            );
        }
        parts
    }

    /// A part's `y`.
    fn exponent(&self, part: &Part, l: usize) -> Exponent {
        let term = &self.terms[part.term];
        let whole = term.whole;
        match part.kind {
            Kind::Term => term.exponent(l),
            Kind::Moved => {
                // For `E = e^|b u| - 1`: `1 - e^-|b u|` is `1 / (1 + 1 / E)`,
                // and `E` that times `e^|b u|`.
                let moved = Exponent::zero().with(term.by.1, &whole.rise(l), l);
                let (v, _) = moved.parts(l);
                Exponent {
                    down: log1p_wide_any(&reciprocal(&grown(&v, l), l), l),
                    up: moved.up,
                }
            }
            Kind::Entry { row, place } => {
                let fall = term.rows[row].0.fall(place, l);
                let below = fall.plus(&whole.rise(l), false, l);
                term.exponent(l).with(Pair(whole.p, 0.0), &below, l)
            }
        }
    }

    /// A part's `c`, times the norms' order.
    fn factor(&self, part: &Part) -> Pieces {
        let term = &self.terms[part.term];
        let (p, b) = (term.whole.p, term.by.1);
        match part.kind {
            Kind::Term => product(&[(p, 0)], &term.c),
            Kind::Moved => product(&[(-p.copysign(b.0), 0)], &term.c),
            Kind::Entry { row, .. } => product(&[(-b.0, 0), (-b.1, 0)], &term.rows[row].1),
        }
    }

    /// The sign of all that the known part of the total, which holds what
    /// `held` tells of each term, lacks of it.
    ///
    /// It is a sum of powers of `e`, each further below the largest than a
    /// float64's range holds, so that they are compared by their exponents:
    /// those the largest outweighs in every level are left out, and where all
    /// that are near it are of one sign it is theirs. Those of both signs are
    /// added over the one that falls least; and where no level parts that sum
    /// from zero they cancel, as the entries two rows share do, and what lies
    /// below them tells -- each term's own entries among it.
    fn side(&self, exponents: &[f64], held: &dyn Fn(usize) -> Held) -> Ordering {
        let lost = |fall: f64, _: f64| fall > LOST;
        let mut left = Lacking::new();
        for (term, (power, &y)) in self.terms.iter().zip(exponents).enumerate() {
            let falls = power.whole.scaled_falls();
            match held(term) {
                _ if power.c.is_empty() => left.extend(self.entries(term, y, &lost)),
                Held::Nothing => left.push(self.part(term, Kind::Term, y)),
                Held::Factor if falls.iter().any(|&fall| fall <= LOST) => {
                    let kind = Kind::Moved;
                    let y = self.exponent(&Part { term, kind }, BASE).float(BASE);
                    left.push(self.part(term, kind, y));
                }
                Held::Factor => left.extend(self.entries(term, y, &lost)),
                Held::Down(least) => {
                    left.extend(self.entries(term, y, &|_, fall| fall > least));
                }
            }
        }
        while !left.is_empty() {
            let lead = left.iter().map(|part| part.0).fold(f64::INFINITY, f64::min);
            let reach = lead + SEEN + lead.abs() * 2f64.powi(-48);
            let leading = |part: &(f64, Part)| part.0 <= reach || lead.is_infinite();
            let (near, mut far): (Lacking, Lacking) = left.into_iter().partition(leading);
            let factors: Vec<_> = near.iter().map(|(_, part)| self.factor(part)).collect();
            let below = |c: &Pieces| c[0].0 < 0.0;
            if factors.iter().all(|c| below(c) == below(&factors[0])) {
                return if below(&factors[0]) {
                    Ordering::Less
                } else {
                    Ordering::Greater
                };
            }
            // Exponents past float64's range fill limbs of their own.
            let filled = (near.iter().map(|(_, part)| self.exponent(part, BASE)))
                .map(|y| y.down.top().max(y.up.top()).max(0) as usize / 64 + 1)
                .max()
                .unwrap_or(1);
            // Over the first of them the others could rise past what an
            // exponential holds.
            let least = (1..near.len()).fold(0, |least, index| {
                let l = BASE + filled;
                let [this, other] = [index, least].map(|part| self.exponent(&near[part].1, l));
                if this.less(&other, l).parts(l).1 {
                    index
                } else {
                    least
                }
            });
            let from_least = |l: usize, use_it: &mut dyn FnMut(usize, &Exponent)| {
                let least = self.exponent(&near[least].1, l);
                for (index, (_, part)) in near.iter().enumerate() {
                    use_it(index, &self.exponent(part, l).less(&least, l));
                }
            };
            let mut sized = Vec::with_capacity(near.len());
            from_least(BASE + filled, &mut |index, y| {
                sized.push(y.float(BASE + filled) - log_size(&factors[index]));
            });
            let least = sized.iter().copied().fold(f64::INFINITY, f64::min);
            let seen = |index: usize| sized[index] <= least + SEEN;
            let wides = |l: usize, put: &mut Put<'_>| {
                let l = l + MARGIN + filled;
                from_least(l, &mut |index, y| {
                    if seen(index) {
                        put(&y.power(l), &factors[index], &size(&factors[index]));
                    }
                });
            };
            let undecided = |_: (f64, f64), last: bool| last.then_some(0.0);
            let sign = settled_ratio_or(&[], (&[], &[]), &wides, &[UNIT], signum, &undecided);
            if sign != 0.0 {
                return sign.total_cmp(&0.0);
            }
            for (index, (fall, part)) in near.iter().enumerate() {
                match part.kind {
                    _ if !seen(index) => far.push((*fall, *part)),
                    Kind::Entry { .. } => {}
                    _ => far.extend(self.entries(part.term, exponents[part.term], &lost)),
                }
            }
            left = far;
        }
        Ordering::Equal
    }
}

/// The value `round` takes a slice's p-norm `N = m e^u` to, in whole numbers,
/// for a norm that is not its largest magnitude `m` alone; one on a halfway
/// point, or a float, told by the slice's `Form` where it has one.
#[cold]
#[inline(never)]
pub(super) fn exact_norm(whole: &Whole<'_>, round: Quotient) -> f64 {
    let m = whole.x.pieces(whole.top);
    let term = Power::new(whole, whole.top, (NONE, ONCE.neg()), m);
    let norm = Powers {
        exact: Vec::new(),
        terms: vec![term],
        divisor: vec![UNIT],
    };
    let one: [Piece; 1] = [(1.0, 0)];
    let decide = |low, high| {
        let form = whole.form()?;
        halfway(form, (&one, &one), NormAs::Factor, round, (low, high))
    };
    norm.rounded(round, &decide)
}

/// The value nearest `Σ exact + Σ terms`, each term a [`Power::slope`]: a
/// row's slope at an entry, where there is one term of one row and nothing
/// beside it. That on a halfway point is told by the row's `Form` where it
/// has one.
#[cold]
#[inline(never)]
pub(super) fn exact_slope(exact: &[f64], terms: Vec<Power<'_>>, nearest: Nearest) -> f64 {
    let slope = Powers {
        exact: (exact.iter())
            .map(|&value| ([value, 1.0, 1.0, 1.0], 0))
            .collect(),
        terms,
        divisor: vec![UNIT],
    };
    let decide = |low, high| {
        let ([term], []) = (&slope.terms[..], exact) else {
            return None;
        };
        let [(whole, c)] = &term.rows[..] else {
            return None;
        };
        // `(|x_k| / N)^(p - 1) = t_k^M N / (|x_k| T)`.
        let form = whole.form()?;
        let rise = product(c, &power_of(&form.roots[term.k], form.order));
        let below = product(&form.sum, &whole.x.pieces(term.k));
        let round = nearest.quotient;
        halfway(form, (&rise, &below), NormAs::Factor, round, (low, high))
    };
    slope.rounded(nearest.quotient, &decide)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::entries::Entries;
    use crate::ops::arithmetic::exact_sum::lp_whole::Among;

    const UP: f64 = 1.0 + f64::EPSILON;
    const HALF: f64 = f64::EPSILON / 2.0;

    /// `Σ g (|x_0| / N)^(p - 1)` over rows whose first entry is the largest,
    /// those that are one but for entries no level sees as one term.
    fn slope_at_top(rows: &[(&[f64], f64)], p: f64) -> f64 {
        let whole = |row| Whole::new(Entries::of(row), p, 0);
        let wholes: Vec<_> = rows.iter().map(|&(row, _)| whole(row)).collect();
        let mut sets: Vec<Vec<(&Whole<'_>, usize, Pieces)>> = Vec::new();
        for (whole, &(_, g)) in wholes.iter().zip(rows) {
            let row = (whole, 0, vec![(g, 0)]);
            let one = |set: &&mut Vec<(&Whole<'_>, usize, Pieces)>| {
                set[0].0.order(whole, Among::Seen) == Some(Ordering::Equal)
            };
            match sets.iter_mut().find(one) {
                Some(set) => set.push(row),
                None => sets.push(vec![row]),
            }
        }
        let terms = sets.into_iter().map(Power::slope).collect();
        exact_slope(&[], terms, Nearest::of::<f64>())
    }

    fn assert_same(got: f64, want: f64, what: &str) {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{what}: {got:e} for {want:e}"
        );
    }

    /// Two gradients that meet the halfway point between two floats, and
    /// entries that move a slope off its own by `e^(-p f)` of it: within what
    /// the last level parts, past it, and past what any exponential holds.
    #[test]
    fn an_entry_too_small_to_see_takes_a_sum_off_a_halfway_point() {
        let cases = [(3.0, 1000), (7.3, 700), (40.0, 200), (1000.5, 60), (1e9, 1)];
        for (p, e) in cases {
            let row: &[f64] = &[1.0, 2f64.powi(-e)];
            let alone: &[f64] = &[1.0, 0.0];
            for sign in [1.0, -1.0] {
                let sum = |first, second, up| {
                    slope_at_top(&[(first, sign * UP), (second, sign * up)], p) * sign
                };
                let what = format!("order {p}, 2^-{e}, {sign}");
                // On the point, and to the even float.
                assert_same(sum(alone, alone, HALF), UP.next_up(), &what);
                assert_same(sum(alone, alone, -HALF), 1.0, &what);
                // The first below its gradient; the second closer to nothing.
                assert_same(sum(row, alone, HALF), UP, &what);
                assert_same(sum(alone, row, HALF), UP, &what);
                assert_same(sum(row, alone, -HALF), 1.0, &what);
                assert_same(sum(alone, row, -HALF), UP, &what);
            }
        }
    }

    /// Of two entries that move a sum of slopes either way, the one that
    /// moves it further tells: `(1 + 2^-52) t^p` against `2^-53 s^p`.
    #[test]
    fn the_larger_of_what_is_left_out_tells() {
        for p in [7.25, 64.0, 1000.0] {
            for (apart, want) in [(0.98, 1.0), (1.02, UP)] {
                let t = if p < 10.0 { 2f64.powi(-900) } else { 0.125 };
                let s = t * f64::exp2(53.0 * apart / p);
                let rows: [(&[f64], f64); 2] = [(&[1.0, t], UP), (&[1.0, s], -HALF)];
                assert_same(slope_at_top(&rows, p), want, &format!("order {p}, {apart}"));
            }
        }
    }

    /// Slopes that cancel but for their rows' entries: a zero of the sign of
    /// what is left, whatever level it lies at, and `+0` where that is
    /// nothing.
    #[test]
    fn what_cancels_leaves_a_zero_of_its_own_sign() {
        let shares: [&[f64]; 2] = [&[0.0], &[0.0, 0.999]];
        for (p, e, shares) in [
            (2.5, 1000, shares[0]),
            (40.0, 200, shares[1]),
            (3000.0, 30, shares[1]),
        ] {
            let [near, far] = [e, e + 1].map(|e| 2f64.powi(-e));
            // Entries of their own, beside one that both rows have and every
            // level sees.
            for &shared in shares {
                let (a, b): (&[f64], &[f64]) = (&[1.0, shared, near], &[1.0, shared, far]);
                let what = format!("order {p}, 2^-{e} beside {shared}");
                assert_same(slope_at_top(&[(a, 1.0), (b, -1.0)], p), -0.0, &what);
                assert_same(slope_at_top(&[(b, 1.0), (a, -1.0)], p), 0.0, &what);
                assert_same(slope_at_top(&[(a, -1.0), (a, 1.0)], p), 0.0, &what);
            }
        }
    }

    /// A largest magnitude halfway between two floats, `1 + 2^-53`, as the
    /// difference of two is: its norm the even one alone, and the other
    /// beside an entry however small, by its form and without one.
    #[test]
    fn a_norm_lies_past_its_largest_magnitude() {
        for p in [3.0, 16.0, 17.0, 40.0, 1000.25] {
            for e in [2, 100, 1000] {
                let (a, b) = ([1.0, 2f64.powi(-e)], [-HALF, 0.0]);
                let whole = Whole::new(Entries::between(&a, &b, 0.0), p, 0);
                let norm = exact_norm(&whole, Nearest::of::<f64>().quotient);
                let what = format!("order {p}, 2^-{e}");
                assert!(norm >= UP, "{what}: {norm:e}");
                if e > 2 {
                    assert_same(norm, UP, &what);
                }
            }
        }
    }

    /// A norm less a cap at its largest magnitude: above it by whatever
    /// little the other entry adds; and against caps either side of it.
    #[test]
    fn a_norm_stands_above_a_cap_it_passes_by_less_than_any_level_sees() {
        for (p, e) in [(3.0, 1), (5.5, 1000), (20.0, 300), (1e5, 3)] {
            let x = [3.0, 2f64.powi(-e)];
            let whole = Whole::new(Entries::of(&x), p, 0);
            let against = |cap: f64| {
                let mut gap = Powers::over(&whole, vec![(-cap, 0)], vec![UNIT]);
                gap.exact.push(([3.0, 1.0, 1.0, 1.0], 0));
                gap.sign()
            };
            assert_eq!(against(3.0), Ordering::Greater, "order {p}");
            assert_eq!(against(3f64.next_down()), Ordering::Greater, "order {p}");
            assert_eq!(against(4.0), Ordering::Less, "order {p}");
        }
    }

    /// Of two terms whose exponents no float64 holds the one that falls less
    /// tells, whichever stands first, and two that fall alike what is left of
    /// their factors.
    #[test]
    fn the_least_of_falls_past_every_range_tells() {
        let nearest = Nearest::of::<f64>();
        for p in [1e20, 1e35, 1e100, 1e300, 1e308, f64::MAX] {
            let rows = [&[1.0, 0.5], &[1.0, 0.25], &[2.0, 1.0]].map(|x: &[f64; 2]| x.as_slice());
            let wholes = rows.map(|x| Whole::new(Entries::of(x), p, 0));
            let sum = |of: &[(usize, f64)]| {
                let terms = (of.iter())
                    .map(|&(row, g)| Power::slope(vec![(&wholes[row], 1, vec![(g, 0)])]))
                    .collect();
                exact_slope(&[], terms, nearest)
            };
            for sign in [1.0, -1.0] {
                let what = format!("order {p:e}, {sign}");
                // `2^-(p - 1)` against `4^-(p - 1)`, in either order.
                assert_same(sum(&[(0, sign), (1, -sign)]), 0.0 * sign, &what);
                assert_same(sum(&[(1, -sign), (0, sign)]), 0.0 * sign, &what);
                assert_same(
                    sum(&[(1, -1e300 * sign), (0, 1e-300 * sign)]),
                    0.0 * sign,
                    &what,
                );
                // The same power twice, one row twice the other.
                assert_same(sum(&[(0, sign), (2, -2.0 * sign)]), -0.0 * sign, &what);
                assert_same(sum(&[(1, sign), (0, sign), (2, -sign)]), 0.0 * sign, &what);
                assert_same(sum(&[(0, sign), (2, -sign)]), 0.0, &what);
            }
        }
    }

    /// Exponents past what is written out leave the rest, a zero of its sign,
    /// or an infinity of it.
    #[test]
    fn slopes_past_every_range_keep_their_sign() {
        let whole = |x| Whole::new(Entries::of(x), 1e18, 0);
        let far = whole(&[1.0, 0.5]);
        let nearest = Nearest::of::<f64>();
        let beside = |exact: &[f64], whole: &Whole<'_>, k: usize, g: f64| {
            exact_slope(
                exact,
                vec![Power::slope(vec![(whole, k, vec![(g, 0)])])],
                nearest,
            )
        };
        for sign in [1.0, -1.0] {
            assert_same(beside(&[], &far, 1, sign), 0.0 * sign, "a vanished slope");
            // Halfway between two floats but for it.
            let past = beside(&[1.0, HALF], &far, 1, sign);
            assert_same(past, if sign > 0.0 { UP } else { 1.0 }, "beside it");
        }
        // An order near zero: `N = m 2^(1 / p)` for a level pair.
        let low = Whole::new(Entries::of(&[1.0, 1.0]), 1e-9, 0);
        assert_eq!(exact_norm(&low, nearest.quotient), f64::INFINITY);
        for sign in [1.0, -1.0] {
            assert_eq!(beside(&[1.0], &low, 0, sign), f64::INFINITY * sign);
        }
    }
}
