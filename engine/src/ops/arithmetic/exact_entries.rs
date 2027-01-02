// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The entries a norm is taken over, exactly: a slice of numbers, or the
//! differences `a - b + shift` of two rows, whose norm is their distance.
//!
//! A difference in float64 is rounded before the norm sees it. Here an entry
//! is the pair of floats a two-sum makes of it, exact where there is no
//! shift and within 2^-103 of itself where there is one, and beside that the
//! few floats it is the exact sum of. The pair is what the norms are formed
//! from; the floats settle what it cannot -- which of two entries is the
//! larger, whether one is a float, and which float one is nearest.
//!
//! The numbers are floats, or integers past 2^53, each of them the sum of two
//! ([`Reals`]).

use super::nearest::Nearest;
use super::{Total, expansion_sign, two_difference, two_sum};
use crate::ops::arithmetic::extended::Pair;
use crate::ops::norm_order::Extreme;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::ops::Range;

/// Two magnitudes further apart than this, relative to themselves, stand as
/// their pairs' high parts do: each lies within 2^-52 of its own.
const NEAR: f64 = f64::from_bits((1023 - 50) << 52);

/// From this many entries on, the floats are looked over a block at a time
/// for those that may be the extreme; of fewer, each is set against the best
/// before it.
const SHORT: usize = 12;

/// How many entries a block is, and how many are taken side by side.
const BLOCK: usize = 64;
const LANES: usize = 8;

/// Whether each of `sizes` clearly falls short of `top`, below it where
/// `along` is one and above it where it is minus one; not where one is NaN.
fn fall_short(sizes: &[f64], top: f64, along: f64) -> bool {
    let band = top * NEAR;
    (sizes.iter()).fold(true, |short, v| short & (along * (top - v) > band))
}

/// The largest of `sizes` where `along` is one, and the least where it is
/// minus one, any NaN passed over.
fn extreme_of(sizes: &[f64], along: f64) -> f64 {
    let raise = |top: &mut f64, v: f64| *top = if v > *top { v } else { *top };
    let mut tops = [f64::NEG_INFINITY; LANES];
    let (rows, rest) = sizes.as_chunks::<LANES>();
    for row in rows.iter().map(|row| &row[..]).chain([rest]) {
        for (top, &v) in tops.iter_mut().zip(row) {
            raise(top, along * v);
        }
    }
    let [mut top, others @ ..] = tops;
    others.iter().for_each(|&v| raise(&mut top, v));
    along * top
}

/// The exact `a - b + shift` as a pair within 2^-103 of itself, exact where
/// `shift` is zero, its high part zero only where it is, and of its sign. A
/// value past float64's range is an infinity of its sign, and an operand
/// that is not finite makes what the float sum makes of it; the low part
/// beside either means nothing.
#[inline(always)]
pub(super) fn difference(a: f64, b: f64, shift: f64) -> (f64, f64) {
    let (high, low) = two_difference(a, b);
    if shift == 0.0 {
        return (high, low);
    }
    // Where `high + shift` cancels it is exact and `low` is all that is
    // left beside it; where it does not, `low` is under `2^-52` of the sum,
    // and adding it to the sum's error rounds by under `2^-104` of it.
    let (sum, error) = two_sum(high, shift);
    let (value, rest) = two_sum(sum, error + low);
    if value.is_finite() {
        (value, rest)
    } else {
        past_range(&[a, -b, shift])
    }
}

/// [`difference`] of the exact sum of `parts`, where a step towards it
/// passes float64's range, as `a - b` can though the shift brings the sum
/// back: the float nearest the sum, and what that leaves of it.
#[cold]
#[inline(never)]
fn past_range(parts: &[f64]) -> (f64, f64) {
    let nearest = |less: f64| {
        let values = parts.iter().copied().chain([-less]);
        Total::of_wide(values).map_or_else(|special| special, |total| total.rounded())
    };
    let high: f64 = nearest(0.0);
    let low = if high.is_finite() { nearest(high) } else { 0.0 };
    (high, low)
}

/// The exact sign of `x - y + shift`, a float: one, minus one or zero, and
/// NaN where the difference is.
pub(super) fn sign_of(x: f64, y: f64, shift: f64) -> f64 {
    sign(difference(x, y, shift).0)
}

/// The sign of `v` as a float: one, minus one, zero, or NaN.
pub(super) fn sign(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v.signum() }
}

/// Floats of either dtype, for a kernel that reads them in float64 and is built
/// once for both.
#[derive(Clone, Copy)]
pub(crate) enum Floats<'a> {
    Narrow(&'a [f32]),
    Wide(&'a [f64]),
}

impl<'a> Floats<'a> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Narrow(values) => values.len(),
            Self::Wide(values) => values.len(),
        }
    }

    #[inline(always)]
    pub(crate) fn at(self, place: usize) -> f64 {
        match self {
            Self::Narrow(values) => f64::from(values[place]),
            Self::Wide(values) => values[place],
        }
    }

    /// Row `r` of rows `width` long.
    pub(super) fn row(self, r: usize, width: usize) -> Self {
        let places = r * width..(r + 1) * width;
        match self {
            Self::Narrow(values) => Self::Narrow(&values[places]),
            Self::Wide(values) => Self::Wide(&values[places]),
        }
    }

    /// The values at `places` in float64, float64s as they lie.
    pub(crate) fn span(self, places: Range<usize>) -> Cow<'a, [f64]> {
        match self {
            Self::Narrow(values) => values[places].iter().map(|&v| f64::from(v)).collect(),
            Self::Wide(values) => Cow::Borrowed(&values[places]),
        }
    }

    /// Room for [`Floats::held`] to read `len` values into: none where they
    /// lie as float64s.
    pub(super) fn room(self, len: usize) -> Vec<f64> {
        match self {
            Self::Narrow(_) => vec![0.0; len],
            Self::Wide(_) => Vec::new(),
        }
    }

    /// The values at `places` in float64, read into `room` where they are
    /// float32s: [`Floats::span`] for a caller that takes one stretch after
    /// another.
    pub(super) fn held<'b>(self, places: Range<usize>, room: &'b mut [f64]) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::Narrow(values) => {
                for (slot, &value) in room.iter_mut().zip(&values[places]) {
                    *slot = f64::from(value);
                }
                room
            }
            Self::Wide(values) => &values[places],
        }
    }

    /// Every value in float64, float64s as they lie.
    pub(crate) fn all(self) -> Cow<'a, [f64]> {
        self.span(0..self.len())
    }
}

/// A run of real numbers, each exactly: a float, or where that cannot be, for
/// an integer past 2^53, the sum of the float nearest it and what it leaves of
/// the integer, less than 2^10.
#[derive(Clone, Copy)]
pub(crate) struct Reals<'a> {
    high: &'a [f64],
    low: Option<&'a [f64]>,
}

impl<'a> Reals<'a> {
    /// Numbers whose nearest floats are `high`, `low` what these leave of
    /// them: nothing where each is a float itself.
    pub(crate) fn of(high: &'a [f64], low: Option<&'a [f64]>) -> Self {
        debug_assert!(low.is_none_or(|low| low.len() == high.len()));
        Self { high, low }
    }

    /// Those at `places`.
    pub(crate) fn span(self, places: Range<usize>) -> Self {
        let low = self.low.map(|low| &low[places.clone()]);
        Self {
            high: &self.high[places],
            low,
        }
    }

    /// The numbers as floats, where each is one.
    pub(crate) fn floats(self) -> Option<&'a [f64]> {
        self.low.is_none().then_some(self.high)
    }

    /// The number at `k` as the two floats it is the sum of.
    #[inline(always)]
    fn at(self, k: usize) -> (f64, f64) {
        (self.high[k], self.low.map_or(0.0, |low| low[k]))
    }
}

impl<'a, T: AsRef<[f64]> + ?Sized> From<&'a T> for Reals<'a> {
    fn from(floats: &'a T) -> Self {
        Self::of(floats.as_ref(), None)
    }
}

/// The exact sign of the sum of a few finite floats.
fn sign_of_parts(parts: &[f64]) -> Ordering {
    expansion_sign(parts).unwrap_or_else(|| {
        let total = Total::of_wide(parts.iter().copied());
        total.expect("finite parts").order()
    })
}

/// One of the rows whose distances from a first row that row moves with: the
/// row, the shift the differences `x - row + shift` take, and the incoming
/// gradient of their distance.
#[derive(Clone, Copy)]
pub(super) struct Other<'a> {
    pub(super) row: Reals<'a>,
    pub(super) shift: f64,
    pub(super) g: f64,
}

impl<'a> Other<'a> {
    /// The row's differences from the first one, `x`.
    pub(super) fn differences(&self, x: &'a [f64]) -> Entries<'a> {
        Entries::between(x, self.row, self.shift)
    }

    /// The row's numbers, for a kernel that is handed rows of floats alone.
    pub(super) fn floats(&self) -> &'a [f64] {
        self.row.floats().expect("a row of floats")
    }

    /// Whether every difference from `x` is exactly zero: a corner of their
    /// distance, which moves by nothing there whatever gradient reaches it.
    pub(super) fn coincides(&self, x: &'a [f64]) -> bool {
        self.differences(x).zero()
    }
}

/// The coordinates of a row that each float of its operand stands at: one
/// each, or several where the operand is broadcast along some of the axes a
/// row is made of.
pub(crate) struct Spread {
    /// The coordinates, each float's one after another.
    places: Vec<usize>,
    floats: usize,
}

impl Spread {
    /// A row of `width` floats, each at a coordinate of its own.
    pub(crate) fn whole(width: usize) -> Self {
        Self {
            places: (0..width).collect(),
            floats: width,
        }
    }

    /// A row of so many `floats`, each at as many of `places` in turn.
    pub(crate) fn of(places: Vec<usize>, floats: usize) -> Self {
        debug_assert!(places.len().is_multiple_of(floats.max(1)));
        Self { places, floats }
    }

    /// How many floats a row has.
    pub(crate) fn floats(&self) -> usize {
        self.floats
    }

    /// The coordinates the float at `index` stands at.
    pub(super) fn places(&self, index: usize) -> &[usize] {
        let each = self.places.len() / self.floats;
        &self.places[index * each..][..each]
    }

    /// The float that stands at each coordinate.
    pub(super) fn sources(&self) -> Vec<usize> {
        let mut sources = vec![0; self.places.len()];
        for index in 0..self.floats {
            for &k in self.places(index) {
                sources[k] = index;
            }
        }
        sources
    }
}

/// One row crossed with others: the distances a row of a gradient is summed
/// over, and the coordinates each of its entries is.
#[derive(Clone, Copy)]
pub(super) struct CrossedRow<'a> {
    pub(super) x: &'a [f64],
    pub(super) others: &'a [Other<'a>],
    pub(super) spread: &'a Spread,
}

/// The rows of floats that entries are the differences of, the second none
/// for a slice's own numbers, and what the differences are shifted by.
pub(super) type FloatRows<'a> = (&'a [f64], Option<&'a [f64]>, f64);

/// The entries of a slice, or of one row less another and shifted.
///
/// Three methods read the operands, and every other goes through them:
/// [`Entries::at`], the pair an entry is within 2^-103 of; `parts`, the floats
/// it is the exact sum of; and `sizes`, the floats nearest a run of
/// magnitudes, a loop over the operands themselves.
#[derive(Clone, Copy)]
pub(crate) struct Entries<'a> {
    a: Reals<'a>,
    b: Option<Reals<'a>>,
    shift: f64,
    /// Whether every number of the operands is a float.
    floats: bool,
}

impl<'a> Entries<'a> {
    /// A slice's own numbers.
    pub(crate) fn of(x: impl Into<Reals<'a>>) -> Self {
        let a = x.into();
        Self {
            a,
            b: None,
            shift: 0.0,
            floats: a.low.is_none(),
        }
    }

    /// `a - b + shift` for two rows of one length.
    pub(crate) fn between(a: impl Into<Reals<'a>>, b: impl Into<Reals<'a>>, shift: f64) -> Self {
        let (a, b) = (a.into(), b.into());
        debug_assert_eq!(a.high.len(), b.high.len());
        Self {
            a,
            b: Some(b),
            shift,
            floats: a.low.is_none() && b.low.is_none(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.a.high.len()
    }

    /// The rows of the entries, or nothing where a number of theirs is no
    /// float.
    pub(super) fn rows(&self) -> Option<FloatRows<'a>> {
        let rows = (self.a.high, self.b.map(|b| b.high), self.shift);
        self.floats.then_some(rows)
    }

    /// The entry at `k` as [`difference`] gives it.
    #[inline(always)]
    pub(super) fn at(&self, k: usize) -> Pair {
        if !self.floats {
            return self.of_sums(k);
        }
        let Some(b) = self.b else {
            return Pair(self.a.high[k], 0.0);
        };
        let (high, low) = difference(self.a.high[k], b.high[k], self.shift);
        Pair(high, low)
    }

    /// [`Entries::at`] where a number of the operands is the sum of two
    /// floats.
    ///
    /// What two integers leave of their floats is whole and small, and so is
    /// everything it is added to here but for the shift: their difference is
    /// exact. Only a float beside an integer has a part to round, and that far
    /// below the two, unless a shift takes them away.
    #[inline(never)]
    fn of_sums(&self, k: usize) -> Pair {
        let (a, a_rest) = self.a.at(k);
        let (b, b_rest) = self.b.map_or((0.0, 0.0), |b| b.at(k));
        let (high, low) = two_sum(a, -b);
        let (rest, error) = two_sum(low, a_rest - b_rest);
        let (high, low) = if error != 0.0 && (self.shift != 0.0 || !high.is_finite()) {
            past_range(&self.parts(k).collect::<Vec<_>>())
        } else {
            let (high, rest) = two_sum(high, rest);
            let (high, low) = two_sum(high, rest + error);
            difference(high, -low, self.shift)
        };
        Pair(high, low)
    }

    /// Whether the pair of an entry of finite operands is that entry exactly:
    /// where nothing is shifted, for two rows of floats and for two of
    /// integers.
    fn exact_pairs(&self) -> bool {
        let alike = |b: Reals<'_>| b.low.is_some() == self.a.low.is_some();
        self.shift == 0.0 && self.b.is_none_or(alike)
    }

    /// The magnitude at `k` as a pair, like [`Entries::at`].
    #[inline(always)]
    pub(super) fn size(&self, k: usize) -> Pair {
        let v = self.at(k);
        Pair(v.0.abs(), v.1 * 1f64.copysign(v.0))
    }

    /// The floats whose exact sum the entry at `k` is.
    fn parts(&self, k: usize) -> impl Iterator<Item = f64> + Clone {
        let (a, a_rest) = self.a.at(k);
        let (b, b_rest) = self.b.map_or((0.0, 0.0), |b| b.at(k));
        let parts = [a, -b, self.shift, a_rest, -b_rest];
        parts.into_iter().take(if self.floats { 3 } else { 5 })
    }

    /// [`Entries::parts`] of the magnitude at `k`, or with `less` of its
    /// negative.
    pub(super) fn magnitude_parts(
        &self,
        k: usize,
        less: bool,
    ) -> impl Iterator<Item = f64> + Clone {
        let along = if (self.at(k).0 < 0.0) == less {
            1.0
        } else {
            -1.0
        };
        self.parts(k).map(move |part| along * part)
    }

    /// The floats whose exact sum is the magnitude at `k` less the one at `j`.
    pub(super) fn gap(&self, k: usize, j: usize) -> Vec<f64> {
        (self.magnitude_parts(k, false))
            .chain(self.magnitude_parts(j, true))
            .collect()
    }

    /// Whether each float the entry at `k` is a sum of is finite.
    pub(super) fn finite(&self, k: usize) -> bool {
        self.parts(k).all(f64::is_finite)
    }

    /// Whether every entry's pair is that entry exactly, as far as the
    /// operands tell without a look at each.
    pub(super) fn exact(&self) -> bool {
        self.exact_pairs() && (0..self.len()).all(|k| self.at(k).0.is_finite())
    }

    /// Whether every entry but the one at `k` is zero.
    pub(super) fn alone(&self, k: usize) -> bool {
        (0..self.len()).all(|j| j == k || self.at(j).0 == 0.0)
    }

    /// Whether every entry is exactly zero.
    pub(super) fn zero(&self) -> bool {
        (0..self.len()).all(|k| self.at(k).0 == 0.0)
    }

    /// How many entries are not zero, a NaN among them.
    pub(super) fn count_nonzero(&self) -> usize {
        (0..self.len()).filter(|&k| self.at(k).0 != 0.0).count()
    }

    /// How the magnitudes at `k` and `j`, neither of them NaN, stand exactly.
    /// One that an infinite operand makes infinite is above every finite sum,
    /// and level with another.
    pub(super) fn order(&self, k: usize, j: usize) -> Ordering {
        let (u, v) = (self.size(k), self.size(j));
        if self.exact_pairs() && u.0.is_finite() && v.0.is_finite() {
            // Both pairs are exact, each low part within half an ulp of its
            // high one.
            return (u.0, u.1).partial_cmp(&(v.0, v.1)).expect("no NaN");
        }
        match (self.finite(k), self.finite(j)) {
            (true, true) => sign_of_parts(&self.gap(k, j)),
            (first, second) => second.cmp(&first),
        }
    }

    /// The floats nearest the magnitudes from `from` on, as [`Entries::at`]
    /// has them, into `out`.
    fn sizes(&self, from: usize, out: &mut [f64]) {
        if !self.floats {
            for (k, out) in (from..).zip(out) {
                *out = self.at(k).0.abs();
            }
            return;
        }
        let a = &self.a.high[from..][..out.len()];
        let Some(b) = self.b else {
            for (out, a) in out.iter_mut().zip(a) {
                *out = a.abs();
            }
            return;
        };
        let pairs = a.iter().zip(&b.high[from..][..out.len()]);
        if self.shift == 0.0 {
            for (out, (a, b)) in out.iter_mut().zip(pairs) {
                *out = (a - b).abs();
            }
        } else {
            for (out, (&a, &b)) in out.iter_mut().zip(pairs) {
                *out = difference(a, b, self.shift).0.abs();
            }
        }
    }

    /// Names the entries at the exactly largest magnitude, or at the least,
    /// as it meets them: `found` is given the place of each that passes all
    /// before it, with `true`, and of each level with the last such, with
    /// `false`. No entries name none, and one of NaN makes that the answer.
    ///
    /// Only entries near the extreme of their block's floats are compared,
    /// and no block's that clearly falls short of what was met before.
    fn meet(&self, which: Extreme, found: &mut dyn FnMut(usize, bool)) -> Result<(), f64> {
        let (along, wanted) = match which {
            Extreme::Largest => (1.0, Ordering::Greater),
            Extreme::Least => (-1.0, Ordering::Less),
        };
        let mut compare = |k: usize, v: f64, best: &mut Option<(usize, f64)>| {
            if v.is_nan() {
                return Err(f64::NAN);
            }
            let stands = match *best {
                None => wanted,
                Some((_, top)) if (v - top).abs() > top * NEAR => v.total_cmp(&top),
                Some((at, _)) => self.order(k, at),
            };
            if stands == wanted {
                *best = Some((k, v));
                found(k, true);
            } else if stands == Ordering::Equal {
                found(k, false);
            }
            Ok(())
        };
        let mut best = None;
        if self.len() < SHORT {
            return (0..self.len()).try_for_each(|k| compare(k, self.at(k).0.abs(), &mut best));
        }
        let mut block = [0.0; BLOCK];
        for from in (0..self.len()).step_by(BLOCK) {
            let sizes = &mut block[..BLOCK.min(self.len() - from)];
            self.sizes(from, sizes);
            if best.is_some_and(|(_, top)| fall_short(sizes, top, along)) {
                continue;
            }
            let top = extreme_of(sizes, along);
            for (k, &v) in (from..).zip(&*sizes) {
                let apart = (v - top).abs() > top * NEAR;
                if !apart {
                    compare(k, v, &mut best)?;
                }
            }
        }
        Ok(())
    }

    /// The first place of the exactly largest magnitude, or of the least; or,
    /// where there is none to name, the norm it stands for: NaN where an entry
    /// is, and zero for no entries.
    pub(super) fn extreme(&self, which: Extreme) -> Result<usize, f64> {
        let mut first = None;
        self.meet(which, &mut |k, passes| {
            if passes {
                first = Some(k);
            }
        })?;
        first.ok_or(0.0)
    }

    /// The places, in order, of all the entries that the largest magnitude,
    /// or the least, is read from, each with its entry's sign: those exactly
    /// at it, or where any entry is NaN those that are.
    pub(super) fn extremes(&self, which: Extreme) -> Vec<(usize, f64)> {
        let mut places = Vec::new();
        let met = self.meet(which, &mut |k, passes| {
            if passes {
                places.clear();
            }
            places.push((k, sign(self.at(k).0)));
        });
        if met.is_err() {
            places.clear();
            let nan = |&k: &usize| self.at(k).0.is_nan();
            places.extend((0..self.len()).filter(nan).map(|k| (k, f64::NAN)));
        }
        places
    }

    /// The first place of the largest magnitude, for a norm of a finite order
    /// to scale by; or, where there is none, the norm itself: NaN where an
    /// entry is, infinite where an operand is, and zero for entries of zero
    /// or none.
    pub(super) fn largest(&self) -> Result<usize, f64> {
        let top = self.extreme(Extreme::Largest)?;
        if self.at(top).0 == 0.0 {
            Err(0.0)
        } else if self.finite(top) {
            Ok(top)
        } else {
            Err(f64::INFINITY)
        }
    }

    /// The value nearest the magnitude at `k`, rounded once from the floats
    /// it is a sum of where the pair cannot say.
    pub(super) fn magnitude(&self, k: usize, nearest: Nearest) -> f64 {
        let v = self.size(k);
        let slack = if self.exact_pairs() {
            0.0
        } else {
            v.0 * 2f64.powi(-102)
        };
        (nearest.settle)(v.0, v.1, slack).unwrap_or_else(|| {
            Total::of_wide(self.magnitude_parts(k, false))
                .map_or_else(f64::abs, |total| (nearest.exact)(total, 1))
        })
    }

    /// The exact sum of the magnitude at `k`'s parts, all finite.
    pub(super) fn total(&self, k: usize) -> Total {
        Total::of_wide(self.magnitude_parts(k, false)).expect("finite parts")
    }

    /// The magnitude at `k`, of finite parts, exactly in pieces.
    pub(super) fn pieces(&self, k: usize) -> Vec<(f64, i32)> {
        self.total(k).pieces()
    }

    /// The magnitude at `k`, of finite parts, where it is exactly a float.
    pub(super) fn single(&self, k: usize) -> Option<f64> {
        let high = self.size(k).0;
        let rest = self.magnitude_parts(k, false).chain([-high]);
        (high.is_finite() && sign_of_parts(&rest.collect::<Vec<_>>()) == Ordering::Equal)
            .then_some(high)
    }

    /// Whether the magnitudes at `k` and `j`, of finite parts, are equal.
    pub(super) fn level(&self, k: usize, j: usize) -> bool {
        self.order(k, j) == Ordering::Equal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_difference_is_the_pair_nearest_the_exact_sum() {
        let e = f64::EPSILON;
        // `a - b + shift` and its pair.
        let cases = [
            ((1.0, e / 4.0, 0.0), (1.0, -e / 4.0)),
            ((1.0, 1.0, e), (e, 0.0)),
            ((1.0, 1.0, 0.0), (0.0, 0.0)),
            // The shift takes all but the low part.
            ((1.0, -1e-20, -1.0), (1e-20, 0.0)),
            // Past the range on the way, and not at the end.
            ((1e308, -1e308, -1e308), (1e308, 0.0)),
            ((-1e308, 1e308, 1e308), (-1e308, 0.0)),
        ];
        for ((a, b, shift), want) in cases {
            assert_eq!(difference(a, b, shift), want, "{a:e} - {b:e} + {shift:e}");
        }
        assert_eq!(difference(1e308, -1e308, 1.0).0, f64::INFINITY);
        assert_eq!(difference(f64::INFINITY, 1.0, 1.0).0, f64::INFINITY);
        assert!(difference(f64::INFINITY, f64::INFINITY, 1.0).0.is_nan());
    }

    #[test]
    fn the_largest_and_the_least_are_told_exactly() {
        let e = f64::EPSILON;
        // Three differences that are one float, and one that is not.
        let (a, b) = ([1.0, 1.0, -1.0, 0.5], [0.0, -e / 8.0, e / 8.0, 0.0]);
        let x = Entries::between(&a, &b, 0.0);
        let ends = [Extreme::Largest, Extreme::Least].map(|which| x.extreme(which));
        assert_eq!(ends, [Ok(1), Ok(3)]);
        assert_eq!(x.extremes(Extreme::Largest), [(1, 1.0), (2, -1.0)]);
        assert_eq!(x.extremes(Extreme::Least), [(3, 1.0)]);
        // The shift moves the third past the first two.
        let x = Entries::between(&a, &b, -e);
        assert_eq!(x.largest(), Ok(2));
        assert!(!x.exact() && x.single(2).is_none() && x.single(0) == Some(1.0 - e));
    }

    /// Rows of several blocks: entries that float64 rounds together, told
    /// apart wherever they stand, and one that is not finite in any block.
    #[test]
    fn a_long_row_has_the_extremes_of_its_every_entry() {
        let e = f64::EPSILON;
        let bits = |places: Vec<(usize, f64)>| {
            let of = |(k, sign): (usize, f64)| (k, sign.to_bits());
            places.into_iter().map(of).collect::<Vec<_>>()
        };
        for len in [SHORT - 1, SHORT, BLOCK, BLOCK + 1, 3 * BLOCK + 5] {
            for (which, base, step) in [
                (Extreme::Largest, 1.0, -e / 8.0),
                (Extreme::Least, 0.25, e / 32.0),
            ] {
                let places = [0, len / 2, len - 2, len - 1];
                for (i, &first) in places.iter().enumerate() {
                    for &second in &places[i..] {
                        // All between the ends, but for two at the end asked
                        // for, one of each sign, and those that only their
                        // low parts keep from it.
                        let mut a = vec![0.5; len];
                        let mut b = vec![0.0; len];
                        for &k in &places {
                            (a[k], b[k]) = (base, 0.0);
                        }
                        (a[first], b[first]) = (base, step);
                        (a[second], b[second]) = (-base, -step);
                        let mut want = vec![(first, 1.0), (second, -1.0)];
                        if first == second {
                            want.remove(0);
                        }
                        for shift in [0.0, base * e * e] {
                            let x = Entries::between(&a, &b, shift);
                            let found = x.extremes(which);
                            if shift == 0.0 {
                                assert_eq!(bits(found), bits(want.clone()));
                                assert_eq!(x.extreme(which), Ok(first));
                            } else {
                                // One sign of the two is moved to the end.
                                let end = match which {
                                    Extreme::Largest => want.first(),
                                    Extreme::Least => want.last(),
                                };
                                assert_eq!(bits(found), bits(vec![*end.unwrap()]));
                            }
                        }
                        a[second] = f64::NAN;
                        let x = Entries::between(&a, &b, 0.0);
                        assert!(x.extreme(which).unwrap_err().is_nan());
                        let read = x.extremes(which);
                        assert!(read.len() == 1 && read[0].0 == second && read[0].1.is_nan());
                        (a[second], b[second]) = (0.0, f64::INFINITY);
                        let x = Entries::between(&a, &b, 0.0);
                        let endless = x.extreme(Extreme::Largest);
                        assert_eq!(endless, Ok(second));
                        assert_eq!(x.largest(), Err(f64::INFINITY));
                    }
                }
            }
        }
    }

    #[test]
    fn what_has_no_largest_magnitude_is_its_norm() {
        let largest = |x: &[f64]| Entries::of(x).largest();
        assert_eq!(largest(&[]), Err(0.0));
        assert_eq!(largest(&[0.0, -0.0]), Err(0.0));
        assert_eq!(largest(&[1.0, f64::NEG_INFINITY]), Err(f64::INFINITY));
        assert!(largest(&[f64::INFINITY, f64::NAN]).unwrap_err().is_nan());
        assert_eq!(largest(&[1.0, -3.0, 3.0]), Ok(1));
        // A difference past the range is one of finite operands.
        let (a, b) = ([1e308, 1.0], [-1e308, 0.0]);
        assert_eq!(Entries::between(&a, &b, 0.0).largest(), Ok(0));
        // An infinite operand stands above it.
        let (a, b) = ([1e308, 1.0], [-1e308, f64::INFINITY]);
        let x = Entries::between(&a, &b, 0.0);
        let largest = (x.extreme(Extreme::Largest), x.largest());
        assert_eq!(largest, (Ok(1), Err(f64::INFINITY)));
    }

    #[test]
    fn a_spread_names_each_floats_coordinates() {
        let whole = Spread::whole(3);
        assert_eq!((whole.floats(), whole.places(2)), (3, &[2][..]));
        assert_eq!(whole.sources(), [0, 1, 2]);
        // Two floats broadcast along the first of two axes of a row.
        let spread = Spread::of(vec![0, 2, 4, 1, 3, 5], 2);
        assert_eq!((spread.floats(), spread.places(1)), (2, &[1, 3, 5][..]));
        assert_eq!(spread.sources(), [0, 1, 0, 1, 0, 1]);
        // Floats that stand nowhere, in rows of no coordinates.
        let nowhere = Spread::of(Vec::new(), 3);
        assert_eq!((nowhere.floats(), nowhere.places(2).len()), (3, 0));
        assert!(nowhere.sources().is_empty());
    }
}
