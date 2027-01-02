// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The prefixes of a run in limbs of 64 bits, for the answers that pairs leave
//! in doubt: the gaps between its entries exactly, their exponentials
//! ([`Decays`]), and the sums of those over a prefix ([`Limbs`]), which the
//! values and the slopes of the running log-sum-exps are both taken from.

use super::super::levels::FARTHEST;
use super::super::wide::{Wide, exp_neg, exp_wide, reciprocal};
use super::super::{two_difference, two_sum};
use crate::ops::arithmetic::extended::Pair;
use std::cell::RefCell;

/// The limbs an answer the pairs leave in doubt is taken to, level by level:
/// fewer than four tell no more of it than they do. The last is for slopes
/// whose terms cancel, or meet a halfway point, but for products of
/// exponentials too small even for sixty-five.
pub(super) const LEVELS: [usize; 6] = [4, 9, 17, 33, 65, 257];

/// `a - b` as a pair, for two exact numbers, floats or integers past 2^53 in
/// two parts: exactly, or infinite in its leading part where it is past the
/// largest float.
#[inline(always)]
pub(super) fn difference(a: Pair, b: Pair) -> Pair {
    let (high, low) = two_difference(a.0, b.0);
    let rest = a.1 - b.1;
    if rest == 0.0 {
        return Pair(high, low);
    }
    // Two integers': what each part leaves is whole and small, and so is
    // their sum.
    let (high, low) = two_sum(high, low + rest);
    Pair(high, low)
}

/// `e^-y` to `l` limbs for an exact `y` that is not negative: past
/// [`FARTHEST`] as it is there.
pub(super) fn decay(y: Pair, l: usize) -> Wide {
    if y.0 > FARTHEST {
        exp_wide((FARTHEST, 0.0), l)
    } else {
        exp_wide((y.0, y.1), l)
    }
}

/// How far an entry of a run counts as lying above the least of them: so many
/// natural units, and so many bits.
#[derive(Clone)]
pub(super) struct Height {
    pub(super) nats: Wide,
    pub(super) bits: i64,
}

/// The exponentials of the gaps between a run's entries, which `entry` gives by
/// their places, to so many limbs.
pub(super) struct Decays<'a> {
    pub(super) entry: &'a dyn Fn(usize) -> Pair,
    pub(super) limbs: usize,
    /// Where the entries count as lying, if not where they do.
    heights: Option<&'a [Height]>,
    /// The latest few of them, by the entries they lie between: a mask's are
    /// all alike, and stand between others.
    latest: RefCell<Vec<([Pair; 2], Wide)>>,
}

impl<'a> Decays<'a> {
    const KEPT: usize = 8;

    pub(super) fn new(
        entry: &'a dyn Fn(usize) -> Pair,
        limbs: usize,
        heights: Option<&'a [Height]>,
    ) -> Self {
        Self {
            entry,
            limbs,
            heights,
            latest: RefCell::default(),
        }
    }

    /// `e^(x_j - x_i)` for the entries at `i` and `j`, the second no larger,
    /// or zero where that lies below `2^shown`.
    pub(super) fn of(&self, i: usize, j: usize, shown: i64) -> Wide {
        let ends = [i, j].map(self.entry);
        let y = difference(ends[0], ends[1]);
        if y.0 == 0.0 {
            return Wide::of(1.0);
        }
        let heights = self.heights.map(|heights| (&heights[i], &heights[j]));
        let bits = heights.map_or(0, |(upper, lower)| upper.bits - lower.bits);
        // `e^-0.7` is below a half.
        if -bits < shown || bits == 0 && y.0 > -0.7 * shown as f64 {
            return Wide::of(0.0);
        }
        let mut latest = self.latest.borrow_mut();
        let mut term = match latest.iter().position(|(key, _)| *key == ends) {
            Some(at) => latest.remove(at).1,
            None => {
                latest.truncate(Self::KEPT - 1);
                let near = heights.filter(|_| bits != 0);
                near.map_or_else(
                    || decay(y, self.limbs),
                    |(upper, lower)| {
                        let y = upper.nats.plus(&lower.nats, true, self.limbs);
                        exp_neg(&y, self.limbs)
                    },
                )
            }
        };
        latest.insert(0, (ends, term.clone()));
        term.e -= bits;
        term
    }
}

/// What an entry's exponential is to show beside in a prefix ([`Limbs::then`]):
/// the sum of all of them, or that of the others than the largest, which may be
/// as small as the entry's own.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Beside {
    All,
    Others,
}

/// A prefix of a run in limbs: how many of its entries it holds, the place of
/// its largest one, how many are as large, and the exponentials of the others
/// that show, taken to that one.
#[derive(Clone)]
pub(super) struct Limbs {
    pub(super) steps: usize,
    pub(super) top: Option<usize>,
    like: u64,
    rest: Wide,
}

impl Limbs {
    pub(super) fn none() -> Self {
        Self {
            steps: 0,
            top: None,
            like: 0,
            rest: Wide::of(0.0),
        }
    }

    /// The prefix with the run's next entry taken in: one below its largest
    /// only where that shows `beside` the rest, as few of a mask's do.
    pub(super) fn then(&mut self, decays: &Decays<'_>, beside: Beside) {
        let (at, entry, l) = (self.steps, decays.entry, decays.limbs);
        self.steps += 1;
        if entry(at).0 == f64::NEG_INFINITY {
            return;
        }
        let Some(top) = self.top else {
            (self.top, self.like) = (Some(at), 1);
            return;
        };
        let above = difference(entry(at), entry(top)).0;
        if above == 0.0 {
            self.like += 1;
        } else if above > 0.0 {
            let all = self.all(l).times(&decays.of(at, top, i64::MIN), l);
            (self.top, self.like, self.rest) = (Some(at), 1, all);
        } else {
            // A run of those further below that would not show in it.
            let least = if beside == Beside::All || self.like > 1 {
                0
            } else {
                self.rest.top()
            };
            let term = decays.of(top, at, least - 64 * (l as i64 + 1));
            self.rest = self.rest.plus(&term, false, l);
        }
    }

    /// The sum of all its exponentials.
    fn all(&self, l: usize) -> Wide {
        self.rest.plus(&Wide::of(self.like as f64), false, l)
    }

    /// That without one of the largest.
    pub(super) fn others(&self, l: usize) -> Wide {
        let like = self.like.saturating_sub(1);
        self.rest.plus(&Wide::of(like as f64), false, l)
    }

    /// `sum` over all of them.
    pub(super) fn share(&self, sum: &Wide, l: usize) -> Wide {
        if self.rest.is_zero() {
            sum.over(self.like, l)
        } else {
            reciprocal(&self.all(l), l).times(sum, l)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::wide::pair_of;
    use super::*;

    #[test]
    fn entries_alike_share_one_exponential() {
        let x = [0.0, -90.0, 1.0, -90.0, 0.0, -91.0];
        let entry = |at: usize| Pair(x[at], 0.0);
        let decays = Decays::new(&entry, 5, None);
        let found = [(0, 1), (0, 3), (4, 1), (2, 3), (0, 5), (4, 3)].map(|(i, j)| {
            let term = decays.of(i, j, i64::MIN);
            pair_of(&term, false)
        });
        assert_eq!(decays.latest.borrow().len(), 3);
        assert_eq!([found[1], found[2], found[5]], [found[0]; 3]);
        assert_eq!(found[3], found[4]);
        assert!(found[4].0 < found[0].0);
        // An entry beside its like is one, and one too deep to show nothing.
        assert_eq!(pair_of(&decays.of(0, 4, i64::MIN), false), Pair(1.0, 0.0));
        assert!(decays.of(0, 1, -100).is_zero());
    }

    #[test]
    fn an_entry_shows_beside_what_is_read_of_its_prefix() {
        // To three limbs `e^-200` is no part of `1 + e^-170`, nor of `e^-1`,
        // and beside `e^-170` alone it is one.
        let rest = |x: [f64; 3], beside| {
            let entry = |at: usize| Pair(x[at], 0.0);
            let (decays, mut prefix) = (Decays::new(&entry, 3, None), Limbs::none());
            for _ in 0..3 {
                prefix.then(&decays, beside);
            }
            let without = decay(Pair(-x[1], 0.0), 3);
            !prefix.rest.apart(&without, 3).0.is_zero()
        };
        assert!(rest([0.0, -170.0, -200.0], Beside::Others));
        assert!(!rest([0.0, -170.0, -200.0], Beside::All));
        assert!(!rest([0.0, -1.0, -200.0], Beside::Others));
    }
}
