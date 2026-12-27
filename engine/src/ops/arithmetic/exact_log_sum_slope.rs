// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The slopes of a run's entries in the log-sum-exps of its prefixes, rounded
//! once.
//!
//! An entry `x_i`'s slope in all the prefixes it is in, against an incoming
//! `g`, is `e^(x_i - t_i) S_i`, with
//!
//! ```text
//! S_i = g_i / (1 + R_i) + e^(t_i - t_{i+1}) S_{i+1}
//! ```
//!
//! `t_i` the largest entry up to `i` and `R_i` the others' sum there
//! ([`Prefix`]): carried from the run's end back ([`Tail`]), with a bound that
//! stays at nothing while every step is exact, as between equal entries it can
//! be. Such sums lie on halfway points often, and entries far below the others,
//! as a mask puts them, move them off by what no pair holds beside them: that
//! is kept on its own, for its sign ([`Faint`]). The `g` of prefixes that differ
//! by such entries alone are added first ([`Weight`]), so that they cancel
//! exactly where they do. What the pairs leave in doubt is taken in limbs, all
//! of a run's slopes at once ([`exact_slopes`]).

use super::super::carried::{finish, settle};
use super::super::exponentials::FAR;
use super::super::levels::{Put, Side, settled_at_levels};
use super::super::nearest::{Quotient, rounding};
use super::super::wide::Wide;
use super::super::{Carried, Output, Total, fold, power_of_two};
use super::limbs::{Beside, Decays, Height, LEVELS, Limbs, decay, difference};
use super::{Left, ONE, Prefix, STEP, ZERO};
use crate::ops::arithmetic::extended::{LOG2_E, Pair, exp_pair, exp_split};
use crate::ops::order::ranked;
use std::cell::OnceCell;

/// More than products and quotients of pairs leave out where parts of them lie
/// among the last subnormals.
const LEAST_SHOWN: f64 = f64::from_bits(1 << 4);

/// How deep below the largest entry one lies whose exponential no pair holds
/// beside one: below 2^-100.
const DEEP: f64 = -70.0;

/// How deep below the largest of its first prefix an entry lies whose slope is
/// below half the least value there is, whatever the sum it is of: that sum
/// is below 2^1100, and `e^-2000` below 2^-2885.
const UNSEEN: f64 = -2000.0;

impl Prefix {
    /// Whether it and `other`, of the same run, hold the same entries but for
    /// those each leaves out of its rest.
    #[inline(always)]
    fn alike(&self, other: &Self) -> bool {
        self.top == other.top && self.count - self.far == other.count - other.far
    }
}

/// The `g` of prefixes alike ([`Prefix::alike`]), added from the last back:
/// `Σ_k g_k / (1 + R_k)` over them is `sum / (1 + R)` for the rest `R` they
/// share, and what the entries they leave out take from that, some `sum E / (1
/// + R)^2` for the sum `E` of those exponentials.
///
/// Each such entry takes from the shares of the prefixes from its own on: from
/// the sum of the `g` after it, which is exactly nothing where they cancel.
/// `faint` holds that of the entries after the prefix at hand, times `(1 +
/// R)^2`, and [`Weight::taken`] adds that of those in it.
#[derive(Clone, Copy)]
struct Weight {
    sum: Carried,
    faint: Faint,
}

impl Weight {
    const NONE: Self = Self {
        sum: Carried {
            sum: 0.0,
            error: 0.0,
            slack: 0.0,
        },
        faint: Faint::NONE,
    };

    /// What `left`, exponentials that `prefix` leaves out, take from the sum.
    #[inline(always)]
    fn less<const FMA: bool>(&self, left: Left, prefix: &Prefix) -> Faint {
        let Carried { sum, error, slack } = self.sum;
        if sum == 0.0 && slack == 0.0 || left.sum.0 == 0.0 {
            return Faint::NONE;
        }
        let sum = Pair(-sum, -error).mul::<FMA>(left.sum);
        // The next products, of two of them, are 2^-100 of this for each.
        let lack = (prefix.count + 2) as f64 * 2.0 * STEP;
        Faint {
            entry: left.most,
            top: prefix.top,
            sum,
            reach: sum.0.abs() * lack + slack * left.sum.0 * 2.0 + LEAST_SHOWN,
        }
    }

    /// What all the entries take that `prefix`, the first of those the sum is
    /// over, and the later ones leave out.
    #[inline(always)]
    fn taken<const FMA: bool>(&self, prefix: &Prefix) -> Faint {
        let left = self.less::<FMA>(prefix.left, prefix);
        self.faint.plus::<FMA>(left)
    }

    /// The same past `prefix`, which ends with `entry`, for the ones before it.
    #[inline(always)]
    fn past<const FMA: bool>(mut self, prefix: &Prefix, entry: Pair) -> Self {
        if difference(entry, prefix.top).0 <= DEEP {
            let alone = Left {
                most: entry,
                sum: ONE,
            };
            let left = self.less::<FMA>(alone, prefix);
            self.faint = self.faint.plus::<FMA>(left);
        }
        self
    }
}

/// What a sum over a run's prefixes holds besides its pair, which cannot hold
/// it: `e^(entry - 2 top)` times a number within `reach` of `sum`, for two of
/// the run's entries. No less than `e^-top` over such a prefix is in the pair,
/// and what an entry it leaves out takes of that is `e^(entry - top)` of it.
#[derive(Clone, Copy)]
struct Faint {
    entry: Pair,
    top: Pair,
    sum: Pair,
    reach: f64,
}

impl Faint {
    const NONE: Self = Self {
        entry: ZERO,
        top: ZERO,
        sum: ZERO,
        reach: 0.0,
    };

    #[inline(always)]
    fn nothing(&self) -> bool {
        self.sum.0 == 0.0 && self.reach == 0.0
    }

    /// On which side of zero it lies.
    #[inline(always)]
    fn side(&self) -> Side {
        if self.sum.0 > self.reach {
            Side::Above
        } else if -self.sum.0 > self.reach {
            Side::Below
        } else {
            Side::Unknown
        }
    }

    /// It over the square of `whole`, a number of one or more.
    #[inline(always)]
    fn over<const FMA: bool>(self, whole: Pair) -> Self {
        if self.nothing() || whole == ONE {
            return self;
        }
        let sum = self.sum.div::<FMA>(whole).div::<FMA>(whole);
        let reach = self.reach / (whole.0 * whole.0) * (1.0 + 2f64.powi(-50));
        Self {
            sum,
            reach: reach + sum.0.abs() * STEP + LEAST_SHOWN,
            ..self
        }
    }

    /// The two together, taken to the larger of their exponentials.
    #[inline(always)]
    fn plus<const FMA: bool>(self, other: Self) -> Self {
        if other.nothing() {
            self
        } else if self.nothing() {
            other
        } else {
            self.beside::<FMA>(other)
        }
    }

    #[inline(never)]
    fn beside<const FMA: bool>(self, other: Self) -> Self {
        let entries = difference(self.entry, other.entry);
        let tops = difference(other.top, self.top);
        let gap = entries.add(Pair(2.0 * tops.0, 2.0 * tops.1));
        let (near, far, gap) = if gap.0 >= 0.0 {
            (self, other, gap.neg())
        } else {
            (other, self, gap)
        };
        // What the gap's own sum may have dropped.
        let doubt = (entries.0.abs() + 2.0 * tops.0.abs()) * 2f64.powi(-102);
        let (sum, reach) = if gap.0 == 0.0 && doubt == 0.0 {
            (near.sum.add(far.sum), far.reach)
        } else if gap.0 + doubt < FAR {
            (near.sum, (far.sum.0.abs() + far.reach) * 2f64.powi(-860))
        } else if doubt < 2f64.powi(-40) {
            let term = exp_pair::<FMA>(gap);
            let part = far.sum.mul::<FMA>(term);
            let lack = part.0.abs() * (2.0 * doubt + 2.0 * STEP);
            let reach = far.reach * term.0 * (1.0 + 2f64.powi(-20));
            (near.sum.add(part), reach + lack)
        } else {
            (ZERO, f64::INFINITY)
        };
        let reach = near.reach + reach + sum.0.abs() * STEP + LEAST_SHOWN;
        let known = sum.0.is_finite() && reach.is_finite();
        Self {
            sum: if known { sum } else { ZERO },
            reach: if known { reach } else { f64::INFINITY },
            ..near
        }
    }

    /// The logarithm of its exponential in the slope of `x`, `x` itself where
    /// a sum is taken to it.
    #[inline(always)]
    fn depth(&self, x: Pair) -> Pair {
        difference(self.entry, self.top).add(difference(x, self.top))
    }

    /// More than its size beside a sum taken to `base`.
    #[inline(always)]
    fn size(&self, base: Pair) -> f64 {
        if self.nothing() {
            return 0.0;
        }
        if self.reach == f64::INFINITY {
            return f64::INFINITY;
        }
        let term = (self.depth(base).0 * (1.0 - 2f64.powi(-40))).exp();
        term * (self.sum.0.abs() + self.reach) * (1.0 + 2f64.powi(-40)) + LEAST_SHOWN
    }
}

/// `Σ_k g_k e^(base - t_k) / (1 + R_k)` over a run's prefixes from one of them
/// on, `t_k` their largest entries and `base` that of the first whose `g` is
/// not zero: the slope of an entry `x` in all of them is `e^(x - base)` of it.
#[derive(Clone, Copy)]
struct Tail {
    base: Pair,
    sum: Pair,
    /// How far rounding may have left `sum` from it, but for what is too
    /// faint: nothing while every step was exact.
    bound: f64,
    faint: Faint,
}

impl Tail {
    const NONE: Self = Self {
        base: ZERO,
        sum: ZERO,
        bound: 0.0,
        faint: Faint::NONE,
    };

    /// Whether it is nothing but what is too faint for a pair beside more.
    #[inline(always)]
    fn bare(&self) -> bool {
        self.sum.0 == 0.0 && self.bound == 0.0
    }

    /// The sum with the shares of `weight`'s prefixes, of which `prefix` is the
    /// first, and which come before all of those in it.
    #[inline(always)]
    fn with<const FMA: bool>(mut self, weight: &Weight, prefix: &Prefix) -> Self {
        let Carried { sum, error, slack } = weight.sum;
        let faint = weight.taken::<FMA>(prefix);
        if sum == 0.0 && slack == 0.0 && faint.nothing() {
            return self;
        }
        self.take_to::<FMA>(prefix.top);
        let whole = prefix.rest.add(ONE);
        let part = Pair(sum, error).div::<FMA>(whole);
        // Over one, two or four a pair's halves keep every digit, and over
        // another whole number a float's quotient says whether it does.
        let halved = whole.0.to_bits() << 12 == 0 && (error == 0.0 || error.abs() > 1e-290);
        let divided = halved || error == 0.0 && part.1 == 0.0;
        let kept = divided && prefix.drift == 0.0 && sum.abs() >= 2f64.powi(-900);
        let bound = if slack == 0.0 && (sum == 0.0 || kept) {
            0.0
        } else {
            part.0.abs() * (prefix.drift + 2f64.powi(-98)) + slack + LEAST_SHOWN
        };
        let carried = |Pair(sum, error), slack| Carried { sum, error, slack };
        let all = carried(self.sum, self.bound).merge_tracked(carried(part, bound));
        let Carried { sum, error, slack } = all.normal();
        (self.sum, self.bound) = (Pair(sum, error), slack);
        self.faint = self.faint.plus::<FMA>(faint.over::<FMA>(whole));
        self
    }

    /// The same sum taken to `base`, no larger than its own.
    #[inline(always)]
    fn take_to<const FMA: bool>(&mut self, base: Pair) {
        let before = std::mem::replace(&mut self.base, base);
        let d = difference(base, before);
        if d.0 == 0.0 || self.bare() {
            return;
        }
        if d.0 > DEEP {
            let term = exp_pair::<FMA>(d);
            self.sum = self.sum.mul::<FMA>(term);
            self.bound = self.bound * term.0 + self.sum.0.abs() * 2f64.powi(-95) + LEAST_SHOWN;
            return;
        }
        // All of it too small for a pair to hold beside what comes.
        self.faint = self.faint.plus::<FMA>(Faint {
            entry: before,
            top: before,
            sum: self.sum,
            reach: self.bound,
        });
        (self.sum, self.bound) = (ZERO, 0.0);
    }

    /// The slope of the entry `x`, no larger than `base`, rounded to `T`, or
    /// None where the bounds leave it in doubt.
    #[inline(always)]
    fn slope<T: Output, const FMA: bool>(&self, x: Pair) -> Option<T> {
        let faint = &self.faint;
        if self.bare() {
            return if faint.nothing() {
                Some(T::narrow(0.0))
            } else {
                scaled_slope::<T, FMA>(faint.sum, faint.reach, faint.depth(x))
            };
        }
        // How far the exact sum may lie from the pair either way.
        let reach = (self.bound + faint.size(self.base)) * (1.0 + 2f64.powi(-20));
        let d = difference(x, self.base);
        if d.0 == 0.0 && reach == 0.0 {
            return T::settle(self.sum.0, self.sum.1, 0.0);
        }
        let known = scaled_slope::<T, FMA>(self.sum, reach, d);
        if known.is_some() || faint.nothing() {
            return known;
        }
        // An exact pair on a halfway point is moved off it by the rest, and
        // one hardly larger than the rest holds it.
        if d.0 == 0.0 && self.bound == 0.0 {
            let above = match faint.side() {
                Side::Above => true,
                Side::Below => false,
                Side::Unknown => return None,
            };
            let known = T::beside_halfway(self.sum.0, self.sum.1, reach, above);
            if known.is_some() {
                return known;
            }
        }
        let depth = faint.depth(self.base);
        if depth.0 < FAR || faint.reach == f64::INFINITY {
            return None;
        }
        let term = exp_pair::<FMA>(depth);
        let part = faint.sum.mul::<FMA>(term);
        let sizes = part.0.abs() + self.sum.0.abs();
        let reach = self.bound + faint.reach * term.0 + sizes * 2f64.powi(-90);
        scaled_slope::<T, FMA>(self.sum.add(part), reach * 1.5 + LEAST_SHOWN, d)
    }
}

/// `e^d`, no more than one, times a number within `reach` of `sum`, rounded to
/// `T`, or None where that leaves it in doubt.
#[inline(always)]
fn scaled_slope<T: Output, const FMA: bool>(sum: Pair, reach: f64, d: Pair) -> Option<T> {
    let Pair(high, low) = sum;
    if d.0 == 0.0 && high != 0.0 {
        return settle::<T>(high, low, reach);
    }
    if high.abs() <= reach * (1.0 + 2f64.powi(-20)) {
        return None;
    }
    if d.0 < UNSEEN || high.abs() + reach < power_of_two(T::LEAST - 1) {
        // Or the sum is below half that value before its own factor.
        return Some(T::narrow(if high < 0.0 { -0.0 } else { 0.0 }));
    }
    // The split takes up to a thousand.
    let (term, power) = if d.0 < -1000.0 {
        let (half, power) = exp_split::<FMA>(Pair(d.0 * 0.5, d.1 * 0.5));
        (half.mul::<FMA>(half), 2 * power)
    } else {
        exp_split::<FMA>(d)
    };
    let value = sum.mul::<FMA>(term);
    let bound = reach * term.0 * (1.0 + 2f64.powi(-20)) + value.0.abs() * 2f64.powi(-92);
    finish::<T>(value, bound + LEAST_SHOWN, power)
}

/// The prefixes of a block of a run: room that [`running_slopes`] works in,
/// kept from one run to the next.
#[derive(Default)]
pub(crate) struct Prefixes(Vec<Prefix>);

/// The slope of each entry of a run in the log-sum-exps of the prefixes it is
/// in against the incoming `g`, the value of `T` nearest it, into `out`: `x`
/// and `g` by their places, no entry NaN or `+inf` and no `g` but finite. A sum
/// that cancels exactly is `+0`, and a slope too small to show a zero of its own
/// sign. The slope of a `-inf` is a sum of zeros, whose sign is that of theirs:
/// its place is left as it is, for the caller to fill.
pub(crate) fn running_slopes<T: Output>(
    out: &mut [T],
    x: &dyn Fn(usize) -> f64,
    g: &dyn Fn(usize) -> f64,
    Prefixes(prefixes): &mut Prefixes,
) {
    debug_assert!((0..out.len()).all(|at| x(at) < f64::INFINITY && g(at).is_finite()));
    // One build, without the fused multiply-add: the size of a second is
    // worth more than the fifth of the time it would save.
    let entry = |at: usize| Pair(x(at), 0.0);
    let then = |prefix: &mut Prefix, at: usize| *prefix = prefix.then::<false>(entry(at), DEEP);
    let (mut open, len) = (Vec::new(), out.len());
    // The sum over the prefixes after those alike the one at hand, `last` one
    // of these, and their `g`. An entry of `-inf` leaves its prefix the one
    // before it, and `own` holds their `g` until that comes.
    let (mut later, mut last, mut weight) = (Tail::NONE, Prefix::NONE, Weight::NONE);
    let (mut tail, mut own) = (later, Carried::default());
    backwards((len, prefixes), Prefix::NONE, &then, |at, prefix| {
        if prefix.count == 0 {
            // Nothing but `-inf` so far.
            return;
        }
        own = own.merge_tracked(Carried {
            sum: g(at),
            ..Carried::default()
        });
        let entry = entry(at);
        if entry.0 == f64::NEG_INFINITY {
            return;
        }
        if !prefix.alike(&last) {
            (later, last, weight) = (tail, *prefix, Weight::NONE);
        }
        let own = std::mem::take(&mut own).normal();
        weight.sum = weight.sum.merge_tracked(own).normal();
        tail = later.with::<false>(&weight, prefix);
        match tail.slope::<T, false>(entry) {
            Some(slope) => out[at] = slope,
            None => open.push(Open {
                at,
                side: tail.faint.side(),
            }),
        }
        weight = weight.past::<false>(prefix, entry);
    });
    if !open.is_empty() {
        let mut emit = |at: usize, slope: f64| out[at] = T::narrow(slope);
        exact_slopes(&entry, g, (len, &open), rounding::<T>(), &mut emit);
    }
}

/// Every state of a recurrence over `len` steps, from the last back, given to
/// `visit` with its step: `start` stands before the first, and `then` takes
/// one to that after the step it is given.
///
/// `states` holds those of one block of steps at a time, run forward again
/// from the one before it: a long run's take no more room than a block's.
fn backwards<S: Clone>(
    (len, states): (usize, &mut Vec<S>),
    start: S,
    then: &impl Fn(&mut S, usize),
    mut visit: impl FnMut(usize, &S),
) {
    const BLOCK: usize = 1 << 14;
    let (mut state, mut starts) = (start.clone(), Vec::new());
    for at in 0..len.saturating_sub(1) / BLOCK * BLOCK {
        then(&mut state, at);
        if (at + 1) % BLOCK == 0 {
            starts.push(state.clone());
        }
    }
    for first in (0..len).step_by(BLOCK).rev() {
        let mut state = starts.pop().unwrap_or_else(|| start.clone());
        states.clear();
        states.extend((first..len.min(first + BLOCK)).map(|at| {
            then(&mut state, at);
            state.clone()
        }));
        for (step, state) in states.iter().enumerate().rev() {
            visit(first + step, state);
        }
    }
}

/// A slope the pairs leave in doubt: its place, and to which `side` of the
/// rest of it what is too faint for them takes it.
#[derive(Clone, Copy)]
struct Open {
    at: usize,
    side: Side,
}

/// The slopes [`running_slopes`] leaves in doubt, those of `open`, from the end
/// of a run of `len` back, each given to `emit`: its positive and its negative
/// parts apart in limbs, one pass along the run for each count of them giving
/// all the slopes'.
///
/// Where each two entries are equal or far apart, a slope is a sum of the `g`
/// over whole numbers but for the products of the far ones' exponentials, and
/// so it is on a halfway point, or zero but for those, often: that sum lies on
/// one exactly or further from it than a count of limbs tells, and the first
/// of the products that do not cancel says to which side it is moved.
#[cold]
#[inline(never)]
fn exact_slopes(
    entry: &dyn Fn(usize) -> Pair,
    g: &dyn Fn(usize) -> f64,
    (len, open): (usize, &[Open]),
    quotient: Quotient,
    emit: &mut dyn FnMut(usize, f64),
) {
    // Entries after the last that has a `g` are in none of the sums.
    let len = (0..len).rfind(|&at| g(at) != 0.0).map_or(0, |at| at + 1);
    let mut doubts = Doubts {
        gaps: Gaps::of(entry, len),
        entry,
        g,
        len,
        open,
        quotient,
        cuts: Vec::new(),
    };
    let (mut digits, mut from) = (Digits::NONE, len);
    for (index, &Open { at, .. }) in open.iter().enumerate() {
        digits = (at..from).fold(digits, |digits, at| digits.with(g(at)));
        from = from.min(at);
        emit(at, doubts.slope(index, digits));
    }
}

/// The powers of two that the digits of a slope's `g` lie between, the least of
/// them and the one above the largest, and how many of these are not zero.
#[derive(Clone, Copy)]
struct Digits {
    count: i64,
    least: i64,
    top: i64,
}

impl Digits {
    const NONE: Self = Self {
        count: 0,
        least: i64::MAX / 4,
        top: Wide::TOP_OF_ZERO,
    };

    fn with(self, g: f64) -> Self {
        if g == 0.0 {
            return self;
        }
        let g = Wide::of(g.abs());
        Self {
            count: self.count + 1,
            least: self.least.min(g.e),
            top: self.top.max(g.top()),
        }
    }
}

/// What [`exact_slopes`] takes its slopes from: a run up to the last entry that
/// has a `g`, with its gaps as they are and as they have been cut so far.
struct Doubts<'a> {
    entry: &'a dyn Fn(usize) -> Pair,
    g: &'a dyn Fn(usize) -> f64,
    len: usize,
    open: &'a [Open],
    quotient: Quotient,
    gaps: Gaps,
    cuts: Vec<Cut>,
}

impl Doubts<'_> {
    /// A slope no larger than `2^BENEATH` is below half of every value there is.
    const BENEATH: f64 = -1080.0;

    /// The slope at `index` of the open ones, over the `g` of `digits`.
    fn slope(&mut self, index: usize, digits: Digits) -> f64 {
        let (side, nearest) = (self.open[index].side, self.gaps.nearest);
        let Digits { count, least, top } = digits;
        // The whole numbers the `g` are divided by, up to `2^places`, have a
        // common multiple below `2^divisors`.
        let places = i64::from(self.len.max(1).ilog2()) + 1;
        let divisors = (self.len as i64 * 3 / 2 + 1).min(places * count);
        // A sum over them that is neither zero nor on a halfway point lies
        // further than this below its terms from either.
        let enough = top - least + 2 * divisors + places + 70;
        if nearest > enough as f64 {
            // Where no product has to say to which side it is moved, the gaps
            // as they are; and otherwise cut to a few depths, to share them.
            let (depth, shown) = if side != Side::Unknown || nearest == f64::INFINITY {
                (None, enough)
            } else {
                let orders = (enough + 2 * divisors) as u64;
                let depth = 384 * orders.div_ceil(384).next_power_of_two() as i64;
                (Some(depth), i64::MAX)
            };
            let levels = LEVELS.partition_point(|&l| 64 * (l as i64) - 96 < shown);
            let levels = &LEVELS[..=levels.min(LEVELS.len() - 1)];
            let (slope, leading) = self.taken(index, depth, levels);
            if leading >= least - divisors - 8 {
                return slope;
            }
            // Zero but for the products, which are too small for any value.
            if (top + 2 * places) as f64 - nearest < Self::BENEATH {
                return match side {
                    Side::Below => -0.0,
                    Side::Above => 0.0,
                    Side::Unknown => slope * 0.0,
                };
            }
        }
        // The products of two gaps show in all the limbs but the most.
        let shown = side != Side::Unknown || self.gaps.deepest < Gaps::SHALLOW;
        let levels = &LEVELS[..LEVELS.len() - usize::from(shown)];
        self.taken(index, Some(Gaps::LOST), levels).0
    }

    /// The slope at `index` with the gaps cut to `depth`, at `levels`, and the
    /// place of its leading bit before its own exponential.
    fn taken(&mut self, index: usize, depth: Option<i64>, levels: &[usize]) -> (f64, i64) {
        let found = self.cuts.iter().position(|cut| cut.depth == depth);
        let cut = found.unwrap_or_else(|| {
            self.cuts.push(Cut {
                depth,
                heights: depth.map(|depth| self.gaps.heights(self.len, depth)),
                tails: Default::default(),
            });
            self.cuts.len() - 1
        });
        let cut = &self.cuts[cut];
        let Open { at, side } = self.open[index];
        let wides = |l: usize, put: &mut Put<'_>| {
            let level = LEVELS.partition_point(|&limbs| limbs < l);
            let tails = cut.tails[level].get_or_init(|| {
                let decays = Decays::new(self.entry, l + 1, cut.heights.as_deref());
                tails(&decays, self.g, (self.len, self.open))
            });
            let (top, parts) = &tails[index];
            let y = difference((self.entry)(*top), (self.entry)(at));
            let own = if -y.0 < UNSEEN {
                // Any other as far below every value would do.
                let mut own = Wide::of(1.0);
                own.e -= 3000;
                own
            } else {
                decay(y, l + 1)
            };
            for (part, sign) in parts.iter().zip([1.0, -1.0]) {
                put(&part.times(&own, l + 1), &[(sign, 0)], &[(1.0, 0)]);
            }
        };
        let slope = settled_at_levels(levels, &[], &wides, self.quotient, side);
        (slope, cut.leading(index))
    }
}

/// [`Tail`]s in limbs: the place of each one's base, its prefix's largest
/// entry, and the sums of its positive and of its negative parts.
type Tails = Vec<(usize, [Wide; 2])>;

/// The [`Tail`] at each of the places `open` of a run of `len`, in order, to
/// the limbs of `decays`.
fn tails(decays: &Decays<'_>, g: &dyn Fn(usize) -> f64, (len, open): (usize, &[Open])) -> Tails {
    let l = decays.limbs;
    let then = |prefix: &mut Limbs, _: usize| prefix.then(decays, Beside::All);
    let mut open = open.iter().map(|open| open.at).peekable();
    let mut tails = Vec::with_capacity(open.len());
    let mut parts = [Wide::of(0.0), Wide::of(0.0)];
    let mut base = None;
    // The `g` of the entries since the last that is not `-inf`.
    let mut own = Vec::new();
    backwards(
        (len, &mut Vec::new()),
        Limbs::none(),
        &then,
        |at, prefix| {
            let (Some(top), Some(_)) = (prefix.top, open.peek()) else {
                return;
            };
            if g(at) != 0.0 {
                own.push(([g(at), 1.0, 1.0, 1.0], 0));
                fold(&mut own);
            }
            if (decays.entry)(at).0 == f64::NEG_INFINITY {
                return;
            }
            if let Some(base) = base.replace(top).filter(|&base| base != top) {
                let term = decays.of(base, top, i64::MIN);
                parts = parts.each_ref().map(|part| part.times(&term, l));
            }
            let pieces = Total::of_scaled(&own).pieces();
            own.clear();
            if let Some(&(first, _)) = pieces.first() {
                let sum = pieces.iter().fold(Wide::of(0.0), |sum, &(piece, place)| {
                    let piece = Wide::pair(Pair(piece.abs(), 0.0), place, l);
                    sum.plus(&piece, false, l)
                });
                let part = &mut parts[usize::from(first < 0.0)];
                *part = part.plus(&prefix.share(&sum, l), false, l);
            }
            if open.next_if_eq(&at).is_some() {
                tails.push((top, parts.clone()));
            }
        },
    );
    tails
}

/// The gaps between neighbours among a run's entries but `-inf`, from the
/// least of them up.
struct Gaps {
    /// The entries' places, in that order.
    order: Vec<usize>,
    above: Vec<Pair>,
    /// The least gap that is not nothing and the largest one, in bits:
    /// infinite and nothing where there are none.
    nearest: f64,
    deepest: f64,
}

impl Gaps {
    /// Deeper than any gap that leaves something of a product it is in: the
    /// largest float over the least one, and a run's length.
    const LOST: i64 = 2200;

    /// The products of two gaps no deeper than this show in sixty-five limbs.
    const SHALLOW: f64 = 2000.0;

    /// As many limbs as any sum of a gap's is asked for in.
    const LIMBS: usize = LEVELS[LEVELS.len() - 1];

    fn of(entry: &dyn Fn(usize) -> Pair, len: usize) -> Self {
        let finite = (0..len).filter(|&at| entry(at).0 != f64::NEG_INFINITY);
        let order = ranked(finite.collect(), &|a, b| entry(a).0.total_cmp(&entry(b).0));
        let above: Vec<Pair> = (order.windows(2))
            .map(|pair| difference(entry(pair[1]), entry(pair[0])))
            .collect();
        let (nearest, deepest) = (above.iter().map(Self::bits).filter(|&bits| bits != 0.0))
            .fold((f64::INFINITY, 0.0), |(nearest, deepest), bits| {
                (bits.min(nearest), bits.max(deepest))
            });
        Self {
            order,
            above,
            nearest,
            deepest,
        }
    }

    /// So many bits as the exponential of a gap is below one, or the largest
    /// float for more.
    fn bits(gap: &Pair) -> f64 {
        (gap.0 * LOG2_E.0).min(f64::MAX)
    }

    /// Where each of the run's `len` places counts as lying when the gaps
    /// deeper than `depth` bits are cut to that and a little more: in the same
    /// order, and up to four times the least of them as many times it as they
    /// are, so that the products of a few are in the order they were in too.
    fn heights(&self, len: usize, depth: i64) -> Vec<Height> {
        let deep = |gap: &Pair| Some(Self::bits(gap)).filter(|&bits| bits > depth as f64);
        let sizes: Vec<f64> = self.above.iter().filter_map(deep).collect();
        let order = ranked((0..sizes.len()).collect(), &|a, b| {
            sizes[a].total_cmp(&sizes[b])
        });
        let mut cut: Vec<(f64, i64)> = Vec::new();
        for size in order.into_iter().map(|at| sizes[at]) {
            let (least, (last, bits)) = match (cut.first(), cut.last()) {
                (Some(first), Some(&last)) => (first.0, last),
                _ => (size, (0.0, 0)),
            };
            if size != last {
                let scaled = (size / least).min(4.0) * depth as f64;
                cut.push((size, (scaled as i64).max(bits + 96)));
            }
        }
        let zero = Height {
            nats: Wide::of(0.0),
            bits: 0,
        };
        let mut heights = vec![zero; len];
        for (pair, gap) in self.order.windows(2).zip(&self.above) {
            let mut height = heights[pair[0]].clone();
            if let Some(size) = deep(gap) {
                let at = cut.partition_point(|&(cut, _)| cut < size);
                height.bits += cut[at].1;
            } else {
                let gap = Wide::pair(*gap, 0, Self::LIMBS);
                height.nats = height.nats.plus(&gap, false, Self::LIMBS);
            }
            heights[pair[1]] = height;
        }
        heights
    }
}

/// A run with its gaps cut to one depth, or as they are, and its [`Tails`] at
/// the levels they have been asked for.
struct Cut {
    depth: Option<i64>,
    heights: Option<Vec<Height>>,
    tails: [OnceCell<Tails>; LEVELS.len()],
}

impl Cut {
    /// The place just above the leading bit of the sum of a tail's parts, at
    /// the last level there is of it.
    fn leading(&self, index: usize) -> i64 {
        let tails = self.tails.iter().rev().find_map(OnceCell::get);
        tails.map_or(Wide::TOP_OF_ZERO, |tails| {
            let [above, below] = &tails[index].1;
            above.apart(below, Gaps::LIMBS).0.top()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::wide::pair_of;
    use super::*;

    fn slopes(x: &[f64], g: &[f64]) -> Vec<f64> {
        let mut out = vec![f64::NAN; x.len()];
        running_slopes::<f64>(&mut out, &|at| x[at], &|at| g[at], &mut Prefixes::default());
        out
    }

    #[test]
    fn equal_entries_share_every_prefix_evenly() {
        // The slope of the `i`-th is `Σ_{k ≥ i} g_k / (k + 1)`: whole numbers
        // over 27720, the least one that 1 to 12 divide.
        let g = [
            3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0, -6.0, 5.0, 3.0, -5.0, 8.0,
        ];
        let mut sum = 0i64;
        let mut want: Vec<f64> = (0..g.len() as i64)
            .rev()
            .map(|k| {
                sum += g[k as usize] as i64 * (27720 / (k + 1));
                sum as f64 / 27720.0
            })
            .collect();
        want.reverse();
        assert_eq!(slopes(&[-7.25; 12], &g), want);
    }

    #[test]
    fn entries_left_out_take_from_the_shares_of_their_prefixes() {
        // Prefixes with none, one and two entries left out, from the last
        // back: the third loses two parts of -3, the second one part of 1.
        let entries = [0.0, -80.0, -80.0].map(|x| Pair(x, 0.0));
        let mut prefix = Prefix::NONE;
        let prefixes = entries.map(|entry| {
            prefix = prefix.then::<false>(entry, DEEP);
            prefix
        });
        assert!(prefixes.iter().all(|prefix| prefix.alike(&prefixes[0])));
        let mut weight = Weight::NONE;
        let sums = [2, 1, 0].map(|at| {
            weight.sum.sum += [2.0, 1.0, -3.0][at];
            let taken = weight.taken::<false>(&prefixes[at]);
            weight = weight.past::<false>(&prefixes[at], entries[at]);
            assert_eq!((taken.entry, taken.top), (entries[1], ZERO));
            assert_eq!(taken.side(), Side::Above);
            taken.sum
        });
        assert_eq!(sums, [6.0, 5.0, 5.0].map(|sum| Pair(sum, 0.0)));
        assert_eq!(weight.sum.sum, 0.0);
    }

    #[test]
    fn what_is_too_faint_adds_up_whatever_it_is_taken_to() {
        let faint = |entry: f64, top: f64, sum: f64| Faint {
            entry: Pair(entry, 0.0),
            top: Pair(top, 0.0),
            sum: Pair(sum, 0.0),
            reach: 0.0,
        };
        // `e^(entry - 2 top)`: `e^-2` of one a top further up.
        let one = faint(-1e9, 0.0, 1.0);
        for (other, want) in [
            (faint(-1e9, 1.0, -5.0), 1.0 - 5.0 * (-2f64).exp()),
            (faint(-1e9 - 3.0, 0.0, 7.0), 1.0 + 7.0 * (-3f64).exp()),
            (faint(-1e30, 0.0, -1e200), 1.0),
            (faint(f64::MIN, 0.0, -1e200), 1.0),
        ] {
            for both in [one.plus::<false>(other), other.plus::<false>(one)] {
                assert!((both.sum.0 - want).abs() < 1e-15, "{want}");
                assert!(both.reach < 1e-20);
                assert_eq!(both.side(), Side::Above);
                assert_eq!((both.entry, both.top), (one.entry, one.top));
            }
        }
        // As large either way, or past what floats hold: no side is known.
        let less = one.plus::<false>(faint(-1e9, 0.0, -1.0));
        assert_eq!(less.side(), Side::Unknown);
        let much = faint(-1e9, 0.0, f64::MAX);
        let much = much.plus::<false>(much).plus::<false>(one);
        assert_eq!(much.side(), Side::Unknown);
        assert_eq!(much.size(ZERO), f64::INFINITY);
    }

    #[test]
    fn a_zero_has_the_sign_of_what_is_too_small_to_show() {
        // The first entry has `1 - 2 / (1 + a) + 1 / (1 + a + b)` for a tiny
        // `a` and a far smaller `b`: above zero by `a`.
        let deep = [0.0, -1e9, -2e9];
        let up = slopes(&deep, &[1.0, -2.0, 1.0]);
        let down = slopes(&deep, &[-1.0, 2.0, -1.0]);
        assert_eq!((up[0].to_bits(), down[0].to_bits()), (0, 1 << 63));
        // An exact zero, though the prefixes leave an entry out: the last
        // entry is `-inf`, whose place is not written.
        let none = slopes(&[0.5, -1e9, f64::NEG_INFINITY], &[0.0, 1.0, -1.0]);
        assert_eq!((none[0].to_bits(), none[1].to_bits()), (0, 0));
        assert!(none[2].is_nan());
    }

    /// `Σ_k g_k / (1 + R_k)` over a run's prefixes from its place `at` on, for
    /// entries of zero and masked ones, whose exponentials count for `1 /
    /// EACH`: over the product of the divisors, `EACH` times each.
    fn over_all(masked: &[bool], g: &[i128], at: usize) -> (i128, i128) {
        const EACH: i128 = 1_000_000;
        let mut whole = 0;
        let divisors: Vec<i128> = (masked.iter())
            .map(|&masked| {
                whole += if masked { 1 } else { EACH };
                whole
            })
            .collect();
        let product: i128 = divisors[at..].iter().product();
        let sum = (g.iter().zip(&divisors).skip(at)).map(|(g, divisor)| g * (product / divisor));
        (sum.sum::<i128>() * EACH, product)
    }

    #[test]
    fn a_mask_gives_a_zero_the_side_of_the_first_product_that_stays() {
        // Every pattern of `g` over a run that a mask lies in, two ways: the
        // products of the masked entries' exponentials are nothing in any
        // float64 at one depth, and by far the largest first at both.
        const G: [i128; 4] = [-2, -1, 1, 2];
        let mut zeros = 0;
        for pattern in 0..256 {
            let g: [i128; 4] = std::array::from_fn(|at| G[pattern >> (2 * at) & 3]);
            for masked in [[false, true, true, true], [false, false, true, true]] {
                let out = [-1e9, -3e38].map(|mask| {
                    let x = masked.map(|masked| if masked { mask } else { 0.0 });
                    slopes(&x, &g.map(|g| g as f64))
                });
                assert_eq!(out[0], out[1]);
                for (at, _) in masked.iter().enumerate().filter(|(_, masked)| !**masked) {
                    let (sum, product) = over_all(&masked, &g, at);
                    // Quarters and thirds of a few whole numbers, or nothing.
                    let near = (sum as f64 / product as f64 * 12.0).round() / 12.0;
                    let want = if near == 0.0 {
                        sum.signum() as f64 * 0.0
                    } else {
                        near
                    };
                    zeros += usize::from(want == 0.0);
                    for out in &out {
                        assert!((out[at] - want).abs() < 1e-15, "{masked:?} {g:?} at {at}");
                        let side = out[at].is_sign_negative() == want.is_sign_negative();
                        assert!(side || want != 0.0, "{masked:?} {g:?} at {at}");
                    }
                }
            }
        }
        assert_eq!(zeros, 84);
    }

    /// The first entry's slope in runs whose sums over their first entries,
    /// zeros, are halfway between two values, `half` half their gap at one, and
    /// that end with `mask` once or twice.
    fn at_halfway<T: Output>(half: f64, mask: f64) -> Vec<f64> {
        let (up, down) = (1.0 + 2.0 * half, 1.0);
        let runs: [(usize, &[f64]); 6] = [
            // `1 + 3 half` and `1 + half`, the last share below what it is
            // with no mask in its prefix.
            (1, &[down, 3.0 * half]),
            (1, &[up, -half]),
            // The same with thirds and sixths, which no float is.
            (6, &[down, 0.0, half, 0.0, 0.0, half, 15.0 * half]),
            (6, &[up, 0.0, -half, 0.0, 0.0, -half, -3.0 * half]),
            // What the first mask in each does cancels, twice the first alone
            // against the two together: they do not cancel in squares.
            (1, &[down, 6.0 * half, -3.0 * half]),
            (1, &[up, -2.0 * half, half]),
        ];
        let slope = |&(zeros, g): &(usize, &[f64])| {
            let mut out = vec![T::narrow(f64::NAN); g.len()];
            let x = |at: usize| if at < zeros { 0.0 } else { mask };
            running_slopes::<T>(&mut out, &x, &|at| g[at], &mut Prefixes::default());
            out[0].widen()
        };
        runs.iter().map(slope).collect()
    }

    #[test]
    fn a_mask_moves_a_halfway_point_to_its_side() {
        let eps = [f64::from(f32::EPSILON), f64::EPSILON];
        for mask in [
            -75.0,
            -100.0,
            -300.0,
            -1e4,
            -1e9,
            f64::from(f32::MIN),
            f64::MIN,
        ] {
            let slopes = at_halfway::<f32>(eps[0] / 2.0, mask);
            assert_eq!(slopes, [1.0 + eps[0]; 6], "float32 {mask}");
            let slopes = at_halfway::<f64>(eps[1] / 2.0, mask);
            assert_eq!(slopes, [1.0 + eps[1]; 6], "float64 {mask}");
        }
        // Nothing moves them where the masked entries are none at all.
        let even = |eps: f64| [1.0 + 2.0 * eps, 1.0].repeat(3);
        let none = f64::NEG_INFINITY;
        assert_eq!(at_halfway::<f32>(eps[0] / 2.0, none), even(eps[0]));
        assert_eq!(at_halfway::<f64>(eps[1] / 2.0, none), even(eps[1]));
    }

    #[test]
    fn deep_gaps_keep_their_order_and_shallow_ones_their_size() {
        // Gaps of 1, `1e9 - 1`, `2e9`, 2 and `3e10 - 2`.
        let x = [3e9, 0.0, 1e9, 1.0, 3e9 + 2.0, 3.3e10, f64::NEG_INFINITY];
        let gaps = Gaps::of(&|at| Pair(x[at], 0.0), x.len());
        assert_eq!(gaps.nearest, LOG2_E.0);
        assert_eq!(gaps.deepest, (3e10 - 2.0) * LOG2_E.0);
        let heights = gaps.heights(x.len(), 400);
        let above = |i: usize, j: usize| {
            let [upper, lower] = [i, j].map(|at| &heights[at]);
            let nats = upper.nats.plus(&lower.nats, true, Gaps::LIMBS);
            (pair_of(&nats, false).0, upper.bits - lower.bits)
        };
        assert_eq!((above(3, 1), above(4, 0)), ((1.0, 0), (2.0, 0)));
        let deep = [above(2, 3), above(0, 2), above(5, 4)];
        assert_eq!(deep, [400, 800, 1600].map(|bits| (0.0, bits)));
    }

    #[test]
    fn every_state_comes_back_from_the_last() {
        let len = 2 * (1 << 14) + 5;
        let mut next = len;
        backwards(
            (len, &mut Vec::new()),
            0usize,
            &|sum, step| *sum += step,
            |step, &sum| {
                next -= 1;
                assert_eq!((step, sum), (next, step * (step + 1) / 2));
            },
        );
        assert_eq!(next, 0);
    }

    #[test]
    fn slopes_that_cancel_across_a_long_run_are_an_exact_zero() {
        // One entry in a hundred, all of them alike, over two of the blocks a
        // run is taken in: `1 / 57 - 3 / 171`, neither of them a float.
        const EACH: usize = 100;
        let [early, near, far] = [50, 57, 171].map(|count| (count - 1) * EACH);
        let len = far + 3 * EACH;
        let (mut x, mut g) = (vec![f64::NEG_INFINITY; len], vec![0.0; len]);
        for at in (0..len).step_by(EACH) {
            x[at] = -0.5;
        }
        (g[early], g[near], g[far]) = (2.0, 1.0, -3.0);
        for (at, slope) in slopes(&x, &g).into_iter().enumerate().step_by(EACH) {
            let want = match at {
                _ if at <= early => 2.0 / 50.0,
                _ if at <= near => 0.0,
                _ if at <= far => -1.0 / 57.0,
                _ => 0.0,
            };
            assert_eq!(slope.to_bits(), f64::to_bits(want), "at {at}");
        }
    }
}
