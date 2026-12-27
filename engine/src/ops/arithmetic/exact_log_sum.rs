// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The logarithm of a sum of exponentials, of a slice's entries and of each
//! of a run's prefixes, rounded once, and the slopes of the running ones
//! ([`running_slopes`]).
//!
//! For `m` the largest of the entries and `R` the sum of the others'
//! exponentials `e^(z - m)`, the logarithm is `m + log1p(R)`: `R` a pair of
//! floats from the exact differences, its logarithm another, and `m` exact --
//! an integer past 2^53 as the two floats it is the sum of -- so that their
//! sum is rounded once wherever a bound on what the pairs lack settles it.
//! Where `m` and `log1p(R)` cancel, as they do for normalised log-probabilities,
//! or meet near a halfway point, `R` is taken in limbs of 64 bits, as many as
//! that takes.
//!
//! Along a run the two are carried from entry to entry ([`Prefix`]), and in
//! limbs so too (`exact_log_sum_limbs.rs`).

use super::Output;
use super::carried::settle;
use super::exponentials::{ExpSum, FAR, exp_rest, left_out};
use super::levels::{Put, Side, settled_at_levels};
use super::nearest::{Quotient, rounding};
use super::wide::{Wide, log1p_wide_any};
use crate::ops::arithmetic::extended::{self, Pair, exp_pair, ln_1p, ln_1p_pair_any_cpu};
use std::cell::{OnceCell, RefCell};

#[path = "exact_log_sum_limbs.rs"]
mod limbs;
use self::limbs::{Beside, Decays, LEVELS, Limbs, decay, difference};

#[path = "exact_log_sum_slope.rs"]
mod slope;

pub(crate) use self::slope::{Prefixes, running_slopes};

const ZERO: Pair = Pair(0.0, 0.0);

const ONE: Pair = Pair(1.0, 0.0);

/// `lead + log1p(R)` rounded to `T`, `lead` exact and `R` above zero: from
/// `log`, within `bound` of `log1p(R)`, where that settles it, and otherwise
/// from `others`, which gives `R` to as many limbs as it is asked for.
/// `depth` gives a bound on the logarithm of `R`.
#[inline(always)]
fn raised<T: Output>(
    lead: Pair,
    (log, bound): (Pair, f64),
    depth: &dyn Fn() -> f64,
    others: &dyn Fn(usize) -> Wide,
) -> T {
    let Pair(value, rest) = lead.add(log);
    // The sum's two roundings, each of parts 2^-52 of it in size.
    let reach = bound + value.abs() * 2f64.powi(-103);
    settle::<T>(value, rest, reach)
        // Past a halfway point by a logarithm too small to tell from it.
        .or_else(|| T::beside_halfway(lead.0, lead.1, log.0 + reach, true))
        .unwrap_or_else(|| {
            // `R` below half the least value there is, above a zero.
            if lead.0 == 0.0 && depth() < 0.7 * f64::from(T::LEAST - 1) {
                return T::narrow(0.0);
            }
            T::narrow(exactly(lead, others, rounding::<T>()))
        })
}

/// [`raised`] where the pairs leave it in doubt. It is never on a halfway
/// point itself, as `e` to a rational power is no sum of such powers.
#[cold]
#[inline(never)]
fn exactly(lead: Pair, others: &dyn Fn(usize) -> Wide, quotient: Quotient) -> f64 {
    let wides = |l: usize, put: &mut Put<'_>| {
        put(&log1p_wide_any(&others(l), l), &[(1.0, 0)], &[(1.0, 0)]);
    };
    let lead = [lead.0, lead.1].map(|part| ([part, 1.0, 1.0, 1.0], 0));
    settled_at_levels(&LEVELS, &lead, &wides, quotient, Side::Unknown)
}

/// The logarithm of one exponential alone, `lead` itself: `+0` for either
/// zero.
#[inline(always)]
fn alone<T: Output>(lead: Pair) -> T {
    T::settle(lead.0 + 0.0, lead.1, 0.0).unwrap_or_else(|| T::narrow(lead.0))
}

/// The logarithm of the sum of a slice's exponentials `e^(z - m)`, `m` the
/// largest of its entries, which is finite: `log1p(R)`, `R` the sum of all of
/// them but the one at `top`, where `m` stands first.
pub(crate) struct LogSum<'a> {
    z: &'a [f64],
    m: f64,
    top: Option<usize>,
    log: Pair,
    /// How far `log` may be from it: nothing where there are no others.
    bound: f64,
}

impl<'a> LogSum<'a> {
    /// That of `z`, whose largest entry `m` stands first at `top`: nowhere for
    /// none, where every one of them counts towards `R`.
    pub(crate) fn of(z: &'a [f64], (m, top): (f64, Option<usize>)) -> Self {
        Self::of_rest(z, (m, top), exp_rest(z, m, top))
    }

    /// From `rest`, the sum [`exp_rest`] gives of the slice's others, or that
    /// of its parts joined.
    pub(crate) fn of_rest(z: &'a [f64], (m, top): (f64, Option<usize>), rest: ExpSum) -> Self {
        let (log, bound) = rest.log1p(ln_1p_pair_any_cpu);
        Self {
            z,
            m,
            top,
            log,
            bound,
        }
    }

    /// The value of `T` nearest the sum of `lead`, an exact number, and the
    /// logarithm: with `m` for it, the slice's own log-sum-exp.
    pub(crate) fn added_to<T: Output>(&self, lead: Pair) -> T {
        if self.bound == 0.0 {
            return alone(lead);
        }
        let depth = || (self.z.len() as f64).ln() - self.nearest();
        raised(lead, (self.log, self.bound), &depth, &|l| self.others(l))
    }

    /// How far below `m` each of the others lies.
    fn depths(&self) -> impl Iterator<Item = Pair> + '_ {
        (self.z.iter().enumerate())
            .filter(|&(j, &x)| Some(j) != self.top && x != f64::NEG_INFINITY)
            .map(|(_, &x)| difference(Pair(self.m, 0.0), Pair(x, 0.0)))
    }

    /// How far the nearest of them does.
    fn nearest(&self) -> f64 {
        self.depths().fold(f64::INFINITY, |least, y| least.min(y.0))
    }

    /// `R` to `l` limbs. The entries so far below the nearest that all of
    /// them together would not show in it are left out.
    fn others(&self, l: usize) -> Wide {
        let reach = self.nearest() + 0.7 * (64 * l + 64) as f64;
        (self.depths().filter(|y| y.0 <= reach)).fold(Wide::of(0.0), |sum, y| {
            sum.plus(&decay(y, l + 1), false, l + 1)
        })
    }
}

/// A prefix of a run: the largest of its entries, exactly, and the sum of the
/// others' exponentials, each taken to that one.
#[derive(Clone, Copy)]
struct Prefix {
    /// `-inf` before any entry but `-inf`, and NaN or `+inf` from the first
    /// of those on.
    top: Pair,
    rest: Pair,
    /// How far `rest` may be from the sum, of itself: nothing while all it
    /// holds are ones.
    drift: f64,
    /// The entries but `-inf` so far, how many of them `rest` leaves out for
    /// lying too deep, and the exponentials of those.
    count: usize,
    far: usize,
    left: Left,
}

/// An exponential, a sum and a product of pairs are within this of themselves
/// together.
const STEP: f64 = 1.0 / (1u128 << 97) as f64;

/// The sum of exponentials that a [`Prefix`] leaves out of its rest, taken to
/// the largest of them: that one exactly, and the sum within [`STEP`] of itself
/// for each it holds.
#[derive(Clone, Copy)]
struct Left {
    most: Pair,
    sum: Pair,
}

impl Left {
    const NONE: Self = Self {
        most: Pair(f64::NEG_INFINITY, 0.0),
        sum: ZERO,
    };

    /// The two sums as one, `other` not empty.
    #[inline(always)]
    fn with<const FMA: bool>(self, other: Self) -> Self {
        let d = difference(other.most, self.most);
        if d.0 == 0.0 {
            let sum = self.sum.add(other.sum);
            return Self { sum, ..self };
        }
        let (high, low, d) = if d.0 > 0.0 {
            (other, self, d.neg())
        } else {
            (self, other, d)
        };
        let mut sum = high.sum;
        if d.0 > FAR {
            sum = sum.add(low.sum.mul::<FMA>(exp_pair::<FMA>(d)));
        }
        Self {
            most: high.most,
            sum,
        }
    }
}

impl Prefix {
    const NONE: Self = Self {
        top: Pair(f64::NEG_INFINITY, 0.0),
        rest: ZERO,
        drift: 0.0,
        count: 0,
        far: 0,
        left: Left::NONE,
    };

    /// The prefix with `entry` taken in: its exponential added to the rest,
    /// or, where it is a new largest, all of them so far taken down to it --
    /// but for those that lie `deep` or deeper below the largest.
    #[inline(always)]
    fn then<const FMA: bool>(self, entry: Pair, deep: f64) -> Self {
        if self.top.0.is_nan() || entry.0.is_nan() {
            let top = Pair(f64::NAN, 0.0);
            return Self { top, ..self };
        }
        if self.top.0 == f64::INFINITY || entry.0 == f64::NEG_INFINITY {
            return self;
        }
        if entry.0 == f64::INFINITY || self.top.0 == f64::NEG_INFINITY {
            return Self {
                top: entry,
                count: 1,
                ..Self::NONE
            };
        }
        let d = difference(entry, self.top);
        let larger = d.0 > 0.0;
        // The smaller of the two below the larger.
        let d = if larger { d.neg() } else { d };
        let mut next = self;
        next.count += 1;
        if larger {
            next.top = entry;
        }
        if d.0 == 0.0 {
            next.rest = self.rest.add(ONE);
            next.drift += if self.drift == 0.0 { 0.0 } else { STEP };
        } else if d.0 > deep {
            let term = exp_pair::<FMA>(d);
            next.rest = if larger {
                self.rest.add(ONE).mul::<FMA>(term)
            } else {
                self.rest.add(term)
            };
            next.drift += STEP;
        } else if larger {
            next.left = self.left.with::<FMA>(Left {
                most: self.top,
                sum: self.rest.add(ONE),
            });
            (next.rest, next.drift, next.far) = (ZERO, 0.0, self.count);
        } else {
            next.left = self.left.with::<FMA>(Left {
                most: entry,
                sum: ONE,
            });
            next.far += 1;
        }
        next
    }

    /// Its log-sum-exp rounded to `T`, from `log`, the pair `log1p(rest)`,
    /// and where that leaves it in doubt from `others`, as [`raised`] does.
    #[inline(always)]
    fn rounded<T: Output>(&self, log: Pair, others: &dyn Fn(usize) -> Wide) -> T {
        if !self.top.0.is_finite() {
            return T::narrow(self.top.0);
        }
        if self.count == 1 {
            return alone(self.top);
        }
        // `log1p` moves by less than `rest` does, and of itself by less.
        let bound = log.0 * (self.drift + 2f64.powi(-95)) + left_out(self.far);
        let depth = || {
            if self.rest.0 == 0.0 {
                self.left.sum.0.ln() + difference(self.left.most, self.top).0
            } else {
                0.0
            }
        };
        raised(self.top, (log, bound), &depth, others)
    }
}

/// The log-sum-exps of the prefixes of a slab's runs, `inner` of them side by
/// side, `entry` giving the entry at a place of the slab, exactly: each the
/// value of `T` nearest the exact one.
pub(crate) fn running_log_sums<T: Output>(
    out: &mut [T],
    entry: &dyn Fn(usize) -> Pair,
    inner: usize,
) {
    let len = out.len() / inner.max(1);
    let doubtful: OnceCell<Vec<Doubtful>> = OnceCell::new();
    let emit: &mut dyn FnMut(usize, usize, &Prefix, Pair) = &mut |step, run, prefix, log| {
        out[step * inner + run] = prefix.rounded(log, &|l| {
            let runs = doubtful.get_or_init(|| (0..inner).map(|_| Doubtful::default()).collect());
            runs[run].others(&|at| entry(at * inner + run), step + 1, l)
        });
    };
    extended::fused!(
        prefixes(
            len: usize,
            inner: usize,
            entry: &dyn Fn(usize) -> Pair,
            emit: &mut dyn FnMut(usize, usize, &Prefix, Pair),
        ) -> ()
    )
}

/// The prefixes of a slab's runs, a row of them at a time, each given to
/// `emit` by its row and its run, with `log1p` of its rest.
fn prefixes<const FMA: bool>(
    len: usize,
    inner: usize,
    entry: &dyn Fn(usize) -> Pair,
    emit: &mut dyn FnMut(usize, usize, &Prefix, Pair),
) {
    let mut runs = vec![Prefix::NONE; inner];
    for step in 0..len {
        for (run, prefix) in runs.iter_mut().enumerate() {
            *prefix = prefix.then::<FMA>(entry(step * inner + run), FAR);
            emit(step, run, prefix, ln_1p::<FMA>(prefix.rest));
        }
    }
}

/// A run some of whose prefixes the pairs leave in doubt: for each count of
/// limbs asked for, how far along it has been taken in them.
#[derive(Default)]
struct Doubtful(RefCell<Vec<(usize, Limbs)>>);

impl Doubtful {
    /// The others' sum of the prefix of `steps` entries to `l` limbs, `steps`
    /// no fewer than when these limbs were last asked for.
    fn others(&self, entry: &dyn Fn(usize) -> Pair, steps: usize, l: usize) -> Wide {
        let mut levels = self.0.borrow_mut();
        let found = levels.iter().position(|&(limbs, _)| limbs == l);
        let level = found.unwrap_or_else(|| {
            levels.push((l, Limbs::none()));
            levels.len() - 1
        });
        let (prefix, decays) = (&mut levels[level].1, Decays::new(entry, l + 1, None));
        while prefix.steps < steps {
            prefix.then(&decays, Beside::Others);
        }
        prefix.others(l + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sums(x: &[f64]) -> Vec<f64> {
        let mut out = vec![f64::NAN; x.len()];
        running_log_sums::<f64>(&mut out, &|at| Pair(x[at], 0.0), 1);
        out
    }

    #[test]
    fn a_prefix_is_that_of_its_entries_whatever_their_order() {
        let x = [-0.75, 2.5, -30.0, 2.5, -700.0, 1.0];
        let rows = [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [2, 0, 4, 5, 3, 1]];
        let last = |order: [usize; 6]| sums(&order.map(|at| x[at]))[5];
        assert_eq!(rows.map(last), [last(rows[0]); 3]);
        // `log(2 e^2.5 (1 + ...))`, of the other entries one near enough.
        let rest = (1f64 - 2.5).exp() + (-0.75f64 - 2.5).exp();
        assert!((last(rows[0]) - (2.5 + (2.0 + rest).ln())).abs() < 1e-12);
    }

    #[test]
    fn a_whole_number_past_the_floats_is_read_in_two_parts() {
        // `2^53 + 1`, a halfway point, alone and beside an exponential.
        let entries = [Pair(2f64.powi(53), 1.0), Pair(0.0, 0.0)];
        let mut out = [0.0; 2];
        running_log_sums::<f64>(&mut out, &|at| entries[at], 1);
        assert_eq!(out, [2f64.powi(53), 2f64.powi(53) + 2.0]);
        let slice = [0.0, -2f64.powi(53)];
        let sum = LogSum::of(&slice, (0.0, Some(0)));
        assert_eq!(sum.added_to::<f64>(entries[0]), out[1]);
        assert_eq!(sum.added_to::<f64>(ZERO).to_bits(), 0);
    }
}
