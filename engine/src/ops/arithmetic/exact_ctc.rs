// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Connectionist temporal classification's loss and its slopes, rounded once.
//!
//! A sample's loss is `-log P`, `P` the sum over the paths that collapse to
//! its target of the product of each path's probabilities `e^x`, `x` the log
//! probabilities. A class is live at step `t` where some path through
//! probabilities above zero holds it there. With `m_t` the largest of step
//! `t`'s on its live classes, `d = x - m_t` each one's exact difference from
//! it, and a factor of zero for every class that is not live,
//! `P = e^(Σ m_t) P'` for `P'` the same sum over the factors `e^d`, none
//! above one, so that `-log P = -Σ m_t - log P'`. Its slope in `x_t` of a
//! class `k` is `-N / D`: `N` the sum of `α_t(s) β_t(s)` over the positions
//! `s` of the extended target that hold `k`, `D` that over all of them, and
//! `α` and `β` the recursions over the factors forwards and backwards. Every
//! term of every sum is positive, so that nothing cancels. A step all paths
//! cross on one class has a factor of one there, so that a target only one
//! path spells is a sum of log probabilities, and that class's slope is
//! `-g / n` and every other's zero, outright.
//!
//! Each share is a pair of floats in `[1, 2)` times a power of two of its
//! own, which no product over thousands of steps leaves. A step of either
//! recursion adds at most `1.5 2^-100` of a share to what it may lack -- the
//! factor's 2^-100, its product's 2^-103 and two sums' 2^-104 each -- so that
//! `P'` is within `(T + 2) 2^-99` of itself over `T` steps, and a slope's
//! `N` and `D` within `(2T + 1) 2^-100 + W 2^-103` for `W` positions. Where
//! that settles which value of the output's dtype lies nearest, that is the
//! value. Where it does not, each share is held between two numbers of 64
//! bit limbs that bound it, at more limbs until both ends of the value round
//! alike; and where every factor is one or zero the shares are counts of
//! paths, whole numbers the limbs hold exactly, so that a slope on the
//! halfway point between two values rounds as that. A slope that two bounds
//! cannot part from a halfway point by the last level, as only one on it
//! stays, is the even value beside it.
//!
//! A difference below `-2^34`, a probability `e^-2^34` of its step's largest
//! or less, as where a class is masked with a huge negative log probability,
//! is a factor of zero: the paths through such factors add at most
//! `3^T e^-2^34` to `P'`, which the bounds take in where it lies 1200 bits
//! below what the other paths make of it. Where it may not -- every path
//! needs such a factor, say --, where a log probability the target uses is
//! NaN or `+∞`, or where a sample has `2^25` steps or more, past which the
//! powers of two of its shares might leave 63 bits, the sample is the float64
//! recursion's in the log domain: NaN for a NaN, and otherwise each step
//! rounding at the size of its log probabilities `x`, so that over `T` steps
//! a slope may be off by some `T |x| 2^-53` of itself.

use super::divergence::{fold, ln_pair};
use super::entropy::{LIMBS, Rounding};
use super::softmax::log1p_wide_any;
use super::wide::{
    Bracket, Span, Wide, bracketed, exp_wide, log_2_wide, quotient, scaled_exp_any, zero,
};
use super::{Carried, Total, carried_with, power_of_two, two_sum};
use crate::ops::arithmetic::extended::{LN_2, Pair};
use crate::ops::map::par_map_indexed;
use std::ops::Range;

/// Below this difference from its step's largest, a factor is taken as zero.
const TINY: f64 = -17_179_869_184.0;

/// `e^TINY` lies below `2^-TINY_BITS`: `2^34 log2(e)` is 24785312074.88.
const TINY_BITS: i64 = 24_785_312_074;

/// From this many steps a sample is the float64 recursion's: two shares'
/// powers of two, each above `-TINY_BITS` a step, stay above a quarter of
/// `i64`'s least, which a wide number keeps for zero.
const LONG: usize = 1 << 25;

/// The float64 recursion in the log domain: a sample's loss and, when asked,
/// its slopes, from its log probabilities, its extended target, its steps and
/// its classes.
pub(crate) type Fallback = fn(&[f64], &[usize], usize, usize, bool) -> (f64, Vec<f64>);

/// A batch as the recursions read it.
pub(crate) struct Batch<'a> {
    /// Each sample's log probabilities, `steps` rows of `classes`, one sample
    /// after another.
    pub(crate) planes: &'a [f64],
    pub(crate) steps: usize,
    pub(crate) classes: usize,
    /// Each sample's target with a blank before, between and after its
    /// symbols, and the steps of its input.
    pub(crate) extended: &'a [Vec<usize>],
    pub(crate) lengths: &'a [usize],
    /// What each sample's loss is divided by -- one, or for a mean its
    /// target's length, at least one -- and then their total.
    pub(crate) per: &'a [u64],
    pub(crate) whole: f64,
    pub(crate) fallback: Fallback,
}

impl Batch<'_> {
    fn sample(&self, b: usize) -> Sample<'_> {
        let at = b * self.steps * self.classes;
        let logs = &self.planes[at..at + self.lengths[b] * self.classes];
        Sample::read(logs, self.classes, self.lengths[b], &self.extended[b])
    }
}

/// Each sample's loss, or with `total` their sum, each over its `per` and
/// that over `whole`, as `rounding` rounds it; and whether each loss is
/// finite. With `zero_infinity` a loss that is not is a zero.
pub(crate) fn ctc_losses(
    batch: &Batch<'_>,
    total: bool,
    zero_infinity: bool,
    rounding: &Rounding,
) -> (Vec<f64>, Vec<bool>) {
    let count = batch.lengths.len();
    let found = par_map_indexed(count, &|b| batch.sample(b).loss(batch.fallback));
    let live: Vec<bool> = (found.iter())
        .map(|part| !matches!(part, Part::Outright(v) if !v.is_finite()))
        .collect();
    let parts: Vec<Part> = (found.into_iter().zip(&live))
        .map(|(part, &live)| match live || !zero_infinity {
            true => part,
            false => Part::Outright(0.0),
        })
        .collect();
    if !total {
        let values = par_map_indexed(count, &|b| match parts[b] {
            Part::Outright(value) => (rounding.narrow)(value),
            Part::Carried(loss) => (rounding.settled)(loss, Carried::of(1.0, 0.0, 0.0), 0)
                .unwrap_or_else(|| exact_total(batch, &[b], &parts, rounding)),
        });
        return (values, live);
    }
    let wild: Vec<f64> = (parts.iter())
        .filter_map(|part| match *part {
            Part::Outright(value) if !value.is_finite() => Some(value),
            _ => None,
        })
        .collect();
    if !wild.is_empty() {
        return (vec![(rounding.narrow)(wild.iter().sum())], live);
    }
    let (mut sum, mut clear) = (Carried::default(), true);
    for (b, part) in parts.iter().enumerate() {
        let loss = match *part {
            Part::Outright(value) => Carried::of(value, 0.0, 0.0),
            Part::Carried(loss) => loss,
        };
        if (loss.sum, loss.error, loss.slack) == (0.0, 0.0, 0.0) {
            continue;
        }
        sum = sum.merge(match batch.per[b] {
            1 => loss,
            per => {
                let (sum, error, slack, ordinary) = loss.quotient_parts::<false>(per as f64);
                clear &= ordinary;
                Carried { sum, error, slack }
            }
        });
    }
    let all: Vec<usize> = (0..count).collect();
    let value = (clear
        .then(|| (rounding.settled)(sum, Carried::of(batch.whole, 0.0, 0.0), 0))
        .flatten())
    .unwrap_or_else(|| exact_total(batch, &all, &parts, rounding));
    (vec![value], live)
}

/// The slopes of the losses [`ctc_losses`] gave, `(steps, batch, classes)`,
/// for `up` each sample's incoming gradient `g`: `-g N / (D n)` for `n` its
/// `per` times `whole`, as `rounding` rounds it, or where `g` is zero or not
/// finite the product of the value at one, rounded to float64 by `wide`,
/// with `g`; and `+0` times `g` on the classes the target does not use, on
/// the steps past its input, and for a loss that is not finite.
pub(crate) fn ctc_slopes(
    batch: &Batch<'_>,
    live: &[bool],
    up: &[f64],
    rounding: &Rounding,
    wide: &Rounding,
) -> Vec<f64> {
    let (count, steps, classes) = (batch.lengths.len(), batch.steps, batch.classes);
    let planes = par_map_indexed(count, &|b| {
        let g = up[b];
        let mut plane = vec![0.0 * g; steps * classes];
        if live[b] {
            let n = batch.per[b] as f64 * batch.whole;
            let plain = g != 0.0 && g.is_finite();
            let (factor, round) = if plain { (g, rounding) } else { (1.0, wide) };
            let put = &mut |t: usize, c: usize, value: f64| {
                plane[t * classes + c] = if plain {
                    value
                } else {
                    (rounding.narrow)(value * g)
                };
            };
            batch
                .sample(b)
                .slopes((factor, n), round, batch.fallback, put);
        }
        plane
    });
    let mut out = vec![0.0; steps * count * classes];
    for (b, plane) in planes.iter().enumerate() {
        for t in 0..steps {
            let at = (t * count + b) * classes;
            out[at..at + classes].copy_from_slice(&plane[t * classes..(t + 1) * classes]);
        }
    }
    out
}

/// One sample read.
struct Sample<'a> {
    /// `steps` rows of `classes` log probabilities.
    logs: &'a [f64],
    classes: usize,
    steps: usize,
    /// The target with a blank before, between and after its symbols, and
    /// whether each position is reached from two before it as well: a symbol
    /// past a blank and a different symbol.
    extended: &'a [usize],
    skip: Vec<bool>,
    /// The target's classes, and each position's among them.
    distinct: Vec<usize>,
    slot: Vec<usize>,
    /// Whether each of those classes is live at each step, step by step.
    live: Vec<bool>,
    /// Each step's largest log probability on its live classes.
    shift: Vec<f64>,
    kind: Kind,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// A NaN or `+∞` on a class the target uses, or factors between one and
    /// zero over [`LONG`] steps or more: the float64 recursion's.
    Fallback,
    /// Every factor one or zero.
    Counting,
    /// Some factor between, and whether one is past [`TINY`].
    Plain(bool),
}

/// A sample's loss from pairs.
#[derive(Clone, Copy)]
enum Part {
    /// A value outright: `+∞` where no path spells the target, zero for an
    /// empty one over no steps, or the float64 recursion's.
    Outright(f64),
    /// `-log P` within its bound.
    Carried(Carried),
}

/// The pairs' shares, which take no limbs.
const PAIRS: Limbs = Limbs { l: 0, exact: false };

impl<'a> Sample<'a> {
    fn read(logs: &'a [f64], classes: usize, steps: usize, extended: &'a [usize]) -> Self {
        let width = extended.len();
        let skip: Vec<bool> = (0..width)
            .map(|s| s >= 2 && extended[s] != extended[s - 2])
            .collect();
        let mut distinct = extended.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let slot: Vec<usize> = (extended.iter())
            .map(|c| distinct.partition_point(|d| d < c))
            .collect();
        let live = live(logs, classes, steps, extended, &skip, &slot, distinct.len());
        let (mut fallback, mut between, mut tiny) = (false, false, false);
        let mut shift = Vec::with_capacity(steps);
        for (t, alive) in live.chunks(distinct.len().max(1)).take(steps).enumerate() {
            let row = &logs[t * classes..(t + 1) * classes];
            // Where no path spells the target no class is live, and the
            // recursions find `P'` zero whatever the shift.
            let none = !alive.contains(&true);
            let m = (distinct.iter().zip(alive))
                .filter(|&(_, &on)| on || none)
                .fold(f64::NEG_INFINITY, |m, (&c, _)| m.max(row[c]));
            for (&c, &on) in distinct.iter().zip(alive) {
                let x = row[c];
                fallback |= x.is_nan() || x == f64::INFINITY;
                if on && x != m {
                    between = true;
                    tiny |= x - m < TINY;
                }
            }
            shift.push(m);
        }
        let kind = match (fallback, between) {
            (false, false) => Kind::Counting,
            (false, true) if steps < LONG => Kind::Plain(tiny),
            _ => Kind::Fallback,
        };
        Sample {
            logs,
            classes,
            steps,
            extended,
            skip,
            distinct,
            slot,
            live,
            shift,
            kind,
        }
    }

    /// The exact difference of step `t`'s log probability on the `j`th
    /// distinct class from the step's largest: `-∞` where it is not live.
    fn difference(&self, t: usize, j: usize) -> (f64, f64) {
        let x = self.logs[t * self.classes + self.distinct[j]];
        if !self.live[t * self.distinct.len() + j] {
            (f64::NEG_INFINITY, 0.0)
        } else if x == self.shift[t] {
            (0.0, 0.0)
        } else {
            two_sum(x, -self.shift[t])
        }
    }

    /// Each step's factors on the distinct classes, as pairs.
    fn factors(&self) -> Vec<Scaled> {
        (0..self.steps)
            .flat_map(|t| (0..self.distinct.len()).map(move |j| factor(self.difference(t, j))))
            .collect()
    }

    /// Each step's factors on the distinct classes between two ends at `l`
    /// limbs: past 2980, where the reduction takes up to 2^35 of `log 2`, to
    /// one limb more, and past [`TINY`] from zero to `2^-TINY_BITS`.
    fn held(&self, l: usize) -> Vec<Span> {
        let held = |t: usize, j: usize| {
            let (high, low) = self.difference(t, j);
            if high == 0.0 {
                Span::exact(Wide::of(1.0))
            } else if high < TINY {
                let mut top = Wide::of(1.0);
                top.e -= TINY_BITS;
                let top = if high == f64::NEG_INFINITY {
                    Wide::of(0.0)
                } else {
                    top
                };
                Span([Wide::of(0.0), top])
            } else {
                let w = exp_wide((-high, -low), if high < -2980.0 { l + 1 } else { l });
                Span::out([w.clone(), w], l)
            }
        };
        (0..self.steps)
            .flat_map(|t| (0..self.distinct.len()).map(move |j| held(t, j)))
            .collect()
    }

    /// How the limbs take the shares at `l`: where every factor is one or
    /// zero, exactly, to as many as the counts of paths need.
    fn limbs(&self, l: usize) -> Limbs {
        match self.kind {
            Kind::Counting => Limbs {
                l: l.max((self.steps * 1585 / 1000 + 110) / 64 + 2),
                exact: true,
            },
            _ => Limbs { l, exact: false },
        }
    }

    /// `log2` of what the paths through factors past [`TINY`] may add to
    /// `P'`, at most `3^T e^TINY`: none where there are none.
    fn spill(&self) -> Option<f64> {
        (self.kind == Kind::Plain(true))
            .then_some(self.steps as f64 * 1.585 + 1.0 - TINY_BITS as f64)
    }

    /// Whether the float64 recursion takes the sample, `P'` as the pairs
    /// found it: where the paths through factors past [`TINY`] may not lie
    /// 1200 bits below it.
    fn falls(&self, p: Scaled) -> bool {
        (self.spill()).is_some_and(|bits| p.is_nothing() || bits - p.1 as f64 > -1200.0)
    }

    /// The loss from pairs: `-Σ m_t - log P'`, `log P' = log m + k log 2`
    /// for `P' = m 2^k`, within the recursion's `(T + 2) 2^-99` but where
    /// the counts are exact, the logarithm's 2^-97, `k log 2`'s `|k| 2^-104`
    /// and their sum's.
    fn loss(&self, fallback: Fallback) -> Part {
        let outright = || {
            let (loss, _) = fallback(self.logs, self.extended, self.steps, self.classes, false);
            Part::Outright(loss)
        };
        if self.steps == 0 {
            let empty = self.extended.len() == 1;
            return Part::Outright(if empty { 0.0 } else { f64::INFINITY });
        }
        if self.kind == Kind::Fallback {
            return outright();
        }
        let (factors, n) = (self.factors(), self.distinct.len());
        let at = |t: usize, s: usize| factors[t * n + self.slot[s]];
        let p = forward(self, &at, PAIRS, &mut |_, _| {});
        if self.falls(p) {
            return outright();
        }
        if p.is_nothing() {
            return Part::Outright(f64::INFINITY);
        }
        let k = p.1 as f64;
        let log = ln_pair(p.0, false).add(Pair(k, 0.0).mul::<false>(LN_2));
        let mut bound = if self.spill().is_some() {
            f64::from_bits(1)
        } else {
            0.0
        };
        if !(self.kind == Kind::Counting && p.1 < 100) {
            bound += (self.steps as f64 + 2.0) * 2f64.powi(-99);
        }
        if (p.0.0, p.0.1, p.1) != (1.0, 0.0, 0) {
            let inexact = if k.abs() >= 2f64.powi(53) {
                k.abs()
            } else {
                0.0
            };
            bound += 2f64.powi(-97) + (k.abs() + log.0.abs()) * 2f64.powi(-103);
            bound += inexact * 2f64.powi(-53);
        }
        let log = Carried {
            sum: log.0,
            error: log.1,
            slack: bound,
        };
        let total = carried_with(&self.shift, false).merge(log);
        if (total.sum, total.error, total.slack) == (0.0, 0.0, 0.0) {
            return Part::Outright(0.0);
        }
        Part::Carried(Carried {
            sum: -total.sum,
            error: -total.error,
            slack: total.slack,
        })
    }

    /// The slopes `-g N / (D n)`, `g` finite and not zero, on each step and
    /// each class the target uses, handed to `put` with the step and the
    /// class: from pairs, and those they leave in whole numbers.
    fn slopes(
        &self,
        (g, n): (f64, f64),
        rounding: &Rounding,
        fallback: Fallback,
        put: &mut dyn FnMut(usize, usize, f64),
    ) {
        if self.steps == 0 {
            return;
        }
        let fallen = |put: &mut dyn FnMut(usize, usize, f64)| {
            let (_, slopes) = fallback(self.logs, self.extended, self.steps, self.classes, true);
            for (t, row) in slopes.chunks(self.classes).enumerate() {
                for &c in &self.distinct {
                    put(t, c, (rounding.narrow)(row[c] * g / n));
                }
            }
        };
        if self.kind == Kind::Fallback {
            return fallen(put);
        }
        let (width, factors) = (self.extended.len(), self.factors());
        let at = |t: usize, s: usize| factors[t * self.distinct.len() + self.slot[s]];
        let mut alpha = vec![NOTHING; self.steps * width];
        let p = forward(self, &at, PAIRS, &mut |t, row| {
            alpha[t * width..(t + 1) * width].copy_from_slice(row);
        });
        if self.falls(p) {
            return fallen(put);
        }
        let steps = self.steps as f64;
        let relative = (2.0 * steps + 1.0) * 2f64.powi(-100) + width as f64 * 2f64.powi(-103);
        let exact = self.kind == Kind::Counting && p.1 < 100;
        let mut pending = Vec::new();
        let classes = self.distinct.len();
        backward(self, &at, PAIRS, &mut |t, beta| {
            let alive = &self.live[t * classes..(t + 1) * classes];
            let alone = alive.iter().filter(|&&on| on).count() == 1;
            let alpha = &alpha[t * width..(t + 1) * width];
            let (whole, each) = shares(self, t, alpha, beta, PAIRS);
            for (j, &share) in each.iter().enumerate() {
                let value = match (alive[j], alone) {
                    (false, _) => Some(0.0 * g),
                    (true, true) => Some(quotient(
                        &[([1.0, -g, 1.0, 1.0], 0)],
                        &[([n, 1.0, 1.0, 1.0], 0)],
                        g,
                        rounding.quotient,
                    )),
                    _ => self.slope((share, whole), (g, n), rounding, relative, exact),
                };
                match value {
                    Some(value) => put(t, self.distinct[j], value),
                    None => pending.push((t, j)),
                }
            }
        });
        if !pending.is_empty() {
            self.exact_slopes(pending, (g, n), rounding, put);
        }
    }

    /// One slope `-g N / (D n)` from pairs, each within `relative` and what
    /// paths through factors past [`TINY`] may add: `+0` times `g` for an
    /// exact zero, and exactly where the counts are exact. None where the
    /// bound does not settle it.
    fn slope(
        &self,
        (share, whole): (Scaled, Scaled),
        (g, n): (f64, f64),
        rounding: &Rounding,
        relative: f64,
        exact: bool,
    ) -> Option<f64> {
        if share.is_nothing() {
            return self.spill().is_none().then_some(0.0 * g);
        }
        let power = share.1 - whole.1;
        if exact {
            let place = power as i32;
            let numerator = [share.0.0, share.0.1].map(|part| ([part, -g, 1.0, 1.0], place));
            let divisor = [whole.0.0, whole.0.1].map(|part| ([part, n, 1.0, 1.0], 0));
            return Some(quotient(&numerator, &divisor, g, rounding.quotient));
        }
        let spilled = |k: i64| {
            let bits = self
                .spill()
                .map_or(-1074.0, |bits| (bits - k as f64).ceil());
            power_of_two(bits.clamp(-1074.0, 1100.0) as i32)
        };
        let carried = |share: Scaled| Carried {
            sum: share.0.0,
            error: share.0.1,
            slack: share.0.0 * relative + spilled(share.1),
        };
        let numerator = carried(share).times(-g)?;
        let divisor = carried(whole).times(n)?;
        (rounding.settled)(numerator, divisor, (-power).clamp(-4000, 4000) as i32)
    }

    /// The slopes `pending` in whole numbers: at each level `α` and `β`
    /// between two ends, and each slope from the ends of its `N` and `D`,
    /// settled where they round alike; past the last level, which only a
    /// slope on a halfway point reaches, the even value beside it.
    #[cold]
    #[inline(never)]
    fn exact_slopes(
        &self,
        mut pending: Vec<(usize, usize)>,
        (g, n): (f64, f64),
        rounding: &Rounding,
        put: &mut dyn FnMut(usize, usize, f64),
    ) {
        for (level, &l) in LIMBS.iter().enumerate() {
            let (limbs, held) = (self.limbs(l), self.held(l));
            let at = |t: usize, s: usize| held[t * self.distinct.len() + self.slot[s]].clone();
            let mut alpha = Vec::new();
            forward(self, &at, limbs, &mut |t, row| {
                if pending.iter().any(|&(u, _)| u == t) {
                    alpha.push((t, row.to_vec()));
                }
            });
            let last = level + 1 == LIMBS.len();
            backward(self, &at, limbs, &mut |t, beta| {
                let Some((_, row)) = alpha.iter().find(|(u, _)| *u == t) else {
                    return;
                };
                let (whole, each) = shares(self, t, row, beta, limbs);
                pending.retain(|&(u, j)| {
                    if u != t {
                        return true;
                    }
                    let (share, scale) = (&each[j], (g, n));
                    let value = slope_ends(share, &whole, scale, rounding)
                        .or_else(|| last.then(|| even(share, &whole, scale, rounding)));
                    match value {
                        Some(value) => put(t, self.distinct[j], value),
                        None => return true,
                    }
                    false
                });
            });
            if pending.is_empty() {
                return;
            }
        }
    }
}

/// The ends of a slope `-g N / (D n)` from those of `N` and `D`: `N`'s lower
/// over `D`'s upper, nearer zero, and the other way round, further.
fn slope_ends_of(share: &Span, whole: &Span, (g, n): (f64, f64), rounding: &Rounding) -> [f64; 2] {
    let end = |a: &Wide, b: &Wide| {
        // Both at `D`'s power of two, which may lie past what an `i32` holds,
        // and `N` no further below it than 2^-4000: there or lower, a slope
        // `g` within float64 makes of it rounds to a zero of its sign.
        let base = if zero(b) { 0 } else { b.top() };
        let lift = (base - 4000 - a.top()).max(0);
        let numerator: Vec<_> = (a.parts(1.0, lift - base))
            .map(|(part, place)| ([part, -g, 1.0, 1.0], place))
            .collect();
        let divisor: Vec<_> = (b.parts(1.0, -base))
            .map(|(part, place)| ([part, n, 1.0, 1.0], place))
            .collect();
        quotient(&numerator, &divisor, g, rounding.quotient)
    };
    [end(&share.0[0], &whole.0[1]), end(&share.0[1], &whole.0[0])]
}

/// A slope from the ends of its `N` and `D`, where they settle it: alike, or
/// where `N` may be as small as zero but is not -- a path through a factor
/// past [`TINY`] -- the further end a zero, of the slope's sign; `+0` times
/// `g` where `N` is an exact zero.
fn slope_ends(share: &Span, whole: &Span, scale: (f64, f64), rounding: &Rounding) -> Option<f64> {
    if share.is_nothing() {
        return Some(0.0 * scale.0);
    }
    let [near, far] = slope_ends_of(share, whole, scale, rounding);
    match zero(&share.0[0]) {
        true => (far == 0.0).then_some(far),
        false => (near.to_bits() == far.to_bits()).then_some(near),
    }
}

/// Of a slope's ends, two values beside each other, the even one: what the
/// halfway point between them rounds to, or the infinity where one is.
fn even(share: &Span, whole: &Span, scale: (f64, f64), rounding: &Rounding) -> f64 {
    let [near, far] = slope_ends_of(share, whole, scale, rounding);
    if !(near.is_finite() && far.is_finite()) {
        return if near.is_finite() { far } else { near };
    }
    let ends = [near, far].map(|end| ([end, 1.0, 1.0, 1.0], 0));
    quotient(
        &ends,
        &[([2.0, 1.0, 1.0, 1.0], 0)],
        scale.0,
        rounding.quotient,
    )
}

/// The losses of the samples `which` in whole numbers, each over its `per`
/// and their sum over `whole`: at each level both ends of the sum, the
/// exact one between them, settled where they round alike; past the last
/// level, which no input has needed, the lower.
#[cold]
#[inline(never)]
fn exact_total(batch: &Batch<'_>, which: &[usize], parts: &[Part], rounding: &Rounding) -> f64 {
    let divisor = Total::of_scaled(&[([batch.whole, 1.0, 1.0, 1.0], 0)]);
    let samples: Vec<_> = which.iter().map(|&b| (b, batch.sample(b))).collect();
    for (level, &l) in LIMBS.iter().enumerate() {
        let mut ends = Bracket::default();
        for (b, x) in &samples {
            let per = batch.per[*b];
            match parts[*b] {
                Part::Outright(value) => push_exact(&mut ends, &[value], 1.0, per, l),
                Part::Carried(_) => push_loss(&mut ends, x, per, l),
            }
        }
        let last = level + 1 == LIMBS.len();
        if let Some(value) = bracketed(ends.rounded(&divisor, rounding.quotient), 1.0, last) {
            return value;
        }
    }
    unreachable!("the last level returns")
}

/// A sample's loss over `per` at both ends at `l` limbs: `-Σ m_t - k log 2
/// - log(P' 2^-k)`, `P'` between two ends and `k` the power of two below the
/// lower, so that `P' 2^-k - 1` is not negative at either.
fn push_loss(ends: &mut Bracket, x: &Sample<'_>, per: u64, l: usize) {
    let held = x.held(l);
    let at = |t: usize, s: usize| held[t * x.distinct.len() + x.slot[s]].clone();
    let p = forward(x, &at, x.limbs(l), &mut |_, _| {});
    let k = p.0[0].top() - 1;
    let rest = p.0.each_ref().map(|w| {
        let mut w = w.clone();
        w.e -= k;
        w.plus(&Wide::of(1.0), true, l + 1)
    });
    let log = Span::out(rest.each_ref().map(|r| log1p_wide_any(r, l)), l);
    let two = Span::out([log_2_wide(l), log_2_wide(l)], l);
    let over = |span: Span| match per {
        1 => span,
        _ => Span::out(span.0.each_ref().map(|w| w.over(per, l)), l),
    };
    let magnitude = k.unsigned_abs();
    let sign = if k < 0 { 1.0 } else { -1.0 };
    let factor = [
        (sign * (magnitude >> 32) as f64, 32),
        (sign * (magnitude & 0xffff_ffff) as f64, 0),
    ];
    ends.add(&[(-1.0, 0)], &over(log), [1.0, 1.0]);
    ends.add(&factor, &over(two), [1.0, 1.0]);
    push_exact(ends, &x.shift, -1.0, per, l);
}

/// `sign Σ values / per` at both ends: exactly for `per` one, and otherwise
/// the exact sum over `per` between two ends at `l` limbs.
fn push_exact(ends: &mut Bracket, values: &[f64], sign: f64, per: u64, l: usize) {
    if per == 1 {
        for terms in &mut ends.0 {
            terms.extend(values.iter().map(|&v| ([sign * v, 1.0, 1.0, 1.0], 0)));
            fold(terms);
        }
        return;
    }
    let terms: Vec<_> = values.iter().map(|&v| ([v, 1.0, 1.0, 1.0], 0)).collect();
    let (negative, limbs, least) = Total::of_scaled(&terms).difference();
    let w = Wide::cut(limbs, i64::from(least), l + 1);
    let span = Span::out([w.over(per, l), w.over(per, l)], l);
    ends.add(
        &[(if negative { -sign } else { sign }, 0)],
        &span,
        [1.0, 1.0],
    );
}

/// Whether each of the `n` distinct classes is live at each step, step by
/// step: held at a position some path reaches from the start, and the end
/// from, through log probabilities above `-∞`.
fn live(
    logs: &[f64],
    classes: usize,
    steps: usize,
    extended: &[usize],
    skip: &[bool],
    slot: &[usize],
    n: usize,
) -> Vec<bool> {
    let width = extended.len();
    let open = |t: usize, s: usize| logs[t * classes + extended[s]] != f64::NEG_INFINITY;
    let mut ahead = vec![false; steps * width];
    for t in 0..steps {
        for s in 0..width {
            let from = match t {
                0 => s < 2,
                _ => {
                    let row = &ahead[(t - 1) * width..t * width];
                    row[s] || (s >= 1 && row[s - 1]) || (skip[s] && row[s - 2])
                }
            };
            ahead[t * width + s] = from && open(t, s);
        }
    }
    let mut live = vec![false; steps * n];
    let mut behind = vec![false; width];
    for t in (0..steps).rev() {
        let on = |s: usize| s < width && behind[s] && open(t + 1, s);
        let here: Vec<bool> = (0..width)
            .map(|s| match t + 1 == steps {
                true => s + 2 >= width,
                false => on(s) || on(s + 1) || (s + 2 < width && skip[s + 2] && on(s + 2)),
            })
            .collect();
        for s in 0..width {
            if here[s] && ahead[t * width + s] {
                live[t * n + slot[s]] = true;
            }
        }
        behind = here;
    }
    live
}

/// A share: a pair in `[1, 2)` times a power of two of its own, or zero.
#[derive(Clone, Copy)]
struct Scaled(Pair, i64);

const NOTHING: Scaled = Scaled(Pair(0.0, 0.0), 0);
const ONE: Scaled = Scaled(Pair(1.0, 0.0), 0);

impl Scaled {
    /// `m 2^k` for a pair `m` that is positive or zero, its leading part's
    /// power of two moved into `k`.
    fn of(m: Pair, k: i64) -> Self {
        if m.0 == 0.0 {
            return NOTHING;
        }
        let e = ((m.0.to_bits() >> 52) & 0x7ff) as i64 - 1023;
        let f = f64::from_bits(((1023 - e) as u64) << 52);
        Scaled(Pair(m.0 * f, m.1 * f), k + e)
    }
}

/// `e^d` as a share, within 2^-100 of it: one for zero, and zero for `-∞` or
/// past [`TINY`].
fn factor((high, low): (f64, f64)) -> Scaled {
    if high == 0.0 {
        return ONE;
    }
    if high < TINY {
        return NOTHING;
    }
    let (v, k) = scaled_exp_any((-high, -low));
    Scaled::of(v, -(k as i64))
}

/// How a recursion takes its shares between two ends: at `l` limbs, and
/// where they are whole numbers the limbs hold, without widening.
#[derive(Clone, Copy)]
struct Limbs {
    l: usize,
    exact: bool,
}

/// What the recursions carry: a share from pairs, or two ends it lies
/// between.
trait Weight: Clone {
    fn nothing() -> Self;
    fn one() -> Self;
    fn is_nothing(&self) -> bool;
    fn add(&self, other: &Self, at: Limbs) -> Self;
    fn mul(&self, other: &Self, at: Limbs) -> Self;
}

impl Weight for Scaled {
    fn nothing() -> Self {
        NOTHING
    }

    fn one() -> Self {
        ONE
    }

    fn is_nothing(&self) -> bool {
        self.0.0 == 0.0
    }

    /// The sum, within 2^-104 of it, a term more than 110 bits below the
    /// other left out.
    fn add(&self, other: &Self, _: Limbs) -> Self {
        let (big, small) = if self.1 >= other.1 {
            (*self, *other)
        } else {
            (*other, *self)
        };
        if small.is_nothing() {
            return big;
        }
        if big.is_nothing() {
            return small;
        }
        let shift = big.1 - small.1;
        if shift > 110 {
            return big;
        }
        let f = f64::from_bits(((1023 - shift) as u64) << 52);
        Self::of(big.0.add(Pair(small.0.0 * f, small.0.1 * f)), big.1)
    }

    /// The product, within 2^-103 of it.
    fn mul(&self, other: &Self, _: Limbs) -> Self {
        Self::of(self.0.mul::<false>(other.0), self.1 + other.1)
    }
}

impl Weight for Span {
    fn nothing() -> Self {
        Span::exact(Wide::of(0.0))
    }

    fn one() -> Self {
        Span::exact(Wide::of(1.0))
    }

    fn is_nothing(&self) -> bool {
        zero(&self.0[1])
    }

    fn add(&self, other: &Self, at: Limbs) -> Self {
        match (self.is_nothing(), other.is_nothing()) {
            (_, true) => self.clone(),
            (true, _) => other.clone(),
            _ if at.exact => Span::exact(self.0[0].plus(&other.0[0], false, at.l)),
            _ => Span::plus(self, other, at.l),
        }
    }

    fn mul(&self, other: &Self, at: Limbs) -> Self {
        let one = Wide::of(1.0);
        let unit = |w: &Wide| !w.exceeds(&one) && !one.exceeds(w);
        if self.is_nothing() || other.is_nothing() {
            Self::nothing()
        } else if other.0.iter().all(unit) {
            self.clone()
        } else if at.exact {
            Span::exact(self.0[0].times(&other.0[0], at.l))
        } else {
            Span::times(self, other, at.l)
        }
    }
}

/// The positions that may lie on a path at step `t`: at most two along per
/// step from the start, and at most two short per step of the end.
fn band(t: usize, steps: usize, width: usize) -> Range<usize> {
    (width + 2 * t).saturating_sub(2 * steps)..(2 * t + 2).min(width)
}

/// `α` forwards: each step's shares from the one before, times its factors
/// `at(t, s)`, handed to `keep`; `P'`, the sum of the last two, back.
fn forward<W: Weight>(
    x: &Sample<'_>,
    at: &dyn Fn(usize, usize) -> W,
    l: Limbs,
    keep: &mut dyn FnMut(usize, &[W]),
) -> W {
    let width = x.extended.len();
    let (mut row, mut next) = (vec![W::nothing(); width], vec![W::nothing(); width]);
    for t in 0..x.steps {
        next.fill(W::nothing());
        for s in band(t, x.steps, width) {
            let reach = match t {
                0 if s < 2 => W::one(),
                0 => continue,
                _ => {
                    let mut sum = row[s].clone();
                    if s >= 1 {
                        sum = sum.add(&row[s - 1], l);
                    }
                    if x.skip[s] {
                        sum = sum.add(&row[s - 2], l);
                    }
                    sum
                }
            };
            if !reach.is_nothing() {
                next[s] = reach.mul(&at(t, s), l);
            }
        }
        std::mem::swap(&mut row, &mut next);
        keep(t, &row);
    }
    match width {
        1 => row[0].clone(),
        _ => row[width - 1].add(&row[width - 2], l),
    }
}

/// `β` backwards from the last step, each step's from the next one's
/// shares times their factors, handed to `visit` from the last step down.
fn backward<W: Weight>(
    x: &Sample<'_>,
    at: &dyn Fn(usize, usize) -> W,
    l: Limbs,
    visit: &mut dyn FnMut(usize, &[W]),
) {
    let (steps, width) = (x.steps, x.extended.len());
    let (mut row, mut moved) = (vec![W::nothing(); width], vec![W::nothing(); width]);
    row[width - 1] = W::one();
    if width > 1 {
        row[width - 2] = W::one();
    }
    visit(steps - 1, &row);
    for t in (0..steps - 1).rev() {
        moved.fill(W::nothing());
        for s in band(t + 1, steps, width) {
            if !row[s].is_nothing() {
                moved[s] = row[s].mul(&at(t + 1, s), l);
            }
        }
        row.fill(W::nothing());
        for s in band(t, steps, width) {
            let mut sum = moved[s].clone();
            if s + 1 < width {
                sum = sum.add(&moved[s + 1], l);
            }
            if s + 2 < width && x.skip[s + 2] {
                sum = sum.add(&moved[s + 2], l);
            }
            row[s] = sum;
        }
        visit(t, &row);
    }
}

/// Step `t`'s `D` and each distinct class's `N`, from its `α` and `β`.
fn shares<W: Weight>(x: &Sample<'_>, t: usize, alpha: &[W], beta: &[W], l: Limbs) -> (W, Vec<W>) {
    let mut whole = W::nothing();
    let mut each = vec![W::nothing(); x.distinct.len()];
    for s in band(t, x.steps, x.extended.len()) {
        if alpha[s].is_nothing() || beta[s].is_nothing() {
            continue;
        }
        let share = alpha[s].mul(&beta[s], l);
        whole = whole.add(&share, l);
        each[x.slot[s]] = each[x.slot[s]].add(&share, l);
    }
    (whole, each)
}
