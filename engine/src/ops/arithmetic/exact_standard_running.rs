// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! What a training step leaves in the running buffers of a channel.

use super::super::nearest::Nearest;
use super::super::{Carried, two_sum};
use super::plain::{MARGIN, Mean, UNIT, squared_deviations};
use super::whole::{Exactly, Whole};
use super::{Standardization, comfortable, generous, moments, split};
use crate::ops::arithmetic::extended::fused;

/// What a training step leaves in a channel's running buffers from its
/// values: `(1 - m) old + m new` for the mean and for the variance, `new` the
/// values' own mean and, over the `runs` equal runs they come in -- one for
/// `batch_norm`, a sample's positions for `instance_norm` -- the mean of
/// each run's variance over its count less one, nothing for a run of one
/// value; each the value nearest its exact one of the dtype its buffer has.
///
/// A buffer that is not finite takes the formula and leaves the other one
/// alone; and among values that are not finite, the mean is what those add up
/// to and the variance is NaN.
pub(crate) fn running_update(
    values: &[f64],
    buffers: [(f64, Nearest); 2],
    momentum: f64,
    runs: usize,
) -> [f64; 2] {
    let finite = values.iter().all(|value| value.is_finite());
    let moved = if finite {
        let known = |old: f64| if old.is_finite() { old } else { 0.0 };
        let step = Step {
            values,
            buffers: buffers.map(|(old, nearest)| (known(old), nearest)),
            momentum,
            runs: runs.max(1),
        };
        step.moved()
    } else {
        let mean: f64 = values.iter().filter(|value| !value.is_finite()).sum();
        [momentum * mean, f64::NAN]
    };
    std::array::from_fn(|i| {
        let (old, nearest) = buffers[i];
        if finite && old.is_finite() {
            moved[i]
        } else {
            (nearest.narrow)((1.0 - momentum) * old + moved[i])
        }
    })
}

/// A step over values and from buffers that are all finite: the running mean's
/// value and the running variance's, each with how its buffer rounds.
struct Step<'a> {
    values: &'a [f64],
    buffers: [(f64, Nearest); 2],
    momentum: f64,
    runs: usize,
}

impl Step<'_> {
    /// What it leaves: for float32 buffers first in plain float64, then from the
    /// pairs, and in whole numbers where neither settles both.
    fn moved(&self) -> [f64; 2] {
        let quick =
            Mean::of(self.values).and_then(|mean| self.plain(&mean).or_else(|| self.pairs(&mean)));
        quick.unwrap_or_else(|| self.exact())
    }

    /// The values of a run.
    fn run(&self) -> usize {
        self.values.len() / self.runs
    }

    /// What a run's squared deviations are over: a single value has none.
    fn free(&self) -> f64 {
        (self.run() as f64 - 1.0).max(1.0)
    }

    /// In plain float64 from carried sums, where both buffers hold float32s: a
    /// run's sum of squares over its count less one, the runs' sum rounding once
    /// an addition and the quotient once more. Then `(1 - m) old + m new`, with
    /// `1 - m`, its product and the other product and their sum each rounding
    /// once.
    fn plain(&self, mean: &Mean) -> Option<[f64; 2]> {
        let [(old_mean, of_mean), (old_var, of_var)] = self.buffers;
        let (of_mean, of_var) = (of_mean.plain?, of_var.plain?);
        let (runs, free, momentum) = (self.runs as f64, self.free(), self.momentum);
        let mut squares = vec![0.0; self.run()];
        let (mut spreads, mut error) = (0.0f64, 0.0f64);
        for run in self.values.chunks(self.run()) {
            let (sum, off) = squared_deviations(run, &Mean::of(run)?, &mut squares);
            let spread = sum / free;
            spreads += spread;
            error += off / free * MARGIN + UNIT * (spread + spreads.abs());
        }
        let spread = spreads / runs;
        let spread_error = error / runs * MARGIN + UNIT * spread;
        let blend = |old: f64, new: f64, error: f64| {
            let (kept, moved) = ((1.0 - momentum) * old, momentum * new);
            let y = kept + moved;
            let bound =
                (2.0 * UNIT * kept.abs() + UNIT * (moved.abs() + y.abs()) + momentum * error)
                    * MARGIN
                    + 4.0 * UNIT * y.abs();
            // An exact zero is a positive one.
            (y + 0.0, bound)
        };
        let (mean, mean_bound) = blend(old_mean, mean.value, mean.error());
        let (var, var_bound) = blend(old_var, spread, spread_error);
        Some([of_mean(mean, mean_bound)?, of_var(var, var_bound)?])
    }

    /// From pairs: each run's squares as the forward's statistics take them,
    /// their quotients summed as a carried pair; `1 - m` exact as a two-sum's,
    /// each product split, and the statistic within its bound.
    fn pairs(&self, mean: &Mean) -> Option<[f64; 2]> {
        let [(old_mean, of_mean), (old_var, of_var)] = self.buffers;
        let mut spreads = Carried::default();
        for run in self.values.chunks(self.run()) {
            let (spread, rest, bound) = run_spread(run, self.free())?;
            let (sum, carry) = two_sum(spreads.sum, spread);
            let term = carry + rest;
            let error = spreads.error + term;
            let slack = spreads.slack + (bound + (term.abs() + error.abs()) * UNIT);
            spreads = Carried { sum, error, slack };
        }
        spreads.slack = generous(spreads.slack);
        let (spread, rest, bound, ordinary) = spreads.quotient_parts::<false>(self.runs as f64);
        if !(ordinary || spread == 0.0) {
            return None;
        }
        Some([
            self.blend(old_mean, (mean.value, mean.rest, mean.bound), of_mean)?,
            self.blend(old_var, (spread, rest, bound), of_var)?,
        ])
    }

    /// `(1 - m) old + m new` from `new` as a pair and its bound.
    fn blend(&self, old: f64, new: (f64, f64, f64), nearest: Nearest) -> Option<f64> {
        let momentum = self.momentum;
        let (new, new_rest, new_bound) = new;
        let (keep, keep_low) = two_sum(1.0, -momentum);
        let (kept, kept_error) = split::<false>(keep, old);
        let kept_low = keep_low * old;
        let (moved, moved_error) = split::<false>(momentum, new);
        let moved_low = momentum * new_rest;
        let (head, head_error) = two_sum(kept, moved);
        let (first, second) = (kept_error + kept_low, moved_error + moved_low);
        let inner = first + second;
        let tail = head_error + inner;
        let (value, value_rest) = two_sum(head, tail);
        let bound = generous(
            momentum * new_bound
                + (kept_low.abs()
                    + moved_low.abs()
                    + first.abs()
                    + second.abs()
                    + inner.abs()
                    + tail.abs())
                    * UNIT,
        );
        let ordinary = [old, new, momentum, keep, kept, moved, value];
        if !ordinary.iter().all(|&v| comfortable(v)) {
            return None;
        }
        (nearest.settle)(value, value_rest, bound)
    }

    /// In whole numbers: with `S = Σx` over every value, `P` values a run and
    /// each run's `D = P Σx^2 - S_run^2`, the mean `((1 - m) old n + m S) / n`
    /// and the variance `((1 - m) old R P (P - 1) + m ΣD) / (R P (P - 1))`, each
    /// rounded once; where `P` is one, `P - 1` is taken as one and every `D` is
    /// zero.
    #[cold]
    #[inline(never)]
    fn exact(&self) -> [f64; 2] {
        let [(old_mean, of_mean), (old_var, of_var)] = self.buffers;
        let (mut sum, mut divisors) = (Whole::float(0.0), Whole::float(0.0));
        for run in self.values.chunks(self.run()) {
            let exactly = Exactly::of(run, Standardization::about_mean(0.0));
            sum = sum.plus(&exactly.sum);
            divisors = divisors.plus(&exactly.divisor);
        }
        let rate = Whole::float(self.momentum);
        let keep = Whole::float(1.0).plus(&rate.clone().negated());
        let blend = |old: f64, new: &Whole, over: Whole, nearest: Nearest| {
            let kept = keep.times(&Whole::float(old)).times(&over);
            (nearest.quotient)(kept.plus(&rate.times(new)).total(), over.total())
        };
        let count = Whole::float(self.values.len() as f64);
        let pairs = count.times(&Whole::float(self.free()));
        [
            blend(old_mean, &sum, count, of_mean),
            blend(old_var, &divisors, pairs, of_var),
        ]
    }
}

/// A run's squared deviations over `free`, as a pair and its bound, from the
/// squares [`moments`] carries: in the widest build the CPU runs, each product's
/// error exact either way, so the same to the bit.
fn run_spread(run: &[f64], free: f64) -> Option<(f64, f64, f64)> {
    fused!(run_spread_lanes(run: &[f64], free: f64) -> Option<(f64, f64, f64)>)
}

#[inline(always)]
fn run_spread_lanes<const FMA: bool>(run: &[f64], free: f64) -> Option<(f64, f64, f64)> {
    let (_, squares) = moments::<FMA>(run, true)?;
    let (spread, rest, bound, ordinary) = squares.quotient_parts::<FMA>(free);
    (ordinary || spread == 0.0).then_some((spread, rest, bound))
}
