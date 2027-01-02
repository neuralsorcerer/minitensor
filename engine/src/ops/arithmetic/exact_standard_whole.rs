// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! A row's statistics in whole numbers: the definition of a standardized value
//! that the quick passes stand in for, taken where their bounds leave one open.

use std::cmp::Ordering;

use super::super::{Output, Total, at_least, shifted, subtract, times_zero};
use super::{Channel, Standardization, beside_infinity};

/// A whole number of `2^least`, with its sign.
#[derive(Clone)]
pub(super) struct Whole {
    pub(super) negative: bool,
    limbs: Vec<u64>,
    least: i32,
}

impl Whole {
    /// A total's value, its zero limbs at either end trimmed away.
    pub(super) fn of(total: Total) -> Self {
        let (negative, limbs, least) = total.difference();
        Self {
            negative,
            limbs,
            least,
        }
        .trimmed()
    }

    fn trimmed(mut self) -> Self {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        let low = self.limbs.iter().take_while(|&&limb| limb == 0).count();
        if low > 0 {
            self.limbs.drain(..low);
            self.least += 64 * low as i32;
        }
        if self.limbs.is_empty() {
            self.negative = false;
        }
        self
    }

    pub(super) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    pub(super) fn negated(mut self) -> Self {
        if !self.is_zero() {
            self.negative = !self.negative;
        }
        self
    }

    pub(super) fn times(&self, other: &Self) -> Self {
        let mut limbs = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &x) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &y) in other.limbs.iter().enumerate() {
                let sum = u128::from(x) * u128::from(y) + u128::from(limbs[i + j]) + carry;
                limbs[i + j] = sum as u64;
                carry = sum >> 64;
            }
            limbs[i + other.limbs.len()] = carry as u64;
        }
        Self {
            negative: self.negative != other.negative,
            limbs,
            least: self.least + other.least,
        }
        .trimmed()
    }

    pub(super) fn plus(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let least = self.least.min(other.least);
        let mut a = shifted(&self.limbs, (self.least - least) as usize);
        let mut b = shifted(&other.limbs, (other.least - least) as usize);
        let negative = if self.negative == other.negative {
            if a.len() < b.len() {
                std::mem::swap(&mut a, &mut b);
            }
            a.push(0);
            let mut carry = false;
            for (index, limb) in a.iter_mut().enumerate() {
                let other = b.get(index).copied().unwrap_or(0);
                let (value, first) = limb.overflowing_add(other);
                let (value, second) = value.overflowing_add(u64::from(carry));
                *limb = value;
                carry = first || second;
            }
            self.negative
        } else if at_least(&a, &b) {
            subtract(&mut a, &b);
            self.negative
        } else {
            subtract(&mut b, &a);
            a = b;
            other.negative
        };
        Self {
            negative,
            limbs: a,
            least,
        }
        .trimmed()
    }

    fn sign(&self) -> Ordering {
        match (self.is_zero(), self.negative) {
            (true, _) => Ordering::Equal,
            (false, true) => Ordering::Less,
            (false, false) => Ordering::Greater,
        }
    }

    pub(super) fn total(self) -> Total {
        let empty = vec![0u64; self.limbs.len()];
        if self.negative {
            Total {
                positive: empty,
                negative: self.limbs,
                least: self.least,
            }
        } else {
            Total {
                positive: self.limbs,
                negative: empty,
                least: self.least,
            }
        }
    }

    /// A float64's exact value.
    pub(super) fn float(value: f64) -> Self {
        Self::of(Total::of_wide(std::iter::once(value)).expect("finite"))
    }
}

/// A slice's statistics in whole numbers, for its outputs the bound leaves
/// open.
pub(super) struct Exactly {
    /// How many values the sums are over, and one for statistics given.
    pub(super) count: f64,
    centred: bool,
    /// `S`, and a given mean.
    pub(super) sum: Whole,
    /// `D`, and a given variance plus the floor.
    pub(super) divisor: Whole,
}

impl Exactly {
    /// The statistics of `values`, all finite.
    pub(super) fn of(values: &[f64], by: Standardization) -> Self {
        let Standardization { eps, centred } = by;
        let n = values.len() as f64;
        let sum = Whole::of(Total::of_wide(values.iter().copied()).expect("finite"));
        let factor = if centred { n } else { 1.0 };
        let mut terms: Vec<(f64, f64, f64)> =
            values.iter().map(|&value| (factor, value, value)).collect();
        terms.push((eps, n, factor));
        let mut divisor = Whole::of(Total::of_terms(&terms));
        if centred {
            divisor = divisor.plus(&sum.times(&sum).negated());
        }
        Self {
            count: n,
            centred,
            sum,
            divisor,
        }
    }

    /// Statistics given rather than found: a value less the channel's mean,
    /// over the root of its variance plus the floor.
    pub(super) fn given(channel: &Channel) -> Self {
        let square = [channel.var, channel.eps].map(|term| (term, 1.0, 1.0));
        Self {
            count: 1.0,
            centred: true,
            sum: Whole::float(channel.mean),
            divisor: Whole::of(Total::of_terms(&square)),
        }
    }

    /// [`Standard::spread`]'s statistics in whole numbers: the divisor
    /// `(n (n - ddof) / 2)^2` for a variance's gradient, and
    /// `n (n - ddof) (n Q - S^2)` for a standard deviation's.
    pub(super) fn spread(values: &[f64], (ddof, root): (usize, bool)) -> Self {
        let n = values.len() as f64;
        let m = Whole::float((values.len() - ddof) as f64);
        let sum = Whole::of(Total::of_wide(values.iter().copied()).expect("finite"));
        let divisor = if root {
            let terms: Vec<_> = values.iter().map(|&value| (n, value, value)).collect();
            let spread = Whole::of(Total::of_terms(&terms)).plus(&sum.times(&sum).negated());
            spread.times(&Whole::float(n)).times(&m)
        } else {
            let half = Whole::float(0.5 * n).times(&m);
            half.times(&half)
        };
        Self {
            count: n,
            centred: true,
            sum,
            divisor,
        }
    }

    /// The standardized `x` as the root of `U / D` and its sign: `U` and
    /// whether the value is negative.
    pub(super) fn numerator(&self, x: f64) -> (Whole, bool) {
        if self.centred {
            let scaled = Whole::of(Total::of_terms(&[(self.count, x, 1.0)]));
            let deviation = scaled.plus(&self.sum.clone().negated());
            let negative = deviation.negative;
            (deviation.times(&deviation), negative)
        } else {
            (
                Whole::of(Total::of_terms(&[(self.count, x, x)])),
                x.is_sign_negative() && x != 0.0,
            )
        }
    }

    /// The sign of the standardized `x` as a float: one, minus one, or zero.
    pub(super) fn sign(&self, x: f64) -> f64 {
        match self.numerator(x) {
            (square, _) if square.is_zero() => 0.0,
            (_, negative) => {
                if negative {
                    -1.0
                } else {
                    1.0
                }
            }
        }
    }

    /// The number whose root the sum `Σ g y` of standardized values times
    /// others stands over, whose numerator [`Exactly::gathered`] is: `D`, and
    /// not centred `n D`.
    pub(super) fn square(&self) -> Total {
        if self.centred {
            self.divisor.clone().total()
        } else {
            self.divisor.times(&Whole::float(self.count)).total()
        }
    }

    /// `Σ g y` over the finite pairs `(g, x)`, times the root of
    /// [`Exactly::square`]: `n Σ g x - S Σ g`, and not centred `n Σ g x`.
    pub(super) fn gathered(&self, pairs: &[(f64, f64)]) -> Total {
        let across = Total::of_term_iter(pairs.iter().map(|&(g, x)| (self.count, g, x)));
        if !self.centred {
            return across;
        }
        let along = Total::of_wide(pairs.iter().map(|&(g, _)| g)).expect("finite");
        Whole::of(across)
            .plus(&self.sum.times(&Whole::of(along)).negated())
            .total()
    }

    /// The float64 nearest the standardized `x`, times `weight` plus `bias`
    /// with `affine`; `guess` is a float64 near it.
    pub(super) fn value(&self, x: f64, affine: Option<(f64, f64)>, guess: f64) -> f64 {
        self.value_to::<f64>(x, affine, guess)
    }

    /// The standardized value -- the root of `U / D` with its sign -- as the
    /// value of `T` nearest it, and where `U` is zero the formula's zero: a
    /// zero input keeps its sign, a value equal to a mean that is not zero
    /// gives a positive zero.
    fn standardized<T: Output>(&self, x: f64, square: Whole, negative: bool) -> T {
        if square.is_zero() && !self.divisor.is_zero() {
            return T::narrow(if x == 0.0 { x } else { 0.0 });
        }
        let magnitude = square
            .total()
            .quotient_root::<T>(self.divisor.clone().total())
            .widen();
        T::narrow(if negative { -magnitude } else { magnitude })
    }

    /// [`Exactly::value`] as the value of `T` nearest it.
    ///
    /// With an affine part the float64 nearest is found first. Narrowed, it
    /// rounds again, which goes astray only where it is itself the halfway
    /// point between two values of `T`; there the exact value's side of it
    /// decides.
    pub(super) fn value_to<T: Output>(&self, x: f64, affine: Option<(f64, f64)>, guess: f64) -> T {
        let (square, negative) = self.numerator(x);
        let Some((weight, bias)) = affine else {
            return self.standardized::<T>(x, square, negative);
        };
        // `w y + b` with `y = s sqrt(U / D)`: the gain `g = w s` and the
        // value `g sqrt(U / D) + b`.
        let gain = if negative { -weight } else { weight };
        let plain = square.is_zero() || self.divisor.is_zero();
        if !(weight.is_finite() && bias.is_finite()) && !plain {
            let unit = if negative { -1.0 } else { 1.0 };
            return T::narrow(beside_infinity(unit, (weight, bias)));
        }
        if gain == 0.0 || plain {
            // A zero product, whose sum with the bias float64 holds exactly
            // and signs as the formula does, or a value that is not finite.
            let wide: f64 = self.standardized::<f64>(x, square, negative);
            let product = if plain {
                wide * weight
            } else {
                times_zero(wide, weight)
            };
            return T::narrow(product + bias);
        }
        let weighed = square.times(&Whole::float(gain).times(&Whole::float(gain)));
        let bias_exact = Whole::float(bias);
        // How `g sqrt(U / D) + b` compares with `m`, a float64 or a halfway
        // point between two.
        let compare = |m: &Whole| -> Ordering {
            let v = m.plus(&bias_exact.clone().negated());
            let positive = gain > 0.0;
            match (positive, v.sign()) {
                (true, Ordering::Less | Ordering::Equal) => Ordering::Greater,
                (false, Ordering::Greater | Ordering::Equal) => Ordering::Less,
                _ => {
                    let order = weighed
                        .plus(&v.times(&v).times(&self.divisor).negated())
                        .sign();
                    if positive { order } else { order.reverse() }
                }
            }
        };
        // The float64s in order, as whole numbers: both zeros at zero, the
        // negatives below it.
        let key = |value: f64| -> i64 {
            let bits = value.to_bits() as i64;
            if bits < 0 { -(bits & i64::MAX) } else { bits }
        };
        let float = |key: i64| -> f64 {
            if key < 0 {
                -f64::from_bits(key.unsigned_abs())
            } else {
                f64::from_bits(key as u64)
            }
        };
        let top = key(f64::MAX);
        // The halfway point between the float64 at `k` and the next one up,
        // and whether the value lies at or below it.
        let halfway = |k: i64| -> Whole {
            let low = float(k);
            let mut half = if k == top {
                // Past the largest float64, half its gap: the overflow line.
                Whole::float(low).plus(&Whole::float(2f64.powi(970)))
            } else {
                Whole::float(low).plus(&Whole::float(float(k + 1)))
            };
            half.least -= 1;
            half
        };
        let not_above = |k: i64| compare(&halfway(k)) != Ordering::Greater;
        // The least `k` whose halfway point up is not below the value: from
        // the guess, by steps that double until the value is passed, then by
        // halving.
        let start = key(if guess.is_finite() { guess } else { 0.0 }).clamp(-top, top);
        let (mut low, mut high) = if not_above(start) {
            let mut step = 1i64;
            let mut high = start;
            loop {
                let next = high.saturating_sub(step).max(-top - 1);
                if next == -top - 1 || !not_above(next) {
                    break (next, high);
                }
                high = next;
                step = step.saturating_mul(2);
            }
        } else {
            let mut step = 1i64;
            let mut low = start;
            loop {
                let next = low.saturating_add(step).min(top);
                if not_above(next) {
                    break (low, next);
                }
                if next == top {
                    // Past the overflow line: the value rounds to infinity.
                    return T::narrow(f64::INFINITY);
                }
                low = next;
                step = step.saturating_mul(2);
            }
        };
        // `low` is below the answer (or past the bottom), `high` is it or above.
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            if not_above(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        if high == -top {
            // At or past the overflow line below the lowest float64, a tie
            // going out as it does at the top.
            let line = Whole::float(-f64::MAX).plus(&Whole::float(-(2f64.powi(970))));
            if compare(&line) != Ordering::Greater {
                return T::narrow(f64::NEG_INFINITY);
            }
        }
        let mut answer = float(high);
        if answer.to_bits() & 1 == 1 && compare(&halfway(high)) == Ordering::Equal {
            // A tie with the next one up goes to the even of the two.
            answer = if high == top {
                f64::INFINITY
            } else {
                float(high + 1)
            };
        }
        if answer == 0.0 && compare(&Whole::float(0.0)) == Ordering::Less {
            // A negative value too small for any float64 rounds to the zero
            // below; an exact zero, the product cancelling the bias, is the
            // positive one.
            answer = -0.0;
        }
        let narrow = T::narrow(answer);
        if !answer.is_finite() || narrow.widen() == answer {
            return narrow;
        }
        // Within half a float64's gap of `answer`.
        let half = (answer.next_up() - answer)
            .abs()
            .max((answer - answer.next_down()).abs())
            * 0.5;
        let side =
            |high: f64, low: f64| Some(compare(&Whole::float(high).plus(&Whole::float(low))));
        T::split(answer, 0.0, half, side).unwrap_or(narrow)
    }
}
