// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Values standardized by statistics that are given rather than found from them,
//! as an evaluation takes a channel's running ones, and the gradient of the
//! weight there.

use super::super::nearest::Nearest;
use super::super::roots::Roots;
use super::super::{Carried, Element, Floats, Output, carried_with, two_sum};
use super::plain::{self, Scaled, UNIT};
use super::whole::Exactly;
use super::{beside_infinity, comfortable, generous, inverse_root, split};

/// A channel's statistics and parameters: each of its values `x` becomes
/// `weight (x - mean) / sqrt(var + eps) + bias`.
#[derive(Clone, Copy)]
pub(crate) struct Channel {
    pub(crate) mean: f64,
    pub(crate) var: f64,
    pub(crate) eps: f64,
    pub(crate) weight: f64,
    pub(crate) bias: f64,
}

/// A [`Channel`], with what its outputs are taken by; see [`given_values`].
pub(crate) struct Given {
    channel: Channel,
    /// The inverse root `1 / sqrt(var + eps)` in float64.
    root: f64,
    /// The plain pass, by that root.
    scaled: Scaled,
    /// The inverse root as a pair and the weight times it, each within
    /// `relative` of the exact value relative to it; the float64 root where the
    /// pairs are not taken.
    scale: (f64, f64),
    gain: (f64, f64),
    relative: f64,
    pairs: bool,
    /// Whether every value takes the formula: statistics that are not finite,
    /// or a variance and floor that are not positive.
    formula: bool,
    /// Whether the weight and the bias are finite.
    bounded: bool,
}

impl Given {
    pub(crate) fn new(channel: Channel) -> Self {
        let Channel {
            mean,
            var,
            eps,
            weight,
            bias,
        } = channel;
        // The mean is exact, and the variance with the floor rounds once. Where
        // that has no root, or one out of range, no bound settles anything; nor
        // by a weight so large that it lifts what was lost to a deviation times
        // the root among the subnormals.
        let square = var + eps;
        let (root, near) = plain::inverse_root(square, UNIT * square)
            .filter(|_| weight.abs() <= 2f64.powi(800))
            .unwrap_or_else(|| (1.0 / square.sqrt(), f64::INFINITY));
        let formula = !([mean, var, eps].iter().all(|v| v.is_finite()) && square > 0.0);
        let parameters = [mean, var, eps, weight, bias];
        let (high, low) = two_sum(var, eps);
        let pair = (!formula && parameters.iter().all(|&v| comfortable(v)))
            .then(|| inverse_root::<false>(high, low, 0.0))
            .flatten();
        let (scale, gain, relative) = match pair {
            Some((scale, scale_rest, relative)) => {
                // `w` times the pair, but for the rounding of `w s'`, which
                // is below 2^-104 of it.
                let (gain, gain_error) = split::<false>(weight, scale);
                let gain_rest = gain_error + weight * scale_rest;
                (
                    (scale, scale_rest),
                    (gain, gain_rest),
                    generous(relative + 2f64.powi(-104)),
                )
            }
            None => ((root, 0.0), (weight * root, 0.0), 0.0),
        };
        Self {
            channel,
            root,
            scaled: Scaled::new((mean, 0.0), (root, near)),
            scale,
            gain,
            relative,
            pairs: pair.is_some(),
            formula,
            bounded: weight.is_finite() && bias.is_finite(),
        }
    }

    /// The output for `x` in plain float64, rounded to `T`, and whether its
    /// bound settles it.
    #[inline(always)]
    fn plain<T: Output>(&self, x: f64) -> (T, bool) {
        let (y, bound) = (self.scaled).output(x, self.channel.weight, self.channel.bias);
        plain::settled(y, bound)
    }

    /// `A (d + d') + b` for `x`, with the exact deviation `d + d'` and `A`
    /// the gain's pair, as the value of `T` nearest it and whether its bound
    /// settles it: never for a value that is not finite or lies too far out
    /// for the pairs. Without branches, for a pass over a run or row.
    ///
    /// The pair is the exact `(A + A') (d + d') + b` but for the roundings
    /// of the cross terms `A d'` and `A' d`, of their sum and of the tail's
    /// two additions, each within 2^-53 of itself, and the dropped `A' d'`;
    /// and `A + A'` is within `relative` of the exact gain.
    #[inline(always)]
    fn pair<T: Output, const FMA: bool>(&self, x: f64) -> (T, bool) {
        let (d, d_low) = two_sum(x, -self.channel.mean);
        let (a, a_low) = self.gain;
        let (product, product_error) = split::<FMA>(a, d);
        let cross = a * d_low + a_low * d;
        let (head, head_error) = two_sum(product, self.channel.bias);
        let inner = product_error + cross;
        let tail = head_error + inner;
        let (value, rest) = two_sum(head, tail);
        let bound = generous(
            (a.abs() + a_low.abs()) * (d.abs() + d_low.abs()) * self.relative
                + (a.abs() * d_low.abs()
                    + a_low.abs() * d.abs()
                    + cross.abs()
                    + inner.abs()
                    + tail.abs())
                    * UNIT
                + a_low.abs() * d_low.abs(),
        );
        // Where the product is a zero, `head` is the formula's sum exactly
        // and signed as it signs it, which adding the zero `tail` could turn.
        let direct = (d == 0.0) | (a == 0.0);
        let value = if direct { head } else { value };
        let ordinary = comfortable(d) & comfortable(product) & comfortable(value);
        let (settled, clear) = T::settle_lanes(value, rest, bound);
        (settled, clear & ordinary & self.pairs)
    }

    /// The formula in float64.
    fn formula(&self, x: f64) -> f64 {
        (x - self.channel.mean) * self.root * self.channel.weight + self.channel.bias
    }

    /// The output for `x`: for a float32 first in plain float64 with a
    /// bound, then from [`Given::pair`], and only where neither settles it,
    /// in whole numbers.
    #[inline(always)]
    fn value<T: Output, const FMA: bool>(&self, x: f64) -> T {
        if self.formula | !x.is_finite() {
            return T::narrow(self.formula(x));
        }
        if !self.bounded {
            let Channel {
                mean, weight, bias, ..
            } = self.channel;
            return T::narrow(beside_infinity(x - mean, (weight, bias)));
        }
        if T::PLAIN
            && let (value, true) = self.plain::<T>(x)
        {
            return value;
        }
        match self.pair::<T, FMA>(x) {
            (settled, true) => settled,
            _ => self.exact(x),
        }
    }

    /// The output for a finite `x` in whole numbers, for one the bounds leave
    /// open.
    #[cold]
    #[inline(never)]
    fn exact<T: Output>(&self, x: f64) -> T {
        let affine = (self.channel.weight, self.channel.bias);
        Exactly::given(&self.channel).value_to::<T>(x, Some(affine), self.formula(x))
    }
}

/// Each of `values` under its channel's statistics into `out`, the channels
/// taken in turn from `givens`: one for a run of a channel's values, or a
/// row's worth for a row of one value a channel. Each output is the value of
/// `T` nearest its exact one; a value that is not finite, and every value of
/// a channel whose statistics are not finite or whose variance plus `eps` is
/// not positive, takes the formula in float64. Float32s the first pass leaves
/// open are read into `room`.
pub(crate) fn given_values<T: Output>(
    values: Floats<'_>,
    givens: &[Given],
    out: &mut [T],
    room: &mut Vec<f64>,
) {
    #[cfg(target_arch = "x86_64")]
    let fused = crate::ops::simd::simd_capabilities().avx2_fma;
    if let (Floats::Narrow(values), true) = (values, T::PLAIN) {
        #[cfg(target_arch = "x86_64")]
        let clear = if fused {
            // SAFETY: avx2 and fma were detected on this CPU.
            unsafe { given_plain_fma(values, givens, out) }
        } else {
            given_plain(values, givens, out)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let clear = given_plain(values, givens, out);
        if clear {
            return;
        }
    }
    let values = values.held(room);
    #[cfg(target_arch = "x86_64")]
    if fused {
        // SAFETY: as above.
        if unsafe { given_pairs_fma(values, givens, out) } {
            return;
        }
    }
    given_each(values, givens, out);
}

/// Every output by `of`, in one pass the compiler can lay out lane by lane:
/// whether each of them is settled.
#[inline(always)]
fn given_pass<S: Copy + Into<f64>, T: Output>(
    values: &[S],
    givens: &[Given],
    out: &mut [T],
    of: impl Fn(&Given, f64) -> (T, bool),
) -> bool {
    let mut open = false;
    let mut put = |cell: &mut T, (value, known): (T, bool)| {
        *cell = value;
        open |= !known;
    };
    if let [given] = givens {
        for (cell, &x) in out.iter_mut().zip(values) {
            put(cell, of(given, x.into()));
        }
    } else {
        for ((cell, &x), given) in out.iter_mut().zip(values).zip(givens) {
            put(cell, of(given, x.into()));
        }
    }
    !open
}

/// Every output in plain float64, straight from the float32s.
#[inline(always)]
fn given_plain<T: Output>(values: &[f32], givens: &[Given], out: &mut [T]) -> bool {
    given_pass(values, givens, out, |given, x| given.plain(x))
}

/// [`given_plain`] built with AVX2, which moves no value of it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn given_plain_fma<T: Output>(values: &[f32], givens: &[Given], out: &mut [T]) -> bool {
    given_plain(values, givens, out)
}

/// Every output from its pair, built with AVX2 and fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn given_pairs_fma<T: Output>(values: &[f64], givens: &[Given], out: &mut [T]) -> bool {
    given_pass(values, givens, out, |given, x| given.pair::<T, true>(x))
}

/// Each output one value at a time, from its pair and in whole numbers
/// where that does not settle it: a run or row the passes left open, or
/// every one of a float64 on a CPU without fused multiply-adds. Each
/// product's error is exact either way, so the values are the same to the bit.
#[inline(never)]
fn given_each<T: Output>(values: &[f64], givens: &[Given], out: &mut [T]) {
    for ((cell, &x), given) in out.iter_mut().zip(values).zip(givens.iter().cycle()) {
        *cell = given.value::<T, false>(x);
    }
}

/// The weight's gradient of a channel under statistics given rather than
/// found, `Σ g y` with `y = (x - m) / sqrt(v + eps)`, as the value nearest it:
/// the inverse root's pair is common to every term, and takes the carried
/// `Σ g x - m Σ g`; one its bound leaves open is decided in whole numbers.
pub(crate) fn given_weight_slope(
    values: &[f64],
    grad: &[f64],
    given: &Given,
    nearest: Nearest,
) -> f64 {
    let quick = || -> Option<f64> {
        let mut all = values.iter().chain(grad);
        if !(given.pairs && all.all(|&value| comfortable(value))) {
            return None;
        }
        let along = carried_with(grad, false).times(-given.channel.mean)?;
        let moment = <f64 as Element>::carried_dot(grad, values).merge(along);
        let (scale, scale_rest) = given.scale;
        let scale = Carried {
            sum: scale,
            error: scale_rest,
            slack: generous(scale * given.relative),
        };
        let total = scale.product(moment)?;
        let (value, rest) = two_sum(total.sum, total.error);
        let known = value.is_finite() && total.slack.is_finite();
        known.then(|| (nearest.settle)(value, rest, total.slack))?
    };
    quick().unwrap_or_else(|| given_weight_exact(values, grad, given, nearest))
}

/// [`given_weight_slope`] in whole numbers. Statistics that are not finite or
/// have no root take the formula, and a term that is no finite number, which
/// no finite one beside it moves, takes the exact sign of its value.
#[cold]
#[inline(never)]
fn given_weight_exact(values: &[f64], grad: &[f64], given: &Given, nearest: Nearest) -> f64 {
    let pairs = || grad.iter().copied().zip(values.iter().copied());
    let mean = given.channel.mean;
    if given.formula {
        let term = |(g, x): (f64, f64)| g * ((x - mean) * given.root);
        return (nearest.narrow)(pairs().map(term).fold(0.0, |sum, term| sum + term));
    }
    let endless = |(g, x): (f64, f64)| {
        let side = |x: f64| f64::from(i8::from(x > mean) - i8::from(x < mean));
        let side = if x.is_nan() { x } else { side(x) };
        g * side * f64::INFINITY
    };
    let (mut finite, mut special) = (Vec::with_capacity(values.len()), 0.0);
    for (g, x) in pairs() {
        if g.is_finite() && x.is_finite() {
            finite.push((g, x));
        } else {
            special += endless((g, x));
        }
    }
    if special != 0.0 {
        return special;
    }
    let exactly = Exactly::given(&given.channel);
    let mut roots = Roots::of(vec![Some(exactly.square())]);
    roots.sum(&|_| exactly.gathered(&finite), 1, nearest)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An infinite weight meets the exact sign of the deviation, though that
    /// times the inverse root lies below every float; and a finite product,
    /// however large, adds nothing to an infinite bias.
    #[test]
    fn a_weight_or_bias_that_is_not_finite_meets_the_sign_of_the_deviation() {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        let same = |got: &[f64], want: &[f64]| {
            for (got, want) in got.iter().zip(want) {
                assert!(got == want || got.is_nan() && want.is_nan(), "{got} {want}");
            }
        };
        let of = |channel: Channel, values: &[f64]| {
            let mut out = vec![0.0; values.len()];
            let given = [Given::new(channel)];
            given_values(Floats::Wide(values), &given, &mut out, &mut Vec::new());
            out
        };
        let one = Channel {
            mean: 1.0,
            var: 1e300,
            eps: 1e-5,
            weight: inf,
            bias: 0.5,
        };
        let beside_one = [1.0, 1f64.next_up(), 1f64.next_down()];
        same(&of(one, &beside_one), &[nan, inf, -inf]);
        let (weight, bias) = (f64::MAX, -inf);
        let below = Channel {
            weight,
            bias,
            ..one
        };
        same(&of(below, &beside_one), &[-inf; 3]);
        // Values that no float64 holds, for the statistics are so large.
        let (mean, weight) = (0.0, -inf);
        let far = Channel {
            mean,
            weight,
            ..one
        };
        same(&of(far, &[5e-324, -5e-324]), &[-inf, inf]);
    }

    /// A deviation times the inverse root may lie below every float64, and its
    /// product by the weight among the float32s, or beside a halfway point of
    /// theirs that the bias lies on.
    #[test]
    fn a_weight_lifts_what_the_root_leaves_below_every_float() {
        let power = |exponent| 2f64.powi(exponent);
        // What zero becomes, whichever width it is read from.
        let of = |mean, weight, bias| {
            let given = [Given::new(Channel {
                mean,
                var: power(200),
                eps: 0.0,
                weight,
                bias,
            })];
            let [narrow, wide] = [Floats::Narrow(&[0.0]), Floats::Wide(&[0.0])].map(|zero| {
                let mut out = [f32::NAN];
                given_values(zero, &given, &mut out, &mut Vec::new());
                f64::from(out[0])
            });
            assert_eq!(narrow, wide);
            narrow
        };
        let (below, above) = (-3.0 * power(-1000), 5.0 * power(-1010));
        assert_eq!(of(below, power(1000), 0.0), 3.0 * power(-100));
        assert_eq!(of(above, power(1000), 0.0), -5.0 * power(-110));
        // Halfway between one and the float32 above it.
        for weight in [power(700), power(1000)] {
            assert_eq!(of(below, weight, 1.0 + power(-24)), 1.0 + power(-23));
            assert_eq!(of(above, weight, 1.0 + power(-24)), 1.0);
        }
    }
}
