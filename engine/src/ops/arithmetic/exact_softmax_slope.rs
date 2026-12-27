// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Softmax's gradient in whole numbers, for what pairs of floats leave open.
//!
//! With a slice's entries taken together by value, `n_i` of them at `v_i`,
//! `v_1` the largest, the slope of one at `v_c` and an incoming gradient `g_c`
//! is
//!
//! ```text
//! e^(v_c - v_1) Σ_i W_i E_i / (Σ_i n_i E_i)^2,    E_i = e^(v_i - v_1)
//! ```
//!
//! for `W_i = n_i g_c - G_i`, `G_i` the sum of the gradients at `v_i`. Each
//! weight is exact, and each exponential taken to as many limbs of its own
//! however small it is, so that entries thousands of nats down, where a mask
//! puts them, count as what they are: the first weight that is not zero gives
//! the slope its sign, and where the largest entries by themselves put one of
//! theirs on the halfway point between two values, the others say on which side
//! of it the slope lies ([`Slopes::raised`]).

use super::super::levels::{
    Depth, Put, Side, decays, gathered_by, settled_at_levels, settled_ratio_or,
};
use super::super::nearest::{Quotient, midpoint, rounding};
use super::super::wide::{ByLimbs, LIMBS, Wide, exp_wide, reciprocal};
use super::super::{Total, fold, trimmed, two_sum};
use crate::ops::arithmetic::extended::LN_2;
use crate::ops::order::ranked;
use std::cell::OnceCell;

/// The gradients of a slice's entries `pending`, rounded by `round`, each
/// handed to `out` with its place: `z` gives an entry by its place, `g` holds
/// the finite incoming gradients, and `kept` are the places of the entries with
/// a share, none of them NaN and the pending ones among them.
#[cold]
#[inline(never)]
pub(super) fn exact_slopes(
    z: &dyn Fn(usize) -> f64,
    g: &[f64],
    (kept, pending): (&[usize], &[usize]),
    round: Quotient,
    out: &mut dyn FnMut(usize, f64),
) {
    let slice = Slice::of(z, g, kept);
    // Those of one incoming gradient differ by their own exponentials alone.
    let order = ranked(pending.to_vec(), &|a, b| g[a].total_cmp(&g[b]));
    for alike in order.chunk_by(|&a, &b| g[a] == g[b]) {
        let slopes = Slopes::of(&slice, g[alike[0]]);
        for &c in alike {
            out(c, slopes.at(z(c), round));
        }
    }
}

/// An exact number as a sum of floats, each with a power of two: none for zero.
type Weight = Vec<(f64, i32)>;

/// The entries of one value.
struct Group {
    value: f64,
    count: f64,
    /// The sum of their incoming gradients.
    sum: Weight,
}

/// The entries of a slice that have a share, by their values from the largest
/// down.
struct Slice {
    groups: Vec<Group>,
    /// One over the square of the sum of their exponentials, each over that of
    /// the largest.
    inverse_square: ByLimbs<Wide>,
}

impl Slice {
    fn of(z: &dyn Fn(usize) -> f64, g: &[f64], kept: &[usize]) -> Self {
        let order = ranked(kept.to_vec(), &|a, b| z(b).total_cmp(&z(a)));
        let groups = order.chunk_by(|&a, &b| z(a) == z(b)).map(|entries| {
            let gradients = entries.iter().map(|&j| g[j]);
            Group {
                value: z(entries[0]),
                count: entries.len() as f64,
                sum: Total::of_wide(gradients).expect("finite").pieces(),
            }
        });
        Self {
            groups: groups.collect(),
            inverse_square: ByLimbs::new(),
        }
    }

    fn inverse_square(&self, l: usize) -> Wide {
        self.inverse_square.at(l, || {
            let inverse = reciprocal(&sum(&self.groups, l), l);
            inverse.times(&inverse, l)
        })
    }
}

/// The exponentials of `groups` over that of the first, the largest, each times
/// its count, added to `l` limbs.
fn sum(groups: &[Group], l: usize) -> Wide {
    // Past this one lies below the last limb of a sum of at least one.
    let last = 64.0 * (l as f64 + 1.0) * LN_2.0;
    let (first, rest) = groups.split_first().expect("a value");
    let mut sum = Wide::of(first.count);
    for group in rest {
        let y = two_sum(first.value, -group.value);
        if y.0 > last {
            break;
        }
        let each = exp_wide(y, l).times(&Wide::of(group.count), l);
        sum = sum.plus(&each, false, l);
    }
    sum
}

/// Two of a slice's values, for the sum of them: the exponent of the product of
/// their exponentials.
type Exponent = (f64, f64);

/// `a - b`, exactly.
fn apart(a: Exponent, b: Exponent) -> Total {
    Total::of_wide([a.0, a.1, -b.0, -b.1]).expect("finite values")
}

/// How deep below `e^a` the exponential `e^b` lies, exactly.
fn depth(a: Exponent, b: Exponent) -> Depth {
    sized(apart(a, b), usize::MAX)
}

/// A total as its size, to at most `l` limbs, and whether it is below zero.
fn sized(total: Total, l: usize) -> Depth {
    let (below, limbs, least) = total.difference();
    let (limbs, least) = trimmed(&limbs, least);
    (Wide::cut(limbs, i64::from(least), l), below)
}

/// The slopes of a slice's entries at one incoming gradient.
struct Slopes<'a> {
    slice: &'a Slice,
    /// `W_i` of each value.
    weights: Vec<Weight>,
    /// `Σ_i W_i E_i / S^2` over the first of the exponentials it takes, as its
    /// size and whether it is below zero, and what the sizes of its terms make.
    sums: ByLimbs<(Depth, Wide)>,
    raised: OnceCell<bool>,
}

impl<'a> Slopes<'a> {
    fn of(slice: &'a Slice, g: f64) -> Self {
        let weight = |group: &Group| {
            let less = |&(part, at): &(f64, i32)| ([-part, 1.0, 1.0, 1.0], at);
            let mut terms = vec![([group.count, g, 1.0, 1.0], 0)];
            terms.extend(group.sum.iter().map(less));
            Total::of_scaled(&terms).pieces()
        };
        Self {
            slice,
            weights: slice.groups.iter().map(weight).collect(),
            sums: ByLimbs::new(),
            raised: OnceCell::new(),
        }
    }

    /// The slope of an entry of the value `z`, rounded by `round`: `+0` where it
    /// is an exact zero, as it is where every weight is, the exponentials of
    /// distinct numbers being independent over the rationals.
    fn at(&self, z: f64, round: Quotient) -> f64 {
        let groups = &self.slice.groups;
        let Some(lead) = self.weights.iter().position(|weight| !weight.is_empty()) else {
            return 0.0;
        };
        let (first, n) = (groups[0].value, groups[0].count);
        if groups.len() == 1 {
            return round(self.past(&[]), Total::of_scaled(&[([n, n, 1.0, 1.0], 0)]));
        }
        let own = depth((first, first), (z, groups[lead].value));
        let wides = |l: usize, put: &mut Put<'_>| {
            let l = l + 1;
            let ((value, below), size) = self.sums.at(l, || self.sum(lead, l));
            let own = decays(vec![Some(own.clone())], l);
            let own = own[0].as_ref().expect("the one it was given");
            let side = if below { -1.0 } else { 1.0 };
            put(&value.times(own, l), &[(side, 0)], &[]);
            put(&size.times(own, l), &[], &[(1.0, 0)]);
        };
        let aside = |ends: (f64, f64), _: bool| {
            // Without the entries below the largest it is `W_1 / n_1^2`.
            let (halves, _) = midpoint(ends, round)?;
            let on = lead == 0 && z == first && self.past(&halves).below_zero().is_none();
            on.then(|| if self.raised() { ends.1 } else { ends.0 })
        };
        let one = [([1.0; 4], 0)];
        settled_ratio_or(&[], (&[], &[]), &wides, &one, round, &aside)
    }

    /// `W_1 - h n_1^2`, exactly, for a sum `h` of floats.
    fn past(&self, h: &[(f64, i32)]) -> Total {
        let n = self.slice.groups[0].count;
        let own = (self.weights[0].iter()).map(|&(w, at)| ([w, 1.0, 1.0, 1.0], at));
        let taken = h.iter().map(|&(h, at)| ([-h, n, n, 1.0], at));
        Total::of_scaled(&own.chain(taken).collect::<Vec<_>>())
    }

    /// [`Slopes::sums`] to `l` limbs, `lead` the first value whose weight is not
    /// zero.
    fn sum(&self, lead: usize, l: usize) -> (Depth, Wide) {
        let (groups, weights) = (&self.slice.groups[lead..], &self.weights[lead..]);
        let depths = groups.iter().zip(weights).map(|(group, weight)| {
            let below = || depth((groups[0].value, 0.0), (group.value, 0.0));
            (!weight.is_empty()).then(below)
        });
        let (mut signed, mut sizes) = (Vec::new(), Vec::new());
        for (e, weight) in decays(depths.collect(), l).iter().zip(weights) {
            for (part, place) in e.iter().flat_map(|e| e.parts(1.0, 0)) {
                for &(w, at) in weight {
                    signed.push(([w, part, 1.0, 1.0], place + at));
                    sizes.push(([w.abs(), part, 1.0, 1.0], place + at));
                }
            }
            fold(&mut signed);
            fold(&mut sizes);
        }
        let inverse_square = self.slice.inverse_square(l);
        let [(value, below), (size, _)] = [signed, sizes].map(|terms| {
            let (size, below) = sized(Total::of_scaled(&terms), l);
            (size.times(&inverse_square, l), below)
        });
        ((value, below), size)
    }

    /// Whether the entries below the largest leave the slope of one of these
    /// above the `W_1 / n_1^2` it would have without them. The slope less that
    /// has the sign of
    ///
    /// ```text
    /// Σ_i (n_1^2 W_i - 2 n_1 n_i W_1) E_i - W_1 (Σ_i n_i E_i)^2,    i > 1
    /// ```
    ///
    /// which is not zero: its least exponential, `-W_1 n_k^2 E_k^2`, stands by
    /// itself. The factors at each exponent are added exactly, as they may
    /// cancel -- `E_3` is `E_2^2` for values as far apart as `0`, `-y` and `-2 y`
    /// -- which takes the square's products one by one: that of the first value
    /// alone, and of twice as many where these leave nothing above the others,
    /// taken as one number.
    fn raised(&self) -> bool {
        *self.raised.get_or_init(|| {
            let (first, rest) = self.slice.groups.split_first().expect("a value");
            let (own, weights) = self.weights.split_first().expect("a value");
            let n = first.count;
            let mut singly = 1;
            let (terms, beyond) = loop {
                let mut parts = Vec::new();
                let mut add = |at: Exponent, weight: &Weight, [a, b, c]: [f64; 3]| {
                    parts.extend(weight.iter().map(|&(w, place)| (at, ([w, a, b, c], place))));
                };
                for (group, weight) in rest.iter().zip(weights) {
                    let at = (first.value, group.value);
                    add(at, weight, [n, n, 1.0]);
                    add(at, own, [n, group.count, -2.0]);
                }
                for a in &rest[..singly] {
                    for b in &rest[..singly] {
                        add((a.value, b.value), own, [a.count, b.count, -1.0]);
                    }
                }
                let terms = gathered_by(&parts, &|a, b| apart(b, a).order());
                // The largest exponent among the products left.
                let beyond = (rest.get(singly)).map(|group| (rest[0].value, group.value));
                let above = |&(lead, _): &(Exponent, Weight)| {
                    beyond.is_none_or(|at| apart(lead, at).order().is_gt())
                };
                if terms.first().is_some_and(above) {
                    break (terms, beyond);
                }
                singly = (2 * singly).min(rest.len());
            };
            let lead = terms[0].0;
            let depths = terms.iter().map(|&(at, _)| at).chain(beyond);
            let depths: Vec<_> = depths.map(|at| Some(depth(lead, at))).collect();
            let size = |factors: &[(f64, i32)]| -> Weight {
                factors.iter().map(|&(w, at)| (w.abs(), at)).collect()
            };
            let wides = |l: usize, put: &mut Put<'_>| {
                let l = l + 1;
                let decays = decays(depths.clone(), l);
                let mut decays = decays.iter().flatten();
                for ((_, factors), e) in terms.iter().zip(&mut decays) {
                    put(e, factors, &size(factors));
                }
                if let Some(e) = decays.next() {
                    // The square less that of the first `singly`: what their
                    // sums differ by times both of them.
                    let [whole, taken, left] =
                        [rest, &rest[..singly], &rest[singly..]].map(|groups| sum(groups, l));
                    let products = whole.plus(&taken, false, l).times(&left, l);
                    let factors: Vec<_> = own.iter().map(|&(w, at)| (-w, at)).collect();
                    put(&e.times(&products, l), &factors, &size(own));
                }
            };
            settled_at_levels(&LIMBS, &[], &wides, rounding::<f64>(), Side::Unknown)
                .is_sign_positive()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slopes of every entry of a slice, in float64.
    fn slopes(z: &[f64], g: &[f64]) -> Vec<f64> {
        let places: Vec<_> = (0..z.len()).collect();
        let mut out = vec![f64::NAN; z.len()];
        exact_slopes(
            &|j| z[j],
            g,
            (&places, &places),
            rounding::<f64>(),
            &mut |c, value| out[c] = value,
        );
        out
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// A quarter of the floats on either side of `1 + 1.5 ulp`, the second the
    /// even one.
    const SIDES: [f64; 2] = [
        0.25 * (1.0 + f64::EPSILON),
        0.25 * (1.0 + 2.0 * f64::EPSILON),
    ];

    #[test]
    fn entries_far_below_move_a_slope_off_its_halfway_point() {
        // The first two's slopes are a quarter of `a - b = 1 + 1.5 ulp` either way
        // but for the third, which moves them as `b - g_3` and `a - g_3` are, and
        // where that is nothing towards zero.
        let ([low, high], half) = (SIDES, f64::EPSILON / 2.0);
        let (a, b) = (1.0 + f64::EPSILON, -half);
        for far in [80.0, 700.0, 3000.0, 1e5, 1e300, f64::MAX] {
            for (last, want) in [
                (0.0, [low, -low]),
                (3.0, [low, -high]),
                (-3.0, [high, -low]),
                (a, [low, -low]),
                (b, [low, -low]),
            ] {
                let got = slopes(&[0.0, 0.0, -far], &[a, b, last]);
                assert_eq!(got[..2], want, "{far} {last}");
            }
        }
    }

    #[test]
    fn exponentials_that_cancel_leave_the_next_ones() {
        // `E_3 = E_2^2`, and the gradients take both from the first's slope, which
        // leaves `-(a - b) (2 E_2^3 + E_2^4)`, but only `E_3` from the second's.
        let ([low, high], half) = (SIDES, f64::EPSILON / 2.0);
        let (a, b) = (1.0 + 4.0 * half, half);
        let g = [a, b, b, -(1.0 - half) / 4.0];
        for far in [80.0, 700.0, 3000.0, 1e5, 1e300] {
            let got = slopes(&[0.0, 0.0, -far, -2.0 * far], &g);
            assert_eq!(got[..2], [low, -low], "{far}");
            // One more entry adds `4 (b - g_5) E_2^2.5`, ahead of `E_2^3`.
            let z = [0.0, 0.0, -far, -2.0 * far, -2.5 * far];
            for (last, want) in [(0.0, high), (4.0, low), (-4.0, high), (b, low)] {
                let got = slopes(&z, &[g[0], g[1], g[2], g[3], last]);
                assert_eq!(got[0], want, "{far} {last}");
            }
        }
    }

    #[test]
    fn a_vanished_slope_takes_the_sign_of_its_first_weight() {
        for far in [3000.0, 1e4, 1e6, 1e300] {
            let z = [0.0, -far, -1.5 * far, -1.75 * far];
            // Equal gradients at the first two: the third says.
            let got = slopes(&z, &[1.0, 1.0, 3.0, -900.0]);
            assert_eq!(bits(&got), bits(&[-0.0, -0.0, 0.0, -0.0]), "{far}");
            // At the first three: the last.
            let got = slopes(&z, &[1.0, 1.0, 1.0, -9.0]);
            assert_eq!(bits(&got), bits(&[0.0, 0.0, 0.0, -0.0]), "{far}");
            assert_eq!(bits(&slopes(&z, &[2.0; 4])), bits(&[0.0; 4]), "{far}");
        }
    }

    #[test]
    fn entries_of_one_value_share_their_mass_evenly() {
        let got = slopes(&[7.0; 3], &[1.0, 2.0, 6.0]);
        assert_eq!(got, [-6.0 / 9.0, -3.0 / 9.0, 9.0 / 9.0]);
        let infinite = slopes(&[f64::INFINITY; 2], &[1.0, 2.0]);
        assert_eq!(infinite, [-0.25, 0.25]);
    }
}
