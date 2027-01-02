// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The exponentials of a slice's entries, each taken to the largest of them,
//! and their sums: what the softmax, the cross entropies and the logarithms
//! of sums of exponentials share.
//!
//! An entry's difference from the largest is a pair of floats, exactly
//! ([`differences`]), and its exponential a pair within 2^-98 of itself
//! ([`exponentials`]). One past [`FAR`] is left out of the sum and counted, or
//! taken at `2^SCALE` times itself where those left out may outweigh the rest;
//! an [`ExpSum`] says how far from the exact sum it may lie, and so its logarithm
//! and the shares of it from theirs. A float32 slice's
//! are tried in float64 alone first ([`plain_exponentials`]), and what neither
//! settles is taken in whole numbers, each exponential an [`Exponential`] to more
//! and more digits, a slice's together a [`Level`]. A slope that is a line in an
//! entry's share is [`linear_in_shares`].

use super::nearest::Quotient;
use super::wide::{LIMBS, Wide, exp_wide, log1p_wide_any, scaled_exp};
use super::{Element, Total, two_difference, two_sum};
use crate::ops::arithmetic::extended::{
    LN_2, Pair, Pairs, WIDTH, exp_lanes, exp_pair, exp_pair_any_cpu, fused,
};
use crate::ops::simd::{EXP_WIDE_FLOOR, F32Kernel};

/// Below this difference from a slice's largest entry, its exponential is
/// below 2^-865, and a pair holds it only to its last few bits.
pub(super) const FAR: f64 = -600.0;

/// Below this one, it is below 2^-4299: a zero of either type times anything
/// a gradient of float64s can be.
pub(super) const BEYOND: f64 = -2980.0;

/// Below this one, float64 alone holds an exponential to its last few bits,
/// and [`plain_exponentials`] stops following it.
pub(super) const FLOOR: f64 = EXP_WIDE_FLOOR;

/// [`SCALE`](super::carried::SCALE) times `log 2` as a pair of floats, within
/// 2^-99 of itself: a difference with it added has its exponential at `2^SCALE`
/// times itself.
const SHIFT: Pair = Pair(693.1471805599454, -4.5199270178446646e-14);

const NOTHING: Pair = Pair(0.0, 0.0);

/// At most what `far` exponentials past [`FAR`] add, each of them below
/// `2^-865`.
#[inline(always)]
pub(super) fn left_out(far: usize) -> f64 {
    far as f64 * 2f64.powi(-864)
}

/// A sum of exponentials, some of them left out of it for lying past [`FAR`].
#[derive(Clone, Copy)]
pub(crate) struct ExpSum {
    pub(super) sum: Pair,
    /// How many it was asked for, and how many of those are left out.
    terms: usize,
    far: usize,
}

impl ExpSum {
    /// That of no terms.
    pub(crate) const NONE: Self = Self {
        sum: NOTHING,
        terms: 0,
        far: 0,
    };

    /// That of what [`exponentials`] gives, `far` of them left out.
    #[inline(always)]
    pub(super) fn of(e: &[Pair], far: usize) -> Self {
        Self {
            sum: pair_sum(e),
            terms: e.len(),
            far,
        }
    }

    /// The sum with `term`, one that [`without`] took from it, back in it.
    #[inline(always)]
    pub(super) fn with(self, term: Pair) -> Self {
        Self {
            sum: self.sum.add(term),
            ..self
        }
    }

    /// The two sums as one.
    pub(crate) fn join(self, other: Self) -> Self {
        Self {
            sum: self.sum.add(other.sum),
            terms: self.terms + other.terms,
            far: self.far + other.far,
        }
    }

    /// How far it may lie from the sum of those it holds, of itself: each of
    /// them within 2^-94, moved by [`SHIFT`] or not, and the additions'
    /// roundings.
    #[inline(always)]
    pub(super) fn relative(self) -> f64 {
        2f64.powi(-94) + self.terms as f64 * 2f64.powi(-103)
    }

    /// At most what those it leaves out add.
    #[inline(always)]
    pub(super) fn left_out(self) -> f64 {
        left_out(self.far)
    }

    /// How far it may lie from the exact sum.
    #[inline(always)]
    pub(super) fn bound(self) -> f64 {
        self.sum.0 * self.relative() + self.left_out()
    }

    /// Its `log1p` by `of`, which gives that within 2^-95 of itself, and how far
    /// from the exact sum's it may lie: what the sum lacks moves it by less than
    /// it does the sum.
    #[inline(always)]
    pub(super) fn log1p(self, of: impl Fn(Pair) -> Pair) -> (Pair, f64) {
        let log = of(self.sum);
        (log, self.bound() + log.0 * 2f64.powi(-95))
    }

    /// One over a sum of one or more, and how far from one over the exact sum
    /// that may lie, of itself.
    #[inline(always)]
    pub(super) fn inverse<const FMA: bool>(self) -> (Pair, f64) {
        let inverse = Pair(1.0, 0.0).div::<FMA>(self.sum);
        (inverse, self.relative() + self.left_out())
    }

    /// How far one of its exponentials times [`Self::inverse`] may lie from that
    /// one's share of the exact sum, of itself.
    #[inline(always)]
    pub(super) fn relative_of_share(self) -> f64 {
        3.0 * self.relative() + self.left_out()
    }

    /// Whether those it leaves out may be more than what it holds.
    #[inline(always)]
    pub(super) fn outweighed(self) -> bool {
        self.far > 0 && self.sum.0 < 2f64.powi(-700)
    }
}

/// How `x` stands to the largest of the entries it is among, `m`, which is
/// finite: `x - m` exactly, as a pair, `-inf` as itself, and one past float64's
/// range below every other.
#[inline(always)]
pub(super) fn below_largest(x: f64, m: f64) -> (f64, f64) {
    let (high, low) = two_difference(x, m);
    if x == f64::NEG_INFINITY {
        (x, 0.0)
    } else if high.is_finite() {
        (high, low)
    } else {
        (f64::MIN, 0.0)
    }
}

/// Each entry's difference from the largest of them, `m`, exactly, as a pair,
/// into `d`: `-inf` for one without a share, which where the largest is `+inf`
/// is every one that is not, and in a slice of `-inf` every one. No entry is
/// NaN.
#[inline(always)]
pub(super) fn differences<T: Element>(z: &[T], m: f64, d: &mut Vec<(f64, f64)>) {
    d.clear();
    if m == f64::INFINITY {
        d.extend(z.iter().map(|v| {
            if v.wide() == m {
                (0.0, 0.0)
            } else {
                (f64::NEG_INFINITY, 0.0)
            }
        }));
    } else {
        d.extend(z.iter().map(|v| below_largest(v.wide(), m)));
    }
}

/// Whether an entry of `z` has any share of its slice, whose largest is `m`:
/// every one but `-inf`, and where `m` is `+inf` those that are it alone.
pub(super) fn has_share<T: Element>(z: &[T], m: f64) -> impl Fn(usize) -> bool {
    move |j| {
        let x = z[j].wide();
        x > f64::NEG_INFINITY && (m != f64::INFINITY || x == m)
    }
}

/// The exponent that an entry of a difference takes with `shift` added, and
/// whether it takes one: past [`FAR`] it does not, nor without a share, whose
/// sum with [`SHIFT`] is NaN. Zero where it does not.
#[inline(always)]
fn taken((high, low): (f64, f64), shift: Pair) -> (Pair, bool) {
    let moved = if shift.0 == 0.0 {
        Pair(high, low)
    } else {
        Pair(high, low).add(shift)
    };
    let near = moved.0 >= FAR;
    (if near { moved } else { NOTHING }, near)
}

/// The exponential of each of the differences `d`, into `e`: a pair within 2^-98
/// of itself, and one itself for a difference of zero. That of an entry without a
/// share is zero, and so is that of one past [`FAR`]: how many of those there are.
pub(super) fn exponentials(d: &[(f64, f64)], e: &mut Vec<Pair>) -> usize {
    moved_exponentials(d, NOTHING, e)
}

/// [`exponentials`] with `shift` added to each difference: nothing, or
/// [`SHIFT`], with which each is within 2^-94 of itself.
fn moved_exponentials(d: &[(f64, f64)], shift: Pair, e: &mut Vec<Pair>) -> usize {
    #[inline(always)]
    fn each<const FMA: bool>(d: &[(f64, f64)], shift: Pair, e: &mut Vec<Pair>) -> usize {
        e.clear();
        // Side by side only with fused multiply-adds, without which the lanes
        // are no faster.
        let (blocks, rest) = if FMA {
            d.as_chunks::<WIDTH>()
        } else {
            (&[][..], d)
        };
        for block in blocks {
            let taken = block.map(|d| taken(d, shift));
            let values = exp_lanes::<FMA>(Pairs::of(|lane| taken[lane].0));
            e.extend((0..WIDTH).map(|lane| {
                if taken[lane].1 {
                    values.lane(lane)
                } else {
                    NOTHING
                }
            }));
        }
        e.extend(rest.iter().map(|&d| match taken(d, shift) {
            (moved, true) => exp_pair::<FMA>(moved),
            _ => NOTHING,
        }));
        let far = |&&d: &&(f64, f64)| d.0 != f64::NEG_INFINITY && !taken(d, shift).1;
        d.iter().filter(far).count()
    }
    fused!(each(d: &[(f64, f64)], shift: Pair, e: &mut Vec<Pair>) -> usize)
}

/// An entry's exponential as a pair and a power of two, from its difference
/// `d` and what [`exponentials`] gives for it, `near`: that down to [`FAR`], a
/// scaled one to [`BEYOND`], and zero past it.
#[inline(always)]
pub(super) fn placed(d: (f64, f64), near: Pair) -> (Pair, i32) {
    if d.0 >= FAR {
        (near, 0)
    } else if d.0 >= BEYOND {
        let (value, power) = scaled_exp((-d.0, -d.1));
        (value, -power)
    } else {
        (NOTHING, 0)
    }
}

/// The sum of the [`exponentials`] of `d` but the one at `skip`, which stays in
/// `e` with the others.
#[inline(always)]
pub(super) fn pair_rest(d: &[(f64, f64)], skip: Option<usize>, e: &mut Vec<Pair>) -> ExpSum {
    let far = exponentials(d, e);
    without(e, skip, |e| ExpSum::of(e, far))
}

/// [`pair_rest`] at `2^SCALE` times itself, for a sum [`ExpSum::outweighed`] as
/// it is: one still past [`FAR`] with [`SHIFT`] added is below `2^-1864`.
#[cold]
#[inline(never)]
pub(super) fn scaled_rest(d: &[(f64, f64)], skip: Option<usize>) -> ExpSum {
    let mut e = Vec::new();
    let far = moved_exponentials(d, SHIFT, &mut e);
    without(&mut e, skip, |e| ExpSum::of(e, far))
}

/// The sum of `exp(z - m)` over `z` but its entry at `skip`, `m` finite and no
/// entry above it, or NaN.
pub(crate) fn exp_rest(z: &[f64], m: f64, skip: Option<usize>) -> ExpSum {
    #[inline(always)]
    fn lanes<const FMA: bool>(z: &[f64], m: f64, skip: Option<usize>) -> ExpSum {
        let mut sums = Pairs::of(|_| NOTHING);
        let mut far = 0;
        for (index, block) in z.chunks(WIDTH).enumerate() {
            let apart = |lane: usize| match block.get(lane) {
                Some(&x) if Some(index * WIDTH + lane) != skip => below_largest(x, m),
                _ => (f64::NEG_INFINITY, 0.0),
            };
            let taken = |lane: usize| taken(apart(lane), NOTHING);
            let values = if block.len() == WIDTH {
                exp_lanes::<FMA>(Pairs::of(|lane| taken(lane).0))
            } else {
                Pairs::of(|lane| match taken(lane) {
                    (exponent, true) => exp_pair::<FMA>(exponent),
                    _ => NOTHING,
                })
            };
            sums = sums.add(Pairs::of(|lane| {
                if taken(lane).1 {
                    values.lane(lane)
                } else {
                    NOTHING
                }
            }));
            far += (0..WIDTH)
                .filter(|&lane| apart(lane).0 != f64::NEG_INFINITY && !taken(lane).1)
                .count();
        }
        let halves = [0, 2, 4, 6].map(|k| sums.lane(k).add(sums.lane(k + 1)));
        ExpSum {
            sum: halves[0].add(halves[1]).add(halves[2].add(halves[3])),
            terms: z.len(),
            far,
        }
    }
    fused!(lanes(z: &[f64], m: f64, skip: Option<usize>) -> ExpSum)
}

/// The sum of the pairs `terms`, in four chains.
#[inline(always)]
pub(super) fn pair_sum(terms: &[Pair]) -> Pair {
    let mut chains = [NOTHING; 4];
    let (blocks, rest) = terms.as_chunks::<4>();
    for block in blocks {
        for lane in 0..4 {
            chains[lane] = chains[lane].add(block[lane]);
        }
    }
    for (lane, &term) in rest.iter().enumerate() {
        chains[lane] = chains[lane].add(term);
    }
    chains[0].add(chains[1]).add(chains[2].add(chains[3]))
}

/// What `of` makes of `terms` with nothing in the place of the one at `skip`,
/// which is as it was again after.
#[inline(always)]
pub(super) fn without<E: Copy + Default, R>(
    terms: &mut [E],
    skip: Option<usize>,
    of: impl FnOnce(&[E]) -> R,
) -> R {
    let own = skip.map(|at| std::mem::take(&mut terms[at]));
    let value = of(terms);
    if let (Some(at), Some(own)) = (skip, own) {
        terms[at] = own;
    }
    value
}

/// The exponential of each entry of a float32 slice in float64 alone, into
/// `out`, from the differences `d` that [`differences`] gives of it, `m` its
/// largest entry and finite: the vectorized one of the leading part, within an
/// ulp or two, and the trailing part put back to first order, within 2^-50 of
/// itself together. One past [`FLOOR`] stays there, at most `e^-700` too large:
/// how much all of those may be together. One without a share is zero.
pub(super) fn plain_exponentials(z: &[f32], m: f64, d: &[(f64, f64)], out: &mut Vec<f64>) -> f64 {
    out.clear();
    out.resize(z.len(), 0.0);
    plain_into(z, m, d.iter().copied(), out)
}

/// [`plain_exponentials`] into a row of its length, without the differences:
/// for a row that may hold a NaN, whose own value is NaN, and every one where
/// `m` is.
#[inline(always)]
pub(super) fn plain_row(z: &[f32], m: f64, out: &mut [f64]) -> f64 {
    let apart = z.iter().map(|&v| two_sum(f64::from(v), -m));
    plain_into(z, m, apart, out)
}

#[inline(always)]
fn plain_into(z: &[f32], m: f64, d: impl Iterator<Item = (f64, f64)>, out: &mut [f64]) -> f64 {
    F32Kernel::select().exp_shifted_wide(z, out, m);
    let mut floored = 0usize;
    for (value, (high, low)) in out.iter_mut().zip(d) {
        // The trailing part of a difference far below the floor is large.
        let near = high >= FLOOR;
        *value *= if near { 1.0 + low } else { 1.0 };
        floored += usize::from(!near & (high != f64::NEG_INFINITY));
    }
    // `e^-700` is below this.
    floored as f64 * 2f64.powi(-1009)
}

/// The sum of `terms`, each addition's error carried, in four chains that do
/// not wait on one another.
#[inline(always)]
pub(super) fn carried_sum(terms: &[f64]) -> f64 {
    let (sum, error) = carried_pair(terms);
    sum + error
}

/// [`carried_sum`] as a two-sum's pair: within `n 2^-105` times the sum of the
/// terms' magnitudes of their exact sum.
#[inline(always)]
pub(super) fn carried_pair(terms: &[f64]) -> (f64, f64) {
    let (mut sums, mut errors) = ([0.0; 4], [0.0; 4]);
    let (blocks, rest) = terms.as_chunks::<4>();
    for block in blocks {
        for lane in 0..4 {
            let (next, rounding) = two_sum(sums[lane], block[lane]);
            (sums[lane], errors[lane]) = (next, errors[lane] + rounding);
        }
    }
    for (lane, &term) in rest.iter().enumerate() {
        let (next, rounding) = two_sum(sums[lane], term);
        (sums[lane], errors[lane]) = (next, errors[lane] + rounding);
    }
    let (mut total, mut error) = (0.0, errors.iter().sum::<f64>());
    for value in sums {
        let (sum, rounding) = two_sum(total, value);
        (total, error) = (sum, error + rounding);
    }
    two_sum(total, error)
}

/// The sum of `terms`, none below zero, in eight chains merged pairwise, and
/// a bound on its rounding relative to it: `γ_k` for the `k` additions along
/// the longest of its paths. Without the carried errors that [`carried_sum`]
/// keeps, it does no arithmetic on subnormals for terms of `e^-700` and up.
pub(crate) fn chained(terms: &[f64]) -> (f64, f64) {
    let mut chains = [0.0f64; 8];
    let (blocks, rest) = terms.as_chunks::<8>();
    for block in blocks {
        for (chain, &term) in chains.iter_mut().zip(block) {
            *chain += term;
        }
    }
    for (chain, &term) in chains.iter_mut().zip(rest) {
        *chain += term;
    }
    let [a, b, c, d, e, f, g, h] = chains;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    let k = (blocks.len() + 4) as f64 * 2f64.powi(-53);
    (sum, k / (1.0 - k) * (1.0 + 2f64.powi(-50)))
}

/// An exponential as the whole-number paths take it, to more digits at each
/// level: a number in limbs, and how far from it the exact one may lie, either
/// way, as a power of two of it -- none where it is exact.
#[derive(Clone)]
pub(super) struct Exponential {
    value: Wide,
    reach: Option<i64>,
}

impl Exponential {
    /// The floor of one that is followed as far down as any is, nearly to
    /// [`BEYOND`].
    pub(super) const DEEPEST: i64 = -4296;

    /// `e^d` for an exact difference `d` at `level`, a pair at the first and as
    /// many limbs as [`LIMBS`] says at each after it: exactly one at a
    /// difference of zero, and nothing at `-inf`. Not
    /// [`followed`](Self::followed) down to `2^floor` it is anything from zero
    /// to that, half of it either way of its middle.
    pub(super) fn at(d: (f64, f64), level: usize, floor: i64) -> Self {
        let (high, low) = d;
        let exact = |value: f64| Self {
            value: Wide::of(value),
            reach: None,
        };
        if high == 0.0 {
            return exact(1.0);
        }
        if high == f64::NEG_INFINITY {
            return exact(0.0);
        }
        let (value, reach) = if !Self::followed(d, floor) {
            let mut middle = Wide::of(1.0);
            middle.e += floor - 1;
            (middle, 0)
        } else if level > 0 {
            let l = LIMBS[level - 1];
            (exp_wide((-high, -low), l), 88 - 64 * l as i64)
        } else if high >= FAR {
            (Wide::pair(exp_pair_any_cpu(Pair(high, low)), 0, 3), -95)
        } else {
            let (pair, power) = scaled_exp((-high, -low));
            (Wide::pair(pair, -power, 3), -95)
        };
        Self {
            value,
            reach: Some(reach),
        }
    }

    /// Whether `e^d` is taken for itself where the floor is `2^floor`: down to
    /// two nats below it.
    pub(super) fn followed(d: (f64, f64), floor: i64) -> bool {
        d.0 >= floor as f64 * LN_2.0 - 2.0
    }

    /// Its parts at the end `side` of what it may lack -- the low end at `-1`,
    /// the high one at `1`, and itself at zero -- as floats and the powers of
    /// two they stand at.
    pub(super) fn parts(&self, side: f64) -> impl Iterator<Item = (f64, i32)> + '_ {
        let reach = self.reach.filter(|_| side != 0.0);
        let lacking = reach.map(|reach| self.value.parts(side, reach));
        self.value
            .parts(1.0, 0)
            .chain(lacking.into_iter().flatten())
    }

    /// Those parts, each times the three factors, onto `products`.
    pub(super) fn push(&self, side: f64, [a, b, c]: [f64; 3], products: &mut Vec<([f64; 4], i32)>) {
        let parts = self.parts(side);
        products.extend(parts.map(|(part, place)| ([part, a, b, c], place)));
    }
}

/// Where an [`Exponential`] is taken: at its low end, at its high one, and
/// itself.
const SIDES: [f64; 3] = [-1.0, 1.0, 0.0];

/// The exponentials of a slice's entries `kept` at a level of a whole-number
/// path, each followed no further down than that level's digits reach below
/// one.
pub(super) struct Level<'a> {
    d: &'a [(f64, f64)],
    kept: &'a [usize],
    index: usize,
    floor: i64,
    terms: Vec<Exponential>,
}

impl<'a> Level<'a> {
    pub(super) fn at(index: usize, d: &'a [(f64, f64)], kept: &'a [usize]) -> Self {
        let floor = match index {
            0 => -200,
            _ => -(64 * LIMBS[index - 1] as i64 + 40),
        };
        let terms = kept.iter().map(|&j| Exponential::at(d[j], index, floor));
        Self {
            d,
            kept,
            index,
            floor,
            terms: terms.collect(),
        }
    }

    /// Their sum, each at the end `side` of what it may lack.
    fn sum(&self, side: f64) -> Total {
        Total::of_pieces(self.terms.iter().flat_map(|term| term.parts(side)))
    }

    /// The logarithm of one more than that sum, to `l` limbs.
    pub(super) fn log1p(&self, side: f64, l: usize) -> Wide {
        let (_, limbs, least) = self.sum(side).difference();
        log1p_wide_any(&Wide::cut(&limbs, i64::from(least), l + 1), l)
    }

    /// Entry `c`'s: as it stands in the sum where that follows it, and
    /// otherwise followed for itself.
    fn own(&self, c: usize) -> Exponential {
        match self.kept.binary_search(&c) {
            Ok(index) if Exponential::followed(self.d[c], self.floor) => self.terms[index].clone(),
            _ => Exponential::at(self.d[c], self.index, Exponential::DEEPEST),
        }
    }
}

/// What an exponential, or a sum of them, is taken times: a sum of products of
/// three floats at powers of two.
pub(super) type Factor = Vec<([f64; 3], i32)>;

/// `(a p_c + b) / n` for each of `pending`, `p_c = e_c / S` entry `c`'s share of
/// its slice's exponentials, `a` and `b` what `line` gives for it and `n` what
/// `over` holds, an exact zero as `zero`: in whole numbers, `(a e_c + b S) / (n
/// S)`. At each level it is taken at the two corners of what `e_c` and the
/// others' sum `S - e_c` may lack, the one at its low end beside the other at its
/// high one. A share grows with the one and falls with the other, so that the
/// value lies between those, whatever the sign of `a`, and is settled where they
/// agree; past the last level it is the value at the exponentials themselves.
#[cold]
#[inline(never)]
pub(super) fn linear_in_shares(
    (d, kept): (&[(f64, f64)], &[usize]),
    pending: &[usize],
    line: &dyn Fn(usize) -> [Factor; 2],
    (over, zero): (&Total, f64),
    round: Quotient,
    out: &mut dyn FnMut(usize, f64),
) {
    let mut pending: Vec<_> = pending.iter().map(|&c| (c, line(c))).collect();
    for index in 0..=LIMBS.len() {
        let level = Level::at(index, d, kept);
        let [low, high, middle] = SIDES.map(|side| level.sum(side).pieces());
        pending.retain(|(c, line)| {
            let own = level.own(*c);
            let [least, most, itself] =
                SIDES.map(|side| Total::of_pieces(own.parts(side)).pieces());
            // With the entry's exponential at `e`, beside the others' sum: what
            // `s` holds besides `mine`, the entry's part of it.
            let corner = |s: &[(f64, i32)], mine: &[(f64, i32)], e: &[(f64, i32)]| {
                let less = mine.iter().map(|&(part, place)| (-part, place));
                let sum = s.iter().copied().chain(less).chain(e.iter().copied());
                let sum = Total::of_pieces(sum);
                let mut terms = Vec::new();
                for (factor, of) in line.iter().zip([e, &sum.pieces()]) {
                    for &([a, b, c], at) in factor {
                        let times = |&(part, place): &(f64, i32)| ([part, a, b, c], place + at);
                        terms.extend(of.iter().map(times));
                    }
                }
                let numerator = Total::of_scaled(&terms);
                if numerator.below_zero().is_none() {
                    return zero;
                }
                round(numerator, sum.times(over))
            };
            let ends = [corner(&low, &least, &most), corner(&high, &most, &least)];
            let value = if ends[0].to_bits() == ends[1].to_bits() {
                ends[0]
            } else if index == LIMBS.len() {
                corner(&middle, &itself, &itself)
            } else {
                return true;
            };
            out(*c, value);
            false
        });
        if pending.is_empty() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::nearest::rounding;
    use super::*;

    const NONE: (f64, f64) = (f64::NEG_INFINITY, 0.0);

    #[test]
    fn a_difference_past_the_floats_lies_below_every_other() {
        let mut d = Vec::new();
        differences(&[1e308, -1e308, f64::NEG_INFINITY, 0.1], 1e308, &mut d);
        assert_eq!(d, [(0.0, 0.0), (f64::MIN, 0.0), NONE, (-1e308, 0.1)]);
        differences(
            &[f64::INFINITY, 2.0, f64::NEG_INFINITY],
            f64::INFINITY,
            &mut d,
        );
        assert_eq!(d, [(0.0, 0.0), NONE, NONE]);
        differences(&[f32::NEG_INFINITY; 2], f64::NEG_INFINITY, &mut d);
        assert_eq!(d, [NONE; 2]);
    }

    /// Nine of them: a block side by side, and one more by itself.
    #[test]
    fn exponentials_of_nothing_are_ones_and_far_ones_are_counted() {
        let mut e = Vec::new();
        assert_eq!(exponentials(&[(0.0, 0.0); 9], &mut e), 0);
        assert_eq!(e, [Pair(1.0, 0.0); 9]);
        let d = [
            (0.0, 0.0),
            NONE,
            (-601.0, 0.0),
            (f64::MIN, 0.0),
            (-1.0, 0.0),
        ];
        let d: Vec<_> = d.iter().copied().cycle().take(9).collect();
        assert_eq!(exponentials(&d, &mut e), 4);
        for (e, d) in e.iter().zip(&d) {
            let want = if d.0 >= FAR { d.0.exp() } else { 0.0 };
            assert!((e.0 - want).abs() <= 1e-15);
        }
        // `2^SCALE` times each, but for those past it still.
        assert_eq!(moved_exponentials(&d, SHIFT, &mut e), 2);
        for (e, d) in e.iter().zip(&d) {
            let want = if d.0 >= FAR + -SHIFT.0 {
                (d.0 + SHIFT.0).exp()
            } else {
                0.0
            };
            assert!((e.0 - want).abs() <= want * 1e-12);
        }
        let whole = 2f64.powi(super::super::carried::SCALE);
        assert!(((e[0].0 - whole) + e[0].1).abs() <= whole * 2f64.powi(-94));
    }

    #[test]
    fn a_sum_says_how_far_off_it_may_be() {
        let z = [0.5, -0.25, f64::NEG_INFINITY, -700.0, 0.5];
        let mut d = Vec::new();
        differences(&z, 0.5, &mut d);
        let mut e = Vec::new();
        for (skip, share) in [(Some(0), 1.0), (None, 2.0)] {
            let sums = [exp_rest(&z, 0.5, skip), pair_rest(&d, skip, &mut e)];
            for sum in sums {
                assert!((sum.sum.0 - (share + (-0.75f64).exp())).abs() < 1e-15);
                assert!(sum.left_out() == 2f64.powi(-864) && !sum.outweighed());
                assert!(sum.bound() > sum.sum.0 * 2f64.powi(-94));
            }
            assert_eq!(e[0], Pair(1.0, 0.0));
        }
        let parts = [
            exp_rest(&z[..2], 0.5, Some(0)),
            exp_rest(&z[2..], 0.5, None),
        ];
        let joined = parts[0].join(parts[1]);
        assert_eq!(joined.sum, exp_rest(&z, 0.5, Some(0)).sum);
        assert_eq!((joined.terms, joined.far), (5, 1));
        // Nothing but the far one: `e^-700.5` at `2^1000` times itself.
        let few = [(0.0, 0.0), (-700.5, 0.0)];
        assert!(pair_rest(&few, Some(0), &mut e).outweighed());
        let scaled = scaled_rest(&few, Some(0)).sum.0;
        assert!((scaled / (SHIFT.0 - 700.5).exp() - 1.0).abs() < 1e-12);
    }

    /// Each level's ends hold those of the next, however far down the
    /// exponential lies; one below its floor lies between zero and that.
    #[test]
    fn an_exponential_lies_between_its_ends() {
        let order = |a: (&Exponential, f64), b: (&Exponential, f64)| {
            let less = b.0.parts(b.1).map(|(part, place)| (-part, place));
            Total::of_pieces(a.0.parts(a.1).chain(less)).order()
        };
        for d in [
            (-1.0, 0.0),
            (-0.1, 1e-18),
            (-650.25, 3e-14),
            (-2900.5, -1e-13),
        ] {
            let levels = [0, 1, 2, 3].map(|level| Exponential::at(d, level, Exponential::DEEPEST));
            for pair in levels.windows(2) {
                let (wide, close) = (&pair[0], &pair[1]);
                assert!(order((wide, -1.0), (close, -1.0)).is_le(), "{d:?}");
                assert!(order((close, 1.0), (wide, 1.0)).is_le(), "{d:?}");
                assert!(order((close, -1.0), (close, 0.0)).is_lt(), "{d:?}");
                assert!(order((close, 0.0), (close, 1.0)).is_lt(), "{d:?}");
            }
        }
        let of = |d: f64, side: f64| -> f64 {
            let taken = Exponential::at((d, 0.0), 1, -100);
            let parts = taken.parts(side);
            parts.map(|(part, place)| part * 2f64.powi(place)).sum()
        };
        // `e^-200` lies below `2^-100`; at a difference of zero, or without a
        // share, it is exact.
        assert_eq!((of(-200.0, -1.0), of(-200.0, 1.0)), (0.0, 2f64.powi(-100)));
        assert_eq!((of(0.0, -1.0), of(0.0, 1.0)), (1.0, 1.0));
        assert_eq!(of(f64::NEG_INFINITY, 1.0), 0.0);
    }

    /// `f32::MIN - 5` leaves a trailing part of `5`, and `-1e10 - 3.4e38` one
    /// of `-1e10`: neither says anything of an exponential at its floor.
    #[test]
    fn a_floored_exponential_is_never_below_zero() {
        let rows: [&[f32]; 3] = [&[5.0, f32::MIN], &[3.4e38, -1e10], &[3.4e38, 1e25, 1.0]];
        for z in rows {
            let m = f64::from(z[0]);
            let (mut d, mut found) = (Vec::new(), Vec::new());
            differences(z, m, &mut d);
            let excess = plain_exponentials(z, m, &d, &mut found);
            assert_eq!(excess, (z.len() - 1) as f64 * 2f64.powi(-1009));
            assert_eq!(found[0], 1.0);
            assert!(found[1..].iter().all(|&v| v > 0.0 && v <= excess));
            let mut row = vec![0.0; z.len()];
            assert_eq!(plain_row(z, m, &mut row), excess);
            assert_eq!(row, found);
        }
        let mut row = [0.0; 3];
        assert_eq!(
            plain_row(&[1.0, f32::NEG_INFINITY, 0.0], 1.0, &mut row),
            0.0
        );
        assert_eq!(row[1], 0.0);
        assert!((row[2] - (-1f64).exp()).abs() < 1e-15);
    }

    #[test]
    fn a_term_left_out_is_put_back() {
        let mut terms = [1.0, 2.0, 4.0];
        assert_eq!(without(&mut terms, Some(1), carried_sum), 5.0);
        assert_eq!(without(&mut terms, None, |terms| chained(terms).0), 7.0);
        assert_eq!(terms, [1.0, 2.0, 4.0]);
    }

    /// Halfway between two floats beside entries too deep to be followed: those
    /// say to which side the exact value lies.
    #[test]
    fn a_line_in_a_share_is_settled_by_the_entries_beside_it() {
        let line = |d: &[(f64, f64)], c: usize, a: &[f64], b: &[f64], n: f64| {
            let [a, b] = [a, b].map(|part| part.iter().map(|&x| ([x, 1.0, 1.0], 0)).collect());
            let factors: [Factor; 2] = [a, b];
            let kept: Vec<usize> = (0..d.len()).filter(|&j| d[j] != NONE).collect();
            let mut value = f64::NAN;
            linear_in_shares(
                (d, &kept),
                &[c],
                &|_| factors.clone(),
                (&Total::of_pieces([(n, 0)]), -0.0),
                rounding::<f64>(),
                &mut |at, v| {
                    assert_eq!(at, c);
                    value = v;
                },
            );
            value
        };
        let (one, deep) = ((0.0, 0.0), (-5000.0, 0.0));
        let half = f64::EPSILON / 2.0;
        // Three equal shares and one entry without any: `p = 1/3`, exactly.
        let even = [one, NONE, one, one];
        assert_eq!(line(&even, 2, &[1.0], &[], 1.0), 1.0 / 3.0);
        assert_eq!(line(&even, 1, &[1.0], &[-2.0], 4.0), -0.5);
        assert_eq!(
            line(&even, 0, &[3.0], &[-1.0], 7.0).to_bits(),
            (-0.0f64).to_bits()
        );
        // Of `(1 + 3 u) p` with `p` one or just below: to the even neighbour, or
        // the one below; and of `(1 + u) p` the other way about, below zero too.
        for sign in [1.0, -1.0] {
            let [a, b] = [[sign, 3.0 * sign * half], [sign, sign * half]];
            assert_eq!(
                line(&[one, NONE], 0, &a, &[], 1.0),
                sign * (1.0 + 4.0 * half)
            );
            assert_eq!(
                line(&[one, deep], 0, &a, &[], 1.0),
                sign * (1.0 + 2.0 * half)
            );
            assert_eq!(line(&[one, NONE], 0, &b, &[], 1.0), sign);
            // `2 b - b p`: above the halfway point where `p` is below one.
            let twice = b.map(|part| 2.0 * part);
            let less = b.map(|part| -part);
            assert_eq!(
                line(&[one, deep], 0, &less, &twice, 1.0),
                sign * (1.0 + 2.0 * half)
            );
            assert_eq!(line(&[one, NONE], 0, &less, &twice, 1.0), sign);
        }
        // What is left of a slope by the others alone is a zero of its sign.
        let left = line(&[one, deep], 0, &[1.0], &[-1.0], 1.0);
        assert!(left == 0.0 && left.is_sign_negative());
        let left = line(&[one, deep], 0, &[-1.0], &[1.0], 1.0);
        assert!(left == 0.0 && left.is_sign_positive());
    }
}
