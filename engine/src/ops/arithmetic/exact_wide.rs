// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Positive numbers to as many bits as an answer needs: the last resort of
//! the slopes whose pairs of floats may not say which value is nearest, and
//! the exponentials and logarithms they take.

use super::nearest::Quotient;
use super::{
    Exact, Total, at_least, fold, power_of_two, product_error, product_of, shifted, subtract,
};
use crate::ops::arithmetic::extended::{LN_2, LOG2_E, Pair, exp_pair_any_cpu};

/// The limbs the last resorts take a value to, level by level.
pub(super) const LIMBS: [usize; 6] = [3, 5, 9, 17, 33, 65];

/// `log 2`'s third float64, past [`LN_2`]'s two, which leave out 2^-164.
const LN_2_THIRD: f64 = 5.707_708_438_416_212e-34;

/// `e^-y` for `y = high + low` from -2980 to 2980, `low` within half an ulp
/// of `high`, as a pair and a power of two, `v 2^-k`, within 2^-100 of it:
/// `y - k log 2`, at most a half of `log 2` in size, as a pair from `log 2`
/// in three floats, and its exponential. A pair of `e^-y` itself holds only
/// its last few bits past 670, and leaves the range past -709.
pub(super) fn scaled_exp(y: (f64, f64)) -> (Pair, i32) {
    let (value, k) = scaled_exp_any(y);
    (value, k as i32)
}

/// [`scaled_exp`] for `y` up to `2^35` in size, `k` a whole float: the
/// reduction keeps its 2^-100, `k LN_2_THIRD` rounding at 2^-128 and the
/// three floats of `log 2` leaving out `k 2^-164`, under 2^-128 as well.
pub(super) fn scaled_exp_any((high, low): (f64, f64)) -> (Pair, f64) {
    let k = (high * LOG2_E.0).round();
    let (lead, middle) = (k * LN_2.0, k * LN_2.1);
    // `high - lead` is exact: the two are within a factor of two of each
    // other, or `lead` is zero.
    let r = Pair(high - lead, 0.0)
        .add(Pair(low, 0.0))
        .add(Pair(-product_error(k, LN_2.0, lead), 0.0))
        .add(Pair(-middle, -product_error(k, LN_2.1, middle)))
        .add(Pair(-k * LN_2_THIRD, 0.0));
    (exp_pair_any_cpu(r.neg()), k)
}

/// A positive number to some `64 l` bits, `m 2^e` with `m` in at most `l`
/// limbs, each step rounded towards zero: for the slopes' last resort, where
/// a pair of floats does not say which value is nearest.
#[derive(Clone)]
pub(super) struct Wide {
    m: Vec<u64>,
    pub(super) e: i64,
}

impl Wide {
    /// `m 2^e`, its leading `l` limbs kept.
    pub(super) fn cut(mut m: Vec<u64>, mut e: i64, l: usize) -> Self {
        while m.last() == Some(&0) {
            m.pop();
        }
        let extra = m.len().saturating_sub(l);
        m.drain(..extra);
        e += 64 * extra as i64;
        Self { m, e }
    }

    /// A float that is not negative, exactly.
    pub(super) fn of(x: f64) -> Self {
        let exact = Exact::float(x).expect("finite");
        Self::cut(vec![exact.magnitude], i64::from(exact.exponent), 1)
    }

    /// A pair of floats that is not negative, `high + low`, times `2^power`.
    pub(super) fn pair(value: Pair, power: i32, l: usize) -> Self {
        let mut wide = Self::of(value.0).plus(&Self::of(value.1.abs()), value.1 < 0.0, l);
        wide.e += i64::from(power);
        wide
    }

    /// The place just above its leading bit; far below every other for zero.
    pub(super) fn top(&self) -> i64 {
        self.m.last().map_or(i64::MIN / 4, |&last| {
            self.e + 64 * self.m.len() as i64 - i64::from(last.leading_zeros())
        })
    }

    pub(super) fn times(&self, other: &Self, l: usize) -> Self {
        Self::cut(product_of(&self.m, &other.m), self.e + other.e, l)
    }

    /// Over a whole number, to `l` limbs and one more below: the dividend
    /// carried down that far.
    pub(super) fn over(&self, n: u64, l: usize) -> Self {
        let pad = (l + 1).saturating_sub(self.m.len()).max(1);
        let mut m: Vec<u64> = std::iter::repeat_n(0, pad)
            .chain(self.m.iter().copied())
            .collect();
        let mut rest = 0u128;
        for limb in m.iter_mut().rev() {
            let current = (rest << 64) | u128::from(*limb);
            *limb = (current / u128::from(n)) as u64;
            rest = current % u128::from(n);
        }
        Self::cut(m, self.e - 64 * pad as i64, l)
    }

    /// Whether it is larger than `other`: the higher leading bit, or at the
    /// same one the first limb that differs, both aligned to the lower
    /// power of two.
    pub(super) fn exceeds(&self, other: &Self) -> bool {
        if self.top() != other.top() {
            return self.top() > other.top();
        }
        let base = self.e.min(other.e);
        let a = shifted(&self.m, (self.e - base) as usize);
        let b = shifted(&other.m, (other.e - base) as usize);
        !at_least(&b, &a)
    }

    /// The sum, or with `minus` the difference from the larger `self`; a term
    /// wholly below the limbs kept is left out.
    pub(super) fn plus(&self, other: &Self, minus: bool, l: usize) -> Self {
        let below = 64 * (l as i64 + 1);
        if other.top() < self.top() - below {
            return self.clone();
        }
        if self.top() < other.top() - below {
            return other.clone();
        }
        let base = self.e.min(other.e);
        let mut a = shifted(&self.m, (self.e - base) as usize);
        let b = shifted(&other.m, (other.e - base) as usize);
        a.resize(a.len().max(b.len()) + 1, 0);
        if minus {
            subtract(&mut a, &b);
        } else {
            let mut carry = false;
            for (index, limb) in a.iter_mut().enumerate() {
                let (sum, first) = limb.overflowing_add(b.get(index).copied().unwrap_or(0));
                let (sum, second) = sum.overflowing_add(u64::from(carry));
                *limb = sum;
                carry = first || second;
            }
        }
        Self::cut(a, base, l)
    }

    /// Its whole part's last two bits, and what it has below one.
    pub(super) fn whole_and_rest(&self) -> (u64, Self) {
        if self.e >= 0 {
            let last = self.m.first().map_or(0, |&limb| limb << self.e.min(2));
            return (last & 3, Self::of(0.0));
        }
        let point = self.e.unsigned_abs();
        let bit =
            |at: u64| (self.m.get((at / 64) as usize)).map_or(0, |&limb| (limb >> (at % 64)) & 1);
        let whole = bit(point) | (bit(point + 1) << 1);
        let (limb, shift) = ((point / 64) as usize, point % 64);
        let mut m: Vec<u64> = self.m.iter().take(limb + 1).copied().collect();
        if let Some(last) = m.get_mut(limb) {
            *last &= (1u64 << shift).wrapping_sub(1);
        }
        let l = m.len();
        (whole, Self::cut(m, self.e, l))
    }

    /// Its value times `sign 2^power` as exact floats and their powers of
    /// two: each limb's halves, from the least up.
    pub(super) fn parts(
        &self,
        sign: f64,
        power: i64,
    ) -> impl DoubleEndedIterator<Item = (f64, i32)> + '_ {
        self.m.iter().enumerate().flat_map(move |(index, &limb)| {
            let place = self.e + 64 * index as i64 + power;
            [
                (sign * (limb & 0xffff_ffff) as f64, place as i32),
                (sign * (limb >> 32) as f64, (place + 32) as i32),
            ]
        })
    }
}

/// `2 atanh(z) = log((1 + z) / (1 - z))`, for `z` at most a third: twice
/// `z + z^3 / 3 + z^5 / 5 + ...`, to where a term falls below the limbs kept;
/// zero for zero, whose terms never fall below it.
pub(super) fn atanh_twice(z: &Wide, l: usize) -> Wide {
    if z.m.is_empty() {
        return z.clone();
    }
    let square = z.times(z, l);
    let (mut power, mut sum) = (z.clone(), z.clone());
    for k in (3u64..).step_by(2) {
        power = power.times(&square, l);
        let term = power.over(k, l);
        if term.top() < sum.top() - 64 * l as i64 - 8 {
            break;
        }
        sum = sum.plus(&term, false, l);
    }
    sum.e += 1;
    sum
}

/// `e^r - 1`, for `r` from zero to `log 4`: `r + r^2 / 2 + ...`, every term
/// positive, to where a term falls below the limbs kept, so that it is as
/// close relative to itself however small; zero for zero.
pub(super) fn expm1_series(r: &Wide, l: usize) -> Wide {
    let (mut term, mut sum) = (r.clone(), r.clone());
    for n in 2u64.. {
        term = term.times(r, l).over(n, l);
        if zero(&term) || term.top() < sum.top() - 64 * l as i64 - 8 {
            break;
        }
        sum = sum.plus(&term, false, l);
    }
    sum
}

/// `e^r`, for `r` from zero to `log 4`.
pub(super) fn exp_series(r: &Wide, l: usize) -> Wide {
    Wide::of(1.0).plus(&expm1_series(r, l), false, l)
}

/// `u = e^-y` to `l` limbs, within a relative 2^-(64 l - 88) of itself, for
/// `y = high + low` above zero and at most 2980, `low` within half an ulp of
/// `high`: `2^-k e^r`, `r = k log 2 - y` from `log 2` to under `log 4` with `k`
/// one past `high / log 2` taken upwards, and `log 2` as `2 atanh(1 / 3)`.
/// Each step's rounding is below 2^-64(l - 1) of its result, and some ten
/// thousand of them, `k` up to 4300, reach 2^-(64 l - 80). Past 2980, to
/// `2^35`, `k` times what `log 2` lacks adds up to 36 bits more, which a limb
/// beyond those the result needs takes in.
pub(super) fn exp_wide((high, low): (f64, f64), l: usize) -> Wide {
    let y = Wide::of(high).plus(&Wide::of(low.abs()), low < 0.0, l);
    exp_neg(&y, high, l)
}

/// [`exp_wide`] of `y` itself, to `l` limbs, and `approx` within a few ulps
/// of it, which places `k`.
pub(super) fn exp_neg(y: &Wide, approx: f64, l: usize) -> Wide {
    let k = (approx * LOG2_E.0).ceil() + 1.0;
    let r = log_2_wide(l).times(&Wide::of(k), l).plus(y, true, l);
    let mut u = exp_series(&r, l);
    u.e -= k as i64;
    u
}

/// `log 2` to `l` limbs, as `2 atanh(1 / 3)`: taken once for each `l` on a
/// thread and kept, as a slice's last resort takes the exponentials of all
/// its entries at once.
pub(super) fn log_2_wide(l: usize) -> Wide {
    thread_local! {
        static KNOWN: std::cell::RefCell<Vec<(usize, Wide)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    KNOWN.with(|known| {
        if let Some((_, value)) = known.borrow().iter().find(|(limbs, _)| *limbs == l) {
            return value.clone();
        }
        let value = atanh_twice(&Wide::of(1.0).over(3, l), l);
        known.borrow_mut().push((l, value.clone()));
        value
    })
}

/// `π` to `l` limbs, as `2 Σ k! / (2k + 1)!!`: every term `k / (2k + 1)` of
/// the one before, under half of it, to where a term falls below the limbs
/// kept. Taken once for each `l` on a thread and kept, as [`log_2_wide`].
pub(super) fn pi_wide(l: usize) -> Wide {
    thread_local! {
        static KNOWN: std::cell::RefCell<Vec<(usize, Wide)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    KNOWN.with(|known| {
        if let Some((_, value)) = known.borrow().iter().find(|(limbs, _)| *limbs == l) {
            return value.clone();
        }
        let (mut term, mut sum) = (Wide::of(1.0), Wide::of(1.0));
        for k in 1u64.. {
            term = term.times(&Wide::of(k as f64), l).over(2 * k + 1, l);
            if term.top() < sum.top() - 64 * l as i64 - 8 {
                break;
            }
            sum = sum.plus(&term, false, l);
        }
        sum.e += 1;
        known.borrow_mut().push((l, sum.clone()));
        sum
    })
}

/// `2 / π` to `l` limbs: Newton's iteration for `π`'s reciprocal from a
/// float, each step `y (2 - π y)` squaring its error. Taken once for each
/// `l` on a thread and kept, as [`pi_wide`].
pub(super) fn two_over_pi_wide(l: usize) -> Wide {
    thread_local! {
        static KNOWN: std::cell::RefCell<Vec<(usize, Wide)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    KNOWN.with(|known| {
        if let Some((_, value)) = known.borrow().iter().find(|(limbs, _)| *limbs == l) {
            return value.clone();
        }
        let (pi, two) = (pi_wide(l + 1), Wide::of(2.0));
        let mut y = Wide::of(std::f64::consts::FRAC_1_PI);
        for _ in 0..(64 * l).ilog2() + 2 {
            y = y.times(&two.plus(&pi.times(&y, l + 1), true, l + 1), l + 1);
        }
        let mut value = Wide::cut(y.m, y.e, l);
        value.e += 1;
        known.borrow_mut().push((l, value.clone()));
        value
    })
}

/// `1 / √s` to `l` limbs by Newton's iteration from `estimate`, within a few
/// ulps of it: each step `y (3 - s y^2) / 2` squares the error.
pub(super) fn inverse_sqrt_wide(s: &Wide, estimate: f64, l: usize) -> Wide {
    let mut y = Wide::of(estimate);
    for _ in 0..(64.0 * l as f64 / 50.0).log2().ceil() as usize + 1 {
        let t = s.times(&y.times(&y, l + 1), l + 1);
        y = y.times(&Wide::of(3.0).plus(&t, true, l + 1), l + 1);
        y.e -= 1;
    }
    y
}

/// `Σ q^n / (2n + 1)!!` for a positive `q` to `l` limbs, `estimate` within a
/// few ulps of `q`: every term positive and `q / (2n + 1)` of the one
/// before, to where a term past `2q`, after which each is under half the one
/// before, falls below the limbs kept. Times `x e^-x²` for `q = 2x²` it is
/// `erf(x) √π / 2`.
pub(super) fn gauss_sum_wide(q: &Wide, estimate: f64, l: usize) -> Wide {
    let (mut term, mut sum) = (Wide::of(1.0), Wide::of(1.0));
    for k in (3u64..).step_by(2) {
        term = term.times(q, l).over(k, l);
        if k as f64 > 2.0 * estimate + 2.0 && term.top() < sum.top() - 64 * l as i64 - 8 {
            break;
        }
        sum = sum.plus(&term, false, l);
    }
    sum
}

/// `log1p(u)` to `l` limbs, for `u` from zero to one: `2 atanh(u / (2 + u))`,
/// the reciprocal of `2 + u` by Newton's iteration from 0.4, which takes it
/// from within a fifth to the limbs kept, squaring its error at each step.
pub(super) fn log1p_wide(u: &Wide, l: usize) -> Wide {
    let divisor = Wide::of(2.0).plus(u, false, l);
    let (two, mut inverse) = (Wide::of(2.0), Wide::of(0.4));
    for _ in 0..(64 * l).ilog2() + 2 {
        let product = divisor.times(&inverse, l);
        inverse = inverse.times(&two.plus(&product, true, l), l);
    }
    atanh_twice(&u.times(&inverse, l), l)
}

/// What a value is at a number's parts, `(part, power)` each: at one end or
/// the other of what the number may lack.
pub(super) type Ends<'a> = dyn Fn(&[(f64, i32)]) -> f64 + 'a;

/// The value nearest the quotient `at` makes of a positive number's parts,
/// where `wide` gives the number to `l` limbs within a relative
/// 2^-(64 l - 88) of itself: with that taken off and put on, at more limbs
/// until both ends round alike. The slopes' quotients move one way with the
/// number, so that the exact one lies between the ends and rounds as they
/// do; and none is a halfway point, but where the number drops out. Past 65
/// limbs, which no input has needed, the value at the number itself.
pub(super) fn settled(wide: &dyn Fn(usize) -> Wide, at: &Ends<'_>) -> f64 {
    let mut value = Wide::of(0.0);
    for l in LIMBS {
        value = wide(l);
        let reach = 88 - 64 * l as i64;
        let [low, high] = [-1.0, 1.0].map(|side| {
            let parts: Vec<_> = value
                .parts(1.0, 0)
                .chain(value.parts(side, reach))
                .collect();
            at(&parts)
        });
        if low.to_bits() == high.to_bits() {
            return low;
        }
    }
    at(&value.parts(1.0, 0).collect::<Vec<_>>())
}

/// The quotient of two sums of scaled products, rounded once by `round`;
/// a numerator of zero gives `+0` times `g`.
pub(super) fn quotient(
    numerator: &[([f64; 4], i32)],
    divisor: &[([f64; 4], i32)],
    g: f64,
    round: Quotient,
) -> f64 {
    let numerator = Total::of_scaled(numerator);
    if numerator.positive == numerator.negative {
        return 0.0 * g;
    }
    round(numerator, Total::of_scaled(divisor))
}

/// A positive quantity held between two wide numbers, the lower first.
#[derive(Clone)]
pub(super) struct Span(pub(super) [Wide; 2]);

/// Whether a wide number is zero.
pub(super) fn zero(w: &Wide) -> bool {
    w.top() == i64::MIN / 4
}

/// `w` moved down, or with `up` up, by `2^(100 - 64 l)` of itself: past
/// what each step at `l` limbs may lose, within 2^-(64 l - 96) of what it
/// forms.
pub(super) fn widen(w: Wide, up: bool, l: usize) -> Wide {
    if zero(&w) {
        return w;
    }
    let mut part = w.clone();
    part.e += 100 - 64 * l as i64;
    w.plus(&part, !up, l)
}

/// `a - b`, or zero where `b` is not below it.
fn minus(a: &Wide, b: &Wide, l: usize) -> Wide {
    if a.exceeds(b) {
        a.plus(b, true, l)
    } else {
        Wide::of(0.0)
    }
}

impl Span {
    pub(super) fn exact(w: Wide) -> Self {
        Span([w.clone(), w])
    }

    /// The span between two ends each within 2^-(64 l - 96) of what it
    /// stands for, widened past that.
    pub(super) fn out([low, high]: [Wide; 2], l: usize) -> Self {
        Span([widen(low, false, l), widen(high, true, l)])
    }

    /// `f` of two spans, `f` rising in both.
    fn by(&self, other: &Span, l: usize, f: impl Fn(&Wide, &Wide) -> Wide) -> Span {
        Span::out([0, 1].map(|end| f(&self.0[end], &other.0[end])), l)
    }

    pub(super) fn times(&self, other: &Span, l: usize) -> Span {
        self.by(other, l, |a, b| a.times(b, l))
    }

    pub(super) fn plus(&self, other: &Span, l: usize) -> Span {
        self.by(other, l, |a, b| a.plus(b, false, l))
    }

    pub(super) fn less(&self, other: &Span, l: usize) -> Span {
        Span::out(
            [0, 1].map(|end| minus(&self.0[end], &other.0[1 - end], l)),
            l,
        )
    }
}

/// The two ends a value lies between, as scaled products for
/// [`Total::of_scaled`]: the first where each factor's quantity is at the
/// end its sign takes down.
#[derive(Default)]
pub(super) struct Bracket(pub(super) [Vec<([f64; 4], i32)>; 2]);

impl Bracket {
    /// An exact `factor`, as halves, times a quantity in `span`, times both
    /// of `scale`.
    pub(super) fn add(&mut self, factor: &[(f64, i32)], span: &Span, scale: [f64; 2]) {
        let negative = factor.iter().any(|&(part, _)| part < 0.0);
        for (end, terms) in self.0.iter_mut().enumerate() {
            let w = &span.0[usize::from((end == 1) != negative)];
            for &(f, at) in factor {
                let parts = w.parts(1.0, i64::from(at));
                terms.extend(parts.map(|(part, place)| ([f, part, scale[0], scale[1]], place)));
                fold(terms);
            }
        }
    }

    /// The values at both ends over `divisor`, each rounded by `round`, none
    /// for an exact zero.
    pub(super) fn rounded(&self, divisor: &Total, round: Quotient) -> [Option<f64>; 2] {
        self.0.each_ref().map(|terms| {
            let total = Total::of_scaled(terms);
            total.below_zero().map(|_| round(total, divisor.clone()))
        })
    }
}

/// The value settled from its ends, if they settle it: alike, both exact
/// zeros, or one an exact zero and the other a zero of its sign -- of the
/// value too, which is an exact zero only where both are; and at the last
/// level the lower.
pub(super) fn bracketed(ends: [Option<f64>; 2], g: f64, last: bool) -> Option<f64> {
    match ends {
        [None, None] => Some(0.0 * g),
        [Some(v), None] | [None, Some(v)] if v == 0.0 => Some(v),
        [Some(a), Some(b)] if a.to_bits() == b.to_bits() => Some(a),
        [low, _] if last => Some(low.unwrap_or(0.0 * g)),
        _ => None,
    }
}

/// `1 / d` to `l` limbs for a positive `d` near `estimate`: Newton's
/// iteration from that, which squares its error at each step, as
/// [`log1p_wide`] takes its reciprocal.
pub(super) fn inverse_wide(d: &Wide, estimate: f64, l: usize) -> Wide {
    inverse_from(d, Wide::of(estimate), l)
}

/// `1 / d` to `l` limbs for a positive `d` of any size, by Newton's
/// iteration from the float64 reciprocal of its leading digits, scaled to
/// `[1/2, 1)` and back: within 2^-52 of it, and exact, as the iteration then
/// keeps it, for a power of two.
pub(super) fn reciprocal(d: &Wide, l: usize) -> Wide {
    let mut scaled = d.clone();
    scaled.e -= d.top();
    let mut start = Wide::of(1.0 / pair_of(&scaled, false).0);
    start.e -= d.top();
    inverse_from(d, start, l)
}

/// [`inverse_wide`] from `start`, within a half of `1 / d`.
pub(super) fn inverse_from(d: &Wide, mut inverse: Wide, l: usize) -> Wide {
    let two = Wide::of(2.0);
    for _ in 0..(64 * l).ilog2() + 2 {
        let product = d.times(&inverse, l);
        inverse = inverse.times(&two.plus(&product, true, l), l);
    }
    inverse
}

/// A positive number as a pair of floats of its sign, within some 2^-105 of
/// itself: its five leading halves of limbs that are not zero, within
/// 2^-128 of it, added from the smallest up.
pub(super) fn pair_of(wide: &Wide, negative: bool) -> Pair {
    let leading: Vec<_> = (wide.parts(1.0, 0).rev())
        .filter(|&(part, _)| part != 0.0)
        .take(5)
        .collect();
    let mut sum = Pair(0.0, 0.0);
    for &(part, place) in leading.iter().rev() {
        sum = sum.add(Pair(part * power_of_two(place), 0.0));
    }
    if negative { sum.neg() } else { sum }
}

/// `e^t` to `l` limbs for `t` at least zero, `approx` near it: `2^j e^(t -
/// j log 2)` by [`exp_series`], `j` one short of `t / log 2`, so that the
/// series' argument lies from `log 2` to `log 4`.
pub(super) fn exp_up(t: &Wide, approx: f64, l: usize) -> Wide {
    let j = ((approx * std::f64::consts::LOG2_E).floor() - 1.0).max(0.0);
    let r = t.plus(&log_2_wide(l).times(&Wide::of(j), l), true, l);
    let mut power = exp_series(&r, l);
    power.e += j as i64;
    power
}

/// `log(1 + rest)` to `l` limbs for a `rest` that is not negative: `log1p`
/// of it up to one, and past that of `(1 + rest) 2^-k - 1` with `k log 2`
/// added, `k` the power of two below `1 + rest`.
pub(super) fn log1p_wide_any(rest: &Wide, l: usize) -> Wide {
    if rest.top() <= 0 {
        return log1p_wide(rest, l);
    }
    let mut whole = rest.plus(&Wide::of(1.0), false, l + 1);
    let k = whole.top() - 1;
    whole.e -= k;
    let u = whole.plus(&Wide::of(1.0), true, l + 1);
    log1p_wide(&u, l).plus(&log_2_wide(l).times(&Wide::of(k as f64), l), false, l)
}

/// A positive finite float as a whole number of 53 bits, its leading bit
/// set, and its power of two.
pub(super) fn whole(x: f64) -> (u64, i32) {
    let exact = Exact::float(x).expect("finite");
    let shift = exact.magnitude.leading_zeros() - 11;
    (exact.magnitude << shift, exact.exponent - shift as i32)
}

/// `1 / sqrt(square)` for a positive exact `square`, to `l` limbs within a
/// relative `2^-(64 l - 3)` of itself: Newton's steps `y (3 - s y²) / 2`
/// from float64's root, each doubling the bits it holds, every product cut
/// to `l + 1` limbs.
pub(super) fn inverse_root(square: &Total, l: usize) -> Wide {
    let (_, limbs, least) = square.clone().difference();
    let s = Wide::cut(limbs, i64::from(least), l + 1);
    // `s` over an even power of two lies in `[1, 4)`.
    let top = s.top() - 1;
    let shift = top - top.rem_euclid(2);
    let lead: f64 = (s.parts(1.0, -shift))
        .filter(|&(_, place)| place > -80)
        .map(|(part, place)| part * 2f64.powi(place))
        .sum();
    let mut y = Wide::of(1.0 / lead.sqrt());
    y.e -= shift / 2;
    let steps = (64.0 * l as f64 / 50.0).log2().ceil() as usize + 1;
    for _ in 0..steps {
        let t = s.times(&y.times(&y, l + 1), l + 1);
        let u = Wide::of(3.0).plus(&t, true, l + 1);
        y = y.times(&u, l + 1);
        y.e -= 1;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How far `wide` lies from `known 2^-power`, three floats within 2^-161
    /// of what they stand for, relative to it.
    fn apart(wide: &Wide, known: [f64; 3], power: i32) -> f64 {
        let reference = known.map(|part| ([part, 1.0, 1.0, 1.0], -power));
        let mut gap: Vec<_> = wide
            .parts(1.0, 0)
            .map(|(part, place)| ([part, 1.0, 1.0, 1.0], place))
            .collect();
        gap.extend(reference.map(|([part, ..], place)| ([-part, 1.0, 1.0, 1.0], place)));
        let gap = Total::of_scaled(&gap);
        if gap.positive == gap.negative {
            return 0.0;
        }
        gap.quotient::<f64>(Total::of_scaled(&reference))
    }

    #[test]
    fn an_exponential_less_one_keeps_its_digits_however_small() {
        // Beside one it keeps as many digits as limbs hold past the gap.
        for (x, limbs) in [
            (1.25, 9),
            (0.5, 9),
            (2f64.powi(-9), 9),
            (2f64.powi(-500), 17),
        ] {
            let r = Wide::of(x);
            let got = expm1_series(&r, 5);
            let want = exp_series(&r, limbs).plus(&Wide::of(1.0), true, limbs);
            let gap = match got.exceeds(&want) {
                true => got.plus(&want, true, limbs),
                false => want.plus(&got, true, limbs),
            };
            let digits = want.top() - gap.top();
            assert!(digits >= 64 * 5 - 88, "{x}: {digits}");
        }
        assert!(zero(&expm1_series(&Wide::of(0.0), 5)));
    }

    #[test]
    fn wide_exponentials_and_logarithms_keep_their_digits() {
        // `e^-y 2^k` and `log1p(e^-y) 2^k` in three floats each, as mpmath
        // gives them.
        let exponentials = [
            (
                1.0,
                0,
                [
                    0.367_879_441_171_442_33,
                    -1.242_875_367_278_836_3e-17,
                    -5.830_044_851_072_742e-34,
                ],
            ),
            (
                37.25,
                53,
                [
                    0.598_577_405_216_289_7,
                    -5.306_847_486_120_429e-18,
                    1.571_449_451_695_143_3e-34,
                ],
            ),
            (
                700.0,
                1010,
                [
                    1.081_828_175_944_821,
                    9.312_926_389_907_246e-18,
                    -4.703_552_915_519_663e-34,
                ],
            ),
            (
                2979.0,
                4298,
                [
                    1.157_869_926_264_101,
                    3.848_817_374_343_011_4e-17,
                    -8.935_901_624_362_872e-34,
                ],
            ),
        ];
        let logarithms = [
            (
                0.0,
                0,
                [
                    std::f64::consts::LN_2,
                    2.319_046_813_846_299_6e-17,
                    5.707_708_438_416_212e-34,
                ],
            ),
            (
                1.0,
                0,
                [
                    0.313_261_687_518_222_8,
                    2.515_869_523_777_819e-17,
                    -8.598_673_220_141_201e-34,
                ],
            ),
            (
                37.25,
                53,
                [
                    0.598_577_405_216_289_7,
                    -2.519_621_042_248_911e-17,
                    -1.479_748_020_418_313_5e-33,
                ],
            ),
        ];
        for l in [3, 5, 9] {
            let bound = 2f64.powi(88 - 64 * l as i32).max(2f64.powi(-158));
            for (y, power, known) in exponentials {
                let gap = apart(&exp_wide((y, 0.0), l), known, power);
                assert!(gap.abs() <= bound, "e^-{y} at {l}: {gap:e}");
            }
            for (y, power, known) in logarithms {
                let u = if y == 0.0 {
                    Wide::of(1.0)
                } else {
                    exp_wide((y, 0.0), l + 1)
                };
                let gap = apart(&log1p_wide(&u, l), known, power);
                assert!(gap.abs() <= bound, "log1p(e^-{y}) at {l}: {gap:e}");
            }
        }
    }

    /// `π`, `1 / √π` and `1 / √(2π)`, and `erf(x) √π / 2` from the Gaussian
    /// sum, against three floats each as mpmath gives them.
    #[test]
    fn wide_pi_and_the_gaussian_sum_keep_their_digits() {
        let erfs = [
            (
                0.5,
                [
                    0.520_499_877_813_046_5,
                    1.900_077_467_916_287e-17,
                    -1.043_644_931_231_415_3e-33,
                ],
            ),
            (
                2.75,
                [
                    0.999_899_378_077_880_3,
                    4.451_378_916_214_761e-17,
                    2.009_834_609_156_946e-34,
                ],
            ),
        ];
        for l in [3, 5, 9] {
            let bound = 2f64.powi(90 - 64 * l as i32).max(2f64.powi(-158));
            let pi = pi_wide(l);
            let known_pi = [
                std::f64::consts::PI,
                1.224_646_799_147_353_2e-16,
                -2.994_769_809_718_339_7e-33,
            ];
            assert!(apart(&pi, known_pi, 0).abs() <= bound, "pi at {l}");
            let root = inverse_sqrt_wide(&pi_wide(l + 1), 0.564_189_583_547_756_3, l);
            let known_root = [
                0.564_189_583_547_756_3,
                7.667_729_806_582_94e-18,
                -2.382_842_298_346_843e-34,
            ];
            assert!(
                apart(&root, known_root, 0).abs() <= bound,
                "1/sqrt(pi) at {l}"
            );
            let mut two_pi = pi_wide(l + 1);
            two_pi.e += 1;
            let root = inverse_sqrt_wide(&two_pi, 0.398_942_280_401_432_7, l);
            let known_root = [
                0.398_942_280_401_432_7,
                -2.492_327_202_277_73e-17,
                -3.424_925_447_729_621e-34,
            ];
            assert!(
                apart(&root, known_root, 0).abs() <= bound,
                "1/sqrt(2 pi) at {l}"
            );
            for (x, known) in erfs {
                // `2/√π x e^-x² Σ (2x²)^n / (2n + 1)!!`.
                let square = Wide::of(x).times(&Wide::of(x), l + 1);
                let mut twice = square.clone();
                twice.e += 1;
                let mut erf = exp_neg(&square, x * x, l)
                    .times(&gauss_sum_wide(&twice, 2.0 * x * x, l), l)
                    .times(&Wide::of(x), l)
                    .times(
                        &inverse_sqrt_wide(&pi_wide(l + 1), 0.564_189_583_547_756_3, l),
                        l,
                    );
                erf.e += 1;
                let gap = apart(&erf, known, 0);
                assert!(gap.abs() <= bound, "erf({x}) at {l}: {gap:e}");
            }
        }
    }
}
