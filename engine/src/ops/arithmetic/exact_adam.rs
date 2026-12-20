// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The adaptive optimizers' steps, rounded once.
//!
//! Adam, AdamW, Adamax, Adagrad, RMSprop, RAdam and Adadelta each move a
//! stored value by `s c1 (n + w x) / (r + ε)` beside a short sum of exact
//! products -- `p - lr λ p` for a parameter, `μ b` for RMSprop's momentum
//! buffer -- with `r = sqrt(c2 (d - e^2))`, or `c2 d` for Adamax's infinity
//! norm, from the stored state; Adadelta's `c1` is its ratio of
//! root-mean-squares and its `r` one. Written out in the dtype, every operation rounded, a float32
//! value taking every coefficient at float32 first, and AdamW's decay and
//! step rounded the parameter twice. Here the step is a pair of floats, the
//! scales `c` pairs -- Adam's bias corrections `1 / (1 - β^t)` from
//! `expm1(t log β)`, which keeps the digits of a `β^t` near one, and
//! Adagrad's decayed rate `1 / (1 + k decay)` -- and the new value settled by
//! a bound; where the bound cannot say, it is taken in whole numbers.

use super::activation::{log_wide, pair_of, reciprocal};
use super::divergence::{Put, Quotient, ln_pair, rounding, settled_ratio, settled_ratio_or, whole};
use super::wide::{Wide, exp_neg, inverse_sqrt_wide};
use super::{Output, Term, Total, two_sum};
use crate::ops::arithmetic::extended::{Pair, expm1};
use crate::ops::arithmetic::rounded_once::{product_error, significand};
use std::cell::OnceCell;
use std::cmp::Ordering;

/// Limbs enough to hold every number here exactly.
pub(super) const ALL: usize = 1 << 40;

/// The most bits the scales' exact denominators may have for a step to be
/// compared exactly: some 2^16.
pub(super) const DIGITS: f64 = 65536.0;

/// A factor of an adaptive step, as its optimizer takes it.
#[derive(Clone, Copy)]
pub(crate) enum Scale {
    /// One.
    One,
    /// Adam's bias correction `1 / (1 - β^t)`, for a `β` from zero to below
    /// one at a step `t` of at least one.
    Bias(f64, f64),
    /// Adagrad's decayed rate `1 / (1 + k d)`, for `k` steps and a decay
    /// `d`, each at least zero.
    Decay(f64, f64),
    /// RAdam's rectified rate `r / (1 - β1^t)` at a step `t` where the
    /// second moment's `β2` gives it more than five effective samples (see
    /// [`rectified`]): `r^2 = (ρ - 4)(ρ - 2) ρ∞ / ((ρ∞ - 4)(ρ∞ - 2) ρ)`, for
    /// `ρ∞ = 2 / (1 - β2) - 1` and `ρ = ρ∞ - 2 t β2^t / (1 - β2^t)`.
    Rectified(f64, f64, f64),
    /// Adadelta's ratio of root-mean-squares `sqrt((u + ε) / (v + ε))`, for
    /// its stored averages `u` of squared steps and `v` of squared
    /// gradients, with `u + ε` at least zero and `v + ε` above it.
    Ratio(f64, f64, f64),
}

/// `β^t` to `l` limbs, as [`raised`] takes it.
fn power_of(beta: f64, step: f64, l: usize) -> Wide {
    raised(&Wide::of(beta), step as u64, l)
}

/// `x^n` to `l` limbs by squaring, within some `2 log2(n) 2^-(64 l - 64)` of
/// itself, and exactly where they hold all of its digits.
pub(super) fn raised(x: &Wide, mut n: u64, l: usize) -> Wide {
    let (mut power, mut base) = (Wide::of(1.0), x.clone());
    while n > 0 {
        if n & 1 == 1 {
            power = power.times(&base, l);
        }
        n >>= 1;
        if n > 0 {
            base = base.times(&base, l);
        }
    }
    power
}

/// The place of the lowest bit of a positive float, negated: the bits of
/// `1 - x^t` are some `t` times it.
fn depth(x: f64) -> f64 {
    let (whole, power) = whole(x);
    -f64::from(power + whole.trailing_zeros() as i32)
}

/// The rectifier's square `r^2 = U / V` as `U` and `V` to `l` limbs, exactly
/// where they hold all of their digits: with `E = c (1 - β^t) - 2t(1 - β)β^t`
/// -- `ρ - 4`, `ρ - 2` and `ρ` times `(1 - β)(1 - β^t)` for `c` of `5β - 3`,
/// `3β - 1` and `1 + β` -- `U = E4 E2 (1 + β)` and `V = (5β - 3)(3β - 1) E0
/// (1 - β^t)`, each positive where `ρ` is above five.
fn rectifier(beta: f64, step: f64, l: usize) -> (Wide, Wide) {
    let w = Wide::of;
    let power = power_of(beta, step, l);
    let rest = w(1.0).plus(&power, true, l);
    let shortfall = w(2.0 * step)
        .times(&w(1.0).plus(&w(beta), true, l), l)
        .times(&power, l);
    // `a β + b` for a positive `b`, or less `-b`.
    let line = |a: f64, b: f64| w(beta).times(&w(a), l).plus(&w(b.abs()), b < 0.0, l);
    let (count, square, sum) = (line(5.0, -3.0), line(3.0, -1.0), line(1.0, 1.0));
    let less = |c: &Wide| c.times(&rest, l).plus(&shortfall, true, l);
    let above = less(&count).times(&less(&square), l).times(&sum, l);
    let below = count
        .times(&square, l)
        .times(&less(&sum), l)
        .times(&rest, l);
    (above, below)
}

/// Whether RAdam's second moment has more than five effective samples at
/// step `t`: `ρ = ρ∞ - 2 t β^t / (1 - β^t)` above five, for `ρ∞ = 2 / (1 -
/// β) - 1`, told exactly. `ρ - 5` has the sign of
///
/// ```text
/// (6β - 4)(1 - β^t) - 2t(1 - β)β^t = (6β + 4β^t + 2tβ^(t+1)) - (4 + 6β^(t+1) + 2tβ^t)
/// ```
///
/// each side taken to more limbs until their gap passes what the limbs may
/// lack -- some 2^-(64 l - 72) of the larger -- and exactly once they would
/// hold every digit, where a gap of zero is a `ρ` of five, not above it.
/// Never for a `β` of at most 2/3, whose `ρ∞` is at most five; off the betas
/// and steps RAdam takes, the plain float64 formula's.
pub(crate) fn rectified(beta: f64, step: f64) -> bool {
    if !((0.0..1.0).contains(&beta) && step >= 1.0 && step.is_finite()) {
        let power = beta.powf(step);
        return 2.0 / (1.0 - beta) - 1.0 - 2.0 * step * power / (1.0 - power) > 5.0;
    }
    if beta <= 0.666 {
        return false;
    }
    let digits = depth(beta) * (step + 1.0) + 192.0;
    let mut l = 2;
    loop {
        let exact = 64.0 * l as f64 >= digits;
        let at = if exact { ALL } else { l };
        let w = Wide::of;
        let power = power_of(beta, step, at);
        let next = power.times(&w(beta), at);
        let (six, twice) = (w(beta).times(&w(6.0), at), w(2.0 * step));
        let above =
            six.plus(&power.times(&w(4.0), at), false, at)
                .plus(&next.times(&twice, at), false, at);
        let below = w(4.0).plus(&next.times(&w(6.0), at), false, at).plus(
            &power.times(&twice, at),
            false,
            at,
        );
        if exact {
            return above.exceeds(&below);
        }
        let (larger, smaller) = if above.exceeds(&below) {
            (&above, &below)
        } else {
            (&below, &above)
        };
        let gap = larger.plus(smaller, true, at);
        // Past 2^12 limbs, which no float `β` near its crossing needs, the
        // sides as they stand.
        if gap.top() > larger.top() + 10 - 64 * (l as i64 - 1) || l >= 1 << 12 {
            return above.exceeds(&below);
        }
        l *= 2;
    }
}

impl Scale {
    /// Whether the scale is one its optimizer takes: a beta in `[0, 1)` at a
    /// step of at least one, a finite decay and count of at least zero.
    fn usual(self) -> bool {
        match self {
            Scale::One => true,
            Scale::Bias(beta, step) => (0.0..1.0).contains(&beta) && step >= 1.0,
            Scale::Decay(steps, rate) => steps >= 0.0 && rate >= 0.0 && (steps * rate).is_finite(),
            Scale::Rectified(first, beta, step) => {
                (0.0..1.0).contains(&first) && step >= 1.0 && rectified(beta, step)
            }
            Scale::Ratio(u, v, eps) => {
                let (above, below) = (u + eps, v + eps);
                above >= 0.0 && below > 0.0 && above.max(below) < f64::INFINITY
            }
        }
    }

    /// The scale as a pair within 2^-96 of it: the bias correction's
    /// `1 - β^t = -expm1(t log β)`, which keeps its digits where `β^t` is near
    /// one, and one past `t log β = -700`, where `β^t` lies below 2^-1000;
    /// Adadelta's ratio from its two sums, each exact as a two-sum's pair.
    fn pair(self) -> Pair {
        let one = Pair(1.0, 0.0);
        match self {
            Scale::One => one,
            Scale::Bias(0.0, _) => one,
            Scale::Bias(beta, step) => {
                let fma = fused();
                let t = ln_pair(Pair(beta, 0.0), fma).mul::<false>(Pair(step, 0.0));
                let less = if t.0 < -700.0 {
                    one
                } else if fma {
                    expm1::<true>(t).neg()
                } else {
                    expm1::<false>(t).neg()
                };
                one.div::<false>(less)
            }
            Scale::Decay(steps, rate) => {
                one.div::<false>(one.add(Pair(steps, 0.0).mul::<false>(Pair(rate, 0.0))))
            }
            Scale::Rectified(..) => pair_of(&self.wide(2), false),
            Scale::Ratio(u, v, eps) => {
                let ((a, b), (c, d)) = (two_sum(u, eps), two_sum(v, eps));
                let ratio = Pair(a, b).div::<false>(Pair(c, d));
                if a == 0.0 {
                    Pair(0.0, 0.0)
                } else if [a, c, ratio.0].iter().all(|&v| ordinary(v)) {
                    root(ratio)
                } else {
                    pair_of(&self.wide(2), false)
                }
            }
        }
    }

    /// The scale's denominator to `l` limbs -- one, `1 - β^t` with `β^t` by
    /// squaring, or `1 + k d` -- exactly where they hold all of its digits.
    fn below(self, l: usize) -> Wide {
        match self {
            Scale::One | Scale::Bias(0.0, _) | Scale::Ratio(..) => Wide::of(1.0),
            Scale::Bias(beta, step) => Wide::of(1.0).plus(&power_of(beta, step, l), true, l),
            Scale::Decay(steps, rate) => {
                Wide::of(1.0).plus(&Wide::of(steps).times(&Wide::of(rate), l), false, l)
            }
            // The rectified rate's whole part; its root is apart, as
            // `rectifier` gives it, as Adadelta's ratio is.
            Scale::Rectified(first, _, step) => Scale::Bias(first, step).below(l),
        }
    }

    /// The bits of its exact denominator, to within a few thousand: `t`
    /// times the place of `β`'s lowest bit for a bias correction, whose
    /// `1 - β^t` has that many, and for the rectified rate as many again
    /// for each of the four factors of `β2^t` its root's square holds.
    fn digits(self) -> f64 {
        match self {
            Scale::Bias(beta, step) if beta > 0.0 => depth(beta) * step,
            Scale::Rectified(first, beta, step) => {
                Scale::Bias(first, step).digits() + 4.0 * depth(beta) * (step + 1.0)
            }
            _ => 0.0,
        }
    }

    /// The scale to `l` limbs: `β^t` by squaring, its errors -- some `2
    /// log2(t) 2^-(64 l - 1)`, magnified by under `1 / (1 - β)` in the
    /// difference -- far below the two limbs past each level's that the
    /// callers keep. The rectifier's differences (see `rectifier`) magnify
    /// those errors by up to 2^180, for a `β2` a unit below one; three limbs
    /// more hold them.
    fn wide(self, l: usize) -> Wide {
        match self {
            Scale::One | Scale::Bias(0.0, _) => Wide::of(1.0),
            Scale::Rectified(first, beta, step) => {
                let l = l + 3;
                let (above, below) = rectifier(beta, step, l);
                let root = root_wide(&above.times(&reciprocal(&below, l), l), l);
                root.times(&Scale::Bias(first, step).wide(l), l)
            }
            Scale::Ratio(u, v, eps) => {
                let (above, below) = (sum_of(u, eps, l), sum_of(v, eps, l));
                if empty(&above) {
                    above
                } else {
                    root_wide(&above.times(&reciprocal(&below, l), l), l)
                }
            }
            _ => reciprocal(&self.below(l), l),
        }
    }
}

/// `sqrt(w)` to `l` limbs for a positive `w` of any size: `w` times its
/// inverse root, Newton's iteration on `w` scaled by an even power of two to
/// `[1/2, 2)` from the float64 inverse root of its leading digits.
fn root_wide(w: &Wide, l: usize) -> Wide {
    let top = w.top() - w.top().rem_euclid(2);
    let mut s = w.clone();
    s.e -= top;
    let mut inverse = inverse_sqrt_wide(&s, 1.0 / pair_of(&s, false).0.sqrt(), l);
    inverse.e -= top / 2;
    w.times(&inverse, l)
}

/// The sum of two floats, at least zero, to `l` limbs.
fn sum_of(a: f64, b: f64, l: usize) -> Wide {
    signed(&[([a, 1.0, 1.0, 1.0], 0), ([b, 1.0, 1.0, 1.0], 0)], l).1
}

/// What an adaptive step takes beside each element's values: the signed
/// factor `s` -- a learning rate, or minus one for RMSprop's buffer -- `ε`,
/// whether the denominator is a root, and the two scales with their pairs.
#[derive(Clone, Copy)]
pub(crate) struct AdaptiveStep {
    factor: f64,
    eps: f64,
    root: bool,
    scales: (Scale, Scale),
    pairs: (Pair, Pair),
    usual: bool,
}

impl AdaptiveStep {
    /// A step of `factor c1 (n + w x) / (r + ε)` with these scales, `r` a
    /// root where `root`.
    pub(crate) fn new(factor: f64, eps: f64, root: bool, (first, second): (Scale, Scale)) -> Self {
        let usual = first.usual() && second.usual() && eps >= 0.0;
        let pairs = if usual {
            (first.pair(), second.pair())
        } else {
            (Pair(f64::NAN, 0.0), Pair(f64::NAN, 0.0))
        };
        Self {
            factor,
            eps,
            root,
            scales: (first, second),
            pairs,
            usual,
        }
    }

    /// The plain float64 formula's denominator for `d - e^2` and `c2`.
    fn plain_below(&self, inside: f64, scale: f64) -> f64 {
        let scaled = scale * inside;
        (if self.root { scaled.sqrt() } else { scaled }) + self.eps
    }
}

/// Whether the pair arithmetic runs with fused multiply-adds.
fn fused() -> bool {
    !cfg!(target_arch = "x86_64") || super::fused()
}

/// `sqrt(x)` as a pair within 2^-104 of it, for a pair `x` above zero whose
/// parts are normal: the float64 root of its leading part and one step on
/// the residual.
fn root(x: Pair) -> Pair {
    let s = x.0.sqrt();
    let square = Pair(s, 0.0).mul::<false>(Pair(s, 0.0));
    let residual = x.add(square.neg());
    let (high, low) = two_sum(s, residual.0 / (2.0 * s));
    Pair(high, low)
}

/// Whether a value lies where pairs of floats hold all of its bits and those
/// of the products it meets here: zero, or between 2^-900 and 2^900.
fn ordinary(x: f64) -> bool {
    x == 0.0 || (x.abs() > 2f64.powi(-900) && x.abs() < 2f64.powi(900))
}

/// `Σ terms - s c1 (n + w x) / (r + ε)` for the products `terms` and
/// `r = sqrt(c2 (d - e^2))`, or `c2 d` for a step without a root: the value of
/// `T` nearest it -- for float32 from plain float64 first, then pairs, and in
/// whole numbers where neither settles it. Where a value is not finite, the
/// step divides by zero or roots a number below zero, `ε` is below zero, or
/// a scale is not one its optimizer takes, the plain float64 formula's,
/// which carries an infinity or a NaN as IEEE arithmetic does.
#[inline(always)]
pub(crate) fn adaptive<T: Output>(
    terms: &[Term],
    (n, w, x): (f64, f64, f64),
    (d, e): (f64, f64),
    step: &AdaptiveStep,
) -> T {
    let (first, second) = step.pairs;
    let inside = d - e * e;
    let below = step.plain_below(inside, second.0);
    let quick = step.factor * first.0 * (n + w * x) / below;
    let exact: f64 = terms.iter().map(|&[a, b, c]| a * b * c).sum();
    let plain = exact - quick;
    let finite = [n, w, x, d, e].iter().all(|v| v.is_finite())
        && terms.iter().flatten().all(|v| v.is_finite());
    if !(finite && step.usual) {
        return T::narrow(plain);
    }
    // How far `d - e^2` may lie from its float64 value, as a share of it:
    // nothing where `e` is zero, and past a root's halving otherwise.
    let lean = if e == 0.0 {
        0.0
    } else {
        (d + e * e) / inside.abs() * 2f64.powi(-52)
    };
    if T::PLAIN && lean < 2f64.powi(-30) && inside >= 0.0 && below > 0.0 {
        // The step within some ten roundings and `d - e^2`'s lean, each
        // measured against the step taken at `|w x|` as well -- `w x`
        // rounded is off by a share of itself that `n + w x` cancelling
        // does not shrink, or by half the least subnormal where it
        // underflows -- the products within two each, and the sum's own.
        let size: f64 = terms.iter().map(|&[a, b, c]| (a * b * c).abs()).sum();
        let rate = (step.factor * first.0 / below).abs();
        let reach = quick.abs() + rate * ((w * x).abs() + f64::MIN_POSITIVE);
        let bound = (reach * (1.0 + lean * 2f64.powi(48)) + size + plain.abs()) * 2f64.powi(-48);
        if let Some(value) = T::settle(plain, 0.0, bound) {
            return value;
        }
    }
    paired::<T>(terms, (n, w, x), (d, e), step)
}

/// [`adaptive`] where plain float64 does not settle it: pairs, and the
/// whole numbers where they do not either. Out of line, so that the plain
/// path a float32 value nearly always takes stays small.
#[inline(never)]
fn paired<T: Output>(
    terms: &[Term],
    (n, w, x): (f64, f64, f64),
    (d, e): (f64, f64),
    step: &AdaptiveStep,
) -> T {
    let (first, second) = step.pairs;
    let values = [n, w, x, w * x, d, e, step.factor, step.eps];
    // `w x` too, which is not zero unless `w` or `x` is.
    let usable = values.iter().all(|&v| ordinary(v))
        && (w * x != 0.0 || w == 0.0 || x == 0.0)
        && terms.iter().flatten().all(|&v| ordinary(v));
    if usable {
        let product = |a: f64, b: f64| Pair(a, 0.0).mul::<false>(Pair(b, 0.0));
        // `d - e^2` exactly: `e^2` split exactly, and the difference of its
        // leading parts exact where they cancel.
        let inside = Pair(d, 0.0).add(product(e, e).neg());
        if inside.0 < 0.0 || (inside.0 == 0.0 && step.eps == 0.0) {
            return degenerate::<T>(terms, (n, w, x), step, inside.0 < 0.0);
        }
        let scaled = inside.mul::<false>(second);
        let below = if inside.0 == 0.0 {
            Pair(step.eps, 0.0)
        } else if step.root {
            root(scaled).add(Pair(step.eps, 0.0))
        } else {
            scaled.add(Pair(step.eps, 0.0))
        };
        let quick = Pair(n, 0.0)
            .add(product(w, x))
            .mul::<false>(first)
            .mul::<false>(Pair(step.factor, 0.0))
            .div::<false>(below);
        let (mut total, mut size) = (quick.neg(), 0.0);
        for &[a, b, c] in terms {
            let term = product(a, b).mul::<false>(Pair(c, 0.0));
            total = total.add(term);
            size += term.0.abs();
        }
        let (value, rest) = two_sum(total.0, total.1);
        // The step within its scales' 2^-96 and some ten products' and
        // quotients' 2^-104; the products and the sum within 2^-104 more.
        let bound =
            quick.0.abs() * 2f64.powi(-94) + size * 2f64.powi(-103) + value.abs() * 2f64.powi(-104);
        if ordinary(quick.0)
            && ordinary(value)
            && let Some(settled) = T::settle(value, rest, bound)
        {
            return settled;
        }
    }
    let single = T::PLAIN;
    T::narrow(exact_step(
        terms,
        (n, w, x),
        (d, e),
        step,
        (rounding::<T>(), single),
    ))
}

/// [`adaptive`] where its denominator is zero, or roots a number below zero:
/// the step `s c1 (n + w x) / 0` as IEEE arithmetic takes it -- an infinity of
/// its sign, or NaN for a zero over a zero -- or NaN, off the products.
#[cold]
#[inline(never)]
fn degenerate<T: Output>(
    terms: &[Term],
    (n, w, x): (f64, f64, f64),
    step: &AdaptiveStep,
    root_of_negative: bool,
) -> T {
    let exact: f64 = terms.iter().map(|&[a, b, c]| a * b * c).sum();
    if root_of_negative {
        return T::narrow(f64::NAN);
    }
    let (negative, numerator) = signed(&[([n, 1.0, 1.0, 1.0], 0), ([w, x, 1.0, 1.0], 0)], 1);
    let zero = numerator.top() < i64::MIN / 8 || step.factor == 0.0;
    let sign = if negative != (step.factor < 0.0) {
        -1.0
    } else {
        1.0
    };
    T::narrow(exact - if zero { f64::NAN } else { sign * f64::INFINITY })
}

/// `β u + (1 - β) g'^2 (u + ε) / (v + ε)` rounded once to `T`, for stored
/// averages `u` and `v`, the gradient with its weight decay `g' = d + w x`
/// and `1 - β` as a two-sum's pair that holds it exactly: Adadelta's
/// average of its squared steps `g' sqrt((u + ε) / (v + ε))`. For float32
/// from plain float64 first, then pairs, and over `v + ε` in whole numbers
/// where neither settles it; where a value is not finite, `u + ε` is below
/// zero or `v + ε` not above it, the plain float64 formula's.
#[inline(always)]
pub(crate) fn squared_step<T: Output>(
    (beta, rest): (f64, (f64, f64)),
    (d, w, x): (f64, f64, f64),
    (u, v, eps): (f64, f64, f64),
) -> T {
    let (above, below) = (u + eps, v + eps);
    let decayed = w * x;
    let gradient = d + decayed;
    let ratio = above / below;
    let kept = beta * u;
    let value = kept + rest.0 * (gradient * gradient * ratio);
    let usual = [beta, rest.0, rest.1, d, w, x, u, v, eps]
        .iter()
        .all(|v| v.is_finite())
        && above >= 0.0
        && below > 0.0
        && above.max(below) < f64::INFINITY;
    if !usual {
        return T::narrow(value);
    }
    if T::PLAIN {
        // `g'` within a rounding of `w x` and one of itself, so within two
        // of `|d| + |w x|`; its square within five of that's square, the
        // ratio within three, the products and the sum within one each;
        // and what any product that underflows loses, half the least
        // subnormal, magnified by no more than the ratio.
        let reach = d.abs() + decayed.abs();
        let bound = (kept.abs() + rest.0 * reach * reach * ratio) * 2f64.powi(-48)
            + value.abs() * 2f64.powi(-52)
            + (1.0 + rest.0 * ratio) * f64::MIN_POSITIVE;
        if let Some(settled) = T::settle(value, 0.0, bound) {
            return settled;
        }
    }
    squared_step_paired::<T>((beta, rest), (d, w, x), (u, v, eps))
}

/// [`squared_step`] where plain float64 does not settle it: pairs, and the
/// whole numbers where they do not either.
#[inline(never)]
fn squared_step_paired<T: Output>(
    (beta, rest): (f64, (f64, f64)),
    (d, w, x): (f64, f64, f64),
    (u, v, eps): (f64, f64, f64),
) -> T {
    let decayed = w * x;
    let ((a, b), (c, e)) = (two_sum(u, eps), two_sum(v, eps));
    let values = [beta, rest.0, rest.1, d, w, x, decayed, u, v, eps, a, c];
    if values.iter().all(|&v| ordinary(v)) && (decayed != 0.0 || w == 0.0 || x == 0.0) {
        let product = |p: f64, q: f64| Pair(p, 0.0).mul::<false>(Pair(q, 0.0));
        // `g'` exactly where `d + w x` cancels and within some 2^-105 of
        // itself otherwise; both sums exactly.
        let gradient = Pair(d, 0.0).add(product(w, x));
        let ratio = Pair(a, b).div::<false>(Pair(c, e));
        let moved = (gradient.mul::<false>(gradient))
            .mul::<false>(ratio)
            .mul::<false>(Pair(rest.0, rest.1));
        let kept = product(beta, u);
        let total = kept.add(moved);
        let (value, low) = two_sum(total.0, total.1);
        // Each part within some eight products' and quotients' 2^-104, and
        // the sum within its own.
        let bound = (kept.0.abs() + moved.0.abs()) * 2f64.powi(-98) + value.abs() * 2f64.powi(-104);
        if [moved.0, value, ratio.0].iter().all(|&v| ordinary(v))
            && let Some(settled) = T::settle(value, low, bound)
        {
            return settled;
        }
    }
    squared_step_exact::<T>((beta, rest), (d, w, x), (u, v, eps))
}

/// [`squared_step`] in whole numbers: over `v + ε`, `β u (v + ε) + (1 - β)
/// g'^2 (u + ε)`, each product exact, with `w x = (h + l) 2^k` split exactly
/// -- the product of `w`'s and `x`'s significands, from one to two, which
/// splits exactly wherever `w x` lies -- and `1 - β` a pair.
#[cold]
#[inline(never)]
fn squared_step_exact<T: Output>(
    (beta, rest): (f64, (f64, f64)),
    (d, w, x): (f64, f64, f64),
    (u, v, eps): (f64, f64, f64),
) -> T {
    let ((a, i), (b, j)) = if w == 0.0 || x == 0.0 {
        ((0.0, 0), (0.0, 0))
    } else {
        (significand(w), significand(x))
    };
    let (high, k) = (a * b, i + j);
    let low = product_error(a, b, high);
    let mut over = vec![([beta, u, v, 1.0], 0), ([beta, u, eps, 1.0], 0)];
    for r in [rest.0, rest.1] {
        for z in [u, eps] {
            over.push(([r, d, d, z], 0));
            for (p, q, at) in [
                (high, high, 2 * k),
                (low, low, 2 * k),
                (high, low, 1 + 2 * k),
            ] {
                over.push(([r, p, q, z], at));
            }
            for p in [high, low] {
                over.push(([r, d, p, z], 1 + k));
            }
        }
    }
    let under = [([v, 1.0, 1.0, 1.0], 0), ([eps, 1.0, 1.0, 1.0], 0)];
    let round = rounding::<T>();
    T::narrow(settled_ratio(
        &over,
        (&[], &[]),
        &|_, _, _| {},
        &under,
        round,
    ))
}

/// A sum of exact products as whether it is below zero and its size to `l`
/// limbs.
fn signed(products: &[([f64; 4], i32)], l: usize) -> (bool, Wide) {
    let (negative, limbs, least) = Total::of_scaled(products).difference();
    (negative, Wide::cut(limbs, i64::from(least), l))
}

/// [`adaptive`] in whole numbers, rounded by `round` to float32 where
/// `single` and to float64 otherwise: the products exactly, less the step
/// `|s| c1 |n + w x| / (r + ε)` with the sign of `s (n + w x)`, to two limbs
/// past each level's; where a level leaves it between two values, or a zero
/// of either sign, as [`Exactly`] compares it with their halfway point.
#[cold]
#[inline(never)]
fn exact_step(
    terms: &[Term],
    (n, w, x): (f64, f64, f64),
    (d, e): (f64, f64),
    step: &AdaptiveStep,
    (round, single): (Quotient, bool),
) -> f64 {
    let (below_zero, inside) = signed(&[([d, 1.0, 1.0, 1.0], 0), ([-e, e, 1.0, 1.0], 0)], 1);
    let empty = inside.top() < i64::MIN / 8;
    if below_zero || (empty && step.eps == 0.0) {
        return degenerate::<f64>(terms, (n, w, x), step, below_zero);
    }
    let exact: Vec<([f64; 4], i32)> = terms.iter().map(|&[a, b, c]| ([a, b, c, 1.0], 0)).collect();
    let (first, second) = step.scales;
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + 2;
        let (negative, numerator) = signed(&[([n, 1.0, 1.0, 1.0], 0), ([w, x, 1.0, 1.0], 0)], l);
        if step.factor == 0.0 || numerator.top() < i64::MIN / 8 {
            return;
        }
        let (_, inside) = signed(&[([d, 1.0, 1.0, 1.0], 0), ([-e, e, 1.0, 1.0], 0)], l);
        let scaled = if empty {
            Wide::of(0.0)
        } else {
            let scaled = inside.times(&second.wide(l), l);
            if step.root {
                root_wide(&scaled, l)
            } else {
                scaled
            }
        };
        let below = scaled.plus(&Wide::of(step.eps), false, l);
        let size = numerator
            .times(&Wide::of(step.factor.abs()), l)
            .times(&first.wide(l), l)
            .times(&reciprocal(&below, l), l);
        let sign = if negative != (step.factor < 0.0) {
            -1.0
        } else {
            1.0
        };
        put(&size, &[(-sign, 0)], &[(1.0, 0)]);
    };
    let exactly = OnceCell::new();
    let decide = |low: f64, high: f64| {
        let (first, second) = step.scales;
        if first.digits().max(second.digits()) > DIGITS {
            return None;
        }
        exactly
            .get_or_init(|| Exactly::of((n, w, x), (d, e), step))
            .settle(terms, single, (low, high))
    };
    let one = [([1.0, 1.0, 1.0, 1.0], 0)];
    settled_ratio_or(&exact, (&[], &[]), &wides, &one, round, &decide)
}

/// A step's parts in exact whole numbers, against which its total is
/// compared with a point: `P = |s (n + w x)|`, whether the step is below
/// zero, `D = d - e^2`, `ε`, the scales' denominators `B1` and `B2` -- for
/// RAdam's rectified rate, `1 - β1^t`, and one for Adadelta's ratio -- and
/// the root `sqrt(U / V)` of that rate or ratio as `U` and `V`.
struct Exactly {
    size: Wide,
    negative: bool,
    inside: Wide,
    eps: Wide,
    below: (Wide, Wide),
    rate: Option<(Wide, Wide)>,
    root: bool,
}

impl Exactly {
    fn of((n, w, x): (f64, f64, f64), (d, e): (f64, f64), step: &AdaptiveStep) -> Self {
        let (negative, numerator) = signed(&[([n, 1.0, 1.0, 1.0], 0), ([w, x, 1.0, 1.0], 0)], ALL);
        let (_, inside) = signed(&[([d, 1.0, 1.0, 1.0], 0), ([-e, e, 1.0, 1.0], 0)], ALL);
        let (first, second) = step.scales;
        Self {
            size: numerator.times(&Wide::of(step.factor.abs()), ALL),
            negative: negative != (step.factor < 0.0),
            inside,
            eps: Wide::of(step.eps),
            below: (first.below(ALL), second.below(ALL)),
            rate: match first {
                Scale::Rectified(_, beta, t) => Some(rectifier(beta, t, ALL)),
                Scale::Ratio(u, v, eps) => Some((sum_of(u, eps, ALL), sum_of(v, eps, ALL))),
                _ => None,
            },
            root: step.root,
        }
    }

    /// How `Σ terms - s c1 N / (r + ε)` compares with `point`, a sum of
    /// exact products. With `T = Σ terms - point` and the step `σ Q`, its
    /// sign `σ`, the difference is `T - σ Q`: of `T`'s sign where that
    /// differs from `σ`, and otherwise `σ (|T| - Q)`, whose sign is that of
    /// `C r - X` for `C = |T| B1` and `X = P - ε C` -- for a root, above zero
    /// where `X` is, and otherwise that of `D C^2 - X^2 B2`; without one,
    /// that of `C (D + ε B2) - P B2`. With the rectified rate's root `sqrt(U
    /// / V)` beside `P` it is the sign of `C (r + ε) - P sqrt(U / V)`, and so
    /// of the difference of their squares: for a root, `K - J` with `K = 2ε
    /// C^2 V B2 r` and `J = P^2 U B2 - C^2 V (D + ε^2 B2)`, above zero where
    /// `J` is below it and otherwise that of `K^2 - J^2`; without one, that
    /// of `C^2 V (D + ε B2)^2 - P^2 U B2^2`.
    fn against(&self, terms: &[Term], point: &[([f64; 4], i32)]) -> Ordering {
        let parts: Vec<_> = (terms.iter().map(|&[a, b, c]| ([a, b, c, 1.0], 0)))
            .chain(point.iter().map(|&([a, b, c, f], at)| ([-a, b, c, f], at)))
            .collect();
        let (below_zero, gap) = signed(&parts, ALL);
        let sign = |zero: bool, negative: bool| match (zero, negative) {
            (true, _) => Ordering::Equal,
            (false, true) => Ordering::Less,
            (false, false) => Ordering::Greater,
        };
        let (apart, step) = (
            sign(empty(&gap), below_zero),
            sign(empty(&self.size), self.negative),
        );
        if apart != step || step == Ordering::Equal {
            return if apart == Ordering::Equal {
                step.reverse()
            } else {
                apart
            };
        }
        let (first, second) = &self.below;
        let c = gap.times(first, ALL);
        let order = if let Some((u, v)) = &self.rate {
            let times = |a: &Wide, b: &Wide| a.times(b, ALL);
            let (cc, pp) = (times(&c, &c), times(&self.size, &self.size));
            if self.root {
                let eps = times(&self.eps, &self.eps);
                let have = times(&times(&pp, u), second);
                let scaled = self.inside.plus(&times(&eps, second), false, ALL);
                let lose = times(&times(&cc, v), &scaled);
                if lose.exceeds(&have) {
                    Ordering::Greater
                } else {
                    let j = have.plus(&lose, true, ALL);
                    let k = times(&times(&times(&cc, &cc), &times(v, v)), second);
                    let k = times(&times(&k, &self.inside), &times(&eps, &Wide::of(4.0)));
                    compare(&k, &times(&j, &j))
                }
            } else {
                let scaled = self.inside.plus(&times(&self.eps, second), false, ALL);
                compare(
                    &times(&times(&cc, v), &times(&scaled, &scaled)),
                    &times(&times(&pp, u), &times(second, second)),
                )
            }
        } else if self.root {
            let reach = self.eps.times(&c, ALL);
            if reach.exceeds(&self.size) {
                Ordering::Greater
            } else {
                let rest = self.size.plus(&reach, true, ALL);
                compare(
                    &self.inside.times(&c, ALL).times(&c, ALL),
                    &rest.times(&rest, ALL).times(second, ALL),
                )
            }
        } else {
            let scaled = self.inside.plus(&self.eps.times(second, ALL), false, ALL);
            compare(&c.times(&scaled, ALL), &self.size.times(second, ALL))
        };
        if step == Ordering::Less {
            order.reverse()
        } else {
            order
        }
    }

    /// The value nearest the step's total where a level leaves it between
    /// `low` and `high`, two neighbouring values of float32 where `single`
    /// and of float64 otherwise -- the one on its side of their halfway
    /// point, the even one on it -- or rounds it to zeros of both signs: a
    /// zero takes the total's sign, and an exact zero is `+0`. None where
    /// the values are further apart.
    fn settle(&self, terms: &[Term], single: bool, (low, high): (f64, f64)) -> Option<f64> {
        let zero = || {
            if self.against(terms, &[]) == Ordering::Less {
                -0.0
            } else {
                0.0
            }
        };
        let (low, high) = (low.min(high), low.max(high));
        if low == high {
            return (low == 0.0).then(zero);
        }
        let next = if single {
            f64::from((low as f32).next_up())
        } else {
            low.next_up()
        };
        if next != high {
            return None;
        }
        // The halfway point, or past the largest finite value, where
        // rounding reaches infinity, the largest's half gap beyond it.
        let (edge, gap) = if single {
            (f64::from(f32::MAX), 103)
        } else {
            (f64::MAX, 970)
        };
        let point = if high == f64::INFINITY {
            [([edge, 1.0, 1.0, 1.0], 0), ([1.0, 1.0, 1.0, 1.0], gap)]
        } else if low == f64::NEG_INFINITY {
            [([-edge, 1.0, 1.0, 1.0], 0), ([-1.0, 1.0, 1.0, 1.0], gap)]
        } else {
            [([low, 1.0, 1.0, 1.0], -1), ([high, 1.0, 1.0, 1.0], -1)]
        };
        let even = |v: f64| {
            if single {
                (v as f32).to_bits() & 1 == 0
            } else {
                v.to_bits() & 1 == 0
            }
        };
        let value = match self.against(terms, &point) {
            Ordering::Greater => high,
            Ordering::Less => low,
            Ordering::Equal if even(low) => low,
            Ordering::Equal => high,
        };
        Some(if value == 0.0 { zero() } else { value })
    }
}

/// Whether a number is zero.
fn empty(wide: &Wide) -> bool {
    wide.top() < i64::MIN / 8
}

/// How two numbers compare.
fn compare(a: &Wide, b: &Wide) -> Ordering {
    if a.exceeds(b) {
        Ordering::Greater
    } else if b.exceeds(a) {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

/// `g c / (sqrt(S) + ε)` for the exact sum of squares `S`, above zero, the
/// cap `c` and `ε`, rounded to `T`: a value gradient clipping scales, to
/// two limbs past each level's; where a level leaves it between two values,
/// or a zero of either sign, as [`Exactly`] compares it with their halfway
/// point. A zero stays that zero.
#[cold]
#[inline(never)]
pub(super) fn clipped_exact<T: Output>(g: f64, (cap, eps): (f64, f64), squares: &Wide) -> T {
    if g == 0.0 {
        return T::narrow(g);
    }
    let size = Wide::of(g.abs()).times(&Wide::of(cap), ALL);
    let sign = if g < 0.0 { -1.0 } else { 1.0 };
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + 2;
        let below = root_wide(squares, l).plus(&Wide::of(eps), false, l);
        put(
            &size.times(&reciprocal(&below, l), l),
            &[(sign, 0)],
            &[(1.0, 0)],
        );
    };
    // The value as no terms less a step `-g c / (sqrt(S) + ε)`.
    let exactly = Exactly {
        size: size.clone(),
        negative: g > 0.0,
        inside: squares.clone(),
        eps: Wide::of(eps),
        below: (Wide::of(1.0), Wide::of(1.0)),
        rate: None,
        root: true,
    };
    let decide = |low: f64, high: f64| exactly.settle(&[], T::PLAIN, (low, high));
    let one = [([1.0, 1.0, 1.0, 1.0], 0)];
    T::narrow(settled_ratio_or(
        &[],
        (&[], &[]),
        &wides,
        &one,
        rounding::<T>(),
        &decide,
    ))
}

/// The base of NAdam's momentum schedule `μ_k = β1 (1 - 0.96^(k ψ) / 2)`,
/// read as the float64 nearest it: an odd fifty-bit number over `2^50`.
const SCHEDULE: f64 = 0.96;

/// `kψ` where it is a whole number whose power of [`SCHEDULE`] has at most
/// [`DIGITS`] bits, fifty for each; otherwise that power is not rational,
/// or too long to compare exactly.
fn whole_exponent(k: f64, decay: f64) -> Option<f64> {
    let high = k * decay;
    let exact = product_error(k, decay, high) == 0.0;
    (exact && high.fract() == 0.0 && 50.0 * high <= DIGITS).then_some(high)
}

/// `0.96^(kψ)` to `l` limbs: by squaring where [`whole_exponent`] gives the
/// exponent, exactly once the limbs hold every digit; otherwise
/// `e^(-kψ |log 0.96|)`, within some 2^-(64 l - 90) of itself. Past 2980 in
/// that exponent the power lies below 2^-4299, further below its terms than
/// any level reaches, and stands as 2^-4400, which no level tells from it.
fn schedule_power(k: f64, decay: f64, l: usize) -> Wide {
    if let Some(n) = whole_exponent(k, decay) {
        return power_of(SCHEDULE, n, l);
    }
    let approx = k * decay * -SCHEDULE.ln();
    if approx > 2980.0 {
        let mut tiny = Wide::of(1.0);
        tiny.e -= 4400;
        return tiny;
    }
    let (log, _) = log_wide(SCHEDULE, l);
    let y = log.times(&Wide::of(k), l).times(&Wide::of(decay), l);
    exp_neg(&y, approx, l)
}

/// NAdam's running product of its momentum schedule after step `t`: the
/// float64 nearest `P μ_t` for the product `P` stored before it -- exactly
/// at a halfway point, which `0.96^(tψ)` may put it on where `tψ` is a whole
/// number, and otherwise a number that is never one. Off the betas, decays
/// and products NAdam takes, the plain float64 formula's.
pub(crate) fn scheduled_product(product: f64, beta: f64, decay: f64, step: f64) -> f64 {
    let usual = (0.0..=1.0).contains(&product)
        && (0.0..1.0).contains(&beta)
        && decay >= 0.0
        && decay.is_finite()
        && step >= 1.0
        && step.is_finite();
    if !usual {
        return product * beta * (1.0 - 0.5 * SCHEDULE.powf(step * decay));
    }
    if product == 0.0 || beta == 0.0 {
        return 0.0;
    }
    // `P β1` exactly, less `P β1 q / 2`.
    let exact = [([product, beta, 1.0, 1.0], 0)];
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + 2;
        let part = schedule_power(step, decay, l).times(&Wide::of(product), l);
        put(&part, &[(-beta, -1)], &[(beta, -1)]);
    };
    let decide = |_: f64, _: f64| {
        let n = whole_exponent(step, decay)?;
        let mut products = exact.to_vec();
        let power = power_of(SCHEDULE, n, ALL);
        products
            .extend((power.parts(1.0, 0)).map(|(part, at)| ([-product, beta, part, 1.0], at - 1)));
        Some(Total::of_scaled(&products).rounded::<f64>())
    };
    let one = [([1.0, 1.0, 1.0, 1.0], 0)];
    settled_ratio_or(&exact, (&[], &[]), &wides, &one, rounding::<f64>(), &decide)
}

/// NAdam's momentum schedule at a step `t`: the coefficients of the
/// gradient and of the first moment in its step,
///
/// ```text
/// a = (1 - μ_t) / (1 - P)        b = μ_(t+1) / (1 - P μ_(t+1))
/// ```
///
/// for `μ_k = β1 (1 - 0.96^(kψ) / 2)` and the running product `P` stored
/// after the step, each as a pair within 2^-104 of itself.
#[derive(Clone, Copy)]
pub(crate) struct Nesterov {
    beta: f64,
    decay: f64,
    step: f64,
    product: f64,
    pairs: (Pair, Pair),
    usual: bool,
}

impl Nesterov {
    /// The schedule for `β1`, the decay `ψ`, the step `t` and the product
    /// `P` stored after it.
    pub(crate) fn new(beta: f64, decay: f64, step: f64, product: f64) -> Self {
        let usual = (0.0..1.0).contains(&beta)
            && (0.0..1.0).contains(&product)
            && decay >= 0.0
            && decay.is_finite()
            && step >= 1.0
            && step.is_finite();
        let mut schedule = Self {
            beta,
            decay,
            step,
            product,
            pairs: (Pair(f64::NAN, 0.0), Pair(f64::NAN, 0.0)),
            usual,
        };
        if usual {
            let (a, b) = schedule.wide(4);
            schedule.pairs = (pair_of(&a, false), pair_of(&b, false));
        }
        schedule
    }

    /// The plain float64 formula's coefficients.
    fn plain(&self) -> (f64, f64) {
        let mu = |k: f64| self.beta * (1.0 - 0.5 * SCHEDULE.powf(k * self.decay));
        let next = mu(self.step + 1.0);
        let a = (1.0 - mu(self.step)) / (1.0 - self.product);
        (a, next / (1.0 - self.product * next))
    }

    /// `a` and `b` to `l` limbs, within some 2^-(64 l - 120) of themselves:
    /// `1 - μ_t = (1 - β1) + β1 q / 2` and `μ_(t+1)` sums of positive parts,
    /// `1 - P` exact, and `1 - P μ_(t+1)`, at least `1 - β1`, magnifying
    /// what `P μ_(t+1)` lacks by under 2^53.
    fn wide(&self, l: usize) -> (Wide, Wide) {
        let w = Wide::of;
        let half = |q: Wide| {
            let mut half = q.times(&w(self.beta), l);
            half.e -= 1;
            half
        };
        let now = half(schedule_power(self.step, self.decay, l));
        let next = half(schedule_power(self.step + 1.0, self.decay, l));
        let kept = w(1.0).plus(&w(self.beta), true, l).plus(&now, false, l);
        let mu = w(self.beta).plus(&next, true, l);
        let a = kept.times(&reciprocal(&w(1.0).plus(&w(self.product), true, l), l), l);
        let rest = w(1.0).plus(&mu.times(&w(self.product), l), true, l);
        (a, mu.times(&reciprocal(&rest, l), l))
    }

    /// `a` as `A / Â` and `b` as `B / B̂` exactly, each where its term
    /// needs it -- one where the gradient is zero, the other where the
    /// moment is -- and its power of 0.96 is rational and short enough.
    fn exact(&self, gradient: bool, moment: bool) -> Option<((Wide, Wide), (Wide, Wide))> {
        let w = Wide::of;
        // `β1 q / 2`, nothing for a `β1` of zero whatever `q` is.
        let half = |k: f64| -> Option<Wide> {
            if self.beta == 0.0 {
                return Some(w(0.0));
            }
            let power = power_of(SCHEDULE, whole_exponent(k, self.decay)?, ALL);
            let mut half = power.times(&w(self.beta), ALL);
            half.e -= 1;
            Some(half)
        };
        let (none, one) = (w(0.0), w(1.0));
        let a = if gradient {
            let kept = one
                .plus(&w(self.beta), true, ALL)
                .plus(&half(self.step)?, false, ALL);
            (kept, one.plus(&w(self.product), true, ALL))
        } else {
            (none.clone(), one.clone())
        };
        let b = if moment {
            let mu = w(self.beta).plus(&half(self.step + 1.0)?, true, ALL);
            let rest = one.plus(&mu.times(&w(self.product), ALL), true, ALL);
            (mu, rest)
        } else {
            (none, one)
        };
        Some((a, b))
    }
}

/// `a g' + b m'` for `g' = d + w x` and coefficients `a` and `b` as wide
/// numbers -- exactly, as products of their parts -- whether it is below
/// zero and its size to `l` limbs, and `a (|d| + |w x|) + b |m'|`, which
/// it cannot cancel below.
fn nesterov_numerator(
    (a, b): (&Wide, &Wide),
    (d, w, x, m): (f64, f64, f64, f64),
    l: usize,
) -> (bool, Wide, Wide) {
    let (mut terms, mut sizes) = (Vec::new(), Vec::new());
    for (part, at) in a.parts(1.0, 0) {
        terms.extend([([part, d, 1.0, 1.0], at), ([part, w, x, 1.0], at)]);
        sizes.extend([
            ([part, d.abs(), 1.0, 1.0], at),
            ([part, w.abs(), x.abs(), 1.0], at),
        ]);
    }
    for (part, at) in b.parts(1.0, 0) {
        terms.push(([part, m, 1.0, 1.0], at));
        sizes.push(([part, m.abs(), 1.0, 1.0], at));
    }
    let (negative, numerator) = signed(&terms, l);
    (negative, numerator, signed(&sizes, l).1)
}

/// NAdam's step, `x - s (a g' + b m') / (sqrt(c2 v) + ε)` for the parameter
/// `x`, `g' = d + w x`, its moments `m` and `v` as stored and the step's
/// `s`, `ε` and second scale `c2 = 1 / (1 - β2^t)`: the value of `T` nearest
/// it -- for float32 from plain float64 first, then pairs, and to as many
/// limbs as it takes where neither settles it. Where a value is not
/// finite, `v` is below zero or the step divides by zero, or the schedule
/// or scales are not ones NAdam takes, the plain float64 formula's.
#[inline(always)]
pub(crate) fn nesterov<T: Output>(
    x: f64,
    (d, w): (f64, f64),
    (m, v): (f64, f64),
    step: &AdaptiveStep,
    schedule: &Nesterov,
) -> T {
    let usual = step.usual && schedule.usual && v >= 0.0;
    let (a, b, scale) = if usual {
        (schedule.pairs.0.0, schedule.pairs.1.0, step.pairs.1.0)
    } else {
        let (a, b) = schedule.plain();
        let scale = match step.scales.1 {
            Scale::Bias(beta, t) => 1.0 / (1.0 - beta.powf(t)),
            _ => 1.0,
        };
        (a, b, scale)
    };
    let below = step.plain_below(v, scale);
    let quick = step.factor * (a * (d + w * x) + b * m) / below;
    let plain = x - quick;
    let finite = [x, d, w, m, v].iter().all(|v| v.is_finite());
    if !(finite && usual) {
        return T::narrow(plain);
    }
    if T::PLAIN && below > 0.0 {
        // The step within some ten roundings, each measured against the
        // step taken at the sizes of its terms -- which `a g' + b m'` and
        // `d + w x` cancelling do not shrink -- and half the least
        // subnormal where `w x` underflows; the sum's own rounding.
        let rate = (step.factor / below).abs();
        let reach = rate * (a * (d.abs() + (w * x).abs() + f64::MIN_POSITIVE) + (b * m).abs());
        let bound = (reach + plain.abs()) * 2f64.powi(-48) + f64::MIN_POSITIVE;
        if let Some(value) = T::settle(plain, 0.0, bound) {
            return value;
        }
    }
    nesterov_paired::<T>(x, (d, w), (m, v), step, schedule)
}

/// [`nesterov`] where plain float64 does not settle it: pairs, and the wide
/// numbers where they do not either.
#[inline(never)]
fn nesterov_paired<T: Output>(
    x: f64,
    (d, w): (f64, f64),
    (m, v): (f64, f64),
    step: &AdaptiveStep,
    schedule: &Nesterov,
) -> T {
    let (a, b) = schedule.pairs;
    let values = [x, d, w, w * x, m, v, step.factor, step.eps];
    if values.iter().all(|&v| ordinary(v)) && (w * x != 0.0 || w == 0.0 || x == 0.0) {
        let product = |p: f64, q: f64| Pair(p, 0.0).mul::<false>(Pair(q, 0.0));
        // `g'` exactly where `d + w x` cancels and within some 2^-105 of
        // itself otherwise.
        let gradient = Pair(d, 0.0).add(product(w, x)).mul::<false>(a);
        let moment = Pair(m, 0.0).mul::<false>(b);
        let scaled = Pair(v, 0.0).mul::<false>(step.pairs.1);
        let below = if v == 0.0 {
            Pair(step.eps, 0.0)
        } else {
            root(scaled).add(Pair(step.eps, 0.0))
        };
        if below.0 > 0.0 {
            let quick = (gradient.add(moment))
                .mul::<false>(Pair(step.factor, 0.0))
                .div::<false>(below);
            let total = Pair(x, 0.0).add(quick.neg());
            let (value, rest) = two_sum(total.0, total.1);
            // The coefficients within 2^-104, the scale within 2^-96 and
            // some ten products' and quotients' 2^-104, each measured
            // against the terms before they cancel -- which, clear of the
            // subnormals, keep every part's bits -- and the sum's own.
            let terms = gradient.0.abs() + moment.0.abs();
            let reach = terms * (step.factor / below.0).abs();
            let bound = reach * 2f64.powi(-94) + (x.abs() + value.abs()) * 2f64.powi(-103);
            if ordinary(terms)
                && ordinary(reach)
                && ordinary(value)
                && let Some(settled) = T::settle(value, rest, bound)
            {
                return settled;
            }
        }
    }
    T::narrow(nesterov_exact(
        x,
        (d, w),
        (m, v),
        step,
        schedule,
        (rounding::<T>(), T::PLAIN),
    ))
}

/// [`nesterov`] in wide numbers, rounded by `round` to float32 where
/// `single` and to float64 otherwise: `x` exactly, less the step to two
/// limbs past each level's, what it may lack measured against its terms'
/// sizes; where a level leaves it between two values and the schedule's
/// powers of 0.96 are rational, as [`Exactly`] compares it with their
/// halfway point. A step that divides by zero is an infinity of its sign,
/// or NaN for a zero over a zero.
#[cold]
#[inline(never)]
fn nesterov_exact(
    x: f64,
    (d, w): (f64, f64),
    (m, v): (f64, f64),
    step: &AdaptiveStep,
    schedule: &Nesterov,
    (round, single): (Quotient, bool),
) -> f64 {
    let (_, second) = step.scales;
    let g = signed(&[([d, 1.0, 1.0, 1.0], 0), ([w, x, 1.0, 1.0], 0)], 1).1;
    let (gradient, moment) = (!empty(&g), m != 0.0);
    let known = OnceCell::new();
    let exact = || {
        known.get_or_init(|| {
            let ((a, a_below), (b, b_below)) = schedule.exact(gradient, moment)?;
            let (a, b) = (a.times(&b_below, ALL), b.times(&a_below, ALL));
            let (negative, size, _) = nesterov_numerator((&a, &b), (d, w, x, m), ALL);
            Some((negative, size, a_below.times(&b_below, ALL)))
        })
    };
    if v == 0.0 && step.eps == 0.0 {
        let (negative, zero) = match exact() {
            Some((negative, size, _)) => (*negative, empty(size)),
            None => {
                let (a, b) = schedule.wide(4);
                let (negative, size, _) = nesterov_numerator((&a, &b), (d, w, x, m), 4);
                (negative, empty(&size))
            }
        };
        let sign = if negative != (step.factor < 0.0) {
            -1.0
        } else {
            1.0
        };
        let zero = zero || step.factor == 0.0;
        return x - if zero { f64::NAN } else { sign * f64::INFINITY };
    }
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        let l = l + 2;
        let (a, b) = schedule.wide(l);
        let (negative, numerator, reach) = nesterov_numerator((&a, &b), (d, w, x, m), l);
        let below = if v == 0.0 {
            Wide::of(step.eps)
        } else {
            let root = root_wide(&Wide::of(v).times(&second.wide(l), l), l);
            root.plus(&Wide::of(step.eps), false, l)
        };
        let rate = Wide::of(step.factor.abs()).times(&reciprocal(&below, l), l);
        let sign = if negative != (step.factor < 0.0) {
            -1.0
        } else {
            1.0
        };
        put(&numerator.times(&rate, l), &[(-sign, 0)], &[]);
        put(&reach.times(&rate, l), &[], &[(1.0, 0)]);
    };
    let exactly = OnceCell::new();
    let decide = |low: f64, high: f64| {
        if second.digits() > DIGITS {
            return None;
        }
        let exactly = exactly.get_or_init(|| {
            let (negative, size, below) = exact().clone()?;
            Some(Exactly {
                size: size.times(&Wide::of(step.factor.abs()), ALL),
                negative: negative != (step.factor < 0.0),
                inside: Wide::of(v),
                eps: Wide::of(step.eps),
                below: (below, second.below(ALL)),
                rate: None,
                root: true,
            })
        });
        exactly
            .as_ref()?
            .settle(&[[1.0, x, 1.0]], single, (low, high))
    };
    let one = [([1.0, 1.0, 1.0, 1.0], 0)];
    settled_ratio_or(
        &[([1.0, x, 1.0, 1.0], 0)],
        (&[], &[]),
        &wides,
        &one,
        round,
        &decide,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact comparison puts the step's total below a point just above
    /// it and above one just below it, the total taken to six limbs, for
    /// every kind of scale: `0.3 - s c1 n / (r + ε)`, its parts far from
    /// cancelling.
    #[test]
    fn exact_comparisons_agree_with_the_digits() {
        let steps = [
            (
                1e-3,
                1e-8,
                true,
                (Scale::Bias(0.9, 7.0), Scale::Bias(0.999, 7.0)),
            ),
            (
                1e-3,
                1e-8,
                true,
                (Scale::Rectified(0.9, 0.999, 9.0), Scale::Bias(0.999, 9.0)),
            ),
            (
                2e-3,
                0.0,
                true,
                (Scale::Rectified(0.0, 0.7, 12.0), Scale::Bias(0.7, 12.0)),
            ),
            (0.1, 1e-2, false, (Scale::Bias(0.8, 3.0), Scale::One)),
            (-1e-2, 1e-8, true, (Scale::One, Scale::One)),
            (1e-2, 1e-10, true, (Scale::Decay(4.0, 0.1), Scale::One)),
        ];
        let (n, d, l) = (0.0123, 4.5e-4, 6);
        for (factor, eps, root, scales) in steps {
            let step = AdaptiveStep::new(factor, eps, root, scales);
            let (first, second) = scales;
            let scaled = Wide::of(d).times(&second.wide(l), l);
            let below = if root { root_wide(&scaled, l) } else { scaled };
            let below = below.plus(&Wide::of(eps), false, l);
            let size = Wide::of(n)
                .times(&Wide::of(factor.abs()), l)
                .times(&first.wide(l), l)
                .times(&reciprocal(&below, l), l);
            let Pair(high, low) = pair_of(&size, false);
            let sign = factor.signum();
            let exactly = Exactly::of((n, 0.0, 0.0), (d, 0.0), &step);
            let terms = [[1.0, 0.3, 1.0]];
            for (side, want) in [(1.0, Ordering::Less), (-1.0, Ordering::Greater)] {
                let point = [
                    ([0.3, 1.0, 1.0, 1.0], 0),
                    ([-sign * high, 1.0, 1.0, 1.0], 0),
                    ([-sign * low, 1.0, 1.0, 1.0], 0),
                    ([side, 1.0, 1.0, 1.0], -100),
                ];
                assert_eq!(
                    exactly.against(&terms, &point),
                    want,
                    "{factor} {eps} {root} {side} {high} {low}"
                );
            }
        }
    }

    /// RAdam's second moment passes five effective samples where the exact
    /// `ρ` does: at the sixth step for `β2 = 0.999`, the tenth for `0.7`, and
    /// the sixth for a `β2` a unit below one, whose fifth `ρ` lies a few
    /// units in the last place below five; never at or below `β2 = 2/3`.
    #[test]
    fn rectification_starts_where_the_exact_rho_passes_five() {
        for (beta, first) in [(0.999, 6.0), (0.7, 10.0), (1.0 - 2f64.powi(-52), 6.0)] {
            assert!(!rectified(beta, first - 1.0), "{beta}");
            assert!(rectified(beta, first), "{beta}");
            assert!(rectified(beta, first + 1000.0), "{beta}");
        }
        for t in [1.0, 10.0, 1e6] {
            assert!(!rectified(2.0 / 3.0, t));
            assert!(!rectified(0.5, t));
        }
    }

    /// One of the values Adadelta's tests draw: of the float32 grid, or of
    /// float64's where `wide`.
    fn drawn(next: &mut impl FnMut() -> u64, wide: bool) -> f64 {
        let unit = (next() >> 11) as f64 * 2f64.powi(-53);
        if wide { unit } else { f64::from(unit as f32) }
    }

    /// Adadelta's two steps as each value's fast tiers give them and as the
    /// whole numbers do, bit for bit.
    fn adadelta_agrees<T: Output + PartialEq + std::fmt::Debug>(
        (rho, lr, eps): (f64, f64, f64),
        (d, w, x): (f64, f64, f64),
        (u, v): (f64, f64),
    ) {
        let rest = two_sum(1.0, -rho);
        let fast = squared_step::<T>((rho, rest), (d, w, x), (u, v, eps));
        let exact = squared_step_exact::<T>((rho, rest), (d, w, x), (u, v, eps));
        assert_eq!(fast, exact, "average {:?}", (rho, d, w, x, u, v, eps));
        let step = AdaptiveStep::new(lr, 0.0, true, (Scale::Ratio(u, v, eps), Scale::One));
        let terms = [[1.0, x, 1.0]];
        let fast = adaptive::<T>(&terms, (d, w, x), (1.0, 0.0), &step);
        let round = (rounding::<T>(), T::PLAIN);
        let exact = T::narrow(exact_step(&terms, (d, w, x), (1.0, 0.0), &step, round));
        assert_eq!(fast, exact, "step {:?}", (lr, d, w, x, u, v, eps));
    }

    /// Adadelta's average of squared steps and its step agree with the
    /// whole numbers from every tier: where the weight decay all but
    /// cancels the gradient, where its product lies among the subnormals,
    /// and on ordinary values, for float32 and float64.
    #[test]
    fn adadelta_steps_agree_with_the_whole_numbers() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..2000 {
            let wide = case % 2 == 1;
            let x = (1.0 + drawn(&mut next, wide)) * if case % 3 == 0 { -1.0 } else { 1.0 };
            let w = 0.1 + drawn(&mut next, true) * 2f64.powi(-20);
            let d = match case % 4 {
                // `-w x` rounded to the grid, which `g'` cancels to its error.
                0 if wide => -(w * x),
                0 => -f64::from((w * x) as f32),
                1 => drawn(&mut next, wide) - 0.5,
                _ => (drawn(&mut next, wide) - 0.5) * 2f64.powi(-30),
            };
            // Averages of zero, or of the cancelled gradient's square, leave
            // its square the bulk of the new average.
            let u = drawn(&mut next, wide) * [0.0, 1e-12, 1e-18][(case / 2) % 3];
            let v = drawn(&mut next, wide) * [1e-3, 1e-18, 1.0][(case / 5) % 3];
            let eps = [1e-6, 1e-10, 1e-30][case % 3];
            let rho = [0.9, 0.3, 0.999][case % 3];
            let lr = [1.0, 1e10, 2f64.powi(-14)][(case / 3) % 3];
            adadelta_agrees::<f32>((rho, lr, eps), (d, w, x), (u, v));
            adadelta_agrees::<f64>((rho, lr, eps), (d, w, x), (u, v));
        }
        // A decay whose product with the parameter lies below 2^-1074.
        let (d, w, x) = (0.0, 2f64.powi(-600), 2f64.powi(-600));
        adadelta_agrees::<f64>(
            (0.9, 2f64.powi(899), 2f64.powi(-100)),
            (d, w, x),
            (0.0, 0.0),
        );
        let (w, x) = (2f64.powi(-940), 2f64.powi(-140));
        adadelta_agrees::<f32>((0.9, 2f64.powi(899), 2f64.powi(-42)), (d, w, x), (0.0, 0.0));
        // A decay or a parameter too large to split as it stands, and a
        // square too large for either float.
        let (huge, small) = (2f64.powi(1000), 3.0 * 2f64.powi(-1001));
        for (w, x) in [(huge, small), (small, huge)] {
            adadelta_agrees::<f64>((0.9, 1.0, 1e-6), (0.5, w, x), (0.0, 1.0));
        }
        adadelta_agrees::<f32>((0.9, 1.0, 1e-6), (0.5, huge, 2f64.powi(-149)), (0.0, 1.0));
        adadelta_agrees::<f64>(
            (0.9, 1.0, 1e-6),
            (0.5, 2f64.powi(600), 2f64.powi(600)),
            (0.0, 1.0),
        );
    }

    /// NAdam's running product rounds once: on the halfway points the first
    /// step's `0.96` puts `β1 (1 - 0.96 / 2)` on for `β1` of four bits, to
    /// the even float on either side; as the float64 product `P β1 / 2`
    /// where the schedule is constant; and to zero where either factor is.
    #[test]
    fn scheduled_products_round_once() {
        let float = |bits: u64| bits as f64 * 2f64.powi(-54);
        assert_eq!(
            scheduled_product(1.0, 0.9375, 1.0, 1.0),
            float(8782019273372468)
        );
        assert_eq!(
            scheduled_product(1.0, 0.8125, 1.0, 1.0),
            float(7611083370256138)
        );
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let (product, beta) = (drawn(&mut next, true), drawn(&mut next, true));
            let step = 1.0 + (next() % 1000) as f64;
            assert_eq!(
                scheduled_product(product, beta, 0.0, step),
                product * beta * 0.5
            );
        }
        assert_eq!(scheduled_product(0.0, 0.9, 0.004, 3.0), 0.0);
        assert_eq!(scheduled_product(0.5, 0.0, 0.004, 3.0), 0.0);
    }

    /// NAdam's step as its fast tiers give it and as the whole numbers do,
    /// bit for bit.
    fn nadam_agrees<T: Output + PartialEq + std::fmt::Debug>(
        (lr, eps, beta): (f64, f64, f64),
        schedule: &Nesterov,
        (x, d, w): (f64, f64, f64),
        (m, v): (f64, f64),
    ) -> T {
        let scales = (Scale::One, Scale::Bias(beta, schedule.step));
        let step = AdaptiveStep::new(lr, eps, true, scales);
        let fast = nesterov::<T>(x, (d, w), (m, v), &step, schedule);
        let round = (rounding::<T>(), T::PLAIN);
        let exact = T::narrow(nesterov_exact(x, (d, w), (m, v), &step, schedule, round));
        assert_eq!(fast, exact, "{:?}", (lr, eps, beta, x, d, w, m, v));
        fast
    }

    /// NAdam's step agrees with the whole numbers from every tier -- where
    /// the weight decay all but cancels the gradient, where the momentum
    /// all but cancels the gradient's term, and on ordinary values, for
    /// float32 and float64 and schedules whose powers of 0.96 are rational
    /// or not -- and goes to the even float halfway between two, whatever
    /// the power where `β1` is zero.
    #[test]
    fn nadam_steps_agree_with_the_whole_numbers() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let schedules = [
            (0.9, 0.004, 1.0),
            (0.9, 0.0, 3.0),
            (0.95, 1.0, 2.0),
            (0.8, 0.5, 7.0),
        ];
        let schedules = schedules.map(|(beta, decay, t)| {
            let mut product = 1.0;
            for k in 1..=t as usize {
                product = scheduled_product(product, beta, decay, k as f64);
            }
            Nesterov::new(beta, decay, t, product)
        });
        for case in 0..2000 {
            let wide = case % 2 == 1;
            let schedule = &schedules[(case / 2) % schedules.len()];
            let (a, b) = (schedule.pairs.0.0, schedule.pairs.1.0);
            let x = (1.0 + drawn(&mut next, wide)) * if case % 3 == 0 { -1.0 } else { 1.0 };
            let w = [0.0, 0.1 + drawn(&mut next, true) * 2f64.powi(-20)][(case / 3) % 2];
            let d = match case % 4 {
                // `-w x` rounded to the grid, which `g'` cancels to its error.
                0 if wide => -(w * x),
                0 => -f64::from((w * x) as f32),
                _ => drawn(&mut next, wide) - 0.5,
            };
            let g = d + w * x;
            let m = match case % 5 {
                // `-a g' / b` rounded to the grid, which the numerator
                // cancels to its error.
                0 if wide => -(a * g / b),
                0 => -f64::from((a * g / b) as f32),
                1 => 0.0,
                _ => drawn(&mut next, wide) - 0.5,
            };
            let v = drawn(&mut next, wide) * [1e-3, 1e-18, 1.0][(case / 5) % 3];
            let eps = [1e-8, 1e-6, 1e-30][case % 3];
            let lr = [2e-3, 1.0, 2f64.powi(-14)][(case / 3) % 3];
            let beta = [0.999, 0.75, 0.9][(case / 7) % 3];
            nadam_agrees::<f32>((lr, eps, beta), schedule, (x, d, w), (m, v));
            nadam_agrees::<f64>((lr, eps, beta), schedule, (x, d, w), (m, v));
        }
        // No momentum: `a = 1`, `b = 0`, and `g' = 2` over `sqrt(4) + 1`,
        // 8.5 units in the last place below one from one and a unit below
        // it, to the even float -- and a step that cancels its parameter,
        // to `+0`.
        let schedule = Nesterov::new(0.0, 0.004, 1.0, 0.0);
        let (unit, lr) = (2f64.powi(-53), 51.0 * 2f64.powi(-55));
        for (below, even) in [(0.0, 8.0), (1.0, 10.0)] {
            let x = 1.0 - below * unit;
            let got = nadam_agrees::<f64>((lr, 1.0, 0.75), &schedule, (x, 2.0, 0.0), (2.0, 1.0));
            assert_eq!(got, 1.0 - even * unit);
        }
        let (x, lr) = (-17.0 * 2f64.powi(-11), 51.0 * 2f64.powi(-12));
        let got = nadam_agrees::<f64>((lr, 1.0, 0.75), &schedule, (x, -2.0, 0.0), (-2.0, 1.0));
        assert_eq!(got.to_bits(), 0.0f64.to_bits());
    }
}
