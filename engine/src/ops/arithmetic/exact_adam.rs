// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The adaptive optimizers' steps, rounded once.
//!
//! Adam, AdamW, Adamax, Adagrad and RMSprop each move a stored value by
//! `s c1 (n + w x) / (r + ε)` beside a short sum of exact products --
//! `p - lr λ p` for a parameter, `μ b` for RMSprop's momentum buffer -- with
//! `r = sqrt(c2 (d - e^2))`, or `c2 d` for Adamax's infinity norm, from the
//! stored state. Written out in the dtype, every operation rounded, a float32
//! value taking every coefficient at float32 first, and AdamW's decay and
//! step rounded the parameter twice. Here the step is a pair of floats, the
//! scales `c` pairs -- Adam's bias corrections `1 / (1 - β^t)` from
//! `expm1(t log β)`, which keeps the digits of a `β^t` near one, and
//! Adagrad's decayed rate `1 / (1 + k decay)` -- and the new value settled by
//! a bound; where the bound cannot say, it is taken in whole numbers.

use super::activation::inverse_wide;
use super::divergence::{Put, Quotient, ln_pair, rounding, settled_total};
use super::wide::{Wide, inverse_sqrt_wide};
use super::{Output, Term, Total, two_sum};
use crate::ops::arithmetic::extended::{Pair, expm1};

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
}

impl Scale {
    /// Whether the scale is one its optimizer takes: a beta in `[0, 1)` at a
    /// step of at least one, a finite decay and count of at least zero.
    fn usual(self) -> bool {
        match self {
            Scale::One => true,
            Scale::Bias(beta, step) => (0.0..1.0).contains(&beta) && step >= 1.0,
            Scale::Decay(steps, rate) => steps >= 0.0 && rate >= 0.0 && (steps * rate).is_finite(),
        }
    }

    /// The scale as a pair within 2^-96 of it: the bias correction's
    /// `1 - β^t = -expm1(t log β)`, which keeps its digits where `β^t` is near
    /// one, and one past `t log β = -700`, where `β^t` lies below 2^-1000.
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
        }
    }

    /// The scale to `l` limbs: `β^t` by squaring, its errors -- some `2
    /// log2(t) 2^-(64 l - 1)`, magnified by under `1 / (1 - β)` in the
    /// difference -- far below the two limbs past each level's that the
    /// callers keep.
    fn wide(self, l: usize) -> Wide {
        // The scale is the reciprocal of `below`, and Newton's iteration for
        // it starts from the scale's own pair, already within 2^-96 of it.
        let estimate = self.pair().0;
        let below = match self {
            Scale::One => return Wide::of(1.0),
            Scale::Bias(0.0, _) => return Wide::of(1.0),
            Scale::Bias(beta, step) => {
                let mut power = Wide::of(1.0);
                let (mut base, mut t) = (Wide::of(beta), step as u64);
                while t > 0 {
                    if t & 1 == 1 {
                        power = power.times(&base, l);
                    }
                    t >>= 1;
                    if t > 0 {
                        base = base.times(&base, l);
                    }
                }
                Wide::of(1.0).plus(&power, true, l)
            }
            Scale::Decay(steps, rate) => {
                Wide::of(1.0).plus(&Wide::of(steps).times(&Wide::of(rate), l), false, l)
            }
        };
        inverse_wide(&below, estimate, l)
    }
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
        // The step within some ten roundings and `d - e^2`'s lean, the
        // products within two each, and the sum's own.
        let size: f64 = terms.iter().map(|&[a, b, c]| (a * b * c).abs()).sum();
        let bound =
            (quick.abs() * (1.0 + lean * 2f64.powi(48)) + size + plain.abs()) * 2f64.powi(-48);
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
    let values = [n, w, x, d, e, step.factor, step.eps];
    let usable =
        values.iter().all(|&v| ordinary(v)) && terms.iter().flatten().all(|&v| ordinary(v));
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
    T::narrow(exact_step(terms, (n, w, x), (d, e), step, rounding::<T>()))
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

/// A sum of exact products as whether it is below zero and its size to `l`
/// limbs.
fn signed(products: &[([f64; 4], i32)], l: usize) -> (bool, Wide) {
    let (negative, limbs, least) = Total::of_scaled(products).difference();
    (negative, Wide::cut(limbs, i64::from(least), l))
}

/// [`adaptive`] in whole numbers, rounded by `round`: the products exactly,
/// less the step `|s| c1 |n + w x| / (r + ε)` with the sign of `s (n + w x)`,
/// to two limbs past each level's.
#[cold]
#[inline(never)]
fn exact_step(
    terms: &[Term],
    (n, w, x): (f64, f64, f64),
    (d, e): (f64, f64),
    step: &AdaptiveStep,
    round: Quotient,
) -> f64 {
    let (below_zero, inside) = signed(&[([d, 1.0, 1.0, 1.0], 0), ([-e, e, 1.0, 1.0], 0)], 1);
    let empty = inside.top() < i64::MIN / 8;
    if below_zero || (empty && step.eps == 0.0) {
        return degenerate::<f64>(terms, (n, w, x), step, below_zero);
    }
    let exact: Vec<([f64; 4], i32)> = terms.iter().map(|&[a, b, c]| ([a, b, c, 1.0], 0)).collect();
    let (first, second) = step.scales;
    let rough = step.pairs.1.0 * (d - e * e);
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
                scaled.times(&inverse_sqrt_wide(&scaled, 1.0 / rough.sqrt(), l), l)
            } else {
                scaled
            }
        };
        let below = scaled.plus(&Wide::of(step.eps), false, l);
        let estimate = 1.0 / step.plain_below(d - e * e, step.pairs.1.0);
        let size = numerator
            .times(&Wide::of(step.factor.abs()), l)
            .times(&first.wide(l), l)
            .times(&inverse_wide(&below, estimate, l), l);
        let sign = if negative != (step.factor < 0.0) {
            -1.0
        } else {
            1.0
        };
        put(&size, &[(-sign, 0)], &[(1.0, 0)]);
    };
    settled_total(&exact, (&[], &[]), &wides, 1.0, round)
}
