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

use super::activation::{pair_of, reciprocal};
use super::divergence::{Put, Quotient, ln_pair, rounding, settled_ratio_or, whole};
use super::wide::{Wide, inverse_sqrt_wide};
use super::{Output, Term, Total, two_sum};
use crate::ops::arithmetic::extended::{Pair, expm1};
use std::cell::OnceCell;
use std::cmp::Ordering;

/// Limbs enough to hold every number here exactly.
const ALL: usize = 1 << 40;

/// The most bits the scales' exact denominators may have for a step to be
/// compared exactly: some 2^16.
const DIGITS: f64 = 65536.0;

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
}

/// `β^t` to `l` limbs by squaring, within some `2 log2(t) 2^-(64 l - 64)` of
/// itself, and exactly where they hold all of its digits.
fn power_of(beta: f64, step: f64, l: usize) -> Wide {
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
            Scale::Rectified(..) => pair_of(&self.wide(2), false),
        }
    }

    /// The scale's denominator to `l` limbs -- one, `1 - β^t` with `β^t` by
    /// squaring, or `1 + k d` -- exactly where they hold all of its digits.
    fn below(self, l: usize) -> Wide {
        match self {
            Scale::One | Scale::Bias(0.0, _) => Wide::of(1.0),
            Scale::Bias(beta, step) => Wide::of(1.0).plus(&power_of(beta, step, l), true, l),
            Scale::Decay(steps, rate) => {
                Wide::of(1.0).plus(&Wide::of(steps).times(&Wide::of(rate), l), false, l)
            }
            // The rectified rate's whole part; its root is apart, as
            // `rectifier` gives it.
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
/// RAdam's rectified rate, `1 - β1^t` -- and that rate's root `sqrt(U / V)`
/// as `U` and `V`.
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
}
