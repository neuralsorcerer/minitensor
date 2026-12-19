// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Adam's parameter step, rounded once.
//!
//! An Adam step moves a parameter by `lr c1 m / (sqrt(c2 v) + ε)`, its bias
//! corrections `c = 1 / (1 - β^t)`, and AdamW takes `lr λ p` off it first.
//! Written out in the parameter's dtype -- the coefficients first of all, a
//! float32 parameter taking `lr`, the betas and `ε` at float32 -- every
//! operation rounded, and the decay and the step rounded the parameter twice.
//! Here the step is a pair of floats from the stored moments and the bias
//! corrections pairs from `expm1(t log β)`, which keeps the digits of a
//! `β^t` near one, and the new parameter `p - lr λ p - step` is settled by a
//! bound; where the bound cannot say, it is taken in whole numbers.

use super::activation::inverse_wide;
use super::divergence::{Put, Quotient, ln_pair, rounding, settled_total};
use super::wide::{Wide, inverse_sqrt_wide};
use super::{Output, two_sum};
use crate::ops::arithmetic::extended::{Pair, expm1};

/// What an Adam step takes beside each element's values: the learning rate,
/// `ε`, the decoupled weight decay -- zero where there is none -- and the
/// bias corrections `1 / (1 - β1^t)` and `1 / (1 - β2^t)` as pairs within
/// 2^-96 of themselves, with the betas and the step they are taken from.
#[derive(Clone, Copy)]
pub(crate) struct AdamStep {
    lr: f64,
    eps: f64,
    decay: f64,
    first: Pair,
    second: Pair,
    betas: (f64, f64),
    step: f64,
}

impl AdamStep {
    /// The step `step`, at least one, of an Adam with these coefficients.
    pub(crate) fn new(
        (lr, eps, decay): (f64, f64, f64),
        (beta1, beta2): (f64, f64),
        step: u64,
    ) -> Self {
        let step = step as f64;
        Self {
            lr,
            eps,
            decay,
            first: correction(beta1, step),
            second: correction(beta2, step),
            betas: (beta1, beta2),
            step,
        }
    }
}

/// Whether the pair arithmetic runs with fused multiply-adds.
fn fused() -> bool {
    !cfg!(target_arch = "x86_64") || super::fused()
}

/// `1 / (1 - β^t)` as a pair within 2^-96 of it for a `β` from zero to below
/// one and a step `t` of at least one: `1 - β^t = -expm1(t log β)`, which
/// keeps its digits where `β^t` is near one, and one past `t log β = -700`,
/// where `β^t` lies below 2^-1000.
fn correction(beta: f64, step: f64) -> Pair {
    if beta == 0.0 {
        return Pair(1.0, 0.0);
    }
    let fma = fused();
    let t = ln_pair(Pair(beta, 0.0), fma).mul::<false>(Pair(step, 0.0));
    let less = if t.0 < -700.0 {
        Pair(1.0, 0.0)
    } else if fma {
        expm1::<true>(t).neg()
    } else {
        expm1::<false>(t).neg()
    };
    Pair(1.0, 0.0).div::<false>(less)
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

/// The new parameter `p - lr λ p - lr c1 m / (sqrt(c2 v) + ε)` for a
/// parameter `p` and its new moments `m` and `v` as stored -- for AMSGrad the
/// largest `v` -- the value of `T` nearest it: for float32 from plain float64
/// first, then pairs, and in whole numbers where neither settles it. Where a
/// value is not finite, the step divides by zero, a moment or `ε` is below
/// zero, or a beta lies outside `[0, 1)`, the plain float64 formula's, which
/// carries an infinity or a NaN as IEEE arithmetic does.
#[inline(always)]
pub(crate) fn adam_parameter<T: Output>(p: f64, m: f64, v: f64, step: &AdamStep) -> T {
    let AdamStep {
        lr,
        eps,
        decay,
        first,
        second,
        ..
    } = *step;
    let below = (second.0 * v).sqrt() + eps;
    let quick = lr * first.0 * m / below;
    let plain = p - lr * decay * p - quick;
    let (beta1, beta2) = step.betas;
    let usual = [beta1, beta2].iter().all(|b| (0.0..1.0).contains(b)) && step.step >= 1.0;
    let finite = p.is_finite() && m.is_finite() && v.is_finite();
    if !(finite && usual) || below == 0.0 || v < 0.0 || eps < 0.0 {
        return T::narrow(plain);
    }
    if T::PLAIN {
        // The step within some eight roundings, and the decay's and the
        // sum's own.
        let bound = (quick.abs() + (lr * decay * p).abs() + plain.abs()) * 2f64.powi(-49);
        if let Some(value) = T::settle(plain, 0.0, bound) {
            return value;
        }
    }
    paired::<T>(p, (m, v), step)
}

/// [`adam_parameter`] where plain float64 does not settle it: pairs, and the
/// whole numbers where they do not either. Out of line, so that the plain
/// path a float32 parameter nearly always takes stays small.
#[inline(never)]
fn paired<T: Output>(p: f64, (m, v): (f64, f64), step: &AdamStep) -> T {
    let AdamStep {
        lr,
        eps,
        decay,
        first,
        second,
        ..
    } = *step;
    let usable = [p, m, v, lr, eps, decay].iter().all(|&x| ordinary(x));
    if usable {
        let scaled = Pair(v, 0.0).mul::<false>(second);
        let below = if v == 0.0 {
            Pair(eps, 0.0)
        } else {
            root(scaled).add(Pair(eps, 0.0))
        };
        let quick = Pair(m, 0.0)
            .mul::<false>(first)
            .mul::<false>(Pair(lr, 0.0))
            .div::<false>(below);
        let shrink = Pair(lr, 0.0)
            .mul::<false>(Pair(decay, 0.0))
            .mul::<false>(Pair(p, 0.0));
        let total = Pair(p, 0.0).add(shrink.neg()).add(quick.neg());
        let (value, rest) = two_sum(total.0, total.1);
        // The step within its corrections' 2^-96 and some ten products' and
        // quotients' 2^-104; the decay and the sum within 2^-104 more.
        let bound = quick.0.abs() * 2f64.powi(-94)
            + shrink.0.abs() * 2f64.powi(-103)
            + value.abs() * 2f64.powi(-104);
        if ordinary(quick.0)
            && ordinary(value)
            && let Some(settled) = T::settle(value, rest, bound)
        {
            return settled;
        }
    }
    T::narrow(exact_parameter(p, (m, v), step, rounding::<T>()))
}

/// `1 / (1 - β^t)` to `l` limbs, `β^t` by squaring: its errors, some
/// `2 log2(t) 2^-(64 l - 1)`, magnified by under `1 / (1 - β)` in the
/// difference, which the two limbs past each level's leave far below it.
fn wide_correction(beta: f64, step: f64, l: usize) -> Wide {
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
    let less = Wide::of(1.0).plus(&power, true, l);
    let estimate = -1.0 / (step * beta.ln()).exp_m1();
    inverse_wide(&less, estimate, l)
}

/// [`adam_parameter`] in whole numbers, rounded by `round`: `p - lr λ p`
/// exactly, less the step `|lr| c1 |m| / (sqrt(c2 v) + ε)` with `lr m`'s
/// sign, to two limbs past each level's.
#[cold]
#[inline(never)]
fn exact_parameter(p: f64, (m, v): (f64, f64), step: &AdamStep, round: Quotient) -> f64 {
    let AdamStep {
        lr,
        eps,
        decay,
        betas: (beta1, beta2),
        step: t,
        ..
    } = *step;
    let exact = [([p, 1.0, 1.0, 1.0], 0), ([-lr, decay, p, 1.0], 0)];
    let wides = |l: usize, _: i32, put: &mut Put<'_>| {
        if m == 0.0 || lr == 0.0 {
            return;
        }
        let l = l + 2;
        let c1 = if beta1 == 0.0 {
            Wide::of(1.0)
        } else {
            wide_correction(beta1, t, l)
        };
        let root = if v == 0.0 {
            Wide::of(0.0)
        } else {
            let c2 = if beta2 == 0.0 {
                Wide::of(1.0)
            } else {
                wide_correction(beta2, t, l)
            };
            let x = Wide::of(v).times(&c2, l);
            let estimate = 1.0 / (step.second.0 * v).sqrt();
            x.times(&inverse_sqrt_wide(&x, estimate, l), l)
        };
        let below = root.plus(&Wide::of(eps), false, l);
        let estimate = 1.0 / ((step.second.0 * v).sqrt() + eps);
        let size = Wide::of(m.abs())
            .times(&Wide::of(lr.abs()), l)
            .times(&c1, l)
            .times(&inverse_wide(&below, estimate, l), l);
        put(&size, &[(-(m.signum() * lr.signum()), 0)], &[(1.0, 0)]);
    };
    settled_total(&exact, (&[], &[]), &wides, 1.0, round)
}
