// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `sigmoid`, `tanh` and `silu` in float64, each value the float nearest its
//! exact one.
//!
//! Each is a quotient in `u = e^-|x|`, or in `e^-2|x|` for `tanh`: taken from
//! pairs of floats -- the exponential and `expm1` within about 2^-100 of
//! themselves -- and settled by a bound on them, and where the bound does
//! not say which float is nearest, from `u` to as many limbs as it takes,
//! the quotient exact at both ends of what `u` may lack. Through the
//! platform's `tanh` and a float64 formula, one `tanh` in four was an ulp from
//! the nearest float, and four `sigmoid`s and `silu`s in ten one or two.

use std::mem::MaybeUninit;

use super::wide::{exp_wide, quotient, settled};
use super::{Output, two_sum};
use crate::ops::arithmetic::extended::{Pair, exp_pair, expm1};

/// An activation [`activation_values`] takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Activation {
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// `(1 - e^-2x) / (1 + e^-2x)`.
    Tanh,
    /// `x / (1 + e^-x)`.
    Silu,
}

/// `kind` of each value, the float64 nearest it, across the pool.
pub(crate) fn activation_values(input: &[f64], kind: Activation) -> Vec<f64> {
    let fill = |out: &mut [MaybeUninit<f64>]| {
        crate::ops::map::par_out_chunks(out, 1 << 11, &|start, part| {
            let input = &input[start..start + part.len()];
            #[cfg(target_arch = "x86_64")]
            if super::fused() {
                // SAFETY: avx2 and fma were detected on this CPU.
                return unsafe { fill_fma(input, part, kind) };
            }
            fill::<{ cfg!(target_arch = "aarch64") }>(input, part, kind)
        });
    };
    // SAFETY: the chunks cover the output, and each element is written.
    unsafe { crate::ops::map::build_vec(input.len(), fill) }
}

/// [`fill`] compiled with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn fill_fma(input: &[f64], out: &mut [MaybeUninit<f64>], kind: Activation) {
    fill::<true>(input, out, kind)
}

/// Each value of `input` into `out`: from its pair where the bound settles
/// it, and in whole numbers where it does not.
#[inline(always)]
fn fill<const FMA: bool>(input: &[f64], out: &mut [MaybeUninit<f64>], kind: Activation) {
    for (slot, &x) in out.iter_mut().zip(input) {
        let settled = match kind {
            Activation::Sigmoid => sigmoid_pair::<FMA>(x),
            Activation::Tanh => tanh_pair::<FMA>(x),
            Activation::Silu => silu_pair::<FMA>(x),
        };
        slot.write(settled.unwrap_or_else(|| exact(x, kind)));
    }
}

/// The value nearest `p`, where everything within a relative `share` of it,
/// and 2^-1068 more for the parts the subnormals round, rounds alike.
#[inline(always)]
fn settle(p: Pair, share: f64) -> Option<f64> {
    let (value, rest) = two_sum(p.0, p.1);
    <f64 as Output>::settle(value, rest, value.abs() * share + 2f64.powi(-1068))
}

/// `σ(x)` as a pair, `(x < 0 ? u : 1) / (1 + u)` for `u = e^-|x|`, settled;
/// past 37.5 one -- `1 - σ` is below `u`, below 2^-54 -- and below -746 zero,
/// `σ` below `u`, below 2^-1076. A NaN is itself.
#[inline(always)]
fn sigmoid_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x >= 37.5 {
        return Some(1.0);
    }
    if x <= -746.0 {
        return Some(0.0);
    }
    if x <= -708.0 {
        return None;
    }
    let u = exp_pair::<FMA>(Pair(-x.abs(), 0.0));
    let top = if x < 0.0 { u } else { Pair(1.0, 0.0) };
    settle(top.div::<FMA>(Pair(1.0, 0.0).add(u)), 2f64.powi(-96))
}

/// `tanh(x)` as a pair, `-w / (2 + w)` for `w = expm1(-2|x|)` with the sign
/// of `x`, settled; below 2^-27 in size `x` itself, `x^3 / 3` below a
/// quarter of its ulp, and past 19.5 one, `1 - tanh` below `2 e^-2|x|`,
/// below 2^-55. A NaN and a zero are themselves.
#[inline(always)]
fn tanh_pair<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m < 2f64.powi(-27) {
        return Some(x);
    }
    if m >= 19.5 {
        return Some(1f64.copysign(x));
    }
    let w = expm1::<FMA>(Pair(-2.0 * m, 0.0));
    let t = w.neg().div::<FMA>(Pair(2.0, 0.0).add(w));
    settle(t, 2f64.powi(-94)).map(|value| value.copysign(x))
}

/// `silu(x)` as a pair, `x σ(x)`, settled; past 39 `x` itself, its `σ`
/// within 2^-56 of one, and below -760 a negative zero, `|x| e^x` below
/// 2^-1076, as at `-inf`, its limit. A NaN and a zero are themselves.
#[inline(always)]
fn silu_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x == 0.0 || x >= 39.0 {
        return Some(x);
    }
    if x <= -760.0 {
        return Some(-0.0);
    }
    if x <= -700.0 {
        return None;
    }
    let u = exp_pair::<FMA>(Pair(-x.abs(), 0.0));
    let top = if x < 0.0 { u } else { Pair(1.0, 0.0) };
    let sigma = top.div::<FMA>(Pair(1.0, 0.0).add(u));
    settle(sigma.mul::<FMA>(Pair(x, 0.0)), 2f64.powi(-95))
}

/// `kind` of `x` in whole numbers: `u = e^-|x|`, or `e^-2|x|` for `tanh`, to
/// as many limbs as it takes, and the quotient exact at both ends of what it
/// may lack -- each moves one way with `u`, so the exact value lies between
/// them. `x` is finite and not zero.
#[cold]
#[inline(never)]
fn exact(x: f64, kind: Activation) -> f64 {
    let m = x.abs();
    let one = ([1.0, 1.0, 1.0, 1.0], 0);
    let times = |parts: &[(f64, i32)], factor: f64| -> Vec<([f64; 4], i32)> {
        (parts.iter())
            .map(|&(part, power)| ([part, factor, 1.0, 1.0], power))
            .collect()
    };
    let over_one_plus = |numerator: Vec<([f64; 4], i32)>, parts: &[(f64, i32)]| -> f64 {
        let mut divisor = times(parts, 1.0);
        divisor.push(one);
        quotient(&numerator, &divisor, 1.0)
    };
    match kind {
        Activation::Sigmoid => settled(
            |l| exp_wide((m, 0.0), l),
            |parts| {
                let numerator = if x < 0.0 {
                    times(parts, 1.0)
                } else {
                    vec![one]
                };
                over_one_plus(numerator, parts)
            },
        ),
        Activation::Tanh => settled(
            |l| exp_wide((2.0 * m, 0.0), l),
            |parts| {
                let mut numerator = times(parts, -1.0);
                numerator.push(one);
                over_one_plus(numerator, parts).copysign(x)
            },
        ),
        Activation::Silu => settled(
            |l| exp_wide((m, 0.0), l),
            |parts| {
                let numerator = if x < 0.0 {
                    times(parts, x)
                } else {
                    vec![([x, 1.0, 1.0, 1.0], 0)]
                };
                over_one_plus(numerator, parts)
            },
        ),
    }
}
