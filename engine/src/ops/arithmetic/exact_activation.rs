// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The float64 activations, each value the float nearest its exact one.
//!
//! Each is a function of `u = e^-|x|`, or of `e^-2|x|` for `tanh`: taken from
//! pairs of floats -- the exponential, `expm1` and `log1p` within about
//! 2^-100 of themselves -- and settled by a bound on them, and where the
//! bound does not say which float is nearest, from `u` to as many limbs as it
//! takes. Through the platform's `tanh` and float64 formulas, one `tanh` in
//! four was an ulp from the nearest float, four `sigmoid`s and `silu`s in ten
//! one or two, a third of `mish`'s up to three and half of `selu`'s up to
//! two, and `tanhshrink` up to eleven.

use std::mem::MaybeUninit;

use super::divergence::{Put, settled_total};
use super::wide::{Wide, exp_neg, exp_wide, log1p_wide, quotient, settled};
use super::{Output, Total, two_sum};
use crate::ops::arithmetic::extended::{Pair, error_of, exp_pair, expm1, ln_1p_pair};

/// An activation [`activation_values`] takes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Activation {
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// `(1 - e^-2x) / (1 + e^-2x)`.
    Tanh,
    /// `x / (1 + e^-x)`.
    Silu,
    /// `log(1 + e^(beta x)) / beta`, and `x` itself where `beta x`, rounded,
    /// passes `threshold`.
    Softplus { beta: f64, threshold: f64 },
    /// `-log(1 + e^-x)`.
    LogSigmoid,
    /// `scale x` above zero, and `scale alpha (e^x - 1)` at and below it, the
    /// constants each a pair of floats, the second part zero for a float.
    Elu { alpha: Pair, scale: Pair },
    /// `x tanh(log(1 + e^x))`.
    Mish,
    /// `x - tanh(x)`.
    Tanhshrink,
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
            Activation::Softplus { beta, threshold } => softplus_pair::<FMA>(x, beta, threshold),
            Activation::LogSigmoid => log_sigmoid_pair::<FMA>(x),
            Activation::Elu { alpha, scale } => elu_pair::<FMA>(x, alpha, scale),
            Activation::Mish => mish_pair::<FMA>(x),
            Activation::Tanhshrink => tanhshrink_pair::<FMA>(x),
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

/// `e^-|x|` as a pair, for `|x|` at most 708.
#[inline(always)]
fn decay<const FMA: bool>(x: f64) -> Pair {
    exp_pair::<FMA>(Pair(-x.abs(), 0.0))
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
    let u = decay::<FMA>(x);
    let top = if x < 0.0 { u } else { Pair(1.0, 0.0) };
    settle(top.div::<FMA>(Pair(1.0, 0.0).add(u)), 2f64.powi(-96))
}

/// `tanh(|x|)` as a pair, `-w / (2 + w)` for `w = expm1(-2|x|)`, for `|x|`
/// up to 354.
#[inline(always)]
fn tanh_of<const FMA: bool>(m: f64) -> Pair {
    let w = expm1::<FMA>(Pair(-2.0 * m, 0.0));
    w.neg().div::<FMA>(Pair(2.0, 0.0).add(w))
}

/// `tanh(x)` as a pair with the sign of `x`, settled; below 2^-27 in size `x`
/// itself, `x^3 / 3` below half the gap to the float under it, and past
/// 19.5 one, `1 - tanh` below `2 e^-2|x|`, below 2^-55. A NaN and a zero are
/// themselves.
#[inline(always)]
fn tanh_pair<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() || m < 2f64.powi(-27) {
        return Some(x);
    }
    if m >= 19.5 {
        return Some(1f64.copysign(x));
    }
    settle(tanh_of::<FMA>(m), 2f64.powi(-94)).map(|value| value.copysign(x))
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
    let u = decay::<FMA>(x);
    let top = if x < 0.0 { u } else { Pair(1.0, 0.0) };
    let sigma = top.div::<FMA>(Pair(1.0, 0.0).add(u));
    settle(sigma.mul::<FMA>(Pair(x, 0.0)), 2f64.powi(-95))
}

/// `softplus(x)` as a pair, `(max(s, 0) + log1p(e^-|s|)) / β` for the exact
/// `s = β x`, settled; `x` itself where `s` rounded passes the threshold or
/// 709, the logarithm below 2^-1022 of `s` there, and zero at and below
/// -2980, the value below `2^-4299 / β`. A NaN is itself.
#[inline(always)]
fn softplus_pair<const FMA: bool>(x: f64, beta: f64, threshold: f64) -> Option<f64> {
    let s = beta * x;
    if x.is_nan() || s > threshold || s >= 709.0 {
        return Some(x);
    }
    if s <= -2980.0 {
        return Some(0.0);
    }
    // A product whose error a split would lose, or that underflowed.
    let split = if s == 0.0 {
        x == 0.0
    } else {
        s.abs() > 2f64.powi(-960) && beta < 2f64.powi(990) && x.abs() < 2f64.powi(990)
    };
    if s < -708.0 || !split {
        return None;
    }
    let s = Pair(s, error_of::<FMA>(beta, x, s));
    let above = s.0 > 0.0;
    let tail = ln_1p_pair::<FMA>(exp_pair::<FMA>(if above { s.neg() } else { s }));
    let top = if above { s.add(tail) } else { tail };
    settle(top.div::<FMA>(Pair(beta, 0.0)), 2f64.powi(-92))
}

/// `logsigmoid(x)` as a pair, `min(x, 0) - log1p(e^-|x|)`, settled; `x` itself
/// at and below -709, the logarithm below 2^-1022 of it, and a negative zero
/// past 745.2, the logarithm below 2^-1075. A NaN is itself.
#[inline(always)]
fn log_sigmoid_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x <= -709.0 {
        return Some(x);
    }
    if x > 745.2 {
        return Some(-0.0);
    }
    if x > 708.0 {
        return None;
    }
    let tail = ln_1p_pair::<FMA>(decay::<FMA>(x)).neg();
    let value = if x < 0.0 {
        Pair(x, 0.0).add(tail)
    } else {
        tail
    };
    settle(value, 2f64.powi(-93))
}

/// `elu(x)` as a pair: `scale x` above zero, the leading part's product
/// split exactly and the rest's beside it, and at and below zero
/// `k expm1(x)` for `k = scale alpha`, settled; below -709 `-k` where `k` is a
/// float, `k e^x` below 2^-1022 of it. A NaN is itself, and a zero `k` or
/// `x` the zero of `k expm1(x)`; the whole numbers take `-inf`, `-k` exactly.
#[inline(always)]
fn elu_pair<const FMA: bool>(x: f64, alpha: Pair, scale: Pair) -> Option<f64> {
    if x.is_nan() {
        return Some(x);
    }
    if x > 0.0 {
        let p = scale.0 * x;
        if scale.1 == 0.0 {
            return Some(p);
        }
        let split = p.abs() > 2f64.powi(-960) && p.abs() < 2f64.powi(990);
        if !split {
            return None;
        }
        // The rest's product rounds once, at 2^-53 of itself, below 2^-105 of
        // the whole.
        let value = Pair(p, error_of::<FMA>(scale.0, x, p)).add(Pair(scale.1 * x, 0.0));
        return settle(value, 2f64.powi(-104));
    }
    // A pair is zero where its leading part is, and a `k` too small for its
    // leading parts' product times `expm1`, at most one in size, is below
    // the least subnormal's half.
    let lead = scale.0 * alpha.0;
    if lead == 0.0 || x == 0.0 {
        return Some(lead * x.exp_m1());
    }
    let split = lead.abs() > 2f64.powi(-960) && lead.abs() < 2f64.powi(990);
    if !split || x == f64::NEG_INFINITY {
        return None;
    }
    let k = scale.mul::<FMA>(alpha);
    if x < -709.0 {
        let float = scale.1 == 0.0 && alpha.1 == 0.0 && k.1 == 0.0;
        return float.then_some(-k.0);
    }
    settle(k.mul::<FMA>(expm1::<FMA>(Pair(x, 0.0))), 2f64.powi(-94))
}

/// `mish(x)` as a pair, `x r` for `r = (1 + 2u) / (1 + 2u + 2u^2)` above zero
/// and `(u^2 + 2u) / (u^2 + 2u + 2)` below it, `u = e^-|x|`, settled; `x`
/// itself from 20, `1 - r` below `2u^2`, below 2^-56, and a negative zero
/// below -760, `|x| u` below 2^-1076, as at `-inf`, its limit. A NaN and a
/// zero are themselves.
#[inline(always)]
fn mish_pair<const FMA: bool>(x: f64) -> Option<f64> {
    if x.is_nan() || x == 0.0 || x >= 20.0 {
        return Some(x);
    }
    if x <= -760.0 {
        return Some(-0.0);
    }
    if x <= -700.0 {
        return None;
    }
    let u = decay::<FMA>(x);
    let twice = Pair(2.0 * u.0, 2.0 * u.1);
    let r = if x > 0.0 {
        let top = Pair(1.0, 0.0).add(twice);
        top.div::<FMA>(top.add(twice.mul::<FMA>(u)))
    } else {
        let top = u.mul::<FMA>(u).add(twice);
        top.div::<FMA>(top.add(Pair(2.0, 0.0)))
    };
    settle(r.mul::<FMA>(Pair(x, 0.0)), 2f64.powi(-93))
}

/// `1/3`, `2/15` and `17/315` as pairs: `x - tanh(x)`'s series in `x^2`,
/// over `x^3`, to the third term.
const THIRD: Pair = Pair(0.333_333_333_333_333_3, 1.850_371_707_708_594e-17);
const TWO_FIFTEENTHS: Pair = Pair(0.133_333_333_333_333_33, 1.850_371_707_708_594_2e-18);
const SEVENTEEN_315THS: Pair = Pair(0.053_968_253_968_253_97, -2.555_275_215_407_106_5e-18);

/// `tanhshrink(x)` as a pair with the sign of `x`, settled: below 2^-20 in
/// size its series `|x|^3/3 - 2|x|^5/15 + 17|x|^7/315`, the next term below
/// 2^-120 of it, and otherwise `|x| - tanh|x|`, which loses some forty bits
/// at 2^-20 to the cancellation and fewer past it. Below 2^-359 a zero of
/// `x`'s sign, the value below 2^-1076; from 19.5 `|x| - 1` while that is a
/// float, `tanh` within 2^-55 of one, and `|x|` past 2^53, whose `|x| - 1`
/// lies at or past the halfway point below it. A NaN is itself.
#[inline(always)]
fn tanhshrink_pair<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m.is_nan() {
        return Some(x);
    }
    if m < 2f64.powi(-359) {
        return Some(0f64.copysign(x));
    }
    if m >= 19.5 {
        let value = if m <= 2f64.powi(53) { m - 1.0 } else { m };
        return Some(value.copysign(x));
    }
    let (value, bound) = if m < 2f64.powi(-20) {
        let square = Pair(m * m, error_of::<FMA>(m, m, m * m));
        let cube = square.mul::<FMA>(Pair(m, 0.0));
        let inner = SEVENTEEN_315THS
            .mul::<FMA>(square)
            .neg()
            .add(TWO_FIFTEENTHS);
        let series = inner.mul::<FMA>(square).neg().add(THIRD);
        let value = series.mul::<FMA>(cube);
        (value, value.0.abs() * 2f64.powi(-96))
    } else {
        // `tanh`'s pair is within 2^-97 of it, below `|x|`.
        (
            Pair(m, 0.0).add(tanh_of::<FMA>(m).neg()),
            m * 2f64.powi(-96),
        )
    };
    let (value, rest) = two_sum(value.0, value.1);
    <f64 as Output>::settle(value, rest, bound + 2f64.powi(-1068)).map(|value| value.copysign(x))
}

/// What a value is at a number's parts, `(part, power)` each: here `u`'s, at
/// one end or the other of what it may lack.
type Ends<'a> = dyn Fn(&[(f64, i32)]) -> f64 + 'a;

/// `([part, factor, 1, 1], power)` for each part of a number's ends.
fn times(parts: &[(f64, i32)], factor: f64) -> Vec<([f64; 4], i32)> {
    (parts.iter())
        .map(|&(part, power)| ([part, factor, 1.0, 1.0], power))
        .collect()
}

/// `factor u^2` for the parts of `u`, each product of two parts exact.
fn squared(parts: &[(f64, i32)], factor: f64) -> Vec<([f64; 4], i32)> {
    let mut terms = Vec::with_capacity(parts.len() * parts.len());
    for &(a, p) in parts {
        for &(b, q) in parts {
            terms.push(([a, b, factor, 1.0], p + q));
        }
    }
    terms
}

/// `kind` of `x` in whole numbers. Each but `softplus` and `logsigmoid` is a
/// quotient that moves one way with `u = e^-|x|`, or `e^-2|x|` for `tanh` and
/// `tanhshrink`, and is taken exactly at both ends of what `u` to as many
/// limbs as it takes may lack, the exact value lying between them; those two
/// add `log1p(u)` to an exact part, at both ends of what it may lack. Past
/// 2980, where `u` is below 2^-4299, 2^-4300 stands in for it, which moves
/// the value the same way. `x` is not zero, and finite but for `elu`'s.
#[cold]
#[inline(never)]
fn exact(x: f64, kind: Activation) -> f64 {
    let m = x.abs();
    let one = ([1.0, 1.0, 1.0, 1.0], 0);
    let over = |numerator: &[([f64; 4], i32)], divisor: &[([f64; 4], i32)]| -> f64 {
        quotient(numerator, divisor, 1.0)
    };
    let over_one_plus = |numerator: Vec<([f64; 4], i32)>, parts: &[(f64, i32)]| -> f64 {
        let mut divisor = times(parts, 1.0);
        divisor.push(one);
        over(&numerator, &divisor)
    };
    let of_u = |y: f64, at: &Ends<'_>| -> f64 {
        if y > 2980.0 {
            return at(&[(1.0, -4300)]);
        }
        settled(|l| exp_wide((y, 0.0), l), at)
    };
    match kind {
        Activation::Sigmoid => of_u(m, &|parts| {
            let numerator = if x < 0.0 {
                times(parts, 1.0)
            } else {
                vec![one]
            };
            over_one_plus(numerator, parts)
        }),
        Activation::Tanh => of_u(2.0 * m, &|parts| {
            let mut numerator = times(parts, -1.0);
            numerator.push(one);
            over_one_plus(numerator, parts).copysign(x)
        }),
        Activation::Silu => of_u(m, &|parts| {
            let numerator = if x < 0.0 {
                times(parts, x)
            } else {
                vec![([x, 1.0, 1.0, 1.0], 0)]
            };
            over_one_plus(numerator, parts)
        }),
        Activation::Softplus { beta, .. } => {
            // `max(s, 0) + log1p(e^-|s|)` over `β`, `s = β x` exactly.
            let s = beta * x;
            let rising = if s > 0.0 {
                vec![([beta, x, 1.0, 1.0], 0)]
            } else {
                Vec::new()
            };
            let y = Wide::of(beta.abs()).times(&Wide::of(m), 3);
            let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
                let tail = log1p_wide(&exp_neg(&y, s.abs(), l), l);
                put(&tail, &[(1.0, 0)], &[(1.0, 0)]);
            };
            settled_total(&rising, (&[], &[]), &wides, beta, |n, d| {
                n.quotient::<f64>(d)
            })
        }
        Activation::LogSigmoid => {
            let falling = if x < 0.0 {
                vec![([x, 1.0, 1.0, 1.0], 0)]
            } else {
                Vec::new()
            };
            let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
                put(
                    &log1p_wide(&exp_wide((m, 0.0), l), l),
                    &[(-1.0, 0)],
                    &[(1.0, 0)],
                );
            };
            settled_total(&falling, (&[], &[]), &wides, 1.0, |n, d| {
                n.quotient::<f64>(d)
            })
        }
        Activation::Elu { alpha, scale } => {
            if x > 0.0 {
                let terms = [([scale.0, x, 1.0, 1.0], 0), ([scale.1, x, 1.0, 1.0], 0)];
                return Total::of_scaled(&terms).rounded::<f64>();
            }
            // `k (u - 1)`, each product of the constants' parts and `u`'s
            // exact, and at `-inf` `-k`.
            let k = [
                (scale.0, alpha.0),
                (scale.0, alpha.1),
                (scale.1, alpha.0),
                (scale.1, alpha.1),
            ];
            let minus_k: Vec<_> = (k.iter()).map(|&(s, a)| ([-s, a, 1.0, 1.0], 0)).collect();
            if x == f64::NEG_INFINITY {
                return Total::of_scaled(&minus_k).rounded::<f64>();
            }
            of_u(m, &|parts| {
                let mut terms = minus_k.clone();
                for &(s, a) in &k {
                    terms.extend(
                        parts
                            .iter()
                            .map(|&(part, power)| ([s, a, part, 1.0], power)),
                    );
                }
                Total::of_scaled(&terms).rounded::<f64>()
            })
        }
        Activation::Mish => of_u(m, &|parts| {
            let (numerator, divisor) = if x > 0.0 {
                // `x (1 + 2u) / (1 + 2u + 2u^2)`
                let mut numerator = times(parts, 2.0 * x);
                numerator.push(([x, 1.0, 1.0, 1.0], 0));
                let mut divisor = times(parts, 2.0);
                divisor.extend(squared(parts, 2.0));
                divisor.push(one);
                (numerator, divisor)
            } else {
                // `x (u^2 + 2u) / (u^2 + 2u + 2)`
                let mut numerator = squared(parts, x);
                numerator.extend(times(parts, 2.0 * x));
                let mut divisor = squared(parts, 1.0);
                divisor.extend(times(parts, 2.0));
                divisor.push(([2.0, 1.0, 1.0, 1.0], 0));
                (numerator, divisor)
            };
            over(&numerator, &divisor)
        }),
        Activation::Tanhshrink => of_u(2.0 * m, &|parts| {
            // `(|x| - 1 + v (|x| + 1)) / (1 + v)`, rising with `v`.
            let mut numerator = times(parts, m);
            numerator.extend(times(parts, 1.0));
            numerator.push(([m, 1.0, 1.0, 1.0], 0));
            numerator.push(([-1.0, 1.0, 1.0, 1.0], 0));
            over_one_plus(numerator, parts).copysign(x)
        }),
    }
}
