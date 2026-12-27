// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Vectorized float32 kernels for `tanh`, `erf`, `erfc`, `expm1`, `sinh`,
//! `cosh`, `log`, `log1p`, `softplus`, `sigmoid`, `silu`, `sin`, `cos`, `tan`,
//! both GELU variants, and the GELU and SiLU gradients.
//!
//! These were the slowest things in the elementwise surface, all for the same
//! reason: a `libm` call per element, which no amount of rayon parallelism can
//! vectorize away. `tanh` measured 11.8x slower than a hand-vectorized SIMD
//! `tanh` at a million float32 elements and 31x at 4096, *after* spreading over four
//! cores; `erf` -- and so the exact GELU that every transformer uses -- ran at
//! 25 ns per element.
//!
//! The fix is to write each routine so that LLVM can vectorize it, then compile
//! it several times over -- once per instruction set -- and pick at runtime.
//! That requires the whole loop to live inside the multiversioned function, so
//! the entry points here take a block rather than an element (see
//! `ops::map::unary_map_blocks_threshold`, and its two-input sibling
//! `binary_map_blocks_threshold` for the gradients). They all share one
//! `select`, one argument reduction, and one set of dispatch machinery.
//!
//! Three details are what make them fast rather than merely correct:
//!
//! * **Rounding without `roundpd`.** `f64::round` is round-half-away-from-zero,
//!   which x86 cannot do in one instruction, so LLVM scalarizes the loop around
//!   it. Adding `MAGIC` instead forces the mantissa to hold the rounded
//!   integer, and the same bits then build `2^n` by a shift -- no float/int
//!   conversion either, which would otherwise scalarize again on Rust's
//!   saturating cast.
//! * **FMA, explicitly.** Rust never contracts `a*b + c` into an FMA on its
//!   own. The polynomials are written with `f64::mul_add` on paths where the
//!   hardware has it, and with plain arithmetic where it does not (a software
//!   `fma()` call would be far slower than the multiply and add it replaces).
//! * **Estrin, not Horner.** Horner's 10-deep dependency chain cost more in
//!   latency than the entire rest of the `tanh` kernel -- switching to a
//!   balanced tree took its portable path from 9.5 to 6.9 ns/element on its
//!   own. Every polynomial here is evaluated that way.
//!
//! # tanh
//!
//! `tanh(x) = u / (u + 2)` where `u = expm1(2x)`, in float64, rounded once.
//! Writing it through `expm1` rather than the more obvious `1 - 2/(exp(2x)+1)`
//! is what makes it accurate near zero: the latter cancels catastrophically as
//! `x -> 0`, while `u/(u+2)` has `u ~ 2x` over a denominator near 2 and stays
//! well conditioned.
//!
//! `expm1(t)` uses the textbook reduction `t = n*ln2 + r`, `|r| <= ln2/2`,
//! recombined as
//!
//! ```text
//!     expm1(t) = 2^n * p + (2^n - 1),   p = exp(r) - 1
//! ```
//!
//! which is the same expression for every `n` and cancels for none of them: at
//! `n = 0` it collapses to `p`, and for `n != 0` the `2^n - 1` term is bounded
//! away from zero exactly where `p` is small.
//!
//! # expm1, sinh, cosh
//!
//! That recombination *is* `expm1`, so once `tanh` had it these were nearly
//! free -- [`expm1_reduced`] is shared by all four:
//!
//! ```text
//!     tanh(x) = u/(u + 2),              u = expm1(2x)
//!     expm1   = u
//!     sinh(x) = u(u + 2) / (2(u + 1)),  u = expm1(|x|)
//!     cosh(x) = (e + 1/e) / 2,          e = u + 1
//! ```
//!
//! `sinh` and `cosh` evaluate at `|x|` on purpose. The same `sinh` expression
//! at negative `x` divides by `u + 1`, which is `exp(x)` and has underflowed to
//! zero -- `sinh(-100)` would come back as -inf. On `|x|` the denominator never
//! drops below 1, and oddness restores the sign afterwards.
//!
//! # log, log1p, softplus
//!
//! The other half of the module, on its own reduction: `u = 2^k * m` with `m`
//! in `[0.6875, 1.375)`, then
//!
//! ```text
//!     log(u) = k*ln2 + 2*atanh(s),   s = (m - 1)/(m + 1),  s^2 <= 0.0343
//! ```
//!
//! `atanh` rather than a series in `m - 1` because only odd powers appear and
//! `s` is four times smaller, which is the difference between a degree-9
//! polynomial and about forty terms.
//!
//! The decomposition is branchless, and that matters more than it looks.
//! Folding `[sqrt2, 2)` down to keep `s` small is naturally a comparison, but
//! biasing the bits by `0x3fe6...` first makes the exponent field of the
//! difference *be* `k`, with no comparison at all. Written the obvious way the
//! branch mispredicted about half the time and cost more than the rest of the
//! kernel.
//!
//! [`log_core`] takes a correction term `c` and returns `log(u) + c/u`, which
//! is what makes `log1p` accurate rather than merely correct-looking. `1 + x`
//! rounds, and for small `x` it rounds away most of `x`: at `x = 1e-10` a naive
//! `log(1 + x)` keeps six digits. Passing `c = x - ((1 + x) - 1)` -- exact, by
//! Sterbenz -- restores them. `log` itself passes no correction, and the
//! division compiles out entirely.
//!
//! `softplus` is `log1p(exp(beta*x))/beta`, and goes through `exp` rather than
//! `expm1` for the same class of reason: `log(2 + expm1(v))` is algebraically
//! equal and numerically useless, because for very negative `v` it forms
//! `2 + (-1 + tiny)` and rounds the tiny part away, leaving the tail 0.2%
//! wrong.
//!
//! # sigmoid, silu
//!
//! `sigmoid(x) = e/(e + 1)` with `e = exp(x)`, and `silu(x) = x * sigmoid(x)`.
//!
//! The scalar forms these replace were `1/(1 + exp(-x))`, which overflows:
//! below about `x = -89`, `exp(-x)` is infinite in float32 and the result
//! collapses to exactly zero while the true value is still representable.
//! `silu(-100)` returned -0 against -3.72e-42, and the softplus gradient --
//! which *is* sigmoid -- returned 0 at `x = -95` against 5.52e-42. `e/(e + 1)`
//! never forms that reciprocal.
//!
//! [`logistic_parts`] returns `1 - sigmoid(x)` alongside, as `1/(e + 1)`,
//! because the derivatives want it and forming it by subtraction throws the
//! tail away: at `x = 40` the true value is 4e-18 and `1 - s` in float64 is
//! exactly 0. The reciprocal is shared, so it is free.
//!
//! # sin, cos, tan
//!
//! A third reduction, and the only one here that cannot cover its whole input
//! range: `x = n*(pi/2) + r` with `|r| <= pi/4`, then `sin(r)/r` and `cos(r)`
//! as polynomials in `r^2` and a quadrant select on `n & 3`. `tan` is the same
//! reduction plus a division, which is why it comes nearly free and is the
//! biggest speedup of the three.
//!
//! `pi/2` is split three ways, each part carrying at most 33 significant bits,
//! so `n * PIO2_k` is exact for every `|n| < 2^20`. That exactness is the whole
//! game: at `x ~ 2^20` the subtraction `x - n*(pi/2)` discards 20 bits, and
//! there has to be something below them or the result is noise.
//!
//! Past `2^20` there is nothing below them, and the honest fix is to stop:
//! [`beyond_reach`] marks those lanes as the halfway check marks its own, and
//! the second pass takes them from the exact value, whose reduction holds for
//! every float. It is a separate pass rather than a branch in the element
//! function because a scalar call inside the main loop would scalarize all of
//! it, for inputs that essentially never occur.
//!
//! One subtlety worth recording: `sin` is *not* sign-preserving, so the
//! `copysign` repair the other kernels use for `-0.0` would be wrong here
//! (`sin(4)` is negative). The cause was `fma(r*t, ps, r)` -- at `r = -0.0`,
//! `ps` is negative, so `-0.0 * ps` is `+0.0` and the sum is `+0.0`. Writing it
//! as `r * (1 + t*ps)` keeps the sign for free, and was the difference between
//! one differing input and none.
//!
//! # erf
//!
//! Two branches over `a = |x|`, selected branchlessly:
//!
//! ```text
//!     a <= 2   erf(a)  = a * (2/sqrt(pi) + t*G(t)),  t = a*a,  G degree 15
//!     a >  2   erfc(a) = exp(-t) * PB(1/a),                    PB degree 14
//! ```
//!
//! [`erf_parts`] returns both without combining them, because which
//! combination is safe depends on the caller -- see below. The split point and
//! both degrees were chosen by measuring the float32 rounding, not from an
//! error bound: 2 with degrees 15 and 14 was the cheapest pair that came out
//! correctly rounded, and the high branch is parameterized in `1/a` because `h`
//! is asymptotically `1/(a*sqrt(pi))`, which a polynomial in `1/a` captures in
//! far fewer terms than one in `a`.
//!
//! # GELU, and the cancellation it needs avoided
//!
//! Both variants are `x` times something that goes to zero as `x -> -inf`, and
//! the obvious spelling of that something destroys it:
//!
//! * `0.5 * x * (1 + erf(x/sqrt 2))`. For `x = -6.5`, `1 + erf` is 7.6e-11
//!   reconstructed from a float64 within an ulp of -1, so it keeps about five
//!   digits -- 24 ulp of error once `x` scales it back up. But `1 + erf(v)` is
//!   `erfc(-v)`, which the high branch of [`erf_parts`] already has in hand
//!   with no subtraction at all.
//! * `0.5 * x * (1 + tanh(v))` has the same problem and the same cure: it is
//!   `x * e/(e+1)` with `e = exp(2v)`, and `e` comes straight out of the
//!   reduction.
//!
//! Neither is a rounding nicety. The scalar float32 path this replaces returned
//! *exactly zero* from about `x = -5.5` down, for both variants.
//!
//! The gradients inherit both the problem and the cure. `Phi(x)` is the same
//! `1 + erf` in disguise, and `sech^2(v) = 1 - tanh(v)^2` collapses the same
//! way -- as `4*s*(1 - s)` with `s = e/(e+1)` it does not. This mattered for
//! float64 too, which is scalar and stayed so: its exact-GELU gradient was 1%
//! wrong at `x = -10` and had no correct digits past that, so both float64
//! spellings were fixed alongside.
//!
//! # Accuracy
//!
//! Each kernel computes in float64 and narrows once. A float32 ulp is `2^29`
//! float64 ulps, so the few float64 ulps the arithmetic is out by vanish in
//! the narrowing -- everywhere but beside a halfway point between two float32
//! values. Where the exact value lies within that error of one, the float64
//! may land on its other side, or on the halfway point itself, and narrowing
//! then rounds the wrong way. Even the float64 *nearest* the exact value does
//! that wherever it is the halfway point: `exp2(-150)` is exactly half the
//! least subnormal, and `silu(x)` is `x / 2` and a vanishing amount more at a
//! subnormal `x`, where `x / 2` is a halfway point whenever `x` is an odd
//! multiple of the least subnormal.
//!
//! So the kernels for `tanh`, `exp`, `exp2`, `expm1`, `sinh`, `cosh`, `log`,
//! `log2`, `log10`, `log1p`, `asinh`, `acosh`, `atanh`, `sin`, `cos`, `tan`,
//! `atan`, `asin`, `acos`, `cbrt`, `sigmoid`, `silu`, `mish`, `elu`, `selu`,
//! `softplus`, `-logsigmoid`, `erf`, `erfc` and both GELUs look at each
//! float64 before narrowing it. One within [`HALFWAY_SLACK`] float64
//! ulps of a float32 halfway point -- for `erfc` and GELU, [`ERFC_SLACK`] --
//! marks its lane, and a block with a marked lane redoes just those lanes
//! through `activation_value_f32`, which rounds the exact value to float32
//! directly. The look is a mask and a compare per lane, and the redo is rare:
//! the slack spans `2^11` of the `2^29` float64 values between two float32
//! ones, so about one input in `2^18`, and the wider one one in `2^13`.
//! `silu` and both GELUs take inputs below `2^-125` straight past the
//! halfway point instead, as `x / 2` moved one float64 ulp toward `+inf`.
//! Each of these kernels is the float32 nearest the exact value on all 2^32
//! inputs, on every dispatch path (AVX-512, AVX2+FMA, portable).
//!
//! Before the check each narrowed its float64 as it came, which rounds twice.
//! A sweep of every input against exact values found `sigmoid` 4 out, `mish`
//! 1 and `log10` 2, where their own float64 arithmetic was an ulp out beside
//! a halfway point, and `silu` millions: every subnormal halfway point. The
//! routines the kernels replaced were further out still:
//! `coshf` misrounds 22,628,918 of the 2^32 inputs (0.527%), `f32::ln`
//! 416,909, `log2f` 313,550, `log10f` 29,787,059 (0.693%, up to two ulp) and
//! `exp2f` 168,364, and `f32::asinh` and `f32::acosh` form `2x` in float32,
//! which is infinity for every `x > f32::MAX/2`, so both answered infinity
//! where the true value is about 88.7.
//!
//! `tanh`'s polynomial degree was picked against an exhaustive sweep: one
//! term shorter still matched everywhere, two terms shorter broke 43 inputs,
//! so degree 12 is the first with a whole term of margin. `asinh` had been the
//! slowest routine in this crate by a wide margin, 8.1ms over a million
//! float32 where the `log` kernel it is now built from costs 0.324, and
//! `atanh` the one float32 function left on a scalar loop.
//!
//! `sin`, `cos` and `tan` are bit-identical to the float64 routine narrowed
//! once on all 2^32 inputs, the fallback pass included -- the handover at
//! 2^20 is not visible in the output.
//!
//! `erf` and `erfc` take the same check. Narrowing its float64 as it came,
//! the fused `erf` was never out against exact values and `erfc` 24 times:
//! below `|x| = 2` it does have to form `1 - erf`, which costs 7.7 bits at
//! `x = 2` and leaves its float64 up to some 8000 ulps out there, hence its
//! wider slack; above 2, where it matters, it reads the `erfc` branch directly
//! and forms no difference at all. The routines they replace misround
//! 127,576,760 (`erff`, 2.97%) and 19,954,784 (`erfcf`, 0.465%). The exact
//! GELU, `x erfc(-x / √2) / 2` from the same `erfc`, narrowed as it came
//! rounded 13 inputs the wrong way, all but one below zero, where its
//! float64 lies up to some 3900 ulps out. The tanh form's float64 lies
//! within 80 ulps of its exact value, its two constants rounded to floats
//! among them, and was never out; it takes the check all the same.
//!
//! These claims are checked exhaustively rather than sampled, by the ignored
//! tests at the bottom of this file; the ordinary tests re-check a spread of
//! ranges, every branch boundary, the known halfway cases and every special
//! value on each run.
//!
//! # Measured
//!
//! Single-threaded, 1M float32 elements, on a 4-core Xeon at 2.8GHz:
//!
//! ```text
//!                        tanh    erf
//!     scalar (previous)  21.4   25.6  ns/elem
//!     portable            6.8   13.4
//!     AVX2 + FMA          4.0    6.2
//!     AVX-512             2.0    3.2
//! ```
//!
//! End to end from Python at a million elements, which is the number that
//! motivated the work:
//!
//! ```text
//!                        before    after
//!     tanh               7090us    606us   11.7x
//!     erf                6708us    848us    7.9x
//!     erfc               5347us    651us    8.2x
//!     expm1              4696us    283us   16.6x
//!     sinh               6091us    410us   14.8x
//!     cosh               2138us    358us    6.0x
//!     gelu (exact)       6471us    953us    6.8x
//!     gelu (tanh)        9340us    655us   14.3x
//!     gelu backward      7937us   2372us    3.3x
//!     log                 895us    438us    2.0x
//!     log1p              4257us    453us    9.4x
//!     softplus           7388us   1031us    7.2x
//!     sigmoid            2541us    640us    4.0x
//!     silu               1888us    687us    2.7x
//!     silu backward      ~2.1ms   ~0.7ms    ~3x
//!     sin                2538us    515us    4.9x
//!     cos                2632us    457us    5.8x
//!     tan                6319us    544us   11.6x
//! ```
//!
//! The backward figure is the whole gradient step, so about 1.3ms of it is
//! autograd graph and allocation overhead that this work does not touch -- the
//! kernel itself went from roughly 6.6ms to 1.1ms. It was the most expensive
//! gradient in the activation set, costing more than the forward pass.
//!
//! `tanh` went from 11.8x slower than a hand-vectorized SIMD `tanh` to ahead
//! of it. At small sizes a gap remains, and it is the accuracy decision
//! showing up as a cost: evaluating in float32 lanes (16 wide under AVX-512)
//! with a shorter polynomial beats these float64 lanes (8 wide).
//!
//! # The portable fallback
//!
//! One honest caveat. On a host with neither AVX-512 nor AVX2+FMA the loops
//! still compile, but to SSE2 without fused multiply-add, and the log kernel
//! measures about 10 ns/element against `f32::ln`'s 4 -- it is latency-bound on
//! a division and a ten-deep polynomial that the vector paths hide across
//! lanes. Every other kernel here is still ahead of what it replaced on that
//! path.
//!
//! It is kept anyway, rather than falling back to the scalar routine, because
//! every kernel in this module returns identical bits on every backend, and a
//! result that depends on which CPU it ran on is worth more than the throughput
//! of a fallback no x86-64 part since 2013 selects.
//!
//! # Not covered
//!
//! Float64 inputs do not come here: their transcendentals are computed in
//! pairs of float64 and settled to the float64 nearest the exact value (see
//! `exact_sum::activation_values`). The lanes here could not do that job, and
//! not for the reason it looks like.
//!
//! It is not the polynomial. Extending `expm1_poly` from `r^12` to `r^14`
//! takes the worst case from 6 ulp to 4 and stops. Give the same
//! `tanh(x) = u/(u+2)`, `u = expm1(2x)` an `expm1` straight from libm --
//! better than any polynomial worth writing here -- and it still reaches 3
//! ulp, 109,151 of 2,000,001 sampled points over 1 ulp. The error is in the
//! form: `u` cancels against `+ 2` for negative `x`, and `2^n * p + (2^n - 1)`
//! cancels again in the recombination. Neither is a polynomial's fault, and
//! folding to `|x|` first -- which removes the first cancellation and takes
//! the over-1-ulp count to 3,641 -- does not move the maximum.
//!
//! What makes that form right *here* is the rounding that follows it. One
//! float32 ulp is `2^29` float64 ulps, so three of the latter vanish in the
//! conversion everywhere but within three of a float32 halfway point, where
//! the check above takes over. That headroom is what these kernels spend, and
//! a float64 output has none to spend.
//!
//! `erfc` needs relative accuracy out where `erf` has saturated: it takes the
//! high branch's `erfc` itself, never `1 - erf`, and that branch's
//! exponential to float64's own accuracy.

use crate::ops::arithmetic::{
    exact_sum::{
        Activation, SELU_ALPHA, SELU_SCALE, activation_slope_f32, activation_value_f32,
        atan2_value_f32, pow_rounded_f32, pow_value_f32,
    },
    extended::Pair,
    slope_zeros,
};
use std::mem::MaybeUninit;

const LOG2E: f64 = std::f64::consts::LOG2_E;
/// `ln 2` split in two, so the reduction can subtract it without rounding.
///
/// `LN2_HI` is `0x3FE6_2E42_FEE0_0000`: 21 zero bits at the bottom of the
/// mantissa, so `n * LN2_HI` is exact for any `|n| < 2^21` and in particular
/// for the `|n| <= 29` this kernel produces. `LN2_LO` carries the next 53 bits
/// of the true value, which puts `LN2_HI + LN2_LO` within a rounding of `ln 2`
/// -- far tighter than the polynomial that consumes it.
const LN2_HI: f64 = 0.6931471803691238;
const LN2_LO: f64 = 1.9082149292705877e-10;

/// Beyond this, `tanh` is 1.0 to float32 precision -- `1 - tanh(x) < 2^-25`
/// already at `x > 9.011` -- so the input is clamped and the formula runs on a
/// bounded range. Clamping rather than branching keeps the loop vectorizable,
/// and NaN fails both comparisons and falls through to a NaN result.
const TANH_LIMIT: f64 = 10.0;

/// `2^52 + 2^51`. Adding this to a value of magnitude `< 2^51` forces
/// round-to-nearest-even into the mantissa, so the low bits of the sum are the
/// rounded integer `n` and `sum - MAGIC` is `n` as a float.
const MAGIC: f64 = 6755399441055744.0;

#[inline(always)]
fn fma_or<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// `exp(r) - 1` for `|r| <= ln2/2`, as `r + r^2 * Q(r)`.
///
/// Keeping the leading `r` outside the polynomial is what preserves relative
/// accuracy as `r -> 0`; folding it in would round it against terms it
/// dominates.
#[inline(always)]
fn expm1_poly<const FMA: bool>(r: f64) -> f64 {
    const C2: f64 = 1.0 / 2.0;
    const C3: f64 = 1.0 / 6.0;
    const C4: f64 = 1.0 / 24.0;
    const C5: f64 = 1.0 / 120.0;
    const C6: f64 = 1.0 / 720.0;
    const C7: f64 = 1.0 / 5040.0;
    const C8: f64 = 1.0 / 40320.0;
    const C9: f64 = 1.0 / 362880.0;
    const C10: f64 = 1.0 / 3628800.0;
    const C11: f64 = 1.0 / 39916800.0;
    const C12: f64 = 1.0 / 479001600.0;

    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let a = fma_or::<FMA>(r, C3, C2);
    let b = fma_or::<FMA>(r, C5, C4);
    let c = fma_or::<FMA>(r, C7, C6);
    let d = fma_or::<FMA>(r, C9, C8);
    let e = fma_or::<FMA>(r, C11, C10);
    let lo = fma_or::<FMA>(r2, b, a);
    let mid = fma_or::<FMA>(r2, d, c);
    let hi = fma_or::<FMA>(r2, C12, e);
    let q = fma_or::<FMA>(r8, hi, fma_or::<FMA>(r4, mid, lo));
    fma_or::<FMA>(r2, q, r)
}

/// Split `v` into `2^n` and `r = v - n*ln2` with `|r| <= ln2/2`, the reduction
/// every exponential here starts from.
///
/// `z` carries the rounded `n` in its low bits, and the same bits shifted into
/// the exponent field give `2^n`. A NaN input makes both garbage, but `r` comes
/// back NaN, and NaN then wins every arithmetic step downstream.
#[inline(always)]
fn reduce_exp<const FMA: bool>(v: f64) -> (f64, f64) {
    let z = fma_or::<FMA>(v, LOG2E, MAGIC);
    let n = z - MAGIC;
    let two_pow_n = f64::from_bits(z.to_bits().wrapping_add(1023) << 52);
    let r = fma_or::<FMA>(-n, LN2_LO, fma_or::<FMA>(-n, LN2_HI, v));
    (two_pow_n, r)
}

/// `exp(v) - 1` for an already-bounded `v`, recombined from the reduction.
///
/// This is the whole of `expm1`, and every other kernel in this module is built
/// on it: `tanh` is `u/(u+2)`, `sinh` is `u(u+2)/(2(u+1))`, `cosh` follows from
/// the same `u`. Splitting it out is why they cost so little to add.
#[inline(always)]
pub(crate) fn expm1_reduced<const FMA: bool>(v: f64) -> f64 {
    let (two_pow_n, r) = reduce_exp::<FMA>(v);
    fma_or::<FMA>(two_pow_n, expm1_poly::<FMA>(r), two_pow_n - 1.0)
}

/// `tanh` in float64. Branch-free by construction so callers vectorize.
#[inline(always)]
fn tanh_core<const FMA: bool>(xd: f64) -> f64 {
    // `clamp` leaves NaN alone (both of its comparisons fail), which is what
    // carries a NaN input through to a NaN result.
    let t = xd.clamp(-TANH_LIMIT, TANH_LIMIT) * 2.0;
    let u = expm1_reduced::<FMA>(t);
    let y = u / (u + 2.0);

    // `tanh` is odd, so the result's sign is always the input's -- everywhere
    // except zero, where the arithmetic above loses it: at `x = -0.0` the
    // polynomial's `r * r` is `+0.0`, and `+0.0 + -0.0` is `+0.0` under
    // round-to-nearest, so `-0.0` comes back positive. Taking the sign from the
    // input restores it and is a no-op for every other value.
    y.copysign(xd)
}

#[inline(always)]
fn tanh_wide<const FMA: bool>(x: f32) -> f64 {
    tanh_core::<FMA>(x as f64)
}

// ---------------------------------------------------------------------------
// erf
// ---------------------------------------------------------------------------

/// `erf` reaches 1.0 in *float32* well before here (`1 - erf(x) < 2^-25`
/// already at `x > 3.92`), but the clamp sits at 6 rather than 4 because GELU
/// needs more: it forms `1 + erf(x/sqrt 2)` and multiplies by `x`, so a
/// clamped `erf` of 0.99999998 leaks a residual that `x` then amplifies --
/// `gelu(-20)` came back as -1.5e-7 instead of -0. GELU's negative tail is
/// `0.5*x*erfc(|x|/sqrt 2)`, which stays a representable float32 down to about
/// `x = -14`; 11 is where that argument lands, so the tail is computed rather
/// than clamped for every `x` whose result is not already zero.
/// As with `tanh`, clamping keeps the loop branch-free and lets NaN through.
const ERF_LIMIT: f64 = 11.0;

/// Where the polynomial branch hands over to the `exp`-based one. Chosen by
/// measurement -- see the module docs.
const ERF_SPLIT: f64 = 2.0;

/// `erf(x) = |x| * (A00 + t*G(t))`, `t = x*x`, for `|x| <= 2`.
///
/// `A00` is `2/sqrt(pi)` correctly rounded and deliberately sits outside the
/// polynomial: that makes the small-`x` limit `erf(x) -> 2x/sqrt(pi)` exact.
/// Folding it in cost 1 ulp on inputs down around `1e-6`, which is how it was
/// found.
const A00: f64 = std::f64::consts::FRAC_2_SQRT_PI;
const G00: f64 = -0.3761263890318367;
const G01: f64 = 0.11283791670949633;
const G02: f64 = -0.026866170644324023;
const G03: f64 = 0.005223977619979951;
const G04: f64 = -0.0008548326818884021;
const G05: f64 = 0.00012055328255711209;
const G06: f64 = -1.4925578101206095e-05;
const G07: f64 = 1.646134799302676e-06;
const G08: f64 = -1.6360026129096463e-07;
const G09: f64 = 1.4774934544966013e-08;
const G10: f64 = -1.2158547830560174e-09;
const G11: f64 = 9.022812758721981e-11;
const G12: f64 = -5.817801680396542e-12;
const G13: f64 = 3.005698198104101e-13;
const G14: f64 = -1.0701644628115967e-14;
const G15: f64 = 1.8933956626349782e-16;

/// `erf(x) = 1 - exp(-t) * PB(1/|x|)` for `2 < |x| <= 11`, where
/// `PB(a) ~ erfc(a)*exp(a^2)`, degree 14 in `1/a`.
///
/// In `1/a` rather than `a` because `h` is asymptotically `1/(a*sqrt(pi))`:
/// over [2,11] a degree-14 fit in `1/a` holds 2^-40 where a fit in `a` falls
/// apart. It costs one division, measured at 0.26 ns per element -- cheaper
/// than the extra terms, and it is what lets the range widen this far without
/// losing accuracy on (2,4], which is the only part `erf` itself needs.
const B00: f64 = 1.8179156235920146e-09;
const B01: f64 = 0.5641894676558621;
const B02: f64 = 3.1547652652352993e-06;
const B03: f64 = -0.28214063825216956;
const B04: f64 = 0.0003249173235522797;
const B05: f64 = 0.4235999491180208;
const B06: f64 = -0.03573853362794864;
const B07: f64 = -0.6468243562176176;
const B08: f64 = -2.770024822999806;
const B09: f64 = 16.152979524845946;
const B10: f64 = -37.46625850802945;
const B11: f64 = 51.70220402502904;
const B12: f64 = -44.66697822274648;
const B13: f64 = 22.563581018752625;
const B14: f64 = -5.130091355864232;

/// The two branch values `erf` and `erfc` are assembled from, for the clamped
/// `a = |x|`: `erf(a)` on `[0,2]` and `erfc(a)` on `(2,6]`.
///
/// Returned separately rather than combined because the caller decides which
/// combination is safe. `erf` wants `1 - erfc`; GELU wants the `erfc` itself,
/// and reconstructing that as `1 - erf` would cancel away its digits -- at
/// `x = -6.5` that cost 24 ulp before the split.
#[inline(always)]
fn erf_parts<const FMA: bool>(a: f64) -> (f64, f64) {
    let t = a * a;
    let t2 = t * t;
    let t4 = t2 * t2;
    let t8 = t4 * t4;

    // Low branch: |x| <= 2. Estrin over the degree-15 tail.
    let c0 = fma_or::<FMA>(t, G01, G00);
    let c1 = fma_or::<FMA>(t, G03, G02);
    let c2 = fma_or::<FMA>(t, G05, G04);
    let c3 = fma_or::<FMA>(t, G07, G06);
    let c4 = fma_or::<FMA>(t, G09, G08);
    let c5 = fma_or::<FMA>(t, G11, G10);
    let c6 = fma_or::<FMA>(t, G13, G12);
    let c7 = fma_or::<FMA>(t, G15, G14);
    let d0 = fma_or::<FMA>(t2, c1, c0);
    let d1 = fma_or::<FMA>(t2, c3, c2);
    let d2 = fma_or::<FMA>(t2, c5, c4);
    let d3 = fma_or::<FMA>(t2, c7, c6);
    let g = fma_or::<FMA>(t8, fma_or::<FMA>(t4, d3, d2), fma_or::<FMA>(t4, d1, d0));
    let low = a * fma_or::<FMA>(t, g, A00);

    // High branch: 2 < |x| <= 6, Estrin in `u = 1/a`. For low-branch inputs
    // `u` can be infinite (at x = 0) and this whole branch garbage, which is
    // fine: the select below discards it, and IEEE does not trap.
    let u = 1.0 / a;
    let u2 = u * u;
    let u4 = u2 * u2;
    let u8 = u4 * u4;
    let e0 = fma_or::<FMA>(u, B01, B00);
    let e1 = fma_or::<FMA>(u, B03, B02);
    let e2 = fma_or::<FMA>(u, B05, B04);
    let e3 = fma_or::<FMA>(u, B07, B06);
    let e4 = fma_or::<FMA>(u, B09, B08);
    let e5 = fma_or::<FMA>(u, B11, B10);
    let e6 = fma_or::<FMA>(u, B13, B12);
    let f0 = fma_or::<FMA>(u2, e1, e0);
    let f1 = fma_or::<FMA>(u2, e3, e2);
    let f2 = fma_or::<FMA>(u2, e5, e4);
    let f3 = fma_or::<FMA>(u2, B14, e6);
    let pb = fma_or::<FMA>(u8, fma_or::<FMA>(u4, f3, f2), fma_or::<FMA>(u4, f1, f0));

    // `exp(-t)` to float64's own accuracy: `erfc` and GELU's tail take it
    // whole, undamped by any `1 - erfc`, and a seventh-degree series that
    // left a relative 2^-28 misrounded one float32 `erfc` in two hundred.
    let (two_pow_n, r) = reduce_exp::<FMA>(-t);
    let exp_neg_t = two_pow_n * (1.0 + expm1_poly::<FMA>(r));
    // `high` is erfc(a), not erf(a): the subtraction from 1 is left to the
    // caller so that callers who want the small quantity never do it.
    let high = exp_neg_t * pb;

    (low, high)
}

/// `erf` in float64, within some 40 ulps of the exact value: narrowed, the
/// float32 nearest it but beside a float32 halfway point, which
/// [`checked_block_kernel!`] settles.
#[inline(always)]
fn erf_core<const FMA: bool>(xd: f64) -> f64 {
    let a = xd.abs().clamp(0.0, ERF_LIMIT);
    let (erf_low, erfc_high) = erf_parts::<FMA>(a);
    // NaN fails `a <= ERF_SPLIT` and takes the high branch, which is NaN there.
    let y = if a <= ERF_SPLIT {
        erf_low
    } else {
        1.0 - erfc_high
    };
    // Odd, and the same signed-zero argument as `tanh_core`.
    y.copysign(xd)
}

/// `erf` of a float32, in float64.
#[inline(always)]
fn erf_wide<const FMA: bool>(x: f32) -> f64 {
    erf_core::<FMA>(x as f64)
}

/// `1 + erf(v)`, kept accurate on the `v < 0` tail where it goes to zero.
///
/// `1 + erf(v)` is `erfc(-v)`, so the negative side reads the `erfc` branch
/// straight out of [`erf_parts`] instead of adding 1 to something within an
/// ulp of -1. The positive side is `2 - erfc(v)`, which never cancels.
#[inline(always)]
fn one_plus_erf<const FMA: bool>(v: f64) -> f64 {
    let av = v.abs();
    let a = av.clamp(0.0, ERF_LIMIT);
    let (erf_low, erfc_high) = erf_parts::<FMA>(a);
    let erfc_a = if a <= ERF_SPLIT {
        1.0 - erf_low
    } else {
        erfc_high
    };
    // Past the fitted range, snap to zero rather than keep the clamped value.
    // The caller scales by `0.5 * x` and `x` is `sqrt(2) * v`, so `x` grows
    // linearly while `erfc(v)` decays like `exp(-v^2)`: once the product has
    // underflowed float32 it stays underflowed, and the clamped `erfc(11)`
    // would be enormously too large. NaN fails this comparison and survives.
    let erfc_a = if av > ERF_LIMIT { 0.0 } else { erfc_a };
    if v < 0.0 { erfc_a } else { 2.0 - erfc_a }
}

/// `erfc` in float64.
///
/// `erfc(x)` is `1 + erf(-x)`, so this is [`one_plus_erf`] at `-x` and inherits
/// its accuracy: above 2 the value comes from the `erfc` branch of
/// [`erf_parts`] with no subtraction at all, which is exactly the regime
/// `erfc` exists to serve. The clamp reaches far enough -- `erfc` underflows
/// float32 at about 10.2, inside the fitted range.
#[inline(always)]
fn erfc_core<const FMA: bool>(xd: f64) -> f64 {
    one_plus_erf::<FMA>(-xd)
}

/// `erfc` of a float32, in float64.
#[inline(always)]
fn erfc_wide<const FMA: bool>(x: f32) -> f64 {
    erfc_core::<FMA>(x as f64)
}

/// Exact GELU: `0.5 * x * (1 + erf(x/sqrt 2))`, in float64 throughout.
#[inline(always)]
fn gelu_erf_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let cdf = one_plus_erf::<FMA>(xd * std::f64::consts::FRAC_1_SQRT_2);
    // Where the factor has reached zero the answer is a zero of `x`'s sign --
    // which is also the limit at `x = -inf`, where the product would be
    // `-inf * 0`. A NaN `x` fails the comparison and carries through.
    if cdf == 0.0 {
        0.0f64.copysign(xd)
    } else if xd.abs() < TINY_HALF {
        half_above(xd)
    } else {
        0.5 * xd * cdf
    }
}

/// Clamp on the tanh-GELU inner argument. It only has to be wide enough that
/// `1 + tanh(v)` has already underflowed the float32 result, which happens far
/// inside the range where `2^n` still fits an exponent field: `v = -100` gives
/// `1 + tanh(v) ~ 1e-87`, and the `x` that produces it is about -14.
const GELU_TANH_LIMIT: f64 = 100.0;

/// Tanh-approximation GELU in float64,
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`, within 80 ulps of
/// its exact value: its constants are the floats nearest them.
///
/// Written as `x * e/(e+1)` with `e = exp(2v)`, which is the same function
/// with the cancellation taken out: `1 + tanh(v)` collapses to zero for
/// negative `v`, and `e` comes straight from the reduction with its digits
/// intact. The old scalar path computed `1 + tanhf(v)` in float32 and returned
/// exactly 0 from about `x = -5.5` down.
#[inline(always)]
fn gelu_tanh_wide<const FMA: bool>(x: f32) -> f64 {
    const COEFF: f64 = 0.7978845608028654; // sqrt(2/pi)
    const CUBIC: f64 = 0.044715;
    let xd = x as f64;
    let inner = COEFF * fma_or::<FMA>(CUBIC * xd, xd * xd, xd);
    let (two_pow_n, r) = reduce_exp::<FMA>(inner.clamp(-GELU_TANH_LIMIT, GELU_TANH_LIMIT) * 2.0);
    let e = two_pow_n * (1.0 + expm1_poly::<FMA>(r));
    // Below the clamp the factor has already underflowed the float32 result,
    // so the answer is a zero of `x`'s sign rather than a clamped floor that an
    // arbitrarily large `x` could scale back up -- and `x = -inf` gets the
    // limit, 0, rather than the `-inf * 0` the product would make. NaN fails
    // the comparison and carries through the other way.
    if inner < -GELU_TANH_LIMIT {
        0.0f64.copysign(xd)
    } else if xd.abs() < TINY_HALF {
        half_above(xd)
    } else {
        xd * (e / (e + 1.0))
    }
}

// ---------------------------------------------------------------------------
// GELU backward
// ---------------------------------------------------------------------------

/// Clamp on `x^2/2` inside the exact-GELU derivative. `exp(-300)` is 5e-131,
/// and the `x` that multiplies it is about 24, so the `x*pdf` term has long
/// since underflowed the float32 result; the clamp only keeps the exponent
/// field in range for absurd inputs.
const GELU_PDF_LIMIT: f64 = 300.0;

/// `1/sqrt(2*pi)`, the normal density's normalization.
const INV_SQRT_2PI: f64 = 0.3989422804014327;

/// Below this the exact-GELU slope `Phi(x) + x phi(x)` is taken as
/// `phi(x) (x + Phi(x) / phi(x))`, the ratio from its asymptotic series:
/// `Phi` from the `erfc` fit is its clamped zero from -15.56, past
/// [`ERF_LIMIT`], where it is still a relative `1 / x^2` of the slope -- and
/// an incoming gradient past 1e30 brings that slope back into float32's
/// range down to about -20.
const GELU_TAIL: f64 = -15.0;

/// `-x Phi(x) / phi(x)` below [`GELU_TAIL`]: `S(1 / x^2)` for the series
/// `S(w) = sum (-1)^n (2n - 1)!! w^n`, nine terms, the first left out
/// below 2^-45 of it there.
#[inline(always)]
fn mills_series<const FMA: bool>(w: f64) -> f64 {
    const TERMS: [f64; 9] = [
        1.0, -1.0, 3.0, -15.0, 105.0, -945.0, 10395.0, -135135.0, 2027025.0,
    ];
    TERMS[..8]
        .iter()
        .rev()
        .fold(TERMS[8], |sum, &term| fma_or::<FMA>(w, sum, term))
}

/// `d/dx [x * Phi(x)] = Phi(x) + x * phi(x)`, times the incoming gradient.
#[inline(always)]
fn gelu_erf_backward_wide<const FMA: bool>(x: f32, gout: f32) -> f64 {
    let xd = x as f64;
    // `one_plus_erf` is already the cancellation-free form, so `cdf` keeps its
    // digits into the negative tail where it decays to zero.
    let cdf = 0.5 * one_plus_erf::<FMA>(xd * std::f64::consts::FRAC_1_SQRT_2);
    let (two_pow_n, r) = reduce_exp::<FMA>(-(0.5 * xd * xd).min(GELU_PDF_LIMIT));
    let pdf = two_pow_n * (1.0 + expm1_poly::<FMA>(r)) * INV_SQRT_2PI;
    let tail = pdf * (xd - mills_series::<FMA>(1.0 / (xd * xd)) / xd);
    // Past the clamp `x * pdf` has underflowed the float32 result, and with
    // the clamped `pdf` an infinite `x` would make it infinite instead: the
    // derivative there is 1 above zero, and below it negative and far below
    // float32's range, a zero of that sign.
    let local = if 0.5 * xd * xd > GELU_PDF_LIMIT {
        if xd < 0.0 { -0.0 } else { cdf }
    } else if xd < GELU_TAIL {
        tail
    } else {
        fma_or::<FMA>(xd, pdf, cdf)
    };
    // About the slope's zero its two terms cancel: there it is its series.
    let (near, series) = slope_zeros::GELU_ERF.near_f32::<FMA>(xd);
    (if near { series } else { local }) * gout as f64
}

/// Derivative of the tanh-approximation GELU, times the incoming gradient.
///
/// Written through `e = exp(2v)` for the same reason the forward pass is:
/// `1 + tanh(v)` and `sech^2(v) = 1 - tanh(v)^2` both collapse to zero for
/// negative `v`, and subtracting from 1 destroys them. As products of
/// `e/(e+1)` they keep their digits -- `sech^2` is `4e/(e+1)^2`.
#[inline(always)]
fn gelu_tanh_backward_wide<const FMA: bool>(x: f32, gout: f32) -> f64 {
    const COEFF: f64 = 0.7978845608028654; // sqrt(2/pi)
    const CUBIC: f64 = 0.044715;
    let xd = x as f64;
    let x2 = xd * xd;
    let inner = COEFF * fma_or::<FMA>(CUBIC * xd, x2, xd);
    let (two_pow_n, r) = reduce_exp::<FMA>(inner.clamp(-GELU_TANH_LIMIT, GELU_TANH_LIMIT) * 2.0);
    let e = two_pow_n * (1.0 + expm1_poly::<FMA>(r));
    let recip = 1.0 / (e + 1.0);
    let saturated = inner < -GELU_TANH_LIMIT;
    // 0.5*(1 + tanh) = e/(e+1);  sech^2 = 4e/(e+1)^2.
    let half_one_plus_tanh = if saturated { 0.0 } else { e * recip };
    let sech2 = if saturated {
        0.0
    } else {
        4.0 * e * recip * recip
    };
    let d_inner = COEFF * fma_or::<FMA>(3.0 * CUBIC, x2, 1.0);
    // Outside the clamp the derivative is its limit, a negative zero below
    // -- the slope is negative there, and far below float32's range -- and 1
    // above: the clamped `sech2` is a floor rather than the true, vanishing
    // value, and an infinite `x` would turn `x * sech2` into `inf * 0` or
    // `inf`.
    let local = if saturated {
        -0.0
    } else if inner > GELU_TANH_LIMIT {
        1.0
    } else {
        fma_or::<FMA>(0.5 * xd * sech2, d_inner, half_one_plus_tanh)
    };
    // About the slope's zero its two terms cancel: there it is its series.
    let (near, series) = slope_zeros::GELU_TANH.near_f32::<FMA>(xd);
    (if near { series } else { local }) * gout as f64
}

// ---------------------------------------------------------------------------
// exp family: expm1, sinh, cosh
// ---------------------------------------------------------------------------

/// Clamp for the exp-family kernels.
///
/// `exp(100)` is 2.7e43, already well past float32's 3.4e38, so everything the
/// clamp discards converts to infinity anyway; and `expm1(-100)` is -1 exactly
/// in float64, which is also what the true value rounds to. It exists only to
/// keep `2^n` inside an exponent field for absurd inputs.
const EXP_FAMILY_LIMIT: f64 = 100.0;

/// Clamp for `exp` itself, which needs a wider one than its relatives.
///
/// `exp(-100)` is 3.7e-44 -- a float32 subnormal, and a *different* one from
/// `exp(-101)`, so clamping at 100 would round a range of distinct answers
/// together. Float32 runs out below `exp(-104)`, so 110 is the first round
/// number where everything discarded converts to zero anyway. On the positive
/// side anything past 88.7 is already infinity.
const EXP_LIMIT: f64 = 110.0;

/// `exp` in float64.
///
/// The same reduction `expm1` uses, without its final `- 1`: with
/// `x = n*ln2 + r`, `exp(x)` is `2^n * (1 + expm1_poly(r))`, and the `2^n`
/// factors out of the fused multiply-add.
#[inline(always)]
fn exp_core<const FMA: bool>(xd: f64) -> f64 {
    let (two_pow_n, r) = reduce_exp::<FMA>(xd.clamp(-EXP_LIMIT, EXP_LIMIT));
    fma_or::<FMA>(two_pow_n, expm1_poly::<FMA>(r), two_pow_n)
}

/// `exp` for one float32.
#[inline(always)]
fn exp_wide<const FMA: bool>(x: f32) -> f64 {
    exp_core::<FMA>(x as f64)
}

/// `exp(x - shift)` in float64 for each float32 of `input`, the pass
/// `softmax` spends about half its time in.
///
/// The shift is what keeps `exp` from overflowing on a large input, so it can
/// never be folded away; taking it as a parameter is what lets the vectorized
/// kernel do the subtraction too. The difference is rounded to float64, and
/// what that leaves of it is the caller's to put back. The exponential is left
/// in float64: a softmax that rounded its terms to float32 rounded its
/// quotients twice, and a quarter of its probabilities came out an ulp from
/// the nearest float32.
#[inline(always)]
fn exp_shifted_wide_block<const FMA: bool>(input: &[f32], out: &mut [f64], shift: f64) {
    for (o, &x) in out.iter_mut().zip(input) {
        *o = exp_wide_core::<FMA>(x as f64 - shift);
    }
}

/// Where [`exp_wide_core`] stops following its argument down: `exp(-700)` is
/// 1e-304, and no float32 result of a softmax -- a term's share of a total of
/// at least one, or the logarithm of one plus the others -- can tell it from
/// anything smaller, however many of them are added: `exp_core`'s floor of
/// `exp(-110)` could, past a thousand of them.
pub(crate) const EXP_WIDE_FLOOR: f64 = -700.0;

/// Rows are batched until one call of [`F32Kernel::exp_shifted_wide`] or
/// [`F32Kernel::exp_diff_wide`] covers at least this many elements.
pub(crate) const EXP_GROUP: usize = 512;

/// `exp` in float64 for the terms of a float32 softmax, which stay in float64
/// until its result rounds: `exp_core` with its floor at [`EXP_WIDE_FLOOR`],
/// and zero at `-inf` -- the term of an entry that takes no part, whose
/// log-probability's partner must come out an exact zero rather than a tiny
/// negative one that rounds to `-0.0`.
#[inline(always)]
fn exp_wide_core<const FMA: bool>(xd: f64) -> f64 {
    let (two_pow_n, r) = reduce_exp::<FMA>(xd.clamp(EXP_WIDE_FLOOR, EXP_LIMIT));
    let y = fma_or::<FMA>(two_pow_n, expm1_poly::<FMA>(r), two_pow_n);
    if xd == f64::NEG_INFINITY { 0.0 } else { y }
}

/// [`exp_shifted_wide_block`] with a shift per element: the column maxima a
/// softmax down a non-last axis subtracts. Subtracted in float32, the
/// difference rounded, and that rounding is `|x - shift|` float32 ulps of the
/// exponential -- 49 of a probability at a spread of 15.
#[inline(always)]
fn exp_diff_wide_block<const FMA: bool>(input: &[f32], shift: &[f32], out: &mut [f64]) {
    for ((o, &x), &m) in out.iter_mut().zip(input).zip(shift) {
        *o = exp_wide_core::<FMA>(x as f64 - m as f64);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn exp_shifted_wide_avx512(input: &[f32], out: &mut [f64], shift: f64) {
    exp_shifted_wide_block::<true>(input, out, shift)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn exp_shifted_wide_avx2(input: &[f32], out: &mut [f64], shift: f64) {
    exp_shifted_wide_block::<true>(input, out, shift)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn exp_diff_wide_avx512(input: &[f32], shift: &[f32], out: &mut [f64]) {
    exp_diff_wide_block::<true>(input, shift, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn exp_diff_wide_avx2(input: &[f32], shift: &[f32], out: &mut [f64]) {
    exp_diff_wide_block::<true>(input, shift, out)
}

/// `base^y` as `exp(y log base)` for one float32 exponent, in float64: a
/// power of a scalar base, given its logarithm, the mirror of
/// [`log_scaled_wide`].
///
/// The product is formed in float64, where `log base` has 29 more bits than
/// the float32 result needs; `|y log base|` is at most 104 for any power a
/// float32 holds, so that the product's rounding moves the exponential by
/// some 2^7 float64 ulps, which [`HALFWAY_SLACK`] covers.
///
/// The clamp inside `exp_core` is on the product, so it bites at
/// `|y log base| > 110` -- past float32's range in both directions (`e^110`
/// is already infinity there and `e^-110` already zero), so nothing
/// representable reaches it.
///
/// It is kept separate from `exp_shifted_wide_block` rather than merged into
/// an `a*x - b` form: `softmax` spends about half its time in the shifted
/// one, and a runtime multiply by 1.0 is not a constant the compiler can fold
/// away.
#[inline(always)]
fn pow_base_wide<const FMA: bool>(y: f32, ln_base: f64, _base: f64) -> f64 {
    exp_core::<FMA>(y as f64 * ln_base)
}

/// `2^x`, [`pow_base_wide`] at `log 2`, in float64.
#[inline(always)]
fn exp2_wide<const FMA: bool>(x: f32) -> f64 {
    exp_core::<FMA>(x as f64 * std::f64::consts::LN_2)
}

/// `expm1` in float64.
#[inline(always)]
fn expm1_core<const FMA: bool>(xd: f64) -> f64 {
    let y = expm1_reduced::<FMA>(xd.clamp(-EXP_FAMILY_LIMIT, EXP_FAMILY_LIMIT));
    // `expm1` carries the sign of its argument, so the same signed-zero repair
    // as `tanh` applies: the polynomial turns `-0.0` into `+0.0`.
    y.copysign(xd)
}

/// `sinh` in float64, as `u(u+2) / (2(u+1))` with `u = expm1(|x|)`.
///
/// Evaluated at `|x|` rather than `x` on purpose. For large negative `x` the
/// same expression divides by `u + 1`, which is `exp(x)` and has underflowed to
/// zero -- `sinh(-100)` would come back as -inf. On `|x|` the denominator is
/// never below 1, and oddness restores the sign at the end.
#[inline(always)]
fn sinh_core<const FMA: bool>(xd: f64) -> f64 {
    let a = xd.abs().clamp(0.0, EXP_FAMILY_LIMIT);
    let u = expm1_reduced::<FMA>(a);
    let y = u * (u + 2.0) / (2.0 * (u + 1.0));
    y.copysign(xd)
}

/// `cosh` in float64, as `(e + 1/e) / 2` with `e = exp(|x|)` reconstructed from
/// the same `u`. Even, so no sign repair.
#[inline(always)]
fn cosh_core<const FMA: bool>(xd: f64) -> f64 {
    let a = xd.abs().clamp(0.0, EXP_FAMILY_LIMIT);
    let e = expm1_reduced::<FMA>(a) + 1.0;
    0.5 * (e + 1.0 / e)
}

#[inline(always)]
fn expm1_wide<const FMA: bool>(x: f32) -> f64 {
    expm1_core::<FMA>(x as f64)
}

/// `positive · x` above zero and `negative · expm1(x)` elsewhere, in
/// float64: `elu` and `selu`, before the checked narrowing.
#[inline(always)]
fn scaled_expm1_wide<const FMA: bool>(x: f32, positive: f64, negative: f64) -> f64 {
    let xd = x as f64;
    let below = negative * expm1_core::<FMA>(xd);
    if x > 0.0 { positive * xd } else { below }
}

#[inline(always)]
fn sinh_wide<const FMA: bool>(x: f32) -> f64 {
    sinh_core::<FMA>(x as f64)
}

#[inline(always)]
fn cosh_wide<const FMA: bool>(x: f32) -> f64 {
    cosh_core::<FMA>(x as f64)
}

// ---------------------------------------------------------------------------
// log family: log, log1p, softplus
// ---------------------------------------------------------------------------

const R0: f64 = 1.0 / 3.0;
const R1: f64 = 1.0 / 5.0;
const R2: f64 = 1.0 / 7.0;
const R3: f64 = 1.0 / 9.0;
const R4: f64 = 1.0 / 11.0;
const R5: f64 = 1.0 / 13.0;
const R6: f64 = 1.0 / 15.0;
const R7: f64 = 1.0 / 17.0;
const R8: f64 = 1.0 / 19.0;
const R9: f64 = 1.0 / 21.0;

/// `log(u) + c/u`. `c` carries the residual of a `1 + x` that rounded.
#[inline(always)]
pub(crate) fn log_core<const FMA: bool, const CORRECT: bool>(u: f64, c: f64) -> f64 {
    // Branchless decompose u = 2^k * m with m in [0.6875, 1.375). Biasing by
    // OFF first makes the exponent field of the difference *be* k, so no
    // data-dependent branch is needed to fold the [sqrt2, 2) half down -- that
    // branch mispredicted about half the time and cost more than the rest of
    // the kernel on the scalar path.
    const OFF: u64 = 0x3fe6_0000_0000_0000;
    let bits = u.to_bits();
    let tmp = bits.wrapping_sub(OFF);
    let k = ((tmp as i64) >> 52) as i32;
    let m = f64::from_bits(bits.wrapping_sub(tmp & (0xfff << 52)));
    let s = (m - 1.0) / (m + 1.0);
    let t = s * s;
    // Estrin over R(t) = 1/3 + t/5 + t^2/7 + ...
    let t2 = t * t;
    let t4 = t2 * t2;
    let a0 = fma_or::<FMA>(t, R1, R0);
    let a1 = fma_or::<FMA>(t, R3, R2);
    let a2 = fma_or::<FMA>(t, R5, R4);
    let a3 = fma_or::<FMA>(t, R7, R6);
    let a4 = fma_or::<FMA>(t, R9, R8);
    let b0 = fma_or::<FMA>(t2, a1, a0);
    let b1 = fma_or::<FMA>(t2, a3, a2);
    let r = fma_or::<FMA>(t4, fma_or::<FMA>(t4, a4, b1), b0);
    // log(m) = 2s(1 + t R(t)); the leading `s` stays outside so relative
    // accuracy survives m -> 1.
    let log_m = 2.0 * fma_or::<FMA>(s * t, r, s);
    let kf = k as f64;
    // `log` passes no correction, so its division is compiled away entirely --
    // it is the single most expensive instruction in the kernel.
    let corr = if CORRECT { c / u } else { 0.0 };
    let y = fma_or::<FMA>(kf, LN2_HI, log_m + fma_or::<FMA>(kf, LN2_LO, corr));

    // u == 0 -> -inf; u < 0 or NaN -> NaN; u == +inf -> +inf.
    if u > 0.0 {
        if u.is_finite() { y } else { u }
    } else if u == 0.0 {
        f64::NEG_INFINITY
    } else {
        f64::NAN
    }
}

#[inline(always)]
fn log_wide<const FMA: bool>(x: f32) -> f64 {
    log_core::<FMA, false>(x as f64, 0.0)
}

/// `acosh(x)`, as `log(x + sqrt((x - 1)(x + 1)))`.
///
/// Its argument is at least one, so nothing cancels the way it does for
/// [`asinh_wide`] and the plain logarithm is enough. `(x-1)(x+1)` rather than
/// `x*x - 1` because the difference is what vanishes at the domain edge, and
/// `x - 1` is exact there by Sterbenz.
///
/// The domain is `[1, inf)` and the final select is what enforces it, because
/// the arithmetic alone does not. Below one the product is negative and its
/// square root NaN for most of the range -- but for `x <= -2^26` the `- 1` is
/// lost to rounding, `sqrt(x^2 - 1)` comes back as exactly `|x|`, and
/// `x + |x|` is zero, which `log_core` reads as a legitimate argument and
/// answers `-inf`. That is 855,638,014 of the 2^32 inputs given a number where
/// the answer is NaN, and it is what the exhaustive sweep is for: the first
/// draft of this kernel said "no input needs a fixup" and was wrong about a
/// fifth of the domain.
///
/// `x >= 1.0` is false for NaN as well, so one compare covers both.
///
/// Like `asinh`, this replaces a standard-library routine that overflows:
/// `f32::acosh` forms `2x` in float32, which is infinity for every
/// `x > f32::MAX/2`, and answers infinity where `acosh(f32::MAX)` is 89.4.
#[inline(always)]
fn acosh_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let y = log_core::<FMA, false>(xd + ((xd - 1.0) * (xd + 1.0)).sqrt(), 0.0);
    if x >= 1.0 { y } else { f64::NAN }
}

/// `asinh(x)`, as `sign(x) * log1p(|x| + x^2/(1 + sqrt(1 + x^2)))`.
///
/// The slowest routine this file replaces by a wide margin: glibc's `asinhf`
/// costs 8.1ms over a million float32 where the `log` kernel above costs
/// 0.324, which is 25 logarithms per inverse sine. It is one logarithm.
///
/// The obvious `ln(x + sqrt(x*x + 1))` is not it. As `x` goes to zero the
/// argument goes to one and the logarithm keeps none of the answer: in float64
/// every float32 below about 1e-8 has `1 + x` round to exactly 1, so `asinh`
/// of a small number would come back as zero rather than as the number. The
/// algebraically equal `|x| + x^2/(1 + sqrt(1 + x^2))` is `x + sqrt(1+x^2) - 1`
/// with the cancelling `- 1` removed, so it goes to zero with `x` and `log1p`
/// is accurate exactly there. `log_core`'s correction term carries the residual
/// of the `1 + w` that rounds, the same way `log1p` uses it.
///
/// Odd, so only `|x|` is evaluated and the sign is put back at the end -- which
/// also gets `asinh(-0.0) = -0.0` right, where taking the sign from the
/// logarithm would not.
///
/// `x^2` cannot overflow float64 for any float32 input (`3.4e38^2` is `1.2e77`),
/// so only a genuine infinity reaches `inf/inf`. `asinh` of every non-finite
/// input is that input, so the fixup is to hand back `x` itself.
#[inline(always)]
fn asinh_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let a = xd.abs();
    let t = a * a;
    let w = a + t / (1.0 + (1.0 + t).sqrt());
    let u = 1.0 + w;
    // The exact residual of the sum, as in `log1p_wide`: `u - 1` is exact by
    // Sterbenz while `w <= 1`, which is the range where it matters.
    let c = w - (u - 1.0);
    let y = log_core::<FMA, true>(u, c).copysign(xd);
    if x.is_finite() { y } else { xd }
}

/// `atanh(x)`, as `sign(x) * log1p(2|x| / (1 - |x|)) / 2`.
///
/// `atanh` was the one float32 function left on a scalar loop -- `atanh_stable`
/// in float64 per element, correctly rounded and one element at a time. This
/// is that same formula on the vector path, and it keeps the rounding.
///
/// For a float32 magnitude `m` both `1 - m` and `2m` are exact in float64, so
/// the only roundings ahead of the logarithm are the division and the `1 + w`
/// inside `log1p`, whose residual `log_core` carries -- the same construction
/// as [`log1p_wide`], and the reason there is no separate small-argument form.
///
/// The domain edges need no fixup. `|x| = 1` makes `w` infinite and the answer
/// `+-inf`; `|x| > 1` makes `w < -2`, so `u < 0` and `log_core` answers NaN; an
/// infinite `x` is `inf / -inf`, which is NaN; and NaN stays NaN. Odd, so the
/// sign goes on at the end, which also keeps `atanh(-0.0) = -0.0`.
#[inline(always)]
fn atanh_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let m = xd.abs();
    let w = 2.0 * m / (1.0 - m);
    let u = 1.0 + w;
    let c = w - (u - 1.0);
    (0.5 * log_core::<FMA, true>(u, c)).copysign(xd)
}

/// `log(x) / ln(base)`, for the fixed-base logarithms.
///
/// `log2` and `log10` are this curve times a constant, and were reaching
/// scalar `log2f`/`log10f` while `log` ran through the kernel above, at 2-5x
/// its time in float32.
///
/// The scale is applied in float64, before the single rounding to float32.
/// That is the whole reason this is a kernel rather than a `log` followed by a
/// `mul`: rounding to float32 first and scaling after would round twice, and
/// the second rounding is what these kernels exist to avoid.
///
/// The base arrives as `1/ln(base)` so the loop multiplies rather than
/// divides, and as a parameter rather than a const generic so one instantiation
/// serves both bases.
#[inline(always)]
fn log_scaled_wide<const FMA: bool>(x: f32, inv_ln_base: f64, _unused: f64) -> f64 {
    // `log_core` answers -inf, +inf and NaN for the arguments that have no
    // logarithm, and a positive scale carries all three through unchanged.
    log_core::<FMA, false>(x as f64, 0.0) * inv_ln_base
}

#[inline(always)]
fn log1p_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let u = 1.0 + xd;
    // The exact residual of the sum: `u - 1` is exact by Sterbenz for the
    // |x| <= 1 that matters, so `c` is precisely what `1 + x` rounded away.
    // Without it `log1p(1e-10)` keeps only six digits -- the whole point of a
    // separate `log1p` is that `log(1 + x)` cannot be formed naively.
    let c = xd - (u - 1.0);
    // `log1p` is increasing through zero, so it carries the sign of its
    // argument; the arithmetic loses that at `x = -0.0`, where `c` is `-0.0`
    // and `-0.0/1.0` gets added into a `+0.0`. Same repair as `tanh` and
    // `expm1`, and a no-op for every other input.
    log_core::<FMA, true>(u, c).copysign(xd)
}

/// Lower clamp on `beta * x` inside softplus. `exp(-300)` is 5e-131 and the
/// result is that same value divided by `beta`, so everything below has long
/// since underflowed float32.
const SOFTPLUS_LIMIT: f64 = 300.0;

/// `log1p(exp(beta*x)) / beta`, with the large-`x` linear tail taken by the
/// caller's threshold.
///
/// Goes through `exp` rather than `expm1` on purpose. `log(2 + expm1(v))` looks
/// equivalent and is not: for very negative `v` it forms `2 + (-1 + tiny)`,
/// which rounds the tiny part away and leaves the tail 0.2% wrong. `exp(v)` as
/// `2^n(1 + p)` never cancels, and `log1p` then keeps it.
///
/// Written as `max(v, 0) + log1p(exp(-|v|))`, which is the same number and
/// whose exponential cannot overflow. As `log1p(exp(v))` it did past
/// `v = 88`, and without a threshold to take the linear tail first --
/// an infinite one is a setting, and the default -- 800 came back as -0
/// and 1e30 as infinity.
#[inline(always)]
fn softplus_wide<const FMA: bool>(x: f32, beta: f64, threshold: f64) -> f64 {
    let xd = x as f64;
    let v = beta * xd;
    let decay = -v.abs();
    // A comparison rather than `max`, which returns the number when the other
    // operand is NaN: a NaN input became softplus(-300), zero, here.
    let clamped = if decay < -SOFTPLUS_LIMIT {
        -SOFTPLUS_LIMIT
    } else {
        decay
    };
    let (two_pow_n, r) = reduce_exp::<FMA>(clamped);
    let w = two_pow_n * (1.0 + expm1_poly::<FMA>(r));
    let u = 1.0 + w;
    let c = w - (u - 1.0);
    let rising = if v > 0.0 { v } else { 0.0 };
    // Times the reciprocal rather than divided: `beta` is the same for the
    // whole block, so the reciprocal is formed once and the loop multiplies,
    // where a float64 divide per element was a quarter of the kernel's time.
    // For `beta = 1` -- every `logsigmoid` and cross-entropy -- it is exact;
    // otherwise it is within an ulp of float64, far below the float32 result.
    let soft = (rising + log_core::<FMA, true>(u, c)) * (1.0 / beta);
    // Above the threshold softplus is `x` to within float32; NaN fails the
    // comparison and comes through the computed side, which is NaN too.
    if v > threshold { xd } else { soft }
}

/// `-log(sigmoid(x))`, which is `softplus(-x)`.
///
/// The quantity binary cross-entropy is written in terms of, and `logsigmoid`
/// negated. Both used to reach it through two scalar `libm` calls per element
/// -- an `exp` and a `ln_1p` -- while `softplus` itself had this kernel all
/// along.
///
/// The threshold is `softplus`'s own default. Above it the answer is `-x` to
/// well within float32: the term dropped at the boundary is `log1p(exp(-20))`,
/// or 2.1e-9, against an ulp of 1.9e-6 at that magnitude. It is not an
/// optimisation but a necessity -- `exp(-x)` for a large negative `x`
/// overflows even float64, and the linear branch is what the shift protects.
#[inline(always)]
fn neg_log_sigmoid_wide<const FMA: bool>(x: f32) -> f64 {
    softplus_wide::<FMA>(-x, 1.0, SOFTPLUS_THRESHOLD)
}

/// The threshold above which `softplus(z)` is `z` to within float32.
pub(crate) const SOFTPLUS_THRESHOLD: f64 = 20.0;

/// `log_b(b^a + b^c)` in float64, for a base given by its natural log and that
/// log's reciprocal.
///
/// The larger operand plus `log1p` of the smaller's power relative to it, so
/// no power is formed that could overflow. The difference is at most zero,
/// which leaves `exp`'s only work its underflowing side: past the clamp the
/// term is below `exp(-110)`, under half an ulp of anything float32 holds.
///
/// Equal operands are the one case the difference cannot carry, since two
/// equal infinities differ by NaN. Their answer is the operand plus `log_b 2`,
/// which a zero difference gives for every one of them. A NaN in either
/// operand survives the subtraction, so nothing here needs a second pass.
///
/// Float64 is what the base-2 form needs. Scaling `a` by `ln 2` in float32
/// rounds an error of up to `|a| * 2^-24` into the exponent, which `exp` turns
/// into the same relative error in the answer: `logaddexp2(1e-45, -103)` was
/// 18 ulp off that way. Here the scaling rounds at `2^-53`, and the one
/// rounding that reaches float32 is the last.
///
/// Returned with the rest, `log_b(1 + b^(low - high))`, beside it: the
/// float64 value is within a few ulps of the rest of the exact one, which
/// where the sum cancels can be more than the float32 rounding allows. See
/// [`log_add_exp_kernel!`].
#[inline(always)]
fn log_add_exp_parts<const FMA: bool>(a: f64, b: f64, ln_base: f64, log_base_e: f64) -> (f64, f64) {
    let (high, low) = if a > b { (a, b) } else { (b, a) };
    let d = if a == b { 0.0 } else { low - high };
    let w = exp_core::<FMA>(d * ln_base);
    let u = 1.0 + w;
    // Exact by Sterbenz, as in `log1p_wide`: `w` is at most one.
    let c = w - (u - 1.0);
    let rest = log_core::<FMA, true>(u, c) * log_base_e;
    (high + rest, rest)
}

/// Whether a float64 log-add-exp's float32 rounding is in doubt: whether the
/// value, moved either way by a bound on its error, rounds to two different
/// float32s.
///
/// `exp_core` and `log_core` are each within an ulp or two, so the rest is
/// within 2^-50 of itself and the sum within half an ulp more; the bound is
/// four times that. Where the sum is many times smaller than the rest -- it
/// cancelled -- the bound is a larger share of it, but a value is in doubt
/// only near a point where the rounding changes, so few are.
#[inline(always)]
fn log_add_exp_in_doubt(value: f64, rest: f64) -> bool {
    const REST: f64 = 1.0 / 281_474_976_710_656.0; // 2^-48
    const VALUE: f64 = 1.0 / 4_503_599_627_370_496.0; // 2^-52
    let bound = rest * REST + value.abs() * VALUE;
    let (below, above) = ((value - bound) as f32, (value + bound) as f32);
    !value.is_nan() & (below != above)
}

/// Binary cross entropy of a logit `x` against a target `t` in float64,
/// `(1 - t) x + log(1 + exp(-x))` as `k |x| + log(1 + exp(-|x|))` for
/// `k = 1 - t` where `x` is not negative and `t` below, and a bound on its
/// error: `exp` and `log` are each within an ulp or two, so the second term
/// is within 2^-50 of itself, and `k |x|` within 2^-52; the bound is 2^-48
/// of their sizes, and `10^-130` more for the clamp, past which the second
/// term, below `e^-300`, is taken as `log1p(e^-300)`. At an infinite logit
/// the loss is `k |x|`, and nothing where `k` is.
#[inline(always)]
fn bce_with_logits_parts<const FMA: bool>(x: f32, t: f32) -> (f64, f64) {
    let (xd, td) = (x as f64, t as f64);
    let magnitude = xd.abs();
    // A comparison rather than `max`, so that a NaN stays one.
    let decay = if -magnitude < -SOFTPLUS_LIMIT {
        -SOFTPLUS_LIMIT
    } else {
        -magnitude
    };
    let (two_pow_n, r) = reduce_exp::<FMA>(decay);
    let w = two_pow_n * (1.0 + expm1_poly::<FMA>(r));
    let u = 1.0 + w;
    let c = w - (u - 1.0);
    let tail = log_core::<FMA, true>(u, c);
    let k = if xd >= 0.0 { 1.0 - td } else { td };
    let linear = if k == 0.0 { 0.0 } else { k * magnitude };
    const BOUND: f64 = 1.0 / 281_474_976_710_656.0; // 2^-48
    const CLAMPED: f64 = 1e-130; // above e^-300
    (linear + tail, (linear.abs() + tail) * BOUND + CLAMPED)
}

/// [`bce_with_logits_parts`] of each logit and target, into `values` and
/// `bounds`.
#[inline(always)]
fn bce_with_logits_block<const FMA: bool>(
    x: &[f32],
    t: &[f32],
    (values, bounds): (&mut [f64], &mut [f64]),
) {
    for (((value, bound), &x), &t) in values.iter_mut().zip(bounds).zip(x).zip(t) {
        (*value, *bound) = bce_with_logits_parts::<FMA>(x, t);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn bce_with_logits_block_avx512(x: &[f32], t: &[f32], out: (&mut [f64], &mut [f64])) {
    bce_with_logits_block::<true>(x, t, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn bce_with_logits_block_avx2(x: &[f32], t: &[f32], out: (&mut [f64], &mut [f64])) {
    bce_with_logits_block::<true>(x, t, out)
}

/// `log(e^a + e^b)` and `log2(2^a + 2^b)` over float32 pairs, in float64 and
/// rounded once; see [`log_add_exp_parts`].
///
/// A second pass takes the pairs whose float32 rounding the float64 value
/// cannot settle -- see [`log_add_exp_in_doubt`] -- to the float64 function,
/// which where the sum cancels carries its terms as pairs of floats. They are
/// rare, and a scalar call inside the main loop would scalarize all of it, so
/// the main loop only flags them, a byte each beside a piece of the output;
/// the second pass reads the flags and leaves everything else alone.
/// Recomputing the piece there instead, scalar for the call in it, made a
/// million float32 pairs of standard normals take 11ms rather than 0.6.
macro_rules! log_add_exp_kernel {
    ($block:ident, $ln_base:expr, $log_base_e:expr, $exact:path, $avx512:ident, $avx2:ident) => {
        #[inline(always)]
        fn $block<const FMA: bool>(lhs: &[f32], rhs: &[f32], out: &mut [MaybeUninit<f32>]) {
            const PIECE: usize = 512;
            debug_assert_eq!(lhs.len(), out.len());
            debug_assert_eq!(rhs.len(), out.len());
            let mut flags = [0u8; PIECE];
            for ((out, lhs), rhs) in out
                .chunks_mut(PIECE)
                .zip(lhs.chunks(PIECE))
                .zip(rhs.chunks(PIECE))
            {
                let mut rare = 0u8;
                for (((o, &a), &b), flag) in out.iter_mut().zip(lhs).zip(rhs).zip(&mut flags) {
                    let (value, rest) =
                        log_add_exp_parts::<FMA>(a as f64, b as f64, $ln_base, $log_base_e);
                    o.write(value as f32);
                    *flag = log_add_exp_in_doubt(value, rest) as u8;
                    rare |= *flag;
                }
                if rare != 0 {
                    for (k, _) in flags[..out.len()]
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| **f != 0)
                    {
                        out[k].write($exact(lhs[k] as f64, rhs[k] as f64) as f32);
                    }
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        fn $avx512(lhs: &[f32], rhs: &[f32], out: &mut [MaybeUninit<f32>]) {
            $block::<true>(lhs, rhs, out)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        fn $avx2(lhs: &[f32], rhs: &[f32], out: &mut [MaybeUninit<f32>]) {
            $block::<true>(lhs, rhs, out)
        }
    };
}

// ---------------------------------------------------------------------------
// logistic family: sigmoid, silu
// ---------------------------------------------------------------------------

/// Clamp for the logistic kernels. `sigmoid` saturates to 1.0 in float32 by
/// `x = 17` and underflows by `x = -104`, and `x*sigmoid(x)` underflows by
/// about -110, so 300 is far outside anything observable; it only keeps `2^n`
/// inside an exponent field.
const LOGISTIC_LIMIT: f64 = 300.0;

/// `(sigmoid(x), 1 - sigmoid(x))`, both from one `exp` and one reciprocal.
///
/// Returned as a pair because `1 - sigmoid(x)` is what the derivatives want and
/// forming it by subtraction throws away the tail: at `x = 40` the true value
/// is 4e-18 and `1 - s` in float64 is exactly 0. As `1/(e + 1)` it is simply
/// correct, and costs nothing extra -- the reciprocal is shared.
#[inline(always)]
fn logistic_parts<const FMA: bool>(xd: f64) -> (f64, f64) {
    let (two_pow_n, r) = reduce_exp::<FMA>(xd.clamp(-LOGISTIC_LIMIT, LOGISTIC_LIMIT));
    let e = two_pow_n * (1.0 + expm1_poly::<FMA>(r));
    let recip = 1.0 / (e + 1.0);
    (e * recip, recip)
}

#[inline(always)]
fn sigmoid_wide<const FMA: bool>(x: f32) -> f64 {
    logistic_parts::<FMA>(x as f64).0
}

/// `x * sigmoid(x)`.
///
/// The scalar form this replaces was `x / (1 + exp(-x))`, which overflows: at
/// `x = -100`, `exp(-x)` is infinite in float32, so it returned `-0` where
/// -3.72e-42 is perfectly representable. `e/(e+1)` never forms that reciprocal
/// and gets the tail right.
#[inline(always)]
fn silu_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let (s, _) = logistic_parts::<FMA>(xd);
    // Below the clamp the product has underflowed float32 anyway, so the answer
    // is a zero of `x`'s sign -- which is also the limit at `x = -inf`, where
    // the product would be `-inf * 0`.
    if xd < -LOGISTIC_LIMIT {
        0.0f64.copysign(xd)
    } else if xd.abs() < TINY_HALF {
        half_above(xd)
    } else {
        xd * s
    }
}

/// `d/dx [x*sigmoid(x)] = s * (1 + x*(1 - s))`, times the incoming gradient.
#[inline(always)]
fn silu_backward_wide<const FMA: bool>(x: f32, gout: f32) -> f64 {
    let xd = x as f64;
    let (s, one_minus_s) = logistic_parts::<FMA>(xd);
    // Outside the clamp the derivative is its limit, a negative zero below --
    // `x e^x` far below float32's range -- and 1 above; the clamped `1 - s`
    // is a floor an infinite `x` would scale to infinity.
    let local = if xd < -LOGISTIC_LIMIT {
        -0.0
    } else if xd > LOGISTIC_LIMIT {
        1.0
    } else {
        s * fma_or::<FMA>(xd, one_minus_s, 1.0)
    };
    // About the slope's zero `1 + x (1 - s)` cancels: there it is its series.
    let (near, series) = slope_zeros::SILU.near_f32::<FMA>(xd);
    (if near { series } else { local }) * gout as f64
}

/// `t = exp(-k|x|)` for the logistic-shaped slopes below, by the reduction
/// every kernel here shares. Past `-LOGISTIC_LIMIT` it is below anything a
/// float32 slope can show, and a NaN passes through.
#[inline(always)]
fn tail_exp<const FMA: bool>(scaled: f64) -> f64 {
    let v = if scaled < -LOGISTIC_LIMIT {
        -LOGISTIC_LIMIT
    } else {
        scaled
    };
    let (two_pow_n, r) = reduce_exp::<FMA>(v);
    two_pow_n * (1.0 + expm1_poly::<FMA>(r))
}

/// `(e^v, e^v - 1)` for `v <= 0`, each to a few float64 ulps, from one
/// reduction: neither is formed from the other, which would cancel -- the
/// second from the first near `v = 0`, the first from the second far below
/// it. Unlike [`tail_exp`], whose slopes are rounded to float32, nothing is
/// clamped short of where float64 itself runs out: below -708, where `2^n`
/// would leave the normal range, `e^v` is `e^(v/2)` squared, zero from -1416
/// on, where `e^v - 1` is -1. A NaN passes through both.
#[inline(always)]
pub(crate) fn exp_below_zero(v: f64) -> (f64, f64) {
    let far = v < -708.0;
    let w = if far { (0.5 * v).max(-708.0) } else { v };
    let (two_pow_n, r) = reduce_exp::<false>(w);
    let p = expm1_poly::<false>(r);
    let e = fma_or::<false>(two_pow_n, p, two_pow_n);
    if far {
        (e * e, -1.0)
    } else {
        (e, fma_or::<false>(two_pow_n, p, two_pow_n - 1.0))
    }
}

/// `e^v` for `v <= 0` as `(m, n)`, `e^v = m 2^n` with `m` within a factor of
/// two of one, however far below float64's range `e^v` lies: the reduction
/// of [`exp_below_zero`] without the power of two it builds, which leaves the
/// normal range below -708. It is for a factor whose product with others
/// comes back into the range, to be rounded once there. Below `-10^5`, where
/// no product of floats does, it is `(0, 0)`; a NaN's is `(NaN, 0)`.
pub(crate) fn exp_split(v: f64) -> (f64, i32) {
    if v.is_nan() || v < -1e5 {
        return (if v.is_nan() { v } else { 0.0 }, 0);
    }
    let n = fma_or::<false>(v, LOG2E, MAGIC) - MAGIC;
    let r = fma_or::<false>(-n, LN2_LO, fma_or::<false>(-n, LN2_HI, v));
    (1.0 + expm1_poly::<false>(r), n as i32)
}

/// `d/dx tanh(x) = 4t / (1 + t)^2` for `t = exp(-2|x|)`, times the incoming
/// gradient: of the input, with no difference of numbers near one in it.
#[inline(always)]
fn tanh_backward_wide<const FMA: bool>(x: f32, gout: f32) -> f64 {
    let t = tail_exp::<FMA>(-2.0 * (x as f64).abs());
    let u = 1.0 + t;
    4.0 * t / (u * u) * gout as f64
}

/// `d/dx sigmoid(x) = t / (1 + t)^2` for `t = exp(-|x|)`, times the incoming
/// gradient.
#[inline(always)]
fn sigmoid_backward_wide<const FMA: bool>(x: f32, gout: f32) -> f64 {
    let t = tail_exp::<FMA>(-(x as f64).abs());
    let u = 1.0 + t;
    t / (u * u) * gout as f64
}

/// Past this `mish(x)` is `x` and its slope 1, to within float64: the factor
/// `tanh(softplus(x))` is short of one by `2 exp(-2x)`, 8.5e-18 here.
const MISH_UPPER: f64 = 20.0;

/// `e = exp(x)` and `n = e (e + 2)`, the two quantities both halves of `mish`
/// are written in: `tanh(softplus(x)) = n / (n + 2)`.
#[inline(always)]
fn mish_parts<const FMA: bool>(xd: f64) -> (f64, f64) {
    let (two_pow_n, r) = reduce_exp::<FMA>(xd.clamp(-LOGISTIC_LIMIT, MISH_UPPER));
    let e = two_pow_n * (1.0 + expm1_poly::<FMA>(r));
    (e, e * (e + 2.0))
}

/// `x * tanh(softplus(x))`, evaluated in float64 and rounded once.
///
/// The scalar form this replaces evaluated the same ratio in float32, where
/// `exp(x)` goes subnormal below -87 and has a bit or two left by -103: the
/// answer there, about `x e^x`, came out a quarter low at -103 and zero at
/// -104, where -7.1e-44 is representable. In float64 `e` keeps its digits all
/// the way down to where the product underflows float32.
#[inline(always)]
fn mish_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let (_, n) = mish_parts::<FMA>(xd);
    // Below the clamp the product has underflowed float32, so the answer is a
    // zero of `x`'s sign -- the limit at `-inf` too, where it would be
    // `-inf * 0`. Above it the factor is 1. NaN fails both tests and stays NaN.
    if xd > MISH_UPPER {
        xd
    } else if xd < -LOGISTIC_LIMIT {
        0.0f64.copysign(xd)
    } else {
        xd * (n / (n + 2.0))
    }
}

/// `d/dx mish(x) = tanh(sp) + x sech^2(sp) sigmoid(x)`, with `sp = softplus(x)`,
/// times the incoming gradient; through the same `n` the value uses,
/// `sech^2(sp) = 4 (n + 1) / (n + 2)^2` and `sigmoid(x) = e / (e + 1)`.
#[inline(always)]
fn mish_backward_wide<const FMA: bool>(x: f32, gout: f32) -> f64 {
    let xd = x as f64;
    let (e, n) = mish_parts::<FMA>(xd);
    let d = n + 2.0;
    // The limits outside the clamp: 1 above, and below a negative zero --
    // `x e^x`, far below float32's range -- where the formula would form
    // `inf * 0` at an infinite `x`.
    let local = if xd > MISH_UPPER {
        1.0
    } else if xd < -LOGISTIC_LIMIT {
        -0.0
    } else {
        n / d + xd * (4.0 * (n + 1.0) / (d * d)) * (e / (e + 1.0))
    };
    // About the slope's zero its two terms cancel: there it is its series.
    let (near, series) = slope_zeros::MISH.near_f32::<FMA>(xd);
    (if near { series } else { local }) * gout as f64
}

/// [`mish_backward_wide`] narrowed for one element, for a caller whose loop is
/// not one of the dispatched blocks; beside a float32 halfway point, the
/// float32 nearest the exact product.
#[inline(always)]
pub(crate) fn mish_backward_f32(x: f32, gout: f32) -> f32 {
    narrowed_near(mish_backward_wide::<false>(x, gout), || {
        activation_slope_f32(x, gout, Activation::Mish)
    })
}

// ---------------------------------------------------------------------------
// trig: sin, cos, tan
// ---------------------------------------------------------------------------

/// `2/pi`, and `pi/2` split three ways.
///
/// Each part carries at most 33 significant bits, so `n * PIO2_k` is exact for
/// every `|n| < 2^20` the reduction produces, and the three together represent
/// `pi/2` to within 1e-37. That is what lets `x - n*pi/2` be computed without
/// losing the cancellation: at `x ~ 2^20` the subtraction discards 20 bits, and
/// there has to be something below them.
const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
const PIO2_0: f64 = 1.5707963267341256;
const PIO2_1: f64 = 6.077100506303966e-11;
const PIO2_2: f64 = 2.0222662487959506e-21;

/// Above this the three-part split runs out of exactness. Those elements are
/// handed to the exact value instead -- see [`beyond_reach`].
const TRIG_LIMIT: f32 = 1048576.0; // 2^20

/// `y`, or past [`TRIG_LIMIT`] in size -- and at the infinities -- `1 +
/// 2^-24`, a float32 halfway point, which [`near_halfway`] always marks: so
/// that the checked kernel takes those lanes from the exact value, whose
/// reduction is good for every float.
#[inline(always)]
fn beyond_reach(x: f32, y: f64) -> f64 {
    if x.abs() >= TRIG_LIMIT {
        1.0 + 1.0 / 16_777_216.0
    } else {
        y
    }
}

/// `sin(r)/r` and `cos(r)` for |r| <= pi/4, as polynomials in `t = r*r`.
#[inline(always)]
fn sin_cos_poly<const FMA: bool>(r: f64, t: f64) -> (f64, f64) {
    const S1: f64 = -1.0 / 6.0;
    const S2: f64 = 1.0 / 120.0;
    const S3: f64 = -1.0 / 5040.0;
    const S4: f64 = 1.0 / 362880.0;
    const S5: f64 = -1.0 / 39916800.0;
    const S6: f64 = 1.0 / 6227020800.0;
    const S7: f64 = -1.0 / 1307674368000.0;
    const S8: f64 = 1.0 / 355687428096000.0;
    const C1: f64 = -1.0 / 2.0;
    const C2: f64 = 1.0 / 24.0;
    const C3: f64 = -1.0 / 720.0;
    const C4: f64 = 1.0 / 40320.0;
    const C5: f64 = -1.0 / 3628800.0;
    const C6: f64 = 1.0 / 479001600.0;
    const C7: f64 = -1.0 / 87178291200.0;
    const C8: f64 = 1.0 / 20922789888000.0;
    const C9: f64 = -1.0 / 6402373705728000.0;

    let t2 = t * t;
    let t4 = t2 * t2;
    // sin: r * (1 + t*Ps(t)), Ps degree 7, Estrin
    let a0 = fma_or::<FMA>(t, S2, S1);
    let a1 = fma_or::<FMA>(t, S4, S3);
    let a2 = fma_or::<FMA>(t, S6, S5);
    let a3 = fma_or::<FMA>(t, S8, S7);
    let ps = fma_or::<FMA>(t4, fma_or::<FMA>(t2, a3, a2), fma_or::<FMA>(t2, a1, a0));
    let s = r * fma_or::<FMA>(t, ps, 1.0);
    // cos: 1 + t*Pc(t), Pc degree 8, Estrin
    let b0 = fma_or::<FMA>(t, C2, C1);
    let b1 = fma_or::<FMA>(t, C4, C3);
    let b2 = fma_or::<FMA>(t, C6, C5);
    let b3 = fma_or::<FMA>(t, C8, C7);
    let pc = fma_or::<FMA>(
        t4,
        fma_or::<FMA>(t4, C9, fma_or::<FMA>(t2, b3, b2)),
        fma_or::<FMA>(t2, b1, b0),
    );
    let c = fma_or::<FMA>(t, pc, 1.0);
    (s, c)
}

/// `(sin(r)/., cos(r), quadrant)` after reducing `x` mod pi/2.
#[inline(always)]
fn reduce_trig<const FMA: bool>(xd: f64) -> (f64, f64, u64) {
    let z = fma_or::<FMA>(xd, TWO_OVER_PI, MAGIC);
    let n = z - MAGIC;
    let q = z.to_bits() & 3;
    let r = fma_or::<FMA>(
        -n,
        PIO2_2,
        fma_or::<FMA>(-n, PIO2_1, fma_or::<FMA>(-n, PIO2_0, xd)),
    );
    let (s, c) = sin_cos_poly::<FMA>(r, r * r);
    (s, c, q)
}

/// `sin(x)` in float64, before the checked narrowing.
#[inline(always)]
fn sin_wide<const FMA: bool>(x: f32) -> f64 {
    let (s, c, q) = reduce_trig::<FMA>(x as f64);
    let v = if q & 1 != 0 { c } else { s };
    beyond_reach(x, if q & 2 != 0 { -v } else { v })
}

/// `cos(x)` in float64, before the checked narrowing.
#[inline(always)]
fn cos_wide<const FMA: bool>(x: f32) -> f64 {
    let (s, c, q) = reduce_trig::<FMA>(x as f64);
    let v = if q & 1 != 0 { s } else { c };
    // cos leads sin by one quadrant: negate on q in {1,2}
    beyond_reach(x, if ((q + 1) & 2) != 0 { -v } else { v })
}

/// `tan(x)` in float64, before the checked narrowing.
#[inline(always)]
fn tan_wide<const FMA: bool>(x: f32) -> f64 {
    let (s, c, q) = reduce_trig::<FMA>(x as f64);
    beyond_reach(x, if q & 1 != 0 { -c / s } else { s / c })
}

// ---------------------------------------------------------------------------
// arctangent
// ---------------------------------------------------------------------------

/// The breakpoints the reduction folds around, `tan(pi/8)` and `tan(3pi/8)`.
///
/// They are what makes one polynomial cover the whole line: every argument
/// lands inside `[-tan(pi/8), tan(pi/8)]` after the fold, where a short
/// series is enough.
const ATAN_LO: f64 = 0.414_213_562_373_095_1;
const ATAN_HI: f64 = 2.414_213_562_373_095;

/// `atan(w)/w` for `u = w^2` in `[0, tan(pi/8)^2]`.
///
/// Chebyshev-fitted rather than truncated from the Taylor series: the series
/// needs twenty-four terms for this accuracy on this interval and the fit
/// needs eleven. Worst error over the interval is 1.3e-18, three orders below
/// a float64 ulp, so the float32 handed back is the correctly rounded one.
///
/// The leading `w` stays outside, as it does in `expm1_poly`: folding it in
/// would round it against terms it dominates as `w -> 0`.
#[inline(always)]
fn atan_poly<const FMA: bool>(u: f64) -> f64 {
    let mut p = -0.017_805_397_205_419_446;
    p = fma_or::<FMA>(p, u, 0.037_965_257_453_865_93);
    p = fma_or::<FMA>(p, u, -0.050_351_024_566_015_52);
    p = fma_or::<FMA>(p, u, 0.058_468_782_973_308_72);
    p = fma_or::<FMA>(p, u, -0.066_629_518_136_291_91);
    p = fma_or::<FMA>(p, u, 0.076_920_453_309_022_25);
    p = fma_or::<FMA>(p, u, -0.090_908_968_090_640_27);
    p = fma_or::<FMA>(p, u, 0.111_111_107_449_196_58);
    p = fma_or::<FMA>(p, u, -0.142_857_142_792_502_45);
    p = fma_or::<FMA>(p, u, 0.199_999_999_999_408_93);
    p = fma_or::<FMA>(p, u, -0.333_333_333_333_331_2);
    fma_or::<FMA>(p, u, 1.0)
}

/// `atan` for one float32.
///
/// One division for the whole reduction. The three cases each want a
/// different quotient -- `-1/a` above `tan(3pi/8)`, `(a-1)/(a+1)` above
/// `tan(pi/8)`, and `a` itself below -- so the numerator and denominator are
/// selected and divided once, rather than dividing inside each branch and
/// making the vectorized form pay for all of them.
///
/// No special cases. An infinity divides to a signed zero and leaves the
/// `pi/2` the fold added; a NaN fails both comparisons and comes through the
/// arithmetic as a NaN; and `copysign` rather than a test on the sign is what
/// carries `-0.0` through to `-0.0`. In float64, before the checked
/// narrowing.
#[inline(always)]
fn atan_wide<const FMA: bool>(x: f32) -> f64 {
    atan_core::<FMA>(x as f64)
}

/// [`atan_wide`] of a float64, so `atan2` can reuse it on a quotient.
#[inline(always)]
fn atan_core<const FMA: bool>(xd: f64) -> f64 {
    let a = xd.abs();
    let big = a > ATAN_HI;
    let mid = a > ATAN_LO;

    let numerator = if big {
        -1.0
    } else if mid {
        a - 1.0
    } else {
        a
    };
    let denominator = if big {
        a
    } else if mid {
        a + 1.0
    } else {
        1.0
    };
    let base = if big {
        std::f64::consts::FRAC_PI_2
    } else if mid {
        std::f64::consts::FRAC_PI_4
    } else {
        0.0
    };

    let w = numerator / denominator;
    let folded = fma_or::<FMA>(w, atan_poly::<FMA>(w * w), base);
    folded.copysign(xd)
}

/// The angle of `(x, y)` from the positive x-axis, in `(-pi, pi]`.
///
/// `atan(y / x)` plus the quadrant `x < 0` loses. The quotient is formed in
/// float64, where no pair of float32 operands can overflow it -- the widest
/// ratio a float32 pair can ask for is about 1e83 against float64's 1e308 --
/// so the only inputs the arithmetic cannot express are the ones where the
/// quotient itself is meaningless: `x` a zero, where `y / x` is an infinity
/// or a NaN rather than a slope, and both operands infinite, where it is
/// `inf / inf`. [`atan2_needs_scalar`] names exactly those, and the block
/// kernel redoes them afterwards rather than branching per element.
///
/// `pi` carries the sign of `y` rather than being added or subtracted on a
/// test, which is what puts the answer in the right half and keeps
/// `atan2(-0.0, -1.0)` at `-pi`.
#[inline(always)]
fn atan2_wide<const FMA: bool>(y: f32, x: f32) -> f64 {
    let (yd, xd) = (y as f64, x as f64);
    let quadrant = atan_core::<FMA>(yd / xd);
    if xd < 0.0 {
        quadrant + std::f64::consts::PI.copysign(yd)
    } else {
        quadrant
    }
}

/// The real cube root: a guess from the bits, then two Halley steps in
/// float64, with the sign put back.
///
/// This was `exp(log|x| / 3)`, a whole logarithm and a whole exponential for
/// what is a root: 3.78ms over a million float32 on one core. Dividing the
/// exponent field by three gives the root to about five bits, and each Halley
/// step, `y * (y^3 + 2x) / (2y^3 + x)`, triples that -- fifteen, then
/// forty-five, against the twenty-four a float32 needs. It is 1.70ms. What it
/// costs is its two divisions. Narrowed beside a float32 halfway point the
/// root could round the other way from the exact one, which the checked
/// narrowing takes from the exact value instead.
///
/// A subnormal has no exponent field to divide, so it is scaled by 2^24 first,
/// exactly, and its guess by 2^-8, the cube root of that. The guess is taken
/// from the magnitude, and a zero, an infinity or a NaN is handed back as it
/// came, which is its own cube root with its sign.
///
/// Inverting the root instead, `z <- z + z (1 - x z^3) / 3` towards
/// `x^(-1/3)`, needs no division, but it converges quadratically and took four
/// steps to be exact everywhere, which measured 3.7ns an element against these
/// two steps' 2.2 at the AVX2 width.
#[inline(always)]
fn cbrt_wide<const FMA: bool>(x: f32) -> f64 {
    let magnitude = x.abs();
    let tiny = magnitude < f32::MIN_POSITIVE;
    let scaled = if tiny {
        magnitude * 16_777_216.0
    } else {
        magnitude
    };
    let mut y = f32::from_bits(scaled.to_bits() / 3 + 709_958_130) as f64;
    if tiny {
        y *= 1.0 / 256.0;
    }
    let xd = magnitude as f64;
    for _ in 0..2 {
        let cube = y * y * y;
        y = y * (cube + 2.0 * xd) / (2.0 * cube + xd);
    }
    if magnitude == 0.0 || !magnitude.is_finite() {
        f64::from(x)
    } else {
        y.copysign(f64::from(x))
    }
}

/// `x^y` as `exp(y * log(x))` in float64, for the operands where that is
/// what it means.
///
/// `powf` is a `libm` call per element, 1.8ms over a million float32 where the
/// `exp` and `log` kernels it is made of cost 0.23 and 0.32. Composing them
/// costs one of each and a multiply.
///
/// The composition is only *accurate* because the middle is float64. `exp`
/// turns an absolute error in its argument into a relative error in its
/// answer, so the error here is about `|y log x|` times float64's epsilon --
/// and `|y log x|` is at most 88 for any result a float32 can hold, which puts
/// the relative error near 1e-14 against the 6e-8 a float32 needs. In float32
/// the same composition would have none of that headroom, which is why `powf`
/// exists rather than everyone writing this.
///
/// [`pow_needs_scalar`] names the operands this is not: `x` at or below zero,
/// where the logarithm has no answer and the sign of an integer `y` decides
/// one, and either operand infinite or NaN, where IEEE has a table of results
/// rather than a formula. `x^0 = 1` and `1^y = 1` need no help -- the first
/// falls out of `exp(0)` and the second of `log(1) = 0`. Those lanes, and
/// any whose float64 lies near a float32 halfway point, are the exact
/// power's.
#[inline(always)]
fn pow_wide<const FMA: bool>(x: f32, y: f32) -> f64 {
    exp_core::<FMA>(y as f64 * log_core::<FMA, false>(x as f64, 0.0))
}

/// `x^c` for an exponent the whole block shares. See [`pow_wide`].
///
/// The constant arrives already widened, so the multiply is the only thing
/// per element that the two-operand form does not also do.
#[inline(always)]
fn pow_const_wide<const FMA: bool>(x: f32, exponent: f64, _unused: f64) -> f64 {
    exp_core::<FMA>(exponent * log_core::<FMA, false>(x as f64, 0.0))
}

/// The bases [`pow_const_wide`] cannot express. The exponent is checked once
/// by the caller rather than once per element, since it does not vary.
#[inline(always)]
fn pow_const_needs_scalar(x: f32, _exponent: f64) -> bool {
    !(x > 0.0 && x.is_finite())
}

/// The `pow` operands the composition cannot express. See [`pow_wide`].
#[inline(always)]
fn pow_needs_scalar(x: f32, y: f32) -> bool {
    !(x > 0.0 && x.is_finite() && y.is_finite())
}

/// The `atan2` inputs the quotient cannot express. See [`atan2_one`].
#[inline(always)]
fn atan2_needs_scalar(y: f32, x: f32) -> bool {
    x == 0.0 || (!x.is_finite() && !y.is_finite())
}

// ---------------------------------------------------------------------------
// arcsine and arccosine
// ---------------------------------------------------------------------------

/// `(asin(t) - t) / t^3` for `u = t^2` in `[0, 1/4]`.
///
/// One polynomial serves the whole domain because both branches of the
/// reduction land in that interval: see [`asin_half`]. Chebyshev-fitted to a
/// worst error of 9.8e-19 over it.
///
/// The leading `t` stays outside, as it does in `atan_poly`: folding it in
/// would round it against terms it dominates as `t -> 0`.
#[inline(always)]
fn asin_poly<const FMA: bool>(u: f64) -> f64 {
    let mut p = 0.029_612_011_264_955_12;
    p = fma_or::<FMA>(p, u, -0.019_241_671_746_743_04);
    p = fma_or::<FMA>(p, u, 0.019_554_513_336_123_378);
    p = fma_or::<FMA>(p, u, 0.003_044_879_909_455_677_3);
    p = fma_or::<FMA>(p, u, 0.009_319_560_794_767_446);
    p = fma_or::<FMA>(p, u, 0.009_621_842_970_100_282);
    p = fma_or::<FMA>(p, u, 0.011_566_459_612_121_669);
    p = fma_or::<FMA>(p, u, 0.013_963_780_012_203_57);
    p = fma_or::<FMA>(p, u, 0.017_352_816_540_325_496);
    p = fma_or::<FMA>(p, u, 0.022_372_157_443_507_22);
    p = fma_or::<FMA>(p, u, 0.030_381_944_475_532_34);
    p = fma_or::<FMA>(p, u, 0.044_642_857_142_551_895);
    p = fma_or::<FMA>(p, u, 0.075_000_000_000_001_18);
    fma_or::<FMA>(p, u, 0.166_666_666_666_666_66)
}

/// The reduction `asin` and `acos` share: the series value `v` and which
/// branch produced it.
///
/// Below a half the series is evaluated at `|x|` itself. Above it the
/// half-angle identity `asin(a) = pi/2 - 2*asin(sqrt((1-a)/2))` moves the
/// argument back down -- and `(1-a)/2` is at most a quarter there, which is
/// exactly the interval `x^2` occupies on the other branch. That is why one
/// polynomial covers both, and why the square root is the only extra
/// operation the fold costs.
///
/// An `|x|` above one makes `(1-a)/2` negative, so the square root is NaN and
/// the NaN carries through -- which is the answer outside the domain, with no
/// test for it.
#[inline(always)]
fn asin_half<const FMA: bool>(a: f64) -> (f64, bool) {
    let big = a > 0.5;
    let u = if big { (1.0 - a) * 0.5 } else { a * a };
    let s = if big { u.sqrt() } else { a };
    // `s * u` is `s^3` either way: above the fold `u` is `s^2` by
    // construction, and below it `u` is `a^2` and `s` is `a`.
    (fma_or::<FMA>(s * u, asin_poly::<FMA>(u), s), big)
}

/// `asin(x)` in float64, before the checked narrowing.
#[inline(always)]
fn asin_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let (v, big) = asin_half::<FMA>(xd.abs());
    let r = if big {
        std::f64::consts::FRAC_PI_2 - 2.0 * v
    } else {
        v
    };
    r.copysign(xd)
}

/// `acos`, taken from the same reduction rather than as `pi/2 - asin(x)`.
///
/// That subtraction is where `acos` loses its accuracy near `x = 1`: both
/// sides are close to `pi/2` and the difference is small, so the leading
/// digits cancel. The half-angle branch hands back the small answer directly
/// as `2v`, with nothing to cancel. In float64, before the checked narrowing.
#[inline(always)]
fn acos_wide<const FMA: bool>(x: f32) -> f64 {
    let xd = x as f64;
    let (v, big) = asin_half::<FMA>(xd.abs());
    if big {
        if xd < 0.0 {
            std::f64::consts::PI - 2.0 * v
        } else {
            2.0 * v
        }
    } else {
        std::f64::consts::FRAC_PI_2 - v.copysign(xd)
    }
}

/// Slack about a float32 halfway point, in float64 ulps: each checked
/// kernel's float64 value lies within it of the exact value, which the sweep
/// over every float32 input confirms.
const HALFWAY_SLACK: u64 = 1 << 10;

/// [`HALFWAY_SLACK`] for `erfc`, which forms `1 - erf` below 2 and lies up to
/// some 8000 float64 ulps from the exact value just below it, and for the
/// exact GELU, `x erfc(-x / √2) / 2` from the same `erfc`, up to some 3900.
const ERFC_SLACK: u64 = 1 << 15;

/// What a lane [`near_halfway`] marks holds until its second pass: a NaN no
/// kernel makes.
const UNSURE: f32 = f32::from_bits(0x7fc0_dead);

/// Whether `y`, within `SLACK` float64 ulps of an exact value, may round to
/// another float32 than that value does: within the slack of a float32
/// halfway point -- for a normal float32 the 29 bits narrowing drops near
/// `0x1000_0000`, and below the normal range `y` in least subnormals with a
/// fraction near a half, within four times the slack relative to `y`.
#[inline(always)]
fn near_halfway<const SLACK: u64>(y: f64) -> bool {
    let magnitude = y.abs();
    let dropped = y.to_bits() & 0x1fff_ffff;
    let normal = dropped.wrapping_sub((1 << 28) - SLACK) <= 2 * SLACK;
    let units =
        magnitude * const { (1u64 << 63) as f64 * (1u64 << 63) as f64 * (1u64 << 23) as f64 };
    let fraction = units - units.floor();
    let subnormal = (fraction - 0.5).abs() <= units * const { SLACK as f64 / (1u64 << 50) as f64 };
    if magnitude < f64::from(f32::MIN_POSITIVE) {
        subnormal
    } else {
        normal && magnitude <= f64::MAX
    }
}

/// `wide`, within [`HALFWAY_SLACK`] float64 ulps of an exact value, narrowed
/// to the float32 nearest that value: itself away from every float32
/// halfway point, and from `exact` beside one, or where it is NaN -- `inf *
/// 0` of a slope whose float64 overflowed, say. An infinity is one already:
/// past the float64 range is past float32's.
#[inline(always)]
pub(crate) fn narrowed_near(wide: f64, exact: impl FnOnce() -> f32) -> f32 {
    if near_halfway::<HALFWAY_SLACK>(wide) || wide.is_nan() {
        return exact();
    }
    wide as f32
}

/// Below this `x / 2` is no normal float32: `silu` and the GELUs, `x / 2`
/// and more by some `x^2 / 4`, round there as [`half_above`] does.
const TINY_HALF: f64 = 2.0 * f32::MIN_POSITIVE as f64;

/// `x / 2` moved one float64 step towards `+inf`, narrowed and widened: the
/// float32 nearest a value above `x / 2` by less than any float32 gap there,
/// a tie that `x / 2` alone would leave to the even neighbour. A zero is
/// itself.
#[inline(always)]
fn half_above(x: f64) -> f64 {
    let half = 0.5 * x;
    let bits = half.to_bits();
    let step = f64::from_bits(if half > 0.0 {
        bits + 1
    } else {
        bits.wrapping_sub(1)
    });
    let moved = if half == 0.0 { half } else { step };
    f64::from(moved as f32)
}

/// Each lane [`checked_block_kernel!`] marked, from `exact`.
#[cold]
#[inline(never)]
fn resettle(input: &[f32], out: &mut [MaybeUninit<f32>], exact: fn(f32) -> f32) {
    for (slot, &x) in out.iter_mut().zip(input) {
        // SAFETY: the first pass wrote every element.
        if unsafe { slot.assume_init() }.to_bits() == UNSURE.to_bits() {
            slot.write(exact(x));
        }
    }
}

/// [`resettle`] for a kernel that takes two runtime scalars.
#[cold]
#[inline(never)]
fn resettle_param(
    input: &[f32],
    out: &mut [MaybeUninit<f32>],
    a: f64,
    b: f64,
    exact: fn(f32, f64, f64) -> f32,
) {
    for (slot, &x) in out.iter_mut().zip(input) {
        // SAFETY: the first pass wrote every element.
        if unsafe { slot.assume_init() }.to_bits() == UNSURE.to_bits() {
            slot.write(exact(x, a, b));
        }
    }
}

/// The block loop LLVM vectorizes, plus one compilation of it per
/// instruction set, for a kernel whose float64 value, within
/// [`HALFWAY_SLACK`] ulps of the exact one, is narrowed once: a lane whose
/// value lies near a float32 halfway point, where the narrowing may go the
/// other way from the exact value, is marked in the vectorized pass and
/// taken from `$exact`, the float32 nearest the exact value, in a second pass
/// that only a block holding one makes.
macro_rules! checked_block_kernel {
    ($block:ident, $wide:ident, $avx512:ident, $avx2:ident, $exact:expr) => {
        checked_block_kernel!($block, $wide, $avx512, $avx2, $exact, HALFWAY_SLACK);
    };
    ($block:ident, $wide:ident, $avx512:ident, $avx2:ident, $exact:expr, $slack:expr) => {
        #[inline(always)]
        fn $block<const FMA: bool>(input: &[f32], out: &mut [MaybeUninit<f32>]) {
            debug_assert_eq!(input.len(), out.len());
            let mut unsure = false;
            for (o, &x) in out.iter_mut().zip(input.iter()) {
                let y = $wide::<FMA>(x);
                let near = near_halfway::<{ $slack }>(y);
                unsure |= near;
                o.write(if near { UNSURE } else { y as f32 });
            }
            if unsure {
                resettle(input, out, $exact);
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        fn $avx512(input: &[f32], out: &mut [MaybeUninit<f32>]) {
            $block::<true>(input, out)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        fn $avx2(input: &[f32], out: &mut [MaybeUninit<f32>]) {
            $block::<true>(input, out)
        }
    };
}

/// [`checked_block_kernel!`] for a kernel that takes two runtime scalars,
/// captured once per block and never per element, and marks as well the
/// inputs `$needs` names, which the float64 cannot express.
macro_rules! checked_block_kernel_param {
    ($block:ident, $wide:ident, $avx512:ident, $avx2:ident, $exact:expr) => {
        checked_block_kernel_param!($block, $wide, $avx512, $avx2, $exact, |_, _| false);
    };
    ($block:ident, $wide:ident, $avx512:ident, $avx2:ident, $exact:expr, $needs:expr) => {
        #[inline(always)]
        fn $block<const FMA: bool>(input: &[f32], out: &mut [MaybeUninit<f32>], a: f64, b: f64) {
            debug_assert_eq!(input.len(), out.len());
            let mut unsure = false;
            for (o, &x) in out.iter_mut().zip(input.iter()) {
                let y = $wide::<FMA>(x, a, b);
                let near = near_halfway::<HALFWAY_SLACK>(y) | ($needs)(x, a);
                unsure |= near;
                o.write(if near { UNSURE } else { y as f32 });
            }
            if unsure {
                resettle_param(input, out, a, b, $exact);
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        fn $avx512(input: &[f32], out: &mut [MaybeUninit<f32>], a: f64, b: f64) {
            $block::<true>(input, out, a, b)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        fn $avx2(input: &[f32], out: &mut [MaybeUninit<f32>], a: f64, b: f64) {
            $block::<true>(input, out, a, b)
        }
    };
}

/// The float32 nearest `log2(x)` or `log10(x)`, [`log_scaled_wide`]'s two
/// bases; any other the kernel's own narrowing.
fn log_scaled_exact(x: f32, inv_ln_base: f64, _unused: f64) -> f32 {
    if inv_ln_base == std::f64::consts::LOG2_E {
        activation_value_f32(x, Activation::Log2)
    } else if inv_ln_base == std::f64::consts::LOG10_E {
        activation_value_f32(x, Activation::Log10)
    } else {
        log_scaled_wide::<false>(x, inv_ln_base, 0.0) as f32
    }
}

/// The float32 nearest `elu` or `selu` of `x`, [`scaled_expm1_wide`]'s two
/// functions: a `positive` of one is `elu`'s, `negative` its `alpha`, and any
/// other `selu`'s, whose constants are pairs.
fn scaled_expm1_exact(x: f32, positive: f64, negative: f64) -> f32 {
    let (alpha, scale) = if positive == 1.0 {
        (Pair(negative, 0.0), Pair(1.0, 0.0))
    } else {
        (SELU_ALPHA, SELU_SCALE)
    };
    activation_value_f32(x, Activation::Elu { alpha, scale })
}

/// Dispatch for [`checked_block_kernel_param!`].
macro_rules! dispatch_param {
    ($self:expr, $input:expr, $out:expr, $a:expr, $b:expr,
     $block:ident, $avx512:ident, $avx2:ident) => {{
        // Every block writes through `zip`, so an output longer than its input
        // would keep uninitialized elements that the caller then takes as
        // written. The combinators never pass one; this makes that a checked
        // fact rather than a debug-build one, at one compare per block.
        assert_eq!($input.len(), $out.len(), "kernel block length mismatch");
        match $self.0 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `select` returned this variant only after
            // `is_x86_feature_detected!` confirmed avx512f on this CPU.
            Backend::Avx512 => unsafe { $avx512($input, $out, $a, $b) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above, for avx2 and fma.
            Backend::Avx2Fma => unsafe { $avx2($input, $out, $a, $b) },
            #[cfg(target_arch = "aarch64")]
            Backend::NativeFma => $block::<true>($input, $out, $a, $b),
            Backend::Portable => $block::<false>($input, $out, $a, $b),
        }
    }};
}

/// The two-input form of [`checked_block_kernel!`], for the two-operand
/// kernels and the gradient kernels (saved input and incoming gradient in,
/// gradient out): a pair the float64 `$wide` cannot express, or whose
/// float64 lies near a float32 halfway point, marked in the vectorized pass
/// and taken from `$exact`, the float32 nearest the exact value, in a second
/// pass that only a block holding one makes. A scalar call inside the main
/// loop would scalarize all of it, for pairs that essentially never occur;
/// the second pass is a compare per element over a block still in cache.
macro_rules! checked_block_kernel2 {
    ($block:ident, $wide:ident, $needs:ident, $exact:path, $avx512:ident, $avx2:ident) => {
        #[inline(always)]
        fn $block<const FMA: bool>(lhs: &[f32], rhs: &[f32], out: &mut [MaybeUninit<f32>]) {
            debug_assert_eq!(lhs.len(), out.len());
            debug_assert_eq!(rhs.len(), out.len());
            let mut unsure = false;
            for ((o, &l), &r) in out.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
                let y = $wide::<FMA>(l, r);
                let near = near_halfway::<HALFWAY_SLACK>(y) | $needs(l, r);
                unsure |= near;
                o.write(if near { UNSURE } else { y as f32 });
            }
            if unsure {
                resettle2(lhs, rhs, out, $exact);
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        fn $avx512(lhs: &[f32], rhs: &[f32], out: &mut [MaybeUninit<f32>]) {
            $block::<true>(lhs, rhs, out)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        fn $avx2(lhs: &[f32], rhs: &[f32], out: &mut [MaybeUninit<f32>]) {
            $block::<true>(lhs, rhs, out)
        }
    };
}

/// Each pair [`checked_block_kernel2!`] marked, from `exact`.
#[cold]
#[inline(never)]
fn resettle2(lhs: &[f32], rhs: &[f32], out: &mut [MaybeUninit<f32>], exact: fn(f32, f32) -> f32) {
    for ((slot, &l), &r) in out.iter_mut().zip(lhs).zip(rhs) {
        // SAFETY: the first pass wrote every element.
        if unsafe { slot.assume_init() }.to_bits() == UNSURE.to_bits() {
            slot.write(exact(l, r));
        }
    }
}

/// Dispatch for [`checked_block_kernel2!`].
macro_rules! dispatch2 {
    ($self:expr, $lhs:expr, $rhs:expr, $out:expr, $block:ident, $avx512:ident, $avx2:ident) => {{
        // Every block writes through `zip`, so an output longer than its input
        // would keep uninitialized elements that the caller then takes as
        // written. The combinators never pass one; this makes that a checked
        // fact rather than a debug-build one, at one compare per block.
        assert!(
            $lhs.len() == $out.len() && $rhs.len() == $out.len(),
            "kernel block length mismatch"
        );
        match $self.0 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `select` returned this variant only after
            // `is_x86_feature_detected!` confirmed avx512f on this CPU.
            Backend::Avx512 => unsafe { $avx512($lhs, $rhs, $out) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above, for avx2 and fma.
            Backend::Avx2Fma => unsafe { $avx2($lhs, $rhs, $out) },
            #[cfg(target_arch = "aarch64")]
            Backend::NativeFma => $block::<true>($lhs, $rhs, $out),
            Backend::Portable => $block::<false>($lhs, $rhs, $out),
        }
    }};
}

checked_block_kernel!(
    tanh_block,
    tanh_wide,
    tanh_block_avx512,
    tanh_block_avx2,
    |x| activation_value_f32(x, Activation::Tanh)
);
checked_block_kernel!(erf_block, erf_wide, erf_block_avx512, erf_block_avx2, |x| {
    activation_value_f32(x, Activation::Erf)
});
checked_block_kernel!(
    erfc_block,
    erfc_wide,
    erfc_block_avx512,
    erfc_block_avx2,
    |x| activation_value_f32(x, Activation::Erfc),
    ERFC_SLACK
);
checked_block_kernel!(log_block, log_wide, log_block_avx512, log_block_avx2, |x| {
    activation_value_f32(x, Activation::Ln)
});
checked_block_kernel!(
    log1p_block,
    log1p_wide,
    log1p_block_avx512,
    log1p_block_avx2,
    |x| activation_value_f32(x, Activation::Ln1p)
);
checked_block_kernel!(
    asinh_block,
    asinh_wide,
    asinh_block_avx512,
    asinh_block_avx2,
    |x| activation_value_f32(x, Activation::Asinh)
);
checked_block_kernel!(
    atanh_block,
    atanh_wide,
    atanh_block_avx512,
    atanh_block_avx2,
    |x| activation_value_f32(x, Activation::Atanh)
);
checked_block_kernel!(
    cbrt_block,
    cbrt_wide,
    cbrt_block_avx512,
    cbrt_block_avx2,
    |x| activation_value_f32(x, Activation::Cbrt)
);
checked_block_kernel_param!(
    pow_const_block,
    pow_const_wide,
    pow_const_block_avx512,
    pow_const_block_avx2,
    |x, exponent, _| pow_rounded_f32(f64::from(x), exponent),
    pow_const_needs_scalar
);
checked_block_kernel2!(
    pow_block,
    pow_wide,
    pow_needs_scalar,
    pow_value_f32,
    pow_block_avx512,
    pow_block_avx2
);
checked_block_kernel2!(
    atan2_block,
    atan2_wide,
    atan2_needs_scalar,
    atan2_value_f32,
    atan2_block_avx512,
    atan2_block_avx2
);
/// The float32 nearest `log(e^a + e^b)`, for the kernel's lanes in doubt.
#[cold]
fn logaddexp_exact(a: f64, b: f64) -> f32 {
    crate::ops::arithmetic::exact_sum::logaddexp_of::<f32>(a, b, true)
}

/// The float32 nearest `log2(2^a + 2^b)`, for the kernel's lanes in doubt.
#[cold]
fn logaddexp2_exact(a: f64, b: f64) -> f32 {
    crate::ops::arithmetic::exact_sum::logaddexp_of::<f32>(a, b, false)
}

log_add_exp_kernel!(
    logaddexp_block,
    1.0,
    1.0,
    logaddexp_exact,
    logaddexp_block_avx512,
    logaddexp_block_avx2
);
log_add_exp_kernel!(
    logaddexp2_block,
    std::f64::consts::LN_2,
    LOG2E,
    logaddexp2_exact,
    logaddexp2_block_avx512,
    logaddexp2_block_avx2
);
checked_block_kernel!(
    acosh_block,
    acosh_wide,
    acosh_block_avx512,
    acosh_block_avx2,
    |x| activation_value_f32(x, Activation::Acosh)
);
checked_block_kernel!(
    sigmoid_block,
    sigmoid_wide,
    sigmoid_block_avx512,
    sigmoid_block_avx2,
    |x| activation_value_f32(x, Activation::Sigmoid)
);
checked_block_kernel!(
    silu_block,
    silu_wide,
    silu_block_avx512,
    silu_block_avx2,
    |x| activation_value_f32(x, Activation::Silu)
);
checked_block_kernel!(
    mish_block,
    mish_wide,
    mish_block_avx512,
    mish_block_avx2,
    |x| activation_value_f32(x, Activation::Mish)
);
checked_block_kernel!(sin_block, sin_wide, sin_block_avx512, sin_block_avx2, |x| {
    activation_value_f32(x, Activation::Sin)
});
checked_block_kernel!(cos_block, cos_wide, cos_block_avx512, cos_block_avx2, |x| {
    activation_value_f32(x, Activation::Cos)
});
checked_block_kernel!(tan_block, tan_wide, tan_block_avx512, tan_block_avx2, |x| {
    activation_value_f32(x, Activation::Tan)
});
checked_block_kernel_param!(
    softplus_block,
    softplus_wide,
    softplus_block_avx512,
    softplus_block_avx2,
    |x, beta, threshold| activation_value_f32(x, Activation::Softplus { beta, threshold })
);
checked_block_kernel_param!(
    log_scaled_block,
    log_scaled_wide,
    log_scaled_block_avx512,
    log_scaled_block_avx2,
    log_scaled_exact
);
checked_block_kernel_param!(
    pow_base_block,
    pow_base_wide,
    pow_base_block_avx512,
    pow_base_block_avx2,
    |y, _, base| pow_rounded_f32(base, f64::from(y))
);
checked_block_kernel!(
    exp2_block,
    exp2_wide,
    exp2_block_avx512,
    exp2_block_avx2,
    |x| activation_value_f32(x, Activation::Exp2)
);
checked_block_kernel!(exp_block, exp_wide, exp_block_avx512, exp_block_avx2, |x| {
    activation_value_f32(x, Activation::Exp)
});
checked_block_kernel!(
    atan_block,
    atan_wide,
    atan_block_avx512,
    atan_block_avx2,
    |x| activation_value_f32(x, Activation::Atan)
);
checked_block_kernel!(
    asin_block,
    asin_wide,
    asin_block_avx512,
    asin_block_avx2,
    |x| activation_value_f32(x, Activation::Asin)
);
checked_block_kernel!(
    acos_block,
    acos_wide,
    acos_block_avx512,
    acos_block_avx2,
    |x| activation_value_f32(x, Activation::Acos)
);
checked_block_kernel!(
    neg_log_sigmoid_block,
    neg_log_sigmoid_wide,
    neg_log_sigmoid_block_avx512,
    neg_log_sigmoid_block_avx2,
    |x| -activation_value_f32(x, Activation::LogSigmoid)
);
checked_block_kernel!(
    expm1_block,
    expm1_wide,
    expm1_block_avx512,
    expm1_block_avx2,
    |x| activation_value_f32(x, Activation::Expm1)
);
checked_block_kernel_param!(
    scaled_expm1_block,
    scaled_expm1_wide,
    scaled_expm1_block_avx512,
    scaled_expm1_block_avx2,
    scaled_expm1_exact
);
checked_block_kernel!(
    sinh_block,
    sinh_wide,
    sinh_block_avx512,
    sinh_block_avx2,
    |x| activation_value_f32(x, Activation::Sinh)
);
checked_block_kernel!(
    cosh_block,
    cosh_wide,
    cosh_block_avx512,
    cosh_block_avx2,
    |x| activation_value_f32(x, Activation::Cosh)
);
checked_block_kernel!(
    gelu_erf_block,
    gelu_erf_wide,
    gelu_erf_block_avx512,
    gelu_erf_block_avx2,
    |x| activation_value_f32(x, Activation::Gelu),
    ERFC_SLACK
);
checked_block_kernel!(
    gelu_tanh_block,
    gelu_tanh_wide,
    gelu_tanh_block_avx512,
    gelu_tanh_block_avx2,
    |x| activation_value_f32(x, Activation::GeluTanh)
);
/// A gradient kernel's float64 needs a scalar call beside a halfway point,
/// and against an infinite incoming gradient: the product is then the
/// slope's sign, or NaN against its limit of zero at an infinite `x`, where
/// the kernels' tails -- clamped zeros, or the least of their exponentials
/// -- gave NaN or an infinity.
#[inline(always)]
fn slope_needs_scalar(_x: f32, gout: f32) -> bool {
    gout.is_infinite()
}

/// The float32 nearest `g f'(x)` for the gradient kernels' rare lanes, one
/// path for each `f`.
macro_rules! slope_f32 {
    ($($name:ident = $kind:expr),* $(,)?) => {$(
        #[cold]
        #[inline(never)]
        fn $name(x: f32, gout: f32) -> f32 {
            activation_slope_f32(x, gout, $kind)
        }
    )*};
}

slope_f32!(
    tanh_slope_f32 = Activation::Tanh,
    sigmoid_slope_f32 = Activation::Sigmoid,
    silu_slope_f32 = Activation::Silu,
    gelu_erf_slope_f32 = Activation::Gelu,
    gelu_tanh_slope_f32 = Activation::GeluTanh,
);

checked_block_kernel2!(
    tanh_backward_block,
    tanh_backward_wide,
    slope_needs_scalar,
    tanh_slope_f32,
    tanh_backward_block_avx512,
    tanh_backward_block_avx2
);
checked_block_kernel2!(
    sigmoid_backward_block,
    sigmoid_backward_wide,
    slope_needs_scalar,
    sigmoid_slope_f32,
    sigmoid_backward_block_avx512,
    sigmoid_backward_block_avx2
);
checked_block_kernel2!(
    silu_backward_block,
    silu_backward_wide,
    slope_needs_scalar,
    silu_slope_f32,
    silu_backward_block_avx512,
    silu_backward_block_avx2
);
checked_block_kernel2!(
    gelu_erf_backward_block,
    gelu_erf_backward_wide,
    slope_needs_scalar,
    gelu_erf_slope_f32,
    gelu_erf_backward_block_avx512,
    gelu_erf_backward_block_avx2
);
checked_block_kernel2!(
    gelu_tanh_backward_block,
    gelu_tanh_backward_wide,
    slope_needs_scalar,
    gelu_tanh_slope_f32,
    gelu_tanh_backward_block_avx512,
    gelu_tanh_backward_block_avx2
);

/// `a * b - product`, exactly, for the rounded `product = a * b` of two
/// floats whose product's error is itself a float.
///
/// With a fused multiply the error is one instruction. Without one, each
/// factor is split into two halves of 26 bits, whose products with each other
/// are exact, and the error is assembled from those, in the one copy of that
/// every caller shares.
#[inline(always)]
pub(crate) fn product_error<const FMA: bool>(a: f64, b: f64, product: f64) -> f64 {
    if FMA {
        return a.mul_add(b, -product);
    }
    crate::ops::arithmetic::rounded_once::product_error(a, b, product)
}

/// `x^3` in float64, as near correctly rounded as no input can tell apart.
///
/// `x * x * x` rounds twice, and a quarter of all inputs came back an ulp from
/// the float nearest their cube. The error of each product is recovered
/// exactly and added back before the last rounding, which leaves the sum
/// within about 2^-104 of the exact cube, against the 2^-53 a correctly
/// rounded one may be off by.
///
/// The recovery is exact only while each error is a float, which fails for a
/// cube below about 2^-970. Such an `x` is scaled up by 2^200 first, exactly,
/// and its cube down by 2^-600, which is exact while the cube is a normal
/// float. A subnormal one is not: scaled down after its own rounding it rounds
/// again, onto a grid nearly as fine, and 25 in 4000 came back a step off.
/// Those are rounded once, onto that grid, from the unrounded sum. An infinite
/// or NaN cube is already exact, and so is a zero one, whose sign the
/// compensating sum would lose.
#[inline(always)]
fn cube_one<const FMA: bool>(x: f64) -> f64 {
    // 2^-300, 2^200 and 2^-600, by their exponent fields.
    const TINY: f64 = f64::from_bits((1023 - 300) << 52);
    const UP: f64 = f64::from_bits((1023 + 200) << 52);
    const DOWN: f64 = f64::from_bits((1023 - 600) << 52);
    // The smallest normal float scaled up by 2^600, whose ulp is the
    // subnormals' spacing scaled the same way, 2^-474; and half that spacing.
    const SUBNORMAL: f64 = f64::from_bits((1023 - 422) << 52);
    const STEP: f64 = f64::from_bits((1023 - 474) << 52);
    const HALF_STEP: f64 = f64::from_bits((1023 - 475) << 52);
    let tiny = x.abs() < TINY;
    let x = if tiny { x * UP } else { x };
    let square = x * x;
    let cube = square * x;
    let low = fma_or::<FMA>(
        product_error::<FMA>(x, x, square),
        x,
        product_error::<FMA>(square, x, cube),
    );
    let exact = if cube.is_finite() && cube != 0.0 {
        cube + low
    } else {
        cube
    };
    // On the subnormal grid: adding `SUBNORMAL` leaves the magnitude's
    // rounding to that grid, and the remainder, with `low`, says whether the
    // exact cube is nearer the next point. No cube of a float is a tie.
    let magnitude = cube.abs();
    let towards = if cube < 0.0 { -low } else { low };
    let on_grid = (magnitude + SUBNORMAL) - SUBNORMAL;
    let rest = (magnitude - on_grid) + towards;
    let on_grid = if rest > HALF_STEP {
        on_grid + STEP
    } else if rest < -HALF_STEP {
        on_grid - STEP
    } else {
        on_grid
    };
    let subnormal = (on_grid * DOWN).copysign(cube);
    if !tiny {
        exact
    } else if magnitude < SUBNORMAL {
        subnormal
    } else {
        exact * DOWN
    }
}

#[inline(always)]
fn cube_f64_block<const FMA: bool>(input: &[f64], out: &mut [MaybeUninit<f64>]) {
    debug_assert_eq!(input.len(), out.len());
    for (o, &x) in out.iter_mut().zip(input.iter()) {
        o.write(cube_one::<FMA>(x));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn cube_f64_block_avx512(input: &[f64], out: &mut [MaybeUninit<f64>]) {
    cube_f64_block::<true>(input, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn cube_f64_block_avx2(input: &[f64], out: &mut [MaybeUninit<f64>]) {
    cube_f64_block::<true>(input, out)
}

/// Dispatch one selected backend to the right compilation of a kernel.
macro_rules! dispatch {
    ($self:expr, $input:expr, $out:expr, $block:ident, $avx512:ident, $avx2:ident) => {{
        // Every block writes through `zip`, so an output longer than its input
        // would keep uninitialized elements that the caller then takes as
        // written. The combinators never pass one; this makes that a checked
        // fact rather than a debug-build one, at one compare per block.
        assert_eq!($input.len(), $out.len(), "kernel block length mismatch");
        match $self.0 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `select` returned this variant only after
            // `is_x86_feature_detected!` confirmed avx512f on this CPU.
            Backend::Avx512 => unsafe { $avx512($input, $out) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above, for avx2 and fma.
            Backend::Avx2Fma => unsafe { $avx2($input, $out) },
            #[cfg(target_arch = "aarch64")]
            Backend::NativeFma => $block::<true>($input, $out),
            Backend::Portable => $block::<false>($input, $out),
        }
    }};
}

/// Which compilation of the block kernels this CPU gets. Resolved once per
/// operation by [`F32Kernel::select`], not once per element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    /// aarch64 has FMA and 128-bit vectors in its baseline, so the portable
    /// body already vectorizes there; it just needs `mul_add` turned on.
    #[cfg(target_arch = "aarch64")]
    NativeFma,
    /// No known-good hardware FMA: plain multiply and add, and whatever the
    /// baseline target offers for vector width.
    Portable,
}

/// A selected set of float32 kernels. One `select` covers every operation
/// here, so a caller that needs two of them pays for detection once.
#[derive(Clone, Copy, Debug)]
pub(crate) struct F32Kernel(Backend);

impl F32Kernel {
    /// Pick the widest kernel the host supports.
    pub(crate) fn select() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let caps = crate::ops::simd::simd_capabilities();
            if caps.avx512 {
                return Self(Backend::Avx512);
            }
            // AVX2 without FMA exists (early VIA parts); `mul_add` would then
            // be a `libm` call, so check for it rather than assuming.
            if caps.avx2 && is_x86_feature_detected!("fma") {
                return Self(Backend::Avx2Fma);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            return Self(Backend::NativeFma);
        }
        #[allow(unreachable_code)]
        Self(Backend::Portable)
    }

    /// Write `tanh(input[i])` into every element of `out`.
    ///
    /// On return every element of `out` has been initialized, which is what
    /// [`crate::ops::map::unary_map_blocks_threshold`] requires of it. The
    /// same holds for the other three.
    #[inline]
    pub(crate) fn tanh(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            tanh_block,
            tanh_block_avx512,
            tanh_block_avx2
        )
    }

    /// Write `erf(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn erf(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            erf_block,
            erf_block_avx512,
            erf_block_avx2
        )
    }

    /// Write `sin(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn sin(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            sin_block,
            sin_block_avx512,
            sin_block_avx2
        )
    }

    /// Write `cos(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn cos(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            cos_block,
            cos_block_avx512,
            cos_block_avx2
        )
    }

    /// Write `tan(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn tan(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            tan_block,
            tan_block_avx512,
            tan_block_avx2
        )
    }

    /// Write `sigmoid(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn sigmoid(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            sigmoid_block,
            sigmoid_block_avx512,
            sigmoid_block_avx2
        )
    }

    /// Write `x * sigmoid(x)` for every element into `out`.
    #[inline]
    pub(crate) fn silu(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            silu_block,
            silu_block_avx512,
            silu_block_avx2
        )
    }

    /// Write `x * tanh(softplus(x))` for every element into `out`.
    #[inline]
    pub(crate) fn mish(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            mish_block,
            mish_block_avx512,
            mish_block_avx2
        )
    }

    /// Write the tanh gradient for `input`, scaled by `grad`, into `out`.
    #[inline]
    pub(crate) fn tanh_backward(self, input: &[f32], grad: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch2!(
            self,
            input,
            grad,
            out,
            tanh_backward_block,
            tanh_backward_block_avx512,
            tanh_backward_block_avx2
        )
    }

    /// Write the sigmoid gradient for `input`, scaled by `grad`, into `out`.
    #[inline]
    pub(crate) fn sigmoid_backward(
        self,
        input: &[f32],
        grad: &[f32],
        out: &mut [MaybeUninit<f32>],
    ) {
        dispatch2!(
            self,
            input,
            grad,
            out,
            sigmoid_backward_block,
            sigmoid_backward_block_avx512,
            sigmoid_backward_block_avx2
        )
    }

    /// Write the SiLU gradient for `input`, scaled by `grad`, into `out`.
    #[inline]
    pub(crate) fn silu_backward(self, input: &[f32], grad: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch2!(
            self,
            input,
            grad,
            out,
            silu_backward_block,
            silu_backward_block_avx512,
            silu_backward_block_avx2
        )
    }

    /// Write `exp(input[i] - shift)` into every element of `out`, in
    /// float64; see [`exp_shifted_wide_block`].
    #[inline]
    pub(crate) fn exp_shifted_wide(self, input: &[f32], out: &mut [f64], shift: f64) {
        assert_eq!(input.len(), out.len(), "kernel block length mismatch");
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `select` returned this variant only after
            // `is_x86_feature_detected!` confirmed avx512f on this CPU.
            Backend::Avx512 => unsafe { exp_shifted_wide_avx512(input, out, shift) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above, for avx2 and fma.
            Backend::Avx2Fma => unsafe { exp_shifted_wide_avx2(input, out, shift) },
            #[cfg(target_arch = "aarch64")]
            Backend::NativeFma => exp_shifted_wide_block::<true>(input, out, shift),
            Backend::Portable => exp_shifted_wide_block::<false>(input, out, shift),
        }
    }

    /// Write `exp(input[i] - shift[i])` into every element of `out`, in
    /// float64; see [`exp_diff_wide_block`].
    #[inline]
    pub(crate) fn exp_diff_wide(self, input: &[f32], shift: &[f32], out: &mut [f64]) {
        assert!(
            input.len() == out.len() && shift.len() == out.len(),
            "kernel block length mismatch"
        );
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as in `exp_shifted_wide`.
            Backend::Avx512 => unsafe { exp_diff_wide_avx512(input, shift, out) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as in `exp_shifted_wide`.
            Backend::Avx2Fma => unsafe { exp_diff_wide_avx2(input, shift, out) },
            #[cfg(target_arch = "aarch64")]
            Backend::NativeFma => exp_diff_wide_block::<true>(input, shift, out),
            Backend::Portable => exp_diff_wide_block::<false>(input, shift, out),
        }
    }

    /// Write `-log(sigmoid(input[i]))` into every element of `out`.
    #[inline]
    pub(crate) fn neg_log_sigmoid(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            neg_log_sigmoid_block,
            neg_log_sigmoid_block_avx512,
            neg_log_sigmoid_block_avx2
        )
    }

    /// Write `asin(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn asin(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            asin_block,
            asin_block_avx512,
            asin_block_avx2
        )
    }

    /// Write `acos(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn acos(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            acos_block,
            acos_block_avx512,
            acos_block_avx2
        )
    }

    /// Write `atan(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn atan(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            atan_block,
            atan_block_avx512,
            atan_block_avx2
        )
    }

    /// Write `exp(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn exp(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            exp_block,
            exp_block_avx512,
            exp_block_avx2
        )
    }

    /// Write `log(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn log(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            log_block,
            log_block_avx512,
            log_block_avx2
        )
    }

    /// Write `base^exponent[i]`, the float32 nearest each exact power, into
    /// every element of `out`, for a positive finite `base` other than one
    /// and `ln_base` its logarithm.
    #[inline]
    pub(crate) fn pow_base(
        self,
        exponent: &[f32],
        out: &mut [MaybeUninit<f32>],
        base: f64,
        ln_base: f64,
    ) {
        dispatch_param!(
            self,
            exponent,
            out,
            ln_base,
            base,
            pow_base_block,
            pow_base_block_avx512,
            pow_base_block_avx2
        )
    }

    /// Write `2^input[i]`, the float32 nearest each exact power, into every
    /// element of `out`.
    #[inline]
    pub(crate) fn exp2(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            exp2_block,
            exp2_block_avx512,
            exp2_block_avx2
        )
    }

    /// Write `log(input[i]) * inv_ln_base` into every element of `out`.
    ///
    /// `inv_ln_base` is `1/ln(base)`: `LOG2_E` for `log2`, `LOG10_E` for
    /// `log10`.
    #[inline]
    pub(crate) fn log_scaled(self, input: &[f32], out: &mut [MaybeUninit<f32>], inv_ln_base: f64) {
        dispatch_param!(
            self,
            input,
            out,
            inv_ln_base,
            0.0,
            log_scaled_block,
            log_scaled_block_avx512,
            log_scaled_block_avx2
        )
    }

    /// Write `input[i]^3` into every element of `out`, for float64 input --
    /// the one kernel here that is not float32, because what it needs from
    /// the backend is the fused multiply rather than the lane count.
    #[inline]
    pub(crate) fn cube_f64(self, input: &[f64], out: &mut [MaybeUninit<f64>]) {
        dispatch!(
            self,
            input,
            out,
            cube_f64_block,
            cube_f64_block_avx512,
            cube_f64_block_avx2
        )
    }

    /// Write `input[i]^exponent`, the float32 nearest each exact power, into
    /// every element of `out`.
    ///
    /// `exponent` must be finite; an infinite or NaN one has an IEEE table of
    /// answers rather than a formula, and the caller checks it once.
    #[inline]
    pub(crate) fn pow_const(self, input: &[f32], out: &mut [MaybeUninit<f32>], exponent: f64) {
        debug_assert!(exponent.is_finite());
        dispatch_param!(
            self,
            input,
            out,
            exponent,
            0.0,
            pow_const_block,
            pow_const_block_avx512,
            pow_const_block_avx2
        )
    }

    /// Write `x[i]^y[i]`, the float32 nearest each exact power, into every
    /// element of `out`.
    #[inline]
    pub(crate) fn pow(self, x: &[f32], y: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch2!(self, x, y, out, pow_block, pow_block_avx512, pow_block_avx2)
    }

    /// Write `atan2(y[i], x[i])` into every element of `out`.
    #[inline]
    pub(crate) fn atan2(self, y: &[f32], x: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch2!(
            self,
            y,
            x,
            out,
            atan2_block,
            atan2_block_avx512,
            atan2_block_avx2
        )
    }

    /// Write the binary cross entropy of each logit of `x` against its
    /// target in `t` into `values`, in float64, and a bound on its error
    /// into `bounds`; see `bce_with_logits_parts`.
    #[inline]
    pub(crate) fn bce_with_logits(
        self,
        x: &[f32],
        t: &[f32],
        values: &mut [f64],
        bounds: &mut [f64],
    ) {
        let out = (values, bounds);
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `select` returned this variant only after
            // `is_x86_feature_detected!` confirmed avx512f on this CPU.
            Backend::Avx512 => unsafe { bce_with_logits_block_avx512(x, t, out) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above, for avx2 and fma.
            Backend::Avx2Fma => unsafe { bce_with_logits_block_avx2(x, t, out) },
            #[cfg(target_arch = "aarch64")]
            Backend::NativeFma => bce_with_logits_block::<true>(x, t, out),
            Backend::Portable => bce_with_logits_block::<false>(x, t, out),
        }
    }

    /// Write `log(exp(a[i]) + exp(b[i]))` into every element of `out`.
    #[inline]
    pub(crate) fn logaddexp(self, a: &[f32], b: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch2!(
            self,
            a,
            b,
            out,
            logaddexp_block,
            logaddexp_block_avx512,
            logaddexp_block_avx2
        )
    }

    /// Write `log2(2^a[i] + 2^b[i])` into every element of `out`.
    #[inline]
    pub(crate) fn logaddexp2(self, a: &[f32], b: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch2!(
            self,
            a,
            b,
            out,
            logaddexp2_block,
            logaddexp2_block_avx512,
            logaddexp2_block_avx2
        )
    }

    /// Write `cbrt(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn cbrt(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            cbrt_block,
            cbrt_block_avx512,
            cbrt_block_avx2
        )
    }

    /// Write `acosh(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn acosh(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            acosh_block,
            acosh_block_avx512,
            acosh_block_avx2
        )
    }

    /// Write `asinh(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn atanh(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            atanh_block,
            atanh_block_avx512,
            atanh_block_avx2
        )
    }

    /// Write `asinh(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn asinh(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            asinh_block,
            asinh_block_avx512,
            asinh_block_avx2
        )
    }

    /// Write `log1p(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn log1p(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            log1p_block,
            log1p_block_avx512,
            log1p_block_avx2
        )
    }

    /// Write `softplus(input[i], beta, threshold)` into every element of `out`.
    #[inline]
    pub(crate) fn softplus(
        self,
        input: &[f32],
        out: &mut [MaybeUninit<f32>],
        beta: f64,
        threshold: f64,
    ) {
        dispatch_param!(
            self,
            input,
            out,
            beta,
            threshold,
            softplus_block,
            softplus_block_avx512,
            softplus_block_avx2
        )
    }

    /// Write `erfc(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn erfc(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            erfc_block,
            erfc_block_avx512,
            erfc_block_avx2
        )
    }

    /// Write `expm1(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn expm1(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            expm1_block,
            expm1_block_avx512,
            expm1_block_avx2
        )
    }

    /// Write `elu(input[i])`, `positive` one and `negative` its `alpha`, or
    /// `selu(input[i])`, `positive` its scale and `negative` that times its
    /// `alpha`, into every element of `out`: `positive * x` above zero and
    /// `negative * expm1(x)` at and below it.
    #[inline]
    pub(crate) fn scaled_expm1(
        self,
        input: &[f32],
        out: &mut [MaybeUninit<f32>],
        positive: f64,
        negative: f64,
    ) {
        dispatch_param!(
            self,
            input,
            out,
            positive,
            negative,
            scaled_expm1_block,
            scaled_expm1_block_avx512,
            scaled_expm1_block_avx2
        )
    }

    /// Write `sinh(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn sinh(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            sinh_block,
            sinh_block_avx512,
            sinh_block_avx2
        )
    }

    /// Write `cosh(input[i])` into every element of `out`.
    #[inline]
    pub(crate) fn cosh(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            cosh_block,
            cosh_block_avx512,
            cosh_block_avx2
        )
    }

    /// Write the exact GELU of every element of `input` into `out`.
    #[inline]
    pub(crate) fn gelu_erf(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            gelu_erf_block,
            gelu_erf_block_avx512,
            gelu_erf_block_avx2
        )
    }

    /// Write the tanh-approximation GELU of every element into `out`.
    #[inline]
    pub(crate) fn gelu_tanh(self, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        dispatch!(
            self,
            input,
            out,
            gelu_tanh_block,
            gelu_tanh_block_avx512,
            gelu_tanh_block_avx2
        )
    }

    /// Write the exact-GELU gradient for `input`, scaled by `grad`, into `out`.
    #[inline]
    pub(crate) fn gelu_erf_backward(
        self,
        input: &[f32],
        grad: &[f32],
        out: &mut [MaybeUninit<f32>],
    ) {
        dispatch2!(
            self,
            input,
            grad,
            out,
            gelu_erf_backward_block,
            gelu_erf_backward_block_avx512,
            gelu_erf_backward_block_avx2
        )
    }

    /// Write the tanh-approximation GELU gradient into `out`.
    #[inline]
    pub(crate) fn gelu_tanh_backward(
        self,
        input: &[f32],
        grad: &[f32],
        out: &mut [MaybeUninit<f32>],
    ) {
        dispatch2!(
            self,
            input,
            grad,
            out,
            gelu_tanh_backward_block,
            gelu_tanh_backward_block_avx512,
            gelu_tanh_backward_block_avx2
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which kernel a test is exercising. Every test runs against every backend
    /// the host supports, so a vectorized compilation that disagrees with the
    /// portable one fails rather than passing quietly.
    #[derive(Clone, Copy, Debug)]
    enum Op {
        Tanh,
        Exp,
        Erf,
        GeluErf,
        GeluTanh,
        Expm1,
        Sinh,
        Cosh,
        Erfc,
        Acosh,
        Asinh,
        Atanh,
        Cbrt,
        Exp2,
        Log,
        Log2,
        Log10,
        Log1p,
        Sigmoid,
        Silu,
        Mish,
        Sin,
        Cos,
        Tan,
        Atan,
        Asin,
        Acos,
        Softplus,
        NegLogSigmoid,
        Elu,
        Selu,
    }

    /// The `alpha` of [`Op::Elu`].
    const ELU_ALPHA: f64 = 0.7;

    fn apply(op: Op, backend: Backend, input: &[f32], out: &mut [MaybeUninit<f32>]) {
        let k = F32Kernel(backend);
        match op {
            Op::Tanh => k.tanh(input, out),
            Op::Erf => k.erf(input, out),
            Op::GeluErf => k.gelu_erf(input, out),
            Op::GeluTanh => k.gelu_tanh(input, out),
            Op::Expm1 => k.expm1(input, out),
            Op::Sinh => k.sinh(input, out),
            Op::Cosh => k.cosh(input, out),
            Op::Erfc => k.erfc(input, out),
            Op::Exp => k.exp(input, out),
            Op::Acosh => k.acosh(input, out),
            Op::Cbrt => k.cbrt(input, out),
            Op::Asinh => k.asinh(input, out),
            Op::Atanh => k.atanh(input, out),
            Op::Exp2 => k.exp2(input, out),
            Op::Log => k.log(input, out),
            Op::Log2 => k.log_scaled(input, out, std::f64::consts::LOG2_E),
            Op::Log10 => k.log_scaled(input, out, std::f64::consts::LOG10_E),
            Op::Log1p => k.log1p(input, out),
            Op::Sigmoid => k.sigmoid(input, out),
            Op::Silu => k.silu(input, out),
            Op::Mish => k.mish(input, out),
            Op::Sin => k.sin(input, out),
            Op::Cos => k.cos(input, out),
            Op::Tan => k.tan(input, out),
            Op::Atan => k.atan(input, out),
            Op::Asin => k.asin(input, out),
            Op::Acos => k.acos(input, out),
            Op::Softplus => k.softplus(input, out, 1.0, SOFTPLUS_THRESHOLD),
            Op::NegLogSigmoid => k.neg_log_sigmoid(input, out),
            Op::Elu => k.scaled_expm1(input, out, 1.0, ELU_ALPHA),
            Op::Selu => k.scaled_expm1(input, out, SELU_SCALE.0, SELU_SCALE.0 * SELU_ALPHA.0),
        }
    }

    fn run(op: Op, backend: Backend, xs: &[f32]) -> Vec<f32> {
        let mut out = vec![MaybeUninit::uninit(); xs.len()];
        apply(op, backend, xs, &mut out);
        out.into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect()
    }

    /// Every backend this CPU can actually run.
    fn available() -> Vec<Backend> {
        let mut v = vec![Backend::Portable];
        #[cfg(target_arch = "x86_64")]
        {
            let caps = crate::ops::simd::simd_capabilities();
            if caps.avx2 && is_x86_feature_detected!("fma") {
                v.push(Backend::Avx2Fma);
            }
            if caps.avx512 {
                v.push(Backend::Avx512);
            }
        }
        #[cfg(target_arch = "aarch64")]
        v.push(Backend::NativeFma);
        v
    }

    /// The float64 cube on every backend: the portable one recovers each
    /// product's error by splitting the factors, the others by a fused
    /// multiply, and the two are independent enough that agreeing bit for bit
    /// over every exponent range says something. The pinned inputs are ones
    /// where `x * x * x` is an ulp off, beside their exact cubes -- in the
    /// unit range, near the scaled range's edges, and with a subnormal cube.
    #[test]
    fn the_float64_cube_is_rounded_once_on_every_backend() {
        let pinned: [(u64, u64); 6] = [
            (0x3fe3b4a07ee8237d, 0x3fcde3dd4c2284c0),
            (0x3ffeb715f40b2ccd, 0x401c4c586c99dc47),
            (0x3fffa2a1eeeb2dc0, 0x401eeb13f56eb81b),
            (0x2af742edb26d4a46, 0x01089551ba40a2f2),
            (0x2c03148d656a660b, 0x042b22505aa52764),
            (0x2a981b6ea1ef884e, 0x00036b9febb61f55),
        ];
        let mut inputs: Vec<f64> = pinned.iter().map(|&(x, _)| f64::from_bits(x)).collect();
        inputs.extend([
            0.0,
            -0.0,
            1.0,
            -3.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MAX,
            f64::MIN_POSITIVE,
            -5e-324,
            2.0f64.powi(341),
            -(2.0f64.powi(-300)),
        ]);
        // Every exponent from the subnormals to past overflow, both signs.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            inputs.push(f64::from_bits(state));
        }
        let mut first: Option<Vec<u64>> = None;
        for backend in available() {
            let mut out = vec![MaybeUninit::uninit(); inputs.len()];
            F32Kernel(backend).cube_f64(&inputs, &mut out);
            let got: Vec<f64> = out
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            for (&(_, cube), have) in pinned.iter().zip(&got) {
                assert_eq!(have.to_bits(), cube, "{backend:?}");
            }
            for (&x, &have) in inputs.iter().zip(&got) {
                let plain = x * x * x;
                if plain.is_nan() {
                    assert!(have.is_nan(), "{x:e} on {backend:?}");
                } else if !plain.is_finite() || plain == 0.0 {
                    assert_eq!(have.to_bits(), plain.to_bits(), "{x:e} on {backend:?}");
                } else {
                    // Within the ulp the plain product can be off by.
                    let gap = (have - plain).abs();
                    assert!(
                        gap <= 2.0 * (plain.abs() * f64::EPSILON).max(5e-324),
                        "{x:e}"
                    );
                }
            }
            let bits: Vec<u64> = got
                .iter()
                .map(|v| if v.is_nan() { u64::MAX } else { v.to_bits() })
                .collect();
            match &first {
                None => first = Some(bits),
                Some(first) => assert_eq!(&bits, first, "backends disagree at {backend:?}"),
            }
        }
    }

    /// The shifted exponentials are the kernels that take their argument in
    /// two pieces and answer in float64, so they need a check of their own:
    /// every backend within a few float64 ulps of `exp(x - shift)` and, once
    /// narrowed, on the same float32 as the others.
    ///
    /// The shifts are the ones `softmax` actually produces -- the maximum of
    /// the slice, so the largest argument is exactly zero -- including the
    /// case that motivates the shift at all, where `exp(x)` alone would
    /// overflow to infinity and `exp(x - max)` is an ordinary number.
    #[test]
    fn exp_shifted_matches_a_float64_reference_on_every_backend() {
        let inputs: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -37.5,
            88.0,
            89.0,
            1e-8,
            -1e-8,
            700.0,
            -700.0,
            1e20,
            -1e20,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::NEG_INFINITY,
            f32::INFINITY,
        ];
        let shifts = [0.0f32, 1.0, -1.0, 88.0, 700.0, 1e20, f32::MAX];

        for &shift in &shifts {
            let mut reference_run: Option<Vec<u32>> = None;
            let tiled = vec![shift; inputs.len()];
            for backend in available() {
                let mut whole = vec![0.0f64; inputs.len()];
                F32Kernel(backend).exp_shifted_wide(&inputs, &mut whole, shift as f64);
                let mut each = vec![0.0f64; inputs.len()];
                F32Kernel(backend).exp_diff_wide(&inputs, &tiled, &mut each);
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&whole), bits(&each), "the forms differ at {backend:?}");

                for (&x, &have) in inputs.iter().zip(whole.iter()) {
                    let argument = x as f64 - shift as f64;
                    let want = argument.clamp(EXP_WIDE_FLOOR, EXP_LIMIT).exp();
                    if argument.is_nan() {
                        assert!(have.is_nan(), "{x} - {shift} on {backend:?}");
                    } else if argument == f64::NEG_INFINITY {
                        assert_eq!(have.to_bits(), 0, "exp({x} - {shift}) on {backend:?}");
                    } else {
                        assert!(
                            (have - want).abs() <= want * 4.0 * f64::EPSILON,
                            "exp({x} - {shift}) on {backend:?}: {have} against {want}"
                        );
                    }
                }

                let narrowed: Vec<u32> = whole.iter().map(|&v| (v as f32).to_bits()).collect();
                match &reference_run {
                    None => reference_run = Some(narrowed),
                    Some(first) => assert_eq!(
                        &narrowed, first,
                        "backends disagree on exp(x - {shift}) at {backend:?}"
                    ),
                }
            }
        }
    }

    /// `-log(sigmoid(x))` is `softplus(-x)`, and the kernel has to agree with
    /// that on every backend: the float32 nearest its exact value. Spelled as
    /// plain `log1p(exp(-x))` it would overflow at `x = -800`, where the
    /// answer is 800.
    #[test]
    fn neg_log_sigmoid_matches_a_float64_reference_on_every_backend() {
        let inputs: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            15.0,
            -15.0,
            19.9,
            -19.9,
            20.1,
            -20.1,
            88.0,
            -88.0,
            800.0,
            -800.0,
            1e-8,
            -1e-8,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            // The clamp on the exponent once swallowed this one: `max` returns
            // the number when the other operand is NaN, so NaN came back 0.
            f32::NAN,
        ];

        let mut reference_run: Option<Vec<f32>> = None;
        for backend in available() {
            let mut out = vec![MaybeUninit::uninit(); inputs.len()];
            F32Kernel(backend).neg_log_sigmoid(&inputs, &mut out);
            let got: Vec<f32> = out
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();

            for (&x, &have) in inputs.iter().zip(got.iter()) {
                let want = -activation_value_f32(x, Activation::LogSigmoid);
                if want.is_nan() {
                    assert!(have.is_nan(), "{x} on {backend:?}");
                    continue;
                }
                assert_eq!(
                    have.to_bits(),
                    want.to_bits(),
                    "-log(sigmoid({x})) on {backend:?}: {have} against {want}"
                );
            }

            match &reference_run {
                None => reference_run = Some(got),
                Some(first) => {
                    // Bit for bit, and NaN against NaN, which `==` refuses.
                    let agree = got
                        .iter()
                        .zip(first)
                        .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                    assert!(
                        agree,
                        "backends disagree at {backend:?}: {got:?} against {first:?}"
                    )
                }
            }
        }
    }

    /// The linear tail is not an optimisation: `exp(-x)` for a large negative
    /// `x` overflows even float64, and the answer there is `-x` itself.
    #[test]
    fn neg_log_sigmoid_converges_on_minus_x_instead_of_overflowing() {
        let mut out = vec![MaybeUninit::uninit(); 3];
        F32Kernel::select().neg_log_sigmoid(&[-800.0, -100.0, 800.0], &mut out);
        let got: Vec<f32> = out
            .into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect();
        assert_eq!(got[0], 800.0);
        assert_eq!(got[1], 100.0);
        assert_eq!(got[2], 0.0);
        assert!((800.0f64).exp().is_infinite(), "the premise of the tail");
    }

    /// The shift is what stops the exponential overflowing, so subtracting it
    /// has to happen before the exponential and not after.
    #[test]
    fn exp_shifted_survives_arguments_whose_exponential_would_not() {
        let mut got = vec![0.0f64; 2];
        F32Kernel::select().exp_shifted_wide(&[200.0, 100.0], &mut got, 200.0);
        assert_eq!(got[0], 1.0);
        assert!(got[1] > 0.0 && got[1].is_finite(), "got {}", got[1]);
        assert!((200.0f32).exp().is_infinite(), "the premise of the shift");
    }

    /// What each kernel is measured against: the float32 nearest the exact
    /// value, for every kernel checks for float32 halfway points.
    fn reference(op: Op, x: f32) -> f32 {
        let kind = match op {
            Op::Tanh => Activation::Tanh,
            Op::Exp => Activation::Exp,
            Op::Exp2 => Activation::Exp2,
            Op::Expm1 => Activation::Expm1,
            Op::Sinh => Activation::Sinh,
            Op::Cosh => Activation::Cosh,
            Op::Log => Activation::Ln,
            Op::Log2 => Activation::Log2,
            Op::Log10 => Activation::Log10,
            Op::Log1p => Activation::Ln1p,
            Op::Asinh => Activation::Asinh,
            Op::Acosh => Activation::Acosh,
            Op::Atanh => Activation::Atanh,
            Op::Sigmoid => Activation::Sigmoid,
            Op::Silu => Activation::Silu,
            Op::Mish => Activation::Mish,
            Op::Softplus => Activation::Softplus {
                beta: 1.0,
                threshold: SOFTPLUS_THRESHOLD,
            },
            Op::NegLogSigmoid => return -activation_value_f32(x, Activation::LogSigmoid),
            Op::Erf => Activation::Erf,
            Op::Erfc => Activation::Erfc,
            Op::GeluErf => Activation::Gelu,
            Op::GeluTanh => Activation::GeluTanh,
            Op::Cbrt => Activation::Cbrt,
            Op::Sin => Activation::Sin,
            Op::Cos => Activation::Cos,
            Op::Tan => Activation::Tan,
            Op::Atan => Activation::Atan,
            Op::Asin => Activation::Asin,
            Op::Acos => Activation::Acos,
            Op::Elu => Activation::Elu {
                alpha: Pair(ELU_ALPHA, 0.0),
                scale: Pair(1.0, 0.0),
            },
            Op::Selu => Activation::Elu {
                alpha: SELU_ALPHA,
                scale: SELU_SCALE,
            },
        };
        activation_value_f32(x, kind)
    }

    /// `1/(1 + exp(-x))`, branching on the sign so neither side overflows.
    fn stable_logistic(x: f64) -> f64 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    }

    /// The ops whose every output [`reference`] pins bit for bit, rather than
    /// to within an ulp: the float32 nearest the exact value.
    fn bit_exact_ops() -> [Op; 31] {
        [
            Op::Cbrt,
            Op::Tanh,
            Op::Erf,
            Op::Erfc,
            Op::GeluErf,
            Op::GeluTanh,
            Op::Exp,
            Op::Exp2,
            Op::Atanh,
            Op::Expm1,
            Op::Sinh,
            Op::Cosh,
            Op::Log,
            Op::Log2,
            Op::Log10,
            Op::Log1p,
            Op::Asinh,
            Op::Acosh,
            Op::Sigmoid,
            Op::Silu,
            Op::Mish,
            Op::Softplus,
            Op::NegLogSigmoid,
            Op::Sin,
            Op::Cos,
            Op::Tan,
            Op::Atan,
            Op::Asin,
            Op::Acos,
            Op::Elu,
            Op::Selu,
        ]
    }

    /// Signed distance in representable float32 steps.
    fn ulps_apart(a: f32, b: f32) -> i64 {
        let key = |v: f32| -> i64 {
            let bits = v.to_bits() as i32;
            if bits < 0 {
                (i32::MIN as i64) - (bits as i64)
            } else {
                bits as i64
            }
        };
        (key(a) - key(b)).abs()
    }

    /// A spread of inputs covering every regime these kernels branch on.
    fn sample_inputs() -> Vec<f32> {
        let mut xs: Vec<f32> = Vec::new();
        for i in -200_000i32..200_000 {
            xs.push(i as f32 * 1e-4);
        }
        for e in -45i32..40 {
            let m = (2.0f64).powi(e) as f32;
            xs.extend_from_slice(&[m, -m, m * 1.5, -m * 1.5, m * 1.9999, -m * 1.9999]);
        }
        // The clamp and split boundaries of both kernels.
        for &b in &[
            1.9f32, 1.9999, 2.0, 2.0001, 2.1, 3.9, 3.99, 4.0, 4.01, 8.9, 9.010913, 9.011, 10.0,
            10.1, 20.0,
        ] {
            xs.extend_from_slice(&[b, -b]);
        }
        xs.extend_from_slice(&[
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]);
        // Inputs whose exact value lies within a kernel's float64 error of a
        // float32 halfway point -- about an ulp for most, thousands for
        // `erfc` and GELU -- or on one: narrowing that float64 rounds those
        // the wrong way unless the kernel catches them.
        xs.extend(
            [
                0xb76b_0000u32,
                0xb773_0000,
                0xb777_0000,
                0xb781_8000,
                0x3400_0000,
                0x34c0_0000,
                0xb3a0_0000,
                0x4117_8feb,
                0x4c5d_65a5,
                0x4d60_4ebe,
                0x0a4d_4ce8,
                0x2f14_9212,
                0x45bd_edc8,
                0x6105_67e4,
                0x62a6_c1dd,
                0x3540_0003,
                0x3710_001b,
                0x3efd_81ad,
                0x3b42_9d37,
                0xb52d_1f9a,
                0xbcf3_a937,
                0xc316_0000,
                0x3a12_85ff,
                0x3a6f_7750,
                0x4bdd_65a5,
                0x4ce0_4ebe,
                0x6558_90d3,
                0x39ea_41d0,
                0x0000_0003,
                0x0000_0005,
                0x8000_007f,
                0x00ab_cdef,
                0x3fac_815a,
                0x3fdf_ce8e,
                0x3ffa_b509,
                0x4000_4328,
                0x4038_c50b,
                0x4078_c9a0,
                0x40ad_03f6,
                0x37b0_a46f,
                0xbfef_f58d,
                0xc018_6373,
                0xc044_861c,
                0xc05b_f0e6,
                0xc086_3c82,
                0xc092_5885,
                0xc09f_7c81,
                0xc0b5_8b04,
                0xc0d7_6985,
                0xc0f9_5bde,
                0xc109_2947,
                0xc13c_ed3a,
                // Where the circular kernels' float64, narrowed as it came,
                // rounded the other way from the exact value.
                0x4619_9998,
                0x3d8d_6b23,
                0x3288_85a3,
                0x3982_6222,
            ]
            .into_iter()
            .flat_map(|bits| [f32::from_bits(bits), -f32::from_bits(bits)]),
        );
        xs
    }

    /// The exhaustive sweep lives below; this covers each regime, every
    /// boundary and the known halfway cases on an ordinary test run.
    #[test]
    fn bit_exact_ops_match_their_reference() {
        let xs = sample_inputs();
        for op in bit_exact_ops() {
            let wants: Vec<f32> = xs.iter().map(|&x| reference(op, x)).collect();
            for backend in available() {
                for ((&x, got), &want) in xs.iter().zip(run(op, backend, &xs)).zip(&wants) {
                    if want.is_nan() {
                        assert!(got.is_nan(), "{op:?}/{backend:?}: {x:e}");
                        continue;
                    }
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{op:?}/{backend:?}: f({x:e}) gave {got:e}, want {want:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn propagates_nan() {
        for op in [
            Op::Tanh,
            Op::Erf,
            Op::GeluErf,
            Op::GeluTanh,
            Op::Expm1,
            Op::Sinh,
            Op::Cosh,
            Op::Erfc,
            Op::Log,
            Op::Log1p,
            Op::Sigmoid,
            Op::Silu,
            Op::Mish,
            Op::Sin,
            Op::Cos,
            Op::Tan,
            Op::Atan,
            Op::Asin,
            Op::Acos,
        ] {
            for backend in available() {
                let out = run(op, backend, &[f32::NAN, -f32::NAN, 0.5]);
                assert!(out[0].is_nan(), "{op:?}/{backend:?}: NaN");
                assert!(out[1].is_nan(), "{op:?}/{backend:?}: -NaN");
                assert!(out[2].is_finite());
            }
        }
    }

    /// Odd symmetry is not automatic: the argument reduction rounds `n`
    /// independently for `x` and `-x`, and erf picks its branch from `|x|`.
    #[test]
    fn odd_functions_stay_odd() {
        let xs: Vec<f32> = (1..5000).map(|i| i as f32 * 1e-3).collect();
        let neg: Vec<f32> = xs.iter().map(|v| -v).collect();
        // Only the genuinely odd kernels. GELU is not odd, `cosh` is even,
        // `expm1` is neither, and `acos` is a reflection rather than an
        // odd function -- `acos(-x)` is `pi - acos(x)`, checked below.
        for op in [Op::Tanh, Op::Erf, Op::Sinh, Op::Sin, Op::Tan, Op::Atan] {
            for backend in available() {
                for (p, n) in run(op, backend, &xs)
                    .into_iter()
                    .zip(run(op, backend, &neg))
                {
                    assert_eq!(p.to_bits(), (-n).to_bits(), "{op:?}/{backend:?}: {p:e}");
                }
            }
        }

        // `asin` is odd too, on the interval where it is defined at all.
        let unit: Vec<f32> = (0..=1000).map(|i| i as f32 * 1e-3).collect();
        let unit_neg: Vec<f32> = unit.iter().map(|v| -v).collect();
        for backend in available() {
            for (p, n) in
                run(Op::Asin, backend, &unit)
                    .into_iter()
                    .zip(run(Op::Asin, backend, &unit_neg))
            {
                assert_eq!(p.to_bits(), (-n).to_bits(), "asin/{backend:?}: {p:e}");
            }
        }

        // And `acos` reflects: the two sides must add to `pi` exactly as the
        // float64 reference does.
        for backend in available() {
            for (&x, (p, n)) in unit
                .iter()
                .zip(run(Op::Acos, backend, &unit).into_iter().zip(run(
                    Op::Acos,
                    backend,
                    &unit_neg,
                )))
            {
                let want = (std::f64::consts::PI - (x as f64).acos()) as f32;
                let apart = (n.to_bits() as i64 - want.to_bits() as i64).abs();
                assert!(
                    apart <= 1,
                    "acos/{backend:?} at {x:e}: {n:e} against {want:e}"
                );
                assert!(p.is_finite());
            }
        }
    }

    /// Signed zero survives, which the `copysign` at the end of each core is
    /// there for -- the arithmetic loses it (`+0.0 + -0.0` is `+0.0`).
    #[test]
    fn signed_zero_survives() {
        // `cosh(0)` is 1, not a signed zero, so it sits out; so does `acos`,
        // whose value at zero is `pi/2`.
        for op in [
            Op::Tanh,
            Op::Erf,
            Op::GeluErf,
            Op::GeluTanh,
            Op::Expm1,
            Op::Sinh,
            Op::Atan,
            Op::Asin,
        ] {
            for backend in available() {
                let out = run(op, backend, &[0.0, -0.0]);
                assert!(
                    out[0] == 0.0 && !out[0].is_sign_negative(),
                    "{op:?}/{backend:?}: +0.0 -> {:e}",
                    out[0]
                );
                assert!(
                    out[1] == 0.0 && out[1].is_sign_negative(),
                    "{op:?}/{backend:?}: -0.0 -> {:e}",
                    out[1]
                );
            }
        }
    }

    /// Blocks arrive from rayon at arbitrary lengths, so the tail past the last
    /// full vector has to be right too.
    #[test]
    fn handles_every_block_length() {
        let xs: Vec<f32> = (0..133).map(|i| (i as f32 - 66.0) * 0.11).collect();
        for op in [
            Op::Tanh,
            Op::Erf,
            Op::GeluErf,
            Op::GeluTanh,
            Op::Expm1,
            Op::Sinh,
            Op::Cosh,
            Op::Erfc,
            Op::Log,
            Op::Log1p,
            Op::Sigmoid,
            Op::Silu,
            Op::Mish,
            Op::Sin,
            Op::Cos,
            Op::Tan,
            Op::Atan,
            Op::Asin,
            Op::Acos,
        ] {
            for backend in available() {
                for len in 0..xs.len() {
                    for (&x, g) in xs[..len].iter().zip(run(op, backend, &xs[..len])) {
                        let want = reference(op, x);
                        // NaN payloads are not part of any kernel's contract.
                        if want.is_nan() {
                            assert!(g.is_nan(), "{op:?}/{backend:?}: len {len}, x {x:e}");
                            continue;
                        }
                        assert!(
                            ulps_apart(g, want) <= 1,
                            "{op:?}/{backend:?}: len {len}, x {x:e}"
                        );
                    }
                }
            }
        }
    }

    /// Walk the whole float32 domain through every backend.
    ///
    /// Ignored by default: a few minutes per kernel on four cores, most of it
    /// in the references. Run with
    ///
    /// ```text
    /// cargo test -p engine --release --lib -- --ignored exhaustively
    /// ```
    ///
    /// Returns, per backend, the worst distance in ulps and how many inputs
    /// differ from the reference, which is taken once per input.
    fn sweep(op: Op, backends: &[Backend]) -> Vec<(i64, u64)> {
        use rayon::prelude::*;
        const BLOCK: u64 = 8192;
        const BLOCKS: u64 = (1u64 << 32) / BLOCK;
        let none = vec![(0i64, 0u64); backends.len()];
        (0..BLOCKS)
            .into_par_iter()
            .map(|b| {
                let base = b * BLOCK;
                let xs: Vec<f32> = (0..BLOCK)
                    .map(|k| f32::from_bits((base + k) as u32))
                    .collect();
                let wants: Vec<f32> = xs.iter().map(|&x| reference(op, x)).collect();
                backends
                    .iter()
                    .map(|&backend| {
                        run(op, backend, &xs).into_iter().zip(&wants).fold(
                            (0i64, 0u64),
                            |(worst, n), (got, &want)| {
                                if got.to_bits() == want.to_bits()
                                    || (got.is_nan() && want.is_nan())
                                {
                                    (worst, n)
                                } else {
                                    (worst.max(ulps_apart(got, want)), n + 1)
                                }
                            },
                        )
                    })
                    .collect()
            })
            .reduce(
                || none.clone(),
                |a, b| {
                    a.iter()
                        .zip(&b)
                        .map(|(a, b)| (a.0.max(b.0), a.1 + b.1))
                        .collect()
                },
            )
    }

    /// `atan2` takes two operands, so there is no sweeping all of its domain:
    /// 2^64 pairs is out of reach. This sweeps *one* operand exhaustively
    /// against the other held at each value that makes the quotient
    /// interesting -- the zeros and infinities the quotient cannot express,
    /// the powers that put the ratio at the kernel's branch boundaries, and
    /// both signs of each -- which is 2^32 pairs per fixed operand and covers
    /// every branch the kernel has. Each must be the float32 nearest the
    /// exact angle: where it is not the float64 routine's angle narrowed,
    /// it is held to the exact one itself, which no float64 narrowed can
    /// stand in for beside a float32 halfway point.
    #[test]
    #[ignore = "sweeps all 2^32 float32 values against each fixed operand; takes a while"]
    fn atan2_is_the_nearest_float32_exhaustively() {
        use rayon::prelude::*;
        const FIXED: [f32; 14] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            -f32::MAX,
            1.0e-30,
            0.414_213_56, // tan(pi/8), the kernel's lower branch boundary
            2.414_213_6,  // tan(3pi/8), its upper one
        ];

        for backend in available() {
            for fixed in FIXED {
                for (label, swept_is_y) in [("y swept", true), ("x swept", false)] {
                    let (worst, differing) = (0..(1u64 << 32) / 8192)
                        .into_par_iter()
                        .map(|b| {
                            let swept: Vec<f32> = (0..8192)
                                .map(|k| f32::from_bits((b * 8192 + k) as u32))
                                .collect();
                            let other = vec![fixed; swept.len()];
                            let (ys, xs) = if swept_is_y {
                                (&swept, &other)
                            } else {
                                (&other, &swept)
                            };
                            let mut out = vec![MaybeUninit::uninit(); swept.len()];
                            F32Kernel(backend).atan2(ys, xs, &mut out);
                            ys.iter().zip(xs).zip(out).fold(
                                (0i64, 0u64),
                                |(worst, n), ((&y, &x), o)| {
                                    // SAFETY: the kernel initialized every element.
                                    let got = unsafe { o.assume_init() };
                                    let same = |want: f32| {
                                        got.to_bits() == want.to_bits()
                                            || (got.is_nan() && want.is_nan())
                                    };
                                    if same((y as f64).atan2(x as f64) as f32) {
                                        return (worst, n);
                                    }
                                    let want = atan2_value_f32(y, x);
                                    if same(want) {
                                        (worst, n)
                                    } else {
                                        (worst.max(ulps_apart(got, want)), n + 1)
                                    }
                                },
                            )
                        })
                        .reduce(|| (0, 0), |a, b| (a.0.max(b.0), a.1 + b.1));
                    println!(
                        "  {backend:?} {label} against {fixed:e}: {differing} of 2^32 differ, worst {worst} ulp"
                    );
                    assert_eq!(
                        differing, 0,
                        "{backend:?} {label} against {fixed:e}: worst {worst} ulp"
                    );
                }
            }
        }
    }

    /// `pow` takes two operands too, so this sweeps one exhaustively against
    /// the other held at each of a dozen values: exponents half-whole,
    /// whole, a third, small and large, which put the power at every size a
    /// float32 holds, its halfway points among them -- `x^1.5` of a square
    /// is a whole power -- and bases about one, either side of it, subnormal
    /// and the largest. A held exponent is swept through both the
    /// two-operand kernel and the one-exponent one, and a held base through
    /// the two-operand kernel and the one-base one. Each must be the float32
    /// nearest the exact power: where it is not the float64 routine's power
    /// narrowed, it is held to the exact one itself. Each such difference is
    /// printed, for a check against values formed apart from the engine.
    #[test]
    #[ignore = "sweeps all 2^32 float32 values against each fixed operand; takes a while"]
    fn pow_is_the_nearest_float32_exhaustively() {
        use rayon::prelude::*;
        const EXPONENTS: [f32; 12] = [
            0.5,
            -0.5,
            1.5,
            -2.5,
            0.3,
            0.333_333_34,
            2.2,
            7.0,
            -40.5,
            1.0e-5,
            1.0e5,
            0.0,
        ];
        const BASES: [f32; 12] = [
            2.0,
            0.5,
            10.0,
            1.000_000_1,
            0.999_999_94,
            3.0,
            0.1,
            1.0e-40,
            f32::MAX,
            -2.0,
            0.0,
            f32::INFINITY,
        ];
        let cases = (EXPONENTS.iter().map(|&y| (y, false))).chain(BASES.iter().map(|&x| (x, true)));
        for backend in available() {
            for (fixed, base_held) in cases.clone() {
                let (worst, differing) = (0..(1u64 << 32) / 8192)
                    .into_par_iter()
                    .map(|b| {
                        let swept: Vec<f32> = (0..8192)
                            .map(|k| f32::from_bits((b * 8192 + k) as u32))
                            .collect();
                        let other = vec![fixed; swept.len()];
                        let (xs, ys) = if base_held {
                            (&other, &swept)
                        } else {
                            (&swept, &other)
                        };
                        let kernel = F32Kernel(backend);
                        let mut pair = vec![MaybeUninit::uninit(); swept.len()];
                        kernel.pow(xs, ys, &mut pair);
                        let mut held = vec![MaybeUninit::uninit(); swept.len()];
                        let holds = fixed.is_finite() && (!base_held || fixed > 0.0);
                        if !holds {
                            held.copy_from_slice(&pair);
                        } else if base_held {
                            let ln = f64::from(fixed).ln();
                            kernel.pow_base(ys, &mut held, f64::from(fixed), ln);
                        } else {
                            kernel.pow_const(xs, &mut held, f64::from(fixed));
                        }
                        let mut found = (0i64, 0u64);
                        for (((&x, &y), p), h) in xs.iter().zip(ys).zip(pair).zip(held) {
                            // SAFETY: the kernels initialized every element.
                            let got = unsafe { [p.assume_init(), h.assume_init()] };
                            let same = |a: f32, b: f32| {
                                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
                            };
                            let narrowed = (x as f64).powf(y as f64) as f32;
                            if got.iter().all(|&g| same(g, narrowed)) {
                                continue;
                            }
                            let want = pow_value_f32(x, y);
                            if !same(want, narrowed) {
                                println!(
                                    "  DIFF {:08x} {:08x} {:08x} {:08x}",
                                    x.to_bits(),
                                    y.to_bits(),
                                    want.to_bits(),
                                    narrowed.to_bits()
                                );
                            }
                            for g in got {
                                if !same(g, want) {
                                    found = (found.0.max(ulps_apart(g, want)), found.1 + 1);
                                }
                            }
                        }
                        found
                    })
                    .reduce(|| (0, 0), |a, b| (a.0.max(b.0), a.1 + b.1));
                let label = if base_held {
                    "y swept against base"
                } else {
                    "x swept against exponent"
                };
                println!(
                    "  {backend:?} {label} {fixed:e}: {differing} of 2^32 differ, worst {worst} ulp"
                );
                assert_eq!(
                    differing, 0,
                    "{backend:?} {label} {fixed:e}: worst {worst} ulp"
                );
            }
        }
    }

    /// `log_b(b^a + b^c)` in float64 from `libm`, narrowed once: the answer
    /// the two `logaddexp` kernels are held to.
    fn log_add_exp_reference(a: f32, b: f32, base2: bool) -> f32 {
        let (a, b) = (a as f64, b as f64);
        if a.is_nan() || b.is_nan() {
            return f32::NAN;
        }
        if a == b {
            return (a + if base2 { 1.0 } else { std::f64::consts::LN_2 }) as f32;
        }
        let (high, low) = if a > b { (a, b) } else { (b, a) };
        let tail = if base2 {
            (low - high).exp2().ln_1p() * std::f64::consts::LOG2_E
        } else {
            (low - high).exp().ln_1p()
        };
        (high + tail) as f32
    }

    /// The worst distance from [`log_add_exp_reference`] over `pairs`, and
    /// how many differ at all. Every non-finite answer has to match exactly.
    fn log_add_exp_errors(backend: Backend, pairs: &[(f32, f32)], base2: bool) -> (i64, usize) {
        let (a, b): (Vec<f32>, Vec<f32>) = pairs.iter().copied().unzip();
        let mut out = vec![MaybeUninit::uninit(); a.len()];
        if base2 {
            F32Kernel(backend).logaddexp2(&a, &b, &mut out);
        } else {
            F32Kernel(backend).logaddexp(&a, &b, &mut out);
        }
        let mut worst = 0;
        let mut differing = 0;
        for ((&x, &y), o) in a.iter().zip(&b).zip(out) {
            // SAFETY: the kernel initialized every element.
            let got = unsafe { o.assume_init() };
            let want = log_add_exp_reference(x, y, base2);
            if got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) {
                continue;
            }
            assert!(
                got.is_finite() && want.is_finite(),
                "{backend:?} base2={base2} ({x:e}, {y:e}): got {got:e}, want {want:e}"
            );
            worst = worst.max(ulps_apart(got, want));
            differing += 1;
        }
        (worst, differing)
    }

    /// Both orders of every pair from a spread that covers the regimes: the
    /// infinities and NaN, equal operands, differences on either side of the
    /// point where the smaller term underflows, and operands near the top of
    /// the range where the sum's last ulp is all the tail can move.
    #[test]
    fn logaddexp_kernels_round_once_from_float64() {
        let mut values = vec![
            0.0f32,
            -0.0,
            1.0e-45,
            -1.0e-45,
            f32::MIN_POSITIVE,
            1.0,
            -1.0,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for i in -1600..=1600 {
            values.push(i as f32 * 0.125);
            values.push(i as f32 * 0.137);
        }
        for e in -40..=38 {
            values.push(10f32.powi(e));
            values.push(-(10f32.powi(e)) * 1.37);
        }
        let mut pairs = Vec::with_capacity(values.len() * 64);
        for (i, &a) in values.iter().enumerate() {
            for j in (0..values.len()).step_by(97) {
                let b = values[(i + j) % values.len()];
                pairs.push((a, b));
                pairs.push((b, a));
            }
        }
        for backend in available() {
            for base2 in [false, true] {
                let (worst, differing) = log_add_exp_errors(backend, &pairs, base2);
                assert!(
                    worst <= 1,
                    "{backend:?} base2={base2}: {differing} differ, worst {worst} ulp"
                );
            }
        }
    }

    /// One operand swept over all 2^32 float32 values against each fixed one.
    #[test]
    #[ignore = "sweeps all 2^32 float32 values against each fixed operand; takes a while"]
    fn logaddexp_kernels_round_once_exhaustively() {
        use rayon::prelude::*;
        const FIXED: [f32; 9] = [
            0.0,
            -1.0,
            100.0,
            -103.0,
            1.0e-45,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for backend in available() {
            for base2 in [false, true] {
                for fixed in FIXED {
                    let (worst, differing) = (0..(1u64 << 32) / 8192)
                        .into_par_iter()
                        .map(|block| {
                            let pairs: Vec<(f32, f32)> = (0..8192)
                                .map(|k| (f32::from_bits((block * 8192 + k) as u32), fixed))
                                .collect();
                            log_add_exp_errors(backend, &pairs, base2)
                        })
                        .reduce(|| (0, 0), |a, b| (a.0.max(b.0), a.1 + b.1));
                    println!(
                        "  {backend:?} base2={base2} against {fixed:e}: {differing} of 2^32 differ, worst {worst} ulp"
                    );
                    assert!(worst <= 1, "{backend:?} base2={base2} against {fixed:e}");
                }
            }
        }
    }

    #[test]
    #[ignore = "sweeps all 2^32 float32 inputs per op; takes a few minutes"]
    fn bit_exact_ops_match_their_reference_exhaustively() {
        let backends = available();
        for op in bit_exact_ops() {
            let found = sweep(op, &backends);
            for (backend, &(worst, differing)) in backends.iter().zip(&found) {
                println!("  {op:?}/{backend:?}: {differing} of 2^32 differ, worst {worst} ulp");
            }
            for (backend, &(worst, differing)) in backends.iter().zip(&found) {
                assert_eq!(
                    differing, 0,
                    "{op:?}/{backend:?}: {differing} of 2^32 differ, worst {worst} ulp"
                );
            }
        }
    }

    /// The gradient kernels, which take an extra operand and so go through
    /// their own dispatch. Checked against float64 references written the
    /// cancellation-free way, for the same reason the forward ones are.
    #[derive(Clone, Copy, Debug)]
    enum GradKernel {
        GeluErf,
        GeluTanh,
        Silu,
    }

    fn run2(op: GradKernel, backend: Backend, xs: &[f32], gs: &[f32]) -> Vec<f32> {
        let k = F32Kernel(backend);
        let mut out = vec![MaybeUninit::uninit(); xs.len()];
        match op {
            GradKernel::GeluErf => k.gelu_erf_backward(xs, gs, &mut out),
            GradKernel::GeluTanh => k.gelu_tanh_backward(xs, gs, &mut out),
            GradKernel::Silu => k.silu_backward(xs, gs, &mut out),
        }
        out.into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect()
    }

    fn reference2(op: GradKernel, x: f32, g: f32) -> f32 {
        let xd = x as f64;
        let local = match op {
            GradKernel::GeluErf => {
                let cdf = 0.5 * libm::erfc(-xd * std::f64::consts::FRAC_1_SQRT_2);
                let pdf = (-0.5 * xd * xd).exp() * 0.3989422804014327;
                cdf + xd * pdf
            }
            GradKernel::GeluTanh => {
                let x2 = xd * xd;
                let v = 0.7978845608028654 * (xd + 0.044715 * xd * x2);
                // sigmoid(2v) is 0.5*(1 + tanh(v)); sech^2(v) is 4*s*(1-s).
                let s = 1.0 / (1.0 + (-2.0 * v).exp());
                let sech2 = 4.0 * s * (1.0 - s);
                s + 0.5 * xd * sech2 * 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * x2)
            }
            GradKernel::Silu => {
                let s = stable_logistic(xd);
                // `1 - s` from the reciprocal, not by subtraction: past x = 40
                // the subtraction is exactly zero.
                let one_minus_s = if xd >= 0.0 {
                    let e = (-xd).exp();
                    e / (1.0 + e)
                } else {
                    1.0 / (1.0 + xd.exp())
                };
                s * (1.0 + xd * one_minus_s)
            }
        };
        (local * g as f64) as f32
    }

    #[test]
    fn gelu_backward_matches_the_analytic_derivative() {
        let xs: Vec<f32> = sample_inputs()
            .into_iter()
            .filter(|v| v.is_finite() && v.abs() < 1e30)
            .collect();
        // A non-uniform incoming gradient, so a kernel that ignored it or
        // mismatched the two operands' blocking would show up.
        let gs: Vec<f32> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| (i % 17) as f32 * 0.25 - 2.0 + x.signum() * 0.5)
            .collect();
        for op in [GradKernel::GeluErf, GradKernel::GeluTanh, GradKernel::Silu] {
            for backend in available() {
                for ((&x, &g), got) in xs.iter().zip(gs.iter()).zip(run2(op, backend, &xs, &gs)) {
                    let want = reference2(op, x, g);
                    assert!(
                        ulps_apart(got, want) <= 2,
                        "{op:?}/{backend:?}: f'({x:e})*{g:e} gave {got:e}, want {want:e}"
                    );
                }
            }
        }
    }

    /// The gradient's negative tail decays to zero rather than plateauing --
    /// the same failure the forward pass had, and it reaches the derivative
    /// through the same `1 + erf` / `1 + tanh` cancellation.
    #[test]
    fn gelu_backward_tail_decays_to_zero() {
        let xs: Vec<f32> = vec![-4.0, -6.0, -8.0, -10.0, -12.0, -14.0, -20.0, -40.0];
        let gs = vec![1.0f32; xs.len()];
        // GELU only: SiLU's gradient is still 1.7e-16 at x = -40, because it
        // decays like x*exp(x) rather than exp(-x^2/2).
        for op in [GradKernel::GeluErf, GradKernel::GeluTanh] {
            for backend in available() {
                let got = run2(op, backend, &xs, &gs);
                for w in got.windows(2) {
                    assert!(
                        w[1].abs() < w[0].abs() || w[1] == 0.0,
                        "{op:?}/{backend:?}: stopped decaying: {got:?}"
                    );
                }
                assert_eq!(
                    *got.last().unwrap(),
                    0.0,
                    "{op:?}/{backend:?}: should underflow to zero"
                );
            }
        }
    }

    /// SiLU's gradient decays like `x*exp(x)`, so it is still representable far
    /// out. It must neither plateau nor truncate early -- the scalar form it
    /// replaced went to exactly zero from about x = -89, where `exp(-x)`
    /// overflows float32.
    #[test]
    fn silu_backward_tail_decays_without_truncating() {
        let xs: Vec<f32> = vec![-20.0, -40.0, -60.0, -80.0, -95.0, -105.0, -200.0];
        let gs = vec![1.0f32; xs.len()];
        for backend in available() {
            let got = run2(GradKernel::Silu, backend, &xs, &gs);
            for (i, w) in got.windows(2).enumerate() {
                assert!(
                    w[1].abs() < w[0].abs() || w[1] == 0.0,
                    "{backend:?}: stopped decaying at {i}: {got:?}"
                );
            }
            // Still nonzero where the true value is representable ...
            assert!(got[4] != 0.0, "{backend:?}: truncated at x = -95: {got:?}");
            // ... and zero once it is not.
            assert_eq!(got[6], 0.0, "{backend:?}: should underflow at x = -200");
        }
    }

    /// `softplus` at a `beta` other than one, where the kernel multiplies by
    /// the reciprocal of `beta` rather than dividing by it: still the float32
    /// nearest the exact value, on every backend.
    #[test]
    fn softplus_with_a_beta_is_the_nearest_float32() {
        let xs: Vec<f32> = sample_inputs()
            .into_iter()
            .filter(|v| v.is_finite() && v.abs() < 1e6)
            .collect();
        for beta in [0.5f64, 2.0, 3.0, 10.0, 0.1] {
            let kind = Activation::Softplus {
                beta,
                threshold: SOFTPLUS_THRESHOLD,
            };
            let wants: Vec<f32> = xs.iter().map(|&x| activation_value_f32(x, kind)).collect();
            for backend in available() {
                let mut out = vec![MaybeUninit::uninit(); xs.len()];
                F32Kernel(backend).softplus(&xs, &mut out, beta, SOFTPLUS_THRESHOLD);
                for ((&x, got), want) in xs.iter().zip(out).zip(&wants) {
                    let got = unsafe { got.assume_init() };
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "beta {beta}/{backend:?}: softplus({x:e}) gave {got:e}, want {want:e}"
                    );
                }
            }
        }
    }

    /// `mish`'s float32 tail, about `x e^x`, is representable down to
    /// `x = -110`; the float32 ratio this replaced was a quarter low at -103
    /// and zero at -104, where -7.1e-44 is a value.
    #[test]
    fn mish_keeps_its_subnormal_tail() {
        let xs: Vec<f32> = vec![
            -87.0,
            -95.0,
            -103.0,
            -104.0,
            -108.0,
            -112.0,
            -1e30,
            f32::MIN,
        ];
        for backend in available() {
            let got = run(Op::Mish, backend, &xs);
            for (&x, &have) in xs.iter().zip(got.iter()) {
                let want = reference(Op::Mish, x);
                assert!(
                    ulps_apart(have, want) <= 1,
                    "{backend:?}: mish({x:e}) gave {have:e}, want {want:e}"
                );
            }
            assert!(got[3] != 0.0 && got[3] < 0.0, "{backend:?}: {got:?}");
            assert_eq!(got[6], 0.0);
            assert!(got[6].is_sign_negative());
        }
    }

    /// The scalar gradient the unit skeleton runs for float32 `mish`, against
    /// the derivative written from its definition in float64.
    #[test]
    fn mish_backward_matches_the_analytic_derivative() {
        let xs: Vec<f32> = sample_inputs()
            .into_iter()
            .filter(|v| v.is_finite() && v.abs() < 1e30)
            .chain([-103.0, -104.0, -110.0, 19.9, 20.1])
            .collect();
        for &x in &xs {
            let xd = x as f64;
            let e = xd.exp();
            let sp = e.ln_1p();
            let t = sp.tanh();
            let local = t + xd * (1.0 - t * t) * stable_logistic(xd);
            let want = (local * 0.75) as f32;
            let got = mish_backward_f32(x, 0.75);
            assert!(
                ulps_apart(got, want) <= 2,
                "mish'({x:e}) gave {got:e}, want {want:e}"
            );
        }
        assert!(mish_backward_f32(f32::NAN, 1.0).is_nan());
        assert!(mish_backward_f32(1.0, f32::NAN).is_nan());
        assert_eq!(mish_backward_f32(f32::NEG_INFINITY, 1.0), 0.0);
        assert_eq!(mish_backward_f32(f32::INFINITY, 1.0), 1.0);
    }

    #[test]
    fn gelu_backward_propagates_nan() {
        for op in [GradKernel::GeluErf, GradKernel::GeluTanh, GradKernel::Silu] {
            for backend in available() {
                let got = run2(op, backend, &[f32::NAN, 1.0, 1.0], &[1.0, f32::NAN, 1.0]);
                assert!(got[0].is_nan(), "{op:?}/{backend:?}: NaN input");
                assert!(got[1].is_nan(), "{op:?}/{backend:?}: NaN gradient");
                assert!(got[2].is_finite());
            }
        }
    }
}
