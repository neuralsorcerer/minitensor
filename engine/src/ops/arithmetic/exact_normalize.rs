// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The gradient of a slice taken over its 1- or 2-norm, each slope rounded
//! once.
//!
//! A slice `x` over its norm, times a scale `c` -- one for `normalize`, the
//! cap for `renorm` -- moves at an incoming gradient `g` by `c (g - d (x .
//! g) / |x|) / |x|`, for `d` the direction `x / |x|` of the 2-norm or the
//! signs of the 1-norm: the slope at `k` is `c (g_k S - x_k D) / S^(3/2)`
//! for `S` the sum of the squares and `D` the dot, or `c (g_k L - sign(x_k)
//! D) / L²` for `L` the sum of the magnitudes. Formed in float64 as a
//! difference and a quotient, a float64 slope was within two ulps of its
//! value, and a float32 one was rounded twice.
//!
//! Here the sums are carried over the slices scaled by powers of two, the
//! multiple `D / S` -- or `D / L` -- is taken as a pair within its bound,
//! and each difference `g_k - (D / S) x_k` is formed whole beside it, as
//! the cosine's slopes form theirs: a slope is rounded where its bound
//! settles it. Where it does not -- a difference that all but cancels, or
//! is exactly zero, or an entry the scaling took below the normal range --
//! the slope is formed in whole numbers: `N = c (g_k S - x_k D)`, or `c
//! (g_k L - sign(x_k) D)`, from the pieces of the exact sums, and the slope
//! the value nearest `N / L²`, or the root of `N² / S³` signed as `N` is,
//! by long division.

use super::cosine_terms::{pieces, power_into};
use super::divergence::{Quotient, Root, root_rounding, rounding};
use super::norm::Nearest;
use super::{
    Carried, Element, Output, Total, binary_exponent, power_of_two, product_of, root_parts,
    trimmed, two_sum,
};
use crate::ops::arithmetic::extended::{Pair, error_of};

/// The value nearest every number within a bound of a pair, where that is
/// one value; see `Output::settle`.
type Settle = fn(f64, f64, f64) -> Option<f64>;

/// Each slope of a slice `x`, finite and not all zeros, taken over its norm
/// -- the 1-norm with `taxicab`, else the 2-norm -- times `scale`, at a
/// finite incoming gradient `g`, into `out`: the value of `T` nearest the
/// exact slope, `+0` for an exact zero, and for an infinite scale the
/// slope's sign's infinity, NaN for an exact zero. `scratch` is room for
/// the two slices scaled.
#[inline]
pub(crate) fn normalized_slopes<T: Output>(
    (x, g): (&[f64], &[f64]),
    taxicab: bool,
    scale: f64,
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    let rounding = (
        Nearest::of::<T>().settle,
        rounding::<T>(),
        root_rounding::<T>(),
    );
    slopes((x, g), taxicab, scale, rounding, scratch, out);
}

/// [`normalized_slopes`], rounded by the three it is handed: a bound's
/// settling, the quotient of two totals and the root of one.
fn slopes(
    (x, g): (&[f64], &[f64]),
    taxicab: bool,
    scale: f64,
    rounding: (Settle, Quotient, Root),
    scratch: &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) {
    if scale == 0.0 || x.len() == 1 || g.iter().all(|&v| v == 0.0) {
        // Every slope is exactly zero: a slice of one entry is its sign
        // whatever it moves by.
        return out.fill(if scale.is_infinite() { f64::NAN } else { 0.0 });
    }
    let open = if scale.is_finite() {
        bounded_slopes((x, g), taxicab, scale, rounding.0, scratch, out)
    } else {
        (0..x.len()).collect()
    };
    if !open.is_empty() {
        exact_slopes((x, g), taxicab, scale, (rounding.1, rounding.2), out, &open);
    }
}

/// The sign of `v` as a float: one, minus one, or zero.
#[inline(always)]
fn sign(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { 1f64.copysign(v) }
}

/// The slopes of [`normalized_slopes`] whose bounds settle them, into
/// `out`, and the slots they leave open.
///
/// The slices are scaled into `scratch` by the powers of two that bring
/// each largest magnitude into `[1, 2)` -- a slope of the scaled slices is
/// this one's times `2^(power_g - power_x)` -- and their sums carried, with
/// what entries the scaling took below the normal range may leave out of
/// each in its slack. `q = D / S`, or `D / L`, is a pair within its bound;
/// each difference `g_k - q w_k`, `w_k` the entry or for the 1-norm its
/// sign, is formed whole beside it; and the slope `(g_k - q w_k) (m / A)`,
/// for the scale `m 2^e` with `m` in `[1, 2)` in size and `A` the length --
/// the root of `S`, or `L` -- a pair within its own bound, is settled at
/// `2^(e + power_x - power_g)` times itself.
fn bounded_slopes(
    (x, g): (&[f64], &[f64]),
    taxicab: bool,
    scale: f64,
    settle: Settle,
    (a, b): &mut (Vec<f64>, Vec<f64>),
    out: &mut [f64],
) -> Vec<usize> {
    let (power_x, (x1, x2)) = power_into(x);
    let (power_g, (g1, g2)) = power_into(g);
    a.clear();
    a.extend(x.iter().map(|v| v * x1 * x2));
    b.clear();
    b.extend(g.iter().map(|v| v * g1 * g2));
    let (a, b) = (&a[..], &b[..]);
    // What values lost below the normal range, their bits or their
    // products' errors, may leave out of a carried sum.
    let lost = a.len() as f64 * f64::from_bits(4);
    let length = if taxicab {
        for (slot, v) in out.iter_mut().zip(a) {
            *slot = v.abs();
        }
        f64::block(out)
    } else {
        f64::carried_dot(a, a)
    };
    let pair = |carried: Carried| {
        let (high, low) = two_sum(carried.sum, carried.error);
        (high, low, carried.slack + lost)
    };
    let ((s1, s2, ss), (d1, d2, sd)) = (pair(length), pair(f64::carried_dot(a, b)));
    let (n1, n2, bn, ordinary) = if taxicab {
        (s1, s2, ss, true)
    } else {
        root_parts::<false>(Carried {
            sum: s1,
            error: s2,
            slack: ss,
        })
    };
    if !ordinary || ss > s1 * 2f64.powi(-40) {
        return (0..a.len()).collect();
    }
    // `q` as a pair, and how far it may lie from the exact one.
    let q = Pair(d1, d2).div::<false>(Pair(s1, s2));
    let size = q.0.abs() + q.1.abs();
    let off = (sd + size * ss) / (s1 * (1.0 - 2f64.powi(-50))) * (1.0 + 2f64.powi(-40))
        + size * 2f64.powi(-100)
        + 2f64.powi(-1060);
    let length_bound = bn / n1 * (1.0 + 2f64.powi(-40)) + 2f64.powi(-100);
    // `m / A` as a pair, for the scale `m 2^power`.
    let power = binary_exponent(scale.abs());
    let inverse = Pair(libm::scalbn(scale, -power), 0.0).div::<false>(Pair(n1, n2));
    // What a difference's bound becomes through it, with room for the
    // roundings on the way.
    let reach = inverse.0.abs() * (1.0 + 2f64.powi(-49));
    // `2^(power + power_x - power_g)` as two factors, each a float where
    // a slope that both leave in the range needs it.
    let shift = power + power_x - power_g;
    let (f1, f2) = (power_of_two(shift / 2), power_of_two(shift - shift / 2));
    let below = |v: f64| v.abs() < 2f64.powi(-900);
    let mut open = Vec::new();
    for (k, (&u, &y)) in a.iter().zip(b).enumerate() {
        let w = if taxicab { sign(u) } else { u };
        let p = q.0 * w;
        // A sign takes the multiple exactly.
        let e = if taxicab {
            0.0
        } else {
            error_of::<false>(q.0, w, p)
        };
        let (h, low) = two_sum(y, -p);
        let tail = (low - e) - q.1 * w;
        let (r1, r2) = two_sum(h, tail);
        let bound = w.abs() * off
            + (low.abs() + e.abs() + 2.0 * (q.1 * w).abs()) * 2f64.powi(-52)
            + 2f64.powi(-1070);
        let size = r1.abs() * (1.0 - 2f64.powi(-50));
        // An entry the scaling may have taken below the normal range, or a
        // product too near it for its error to split off exactly, is left
        // to the sums in whole numbers; so is an exact zero.
        let lost = (x[k] != 0.0 && below(u)) || (g[k] != 0.0 && below(y)) || (p != 0.0 && below(p));
        if lost || bound > size * 2f64.powi(-40) {
            open.push(k);
            continue;
        }
        let slope = Pair(r1, r2).mul::<false>(inverse);
        // Clear of the subnormals before the power of two and after it, and
        // so on the way between: the leading part is scaled exactly, and
        // the trailing one within the least subnormal.
        let (value, rest) = (slope.0 * f1 * f2, slope.1 * f1 * f2);
        let fine = (2f64.powi(-900)..=2f64.powi(900)).contains(&slope.0.abs())
            && (2f64.powi(-960)..=2f64.powi(960)).contains(&value.abs());
        // How far the slope may lie from the pair: the difference's bound
        // through `m / A`, the length's relative one, and what the pairs'
        // own products and quotient may leave.
        let far = (bound * reach * f1 * f2 + value.abs() * length_bound) * (1.0 + 2f64.powi(-38))
            + value.abs() * 2f64.powi(-98)
            + 2f64.powi(-1070);
        let settled = fine.then(|| settle(value, rest, far)).flatten();
        match settled {
            Some(value) => out[k] = value,
            None => open.push(k),
        }
    }
    open
}

/// The slopes of [`normalized_slopes`] at `slots` in whole numbers, from
/// the exact sums of the slices as they stand: `N = c (g_k S - x_k D)`, or
/// `c (g_k L - sign(x_k) D)`, from the pieces of the sums, and the value
/// nearest `N / L²`, or the root of `N² / S³` signed as `N` is; `+0` for an
/// exact zero. An infinite `c` takes `N`'s sign's infinity, and NaN for an
/// exact zero.
#[cold]
#[inline(never)]
fn exact_slopes(
    (x, g): (&[f64], &[f64]),
    taxicab: bool,
    scale: f64,
    (quotient, root): (Quotient, Root),
    out: &mut [f64],
    slots: &[usize],
) {
    let finite = |total: Result<Total, f64>| total.expect("finite values");
    let length = finite(if taxicab {
        Total::of_wide(x.iter().map(|v| v.abs()))
    } else {
        Total::of_products(x.iter().map(|&v| (v, v)))
    });
    let dot = finite(Total::of_products(x.iter().copied().zip(g.iter().copied())));
    let (lengths, dots) = (pieces(&length), pieces(&dot));
    // `L²`, or `S³`.
    let (_, limbs, least) = length.difference();
    let (limbs, least) = trimmed(&limbs, least);
    let (mut power, mut at) = (product_of(limbs, limbs), 2 * least);
    if !taxicab {
        power = product_of(&power, limbs);
        at += least;
    }
    let divisor = Total::of_magnitude(power, at);
    let c = if scale.is_finite() { scale } else { 1.0 };
    for &k in slots {
        let w = if taxicab { sign(x[k]) } else { x[k] };
        let terms: Vec<([f64; 4], i32)> = (lengths.iter())
            .map(|&(piece, at)| ([c, g[k], piece, 1.0], at))
            .chain(dots.iter().map(|&(piece, at)| ([-c, w, piece, 1.0], at)))
            .collect();
        let (negative, limbs, least) = Total::of_scaled(&terms).difference();
        let (limbs, least) = trimmed(&limbs, least);
        if limbs.is_empty() {
            out[k] = if scale.is_finite() { 0.0 } else { f64::NAN };
            continue;
        }
        let sign = if negative { -1.0 } else { 1.0 };
        out[k] = sign
            * if !scale.is_finite() {
                scale
            } else if taxicab {
                quotient(Total::of_magnitude(limbs.to_vec(), least), divisor.clone())
            } else {
                let square = Total::of_magnitude(product_of(limbs, limbs), 2 * least);
                root(square, divisor.clone())
            };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::log_cosh::tests::draw;

    /// [`slopes`] of a slice, rounded to `T`, and every slope in whole
    /// numbers.
    fn both<T: Output>(x: &[f64], g: &[f64], taxicab: bool, scale: f64) -> [Vec<f64>; 2] {
        let rounding = (
            Nearest::of::<T>().settle,
            rounding::<T>(),
            root_rounding::<T>(),
        );
        let mut out = vec![0.0; x.len()];
        slopes(
            (x, g),
            taxicab,
            scale,
            rounding,
            &mut Default::default(),
            &mut out,
        );
        let mut exact = vec![0.0; x.len()];
        let every: Vec<usize> = (0..x.len()).collect();
        exact_slopes(
            (x, g),
            taxicab,
            scale,
            (rounding.1, rounding.2),
            &mut exact,
            &every,
        );
        [out, exact]
    }

    /// A slice, its incoming gradient, whether the norm is the 1-norm, the
    /// scale, and the slopes it should give.
    type Case<'a> = (&'a [f64], &'a [f64], bool, f64, &'a [f64]);

    /// Whether two runs of floats agree bit for bit, the signs of zeros
    /// with them.
    fn same(got: &[f64], want: &[f64]) -> bool {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[test]
    fn slopes_are_the_nearest_floats() {
        let inf = f64::INFINITY;
        // (x, g, taxicab, scale, the float64 slopes) from exact fractions.
        let cases: [Case; 10] = [
            (&[3.0, 4.0], &[1.0, 0.0], false, 1.0, &[0.128, -0.096]),
            (
                &[3.0, 4.0],
                &[1.0, 0.0],
                true,
                1.0,
                &[0.081_632_653_061_224_48, -0.061_224_489_795_918_366],
            ),
            // Along the slice: every slope exactly zero.
            (&[1.0, 2.0, 2.0], &[2.0, 4.0, 4.0], false, 1.0, &[0.0; 3]),
            (
                &[0.1, -0.7, 0.3],
                &[0.2, 0.9, -0.4],
                false,
                0.5,
                &[
                    0.210_729_508_452_011_55,
                    0.022_065_917_115_393_883,
                    -0.018_756_029_548_084_8,
                ],
            ),
            (
                &[0.1, -0.7, 0.3],
                &[0.2, 0.9, -0.4],
                true,
                0.5,
                &[
                    0.392_561_983_471_074_4,
                    0.107_438_016_528_925_64,
                    0.119_834_710_743_801_66,
                ],
            ),
            // Among the subnormals, past the range, and far above it.
            (
                &[1e300, -1e300, 3e299],
                &[1e-10, 3e-10, 0.0],
                false,
                1.0,
                &[
                    1.353_642_180_484_33e-310,
                    1.413_215_674_98e-310,
                    1.985_783_149_855e-311,
                ],
            ),
            (
                &[1e-300, 3e-300],
                &[5e-20, -1e-20],
                false,
                1.0,
                &[1.517_893_276_880_821_9e280, -5.059_644_256_269_407e279],
            ),
            (
                &[1e-300, 3e-300],
                &[5e200, -1e200],
                false,
                1.0,
                &[inf, -inf],
            ),
            (&[1e-300, 3e-300], &[5e200, -1e200], true, 1.0, &[inf, -inf]),
            // An entry far below the rest.
            (
                &[2.0, 1e-200, -3.0],
                &[1.0, 7.0, 0.5],
                false,
                3.0,
                &[
                    0.768_046_425_542_624_9,
                    5.824_352_060_364_906,
                    0.512_030_950_361_75,
                ],
            ),
        ];
        for (x, g, taxicab, scale, want) in cases {
            for got in both::<f64>(x, g, taxicab, scale) {
                assert!(
                    same(&got, want),
                    "{x:?} {g:?} {taxicab}: {got:?} against {want:?}"
                );
            }
        }
        // (x, g, taxicab, scale, the float32 slopes), the operands float32's.
        let cases: [Case; 5] = [
            (
                &[3.0, 4.0],
                &[1.0, 0.0],
                false,
                1.0,
                &[0.128_000_006_079_673_77, -0.096_000_000_834_465_03],
            ),
            (
                &[1.0, -2.0, 0.0],
                &[-1.0, 2.0, 5.0],
                true,
                1.0,
                &[
                    0.222_222_223_877_906_8,
                    0.111_111_111_938_953_4,
                    1.666_666_626_930_236_8,
                ],
            ),
            // The first slope is exactly `1 + 2^-24 + 2^-60`, past the
            // halfway point `1 + 2^-24`, which a float64 on the way to it
            // rounds to and float32 takes to 1.
            (
                &[1.0, 1.0, 1.0],
                &[4.5, -9.0 * 2f64.powi(-24), -9.0 * 2f64.powi(-60)],
                true,
                1.0,
                &[
                    1.000_000_119_209_289_6,
                    -0.500_000_119_209_289_6,
                    -0.499_999_940_395_355_2,
                ],
            ),
            (&[1.0, 2.0, 2.0], &[2.0, 4.0, 4.0], false, 1.0, &[0.0; 3]),
            (
                &[2.0, 0.0, -3.0],
                &[1.0, 7.0, 0.5],
                true,
                3.0,
                &[
                    0.540_000_021_457_672_1,
                    4.199_999_809_265_137,
                    0.360_000_014_305_114_75,
                ],
            ),
        ];
        for (x, g, taxicab, scale, want) in cases {
            for got in both::<f32>(x, g, taxicab, scale) {
                assert!(
                    same(&got, want),
                    "{x:?} {g:?} {taxicab}: {got:?} against {want:?}"
                );
            }
        }
    }

    #[test]
    fn whole_numbers_agree_with_the_bounded_pairs() {
        let mut state = 41;
        let (mut slots, mut open) = (0usize, 0usize);
        for case in 0..1200 {
            let len = 1 + case % 11;
            // Exponents near one another, then far apart; and every third
            // incoming gradient along the slice but for a little.
            let spread = if case % 2 == 0 { (-4, 4) } else { (-300, 300) };
            let x: Vec<f64> = (0..len).map(|_| draw(&mut state, spread)).collect();
            let c = draw(&mut state, (-3, 3));
            let g: Vec<f64> = if case % 3 == 0 {
                let little = (case % 40) as i32;
                (x.iter())
                    .map(|&v| c * v + draw(&mut state, (-20 - little, -10 - little)) * v)
                    .collect()
            } else {
                (0..len).map(|_| draw(&mut state, spread)).collect()
            };
            let scale = draw(&mut state, (-8, 8)).abs();
            let narrow =
                |v: &[f64]| -> Vec<f64> { v.iter().map(|&u| f64::from(u as f32)).collect() };
            for taxicab in [false, true] {
                let [got, want] = both::<f64>(&x, &g, taxicab, scale);
                assert!(same(&got, &want), "{x:?} {g:?} {taxicab} {scale}");
                if case % 2 == 0 {
                    let (x, g) = (narrow(&x), narrow(&g));
                    let scale = f64::from(scale as f32);
                    let [got, want] = both::<f32>(&x, &g, taxicab, scale);
                    assert!(same(&got, &want), "{x:?} {g:?} {taxicab} {scale}");
                }
                if case % 6 == 2 && len > 1 {
                    // A slice of ordinary values, its incoming gradient no
                    // nearer it than chance: the bounds settle its slopes.
                    let rounding = (
                        Nearest::of::<f64>().settle,
                        rounding::<f64>(),
                        root_rounding::<f64>(),
                    );
                    let mut out = vec![0.0; len];
                    let left = bounded_slopes(
                        (&x, &g),
                        taxicab,
                        scale,
                        rounding.0,
                        &mut Default::default(),
                        &mut out,
                    );
                    slots += len;
                    open += left.len();
                }
            }
        }
        assert!(open * 100 <= slots, "{open} of {slots} slopes left open");
    }
}
