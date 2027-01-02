// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The modified Bessel functions of the first kind of orders zero and one,
//! `I_0` and `I_1`, scaled by `e^-|x|` and not, and their slopes: each the
//! float nearest its exact value.
//!
//! Below [`SPLIT`] each is its power series in pairs, every term positive and
//! `(t/2)^2 / (k (k + v))` of the one before, times `e^-t` as a pair for the
//! scaled ones. Past it the asymptotic series of `sqrt(2 pi t) e^-t I_v(t)`
//! in pairs, whose coefficients past the first are of one sign for both
//! orders, over `sqrt(2 pi t)`, times `e^t` for the others. The slopes are
//! those series' own combinations, term by term, so that nothing cancels but
//! where `i0e`'s and `i1e`'s two parts do. Each is settled by a bound on what
//! its pairs may lack; where the bound cannot say, the same series in whole
//! numbers -- the power series below 2980, and past it the asymptotic one,
//! whose terms fall there by sixty and more at each step.

use super::*;

/// Where the power series gives way to the asymptotic one. At 45 the power
/// series takes some seventy terms, and the asymptotic series, to where its
/// terms fall under 2^-106, leaves out under 2^-97 of itself, beside the
/// exponentially small part, `e^-90`.
const SPLIT: f64 = 45.0;

/// Past this the scaled functions in whole numbers are the asymptotic series:
/// `e^-t` in whole numbers is taken to 2980.
const FAR: f64 = 2980.0;

/// `2 pi` as a pair, within 2^-107 of itself.
const TWO_PI: Pair = Pair(std::f64::consts::TAU, 2.449_293_598_294_706_4e-16);

/// `1 / (k (k + v))` for `k` from 1 to 100 and `v` zero and one: the power
/// series' divisors.
const RECIPROCALS: [[Pair; 100]; 2] = {
    let mut table = [[Pair(0.0, 0.0); 100]; 2];
    let mut k = 0;
    while k < 100 {
        let d = (k + 1) as f64;
        table[0][k] = reciprocal_pair(d * d);
        table[1][k] = reciprocal_pair(d * (d + 1.0));
        k += 1;
    }
    table
};

/// `(S, W)` for `t` from zero below [`SPLIT`]: `S = Σ q^k / (k! (k + v)!)` for
/// `q = (t/2)^2`, so that `I_v(t) = (t/2)^v S`, and `W = Σ (2k + v) q^k / (k!
/// (k + v)!)`, so that `I_1'(t) = W / 2`. Every term positive and `q / (k (k +
/// v))` of the one before, each within `3k` roundings of its own, to where
/// one past `t / 2` falls under 2^-106 of the sum, at most some seventy: each
/// within some 2^-96 of itself. `W` only where `WEIGHTED`, zero otherwise.
#[inline(always)]
fn series<const FMA: bool, const WEIGHTED: bool>(order: usize, t: f64) -> (Pair, Pair) {
    let half = 0.5 * t;
    let quarter = Pair(half * half, error_of::<FMA>(half, half, half * half));
    let v = order as f64;
    let (mut term, mut sum, mut weighted) = (Pair(1.0, 0.0), Pair(1.0, 0.0), Pair(v, 0.0));
    for (k, reciprocal) in RECIPROCALS[order].iter().enumerate() {
        term = term.mul::<FMA>(quarter).mul::<FMA>(*reciprocal);
        sum = sum.add(term);
        if WEIGHTED {
            let weight = 2.0 * (k + 1) as f64 + v;
            weighted = weighted.add(term.mul::<FMA>(Pair(weight, 0.0)));
        }
        if (k + 1) as f64 > half && term.0 <= sum.0 * power_of_two(-106) {
            break;
        }
    }
    (sum, weighted)
}

/// `([A_0, A_1, D, E], bound)` for `t` from [`SPLIT`]: `A_v = Σ c_k(v) / t^k`,
/// the asymptotic series of `sqrt(2 pi t) e^-t I_v(t)`, `c_0 = 1` and `c_k =
/// c_(k-1) ((2k - 1)^2 - 4 v^2) / (8k)` -- each `c_k(0)` positive, each `c_k(1)`
/// past the first negative -- and term by term `D = A_1 - A_0`, each term of
/// one sign, and `E = A_0 - A_1 - A_1 / t`, of one sign past its first, both
/// with no first term and so some `1 / 2t` in size. To where a term falls
/// under 2^-107 of `1 / t`: what is left out of each is under `64 sqrt(k)`
/// times the first term it leaves out, which past `SPLIT` is far beyond the
/// factor the series' remainder takes -- under four times the larger of the
/// two orders' terms, for `E`'s -- and the exponentially small part, `4
/// e^-2t`: an absolute `bound`. Each term is within `4k` roundings of its
/// own. For `t` up to 2^600, where the terms after the first stay normal.
fn asymptotic<const FMA: bool>(t: f64) -> ([Pair; 4], f64) {
    let inverse = Pair(1.0, 0.0).div::<FMA>(Pair(t, 0.0));
    let (mut zero, mut one) = (Pair(1.0, 0.0), Pair(1.0, 0.0));
    let mut sums = [
        Pair(1.0, 0.0),
        Pair(1.0, 0.0),
        Pair(0.0, 0.0),
        Pair(0.0, 0.0),
    ];
    let mut k = 1.0;
    loop {
        let before = one;
        let odd = 2.0 * k - 1.0;
        let step = |c: Pair, numerator: f64| {
            c.mul::<FMA>(inverse)
                .mul::<FMA>(Pair(numerator, 0.0))
                .div::<FMA>(Pair(8.0 * k, 0.0))
        };
        zero = step(zero, odd * odd);
        one = step(one, (odd - 2.0) * (odd + 2.0));
        let left = zero.0.abs().max(one.0.abs());
        if left * t < power_of_two(-107) {
            let bound = 256.0 * k.sqrt() * left + 4.0 * (-2.0 * t).exp();
            return (sums, bound);
        }
        sums[0] = sums[0].add(zero);
        sums[1] = sums[1].add(one);
        sums[2] = sums[2].add(one.add(zero.neg()));
        sums[3] = sums[3]
            .add(zero.add(one.neg()))
            .add(before.mul::<FMA>(inverse).neg());
        k += 1.0;
    }
}

/// `1 / sqrt(2 pi t)` as a pair, within 2^-103 of itself, for `t` up to
/// 2^600, where the square's second part stays normal: the float's root and
/// one Newton step on the pair `2 pi t`.
#[inline(always)]
fn inverse_root<const FMA: bool>(t: f64) -> Pair {
    let s = TWO_PI.mul::<FMA>(Pair(t, 0.0));
    let r = 1.0 / s.0.sqrt();
    let residual = Pair(1.0, 0.0).add(
        s.mul::<FMA>(Pair(r * r, error_of::<FMA>(r, r, r * r)))
            .neg(),
    );
    Pair(r, 0.0).add(residual.mul::<FMA>(Pair(0.5 * r, 0.0)))
}

one_copy! {
    /// See [`magnitude_inner`].
    fn magnitude = magnitude_inner(t: f64, order: usize, scaled: bool, slope: bool) -> Option<(Pair, i32, f64)>
}

/// `(p, n, share)`: the value or slope, as `slope` says, of `I_v` -- or with
/// `scaled` of `e^-|x| I_v(x)` -- at `t = |x|`, from zero and finite, without
/// the sign an odd one takes from `x`, as `p 2^n` within a relative `share`
/// of it; or None for an unscaled one past 1000, whose value is infinite and
/// whose slope is near `e^t / sqrt(2 pi t)`, which [`far_size`] measures.
///
/// `I_1`'s factor `t / 2` is `t` at 2^-1, exact for the subnormals too, and
/// below 2^-500 `t 2^600` at 2^-601, which keeps the product where
/// [`settle_scaled`] settles it. Past 2^600 each `A_v` is one and `D` and
/// `E` are `-1 / 2t`, their other terms under 2^-598 of them, taken at `t`
/// 2^600 down with the powers of two apart, so that none of it leaves the
/// floats' range.
///
/// The slopes: `I_0' = I_1`; `I_1' = W / 2` below the split, `I_0 - I_1 /
/// t` past it; the scaled ones `e^-t (I_1 - I_0)` and `e^-t (I_1' - I_1)`,
/// which below the split cancel, by as much as `2t` and about the latter's
/// zero near 1.5451 without end, the bound then the larger by as much, and
/// past it `D` and `E`.
#[inline(always)]
fn magnitude_inner<const FMA: bool>(
    t: f64,
    order: usize,
    scaled: bool,
    slope: bool,
) -> Option<(Pair, i32, f64)> {
    let (order, slope) = if slope && order == 0 && !scaled {
        (1, false)
    } else {
        (order, slope)
    };
    if !scaled && t > 1000.0 {
        return None;
    }
    if t > power_of_two(600) {
        let small = t * power_of_two(-600);
        let root = inverse_root::<FMA>(small);
        if !slope {
            return Some((root, -300, power_of_two(-95)));
        }
        let half = Pair(-0.5, 0.0).div::<FMA>(Pair(small, 0.0));
        return Some((half.mul::<FMA>(root), -900, power_of_two(-95)));
    }
    let half = Pair(0.5 * t, 0.0);
    if t < SPLIT {
        let decay = if scaled {
            exp_pair::<FMA>(Pair(-t, 0.0))
        } else {
            Pair(1.0, 0.0)
        };
        let share = power_of_two(-95);
        let (parts, n, share) = if !slope {
            let (sum, _) = series::<FMA, false>(order, t);
            if order == 0 {
                (sum, 0, share)
            } else {
                let lift = if t < power_of_two(-500) { 600 } else { 0 };
                let linear = Pair(t * power_of_two(lift), 0.0);
                (sum.mul::<FMA>(linear), -1 - lift, share)
            }
        } else if !scaled {
            let (_, weighted) = series::<FMA, true>(1, t);
            (Pair(0.5 * weighted.0, 0.5 * weighted.1), 0, share)
        } else {
            let (one, weighted) = series::<FMA, true>(1, t);
            let one = one.mul::<FMA>(half);
            let other = if order == 0 {
                series::<FMA, false>(0, t).0
            } else {
                Pair(0.5 * weighted.0, 0.5 * weighted.1)
            };
            let difference = if order == 0 {
                one.add(other.neg())
            } else {
                other.add(one.neg())
            };
            let size = one.0.abs() + other.0.abs();
            (difference, 0, share * size / difference.0.abs())
        };
        return Some((parts.mul::<FMA>(decay), n, share));
    }
    let (sums, bound) = asymptotic::<FMA>(t);
    let root = inverse_root::<FMA>(t);
    let (parts, relative) = if !slope {
        (sums[order], bound)
    } else if !scaled {
        let inverse = Pair(1.0, 0.0).div::<FMA>(Pair(t, 0.0));
        (sums[0].add(sums[1].mul::<FMA>(inverse).neg()), 2.0 * bound)
    } else {
        let difference = sums[2 + order];
        (difference, bound / difference.0.abs())
    };
    let share = power_of_two(-95) + 2.0 * relative;
    let value = parts.mul::<FMA>(root);
    if scaled {
        return Some((value, 0, share));
    }
    let (rise, n) = exp_split::<FMA>(Pair(t, 0.0));
    Some((value.mul::<FMA>(rise), n, share))
}

/// About `log2` of `e^t / sqrt(2 pi t)`, the size of the unscaled slopes
/// past 1000: within far less than [`far_product`]'s margins of their own, and
/// infinite for the largest floats.
fn far_size(t: f64) -> f64 {
    t * LOG2_E.0 - 0.5 * (std::f64::consts::TAU.log2() + t.log2())
}

/// Whether the value, or the slope, of order `order` takes the sign of `x`:
/// `I_1` and its scaled form are odd, and so are the slopes of the even
/// ones.
fn odd(order: usize, slope: bool) -> bool {
    (order == 1) != slope
}

/// `I_v(x)`, or with `scaled` `e^-|x| I_v(x)`, settled: NaN itself; at the
/// infinities their limits; and from [`magnitude`] by its bound, with the
/// sign of `x` for order one.
#[inline(always)]
pub(super) fn bessel_value<const FMA: bool>(x: f64, order: usize, scaled: bool) -> Option<f64> {
    let t = x.abs();
    let sign = if odd(order, false) {
        1f64.copysign(x)
    } else {
        1.0
    };
    if t.is_nan() {
        return Some(x);
    }
    if t.is_infinite() {
        return Some(if scaled { 0.0 } else { f64::INFINITY } * sign);
    }
    if t == 0.0 {
        return Some(if order == 1 { x } else { 1.0 });
    }
    let Some((p, n, share)) = magnitude::<FMA>(t, order, scaled, false) else {
        return Some(f64::INFINITY * sign);
    };
    settle_scaled(p, n, share).map(|v| v * sign)
}

/// `g` times the slope of `I_v`, or with `scaled` of `e^-|x| I_v(x)`,
/// settled: NaN beside a NaN; at the infinities `g` times their limits,
/// `+-inf` and `-0`; at zero `g / 2` for order one, and for order zero `g
/// I_1(x)`, a zero signed as `x`, or for the scaled one the kink between -1
/// and 1, a zero; from [`magnitude`] by its bound, with the sign of `x` for
/// the slopes of the even ones; and for the unscaled ones past 1000 the
/// product's infinity or zero where it lies far outside the floats, and the
/// whole numbers between, where a small `g` brings it back into range.
#[inline(always)]
pub(super) fn bessel_slope<const FMA: bool>(
    x: f64,
    g: f64,
    order: usize,
    scaled: bool,
) -> Option<f64> {
    let t = x.abs();
    let sign = if odd(order, true) {
        1f64.copysign(x)
    } else {
        1.0
    };
    if t.is_nan() {
        return Some(x + g);
    }
    if t.is_infinite() {
        return Some(if scaled { -0.0 } else { f64::INFINITY } * sign * g);
    }
    if t == 0.0 {
        return Some(match (order, scaled) {
            (1, _) => 0.5 * g,
            (_, false) => x * g,
            _ => 0.0 * g,
        });
    }
    let Some((p, n, share)) = magnitude::<FMA>(t, order, scaled, true) else {
        return far_product(g, far_size(t), sign);
    };
    times_scaled::<FMA>(p, n, sign * g, share)
}

/// `t / 2` in whole numbers, exact for the subnormals too.
fn half_of(t: f64) -> Wide {
    let mut half = Wide::of(t);
    half.e -= 1;
    half
}

/// `g` times the slope as [`bessel_slope`] takes it, from [`magnitude`]
/// unsettled, with fused multiply-adds where the CPU has them: within some
/// 2^-94 of the exact product, which a float32 slope is narrowed from.
pub(super) fn slope_estimate(x: f64, g: f64, order: usize, scaled: bool) -> f64 {
    let t = x.abs();
    if !t.is_finite() || t == 0.0 {
        return bessel_slope::<false>(x, g, order, scaled).unwrap_or(f64::NAN);
    }
    let sign = if odd(order, true) {
        1f64.copysign(x)
    } else {
        1.0
    };
    let parts = if super::super::fused() || cfg!(target_arch = "aarch64") {
        magnitude::<true>(t, order, scaled, true)
    } else {
        magnitude::<false>(t, order, scaled, true)
    };
    let Some((p, n, _)) = parts else {
        return far_product(g, far_size(t), sign).unwrap_or(f64::INFINITY * sign * g);
    };
    let half = n / 2;
    p.0 * (sign * g) * power_of_two(half) * power_of_two(n - half)
}

/// `(S, W)` of [`series`] to `l` limbs, as wide as it takes: every term
/// positive and within `l + 1` limbs' rounding, at most some 4000 of them.
fn series_wide(order: usize, t: f64, l: usize) -> (Wide, Wide) {
    let half = half_of(t);
    let quarter = half.times(&half, l + 1);
    let v = order as u64;
    let (mut term, mut sum) = (Wide::of(1.0), Wide::of(1.0));
    let mut weighted = Wide::of(order as f64);
    for k in 1u64.. {
        term = term.times(&quarter, l + 1).over(k * (k + v), l + 1);
        if k as f64 > 0.5 * t + 2.0 && term.top() < sum.top() - 64 * l as i64 - 24 {
            break;
        }
        sum = sum.plus(&term, false, l + 1);
        let weight = Wide::of((2 * k + v) as f64);
        weighted = weighted.plus(&term.times(&weight, l + 1), false, l + 1);
    }
    (sum, weighted)
}

/// The parts of [`asymptotic`] to `l` limbs past [`FAR`], each a positive
/// number: `[A_0, the head of A_1, the rest of A_1 (negative), -D, the head
/// of -E, the rest of E]`, `-E`'s head its first term, `1 / 2t`; and `1 /
/// sqrt(2 pi t)`. The terms there fall by `2t / k`, sixty and more, so to
/// where one falls under 2^-(64 l + 24) of `1 / t`, the size of `D` and `E`,
/// what is left out is far below the limbs kept; the terms' least, some
/// `e^-2t`, is far below where the last level stops.
fn asymptotic_wide(t: f64, l: usize) -> ([Wide; 6], Wide) {
    let inverse = inverse_wide(&Wide::of(t), 1.0 / t, l + 1);
    let mut two_pi_t = pi_wide(l + 1).times(&Wide::of(t), l + 1);
    two_pi_t.e += 1;
    // The guess as two roots, `2 pi t` itself overflowing past 2.9e307.
    let guess = 1.0 / (std::f64::consts::TAU.sqrt() * t.sqrt());
    let root = inverse_sqrt_wide(&two_pi_t, guess, l + 1);
    // `c_k(0)` and `|c_k(1)|` over `t^k`.
    let (mut zero, mut one) = (Wide::of(1.0), Wide::of(1.0));
    let mut parts = [
        Wide::of(1.0),
        Wide::of(1.0),
        Wide::of(0.0),
        Wide::of(0.0),
        Wide::of(0.0),
        Wide::of(0.0),
    ];
    for k in 1u64.. {
        let before = one.clone();
        let odd = 2 * k - 1;
        zero = zero
            .times(&inverse, l + 1)
            .times(&Wide::of((odd * odd) as f64), l + 1)
            .over(8 * k, l + 1);
        let factor = if k == 1 { 3 } else { (odd - 2) * (odd + 2) };
        one = one
            .times(&inverse, l + 1)
            .times(&Wide::of(factor as f64), l + 1)
            .over(8 * k, l + 1);
        if zero.top().max(one.top()) < inverse.top() - 64 * l as i64 - 24 {
            break;
        }
        parts[0] = parts[0].plus(&zero, false, l + 1);
        parts[2] = parts[2].plus(&one, false, l + 1);
        parts[3] = parts[3].plus(&zero, false, l + 1).plus(&one, false, l + 1);
        // `E`'s terms: `c_k(0) - c_k(1) - c_(k-1)(1) / t`, the last of which
        // is `-1 / t` at the first, `c_0(1)` being one.
        let shifted = before.times(&inverse, l + 1);
        if k == 1 {
            parts[4] = shifted;
            parts[5] = zero.plus(&one, false, l + 1);
        } else {
            let sum = zero.plus(&one, false, l + 1).plus(&shifted, false, l + 1);
            parts[5] = parts[5].plus(&sum, false, l + 1);
        }
    }
    (parts, root)
}

/// `I_v(x)`, or with `scaled` `e^-|x| I_v(x)`, in whole numbers for a finite
/// `x`: the power series, times `e^-t` for the scaled ones, below [`FAR`],
/// and past it the asymptotic series over `sqrt(2 pi t)`.
pub(super) fn exact_bessel(x: f64, order: usize, scaled: bool, round: Quotient) -> f64 {
    let t = x.abs();
    let sign = if odd(order, false) {
        1f64.copysign(x)
    } else {
        1.0
    };
    if !t.is_finite() || t == 0.0 || (!scaled && t > 1000.0) {
        return bessel_value::<false>(x, order, scaled).unwrap_or(f64::NAN);
    }
    let wides = |l: usize, put: &mut Put<'_>| {
        if scaled && t >= FAR {
            let (parts, root) = asymptotic_wide(t, l);
            if order == 0 {
                put(&parts[0].times(&root, l), &[(sign, 0)], &[(1.0, 0)]);
            } else {
                put(&parts[1].times(&root, l), &[(sign, 0)], &[(1.0, 0)]);
                put(&parts[2].times(&root, l), &[(-sign, 0)], &[(1.0, 0)]);
            }
            return;
        }
        let (sum, _) = series_wide(order, t, l);
        let mut value = if order == 1 {
            sum.times(&half_of(t), l + 1)
        } else {
            sum
        };
        if scaled {
            value = value.times(&exp_neg(&Wide::of(t), l + 1), l + 1);
        }
        put(&value, &[(sign, 0)], &[(1.0, 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}

/// `g` times the slope of `I_v`, or with `scaled` of `e^-|x| I_v(x)`, in
/// whole numbers for a finite `x` other than zero: the slopes of
/// [`magnitude`] from [`series_wide`] and [`asymptotic_wide`], the scaled
/// ones' two parts left to the total, which takes them as wide as their
/// cancellation needs; the unscaled ones' series to [`FAR`], past which no
/// `g` brings them back into range.
pub(super) fn exact_bessel_slope(
    x: f64,
    g: f64,
    order: usize,
    scaled: bool,
    round: Quotient,
) -> f64 {
    let t = x.abs();
    if !t.is_finite() || t == 0.0 || (!scaled && t >= FAR) {
        return bessel_slope::<false>(x, g, order, scaled).unwrap_or(f64::NAN);
    }
    let sign = if odd(order, true) {
        1f64.copysign(x)
    } else {
        1.0
    };
    let factor = sign * g;
    let size = [(g.abs(), 0)];
    let wides = |l: usize, put: &mut Put<'_>| {
        if scaled && t >= FAR {
            let (parts, root) = asymptotic_wide(t, l);
            if order == 0 {
                put(&parts[3].times(&root, l), &[(-factor, 0)], &size);
            } else {
                put(&parts[4].times(&root, l), &[(-factor, 0)], &size);
                put(&parts[5].times(&root, l), &[(factor, 0)], &size);
            }
            return;
        }
        let decay = if scaled {
            exp_neg(&Wide::of(t), l + 1)
        } else {
            Wide::of(1.0)
        };
        let (one, weighted) = series_wide(1, t, l);
        let one = one.times(&half_of(t), l + 1).times(&decay, l + 1);
        match (order, scaled) {
            (0, false) => put(&one, &[(factor, 0)], &size),
            (1, false) => put(&weighted, &[(factor, -1)], &size),
            (0, true) => {
                let (zero, _) = series_wide(0, t, l);
                put(&one, &[(factor, 0)], &size);
                put(&zero.times(&decay, l + 1), &[(-factor, 0)], &size);
            }
            _ => {
                put(&weighted.times(&decay, l + 1), &[(factor, -1)], &size);
                put(&one, &[(-factor, 0)], &size);
            }
        }
    };
    settled_total(&[], (&[], &[]), &wides, 1.0, round)
}
