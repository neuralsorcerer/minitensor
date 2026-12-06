// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! `cbrt` of a float64, and its slope, each the float nearest its exact
//! value.
//!
//! The root of `|x|` is the platform's and one Newton step on its exact
//! residual -- `y³` as products of floats, each exact as a pair, less `|x|`
//! -- settled by a bound that the step itself widens where the platform's
//! root was far out. Where the bound does not say, the float nearest the
//! root is the one whose neighbouring halfway points have cubes either side
//! of `|x|`, each compared exactly. No cube root of a float is a halfway
//! point between floats: such a point's cube has some 160 significant bits.
//! A root that is rational is a float, and `|x|` its cube.
//!
//! The slope `g / (3 y²)` is the root's pair squared; where that does not
//! settle, an exact quotient at a float root, and otherwise `g z² / 3` for
//! the inverse root `z` to as many limbs as it takes -- irrational, and so
//! never a halfway point.

use super::*;

/// `(root, share, shift)`: `∛m` for a positive finite `m` as a pair within a
/// relative `share` of it -- 2^-100 and twice the square of the step's
/// relative size, which is what a Newton step leaves of the root's own
/// error -- times `2^shift`. Past 2^900 or below 2^-900 `m` is taken 2^999
/// nearer one, so that the cube neither overflows nor leaves its errors
/// among the subnormals.
#[inline(always)]
fn root_pair<const FMA: bool>(m: f64) -> (Pair, f64, i32) {
    let shift = if m < 2f64.powi(-900) {
        -333
    } else if m > 2f64.powi(900) {
        333
    } else {
        0
    };
    let scaled = m * power_of_two(-3 * shift);
    let y = scaled.cbrt();
    let square = y * y;
    let cube = square * y;
    // `y³ - m`: the leading parts within a factor of two of each other, so
    // that their difference is exact, then the products' errors.
    let residual =
        ((cube - scaled) + error_of::<FMA>(square, y, cube)) + error_of::<FMA>(y, y, square) * y;
    let step = residual / (3.0 * square);
    let (high, low) = two_sum(y, -step);
    let share = 2f64.powi(-100) + 2.0 * (step / y) * (step / y);
    (Pair(high, low), share, shift)
}

/// `∛x`, settled, with the sign of `x`. A zero, an infinity and a NaN are
/// themselves.
#[inline(always)]
pub(super) fn cbrt_value<const FMA: bool>(x: f64) -> Option<f64> {
    let m = x.abs();
    if m == 0.0 || !m.is_finite() {
        return Some(x);
    }
    let (root, share, shift) = root_pair::<FMA>(m);
    settle(root, share).map(|v| (v * power_of_two(shift)).copysign(x))
}

/// `g / (3 ∛x²)`, settled from the root's pair: at zero, where the curve is
/// vertical, an infinity of `g`'s sign, and NaN for a zero `g`; at an
/// infinity a zero of `g`'s sign.
#[inline(always)]
pub(super) fn cbrt_slope<const FMA: bool>(x: f64, g: f64) -> Option<f64> {
    let m = x.abs();
    if m == 0.0 || m.is_infinite() {
        return Some(if m == 0.0 { g / 0.0 } else { g * 0.0 });
    }
    let (root, share, shift) = root_pair::<FMA>(m);
    let triple = Pair(3.0, 0.0).mul::<FMA>(root.mul::<FMA>(root));
    let inverse = Pair(1.0, 0.0).div::<FMA>(triple);
    times_scaled::<FMA>(inverse, -2 * shift, g, 2.0 * share + 2f64.powi(-100))
}

/// Whether `m` lies below `(y + h)³`, or None where it is that cube: the
/// cube's four terms, each a product of floats, against `m`, exactly.
fn below_cube(m: f64, y: f64, h: f64) -> Option<bool> {
    super::super::softmax::sign(&Total::of_scaled(&[
        ([m, 1.0, 1.0, 1.0], 0),
        ([-y, y, y, 1.0], 0),
        ([-3.0, y, y, h], 0),
        ([-3.0, y, h, h], 0),
        ([-h, h, h, 1.0], 0),
    ]))
}

/// The float nearest `∛m` for a positive finite `m`, and whether the root
/// lies below it, None where it is the root: from the root's pair, a float
/// at a time until the cubes of the halfway points beside it enclose `m`.
pub(super) fn cbrt_bracket(m: f64) -> (f64, Option<bool>) {
    let (root, _, shift) = root_pair::<false>(m);
    let mut y = (root.0 + root.1) * power_of_two(shift);
    loop {
        let (down, up) = (
            f64::from_bits(y.to_bits() - 1),
            f64::from_bits(y.to_bits() + 1),
        );
        if below_cube(m, y, 0.5 * (down - y)) == Some(true) {
            y = down;
        } else if below_cube(m, y, 0.5 * (up - y)) == Some(false) {
            y = up;
        } else {
            return (y, below_cube(m, y, 0.0));
        }
    }
}

/// `m^(-1/3)` to `l` limbs: Newton's steps `z (4 - m z³) / 3` from the
/// float64 one, each doubling the bits it holds.
fn inverse_cbrt_wide(m: f64, l: usize) -> Wide {
    let (w, mut z) = (Wide::of(m), Wide::of(1.0 / m.cbrt()));
    for _ in 0..(64.0 * l as f64 / 50.0).log2().ceil() as usize + 1 {
        let product = w.times(&z.times(&z, l + 1).times(&z, l + 1), l + 1);
        z = z
            .times(&Wide::of(4.0).plus(&product, true, l + 1), l + 1)
            .over(3, l + 1);
    }
    z
}

/// `g / (3 ∛x²)` in whole numbers, rounded by `round`: at a float root `y`,
/// one exact quotient `g / (3 y²)`, which may be a halfway point among the
/// subnormals; and otherwise `g z² / 3` for `z = |x|^(-1/3)` to as many
/// limbs as it takes.
pub(super) fn exact_cbrt_slope(x: f64, g: f64, round: Quotient) -> f64 {
    let m = x.abs();
    let (y, below) = cbrt_bracket(m);
    if below.is_none() {
        return round(
            Total::of_scaled(&[([g, 1.0, 1.0, 1.0], 0)]),
            Total::of_scaled(&[([3.0, y, y, 1.0], 0)]),
        );
    }
    let wides = |l: usize, _reach: i32, put: &mut Put<'_>| {
        let z = inverse_cbrt_wide(m, l + 1);
        put(&z.times(&z, l), &[(g, 0)], &[(g.abs(), 0)]);
    };
    settled_total(&[], (&[], &[]), &wides, 3.0, round)
}
