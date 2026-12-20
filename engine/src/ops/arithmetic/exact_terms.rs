// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Short sums of products, each rounded once.
//!
//! An optimizer's update is a short sum of products -- `p - lr g - lr wd p`
//! for plain SGD, `mu v + (1 - d) (g + wd p)` for its velocity -- and written
//! out in the dtype every operation in it rounds, the coefficients first of
//! all, which a float32 parameter took at float32. Here each such sum is a
//! pair of float64s with a bound on how far it is from the exact one,
//! settled where the bound places it, and taken in whole numbers where it
//! does not.

use super::{Output, Total, two_sum};
use crate::ops::arithmetic::extended::error_of;

/// A term of a sum: the product of its three factors.
pub(crate) type Term = [f64; 3];

/// `2^e` from its bits, for a normal `e`: a constant, where `powi` is not
/// always folded into one and costs a call an element.
const fn power(e: i64) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// The value of `T` nearest the exact sum of the products of `terms`, and
/// whether a bound settles it: for a float32 answer the plain float64 sum,
/// and for a float64 one pairs. Where a factor is not finite the sum is the
/// plain float64 formula's, which carries an infinity or a NaN as IEEE
/// arithmetic does. Without branches, so that a loop of them vectorizes.
#[inline(always)]
pub(crate) fn terms_lane<T: Output, const FMA: bool>(terms: &[Term]) -> (T, bool) {
    if T::PLAIN {
        plain_lane::<T>(terms)
    } else {
        pair_lane::<T, FMA>(terms)
    }
}

/// Zero where every factor of `term` is finite, and NaN where one is not.
#[inline(always)]
fn finite_factors(&[a, b, c]: &Term) -> f64 {
    a * 0.0 + b * 0.0 + c * 0.0
}

/// Whether the first two factors' product, rounded, cannot carry an error
/// among the subnormals that the third factor magnifies: it is a normal
/// float64 or an exact zero, or the third factor is at most one in size. A
/// term of two factors, with a third of one, always can.
#[inline(always)]
fn unmagnified(ab: f64, &[a, b, c]: &Term) -> bool {
    (ab.abs() >= f64::MIN_POSITIVE) | (c.abs() <= 1.0) | (a == 0.0) | (b == 0.0)
}

/// Whether a factor of `term` is zero, which makes its product an exact
/// zero, signed as the factors' signs give it.
#[inline(always)]
fn has_zero(&[a, b, c]: &Term) -> bool {
    (a == 0.0) | (b == 0.0) | (c == 0.0)
}

/// [`terms_lane`] in plain float64: each product rounded at most twice and
/// each sum once, so within `(n + 1) 2^-53` of the products' magnitudes in
/// all, and half the least subnormal for each rounding among the subnormals
/// -- for a float32 answer, 29 bits narrower, nearly always settled. A sum
/// past the top of the range is not, nor one the bound reaches zero from:
/// its sign is the exact sum's, which the bound leaves open -- but where
/// every term has a zero factor, the sum is their zeros', negative only
/// where every one of them is.
#[inline(always)]
fn plain_lane<T: Output>(terms: &[Term]) -> (T, bool) {
    let (mut sum, mut size, mut finite) = (-0.0f64, 0.0f64, 0.0f64);
    let (mut ordinary, mut zeros) = (true, true);
    for term @ &[a, b, c] in terms {
        let ab = a * b;
        let product = ab * c;
        sum += product;
        size += product.abs();
        finite += finite_factors(term);
        ordinary &= unmagnified(ab, term);
        zeros &= has_zero(term);
    }
    let n = terms.len() as f64;
    let bound = (n + 2.0) * size * const { power(-52) } + 3.0 * n * f64::from_bits(1);
    let (settled, clear) = T::settle_lanes(sum, 0.0, bound);
    let signed = sum.abs() > bound;
    let finite = finite == 0.0;
    (
        if finite { settled } else { T::narrow(sum) },
        (clear & ordinary & signed) | zeros | !finite,
    )
}

/// A sum of products as [`pair_lane`] forms it: a two-sum's pair, the bound
/// on how far the exact sum lies from it, the plain float64 sum, and whether
/// every factor is finite, no product's error is magnified among the
/// subnormals, and every term has a zero factor.
struct PairSum {
    value: f64,
    rest: f64,
    bound: f64,
    plain: f64,
    finite: bool,
    ordinary: bool,
    zeros: bool,
}

impl PairSum {
    /// Whether the pair's sign is past its bound: short of the bound by
    /// more than the subtraction's rounding.
    #[inline(always)]
    fn signed(&self) -> bool {
        (self.value.abs() - self.rest.abs()) * const { 1.0 - power(-50) } > self.bound
    }
}

/// The sum of the products of `terms` from pairs.
///
/// Each product is split exactly, its leading part added by a two-sum and its
/// error -- exact for two factors, rounded once with a third -- with the
/// two-sums' carries in plain float64, whose roundings the bound counts, and
/// a few of the least subnormals for each error that falls among them. A
/// split that overflows leaves it unsettled, as does a bound that reaches
/// zero, and a sum of zeros is negative only where every one of them is, as
/// it is in IEEE arithmetic.
#[inline(always)]
fn pair_sum<const FMA: bool>(terms: &[Term]) -> PairSum {
    let (mut high, mut low) = (0.0f64, 0.0f64);
    let (mut small, mut rounded) = (0.0f64, 0.0f64);
    let (mut plain, mut finite, mut negative_zeros) = (-0.0f64, 0.0f64, true);
    let (mut ordinary, mut zeros) = (true, true);
    for term @ &[a, b, c] in terms {
        let ab = a * b;
        let product = ab * c;
        let ab_error = error_of::<FMA>(a, b, ab);
        let product_error = error_of::<FMA>(ab, c, product);
        // Exact with a third factor of one; otherwise `ab_error · c` rounds
        // once and so does the sum.
        let scaled = ab_error * c;
        let tail = scaled + product_error;
        let (sum, carry) = two_sum(high, product);
        high = sum;
        low += carry;
        low += tail;
        small += carry.abs() + tail.abs();
        rounded += scaled.abs() + tail.abs();
        plain += product;
        finite += finite_factors(term);
        ordinary &= unmagnified(ab, term);
        zeros &= has_zero(term);
        negative_zeros &= (product == 0.0) & product.is_sign_negative();
    }
    // `2n` additions of the carries and tails in float64, each within a unit
    // of its last place, and the tails' own roundings: the bound grown a
    // little past itself for the roundings of its own arithmetic.
    let n = terms.len() as f64;
    let bound = (2.0 * n * small + rounded) * const { power(-52) * (1.0 + power(-40)) }
        + 16.0 * n * f64::from_bits(1);
    let (value, rest) = two_sum(high, low);
    PairSum {
        value: if negative_zeros { -0.0 } else { value },
        rest,
        bound,
        plain,
        finite: finite == 0.0,
        ordinary,
        zeros,
    }
}

/// [`terms_lane`] from pairs: [`pair_sum`] settled where its bound says.
#[inline(always)]
fn pair_lane<T: Output, const FMA: bool>(terms: &[Term]) -> (T, bool) {
    let sum = pair_sum::<FMA>(terms);
    let (settled, clear) = T::settle_lanes(sum.value, sum.rest, sum.bound);
    (
        if sum.finite {
            settled
        } else {
            T::narrow(sum.plain)
        },
        (clear & sum.ordinary & sum.signed()) | sum.zeros | !sum.finite,
    )
}

/// The sign of the exact sum of the products of `terms`: one of either sign,
/// zero for a sum that is exactly zero, and where a factor is not finite the
/// plain float64 sum's -- NaN for a NaN, or for infinities of both signs.
/// From pairs where their bound places the sum's sign, and otherwise in
/// whole numbers.
pub(crate) fn terms_sign<const FMA: bool>(terms: &[Term]) -> f64 {
    let sign = |x: f64| {
        if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            x * 0.0
        }
    };
    let sum = pair_sum::<FMA>(terms);
    if !sum.finite {
        return sign(sum.plain);
    }
    if sum.zeros {
        return 0.0;
    }
    if sum.ordinary && sum.signed() {
        return sign(sum.value);
    }
    let products: Vec<(f64, f64, f64)> = terms.iter().map(|&[a, b, c]| (a, b, c)).collect();
    match super::softmax::sign(&Total::of_terms(&products)) {
        Some(true) => -1.0,
        Some(false) => 1.0,
        None => 0.0,
    }
}

/// The value of `T` nearest the exact sum of the products of `terms`, all
/// finite, in whole numbers: `+0` for a sum that cancels. Terms that are
/// all zeros do not come here; the lanes settle those.
#[cold]
#[inline(never)]
pub(crate) fn terms_exact<T: Output>(terms: &[Term]) -> T {
    let products: Vec<(f64, f64, f64)> = terms.iter().map(|&[a, b, c]| (a, b, c)).collect();
    Total::of_terms(&products).rounded::<T>()
}

/// The value of `T` nearest the exact sum of the products of `products`,
/// four finite factors and a whole power of two each, in whole numbers:
/// `+0` for a sum that cancels.
#[cold]
#[inline(never)]
pub(crate) fn products_exact<T: Output>(products: &[([f64; 4], i32)]) -> T {
    Total::of_scaled(products).rounded::<T>()
}

/// The value of `T` nearest the exact sum of the products of `terms`, where
/// [`terms_lane`] has not settled it: from pairs, within some `2^-100` of
/// the exact sum, and otherwise in whole numbers. A float32 sum of float32s
/// with a coefficient like `0.01`, near `1 / 100`, lands within `2^-55` of
/// a halfway point between float32s about once in a hundred and twenty-five,
/// too near for the plain bound and far enough for the pairs'.
///
/// A pair whose leading part is itself a float32 halfway point -- one in
/// twenty of the float64 sums `0.9 m + 0.1 g` of float32s, an Adam step's
/// first moment -- is settled by its trailing part where that lies past the
/// bound, rather than in whole numbers.
#[inline(always)]
pub(crate) fn terms_rounded<T: Output, const FMA: bool>(terms: &[Term]) -> T {
    let sum = pair_sum::<FMA>(terms);
    let (settled, clear) = T::settle_lanes(sum.value, sum.rest, sum.bound);
    let signed = sum.signed();
    if (clear & sum.ordinary & signed) | sum.zeros | !sum.finite {
        return if sum.finite {
            settled
        } else {
            T::narrow(sum.plain)
        };
    }
    if sum.ordinary
        && signed
        && let Some(value) = T::past_halfway(sum.value, sum.rest, sum.bound)
    {
        return value;
    }
    terms_exact::<T>(terms)
}
