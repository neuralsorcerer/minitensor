// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! What the kernels do with a [`Carried`] value and its bound: divide it,
//! scale it, take it times a factor and over a count, and settle the value of a
//! dtype nearest it.

use super::{Carried, Output, power_of_two, product_error, quotient_at, two_sum};
use crate::ops::arithmetic::extended::{Pair, error_of};

/// Whether `value` lies far enough inside the range that its product's
/// split, and what is carried beside it, stay clear of underflow.
#[inline(always)]
pub(super) fn in_range(value: f64) -> bool {
    (value.abs() >= 2f64.powi(-900)) & (value.abs() <= 2f64.powi(900))
}

/// [`Carried::rounded`] without a branch that data of both kinds
/// mispredicts, where a zero bound settles: for float64, whose pair is
/// rounded by the two-sum, and not for float32, whose ties it is not.
#[inline(always)]
pub(super) fn rounded<T: Output>(total: Carried) -> Option<T> {
    if T::PLAIN {
        return total.rounded::<T>();
    }
    let (value, rest) = two_sum(total.sum, total.error);
    let (value, settled) = T::settle_lanes(value, rest, total.slack);
    settled.then_some(value)
}

/// `total` over `divisor`, whose reciprocal rounded is `inverse`, carried
/// with its bound, or None where a part of it might underflow: exactly for a
/// power of two, and otherwise as [`Carried::quotient_parts`] divides.
#[inline(always)]
pub(super) fn divided<const FMA: bool>(
    total: Carried,
    (divisor, inverse): (f64, f64),
) -> Option<Carried> {
    if divisor == 1.0 {
        return Some(total);
    }
    // Whether a part that was `before` is zero, or `after` a normal float,
    // whose rounding is relative.
    let clear = |before: f64, after: f64| before == 0.0 || after.abs() >= f64::MIN_POSITIVE;
    let spread = total.slack * inverse.abs();
    if divisor.to_bits() & ((1 << 52) - 1) == 0 {
        // A power of two: each part scales exactly where it stays normal.
        let error = total.error * inverse;
        let sum = total.sum * inverse;
        let fine = in_range(sum)
            & clear(total.error, error)
            & clear(total.slack, spread)
            & (divisor.abs() < 2f64.powi(990));
        return fine.then_some(Carried {
            sum,
            error,
            slack: spread,
        });
    }
    let quotient = total.sum / divisor;
    let product = quotient * divisor;
    // `product` is within a rounding of the sum, so the first difference is
    // exact, and the remainder is exact as well.
    let rounding = if FMA {
        quotient.mul_add(divisor, -product)
    } else {
        product_error(quotient, divisor, product)
    };
    let remainder = (total.sum - product) - rounding;
    // The tail over the divisor as times its reciprocal, three roundings
    // where the bound allows eight, and the slack's two short of its factor.
    let numerator = remainder + total.error;
    let tail = numerator * inverse;
    let (sum, error) = two_sum(quotient, tail);
    let slack = spread * (1.0 + 2f64.powi(-50)) + tail.abs() * 2f64.powi(-50);
    let fine = in_range(total.sum)
        & in_range(sum)
        & (divisor.abs() < 2f64.powi(990))
        & clear(numerator, tail)
        & clear(total.slack, spread);
    fine.then_some(Carried { sum, error, slack })
}

/// `factor` times a pair within `bound` of what it stands for, carried:
/// the leading product split exactly, the trailing one rounded beside it.
/// Below 2^-900 in size only a bound on it, and None past 2^900.
#[inline(always)]
pub(super) fn times(factor: f64, pair: Pair, bound: f64) -> Option<Carried> {
    if factor == 0.0 || pair.0 == 0.0 {
        // Exactly zero, but for what the pair may lack.
        return Some(Carried {
            sum: 0.0,
            error: 0.0,
            slack: bound,
        });
    }
    let product = factor * pair.0;
    if product.abs() > 2f64.powi(900) {
        return None;
    }
    if product.abs() < 2f64.powi(-900) {
        // Within a subnormal's rounding of the leading product, and the
        // trailing one 2^-52 of that.
        let size = (product.abs() + power_of_two(-1074)) * (1.0 + 2f64.powi(-50));
        return Some(Carried {
            sum: 0.0,
            error: 0.0,
            slack: size + bound,
        });
    }
    Some(Carried {
        sum: product,
        error: product_error(factor, pair.0, product) + factor * pair.1,
        slack: bound + product.abs() * 2f64.powi(-100),
    })
}

/// The power of two a value is kept at where it lies below float64's
/// ordinary range: `2^1000` times itself.
pub(super) const SCALE: i32 = 1000;

/// `x 2^power`, exactly while it stays normal.
#[inline(always)]
pub(super) fn scaled(mut x: f64, mut power: i32) -> f64 {
    while power != 0 {
        let step = power.clamp(-1000, 1000);
        // `2^step` from its bits.
        x *= f64::from_bits(((step + 1023) as u64) << 52);
        power -= step;
    }
    x
}

/// The value nearest every number within `bound` of `value + rest`, a
/// two-sum's pair, where that is one value -- of one sign, where it is a
/// zero -- and where `value` is itself a halfway point, on `rest`'s side.
#[inline(always)]
pub(super) fn settle<T: Output>(value: f64, rest: f64, bound: f64) -> Option<T> {
    let (narrow, clear) = T::settle_lanes(value, rest, bound);
    (clear && (narrow.widen() != 0.0 || value.abs() > bound + rest.abs()))
        .then_some(narrow)
        .or_else(|| T::past_halfway(value, rest, bound))
}

/// `w 2^power`, a gradient within `bound 2^power` of `w`, rounded to `T`
/// where the bound settles it and the value lies well inside float64's
/// range, where the scaling is exact but for the trailing part's last bits.
#[inline(always)]
pub(super) fn finish<T: Output>(w: Pair, bound: f64, power: i32) -> Option<T> {
    let (value, rest, reach) = if (-1022..=1023).contains(&power) {
        let factor = f64::from_bits(((power + 1023) as u64) << 52);
        (w.0 * factor, w.1 * factor, bound * factor)
    } else {
        (scaled(w.0, power), scaled(w.1, power), scaled(bound, power))
    };
    if !in_range(value) {
        return beneath::<T>(w, bound, power);
    }
    let reach = reach * (1.0 + 2f64.powi(-50)) + power_of_two(-1073);
    let (value, rest) = two_sum(value, rest);
    settle::<T>(value, rest, reach)
}

/// [`finish`] for a value below float64's ordinary range, signed as the
/// bound says: at `2^SCALE` times itself, where that brings it into range,
/// and a zero of its sign below `2^-2000` of it.
#[cold]
#[inline(never)]
fn beneath<T: Output>(w: Pair, bound: f64, power: i32) -> Option<T> {
    let total = Carried {
        sum: w.0,
        error: w.1,
        slack: bound,
    };
    beneath_total::<T>(total, power)
}

/// The value of `T` nearest `total 2^power`, signed as its bound says: at
/// `2^SCALE` times itself, where that brings it into float64's ordinary
/// range, a zero of its sign where that still leaves it below `2^-100`, and
/// an infinity of its sign where the total is past the largest float.
pub(super) fn beneath_total<T: Output>(total: Carried, power: i32) -> Option<T> {
    let shift = power + SCALE;
    let (high, low) = two_sum(total.sum, total.error);
    let signed = high.abs() > 1.01 * total.slack + low.abs();
    // Where it lands: within float64's range at that scale, or so far below
    // it that it is a zero, or eight powers of two past the largest float
    // without it, against the seven the bound may take.
    let place = high.abs().log2() + f64::from(shift);
    if signed && place > f64::from(SCALE + 1032) {
        return Some(T::narrow(f64::INFINITY.copysign(high)));
    }
    if !signed || high.abs() > 2f64.powi(900) || place > 900.0 {
        return None;
    }
    if place < -100.0 {
        return Some(T::narrow(0.0 * high));
    }
    let moved = Carried {
        sum: scaled(total.sum, shift),
        error: scaled(total.error, shift),
        slack: scaled(total.slack, shift) * (1.0 + 2f64.powi(-50)) + power_of_two(-1070),
    };
    let one = Carried {
        sum: 1.0,
        error: 0.0,
        slack: 0.0,
    };
    quotient_at::<T>(moved, one, SCALE)
}

/// A slope's pair, within `bound` of it, times `g` and over the count: the
/// value of `T` nearest it where the bound settles which that is.
#[inline(always)]
pub(super) fn carried<T: Output, const FMA: bool>(
    slope: Pair,
    bound: f64,
    g: f64,
    (count, inverse): (f64, f64),
) -> Option<T> {
    carried_by::<T, FMA>(slope, bound, (g, 0.0), (count, 0.0), inverse)
}

/// [`carried`] with the factor `g` and the count each the exact sum of a
/// pair, the count's reciprocal of its leading part `inverse`.
///
/// The factor's trailing part adds a product carried beside the leading
/// one's error, and its roundings, and what of the two parts' product is
/// left out, to the slack; for the count's, `x / (c + l)` is `(x - x l / c)
/// / c` to within `2^-104` of itself, so `x l / c` is taken from the
/// numerator.
#[inline(always)]
pub(super) fn carried_by<T: Output, const FMA: bool>(
    slope: Pair,
    bound: f64,
    factor: (f64, f64),
    count: (f64, f64),
    inverse: f64,
) -> Option<T> {
    carried_total::<FMA>(slope, bound, factor, count, inverse).and_then(rounded::<T>)
}

/// [`carried_by`]'s total before its rounding.
#[inline(always)]
pub(super) fn carried_total<const FMA: bool>(
    slope: Pair,
    bound: f64,
    (g, trailing): (f64, f64),
    (count, under): (f64, f64),
    inverse: f64,
) -> Option<Carried> {
    let product = slope.0 * g;
    let mut total = Carried {
        sum: product,
        error: error_of::<FMA>(slope.0, g, product) + slope.1 * g,
        // The bound, and the trailing product's rounding.
        slack: bound * g.abs() + product.abs() * 2f64.powi(-104),
    };
    if trailing != 0.0 {
        let part = slope.0 * trailing;
        total.error += part;
        total.slack += bound * trailing.abs() + product.abs() * 2f64.powi(-103) + f64::from_bits(2);
    }
    if under != 0.0 {
        let ratio = under / count;
        let part = total.sum * ratio;
        total.error -= part;
        total.slack += total.sum.abs() * 2f64.powi(-103) + total.error.abs() * 2f64.powi(-52);
    }
    let fine = in_range(product)
        & (g.abs() < 2f64.powi(990))
        & (slope.0.abs() < 2f64.powi(990))
        & (trailing == 0.0 || in_range(g));
    fine.then(|| divided::<FMA>(total, (count, inverse)))
        .flatten()
}

/// [`carried`] for a slope kept at `2^-power` times itself: the value of `T`
/// nearest `slope g 2^power / count`, settled at that power, down to the
/// subnormals.
#[cold]
#[inline(never)]
pub(super) fn carried_at<T: Output>(
    slope: Pair,
    bound: f64,
    g: f64,
    (count, inverse): (f64, f64),
    power: i32,
) -> Option<T> {
    let total = carried_total::<false>(slope, bound, (g, 0.0), (count, 0.0), inverse)?;
    beneath_total::<T>(total, power)
}
