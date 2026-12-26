// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Sums, means and variances of integers: whole totals taken exactly, and
//! what they are divided into rounded once.
//!
//! A float64 holds an int64 only up to 2^53, and the rounded values of a run
//! past that leave no more than their own roundings where they cancel.

use super::{Carried, Output, Total, add_shifted, over_nothing, over_whole, quotient_lane};
use crate::ops::{
    arithmetic::rounded_once::{power_of_two, rounded},
    map::{SIMD_PAR_CHUNK, par_fold_chunks, unary_map},
};

/// The exact sum of `values`.
///
/// Each value less -2^63, which is not negative, goes into two sums, of its
/// halves: no run of 2^31 values takes either past 64 bits, and the values of
/// a run are added several to an instruction, where 128-bit sums go one at a
/// time.
pub(crate) fn int64_sum(values: &[i64]) -> i128 {
    let halves = |run: &[i64]| {
        let (high, low) = run.iter().fold((0u64, 0u64), |(high, low), &value| {
            let raised = value as u64 ^ 1 << 63;
            (high + (raised >> 32), low + (raised & u64::from(u32::MAX)))
        });
        (i128::from(high) << 32) + i128::from(low) - ((run.len() as i128) << 63)
    };
    par_fold_chunks(
        values,
        SIMD_PAR_CHUNK,
        0,
        &|_, block| block.chunks(1 << 31).map(halves).sum(),
        &|a: i128, b| a + b,
    )
}

/// The value nearest `total / count` for a total within 2^53 of zero and a
/// count of up to 2^28, NaN for a count of none.
///
/// Both are exact as float64s, so that their quotient rounds once there. For
/// a count this small it misses any halfway point of float32 it is not on by
/// over 2^-53 of itself, and rounded again falls on the side it lies on.
#[inline(always)]
fn small_mean<T: Output>(total: i64, count: usize) -> T {
    debug_assert!(total.unsigned_abs() <= 1 << 53 && count <= 1 << 28);
    T::narrow(total as f64 / count as f64)
}

/// The mean of each run of `count` int32s, up to 2^32 of them, from the runs'
/// `totals`.
pub(crate) fn int32_means(totals: &[i64], count: usize) -> Vec<f32> {
    debug_assert!(count as u64 <= 1 << 32, "their total may have wrapped");
    // No int32 is past 2^31.
    if count <= 1 << 22 {
        unary_map(totals, |total| small_mean(total, count))
    } else {
        unary_map(totals, |total| whole_mean(total.into(), count))
    }
}

/// The value nearest `total / count`, NaN for a count of none.
pub(crate) fn whole_mean<T: Output>(total: i128, count: usize) -> T {
    if total.unsigned_abs() <= 1 << 53 && count <= 1 << 28 {
        return small_mean(total as i64, count);
    }
    let magnitude = total.unsigned_abs();
    if magnitude == 0 {
        return T::narrow(0.0);
    }
    // Moved up to bit 126 the dividend leaves a quotient of at least 63 bits,
    // with whether the division was exact marked far below where it rounds.
    let shift = magnitude.leading_zeros() - 1;
    let dividend = magnitude << shift;
    let divisor = count as u128;
    let quotient = dividend / divisor;
    let inexact = quotient * divisor != dividend;
    rounded(total < 0, quotient | u128::from(inexact), -(shift as i32))
}

/// The value nearest `Σ values[i] · weights[i] / Σ weights[i]` for int64
/// operands: each product exact in 128 bits, the totals in 128 bits while
/// they fit and in whole limbs past that, and their quotient rounded once.
pub(crate) fn int64_weighted_mean<T: Output>(values: &[i64], weights: &[i64]) -> T {
    let total = |magnitude: i128| {
        let mut total = Total::empty(0, 5);
        let limbs = if magnitude < 0 {
            &mut total.negative
        } else {
            &mut total.positive
        };
        add_shifted(limbs, magnitude.unsigned_abs(), 0);
        total
    };
    // Below 2^63 a weight, and so below 2^127 for any count of them.
    let denominator = weights.iter().map(|&w| i128::from(w)).sum::<i128>();
    let products = values
        .iter()
        .zip(weights)
        .map(|(&v, &w)| i128::from(v) * i128::from(w));
    let numerator = products
        .clone()
        .try_fold(0i128, |sum, product| sum.checked_add(product))
        .map_or_else(
            || {
                // Past 2^127: each product, below 2^126, into limbs.
                let mut sum = Total::empty(0, 5);
                for product in products {
                    let limbs = if product < 0 {
                        &mut sum.negative
                    } else {
                        &mut sum.positive
                    };
                    add_shifted(limbs, product.unsigned_abs(), 0);
                }
                sum
            },
            total,
        );
    numerator.quotient(total(denominator))
}

/// The value nearest the variance of `values` over `count - ddof`, or with
/// `root` the value nearest its square root: the exact
/// `(N Σx² - (Σx)²) / (N (N - ddof))`; [`over_nothing`] for no more values
/// than `ddof`.
///
/// The sums are of the values less the first of them, which leaves the
/// variance, and a run of equal values nothing at all.
pub(crate) fn integer_variance<I: Copy + Sync + Into<i64>, T: Output>(
    values: &[I],
    ddof: usize,
    root: bool,
) -> T {
    let count = values.len();
    if count <= ddof {
        return over_nothing(values.iter().any(|&value| value.into() != values[0].into()));
    }
    let first = values[0].into();
    let moments = par_fold_chunks(
        values,
        SIMD_PAR_CHUNK,
        Moments::default(),
        &|_, block| {
            let mut moments = Moments::default();
            for &value in block {
                moments.add(value.into(), first);
            }
            moments
        },
        &Moments::merge,
    );
    let squares = moments.about_mean(count as u64);
    if squares == U256::default() {
        return T::narrow(0.0);
    }
    let divisor = count as u128 * (count - ddof) as u128;
    if squares.high == 0 && squares.low <= 1 << 53 && divisor <= 1 << 28 {
        // One division, as `small_mean` has it, and its root within 2^-52 of
        // itself: enough for a float32 nearly always.
        if !root {
            return small_mean(squares.low as i64, divisor as usize);
        }
        let value = (squares.low as f64 / divisor as f64).sqrt();
        if let Some(value) = T::settle(value, 0.0, value * 2f64.powi(-52)) {
            return value;
        }
    }
    // A float64 holds the divisor of up to 9e7 values.
    if divisor <= 1 << 53 {
        let (value, settled) = quotient_lane::<T, false>(squares.carried(), divisor as f64, root);
        if settled {
            return value;
        }
    }
    over_whole(squares.total(), divisor, root)
}

/// The sums a variance is formed from: of a run's values less one of them,
/// and of the squares of those, with how often these passed 2^128.
#[derive(Clone, Copy, Default)]
struct Moments {
    sum: i128,
    squares: u128,
    passed: u64,
}

impl Moments {
    /// Adds `value`, less `first`.
    #[inline(always)]
    fn add(&mut self, value: i64, first: i64) {
        let off = u128::from(value.abs_diff(first));
        let (squares, passed) = self.squares.overflowing_add(off * off);
        self.sum += i128::from(value) - i128::from(first);
        self.squares = squares;
        self.passed += u64::from(passed);
    }

    /// The sums of both runs.
    fn merge(self, other: Self) -> Self {
        let (squares, passed) = self.squares.overflowing_add(other.squares);
        Self {
            sum: self.sum + other.sum,
            squares,
            passed: self.passed + other.passed + u64::from(passed),
        }
    }

    /// `N Σd² - (Σd)²` for the `count` of values summed, `N` times the
    /// squares about their mean: below `N² 2^128`, for a count below 2^63.
    fn about_mean(self, count: u64) -> U256 {
        let count = u128::from(count);
        let squares = U256::product(self.squares, count);
        let high = squares.high + u128::from(self.passed) * count;
        let sum = self.sum.unsigned_abs();
        let square = U256::product(sum, sum);
        let (low, borrow) = squares.low.overflowing_sub(square.low);
        U256 {
            high: high - square.high - u128::from(borrow),
            low,
        }
    }
}

/// A whole number of 256 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct U256 {
    high: u128,
    low: u128,
}

impl U256 {
    /// `a * b`.
    fn product(a: u128, b: u128) -> Self {
        let halves = |v: u128| (v >> 64, v & u128::from(u64::MAX));
        let ((a1, a0), (b1, b0)) = (halves(a), halves(b));
        // Two 64-bit numbers multiply to no more than 2^128 - 2^65 + 1, which
        // leaves room for two more of them.
        let (carry, last) = halves(a0 * b0);
        let (carried, middle) = halves(a1 * b0 + carry);
        let (carry, middle) = halves(a0 * b1 + middle);
        Self {
            high: a1 * b1 + carried + carry,
            low: middle << 64 | last,
        }
    }

    /// The number, which is not zero, as a float64 and what is left beyond
    /// it, both of its leading 128 bits: less than 2^-127 of it lies below
    /// those, and what is left, within a rounding of its own, is no more than
    /// 2^-53 of it.
    fn carried(self) -> Carried {
        let Self { high, low } = self;
        let zeros = high.leading_zeros();
        let leading = match zeros {
            128 => low,
            0 => high,
            _ => high << zeros | low >> (128 - zeros),
        };
        let scale = power_of_two(128 - zeros as i32);
        // The difference is a signed number whatever it wraps to; at 2^128
        // the conversion back stops one short of it.
        let sum = leading as f64;
        let rest = leading.wrapping_sub(sum as u128) as i128 as f64;
        Carried {
            sum: sum * scale,
            error: rest * scale,
            slack: sum * scale * 2f64.powi(-104),
        }
    }

    /// The number as a sum's total.
    fn total(self) -> Total {
        let limbs = [self.low, self.low >> 64, self.high, self.high >> 64];
        Total::of_magnitude(limbs.map(|limb| limb as u64).to_vec(), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::{super::rounded_at, *};

    /// Numbers of every size, their sums and their variances' ends among
    /// them, from a fixed sequence.
    fn sample(len: usize, bits: u32, seed: u64) -> Vec<i64> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state as i64) >> (64 - bits)
            })
            .collect()
    }

    fn whole(high: u128, low: u128) -> U256 {
        U256 { high, low }
    }

    #[test]
    fn a_product_holds_every_bit() {
        let most = u128::MAX;
        assert_eq!(U256::product(most, most), whole(most - 1, 1));
        assert_eq!(U256::product(most, 2), whole(1, most - 1));
        assert_eq!(U256::product(1 << 64, 1 << 64), whole(1, 0));
        let (a, b) = (0x1234_5678_9abc_def0_0fed_cba9_8765_4321, 1 << 99);
        assert_eq!(U256::product(a, b), whole(a >> 29, a << 99));
        assert_eq!(U256::product(b, a), whole(a >> 29, a << 99));
    }

    /// A number carried is the number within the slack, at every size, and
    /// on either side of its float64.
    #[test]
    fn a_number_is_carried_within_its_slack() {
        let numbers = [
            whole(0, 1),
            whole(0, u128::MAX),
            whole(0, (1 << 100) - 1),
            whole(1, 0),
            whole(1, 1),
            whole(3, u128::MAX),
            whole(u128::MAX, u128::MAX),
            whole(1 << 125, 1 << 127),
        ];
        for number in numbers {
            let Carried { sum, error, slack } = number.carried();
            let mut apart = Total::of_wide([sum, error]).expect("finite parts");
            for (index, &limb) in number.total().positive.iter().enumerate() {
                let place = 64 * index as i32 - apart.least;
                add_shifted(&mut apart.negative, limb.into(), place as usize);
            }
            let (_, limbs, least) = apart.difference();
            let off: f64 = rounded_at(false, &limbs, false, least);
            assert!(off <= slack, "{number:?}: {off:e} past {slack:e}");
            assert!(slack <= sum * 2f64.powi(-100), "{number:?}");
        }
    }

    #[test]
    fn a_sum_and_its_mean_are_exact() {
        for (len, bits) in [
            (0, 64),
            (1, 64),
            (7, 64),
            (1000, 64),
            (20_000, 63),
            (300, 9),
        ] {
            let values = sample(len, bits, 11);
            let total: i128 = values.iter().map(|&value| i128::from(value)).sum();
            assert_eq!(int64_sum(&values), total, "{len} of {bits} bits");
        }
        for extreme in [i64::MIN, i64::MAX] {
            let values = vec![extreme; 9000];
            assert_eq!(int64_sum(&values), 9000 * i128::from(extreme));
            assert_eq!(whole_mean::<f64>(int64_sum(&values), 9000), extreme as f64);
        }
        assert!(whole_mean::<f64>(0, 0).is_nan() && whole_mean::<f32>(0, 0).is_nan());
        let zero: f32 = whole_mean(0, 3);
        assert_eq!(zero.to_bits(), 0);
        // Halfway between two values, to the even one, and a sliver off it.
        let half = (1i128 << 24) + 1;
        assert_eq!(whole_mean::<f32>(3 * half, 3), 16_777_216.0);
        assert_eq!(whole_mean::<f32>(3 * half + 1, 3), 16_777_218.0);
        assert_eq!(whole_mean::<f32>(3 * half - 1, 3), 16_777_216.0);
        let half = (1i128 << 53) + 1;
        assert_eq!(whole_mean::<f64>(3 * half, 3), 9_007_199_254_740_992.0);
        assert_eq!(whole_mean::<f64>(3 * half + 1, 3), 9_007_199_254_740_994.0);
    }

    /// The value nearest `Σ (N x - Σx)² / (N² (N - ddof))`, a formula of its
    /// own for the variance, in long division; or the root of that.
    fn reference<T: Output>(values: &[i64], ddof: usize, root: bool) -> T {
        let count = values.len() as i128;
        let sum: i128 = values.iter().map(|&value| i128::from(value)).sum();
        let mut numerator = Total::empty(0, 6);
        for &value in values {
            let off = (count * i128::from(value) - sum).unsigned_abs();
            let U256 { high, low } = U256::product(off, off);
            add_shifted(&mut numerator.positive, low, 0);
            add_shifted(&mut numerator.positive, high, 128);
        }
        let count = count as u128;
        let divisor = count * count * (count - ddof as u128);
        over_whole(numerator, divisor, root)
    }

    #[test]
    fn a_variance_is_the_nearest_to_the_exact_one() {
        let mut seed = 1;
        for bits in [2, 11, 24, 32, 41, 53, 54, 57, 61, 63, 64] {
            for len in [1, 2, 3, 8, 31, 500] {
                for ddof in [0, 1] {
                    if len == ddof {
                        continue;
                    }
                    seed += 2;
                    let values = sample(len, bits, seed);
                    for root in [false, true] {
                        let what = format!("{len} of {bits} bits, {ddof}, {root}");
                        let expected: f64 = reference(&values, ddof, root);
                        let value: f64 = integer_variance(&values, ddof, root);
                        assert_eq!(value.to_bits(), expected.to_bits(), "{what}");
                        if bits <= 32 {
                            let narrow: Vec<i32> = values.iter().map(|&v| v as i32).collect();
                            let expected: f32 = reference(&values, ddof, root);
                            let value: f32 = integer_variance(&narrow, ddof, root);
                            assert_eq!(value.to_bits(), expected.to_bits(), "{what}");
                        }
                    }
                }
            }
        }
    }

    /// The ends of the range, whose squares pass 2^128, over blocks that go to
    /// the pool and over ones that do not.
    #[test]
    fn the_widest_spread_is_taken_whole() {
        for len in [2, 3, 9000, 300_001] {
            let values: Vec<i64> = (0..len)
                .map(|place| if place % 2 == 0 { i64::MIN } else { i64::MAX })
                .collect();
            // `n (N - n) / N` spreads of 2^64 - 1, squared.
            let (up, all) = ((len / 2) as u128, len as u128);
            let spread = u128::from(u64::MAX);
            let squares = U256::product(up * (all - up), spread * spread);
            for root in [false, true] {
                let expected: f64 = over_whole(squares.total(), all * all, root);
                let value: f64 = integer_variance(&values, 0, root);
                assert_eq!(value, expected, "{len}, {root}");
            }
        }
    }

    #[test]
    fn equal_values_vary_by_nothing_and_too_few_by_nan() {
        for value in [0, 5, i64::MIN, i64::MAX] {
            for root in [false, true] {
                let zero: f64 = integer_variance(&[value; 5], 1, root);
                assert_eq!(zero.to_bits(), 0);
                assert!(integer_variance::<i64, f64>(&[value], 1, root).is_nan());
                assert!(integer_variance::<i64, f64>(&[], 0, root).is_nan());
            }
        }
    }

    /// Variances and roots that lie halfway between two floats go to the even
    /// one: `(x² + x²) / 2` of `±x`, whose root is `x`.
    #[test]
    fn halfway_points_go_to_the_even_value() {
        // 16777217, and its square's root.
        let half = (1i64 << 24) + 1;
        let root: f32 = integer_variance(&[half as i32, -half as i32], 0, true);
        assert_eq!(root, 16_777_216.0);
        let half = (1i64 << 53) + 1;
        let root: f64 = integer_variance(&[half, -half], 0, true);
        assert_eq!(root, 9_007_199_254_740_992.0);
        let half = (1i64 << 53) + 3;
        let root: f64 = integer_variance(&[half, -half], 0, true);
        assert_eq!(root, 9_007_199_254_740_996.0);
        // 4097² = 2^24 + 2^13 + 1, an odd number past 2^24.
        let value: f32 = integer_variance(&[4097i32, -4097], 0, false);
        assert_eq!(value, 16_785_408.0);
        let value: f32 = integer_variance(&[4099i32, -4099], 0, false);
        assert_eq!(value, 16_801_800.0);
    }
}
