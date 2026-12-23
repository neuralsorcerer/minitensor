// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Norms and distances of every order, and their slopes: which kernel takes
//! each.
//!
//! The norms of one and two, of a slice or of two rows' difference, have
//! kernels of their own built for each dtype ([`super::distance`],
//! [`super::row_norm_slopes`]). Everything here is taken from the entries'
//! exact values in float64, and rounded to the dtype asked for: what other
//! orders give, and any order's slopes for a dtype other than the operands'
//! or summed over several rows.

use super::entries::{CrossedRow, Entries, Other, Spread};
use super::extreme::{extreme_magnitude, extreme_magnitude_slopes, extreme_slope_sums};
use super::lp::{lp_norm, lp_slopes};
use super::lp_sum::lp_slope_sums;
use super::nearest::Nearest;
use super::norm::euclidean_slope_sums;
use super::taxicab::{taxicab_slope_sums, taxicab_slopes};
use crate::ops::map::par_out_chunks;
use crate::ops::norm_order::Order;

/// Entries of the rows a row is taken against that a task takes at least.
const TASK: usize = 1 << 14;

/// The norm of `x`: the value nearest it. A count takes a NaN for an entry
/// that is not zero.
pub(crate) fn order_norm(x: Entries<'_>, order: Order, nearest: Nearest) -> f64 {
    match order {
        Order::Count => (nearest.narrow)(x.count_nonzero() as f64),
        Order::Taxicab => lp_norm(x, 1.0, nearest),
        Order::Euclidean => lp_norm(x, 2.0, nearest),
        Order::Power(p) => lp_norm(x, p, nearest),
        Order::Extreme(which) => extreme_magnitude(x, which, nearest),
    }
}

/// Each slope of [`order_norm`] at an incoming `g`, into `out`: the value
/// nearest it, and `+0` across a row of zeros, a corner of every norm,
/// whatever `g` is. A count does not move, and its slopes are zero.
pub(crate) fn order_slopes(
    x: Entries<'_>,
    g: f64,
    order: Order,
    nearest: Nearest,
    out: &mut [f64],
) {
    match order {
        Order::Count => out.fill(0.0),
        Order::Taxicab => taxicab_slopes(x, g, nearest, out),
        Order::Euclidean => lp_slopes(x, g, 2.0, nearest, out),
        Order::Power(p) => lp_slopes(x, g, p, nearest, out),
        Order::Extreme(which) => extreme_magnitude_slopes(x, g, which, nearest, out),
    }
}

/// A row that another is taken from, and the place of their distance's
/// gradient among all the distances'.
#[derive(Clone, Copy)]
pub(crate) struct Against {
    pub(crate) row: usize,
    pub(crate) place: usize,
}

/// The distances whose slopes a gradient is a sum of: each of `rows` rows of
/// `x`, less some of the rows of `y`, plus `shift`, every row `width` long.
pub(crate) struct Crossing<'a> {
    pub(crate) x: &'a [f64],
    pub(crate) y: &'a [f64],
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) shift: f64,
    /// The distances' incoming gradients.
    pub(crate) grad: &'a [f64],
    /// The coordinates each float of a row of the gradient stands at.
    pub(crate) spread: &'a Spread,
    /// The rows of `y` that a row of `x`, by its index, is taken from.
    pub(crate) others: &'a (dyn Fn(usize) -> Vec<Against> + Sync),
    /// How many those are, for how much work a row is.
    pub(crate) others_per_row: usize,
}

/// The gradient in `x` of the distances of a [`Crossing`], a row of its
/// floats after another: each the value nearest its sum over the distances
/// its row is in and the coordinates it stands at, a row that coincides with
/// its other adding nothing.
pub(crate) fn order_slope_sums(
    crossing: &Crossing<'_>,
    order: Order,
    nearest: Nearest,
) -> Vec<f64> {
    let Crossing { width, spread, .. } = *crossing;
    let floats = spread.floats();
    let mut out = vec![0.0; crossing.rows * floats];
    if out.is_empty() {
        return out;
    }
    let rows = (TASK / (width * crossing.others_per_row).max(1)).max(1);
    par_out_chunks(&mut out, rows * floats, &|start, block| {
        for (j, slots) in block.chunks_mut(floats).enumerate() {
            let row = start / floats + j;
            let others: Vec<_> = ((crossing.others)(row).into_iter())
                .map(|against| Other {
                    row: &crossing.y[against.row * width..][..width],
                    shift: crossing.shift,
                    g: crossing.grad[against.place],
                })
                .collect();
            let crossed = CrossedRow {
                x: &crossing.x[row * width..][..width],
                others: &others,
                spread,
            };
            match order {
                Order::Count => {}
                Order::Taxicab => taxicab_slope_sums(crossed, 1, nearest, slots),
                Order::Euclidean => euclidean_slope_sums(crossed, 1, nearest, slots),
                Order::Power(p) => lp_slope_sums(crossed, p, nearest, slots),
                Order::Extreme(which) => extreme_slope_sums(crossed, which, 1, nearest, slots),
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::norm_order::Extreme;

    const ORDERS: [Order; 7] = [
        Order::Taxicab,
        Order::Euclidean,
        Order::Power(0.5),
        Order::Power(3.0),
        Order::Power(7.3),
        Order::Extreme(Extreme::Largest),
        Order::Extreme(Extreme::Least),
    ];

    /// The one row there is, and the one distance.
    const ONLY: Against = Against { row: 0, place: 0 };

    fn bits(list: &[f64]) -> Vec<u64> {
        list.iter().map(|v| v.to_bits()).collect()
    }

    /// The 1- and the 2-distance have one value whichever kernel takes them,
    /// at any size and with any shift, and for rows that are not finite.
    #[test]
    fn the_first_two_orders_are_what_their_own_kernel_gives() {
        use crate::ops::arithmetic::exact_sum::distance;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let same = |x: &[f64], y: &[f64], shift: f64| {
            for (order, euclidean) in [(Order::Taxicab, false), (Order::Euclidean, true)] {
                let taken = Entries::between(x, y, shift);
                let here = order_norm(taken, order, Nearest::of::<f64>());
                let there: f64 = distance::<f64, f64>(x, y, euclidean, shift);
                let one = here.to_bits() == there.to_bits() || here.is_nan() && there.is_nan();
                assert!(
                    one,
                    "{order:?} of {x:?} - {y:?} + {shift}: {here:e}, {there:e}"
                );
            }
        };
        for case in 0..400 {
            let width = [1, 2, 3, 5, 17, 70][case % 6];
            // Few bits, so that sums lie on halfway points, or all of them;
            // of one size, or of sizes up to the ends of the range.
            let (bits, spread) = ([4, 26, 53][case % 3], [0, 3, 40, 1000][case % 4]);
            let mut value = || {
                let whole = (next() >> (64 - bits)) as f64;
                let size = (next() % (2 * spread + 1)) as i32 - spread as i32;
                let sign = if next() & 1 == 0 { 1.0 } else { -1.0 };
                sign * whole * 2f64.powi(-bits) * 2f64.powi(size)
            };
            let row = |value: &mut dyn FnMut() -> f64| (0..width).map(|_| value()).collect();
            let (x, mut y): (Vec<f64>, Vec<f64>) = (row(&mut value), row(&mut value));
            for shift in [0.0, value()] {
                same(&x, &y, shift);
            }
            same(&x, &x, 0.0);
            y[width / 2] = [f64::INFINITY, f64::NAN, f64::MAX, 5e-324][case % 4];
            same(&x, &y, 0.0);
        }
    }

    /// The sum over one other row is that row's own slopes, whichever kernel
    /// takes either, and `+0` where the two coincide under an infinite
    /// gradient.
    #[test]
    fn a_sum_over_one_row_is_its_slopes() {
        let (x, y) = ([1.5, -2.0, 0.3], [0.5, -1.0, 0.7]);
        let whole = Spread::whole(3);
        for order in ORDERS {
            for nearest in [Nearest::of::<f64>(), Nearest::of::<f32>()] {
                let sums = |y: &[f64], g: f64| {
                    let crossing = Crossing {
                        x: &x,
                        y,
                        rows: 1,
                        width: 3,
                        shift: 0.0,
                        grad: &[g],
                        spread: &whole,
                        others: &|_| vec![ONLY],
                        others_per_row: 1,
                    };
                    order_slope_sums(&crossing, order, nearest)
                };
                let mut slopes = [f64::NAN; 3];
                order_slopes(
                    Entries::between(&x, &y, 0.0),
                    0.7,
                    order,
                    nearest,
                    &mut slopes,
                );
                assert_eq!(bits(&sums(&y, 0.7)), bits(&slopes), "{order:?}");
                order_slopes(
                    Entries::between(&x, &x, 0.0),
                    f64::INFINITY,
                    order,
                    nearest,
                    &mut slopes,
                );
                assert_eq!(bits(&slopes), [0; 3], "{order:?}");
                assert_eq!(bits(&sums(&x, f64::INFINITY)), [0; 3], "{order:?}");
            }
        }
    }

    /// Floats that stand at no coordinate, in rows of none, and rows of none
    /// at all.
    #[test]
    fn rows_of_no_width_move_by_nothing() {
        for order in ORDERS {
            let sums = |rows: usize, spread: &Spread| {
                let crossing = Crossing {
                    x: &[],
                    y: &[],
                    rows,
                    width: 0,
                    shift: 0.0,
                    grad: &[1.0],
                    spread,
                    others: &|_| vec![ONLY],
                    others_per_row: 1,
                };
                order_slope_sums(&crossing, order, Nearest::of::<f64>())
            };
            let nowhere = Spread::of(Vec::new(), 2);
            assert_eq!(bits(&sums(2, &nowhere)), [0; 4], "{order:?}");
            assert!(sums(0, &nowhere).is_empty() && sums(2, &Spread::whole(0)).is_empty());
        }
    }
}
