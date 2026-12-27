// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The 1-norm's slopes, and their sums over the rows a row is crossed with.
//!
//! A 1-norm moves with each entry by its sign, so that a slope at an incoming
//! gradient is that gradient, its negative or zero, and only a sum of several
//! has anything to round.

use super::entries::{CrossedRow, Entries, sign};
use super::nearest::Nearest;
use super::{Carried, Total, product_error};

/// Each slope of the 1-norm of `x` at an incoming `g`, into `out`: `g sign(x)`,
/// NaN at a NaN, and across a row of zeros, the norm's corner, `+0` whatever
/// `g` is.
pub(super) fn taxicab_slopes(x: Entries<'_>, g: f64, nearest: Nearest, out: &mut [f64]) {
    let g = (nearest.narrow)(g);
    let corner = !g.is_finite() && x.zero();
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = if corner { 0.0 } else { g * sign(x.at(k).0) };
    }
}

/// Each float's sum of the slopes of [`taxicab_slopes`] over the rows it is
/// crossed with, over `count`, into `out`, each the value nearest it: `+0`
/// for an exact zero, and what the float sum makes of terms that are not
/// finite.
pub(super) fn taxicab_slope_sums(
    crossed: CrossedRow<'_>,
    count: u64,
    nearest: Nearest,
    out: &mut [f64],
) {
    // A row that coincides adds nothing, which a gradient that is not finite
    // times its zeros would not say.
    let others: Vec<_> = (crossed.others.iter())
        .filter(|other| other.g.is_finite() || !other.coincides(crossed.x))
        .collect();
    let mut terms = Vec::with_capacity(others.len());
    for (index, slot) in out.iter_mut().enumerate() {
        let places = crossed.spread.places(index);
        terms.clear();
        let mut total = Carried::default();
        for other in &others {
            let differences = other.differences(crossed.x);
            let signs = places.iter().map(|&k| sign(differences.at(k).0));
            // The gradient times how many more of the float's differences lie
            // above zero than below it.
            let term = if other.g.is_finite() {
                (other.g, signs.sum())
            } else {
                (signs.map(|sign| other.g * sign).sum(), 1.0)
            };
            let sum = term.0 * term.1;
            let error = if term.1.abs() > 1.0 {
                product_error(term.0, term.1, sum)
            } else {
                0.0
            };
            total = total.merge_tracked(Carried {
                sum,
                error,
                slack: 0.0,
            });
            terms.push(term);
        }
        *slot = nearest.divided(total, count).unwrap_or_else(|| {
            Total::of_products(terms.iter().copied())
                .map_or_else(nearest.narrow, |total| (nearest.exact)(total, count))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::entries::{Other, Spread};

    #[test]
    fn slopes_are_the_gradient_by_each_entrys_sign() {
        let mut out = [f64::NAN; 3];
        let nearest = Nearest::of::<f32>();
        taxicab_slopes(Entries::of(&[2.0, -1e-320, 0.0]), 0.1, nearest, &mut out);
        let g = f64::from(0.1f32);
        assert_eq!(out, [g, -g, 0.0]);
        // A row of zeros is flat whatever the gradient; a zero among others
        // is not.
        let mut row = |x: [f64; 3]| {
            taxicab_slopes(Entries::of(&x), f64::INFINITY, nearest, &mut out);
            out
        };
        assert_eq!(row([0.0, -0.0, 0.0]).map(f64::to_bits), [0; 3]);
        let [up, down, zero] = row([1.0, -1.0, 0.0]);
        assert!(up == f64::INFINITY && down == -f64::INFINITY && zero.is_nan());
    }

    #[test]
    fn sums_over_rows_and_coordinates_are_rounded_once() {
        let nearest = Nearest::of::<f64>();
        let sums = |x: &[f64], rows: &[(&[f64], f64)], spread: &Spread, count| {
            let others: Vec<_> = (rows.iter())
                .map(|&(row, g)| Other {
                    row: row.into(),
                    shift: 0.0,
                    g,
                })
                .collect();
            let mut out = vec![f64::NAN; spread.floats()];
            let crossed = CrossedRow {
                x,
                others: &others,
                spread,
            };
            taxicab_slope_sums(crossed, count, nearest, &mut out);
            out
        };
        let e = f64::EPSILON;
        // `3 g` for a `g` whose triple is not a float, and a tie that a
        // second row's gradient breaks.
        let (x, below, once) = ([1.0; 3], [0.0; 3], Spread::of(vec![0, 1, 2], 1));
        let g = 1.0 + e;
        assert_eq!(sums(&x, &[(&below, g)], &once, 1), [3.0 * g]);
        let rows: [(&[f64], f64); 2] = [(&below, 1.0 + e), (&[0.0, 1.0, 1.0], 2f64.powi(-90))];
        assert_eq!(sums(&x, &rows, &once, 1), [3.0 + 4.0 * e]);
        // A total past the range on the way, back in it over the count.
        let most = f64::MAX;
        assert_eq!(sums(&x, &[(&below, most)], &once, 3), [most]);
        // Rows that cancel, and one that coincides under an infinity.
        let rows: [(&[f64], f64); 2] = [(&below, 0.3), (&[2.0; 3], 0.3)];
        assert_eq!(sums(&x, &rows, &once, 1)[0].to_bits(), 0);
        let rows: [(&[f64], f64); 2] = [(&x, f64::INFINITY), (&below, 0.5)];
        assert_eq!(sums(&x, &rows, &Spread::whole(3), 1), [0.5; 3]);
        let endless = sums(&x, &[(&[0.0, 2.0, 0.0], f64::INFINITY)], &once, 1);
        assert!(endless[0].is_nan());
    }
}
