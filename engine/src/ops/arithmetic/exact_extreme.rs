// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The norms of infinity and minus infinity of exact entries, the largest
//! magnitude and the least, and their slopes, each rounded once.
//!
//! Such a norm moves with the entries at the extreme magnitude alone, each by
//! its sign over how many there are. Which those are is decided exactly:
//! differences that float64 rounds apart may be level, and ones it rounds
//! together are not. A NaN is read from the NaNs among the entries, whose
//! sign is NaN.

use super::addend::{Addend, Near, gathered, split};
use super::entries::{CrossedRow, Entries};
use super::nearest::Nearest;
use super::pool::quotients_summed;
use crate::ops::arithmetic::extended::Pair;
use crate::ops::norm_order::Extreme;

/// The gradient that the entries at a row's extreme magnitude share evenly,
/// and the place and sign of each.
struct Share {
    gradient: f64,
    places: Vec<(usize, f64)>,
}

/// The value nearest the largest magnitude of `x`, or the least: NaN where an
/// entry is, and zero for no entries.
pub(super) fn extreme_magnitude(x: Entries<'_>, which: Extreme, nearest: Nearest) -> f64 {
    (x.extreme(which)).map_or_else(|norm| norm, |first| x.magnitude(first, nearest))
}

/// The [`Share`] of a row moving at `gradient`; none where there are no
/// entries, or where the extreme magnitude is zero, a corner taken as flat
/// whatever the gradient.
fn share(x: Entries<'_>, gradient: f64, which: Extreme) -> Option<Share> {
    let places = x.extremes(which);
    let (_, sign) = *places.first()?;
    (sign != 0.0).then_some(Share { gradient, places })
}

/// Each slope of [`extreme_magnitude`] at an incoming `g`, into `out`: `g
/// sign(x)` over the count of the entries it is read from at each of them,
/// rounded once, and zero at any other.
pub(super) fn extreme_magnitude_slopes(
    x: Entries<'_>,
    g: f64,
    which: Extreme,
    nearest: Nearest,
    out: &mut [f64],
) {
    out.fill(0.0);
    if let Some(Share { gradient, places }) = share(x, g, which) {
        let count = Pair(places.len() as f64, 0.0);
        for (k, sign) in places {
            out[k] = nearest.scaled_quotient(Pair(gradient * sign, 0.0), 1.0, count);
        }
    }
}

/// `value / count` as a term of a sum: exact where nothing is divided, a zero,
/// an infinity and a NaN among them.
fn quotient(value: f64, count: u64) -> Addend {
    if count == 1 || value == 0.0 || !value.is_finite() {
        return Addend::Exact(value);
    }
    let (s, power) = split(value.abs());
    let pair = Pair(s.copysign(value), 0.0).div::<false>(Pair(count as f64, 0.0));
    Addend::Near(Near {
        pair,
        bound: pair.0.abs() * 2f64.powi(-102),
        power: i64::from(power),
    })
}

/// Each float's sum of the slopes of [`extreme_magnitude`] over the rows it
/// is crossed with, over `count`, into `out`, rounded once: `+0` for an exact
/// zero, and what the float sum makes of terms that are not finite. A sum no
/// bound settles is one whole fraction ([`quotients_summed`]).
pub(super) fn extreme_slope_sums(
    crossed: CrossedRow<'_>,
    which: Extreme,
    count: u64,
    nearest: Nearest,
    out: &mut [f64],
) {
    let sources = crossed.spread.sources();
    let mut terms = vec![Vec::new(); out.len()];
    let shares = (crossed.others.iter())
        .filter_map(|other| share(other.differences(crossed.x), other.g, which));
    for Share { gradient, places } in shares {
        let over = places.len() as u64 * count;
        for (k, sign) in places {
            terms[sources[k]].push((gradient * sign, over));
        }
    }
    for (slot, terms) in out.iter_mut().zip(&terms) {
        let addends: Vec<_> = terms
            .iter()
            .map(|&(value, over)| quotient(value, over))
            .collect();
        *slot = gathered(&addends, nearest)
            .unwrap_or_else(|| quotients_summed(terms, nearest.quotient));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::arithmetic::exact_sum::entries::{Other, Spread};

    #[test]
    fn an_extreme_is_shared_by_exactly_the_entries_at_it() {
        let nearest = Nearest::of::<f64>();
        let e = f64::EPSILON;
        let (a, b) = ([1.0, -1.0, 1.0, 0.25], [-e / 8.0, e / 8.0, 0.0, 0.0]);
        let x = Entries::between(&a, &b, 0.0);
        let mut out = [f64::NAN; 4];
        assert_eq!(extreme_magnitude(x, Extreme::Largest, nearest), 1.0);
        extreme_magnitude_slopes(x, 3.0, Extreme::Largest, nearest, &mut out);
        assert_eq!(out, [1.5, -1.5, 0.0, 0.0]);
        assert_eq!(extreme_magnitude(x, Extreme::Least, nearest), 0.25);
        extreme_magnitude_slopes(x, 3.0, Extreme::Least, nearest, &mut out);
        assert_eq!(out, [0.0, 0.0, 0.0, 3.0]);
        // Halfway between two floats: to the even one.
        let (a, b) = ([1.0], [-e / 2.0]);
        let halfway = Entries::between(&a, &b, 0.0);
        assert_eq!(extreme_magnitude(halfway, Extreme::Largest, nearest), 1.0);
        let none = Entries::of(&[]);
        assert_eq!(extreme_magnitude(none, Extreme::Largest, nearest), 0.0);
    }

    #[test]
    fn a_magnitude_of_zero_moves_by_nothing() {
        let nearest = Nearest::of::<f64>();
        let mut out = [f64::NAN; 2];
        for (x, which) in [
            ([0.0, -0.0], Extreme::Largest),
            ([0.0, -3.0], Extreme::Least),
        ] {
            extreme_magnitude_slopes(Entries::of(&x), f64::NEG_INFINITY, which, nearest, &mut out);
            assert_eq!(out.map(f64::to_bits), [0, 0], "{x:?}");
        }
    }

    #[test]
    fn slopes_of_several_rows_are_added_once() {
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
            extreme_slope_sums(crossed, Extreme::Largest, count, nearest, &mut out);
            out
        };
        // `1/3 + 1/3 + 1/3`, and three sevenths with their negatives.
        let (x, row) = ([1.0, 0.25, 1.0, -1.0], [0.0; 4]);
        let thirds = sums(&x, &[(&row[..], 1.0); 3], &Spread::whole(4), 1);
        assert_eq!(thirds, [1.0, 0.0, 1.0, -1.0]);
        let rows: [(&[f64], f64); 2] = [(&[0.0, 0.0], 3.0), (&[0.0, 2.0], -3.0)];
        let sevenths = sums(&[1.0, 1.0], &rows, &Spread::whole(2), 7);
        let bits: Vec<_> = sevenths.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, [0, (3f64 / 7.0).to_bits()]);
        // One float at both coordinates: `1/14 + 1/14`, then against itself.
        let both = Spread::of(vec![0, 1], 1);
        assert_eq!(
            sums(&[1.0, 1.0], &[(&[0.0, 0.0], 1.0)], &both, 7),
            [1.0 / 7.0]
        );
        let against = sums(&[1.0, 1.0], &[(&[0.0, 2.0], 1.0)], &both, 7);
        assert_eq!(against[0].to_bits(), 0);
        let endless = sums(
            &[1.0, 1.0],
            &[(&[1.0, 3.0], f64::INFINITY)],
            &Spread::whole(2),
            1,
        );
        assert_eq!(endless, [0.0, f64::NEG_INFINITY]);
    }
}
