// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! What the p-norm of a slice and its slopes are formed from in whole
//! numbers.
//!
//! A slice's norm is `N = m e^u`, `m` its exactly largest magnitude and `u =
//! log1p(Σ e^(-p f)) / p` for each other entry's fall `f = log(m / |x|)`, and
//! its slope at an entry `e^(-(p - 1)(f + u))` times the incoming gradient.
//! Each fall comes from the exact `m - |x|` ([`Whole::fall`]) and is
//! never negative, so that every number here is as close relative to itself
//! as its limbs allow, whatever the order multiplies it by.

use super::Total;
use super::activation::{pair_of, reciprocal};
use super::entries::Entries;
use super::form::{Form, compare, product};
use super::softmax::log1p_wide_any;
use super::wide::{LIMBS, Wide, exp_neg};
use crate::ops::arithmetic::extended::{LOG2_E, Pair};
use std::cell::{OnceCell, RefCell};
use std::cmp::Ordering;

/// Limbs past a level's own that its numbers are taken to, for what a few
/// hundred roundings and an exponent's size take of them.
pub(super) const MARGIN: usize = 2;

/// The limbs a number is taken to where only its size counts: those of the
/// first level.
pub(super) const BASE: usize = LIMBS[0] + MARGIN;

/// Past this, `e^-y` lies below 2^-4299: under the last bit any level keeps
/// of a total of at least one, which it is left out of.
pub(super) const LOST: f64 = 2980.0;
const _: () = assert!(LOST * LOG2_E.0 > 64.0 * (LIMBS[LIMBS.len() - 1] + MARGIN) as f64);

/// A number taken to the limbs of several levels, once each.
#[derive(Default)]
struct Kept(RefCell<Vec<(usize, Wide)>>);

impl Kept {
    /// The number to `l` limbs: as it was `taken` before, or now.
    fn at(&self, l: usize, taken: impl FnOnce() -> Wide) -> Wide {
        let known = (self.0.borrow().iter())
            .find(|(limbs, _)| *limbs == l)
            .map(|(_, value)| value.clone());
        known.unwrap_or_else(|| {
            let value = taken();
            self.0.borrow_mut().push((l, value.clone()));
            value
        })
    }
}

/// The float64 near a number, infinite at 2^1000 and past it.
pub(super) fn near(y: &Wide) -> f64 {
    if y.top() > 1000 {
        f64::INFINITY
    } else {
        pair_of(y, false).0
    }
}

/// A magnitude's pair as one whole number, in whose order the pairs stand:
/// the high part's bits above the low part's, those of a negative one turned
/// over.
fn key(a: Pair) -> u128 {
    let low = (a.1 + 0.0).to_bits();
    let low = if low >> 63 == 1 { !low } else { low | 1 << 63 };
    u128::from(a.0.to_bits()) << 64 | u128::from(low)
}

/// The pair [`key`] made a whole number of.
fn unkeyed(key: u128) -> Pair {
    let low = key as u64;
    let low = if low >> 63 == 1 { low ^ 1 << 63 } else { !low };
    Pair(f64::from_bits((key >> 64) as u64), f64::from_bits(low))
}

/// Which of their magnitudes two rows are compared by.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Among {
    /// All of them.
    All,
    /// Those that [`Whole::rise`] takes alone.
    Seen,
}

/// A slice of finite operands in whole numbers for an order `p`: what its
/// norm and slopes share at each level, taken once a level however many
/// entries ask for it.
pub(super) struct Whole<'a> {
    pub(super) x: Entries<'a>,
    pub(super) p: f64,
    /// The first place of the exactly largest magnitude, not zero.
    pub(super) top: usize,
    falls: OnceCell<Vec<f64>>,
    rises: Kept,
    form: OnceCell<Option<Form>>,
    order: OnceCell<Option<Vec<u128>>>,
}

impl<'a> Whole<'a> {
    pub(super) fn new(x: Entries<'a>, p: f64, top: usize) -> Self {
        Self {
            x,
            p,
            top,
            falls: OnceCell::new(),
            rises: Kept::default(),
            form: OnceCell::new(),
            order: OnceCell::new(),
        }
    }

    /// The slice's [`Form`], where it has one.
    pub(super) fn form(&self) -> Option<&Form> {
        (self.form)
            .get_or_init(|| Form::of(self.x, self.p, self.top))
            .as_ref()
    }

    /// `f = log(m / a)` to `l` limbs, `a` the magnitude at `k`, not zero:
    /// `log1p((m - a) / a)` for the exact `m - a`, which is never negative, so
    /// that it is as close relative to itself however near one the ratio lies.
    pub(super) fn fall(&self, k: usize, l: usize) -> Wide {
        let wide = |total: Total| {
            let (_, limbs, least) = total.difference();
            Wide::cut(limbs, i64::from(least), l + 1)
        };
        let gap = Total::of_wide(self.x.gap(self.top, k)).expect("finite parts");
        let over = reciprocal(&wide(self.x.total(k)), l + 1);
        log1p_wide_any(&wide(gap).times(&over, l + 1), l)
    }

    /// Each entry's `p f` as near as a float64 has it, and NaN at the top and
    /// at an entry of zero.
    pub(super) fn scaled_falls(&self) -> &[f64] {
        self.falls.get_or_init(|| {
            let (power, m) = (Wide::of(self.p), self.x.size(self.top).0);
            let fall = |k: usize| {
                let a = self.x.size(k).0;
                if k == self.top || a == 0.0 {
                    return f64::NAN;
                }
                // Within 2^-20 of it for such an order, float64's logarithms
                // being 2^-42 off: enough where it is certainly past `LOST`.
                let rough = self.p * (m.ln() - a.ln());
                if self.p <= 2f64.powi(20) && m.is_finite() && rough > LOST + 1.0 {
                    return rough;
                }
                near(&self.fall(k, BASE).times(&power, BASE))
            };
            (0..self.x.len()).map(fall).collect()
        })
    }

    /// `u = log(N / m)` to `l` limbs: `log1p` of the sum of `e^(-p f)` over
    /// every entry but the one at the top and the zeros, over `p`; of the
    /// entries whose `p f` is past [`LOST`], nothing.
    pub(super) fn rise(&self, l: usize) -> Wide {
        self.rises.at(l, || {
            let power = Wide::of(self.p);
            let mut rest = Wide::of(0.0);
            for (k, &fall) in self.scaled_falls().iter().enumerate() {
                if fall <= LOST {
                    let y = self.fall(k, l).times(&power, l);
                    rest = rest.plus(&exp_neg(&y, fall, l), false, l);
                }
            }
            log1p_wide_any(&rest, l).times(&reciprocal(&power, l), l)
        })
    }

    /// Whether every pair is its entry exactly, so that [`Whole::order`] has
    /// proportions to go by.
    pub(super) fn exact(&self) -> bool {
        self.ordered().is_some()
    }

    /// The magnitudes in order, each its pair's [`key`]; none where a pair is
    /// not exact.
    fn ordered(&self) -> Option<&[u128]> {
        let taken = self.order.get_or_init(|| {
            self.x.exact().then(|| {
                let mut keys: Vec<_> = (0..self.x.len()).map(|k| key(self.x.size(k))).collect();
                keys.sort_unstable();
                keys
            })
        });
        taken.as_deref()
    }

    /// Those of the magnitudes in order that [`Whole::rise`] takes, the
    /// largest among them.
    fn seen<'o>(&self, ordered: &'o [u128]) -> &'o [u128] {
        let falls = self.scaled_falls().iter();
        let taken = falls.filter(|&&fall| fall <= LOST).count();
        &ordered[ordered.len() - 1 - taken..]
    }

    /// How a magnitude `x` of this row over the row's largest stands to `y` of
    /// `other` over its own, exactly: each row's pairs are its magnitudes.
    fn proportion(&self, x: Pair, other: &Self, y: Pair) -> Ordering {
        let (m, n) = (self.x.size(self.top), other.x.size(other.top));
        if m.0 == n.0 && m.1 == n.1 {
            return key(x).cmp(&key(y));
        }
        // Apart by more than the quotients' roundings and the high parts'.
        let (p, q) = (x.0 / m.0, y.0 / n.0);
        if (p - q).abs() > p * 2f64.powi(-50) + f64::from_bits(1) {
            return p.total_cmp(&q);
        }
        let over = |u: Pair, v: Pair| product(&[(u.0, 0), (u.1, 0)], &[(v.0, 0), (v.1, 0)]);
        compare(&over(x, n), &over(y, m))
    }

    /// How the entries at `k` of this row and at `j` of `other`, each over its
    /// row's largest, stand exactly, where each row's pairs are its entries.
    pub(super) fn share_order(&self, k: usize, other: &Self, j: usize) -> Ordering {
        self.proportion(self.x.size(k), other, other.x.size(j))
    }

    /// How this row and `other` stand by the magnitudes of each `among` its
    /// own, over its largest, from that down: equal for rows that are one set
    /// of magnitudes up to a factor, as a point's differences from others on
    /// either side of it are, and those from points along one line, so that a
    /// share of one row's norm is that share of the other's. None where a pair
    /// of either is not its entry exactly.
    pub(super) fn order(&self, other: &Self, among: Among) -> Option<Ordering> {
        let (mut a, mut b) = (self.ordered()?, other.ordered()?);
        if among == Among::Seen {
            (a, b) = (self.seen(a), other.seen(b));
        }
        let apart = (a.iter().rev().zip(b.iter().rev()))
            .map(|(&x, &y)| self.proportion(unkeyed(x), other, unkeyed(y)))
            .find(|order| order.is_ne());
        Some(apart.unwrap_or_else(|| a.len().cmp(&b.len())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `a` and `b` agree to a relative `2^-bits`.
    fn agree(a: &Wide, b: &Wide, bits: i64, l: usize) -> bool {
        let (more, less) = if a.exceeds(b) { (a, b) } else { (b, a) };
        more.plus(less, true, l).top() < more.top() - bits
    }

    #[test]
    fn a_rise_is_the_logarithm_of_the_norm_over_its_largest_magnitude() {
        // `(3^p + 4^p)^(1 / p)` is 5 for an order of 2: `u = log(5 / 4)`.
        let x = [3.0, -4.0, 0.0];
        let whole = Whole::new(Entries::of(&x), 2.0, 1);
        let known = [5.0, 4.0];
        let ratio = Whole::new(Entries::of(&known), 2.0, 0);
        for l in [3, 9, 17] {
            let (u, log) = (whole.rise(l), ratio.fall(1, l));
            assert!(agree(&u, &log, 64 * l as i64 - 100, l), "at {l} limbs");
        }
        let falls = whole.scaled_falls();
        assert!((falls[0] - 2.0 * (4f64 / 3.0).ln()).abs() < 1e-15);
        assert!(falls[1].is_nan() && falls[2].is_nan());
    }

    #[test]
    fn a_fall_is_nothing_only_from_an_entry_at_the_largest_magnitude() {
        let e = f64::EPSILON;
        let (a, b) = ([1.0, 1.0, 1.0, 0.5], [-e / 4.0, 0.0, -e / 4.0, 0.0]);
        let from = |top: usize| Whole::new(Entries::between(&a, &b, 0.0), 3.0, top);
        assert_eq!(from(0).fall(2, 5).top(), Wide::of(0.0).top());
        // `log(1 + 2^-54) = 2^-54 - 2^-109 + ...`.
        assert_eq!(from(0).fall(1, 5).top(), -54);
        assert_eq!(near(&from(1).fall(3, 5)), 2f64.ln());
    }

    #[test]
    fn an_entry_past_every_level_adds_nothing_to_the_rise() {
        let x = [1.0, 0.5, 1e-300];
        let whole = Whole::new(Entries::of(&x), 20.0, 0);
        let alone = Whole::new(Entries::of(&x[..2]), 20.0, 0);
        let falls = whole.scaled_falls();
        assert!(falls[2] > LOST && falls[1] < LOST);
        for l in [3, 5, 65] {
            let (a, b) = (whole.rise(l), alone.rise(l));
            assert!(!a.exceeds(&b) && !b.exceeds(&a), "at {l} limbs");
        }
    }

    #[test]
    fn rows_stand_by_their_magnitudes_over_each_ones_largest() {
        use Ordering::{Equal, Greater, Less};
        let row = |x: &'static [f64]| Whole::new(Entries::of(x), 3.5, 0);
        let first = row(&[-4.0, 3.0, 1.0]);
        // The same shares three times as large, signed, or in another order.
        for other in [[12.0, 9.0, 3.0], [4.0, 3.0, -1.0], [4.0, 1.0, 3.0]] {
            let other = Whole::new(Entries::of(&other), 3.5, 0);
            assert_eq!(first.order(&other, Among::All), Some(Equal));
        }
        let turned = row(&[12.0, 3.0, 9.0]);
        assert_eq!(first.share_order(1, &turned, 2), Equal);
        assert_eq!(first.share_order(1, &turned, 1), Greater);
        // One bit apart either way, and entries their pairs round.
        for (up, order) in [(3f64.next_up(), Less), (3f64.next_down(), Greater)] {
            for scale in [1.0, 5.0] {
                let off = [4.0 * scale, up * scale, scale];
                let off = Whole::new(Entries::of(&off), 3.5, 0);
                let both = [Among::All, Among::Seen].map(|among| first.order(&off, among));
                if scale == 1.0 {
                    assert_eq!(both, [Some(order); 2]);
                }
                assert_eq!(off.order(&first, Among::All), Some(order.reverse()));
            }
        }
        let (a, b) = ([4.0, 3.0, 1.0], [1e-30; 3]);
        let shifted = Whole::new(Entries::between(&a, &b, 1e-30), 3.5, 0);
        assert_eq!(first.order(&shifted, Among::All), None);
        // One entry more than the other, too small for any level.
        let near = Whole::new(Entries::of(&[4.0, 3.0, 1e-300]), 5.5, 0);
        let far = Whole::new(Entries::of(&[8.0, 6.0, 0.0]), 5.5, 0);
        let more = Whole::new(Entries::of(&[4.0, 3.0, 1.0]), 5.5, 0);
        assert_eq!(near.order(&far, Among::All), Some(Greater));
        assert_eq!(near.order(&far, Among::Seen), Some(Equal));
        assert_eq!(near.order(&more, Among::Seen), Some(Less));
        assert_eq!(near.share_order(2, &far, 2), Greater);
    }

    #[test]
    fn keys_order_pairs_and_give_them_back() {
        let pairs = [
            Pair(0.0, 0.0),
            Pair(1.0, -1e-17),
            Pair(1.0, -1e-18),
            Pair(1.0, 0.0),
            Pair(1.0, 1e-18),
            Pair(1f64.next_up(), -1e-17),
        ];
        for pair in pairs {
            let back = unkeyed(key(pair));
            assert_eq!((back.0, back.1), (pair.0, pair.1));
        }
        assert!(pairs.windows(2).all(|two| key(two[0]) < key(two[1])));
    }
}
