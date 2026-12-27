// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Gradient clipping by the 2-norm of every gradient together, each value
//! rounded once.
//!
//! The norm is the float64 nearest the exact root of the sum of every
//! value's square, carried as [`root_of`] carries it; whether it exceeds the
//! cap is decided on the exact norm. Each value `g` then becomes the value
//! nearest `g c / (N + ε)` for the cap `c` and the exact norm `N`: the
//! coefficient taken as a pair within a known bound of itself, and each
//! product settled by that bound. Where one is not, the squares are summed
//! exactly -- before any value is scaled -- and that value is formed in
//! whole numbers. Scaled by a coefficient rounded first, and to float32 for
//! a float32 gradient, each value rounded twice.

use super::adam::{ALL, clipped_exact};
use super::wide::Wide;
use super::{Carried, Element, Output, Total, root_of, root_parts, two_sum};
use crate::ops::arithmetic::rounded_once::product_error;

/// Gradients of either float dtype, measured together.
pub(crate) struct Gradients<'a> {
    pub(crate) single: Vec<&'a [f32]>,
    pub(crate) double: Vec<&'a [f64]>,
}

impl Gradients<'_> {
    /// Every value as a float64, which holds each exactly.
    fn values(&self) -> impl Iterator<Item = f64> + Clone + '_ {
        let single = self
            .single
            .iter()
            .flat_map(|s| s.iter().map(|&v| f64::from(v)));
        single.chain(self.double.iter().flat_map(|s| s.iter().copied()))
    }

    /// The exact sum of the squares less `square`, or NaN or an infinity
    /// where a value is not finite.
    fn total(&self, square: f64) -> Result<Total, f64> {
        let squares = self.values().map(|v| (v, v));
        Total::of_products(squares.chain(std::iter::once((square, -square))))
    }

    /// Whether `settles` leaves any value unsettled, given each value of
    /// the float32 gradients with `true` and of the float64 ones with
    /// `false`.
    fn open(&self, settles: &(dyn Fn(f64, bool) -> bool + Sync)) -> bool {
        let single = self
            .single
            .iter()
            .any(|s| any_open(s, &|g| settles(g, true)));
        single
            || self
                .double
                .iter()
                .any(|s| any_open(s, &|g| settles(g, false)))
    }
}

/// Whether `settles` leaves any of `values` unsettled, a block of them to a
/// task.
fn any_open<I: Element>(values: &[I], settles: &(dyn Fn(f64) -> bool + Sync)) -> bool {
    const BLOCK: usize = 1 << 14;
    let block = |nth: usize| {
        let span = &values[nth * BLOCK..(nth * BLOCK + BLOCK).min(values.len())];
        span.iter().any(|&v| !settles(v.wide()))
    };
    crate::parallel::map_tasks(values.len().div_ceil(BLOCK), &block).contains(&true)
}

/// How a clipped value is formed.
enum Scale {
    /// The norm is no more than the cap: every value as it is.
    None,
    /// An infinite value makes the norm infinite: each value times zero.
    Zero,
    /// The coefficient as a pair within `relative` of itself, and the
    /// exact sum of the squares where some value needs it.
    Pair {
        inverse: f64,
        tail: f64,
        relative: f64,
        squares: Option<Wide>,
    },
    /// A norm too far out for the pair: each value in whole numbers.
    Exact(Wide),
}

/// Several gradients clipped by their 2-norm together: the float64
/// nearest that norm, and how each value is scaled to bring the norm under
/// the cap.
pub(crate) struct NormClip {
    /// The float64 nearest the exact 2-norm of every value.
    pub(crate) norm: f64,
    cap: f64,
    eps: f64,
    scale: Scale,
}

/// Products beyond these are settled in whole numbers: past either, the
/// split that takes a product's error may overflow or lose its bits.
const SMALL: f64 = f64::from_bits((1023 - 900) << 52);
const LARGE: f64 = f64::from_bits((1023 + 900) << 52);

impl NormClip {
    /// The norm of `gradients`, and where it exceeds `cap` -- finite and
    /// above zero -- each value to be scaled by `cap / (norm + eps)`.
    pub(crate) fn new(gradients: &Gradients<'_>, cap: f64, eps: f64) -> Self {
        let single = gradients.single.iter().map(|s| f32::carried_dot(s, s));
        let double = gradients.double.iter().map(|s| f64::carried_dot(s, s));
        let carried = single
            .chain(double)
            .fold(Carried::default(), Carried::merge);
        let count = gradients.values().count();
        let norm: f64 = root_of(carried, count, gradients.values());
        let mut clip = Self {
            norm,
            cap,
            eps,
            scale: Scale::None,
        };
        // A norm rounded to the cap is decided by the exact sum of the
        // squares against the cap's square; one rounded past it is past it.
        let exceeds = if norm == cap {
            gradients
                .total(cap)
                .is_ok_and(|total| total.below_zero() == Some(false))
        } else {
            norm > cap
        };
        if !exceeds {
            return clip;
        }
        if norm == f64::INFINITY && gradients.values().any(f64::is_infinite) {
            clip.scale = Scale::Zero;
            return clip;
        }
        let squares = || {
            let total = gradients.total(0.0).expect("finite values");
            let (_, limbs, least) = total.difference();
            Wide::cut(&limbs, i64::from(least), ALL)
        };
        let (root, rest, bound, ordinary) = root_parts::<false>(carried);
        // `cap / (root + rest + eps)` as a pair, within some `16u²` of
        // itself beside what the root may lack: the quotient's remainder is
        // exact, and what the pair leaves out is the square of terms each
        // under `u`, and a few roundings.
        let (first, second) = two_sum(root, eps);
        let second = second + rest;
        let inverse = cap / first;
        let product = first * inverse;
        let remainder = -((product - cap) + product_error(first, inverse, product));
        let tail = (remainder - second * inverse) / first;
        if !(ordinary && (SMALL..=LARGE).contains(&inverse)) {
            clip.scale = Scale::Exact(squares());
            return clip;
        }
        let relative = (bound / first * (1.0 + 2f64.powi(-40)) + 32.0 * 2f64.powi(-106))
            * (1.0 + 2f64.powi(-40));
        clip.scale = Scale::Pair {
            inverse,
            tail,
            relative,
            squares: None,
        };
        let settles = |g: f64, single: bool| {
            if single {
                clip.quick::<f32>(g).1
            } else {
                clip.quick::<f64>(g).1
            }
        };
        if gradients.open(&settles)
            && let Scale::Pair { squares: slot, .. } = &mut clip.scale
        {
            *slot = Some(squares());
        }
        clip
    }

    /// Whether the values are scaled at all.
    pub(crate) fn scales(&self) -> bool {
        !matches!(self.scale, Scale::None)
    }

    /// The value nearest `g` scaled, and whether the pair settles it; the
    /// value as it stands where it is not scaled.
    #[inline(always)]
    fn quick<T: Output>(&self, g: f64) -> (T, bool) {
        let Scale::Pair {
            inverse,
            tail,
            relative,
            ..
        } = self.scale
        else {
            return (T::narrow(g), false);
        };
        if g == 0.0 {
            return (T::narrow(g), true);
        }
        let head = g * inverse;
        let error = product_error(g, inverse, head);
        // The head is the larger by far: a fast two-sum.
        let low = error + g * tail;
        let value = head + low;
        let rest = low - (value - head);
        let bound = value.abs() * relative + f64::from_bits(2);
        let (rounded, clear) = T::settle_lanes(value, rest, bound);
        let within = (SMALL..=LARGE).contains(&head.abs()) && g.abs() <= LARGE;
        (rounded, clear & within)
    }

    /// `g` scaled: the value nearest `g c / (N + ε)`, or `g` as it stands
    /// where the norm is within the cap.
    pub(crate) fn scaled<T: Output>(&self, g: f64) -> T {
        let exact = |squares: &Wide| clipped_exact::<T>(g, (self.cap, self.eps), squares);
        match &self.scale {
            Scale::None => T::narrow(g),
            Scale::Zero => T::narrow(g * 0.0),
            Scale::Pair { squares, .. } => match self.quick::<T>(g) {
                (value, true) => value,
                _ => exact(squares.as_ref().expect("summed where a value was open")),
            },
            Scale::Exact(squares) => {
                if g == 0.0 {
                    T::narrow(g)
                } else {
                    exact(squares)
                }
            }
        }
    }
}
