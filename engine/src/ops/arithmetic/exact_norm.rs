// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The 2-norm's slopes and the 1- and 2-distances', each rounded once.
//!
//! A 2-norm `N = sqrt(Σ d²)` moves with an entry by `d_k / N`, so its
//! gradient at an incoming `g` is `g d_k / N`, and a 1-norm's `g sign(d_k)`.
//! The 2-norm's was `g x / n` in the dtype, two roundings against the norm
//! `n` itself rounded, and a distance's took the difference
//! `d = a - b + shift` rounded first: two slopes in five were not the float
//! nearest the exact one. Here `N` is a pair rooted from the exact
//! differences' squares, carried as the distance's value carries them, each
//! slope a pair settled by its bound, and where that cannot say, formed in
//! whole numbers.

use super::{
    Carried, Element, Output, Total, binary_exponent, distance_part, product_error, root_parts,
    two_sum,
};
use crate::ops::map::{PAR_THRESHOLD, par_out_chunks};
use std::sync::OnceLock;

/// A quotient below this may have lost bits in its scaled magnitude, or its
/// product's error be too small to hold, and is formed exactly.
const SMALL: f64 = f64::from_bits((1023 - 900) << 52);

/// A scaled magnitude below this may have left bits of its low part among
/// the subnormals, and its slope is formed exactly.
const SCALED: f64 = f64::from_bits((1023 - 960) << 52);

/// [`norm_slopes`] of each row of `a` -- and of `b` -- `len` long, at the
/// row's incoming gradient in `grad`: whole rows to a task, and a long
/// row's slopes spread across the pool.
pub(crate) fn row_norm_slopes<I: Element, T: Output>(
    (a, b): (&[I], Option<&[I]>),
    shift: f64,
    grad: &[I],
    len: usize,
    taxicab: bool,
) -> Vec<T> {
    let mut out: Vec<T> = (0..a.len()).map(|_| T::narrow(0.0)).collect();
    if len == 0 {
        return out;
    }
    let rows = (65_536 / len).max(1);
    par_out_chunks(&mut out, rows * len, &|start, block| {
        for (j, slots) in block.chunks_mut(len).enumerate() {
            let row = start / len + j;
            let span = row * len..row * len + len;
            let operands = (&a[span.clone()], b.map(|b| &b[span]));
            norm_slopes(operands, shift, grad[row].wide(), taxicab, slots);
        }
    });
    out
}

/// The exact `a - b + shift` as a pair within `2^-103` of itself, its high
/// part zero only where it is, and of its sign.
#[inline(always)]
fn difference(a: f64, b: f64, shift: f64) -> (f64, f64) {
    let (high, low) = two_sum(a, -b);
    if shift == 0.0 {
        return (high, low);
    }
    // Where `high + shift` cancels it is exact and `low` is all that is
    // left beside it; where it does not, `low` is under `2^-52` of the sum,
    // and adding it to the sum's error rounds by under `2^-104` of it.
    let (sum, error) = two_sum(high, shift);
    two_sum(sum, error + low)
}

/// Each slope of the 2-norm of one row -- `g d_k / N`, `d = a - b + shift`
/// exactly, or `d = a` without `b`, and `N` the exact 2-norm of `d` -- into
/// `out`, each the value nearest it; with `taxicab` the 1-norm's,
/// `g sign(d_k)`, `+0` for the sign of a zero.
///
/// `N` is rooted as [`root_parts`] roots it from the squares carried as the
/// distance carries them -- of copies scaled by a power of two where their
/// sum is far out, which leaves each quotient where it is -- `|g| / N` taken
/// as a pair, and each slope settled by its bound. Where that cannot say, or
/// a scaled magnitude is too small to be exact, the slope is formed in whole
/// numbers: the root of its square over the exact sum of the squares. A row
/// of zeros moves by nothing, its corner's slope taken as zero; an operand
/// that is not finite gives the formula's `g d_k / n` for `n` the norm, NaN
/// or infinite; and a `g` of zero or not finite `g sign(d_k)`, `g d_k` where
/// `d_k` is zero.
fn norm_slopes<I: Element, T: Output>(
    (a, b): (&[I], Option<&[I]>),
    shift: f64,
    g: f64,
    taxicab: bool,
    out: &mut [T],
) {
    let at = |k: usize| difference(a[k].wide(), b.map_or(0.0, |b| b[k].wide()), shift);
    let high = |k: usize| at(k).0;
    let parts = |k: usize| [a[k].wide(), -b.map_or(0.0, |b| b[k].wide()), shift];
    if taxicab {
        return formula(out, &high, &|d| g * if d == 0.0 { 0.0 } else { d.signum() });
    }
    let len = a.len();
    let carried = match b {
        Some(b) => {
            let part = distance_part(a, b, true, shift);
            let loose = part.loose * (1.0 + 2f64.powi(-50));
            Carried {
                slack: part.carried.slack + loose,
                ..part.carried
            }
        }
        None => I::carried_dot(a, a),
    };
    // What a square's error, or a cross term, rounded among the subnormals
    // may leave out.
    let allowance = 4.0 * len as f64 * f64::from_bits(1);
    let range = f64::from_bits((1023 - 800) << 52)..=f64::from_bits((1023 + 800) << 52);
    // Where the squares' sum is not far inside the range, the differences
    // themselves say what it is: NaN or infinite, zero, or far out.
    let direct = range.contains(&(carried.sum + carried.error));
    let mut largest = 0f64;
    if !direct {
        let (mut nan, mut finite) = (false, shift.is_finite());
        for k in 0..len {
            let d = high(k).abs();
            largest = if d > largest { d } else { largest };
            nan |= d.is_nan();
            finite &= a[k].wide().is_finite() && b.is_none_or(|b| b[k].wide().is_finite());
        }
        if !finite {
            // A NaN makes the norm NaN, and otherwise an infinity infinite.
            let norm = if nan { f64::NAN } else { f64::INFINITY };
            return formula(out, &high, &|d| g * d / norm);
        }
        if largest == 0.0 {
            return formula(out, &high, &|_| 0.0);
        }
    }
    if g == 0.0 || !g.is_finite() {
        return formula(out, &high, &|d| g * if d == 0.0 { d } else { d.signum() });
    }
    if largest == f64::INFINITY {
        // Finite operands whose difference is past float64's range.
        return exact_slopes(out, &parts, g);
    }
    // The magnitudes are taken times `first · second`, two powers of two:
    // one where the squares' sum is far inside the range, and otherwise
    // what brings the largest into `[1, 2)`.
    let (carried, first, second) = if direct {
        let slack = carried.slack + allowance;
        (Carried { slack, ..carried }, 1.0, 1.0)
    } else {
        let exponent = binary_exponent(largest);
        let power = |exponent: i32| f64::from_bits(((exponent + 1023) as u64) << 52);
        let (first, second) = (power(-exponent / 2), power(-exponent - (-exponent / 2)));
        let mut carried = Carried {
            slack: allowance,
            ..Carried::default()
        };
        for k in 0..len {
            let (u, w) = at(k);
            let (u, w) = (u * first * second, w * first * second);
            let square = u * u;
            let cross = 2.0 * u * w;
            let term = Carried {
                sum: square,
                error: product_error(u, u, square) + cross,
                slack: cross.abs() * 2f64.powi(-52) + w * w + f64::from_bits(4),
            };
            carried = carried.merge(term);
        }
        (carried, first, second)
    };
    let (norm, rest, bound, ordinary) = root_parts::<false>(carried);
    // `|g| / (norm + rest)` as a pair, within `12u²` of itself: the
    // quotient's remainder is exact, and what the pair leaves out is the
    // square of terms each under `u`, and three roundings.
    let magnitude = g.abs();
    let inverse = magnitude / norm;
    let product = norm * inverse;
    let remainder = -((product - magnitude) + product_error(norm, inverse, product));
    let tail = (remainder - rest * inverse) / norm;
    if !(ordinary && (SMALL..=1.0 / SMALL).contains(&inverse)) {
        return exact_slopes(out, &parts, g);
    }
    // The norm's bound, and room for the inverse's pair, the difference's
    // and the quotient's own roundings, some `2^-101` of it.
    let relative =
        (bound / norm * (1.0 + 2f64.powi(-40)) + 2f64.powi(-100)) * (1.0 + 2f64.powi(-40));
    // For float32, `|g| / N` plainly in float64: within the norm's bound and
    // two roundings of itself, and each slope a rounding more, with the
    // difference's own -- some `2^-50` of it, thirty bits finer than a
    // float32 place.
    let plain = magnitude / (norm + rest);
    let loose = (bound / norm + 2f64.powi(-50)) * (1.0 + 2f64.powi(-40));
    // Each slope settled without a branch, and whether it was.
    let slope = |k: usize| -> (T, bool) {
        let (d, low) = at(k);
        let u = d.abs() * first * second;
        let sign = if (d < 0.0) != (g < 0.0) { -1.0 } else { 1.0 };
        let (rounded, clear, head) = if T::PLAIN {
            let value = u * plain;
            let bound = value * loose + f64::from_bits(2);
            let (rounded, clear) = T::settle_lanes(sign * value, 0.0, bound);
            (rounded, clear, value)
        } else {
            let w = low.abs() * first * second;
            let w = if (low < 0.0) == (d < 0.0) { w } else { -w };
            let head = u * inverse;
            let low = product_error(u, inverse, head) + u * tail + w * inverse;
            let quotient = head + low;
            let residue = low - (quotient - head);
            let bound = quotient * relative + f64::from_bits(2);
            let (rounded, clear) = T::settle_lanes(sign * quotient, sign * residue, bound);
            (rounded, clear, head)
        };
        // A zero over the norm is that zero, its sign kept.
        let zero = d == 0.0;
        let rounded = if zero { T::narrow(g * d) } else { rounded };
        (rounded, zero | (clear & (head >= SMALL) & (u >= SCALED)))
    };
    let total = OnceLock::new();
    let fill = |start: usize, slots: &mut [T]| {
        let mut open = false;
        for (j, slot) in slots.iter_mut().enumerate() {
            let (rounded, settled) = slope(start + j);
            *slot = rounded;
            open |= !settled;
        }
        if open {
            for (j, slot) in slots.iter_mut().enumerate() {
                if !slope(start + j).1 {
                    let total = total.get_or_init(|| squares_total(len, &parts));
                    let negative = at(start + j).0 < 0.0;
                    *slot = exact_slope(parts(start + j), negative, g, total);
                }
            }
        }
    };
    if len >= PAR_THRESHOLD {
        par_out_chunks(out, 1 << 14, &fill);
    } else {
        fill(0, out);
    }
}

/// Each of `out` as `formula` takes the high part of difference `k`, the
/// slopes where pairs have nothing to settle.
#[inline(never)]
fn formula<T: Output>(out: &mut [T], high: &dyn Fn(usize) -> f64, formula: &dyn Fn(f64) -> f64) {
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = T::narrow(formula(high(k)));
    }
}

/// The exact sum of the squares of `len` differences, each the exact sum of
/// the finite floats `parts(k)`.
#[cold]
#[inline(never)]
fn squares_total(len: usize, parts: &dyn Fn(usize) -> [f64; 3]) -> Total {
    let products = (0..len).flat_map(|k| {
        let [x, y, z] = parts(k);
        [
            (x, x),
            (y, y),
            (z, z),
            (x, y),
            (x, y),
            (x, z),
            (x, z),
            (y, z),
            (y, z),
        ]
    });
    Total::of_products(products).expect("finite operands")
}

/// The slope at a difference of the exact `parts`, negative where
/// `negative`, at `g`, finite and not zero, in whole numbers: the root of
/// `(g d)²` over `total`, the exact sum of the squares, signed as `g d`.
#[cold]
#[inline(never)]
fn exact_slope<T: Output>(parts: [f64; 3], negative: bool, g: f64, total: &Total) -> T {
    let mut square = Vec::with_capacity(9);
    for x in parts {
        for y in parts {
            square.push([g, g, x, y]);
        }
    }
    let magnitude: T = Total::of_quads(&square).quotient_root(total.clone());
    if negative != (g < 0.0) {
        T::narrow(-magnitude.widen())
    } else {
        magnitude
    }
}

/// [`norm_slopes`] of a row of finite differences, each the exact sum of
/// `parts(k)`, not all zero, whose norm, or `|g|` over it, lies too far out
/// for pairs: each slope in whole numbers.
#[cold]
#[inline(never)]
fn exact_slopes<T: Output>(out: &mut [T], parts: &dyn Fn(usize) -> [f64; 3], g: f64) {
    let total = squares_total(out.len(), parts);
    for (k, slot) in out.iter_mut().enumerate() {
        let [x, y, z] = parts(k);
        let d = difference(x, -y, z).0;
        *slot = if d == 0.0 {
            T::narrow(g * d)
        } else {
            exact_slope([x, y, z], d < 0.0, g, &total)
        };
    }
}
