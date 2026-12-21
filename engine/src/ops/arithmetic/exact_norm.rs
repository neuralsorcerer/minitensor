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

use super::divergence::{Quotient, Root, root_rounding, rounding};
use super::wide::Wide;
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

/// `g x / hypot(x, y)`, `hypot`'s slope in `x` times `g`: the 2-norm's slope
/// of the pair `(x, y)` as [`norm_slopes`] takes it, the value of `T`
/// nearest it, and a zero at the origin.
pub(crate) fn hypot_slope<I: Element, T: Output>(x: I, y: I, g: f64) -> T {
    if let Some((value, rest, bound)) = hypot_pair(x.wide(), y.wide(), g)
        && let Some(slope) = T::settle(value, rest, bound)
    {
        return slope;
    }
    let mut out = [T::narrow(0.0), T::narrow(0.0)];
    norm_slopes((&[x, y], None), 0.0, g, false, &mut out);
    let [slope, _] = out;
    slope
}

/// [`hypot_slope`] as a pair and the bound that settles it, for operands
/// and a gradient far inside the range and `x` not zero: the sum of the
/// squares split exactly, its root a pair from one correction by the
/// residual, `g x` exactly over it -- within some 2^-98 of itself, and
/// 2^-92 allowed. `None` elsewhere.
pub(super) fn hypot_pair(x: f64, y: f64, g: f64) -> Option<(f64, f64, f64)> {
    use crate::ops::arithmetic::extended::{Pair, error_of};
    let inside = |v: f64| (2f64.powi(-480)..=2f64.powi(480)).contains(&v.abs());
    if !(inside(x) && (y == 0.0 || inside(y)) && inside(g)) {
        return None;
    }
    let square = |v: f64| {
        let p = v * v;
        Pair(p, error_of::<false>(v, v, p))
    };
    let sum = square(x).add(square(y));
    let root = sum.0.sqrt();
    let back = root * root;
    let residual = (sum.0 - back) - error_of::<false>(root, root, back) + sum.1;
    let (high, low) = two_sum(root, residual / (2.0 * root));
    let gx = g * x;
    let slope = Pair(gx, error_of::<false>(g, x, gx)).div::<false>(Pair(high, low));
    let (value, rest) = two_sum(slope.0, slope.1);
    let ordinary = value.abs() > 2f64.powi(-960) && value.abs() < 2f64.powi(960);
    ordinary.then_some((value, rest, value.abs() * 2f64.powi(-92)))
}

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
/// part zero only where it is, and of its sign -- for a finite `shift`, an
/// infinity of its sign where `a - b` is past float64's range or infinite,
/// and NaN where it is.
#[inline(always)]
pub(super) fn difference(a: f64, b: f64, shift: f64) -> (f64, f64) {
    let (high, low) = two_sum(a, -b);
    if shift == 0.0 {
        return (high, low);
    }
    // Where `high + shift` cancels it is exact and `low` is all that is
    // left beside it; where it does not, `low` is under `2^-52` of the sum,
    // and adding it to the sum's error rounds by under `2^-104` of it. An
    // infinite `high` leaves the errors NaN, and nothing to add.
    let (sum, error) = two_sum(high, shift);
    two_sum(sum, if high.is_finite() { error + low } else { 0.0 })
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
                    let root = root_rounding::<T>();
                    *slot = T::narrow(exact_slope(parts(start + j), negative, g, total, root));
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
pub(super) fn squares_total(len: usize, parts: &dyn Fn(usize) -> [f64; 3]) -> Total {
    let mut products = Vec::with_capacity(9 * len);
    for k in 0..len {
        let [x, y, z] = parts(k);
        products.extend([
            (x, x),
            (y, y),
            (z, z),
            (x, y),
            (x, y),
            (x, z),
            (x, z),
            (y, z),
            (y, z),
        ]);
    }
    Total::of_products(products.iter().copied()).expect("finite operands")
}

/// The slope at a difference of the exact `parts`, negative where
/// `negative`, at `g`, finite and not zero, in whole numbers: the root of
/// `(g d)²` over `total`, the exact sum of the squares, signed as `g d`.
#[cold]
#[inline(never)]
fn exact_slope(parts: [f64; 3], negative: bool, g: f64, total: &Total, root: Root) -> f64 {
    let mut square = Vec::with_capacity(9);
    for x in parts {
        for y in parts {
            square.push([g, g, x, y]);
        }
    }
    let magnitude = root(Total::of_quads(&square), total.clone());
    if negative != (g < 0.0) {
        -magnitude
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
            T::narrow(exact_slope(
                [x, y, z],
                d < 0.0,
                g,
                &total,
                root_rounding::<T>(),
            ))
        };
    }
}

/// How the cross slopes round to the dtype asked for: each value the one
/// nearest, held as a float64, which holds it exactly, so that the kernel is
/// built once rather than once a dtype.
#[derive(Clone, Copy)]
pub(crate) struct Nearest {
    /// Whether the dtype is float32.
    pub(super) plain: bool,
    /// The value nearest every number within a bound of a pair; see
    /// `Output::settle`.
    pub(super) settle: fn(f64, f64, f64) -> Option<f64>,
    /// The value nearest an exact total over a whole number.
    pub(super) exact: fn(Total, u64) -> f64,
    /// The value nearest a float64.
    pub(super) narrow: fn(f64) -> f64,
    /// The value nearest a quotient of two exact totals.
    pub(super) quotient: Quotient,
}

impl Nearest {
    pub(crate) fn of<T: Output>() -> Self {
        Self {
            plain: T::PLAIN,
            settle: |value, rest, bound| T::settle(value, rest, bound).map(T::widen),
            exact: |total, count| match count {
                1 => total.rounded::<T>().widen(),
                _ => total.divided::<T>(count).widen(),
            },
            narrow: |value| T::narrow(value).widen(),
            quotient: rounding::<T>(),
        }
    }
}

/// The value nearest a carried total over a whole number `count`, when its
/// bound says which it is.
pub(super) fn settled(total: Carried, count: u64, nearest: Nearest) -> Option<f64> {
    let nothing = total.sum == 0.0 && total.error == 0.0 && total.slack == 0.0;
    if count == 1 || nothing {
        let (value, rest) = two_sum(total.sum, total.error);
        return (nearest.settle)(value, rest, total.slack);
    }
    let (value, rest, bound, ordinary) = total.quotient_parts::<false>(count as f64);
    if ordinary {
        (nearest.settle)(value, rest, bound)
    } else {
        None
    }
}

/// The exact sign of `x - y + shift`, a float: one, minus one or zero, and
/// NaN where the difference is.
pub(super) fn sign_of(x: f64, y: f64, shift: f64) -> f64 {
    let d = difference(x, y, shift).0;
    if d == 0.0 { 0.0 } else { d.signum() }
}

/// [`cross_slopes`] of each row of `a`, laid out `[batch, n, width]`,
/// against the rows of `b`, `[batch, m, width]`, at `grad`,
/// `[batch, n, m]`, each rounded as `nearest` says: whole rows of `a` to a
/// task.
pub(crate) fn cross_norm_slopes(
    (a, b): (&[f64], &[f64]),
    grad: &[f64],
    (n, m, width): (usize, usize, usize),
    taxicab: bool,
    nearest: Nearest,
) -> Vec<f64> {
    let mut out = vec![0.0; a.len()];
    if width == 0 || n == 0 {
        return out;
    }
    let rows = (16_384 / (width * m).max(1)).max(1);
    par_out_chunks(&mut out, rows * width, &|start, block| {
        for (j, slots) in block.chunks_mut(width).enumerate() {
            let row = start / width + j;
            let others: Vec<Other> = (b[row / n * m * width..][..m * width].chunks(width))
                .zip(&grad[row * m..][..m])
                .map(|(row, &g)| Other { row, shift: 0.0, g })
                .collect();
            let x = &a[row * width..][..width];
            cross_slopes(x, &others, 1, taxicab, nearest, slots);
        }
    });
    out
}

/// One of the rows a row's slopes sum over: the row, the shift its
/// differences from the first take, `x - row + shift`, and the incoming
/// gradient of their distance.
#[derive(Clone, Copy)]
pub(super) struct Other<'a> {
    pub(super) row: &'a [f64],
    pub(super) shift: f64,
    pub(super) g: f64,
}

/// `g / (count N)` for the 2-distance `N` between two rows, or what keeps it
/// from being a pair.
#[derive(Clone, Copy)]
enum Factor {
    /// A pair `high + low`, and a bound on it relative to it.
    Pair(f64, f64, f64),
    /// The rows coincide, or `g` is zero: nothing to add.
    Nothing,
    /// The norm, or `g` over it, too far out for pairs.
    Far,
    /// An operand or `g` not finite: the formula's terms, against this
    /// norm -- each zero, an infinity or NaN.
    Formula(f64),
}

/// The [`Factor`] of row `x` and `other` over `count`, from their exact
/// differences' squares carried as the distance carries them, rooted as
/// [`root_parts`] roots them.
fn factor(x: &[f64], other: &Other, count: u64) -> Factor {
    let Other { row: y, shift, g } = *other;
    let part = distance_part(x, y, true, shift);
    let loose = part.loose * (1.0 + 2f64.powi(-50));
    let carried = Carried {
        slack: part.carried.slack + loose + 4.0 * x.len() as f64 * f64::from_bits(1),
        ..part.carried
    };
    let total = carried.sum + carried.error;
    let coincide = || {
        x.iter()
            .zip(y)
            .all(|(&p, &q)| difference(p, q, shift).0 == 0.0)
    };
    let finite = x.iter().chain(y).all(|p| p.is_finite());
    if !g.is_finite() || !finite {
        // The norm the formula takes: NaN or infinite where an operand is.
        let norm = if finite && coincide() {
            0.0
        } else {
            let squares = x.iter().zip(y).map(|(&p, &q)| (p - q + shift).powi(2));
            squares.sum::<f64>().sqrt()
        };
        return Factor::Formula(norm);
    }
    if g == 0.0 || (total == 0.0 && coincide()) {
        return Factor::Nothing;
    }
    let range = f64::from_bits((1023 - 800) << 52)..=f64::from_bits((1023 + 800) << 52);
    if !(part.finite && range.contains(&total)) {
        return Factor::Far;
    }
    let (norm, rest, bound, ordinary) = root_parts::<false>(carried);
    // `count N` as a pair, `count` a whole number that float64 holds.
    let count = count as f64;
    let scaled = norm * count;
    let scaled_rest = product_error(norm, count, scaled) + rest * count;
    let magnitude = g.abs();
    let inverse = magnitude / scaled;
    let product = scaled * inverse;
    let remainder = -((product - magnitude) + product_error(scaled, inverse, product));
    let tail = (remainder - scaled_rest * inverse) / scaled;
    if !(ordinary && (SMALL..=1.0 / SMALL).contains(&inverse)) {
        return Factor::Far;
    }
    let relative =
        (bound / norm * (1.0 + 2f64.powi(-40)) + 2f64.powi(-100)) * (1.0 + 2f64.powi(-40));
    let sign = if g < 0.0 { -1.0 } else { 1.0 };
    Factor::Pair(sign * inverse, sign * tail, relative)
}

/// Each `Σ_j g_j d_jk / N_j` over `count` for a row `x` and the rows `y_j`
/// of `others`, each as long, `d_j = x - y_j + shift_j` exactly and `N_j`
/// its 2-norm -- with `taxicab` each `Σ_j g_j sign(d_jk)` over `count` --
/// into `out`, each the value nearest it.
///
/// Each `g_j / (count N_j)` is a pair, each term its product with the exact
/// difference, and their sum carried and settled by its bound; where that
/// cannot say, or a norm is too far out for pairs, the sum is taken by
/// [`Roots`] in whole numbers. A term where the rows coincide is nothing,
/// the norm's corner taken flat, and a total that cancels exactly is `+0`.
/// Where an operand or `g` is not finite, its terms are the formula's, each
/// zero, an infinity or NaN; an entry where one is not zero is their sum,
/// and the others' exact sum otherwise.
pub(super) fn cross_slopes(
    x: &[f64],
    others: &[Other],
    count: u64,
    taxicab: bool,
    nearest: Nearest,
    out: &mut [f64],
) {
    if taxicab {
        let mut terms = vec![0.0; others.len()];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut total = Carried::default();
            for (term, other) in terms.iter_mut().zip(others) {
                *term = other.g * sign_of(x[k], other.row[k], other.shift);
                let sum = *term;
                total = total.merge_tracked(Carried {
                    sum,
                    ..Carried::default()
                });
            }
            *slot = settled(total, count, nearest).unwrap_or_else(|| {
                Total::of_wide(terms.iter().copied())
                    .map_or_else(nearest.narrow, |total| (nearest.exact)(total, count))
            });
        }
        return;
    }
    let factors: Vec<Factor> = others.iter().map(|other| factor(x, other, count)).collect();
    let formula = factors.iter().any(|f| matches!(f, Factor::Formula(_)));
    let far = factors.iter().any(|f| matches!(f, Factor::Far));
    let mut roots = None;
    for (k, slot) in out.iter_mut().enumerate() {
        if formula {
            let special: f64 = (factors.iter().zip(others))
                .map(|(f, other)| match *f {
                    Factor::Formula(norm) if norm != 0.0 => {
                        other.g * (x[k] - other.row[k] + other.shift) / norm
                    }
                    _ => 0.0,
                })
                .sum();
            // NaN, or an infinity, is the entry's whatever the rest.
            if special != 0.0 {
                *slot = (nearest.narrow)(special);
                continue;
            }
        }
        let mut total = Carried::default();
        for (f, other) in factors.iter().zip(others) {
            let Factor::Pair(high, low, relative) = *f else {
                continue;
            };
            let (d, rest) = difference(x[k], other.row[k], other.shift);
            if d == 0.0 {
                continue;
            }
            let head = d * high;
            let error = product_error(d, high, head) + d * low + rest * high;
            total = total.merge(Carried {
                sum: head,
                error,
                slack: head.abs() * relative + f64::from_bits(2),
            });
        }
        let (value, rest) = two_sum(total.sum, total.error);
        let settled = if far {
            None
        } else {
            (nearest.settle)(value, rest, total.slack)
        };
        *slot = settled.unwrap_or_else(|| {
            let roots = roots.get_or_insert_with(|| Roots::new(x, others, &factors));
            roots.slope(x, others, k, count, nearest)
        });
    }
}

/// The limbs the last resorts take a value to, level by level.
pub(super) const LIMBS: [usize; 6] = [3, 5, 9, 17, 33, 65];

/// What [`cross_slopes`] falls back on for one row: the exact sums of the
/// squares of its differences from each of the others whose terms are
/// pairs or too far out for them, and their inverse roots, to as many limbs
/// as each level has asked for.
struct Roots {
    squares: Vec<Option<Total>>,
    levels: Vec<Vec<Wide>>,
}

impl Roots {
    #[cold]
    #[inline(never)]
    fn new(x: &[f64], others: &[Other], factors: &[Factor]) -> Self {
        let squares = (others.iter().zip(factors))
            .map(|(other, f)| {
                matches!(f, Factor::Pair(..) | Factor::Far)
                    .then(|| squares_total(x.len(), &|k| [x[k], -other.row[k], other.shift]))
            })
            .collect();
        Self {
            squares,
            levels: Vec::new(),
        }
    }

    /// Entry `k`'s sum `Σ_j g_j d_jk / N_j` over `count` at more limbs until
    /// both ends of what a level leaves round alike: each term the exact
    /// `g_j d_jk` times the inverse root, within a relative `2^-(64 l - 6)`
    /// of itself, the positive and the negative ones added apart. Past the
    /// last level, which only an exact halfway point or zero needs, the
    /// value nearest the middle of the two ends, a tie going to the even
    /// value, and `+0` between zeros.
    #[cold]
    #[inline(never)]
    fn slope(
        &mut self,
        x: &[f64],
        others: &[Other],
        k: usize,
        count: u64,
        nearest: Nearest,
    ) -> f64 {
        let terms = i64::from(usize::BITS - others.len().leading_zeros());
        // Each exact difference's sign and magnitude, none where it is zero.
        let differences: Vec<_> = (others.iter().zip(&self.squares))
            .map(|(other, square)| {
                square.as_ref()?;
                let total = Total::of_wide([x[k], -other.row[k], other.shift]);
                let (negative, limbs, least) = total.expect("finite parts").difference();
                limbs
                    .iter()
                    .any(|&limb| limb != 0)
                    .then_some((negative, limbs, least))
            })
            .collect();
        let (mut low, mut high) = (0.0, 0.0);
        for (level, &l) in LIMBS.iter().enumerate() {
            if self.levels.len() == level {
                let roots = self.squares.iter().map(|square| match square {
                    Some(square) => inverse_root(square, l),
                    None => Wide::of(0.0),
                });
                self.levels.push(roots.collect());
            }
            let (mut up, mut down) = (Wide::of(0.0), Wide::of(0.0));
            for (j, (other, difference)) in others.iter().zip(&differences).enumerate() {
                let Some((negative, limbs, least)) = difference else {
                    continue;
                };
                let magnitude = Wide::cut(limbs.clone(), i64::from(*least), l + 1);
                let term = (Wide::of(other.g.abs()).times(&magnitude, l + 1))
                    .times(&self.levels[level][j], l + 1);
                if (other.g < 0.0) != *negative {
                    down = down.plus(&term, false, l + 1);
                } else {
                    up = up.plus(&term, false, l + 1);
                }
            }
            if count > 1 {
                (up, down) = (up.over(count, l + 1), down.over(count, l + 1));
            }
            // What the sums' and their terms' cuts may leave out.
            let reach = 64 * (l as i64 - 1) - 8 - terms;
            [low, high] = [-1.0, 1.0].map(|side| {
                let parts: Vec<_> = (up.parts(1.0, 0))
                    .chain(down.parts(-1.0, 0))
                    .chain(up.parts(side, -reach))
                    .chain(down.parts(side, -reach))
                    .map(|(part, power)| ([part, 1.0, 1.0, 1.0], power))
                    .collect();
                (nearest.exact)(Total::of_scaled(&parts), 1)
            });
            if low.to_bits() == high.to_bits() {
                return low;
            }
        }
        if low == 0.0 && high == 0.0 {
            return 0.0;
        }
        // The two values either side of a halfway point: the even one.
        even(low, high, nearest.plain)
    }
}

/// Of two neighbouring values of the dtype, the one whose last bit is zero.
pub(super) fn even(low: f64, high: f64, plain: bool) -> f64 {
    let last = if plain {
        (low as f32).to_bits() & 1
    } else {
        (low.to_bits() & 1) as u32
    };
    if last == 0 { low } else { high }
}

/// `1 / sqrt(square)` for a positive exact `square`, to `l` limbs within a
/// relative `2^-(64 l - 3)` of itself: Newton's steps `y (3 - s y²) / 2`
/// from float64's root, each doubling the bits it holds, every product cut
/// to `l + 1` limbs.
pub(super) fn inverse_root(square: &Total, l: usize) -> Wide {
    let (_, limbs, least) = square.clone().difference();
    let s = Wide::cut(limbs, i64::from(least), l + 1);
    // `s` over an even power of two lies in `[1, 4)`.
    let top = s.top() - 1;
    let shift = top - top.rem_euclid(2);
    let lead: f64 = (s.parts(1.0, -shift))
        .filter(|&(_, place)| place > -80)
        .map(|(part, place)| part * 2f64.powi(place))
        .sum();
    let mut y = Wide::of(1.0 / lead.sqrt());
    y.e -= shift / 2;
    let steps = (64.0 * l as f64 / 50.0).log2().ceil() as usize + 1;
    for _ in 0..steps {
        let t = s.times(&y.times(&y, l + 1), l + 1);
        let u = Wide::of(3.0).plus(&t, true, l + 1);
        y = y.times(&u, l + 1);
        y.e -= 1;
    }
    y
}
