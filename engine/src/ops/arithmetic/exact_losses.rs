// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! A loss's terms, each rounded once, or their total over a divisor: carried
//! in floats with a bound, and in whole numbers where that does not settle
//! the value.

use super::carried::{divided, rounded};
use super::nearest::{Quotient, rounding};
use super::{Carried, Output};
use std::mem::MaybeUninit;
use std::ops::Range;

/// The most terms [`settled_losses`] takes in one run.
pub(super) const RUN: usize = 64;

/// A term of a loss as [`settled_losses`] takes it.
#[derive(Clone, Copy)]
pub(super) enum Term {
    /// Carried with its bound.
    Carried(Carried),
    /// Outright: zero, NaN or an infinity.
    Outright(f64),
    /// Left to the whole numbers, a part lying past what a product splits.
    Exact,
}

/// What hands [`settled_losses`] the terms of a run.
pub(super) type Terms<'a> = dyn Fn(Range<usize>, bool, &mut [Term]) + Sync + 'a;

/// What gives [`settled_losses`] the total of a run of terms over a divisor
/// in whole numbers, rounded by the [`Quotient`] it is handed.
pub(super) type Whole<'a> = dyn Fn(Range<usize>, f64, Quotient) -> f64 + Sync + 'a;

/// A loss of `len` terms: each term, or with a divisor their total over it,
/// the value of `T` nearest it wherever 65 limbs settle which that is, as
/// they have for every input tried; a total over a divisor of zero, which
/// has no terms, is NaN.
///
/// `terms(run, plain, out)` gives the terms of a run, at most [`RUN`] of
/// them, into `out` as [`Term`]s, from plain float64 where `plain`, which
/// float32 tries first, and otherwise from pairs of floats;
/// a sum adds the carried terms and settles their total over the divisor,
/// and an infinity or NaN among the terms is the total's. Where the bound
/// does not settle the value, or a term is left to the whole numbers,
/// `exact(run, divisor, quotient)` gives the total of a run of terms over a
/// divisor in whole numbers, rounded by `quotient`.
pub(super) fn settled_losses<T: Output>(
    len: usize,
    terms: &Terms<'_>,
    exact: &Whole<'_>,
    divisor: Option<f64>,
) -> Vec<T> {
    let quotient = rounding::<T>();
    let Some(divisor) = divisor else {
        let fill = |out: &mut [MaybeUninit<T>]| {
            crate::ops::map::par_out_chunks(out, 1 << 12, &|start, part| {
                let mut taken = [Term::Exact; RUN];
                for (k, cells) in part.chunks_mut(RUN).enumerate() {
                    let from = start + k * RUN;
                    let taken = &mut taken[..cells.len()];
                    terms(from..from + cells.len(), T::PLAIN, taken);
                    for (j, (cell, &term)) in cells.iter_mut().zip(taken.iter()).enumerate() {
                        let value = match term {
                            Term::Outright(value) => Some(T::narrow(value)),
                            Term::Carried(total) => rounded::<T>(total),
                            Term::Exact => None,
                        };
                        cell.write(value.unwrap_or_else(|| unsettled(from + j, terms, exact)));
                    }
                }
            });
        };
        // SAFETY: the chunks cover the output, and each element is written.
        return unsafe { crate::ops::map::build_vec(len, fill) };
    };
    if divisor == 0.0 {
        return vec![T::narrow(f64::NAN)];
    }
    const PER_TASK: usize = 1 << 12;
    // Each block's total, what its terms are outright, and whether one is
    // left to the whole numbers.
    type Part = (Carried, f64, bool);
    let gather = |plain: bool| {
        let mut parts: Vec<Part> = vec![Default::default(); len.div_ceil(PER_TASK)];
        crate::ops::map::par_out_chunks(&mut parts, 1, &|chunk, cell| {
            let (mut total, mut outright, mut exact) = Part::default();
            let mut taken = [Term::Exact; RUN];
            let end = ((chunk + 1) * PER_TASK).min(len);
            for from in (chunk * PER_TASK..end).step_by(RUN) {
                let taken = &mut taken[..(end - from).min(RUN)];
                terms(from..from + taken.len(), plain, taken);
                for &term in taken.iter() {
                    match term {
                        Term::Carried(part) => total = total.merge(part),
                        Term::Outright(value) => outright += value,
                        Term::Exact => exact = true,
                    }
                }
            }
            cell[0] = (total, outright, exact);
        });
        parts
            .into_iter()
            .fold(Part::default(), |(total, outright, exact), part| {
                (total.merge(part.0), outright + part.1, exact | part.2)
            })
    };
    let tiers: &[bool] = if T::PLAIN { &[true, false] } else { &[false] };
    for &plain in tiers {
        let (total, outright, exact) = gather(plain);
        if outright != 0.0 {
            // An infinity or NaN, over the divisor.
            return vec![T::narrow(outright / divisor)];
        }
        if exact {
            break;
        }
        if (total.sum, total.error, total.slack) == (0.0, 0.0, 0.0) {
            // Every term zero.
            return vec![T::narrow(0.0)];
        }
        let settled = divided::<false>(total, (divisor, 1.0 / divisor)).and_then(rounded::<T>);
        if let Some(value) = settled {
            return vec![value];
        }
    }
    vec![T::narrow(exact(0..len, divisor, quotient))]
}

/// A term [`settled_losses`] did not settle at first: from pairs of floats
/// for float32, which tried plain float64 first, and otherwise in whole
/// numbers.
#[cold]
#[inline(never)]
fn unsettled<T: Output>(i: usize, terms: &Terms<'_>, exact: &Whole<'_>) -> T {
    let mut term = [Term::Exact];
    if T::PLAIN {
        terms(i..i + 1, false, &mut term);
    }
    if let Term::Carried(total) = term[0]
        && let Some(value) = rounded::<T>(total)
    {
        return value;
    }
    T::narrow(exact(i..i + 1, 1.0, rounding::<T>()))
}

/// [`settled_losses`]'s terms of a run taken one at a time, `term(i,
/// plain)` each.
#[inline(always)]
pub(super) fn one_by_one(
    term: impl Fn(usize, bool) -> Term + Sync,
) -> impl Fn(Range<usize>, bool, &mut [Term]) + Sync {
    move |run, plain, out| {
        for (i, slot) in run.zip(out.iter_mut()) {
            *slot = term(i, plain);
        }
    }
}

/// The operands of a run of terms: predictions, targets and the upstream
/// gradients, one for all or one a term.
pub(super) type Operands<'a, I> = (&'a [I], (&'a [I], Option<&'a [f64]>), &'a [I]);
