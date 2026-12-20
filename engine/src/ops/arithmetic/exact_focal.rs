// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Focal loss and its slopes, rounded once.
//!
//! A row's loss is `α Σ_c t_c (1 - p_c)^γ (-log p_c)`, `p` the softmax of
//! its logits and `t` its targets. With `d_c = z_c - m` the exact
//! differences from its largest logit, `e_c = e^d_c`, `R` the sum of the
//! `e` but the first of the largest and `S = 1 + R`, each class has
//! `-log p_c = log1p(R) - d_c`, `1 - p_c = R_c / S` for `R_c = S - e_c` the
//! others' sum, and `(1 - p_c)^γ = e^(-γ L_c)` for `L_c = log1p(e_c / R_c)`,
//! or for a whole `γ` up to 64 `1 - p_c` times itself: none of them a
//! difference that cancels, where `1 - exp(log_softmax(z))` was all rounding
//! in a confident row. The loss's slope in a target is
//! `α A_c` for `A_c = (1 - p_c)^γ (-log p_c)`, and in a logit
//! `α (p_j Σ_{c≠j} t_c B_c - t_j B_j (1 - p_j))` for
//! `B_c = (1 - p_c)^γ (1 + γ p_c (-log p_c) / (1 - p_c))`, whose two parts
//! have one sign for targets of one sign: the largest `t_c B_c`'s others'
//! sum taken as itself, and each other class's as the whole less its own.
//!
//! Each value is taken first from pairs of floats -- for float32 from plain
//! float64 before them, whose 29 bits past float32's settle nearly all of
//! its values -- each quantity within a bound relative to itself, and
//! settled where the bound says which value of the output's dtype lies
//! nearest. A class without a target has the slope `α g U p_j`, `U` the sum
//! of the `t_c B_c`, and takes it as its exponential times one factor of the
//! row's, `α g U / (S n)` for `n` the divisor. Where the bound does not
//! settle a value, or a row lies where pairs do not hold its quantities,
//! each is held between two numbers of 64 bit limbs that bound it, at more
//! limbs until both ends round alike. There
//! the classes of one difference share their quantities and their targets
//! are summed exactly first, so that targets that cancel on them cancel
//! exactly; and in a row whose logits with any share are all equal, `k` of
//! them, `p = 1 / k` and a logit's slope is `α (B (T - k t_j) + T_0) / k`,
//! `T` the targets' sum on those logits and `T_0` on the rest, whole numbers
//! but for `B`, so that its exact zeros come out as such.

use super::divergence::{Quotient, fold};
use super::entropy::{BEYOND, FAR, LIMBS, Rounding, Wides, chained, pair_rest, scan};
use super::regression::in_range;
use super::softmax::{halves, log1p_wide_any, sign};
use super::wide::{Wide, exp_neg, exp_wide, scaled_exp};
use super::{Carried, Total};
use crate::ops::activation::ShiftedExp;
use crate::ops::arithmetic::extended::{Pair, error_of, exp_pair, ln_1p_pair};

/// What [`focal_values`] gives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Focal {
    /// Each row's loss.
    Rows,
    /// The rows' losses summed.
    Total,
    /// The loss's slope in each logit.
    Logits,
    /// Its slope in each target.
    Targets,
}

/// Focal loss over `rows` rows of `classes` logits against targets of the
/// same shape, `alpha` and `gamma` its settings, times `up` -- one incoming
/// gradient for every row or each row's own -- and over `divisor`: each
/// row's loss, their sum, or the slopes in each logit or target, each the
/// value `rounding` gives nearest it, wherever 65 limbs settle which that
/// is, as they have for every input tried.
///
/// A row with a NaN logit has NaN values. A target that is not finite gives
/// the loss and the logits' slopes the values its infinity or NaN makes of
/// the exact ones, as does a target on a class with no share, whose
/// `-log p` is infinite; a class with no target adds nothing to the loss.
/// An incoming gradient of zero, or one that is not finite, gives the
/// product of the value at one, rounded to float64, with itself.
pub(crate) fn focal_values(
    (logits, targets): (Wides<'_>, Wides<'_>),
    (rows, classes): (usize, usize),
    (alpha, gamma): (f64, f64),
    up: &[f64],
    divisor: f64,
    want: Focal,
    rounding: &Rounding,
) -> Vec<f64> {
    let width = match want {
        Focal::Rows => 1,
        Focal::Total => 0,
        Focal::Logits | Focal::Targets => classes,
    };
    if want == Focal::Total && (rows == 0 || classes == 0) {
        // An empty sum, and for a mean of no rows nothing over nothing.
        return vec![if divisor == 0.0 { f64::NAN } else { 0.0 }];
    }
    if classes == 0 {
        return vec![0.0; rows * width];
    }
    let row = |r: usize| Row {
        z: logits.row(r, classes),
        t: targets.row(r, classes),
        n: classes,
        g: up[if up.len() == 1 { 0 } else { r }],
        alpha,
        gamma,
        divisor,
    };
    let per_task = (4096 / classes).max(1);
    if want == Focal::Total {
        return vec![total(rows, &row, per_task, rounding)];
    }
    let mut out = vec![0.0; rows * width];
    crate::ops::map::par_out_chunks(&mut out, per_task * width, &|start, part| {
        let mut s = Scratch::default();
        for (k, cells) in part.chunks_mut(width).enumerate() {
            row_values(&row(start / width + k), want, rounding, &mut s, cells);
        }
    });
    out
}

/// A row, and what its values are taken with: its `n` logits and targets,
/// its incoming gradient `g`, the loss's settings and the divisor.
#[derive(Clone, Copy)]
struct Row<'a> {
    z: Wides<'a>,
    t: Wides<'a>,
    n: usize,
    g: f64,
    alpha: f64,
    gamma: f64,
    divisor: f64,
}

/// What a row's values are formed in, kept from row to row.
#[derive(Default)]
struct Scratch {
    /// Its targets in float64, its largest logit, and each difference from
    /// it exactly, as [`scan`] gives them.
    t: Vec<f64>,
    m: f64,
    d: Vec<(f64, f64)>,
    /// Each exponential as a pair, and in plain float64 for float32's first
    /// pass, which `plain` says this is.
    e: Vec<Pair>,
    exps: Vec<f64>,
    plain: bool,
    /// Each class with a target: its `t_c B_c` and how far from it the exact
    /// one may lie.
    shares: Vec<(usize, Pair, f64)>,
    /// The classes whose slopes the pairs leave unsettled.
    pending: Vec<usize>,
}

/// What kind of row a row is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// One with a NaN logit.
    Nan,
    /// One whose `k` logits with any share are all equal, the first of them
    /// at `top`: none in a row of `-inf`, and the `+inf`s where its largest
    /// is one.
    Tied(usize, usize),
    /// One whose logits with any share differ, the first of the largest at
    /// `top`.
    Apart(usize),
}

/// A row's loss `Σ_c t_c A_c`, before `α`, its incoming gradient and the
/// divisor.
#[derive(Clone, Copy)]
enum Part {
    /// Carried with its bound.
    Carried(Carried),
    /// NaN or an infinity.
    Outright(f64),
    /// Left to the whole numbers.
    Exact,
}

/// Row `row` read into `s`, and its kind.
fn read(row: &Row<'_>, s: &mut Scratch) -> Kind {
    s.t.clear();
    s.t.extend((0..row.n).map(|c| row.t.at(c)));
    let (m, nan, top) = match row.z {
        Wides::Single(z) => scan(z, &mut s.d),
        Wides::Double(z) => scan(z, &mut s.d),
    };
    s.m = m;
    match top {
        _ if nan => Kind::Nan,
        None => Kind::Tied(0, 0),
        Some(top) => {
            let absent = |high: f64| high == f64::NEG_INFINITY;
            if s.d.iter().all(|&(high, _)| high == 0.0 || absent(high)) {
                Kind::Tied(s.d.iter().filter(|&&(high, _)| !absent(high)).count(), top)
            } else {
                Kind::Apart(top)
            }
        }
    }
}

/// One row's values into `out`: its loss, or a slope for each class.
fn row_values(row: &Row<'_>, want: Focal, rounding: &Rounding, s: &mut Scratch, out: &mut [f64]) {
    if !(row.g.is_finite() && row.g != 0.0) {
        // The values at one, rounded to float64, times the gradient.
        let one = Row { g: 1.0, ..*row };
        row_values(&one, want, &Rounding::of::<f64>(), s, out);
        for cell in out.iter_mut() {
            *cell = (rounding.narrow)(*cell * row.g);
        }
        return;
    }
    for &plain in tiers(row, rounding) {
        s.plain = plain;
        let part = tier(row, want, rounding, s, out);
        if want != Focal::Rows {
            if s.pending.is_empty() {
                return;
            }
            continue;
        }
        let settled = match part {
            Part::Outright(value) => {
                Some((rounding.narrow)(row.alpha * value * row.g / row.divisor))
            }
            Part::Carried(total) => settle(total, row, 1.0, rounding),
            Part::Exact => None,
        };
        if let Some(value) = settled {
            out[0] = value;
            return;
        }
    }
    exact_row(row, s, want, rounding, out);
}

/// The passes a row's values are tried in before the whole numbers: plain
/// float64 first for float32, and pairs.
fn tiers(row: &Row<'_>, rounding: &Rounding) -> &'static [bool] {
    match row.z {
        Wides::Single(_) if rounding.plain.is_some() => &[true, false],
        _ => &[false],
    }
}

/// [`pairs`] in the build the CPU allows, with fused multiply-adds where it
/// has them.
fn tier(row: &Row<'_>, want: Focal, rounding: &Rounding, s: &mut Scratch, out: &mut [f64]) -> Part {
    if !cfg!(target_arch = "x86_64") || super::fused() {
        // SAFETY: where `fma` the CPU has avx2 and fma, or the target a fused
        // multiply-add of its own.
        #[allow(unused_unsafe)]
        unsafe {
            pairs_fma(row, want, rounding, s, out)
        }
    } else {
        pairs::<false>(row, want, rounding, s, out)
    }
}

/// The rows' losses summed, times `α` and over the divisor: from pairs where
/// their bounds settle the sum, and otherwise in whole numbers, the rows the
/// pairs settled within their bound.
fn total<'a>(
    rows: usize,
    row: &(dyn Fn(usize) -> Row<'a> + Sync),
    per_task: usize,
    rounding: &Rounding,
) -> f64 {
    #[derive(Clone, Default)]
    struct Gathered {
        total: Carried,
        outright: Option<f64>,
        exact: Vec<usize>,
    }
    let gather = |plain: bool| {
        let mut parts = vec![Gathered::default(); rows.div_ceil(per_task)];
        crate::ops::map::par_out_chunks(&mut parts, 1, &|chunk, cell| {
            let mut s = Scratch {
                plain,
                ..Scratch::default()
            };
            let gathered = &mut cell[0];
            for r in chunk * per_task..((chunk + 1) * per_task).min(rows) {
                match tier(&row(r), Focal::Total, rounding, &mut s, &mut []) {
                    Part::Carried(part) => gathered.total = gathered.total.merge(part),
                    Part::Outright(value) => {
                        gathered.outright = Some(gathered.outright.unwrap_or(0.0) + value);
                    }
                    Part::Exact => gathered.exact.push(r),
                }
            }
        });
        let mut gathered = Gathered::default();
        for part in parts {
            gathered.total = gathered.total.merge(part.total);
            if let Some(value) = part.outright {
                gathered.outright = Some(gathered.outright.unwrap_or(0.0) + value);
            }
            gathered.exact.extend(part.exact);
        }
        gathered
    };
    // One incoming gradient for every row, as the loss's total takes.
    let first = row(0);
    let mut gathered = Gathered::default();
    for &plain in tiers(&first, rounding) {
        gathered = gather(plain);
        if let Some(value) = gathered.outright {
            return (rounding.narrow)(first.alpha * value * first.g / first.divisor);
        }
        if gathered.exact.is_empty()
            && let Some(value) = settle(gathered.total, &first, 1.0, rounding)
        {
            return value;
        }
    }
    let some: Vec<_> = gathered.exact.iter().map(|&r| row(r)).collect();
    exact_total(&first, &some, gathered.total, rounding).unwrap_or_else(|| {
        let all: Vec<_> = (0..rows).map(row).collect();
        let total = exact_total(&first, &all, Carried::default(), rounding);
        total.unwrap_or(f64::NAN)
    })
}

/// [`pairs`] compiled for fused multiply-adds.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn pairs_fma(
    row: &Row<'_>,
    want: Focal,
    rounding: &Rounding,
    s: &mut Scratch,
    out: &mut [f64],
) -> Part {
    pairs::<true>(row, want, rounding, s, out)
}

/// A row's values from pairs of floats: for its loss, `Σ_c t_c A_c` carried
/// with its bound; for its slopes, each one settled written to `out`, and the
/// rest left in `s.pending`.
#[inline(always)]
fn pairs<const FMA: bool>(
    row: &Row<'_>,
    want: Focal,
    rounding: &Rounding,
    s: &mut Scratch,
    out: &mut [f64],
) -> Part {
    s.pending.clear();
    let kind = read(row, s);
    match want {
        Focal::Rows | Focal::Total => return loss::<FMA>(row, kind, s),
        Focal::Targets => targets::<FMA>(row, kind, rounding, s, out),
        Focal::Logits => logits::<FMA>(row, kind, rounding, s, out),
    }
    Part::Exact
}

/// What every class of a row shares: the others' sum `R`, `S = 1 + R`,
/// `log S` and `1 / S`, and `ρ`, a bound on each class's quantities' steps
/// relative to them: `log1p` of a pair within 2^-94 of itself, its
/// exponential within 2^-98, its other operations within 2^-103, the
/// others' sum within `2^-98 + n 2^-104` of itself, and its terms past
/// `FAR`, below `2^-865` each, at most `n 2^-365` of a sum of at least
/// 2^-500. In plain float64, `plain`, each is a float, `ρ` is 2^-45 and
/// twice the others' sum's rounding, and the steps are within it in the same
/// way: each exponential, and `log1p`, `exp` and the reciprocal, within
/// 2^-46 of theirs, and every other operation's rounding below it.
#[derive(Clone, Copy)]
struct Context {
    rest: Pair,
    total: Pair,
    log: Pair,
    inverse: Pair,
    rho: f64,
    plain: bool,
}

/// A row's [`Context`], each exponential into `s.e`: None where the others'
/// sum is below 2^-500, where what lies past `FAR` may outweigh it. In
/// float32's plain pass, the exponentials from the vectorized one `softmax`
/// takes, each difference's trailing part put back to first order.
#[inline(always)]
fn context<const FMA: bool>(row: &Row<'_>, top: usize, s: &mut Scratch) -> Option<Context> {
    if let (true, Wides::Single(z)) = (s.plain, row.z) {
        let Scratch { d, e, exps, m, .. } = s;
        exps.clear();
        exps.resize(z.len(), 0.0);
        <f32 as ShiftedExp>::exp_shifted_into(z, *m as f32, exps);
        for (c, (value, &(high, low))) in exps.iter_mut().zip(d.iter()).enumerate() {
            *value = if high < FAR || c == top {
                0.0
            } else {
                *value * (1.0 + low)
            };
        }
        let (rest, relative) = chained(exps);
        if rest.is_nan() || rest < 2f64.powi(-500) {
            return None;
        }
        e.clear();
        e.extend(
            (exps.iter().zip(d.iter()))
                .map(|(&value, &d)| Pair(if d == (0.0, 0.0) { 1.0 } else { value }, 0.0)),
        );
        let total = 1.0 + rest;
        return Some(Context {
            rest: Pair(rest, 0.0),
            total: Pair(total, 0.0),
            log: Pair(rest.ln_1p(), 0.0),
            inverse: Pair(1.0 / total, 0.0),
            rho: 2f64.powi(-45) + 2.0 * relative,
            plain: true,
        });
    }
    let (rest, _) = pair_rest::<FMA>(&s.d, Some(top), &mut s.e, Pair(0.0, 0.0));
    if rest.0.is_nan() || rest.0 < 2f64.powi(-500) {
        return None;
    }
    for (e, &d) in s.e.iter_mut().zip(&s.d) {
        if d == (0.0, 0.0) {
            *e = Pair(1.0, 0.0);
        }
    }
    let total = rest.add(Pair(1.0, 0.0));
    Some(Context {
        rest,
        total,
        log: ln_1p_pair::<FMA>(rest),
        inverse: Pair(1.0, 0.0).div::<FMA>(total),
        rho: 2f64.powi(-93) + s.d.len() as f64 * 2f64.powi(-103),
        plain: false,
    })
}

/// A class's `A` and `B`, and a bound on both relative to them.
type Terms = (Pair, Pair, f64);

/// A class's [`Terms`] from its difference `d` and exponential `e`, one for
/// all the classes of the largest logit, kept in `tied`: None past `FAR`,
/// where a pair does not hold `e`, and where `γ L` passes 600, where it does
/// not hold `(1 - p)^γ`. `A`, the product of that and `-log p`, may fall
/// below float64's normals, where a pair does not hold it either, and is
/// taken only from 2^-900 up.
///
/// Each step adds at most `ρ` to the error of what it forms, relative to it,
/// beside its operands': `-log p` within `2ρ`, `R_c` within `5ρ`, its being
/// `S - e_c` with `e_c` at most a half of `S`, `x = e / R_c` within `7ρ`,
/// `L` within `8ρ` and `γ L` within `9ρ`, which `e^(-γ L)` takes within
/// `ρ + 9 γ L ρ`; `A` within `4ρ + 9 γ L ρ` and `B` within `14ρ + 9 γ L ρ`.
/// A whole `γ` up to 64 takes `(1 - p)^γ` as `1 - p`, `R_c` times `1 / S`
/// within `8ρ`, times itself by squaring, whose roundings come to at most
/// `γ` products' and so below `ρ` together: within `(8γ + 1)ρ`, and `A` and
/// `B` within `(8γ + 14)ρ`. Where `(1 - p)^γ` is below 2^-865 either way,
/// `γ L` is past 599.
#[inline(always)]
fn terms<const FMA: bool>(
    x: &Context,
    d: (f64, f64),
    e: Pair,
    gamma: f64,
    tied: &mut Option<Terms>,
) -> Option<Terms> {
    let top = d == (0.0, 0.0);
    if let (true, Some(known)) = (top, *tied) {
        return Some(known);
    }
    if d.0 < FAR {
        return None;
    }
    let log = if x.plain {
        Pair(x.log.0 - d.0 - d.1, 0.0)
    } else {
        x.log.add(Pair(-d.0, -d.1))
    };
    let whole = (gamma.fract() == 0.0 && gamma <= 64.0).then_some(gamma as u32);
    let value = if gamma == 0.0 {
        (log, Pair(1.0, 0.0), 16.0 * x.rho)
    } else if x.plain {
        // The same steps in plain float64, each within as many `ρ`.
        let others = if top { x.rest.0 } else { x.total.0 - e.0 };
        let ratio = e.0 / others;
        let (power, spread) = match whole {
            Some(k) => (
                power_of(others * x.inverse.0, k, |a, b| a * b, 1.0),
                8.0 * gamma,
            ),
            None => {
                let v = ratio.ln_1p() * gamma;
                if v.is_nan() || v > 600.0 {
                    return None;
                }
                ((-v).exp(), 10.0 * v)
            }
        };
        if power.is_nan() || power < 2f64.powi(-865) {
            return None;
        }
        let bent = ratio * log.0 * gamma + 1.0;
        (
            Pair(power * log.0, 0.0),
            Pair(power * bent, 0.0),
            (16.0 + spread) * x.rho,
        )
    } else {
        let others = if top { x.rest } else { x.total.add(e.neg()) };
        let ratio = e.div::<FMA>(others);
        let (power, spread) = match whole {
            Some(k) => {
                let q = others.mul::<FMA>(x.inverse);
                let product = |a: Pair, b: Pair| a.mul::<FMA>(b);
                (power_of(q, k, product, Pair(1.0, 0.0)), 8.0 * gamma)
            }
            None => {
                let v = ln_1p_pair::<FMA>(ratio).mul::<FMA>(Pair(gamma, 0.0));
                if v.0.is_nan() || v.0 > 600.0 {
                    return None;
                }
                (exp_pair::<FMA>(v.neg()), 10.0 * v.0)
            }
        };
        if power.0.is_nan() || power.0 < 2f64.powi(-865) {
            return None;
        }
        let bent = ratio
            .mul::<FMA>(log)
            .mul::<FMA>(Pair(gamma, 0.0))
            .add(Pair(1.0, 0.0));
        (
            power.mul::<FMA>(log),
            power.mul::<FMA>(bent),
            (16.0 + spread) * x.rho,
        )
    };
    if top {
        *tied = Some(value);
    }
    Some(value)
}

/// `base^k` for a whole `k` of at least one, by squaring, each product by
/// `product` and `one` the empty one.
#[inline(always)]
fn power_of<V: Copy>(mut base: V, mut k: u32, product: impl Fn(V, V) -> V, one: V) -> V {
    let mut out = one;
    loop {
        if k & 1 == 1 {
            out = product(out, base);
        }
        k >>= 1;
        if k == 0 {
            return out;
        }
        base = product(base, base);
    }
}

/// `total α g / (parts divisor)`, rounded once where its bound settles it:
/// `+0` times `g` for an exact zero.
fn settle(total: Carried, row: &Row<'_>, parts: f64, rounding: &Rounding) -> Option<f64> {
    if (total.sum, total.error, total.slack) == (0.0, 0.0, 0.0) {
        return Some(0.0 * row.g);
    }
    let total = total.times(row.alpha)?.times(row.g)?;
    let product = parts * row.divisor;
    let divisor = Carried {
        sum: product,
        error: error_of::<false>(parts, row.divisor, product),
        slack: 0.0,
    };
    (rounding.settled)(total, divisor, 0)
}

/// `α g Σ x / (parts divisor)` for floats `x`, exactly, rounded once: `+0`
/// times `g` where it is an exact zero.
fn whole(x: impl Iterator<Item = f64>, row: &Row<'_>, parts: f64, rounding: &Rounding) -> f64 {
    let terms: Vec<_> = x.map(|x| ([x, row.alpha, row.g, 1.0], 0)).collect();
    let numerator = Total::of_scaled(&terms);
    if numerator.positive == numerator.negative {
        return 0.0 * row.g;
    }
    let divisor = Total::of_scaled(&[([parts, row.divisor, 1.0, 1.0], 0)]);
    (rounding.quotient)(numerator, divisor)
}

/// A row's loss from pairs: see [`Part`].
#[inline(always)]
fn loss<const FMA: bool>(row: &Row<'_>, kind: Kind, s: &mut Scratch) -> Part {
    if kind == Kind::Nan {
        return Part::Outright(f64::NAN);
    }
    let absent = |high: f64| high == f64::NEG_INFINITY;
    if (s.t.iter().zip(&s.d)).any(|(&t, &(high, _))| t != 0.0 && (!t.is_finite() || absent(high))) {
        // `A` infinite on a class with no share, zero on the one class of a
        // row that has all of it, and finite elsewhere: the terms that are
        // not finite, whose sum the finite ones do not move.
        let lone = matches!(kind, Kind::Tied(1, _));
        let hat = |high: f64| match (absent(high), lone) {
            (true, _) => f64::INFINITY,
            (false, true) => 0.0,
            (false, false) => 1.0,
        };
        let classes = (s.t.iter().zip(&s.d)).filter(|&(&t, _)| t != 0.0);
        let value = classes.map(|(&t, &(high, _))| t * hat(high));
        return Part::Outright(value.filter(|v| !v.is_finite()).sum());
    }
    let top = match kind {
        // No class with a share, or every target on the one whose `A` is
        // zero.
        Kind::Tied(0 | 1, _) | Kind::Nan => return Part::Carried(Carried::default()),
        Kind::Tied(_, top) | Kind::Apart(top) => top,
    };
    let Some(x) = context::<FMA>(row, top, s) else {
        return Part::Exact;
    };
    let (mut total, mut tied) = (Carried::default(), None);
    for c in 0..s.t.len() {
        let t = s.t[c];
        if t == 0.0 {
            continue;
        }
        let Some((a, _, bound)) = terms::<FMA>(&x, s.d[c], s.e[c], row.gamma, &mut tied) else {
            return Part::Exact;
        };
        let product = a.0 * t;
        if !(in_range(a.0) && in_range(product)) {
            return Part::Exact;
        }
        total = total.merge(Carried {
            sum: product,
            error: error_of::<FMA>(a.0, t, product) + a.1 * t,
            slack: product.abs() * (bound + 2f64.powi(-102)),
        });
    }
    Part::Carried(total)
}

/// Each target's slope `α A_c g / divisor` from pairs into `out`, the rest
/// left in `s.pending`: an infinity on a class with no share, whose `-log p`
/// is infinite, and an exact zero on the one class of a row with all of it.
#[inline(always)]
fn targets<const FMA: bool>(
    row: &Row<'_>,
    kind: Kind,
    rounding: &Rounding,
    s: &mut Scratch,
    out: &mut [f64],
) {
    let x = match kind {
        Kind::Nan => {
            out.fill(f64::NAN);
            return;
        }
        Kind::Tied(0 | 1, _) => None,
        Kind::Tied(_, top) | Kind::Apart(top) => Some(context::<FMA>(row, top, s)),
    };
    let mut tied = None;
    for c in 0..s.d.len() {
        let d = s.d[c];
        if d.0 == f64::NEG_INFINITY {
            out[c] = (rounding.narrow)(f64::INFINITY * row.g);
            continue;
        }
        let Some(x) = x else {
            out[c] = 0.0 * row.g;
            continue;
        };
        let a = match x {
            None => None,
            Some(x) if d.0 >= FAR => terms::<FMA>(&x, d, s.e[c], row.gamma, &mut tied)
                .filter(|(a, _, _)| in_range(a.0))
                .map(|(a, _, bound)| (a, bound)),
            // `(1 - p)^γ` within `γ x` of one below it, `x = e / R_c` under
            // 2^-865: `A` is `-log p` that near.
            Some(x) if d.0 > f64::MIN => Some((
                x.log.add(Pair(-d.0, -d.1)),
                2.0 * x.rho + row.gamma * 2f64.powi(-863),
            )),
            Some(_) => None,
        };
        let total = |(a, bound): (Pair, f64)| Carried {
            sum: a.0,
            error: a.1,
            slack: a.0 * bound,
        };
        let plain = x.filter(|x| x.plain).and(rounding.plain);
        let value = a.and_then(|(a, bound)| match plain {
            Some(round) => scaled_plain(a.0 + a.1, bound, row, round),
            None => settle(total((a, bound)), row, 1.0, rounding),
        });
        match value {
            Some(value) => out[c] = value,
            None => s.pending.push(c),
        }
    }
}

/// Each logit's slope from pairs into `out`, the rest left in `s.pending`.
#[inline(always)]
fn logits<const FMA: bool>(
    row: &Row<'_>,
    kind: Kind,
    rounding: &Rounding,
    s: &mut Scratch,
    out: &mut [f64],
) {
    let n = s.d.len();
    let absent = |s: &Scratch, c: usize| s.d[c].0 == f64::NEG_INFINITY;
    if kind == Kind::Nan {
        out.fill(f64::NAN);
        return;
    }
    if !s.t.iter().all(|t| t.is_finite()) {
        // What the infinities and NaNs make of `p_j U_{-j} - t_j B_j (1 - p_j)`
        // for `U_{-j}` the sum of the others' `t_c B_c`: `p`, `B` and `1 - p`
        // each zero where it is exactly so, and one elsewhere, which leaves
        // every slope an infinity or a NaN. `U_{-j}` is told from the terms
        // that are not finite, counted by kind, less `j`'s own.
        let lone = matches!(kind, Kind::Tied(1, _));
        let hat = |c: usize| match (absent(s, c), lone) {
            (true, _) => (0.0, 1.0, 1.0),
            (false, true) => (1.0, if row.gamma > 0.0 { 0.0 } else { 1.0 }, 0.0),
            (false, false) => (1.0, 1.0, 1.0),
        };
        let kind_of = |v: f64| match v {
            f64::INFINITY => Some(0),
            f64::NEG_INFINITY => Some(1),
            _ if v.is_nan() => Some(2),
            _ => None,
        };
        let mut kinds = [0usize; 3];
        for c in 0..n {
            if let Some(k) = kind_of(s.t[c] * hat(c).1) {
                kinds[k] += 1;
            }
        }
        for j in 0..n {
            let (p, b, q) = hat(j);
            let mut rest = kinds;
            if let Some(k) = kind_of(s.t[j] * b) {
                rest[k] -= 1;
            }
            let u = match rest.map(|count| count > 0) {
                [_, _, true] | [true, true, _] => f64::NAN,
                [true, ..] => f64::INFINITY,
                [_, true, _] => f64::NEG_INFINITY,
                _ => 0.0,
            };
            out[j] = (rounding.narrow)((p * u - s.t[j] * b * q) * row.g);
        }
        return;
    }
    match kind {
        Kind::Tied(0 | 1, _) | Kind::Nan => {
            // `-α t_j g` on a class with no share, and on the one with all of
            // it, if any, `α g T_0`, `T_0` the targets' sum on the rest.
            let others = || (0..n).filter(|&c| absent(s, c)).map(|c| s.t[c]);
            for j in 0..n {
                out[j] = if absent(s, j) {
                    whole(std::iter::once(-s.t[j]), row, 1.0, rounding)
                } else {
                    whole(others(), row, 1.0, rounding)
                };
            }
        }
        Kind::Tied(k, top) => tied_logits::<FMA>(row, (k, top), rounding, s, out),
        Kind::Apart(top) => apart_logits::<FMA>(row, top, rounding, s, out),
    }
}

/// `value` carried within `relative` of itself.
fn carried(value: Pair, relative: f64) -> Carried {
    Carried {
        sum: value.0,
        error: value.1,
        slack: value.0.abs() * relative,
    }
}

/// `-total`.
fn negated(total: Carried) -> Carried {
    Carried {
        sum: -total.sum,
        error: -total.error,
        ..total
    }
}

/// The present classes pending, and each other's slope `-α t_j g /
/// divisor`, exact: none of the row's slopes is settled by pairs.
fn unsettled(row: &Row<'_>, rounding: &Rounding, s: &mut Scratch, out: &mut [f64]) {
    for j in 0..s.d.len() {
        if s.d[j].0 == f64::NEG_INFINITY {
            out[j] = whole(std::iter::once(-s.t[j]), row, 1.0, rounding);
        } else {
            s.pending.push(j);
        }
    }
}

/// A tied row's logits' slopes from pairs, `k` of its logits with any
/// share, all equal, and at least two: `α g (B (T - k t_j) + T_0) / (k
/// divisor)` on each of those, `T` the targets' sum on them and `T_0` on the
/// rest, `T - k t_j` tested for zero exactly; and `-α t_j g` on the rest.
#[inline(always)]
fn tied_logits<const FMA: bool>(
    row: &Row<'_>,
    (k, top): (usize, usize),
    rounding: &Rounding,
    s: &mut Scratch,
    out: &mut [f64],
) {
    let Some(x) = context::<FMA>(row, top, s) else {
        return unsettled(row, rounding, s, out);
    };
    let b = terms::<FMA>(&x, (0.0, 0.0), Pair(1.0, 0.0), row.gamma, &mut None);
    let Scratch { t, d, pending, .. } = s;
    let absent = |c: usize| d[c].0 == f64::NEG_INFINITY;
    let (mut on, mut off) = (Vec::new(), Vec::new());
    for c in (0..t.len()).filter(|&c| t[c] != 0.0) {
        match absent(c) {
            true => off.push(t[c]),
            false => on.push(t[c]),
        }
    }
    let sum: Vec<_> = on.iter().map(|&t| (t, 0)).collect();
    let (on, off_total) = (
        super::carried_with(&on, false),
        super::carried_with(&off, false),
    );
    let k = k as f64;
    for j in 0..t.len() {
        if absent(j) {
            out[j] = whole(std::iter::once(-t[j]), row, 1.0, rounding);
            continue;
        }
        if difference(&sum, k, t[j]).is_none() {
            out[j] = whole(off.iter().copied(), row, k, rounding);
            continue;
        }
        let value = b.and_then(|(_, b, bound)| {
            let factor = carried(Pair(t[j], 0.0), 0.0).times(-k)?.merge(on);
            settle(
                factor.product(carried(b, bound))?.merge(off_total),
                row,
                k,
                rounding,
            )
        });
        match value {
            Some(value) => out[j] = value,
            None => pending.push(j),
        }
    }
}

/// The logits' slopes from pairs in a row whose logits with any share
/// differ: `α g (p_j U_{-j} - t_j B_j (1 - p_j)) / divisor`, for `U_{-j}` the
/// sum of the other classes' `t_c B_c`, a class with no share's `B` one:
/// the largest share's taken as the sum of the rest, and each other's as the
/// whole less its own. A class past `FAR` with a target leaves them all to
/// the whole numbers, and one without has `p_j U` alone, from its
/// exponential scaled into float64's range.
#[inline(always)]
fn apart_logits<const FMA: bool>(
    row: &Row<'_>,
    top: usize,
    rounding: &Rounding,
    s: &mut Scratch,
    out: &mut [f64],
) {
    let n = s.d.len();
    let Some(x) = context::<FMA>(row, top, s) else {
        return unsettled(row, rounding, s, out);
    };
    s.shares.clear();
    let mut tied = None;
    for c in 0..n {
        let t = s.t[c];
        if t == 0.0 {
            continue;
        }
        if s.d[c].0 == f64::NEG_INFINITY {
            s.shares.push((c, Pair(t, 0.0), 0.0));
            continue;
        }
        let found = terms::<FMA>(&x, s.d[c], s.e[c], row.gamma, &mut tied);
        match found.map(|(_, b, bound)| (b.mul::<FMA>(Pair(t, 0.0)), bound)) {
            Some((share, bound)) if in_range(share.0) => {
                s.shares.push((c, share, bound + 2f64.powi(-102)));
            }
            _ => return unsettled(row, rounding, s, out),
        }
    }
    let size = |i: usize| s.shares[i].1.0.abs();
    let big = (0..s.shares.len()).max_by(|&a, &b| size(a).total_cmp(&size(b)));
    let (mut whole_u, mut others) = (Carried::default(), Carried::default());
    for (i, &(_, share, bound)) in s.shares.iter().enumerate() {
        whole_u = whole_u.merge(carried(share, bound));
        if Some(i) != big {
            others = others.merge(carried(share, bound));
        }
    }
    let nothing = (whole_u.sum, whole_u.error, whole_u.slack) == (0.0, 0.0, 0.0);
    let scale = scale_of(whole_u, row, &x);
    let mut at = 0;
    for j in 0..n {
        let d = s.d[j];
        if d.0 == f64::NEG_INFINITY {
            out[j] = whole(std::iter::once(-s.t[j]), row, 1.0, rounding);
            at += usize::from(s.t[j] != 0.0);
            continue;
        }
        let own = (s.shares.get(at).filter(|share| share.0 == j)).map(|&(_, share, bound)| {
            let rest = if Some(at) == big {
                others
            } else {
                whole_u.merge(negated(carried(share, bound)))
            };
            at += 1;
            (rest, carried(share, bound))
        });
        let value = if d.0 < FAR {
            far_logit::<FMA>(row, d, whole_u, &x, rounding)
        } else if let (None, Some(f)) = (own, scale) {
            // `+0` times `g` throughout where `U` is an exact zero.
            match nothing {
                true => Some(0.0 * row.g),
                false => alone(f, s.e[j], &x, rounding),
            }
        } else {
            let (u, own) = own.unwrap_or((whole_u, Carried::default()));
            let e = s.e[j];
            let r = if d == (0.0, 0.0) {
                x.rest
            } else {
                x.total.add(e.neg())
            };
            match rounding.plain.filter(|_| x.plain) {
                Some(round) => plain_slope(row, (u, own), (e, r), &x, round),
                None => {
                    let p = carried(e.mul::<FMA>(x.inverse), 4.0 * x.rho);
                    let q = carried(r.mul::<FMA>(x.inverse), 8.0 * x.rho);
                    u.product(p)
                        .zip(own.product(q))
                        .and_then(|(first, second)| {
                            settle(first.merge(negated(second)), row, 1.0, rounding)
                        })
                }
            }
        };
        match value {
            Some(value) => out[j] = value,
            None => s.pending.push(j),
        }
    }
}

/// `α g U / (S divisor)` carried, for `U` the total `u`, `1 / S` within
/// `2ρ`: what a class without a target takes times its exponential. None
/// where a step leaves the range its bound holds in.
fn scale_of(u: Carried, row: &Row<'_>, x: &Context) -> Option<Carried> {
    let mut total = u.times(row.alpha)?.times(row.g)?;
    if row.divisor != 1.0 {
        let (sum, error, slack, ordinary) = total.quotient_parts::<false>(row.divisor);
        if !ordinary {
            return None;
        }
        total = Carried { sum, error, slack };
    }
    total.product(carried(x.inverse, 2.0 * x.rho))
}

/// The slope `f e` of a class without a target, `f` the row's
/// [`scale_of`] and `e` its exponential, within `ρ` of itself, rounded
/// once: in float32's plain pass a float64 product, `f` taken as the float
/// nearest it and its bound and the product's rounding added to the slack,
/// and otherwise carried.
fn alone(f: Carried, e: Pair, x: &Context, rounding: &Rounding) -> Option<f64> {
    if let (true, Some(plain)) = (x.plain, rounding.plain) {
        let (value, rest) = super::two_sum(f.sum, f.error);
        let v = value * e.0;
        let slack = (f.slack + rest.abs()) * e.0;
        let bound = (v.abs() * (x.rho + 2f64.powi(-51)) + slack) * (1.0 + 16.0 * x.rho);
        return in_range(v).then(|| plain(v, bound)).flatten();
    }
    let one = Carried {
        sum: 1.0,
        error: 0.0,
        slack: 0.0,
    };
    (rounding.settled)(f.product(carried(e, x.rho))?, one, 0)
}

/// A slope `α g (u p - w q) / divisor` in float32's plain pass, for `u` and
/// `w` carried, `p = e / S` within `4ρ` and `q = r / S` within `8ρ`: float64
/// products and their difference, with each rounding and what the factors
/// may lack in the bound. None where a part leaves float64's normals.
fn plain_slope(
    row: &Row<'_>,
    (u, w): (Carried, Carried),
    (e, r): (Pair, Pair),
    x: &Context,
    round: fn(f64, f64) -> Option<f64>,
) -> Option<f64> {
    let scale = row.alpha * row.g / row.divisor;
    let p = e.0 * x.inverse.0;
    let q = (r.0 + r.1) * x.inverse.0;
    let (u_value, u_rest) = super::two_sum(u.sum, u.error);
    let (w_value, w_rest) = super::two_sum(w.sum, w.error);
    let (first, second) = (u_value * p, w_value * q);
    let difference = first - second;
    let v = difference * scale;
    let lack = (u.slack + u_rest.abs() + 4.0 * x.rho * u_value.abs()) * p
        + (w.slack + w_rest.abs() + 8.0 * x.rho * w_value.abs()) * q
        + (first.abs() + second.abs() + difference.abs()) * 2f64.powi(-52);
    let bound = (v.abs() * 2f64.powi(-50) + lack * scale.abs()) * (1.0 + 16.0 * x.rho);
    (in_range(scale) && in_range(v))
        .then(|| round(v, bound))
        .flatten()
}

/// `α g value / divisor` in float32's plain pass, `value` within `relative`
/// of itself: the float64 product, rounded once where its bound settles it.
fn scaled_plain(
    value: f64,
    relative: f64,
    row: &Row<'_>,
    round: fn(f64, f64) -> Option<f64>,
) -> Option<f64> {
    let scale = row.alpha * row.g / row.divisor;
    let v = value * scale;
    let bound = v.abs() * (relative + 2f64.powi(-50)) * (1.0 + 2.0 * relative + 2f64.powi(-40));
    (in_range(scale) && in_range(v))
        .then(|| round(v, bound))
        .flatten()
}

/// A slope `α g p_j U / divisor` of a class past `FAR` with no target: from
/// `e^d = v 2^-k`, the quotient settled at the power `k`; and past `BEYOND`,
/// where it lies below 2^-4299 of `α g U / divisor`, a zero of its sign
/// where `U`'s is known.
#[inline(always)]
fn far_logit<const FMA: bool>(
    row: &Row<'_>,
    d: (f64, f64),
    u: Carried,
    x: &Context,
    rounding: &Rounding,
) -> Option<f64> {
    if (u.sum, u.error, u.slack) == (0.0, 0.0, 0.0) {
        return Some(0.0 * row.g);
    }
    if d.0 < BEYOND {
        let (high, low) = super::two_sum(u.sum, u.error);
        return (high.abs() > low.abs() + u.slack).then(|| 0.0 * row.g * high.signum());
    }
    let (v, k) = scaled_exp((-d.0, -d.1));
    let p = carried(v.mul::<FMA>(x.inverse), 4.0 * x.rho);
    let numerator = u.product(p)?.times(row.alpha)?.times(row.g)?;
    let divisor = Carried {
        sum: row.divisor,
        error: 0.0,
        slack: 0.0,
    };
    (rounding.settled)(numerator, divisor, k)
}

/// A positive quantity held between two wide numbers, the lower first.
#[derive(Clone)]
struct Span([Wide; 2]);

/// Whether a wide number is zero.
fn zero(w: &Wide) -> bool {
    w.top() == i64::MIN / 4
}

/// `w` moved down, or with `up` up, by `2^(100 - 64 l)` of itself: past
/// what each step at `l` limbs may lose, within 2^-(64 l - 96) of what it
/// forms.
fn widen(w: Wide, up: bool, l: usize) -> Wide {
    if zero(&w) {
        return w;
    }
    let mut part = w.clone();
    part.e += 100 - 64 * l as i64;
    w.plus(&part, !up, l)
}

/// `a - b`, or zero where `b` is not below it.
fn minus(a: &Wide, b: &Wide, l: usize) -> Wide {
    if a.exceeds(b) {
        a.plus(b, true, l)
    } else {
        Wide::of(0.0)
    }
}

impl Span {
    fn exact(w: Wide) -> Self {
        Span([w.clone(), w])
    }

    /// The span between two ends each within 2^-(64 l - 96) of what it
    /// stands for, widened past that.
    fn out([low, high]: [Wide; 2], l: usize) -> Self {
        Span([widen(low, false, l), widen(high, true, l)])
    }

    /// `f` of two spans, `f` rising in both.
    fn by(&self, other: &Span, l: usize, f: impl Fn(&Wide, &Wide) -> Wide) -> Span {
        Span::out([0, 1].map(|end| f(&self.0[end], &other.0[end])), l)
    }

    fn times(&self, other: &Span, l: usize) -> Span {
        self.by(other, l, |a, b| a.times(b, l))
    }

    fn plus(&self, other: &Span, l: usize) -> Span {
        self.by(other, l, |a, b| a.plus(b, false, l))
    }

    fn less(&self, other: &Span, l: usize) -> Span {
        Span::out(
            [0, 1].map(|end| minus(&self.0[end], &other.0[1 - end], l)),
            l,
        )
    }
}

/// A wide number's value in float64, near enough to place an exponential's
/// reduction.
fn approx(w: &Wide) -> f64 {
    let parts = w.parts(1.0, 0).filter(|&(part, _)| part != 0.0);
    parts.map(|(part, place)| part * 2f64.powi(place)).sum()
}

/// `1 / b` for a positive `b` to `l` limbs, by Newton's iteration on `b`
/// scaled into `[1, 2)`: each step `y (2 - b y)` squares the error, from
/// `3 / 4`, within a half of the reciprocal.
fn reciprocal(b: &Wide, l: usize) -> Wide {
    let shift = b.top() - 1;
    let mut scaled = b.clone();
    scaled.e -= shift;
    let (two, mut y) = (Wide::of(2.0), Wide::of(0.75));
    for _ in 0..(64 * l + 64).ilog2() + 2 {
        y = y.times(&two.plus(&scaled.times(&y, l + 1), true, l + 1), l + 1);
    }
    y.e -= shift;
    y
}

/// 2^-4299, above every exponential past `BEYOND`.
fn beyond() -> Wide {
    let mut w = Wide::of(1.0);
    w.e -= 4299;
    w
}

/// `e^-v` for `v` not below zero, as the lower end or the `high` one: past
/// 2980 zero below and 2^-4299 above.
fn exp_minus(v: &Wide, high: bool, l: usize) -> Wide {
    let approx = approx(v);
    match approx {
        _ if zero(v) => Wide::of(1.0),
        _ if approx > 2980.0 && high => beyond(),
        _ if approx > 2980.0 => Wide::of(0.0),
        _ => exp_neg(v, approx, l),
    }
}

/// The classes of one exact difference from a row's largest logit.
struct Group {
    /// The difference, or past float64's range `f64::MIN` and the logit.
    key: (f64, f64),
    count: usize,
    /// The targets' exact sum on them, as halves, and its sign: none for
    /// zero, and true below it.
    total: Vec<(f64, i32)>,
    sign: Option<bool>,
}

/// A row's classes with any share in their groups, the largest first.
struct Grouped {
    groups: Vec<Group>,
    /// Each class's group; past the groups for a class with no share.
    of: Vec<usize>,
    t: Vec<f64>,
    /// The targets' exact sums as halves: on the classes with no share, on
    /// those with any, and on all.
    absent: Vec<(f64, i32)>,
    present: Vec<(f64, i32)>,
    all: Vec<(f64, i32)>,
    m: f64,
}

/// The exact sum of floats, as halves.
fn sum_of(values: impl Iterator<Item = f64>) -> Vec<(f64, i32)> {
    let terms: Vec<_> = values.map(|value| ([value, 1.0, 1.0, 1.0], 0)).collect();
    halves(Total::of_scaled(&terms))
}

/// A row read into `s`, in its groups; a target that is not finite, which
/// leaves no value here, as zero.
fn grouped(row: &Row<'_>, s: &Scratch) -> Grouped {
    let n = s.d.len();
    let t: Vec<f64> = (s.t.iter())
        .map(|&t| if t.is_finite() { t } else { 0.0 })
        .collect();
    let absent = |c: usize| s.d[c].0 == f64::NEG_INFINITY;
    let key = |c: usize| match s.d[c] {
        (high, _) if high <= f64::MIN => (f64::MIN, row.z.at(c)),
        (high, low) => (high + 0.0, low + 0.0),
    };
    let mut order: Vec<usize> = (0..n).filter(|&c| !absent(c)).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (key(a), key(b));
        b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1))
    });
    let (mut groups, mut of) = (Vec::new(), vec![usize::MAX; n]);
    for members in order.chunk_by(|&a, &b| key(a) == key(b)) {
        for &c in members {
            of[c] = groups.len();
        }
        let terms: Vec<_> = members
            .iter()
            .map(|&c| ([t[c], 1.0, 1.0, 1.0], 0))
            .collect();
        let total = Total::of_scaled(&terms);
        groups.push(Group {
            key: key(members[0]),
            count: members.len(),
            sign: sign(&total),
            total: halves(total),
        });
    }
    Grouped {
        groups,
        of,
        absent: sum_of((0..n).filter(|&c| absent(c)).map(|c| t[c])),
        present: sum_of((0..n).filter(|&c| !absent(c)).map(|c| t[c])),
        all: sum_of(t.iter().copied()),
        t,
        m: s.m,
    }
}

/// `T - k t` exactly for a sum `T` as halves: its halves, none where it is
/// zero.
fn difference(sum: &[(f64, i32)], k: f64, t: f64) -> Option<Vec<(f64, i32)>> {
    let mut terms: Vec<_> = sum
        .iter()
        .map(|&(part, place)| ([part, 1.0, 1.0, 1.0], place))
        .collect();
    terms.push(([-k, t, 1.0, 1.0], 0));
    let total = Total::of_scaled(&terms);
    sign(&total).map(|_| halves(total))
}

/// A group's quantities at a level: `A`, `B`, `p` and `1 - p`.
struct Held {
    a: Span,
    b: Span,
    p: Span,
    q: Span,
}

/// A row's `log S` and its groups' [`Held`] at `l` limbs: for the slopes in
/// its logits `B`, `p` and `1 - p`, and otherwise `A`.
///
/// Each exponential within 2^-(64 l - 88) of itself, and past `BEYOND`
/// anything from zero to 2^-4299; `R` and `S` their sums, `log S` and `1 /
/// S`, and each group's `-log p = log S - d`, `R_c` and `x = e / R_c`, which
/// is unbounded above for the largest where `R` may be zero; `L = log1p(x)`,
/// `(1 - p)^γ = e^(-γ L)` and `A`, or `B = (1 - p)^γ (1 + γ x (-log p))`,
/// whose `x (-log p)` is `log1p(R) / R`, at most one, for the largest: each
/// rising or falling in what it is formed from, its ends from theirs.
fn held(grouped: &Grouped, gamma: f64, slopes: bool, l: usize) -> (Span, Vec<Held>) {
    let one = Wide::of(1.0);
    let nothing = || Span::exact(Wide::of(0.0));
    let groups = &grouped.groups;
    let e: Vec<Span> = (groups.iter().enumerate())
        .map(|(i, group)| match group.key {
            _ if i == 0 => Span::exact(one.clone()),
            (high, low) if high >= BEYOND => {
                let w = exp_wide((-high, -low), l);
                Span::out([w.clone(), w], l)
            }
            _ => Span([Wide::of(0.0), beyond()]),
        })
        .collect();
    let mut rest = [0, 1].map(|_| Wide::of((groups[0].count - 1) as f64));
    for (group, e) in groups.iter().zip(&e).skip(1) {
        let count = Wide::of(group.count as f64);
        rest = [0, 1].map(|end| rest[end].plus(&e.0[end].times(&count, l), false, l));
    }
    let rest = Span::out(rest, l);
    let total = rest.plus(&Span::exact(one.clone()), l);
    let log = Span::out(rest.0.each_ref().map(|r| log1p_wide_any(r, l)), l);
    let inverse = Span::out([reciprocal(&total.0[1], l), reciprocal(&total.0[0], l)], l);
    let unbounded = zero(&rest.0[0]);
    let held = (groups.iter().zip(&e).enumerate()).map(|(i, (group, e))| {
        let nlp = match group.key {
            _ if i == 0 => log.clone(),
            (high, z) => {
                let a = if high > f64::MIN {
                    Wide::pair(Pair(-high, -z), 0, l)
                } else {
                    Wide::of(grouped.m).plus(&Wide::of(-z), false, l)
                };
                log.plus(&Span::exact(a), l)
            }
        };
        let others = if i == 0 {
            rest.clone()
        } else {
            total.less(e, l)
        };
        let (a, b) = if gamma == 0.0 {
            (nlp, Span::exact(one.clone()))
        } else {
            let g = Wide::of(gamma);
            // `x` at both ends, none above where it is unbounded.
            let (low, high) = if i == 0 {
                let high = (!unbounded).then(|| reciprocal(&rest.0[0], l));
                (reciprocal(&rest.0[1], l), high)
            } else {
                let high = e.0[1].times(&reciprocal(&others.0[0], l), l);
                (e.0[0].times(&reciprocal(&others.0[1], l), l), Some(high))
            };
            let (low, high) = (widen(low, false, l), high.map(|x| widen(x, true, l)));
            let v = |x: &Wide, up: bool| {
                let log = widen(log1p_wide_any(x, l), up, l);
                widen(g.times(&log, l), up, l)
            };
            let (v_low, v_high) = (v(&low, false), high.as_ref().map(|x| v(x, true)));
            let power = Span([
                v_high.map_or(Wide::of(0.0), |v| widen(exp_minus(&v, false, l), false, l)),
                widen(exp_minus(&v_low, true, l), true, l),
            ]);
            if slopes {
                // `x (-log p)` at both ends.
                let bent = if i == 0 {
                    let low = widen(log.0[0].times(&reciprocal(&rest.0[1], l), l), false, l);
                    let high = match unbounded {
                        true => one.clone(),
                        false => log.0[1].times(&reciprocal(&rest.0[0], l), l),
                    };
                    Span::out([low, high], l)
                } else {
                    let high = high.expect("bounded").times(&nlp.0[1], l);
                    Span::out([low.times(&nlp.0[0], l), high], l)
                };
                let bent = bent
                    .times(&Span::exact(g), l)
                    .plus(&Span::exact(one.clone()), l);
                (nothing(), power.times(&bent, l))
            } else {
                (power.times(&nlp, l), nothing())
            }
        };
        let (p, q) = match slopes {
            true => (e.times(&inverse, l), others.times(&inverse, l)),
            false => (nothing(), nothing()),
        };
        Held { a, b, p, q }
    });
    let held = held.collect();
    (log, held)
}

/// The two ends a value lies between, as scaled products for
/// [`Total::of_scaled`]: the first where each factor's quantity is at the
/// end its sign takes down.
#[derive(Default)]
struct Ends([Vec<([f64; 4], i32)>; 2]);

impl Ends {
    /// An exact `factor`, as halves, times a quantity in `span`, times both
    /// of `scale`.
    fn add(&mut self, factor: &[(f64, i32)], span: &Span, scale: [f64; 2]) {
        let negative = factor.iter().any(|&(part, _)| part < 0.0);
        for (end, terms) in self.0.iter_mut().enumerate() {
            let w = &span.0[usize::from((end == 1) != negative)];
            for &(f, at) in factor {
                let parts = w.parts(1.0, i64::from(at));
                terms.extend(parts.map(|(part, place)| ([f, part, scale[0], scale[1]], place)));
                fold(terms);
            }
        }
    }

    /// The values at both ends over `divisor`, each rounded by `round`, none
    /// for an exact zero.
    fn rounded(&self, divisor: &Total, round: Quotient) -> [Option<f64>; 2] {
        self.0.each_ref().map(|terms| {
            let total = Total::of_scaled(terms);
            sign(&total).map(|_| round(total, divisor.clone()))
        })
    }
}

/// The value settled from its ends, if they settle it: alike, both exact
/// zeros, or one an exact zero and the other a zero of its sign -- of the
/// value too, which is an exact zero only where both are; and at the last
/// level the lower.
fn settled(ends: [Option<f64>; 2], g: f64, last: bool) -> Option<f64> {
    match ends {
        [None, None] => Some(0.0 * g),
        [Some(v), None] | [None, Some(v)] if v == 0.0 => Some(v),
        [Some(a), Some(b)] if a.to_bits() == b.to_bits() => Some(a),
        [low, _] if last => Some(low.unwrap_or(0.0 * g)),
        _ => None,
    }
}

/// A row's loss at both ends: `T log S + Σ T_g a_g` where `γ` is zero, the
/// second exactly, and otherwise `Σ T_g A_g`.
fn push_loss(
    ends: &mut Ends,
    grouped: &Grouped,
    (log, held): (&Span, &[Held]),
    gamma: f64,
    scale: [f64; 2],
) {
    if gamma != 0.0 {
        for (group, held) in grouped.groups.iter().zip(held) {
            ends.add(&group.total, &held.a, scale);
        }
        return;
    }
    ends.add(&grouped.present, log, scale);
    for group in grouped.groups.iter().skip(1) {
        let (high, z) = group.key;
        let a = if high > f64::MIN {
            [-high, -z]
        } else {
            [grouped.m, -z]
        };
        for terms in &mut ends.0 {
            for &(part, place) in &group.total {
                terms.extend(a.map(|a| ([part, a, scale[0], scale[1]], place)));
            }
            fold(terms);
        }
    }
}

/// The sums of the groups' `|T_g| B_g` for each sign of `T_g` but a group's
/// own: the largest's as the sum of the rest, and each other's as the whole
/// less its own.
struct Sides {
    shares: Vec<Option<(usize, Span)>>,
    whole: [Span; 2],
    big: [Option<usize>; 2],
    rest: [Span; 2],
}

impl Sides {
    fn of(grouped: &Grouped, held: &[Held], l: usize) -> Self {
        let shares: Vec<_> = (grouped.groups.iter().zip(held))
            .map(|(group, held)| {
                group.sign.map(|negative| {
                    let terms: Vec<_> = (group.total.iter())
                        .map(|&(part, place)| ([part.abs(), 1.0, 1.0, 1.0], place))
                        .collect();
                    let (_, limbs, least) = Total::of_scaled(&terms).difference();
                    let w = Wide::cut(limbs, i64::from(least), l);
                    (
                        usize::from(negative),
                        Span::out([w.clone(), w], l).times(&held.b, l),
                    )
                })
            })
            .collect();
        let mut big = [None, None];
        for (i, share) in shares.iter().enumerate() {
            if let Some((side, span)) = share {
                let larger = |b: usize| match &shares[b] {
                    Some((_, other)) => span.0[1].exceeds(&other.0[1]),
                    None => true,
                };
                if big[*side].is_none_or(larger) {
                    big[*side] = Some(i);
                }
            }
        }
        let sum = |side: usize, skip: Option<usize>| {
            let mut sum = [Wide::of(0.0), Wide::of(0.0)];
            for (_, share) in shares.iter().enumerate().filter(|&(i, _)| Some(i) != skip) {
                if let Some((s, span)) = share
                    && *s == side
                {
                    sum = [0, 1].map(|end| sum[end].plus(&span.0[end], false, l));
                }
            }
            Span::out(sum, l)
        };
        Sides {
            whole: [0, 1].map(|side| sum(side, None)),
            rest: [0, 1].map(|side| sum(side, big[side])),
            shares,
            big,
        }
    }

    /// The sums for each sign of all groups but `group`.
    fn but(&self, group: usize, l: usize) -> [Span; 2] {
        [0, 1].map(|side| match &self.shares[group] {
            Some((s, _)) if *s == side && self.big[side] == Some(group) => self.rest[side].clone(),
            Some((s, own)) if *s == side => self.whole[side].less(own, l),
            _ => self.whole[side].clone(),
        })
    }
}

/// A logit's slope at both ends, its group's [`Held`] `held`: in a tied row
/// `B (T - k t_j) + T_0`, over `k` by the divisor; where `γ` is zero `p (T -
/// t_j) - t_j (1 - p)`, `T` over all classes; and otherwise
/// `p (U_{-G} + T_0) + p B (T_G - t_j) - t_j B (1 - p)`, `U_{-G}` the other
/// groups' `T_g B_g`.
#[allow(clippy::too_many_arguments)]
fn push_logit(
    ends: &mut Ends,
    grouped: &Grouped,
    j: usize,
    held: &Held,
    sides: Option<[Span; 2]>,
    (gamma, k): (f64, Option<f64>),
    scale: [f64; 2],
    l: usize,
) {
    let (t, group) = (grouped.t[j], &grouped.groups[grouped.of[j]]);
    let one = Span::exact(Wide::of(1.0));
    if let Some(k) = k {
        if let Some(factor) = difference(&group.total, k, t) {
            ends.add(&factor, &held.b, scale);
        }
        ends.add(&grouped.absent, &one, scale);
        return;
    }
    if gamma == 0.0 {
        if let Some(factor) = difference(&grouped.all, 1.0, t) {
            ends.add(&factor, &held.p, scale);
        }
        ends.add(&[(-t, 0)], &held.q, scale);
        return;
    }
    if let Some([positive, negative]) = sides {
        ends.add(&[(1.0, 0)], &held.p.times(&positive, l), scale);
        ends.add(&[(-1.0, 0)], &held.p.times(&negative, l), scale);
    }
    ends.add(&grouped.absent, &held.p, scale);
    if let Some(factor) = difference(&group.total, 1.0, t) {
        ends.add(&factor, &held.p.times(&held.b, l), scale);
    }
    ends.add(&[(-t, 0)], &held.b.times(&held.q, l), scale);
}

/// The values of a row the pairs left unsettled, in whole numbers: at each
/// level its groups' quantities between two ends ([`held`]), and each
/// value's ends from them, the exact value between, settled where they
/// round alike; past the last level, which no input has needed, the lower.
#[cold]
#[inline(never)]
fn exact_row(row: &Row<'_>, s: &mut Scratch, want: Focal, rounding: &Rounding, out: &mut [f64]) {
    let grouped = grouped(row, s);
    let mut pending = match want {
        Focal::Rows => vec![0],
        _ => std::mem::take(&mut s.pending),
    };
    let tied = grouped.groups.len() == 1;
    let k = (want == Focal::Logits && tied).then(|| grouped.groups[0].count as f64);
    let divisor = Total::of_scaled(&[([k.unwrap_or(1.0), row.divisor, 1.0, 1.0], 0)]);
    let scale = [row.alpha, row.g];
    let slopes = want == Focal::Logits;
    for (level, &l) in LIMBS.iter().enumerate() {
        let (log, held) = held(&grouped, row.gamma, slopes, l);
        let sides = (slopes && !tied && row.gamma != 0.0).then(|| Sides::of(&grouped, &held, l));
        let last = level + 1 == LIMBS.len();
        pending.retain(|&j| {
            let mut ends = Ends::default();
            match want {
                Focal::Logits => {
                    let group = grouped.of[j];
                    let sides = sides.as_ref().map(|sides| sides.but(group, l));
                    let at = (row.gamma, k);
                    push_logit(&mut ends, &grouped, j, &held[group], sides, at, scale, l);
                }
                Focal::Targets => ends.add(&[(1.0, 0)], &held[grouped.of[j]].a, scale),
                _ => push_loss(&mut ends, &grouped, (&log, &held), row.gamma, scale),
            }
            match settled(ends.rounded(&divisor, rounding.quotient), row.g, last) {
                Some(value) => {
                    out[if want == Focal::Rows { 0 } else { j }] = value;
                    false
                }
                None => true,
            }
        });
        if pending.is_empty() {
            return;
        }
    }
}

/// The rows' losses summed, times `α` and over the divisor, in whole
/// numbers: those of `rows` at each level as [`exact_row`] takes them, and
/// `carried` within its bound. None where they do not settle by the bound
/// at the first level; at the last, the lower end.
#[cold]
#[inline(never)]
fn exact_total(
    first: &Row<'_>,
    rows: &[Row<'_>],
    carried: Carried,
    rounding: &Rounding,
) -> Option<f64> {
    let mut s = Scratch::default();
    let grouped: Vec<Grouped> = (rows.iter())
        .map(|row| {
            read(row, &mut s);
            grouped(row, &s)
        })
        .collect();
    let divisor = Total::of_scaled(&[([first.divisor, 1.0, 1.0, 1.0], 0)]);
    let scale = [first.alpha, first.g];
    for (level, &l) in LIMBS.iter().enumerate() {
        let mut ends = Ends::default();
        for (end, terms) in ends.0.iter_mut().enumerate() {
            let slack = if end == 0 {
                -carried.slack
            } else {
                carried.slack
            };
            for part in [carried.sum, carried.error, slack] {
                terms.push(([part, scale[0], scale[1], 1.0], 0));
            }
        }
        for grouped in &grouped {
            let (log, held) = held(grouped, first.gamma, false, l);
            push_loss(&mut ends, grouped, (&log, &held), first.gamma, scale);
        }
        let last = level + 1 == LIMBS.len();
        let value = settled(ends.rounded(&divisor, rounding.quotient), first.g, last);
        if value.is_some() || carried.slack != 0.0 {
            return value;
        }
    }
    None
}
