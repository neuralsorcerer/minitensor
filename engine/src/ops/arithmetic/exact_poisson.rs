// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The Poisson negative log-likelihood's loss, rounded once.
//!
//! A term of `poisson_nll_loss` is `exp(x) - t x` for a log-rate `x` and a
//! count `t`, or `x - t log(x + eps)` for a rate; `full` adds Stirling's
//! `t log t - t + log(2 π t) / 2` for a count above one. Each was formed in
//! float64, its pieces paired only where they cancel, within three ulps of
//! the term; `full`'s from six tensor operations in the operands' dtype,
//! added as one more rounding; and a sum or a mean was of the terms so
//! rounded. Here each term, and for a sum or a mean their total over the
//! divisor, is the float nearest its exact value: the exponential and the
//! logarithms are pairs of floats carried with their bounds, `t x` is exact,
//! and where the bound does not settle the value it is taken in whole
//! numbers.

use super::divergence::{
    Put, Quotient, Term, fold, ln_pair, one_by_one, settled_losses, settled_total, times, whole,
};
use super::wide::{Wide, exp_series, exp_wide, log_2_wide, log1p_wide};
use super::{Carried, Element, Output, Total, two_sum};
use crate::ops::arithmetic::extended::{LOG2_E, Pair, exp_pair};

/// `log(2 π) / 2` as a pair, within 2^-109 of it.
const HALF_LOG_TAU: Pair = Pair(0.918_938_533_204_672_8, -3.878_294_158_067_241_4e-17);

/// How the terms are formed: of a log-rate or a rate, with Stirling's term
/// or without, and the rate's shift.
#[derive(Clone, Copy)]
pub(crate) struct Poisson {
    pub(crate) log_input: bool,
    pub(crate) full: bool,
    pub(crate) eps: f64,
}

/// `poisson_nll_loss`'s loss for inputs `x` and counts `t`: each term, or
/// with a divisor their total over it -- one for a sum, the count of terms
/// for a mean -- the value of `T` nearest it wherever 65 limbs settle which
/// that is, as they have for every input tried. A NaN or an infinity, a
/// rate whose shifted value is not positive, and a log-rate from 800 up,
/// whose exponential outruns every count, take the formula's value.
pub(crate) fn poisson_losses<T: Element + Output>(
    x: &[T],
    t: &[T],
    poisson: Poisson,
    divisor: Option<f64>,
) -> Vec<T> {
    let fma = !cfg!(target_arch = "x86_64") || super::fused();
    let term = |i: usize, plain: bool| poisson_term(x[i].wide(), t[i].wide(), poisson, plain, fma);
    let exact = |run: std::ops::Range<usize>, divisor: f64, quotient: Quotient| {
        let pairs: Vec<_> = run.map(|i| (x[i].wide(), t[i].wide())).collect();
        exact_losses(&pairs, poisson, divisor, quotient)
    };
    settled_losses(x.len(), &one_by_one(term), &exact, divisor)
}

/// The term of `x` and `t` as the sum takes it: outright where the formula
/// gives NaN or an infinity, from plain float64 where `plain` and that is
/// finite, and otherwise from pairs of floats -- the exponential within
/// 2^-95 of itself from -660 to 708, as it is within 2^-98.5 at every input
/// tried, and below -660 only its bound; a logarithm within `2^-98 (1 +
/// |log|)`, as it is within 2^-104; `t x` exact -- carried with a bound;
/// left to the whole numbers where a part lies past what a product splits,
/// or the exponential past 708.
#[inline(always)]
fn poisson_term(x: f64, t: f64, poisson: Poisson, plain: bool, fma: bool) -> Term {
    let Poisson {
        log_input,
        full,
        eps,
    } = poisson;
    let ordinary = x.is_finite() && t.is_finite() && (log_input || x + eps > 0.0);
    if !ordinary || (log_input && x >= 800.0) {
        return Term::Outright(plain_term(x, t, poisson).0);
    }
    if plain {
        let (value, size) = plain_term(x, t, poisson);
        if value.is_finite() {
            // Within 2^-50 of the size of its parts: some five roundings,
            // and those of `exp` and `log`.
            return Term::Carried(Carried {
                sum: value,
                error: 0.0,
                slack: size * 2f64.powi(-48),
            });
        }
    }
    if t.max(x.abs()) >= 2f64.powi(990) || (log_input && x > 708.0) {
        return Term::Exact;
    }
    let base = if log_input {
        let Some(product) = times(t, Pair(x, 0.0), 0.0) else {
            return Term::Exact;
        };
        let exponential = if x >= -660.0 {
            let e = if fma {
                exp_pair::<true>(Pair(x, 0.0))
            } else {
                exp_pair::<false>(Pair(x, 0.0))
            };
            Carried {
                sum: e.0,
                error: e.1,
                slack: e.0 * 2f64.powi(-95),
            }
        } else {
            // Below 2^-952: only its bound.
            Carried {
                sum: 0.0,
                error: 0.0,
                slack: 2f64.powi(-952),
            }
        };
        exponential.merge(negated(product))
    } else {
        let (s, low) = two_sum(x, eps);
        let log = ln_pair(Pair(s, low), fma);
        let bound = (1.0 + log.0.abs()) * 2f64.powi(-98);
        let Some(product) = times(t, log, t * bound) else {
            return Term::Exact;
        };
        Carried {
            sum: x,
            error: 0.0,
            slack: 0.0,
        }
        .merge(negated(product))
    };
    if !(full && t > 1.0) {
        return Term::Carried(base);
    }
    // `(t + 1/2) log t - t + log(2 π) / 2`.
    let log = ln_pair(Pair(t, 0.0), fma);
    let bound = (1.0 + log.0) * 2f64.powi(-98);
    let Some(product) = times(t, log, t * bound) else {
        return Term::Exact;
    };
    let parts = [
        product,
        Carried {
            sum: 0.5 * log.0,
            error: 0.5 * log.1,
            slack: 0.5 * bound,
        },
        Carried {
            sum: -t,
            error: 0.0,
            slack: 0.0,
        },
        Carried {
            sum: HALF_LOG_TAU.0,
            error: HALF_LOG_TAU.1,
            slack: 2f64.powi(-108),
        },
    ];
    Term::Carried(parts.into_iter().fold(base, Carried::merge))
}

/// A carried total's negative.
fn negated(total: Carried) -> Carried {
    Carried {
        sum: -total.sum,
        error: -total.error,
        slack: total.slack,
    }
}

/// The term in plain float64, and the size of its parts, which bounds its
/// roundings.
fn plain_term(x: f64, t: f64, poisson: Poisson) -> (f64, f64) {
    let Poisson {
        log_input,
        full,
        eps,
    } = poisson;
    let (mut value, mut size) = if log_input {
        let (e, product) = (x.exp(), t * x);
        (e - product, e + product.abs())
    } else {
        let log = (x + eps).ln();
        (x - t * log, x.abs() + t * (log.abs() + 1.0))
    };
    if full && t > 1.0 {
        let (log, half) = (t.ln(), 0.5 * (std::f64::consts::TAU * t).ln());
        value += t * log - t + half;
        size += t * (log + 1.0) + half;
    }
    (value, size)
}

/// `e^x` for `x` above zero and below 800, to `l` limbs: `2^k e^r` for
/// `r = x - k log 2`, `k` one short of `x / log 2` taken down but not below
/// zero, so that `r` lies from zero to under `log 4`.
fn exp_above(x: f64, l: usize) -> Wide {
    let k = ((x * LOG2_E.0).floor() - 1.0).max(0.0);
    let r = Wide::of(x).plus(&log_2_wide(l).times(&Wide::of(k), l), true, l);
    let mut e = exp_series(&r, l);
    e.e += k as i64;
    e
}

/// `π / 2 - 1` to `l` limbs: `8 atan(1/5) - 2 atan(1/239) - 1`, from Machin's
/// formula, each arctangent its series' terms of one sign less those of the
/// other.
fn half_pi_less_one(l: usize) -> Wide {
    let atan = |n: u64| {
        let mut power = Wide::of(1.0).over(n, l);
        let (mut plus, mut minus) = (Wide::of(0.0), Wide::of(0.0));
        for k in 0u64.. {
            let term = power.over(2 * k + 1, l);
            if k > 0 && term.top() < plus.top() - 64 * l as i64 - 8 {
                break;
            }
            if k % 2 == 0 {
                plus = plus.plus(&term, false, l);
            } else {
                minus = minus.plus(&term, false, l);
            }
            power = power.over(n * n, l);
        }
        plus.plus(&minus, true, l)
    };
    let (mut fifth, mut other) = (atan(5), atan(239));
    fifth.e += 3;
    other.e += 1;
    fifth.plus(&other, true, l).plus(&Wide::of(1.0), true, l)
}

/// The value of `T` `quotient` rounds to nearest the total of `pairs`' terms
/// over `divisor`, in whole numbers (see [`settled_total`]): each logarithm
/// as a whole multiple of `log 2` and the `log1p` of what is left, and the
/// exponential `2^k e^r` or `e^-y` to as many limbs as it takes. Below
/// `e^-2980` the exponential is a positive amount below `2^-4298`, which
/// lifts a total on a halfway point to the value above it.
#[cold]
#[inline(never)]
fn exact_losses(pairs: &[(f64, f64)], poisson: Poisson, divisor: f64, quotient: Quotient) -> f64 {
    /// A part taken to `l` limbs at each level.
    enum Piece {
        /// `e^x`.
        Exp(f64),
        /// `log1p(u)` for `u` a whole number times a power of two, below
        /// one, times factors.
        Log(Vec<u64>, i64, [(f64, f64); 2]),
    }
    let Poisson {
        log_input,
        full,
        eps,
    } = poisson;
    let (mut exact, mut multiple, mut size, mut pieces) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut stirlings = 0u64;
    for &(x, t) in pairs {
        if log_input {
            exact.push(([-t, x, 1.0, 1.0], 0));
            pieces.push(Piece::Exp(x));
        } else {
            exact.push(([x, 1.0, 1.0, 1.0], 0));
            // `x + eps = 2^k (1 + u)`, `u` exact.
            let sum = Total::of_scaled(&[([x, 1.0, 1.0, 1.0], 0), ([eps, 1.0, 1.0, 1.0], 0)]);
            let (_, limbs, least) = sum.difference();
            let top = limbs.iter().rposition(|&limb| limb != 0).expect("positive");
            let k = least + 64 * top as i32 + 63 - limbs[top].leading_zeros() as i32;
            if k != 0 {
                multiple.push(([-t, f64::from(k), 1.0, 1.0], 0));
                size.push(([t, f64::from(k.abs()), 1.0, 1.0], 0));
            }
            let u = Total::of_scaled(&[
                ([x, 1.0, 1.0, 1.0], -k),
                ([eps, 1.0, 1.0, 1.0], -k),
                ([-1.0, 1.0, 1.0, 1.0], 0),
            ]);
            let (_, limbs, least) = u.difference();
            pieces.push(Piece::Log(limbs, i64::from(least), [(-t, t), (0.0, 0.0)]));
        }
        if full && t > 1.0 {
            // `(t + 1/2) log t - t + log 2 + log1p(π / 2 - 1) / 2`, `log t`
            // as `k log 2 + log1p(u)` for `t = 2^k (1 + u)`.
            let (b, e) = whole(t);
            let k = f64::from(e + 52);
            exact.push(([-t, 1.0, 1.0, 1.0], 0));
            for factor in [t, 0.5] {
                multiple.push(([factor, k, 1.0, 1.0], 0));
                size.push(([factor, k, 1.0, 1.0], 0));
            }
            multiple.push(([1.0, 1.0, 1.0, 1.0], 0));
            size.push(([1.0, 1.0, 1.0, 1.0], 0));
            let u = b - (1 << 52);
            pieces.push(Piece::Log(vec![u], -52, [(t, t), (0.5, 0.5)]));
            stirlings += 1;
        }
        for terms in [&mut exact, &mut multiple, &mut size] {
            fold(terms);
        }
    }
    let wides = |l: usize, reach: i32, put: &mut Put<'_>| {
        for piece in &pieces {
            match *piece {
                Piece::Exp(x) if x < -2980.0 => {
                    // Between zero and 2^-4298: its middle, and all of it
                    // as what it may lack.
                    let tiny = Wide::cut(vec![1], -4299, 1);
                    put(&tiny, &[(1.0, 0)], &[(1.0, -reach)]);
                }
                Piece::Exp(x) => {
                    let e = if x > 0.0 {
                        exp_above(x, l)
                    } else if x == 0.0 {
                        Wide::of(1.0)
                    } else {
                        exp_wide((-x, 0.0), l)
                    };
                    put(&e, &[(1.0, 0)], &[(1.0, 0)]);
                }
                Piece::Log(ref limbs, least, factors) => {
                    let u = Wide::cut(limbs.clone(), least, l + 1);
                    let log = log1p_wide(&u, l);
                    let signed: Vec<_> = factors.iter().map(|&(signed, _)| (signed, 0)).collect();
                    let sizes: Vec<_> = factors.iter().map(|&(_, size)| (size, 0)).collect();
                    put(&log, &signed, &sizes);
                }
            }
        }
        if stirlings > 0 {
            let half = 0.5 * stirlings as f64;
            put(
                &log1p_wide(&half_pi_less_one(l), l),
                &[(half, 0)],
                &[(half, 0)],
            );
        }
    };
    settled_total(&exact, (&multiple, &size), &wides, divisor, quotient)
}
