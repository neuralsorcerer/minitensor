// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::optimizer::{
    GradientClipping, Optimizer, ParamGroups, ParameterGroup, check_param_grad_match,
};
use super::utils::{load_param_buffers, save_param_buffers, step_each_parameter};
use crate::serialization::OptimizerState;
use crate::{
    autograd::TensorId,
    error::Result,
    ops::arithmetic::exact_sum::{Element, Output, Term, terms_lane, terms_rounded},
    ops::map::{PAR_CHUNK, PAR_THRESHOLD, par_param_update},
    tensor::Tensor,
};
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;

/// SGD optimizer with momentum support and parameter groups
pub struct SGD {
    /// Parameter groups, their reverse index, and the defaults for a
    /// parameter in none of them.
    groups: ParamGroups,
    /// Momentum coefficient
    momentum: f64,
    /// Dampening for momentum
    dampening: f64,
    /// Whether to use Nesterov momentum
    nesterov: bool,
    /// Velocity buffers for momentum
    velocity: FxHashMap<TensorId, Tensor>,
    /// Current step count
    step_count: usize,
    /// Gradient clipping configuration
    gradient_clipping: GradientClipping,
}

impl SGD {
    /// Create a new SGD optimizer with single parameter group
    pub fn new(learning_rate: f64, momentum: Option<f64>, weight_decay: Option<f64>) -> Self {
        let mut groups = ParamGroups::new(learning_rate);
        groups.set_default_weight_decay(weight_decay.unwrap_or(0.0));
        Self {
            groups,
            momentum: momentum.unwrap_or(0.0),
            dampening: 0.0,
            nesterov: false,
            velocity: FxHashMap::default(),
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Create a new SGD optimizer with parameter groups
    pub fn with_param_groups(param_groups: Vec<ParameterGroup>, momentum: f64) -> Self {
        Self {
            groups: ParamGroups::from_groups(param_groups, 0.001),
            momentum,
            dampening: 0.0,
            nesterov: false,
            velocity: FxHashMap::default(),
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Set dampening for momentum
    pub fn with_dampening(mut self, dampening: f64) -> Self {
        self.dampening = dampening;
        self
    }

    /// Enable Nesterov momentum
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Set gradient clipping
    pub fn with_gradient_clipping(mut self, clipping: GradientClipping) -> Self {
        self.gradient_clipping = clipping;
        self
    }

    /// Get momentum coefficient
    pub fn momentum(&self) -> f64 {
        self.momentum
    }

    /// Set momentum coefficient
    pub fn set_momentum(&mut self, momentum: f64) {
        self.momentum = momentum;
    }

    /// Get weight decay coefficient
    pub fn weight_decay(&self) -> f64 {
        self.groups.default_weight_decay()
    }

    /// Set weight decay coefficient
    pub fn set_weight_decay(&mut self, weight_decay: f64) {
        self.groups.set_default_weight_decay(weight_decay);
    }

    /// Get the momentum dampening coefficient
    pub fn dampening(&self) -> f64 {
        self.dampening
    }

    /// Check if using Nesterov momentum
    pub fn is_nesterov(&self) -> bool {
        self.nesterov
    }

    /// Apply simple SGD update without momentum and optional weight decay
    fn apply_simple_update(
        &mut self,
        param: &mut Tensor,
        grad: &Tensor,
        lr: f64,
        weight_decay: f64,
    ) -> Result<()> {
        check_param_grad_match(param, grad)?;
        let coefficients = Coefficients::new(lr, weight_decay, 0.0, 0.0);
        update_parameter(param, grad, None, &coefficients, (false, false))
    }

    /// Apply momentum-based SGD update
    fn apply_momentum_update(
        &mut self,
        param: &mut Tensor,
        grad: &Tensor,
        lr: f64,
        weight_decay: f64,
    ) -> Result<()> {
        check_param_grad_match(param, grad)?;

        let param_id = param.id();

        // Get or create velocity buffer. `is_new` marks a freshly created (or
        // reset) buffer: on that first step the momentum buffer is the
        // gradient itself (`buf = grad.clone()`), applying the
        // `(1 - dampening)` factor only from the second step onward. Tracking
        // this keeps the first step undamped.
        let (velocity, is_new) = match self.velocity.entry(param_id) {
            Entry::Occupied(mut entry) => {
                let needs_reset = entry.get().shape() != param.shape()
                    || entry.get().dtype() != param.dtype()
                    || entry.get().device() != param.device();
                if needs_reset {
                    entry.insert(Tensor::zeros(
                        param.shape().clone(),
                        param.dtype(),
                        param.device(),
                        false,
                    ));
                }
                (entry.into_mut(), needs_reset)
            }
            Entry::Vacant(entry) => (
                entry.insert(Tensor::zeros(
                    param.shape().clone(),
                    param.dtype(),
                    param.device(),
                    false,
                )),
                true,
            ),
        };

        let coefficients = Coefficients::new(lr, weight_decay, self.momentum, self.dampening);
        update_parameter(
            param,
            grad,
            Some(velocity),
            &coefficients,
            (is_new, self.nesterov),
        )?;
        Ok(())
    }
}

/// SGD's coefficients, read as given: a float32 parameter took each at
/// float32 first, `lr = 0.1` as `0.100000001`.
#[derive(Clone, Copy)]
struct Coefficients {
    lr: f64,
    weight_decay: f64,
    momentum: f64,
    /// `1 - dampening` as a two-sum's pair, which holds it exactly.
    undamped: (f64, f64),
}

impl Coefficients {
    fn new(lr: f64, weight_decay: f64, momentum: f64, dampening: f64) -> Self {
        Self {
            lr,
            weight_decay,
            momentum,
            undamped: crate::ops::arithmetic::rounded_once::two_sum(1.0, -dampening),
        }
    }
}

/// One step of a parameter, float32 or float64, and of its velocity where it
/// has one: each new value the float nearest its exact formula in the values
/// stored before it, see [`step_elements`]. Below the element threshold on
/// the calling thread, and across the pool above it.
fn update_parameter(
    param: &mut Tensor,
    grad: &Tensor,
    velocity: Option<&mut Tensor>,
    coefficients: &Coefficients,
    flags: (bool, bool),
) -> Result<()> {
    fn run<T: Element + Output>(
        p: &mut [T],
        g: &[T],
        v: Option<&mut [T]>,
        coefficients: &Coefficients,
        flags: (bool, bool),
    ) {
        let step = |p: &mut [T], g: &[T], state: &mut [&mut [T]]| {
            let v = state.first_mut().map(|v| &mut **v);
            step_slices(p, g, v, coefficients, flags);
        };
        let mut state: Vec<&mut [T]> = v.into_iter().collect();
        if p.len() < PAR_THRESHOLD {
            step(p, g, &mut state);
        } else {
            par_param_update(p, g, &mut state, PAR_CHUNK, &step);
        }
    }
    let unreadable = || {
        crate::error::MinitensorError::invalid_operation(
            "SGD only supports float32/float64 tensors",
        )
    };
    match param.dtype() {
        crate::tensor::DataType::Float32 => {
            let v = match velocity {
                Some(v) => Some(v.data_mut().as_f32_slice_mut().ok_or_else(unreadable)?),
                None => None,
            };
            let g = grad.data().as_f32_slice().ok_or_else(unreadable)?;
            let p = param.data_mut().as_f32_slice_mut().ok_or_else(unreadable)?;
            run(p, g, v, coefficients, flags);
        }
        crate::tensor::DataType::Float64 => {
            let v = match velocity {
                Some(v) => Some(v.data_mut().as_f64_slice_mut().ok_or_else(unreadable)?),
                None => None,
            };
            let g = grad.data().as_f64_slice().ok_or_else(unreadable)?;
            let p = param.data_mut().as_f64_slice_mut().ok_or_else(unreadable)?;
            run(p, g, v, coefficients, flags);
        }
        _ => return Err(unreadable()),
    }
    Ok(())
}

/// [`step_elements`] in the widest build the CPU runs: built with AVX2 and
/// fused multiply-adds on an x86-64 that has them, where its runs of lanes
/// vectorize, and on one without, each element settled on its own -- the
/// same values, more slowly, without a second build of the runs.
fn step_slices<T: Element + Output>(
    p: &mut [T],
    g: &[T],
    v: Option<&mut [T]>,
    coefficients: &Coefficients,
    flags: (bool, bool),
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn fused<T: Element + Output>(
            p: &mut [T],
            g: &[T],
            v: Option<&mut [T]>,
            coefficients: &Coefficients,
            flags: (bool, bool),
        ) {
            step_elements::<T, true>(p, g, v, coefficients, flags);
        }
        if crate::ops::simd::simd_capabilities().avx2_fma {
            // SAFETY: avx2 and fma were detected on this CPU.
            return unsafe { fused(p, g, v, coefficients, flags) };
        }
        step_each(p, g, v, coefficients, flags);
    }
    #[cfg(not(target_arch = "x86_64"))]
    step_elements::<T, { cfg!(target_arch = "aarch64") }>(p, g, v, coefficients, flags);
}

/// [`step_elements`] an element at a time, each value settled on its own.
#[cfg(target_arch = "x86_64")]
fn step_each<T: Element + Output>(
    p: &mut [T],
    g: &[T],
    v: Option<&mut [T]>,
    coefficients: &Coefficients,
    flags: (bool, bool),
) {
    let plan = Plan::of(coefficients, v.is_some(), flags);
    match v {
        None => {
            for (p, &g) in p.iter_mut().zip(g) {
                let terms = parameter_terms(&plan, p.wide(), g.wide(), 0.0);
                *p = terms_rounded::<T, false>(&terms);
            }
        }
        Some(v) => {
            for ((p, &g), v) in p.iter_mut().zip(g).zip(v.iter_mut()) {
                let (x, d) = (p.wide(), g.wide());
                *v = terms_rounded::<T, false>(&velocity_terms(&plan, x, d, v.widen()));
                *p = terms_rounded::<T, false>(&parameter_terms(&plan, x, d, v.widen()));
            }
        }
    }
}

/// One step over a parameter's elements, each new value the float nearest
/// its exact formula in the values stored before it, with `g` the gradient,
/// `d` the dampening and `w` the weight decay:
///
/// ```text
/// v' = mu v + (1 - d)(g + w p)     (g + w p on the velocity's first step)
/// p' = p - lr v'                   (p - lr (g + w p) - lr mu v' with Nesterov)
/// p' = p - lr (g + w p)            (without momentum)
/// ```
///
/// Each is a short sum of products rounded once; see
/// `exact_sum::terms_lane`. Written out in the dtype, the decayed gradient,
/// the velocity's two products and their sum, and the step and its
/// difference had each rounded. A zero weight decay has no term at all, and
/// a sum that is exactly zero is negative only where every product in it,
/// as written above with the parentheses multiplied out, is a negative
/// zero. A run of elements at a time without a branch, and only the
/// elements the bounds leave open again, from pairs and then in whole
/// numbers.
#[inline(always)]
fn step_elements<T: Element + Output, const FMA: bool>(
    p: &mut [T],
    g: &[T],
    v: Option<&mut [T]>,
    coefficients: &Coefficients,
    (is_new, nesterov): (bool, bool),
) {
    let plan = Plan::of(coefficients, v.is_some(), (is_new, nesterov));
    match v {
        None => run::<T, FMA, false>(p, g, &mut [], &plan),
        Some(v) => run::<T, FMA, true>(p, g, v, &plan),
    }
}

/// The coefficients of one step's terms, chosen for every element at once.
#[derive(Clone, Copy)]
struct Plan {
    /// `mu`, as the first two factors of the old velocity's term.
    old: Term,
    /// `1 - d` as a pair, or one on the velocity's first step.
    damped: (f64, f64),
    weight_decay: f64,
    /// Whether the weight decay is other than zero: a zero one adds
    /// nothing, not even the `0 · p` that would make an infinite parameter
    /// NaN.
    decays: bool,
    /// Whether the parameter takes `lr` times the decayed gradient.
    decayed: bool,
    lr: f64,
    /// The first two factors of the new velocity's term in the parameter.
    velocity: Term,
}

impl Plan {
    /// The terms one step takes, with a velocity where `momentum`.
    fn of(coefficients: &Coefficients, momentum: bool, (is_new, nesterov): (bool, bool)) -> Self {
        let Coefficients {
            lr,
            weight_decay,
            momentum: mu,
            undamped,
        } = *coefficients;
        // Each formula as terms chosen once for every element: a term the
        // step does not have is `-0 · 1 · 1`, which changes no sum, a zero
        // included.
        Self {
            // The old velocity times `mu`, and the decayed gradient times
            // `1 - d` -- or alone, on the first step.
            old: if is_new { NONE } else { [mu, 1.0, 1.0] },
            damped: if is_new { (1.0, 0.0) } else { undamped },
            weight_decay,
            decays: weight_decay != 0.0,
            // The parameter less `lr` times the decayed gradient, without
            // momentum and with Nesterov's, and less `lr` times the new
            // velocity -- times `mu` with Nesterov's.
            decayed: !momentum || nesterov,
            lr,
            velocity: match (momentum, nesterov) {
                (false, _) => NONE,
                (true, false) => [-lr, 1.0, 1.0],
                (true, true) => [-lr, mu, 1.0],
            },
        }
    }
}

/// The terms of the new velocity from the parameter `x`, the gradient `d`
/// and the old velocity.
#[inline(always)]
fn velocity_terms(plan: &Plan, x: f64, d: f64, old: f64) -> [Term; 5] {
    let ((high, low), w) = (plan.damped, plan.weight_decay);
    let [mu, one, _] = plan.old;
    let decay = |term: Term| if plan.decays { term } else { NONE };
    // The low part of `1 - d`, zero but for a dampening it cannot hold, takes
    // a second term beside the high part's; where a factor of it is zero, so
    // is the high part's term, and it is left out, so that a velocity of
    // zeros is signed by the terms as written.
    let part = |term: Term| if term.contains(&0.0) { NONE } else { term };
    [
        [mu, one, old],
        [high, d, 1.0],
        part([low, d, 1.0]),
        decay([high, w, x]),
        decay(part([low, w, x])),
    ]
}

/// The terms of the new parameter, with `u` the new velocity.
#[inline(always)]
fn parameter_terms(plan: &Plan, x: f64, d: f64, u: f64) -> [Term; 4] {
    let (lr, w) = (plan.lr, plan.weight_decay);
    let decayed = |term: Term| if plan.decayed { term } else { NONE };
    let decay = |term: Term| if plan.decays { term } else { NONE };
    let [rate, mu, _] = plan.velocity;
    [
        [x, 1.0, 1.0],
        decayed([-lr, d, 1.0]),
        decayed(decay([-lr, w, x])),
        [rate, mu, u],
    ]
}

/// A term that is not there.
const NONE: Term = [-0.0, 1.0, 1.0];

/// [`step_elements`] with or without a velocity: a run of elements at a
/// time without a branch, and a run that holds one the bounds leave open
/// again for those elements.
#[inline(always)]
fn run<T: Element + Output, const FMA: bool, const MOMENTUM: bool>(
    p: &mut [T],
    g: &[T],
    v: &mut [T],
    plan: &Plan,
) {
    const RUN: usize = 64;
    let zeros = [T::narrow(0.0); RUN];
    let (mut fresh_p, mut fresh_v) = ([T::narrow(0.0); RUN], [T::narrow(0.0); RUN]);
    let mut settled = [(true, true); RUN];
    let mut start = 0;
    while start < p.len() {
        let end = (start + RUN).min(p.len());
        let len = end - start;
        let (old_p, old_g) = (&p[start..end], &g[start..end]);
        let old_v = if MOMENTUM {
            &v[start..end]
        } else {
            &zeros[..len]
        };
        let mut open = false;
        let fresh = fresh_p
            .iter_mut()
            .zip(fresh_v.iter_mut())
            .zip(settled.iter_mut());
        for (((next, velocity), flags), ((&x, &d), &u)) in
            fresh.zip(old_p.iter().zip(old_g).zip(old_v))
        {
            let (x, d) = (x.wide(), d.wide());
            let (u, clear_v) = if MOMENTUM {
                terms_lane::<T, FMA>(&velocity_terms(plan, x, d, u.widen()))
            } else {
                (u, true)
            };
            let terms = parameter_terms(plan, x, d, u.widen());
            let (value, clear_p) = terms_lane::<T, FMA>(&terms);
            (*next, *velocity, *flags) = (value, u, (clear_v, clear_p));
            open |= !(clear_v & clear_p);
        }
        if open {
            // Only the elements the bounds left open, each from the values
            // stored before it: the velocity again where it was open, and
            // the parameter from whichever velocity stands.
            let fresh = fresh_p.iter_mut().zip(fresh_v.iter_mut()).zip(&settled);
            for (((next, velocity), &(clear_v, clear_p)), ((&x, &d), &u)) in
                fresh.zip(old_p.iter().zip(old_g).zip(old_v))
            {
                if clear_v & clear_p {
                    continue;
                }
                let (x, d) = (x.wide(), d.wide());
                if !clear_v {
                    let terms = velocity_terms(plan, x, d, u.widen());
                    *velocity = terms_rounded::<T, FMA>(&terms);
                }
                let terms = parameter_terms(plan, x, d, velocity.widen());
                *next = terms_rounded::<T, FMA>(&terms);
            }
        }
        p[start..end].copy_from_slice(&fresh_p[..len]);
        if MOMENTUM {
            v[start..end].copy_from_slice(&fresh_v[..len]);
        }
        start = end;
    }
}

impl Optimizer for SGD {
    fn state_dict(&self, parameters: &[&Tensor]) -> Result<OptimizerState> {
        let mut state = OptimizerState::new(
            "SGD",
            self.step_count,
            parameters.len(),
            self.learning_rate(),
        );
        save_param_buffers(&mut state, "momentum_buffer", &self.velocity, parameters)?;
        Ok(state)
    }

    fn load_state_dict(&mut self, parameters: &[&Tensor], state: &OptimizerState) -> Result<()> {
        state.check_compatible("SGD", parameters)?;
        load_param_buffers(state, "momentum_buffer", &mut self.velocity, parameters)?;
        self.step_count = state.step_count;
        if let Some(lr) = state.learning_rate() {
            self.set_learning_rate(lr);
        }
        Ok(())
    }

    fn step(&mut self, parameters: &mut [&mut Tensor]) -> Result<()> {
        self.clip_gradients(parameters, &self.gradient_clipping)?;
        self.step_count += 1;

        step_each_parameter(parameters, |param, grad| {
            let lr = self.groups.lr(param.id());
            let weight_decay = self.groups.weight_decay(param.id());
            if self.momentum > 0.0 {
                self.apply_momentum_update(param, grad, lr, weight_decay)
            } else {
                // `param -= lr * grad`, with no buffer to carry between steps.
                self.apply_simple_update(param, grad, lr, weight_decay)
            }
        })
    }

    fn describe(&self) -> String {
        format!(
            "SGD(lr={:?}, momentum={:?}, dampening={:?}, weight_decay={:?}, nesterov={})",
            self.learning_rate(),
            self.momentum(),
            self.dampening(),
            self.weight_decay(),
            super::optimizer::py_bool(self.is_nesterov())
        )
    }

    crate::delegate_optimizer_bookkeeping!(groups, step_count);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of every size and sign, zeros of both signs among them, and a
    /// float32 grid's worth of ties near `1 / 100`.
    fn values(count: usize, mut state: u64) -> Vec<f64> {
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..count)
            .map(|i| match i % 11 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::from(f32::from_bits(next() as u32 & 0x7f7f_ffff)),
                _ => {
                    let unit = (next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                    unit * 2f64.powi((next() % 20) as i32 - 10)
                }
            })
            .collect()
    }

    /// The runs, settled by bounds a run at a time, and each element
    /// settled on its own agree to the bit, at every kind of step.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn the_runs_and_the_elements_agree() {
        let settings = [
            (0.01, 0.0, 0.0, 0.0, (false, false)),
            (0.1, 1e-4, 0.0, 0.0, (false, false)),
            (0.01, 1e-4, 0.9, 0.0, (true, false)),
            (0.01, 1e-4, 0.9, 0.0, (false, false)),
            (0.05, 5e-4, 0.9, 0.1, (false, false)),
            (0.01, 1e-2, 0.9, 0.0, (true, true)),
            (0.3, 0.0, 0.5, 0.25, (false, true)),
        ];
        for (k, &(lr, decay, momentum, dampening, flags)) in settings.iter().enumerate() {
            let c = Coefficients::new(lr, decay, momentum, dampening);
            let (p, g, v) = (
                values(3000, 7 + k as u64),
                values(3000, 99),
                values(3000, 5),
            );
            macro_rules! agree {
                ($t:ty) => {{
                    let narrow =
                        |values: &[f64]| values.iter().map(|&x| x as $t).collect::<Vec<$t>>();
                    let (mut p1, g, mut v1) = (narrow(&p), narrow(&g), narrow(&v));
                    let (mut p2, mut v2) = (p1.clone(), v1.clone());
                    let with = momentum > 0.0;
                    step_slices(&mut p1, &g, with.then_some(&mut v1[..]), &c, flags);
                    step_each(&mut p2, &g, with.then_some(&mut v2[..]), &c, flags);
                    let bits =
                        |values: &[$t]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&p1),
                        bits(&p2),
                        "{} parameters, setting {k}",
                        stringify!($t)
                    );
                    assert_eq!(
                        bits(&v1),
                        bits(&v2),
                        "{} velocities, setting {k}",
                        stringify!($t)
                    );
                }};
            }
            agree!(f32);
            agree!(f64);
        }
    }
}
