// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::optimizer::{
    GradientClipping, Optimizer, ParamGroups, ParameterGroup, check_param_grad_match,
};
use super::utils::{
    fixed_state_update, load_param_buffers, moment, save_param_buffers, step_each_parameter,
};
use crate::serialization::OptimizerState;
use crate::{
    autograd::TensorId,
    error::Result,
    ops::arithmetic::exact_sum::{
        AdaptiveStep, Element, Nesterov, Scale, nesterov, scheduled_product,
    },
    ops::arithmetic::rounded_once::two_sum,
    tensor::Tensor,
};
use rustc_hash::FxHashMap;

/// NAdam (Dozat, 2016): Adam with Nesterov momentum.
///
/// Plain Adam corrects the first moment by dividing out `1 - beta1^t`. Nesterov
/// momentum instead looks ahead — the step uses the momentum the *next* iterate
/// will carry rather than the current one, so it starts decelerating before it
/// overshoots rather than after.
///
/// The momentum coefficient is scheduled rather than fixed:
///
/// ```text
/// mu_t = beta1 * (1 - 0.5 * 0.96^(t * momentum_decay))
/// ```
///
/// which starts near `beta1 / 2` and rises toward `beta1`, damping the first few
/// steps while the moment estimates are still poor. The running product of every
/// `mu` so far replaces Adam's `beta1^t` in the bias correction, so it is kept as
/// optimizer state rather than recomputed.
///
/// Every stored value -- the moments, the parameter and the running product --
/// is the float nearest its exact formula in the values stored before it, with
/// `0.96^(t * momentum_decay)` taken to as many digits as that needs.
pub struct NAdam {
    /// Parameter groups, their reverse index, and the defaults for a
    /// parameter in none of them.
    groups: ParamGroups,
    /// Exponential decay rate for the first moment
    beta1: f64,
    /// Exponential decay rate for the second moment
    beta2: f64,
    /// Epsilon for numerical stability
    epsilon: f64,
    /// Controls how quickly the momentum schedule rises toward `beta1`
    momentum_decay: f64,
    /// First moment estimates
    m: FxHashMap<TensorId, Tensor>,
    /// Second moment estimates
    v: FxHashMap<TensorId, Tensor>,
    /// Running product of the momentum schedule, `prod_{i<=t} mu_i`
    mu_product: f64,
    /// Current step count
    step_count: usize,
    /// Gradient clipping configuration
    gradient_clipping: GradientClipping,
}

impl NAdam {
    /// Create a new NAdam optimizer with a single parameter group.
    pub fn new(
        learning_rate: f64,
        beta1: Option<f64>,
        beta2: Option<f64>,
        epsilon: Option<f64>,
        weight_decay: Option<f64>,
        momentum_decay: Option<f64>,
    ) -> Self {
        Self {
            groups: {
                let mut g = ParamGroups::new(learning_rate);
                g.set_default_weight_decay(weight_decay.unwrap_or(0.0));
                g
            },
            beta1: beta1.unwrap_or(0.9),
            beta2: beta2.unwrap_or(0.999),
            epsilon: epsilon.unwrap_or(1e-8),
            momentum_decay: momentum_decay.unwrap_or(0.004),
            m: FxHashMap::default(),
            v: FxHashMap::default(),
            mu_product: 1.0,
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Create a new NAdam optimizer with parameter groups
    pub fn with_param_groups(param_groups: Vec<ParameterGroup>, beta1: f64, beta2: f64) -> Self {
        Self {
            groups: ParamGroups::from_groups(param_groups, 0.002),
            beta1,
            beta2,
            epsilon: 1e-8,
            momentum_decay: 0.004,
            m: FxHashMap::default(),
            v: FxHashMap::default(),
            mu_product: 1.0,
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Set gradient clipping
    pub fn with_gradient_clipping(mut self, clipping: GradientClipping) -> Self {
        self.gradient_clipping = clipping;
        self
    }

    pub fn beta1(&self) -> f64 {
        self.beta1
    }

    pub fn beta2(&self) -> f64 {
        self.beta2
    }

    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn weight_decay(&self) -> f64 {
        self.groups.default_weight_decay()
    }

    pub fn momentum_decay(&self) -> f64 {
        self.momentum_decay
    }

    /// Advance the momentum schedule by one step and return this step's terms:
    /// the running product of every `mu` so far, the float64 nearest the one
    /// stored before it times this step's `mu`, and the coefficients the step
    /// takes from it.
    ///
    /// The product accumulates across steps, so this must be called exactly once
    /// per `step` — never per parameter, or parameters later in the list would
    /// each see a further-advanced schedule.
    fn advance_schedule(&mut self) -> Nesterov {
        let t = self.step_count as f64;
        self.mu_product = scheduled_product(self.mu_product, self.beta1, self.momentum_decay, t);
        Nesterov::new(self.beta1, self.momentum_decay, t, self.mu_product)
    }

    /// Apply the NAdam update to one parameter
    fn apply_nadam_update(
        &mut self,
        param: &mut Tensor,
        grad: &Tensor,
        lr: f64,
        weight_decay: f64,
        schedule: &Nesterov,
    ) -> Result<()> {
        check_param_grad_match(param, grad)?;
        let param_id = param.id();
        let zeros = || Tensor::zeros(param.shape().clone(), param.dtype(), param.device(), false);
        let exp_avg = self.m.entry(param_id).or_insert_with(zeros);
        let exp_avg_sq = self.v.entry(param_id).or_insert_with(zeros);

        // Each new value the float nearest its exact formula in the values
        // stored before it, the coefficients read as given, `g' = g + wd p`:
        //
        //     m' = β1 m + (1 - β1) g'
        //     v' = β2 v + (1 - β2) g'^2
        //     p' = p - lr (a g' + b m') / (sqrt(v' / (1 - β2^t)) + eps)
        //
        // the gradient and the momentum scaled apart -- what makes this
        // Nesterov rather than plain Adam -- by the schedule's `a` and `b`
        // (see `exact_sum::Nesterov`); see `utils::moment` and
        // `exact_sum::nesterov`. Written out in the dtype, a float32
        // parameter took each coefficient at float32 and every operation
        // rounded.
        let (beta1, beta2) = (self.beta1, self.beta2);
        let (rest1, rest2) = (two_sum(1.0, -beta1), two_sum(1.0, -beta2));
        let t = self.step_count as f64;
        let scales = (Scale::One, Scale::Bias(beta2, t));
        let step = AdaptiveStep::new(lr, self.epsilon, true, scales);
        let schedule = *schedule;
        fixed_state_update!("NAdam", param, grad, [exp_avg, exp_avg_sq], [], |p,
                                                                              g,
                                                                              i,
                                                                              [
            avg,
            avg_sq,
        ]| {
            let (x, d) = (p[i].wide(), g[i].wide());
            let gradient = (d, weight_decay, x);
            avg[i] = moment::<_, false>((beta1, rest1), avg[i].wide(), gradient, false);
            avg_sq[i] = moment::<_, false>((beta2, rest2), avg_sq[i].wide(), gradient, true);
            let moments = (avg[i].wide(), avg_sq[i].wide());
            p[i] = nesterov(x, (d, weight_decay), moments, &step, &schedule);
        })
    }
}

impl Optimizer for NAdam {
    /// `mu_product` is the running product of the momentum schedule. It is not
    /// derivable from `step_count` alone -- the schedule depends on
    /// `momentum_decay`, which a resumed optimizer may have been constructed
    /// with differently -- so it is saved rather than recomputed.
    fn state_dict(&self, parameters: &[&Tensor]) -> Result<OptimizerState> {
        let mut state = OptimizerState::new(
            "NAdam",
            self.step_count,
            parameters.len(),
            self.learning_rate(),
        );
        save_param_buffers(&mut state, "exp_avg", &self.m, parameters)?;
        save_param_buffers(&mut state, "exp_avg_sq", &self.v, parameters)?;
        state
            .scalars
            .insert("mu_product".to_string(), self.mu_product);
        Ok(state)
    }

    fn load_state_dict(&mut self, parameters: &[&Tensor], state: &OptimizerState) -> Result<()> {
        state.check_compatible("NAdam", parameters)?;
        load_param_buffers(state, "exp_avg", &mut self.m, parameters)?;
        load_param_buffers(state, "exp_avg_sq", &mut self.v, parameters)?;
        self.mu_product = state.scalars.get("mu_product").copied().unwrap_or(1.0);
        self.step_count = state.step_count;
        if let Some(lr) = state.learning_rate() {
            self.set_learning_rate(lr);
        }
        Ok(())
    }

    fn step(&mut self, parameters: &mut [&mut Tensor]) -> Result<()> {
        self.clip_gradients(parameters, &self.gradient_clipping)?;
        self.step_count += 1;
        // Per step, not per parameter: the momentum schedule advances once and
        // every parameter sees the same coefficients.
        let schedule = self.advance_schedule();

        step_each_parameter(parameters, |param, grad| {
            let lr = self.groups.lr(param.id());
            let weight_decay = self.groups.weight_decay(param.id());
            self.apply_nadam_update(param, grad, lr, weight_decay, &schedule)
        })
    }

    fn describe(&self) -> String {
        format!(
            "NAdam(lr={:?}, betas=({}, {}), eps={:?}, momentum_decay={:?})",
            self.learning_rate(),
            self.beta1(),
            self.beta2(),
            self.epsilon(),
            self.momentum_decay()
        )
    }

    crate::delegate_optimizer_bookkeeping!(groups, step_count);
}
