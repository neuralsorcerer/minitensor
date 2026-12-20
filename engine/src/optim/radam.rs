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
    ops::arithmetic::exact_sum::{AdaptiveStep, Element, Scale, adaptive, rectified},
    ops::arithmetic::rounded_once::two_sum,
    tensor::Tensor,
};
use rustc_hash::FxHashMap;

/// RAdam: Adam with its early steps corrected for a variance nobody has
/// measured yet.
///
/// Adam's adaptive step divides by an estimate of the gradient's second
/// moment. In the first few steps that estimate is built from almost no
/// samples, so its own variance is enormous and the resulting steps are wild
/// -- which is what a linear warmup schedule exists to paper over. RAdam
/// computes how many samples the estimate effectively has and scales the step
/// by the correction that variance implies, so the warmup falls out of the
/// method instead of being tuned into it. Below five effective samples there
/// is no usable estimate at all and it takes a plain, non-adaptive step.
pub struct RAdam {
    groups: ParamGroups,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    /// Exponential moving average of gradients, per parameter
    exp_avg: FxHashMap<TensorId, Tensor>,
    /// Exponential moving average of squared gradients, per parameter
    exp_avg_sq: FxHashMap<TensorId, Tensor>,
    step_count: usize,
    gradient_clipping: GradientClipping,
}

impl RAdam {
    /// Create a new RAdam optimizer with a single parameter group.
    pub fn new(
        learning_rate: Option<f64>,
        beta1: Option<f64>,
        beta2: Option<f64>,
        epsilon: Option<f64>,
        weight_decay: Option<f64>,
    ) -> Self {
        Self {
            groups: {
                let mut g = ParamGroups::new(learning_rate.unwrap_or(0.001));
                g.set_default_weight_decay(weight_decay.unwrap_or(0.0));
                g
            },
            beta1: beta1.unwrap_or(0.9),
            beta2: beta2.unwrap_or(0.999),
            epsilon: epsilon.unwrap_or(1e-8),
            exp_avg: FxHashMap::default(),
            exp_avg_sq: FxHashMap::default(),
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Create a new RAdam optimizer with parameter groups
    pub fn with_param_groups(
        param_groups: Vec<ParameterGroup>,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
    ) -> Self {
        Self {
            groups: ParamGroups::from_groups(param_groups, 0.001),
            beta1,
            beta2,
            epsilon,
            exp_avg: FxHashMap::default(),
            exp_avg_sq: FxHashMap::default(),
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Set gradient clipping
    pub fn with_gradient_clipping(mut self, clipping: GradientClipping) -> Self {
        self.gradient_clipping = clipping;
        self
    }

    /// Get the first-moment decay rate
    pub fn beta1(&self) -> f64 {
        self.beta1
    }

    /// Get the second-moment decay rate
    pub fn beta2(&self) -> f64 {
        self.beta2
    }

    /// Get epsilon value
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Get weight decay coefficient
    pub fn weight_decay(&self) -> f64 {
        self.groups.default_weight_decay()
    }

    /// Set weight decay coefficient
    pub fn set_weight_decay(&mut self, weight_decay: f64) {
        self.groups.set_default_weight_decay(weight_decay);
    }

    fn apply_update(
        &mut self,
        param: &mut Tensor,
        grad: &Tensor,
        lr: f64,
        weight_decay: f64,
    ) -> Result<()> {
        check_param_grad_match(param, grad)?;
        let param_id = param.id();
        let zeros = || Tensor::zeros(param.shape().clone(), param.dtype(), param.device(), false);
        let exp_avg = self.exp_avg.entry(param_id).or_insert_with(zeros);
        let exp_avg_sq = self.exp_avg_sq.entry(param_id).or_insert_with(zeros);

        // Each new value the float nearest its exact formula in the values
        // stored before it, the coefficients read as given, `g' = g + wd p`:
        //
        //     m' = β1 m + (1 - β1) g'
        //     v' = β2 v + (1 - β2) g'^2
        //     p' = p - lr r / (1 - β1^t) m' / (sqrt(v' / (1 - β2^t)) + eps)
        //
        // where the second moment has more than five effective samples, the
        // rectifier `r` (see `exact_sum::Scale::Rectified`), and the plain
        // `p' = p - lr m' / (1 - β1^t)` before that, decided exactly; see
        // `utils::moment` and `exact_sum::adaptive`. Written out in the
        // dtype, a float32 parameter took each coefficient at float32 and
        // every operation rounded.
        let (beta1, beta2) = (self.beta1, self.beta2);
        let (rest1, rest2) = (two_sum(1.0, -beta1), two_sum(1.0, -beta2));
        let t = self.step_count as f64;
        let adaptive_step = rectified(beta2, t);
        let step = if adaptive_step {
            let scales = (Scale::Rectified(beta1, beta2, t), Scale::Bias(beta2, t));
            AdaptiveStep::new(lr, self.epsilon, true, scales)
        } else {
            AdaptiveStep::new(lr, 0.0, false, (Scale::Bias(beta1, t), Scale::One))
        };
        fixed_state_update!("RAdam", param, grad, [exp_avg, exp_avg_sq], [], |p,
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
            let below = if adaptive_step { avg_sq[i].wide() } else { 1.0 };
            let state = (avg[i].wide(), 0.0, 0.0);
            p[i] = adaptive(&[[1.0, x, 1.0]], state, (below, 0.0), &step);
        })
    }
}

impl Optimizer for RAdam {
    fn state_dict(&self, parameters: &[&Tensor]) -> Result<OptimizerState> {
        let mut state = OptimizerState::new(
            "RAdam",
            self.step_count,
            parameters.len(),
            self.learning_rate(),
        );
        save_param_buffers(&mut state, "exp_avg", &self.exp_avg, parameters)?;
        save_param_buffers(&mut state, "exp_avg_sq", &self.exp_avg_sq, parameters)?;
        Ok(state)
    }

    fn load_state_dict(&mut self, parameters: &[&Tensor], state: &OptimizerState) -> Result<()> {
        state.check_compatible("RAdam", parameters)?;
        load_param_buffers(state, "exp_avg", &mut self.exp_avg, parameters)?;
        load_param_buffers(state, "exp_avg_sq", &mut self.exp_avg_sq, parameters)?;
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
            self.apply_update(param, grad, lr, weight_decay)
        })
    }

    fn describe(&self) -> String {
        format!(
            "RAdam(lr={:?}, betas=({}, {}), eps={:?}, weight_decay={:?})",
            self.learning_rate(),
            self.beta1(),
            self.beta2(),
            self.epsilon(),
            self.weight_decay()
        )
    }

    crate::delegate_optimizer_bookkeeping!(groups, step_count);
}
