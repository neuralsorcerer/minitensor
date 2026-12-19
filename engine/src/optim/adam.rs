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
    ops::arithmetic::exact_sum::{
        AdamStep, Element, Output, Term, adam_parameter, terms_lane, terms_rounded,
    },
    ops::map::{PAR_CHUNK, PAR_THRESHOLD, par_param_update},
    tensor::Tensor,
};
use rustc_hash::FxHashMap;

/// Adam optimizer with bias correction and parameter groups
pub struct Adam {
    /// Parameter groups, their reverse index, and the defaults for a
    /// parameter in none of them.
    groups: ParamGroups,
    /// Beta1 coefficient for first moment estimates
    beta1: f64,
    /// Beta2 coefficient for second moment estimates
    beta2: f64,
    /// Epsilon for numerical stability
    epsilon: f64,
    /// Whether to use AMSGrad variant
    amsgrad: bool,
    /// Whether to use decoupled weight decay (AdamW)
    decoupled_weight_decay: bool,
    /// First moment estimates
    m: FxHashMap<TensorId, Tensor>,
    /// Second moment estimates
    v: FxHashMap<TensorId, Tensor>,
    /// Maximum second moment estimates (for AMSGrad)
    v_hat: FxHashMap<TensorId, Tensor>,
    /// Current step count
    step_count: usize,
    /// Gradient clipping configuration
    gradient_clipping: GradientClipping,
}

impl Adam {
    /// Create a new Adam optimizer with single parameter group
    pub fn new(
        learning_rate: f64,
        beta1: Option<f64>,
        beta2: Option<f64>,
        epsilon: Option<f64>,
        weight_decay: Option<f64>,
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
            amsgrad: false,
            decoupled_weight_decay: false,
            m: FxHashMap::default(),
            v: FxHashMap::default(),
            v_hat: FxHashMap::default(),
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Create a new Adam optimizer with parameter groups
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
            amsgrad: false,
            decoupled_weight_decay: false,
            m: FxHashMap::default(),
            v: FxHashMap::default(),
            v_hat: FxHashMap::default(),
            step_count: 0,
            gradient_clipping: GradientClipping::default(),
        }
    }

    /// Enable AMSGrad variant
    pub fn with_amsgrad(mut self, amsgrad: bool) -> Self {
        self.amsgrad = amsgrad;
        self
    }

    /// Set gradient clipping
    pub fn with_gradient_clipping(mut self, clipping: GradientClipping) -> Self {
        self.gradient_clipping = clipping;
        self
    }

    /// Which algorithm a checkpoint written by this optimizer belongs to.
    ///
    /// AdamW shares Adam's buffer layout but not its update rule -- decoupled
    /// weight decay is applied to the parameter rather than folded into the
    /// gradient -- so resuming one from the other's checkpoint would silently
    /// continue a different optimisation.
    fn algorithm_name(&self) -> &'static str {
        if self.decoupled_weight_decay {
            "AdamW"
        } else {
            "Adam"
        }
    }

    /// Enable or disable decoupled weight decay (AdamW)
    pub fn with_decoupled_weight_decay(mut self, enabled: bool) -> Self {
        self.decoupled_weight_decay = enabled;
        self
    }

    /// Get beta1 coefficient
    pub fn beta1(&self) -> f64 {
        self.beta1
    }

    /// Set beta1 coefficient
    pub fn set_beta1(&mut self, beta1: f64) {
        self.beta1 = beta1;
    }

    /// Get beta2 coefficient
    pub fn beta2(&self) -> f64 {
        self.beta2
    }

    /// Set beta2 coefficient
    pub fn set_beta2(&mut self, beta2: f64) {
        self.beta2 = beta2;
    }

    /// Get epsilon value
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Set epsilon value
    pub fn set_epsilon(&mut self, epsilon: f64) {
        self.epsilon = epsilon;
    }

    /// Get weight decay coefficient
    pub fn weight_decay(&self) -> f64 {
        self.groups.default_weight_decay()
    }

    /// Set weight decay coefficient
    pub fn set_weight_decay(&mut self, weight_decay: f64) {
        self.groups.set_default_weight_decay(weight_decay);
    }

    /// Check if using AMSGrad
    pub fn is_amsgrad(&self) -> bool {
        self.amsgrad
    }

    /// Check if decoupled weight decay is enabled
    pub fn is_decoupled_weight_decay(&self) -> bool {
        self.decoupled_weight_decay
    }

    /// Apply Adam optimization update
    fn apply_adam_update(
        &mut self,
        param: &mut Tensor,
        grad: &Tensor,
        lr: f64,
        weight_decay: f64,
    ) -> Result<()> {
        let param_id = param.id();

        // Get or create first moment estimate (m)
        let m = self.m.entry(param_id).or_insert_with(|| {
            Tensor::zeros(param.shape().clone(), param.dtype(), param.device(), false)
        });

        // Get or create second moment estimate (v)
        let v = self.v.entry(param_id).or_insert_with(|| {
            Tensor::zeros(param.shape().clone(), param.dtype(), param.device(), false)
        });

        // Get or create max second moment estimate (v_hat) for AMSGrad
        let v_hat_opt = if self.amsgrad {
            Some(self.v_hat.entry(param_id).or_insert_with(|| {
                Tensor::zeros(param.shape().clone(), param.dtype(), param.device(), false)
            }))
        } else {
            None
        };

        check_param_grad_match(param, grad)?;
        let decoupled = self.decoupled_weight_decay && weight_decay != 0.0;
        let (coupled, decay) = if decoupled {
            (0.0, weight_decay)
        } else {
            (weight_decay, 0.0)
        };
        let moments = Moments::new(self.beta1, self.beta2, coupled);
        let step = AdamStep::new(
            (lr, self.epsilon, decay),
            (self.beta1, self.beta2),
            self.step_count as u64,
        );
        let setting = (moments, step);

        fn run<T: Element + Output>(
            p: &mut [T],
            g: &[T],
            mut state: Vec<&mut [T]>,
            setting: &(Moments, AdamStep),
        ) {
            let chunk = |p: &mut [T], g: &[T], state: &mut [&mut [T]]| {
                let (moments, rest) = state.split_at_mut(2);
                let [m, v] = moments else {
                    unreachable!("two moment buffers")
                };
                let largest = rest.first_mut().map(|largest| &mut **largest);
                adam_slices(p, g, (m, v, largest), setting);
            };
            if p.len() < PAR_THRESHOLD {
                chunk(p, g, &mut state);
            } else {
                par_param_update(p, g, &mut state, PAR_CHUNK, &chunk);
            }
        }
        let unreadable = || {
            crate::error::MinitensorError::invalid_operation(
                "Adam only supports float32/float64 tensors",
            )
        };
        macro_rules! arm {
            ($read:ident, $write:ident) => {{
                let mut state = vec![
                    m.data_mut().$write().ok_or_else(unreadable)?,
                    v.data_mut().$write().ok_or_else(unreadable)?,
                ];
                if let Some(largest) = v_hat_opt {
                    state.push(largest.data_mut().$write().ok_or_else(unreadable)?);
                }
                let g = grad.data().$read().ok_or_else(unreadable)?;
                let p = param.data_mut().$write().ok_or_else(unreadable)?;
                run(p, g, state, &setting);
            }};
        }
        match param.dtype() {
            crate::tensor::DataType::Float32 => arm!(as_f32_slice, as_f32_slice_mut),
            crate::tensor::DataType::Float64 => arm!(as_f64_slice, as_f64_slice_mut),
            _ => return Err(unreadable()),
        }

        Ok(())
    }
}

/// Adam's moment coefficients, read as given: `β1`, `β2`, `1 - β1` and
/// `1 - β2` as two-sums' pairs, which hold them exactly, and the weight
/// decay added to the gradient -- zero where it is decoupled.
#[derive(Clone, Copy)]
struct Moments {
    beta1: f64,
    beta2: f64,
    rest1: (f64, f64),
    rest2: (f64, f64),
    coupled: f64,
}

impl Moments {
    fn new(beta1: f64, beta2: f64, coupled: f64) -> Self {
        use crate::ops::arithmetic::rounded_once::two_sum;
        Self {
            beta1,
            beta2,
            rest1: two_sum(1.0, -beta1),
            rest2: two_sum(1.0, -beta2),
            coupled,
        }
    }
}

/// [`adam_elements`] in the widest build the CPU runs: with fused
/// multiply-adds on an x86-64 that has them, and without on one that does
/// not -- the same values either way.
fn adam_slices<T: Element + Output>(
    p: &mut [T],
    g: &[T],
    state: (&mut [T], &mut [T], Option<&mut [T]>),
    setting: &(Moments, AdamStep),
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn fused<T: Element + Output>(
            p: &mut [T],
            g: &[T],
            state: (&mut [T], &mut [T], Option<&mut [T]>),
            setting: &(Moments, AdamStep),
        ) {
            adam_elements::<T, true>(p, g, state, setting);
        }
        if crate::ops::simd::simd_capabilities().avx2_fma {
            // SAFETY: avx2 and fma were detected on this CPU.
            return unsafe { fused(p, g, state, setting) };
        }
        adam_elements::<T, false>(p, g, state, setting);
    }
    #[cfg(not(target_arch = "x86_64"))]
    adam_elements::<T, { cfg!(target_arch = "aarch64") }>(p, g, state, setting);
}

/// One Adam step over a parameter's elements, each new value the float
/// nearest its exact formula in the values stored before it, `g' = g + w p`
/// for a coupled weight decay `w`:
///
/// ```text
/// m' = β1 m + (1 - β1) g'
/// v' = β2 v + (1 - β2) g'^2
/// p' = p - lr λ p - lr m' / (1 - β1^t) / (sqrt(v'' / (1 - β2^t)) + ε)
/// ```
///
/// `v''` the larger of `v'` and the largest so far for AMSGrad, and `λ` a
/// decoupled weight decay. The moments are short sums of products rounded
/// once (see `exact_sum::terms_lane`), `w p` split exactly into a pair in
/// `g'^2`; the parameter is settled from pairs (see
/// `exact_sum::adam_parameter`). Written out in the dtype, every operation
/// rounded, a float32 parameter taking every coefficient at float32 first,
/// and AdamW's decay and step were two roundings of the parameter.
fn adam_elements<T: Element + Output, const FMA: bool>(
    p: &mut [T],
    g: &[T],
    (m, v, mut largest): (&mut [T], &mut [T], Option<&mut [T]>),
    (k, step): &(Moments, AdamStep),
) {
    let ((a1, b1), (a2, b2)) = (k.rest1, k.rest2);
    for i in 0..p.len() {
        let (x, d) = (p[i].wide(), g[i].wide());
        let (first, second) = if k.coupled == 0.0 {
            let first = [[k.beta1, m[i].wide(), 1.0], [a1, d, 1.0], [b1, d, 1.0]];
            let second = [[k.beta2, v[i].wide(), 1.0], [a2, d, d], [b2, d, d]];
            (settled::<T, FMA>(&first), settled::<T, FMA>(&second))
        } else {
            coupled::<T, FMA>(k, (x, d), (m[i].wide(), v[i].wide()))
        };
        m[i] = first;
        v[i] = second;
        let below = match largest.as_deref_mut() {
            Some(largest) => {
                if second.widen() > largest[i].widen() {
                    largest[i] = second;
                }
                largest[i]
            }
            None => second,
        };
        p[i] = adam_parameter::<T>(x, first.widen(), below.widen(), step);
    }
}

/// A short sum of products rounded once: the lane's value where its bound
/// settles it, and otherwise [`unsettled`]'s, kept out of the loop so that
/// the lane's code stays small.
#[inline(always)]
fn settled<T: Output, const FMA: bool>(terms: &[Term]) -> T {
    match terms_lane::<T, FMA>(terms) {
        (value, true) => value,
        _ => unsettled::<T, FMA>(terms),
    }
}

/// [`settled`] where the lane's bound does not settle it.
#[cold]
#[inline(never)]
fn unsettled<T: Output, const FMA: bool>(terms: &[Term]) -> T {
    terms_rounded::<T, FMA>(terms)
}

/// The new moments with a coupled weight decay `w`, `g' = d + h + l` for
/// `w x = h + l` split exactly, `g'^2` multiplied out over its three parts.
#[inline(never)]
fn coupled<T: Output, const FMA: bool>(
    k: &Moments,
    (x, d): (f64, f64),
    (m, v): (f64, f64),
) -> (T, T) {
    use crate::ops::arithmetic::rounded_once::product_error;
    let ((a1, b1), (a2, b2)) = (k.rest1, k.rest2);
    let w = k.coupled;
    let h = w * x;
    let l = product_error(w, x, h);
    let first: [Term; 5] = [
        [k.beta1, m, 1.0],
        [a1, d, 1.0],
        [b1, d, 1.0],
        [a1, w, x],
        [b1, w, x],
    ];
    let mut second: [Term; 13] = [[0.0; 3]; 13];
    second[0] = [k.beta2, v, 1.0];
    for (n, c) in [a2, b2].into_iter().enumerate() {
        let at = 1 + 6 * n;
        second[at..at + 6].copy_from_slice(&[
            [c, d, d],
            [c, h, h],
            [c, l, l],
            [2.0 * c, d, h],
            [2.0 * c, d, l],
            [2.0 * c, h, l],
        ]);
    }
    (settled::<T, FMA>(&first), settled::<T, FMA>(&second))
}

/// Decoupled Adam optimizer (AdamW)
pub struct AdamW {
    inner: Adam,
}

impl AdamW {
    /// Create a new AdamW optimizer with single parameter group
    pub fn new(
        learning_rate: f64,
        beta1: Option<f64>,
        beta2: Option<f64>,
        epsilon: Option<f64>,
        weight_decay: Option<f64>,
    ) -> Self {
        let adam = Adam::new(learning_rate, beta1, beta2, epsilon, weight_decay)
            .with_decoupled_weight_decay(true);
        Self { inner: adam }
    }

    /// Create a new AdamW optimizer with parameter groups
    pub fn with_param_groups(
        param_groups: Vec<ParameterGroup>,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
    ) -> Self {
        let adam = Adam::with_param_groups(param_groups, beta1, beta2, epsilon)
            .with_decoupled_weight_decay(true);
        Self { inner: adam }
    }

    /// Get beta1 coefficient
    pub fn beta1(&self) -> f64 {
        self.inner.beta1()
    }

    /// Get beta2 coefficient
    pub fn beta2(&self) -> f64 {
        self.inner.beta2()
    }

    /// Get epsilon value
    pub fn epsilon(&self) -> f64 {
        self.inner.epsilon()
    }

    /// Get weight decay coefficient
    pub fn weight_decay(&self) -> f64 {
        self.inner.weight_decay()
    }

    /// Get the learning rate (for single parameter group optimizers)
    pub fn learning_rate(&self) -> f64 {
        self.inner.learning_rate()
    }

    /// Set the learning rate (for single parameter group optimizers)
    pub fn set_learning_rate(&mut self, lr: f64) {
        self.inner.set_learning_rate(lr);
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, parameters: &mut [&mut Tensor]) -> Result<()> {
        self.inner.step(parameters)
    }

    fn zero_grad(&self, parameters: &mut [&mut Tensor], set_to_none: bool) -> Result<()> {
        self.inner.zero_grad(parameters, set_to_none)
    }

    fn learning_rate(&self) -> f64 {
        self.inner.learning_rate()
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.inner.set_learning_rate(lr)
    }

    fn param_groups(&self) -> &[ParameterGroup] {
        self.inner.param_groups()
    }

    fn param_groups_mut(&mut self) -> &mut [ParameterGroup] {
        self.inner.param_groups_mut()
    }

    fn add_param_group(&mut self, group: ParameterGroup) -> Result<()> {
        self.inner.add_param_group(group)
    }

    fn step_count(&self) -> usize {
        self.inner.step_count()
    }

    /// Named for itself rather than delegated: the inner optimizer is an
    /// `Adam` configured for decoupled decay, and reporting it as one would
    /// be a `repr` that does not name the object it came from.
    fn describe(&self) -> String {
        format!(
            "AdamW(lr={:?}, betas=({}, {}), eps={:?}, weight_decay={:?})",
            self.learning_rate(),
            self.beta1(),
            self.beta2(),
            self.epsilon(),
            self.weight_decay()
        )
    }

    fn state_dict(&self, parameters: &[&Tensor]) -> Result<OptimizerState> {
        self.inner.state_dict(parameters)
    }

    fn load_state_dict(&mut self, parameters: &[&Tensor], state: &OptimizerState) -> Result<()> {
        self.inner.load_state_dict(parameters, state)
    }

    fn clip_gradients(
        &self,
        parameters: &mut [&mut Tensor],
        clipping: &GradientClipping,
    ) -> Result<()> {
        self.inner.clip_gradients(parameters, clipping)
    }

    /// `self`, not the inner `Adam`: a caller asking for the concrete type
    /// behind an `AdamW` means `AdamW`.
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Optimizer for Adam {
    /// Buffer names are the conventional ones (`exp_avg`, `exp_avg_sq`,
    /// `max_exp_avg_sq`) so a checkpoint is readable by anyone who has seen
    /// one before.
    fn state_dict(&self, parameters: &[&Tensor]) -> Result<OptimizerState> {
        let mut state = OptimizerState::new(
            self.algorithm_name(),
            self.step_count,
            parameters.len(),
            self.learning_rate(),
        );
        save_param_buffers(&mut state, "exp_avg", &self.m, parameters)?;
        save_param_buffers(&mut state, "exp_avg_sq", &self.v, parameters)?;
        save_param_buffers(&mut state, "max_exp_avg_sq", &self.v_hat, parameters)?;
        Ok(state)
    }

    fn load_state_dict(&mut self, parameters: &[&Tensor], state: &OptimizerState) -> Result<()> {
        state.check_compatible(self.algorithm_name(), parameters)?;
        load_param_buffers(state, "exp_avg", &mut self.m, parameters)?;
        load_param_buffers(state, "exp_avg_sq", &mut self.v, parameters)?;
        load_param_buffers(state, "max_exp_avg_sq", &mut self.v_hat, parameters)?;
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
            self.apply_adam_update(param, grad, lr, weight_decay)
        })
    }

    fn describe(&self) -> String {
        format!(
            "Adam(lr={:?}, betas=({:?}, {:?}), eps={:?}, weight_decay={:?}, amsgrad={}, decoupled_weight_decay={})",
            self.learning_rate(),
            self.beta1(),
            self.beta2(),
            self.epsilon(),
            self.weight_decay(),
            super::optimizer::py_bool(self.is_amsgrad()),
            super::optimizer::py_bool(self.is_decoupled_weight_decay())
        )
    }

    crate::delegate_optimizer_bookkeeping!(groups, step_count);
}
