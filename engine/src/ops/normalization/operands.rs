// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! The operands of a normalization, which may differ in dtype: each is read as
//! the float64s it holds, the output takes the widest float dtype among them,
//! and each one's gradient its own.

use crate::{
    autograd::{Gathered, TensorId, manual_backward_needed, operand_gradient},
    device::Device,
    error::{MinitensorError, Result},
    ops::{
        arithmetic::exact_sum::Nearest,
        binary::promote_arithmetic_dtype,
        floats::{float_tensor, nearest_for, real_dtype},
    },
    tensor::{DataType, Shape, Tensor},
};
use smallvec::SmallVec;

/// The input of a normalization.
pub(super) struct Input<'a> {
    /// The normalization, as its refusals name it.
    pub(super) op: &'static str,
    /// The tensor as it was given, which the graph knows.
    pub(super) given: &'a Tensor,
    /// Its values outside the graph, integers as float64s.
    pub(super) values: Tensor,
    /// The float dtype its numbers are answered in.
    pub(super) dtype: DataType,
}

impl<'a> Input<'a> {
    /// The input of `op`, which takes floats.
    pub(super) fn of_floats(op: &'static str, given: &'a Tensor) -> Result<Self> {
        if !given.dtype().is_float() {
            return Err(MinitensorError::invalid_operation(format!(
                "{op} only supports floating point tensors, got one of {}",
                given.dtype()
            )));
        }
        Self::of_numbers(op, given)
    }

    /// The input of `op`, which takes numbers: an integer as the float64
    /// nearest it, which every one up to 2^53 is itself.
    pub(super) fn of_numbers(op: &'static str, given: &'a Tensor) -> Result<Self> {
        let dtype = real_dtype(op, given.dtype())?;
        let values = given.detach();
        let values = if values.dtype().is_float() {
            values
        } else {
            values.astype(DataType::Float64)?
        };
        Ok(Self {
            op,
            given,
            values,
            dtype,
        })
    }

    /// The samples, the channels and the positions of an input `[N, C, ...]`.
    pub(super) fn samples_channels_positions(&self) -> Result<[usize; 3]> {
        match self.given.shape().dims() {
            [samples, channels, rest @ ..] => Ok([*samples, *channels, rest.iter().product()]),
            dims => Err(MinitensorError::invalid_argument(format!(
                "{} expects a batch and a channel axis, got {} dimensions",
                self.op,
                dims.len()
            ))),
        }
    }

    /// The widest float dtype among this input's and those of `operands`.
    pub(super) fn dtype_beside(&self, operands: &[Option<&Tensor>]) -> DataType {
        let dtypes = operands.iter().flatten().map(|operand| operand.dtype());
        dtypes.fold(self.dtype, promote_arithmetic_dtype)
    }

    /// Refuses each of `operands` that does not hold one value a channel, in
    /// whatever shape, or lies on another device.
    pub(super) fn check_per_channel(
        &self,
        channels: usize,
        operands: [Named<'_>; 2],
    ) -> Result<()> {
        for (name, operand) in operands {
            let Some(operand) = operand else { continue };
            if operand.numel() != channels {
                return Err(MinitensorError::invalid_argument(format!(
                    "{} expects one {name} per channel ({channels}), got {}",
                    self.op,
                    operand.numel()
                )));
            }
            self.check_device((name, operand))?;
        }
        Ok(())
    }

    /// Refuses each of `operands` that is not of `shape` and of the input's own
    /// dtype, or lies on another device.
    pub(super) fn check_alike(&self, shape: &[usize], operands: [Named<'_>; 2]) -> Result<()> {
        for (name, operand) in operands {
            let Some(operand) = operand else { continue };
            if operand.dtype() != self.given.dtype() {
                return Err(MinitensorError::type_mismatch_with_context(
                    self.given.dtype().to_string(),
                    operand.dtype().to_string(),
                    self.naming(name),
                ));
            }
            if operand.shape().dims() != shape {
                return Err(MinitensorError::shape_mismatch_with_context(
                    shape.to_vec(),
                    operand.shape().dims().to_vec(),
                    self.naming(name),
                ));
            }
            self.check_device((name, operand))?;
        }
        Ok(())
    }

    fn check_device(&self, (name, operand): (&str, &Tensor)) -> Result<()> {
        if operand.device() == self.given.device() {
            return Ok(());
        }
        Err(MinitensorError::device_mismatch_with_context(
            self.given.device().to_string(),
            operand.device().to_string(),
            self.naming(name),
        ))
    }

    /// Which operand a refusal is about.
    fn naming(&self, name: &str) -> String {
        format!("the {name} of {}", self.op)
    }
}

/// An operand by the name of its argument, where it is given.
pub(super) type Named<'a> = (&'static str, Option<&'a Tensor>);

/// The weight and the bias of a normalization, each where it is given.
#[derive(Clone, Copy)]
pub(super) struct Parameters<'a> {
    pub(super) weight: Option<&'a Tensor>,
    pub(super) bias: Option<&'a Tensor>,
}

impl<'a> Parameters<'a> {
    pub(super) fn named(self) -> [Named<'a>; 2] {
        [("weight", self.weight), ("bias", self.bias)]
    }
}

/// `tensor`, of `dims` values, with the first two of those axes exchanged.
pub(super) fn exchanged(tensor: &Tensor, dims: [usize; 3]) -> Result<Tensor> {
    let tensor = tensor.contiguous()?.view(Shape::new(dims.to_vec()))?;
    tensor.permute(vec![1, 0, 2])?.contiguous()
}

/// The values of `operand` in float64, outside the graph.
pub(super) fn in_float64(operand: &Tensor) -> Result<Tensor> {
    operand.detach().astype(DataType::Float64)?.contiguous()
}

/// The input, the weight and the bias of an output with a gradient function.
pub(super) struct Recorded {
    /// The identifiers of those there are.
    pub(super) ids: SmallVec<[TensorId; 3]>,
    /// Each one that asks for a gradient.
    pub(super) wanted: [Option<Wanted>; 3],
}

impl Recorded {
    /// `input` and its parameters, where an output over them is to have a
    /// gradient function.
    pub(super) fn of(input: &Input<'_>, parameters: Parameters<'_>) -> Option<Self> {
        let operands = [Some(input.given), parameters.weight, parameters.bias];
        let given: SmallVec<[&Tensor; 3]> = operands.into_iter().flatten().collect();
        manual_backward_needed(&given).then(|| Self {
            ids: given.iter().map(|operand| operand.id()).collect(),
            wanted: operands.map(|operand| {
                let operand = operand.filter(|operand| operand.requires_grad())?;
                Some(Wanted {
                    id: operand.id(),
                    shape: operand.shape().clone(),
                    device: operand.device(),
                })
            }),
        })
    }
}

/// An operand that asks for a gradient.
pub(super) struct Wanted {
    pub(super) id: TensorId,
    shape: Shape,
    device: Device,
}

impl Wanted {
    /// How the gradient's elements are rounded, which is to the operand's own
    /// dtype.
    pub(super) fn nearest(&self) -> Nearest {
        nearest_for(self.id.dtype())
    }

    /// `values`, rounded so already, as the gradient; or, of an operand that no
    /// value of the input met, for which there are none, zeros.
    pub(super) fn gradient(&self, mut values: Vec<f64>) -> Result<Tensor> {
        values.resize(self.shape.numel(), 0.0);
        float_tensor(values, self.shape.clone(), (self.id.dtype(), self.device))
    }

    /// The gradient of a bias under `grad`: the sum of what comes in over the
    /// values each of its own was added to, which stand `run` side by side.
    pub(super) fn summed(&self, grad: &Tensor, run: usize) -> Result<Tensor> {
        let count = self.shape.numel();
        let rounds = grad.numel().checked_div(count * run).unwrap_or(0);
        let grad = (grad.contiguous()?).view(Shape::new(vec![rounds, count, run]))?;
        let values = Shape::new(vec![count, 1]);
        let sums = operand_gradient(self.id, &values, &grad, Gathered::Term)?;
        sums.view(self.shape.clone())
    }
}
