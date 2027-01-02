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
    error::Result,
    ops::{
        arithmetic::exact_sum::Nearest,
        binary::promote_arithmetic_dtype,
        floats::{float_tensor, nearest_for},
    },
    tensor::{DataType, Shape, Tensor},
};
use smallvec::SmallVec;

/// The samples, the channels and the positions of an input `[N, C, ...]`.
pub(super) fn samples_channels_positions(input: &Tensor) -> [usize; 3] {
    let dims = input.shape().dims();
    [dims[0], dims[1], dims[2..].iter().product()]
}

/// `tensor`, of `dims` values, with the first two of those axes exchanged.
pub(super) fn exchanged(tensor: &Tensor, dims: [usize; 3]) -> Result<Tensor> {
    let tensor = tensor.contiguous()?.view(Shape::new(dims.to_vec()))?;
    tensor.permute(vec![1, 0, 2])?.contiguous()
}

/// The widest float dtype among those of `operands`, one of which is a float.
pub(super) fn widest(operands: &[Option<&Tensor>]) -> DataType {
    let dtypes = operands.iter().flatten().map(|operand| operand.dtype());
    dtypes.fold(DataType::Bool, promote_arithmetic_dtype)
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
    /// `operands`, where an output over them is to have a gradient function.
    pub(super) fn of(operands: [Option<&Tensor>; 3]) -> Option<Self> {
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
        let sums = operand_gradient(&grad, Gathered::Term, &values, self.id.dtype())?;
        sums.view(self.shape.clone())
    }
}
