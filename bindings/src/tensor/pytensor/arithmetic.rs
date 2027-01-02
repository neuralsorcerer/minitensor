// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use engine::ops::arithmetic;

#[pymethods]
impl PyTensor {
    // Arithmetic operations
    fn __neg__(&self) -> PyResult<Self> {
        let result = arithmetic::neg(&self.inner).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    fn __add__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_binary(&self.inner, other, arithmetic::add)
    }

    fn __radd__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_reflected(&self.inner, other, arithmetic::add)
    }

    fn __sub__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_binary(&self.inner, other, arithmetic::sub)
    }

    fn __rsub__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_reflected(&self.inner, other, arithmetic::sub)
    }

    pub fn __mul__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_binary(&self.inner, other, arithmetic::mul)
    }

    pub fn __rmul__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_reflected(&self.inner, other, arithmetic::mul)
    }

    fn __truediv__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_binary(&self.inner, other, arithmetic::div)
    }

    fn __rtruediv__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_reflected(&self.inner, other, arithmetic::div)
    }

    fn __floordiv__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_binary(&self.inner, other, arithmetic::floor_div)
    }

    fn __rfloordiv__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_reflected(&self.inner, other, arithmetic::floor_div)
    }

    fn __mod__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_binary(&self.inner, other, arithmetic::remainder)
    }

    fn __rmod__(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_reflected(&self.inner, other, arithmetic::remainder)
    }

    /// Element-wise division rounded towards negative infinity, matching Python's `//`.
    pub fn floor_divide(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        self.__floordiv__(other)
    }

    /// Element-wise modulo taking the sign of the divisor, matching Python's `%`.
    pub fn remainder(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        self.__mod__(other)
    }

    /// Element-wise modulo taking the sign of the dividend, matching C's `fmod`.
    pub fn fmod(&self, other: &Bound<PyAny>) -> PyResult<Self> {
        apply_binary(&self.inner, other, arithmetic::fmod)
    }
}
