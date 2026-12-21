// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::error::_convert_error;
use crate::tensor::PyTensor;
use crate::tensor::borrow_wrapped_tensor;
use crate::tensor::{
    comparison_pair_from_py, operands_from_py, tensor_from_py_value, wide_integer_pair,
};
use crate::tensor::{normalize_indexed_axis, normalize_optional_axes};
use engine::tensor::{Shape, TensorData};
use engine::{DataType, Device, Tensor};
use pyo3::Py;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyInt, PyList, PyTuple};
use std::sync::Arc;

/// [`borrow_wrapped_tensor`] with a message, for the free functions that want
/// a `TypeError` rather than an option. The extraction rule lives in one place
/// so the two spellings cannot drift apart.
pub(crate) fn borrow_tensor<'py>(value: &'py Bound<'py, PyAny>) -> PyResult<PyRef<'py, PyTensor>> {
    borrow_wrapped_tensor(value).ok_or_else(|| PyTypeError::new_err("expected a minitensor Tensor"))
}

fn borrow_optional_tensor<'py>(
    value: Option<&'py Bound<'py, PyAny>>,
) -> PyResult<Option<PyRef<'py, PyTensor>>> {
    match value {
        None => Ok(None),
        Some(v) => borrow_tensor(v).map(Some),
    }
}

/// The trailing dimensions a layer or RMS norm runs over: one int, or a
/// non-empty sequence of them. A negative size is a `ValueError`, not a
/// "wrong type".
pub(crate) fn parse_normalized_shape(arg: &Bound<PyAny>) -> PyResult<Vec<usize>> {
    if arg.is_instance_of::<PyInt>() {
        return Ok(vec![arg.extract::<crate::Size>()?.get()]);
    }
    if arg.extract::<Vec<isize>>().is_err() {
        return Err(PyTypeError::new_err(
            "normalized_shape must be an int or a sequence of ints",
        ));
    }
    let seq: Vec<crate::Size> = arg.extract()?;
    if seq.is_empty() {
        return Err(PyValueError::new_err(
            "normalized_shape must contain at least one dimension",
        ));
    }
    Ok(seq.into_iter().map(crate::Size::get).collect())
}

fn one_hot_input_to_tensor(input: &Bound<PyAny>) -> PyResult<Tensor> {
    if let Ok(tensor) = borrow_tensor(input) {
        return Ok(tensor.tensor().clone());
    }

    let input_dtype = PyTensor::infer_python_dtype(input).unwrap_or(DataType::Int64);
    Ok(PyTensor::from_python_value_with_dtype(input, input_dtype)?
        .tensor()
        .clone())
}

fn one_hot_labels(tensor: &Tensor) -> PyResult<Vec<i64>> {
    if !tensor.device().is_cpu() {
        return Err(PyValueError::new_err(
            "one_hot currently requires input labels on the CPU",
        ));
    }

    match tensor.dtype() {
        DataType::Int64 => tensor
            .data()
            .as_i64_slice()
            .map(|slice| slice.to_vec())
            .ok_or_else(|| PyValueError::new_err("one_hot could not read int64 labels")),
        DataType::Int32 => tensor
            .data()
            .as_i32_slice()
            .map(|slice| slice.iter().map(|&value| i64::from(value)).collect())
            .ok_or_else(|| PyValueError::new_err("one_hot could not read int32 labels")),
        DataType::Bool => tensor
            .data()
            .as_bool_slice()
            .map(|slice| slice.iter().map(|&value| i64::from(value)).collect())
            .ok_or_else(|| PyValueError::new_err("one_hot could not read bool labels")),
        dtype => Err(PyTypeError::new_err(format!(
            "one_hot input must have an integer or bool dtype, got {dtype:?}",
        ))),
    }
}

fn fill_one_hot<T: Copy>(
    data: &mut [T],
    labels: &[i64],
    num_classes: usize,
    one: T,
) -> PyResult<()> {
    for (row, &class_id) in labels.iter().enumerate() {
        if class_id as usize >= num_classes {
            return Err(PyValueError::new_err(format!(
                "class value {class_id} is outside the valid range [0, {num_classes})",
            )));
        }
        data[row * num_classes + class_id as usize] = one;
    }
    Ok(())
}

fn make_one_hot_data(
    labels: &[i64],
    num_classes: usize,
    dtype: DataType,
    device: Device,
) -> PyResult<Arc<TensorData>> {
    let output_len = labels
        .len()
        .checked_mul(num_classes)
        .ok_or_else(|| PyValueError::new_err("one_hot output size overflow"))?;

    macro_rules! build_data {
        ($ty:ty, $zero:expr, $one:expr, $ctor:ident) => {{
            let mut data = vec![$zero; output_len];
            fill_one_hot::<$ty>(&mut data, labels, num_classes, $one)?;
            Ok(Arc::new(TensorData::$ctor(data, device)))
        }};
    }

    match dtype {
        DataType::Float32 => build_data!(f32, 0.0_f32, 1.0_f32, from_vec_f32),
        DataType::Float64 => build_data!(f64, 0.0_f64, 1.0_f64, from_vec_f64),
        DataType::Int32 => build_data!(i32, 0_i32, 1_i32, from_vec_i32),
        DataType::Int64 => build_data!(i64, 0_i64, 1_i64, from_vec_i64),
        DataType::Bool => build_data!(bool, false, true, from_vec_bool),
    }
}

/// Collapse dimensions `start_dim` through `end_dim` into one.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, start_dim=0, end_dim=-1))]
#[pyo3(text_signature = "(input, start_dim=0, end_dim=-1)")]
pub fn flatten(input: &Bound<PyAny>, start_dim: isize, end_dim: isize) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.flatten(start_dim, end_dim)
}

/// A tensor with the same elements in a new shape. One dimension may be -1 to be inferred.
#[pyfunction]
#[pyo3(signature = (input, *shape))]
pub fn reshape(input: &Bound<PyAny>, shape: &Bound<PyTuple>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.reshape(shape)
}

/// Alias of `reshape`.
#[pyfunction]
#[pyo3(signature = (input, *shape))]
pub fn view(input: &Bound<PyAny>, shape: &Bound<PyTuple>) -> PyResult<PyTensor> {
    reshape(input, shape)
}

/// A slice of `length` entries along `dim`, starting at `start`.
#[pyfunction]
#[pyo3(signature = (input, dim, start, length))]
pub fn narrow(
    input: &Bound<PyAny>,
    dim: isize,
    start: isize,
    length: crate::Size,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.narrow(dim, start, length)
}

/// `input[.., 1:, ..] - input[.., :-1, ..]` along `dim`, which must already be
/// non-negative, in one parallel pass and with no gradient recorded -- see
/// `engine::ops::first_difference`. Private to the Python package, whose
/// `diff` is the public spelling.
#[pyfunction]
#[pyo3(name = "_first_difference", signature = (input, dim))]
pub fn first_difference(input: &Bound<PyAny>, dim: crate::Size) -> PyResult<PyTensor> {
    let dim = dim.get();
    let tensor = borrow_tensor(input)?;
    engine::ops::first_difference(tensor.tensor(), dim)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// Drop dimensions of size 1, or just the ones named by `dim`.
#[pyfunction]
#[pyo3(signature = (input, dim=None))]
pub fn squeeze(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.squeeze(dim)
}

/// Insert a dimension of size 1 at `dim`, which may be one past the last axis.
#[pyfunction]
#[pyo3(signature = (input, dim))]
pub fn unsqueeze(input: &Bound<PyAny>, dim: isize) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.unsqueeze(dim)
}

/// Swap two dimensions.
#[pyfunction]
#[pyo3(signature = (input, dim0=0, dim1=1))]
pub fn transpose(input: &Bound<PyAny>, dim0: isize, dim1: isize) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.transpose(Some(dim0), Some(dim1))
}

/// Alias of `transpose`, under its array-library spelling.
///
/// The one place an argument here is called `axis` rather than `dim`: the
/// function's own name says which word it wants. `swapdims` below is the same
/// operation under the other name, and takes `dim0, dim1`.
#[pyfunction]
#[pyo3(signature = (input, axis0, axis1))]
pub fn swapaxes(input: &Bound<PyAny>, axis0: isize, axis1: isize) -> PyResult<PyTensor> {
    transpose(input, axis0, axis1)
}

/// Alias of `transpose`.
#[pyfunction]
#[pyo3(signature = (input, dim0, dim1))]
pub fn swapdims(input: &Bound<PyAny>, dim0: isize, dim1: isize) -> PyResult<PyTensor> {
    transpose(input, dim0, dim1)
}

/// Reorder the dimensions; `dims` must be a permutation of all of them.
#[pyfunction]
#[pyo3(signature = (input, *dims))]
pub fn permute(input: &Bound<PyAny>, dims: &Bound<PyTuple>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.permute(dims)
}

/// Move dimensions to new positions, keeping the relative order of the rest.
#[pyfunction]
#[pyo3(signature = (input, source, destination))]
pub fn movedim(
    input: &Bound<PyAny>,
    source: &Bound<PyAny>,
    destination: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.movedim(source, destination)
}

/// Alias of `movedim`, under its array-library spelling.
#[pyfunction]
#[pyo3(signature = (input, source, destination))]
pub fn moveaxis(
    input: &Bound<PyAny>,
    source: &Bound<PyAny>,
    destination: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    movedim(input, source, destination)
}

/// Repeat size-1 dimensions out to the given shape.
#[pyfunction]
#[pyo3(signature = (input, *shape))]
pub fn expand(input: &Bound<PyAny>, shape: &Bound<PyTuple>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.expand(shape)
}

/// Tile the tensor the given number of times along each dimension.
#[pyfunction]
#[pyo3(signature = (input, *repeats))]
pub fn repeat(input: &Bound<PyAny>, repeats: &Bound<PyTuple>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.repeat(repeats)
}

/// Repeat each element in place `repeats` times along `dim`, rather than tiling the whole tensor.
#[pyfunction]
#[pyo3(signature = (input, repeats, dim=None, output_size=None))]
pub fn repeat_interleave(
    input: &Bound<PyAny>,
    repeats: &Bound<PyAny>,
    dim: Option<isize>,
    output_size: Option<crate::Size>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.repeat_interleave(repeats, dim, output_size)
}

/// Reverse the order of elements along the given dimensions.
#[pyfunction]
#[pyo3(signature = (input, dims))]
pub fn flip(input: &Bound<PyAny>, dims: &Bound<PyAny>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.flip(dims)
}

/// Shift elements along `dims`, wrapping the ones that fall off the end back to the start.
#[pyfunction]
#[pyo3(signature = (input, shifts, dims=None))]
pub fn roll(
    input: &Bound<PyAny>,
    shifts: &Bound<PyAny>,
    dims: Option<&Bound<PyAny>>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.roll(shifts, dims)
}

/// Alias of `clamp`, under its array-library spelling.
#[pyfunction]
#[pyo3(signature = (input, min=None, max=None))]
pub fn clip(
    input: &Bound<PyAny>,
    min: Option<&Bound<PyAny>>,
    max: Option<&Bound<PyAny>>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.clip(min, max)
}

/// Element-wise `log(x / (1 - x))`, the inverse of `sigmoid`. `eps` clamps the input into `[eps, 1 - eps]` first.
#[pyfunction]
#[pyo3(signature = (input, eps=None))]
pub fn logit(input: &Bound<PyAny>, eps: Option<f64>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.logit(eps)
}

/// The `order`-th derivative of `digamma`. Order 0 is `digamma` itself and order 1 is the trigamma function.
#[pyfunction]
#[pyo3(signature = (order, input))]
pub fn polygamma(order: i64, input: &Bound<PyAny>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.polygamma(order)
}

/// Limit every element to `[min, max]`. Either bound may be omitted.
#[pyfunction]
#[pyo3(signature = (input, min=None, max=None))]
pub fn clamp(
    input: &Bound<PyAny>,
    min: Option<&Bound<PyAny>>,
    max: Option<&Bound<PyAny>>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.clamp(min, max)
}

// Free-function forms of the tensor methods. Each is the same three lines --
// borrow the operand, call the method of the same name -- so they are generated
// rather than written out 34 times, which is also what kept `abs`, `sqrt`,
// `exp` and `log` missing while `log1p`, `log2`, `log10`, `expm1` and `rsqrt`
// were all present.
// Each forwarder carries the same one-line description as the method it calls.
// The two are written out separately because one is a `#[pymethods]` block and
// the other is generated here, and `test_forwarders_and_methods_describe
// _themselves_identically` fails if they ever drift apart.
macro_rules! unary_forwarders {
    ($($name:ident => $doc:literal),* $(,)?) => {
        $(
            #[doc = $doc]
            #[pyfunction]
            pub fn $name(input: &Bound<PyAny>) -> PyResult<PyTensor> {
                match borrow_tensor(input) {
                    Ok(tensor) => tensor.$name(),
                    // A Python number or list, typed by what it holds.
                    Err(_) => PyTensor::from_python_value(input)?.$name(),
                }
            }
        )*
    };
}

macro_rules! binary_forwarders {
    ($($name:ident $(as $operand:ident)? => $doc:literal),* $(,)?) => {
        $(
            binary_forwarders!(@one $name, ($($operand)? other), $doc);
        )*
    };
    // The second operand is `other` unless the entry names it. `pow` does,
    // because a power's second operand is its exponent -- which is what its
    // own docstring and the method call it.
    (@one $name:ident, ($operand:ident $($ignored:ident)*), $doc:literal) => {
        #[doc = $doc]
        #[pyfunction]
        pub fn $name(input: &Bound<PyAny>, $operand: &Bound<PyAny>) -> PyResult<PyTensor> {
            match borrow_tensor(input) {
                Ok(tensor) => tensor.$name($operand),
                Err(_) => first_operand_beside(input, $operand)?.$name($operand),
            }
        }
    };
}

/// The comparisons, whose operands are read as a comparison reads them: a
/// Python number or list on either side at the full width beside the other
/// operand, so `lt([16777217], float32_x)` asks about the integer written.
macro_rules! comparison_forwarders {
    ($($name:ident, $relation:ident => $doc:literal),* $(,)?) => {
        $(
            #[doc = $doc]
            #[pyfunction]
            pub fn $name(input: &Bound<PyAny>, other: &Bound<PyAny>) -> PyResult<PyTensor> {
                let relation = engine::ops::comparison::Relation::$relation;
                if let Some(result) = wide_integer_pair(input, other, relation)? {
                    return Ok(PyTensor::from_tensor(result));
                }
                let (lhs, rhs) = comparison_pair_from_py(input, other)?;
                Ok(PyTensor::from_tensor(lhs.$name(&rhs).map_err(_convert_error)?))
            }
        )*
    };
}

/// A first operand that is not a tensor, read beside the second as it would be
/// beside it in arithmetic. Refused outright, `pow(2, x)` and `atan2(1.0, x)`
/// raised where `x ** 2` and the method forms did not.
fn first_operand_beside(input: &Bound<PyAny>, other: &Bound<PyAny>) -> PyResult<PyTensor> {
    let mut operands = operands_from_py(&[input.clone(), other.clone()])?;
    Ok(PyTensor::from_tensor(operands.swap_remove(0)))
}
unary_forwarders!(
    abs => "Element-wise absolute value.",
    acos => "Element-wise inverse cosine, returning radians in `[0, pi]`. Inputs outside `[-1, 1]` give NaN.",
    acosh => "Element-wise inverse hyperbolic cosine. Inputs below 1 give NaN.",
    asin => "Element-wise inverse sine, returning radians in `[-pi/2, pi/2]`. Inputs outside `[-1, 1]` give NaN.",
    asinh => "Element-wise inverse hyperbolic sine.",
    atan => "Element-wise inverse tangent, returning radians in `(-pi/2, pi/2)`.",
    atanh => "Element-wise inverse hyperbolic tangent. Inputs outside `(-1, 1)` give NaN or infinity.",
    bitwise_not => "Element-wise bitwise complement, and logical NOT for booleans.",
    bitwise_count => "The number of set bits in the absolute value of each element, as int32. The absolute value is what makes the answer a property of the number rather than of its storage width.",
    ceil => "Round towards positive infinity.",
    cos => "Element-wise cosine, taking radians.",
    cosh => "Element-wise hyperbolic cosine.",
    erf => "Element-wise error function.",
    erfc => "Element-wise complementary error function, `1 - erf(x)`, accurate in the tails where that subtraction would cancel.",
    erfinv => "Element-wise inverse error function on `[-1, 1]`, infinite at the endpoints and NaN outside them.",
    erfcx => "`exp(x**2) * erfc(x)`, which stays finite where `erfc` has underflowed.",
    exp => "Element-wise `e ** x`.",
    cbrt => "The real cube root, element-wise. Unlike `x ** (1/3)` it is defined for negative values."
        ,
    exp2 => "Element-wise `2 ** x`, from the hardware's base-2 exponential rather than `exp(x * ln 2)`.",
    expm1 => "Element-wise `exp(x) - 1`, accurate for small `x` where the subtraction would cancel.",
    floor => "Round towards negative infinity.",
    frac => "The fractional part of each element, `x - trunc(x)`, carrying its sign.",
    hardsigmoid => "`sigmoid` replaced by three straight lines: 0 below -3, 1 above 3, `x/6 + 1/2` between.",
    hardswish => "`x * hardsigmoid(x)`: `silu` with the exponential replaced by three straight lines.",
    i0 => "Modified Bessel function of the first kind, order zero.",
    i1 => "Modified Bessel function of the first kind, order one.",
    i0e => "`exp(-|x|) * i0(x)`, which stays under one where `i0` overflows.",
    i1e => "`exp(-|x|) * i1(x)`.",
    digamma => "Element-wise digamma, the derivative of `lgamma`.",
    lgamma => "Element-wise `log |gamma(x)|`, which stays finite where `gamma` itself overflows.",
    log => "Element-wise natural logarithm. Zero gives `-inf`, negatives give NaN.",
    log10 => "Element-wise base-10 logarithm.",
    log1p => "Element-wise `log(1 + x)`, accurate for small `x` where `log(1 + x)` would cancel.",
    log2 => "Element-wise base-2 logarithm.",
    logical_not => "Element-wise logical NOT over truth values, giving a boolean tensor.",
    logsigmoid => "`log(sigmoid(x))`, evaluated as `-softplus(-x)` so it stays exact where the direct form underflows.",
    mish => "`x * tanh(softplus(x))`: smooth, non-monotonic, and keeps a small negative tail.",
    ravel => "A contiguous 1-D view of every element, in row-major order.",
    reciprocal => "Element-wise `1 / x`.",
    relu => "Element-wise `max(x, 0)`.",
    relu6 => "`hardtanh` on `[0, 6]`: the clipped ReLU that quantized networks use.",
    rsqrt => "Element-wise `1 / sqrt(x)`, computed without the intermediate root.",
    selu => "Scaled Exponential Linear Unit, with the fixed constants that make it self-normalizing.",
    sigmoid => "Element-wise `1 / (1 + exp(-x))`, evaluated so that large-magnitude inputs saturate instead of producing NaN.",
    sign => "-1, 0 or 1 according to each element's sign. NaN gives NaN.",
    silu => "Sigmoid Linear Unit (Swish), `x * sigmoid(x)`.",
    sin => "Element-wise sine, taking radians.",
    sinc => "Element-wise `sin(pi * x) / (pi * x)`, taken as 1 at zero.",
    sinh => "Element-wise hyperbolic sine.",
    softsign => "Element-wise `x / (1 + abs(x))`.",
    sqrt => "Element-wise square root. Negative inputs give NaN.",
    tan => "Element-wise tangent, taking radians.",
    tanh => "Element-wise hyperbolic tangent.",
    tanhshrink => "`x - tanh(x)`, what `tanh` leaves behind.",
    trunc => "Round towards zero, discarding the fractional part.",
);

binary_forwarders!(
    bitwise_and => "Element-wise bitwise AND, and logical AND for booleans.",
    bitwise_left_shift => "Element-wise left shift. Counts at or past the dtype's width give 0.",
    bitwise_or => "Element-wise bitwise OR, and logical OR for booleans.",
    bitwise_right_shift => "Element-wise arithmetic right shift, preserving sign. Counts at or past the dtype's width give 0 for non-negative values and -1 for negative ones.",
    bitwise_xor => "Element-wise bitwise XOR, and logical XOR for booleans.",
    atan2 => "The angle of the point `(other, input)` from the positive x-axis, in `(-pi, pi]`, keeping the quadrant that `atan(input / other)` loses.",
    bmm => "Batched matrix product of two 3-D tensors with matching batch sizes.",
    copysign => "The magnitude of `input` with the sign of `other`, signed zeros included.",
    dot => "Inner product of two 1-D tensors.",
    floor_divide => "Element-wise division rounded towards negative infinity, matching Python's `//`.",
    fmax => "Element-wise larger of two tensors, ignoring a NaN in either operand. NaN only where both are.",
    fmin => "Element-wise smaller of two tensors, ignoring a NaN in either operand. NaN only where both are.",
    logaddexp => "`log(exp(a) + exp(b))`, shifted so neither term overflows.",
    logical_and => "Element-wise logical AND over truth values, giving a boolean tensor.",
    logical_or => "Element-wise logical OR over truth values, giving a boolean tensor.",
    logical_xor => "Element-wise logical XOR over truth values, giving a boolean tensor.",
    heaviside => "The unit step of `input`: 0 below zero, 1 above it, and `other` at exactly zero.",
    hypot => "`sqrt(input^2 + other^2)`, the float nearest the exact root, computed without forming either square, so it answers where the squares would overflow.",
    ldexp => "`input * 2**other`. An integer `other` is applied to the exponent, exactly: one rounding, and only where the answer is subnormal. A float `input` keeps its dtype and an integer one is read as float64. A float `other` may be fractional and is the product `input * exp2(other)`, in float64.",
    lcm => "Element-wise least common multiple, always non-negative. `lcm(x, 0)` is 0.",
    nextafter => "The next representable value after each element, in the direction of `other`.",
    matmul => "Matrix product, broadcasting over leading batch dimensions.",
    maximum => "Element-wise larger of two tensors.",
    minimum => "Element-wise smaller of two tensors.",
    pow as exponent => "Raise each element to `exponent`, which may be a scalar or a broadcastable tensor.",
    fmod => "Element-wise modulo taking the sign of the dividend, matching C's `fmod`.",
    gcd => "Element-wise greatest common divisor, always non-negative. `gcd(x, 0)` is the magnitude of `x`.",
    remainder => "Element-wise modulo taking the sign of the divisor, matching Python's `%`.",
    xlogy => "`input * log(other)`, taken as `0` wherever `input` is zero rather than as the `0 * -inf` the plain product would give.",
);

comparison_forwarders!(
    eq, Eq => "Element-wise equality, giving a boolean tensor.",
    ge, Ge => "Element-wise `>=`, giving a boolean tensor.",
    gt, Gt => "Element-wise `>`, giving a boolean tensor.",
    le, Le => "Element-wise `<=`, giving a boolean tensor.",
    lt, Lt => "Element-wise `<`, giving a boolean tensor.",
    ne, Ne => "Element-wise inequality, giving a boolean tensor.",
);

/// Raise every element below `min` up to it.
#[pyfunction]
pub fn clamp_min(input: &Bound<PyAny>, min: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.clamp_min(min)
}

/// Lower every element above `max` down to it.
#[pyfunction]
pub fn clamp_max(input: &Bound<PyAny>, max: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.clamp_max(max)
}

/// Round to the nearest integer, halves to even.
#[pyfunction]
#[pyo3(signature = (input, decimals=0))]
pub fn round(input: &Bound<PyAny>, decimals: i32) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.round(decimals)
}

/// Split into `sections` equal parts along `dim`.
#[pyfunction]
#[pyo3(signature = (input, sections, dim=0))]
pub fn chunk(input: &Bound<PyAny>, sections: crate::Size, dim: isize) -> PyResult<Vec<PyTensor>> {
    let tensor = borrow_tensor(input)?;
    tensor.chunk(sections, dim)
}

/// Split along `dim` into pieces of the given size, or into the given explicit sizes.
#[pyfunction]
#[pyo3(signature = (input, split_size_or_sections, dim=0))]
pub fn split(
    input: &Bound<PyAny>,
    split_size_or_sections: &Bound<PyAny>,
    dim: isize,
) -> PyResult<Vec<PyTensor>> {
    let tensor = borrow_tensor(input)?;
    tensor.split(split_size_or_sections, Some(dim))
}

/// The dot product along `dim`, with every other axis a batch.
#[pyfunction]
#[pyo3(signature = (input, other, dim = -1), text_signature = "(input, other, dim=-1)")]
pub fn vecdot(input: &Bound<PyAny>, other: &Bound<PyAny>, dim: isize) -> PyResult<PyTensor> {
    let lhs = borrow_tensor(input)?;
    let rhs = borrow_tensor(other)?;
    engine::ops::linalg::vecdot(lhs.tensor(), rhs.tensor(), dim)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// Each weighted mean of `values` over `dim` -- every axis for `None` --
/// with `weights` of the same shape: the exact `Σ values · weights /
/// Σ weights`, rounded once to `dtype`, the operands' own by default.
#[pyfunction]
#[pyo3(signature = (values, weights, dim = None, keepdim = false, dtype = None))]
pub fn weighted_mean(
    values: &Bound<PyAny>,
    weights: &Bound<PyAny>,
    dim: Option<Vec<isize>>,
    keepdim: bool,
    dtype: Option<&str>,
) -> PyResult<PyTensor> {
    let values = borrow_tensor(values)?;
    let weights = borrow_tensor(weights)?;
    let dtype = match dtype {
        Some(name) => crate::dtype::parse_dtype(name)?,
        None => values.tensor().dtype(),
    };
    engine::ops::reduction::weighted_mean(values.tensor(), weights.tensor(), dim, keepdim, dtype)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// A weighted mean's gradient for its values over `dim` -- every axis for
/// `None` -- `grad` one value per mean: each `weights · grad / Σ weights`,
/// or `weights · grad` where not `divide`, negated where `negate`, each
/// rounded once.
#[pyfunction]
#[pyo3(name = "_weighted_shares", signature = (weights, grad, dim, divide, negate))]
pub fn weighted_shares(
    weights: &Bound<PyAny>,
    grad: &Bound<PyAny>,
    dim: Option<Vec<isize>>,
    divide: bool,
    negate: bool,
) -> PyResult<PyTensor> {
    let weights = borrow_tensor(weights)?;
    let grad = borrow_tensor(grad)?;
    engine::ops::reduction::weighted_shares(weights.tensor(), grad.tensor(), dim, divide, negate)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// A weighted mean's gradient for its weights over `dim` -- every axis for
/// `None` -- `grad` one value per mean: each `(values - mean) · grad / Σ
/// weights`, rounded once.
#[pyfunction]
#[pyo3(name = "_weighted_deviations", signature = (values, weights, grad, dim))]
pub fn weighted_deviations(
    values: &Bound<PyAny>,
    weights: &Bound<PyAny>,
    grad: &Bound<PyAny>,
    dim: Option<Vec<isize>>,
) -> PyResult<PyTensor> {
    let values = borrow_tensor(values)?;
    let weights = borrow_tensor(weights)?;
    let grad = borrow_tensor(grad)?;
    engine::ops::reduction::weighted_deviations(
        values.tensor(),
        weights.tensor(),
        grad.tensor(),
        dim,
    )
    .map(PyTensor::from_tensor)
    .map_err(_convert_error)
}

/// `input + weight · (end - input)`, broadcast together, each element the
/// float nearest the exact value. Behind `lerp`, which types Python values
/// and keeps integer results to the formula.
#[pyfunction]
#[pyo3(name = "_lerp", signature = (input, end, weight))]
pub fn lerp_rounded(
    input: &Bound<PyAny>,
    end: &Bound<PyAny>,
    weight: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let (input, end, weight) = (
        borrow_tensor(input)?,
        borrow_tensor(end)?,
        borrow_tensor(weight)?,
    );
    engine::ops::arithmetic::lerp(input.tensor(), end.tensor(), weight.tensor())
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// `input + alpha · other`, each element the float nearest the exact value,
/// `alpha` read at the result's width. Behind `add` and `sub`.
#[pyfunction]
#[pyo3(name = "_add_scaled", signature = (input, other, alpha))]
pub fn add_scaled_rounded(
    input: &Bound<PyAny>,
    other: &Bound<PyAny>,
    alpha: f64,
) -> PyResult<PyTensor> {
    let (input, other) = (borrow_tensor(input)?, borrow_tensor(other)?);
    engine::ops::arithmetic::add_scaled(input.tensor(), other.tensor(), alpha)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// The trapezoidal integral along `axis`, at `positions` or `step` apart,
/// each the float nearest the exact integral. Behind `trapezoid`.
#[pyfunction]
#[pyo3(name = "_trapezoid", signature = (values, positions, step, axis))]
pub fn trapezoid_rounded(
    values: &Bound<PyAny>,
    positions: Option<&Bound<PyAny>>,
    step: f64,
    axis: usize,
) -> PyResult<PyTensor> {
    let values = borrow_tensor(values)?;
    let positions = positions.map(borrow_tensor).transpose()?;
    engine::ops::reduction::trapezoid_integral(
        values.tensor(),
        positions.as_ref().map(|positions| positions.tensor()),
        step,
        axis,
    )
    .map(PyTensor::from_tensor)
    .map_err(_convert_error)
}

/// Piecewise linear interpolation of float64 samples at float64 queries,
/// each value the float64 nearest the exact one. Behind `interp`.
#[pyfunction]
#[pyo3(name = "_interp", signature = (query, points, values, left, right, period))]
pub fn interp_rounded(
    query: &Bound<PyAny>,
    points: &Bound<PyAny>,
    values: &Bound<PyAny>,
    left: Option<f64>,
    right: Option<f64>,
    period: Option<f64>,
) -> PyResult<PyTensor> {
    let (query, points, values) = (
        borrow_tensor(query)?,
        borrow_tensor(points)?,
        borrow_tensor(values)?,
    );
    engine::ops::search::interp(
        query.tensor(),
        points.tensor(),
        values.tensor(),
        left,
        right,
        period,
    )
    .map(PyTensor::from_tensor)
    .map_err(_convert_error)
}

/// The overlaps `start..start + count` of the full correlation of two 1-D
/// float sequences, the kernel reversed first where `flip`, each the float
/// nearest its exact dot. Behind `correlate` and `convolve`.
#[pyfunction]
#[pyo3(name = "_sliding", signature = (signal, kernel, flip, start, count))]
pub fn sliding_rounded(
    signal: &Bound<PyAny>,
    kernel: &Bound<PyAny>,
    flip: bool,
    start: usize,
    count: usize,
) -> PyResult<PyTensor> {
    let (signal, kernel) = (borrow_tensor(signal)?, borrow_tensor(kernel)?);
    engine::ops::linalg::sliding_products(signal.tensor(), kernel.tensor(), flip, start, count)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// The finite differences of a float tensor along `axis`, `step` apart or
/// at `positions`, each the float nearest its exact stencil. Behind
/// `gradient`.
#[pyfunction]
#[pyo3(name = "_gradient", signature = (values, positions, step, axis, edge_order))]
pub fn gradient_rounded(
    values: &Bound<PyAny>,
    positions: Option<&Bound<PyAny>>,
    step: f64,
    axis: usize,
    edge_order: usize,
) -> PyResult<PyTensor> {
    let values = borrow_tensor(values)?;
    let positions = positions.map(borrow_tensor).transpose()?;
    engine::ops::arithmetic::finite_differences(
        values.tensor(),
        step,
        positions.as_ref().map(|positions| positions.tensor()),
        axis,
        edge_order,
    )
    .map(PyTensor::from_tensor)
    .map_err(_convert_error)
}

/// Degrees to radians, each element the float nearest `input · π / 180`.
/// Behind `deg2rad`.
#[pyfunction]
#[pyo3(name = "_deg2rad", signature = (input))]
pub fn deg2rad_rounded(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    engine::ops::arithmetic::deg2rad(borrow_tensor(input)?.tensor())
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// Radians to degrees, each element the float nearest `input · 180 / π`.
/// Behind `rad2deg`.
#[pyfunction]
#[pyo3(name = "_rad2deg", signature = (input))]
pub fn rad2deg_rounded(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    engine::ops::arithmetic::rad2deg(borrow_tensor(input)?.tensor())
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// `input + value · tensor1 · tensor2`, each element the float nearest the
/// exact value. Behind `addcmul`.
#[pyfunction]
#[pyo3(name = "_addcmul", signature = (input, tensor1, tensor2, value))]
pub fn addcmul_rounded(
    input: &Bound<PyAny>,
    tensor1: &Bound<PyAny>,
    tensor2: &Bound<PyAny>,
    value: f64,
) -> PyResult<PyTensor> {
    let (input, tensor1, tensor2) = (
        borrow_tensor(input)?,
        borrow_tensor(tensor1)?,
        borrow_tensor(tensor2)?,
    );
    engine::ops::arithmetic::addcmul(input.tensor(), tensor1.tensor(), tensor2.tensor(), value)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// `input + value · tensor1 / tensor2`, each element the float nearest the
/// exact value. Behind `addcdiv`.
#[pyfunction]
#[pyo3(name = "_addcdiv", signature = (input, tensor1, tensor2, value))]
pub fn addcdiv_rounded(
    input: &Bound<PyAny>,
    tensor1: &Bound<PyAny>,
    tensor2: &Bound<PyAny>,
    value: f64,
) -> PyResult<PyTensor> {
    let (input, tensor1, tensor2) = (
        borrow_tensor(input)?,
        borrow_tensor(tensor1)?,
        borrow_tensor(tensor2)?,
    );
    engine::ops::arithmetic::addcdiv(input.tensor(), tensor1.tensor(), tensor2.tensor(), value)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// `beta · input + alpha · (mat1 @ mat2)` for float operands of one width,
/// each entry the float nearest its exact value, the scales floats of that
/// width. Behind `addmm` and `baddbmm`.
#[pyfunction]
#[pyo3(name = "_affine_product", signature = (input, mat1, mat2, beta, alpha))]
pub fn affine_product_rounded(
    input: &Bound<PyAny>,
    mat1: &Bound<PyAny>,
    mat2: &Bound<PyAny>,
    beta: f64,
    alpha: f64,
) -> PyResult<PyTensor> {
    let (input, mat1, mat2) = (
        borrow_tensor(input)?,
        borrow_tensor(mat1)?,
        borrow_tensor(mat2)?,
    );
    engine::ops::linalg::affine_product(input.tensor(), mat1.tensor(), mat2.tensor(), beta, alpha)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// The `p`-distance, `p` 1 or 2, between corresponding rows of `a` and `b`
/// with every difference shifted by `shift`, each rounded once. Behind the
/// distance functions, which broadcast and differentiate.
#[pyfunction]
#[pyo3(name = "_row_distances", signature = (a, b, p, shift))]
pub fn row_distances_rounded(
    a: &Bound<PyAny>,
    b: &Bound<PyAny>,
    p: f64,
    shift: f64,
) -> PyResult<PyTensor> {
    let (a, b) = (borrow_tensor(a)?, borrow_tensor(b)?);
    engine::ops::reduction::row_distances(a.tensor(), b.tensor(), p, shift)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// The gradient in `a` of each `_row_distances` distance at `grad`, a value
/// a row: each entry rounded once, the gradient in `b` its negative.
#[pyfunction]
#[pyo3(name = "_row_distance_slopes", signature = (a, b, p, shift, grad))]
pub fn row_distance_slopes_rounded(
    a: &Bound<PyAny>,
    b: &Bound<PyAny>,
    p: f64,
    shift: f64,
    grad: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let (a, b, grad) = (borrow_tensor(a)?, borrow_tensor(b)?, borrow_tensor(grad)?);
    engine::ops::reduction::row_distance_slopes(a.tensor(), b.tensor(), p, shift, grad.tensor())
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// Every `p`-distance, `p` 1 or 2, between the rows of `a`, `[batch, n, d]`,
/// and of `b`, `[batch, m, d]`, each rounded once. Behind `cdist`.
#[pyfunction]
#[pyo3(name = "_cross_distances", signature = (a, b, p))]
pub fn cross_distances_rounded(a: &Bound<PyAny>, b: &Bound<PyAny>, p: f64) -> PyResult<PyTensor> {
    let (a, b) = (borrow_tensor(a)?, borrow_tensor(b)?);
    engine::ops::reduction::cross_distances(a.tensor(), b.tensor(), p)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// The gradient in `a` of each `_cross_distances` distance at `grad`,
/// `[batch, n, m]`, each entry rounded once; the gradient in `b` is this
/// with the two swapped and `grad` transposed.
#[pyfunction]
#[pyo3(name = "_cross_distance_slopes", signature = (a, b, p, grad))]
pub fn cross_distance_slopes_rounded(
    a: &Bound<PyAny>,
    b: &Bound<PyAny>,
    p: f64,
    grad: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let (a, b, grad) = (borrow_tensor(a)?, borrow_tensor(b)?, borrow_tensor(grad)?);
    engine::ops::reduction::cross_distance_slopes(a.tensor(), b.tensor(), p, grad.tensor())
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// Each slice along `dim` over the greater of its `p`-norm and `eps`, or
/// with `capped` each slice whose norm exceeds `eps` scaled back to it.
///
/// `p` is above zero, zero, or an infinity of either sign, and each element
/// is the float nearest the exact value. With it, whether each slice was
/// taken over its norm. Behind `normalize` and `renorm`, which differentiate.
#[pyfunction]
#[pyo3(name = "_normalized", signature = (input, p, dim, eps, capped))]
pub fn normalized_rounded(
    input: &Bound<PyAny>,
    p: f64,
    dim: usize,
    eps: f64,
    capped: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let input = borrow_tensor(input)?;
    engine::ops::reduction::normalized_slices(input.tensor(), p, dim, eps, capped)
        .map(|(quotients, over)| {
            (
                PyTensor::from_tensor(quotients),
                PyTensor::from_tensor(over),
            )
        })
        .map_err(_convert_error)
}

/// Group normalization: each sample's channels in `groups` runs, each run
/// standardized over itself, then each value times its channel's weight
/// plus its bias, each output the value nearest its exact one. `weight` and
/// `bias` hold one value a channel and share the input's dtype.
#[pyfunction]
#[pyo3(name = "_group_norm", signature = (input, groups, weight=None, bias=None, eps=1e-5))]
pub fn group_norm_rounded(
    input: &Bound<PyAny>,
    groups: usize,
    weight: Option<&Bound<PyAny>>,
    bias: Option<&Bound<PyAny>>,
    eps: f64,
) -> PyResult<PyTensor> {
    let input = borrow_tensor(input)?;
    let weight = borrow_optional_tensor(weight)?;
    let bias = borrow_optional_tensor(bias)?;
    engine::ops::normalization::group_norm(
        input.tensor(),
        groups,
        weight.as_deref().map(|w| w.tensor()),
        bias.as_deref().map(|b| b.tensor()),
        eps,
    )
    .map(PyTensor::from_tensor)
    .map_err(_convert_error)
}

/// What a training step of `instance_norm` leaves in its running buffers:
/// each channel's `(1 - m) old + m new`, the value nearest its exact one,
/// and None for a buffer not given. The buffers share the input's dtype.
#[pyfunction]
#[pyo3(name = "_instance_running", signature = (input, running_mean, running_var, momentum))]
pub fn instance_running_rounded(
    input: &Bound<PyAny>,
    running_mean: Option<&Bound<PyAny>>,
    running_var: Option<&Bound<PyAny>>,
    momentum: f64,
) -> PyResult<(Option<PyTensor>, Option<PyTensor>)> {
    let input = borrow_tensor(input)?;
    let mean = borrow_optional_tensor(running_mean)?;
    let var = borrow_optional_tensor(running_var)?;
    let [mean, var] = engine::ops::normalization::instance_running(
        input.tensor(),
        mean.as_deref().map(|t| t.tensor()),
        var.as_deref().map(|t| t.tensor()),
        momentum,
    )
    .map_err(_convert_error)?;
    Ok((
        mean.map(PyTensor::from_tensor),
        var.map(PyTensor::from_tensor),
    ))
}

/// The gradient of `_normalized`'s quotients in their input at `grad`, each
/// slice along `dim` taken by its flag in `over` as the forward returned it:
/// `scale` times `g` less its part along the norm's own slopes, over the
/// norm, where the flag is set, and `g / under` where it is not -- each entry
/// the value of the dtype nearest its exact value, an exact zero `+0`.
#[pyfunction]
#[pyo3(name = "_normalized_backward", signature = (input, grad, over, p, dim, scale, under))]
pub fn normalized_backward_rounded(
    input: &Bound<PyAny>,
    grad: &Bound<PyAny>,
    over: &Bound<PyAny>,
    p: f64,
    dim: usize,
    scale: f64,
    under: f64,
) -> PyResult<PyTensor> {
    let (input, grad, over) = (
        borrow_tensor(input)?,
        borrow_tensor(grad)?,
        borrow_tensor(over)?,
    );
    engine::ops::reduction::normalized_gradient_slices(
        input.tensor(),
        grad.tensor(),
        over.tensor(),
        p,
        dim,
        (scale, under),
    )
    .map(PyTensor::from_tensor)
    .map_err(_convert_error)
}

/// The sampling grid of a batch of affine maps over an output of the
/// spatial sizes `size`, each entry the float nearest its exact value.
/// Behind `affine_grid`, which differentiates.
#[pyfunction]
#[pyo3(name = "_affine_grid", signature = (theta, size, align_corners))]
pub fn affine_grid_rounded(
    theta: &Bound<PyAny>,
    size: Vec<usize>,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let theta = borrow_tensor(theta)?;
    engine::ops::affine_grid::affine_grid(theta.tensor(), &size, align_corners)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// The gradient of `_affine_grid` in its maps, from `grad`, each entry the
/// float nearest its exact value.
#[pyfunction]
#[pyo3(name = "_affine_grid_backward", signature = (grad, size, align_corners))]
pub fn affine_grid_backward_rounded(
    grad: &Bound<PyAny>,
    size: Vec<usize>,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let grad = borrow_tensor(grad)?;
    engine::ops::affine_grid::affine_grid_backward(grad.tensor(), &size, align_corners)
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// The covariance matrix of the rows of `input`, or with `correlation` their correlation matrix.
///
/// Each entry is the float nearest the exact one; `fweights` and `aweights`
/// weigh the observations, and `correction` comes off the divisor. Behind
/// `cov` and `corrcoef`, which differentiate.
#[pyfunction]
#[pyo3(
    name = "_covariance",
    signature = (input, correction, fweights, aweights, correlation)
)]
pub fn covariance_rounded(
    input: &Bound<PyAny>,
    correction: f64,
    fweights: Option<&Bound<PyAny>>,
    aweights: Option<&Bound<PyAny>>,
    correlation: bool,
) -> PyResult<PyTensor> {
    let input = borrow_tensor(input)?;
    let fweights = borrow_optional_tensor(fweights)?;
    let aweights = borrow_optional_tensor(aweights)?;
    engine::ops::reduction::covariance_matrix(
        input.tensor(),
        correction,
        fweights.as_ref().map(|weights| weights.tensor()),
        aweights.as_ref().map(|weights| weights.tensor()),
        correlation,
    )
    .map(PyTensor::from_tensor)
    .map_err(_convert_error)
}

/// Take the entries `index` names along `dim`, in the order given.
#[pyfunction]
#[pyo3(signature = (input, dim, indices))]
pub fn index_select(
    input: &Bound<PyAny>,
    dim: isize,
    indices: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.index_select(dim, indices)
}

/// Take one element per position, choosing its `dim` coordinate from `index`.
#[pyfunction]
#[pyo3(signature = (input, dim, index))]
pub fn gather(input: &Bound<PyAny>, dim: isize, index: &Bound<PyAny>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    let index_tensor = borrow_tensor(index)?;
    tensor.gather(dim, &index_tensor)
}

/// Write `src` into a copy of `input` at the positions `index` names along `dim`.
#[pyfunction]
#[pyo3(signature = (input, dim, index, src))]
pub fn scatter(
    input: &Bound<PyAny>,
    dim: isize,
    index: &Bound<PyAny>,
    src: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    let index_tensor = borrow_tensor(index)?;
    let src_tensor = borrow_tensor(src)?;
    tensor.scatter(dim, &index_tensor, &src_tensor)
}

/// Like `scatter`, but adds into the target instead of overwriting, so repeated indices accumulate.
#[pyfunction]
#[pyo3(signature = (input, dim, index, src))]
pub fn scatter_add(
    input: &Bound<PyAny>,
    dim: isize,
    index: &Bound<PyAny>,
    src: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    let index_tensor = borrow_tensor(index)?;
    let src_tensor = borrow_tensor(src)?;
    tensor.scatter_add(dim, &index_tensor, &src_tensor)
}

/// Pick from `input` where `condition` is true and from `other` where it is false.
#[pyfunction(name = "where")]
#[pyo3(signature = (condition, input, other))]
pub fn where_function(
    condition: &Bound<PyAny>,
    input: &Bound<PyAny>,
    other: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    match borrow_tensor(input) {
        Ok(tensor) => tensor.where_method(condition, other),
        Err(_) => {
            // A list or number takes its width from `other` when `other` has
            // one, as it would beside it in arithmetic: `where(c, [1, 2],
            // int32_y)` was a float32.
            let operands = operands_from_py(&[input.clone(), other.clone()])?;
            PyTensor::from_tensor(operands[0].clone()).where_method(condition, other)
        }
    }
}

/// Count occurrences of each non-negative integer value.
#[pyfunction]
#[pyo3(signature = (input, weights=None, minlength=0))]
pub fn bincount(
    input: &Bound<PyAny>,
    weights: Option<&Bound<PyAny>>,
    minlength: isize,
) -> PyResult<PyTensor> {
    let input_tensor = one_hot_input_to_tensor(input)?;
    if minlength < 0 {
        return Err(PyValueError::new_err("minlength must be non-negative"));
    }
    let weights_tensor = borrow_optional_tensor(weights)?;
    let output = engine::ops::search::bincount(
        &input_tensor,
        weights_tensor.as_deref().map(PyTensor::tensor),
        minlength as usize,
    )
    .map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(output))
}

/// Expand class indices into a trailing axis of `num_classes` indicators.
#[pyfunction]
#[pyo3(signature = (input, num_classes=None, dtype="float32"))]
pub fn one_hot(
    input: &Bound<PyAny>,
    num_classes: Option<isize>,
    dtype: &str,
) -> PyResult<PyTensor> {
    let input_tensor = one_hot_input_to_tensor(input)?;
    let labels = one_hot_labels(&input_tensor)?;

    let inferred_classes = labels.iter().try_fold(None::<i64>, |max_label, &label| {
        if label < 0 {
            Err(PyValueError::new_err(format!(
                "one_hot class values must be non-negative, got {label}",
            )))
        } else {
            Ok(Some(max_label.map_or(label, |current| current.max(label))))
        }
    })?;

    let classes = match num_classes {
        Some(value) if value < 0 => {
            return Err(PyValueError::new_err(
                "num_classes must be non-negative when provided",
            ));
        }
        Some(value) => value as usize,
        None => inferred_classes
            .map(|max_label| (max_label as usize) + 1)
            .ok_or_else(|| {
                PyValueError::new_err("num_classes must be provided when one_hot input is empty")
            })?,
    };

    let output_dtype = crate::dtype::parse_dtype(dtype)?;
    // One row per label, one column per class, so a single large label decides
    // the width of the whole result: `one_hot(10**18)` infers a quintillion
    // classes and asks for 3.6 EiB. The allocation aborts the process rather
    // than failing, so the size is checked before it is committed to.
    crate::tensor::reject_unallocatable(
        input_tensor.numel().saturating_mul(classes),
        output_dtype,
        "one_hot",
    )?;
    let mut output_shape = input_tensor.shape().dims().to_vec();
    output_shape.push(classes);
    let data = make_one_hot_data(&labels, classes, output_dtype, input_tensor.device())?;
    let output = Tensor::new(
        data,
        Shape::new(output_shape),
        output_dtype,
        input_tensor.device(),
        false,
    );
    Ok(PyTensor::from_tensor(output))
}

/// Replace the positions `mask` selects with `value`.
#[pyfunction]
#[pyo3(signature = (input, mask, value))]
pub fn masked_fill(
    input: &Bound<PyAny>,
    mask: &Bound<PyAny>,
    value: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.masked_fill(mask, value)
}

/// Normalize along `dim` so the values are positive and sum to 1. Shifted by the row maximum, so large inputs do not overflow.
#[pyfunction]
#[pyo3(signature = (input, dim=None))]
pub fn softmax(input: &Bound<PyAny>, dim: Option<isize>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.softmax(dim)
}

/// Logarithm of `softmax`, computed directly rather than as `log(softmax(x))`, which underflows for confident rows.
#[pyfunction]
#[pyo3(signature = (input, dim=None))]
pub fn log_softmax(input: &Bound<PyAny>, dim: Option<isize>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.log_softmax(dim)
}

/// `softmax` over the positions `mask` leaves alone: a true entry is excluded from the max and the sum -- not zeroed after normalizing -- and comes out 0.
#[pyfunction]
#[pyo3(signature = (input, mask, dim=None))]
pub fn masked_softmax(
    input: &Bound<PyAny>,
    mask: &Bound<PyAny>,
    dim: Option<isize>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.masked_softmax(mask, dim)
}

/// `log_softmax` over the positions `mask` selects. See `masked_softmax`.
#[pyfunction]
#[pyo3(signature = (input, mask, dim=None))]
pub fn masked_log_softmax(
    input: &Bound<PyAny>,
    mask: &Bound<PyAny>,
    dim: Option<isize>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.masked_log_softmax(mask, dim)
}

/// Sum over `dim`, or over every element when `dim` is omitted.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn sum(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.sum(dim, Some(keepdim))
}

/// Product over `dim`, or over every element when `dim` is omitted.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn prod(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.prod(dim, Some(keepdim))
}

/// Arithmetic mean over `dim`, or over every element when `dim` is omitted.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn mean(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.mean(dim, Some(keepdim))
}

/// Whether every element is true (or non-zero) over `dim`.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn all(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.all(dim, Some(keepdim))
}

/// Whether any element is true (or non-zero) over `dim`.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn any(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.any(dim, Some(keepdim))
}

/// Pad each axis. `padding` is flat and innermost-axis-first, so `[left, right]` pads the last axis and `[left, right, top, bottom]` the last two. `mode` is "constant" (filled with `value`), "reflect" or "replicate".
#[pyfunction]
#[pyo3(signature = (input, padding, mode="constant", value=0.0))]
pub fn pad(
    input: &Bound<PyAny>,
    padding: Vec<isize>,
    mode: &str,
    value: f64,
) -> PyResult<PyTensor> {
    borrow_tensor(input)?.pad(padding, mode, value)
}

/// Indices of every non-zero (or true) element, as an `[found, ndim]` int64 tensor in row-major order. Row `i` indexes straight back into the input.
#[pyfunction]
pub fn nonzero(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.nonzero()
}

/// How many elements are non-zero (or true), over `dim` or the whole tensor. Reported as int64.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn count_nonzero(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    borrow_tensor(input)?.count_nonzero(dim, Some(keepdim))
}

/// The values a boolean mask selects, as a 1-D tensor. The named form of `tensor[mask]`, and the same call underneath.
#[pyfunction]
pub fn masked_select(input: &Bound<PyAny>, mask: &Bound<PyAny>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.masked_select(mask)
}

/// Largest element over `dim`, values only.
///
/// `max(dim=...)` reports the index alongside, and finding it is most of the
/// cost; see `Tensor.amax`.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn amax(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
    borrow_tensor(input)?.max_values(normalize_optional_axes(dim)?, keepdim)
}

/// Smallest element over `dim`, values only. See [`amax`].
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn amin(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
    borrow_tensor(input)?.min_values(normalize_optional_axes(dim)?, keepdim)
}

/// Like `amax`, ignoring NaN.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanamax(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    borrow_tensor(input)?.nanmax_values(normalize_optional_axes(dim)?, keepdim)
}

/// Like `amin`, ignoring NaN.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanamin(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    borrow_tensor(input)?.nanmin_values(normalize_optional_axes(dim)?, keepdim)
}

/// Largest element over `dim`; with a `dim` it returns the values and their indices.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn max(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<Py<PyAny>> {
    let tensor = borrow_tensor(input)?;
    let py = input.py();
    let dim = normalize_indexed_axis(
        dim,
        "max",
        Some("`amax` reduces as many axes as it is given."),
    )?;
    if let Some(dim) = dim {
        let (values, indices) = tensor
            .tensor()
            .max_with_indices(dim, keepdim)
            .map_err(_convert_error)?;
        let values_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(values))?.into();
        let indices_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(indices))?.into();
        let tuple = PyTuple::new(py, [values_any, indices_any])?;
        let tuple_py: Py<PyTuple> = tuple.into();
        Ok(tuple_py.into())
    } else {
        let values: Py<PyTensor> = Py::new(py, tensor.max_values(None, keepdim)?)?;
        Ok(values.into())
    }
}

/// Smallest element over `dim`; with a `dim` it returns the values and their indices.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn min(input: &Bound<PyAny>, dim: Option<&Bound<PyAny>>, keepdim: bool) -> PyResult<Py<PyAny>> {
    let tensor = borrow_tensor(input)?;
    let py = input.py();
    let dim = normalize_indexed_axis(
        dim,
        "min",
        Some("`amin` reduces as many axes as it is given."),
    )?;
    if let Some(dim) = dim {
        let (values, indices) = tensor
            .tensor()
            .min_with_indices(dim, keepdim)
            .map_err(_convert_error)?;
        let values_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(values))?.into();
        let indices_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(indices))?.into();
        let tuple = PyTuple::new(py, [values_any, indices_any])?;
        let tuple_py: Py<PyTuple> = tuple.into();
        Ok(tuple_py.into())
    } else {
        let values: Py<PyTensor> = Py::new(py, tensor.min_values(None, keepdim)?)?;
        Ok(values.into())
    }
}

/// Index of the largest element over `dim`. Ties go to the first occurrence.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn argmax(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.argmax(dim, Some(keepdim))
}

/// Index of the smallest element over `dim`. Ties go to the first occurrence.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn argmin(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.argmin(dim, Some(keepdim))
}

/// Running sum along `dim`, keeping the input's shape. With no `dim` the tensor is flattened first and the result is a line.
#[pyfunction]
#[pyo3(signature = (input, dim=None))]
pub fn cumsum(input: &Bound<PyAny>, dim: Option<isize>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.cumsum(dim)
}

/// Combine `src` into a copy of `input` at the positions named by `index`, reducing what lands on the same destination. `reduce` is `"sum"`, `"prod"`, `"amax"`, `"amin"` or `"mean"`. `include_self=False` starts each written destination from the reduction's identity instead of its own value; a destination nothing writes to keeps its value either way. `scatter` and `scatter_add` are the replacement and summation forms under their own names.
#[pyfunction]
#[pyo3(signature = (input, dim, index, src, reduce, include_self=true))]
pub fn scatter_reduce(
    input: &Bound<PyAny>,
    dim: isize,
    index: &Bound<PyAny>,
    src: &Bound<PyAny>,
    reduce: &str,
    include_self: bool,
) -> PyResult<PyTensor> {
    let target = PyTensor::from_python_value(input)?;
    let positions = PyTensor::from_python_value(index)?;
    // Written into `target`, so a list or number takes its width.
    let values = PyTensor::from_tensor(tensor_from_py_value(target.tensor(), src)?);
    let how = engine::ops::Reduction::from_name(reduce).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(
        engine::ops::scatter_reduce(
            target.tensor(),
            dim,
            positions.tensor(),
            values.tensor(),
            how,
            include_self,
        )
        .map_err(_convert_error)?,
    ))
}

/// Running maximum along `dim`, as `(values, indices)`. Each index says where the running maximum came from; ties keep the earliest position, and a NaN takes over the running maximum and holds it. Keeps the input's shape.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, dim=-1))]
#[pyo3(text_signature = "(input, dim=-1)")]
pub fn cummax(input: &Bound<PyAny>, dim: isize) -> PyResult<(PyTensor, PyTensor)> {
    let tensor = PyTensor::from_python_value(input)?;
    let (values, indices) = engine::ops::cummax(tensor.tensor(), dim).map_err(_convert_error)?;
    Ok((
        PyTensor::from_tensor(values),
        PyTensor::from_tensor(indices),
    ))
}

/// Running minimum along `dim`, as `(values, indices)`. The mirror of `cummax`, with the same tie and NaN rules.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, dim=-1))]
#[pyo3(text_signature = "(input, dim=-1)")]
pub fn cummin(input: &Bound<PyAny>, dim: isize) -> PyResult<(PyTensor, PyTensor)> {
    let tensor = PyTensor::from_python_value(input)?;
    let (values, indices) = engine::ops::cummin(tensor.tensor(), dim).map_err(_convert_error)?;
    Ok((
        PyTensor::from_tensor(values),
        PyTensor::from_tensor(indices),
    ))
}

/// Running `log(sum(exp(x)))` along `dim`. The accumulation stays in the log domain, so a long axis of log-probabilities does not underflow the way `cumsum` of `exp` would.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, dim=-1))]
#[pyo3(text_signature = "(input, dim=-1)")]
pub fn logcumsumexp(input: &Bound<PyAny>, dim: isize) -> PyResult<PyTensor> {
    let tensor = PyTensor::from_python_value(input)?;
    Ok(PyTensor::from_tensor(
        engine::ops::logcumsumexp(tensor.tensor(), dim).map_err(_convert_error)?,
    ))
}

/// Running product along `dim`, keeping the input's shape. With no `dim` the tensor is flattened first, as in `cumsum`.
#[pyfunction]
#[pyo3(signature = (input, dim=None))]
pub fn cumprod(input: &Bound<PyAny>, dim: Option<isize>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.cumprod(dim)
}

/// Standard deviation over `dim`, each the float nearest the exact root.
/// `unbiased` applies Bessel's correction.
#[pyfunction]
#[pyo3(signature = (input, dim=None, unbiased=true, keepdim=false))]
#[pyo3(name = "std")]
pub fn std_fn(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    unbiased: bool,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.std(dim, Some(unbiased), Some(keepdim))
}

/// Variance over `dim`, each the float nearest the exact variance.
/// `unbiased` applies Bessel's correction.
#[pyfunction]
#[pyo3(signature = (input, dim=None, unbiased=true, keepdim=false))]
pub fn var(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    unbiased: bool,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.var(dim, Some(unbiased), Some(keepdim))
}

/// Vector `p`-norm over `dim`, or over every element when `dim` is omitted.
#[pyfunction]
#[pyo3(signature = (input, p=None, dim=None, keepdim=false))]
pub fn norm(
    input: &Bound<PyAny>,
    p: Option<&Bound<PyAny>>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.norm(p, dim, Some(keepdim))
}

/// `log(sum(exp(x)))` over `dim`, shifted by the maximum so large values do not overflow.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn logsumexp(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.logsumexp(dim, Some(keepdim))
}

/// Like `sum`, treating NaN as zero. An all-NaN slice sums to 0.
///
/// Each is the float nearest the exact sum of the values that are not NaN.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nansum(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nansum(dim, Some(keepdim))
}

/// Like `mean`, ignoring NaN. A slice that is entirely NaN gives NaN.
///
/// Each is the float nearest the exact mean of the values that are not NaN.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanmean(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanmean(dim, Some(keepdim))
}

/// Like `prod`, treating NaN as one. An all-NaN slice gives 1.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanprod(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanprod(dim, Some(keepdim))
}

/// Like `var`, of the values that are not NaN.
///
/// Each is the float nearest the exact variance of those values.
#[pyfunction]
#[pyo3(signature = (input, dim=None, unbiased=true, keepdim=false))]
pub fn nanvar(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    unbiased: bool,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanvar(dim, Some(unbiased), Some(keepdim))
}

/// Like `std`, of the values that are not NaN.
///
/// Each is the float nearest the exact root of the variance of those values.
#[pyfunction]
#[pyo3(signature = (input, dim=None, unbiased=true, keepdim=false))]
pub fn nanstd(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    unbiased: bool,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanstd(dim, Some(unbiased), Some(keepdim))
}

/// Like `argmax`, ignoring NaN. An all-NaN slice has no index and raises.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanargmax(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanargmax(dim, Some(keepdim))
}

/// Like `argmin`, ignoring NaN. An all-NaN slice has no index and raises.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanargmin(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanargmin(dim, Some(keepdim))
}

/// Like `max`, ignoring NaN.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanmax(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<Py<PyAny>> {
    let tensor = borrow_tensor(input)?;
    let py = input.py();
    let dim = normalize_indexed_axis(
        dim,
        "nanmax",
        Some("`nanamax` reduces as many axes as it is given."),
    )?;
    if let Some(dim) = dim {
        let (values, indices) = tensor
            .tensor()
            .nanmax_with_indices(dim, keepdim)
            .map_err(_convert_error)?;
        let values_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(values))?.into();
        let indices_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(indices))?.into();
        let tuple = PyTuple::new(py, [values_any, indices_any])?;
        let tuple_py: Py<PyTuple> = tuple.into();
        Ok(tuple_py.into())
    } else {
        let values: Py<PyTensor> = Py::new(py, tensor.nanmax_values(None, keepdim)?)?;
        Ok(values.into())
    }
}

/// Like `min`, ignoring NaN.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanmin(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<Py<PyAny>> {
    let tensor = borrow_tensor(input)?;
    let py = input.py();
    let dim = normalize_indexed_axis(
        dim,
        "nanmin",
        Some("`nanamin` reduces as many axes as it is given."),
    )?;
    if let Some(dim) = dim {
        let (values, indices) = tensor
            .tensor()
            .nanmin_with_indices(dim, keepdim)
            .map_err(_convert_error)?;
        let values_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(values))?.into();
        let indices_any: Py<PyAny> = Py::new(py, PyTensor::from_tensor(indices))?.into();
        let tuple = PyTuple::new(py, [values_any, indices_any])?;
        let tuple_py: Py<PyTuple> = tuple.into();
        Ok(tuple_py.into())
    } else {
        let values: Py<PyTensor> = Py::new(py, tensor.nanmin_values(None, keepdim)?)?;
        Ok(values.into())
    }
}

fn finite_predicate(
    input: &Bound<PyAny>,
    predicate: impl FnOnce(&Tensor) -> engine::error::Result<Tensor>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    predicate(tensor.tensor())
        .map(PyTensor::from_tensor)
        .map_err(_convert_error)
}

/// Element-wise test for NaN.
#[pyfunction]
pub fn isnan(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    finite_predicate(input, Tensor::isnan)
}

/// Element-wise test for positive or negative infinity.
#[pyfunction]
pub fn isinf(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    finite_predicate(input, Tensor::isinf)
}

/// Element-wise sign bit, which `-0.0` carries and `0.0` does not.
#[pyfunction]
pub fn signbit(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    finite_predicate(input, Tensor::signbit)
}

/// Element-wise test for a value that is neither NaN nor infinite.
#[pyfunction]
pub fn isfinite(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    finite_predicate(input, Tensor::isfinite)
}

/// Replace NaN with `nan` and the infinities with `posinf`/`neginf`, defaulting to the dtype's finite extremes.
#[pyfunction]
#[pyo3(signature = (input, nan=0.0, posinf=None, neginf=None))]
pub fn nan_to_num(
    input: &Bound<PyAny>,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nan_to_num(nan, posinf, neginf)
}

/// `x` clamped to `[min_val, max_val]`, with no gradient outside them.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, min_val=-1.0, max_val=1.0))]
#[pyo3(text_signature = "(input, min_val=-1.0, max_val=1.0)")]
pub fn hardtanh(input: &Bound<PyAny>, min_val: f64, max_val: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.hardtanh(min_val, max_val)
}

/// `x` where it exceeds `threshold`, `value` everywhere else.
#[pyfunction]
#[pyo3(signature = (input, threshold, value))]
pub fn threshold(input: &Bound<PyAny>, threshold: f64, value: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.threshold(threshold, value)
}

/// Shrink each element towards zero by `lambd`, flattening `[-lambd, lambd]`.
#[pyfunction]
#[pyo3(signature = (input, lambd=0.5))]
pub fn softshrink(input: &Bound<PyAny>, lambd: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.softshrink(lambd)
}

/// `elu` rescaled so its slope is continuous at zero for every `alpha`.
#[pyfunction]
#[pyo3(signature = (input, alpha=1.0))]
pub fn celu(input: &Bound<PyAny>, alpha: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.celu(alpha)
}

/// Normalize along `dim` so the values are positive, sum to 1, and favour the smallest element.
#[pyfunction]
#[pyo3(signature = (input, dim=None))]
pub fn softmin(input: &Bound<PyAny>, dim: Option<isize>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.softmin(dim)
}

/// Cosine of the angle between `input` and `other` along `dim`. Each norm is floored at `eps` on its own, so a zero vector reports a similarity of zero rather than one far outside `[-1, 1]`; each cosine is the float nearest the exact dot over the exact norms so floored, `eps` as the dtype holds it.
#[pyfunction]
#[pyo3(signature = (input, other, dim=1, eps=1e-8))]
pub fn cosine_similarity(
    input: &Bound<PyAny>,
    other: &Bound<PyAny>,
    dim: isize,
    eps: f64,
) -> PyResult<PyTensor> {
    let left = borrow_tensor(input)?;
    let right = borrow_tensor(other)?;
    let result = engine::ops::loss::cosine_similarity(left.tensor(), right.tensor(), dim, eps)
        .map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// Zero out values with magnitude below `lambd`, leaving the rest unchanged.
#[pyfunction]
#[pyo3(signature = (input, lambd=0.5))]
pub fn hardshrink(input: &Bound<PyAny>, lambd: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.hardshrink(lambd)
}

/// Element-wise `log(1 + exp(beta * x)) / beta`. With a `threshold`, the linear `x` above it.
#[pyfunction]
#[pyo3(signature = (input, beta=1.0, threshold=None))]
pub fn softplus(input: &Bound<PyAny>, beta: f64, threshold: Option<f64>) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.softplus(beta, threshold)
}

/// Gaussian Error Linear Unit, `x * Phi(x)`. Pass `approximate=\"tanh\"` for the tanh approximation.
#[pyfunction]
#[pyo3(signature = (input, approximate="none"))]
pub fn gelu(input: &Bound<PyAny>, approximate: &str) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.gelu(approximate)
}

/// Exponential Linear Unit: `x` where positive, `alpha * (exp(x) - 1)` elsewhere.
#[pyfunction]
#[pyo3(signature = (input, alpha=1.0))]
pub fn elu(input: &Bound<PyAny>, alpha: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.elu(alpha)
}

/// `x` where positive, `negative_slope * x` elsewhere.
///
/// The one activation that had no functional form: `relu`, `elu`, `selu`,
/// `silu`, `gelu`, `softplus`, `hardshrink` and `softsign` all did, and
/// `nn.LeakyReLU` existed as a layer, but `F.leaky_relu` did not.
#[pyfunction]
#[pyo3(signature = (input, negative_slope=0.01))]
pub fn leaky_relu(input: &Bound<PyAny>, negative_slope: f64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.leaky_relu(negative_slope)
}

/// Zero everything below the `diagonal`-th diagonal.
#[pyfunction]
#[pyo3(signature = (input, diagonal=0))]
pub fn triu(input: &Bound<PyAny>, diagonal: i64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.triu(diagonal)
}

/// Zero everything above the `diagonal`-th diagonal.
#[pyfunction]
#[pyo3(signature = (input, diagonal=0))]
pub fn tril(input: &Bound<PyAny>, diagonal: i64) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.tril(diagonal)
}

/// The requested diagonal of the last two dimensions, as a new trailing axis.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, offset=0, dim1=-2, dim2=-1))]
#[pyo3(text_signature = "(input, offset=0, dim1=-2, dim2=-1)")]
pub fn diagonal(
    input: &Bound<PyAny>,
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.diagonal(offset, dim1, dim2)
}

/// Sum of the main diagonal.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, offset=0, dim1=-2, dim2=-1))]
#[pyo3(text_signature = "(input, offset=0, dim1=-2, dim2=-1)")]
pub fn trace(input: &Bound<PyAny>, offset: isize, dim1: isize, dim2: isize) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.trace(offset, dim1, dim2)
}

/// Solve the linear system `A x = b` for `x`.
#[pyfunction]
pub fn solve(lhs: &Bound<PyAny>, rhs: &Bound<PyAny>) -> PyResult<PyTensor> {
    let lhs_tensor = borrow_tensor(lhs)?;
    lhs_tensor.solve(rhs)
}

/// Determinant of each square matrix in the stack. Overflows well before it stops being useful -- prefer `slogdet` beyond a few dozen rows.
#[pyfunction]
pub fn det(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.det()
}

/// `(sign, logabsdet)` such that `sign * exp(logabsdet)` is the determinant, which is the form that survives large matrices. A singular matrix gives sign 0 and `-inf`.
#[pyfunction]
pub fn slogdet(input: &Bound<PyAny>) -> PyResult<(PyTensor, PyTensor)> {
    borrow_tensor(input)?.slogdet()
}

/// Inverse of each square matrix in the stack, solved against the identity rather than factorised separately.
#[pyfunction]
pub fn inv(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.inv()
}

/// The distinct values of `input`, ascending, with NaN last and collapsed. Returns the values alone, or a tuple with whichever extras were asked for -- always in one order: where each first occurred, the inverse map, the counts.
#[pyfunction]
#[pyo3(signature = (input, return_inverse=false, return_counts=false, return_index=false))]
pub fn unique(
    py: Python<'_>,
    input: &Bound<PyAny>,
    return_inverse: bool,
    return_counts: bool,
    return_index: bool,
) -> PyResult<Py<PyAny>> {
    let values = PyTensor::from_python_value(input)?;
    let wanted = engine::ops::UniqueWanted {
        index: return_index,
        inverse: return_inverse,
        counts: return_counts,
    };
    let found = engine::ops::unique(values.tensor(), wanted).map_err(_convert_error)?;
    unique_result(py, found)
}

/// The distinct values of *adjacent* runs, in the order they appear. Nothing is sorted, so a value that recurs after something else appears again. Extras come back in one fixed order: where each first occurred, the inverse map, the counts.
#[pyfunction]
#[pyo3(signature = (input, return_inverse=false, return_counts=false, return_index=false))]
pub fn unique_consecutive(
    py: Python<'_>,
    input: &Bound<PyAny>,
    return_inverse: bool,
    return_counts: bool,
    return_index: bool,
) -> PyResult<Py<PyAny>> {
    let values = PyTensor::from_python_value(input)?;
    let wanted = engine::ops::UniqueWanted {
        index: return_index,
        inverse: return_inverse,
        counts: return_counts,
    };
    let found = engine::ops::unique_consecutive(values.tensor(), wanted).map_err(_convert_error)?;
    unique_result(py, found)
}

/// Hand back the values alone, or a tuple of whatever was asked for.
///
/// The arity varies with the flags: asking for nothing extra should not force
/// a caller to unpack a one-tuple.
fn unique_result(py: Python<'_>, found: engine::ops::UniqueParts) -> PyResult<Py<PyAny>> {
    let (values, index, inverse, counts) = found;
    let mut parts: Vec<Py<PyAny>> = vec![Py::new(py, PyTensor::from_tensor(values))?.into()];
    // Values, then where each first occurred, then the inverse map, then the
    // counts -- one fixed order, so a caller asking for two of them can unpack
    // them positionally.
    for extra in [index, inverse, counts].into_iter().flatten() {
        parts.push(Py::new(py, PyTensor::from_tensor(extra))?.into());
    }
    if parts.len() == 1 {
        Ok(parts.remove(0))
    } else {
        let tuple: Py<PyTuple> = PyTuple::new(py, parts)?.into();
        Ok(tuple.into())
    }
}

/// The value occurring most often along `dim`, as `(values, indices)`. Ties go to the smaller value and the index is its first position along `dim`.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it. The default is taken here rather than in
// the signature because `dim` arrives as an object, so that a list of axes
// can be answered with the reason `mode` takes one rather than with pyo3's
// "cannot be interpreted as an integer".
#[pyo3(signature = (input, dim=None, keepdim=false))]
#[pyo3(text_signature = "(input, dim=-1, keepdim=False)")]
pub fn mode(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let dim = normalize_indexed_axis(dim, "mode", None)?.unwrap_or(-1);
    let values = PyTensor::from_python_value(input)?;
    let (found, positions) =
        engine::ops::mode(values.tensor(), dim, keepdim).map_err(_convert_error)?;
    Ok((
        PyTensor::from_tensor(found),
        PyTensor::from_tensor(positions),
    ))
}

/// Where each element of `values` would be inserted into `sorted_sequence` to keep it sorted, as `int64`. `right=True` inserts after any equals rather than before. A batched sequence is matched row for row.
#[pyfunction]
#[pyo3(signature = (sorted_sequence, values, right=false))]
pub fn searchsorted(
    sorted_sequence: &Bound<PyAny>,
    values: &Bound<PyAny>,
    right: bool,
) -> PyResult<PyTensor> {
    // A list on either side is read at the other side's width, so
    // `searchsorted(float64_x, [0.1])` looks for the float64 `0.1` rather
    // than refusing a float32 one.
    let operands = operands_from_py(&[sorted_sequence.clone(), values.clone()])?;
    let result =
        engine::ops::searchsorted(&operands[0], &operands[1], right).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// Which bucket each element of `input` falls in, given one-dimensional `boundaries`. `searchsorted` with the arguments the other way round.
#[pyfunction]
#[pyo3(signature = (input, boundaries, right=false))]
pub fn bucketize(
    input: &Bound<PyAny>,
    boundaries: &Bound<PyAny>,
    right: bool,
) -> PyResult<PyTensor> {
    // Typed as `searchsorted` types them.
    let operands = operands_from_py(&[input.clone(), boundaries.clone()])?;
    let result =
        engine::ops::bucketize(&operands[0], &operands[1], right).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// Ten bins by default, and `bins` may equally be the edges
/// themselves -- an integer means "this many", anything else is a sequence.
/// `None` back from this says the argument was a count, which `bin_count`
/// then reads.
fn parse_bins(value: &Bound<PyAny>) -> PyResult<Option<PyTensor>> {
    match value.extract::<i64>() {
        Ok(count) if count >= 0 => Ok(None),
        Ok(_) => Err(PyValueError::new_err(
            "histogram: the bin count cannot be negative",
        )),
        Err(_) => Ok(Some(PyTensor::from_python_value(value)?)),
    }
}

fn bin_count(value: &Bound<PyAny>) -> PyResult<usize> {
    Ok(value.extract::<i64>()? as usize)
}

/// The edges `histogram` would use, without counting anything into them. For choosing one set of edges and reusing it across several tensors, which is the only way two histograms are comparable. `weights` is accepted and ignored: no edge rule here depends on them, and taking it lets a caller pass `histogram`'s arguments through unchanged.
#[pyfunction]
#[pyo3(signature = (input, bins=None, range=None, weights=None))]
pub fn histogram_bin_edges(
    input: &Bound<PyAny>,
    bins: Option<&Bound<PyAny>>,
    range: Option<(f64, f64)>,
    weights: Option<&Bound<PyAny>>,
) -> PyResult<PyTensor> {
    // Accepted and ignored: no edge rule here depends on them.
    let _ = weights;
    let values = PyTensor::from_python_value(input)?;
    let edges;
    let requested = match bins {
        None => engine::ops::Bins::Count(10),
        Some(value) => {
            edges = parse_bins(value)?;
            match &edges {
                Some(tensor) => engine::ops::Bins::Edges(tensor.tensor()),
                None => engine::ops::Bins::Count(bin_count(value)?),
            }
        }
    };
    let boundaries =
        engine::ops::histogram_edges(values.tensor(), requested, range).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(boundaries))
}

/// The counts in each bin and the edges that defined them, as `(hist, edges)`. `bins` is a bin count or a one-dimensional tensor of edges. Values outside the outermost edges are dropped; the last bin is closed on the right.
#[pyfunction]
#[pyo3(signature = (input, bins=None, range=None, weights=None, density=false))]
pub fn histogram(
    input: &Bound<PyAny>,
    bins: Option<&Bound<PyAny>>,
    range: Option<(f64, f64)>,
    weights: Option<&Bound<PyAny>>,
    density: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let values = PyTensor::from_python_value(input)?;
    let weighted = match weights {
        Some(tensor) => Some(PyTensor::from_python_value(tensor)?),
        None => None,
    };
    let edges;
    let requested = match bins {
        None => engine::ops::Bins::Count(10),
        Some(value) => {
            edges = parse_bins(value)?;
            match &edges {
                Some(tensor) => engine::ops::Bins::Edges(tensor.tensor()),
                None => engine::ops::Bins::Count(bin_count(value)?),
            }
        }
    };
    let (counts, boundaries) = engine::ops::histogram(
        values.tensor(),
        requested,
        range,
        weighted.as_ref().map(|tensor| tensor.tensor()),
        density,
    )
    .map_err(_convert_error)?;
    Ok((
        PyTensor::from_tensor(counts),
        PyTensor::from_tensor(boundaries),
    ))
}

/// Counts over `bins` equal-width bins spanning `[min, max]`, or the data's own range when they are equal. A second spelling of `histogram`.
#[pyfunction]
#[pyo3(signature = (input, bins=crate::Size(100), min=0.0, max=0.0), text_signature = "(input, bins=100, min=0.0, max=0.0)")]
pub fn histc(input: &Bound<PyAny>, bins: crate::Size, min: f64, max: f64) -> PyResult<PyTensor> {
    let bins = bins.get();
    let values = PyTensor::from_python_value(input)?;
    let result = engine::ops::histc(values.tensor(), bins, min, max).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// Einstein summation: `einsum("ij,jk->ik", a, b)` is a matrix product, `"ii"` a trace, `"i,j->ij"` an outer product, `"...ij,...jk->...ik"` a batched one. Omit `->` and the result keeps every subscript used exactly once, in sorted order.
#[pyfunction]
#[pyo3(signature = (equation, *operands))]
pub fn einsum(equation: &str, operands: &Bound<PyTuple>) -> PyResult<PyTensor> {
    if operands.is_empty() {
        return Err(PyValueError::new_err(
            "einsum: at least one operand is required",
        ));
    }
    let items = (0..operands.len())
        .map(|index| operands.get_item(index))
        .collect::<PyResult<Vec<_>>>()?;
    let tensors = operands_from_py(&items)?;
    let result = engine::ops::einsum(equation, &tensors).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// The Moore-Penrose pseudo-inverse of each matrix. `rcond` is relative to the largest singular value; `None` uses `max(m, n) * eps`. Defined for rank-deficient and non-square matrices, where `inv` is not.
#[pyfunction]
#[pyo3(signature = (input, rcond=None))]
pub fn pinv(input: &Bound<PyAny>, rcond: Option<f64>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.pinv(rcond)
}

/// The number of singular values above the tolerance, as `int64` -- the only numerically meaningful rank for inexact entries.
#[pyfunction]
#[pyo3(signature = (input, tol=None))]
pub fn matrix_rank(input: &Bound<PyAny>, tol: Option<f64>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.matrix_rank(tol)
}

/// The 2-norm condition number: the largest singular value over the smallest. Infinity for a singular matrix, which is the true answer.
#[pyfunction]
pub fn cond(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.cond()
}

/// The least-squares solution of `a @ x = b`, and of smallest norm when there are many. Needs neither a square `a` nor full rank.
#[pyfunction]
#[pyo3(signature = (a, b, rcond=None))]
pub fn lstsq(a: &Bound<PyAny>, b: &Bound<PyAny>, rcond: Option<f64>) -> PyResult<PyTensor> {
    borrow_tensor(a)?.lstsq(b, rcond)
}

/// `input` raised to an integer matrix power, by repeated squaring. Zero gives the identity; a negative power inverts first.
#[pyfunction]
pub fn matrix_power(input: &Bound<PyAny>, power: i64) -> PyResult<PyTensor> {
    borrow_tensor(input)?.matrix_power(power)
}

/// A tensor whose diagonal is `input`: the inverse of `diagonal`.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, offset=0, dim1=-2, dim2=-1))]
#[pyo3(text_signature = "(input, offset=0, dim1=-2, dim2=-1)")]
pub fn diag_embed(
    input: &Bound<PyAny>,
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> PyResult<PyTensor> {
    borrow_tensor(input)?.diag_embed(offset, dim1, dim2)
}

/// A matrix from a vector, or the diagonal of a matrix -- whichever the rank of `input` calls for.
#[pyfunction]
#[pyo3(signature = (input, offset=0))]
pub fn diag(input: &Bound<PyAny>, offset: isize) -> PyResult<PyTensor> {
    borrow_tensor(input)?.diag(offset)
}

/// `(U, s, Vh)` for each matrix in the stack, with `A = U @ diag(s) @ Vh` and `s` descending. `full_matrices=False` cuts `U` and `Vh` to the `min(m, n)` columns that carry a singular value.
#[pyfunction]
#[pyo3(signature = (input, full_matrices=true))]
pub fn svd(input: &Bound<PyAny>, full_matrices: bool) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    borrow_tensor(input)?.svd(full_matrices)
}

/// The singular values of each matrix, descending.
#[pyfunction]
pub fn svdvals(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.svdvals()
}

/// `(w, V)` for each symmetric matrix in the stack, with `w` ascending and `A @ V == V @ diag(w)`. Only the lower triangle is read; eigenvectors are determined up to sign.
#[pyfunction]
pub fn eigh(input: &Bound<PyAny>) -> PyResult<(PyTensor, PyTensor)> {
    borrow_tensor(input)?.eigh()
}

/// The eigenvalues of each symmetric matrix, ascending.
#[pyfunction]
pub fn eigvalsh(input: &Bound<PyAny>) -> PyResult<PyTensor> {
    borrow_tensor(input)?.eigvalsh()
}

/// Cholesky factor of each symmetric positive-definite matrix: lower-triangular `L` with `A = L @ L.T`, or `U` with `A = U.T @ U` when `upper=True`.
#[pyfunction]
#[pyo3(signature = (input, upper=false))]
pub fn cholesky(input: &Bound<PyAny>, upper: bool) -> PyResult<PyTensor> {
    borrow_tensor(input)?.cholesky(upper)
}

/// `(Q, R)` for each matrix in the stack, with `A = Q @ R`. `mode="reduced"` gives the thin factors, `mode="complete"` a full square `Q`, and `mode="r"` skips building `Q` entirely -- roughly twice as fast, with an `[m, 0]` `Q` returned in its place.
#[pyfunction]
#[pyo3(signature = (input, mode="reduced"))]
pub fn qr(input: &Bound<PyAny>, mode: &str) -> PyResult<(PyTensor, PyTensor)> {
    borrow_tensor(input)?.qr(mode)
}

/// The packed `LU` of each matrix in the stack, with its row exchanges as zero-based `int64`. `L` is unit lower triangular and lives strictly below the diagonal; `U` is on and above it.
#[pyfunction]
pub fn lu_factor(input: &Bound<PyAny>) -> PyResult<(PyTensor, PyTensor)> {
    borrow_tensor(input)?.lu_factor()
}

/// `(P, L, U)` for each matrix in the stack, with `A = P @ L @ U`.
#[pyfunction]
pub fn lu(input: &Bound<PyAny>) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    borrow_tensor(input)?.lu()
}

/// Solve `A X = B` from the factorisation `lu_factor` produced for `A`, without factorising again.
#[pyfunction]
pub fn lu_solve(
    factors: &Bound<PyAny>,
    pivots: &Bound<PyAny>,
    rhs: &Bound<PyAny>,
) -> PyResult<PyTensor> {
    borrow_tensor(factors)?.lu_solve(pivots, rhs)
}

/// Solve `A X = B` for triangular `A`, reading only the named triangle. `left=False` solves `X A = B`; `unitriangular=True` treats the diagonal as ones.
#[pyfunction]
#[pyo3(signature = (a, b, upper=false, left=true, unitriangular=false))]
pub fn solve_triangular(
    a: &Bound<PyAny>,
    b: &Bound<PyAny>,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> PyResult<PyTensor> {
    borrow_tensor(a)?.solve_triangular(b, upper, left, unitriangular)
}

/// Solve `A X = B` given the Cholesky factor of `A` rather than `A` itself.
#[pyfunction]
#[pyo3(signature = (b, factor, upper=false))]
pub fn cholesky_solve(b: &Bound<PyAny>, factor: &Bound<PyAny>, upper: bool) -> PyResult<PyTensor> {
    borrow_tensor(b)?.cholesky_solve(factor, upper)
}

/// The `k` largest elements along `dim`, with their indices. Pass `largest=False` for the smallest.
#[pyfunction]
#[pyo3(signature = (input, k, dim=None, largest=true, sorted=true))]
pub fn topk(
    input: &Bound<PyAny>,
    k: isize,
    dim: Option<isize>,
    largest: bool,
    sorted: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let tensor = borrow_tensor(input)?;
    tensor.topk(k, dim, Some(largest), Some(sorted))
}

/// Sort along `dim`, returning the sorted values and the indices that produced them.
#[pyfunction]
#[pyo3(signature = (input, dim=None, descending=false, stable=false))]
pub fn sort(
    input: &Bound<PyAny>,
    dim: Option<isize>,
    descending: bool,
    stable: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let tensor = borrow_tensor(input)?;
    tensor.sort(dim, Some(descending), Some(stable))
}

/// The indices that would sort along `dim`.
#[pyfunction]
#[pyo3(signature = (input, dim=None, descending=false, stable=false))]
pub fn argsort(
    input: &Bound<PyAny>,
    dim: Option<isize>,
    descending: bool,
    stable: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.argsort(dim, Some(descending), Some(stable))
}

/// Middle element over `dim`. For an even count this is the lower of the two, not their average -- use `quantile(0.5)` for the interpolated definition.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn median(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<Py<PyAny>> {
    let tensor = borrow_tensor(input)?;
    let dim = normalize_indexed_axis(
        dim,
        "median",
        Some("`nanmedian` and `quantile(0.5)` each reduce as many axes as they are given."),
    )?;
    let (values, indices_opt) = tensor.median_with_indices(dim, keepdim)?;
    let py = input.py();
    if dim.is_some() {
        let indices = indices_opt.ok_or_else(|| {
            PyRuntimeError::new_err("median returned no indices for the requested dimension")
        })?;
        let values_any: Py<PyAny> = Py::new(py, values)?.into();
        let indices_any: Py<PyAny> = Py::new(py, indices)?.into();
        let tuple = PyTuple::new(py, [values_any, indices_any])?;
        let tuple_py: Py<PyTuple> = tuple.into();
        Ok(tuple_py.into())
    } else {
        let values_py: Py<PyTensor> = Py::new(py, values)?;
        Ok(values_py.into())
    }
}

/// Like `median`, ignoring NaN.
#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn nanmedian(
    input: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanmedian(dim, Some(keepdim))
}

/// The `q`-th quantile over `dim`, interpolating between neighbouring elements.
#[pyfunction]
#[pyo3(signature = (input, q, dim=None, keepdim=false, interpolation="linear"))]
pub fn quantile(
    input: &Bound<PyAny>,
    q: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
    interpolation: &str,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.quantile(q, dim, Some(keepdim), Some(interpolation))
}

/// Like `quantile`, ignoring NaN.
#[pyfunction]
#[pyo3(signature = (input, q, dim=None, keepdim=false, interpolation="linear"))]
pub fn nanquantile(
    input: &Bound<PyAny>,
    q: &Bound<PyAny>,
    dim: Option<&Bound<PyAny>>,
    keepdim: bool,
    interpolation: &str,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    tensor.nanquantile(q, dim, Some(keepdim), Some(interpolation))
}

/// Normalize over the trailing `normalized_shape` dimensions using that slice's own mean and variance, then scale and shift.
#[pyfunction]
#[pyo3(signature = (input, normalized_shape, weight=None, bias=None, eps=1e-5))]
pub fn layer_norm(
    input: &Bound<PyAny>,
    normalized_shape: &Bound<PyAny>,
    weight: Option<&Bound<PyAny>>,
    bias: Option<&Bound<PyAny>>,
    eps: f64,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    let shape = parse_normalized_shape(normalized_shape)?;
    let weight_tensor = borrow_optional_tensor(weight)?;
    let bias_tensor = borrow_optional_tensor(bias)?;
    tensor.layer_norm(
        shape.into_iter().map(crate::Size).collect(),
        weight_tensor.as_deref(),
        bias_tensor.as_deref(),
        Some(eps),
    )
}

/// Root-mean-square layer normalization (RMSNorm) — the normalization used by
/// LLaMA/Mistral/Gemma and most modern LLMs. Normalizes by the RMS over
/// `normalized_shape` (no mean subtraction, no bias) and rescales by `weight`.
#[pyfunction]
#[pyo3(signature = (input, normalized_shape, weight=None, eps=1e-6))]
pub fn rms_norm(
    input: &Bound<PyAny>,
    normalized_shape: &Bound<PyAny>,
    weight: Option<&Bound<PyAny>>,
    eps: f64,
) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    let shape = parse_normalized_shape(normalized_shape)?;
    let weight_tensor = borrow_optional_tensor(weight)?;
    tensor.rms_norm(
        shape.into_iter().map(crate::Size).collect(),
        weight_tensor.as_deref(),
        eps,
    )
}

/// Scaled dot-product attention — the core Transformer primitive
/// (Vaswani et al., 2017). Computes `softmax(Q Kᵀ / sqrt(E) + bias) V` over the
/// key axis, fully differentiable through `query`, `key`, `value` and a float
/// `attn_mask`. Leading batch axes broadcast, so multi-head layouts
/// `(batch, heads, seq, dim)` work directly.
///
/// `attn_mask` is broadcastable to the scores `(..., L, S)`: a float mask is
/// added to the scores (use `-inf` to disallow), a bool mask keeps `True`
/// positions and disables `False` ones. `is_causal=True` applies an
/// autoregressive mask (position i attends only to j <= i), aligned to the
/// bottom right when `L != S` -- so the queries are the last `L` of the `S`
/// positions, as when keys from earlier steps are kept; with an explicit
/// `attn_mask` as well, a position must pass both. `scale` overrides the
/// default `1/sqrt(E)`.
#[pyfunction]
#[pyo3(signature = (query, key, value, attn_mask=None, is_causal=false, scale=None))]
pub fn scaled_dot_product_attention(
    query: &Bound<PyAny>,
    key: &Bound<PyAny>,
    value: &Bound<PyAny>,
    attn_mask: Option<&Bound<PyAny>>,
    is_causal: bool,
    scale: Option<f64>,
) -> PyResult<PyTensor> {
    let q = borrow_tensor(query)?;
    let k = borrow_tensor(key)?;
    let v = borrow_tensor(value)?;
    let mask = borrow_optional_tensor(attn_mask)?;
    let result = engine::ops::scaled_dot_product_attention(
        q.tensor(),
        k.tensor(),
        v.tensor(),
        mask.as_deref().map(|m| m.tensor()),
        is_causal,
        scale,
    )
    .map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// Rotary Position Embedding (RoPE; Su et al., 2021) — the positional encoding
/// of LLaMA/Mistral/Qwen and most modern LLMs. Rotates pairs of features of `x`
/// (shape `(..., seq, head_dim)`, even `head_dim`) by position-dependent angles,
/// injecting relative position with no learned parameters. `offset` shifts the
/// starting position (KV-cache decoding); `base` sets the frequency spectrum.
#[pyfunction]
#[pyo3(signature = (x, base=10000.0, offset=crate::Size(0)), text_signature = "(x, base=10000.0, offset=0)")]
pub fn rope(x: &Bound<PyAny>, base: f64, offset: crate::Size) -> PyResult<PyTensor> {
    let offset = offset.get();
    let tensor = borrow_tensor(x)?;
    let result = engine::ops::rope(tensor.tensor(), base, offset).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// Gated Linear Unit (Dauphin et al., 2017). Splits `input` in half along `dim`
/// into `(a, b)` and returns `a * sigmoid(b)` — the gate underlying GLU-family
/// feed-forward blocks (GEGLU, SwiGLU). `dim` must have even length.
#[pyfunction]
// PyO3 renders a negative default as `...`; spelling the signature out
// keeps `help()` honest about it.
#[pyo3(signature = (input, dim=-1))]
#[pyo3(text_signature = "(input, dim=-1)")]
pub fn glu(input: &Bound<PyAny>, dim: isize) -> PyResult<PyTensor> {
    let tensor = borrow_tensor(input)?;
    let result = engine::ops::glu(tensor.tensor(), dim).map_err(_convert_error)?;
    Ok(PyTensor::from_tensor(result))
}

/// Join tensors along an existing dimension. Every other dimension must match.
#[pyfunction]
#[pyo3(signature = (tensors, dim=0))]
pub fn cat(tensors: &Bound<PyList>, dim: isize) -> PyResult<PyTensor> {
    PyTensor::concatenate(tensors, dim)
}

/// Join tensors along a new dimension, which all of them must be shaped alike for.
#[pyfunction]
#[pyo3(signature = (tensors, dim=0))]
pub fn stack(tensors: &Bound<PyList>, dim: isize) -> PyResult<PyTensor> {
    PyTensor::stack(tensors, dim)
}

/// Element-wise test for being within `rtol`/`atol`.
#[pyfunction]
#[pyo3(signature = (input, other, rtol=None, atol=None, equal_nan=false))]
pub fn isclose(
    input: &Bound<PyAny>,
    other: &Bound<PyAny>,
    rtol: Option<f64>,
    atol: Option<f64>,
    equal_nan: bool,
) -> PyResult<PyTensor> {
    let (lhs, rhs) = comparison_pair_from_py(input, other)?;
    PyTensor::isclose_tensors(&lhs, &rhs, rtol, atol, equal_nan)
}

/// Whether two tensors have the same shape and every element equal. NaN is never equal to itself.
#[pyfunction]
pub fn array_equal(input: &Bound<PyAny>, other: &Bound<PyAny>) -> PyResult<bool> {
    let (lhs, rhs) = comparison_pair_from_py(input, other)?;
    PyTensor::array_equal_tensors(&lhs, &rhs)
}

/// Whether every pair of elements is within `rtol`/`atol`.
#[pyfunction]
#[pyo3(signature = (input, other, rtol=None, atol=None, equal_nan=false))]
pub fn allclose(
    input: &Bound<PyAny>,
    other: &Bound<PyAny>,
    rtol: Option<f64>,
    atol: Option<f64>,
    equal_nan: bool,
) -> PyResult<bool> {
    let (lhs, rhs) = comparison_pair_from_py(input, other)?;
    PyTensor::allclose_tensors(&lhs, &rhs, rtol, atol, equal_nan)
}

pub fn register_functional_module(_py: Python, parent: &Bound<PyModule>) -> PyResult<()> {
    parent.add_function(wrap_pyfunction!(flatten, parent)?)?;
    parent.add_function(wrap_pyfunction!(ravel, parent)?)?;
    parent.add_function(wrap_pyfunction!(reshape, parent)?)?;
    parent.add_function(wrap_pyfunction!(view, parent)?)?;
    parent.add_function(wrap_pyfunction!(narrow, parent)?)?;
    parent.add_function(wrap_pyfunction!(first_difference, parent)?)?;
    parent.add_function(wrap_pyfunction!(squeeze, parent)?)?;
    parent.add_function(wrap_pyfunction!(unsqueeze, parent)?)?;
    parent.add_function(wrap_pyfunction!(transpose, parent)?)?;
    parent.add_function(wrap_pyfunction!(swapaxes, parent)?)?;
    parent.add_function(wrap_pyfunction!(swapdims, parent)?)?;
    parent.add_function(wrap_pyfunction!(permute, parent)?)?;
    parent.add_function(wrap_pyfunction!(movedim, parent)?)?;
    parent.add_function(wrap_pyfunction!(moveaxis, parent)?)?;
    parent.add_function(wrap_pyfunction!(expand, parent)?)?;
    parent.add_function(wrap_pyfunction!(repeat, parent)?)?;
    parent.add_function(wrap_pyfunction!(repeat_interleave, parent)?)?;
    parent.add_function(wrap_pyfunction!(flip, parent)?)?;
    parent.add_function(wrap_pyfunction!(roll, parent)?)?;
    parent.add_function(wrap_pyfunction!(clip, parent)?)?;
    parent.add_function(wrap_pyfunction!(clamp, parent)?)?;
    parent.add_function(wrap_pyfunction!(clamp_min, parent)?)?;
    parent.add_function(wrap_pyfunction!(clamp_max, parent)?)?;
    parent.add_function(wrap_pyfunction!(round, parent)?)?;
    parent.add_function(wrap_pyfunction!(floor, parent)?)?;
    parent.add_function(wrap_pyfunction!(frac, parent)?)?;
    parent.add_function(wrap_pyfunction!(ceil, parent)?)?;
    parent.add_function(wrap_pyfunction!(sign, parent)?)?;
    parent.add_function(wrap_pyfunction!(reciprocal, parent)?)?;
    parent.add_function(wrap_pyfunction!(chunk, parent)?)?;
    parent.add_function(wrap_pyfunction!(split, parent)?)?;
    parent.add_function(wrap_pyfunction!(vecdot, parent)?)?;
    parent.add_function(wrap_pyfunction!(weighted_mean, parent)?)?;
    parent.add_function(wrap_pyfunction!(weighted_shares, parent)?)?;
    parent.add_function(wrap_pyfunction!(weighted_deviations, parent)?)?;
    parent.add_function(wrap_pyfunction!(lerp_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(addcmul_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(add_scaled_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(trapezoid_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(interp_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(sliding_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(gradient_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(deg2rad_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(rad2deg_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(addcdiv_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(affine_product_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(row_distances_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(row_distance_slopes_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(cross_distance_slopes_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(cross_distances_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(normalized_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(normalized_backward_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(group_norm_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(instance_running_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(affine_grid_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(affine_grid_backward_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(covariance_rounded, parent)?)?;
    parent.add_function(wrap_pyfunction!(index_select, parent)?)?;
    parent.add_function(wrap_pyfunction!(gather, parent)?)?;
    parent.add_function(wrap_pyfunction!(scatter, parent)?)?;
    parent.add_function(wrap_pyfunction!(scatter_add, parent)?)?;
    parent.add_function(wrap_pyfunction!(where_function, parent)?)?;
    parent.add_function(wrap_pyfunction!(one_hot, parent)?)?;
    parent.add_function(wrap_pyfunction!(bincount, parent)?)?;
    parent.add_function(wrap_pyfunction!(masked_fill, parent)?)?;
    parent.add_function(wrap_pyfunction!(softmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(log_softmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(masked_softmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(masked_log_softmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(sum, parent)?)?;
    parent.add_function(wrap_pyfunction!(prod, parent)?)?;
    parent.add_function(wrap_pyfunction!(mean, parent)?)?;
    parent.add_function(wrap_pyfunction!(all, parent)?)?;
    parent.add_function(wrap_pyfunction!(any, parent)?)?;
    parent.add_function(wrap_pyfunction!(pad, parent)?)?;
    parent.add_function(wrap_pyfunction!(nonzero, parent)?)?;
    parent.add_function(wrap_pyfunction!(count_nonzero, parent)?)?;
    parent.add_function(wrap_pyfunction!(masked_select, parent)?)?;
    parent.add_function(wrap_pyfunction!(max, parent)?)?;
    parent.add_function(wrap_pyfunction!(min, parent)?)?;
    parent.add_function(wrap_pyfunction!(amax, parent)?)?;
    parent.add_function(wrap_pyfunction!(amin, parent)?)?;
    parent.add_function(wrap_pyfunction!(argmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(argmin, parent)?)?;
    parent.add_function(wrap_pyfunction!(cumsum, parent)?)?;
    parent.add_function(wrap_pyfunction!(cumprod, parent)?)?;
    parent.add_function(wrap_pyfunction!(scatter_reduce, parent)?)?;
    parent.add_function(wrap_pyfunction!(cummax, parent)?)?;
    parent.add_function(wrap_pyfunction!(cummin, parent)?)?;
    parent.add_function(wrap_pyfunction!(logcumsumexp, parent)?)?;
    parent.add_function(wrap_pyfunction!(std_fn, parent)?)?;
    parent.add_function(wrap_pyfunction!(var, parent)?)?;
    parent.add_function(wrap_pyfunction!(norm, parent)?)?;
    parent.add_function(wrap_pyfunction!(logsumexp, parent)?)?;
    parent.add_function(wrap_pyfunction!(nansum, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanmean, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanprod, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanvar, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanstd, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanargmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanargmin, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanmin, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanamax, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanamin, parent)?)?;
    parent.add_function(wrap_pyfunction!(isnan, parent)?)?;
    parent.add_function(wrap_pyfunction!(signbit, parent)?)?;
    parent.add_function(wrap_pyfunction!(isinf, parent)?)?;
    parent.add_function(wrap_pyfunction!(isfinite, parent)?)?;
    parent.add_function(wrap_pyfunction!(nan_to_num, parent)?)?;
    parent.add_function(wrap_pyfunction!(relu, parent)?)?;
    parent.add_function(wrap_pyfunction!(hardshrink, parent)?)?;
    parent.add_function(wrap_pyfunction!(celu, parent)?)?;
    parent.add_function(wrap_pyfunction!(hardsigmoid, parent)?)?;
    parent.add_function(wrap_pyfunction!(hardswish, parent)?)?;
    parent.add_function(wrap_pyfunction!(erfcx, parent)?)?;
    parent.add_function(wrap_pyfunction!(i0, parent)?)?;
    parent.add_function(wrap_pyfunction!(i1, parent)?)?;
    parent.add_function(wrap_pyfunction!(i0e, parent)?)?;
    parent.add_function(wrap_pyfunction!(i1e, parent)?)?;
    parent.add_function(wrap_pyfunction!(hardtanh, parent)?)?;
    parent.add_function(wrap_pyfunction!(logsigmoid, parent)?)?;
    parent.add_function(wrap_pyfunction!(mish, parent)?)?;
    parent.add_function(wrap_pyfunction!(relu6, parent)?)?;
    parent.add_function(wrap_pyfunction!(softmin, parent)?)?;
    parent.add_function(wrap_pyfunction!(softshrink, parent)?)?;
    parent.add_function(wrap_pyfunction!(tanhshrink, parent)?)?;
    parent.add_function(wrap_pyfunction!(threshold, parent)?)?;
    parent.add_function(wrap_pyfunction!(sigmoid, parent)?)?;
    parent.add_function(wrap_pyfunction!(softplus, parent)?)?;
    parent.add_function(wrap_pyfunction!(gelu, parent)?)?;
    parent.add_function(wrap_pyfunction!(elu, parent)?)?;
    parent.add_function(wrap_pyfunction!(leaky_relu, parent)?)?;
    parent.add_function(wrap_pyfunction!(selu, parent)?)?;
    parent.add_function(wrap_pyfunction!(silu, parent)?)?;
    parent.add_function(wrap_pyfunction!(softsign, parent)?)?;
    parent.add_function(wrap_pyfunction!(tanh, parent)?)?;
    parent.add_function(wrap_pyfunction!(log2, parent)?)?;
    parent.add_function(wrap_pyfunction!(log10, parent)?)?;
    parent.add_function(wrap_pyfunction!(erf, parent)?)?;
    parent.add_function(wrap_pyfunction!(erfc, parent)?)?;
    parent.add_function(wrap_pyfunction!(erfinv, parent)?)?;
    parent.add_function(wrap_pyfunction!(cbrt, parent)?)?;
    parent.add_function(wrap_pyfunction!(exp2, parent)?)?;
    parent.add_function(wrap_pyfunction!(sinc, parent)?)?;
    parent.add_function(wrap_pyfunction!(lgamma, parent)?)?;
    parent.add_function(wrap_pyfunction!(digamma, parent)?)?;
    parent.add_function(wrap_pyfunction!(polygamma, parent)?)?;
    parent.add_function(wrap_pyfunction!(logit, parent)?)?;
    parent.add_function(wrap_pyfunction!(log1p, parent)?)?;
    parent.add_function(wrap_pyfunction!(expm1, parent)?)?;
    parent.add_function(wrap_pyfunction!(sin, parent)?)?;
    parent.add_function(wrap_pyfunction!(cos, parent)?)?;
    parent.add_function(wrap_pyfunction!(cosine_similarity, parent)?)?;
    parent.add_function(wrap_pyfunction!(tan, parent)?)?;
    parent.add_function(wrap_pyfunction!(asin, parent)?)?;
    parent.add_function(wrap_pyfunction!(acos, parent)?)?;
    parent.add_function(wrap_pyfunction!(atan, parent)?)?;
    parent.add_function(wrap_pyfunction!(atan2, parent)?)?;
    parent.add_function(wrap_pyfunction!(copysign, parent)?)?;
    parent.add_function(wrap_pyfunction!(hypot, parent)?)?;
    parent.add_function(wrap_pyfunction!(ldexp, parent)?)?;
    parent.add_function(wrap_pyfunction!(xlogy, parent)?)?;
    parent.add_function(wrap_pyfunction!(sinh, parent)?)?;
    parent.add_function(wrap_pyfunction!(cosh, parent)?)?;
    parent.add_function(wrap_pyfunction!(asinh, parent)?)?;
    parent.add_function(wrap_pyfunction!(acosh, parent)?)?;
    parent.add_function(wrap_pyfunction!(atanh, parent)?)?;
    parent.add_function(wrap_pyfunction!(rsqrt, parent)?)?;
    parent.add_function(wrap_pyfunction!(abs, parent)?)?;
    parent.add_function(wrap_pyfunction!(sqrt, parent)?)?;
    parent.add_function(wrap_pyfunction!(exp, parent)?)?;
    parent.add_function(wrap_pyfunction!(log, parent)?)?;
    parent.add_function(wrap_pyfunction!(pow, parent)?)?;
    parent.add_function(wrap_pyfunction!(bitwise_and, parent)?)?;
    parent.add_function(wrap_pyfunction!(bitwise_left_shift, parent)?)?;
    parent.add_function(wrap_pyfunction!(bitwise_not, parent)?)?;
    parent.add_function(wrap_pyfunction!(bitwise_count, parent)?)?;
    parent.add_function(wrap_pyfunction!(bitwise_or, parent)?)?;
    parent.add_function(wrap_pyfunction!(bitwise_right_shift, parent)?)?;
    parent.add_function(wrap_pyfunction!(bitwise_xor, parent)?)?;
    parent.add_function(wrap_pyfunction!(logical_and, parent)?)?;
    parent.add_function(wrap_pyfunction!(logical_not, parent)?)?;
    parent.add_function(wrap_pyfunction!(logical_or, parent)?)?;
    parent.add_function(wrap_pyfunction!(logical_xor, parent)?)?;
    parent.add_function(wrap_pyfunction!(matmul, parent)?)?;
    parent.add_function(wrap_pyfunction!(eq, parent)?)?;
    parent.add_function(wrap_pyfunction!(ne, parent)?)?;
    parent.add_function(wrap_pyfunction!(lt, parent)?)?;
    parent.add_function(wrap_pyfunction!(le, parent)?)?;
    parent.add_function(wrap_pyfunction!(gt, parent)?)?;
    parent.add_function(wrap_pyfunction!(ge, parent)?)?;
    parent.add_function(wrap_pyfunction!(floor_divide, parent)?)?;
    parent.add_function(wrap_pyfunction!(fmax, parent)?)?;
    parent.add_function(wrap_pyfunction!(fmin, parent)?)?;
    parent.add_function(wrap_pyfunction!(remainder, parent)?)?;
    parent.add_function(wrap_pyfunction!(nextafter, parent)?)?;
    parent.add_function(wrap_pyfunction!(heaviside, parent)?)?;
    parent.add_function(wrap_pyfunction!(fmod, parent)?)?;
    parent.add_function(wrap_pyfunction!(gcd, parent)?)?;
    parent.add_function(wrap_pyfunction!(lcm, parent)?)?;
    parent.add_function(wrap_pyfunction!(logaddexp, parent)?)?;
    parent.add_function(wrap_pyfunction!(maximum, parent)?)?;
    parent.add_function(wrap_pyfunction!(minimum, parent)?)?;
    parent.add_function(wrap_pyfunction!(triu, parent)?)?;
    parent.add_function(wrap_pyfunction!(tril, parent)?)?;
    parent.add_function(wrap_pyfunction!(diagonal, parent)?)?;
    parent.add_function(wrap_pyfunction!(trace, parent)?)?;
    parent.add_function(wrap_pyfunction!(trunc, parent)?)?;
    parent.add_function(wrap_pyfunction!(solve, parent)?)?;
    parent.add_function(wrap_pyfunction!(det, parent)?)?;
    parent.add_function(wrap_pyfunction!(slogdet, parent)?)?;
    parent.add_function(wrap_pyfunction!(inv, parent)?)?;
    parent.add_function(wrap_pyfunction!(cholesky, parent)?)?;
    parent.add_function(wrap_pyfunction!(qr, parent)?)?;
    parent.add_function(wrap_pyfunction!(svd, parent)?)?;
    parent.add_function(wrap_pyfunction!(einsum, parent)?)?;
    parent.add_function(wrap_pyfunction!(lu_factor, parent)?)?;
    parent.add_function(wrap_pyfunction!(lu, parent)?)?;
    parent.add_function(wrap_pyfunction!(lu_solve, parent)?)?;
    parent.add_function(wrap_pyfunction!(solve_triangular, parent)?)?;
    parent.add_function(wrap_pyfunction!(cholesky_solve, parent)?)?;
    parent.add_function(wrap_pyfunction!(unique, parent)?)?;
    parent.add_function(wrap_pyfunction!(unique_consecutive, parent)?)?;
    parent.add_function(wrap_pyfunction!(mode, parent)?)?;
    parent.add_function(wrap_pyfunction!(searchsorted, parent)?)?;
    parent.add_function(wrap_pyfunction!(bucketize, parent)?)?;
    parent.add_function(wrap_pyfunction!(histogram, parent)?)?;
    parent.add_function(wrap_pyfunction!(histc, parent)?)?;
    parent.add_function(wrap_pyfunction!(histogram_bin_edges, parent)?)?;
    parent.add_function(wrap_pyfunction!(pinv, parent)?)?;
    parent.add_function(wrap_pyfunction!(matrix_rank, parent)?)?;
    parent.add_function(wrap_pyfunction!(cond, parent)?)?;
    parent.add_function(wrap_pyfunction!(lstsq, parent)?)?;
    parent.add_function(wrap_pyfunction!(matrix_power, parent)?)?;
    parent.add_function(wrap_pyfunction!(diag_embed, parent)?)?;
    parent.add_function(wrap_pyfunction!(diag, parent)?)?;
    parent.add_function(wrap_pyfunction!(svdvals, parent)?)?;
    parent.add_function(wrap_pyfunction!(eigh, parent)?)?;
    parent.add_function(wrap_pyfunction!(eigvalsh, parent)?)?;
    parent.add_function(wrap_pyfunction!(topk, parent)?)?;
    parent.add_function(wrap_pyfunction!(sort, parent)?)?;
    parent.add_function(wrap_pyfunction!(argsort, parent)?)?;
    parent.add_function(wrap_pyfunction!(median, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanmedian, parent)?)?;
    parent.add_function(wrap_pyfunction!(quantile, parent)?)?;
    parent.add_function(wrap_pyfunction!(nanquantile, parent)?)?;
    parent.add_function(wrap_pyfunction!(layer_norm, parent)?)?;
    parent.add_function(wrap_pyfunction!(rms_norm, parent)?)?;
    parent.add_function(wrap_pyfunction!(scaled_dot_product_attention, parent)?)?;
    parent.add_function(wrap_pyfunction!(rope, parent)?)?;
    parent.add_function(wrap_pyfunction!(glu, parent)?)?;
    parent.add_function(wrap_pyfunction!(cat, parent)?)?;
    parent.add_function(wrap_pyfunction!(stack, parent)?)?;
    parent.add_function(wrap_pyfunction!(dot, parent)?)?;
    parent.add_function(wrap_pyfunction!(bmm, parent)?)?;
    parent.add_function(wrap_pyfunction!(isclose, parent)?)?;
    parent.add_function(wrap_pyfunction!(array_equal, parent)?)?;
    parent.add_function(wrap_pyfunction!(allclose, parent)?)?;
    Ok(())
}
