// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;
use engine::ops::loss::check_reduction;
#[pymethods]
impl PyReLU {
    /// Create a new ReLU layer
    #[new]
    fn new() -> PyClassInitializer<Self> {
        let relu = ReLU::new();
        PyClassInitializer::from(PyModule::from_relu(relu)).add_subclass(Self)
    }
}

/// Sigmoid activation layer
#[pyclass(name = "Sigmoid", module = "minitensor.nn", extends = PyModule)]
pub struct PySigmoid;

#[pymethods]
impl PySigmoid {
    /// Create a new Sigmoid layer
    #[new]
    fn new() -> PyClassInitializer<Self> {
        let sigmoid = Sigmoid::new();
        PyClassInitializer::from(PyModule::from_sigmoid(sigmoid)).add_subclass(Self)
    }
}

/// Tanh activation layer
#[pyclass(name = "Tanh", module = "minitensor.nn", extends = PyModule)]
pub struct PyTanh;

#[pymethods]
impl PyTanh {
    /// Create a new Tanh layer
    #[new]
    fn new() -> PyClassInitializer<Self> {
        let tanh = Tanh::new();
        PyClassInitializer::from(PyModule::from_tanh(tanh)).add_subclass(Self)
    }
}

/// Softmax activation layer
#[pyclass(name = "Softmax", module = "minitensor.nn", extends = PyModule)]
pub struct PySoftmax;

#[pymethods]
impl PySoftmax {
    /// Create a new Softmax layer
    #[new]
    #[pyo3(signature = (dim=None))]
    fn new(dim: Option<isize>) -> PyClassInitializer<Self> {
        let softmax = Softmax::new(dim);
        PyClassInitializer::from(PyModule::from_softmax(softmax)).add_subclass(Self)
    }

    /// Get the dimension along which softmax is computed
    #[getter]
    fn dim(slf: PyRef<Self>) -> PyResult<Option<isize>> {
        let module = slf.as_ref();
        if let ModuleType::Softmax(layer) = module.inner.get()? {
            Ok(layer.dim())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// LeakyReLU activation layer
#[pyclass(name = "LeakyReLU", module = "minitensor.nn", extends = PyModule)]
pub struct PyLeakyReLU;

#[pymethods]
impl PyLeakyReLU {
    /// Create a new LeakyReLU layer
    #[new]
    #[pyo3(signature = (negative_slope=None))]
    fn new(negative_slope: Option<f64>) -> PyResult<PyClassInitializer<Self>> {
        let negative_slope = negative_slope.unwrap_or(0.01);
        // Refused here rather than on the first call, as the functional form
        // refuses it: a non-finite slope makes every negative input NaN or
        // infinite.
        if !negative_slope.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "LeakyReLU requires a finite negative_slope, got {negative_slope}"
            )));
        }
        let leaky_relu = LeakyReLU::new(Some(negative_slope));
        Ok(PyClassInitializer::from(PyModule::from_leaky_relu(leaky_relu)).add_subclass(Self))
    }

    /// Get the negative slope parameter
    #[getter]
    fn negative_slope(slf: PyRef<Self>) -> PyResult<f64> {
        let module = slf.as_ref();
        if let ModuleType::LeakyReLU(layer) = module.inner.get()? {
            Ok(layer.negative_slope())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// ELU activation layer
#[pyclass(name = "ELU", module = "minitensor.nn", extends = PyModule)]
pub struct PyELU;

#[pymethods]
impl PyELU {
    /// Create a new ELU layer
    #[new]
    #[pyo3(signature = (alpha=None))]
    fn new(alpha: Option<f64>) -> PyResult<PyClassInitializer<Self>> {
        let alpha = alpha.unwrap_or(1.0);
        // As for `LeakyReLU`: a non-finite alpha poisons every negative input.
        if !alpha.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "ELU requires a finite alpha, got {alpha}"
            )));
        }
        let elu = ELU::new(Some(alpha));
        Ok(PyClassInitializer::from(PyModule::from_elu(elu)).add_subclass(Self))
    }

    /// Get the alpha parameter
    #[getter]
    fn alpha(slf: PyRef<Self>) -> PyResult<f64> {
        let module = slf.as_ref();
        if let ModuleType::Elu(layer) = module.inner.get()? {
            Ok(layer.alpha())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// Gaussian Error Linear Unit, `x * Phi(x)`, from the tanh approximation --
/// which is half again as quick and about 5e-4 away from the error function
/// the free `gelu` uses. `approximate="none"` asks for that one instead.
#[pyclass(name = "GELU", module = "minitensor.nn", extends = PyModule)]
pub struct PyGELU;

#[pymethods]
impl PyGELU {
    /// Create a new GELU layer
    #[new]
    #[pyo3(signature = (approximate="tanh"))]
    fn new(approximate: &str) -> PyResult<PyClassInitializer<Self>> {
        let gelu = match approximate {
            "tanh" => GELU::approximate(true),
            "none" => GELU::approximate(false),
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown gelu approximation {other:?}; expected \"none\" or \"tanh\""
                )));
            }
        };
        Ok(PyClassInitializer::from(PyModule::from_gelu(gelu)).add_subclass(Self))
    }
}

/// Dropout layer
#[pyclass(name = "Dropout", module = "minitensor.nn", extends = PyModule)]
pub struct PyDropout;

#[pymethods]
impl PyDropout {
    /// Create a new Dropout layer
    #[new]
    #[pyo3(signature = (p=None))]
    fn new(p: Option<f64>) -> PyResult<PyClassInitializer<Self>> {
        let p = p.unwrap_or(0.5);
        let dropout = Dropout::new(Some(p)).map_err(_convert_error)?;
        Ok(PyClassInitializer::from(PyModule::from_dropout(dropout)).add_subclass(Self))
    }

    /// Get the dropout probability
    #[getter]
    fn p(slf: PyRef<Self>) -> PyResult<f64> {
        let module = slf.as_ref();
        if let ModuleType::Dropout(layer) = module.inner.get()? {
            Ok(layer.p())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// 2D Dropout layer
#[pyclass(name = "Dropout2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyDropout2d;

#[pymethods]
impl PyDropout2d {
    /// Create a new Dropout2d layer
    #[new]
    #[pyo3(signature = (p=None))]
    fn new(p: Option<f64>) -> PyResult<PyClassInitializer<Self>> {
        let p = p.unwrap_or(0.5);
        let dropout = Dropout2d::new(Some(p)).map_err(_convert_error)?;
        Ok(PyClassInitializer::from(PyModule::from_dropout2d(dropout)).add_subclass(Self))
    }

    /// Get the dropout probability
    #[getter]
    fn p(slf: PyRef<Self>) -> PyResult<f64> {
        let module = slf.as_ref();
        if let ModuleType::Dropout2d(layer) = module.inner.get()? {
            Ok(layer.p())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// 1-D convolution over the last dimension, learning `out_channels` filters.
#[pyclass(name = "Conv1d", module = "minitensor.nn", extends = PyModule)]
pub struct PyConv1d;

#[pymethods]
impl PyConv1d {
    /// Create a new Conv1d layer
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=crate::Size(1), padding=None, dilation=crate::Size(1), groups=crate::Size(1), bias=true, device=None, dtype=None), text_signature = "(in_channels, out_channels, kernel_size, stride=1, padding=None, dilation=1, groups=1, bias=True, device=None, dtype=None)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: crate::Size,
        out_channels: crate::Size,
        kernel_size: crate::Size,
        stride: crate::Size,
        padding: Option<&Bound<PyAny>>,
        dilation: crate::Size,
        groups: crate::Size,
        bias: bool,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let in_channels = in_channels.get();
        let out_channels = out_channels.get();
        let kernel_size = kernel_size.get();
        let stride = stride.get();
        let dilation = dilation.get();
        let groups = groups.get();
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;
        let named = named_padding(padding, "Conv1d")?;
        let zeros = match (named, padding) {
            (Some(_), _) | (None, None) => 0,
            (None, Some(value)) => value.extract::<usize>()?,
        };
        let mut layer = Conv1d::new(
            in_channels,
            out_channels,
            kernel_size,
            Some(stride),
            Some(zeros),
            Some(dilation),
            Some(groups),
            bias,
            device,
            dtype,
        )
        .map_err(_convert_error)?;
        if named == Some(NamedPadding::Same) {
            layer = layer.with_same_padding().map_err(_convert_error)?;
        }
        Ok(PyClassInitializer::from(PyModule::from_conv1d(layer)).add_subclass(Self))
    }

    #[getter]
    fn in_channels(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::Conv1d(layer) => Ok(layer.in_channels()),
            _ => Err(PyTypeError::new_err("Not a Conv1d layer")),
        }
    }

    #[getter]
    fn out_channels(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::Conv1d(layer) => Ok(layer.out_channels()),
            _ => Err(PyTypeError::new_err("Not a Conv1d layer")),
        }
    }

    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::Conv1d(layer) => Ok(layer.kernel_size()),
            _ => Err(PyTypeError::new_err("Not a Conv1d layer")),
        }
    }

    #[getter]
    fn stride(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::Conv1d(layer) => Ok(layer.stride()),
            _ => Err(PyTypeError::new_err("Not a Conv1d layer")),
        }
    }

    /// The zeros on each side, or `"same"` for a layer built that way.
    #[getter]
    fn padding(slf: PyRef<Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        match slf.as_ref().inner.get()? {
            ModuleType::Conv1d(layer) if layer.is_same_padding() => {
                Ok(pyo3::types::PyString::new(py, "same").into_any().unbind())
            }
            ModuleType::Conv1d(layer) => Ok(layer.padding().into_pyobject(py)?.into_any().unbind()),
            _ => Err(PyTypeError::new_err("Not a Conv1d layer")),
        }
    }
}

/// MaxPool1d layer
#[pyclass(name = "MaxPool1d", module = "minitensor.nn", extends = PyModule)]
pub struct PyMaxPool1d;

#[pymethods]
impl PyMaxPool1d {
    #[new]
    #[pyo3(signature = (kernel_size, stride=None, padding=crate::Size(0)), text_signature = "(kernel_size, stride=None, padding=0)")]
    fn new(
        kernel_size: crate::Size,
        stride: Option<crate::Size>,
        padding: crate::Size,
    ) -> PyResult<PyClassInitializer<Self>> {
        let kernel_size = kernel_size.get();
        let stride = stride.map(crate::Size::get);
        let padding = padding.get();
        // Pooling defaults its stride to the window, unlike convolution.
        let layer = MaxPool1d::new(kernel_size, stride, Some(padding));
        Ok(PyClassInitializer::from(PyModule::from_max_pool1d(layer)).add_subclass(Self))
    }

    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::MaxPool1d(layer) => Ok(layer.kernel_size()),
            _ => Err(PyTypeError::new_err("Not a MaxPool1d layer")),
        }
    }

    #[getter]
    fn stride(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::MaxPool1d(layer) => Ok(layer.stride()),
            _ => Err(PyTypeError::new_err("Not a MaxPool1d layer")),
        }
    }

    #[getter]
    fn padding(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::MaxPool1d(layer) => Ok(layer.padding()),
            _ => Err(PyTypeError::new_err("Not a MaxPool1d layer")),
        }
    }
}

/// AvgPool1d layer
#[pyclass(name = "AvgPool1d", module = "minitensor.nn", extends = PyModule)]
pub struct PyAvgPool1d;

#[pymethods]
impl PyAvgPool1d {
    #[new]
    #[pyo3(signature = (kernel_size, stride=None, padding=crate::Size(0), count_include_pad=true), text_signature = "(kernel_size, stride=None, padding=0, count_include_pad=True)")]
    fn new(
        kernel_size: crate::Size,
        stride: Option<crate::Size>,
        padding: crate::Size,
        count_include_pad: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let kernel_size = kernel_size.get();
        let stride = stride.map(crate::Size::get);
        let padding = padding.get();
        let layer = AvgPool1d::new(kernel_size, stride, Some(padding), count_include_pad);
        Ok(PyClassInitializer::from(PyModule::from_avg_pool1d(layer)).add_subclass(Self))
    }

    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::AvgPool1d(layer) => Ok(layer.kernel_size()),
            _ => Err(PyTypeError::new_err("Not an AvgPool1d layer")),
        }
    }

    #[getter]
    fn stride(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::AvgPool1d(layer) => Ok(layer.stride()),
            _ => Err(PyTypeError::new_err("Not an AvgPool1d layer")),
        }
    }

    #[getter]
    fn padding(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::AvgPool1d(layer) => Ok(layer.padding()),
            _ => Err(PyTypeError::new_err("Not an AvgPool1d layer")),
        }
    }

    #[getter]
    fn count_include_pad(slf: PyRef<Self>) -> PyResult<bool> {
        match slf.as_ref().inner.get()? {
            ModuleType::AvgPool1d(layer) => Ok(layer.count_include_pad()),
            _ => Err(PyTypeError::new_err("Not an AvgPool1d layer")),
        }
    }
}

/// MaxPool2d layer
#[pyclass(name = "MaxPool2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyMaxPool2d;

#[pymethods]
impl PyMaxPool2d {
    /// Create a new MaxPool2d layer
    #[new]
    #[pyo3(signature = (kernel_size, stride=None, padding=None))]
    fn new(
        kernel_size: &Bound<PyAny>,
        stride: Option<&Bound<PyAny>>,
        padding: Option<&Bound<PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let kernel_size = parse_tuple2(kernel_size)?;
        // Pooling defaults its stride to the window, unlike convolution.
        let stride = match stride {
            Some(s) => Some(parse_tuple2(s)?),
            None => None,
        };
        let padding = match padding {
            Some(p) => Some(parse_tuple2(p)?),
            None => None,
        };
        let layer = MaxPool2d::new(kernel_size, stride, padding);
        Ok(PyClassInitializer::from(PyModule::from_max_pool2d(layer)).add_subclass(Self))
    }

    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::MaxPool2d(layer) => Ok(layer.kernel_size()),
            _ => Err(PyTypeError::new_err("Not a MaxPool2d layer")),
        }
    }

    #[getter]
    fn stride(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::MaxPool2d(layer) => Ok(layer.stride()),
            _ => Err(PyTypeError::new_err("Not a MaxPool2d layer")),
        }
    }

    #[getter]
    fn padding(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::MaxPool2d(layer) => Ok(layer.padding()),
            _ => Err(PyTypeError::new_err("Not a MaxPool2d layer")),
        }
    }
}

/// AvgPool2d layer
#[pyclass(name = "AvgPool2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyAvgPool2d;

#[pymethods]
impl PyAvgPool2d {
    /// Create a new AvgPool2d layer
    #[new]
    #[pyo3(signature = (kernel_size, stride=None, padding=None, count_include_pad=true))]
    fn new(
        kernel_size: &Bound<PyAny>,
        stride: Option<&Bound<PyAny>>,
        padding: Option<&Bound<PyAny>>,
        count_include_pad: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let kernel_size = parse_tuple2(kernel_size)?;
        let stride = match stride {
            Some(s) => Some(parse_tuple2(s)?),
            None => None,
        };
        let padding = match padding {
            Some(p) => Some(parse_tuple2(p)?),
            None => None,
        };
        let layer = AvgPool2d::new(kernel_size, stride, padding, Some(count_include_pad));
        Ok(PyClassInitializer::from(PyModule::from_avg_pool2d(layer)).add_subclass(Self))
    }

    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::AvgPool2d(layer) => Ok(layer.kernel_size()),
            _ => Err(PyTypeError::new_err("Not an AvgPool2d layer")),
        }
    }

    #[getter]
    fn stride(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::AvgPool2d(layer) => Ok(layer.stride()),
            _ => Err(PyTypeError::new_err("Not an AvgPool2d layer")),
        }
    }

    #[getter]
    fn count_include_pad(slf: PyRef<Self>) -> PyResult<bool> {
        match slf.as_ref().inner.get()? {
            ModuleType::AvgPool2d(layer) => Ok(layer.count_include_pad()),
            _ => Err(PyTypeError::new_err("Not an AvgPool2d layer")),
        }
    }
}

/// 2-D convolution over the last two dimensions, learning `out_channels` filters.
#[pyclass(name = "Conv2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyConv2d;

#[pymethods]
impl PyConv2d {
    /// Create a new Conv2d layer
    #[new]
    #[pyo3(signature = (
        in_channels,
        out_channels,
        kernel_size,
        stride=None,
        padding=None,
        dilation=None,
        groups=None,
        bias=None,
        device=None,
        dtype=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: crate::Size,
        out_channels: crate::Size,
        kernel_size: &Bound<PyAny>,
        stride: Option<&Bound<PyAny>>,
        padding: Option<&Bound<PyAny>>,
        dilation: Option<&Bound<PyAny>>,
        groups: Option<crate::Size>,
        bias: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let in_channels = in_channels.get();
        let out_channels = out_channels.get();
        let groups = groups.map(crate::Size::get);
        let kernel_size = parse_tuple2(kernel_size)?;
        let stride = match stride {
            Some(s) => parse_tuple2(s)?,
            None => (1, 1),
        };
        let named = named_padding(padding, "Conv2d")?;
        let padding = match (named, padding) {
            (Some(_), _) | (None, None) => (0, 0),
            (None, Some(p)) => parse_tuple2(p)?,
        };
        let dilation = match dilation {
            Some(d) => parse_tuple2(d)?,
            None => (1, 1),
        };
        let groups = groups.unwrap_or(1);
        let bias = bias.unwrap_or(true);
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;

        let mut conv2d = Conv2d::new(
            in_channels,
            out_channels,
            kernel_size,
            Some(stride),
            Some(padding),
            Some(dilation),
            Some(groups),
            bias,
            device,
            dtype,
        )
        .map_err(_convert_error)?;
        if named == Some(NamedPadding::Same) {
            conv2d = conv2d.with_same_padding().map_err(_convert_error)?;
        }

        Ok(PyClassInitializer::from(PyModule::from_conv2d(conv2d)).add_subclass(Self))
    }

    /// Get input channels count
    #[getter]
    fn in_channels(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::Conv2d(layer) = module.inner.get()? {
            Ok(layer.in_channels())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Get output channels count
    #[getter]
    fn out_channels(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::Conv2d(layer) = module.inner.get()? {
            Ok(layer.out_channels())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Get kernel size
    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        let module = slf.as_ref();
        if let ModuleType::Conv2d(layer) = module.inner.get()? {
            Ok(layer.kernel_size())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// ConvTranspose2d layer
#[pyclass(name = "ConvTranspose2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyConvTranspose2d;

#[pymethods]
impl PyConvTranspose2d {
    /// Create a new ConvTranspose2d layer
    #[new]
    #[pyo3(signature = (
        in_channels,
        out_channels,
        kernel_size,
        stride=None,
        padding=None,
        output_padding=None,
        dilation=None,
        groups=None,
        bias=None,
        device=None,
        dtype=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: crate::Size,
        out_channels: crate::Size,
        kernel_size: &Bound<PyAny>,
        stride: Option<&Bound<PyAny>>,
        padding: Option<&Bound<PyAny>>,
        output_padding: Option<&Bound<PyAny>>,
        dilation: Option<&Bound<PyAny>>,
        groups: Option<crate::Size>,
        bias: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let in_channels = in_channels.get();
        let out_channels = out_channels.get();
        let groups = groups.map(crate::Size::get);
        let kernel_size = parse_tuple2(kernel_size)?;
        let stride = match stride {
            Some(s) => parse_tuple2(s)?,
            None => (1, 1),
        };
        let padding = match padding {
            Some(p) => parse_tuple2(p)?,
            None => (0, 0),
        };
        let output_padding = match output_padding {
            Some(p) => parse_tuple2(p)?,
            None => (0, 0),
        };
        let dilation = match dilation {
            Some(d) => parse_tuple2(d)?,
            None => (1, 1),
        };
        let layer = ConvTranspose2d::new(
            in_channels,
            out_channels,
            kernel_size,
            Some(stride),
            Some(padding),
            Some(output_padding),
            Some(dilation),
            Some(groups.unwrap_or(1)),
            bias.unwrap_or(true),
            resolve_device(device)?,
            dtype::resolve_dtype_arg(dtype)?,
        )
        .map_err(_convert_error)?;
        Ok(PyClassInitializer::from(PyModule::from_conv_transpose2d(layer)).add_subclass(Self))
    }

    /// Get input channels count
    #[getter]
    fn in_channels(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::ConvTranspose2d(layer) => Ok(layer.in_channels()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }

    /// Get output channels count
    #[getter]
    fn out_channels(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::ConvTranspose2d(layer) => Ok(layer.out_channels()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }

    /// Get kernel size
    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::ConvTranspose2d(layer) => Ok(layer.kernel_size()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }

    /// Get output padding
    #[getter]
    fn output_padding(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::ConvTranspose2d(layer) => Ok(layer.output_padding()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }
}

/// ConvTranspose1d layer
#[pyclass(name = "ConvTranspose1d", module = "minitensor.nn", extends = PyModule)]
pub struct PyConvTranspose1d;

#[pymethods]
impl PyConvTranspose1d {
    /// Create a new ConvTranspose1d layer
    #[new]
    #[pyo3(signature = (
        in_channels,
        out_channels,
        kernel_size,
        stride=crate::Size(1),
        padding=crate::Size(0),
        output_padding=crate::Size(0),
        dilation=crate::Size(1),
        groups=None,
        bias=None,
        device=None,
        dtype=None
    ), text_signature = "(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, dilation=1, groups=None, bias=None, device=None, dtype=None)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: crate::Size,
        out_channels: crate::Size,
        kernel_size: crate::Size,
        stride: crate::Size,
        padding: crate::Size,
        output_padding: crate::Size,
        dilation: crate::Size,
        groups: Option<crate::Size>,
        bias: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let in_channels = in_channels.get();
        let out_channels = out_channels.get();
        let kernel_size = kernel_size.get();
        let stride = stride.get();
        let padding = padding.get();
        let output_padding = output_padding.get();
        let dilation = dilation.get();
        let groups = groups.map(crate::Size::get);
        let layer = ConvTranspose1d::new(
            in_channels,
            out_channels,
            kernel_size,
            Some(stride),
            Some(padding),
            Some(output_padding),
            Some(dilation),
            Some(groups.unwrap_or(1)),
            bias.unwrap_or(true),
            resolve_device(device)?,
            dtype::resolve_dtype_arg(dtype)?,
        )
        .map_err(_convert_error)?;
        Ok(PyClassInitializer::from(PyModule::from_conv_transpose1d(layer)).add_subclass(Self))
    }

    /// Get input channels count
    #[getter]
    fn in_channels(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::ConvTranspose1d(layer) => Ok(layer.in_channels()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }

    /// Get output channels count
    #[getter]
    fn out_channels(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::ConvTranspose1d(layer) => Ok(layer.out_channels()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }

    /// Get kernel size
    #[getter]
    fn kernel_size(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::ConvTranspose1d(layer) => Ok(layer.kernel_size()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }
}

/// Upsample layer
#[pyclass(name = "Upsample", module = "minitensor.nn", extends = PyModule)]
pub struct PyUpsample;

#[pymethods]
impl PyUpsample {
    /// Create a new Upsample layer
    #[new]
    #[pyo3(signature = (size=None, scale_factor=None, mode="nearest", align_corners=false))]
    fn new(
        size: Option<&Bound<PyAny>>,
        scale_factor: Option<&Bound<PyAny>>,
        mode: &str,
        align_corners: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let parsed_mode =
            engine::ops::interpolate::InterpolateMode::from_name(mode).map_err(_convert_error)?;
        let sizes = match size {
            Some(value) => Some(match value.extract::<usize>() {
                Ok(scalar) => vec![scalar],
                Err(_) => value.extract::<Vec<usize>>()?,
            }),
            None => None,
        };
        let factors = match scale_factor {
            Some(value) => Some(match value.extract::<f64>() {
                Ok(scalar) => vec![scalar],
                Err(_) => value.extract::<Vec<f64>>()?,
            }),
            None => None,
        };
        let layer = Upsample::new(sizes, factors, parsed_mode, align_corners);
        Ok(PyClassInitializer::from(PyModule::from_upsample(layer)).add_subclass(Self))
    }

    /// Whether the first and last output positions sit on the first and last inputs
    #[getter]
    fn align_corners(slf: PyRef<Self>) -> PyResult<bool> {
        match slf.as_ref().inner.get()? {
            ModuleType::Upsample(layer) => Ok(layer.align_corners()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }
}

/// AdaptiveAvgPool2d layer
#[pyclass(name = "AdaptiveAvgPool2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyAdaptiveAvgPool2d;

#[pymethods]
impl PyAdaptiveAvgPool2d {
    /// Create a new AdaptiveAvgPool2d layer
    #[new]
    #[pyo3(signature = (output_size=None))]
    fn new(output_size: Option<&Bound<PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        let size: (usize, usize) = match output_size {
            Some(output_size) => parse_tuple2(output_size)?,
            None => (1, 1),
        };
        let layer = AdaptiveAvgPool2d::new(Some(size));
        Ok(PyClassInitializer::from(PyModule::from_adaptive_avg_pool2d(layer)).add_subclass(Self))
    }

    /// The size every input is pooled down (or up) to
    #[getter]
    fn output_size(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::AdaptiveAvgPool2d(layer) => Ok(layer.output_size()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }
}

/// AdaptiveAvgPool1d layer
#[pyclass(name = "AdaptiveAvgPool1d", module = "minitensor.nn", extends = PyModule)]
pub struct PyAdaptiveAvgPool1d;

#[pymethods]
impl PyAdaptiveAvgPool1d {
    /// Create a new AdaptiveAvgPool1d layer
    #[new]
    #[pyo3(signature = (output_size=None))]
    fn new(output_size: Option<&Bound<PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        let size: usize = match output_size {
            Some(output_size) => output_size.extract::<usize>()?,
            None => 1,
        };
        let layer = AdaptiveAvgPool1d::new(Some(size));
        Ok(PyClassInitializer::from(PyModule::from_adaptive_avg_pool1d(layer)).add_subclass(Self))
    }

    /// The size every input is pooled down (or up) to
    #[getter]
    fn output_size(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::AdaptiveAvgPool1d(layer) => Ok(layer.output_size()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }
}

/// AdaptiveMaxPool2d layer
#[pyclass(name = "AdaptiveMaxPool2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyAdaptiveMaxPool2d;

#[pymethods]
impl PyAdaptiveMaxPool2d {
    /// Create a new AdaptiveMaxPool2d layer
    #[new]
    #[pyo3(signature = (output_size=None))]
    fn new(output_size: Option<&Bound<PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        let size: (usize, usize) = match output_size {
            Some(output_size) => parse_tuple2(output_size)?,
            None => (1, 1),
        };
        let layer = AdaptiveMaxPool2d::new(Some(size));
        Ok(PyClassInitializer::from(PyModule::from_adaptive_max_pool2d(layer)).add_subclass(Self))
    }

    /// The size every input is pooled down (or up) to
    #[getter]
    fn output_size(slf: PyRef<Self>) -> PyResult<(usize, usize)> {
        match slf.as_ref().inner.get()? {
            ModuleType::AdaptiveMaxPool2d(layer) => Ok(layer.output_size()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }
}

/// AdaptiveMaxPool1d layer
#[pyclass(name = "AdaptiveMaxPool1d", module = "minitensor.nn", extends = PyModule)]
pub struct PyAdaptiveMaxPool1d;

#[pymethods]
impl PyAdaptiveMaxPool1d {
    /// Create a new AdaptiveMaxPool1d layer
    #[new]
    #[pyo3(signature = (output_size=None))]
    fn new(output_size: Option<&Bound<PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        let size: usize = match output_size {
            Some(output_size) => output_size.extract::<usize>()?,
            None => 1,
        };
        let layer = AdaptiveMaxPool1d::new(Some(size));
        Ok(PyClassInitializer::from(PyModule::from_adaptive_max_pool1d(layer)).add_subclass(Self))
    }

    /// The size every input is pooled down (or up) to
    #[getter]
    fn output_size(slf: PyRef<Self>) -> PyResult<usize> {
        match slf.as_ref().inner.get()? {
            ModuleType::AdaptiveMaxPool1d(layer) => Ok(layer.output_size()),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            )),
        }
    }
}

/// BatchNorm1d layer
#[pyclass(name = "BatchNorm1d", module = "minitensor.nn", extends = PyModule)]
pub struct PyBatchNorm1d;

#[pymethods]
impl PyBatchNorm1d {
    /// Create a new BatchNorm1d layer
    #[new]
    #[pyo3(signature = (num_features, eps=None, momentum=None, affine=None, device=None, dtype=None))]
    fn new(
        num_features: crate::Size,
        eps: Option<f64>,
        momentum: Option<f64>,
        affine: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let num_features = num_features.get();
        let eps = eps.unwrap_or(1e-5);
        let momentum = momentum.unwrap_or(0.1);
        let affine = affine.unwrap_or(true);
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;

        let batch_norm = BatchNorm1d::with_affine(
            num_features,
            Some(eps),
            Some(momentum),
            affine,
            device,
            dtype,
        )
        .map_err(_convert_error)?;

        Ok(PyClassInitializer::from(PyModule::from_batch_norm1d(batch_norm)).add_subclass(Self))
    }

    /// Get number of features
    #[getter]
    fn num_features(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::BatchNorm1d(layer) = module.inner.get()? {
            Ok(layer.num_features())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// BatchNorm2d layer
#[pyclass(name = "BatchNorm2d", module = "minitensor.nn", extends = PyModule)]
pub struct PyBatchNorm2d;

#[pymethods]
impl PyBatchNorm2d {
    /// Create a new BatchNorm2d layer
    #[new]
    #[pyo3(signature = (num_features, eps=None, momentum=None, affine=None, device=None, dtype=None))]
    fn new(
        num_features: crate::Size,
        eps: Option<f64>,
        momentum: Option<f64>,
        affine: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let num_features = num_features.get();
        let eps = eps.unwrap_or(1e-5);
        let momentum = momentum.unwrap_or(0.1);
        let affine = affine.unwrap_or(true);
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;

        let batch_norm = BatchNorm2d::with_affine(
            num_features,
            Some(eps),
            Some(momentum),
            affine,
            device,
            dtype,
        )
        .map_err(_convert_error)?;

        Ok(PyClassInitializer::from(PyModule::from_batch_norm2d(batch_norm)).add_subclass(Self))
    }

    /// Get number of features
    #[getter]
    fn num_features(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::BatchNorm2d(layer) = module.inner.get()? {
            Ok(layer.num_features())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// Embedding lookup table
#[pyclass(name = "Embedding", module = "minitensor.nn", extends = PyModule)]
pub struct PyEmbedding;

#[pymethods]
impl PyEmbedding {
    /// Create a new Embedding layer
    #[new]
    #[pyo3(signature = (num_embeddings, embedding_dim, padding_idx=None, device=None, dtype=None))]
    fn new(
        num_embeddings: crate::Size,
        embedding_dim: crate::Size,
        padding_idx: Option<isize>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let num_embeddings = num_embeddings.get();
        let embedding_dim = embedding_dim.get();
        // Counted from the end when negative, as `embedding` counts it and as
        // an index into the table would be.
        let padding_idx = padding_idx
            .map(|index| {
                let rows = num_embeddings as isize;
                let position = if index < 0 { index + rows } else { index };
                if (0..rows).contains(&position) {
                    Ok(position as usize)
                } else {
                    Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "embedding padding_idx {index} is out of range for a table of {num_embeddings} rows"
                    )))
                }
            })
            .transpose()?;
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;

        let embedding = Embedding::new(num_embeddings, embedding_dim, padding_idx, device, dtype)
            .map_err(_convert_error)?;

        Ok(PyClassInitializer::from(PyModule::from_embedding(embedding)).add_subclass(Self))
    }

    /// Vocabulary size
    #[getter]
    fn num_embeddings(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::Embedding(layer) = module.inner.get()? {
            Ok(layer.num_embeddings())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Width of each embedding vector
    #[getter]
    fn embedding_dim(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::Embedding(layer) = module.inner.get()? {
            Ok(layer.embedding_dim())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Token id held at zero, if any
    #[getter]
    fn padding_idx(slf: PyRef<Self>) -> PyResult<Option<usize>> {
        let module = slf.as_ref();
        if let ModuleType::Embedding(layer) = module.inner.get()? {
            Ok(layer.padding_idx())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// The embedding matrix
    #[getter]
    fn weight(slf: PyRef<Self>) -> PyResult<PyTensor> {
        let module = slf.as_ref();
        if let ModuleType::Embedding(layer) = module.inner.get()? {
            Ok(PyTensor::from_tensor(layer.weight().clone()))
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// Layer normalization
#[pyclass(name = "LayerNorm", module = "minitensor.nn", extends = PyModule)]
pub struct PyLayerNorm;

#[pymethods]
impl PyLayerNorm {
    /// Create a new LayerNorm layer
    #[new]
    #[pyo3(signature = (normalized_shape, eps=None, elementwise_affine=None, device=None, dtype=None))]
    fn new(
        normalized_shape: &Bound<PyAny>,
        eps: Option<f64>,
        elementwise_affine: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let shape = crate::functional::parse_normalized_shape(normalized_shape)?;
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;

        let layer = LayerNorm::new(
            shape,
            eps,
            elementwise_affine.unwrap_or(true),
            device,
            dtype,
        )
        .map_err(_convert_error)?;

        Ok(PyClassInitializer::from(PyModule::from_layer_norm(layer)).add_subclass(Self))
    }

    /// Dimensions normalized over
    #[getter]
    fn normalized_shape(slf: PyRef<Self>) -> PyResult<Vec<usize>> {
        let module = slf.as_ref();
        if let ModuleType::LayerNorm(layer) = module.inner.get()? {
            Ok(layer.normalized_shape().to_vec())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Numerical stability epsilon
    #[getter]
    fn eps(slf: PyRef<Self>) -> PyResult<f64> {
        let module = slf.as_ref();
        if let ModuleType::LayerNorm(layer) = module.inner.get()? {
            Ok(layer.eps())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// Root-mean-square layer normalization
#[pyclass(name = "RMSNorm", module = "minitensor.nn", extends = PyModule)]
pub struct PyRMSNorm;

#[pymethods]
impl PyRMSNorm {
    /// Create a new RMSNorm layer
    #[new]
    #[pyo3(signature = (normalized_shape, eps=None, elementwise_affine=None, device=None, dtype=None))]
    fn new(
        normalized_shape: &Bound<PyAny>,
        eps: Option<f64>,
        elementwise_affine: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let shape = crate::functional::parse_normalized_shape(normalized_shape)?;
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;

        let layer = RMSNorm::new(
            shape,
            eps,
            elementwise_affine.unwrap_or(true),
            device,
            dtype,
        )
        .map_err(_convert_error)?;

        Ok(PyClassInitializer::from(PyModule::from_rms_norm(layer)).add_subclass(Self))
    }

    /// Dimensions normalized over
    #[getter]
    fn normalized_shape(slf: PyRef<Self>) -> PyResult<Vec<usize>> {
        let module = slf.as_ref();
        if let ModuleType::RMSNorm(layer) = module.inner.get()? {
            Ok(layer.normalized_shape().to_vec())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Numerical stability epsilon
    #[getter]
    fn eps(slf: PyRef<Self>) -> PyResult<f64> {
        let module = slf.as_ref();
        if let ModuleType::RMSNorm(layer) = module.inner.get()? {
            Ok(layer.eps())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// Multi-head attention block
/// Shared constructor and state-carrying forward for the recurrent layers.
macro_rules! recurrent_class {
    ($py_name:literal, $ty:ident, $ctor:ident, $doc:literal, $returns_cell:literal) => {
        #[doc = $doc]
        #[pyclass(name = $py_name, module = "minitensor.nn", extends = PyModule)]
        pub struct $ty;

        #[pymethods]
        impl $ty {
            #[new]
            // Kept on one line: rustfmt re-indents attribute bodies inside a
            // macro on every pass and never converges.
            #[pyo3(signature = (input_size, hidden_size, num_layers=crate::Size(1), bias=true, batch_first=false, bidirectional=false, device=None, dtype=None), text_signature = "(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, bidirectional=False, device=None, dtype=None)")]
            #[allow(clippy::too_many_arguments)]
            fn new(
                input_size: crate::Size,
                hidden_size: crate::Size,
                num_layers: crate::Size,
                bias: bool,
                batch_first: bool,
                bidirectional: bool,
                device: Option<&PyDevice>,
                dtype: Option<&str>,
            ) -> PyResult<PyClassInitializer<Self>> {
                let input_size = input_size.get();
                let hidden_size = hidden_size.get();
                let num_layers = num_layers.get();
                let device = resolve_device(device)?;
                let dtype = dtype::resolve_dtype_arg(dtype)?;
                let layer = Recurrent::$ctor(
                    input_size,
                    hidden_size,
                    num_layers,
                    bias,
                    batch_first,
                    bidirectional,
                    device,
                    dtype,
                )
                .map_err(_convert_error)?;
                Ok(PyClassInitializer::from(PyModule::from_recurrent(layer)).add_subclass(Self))
            }

            /// Run the stack and return the final states alongside the output.
            ///
            /// `hx` supplies the initial hidden state shaped
            /// `(num_layers * num_directions, batch, hidden_size)` -- two
            /// directions for a bidirectional layer, forward first -- and zeros
            /// are used when it is omitted. LSTM additionally accepts `cx` and
            /// returns `(output, (h_n, c_n))`; GRU returns `(output, h_n)`.
            /// An LSTM's `hx` may also be the `(h, c)` pair it returned, so the
            /// final state of one chunk is the initial state of the next.
            #[pyo3(signature = (input, hx=None, cx=None))]
            fn forward_with_state<'py>(
                slf: PyRef<'py, Self>,
                py: Python<'py>,
                input: &Bound<'py, PyAny>,
                hx: Option<&Bound<'py, PyAny>>,
                cx: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Py<PyAny>> {
                let module = slf.as_ref();
                let inner = module.inner.get()?;
                let ModuleType::Recurrent(layer) = inner else {
                    return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                        "Invalid layer type",
                    ));
                };

                let x = borrow_tensor(input)?;
                // The state an LSTM returns is the pair `(h_n, c_n)`, so the
                // pair is accepted back as `hx`: carrying the state from one
                // chunk of a sequence into the next is what this method is
                // for, and unpacking it by hand every time was the only way.
                let paired = match hx {
                    Some(hx) if $returns_cell => hx
                        .cast::<pyo3::types::PyTuple>()
                        .ok()
                        .filter(|pair| pair.len() == 2)
                        .map(|pair| -> PyResult<_> { Ok((pair.get_item(0)?, pair.get_item(1)?)) })
                        .transpose()?,
                    _ => None,
                };
                if paired.is_some() && cx.is_some_and(|cx| !cx.is_none()) {
                    return Err(PyValueError::new_err(
                        "the state was given both as an (h, c) pair and as cx; pass one or the other",
                    ));
                }
                let (hx, cx) = match &paired {
                    Some((h, c)) => (Some(h), Some(c)),
                    None => (hx, cx),
                };
                let h0 = borrow_optional_tensor(hx)?;
                let c0 = borrow_optional_tensor(cx)?;
                inner
                    .check_dtype_of(x.tensor(), "input")
                    .map_err(_convert_error)?;
                if let Some(h) = &h0 {
                    inner.check_dtype_of(h.tensor(), "hx").map_err(_convert_error)?;
                }
                if let Some(c) = &c0 {
                    inner.check_dtype_of(c.tensor(), "cx").map_err(_convert_error)?;
                }
                if h0.is_none() && c0.is_some() {
                    return Err(PyValueError::new_err(
                        "cx was given without hx; pass both initial states or neither",
                    ));
                }
                let state = h0
                    .as_ref()
                    .map(|h| (h.tensor(), c0.as_ref().map(|c| c.tensor())));

                let (output, h_n, c_n) = layer
                    .forward_with_state(x.tensor(), state)
                    .map_err(_convert_error)?;

                let output = Py::new(py, PyTensor::from_tensor(output))?.into_any();
                let h_n = Py::new(py, PyTensor::from_tensor(h_n))?.into_any();
                if $returns_cell {
                    let c_n = c_n.ok_or_else(|| {
                        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                            "LSTM did not produce a cell state",
                        )
                    })?;
                    let c_n = Py::new(py, PyTensor::from_tensor(c_n))?.into_any();
                    let states = PyTuple::new(py, [h_n, c_n])?.into_any().unbind();
                    Ok(PyTuple::new(py, [output, states])?.into_any().unbind())
                } else {
                    Ok(PyTuple::new(py, [output, h_n])?.into_any().unbind())
                }
            }

            /// Width of each input vector
            #[getter]
            fn input_size(slf: PyRef<Self>) -> PyResult<usize> {
                Self::with_layer(slf, |l| l.input_size())
            }

            /// Width of the hidden state
            #[getter]
            fn hidden_size(slf: PyRef<Self>) -> PyResult<usize> {
                Self::with_layer(slf, |l| l.hidden_size())
            }

            /// Number of stacked layers
            #[getter]
            fn num_layers(slf: PyRef<Self>) -> PyResult<usize> {
                Self::with_layer(slf, |l| l.num_layers())
            }

            /// Whether inputs are `(batch, seq, feature)`
            #[getter]
            fn batch_first(slf: PyRef<Self>) -> PyResult<bool> {
                Self::with_layer(slf, |l| l.batch_first())
            }

            /// Whether the layers carry additive biases
            #[getter]
            fn bias(slf: PyRef<Self>) -> PyResult<bool> {
                Self::with_layer(slf, |l| l.has_bias())
            }

            /// Whether each layer also runs over the reversed sequence
            #[getter]
            fn bidirectional(slf: PyRef<Self>) -> PyResult<bool> {
                Self::with_layer(slf, |l| l.bidirectional())
            }

            /// Width of the output feature axis (`hidden_size * directions`)
            #[getter]
            fn output_size(slf: PyRef<Self>) -> PyResult<usize> {
                Self::with_layer(slf, |l| l.output_size())
            }
        }

        impl $ty {
            fn with_layer<T>(slf: PyRef<Self>, f: impl Fn(&Recurrent) -> T) -> PyResult<T> {
                let module = slf.as_ref();
                let ModuleType::Recurrent(layer) = module.inner.get()? else {
                    return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                        "Invalid layer type",
                    ));
                };
                Ok(f(layer))
            }
        }
    };
}

recurrent_class!(
    "LSTM",
    PyLSTM,
    lstm,
    "Long Short-Term Memory layer. Inputs are `(seq, batch, input_size)`, or \
     `(batch, seq, input_size)` when `batch_first`.",
    true
);

recurrent_class!(
    "GRU",
    PyGRU,
    gru,
    "Gated Recurrent Unit layer. Inputs are `(seq, batch, input_size)`, or \
     `(batch, seq, input_size)` when `batch_first`.",
    false
);

/// Scaled dot-product attention over `num_heads` heads.
///
/// Sequences are `(batch, seq, embed_dim)` -- batch first, and the other way
/// round from `LSTM` and `GRU`, which are `(seq, batch, input_size)` unless
/// told otherwise. Handing this one a sequence-first tensor is not an error:
/// the shapes fit, the answer comes back the right size, and it is attention
/// over the wrong axis. Worth reading twice when stacking the two.
///
/// Called with one tensor it is self-attention; called with separate query,
/// key and value sequences it is cross-attention. `embed_dim` must divide
/// evenly by `num_heads`.
#[pyclass(name = "MultiheadAttention", module = "minitensor.nn", extends = PyModule)]
pub struct PyMultiheadAttention;

#[pymethods]
impl PyMultiheadAttention {
    /// Create a new MultiheadAttention layer
    #[new]
    #[pyo3(signature = (embed_dim, num_heads, bias=None, is_causal=None, device=None, dtype=None))]
    fn new(
        embed_dim: crate::Size,
        num_heads: crate::Size,
        bias: Option<bool>,
        is_causal: Option<bool>,
        device: Option<&PyDevice>,
        dtype: Option<&str>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let embed_dim = embed_dim.get();
        let num_heads = num_heads.get();
        let device = resolve_device(device)?;
        let dtype = dtype::resolve_dtype_arg(dtype)?;

        let mha = MultiheadAttention::new(
            embed_dim,
            num_heads,
            bias.unwrap_or(true),
            is_causal.unwrap_or(false),
            device,
            dtype,
        )
        .map_err(_convert_error)?;

        Ok(PyClassInitializer::from(PyModule::from_multihead_attention(mha)).add_subclass(Self))
    }

    /// Attention over separate query/key/value sequences (cross-attention).
    ///
    /// `key` and `value` must share a batch size and sequence length; `query`
    /// may have its own sequence length, and the output follows it. `attn_mask`
    /// broadcasts to the per-head scores `(batch, heads, query_seq, key_seq)`.
    ///
    /// `is_causal` defaults to the layer's own setting, so a layer built
    /// causal stays causal here as it is when called; pass it to override.
    #[pyo3(signature = (query, key, value, attn_mask=None, is_causal=None))]
    fn forward_qkv(
        slf: PyRef<Self>,
        query: &Bound<PyAny>,
        key: &Bound<PyAny>,
        value: &Bound<PyAny>,
        attn_mask: Option<&Bound<PyAny>>,
        is_causal: Option<bool>,
    ) -> PyResult<PyTensor> {
        let module = slf.as_ref();
        let inner = module.inner.get()?;
        let ModuleType::MultiheadAttention(layer) = inner else {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ));
        };
        let is_causal = is_causal.unwrap_or_else(|| layer.is_causal());

        let q = borrow_tensor(query)?;
        let k = borrow_tensor(key)?;
        let v = borrow_tensor(value)?;
        let mask = borrow_optional_tensor(attn_mask)?;
        for (tensor, what) in [(&q, "query"), (&k, "key"), (&v, "value")] {
            inner
                .check_dtype_of(tensor.tensor(), what)
                .map_err(_convert_error)?;
        }

        let result = layer
            .forward_qkv(
                q.tensor(),
                k.tensor(),
                v.tensor(),
                mask.as_deref().map(|m| m.tensor()),
                is_causal,
            )
            .map_err(_convert_error)?;
        Ok(PyTensor::from_tensor(result))
    }

    /// Model width
    #[getter]
    fn embed_dim(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::MultiheadAttention(layer) = module.inner.get()? {
            Ok(layer.embed_dim())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Number of attention heads
    #[getter]
    fn num_heads(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::MultiheadAttention(layer) = module.inner.get()? {
            Ok(layer.num_heads())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Width of each head
    #[getter]
    fn head_dim(slf: PyRef<Self>) -> PyResult<usize> {
        let module = slf.as_ref();
        if let ModuleType::MultiheadAttention(layer) = module.inner.get()? {
            Ok(layer.head_dim())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// Whether forward applies an autoregressive mask
    #[getter]
    fn is_causal(slf: PyRef<Self>) -> PyResult<bool> {
        let module = slf.as_ref();
        if let ModuleType::MultiheadAttention(layer) = module.inner.get()? {
            Ok(layer.is_causal())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }
}

/// Accept either an int or a sequence of ints for `normalized_shape`.
/// Sequential container for layers
#[pyclass(name = "Sequential", module = "minitensor.nn", extends = PyModule)]
pub struct PySequential;

#[pymethods]
impl PySequential {
    /// Create a new Sequential container
    ///
    /// The container holds the layers themselves, not copies: training,
    /// freezing, switching mode or loading through either the container or a
    /// layer is the same change. A layer belongs to at most one container.
    #[new]
    #[pyo3(signature = (layers=None))]
    fn new(layers: Option<Vec<Bound<'_, PyModule>>>) -> PyResult<PyClassInitializer<Self>> {
        let mut module = PyModule::from_sequential(Sequential::new());
        let layers = layers.unwrap_or_default();
        for (index, layer) in layers.iter().enumerate() {
            if layers[..index].iter().any(|earlier| earlier.is(layer)) {
                return Err(PyValueError::new_err(format!(
                    "layer {index} is also an earlier layer, and a module can \
                     belong to a Sequential only once; use copy.deepcopy(module) \
                     for a second, independent one"
                )));
            }
        }
        let mut children = Vec::with_capacity(layers.len());
        for layer in &layers {
            children.push(PyModule::adopt_into(layer, &module)?);
        }
        module.push_children(children)?;

        Ok(PyClassInitializer::from(module).add_subclass(Self))
    }

    /// Add a layer to the sequential container
    ///
    /// `name` prefixes the layer's parameter keys (`encoder.weight`); layers
    /// given to the constructor are named by position.
    fn add_module(slf: &Bound<'_, Self>, name: &str, module: &Bound<'_, PyModule>) -> PyResult<()> {
        // Answered before either is borrowed: as one object, borrowing both
        // would fail on the borrow rather than say what is wrong.
        if module.is(slf) {
            return Err(PyValueError::new_err(
                "a Sequential cannot hold itself, or a module it is inside",
            ));
        }
        let mut this = slf.borrow_mut();
        // The name is checked before the module is adopted, so a refused name
        // leaves both untouched.
        if let ModuleType::Sequential(seq) = this.as_ref().inner.get()? {
            seq.check_name(name).map_err(_convert_error)?;
        }
        let layer = PyModule::adopt_into(module, this.as_ref())?;
        if let ModuleType::Sequential(seq) = this.as_mut().inner.get_mut()? {
            seq.add_named_layer(name, layer).map_err(_convert_error)
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Invalid layer type",
            ))
        }
    }

    /// How many modules this holds.
    fn __len__(slf: PyRef<'_, Self>) -> PyResult<usize> {
        Ok(slf.as_ref().children(slf.py())?.len())
    }

    /// The module at `index`, the very object that was added there;
    /// negative indices count from the end.
    fn __getitem__(slf: PyRef<'_, Self>, index: isize) -> PyResult<Py<PyAny>> {
        let children = slf.as_ref().children(slf.py())?;
        let length = children.len() as isize;
        let position = if index < 0 { index + length } else { index };
        if !(0..length).contains(&position) {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "Sequential index {index} is out of range for {length} modules"
            )));
        }
        Ok(children
            .into_iter()
            .nth(position as usize)
            .expect("position checked against the length"))
    }

    /// The modules this holds, in order.
    fn __iter__<'py>(slf: PyRef<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
        let py = slf.py();
        let children = slf.as_ref().children(py)?;
        pyo3::types::PyList::new(py, children)?.as_any().try_iter()
    }
}

/// Helper function to parse data type string
fn parse_tuple2(obj: &Bound<PyAny>) -> PyResult<(usize, usize)> {
    if let Ok(val) = obj.extract::<usize>() {
        Ok((val, val))
    } else {
        obj.extract::<(usize, usize)>()
    }
}

/// MSE Loss function
#[pyclass(name = "MSELoss", module = "minitensor.nn")]
pub struct PyMSELoss {
    inner: MSELoss,
}

#[pymethods]
impl PyMSELoss {
    /// Create a new MSE loss
    #[new]
    #[pyo3(signature = (reduction="mean"))]
    fn new(reduction: &str) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        Ok(Self {
            inner: MSELoss::new(reduction),
        })
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!("MSELoss(reduction='{}')", self.inner.reduction())
    }
}

/// MAE Loss function
#[pyclass(name = "MAELoss", module = "minitensor.nn")]
pub struct PyMAELoss {
    inner: MAELoss,
}

#[pymethods]
impl PyMAELoss {
    /// Create a new MAE loss
    #[new]
    #[pyo3(signature = (reduction="mean"))]
    fn new(reduction: &str) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        Ok(Self {
            inner: MAELoss::new(reduction),
        })
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!("MAELoss(reduction='{}')", self.inner.reduction())
    }
}

/// Huber Loss function
#[pyclass(name = "HuberLoss", module = "minitensor.nn")]
pub struct PyHuberLoss {
    inner: HuberLoss,
}

#[pymethods]
impl PyHuberLoss {
    /// Create a new Huber loss
    #[new]
    #[pyo3(signature = (delta=1.0, reduction="mean"))]
    fn new(delta: f64, reduction: &str) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        // Refused where it is written rather than at the first forward.
        engine::ops::loss::check_huber_delta(delta).map_err(_convert_error)?;
        Ok(Self {
            inner: HuberLoss::new(delta, reduction),
        })
    }

    /// Get the delta parameter
    #[getter]
    fn delta(&self) -> f64 {
        self.inner.delta()
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!(
            "HuberLoss(delta={:?}, reduction='{}')",
            self.inner.delta(),
            self.inner.reduction()
        )
    }
}

/// Smooth L1 Loss function
#[pyclass(name = "SmoothL1Loss", module = "minitensor.nn")]
pub struct PySmoothL1Loss {
    inner: SmoothL1Loss,
}

#[pymethods]
impl PySmoothL1Loss {
    /// Create a new Smooth L1 loss. `beta` is where the loss turns from
    /// quadratic to linear, as in `functional.smooth_l1_loss`; `0` is the L1
    /// loss itself.
    #[new]
    #[pyo3(signature = (reduction="mean", beta=1.0))]
    fn new(reduction: &str, beta: f64) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        engine::ops::loss::check_smooth_l1_beta(beta).map_err(_convert_error)?;
        Ok(Self {
            inner: SmoothL1Loss::new(reduction).with_beta(beta),
        })
    }

    /// Where the loss turns from quadratic to linear.
    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta()
    }

    /// String representation
    fn __repr__(&self) -> String {
        if self.inner.beta() == 1.0 {
            return format!("SmoothL1Loss(reduction='{}')", self.inner.reduction());
        }
        format!(
            "SmoothL1Loss(reduction='{}', beta={:?})",
            self.inner.reduction(),
            self.inner.beta()
        )
    }
}

/// Log-cosh Loss function
#[pyclass(name = "LogCoshLoss", module = "minitensor.nn")]
pub struct PyLogCoshLoss {
    inner: LogCoshLoss,
}

#[pymethods]
impl PyLogCoshLoss {
    /// Create a new Log-cosh loss
    #[new]
    #[pyo3(signature = (reduction="mean"))]
    fn new(reduction: &str) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        Ok(Self {
            inner: LogCoshLoss::new(reduction),
        })
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!("LogCoshLoss(reduction='{}')", self.inner.reduction())
    }
}

/// Cross Entropy Loss function
#[pyclass(name = "CrossEntropyLoss", module = "minitensor.nn")]
pub struct PyCrossEntropyLoss {
    inner: CrossEntropyLoss,
    /// One weight per class, for class-index targets.
    weight: Option<Py<PyAny>>,
    /// The target value whose positions are left out of the loss.
    ignore_index: i64,
    /// The share of the target spread evenly over every class.
    label_smoothing: f64,
}

#[pymethods]
impl PyCrossEntropyLoss {
    /// Create a new Cross Entropy loss. `weight`, `ignore_index` and
    /// `label_smoothing` mean what they do in `functional.cross_entropy`.
    #[new]
    #[pyo3(
        signature = (weight=None, ignore_index=-100, reduction="mean", label_smoothing=0.0),
        text_signature = "(weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0)"
    )]
    fn new(
        weight: Option<Py<PyAny>>,
        ignore_index: i64,
        reduction: &str,
        label_smoothing: f64,
    ) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        // Checked here as well as in the function, so a bad value fails where
        // it was written rather than at the first forward.
        if !(0.0..=1.0).contains(&label_smoothing) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "CrossEntropyLoss label_smoothing must be in [0, 1], got {label_smoothing}"
            )));
        }
        Ok(Self {
            inner: CrossEntropyLoss::new(reduction),
            weight,
            ignore_index,
            label_smoothing,
        })
    }

    /// Compute the loss.
    ///
    /// Through `functional.cross_entropy`, so the layer and the function
    /// cannot disagree about what `weight` and `ignore_index` mean; without
    /// either in play that takes the fused kernel.
    fn forward(
        &self,
        py: Python<'_>,
        predictions: &Bound<PyAny>,
        targets: &Bound<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let function = py
            .import(pyo3::intern!(py, "minitensor._nn_extras"))?
            .getattr(pyo3::intern!(py, "cross_entropy"))?;
        let options = pyo3::types::PyDict::new(py);
        options.set_item("weight", self.weight.as_ref().map(|w| w.bind(py).clone()))?;
        options.set_item("ignore_index", self.ignore_index)?;
        options.set_item("label_smoothing", self.label_smoothing)?;
        Ok(function
            .call(
                (predictions, targets, self.inner.reduction()),
                Some(&options),
            )?
            .unbind())
    }

    #[pyo3(name = "__call__")]
    fn call(
        &self,
        py: Python<'_>,
        predictions: &Bound<PyAny>,
        targets: &Bound<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.forward(py, predictions, targets)
    }

    /// Get the reduction mode
    #[getter]
    fn reduction(&self) -> &str {
        self.inner.reduction()
    }

    /// The per-class weights, if any.
    #[getter]
    fn weight(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.weight.as_ref().map(|w| w.clone_ref(py))
    }

    /// The target value left out of the loss.
    #[getter]
    fn ignore_index(&self) -> i64 {
        self.ignore_index
    }

    /// The share of the target spread evenly over every class.
    #[getter]
    fn label_smoothing(&self) -> f64 {
        self.label_smoothing
    }

    /// String representation
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let mut text = String::from("CrossEntropyLoss(");
        let mut parts = Vec::new();
        if let Some(weight) = &self.weight {
            parts.push(format!("weight={}", weight.bind(py).repr()?));
        }
        if self.ignore_index != -100 {
            parts.push(format!("ignore_index={}", self.ignore_index));
        }
        parts.push(format!("reduction='{}'", self.inner.reduction()));
        if self.label_smoothing != 0.0 {
            parts.push(format!("label_smoothing={:?}", self.label_smoothing));
        }
        text.push_str(&parts.join(", "));
        text.push(')');
        Ok(text)
    }
}

/// Binary Cross Entropy Loss function
#[pyclass(name = "BCELoss", module = "minitensor.nn")]
pub struct PyBCELoss {
    inner: BCELoss,
}

#[pymethods]
impl PyBCELoss {
    /// Create a new BCE loss
    #[new]
    #[pyo3(signature = (reduction="mean"))]
    fn new(reduction: &str) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        Ok(Self {
            inner: BCELoss::new(reduction),
        })
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!("BCELoss(reduction='{}')", self.inner.reduction())
    }
}

/// Binary Cross Entropy Loss function taking logits instead of probabilities
#[pyclass(name = "BCEWithLogitsLoss", module = "minitensor.nn")]
pub struct PyBCEWithLogitsLoss {
    inner: BCEWithLogitsLoss,
}

#[pymethods]
impl PyBCEWithLogitsLoss {
    /// Create a new BCE-with-logits loss
    #[new]
    #[pyo3(signature = (reduction="mean", pos_weight=None))]
    fn new(reduction: &str, pos_weight: Option<&Bound<PyAny>>) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        let inner = match pos_weight {
            Some(w) => {
                let w = borrow_tensor(w)?;
                BCEWithLogitsLoss::with_pos_weight(reduction, w.tensor().clone())
            }
            None => BCEWithLogitsLoss::new(reduction),
        };
        Ok(Self { inner })
    }

    /// Get the positive-class weight, if one was set
    #[getter]
    fn pos_weight(&self) -> Option<PyTensor> {
        self.inner
            .pos_weight()
            .map(|w: &engine::tensor::Tensor| PyTensor::from_tensor(w.clone()))
    }

    /// String representation
    fn __repr__(&self) -> String {
        match self.inner.pos_weight() {
            Some(_) => format!(
                "BCEWithLogitsLoss(reduction='{}', pos_weight=...)",
                self.inner.reduction()
            ),
            None => format!("BCEWithLogitsLoss(reduction='{}')", self.inner.reduction()),
        }
    }
}

/// Focal Loss function
#[pyclass(name = "FocalLoss", module = "minitensor.nn")]
pub struct PyFocalLoss {
    inner: FocalLoss,
}

#[pymethods]
impl PyFocalLoss {
    /// Create a new Focal loss
    #[new]
    #[pyo3(signature = (alpha=0.25, gamma=2.0, reduction="mean"))]
    fn new(alpha: f64, gamma: f64, reduction: &str) -> PyResult<Self> {
        check_reduction(reduction, false).map_err(_convert_error)?;
        engine::ops::loss::check_focal_parameters(alpha, gamma).map_err(_convert_error)?;
        Ok(Self {
            inner: FocalLoss::new(alpha, gamma, reduction),
        })
    }

    /// Get the alpha parameter
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    /// Get the gamma parameter
    #[getter]
    fn gamma(&self) -> f64 {
        self.inner.gamma()
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!(
            "FocalLoss(alpha={:?}, gamma={:?}, reduction='{}')",
            self.inner.alpha(),
            self.inner.gamma(),
            self.inner.reduction()
        )
    }
}

/// Register neural network module with Python
pub fn register_nn_module(py: Python, parent_module: &Bound<Pyo3Module>) -> PyResult<()> {
    let nn_module = Pyo3Module::new(py, "nn")?;
    nn_module.setattr(
        "__doc__",
        "Neural network layers, losses and the functional forms of both.",
    )?;

    // Add layer classes
    nn_module.add_class::<PyModule>()?;
    nn_module.add_class::<PyDenseLayer>()?;
    nn_module.add_class::<PyReLU>()?;
    nn_module.add_class::<PySigmoid>()?;
    nn_module.add_class::<PyTanh>()?;
    nn_module.add_class::<PySoftmax>()?;
    nn_module.add_class::<PyLeakyReLU>()?;
    nn_module.add_class::<PyELU>()?;
    nn_module.add_class::<PyGELU>()?;
    nn_module.add_class::<PyDropout>()?;
    nn_module.add_class::<PyDropout2d>()?;
    nn_module.add_class::<PyConv2d>()?;
    nn_module.add_class::<PyConvTranspose2d>()?;
    nn_module.add_class::<PyConvTranspose1d>()?;
    nn_module.add_class::<PyUpsample>()?;
    nn_module.add_class::<PyAdaptiveAvgPool2d>()?;
    nn_module.add_class::<PyAdaptiveAvgPool1d>()?;
    nn_module.add_class::<PyAdaptiveMaxPool2d>()?;
    nn_module.add_class::<PyAdaptiveMaxPool1d>()?;
    nn_module.add_class::<PyMaxPool2d>()?;
    nn_module.add_class::<PyAvgPool2d>()?;
    nn_module.add_class::<PyBatchNorm1d>()?;
    nn_module.add_class::<PyBatchNorm2d>()?;
    nn_module.add_class::<PyEmbedding>()?;
    nn_module.add_class::<PyLayerNorm>()?;
    nn_module.add_class::<PyRMSNorm>()?;
    nn_module.add_class::<PyMultiheadAttention>()?;
    nn_module.add_class::<PySequential>()?;

    // Add functional APIs
    nn_module.add_function(wrap_pyfunction!(dense_layer, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(conv2d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(conv1d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(conv3d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(interpolate, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(adaptive_avg_pool2d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(adaptive_max_pool2d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(adaptive_avg_pool1d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(adaptive_max_pool1d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(conv_transpose2d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(conv_transpose1d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(max_pool1d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(avg_pool1d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(max_pool2d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(avg_pool2d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(avg_pool3d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(max_pool3d, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(batch_norm, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(cross_entropy, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(cross_entropy_rows, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(dropout_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(dropout2d_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(mse_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(smooth_l1_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(huber_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(l1_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(kl_div_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(focal_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(
        margin_ranking_loss_functional,
        &nn_module
    )?)?;
    nn_module.add_function(wrap_pyfunction!(
        hinge_embedding_loss_functional,
        &nn_module
    )?)?;
    nn_module.add_function(wrap_pyfunction!(
        cosine_embedding_loss_functional,
        &nn_module
    )?)?;
    nn_module.add_function(wrap_pyfunction!(
        triplet_margin_loss_functional,
        &nn_module
    )?)?;
    nn_module.add_function(wrap_pyfunction!(soft_margin_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(poisson_nll_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(ctc_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(grid_sample_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(log_cosh_loss_functional, &nn_module)?)?;
    nn_module.add_function(wrap_pyfunction!(
        binary_cross_entropy_functional,
        &nn_module
    )?)?;
    nn_module.add_function(wrap_pyfunction!(
        binary_cross_entropy_with_logits_functional,
        &nn_module
    )?)?;

    // Add loss function classes
    nn_module.add_class::<PyMSELoss>()?;
    nn_module.add_class::<PyMAELoss>()?;
    nn_module.add_class::<PyHuberLoss>()?;
    nn_module.add_class::<PySmoothL1Loss>()?;
    nn_module.add_class::<PyLogCoshLoss>()?;
    nn_module.add_class::<PyCrossEntropyLoss>()?;
    nn_module.add_class::<PyConv1d>()?;
    nn_module.add_class::<PyMaxPool1d>()?;
    nn_module.add_class::<PyAvgPool1d>()?;
    nn_module.add_class::<PyLSTM>()?;
    nn_module.add_class::<PyGRU>()?;
    nn_module.add_class::<PyBCELoss>()?;
    nn_module.add_class::<PyBCEWithLogitsLoss>()?;
    nn_module.add_class::<PyFocalLoss>()?;

    // Gradient clipping lives here because `nn` is the conventional place to
    // look for it, and because `nn` is already this library's home for free
    // functions.
    crate::grad_utils::register(&nn_module)?;
    super::init::register(py, &nn_module)?;

    parent_module.add_submodule(&nn_module)?;
    Ok(())
}

/// Emits the three methods every loss binding repeats verbatim: `forward`,
/// its `__call__` alias, and the `reduction` getter.
///
/// All nine of them wrap an engine loss that takes two tensors and a reduction
/// mode, so all nine spelled out the same borrow-both-operands-and-convert
/// body. What differs between them -- the constructor's parameters, the extra
/// getters, `__repr__` -- stays written out at each type.
///
/// This relies on pyo3's `multiple-pymethods`, which the workspace already
/// enables: the generated block sits alongside the hand-written one for the
/// same class rather than replacing it.
///
/// The first parameter is named per loss because it is visible from Python as
/// a keyword: `BCEWithLogitsLoss` takes `logits`, the rest take `predictions`.
macro_rules! loss_forward_methods {
    ($py:ty, $first:ident) => {
        #[pymethods]
        impl $py {
            /// Compute the loss.
            fn forward(&self, $first: &Bound<PyAny>, targets: &Bound<PyAny>) -> PyResult<PyTensor> {
                let $first = borrow_tensor($first)?;
                let targets = borrow_tensor(targets)?;
                let result = self
                    .inner
                    .forward($first.tensor(), targets.tensor())
                    .map_err(_convert_error)?;
                Ok(PyTensor::from_tensor(result))
            }

            #[pyo3(name = "__call__")]
            fn call(&self, $first: &Bound<PyAny>, targets: &Bound<PyAny>) -> PyResult<PyTensor> {
                self.forward($first, targets)
            }

            /// Get the reduction mode
            #[getter]
            fn reduction(&self) -> &str {
                self.inner.reduction()
            }
        }
    };
}

loss_forward_methods!(PyMSELoss, predictions);
loss_forward_methods!(PyMAELoss, predictions);
loss_forward_methods!(PyHuberLoss, predictions);
loss_forward_methods!(PySmoothL1Loss, predictions);
loss_forward_methods!(PyLogCoshLoss, predictions);
loss_forward_methods!(PyBCELoss, predictions);
loss_forward_methods!(PyBCEWithLogitsLoss, logits);
loss_forward_methods!(PyFocalLoss, predictions);
