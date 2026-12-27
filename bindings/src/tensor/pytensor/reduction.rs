// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use super::*;

impl PyTensor {
    /// The tensor a scan runs over and the axis it runs along.
    ///
    /// A scan needs one axis, so an omitted `dim` means the tensor is
    /// flattened to the single axis it then has -- the rule `nancumsum` was
    /// already following on its own.
    fn scan_input(&self, dim: Option<isize>) -> PyResult<(engine::Tensor, isize)> {
        match dim {
            Some(axis) => Ok((self.inner.clone(), axis)),
            None => Ok((self.inner.flatten_all().map_err(_convert_error)?, 0)),
        }
    }

    /// An extremum along the one axis `dim`, its places with it, or over
    /// every axis without. `name` is what it was asked for by, and
    /// `over_several` the function that takes several axes.
    fn extremum(
        &self,
        dim: Option<&Bound<PyAny>>,
        keepdim: Option<bool>,
        [name, over_several]: [&str; 2],
        along: fn(&Tensor, isize, bool) -> engine::error::Result<(Tensor, Tensor)>,
        over: fn(&Tensor, Option<Vec<isize>>, bool) -> engine::error::Result<Tensor>,
    ) -> PyResult<Selected> {
        let keepdim = keepdim.unwrap_or(false);
        let instead = format!("`{over_several}` reduces as many axes as it is given.");
        let result = match normalize_indexed_axis(dim, name, Some(&instead))? {
            Some(dim) => along(&self.inner, dim, keepdim).map(|(values, at)| (values, Some(at))),
            None => over(&self.inner, None, keepdim).map(|values| (values, None)),
        };
        result.map(Selected::from).map_err(_convert_error)
    }
}

#[pymethods]
impl PyTensor {
    /// Sum over `dim`, or over every element when `dim` is omitted.
    // Reduction operations
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn sum(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.sum(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Like `sum`, treating NaN as zero. An all-NaN slice sums to 0.
    ///
    /// Each is the float nearest the exact sum of the values that are not NaN.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nansum(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.nansum(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Vector `p`-norm over `dim`, or over every element when `dim` is omitted.
    ///
    /// Each is the float nearest its exact value, `float32` for an `int32` tensor and
    /// `float64` for an `int64` one, whose integers are taken exactly. Booleans are
    /// refused.
    #[pyo3(signature = (p=None, dim=None, keepdim=false))]
    pub fn norm(
        &self,
        p: Option<&Bound<PyAny>>,
        dim: Option<&Bound<PyAny>>,
        keepdim: Option<bool>,
    ) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let order = parse_norm_order(p)?;
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .norm(order, dims, keepdim)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// `log(sum(exp(x)))` over `dim`, shifted by the maximum so large values do not overflow.
    ///
    /// Each is the float nearest its exact value, `float32` for an `int32` tensor and
    /// `float64` for an `int64` one, whose integers are taken exactly. Booleans are
    /// refused.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn logsumexp(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .logsumexp(dims, keepdim)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Product over `dim`, or over every element when `dim` is omitted.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn prod(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.prod(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Like `prod`, treating NaN as one. An all-NaN slice gives 1.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanprod(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.nanprod(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Arithmetic mean over `dim`, or over every element when `dim` is omitted.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn mean(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.mean(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Like `mean`, ignoring NaN. A slice that is entirely NaN gives NaN.
    ///
    /// Each is the float nearest the exact mean of the values that are not NaN.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanmean(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.nanmean(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Whether every element is true (or non-zero) over `dim`.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn all(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.all(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Whether any element is true (or non-zero) over `dim`.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn any(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self.inner.any(dims, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Pad each axis. `padding` is flat and innermost-axis-first -- `[left, right]` pads the last axis. `mode` is "constant" (with `value`), "reflect" or "replicate".
    #[pyo3(signature = (padding, mode="constant", value=0.0))]
    pub fn pad(&self, padding: Vec<isize>, mode: &str, value: f64) -> PyResult<Self> {
        if padding.iter().any(|&p| p < 0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pad amounts must be non-negative",
            ));
        }
        let widths: Vec<usize> = padding.into_iter().map(|p| p as usize).collect();
        let result = self
            .inner
            .pad(&widths, mode, value)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Indices of every non-zero (or true) element, as an `[found, ndim]` int64 tensor in row-major order.
    pub fn nonzero(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(
            self.inner.nonzero().map_err(_convert_error)?,
        ))
    }

    /// How many elements are non-zero (or true), over `dim` or the whole tensor,
    /// as int64.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn count_nonzero(
        &self,
        dim: Option<&Bound<PyAny>>,
        keepdim: Option<bool>,
    ) -> PyResult<Self> {
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .count_nonzero(dims, keepdim.unwrap_or(false))
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// The values a boolean mask selects, as a 1-D tensor. The named form of `tensor[mask]`.
    pub fn masked_select(&self, mask: &Bound<PyAny>) -> PyResult<Self> {
        let mask_tensor = tensor_from_py_value(&self.inner, mask)?;
        let result = self
            .inner
            .masked_select(&mask_tensor)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Running sum along `dim`, keeping the input's shape. With no `dim` the
    /// tensor is flattened first and the result is a line, as `nancumsum`
    /// already did.
    #[pyo3(signature = (dim=None))]
    pub fn cumsum(&self, dim: Option<isize>) -> PyResult<Self> {
        let (scanned, axis) = self.scan_input(dim)?;
        Ok(Self::from_tensor(
            scanned.cumsum(axis).map_err(_convert_error)?,
        ))
    }

    /// Running product along `dim`, keeping the input's shape. With no `dim`
    /// the tensor is flattened first, as in `cumsum`.
    #[pyo3(signature = (dim=None))]
    pub fn cumprod(&self, dim: Option<isize>) -> PyResult<Self> {
        let (scanned, axis) = self.scan_input(dim)?;
        Ok(Self::from_tensor(
            scanned.cumprod(axis).map_err(_convert_error)?,
        ))
    }

    /// Largest element over `dim`, values only, over as many axes as it is
    /// given.
    ///
    /// `max(dim=...)` also searches for where along its one axis each stands,
    /// once it has the value: work a caller who discards the indices is spared
    /// here.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn amax(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        self.max_values(normalize_optional_axes(dim)?, keepdim.unwrap_or(false))
    }

    /// Smallest element over `dim`, values only. See `amax`.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn amin(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        self.min_values(normalize_optional_axes(dim)?, keepdim.unwrap_or(false))
    }

    /// Like `amax`, ignoring NaN. A slice that is all NaN reduces to NaN.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanamax(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        self.nanmax_values(normalize_optional_axes(dim)?, keepdim.unwrap_or(false))
    }

    /// Like `amin`, ignoring NaN. A slice that is all NaN reduces to NaN.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanamin(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        self.nanmin_values(normalize_optional_axes(dim)?, keepdim.unwrap_or(false))
    }

    /// Largest element over `dim`; with a `dim` it returns the values and their indices.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn max(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Selected> {
        let (along, over) = (Tensor::max_with_indices, Tensor::amax);
        self.extremum(dim, keepdim, ["max", "amax"], along, over)
    }

    /// Like `max`, ignoring NaN.
    ///
    /// A slice of nothing but NaN gives NaN, and along a `dim` the index 0.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanmax(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Selected> {
        let (along, over) = (Tensor::nanmax_with_indices, Tensor::nanamax);
        self.extremum(dim, keepdim, ["nanmax", "nanamax"], along, over)
    }

    /// Smallest element over `dim`; with a `dim` it returns the values and their indices.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn min(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Selected> {
        let (along, over) = (Tensor::min_with_indices, Tensor::amin);
        self.extremum(dim, keepdim, ["min", "amin"], along, over)
    }

    /// Like `min`, ignoring NaN.
    ///
    /// A slice of nothing but NaN gives NaN, and along a `dim` the index 0.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanmin(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Selected> {
        let (along, over) = (Tensor::nanmin_with_indices, Tensor::nanamin);
        self.extremum(dim, keepdim, ["nanmin", "nanamin"], along, over)
    }

    /// Middle element over `dim`; with a `dim` it returns the values and their indices. For an even count this is the lower of the two, not their average -- use `quantile(0.5)` for the interpolated definition.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn median(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Selected> {
        let dim = normalize_indexed_axis(
            dim,
            "median",
            Some("`nanmedian` and `quantile(0.5)` each reduce as many axes as they are given."),
        )?;
        self.inner
            .median(dim, keepdim.unwrap_or(false))
            .map(Selected::from)
            .map_err(_convert_error)
    }

    /// The median of the elements that are not NaN, over one axis, several or all. It returns the values alone.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanmedian(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .nanmedian(dims, keepdim)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// The `q`-th quantile over `dim`, interpolating between neighbouring elements. Several `q` stand along a new first axis.
    #[pyo3(signature = (q, dim=None, keepdim=false, interpolation="linear"))]
    pub fn quantile(
        &self,
        q: &Bound<PyAny>,
        dim: Option<&Bound<PyAny>>,
        keepdim: Option<bool>,
        interpolation: Option<&str>,
    ) -> PyResult<Self> {
        let rule = parse_quantile_interpolation(interpolation)?.into();
        self.quantiles_by(q, dim, keepdim.unwrap_or(false), rule)
    }

    /// Like `quantile`, ignoring NaN.
    #[pyo3(signature = (q, dim=None, keepdim=false, interpolation="linear"))]
    pub fn nanquantile(
        &self,
        q: &Bound<PyAny>,
        dim: Option<&Bound<PyAny>>,
        keepdim: Option<bool>,
        interpolation: Option<&str>,
    ) -> PyResult<Self> {
        let rule = QuantileRule::from(parse_quantile_interpolation(interpolation)?);
        self.quantiles_by(q, dim, keepdim.unwrap_or(false), rule.of_numbers())
    }

    /// Index of the largest element over `dim`. Ties go to the first occurrence.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn argmax(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dim = normalize_indexed_axis(dim, "argmax", None)?;
        let result = self.inner.argmax(dim, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Index of the smallest element over `dim`. Ties go to the first occurrence.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn argmin(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dim = normalize_indexed_axis(dim, "argmin", None)?;
        let result = self.inner.argmin(dim, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Like `argmax`, ignoring NaN. An all-NaN slice has no index and raises.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanargmax(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dim = normalize_indexed_axis(dim, "nanargmax", None)?;
        let result = self.inner.nanargmax(dim, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Like `argmin`, ignoring NaN. An all-NaN slice has no index and raises.
    #[pyo3(signature = (dim=None, keepdim=false))]
    pub fn nanargmin(&self, dim: Option<&Bound<PyAny>>, keepdim: Option<bool>) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let dim = normalize_indexed_axis(dim, "nanargmin", None)?;
        let result = self.inner.nanargmin(dim, keepdim).map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// The `k` largest elements along `dim`, the last axis unless named, with their indices, or the `k` smallest with `largest=False`. They come in order, equal ones as they stand in the tensor and NaN above every number; `sorted=False` leaves the order open.
    #[pyo3(signature = (k, dim=None, largest=true, sorted=true))]
    pub fn topk(
        &self,
        k: isize,
        dim: Option<isize>,
        largest: Option<bool>,
        sorted: Option<bool>,
    ) -> PyResult<(Self, Self)> {
        // Signed, so a negative count is refused with a message about `k`
        // rather than an OverflowError from the conversion.
        let k = usize::try_from(k).map_err(|_| {
            PyValueError::new_err(format!("topk(): k must be non-negative, got {k}"))
        })?;
        let largest = largest.unwrap_or(true);
        let sorted = sorted.unwrap_or(true);
        let (values, indices) = self
            .inner
            .topk(k, dim, largest, sorted)
            .map_err(_convert_error)?;
        Ok((Self::from_tensor(values), Self::from_tensor(indices)))
    }

    /// Sort along `dim`, the last axis unless named, returning the sorted values and the indices that produced them.
    #[pyo3(signature = (dim=None, descending=false, stable=false))]
    pub fn sort(
        &self,
        dim: Option<isize>,
        descending: Option<bool>,
        stable: Option<bool>,
    ) -> PyResult<(Self, Self)> {
        let descending = descending.unwrap_or(false);
        let stable = stable.unwrap_or(false);
        let (values, indices) = self
            .inner
            .sort(dim, descending, stable)
            .map_err(_convert_error)?;
        Ok((Self::from_tensor(values), Self::from_tensor(indices)))
    }

    /// The indices that would sort along `dim`, the last axis unless named.
    #[pyo3(signature = (dim=None, descending=false, stable=false))]
    pub fn argsort(
        &self,
        dim: Option<isize>,
        descending: Option<bool>,
        stable: Option<bool>,
    ) -> PyResult<Self> {
        let descending = descending.unwrap_or(false);
        let stable = stable.unwrap_or(false);
        let indices = self
            .inner
            .argsort(dim, descending, stable)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(indices))
    }

    /// Standard deviation over `dim`, each the float nearest the exact root.
    /// `unbiased` applies Bessel's correction.
    #[pyo3(signature = (dim=None, unbiased=true, keepdim=false))]
    pub fn std(
        &self,
        dim: Option<&Bound<PyAny>>,
        unbiased: Option<bool>,
        keepdim: Option<bool>,
    ) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let unbiased = unbiased.unwrap_or(true);
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .std(dims, keepdim, unbiased)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Variance over `dim`, each the float nearest the exact variance.
    /// `unbiased` applies Bessel's correction.
    #[pyo3(signature = (dim=None, unbiased=true, keepdim=false))]
    pub fn var(
        &self,
        dim: Option<&Bound<PyAny>>,
        unbiased: Option<bool>,
        keepdim: Option<bool>,
    ) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let unbiased = unbiased.unwrap_or(true);
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .var(dims, keepdim, unbiased)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Like `std`, of the values that are not NaN.
    ///
    /// Each is the float nearest the exact root of the variance of those values.
    #[pyo3(signature = (dim=None, unbiased=true, keepdim=false))]
    pub fn nanstd(
        &self,
        dim: Option<&Bound<PyAny>>,
        unbiased: Option<bool>,
        keepdim: Option<bool>,
    ) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let unbiased = unbiased.unwrap_or(true);
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .nanstd(dims, keepdim, unbiased)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }

    /// Like `var`, of the values that are not NaN.
    ///
    /// Each is the float nearest the exact variance of those values.
    #[pyo3(signature = (dim=None, unbiased=true, keepdim=false))]
    pub fn nanvar(
        &self,
        dim: Option<&Bound<PyAny>>,
        unbiased: Option<bool>,
        keepdim: Option<bool>,
    ) -> PyResult<Self> {
        let keepdim = keepdim.unwrap_or(false);
        let unbiased = unbiased.unwrap_or(true);
        let dims = normalize_optional_axes(dim)?;
        let result = self
            .inner
            .nanvar(dims, keepdim, unbiased)
            .map_err(_convert_error)?;
        Ok(Self::from_tensor(result))
    }
}
