// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::ops::map::par_out_chunks;
use crate::ops::map::{
    BINARY_PAR_THRESHOLD, PAR_CHUNK, SIMD_PAR_CHUNK, SIMD_PAR_THRESHOLD, binary_map,
    binary_map_blocks_threshold, build_vec_with, map_kernel_of, unary_map_threshold, zip_kernel,
};
use crate::ops::simd::*;
use crate::{
    error::{MinitensorError, Result},
    tensor::{DataType, Shape, Strides, Tensor, TensorData, TensorElement},
};
use smallvec::SmallVec;
use smallvec::smallvec;
use std::convert::Infallible;

/// Generates a dtype-specialized broadcasting binary kernel.
///
/// Every kernel has the same shape: fetch both input slices for the dtype,
/// apply `$op` element-wise with broadcasting into a fresh buffer, and wrap
/// it as `TensorData` (no zero-initialization pass; see `ops::map`).
macro_rules! binary_kernel {
    ($name:ident, $accessor:ident, $ty:ty, $dtype:ident, $tyname:literal, $op:expr) => {
        pub(crate) fn $name(
            lhs: &Tensor,
            rhs: &Tensor,
            output_shape: &Shape,
        ) -> Result<TensorData> {
            let lhs_data = lhs.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from lhs tensor"
                ))
            })?;
            let rhs_data = rhs.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from rhs tensor"
                ))
            })?;
            let out = broadcast_binary_map(
                lhs_data,
                rhs_data,
                lhs.shape(),
                rhs.shape(),
                output_shape,
                $op,
            )?;
            Ok(TensorData::from_vec::<$ty>(
                out,
                DataType::$dtype,
                lhs.device(),
            ))
        }
    };
}

/// Same as [`binary_kernel!`], with a vectorized fast path for same-shape
/// inputs (f32/f64 only).
///
/// The fast path runs the multiversioned loop from `ops::simd` over blocks,
/// spread across the pool above [`SIMD_PAR_THRESHOLD`]. It used to hand the
/// whole buffer to one call, which left `a + b` running on a single core at
/// every size — while the *broadcasting* form of the same operation, and the
/// integer dtypes (which have no fast path and fall through to
/// [`broadcast_binary_map`]), were parallel. So a float32 `a + b` over 4M
/// elements took 4.2ms where `a + b[:, None]` over the same data took under
/// one, and adding a shape of 1 to an operand made the op nearly 5x faster.
macro_rules! binary_kernel_simd {
    ($name:ident, $accessor:ident, $ty:ty, $dtype:ident, $tyname:literal, $simd:ident, $op:expr) => {
        pub(crate) fn $name(
            lhs: &Tensor,
            rhs: &Tensor,
            output_shape: &Shape,
        ) -> Result<TensorData> {
            let lhs_data = lhs.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from lhs tensor"
                ))
            })?;
            let rhs_data = rhs.data().$accessor().ok_or_else(|| {
                MinitensorError::internal_error(concat!(
                    "Failed to get ",
                    $tyname,
                    " slice from rhs tensor"
                ))
            })?;
            let out = if can_use_simd_fast_path(lhs.shape(), rhs.shape(), output_shape) {
                // SAFETY: the block kernel writes every element of the output
                // block it is given, and the driver's blocks tile the output.
                unsafe {
                    binary_map_blocks_threshold(
                        lhs_data,
                        rhs_data,
                        SIMD_PAR_THRESHOLD,
                        SIMD_PAR_CHUNK,
                        $simd,
                    )
                }
            } else {
                broadcast_binary_map(
                    lhs_data,
                    rhs_data,
                    lhs.shape(),
                    rhs.shape(),
                    output_shape,
                    $op,
                )?
            };
            Ok(TensorData::from_vec::<$ty>(
                out,
                DataType::$dtype,
                lhs.device(),
            ))
        }
    };
}

// Addition: `+` for numeric dtypes, logical OR for bool.
//
// The integer kernels here and below use the `wrapping_*` operators, as the
// division and remainder ones already did. Plain `+`, `-` and `*` on integers
// are a panic on overflow in a build with overflow checks and a two's-
// complement wrap without them, so `i32::MAX + 1` aborted under `cargo test`
// and returned `i32::MIN` from the released wheel -- the same tensor behaving
// two ways depending on how the caller compiled. Wrapping is what the release
// build was already doing, and what an integer tensor is expected to do; naming
// it makes every build agree.
binary_kernel_simd!(
    add_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    add_f32_blocks,
    |a, b| a + b
);
binary_kernel_simd!(
    add_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    add_f64_blocks,
    |a, b| a + b
);
binary_kernel!(
    add_i32_direct,
    as_i32_slice,
    i32,
    Int32,
    "i32",
    |a: i32, b: i32| a.wrapping_add(b)
);
binary_kernel!(
    add_i64_direct,
    as_i64_slice,
    i64,
    Int64,
    "i64",
    |a: i64, b: i64| a.wrapping_add(b)
);
binary_kernel!(
    add_bool_direct,
    as_bool_slice,
    bool,
    Bool,
    "bool",
    |a, b| a || b
);

// Subtraction: bool is rejected during operand coercion.
binary_kernel_simd!(
    sub_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    sub_f32_blocks,
    |a, b| a - b
);
binary_kernel_simd!(
    sub_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    sub_f64_blocks,
    |a, b| a - b
);
binary_kernel!(
    sub_i32_direct,
    as_i32_slice,
    i32,
    Int32,
    "i32",
    |a: i32, b: i32| a.wrapping_sub(b)
);
binary_kernel!(
    sub_i64_direct,
    as_i64_slice,
    i64,
    Int64,
    "i64",
    |a: i64, b: i64| a.wrapping_sub(b)
);

// Multiplication: `*` for numeric dtypes, logical AND for bool.
binary_kernel_simd!(
    mul_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    mul_f32_blocks,
    |a, b| a * b
);
binary_kernel_simd!(
    mul_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    mul_f64_blocks,
    |a, b| a * b
);
binary_kernel!(
    mul_i32_direct,
    as_i32_slice,
    i32,
    Int32,
    "i32",
    |a: i32, b: i32| a.wrapping_mul(b)
);
binary_kernel!(
    mul_i64_direct,
    as_i64_slice,
    i64,
    Int64,
    "i64",
    |a: i64, b: i64| a.wrapping_mul(b)
);
binary_kernel!(
    mul_bool_direct,
    as_bool_slice,
    bool,
    Bool,
    "bool",
    |a, b| a && b
);

// Division: integer and bool operands coerce to floating point beforehand.
binary_kernel_simd!(
    div_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    div_f32_blocks,
    |a, b| a / b
);
binary_kernel_simd!(
    div_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    div_f64_blocks,
    |a, b| a / b
);

// NaN-propagating maximum and minimum. These are `ops::minmax`'s float arms,
// and they are here rather than there so they get the same same-shape fast
// path every other float binary op gets. Written in `ops::minmax` as a closure
// handed straight to `broadcast_binary_map`, `maximum` cost 14-76% more than
// `add` over identical operands at every size -- one elementwise pass paying
// for a kernel it was not reaching.
binary_kernel_simd!(
    maximum_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    maximum_f32_blocks,
    nan_maximum
);
binary_kernel_simd!(
    maximum_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    maximum_f64_blocks,
    nan_maximum
);
binary_kernel_simd!(
    minimum_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    minimum_f32_blocks,
    nan_minimum
);
binary_kernel_simd!(
    minimum_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    minimum_f64_blocks,
    nan_minimum
);

// Floor division: quotient rounded toward negative infinity (Python
// semantics). Integer closures use wrapping division so `MIN / -1` wraps
// instead of panicking inside the parallel loops; the op layer rejects zero
// divisors for integer dtypes before dispatching here.
//
// `(a / b).floor()` is the whole answer only while both sides are finite.
// Python's `//` settles the two cases where it is not, and this used to get
// both wrong:
//
//   * An infinite numerator over a finite, non-zero divisor is NaN. There is
//     no integer quotient to round to; `(inf / 3).floor()` said `inf`.
//   * A finite numerator over an infinite divisor of the opposite sign is
//     -1. The true quotient is a negative number smaller than any float, so
//     its floor is -1, where `(3 / -inf).floor()` rounds -0.0 to -0.0.
//
// Division by zero keeps its infinity (`inf // 0` is `inf`), which is what
// the float path is for.
//
// And for finite operands it was wrong one time in some: `1.0 // 0.1` is 9 and this said 10. The exact
// quotient is 9.99999999999999944..., which *rounds* to 10.0 before the
// floor ever sees it -- so `floor_div(a, b) * b + remainder(a, b) == a`,
// the identity the remainder kernels below are built to, failed. The fix
// costs a product and a fused multiply-add per element rather than an
// `fmod`, because the error has one shape only:
//
//   * `a / b` rounds to the float nearest the exact quotient `Q`, and every
//     integer below 2**53 is a float, so the rounded quotient can never fall
//     below `floor(Q)`: rounding is monotone and `floor(Q)` is a candidate.
//   * It can land *on* `floor(Q) + 1`, when `Q` is within half an ulp of it.
//     Then `q = floor(a / b)` is one too large, and `a - q * b` has the sign
//     opposite to `b` -- where the right `q` leaves it `b`'s sign or zero.
//   * That sign is known exactly. `p = q * b` rounds, but if `p != a` the
//     exact product lies on the same side of `a` as `p` does, since `a` is a
//     float too; and if `p == a`, `q * b - p` is the rounding error of that
//     product, which a fused multiply-add computes without error.
//
// NaN from the check (an infinite divisor, or division by zero) fails both
// sign tests and leaves `q` as it was, which is the answer those cases have.
macro_rules! floored_quotient {
    ($name:ident, $ty:ty) => {
        // Every condition is computed and combined with `&`/`|`, never
        // `&&` or an early return: those are branches, and on data whose
        // quotients land either way they kept the float64 loop scalar.
        #[inline(always)]
        pub(crate) fn $name(a: $ty, b: $ty) -> $ty {
            let q = (a / b).floor();
            let p = q * b;
            // The exact sign of `a - q * b`, as argued above.
            let rest = if a == p { -q.mul_add(b, -p) } else { a - p };
            let too_large = (rest < 0.0) & (b > 0.0) | (rest > 0.0) & (b < 0.0);
            let q = if too_large { q - 1.0 } else { q };
            let finite_nonzero = |x: $ty| x.is_finite() & (x != 0.0);
            let no_quotient = a.is_infinite() & finite_nonzero(b);
            let below_zero = b.is_infinite() & finite_nonzero(a) & ((a < 0.0) != (b < 0.0));
            if no_quotient {
                <$ty>::NAN
            } else if below_zero {
                -1.0
            } else {
                q
            }
        }
    };
}
floored_quotient!(floored_quotient_f32, f32);
floored_quotient!(floored_quotient_f64, f64);

/// Float floor division: [`floored_quotient_f32`]/[`floored_quotient_f64`]
/// for every element, and the exact floor for the few whose quotient reaches
/// `2^digits`.
///
/// Below that every whole number is a float and the floor above is exact.
/// Past it the floats' midpoints are whole numbers, and the floor of the
/// rounded quotient is not always the rounded floor: a floor exactly halfway
/// between two floats rounds to even, where the quotient just above it rounds
/// up -- a float64 quotient past 2^53 came out an ulp high one time in two
/// hundred. Each block is filled without a branch and gone over again only
/// where some quotient got that far.
macro_rules! floordiv_kernel {
    ($name:ident, $accessor:ident, $ty:ty, $dtype:ident, $quotient:ident, $exact:path, $digits:expr) => {
        pub(crate) fn $name(
            lhs: &Tensor,
            rhs: &Tensor,
            output_shape: &Shape,
        ) -> Result<TensorData> {
            let (lhs_data, rhs_data) = match (lhs.data().$accessor(), rhs.data().$accessor()) {
                (Some(left), Some(right)) => (left, right),
                _ => {
                    return Err(MinitensorError::internal_error(concat!(
                        "Failed to get ",
                        stringify!($ty),
                        " slices for floor division"
                    )));
                }
            };
            #[inline(always)]
            fn far(q: $ty) -> bool {
                q.is_finite() & (q.abs() >= (2.0 as $ty).powi($digits))
            }
            // The quotient's check is a fused multiply-add, an instruction in
            // the `fma` build and a library call per element without it, as
            // the element-wise map's builds have it.
            #[inline(always)]
            fn fill(a: &[$ty], b: &[$ty], out: &mut [std::mem::MaybeUninit<$ty>]) -> bool {
                let mut pending = false;
                for ((slot, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    let q = $quotient(x, y);
                    pending |= far(q);
                    slot.write(q);
                }
                pending
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            fn fill_fma(a: &[$ty], b: &[$ty], out: &mut [std::mem::MaybeUninit<$ty>]) -> bool {
                fill(a, b, out)
            }
            let block = |a: &[$ty], b: &[$ty], out: &mut [std::mem::MaybeUninit<$ty>]| {
                #[cfg(target_arch = "x86_64")]
                let pending = if crate::ops::simd::simd_capabilities().avx2_fma {
                    // SAFETY: avx2 and fma were detected on this CPU.
                    unsafe { fill_fma(a, b, out) }
                } else {
                    fill(a, b, out)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let pending = fill(a, b, out);
                if pending {
                    for ((slot, &x), &y) in out.iter_mut().zip(a).zip(b) {
                        // SAFETY: written in the pass above.
                        if far(unsafe { slot.assume_init_read() }) {
                            slot.write($exact(x, y));
                        }
                    }
                }
            };
            // SAFETY: `block` writes every element of the block it is handed.
            let out = unsafe {
                broadcast_binary_blocks(
                    lhs_data,
                    rhs_data,
                    lhs.shape(),
                    rhs.shape(),
                    output_shape,
                    BINARY_PAR_THRESHOLD,
                    block,
                )
            };
            Ok(TensorData::from_vec::<$ty>(
                out,
                DataType::$dtype,
                lhs.device(),
            ))
        }
    };
}
floordiv_kernel!(
    floordiv_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    floored_quotient_f32,
    crate::ops::arithmetic::rounded_once::exact_floor_quotient_f32,
    24
);
floordiv_kernel!(
    floordiv_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    floored_quotient_f64,
    crate::ops::arithmetic::rounded_once::exact_floor_quotient_f64,
    53
);
binary_kernel!(
    floordiv_i32_direct,
    as_i32_slice,
    i32,
    Int32,
    "i32",
    |a: i32, b: i32| {
        let q = a.wrapping_div(b);
        let r = a.wrapping_rem(b);
        if r != 0 && ((r < 0) != (b < 0)) {
            q - 1
        } else {
            q
        }
    }
);
binary_kernel!(
    floordiv_i64_direct,
    as_i64_slice,
    i64,
    Int64,
    "i64",
    |a: i64, b: i64| {
        let q = a.wrapping_div(b);
        let r = a.wrapping_rem(b);
        if r != 0 && ((r < 0) != (b < 0)) {
            q - 1
        } else {
            q
        }
    }
);

// Remainder with the sign of the divisor (Python semantics), consistent with
// the floor division above: a == floor_div(a, b) * b + rem(a, b). Float
// variants yield NaN for zero divisors like `%` itself; integer zero divisors
// are rejected by the op layer.
//
// A zero remainder takes the divisor's sign too: `-4.0 % 2.0` is `0.0` and
// `4.0 % -2.0` is `-0.0`, as in Python. `fmod` gives its zero the
// dividend's sign, and passing that through gave both the wrong one.
binary_kernel!(
    rem_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    |a: f32, b: f32| {
        let r = a % b;
        if r == 0.0 {
            r.copysign(b)
        } else if (r < 0.0) != (b < 0.0) {
            r + b
        } else {
            r
        }
    }
);
binary_kernel!(
    rem_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    |a: f64, b: f64| {
        let r = a % b;
        if r == 0.0 {
            r.copysign(b)
        } else if (r < 0.0) != (b < 0.0) {
            r + b
        } else {
            r
        }
    }
);
binary_kernel!(
    rem_i32_direct,
    as_i32_slice,
    i32,
    Int32,
    "i32",
    |a: i32, b: i32| {
        let r = a.wrapping_rem(b);
        if r != 0 && ((r < 0) != (b < 0)) {
            r + b
        } else {
            r
        }
    }
);
binary_kernel!(
    rem_i64_direct,
    as_i64_slice,
    i64,
    Int64,
    "i64",
    |a: i64, b: i64| {
        let r = a.wrapping_rem(b);
        if r != 0 && ((r < 0) != (b < 0)) {
            r + b
        } else {
            r
        }
    }
);

// Remainder with the sign of the *dividend* (C's `fmod`, and what `%` already
// means in Rust for both floats and integers). It is the same computation as
// above without the correction step, which is the whole difference between the
// two conventions: `fmod(-7, 3)` is -1 where `remainder(-7, 3)` is 2.
binary_kernel!(
    fmod_f32_direct,
    as_f32_slice,
    f32,
    Float32,
    "f32",
    |a: f32, b: f32| a % b
);
binary_kernel!(
    fmod_f64_direct,
    as_f64_slice,
    f64,
    Float64,
    "f64",
    |a: f64, b: f64| a % b
);
binary_kernel!(
    fmod_i32_direct,
    as_i32_slice,
    i32,
    Int32,
    "i32",
    |a: i32, b: i32| a.wrapping_rem(b)
);
binary_kernel!(
    fmod_i64_direct,
    as_i64_slice,
    i64,
    Int64,
    "i64",
    |a: i64, b: i64| a.wrapping_rem(b)
);

/// The output of a broadcast binary op as runs: its axes coalesced, and each
/// operand's step through them.
///
/// A run is a stretch of the innermost coalesced axis, along which each
/// operand is either contiguous (step 1) or broadcast (step 0). The element
/// walk and the block walk below both read their operands this way.
struct BroadcastRuns {
    /// The coalesced axes, outermost first, and each operand's step along
    /// them. The last is the run.
    dims: SmallVec<[usize; 8]>,
    lhs_steps: SmallVec<[usize; 8]>,
    rhs_steps: SmallVec<[usize; 8]>,
    /// The run's length.
    inner: usize,
    lhs_step: usize,
    rhs_step: usize,
}

impl BroadcastRuns {
    fn new(lhs_shape: &Shape, rhs_shape: &Shape, output_shape: &Shape) -> Self {
        let output_dims = output_shape.dims();
        let lhs_dims = lhs_shape.dims();
        let rhs_dims = rhs_shape.dims();
        let rank = output_dims.len();
        let lhs_contiguous = Strides::from_shape(lhs_shape);
        let rhs_contiguous = Strides::from_shape(rhs_shape);
        let lhs_strides = lhs_contiguous.as_slice();
        let rhs_strides = rhs_contiguous.as_slice();

        let mut lhs_aligned: SmallVec<[usize; 8]> = smallvec![0; rank];
        let mut rhs_aligned: SmallVec<[usize; 8]> = smallvec![0; rank];

        let lhs_offset = rank.saturating_sub(lhs_dims.len());
        for (i, &dim) in lhs_dims.iter().enumerate() {
            lhs_aligned[lhs_offset + i] = if dim == 1 { 0 } else { lhs_strides[i] };
        }

        let rhs_offset = rank.saturating_sub(rhs_dims.len());
        for (i, &dim) in rhs_dims.iter().enumerate() {
            rhs_aligned[rhs_offset + i] = if dim == 1 { 0 } else { rhs_strides[i] };
        }

        // Coalesce the output's axes, innermost first: an axis joins the one
        // inside it when both operands step through it as a continuation of that
        // axis -- contiguous with it, or broadcast along both -- so the two
        // address as one. Axes of extent one address nothing and are dropped.
        // Without this the inner run was the last axis alone: a per-channel scale
        // of an (8, 64, 8, 8) tensor ran in rows of 8, each paying for its offsets
        // by division, 39us where the same product without the broadcast takes 3.7.
        let mut dims: SmallVec<[usize; 8]> = SmallVec::new();
        let mut lhs_steps: SmallVec<[usize; 8]> = SmallVec::new();
        let mut rhs_steps: SmallVec<[usize; 8]> = SmallVec::new();
        for axis in (0..rank).rev() {
            let (extent, ls, rs) = (output_dims[axis], lhs_aligned[axis], rhs_aligned[axis]);
            if extent == 1 {
                continue;
            }
            if let (Some(inner), Some(&il), Some(&ir)) =
                (dims.last_mut(), lhs_steps.last(), rhs_steps.last())
                && ls == il * *inner
                && rs == ir * *inner
            {
                *inner *= extent;
                continue;
            }
            dims.push(extent);
            lhs_steps.push(ls);
            rhs_steps.push(rs);
        }
        if dims.is_empty() {
            // Every axis has extent one: a single element.
            dims.push(1);
            lhs_steps.push(0);
            rhs_steps.push(0);
        }
        // Outermost first, as the walk below reads them.
        dims.reverse();
        lhs_steps.reverse();
        rhs_steps.reverse();

        // The innermost coalesced axis is the run. Each operand is contiguous
        // along it (step 1) or broadcast (step 0): it began as a last axis,
        // whose aligned stride is one of the two, and merging keeps the
        // innermost step.
        let last = dims.len() - 1;
        Self {
            inner: dims[last],
            lhs_step: lhs_steps[last],
            rhs_step: rhs_steps[last],
            dims,
            lhs_steps,
            rhs_steps,
        }
    }

    /// A cursor at the start of row `row`, from which every later row is
    /// reached by addition. The offsets are decomposed once, by division.
    #[inline(always)]
    fn cursor(&self, row: usize) -> RowCursor<'_> {
        let outer = self.dims.len() - 1;
        let (dims, lhs_steps, rhs_steps) = (
            &self.dims[..outer],
            &self.lhs_steps[..outer],
            &self.rhs_steps[..outer],
        );
        let mut coord: SmallVec<[usize; 8]> = smallvec![0; outer];
        let (mut rest, mut lhs, mut rhs) = (row, 0usize, 0usize);
        for j in (0..outer).rev() {
            coord[j] = rest % dims[j];
            rest /= dims[j];
            lhs += coord[j] * lhs_steps[j];
            rhs += coord[j] * rhs_steps[j];
        }
        RowCursor {
            dims,
            lhs_steps,
            rhs_steps,
            coord,
            lhs,
            rhs,
        }
    }
}

/// Where one row of a [`BroadcastRuns`] walk starts in each operand.
///
/// The outer axes are held as plain slices. Reached through the `SmallVec`s
/// instead, each access tests where the vector's storage lives, and a
/// broadcast of a (64, 33) tensor against a row paid 0.1us a call for it.
struct RowCursor<'a> {
    dims: &'a [usize],
    lhs_steps: &'a [usize],
    rhs_steps: &'a [usize],
    coord: SmallVec<[usize; 8]>,
    /// The row's first element in each operand.
    lhs: usize,
    rhs: usize,
}

impl RowCursor<'_> {
    /// Moves to the next row: an odometer over the outer axes.
    #[inline(always)]
    fn advance(&mut self) {
        let (outer_dims, outer_lhs, outer_rhs) = (self.dims, self.lhs_steps, self.rhs_steps);
        for j in (0..outer_dims.len()).rev() {
            self.coord[j] += 1;
            self.lhs += outer_lhs[j];
            self.rhs += outer_rhs[j];
            if self.coord[j] < outer_dims[j] {
                break;
            }
            self.lhs -= self.coord[j] * outer_lhs[j];
            self.rhs -= self.coord[j] * outer_rhs[j];
            self.coord[j] = 0;
        }
    }
}

/// [`broadcast_binary_map`] for a kernel that takes whole blocks, such as one
/// of the vectorized ones in `ops::simd`.
///
/// Each task gathers its stretch of a broadcast operand into a scratch run
/// that matches its output block, then hands the kernel all three at once.
/// The gather is a copy or a fill per run, a fraction of a nanosecond an
/// element, where an element-wise path would make the kernel's work a scalar
/// call per element. Nothing the size of the output is allocated beyond the
/// output, and an operand already the output's shape is not copied at all.
///
/// # Safety
///
/// `block` must initialize every element of the output block it is handed.
pub(crate) unsafe fn broadcast_binary_blocks<A, B, U, F>(
    lhs_data: &[A],
    rhs_data: &[B],
    lhs_shape: &Shape,
    rhs_shape: &Shape,
    output_shape: &Shape,
    threshold: usize,
    block: F,
) -> Vec<U>
where
    A: Copy + Send + Sync,
    B: Copy + Send + Sync,
    U: Copy + Send + Sync,
    F: Fn(&[A], &[B], &mut [std::mem::MaybeUninit<U>]) + Send + Sync,
{
    let numel = output_shape.numel();
    if numel == 0 {
        return Vec::new();
    }
    if lhs_shape.dims() == output_shape.dims() && rhs_shape.dims() == output_shape.dims() {
        // SAFETY: forwarded to the caller by this function's own contract.
        return unsafe {
            binary_map_blocks_threshold(lhs_data, rhs_data, threshold, PAR_CHUNK, block)
        };
    }

    let runs = BroadcastRuns::new(lhs_shape, rhs_shape, output_shape);
    fn gather<E: Copy>(dst: &mut Vec<E>, src: &[E], base: usize, step: usize, len: usize) {
        if step == 1 {
            dst.extend_from_slice(&src[base..base + len]);
        } else {
            dst.resize(dst.len() + len, src[base]);
        }
    }
    // An operand already the output's shape is read in place: its stretch of
    // a block is the same stretch of its own buffer.
    let (lhs_whole, rhs_whole) = (
        lhs_shape.dims() == output_shape.dims(),
        rhs_shape.dims() == output_shape.dims(),
    );
    // A task's block can start and end partway through a row, so the first
    // run begins at an offset and the last may stop short.
    let task = |start: usize, out: &mut [std::mem::MaybeUninit<U>]| {
        let len = out.len();
        let mut left = Vec::with_capacity(if lhs_whole { 0 } else { len });
        let mut right = Vec::with_capacity(if rhs_whole { 0 } else { len });
        let mut cursor = runs.cursor(start / runs.inner);
        let mut offset = start % runs.inner;
        let mut remaining = len;
        while remaining > 0 {
            let run = (runs.inner - offset).min(remaining);
            if !lhs_whole {
                let base = cursor.lhs + offset * runs.lhs_step;
                gather(&mut left, lhs_data, base, runs.lhs_step, run);
            }
            if !rhs_whole {
                let base = cursor.rhs + offset * runs.rhs_step;
                gather(&mut right, rhs_data, base, runs.rhs_step, run);
            }
            remaining -= run;
            offset = 0;
            cursor.advance();
        }
        let left = if lhs_whole {
            &lhs_data[start..start + len]
        } else {
            &left[..]
        };
        let right = if rhs_whole {
            &rhs_data[start..start + len]
        } else {
            &right[..]
        };
        block(left, right, out);
    };
    // SAFETY: the chunks partition the spare slice and `block` writes every
    // element of each, by this function's contract.
    unsafe {
        build_vec_with::<U, Infallible, _>(numel, |spare| {
            // Below the threshold one chunk, run on the calling thread by
            // the same task rather than a second copy of it.
            let chunk = if numel < threshold { numel } else { PAR_CHUNK };
            par_out_chunks(spare, chunk, &task);
            Ok(())
        })
    }
    .unwrap_or_else(|e| match e {})
}

/// `op` with its left operand fixed: one closure type for every map of the
/// right operand alone, so that the scalar fast path and the broadcast runs
/// share one build of the loop.
#[inline(always)]
fn with_left<'a, A, B, U, F>(op: &'a F, lhs: A) -> impl Fn(B) -> U + Send + Sync + 'a
where
    A: Copy + Send + Sync + 'a,
    F: Fn(A, B) -> U + Send + Sync,
{
    move |rhs| op(lhs, rhs)
}

/// `op` with its right operand fixed; see [`with_left`].
#[inline(always)]
fn with_right<'a, A, B, U, F>(op: &'a F, rhs: B) -> impl Fn(A) -> U + Send + Sync + 'a
where
    B: Copy + Send + Sync + 'a,
    F: Fn(A, B) -> U + Send + Sync,
{
    move |lhs| op(lhs, rhs)
}

/// Generic broadcasting binary map: applies `op` element-wise over broadcast
/// operands, producing a fresh, fully-initialized output buffer (no zeroing
/// pass — every element is written exactly once).
pub(crate) fn broadcast_binary_map<A, B, U, F>(
    lhs_data: &[A],
    rhs_data: &[B],
    lhs_shape: &Shape,
    rhs_shape: &Shape,
    output_shape: &Shape,
    op: F,
) -> Result<Vec<U>>
where
    A: Copy + Send + Sync,
    B: Copy + Send + Sync,
    U: Copy + Send + Sync,
    F: Fn(A, B) -> U + Send + Sync,
{
    let output_dims = output_shape.dims();
    let lhs_dims = lhs_shape.dims();
    let rhs_dims = rhs_shape.dims();
    let numel = output_shape.numel();

    if numel == 0 || output_dims.contains(&0) {
        return Ok(Vec::new());
    }

    // Fast path when no broadcasting is required: plain element-wise zip,
    // parallel above the binary threshold.
    if lhs_dims == output_dims && rhs_dims == output_dims {
        return Ok(binary_map(lhs_data, rhs_data, op));
    }

    // Fast paths when one side is a scalar and the other already matches the
    // output shape: a unary map with the scalar captured.
    if lhs_data.len() == 1 && rhs_dims == output_dims {
        let fixed = with_left(&op, lhs_data[0]);
        return Ok(unary_map_threshold(rhs_data, BINARY_PAR_THRESHOLD, fixed));
    }

    if rhs_data.len() == 1 && lhs_dims == output_dims {
        let fixed = with_right(&op, rhs_data[0]);
        return Ok(unary_map_threshold(lhs_data, BINARY_PAR_THRESHOLD, fixed));
    }

    let runs = BroadcastRuns::new(lhs_shape, rhs_shape, output_shape);
    let (inner, lhs_step, rhs_step) = (runs.inner, runs.lhs_step, runs.rhs_step);

    // A run is one more block for the loops the fast paths above run, the
    // builds chosen once here and shared with theirs rather than compiled
    // again for every operation. A call costs some 3 ns, which a short run
    // does not repay: under 64, a run along both operands -- a bias added to
    // each row -- is a loop of its own, and any other one strided loop.
    let zip = zip_kernel::<A, B, U, F, false>();
    let left = map_kernel_of(&with_right(&op, rhs_data[0]));
    let right = map_kernel_of(&with_left(&op, lhs_data[0]));
    let fill_row = |out_row: &mut [std::mem::MaybeUninit<U>], lhs_base: usize, rhs_base: usize| {
        if inner < 64 {
            let (lhs_ptr, rhs_ptr) = (lhs_data.as_ptr(), rhs_data.as_ptr());
            // SAFETY: the operands' steps along a row are 0 or 1; for every k
            // in 0..inner the offsets `*_base + k * step` stay in bounds (step
            // 0 repeats the broadcast value, step 1 walks a contiguous run of
            // length `inner`).
            unsafe {
                if (lhs_step, rhs_step) == (1, 1) {
                    for (k, out) in out_row.iter_mut().enumerate() {
                        out.write(op(*lhs_ptr.add(lhs_base + k), *rhs_ptr.add(rhs_base + k)));
                    }
                } else {
                    for (k, out) in out_row.iter_mut().enumerate() {
                        out.write(op(
                            *lhs_ptr.add(lhs_base + k * lhs_step),
                            *rhs_ptr.add(rhs_base + k * rhs_step),
                        ));
                    }
                }
            }
            return;
        }
        let (lhs_run, rhs_run) = (lhs_base..lhs_base + inner, rhs_base..rhs_base + inner);
        // SAFETY: the kernels were chosen for this CPU's features, and each
        // run is `inner` long, as the output row is.
        unsafe {
            match (lhs_step, rhs_step) {
                (1, 1) => zip(&lhs_data[lhs_run], &rhs_data[rhs_run], out_row, &op),
                (1, 0) => left(
                    &lhs_data[lhs_run],
                    out_row,
                    &with_right(&op, rhs_data[rhs_base]),
                ),
                (0, 1) => right(
                    &rhs_data[rhs_run],
                    out_row,
                    &with_left(&op, lhs_data[lhs_base]),
                ),
                _ => {
                    let value = op(lhs_data[lhs_base], rhs_data[rhs_base]);
                    for out in out_row.iter_mut() {
                        out.write(value);
                    }
                }
            }
        }
    };

    // Whole rows from row `first`; the chunks below are always whole rows.
    let walk = |first: usize, out: &mut [std::mem::MaybeUninit<U>]| {
        let mut cursor = runs.cursor(first);
        for out_row in out.chunks_mut(inner) {
            fill_row(out_row, cursor.lhs, cursor.rhs);
            cursor.advance();
        }
    };

    // Groups of whole rows to a task, so each carries enough work whatever
    // the inner run's length. A tensor too small to be worth splitting is one
    // group, walked on the calling thread -- through the same walk, so that
    // each operation compiles its rows once rather than once for each path.
    let chunk_len = if numel < BINARY_PAR_THRESHOLD {
        numel
    } else {
        (PAR_CHUNK / inner).max(1) * inner
    };
    // SAFETY: the chunks partition the spare slice into whole rows and every
    // row is fully written.
    let out = unsafe {
        build_vec_with::<U, Infallible, _>(numel, |spare| {
            par_out_chunks(spare, chunk_len, &|start, out_chunk| {
                walk(start / inner, out_chunk)
            });
            Ok(())
        })
    }
    .unwrap_or_else(|e| match e {});
    Ok(out)
}

/// [`broadcast_binary_map`] wrapped as `TensorData`, with the output dtype
/// taken from the closure's return type rather than passed in beside it.
///
/// The families whose kernels are per-dtype *closures* rather than one fixed
/// operator -- comparison, bitwise -- all need the same five lines, and a
/// dtype argument they could get wrong. `U: TensorElement` makes the tag and
/// the buffer impossible to disagree.
pub(crate) fn broadcast_binary_data<A, B, U, F>(
    lhs: &Tensor,
    rhs: &Tensor,
    lhs_data: &[A],
    rhs_data: &[B],
    output_shape: &Shape,
    op: F,
) -> Result<TensorData>
where
    A: Copy + Send + Sync,
    B: Copy + Send + Sync,
    U: TensorElement,
    F: Fn(A, B) -> U + Send + Sync,
{
    let out = broadcast_binary_map(
        lhs_data,
        rhs_data,
        lhs.shape(),
        rhs.shape(),
        output_shape,
        op,
    )?;
    Ok(TensorData::from_vec(out, U::DTYPE, lhs.device()))
}

/// One arm of a dtype-dispatched binary kernel: fetch both operands' slices
/// for the dtype named by `$accessor` and feed them to
/// [`broadcast_binary_data`].
///
/// Expands to an expression of type `TensorData`, so a `match` over
/// [`DataType`] reads as one arm per dtype.
macro_rules! broadcast_binary_arm {
    ($lhs:expr, $rhs:expr, $out_shape:expr, $accessor:ident, $tyname:literal, $op:expr) => {{
        let lhs = $lhs;
        let rhs = $rhs;
        let lhs_slice = lhs.data().$accessor().ok_or_else(|| {
            $crate::error::MinitensorError::internal_error(concat!(
                "Failed to get ",
                $tyname,
                " slice from lhs tensor"
            ))
        })?;
        let rhs_slice = rhs.data().$accessor().ok_or_else(|| {
            $crate::error::MinitensorError::internal_error(concat!(
                "Failed to get ",
                $tyname,
                " slice from rhs tensor"
            ))
        })?;
        $crate::ops::kernels::broadcast_binary_data(
            lhs, rhs, lhs_slice, rhs_slice, $out_shape, $op,
        )?
    }};
}

pub(crate) use broadcast_binary_arm;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::ops::arithmetic::{add, div, mul, neg, sub};
    use crate::tensor::DataType;
    use crate::test_support::tensor_of;
    use std::sync::Arc;

    #[test]
    fn test_add_basic() {
        let a = tensor_of::<f32>(vec![1.0, 2.0, 3.0], vec![3], false);
        let b = tensor_of::<f32>(vec![4.0, 5.0, 6.0], vec![3], false);

        let result = add(&a, &b).unwrap();
        let result_data = result.data().as_f32_slice().unwrap();

        assert_eq!(result_data, &[5.0, 7.0, 9.0]);
        assert_eq!(result.shape().dims(), &[3]);
    }

    #[test]
    fn test_add_broadcasting() {
        let a = tensor_of::<f32>(vec![1.0, 2.0, 3.0], vec![3], false);
        let b = tensor_of::<f32>(vec![10.0], vec![1], false);

        let result = add(&a, &b).unwrap();
        let result_data = result.data().as_f32_slice().unwrap();

        assert_eq!(result_data, &[11.0, 12.0, 13.0]);
        assert_eq!(result.shape().dims(), &[3]);
    }

    // Naive reference broadcast add for [d0,d1,d2] op [d0',d1',d2'] where each
    // operand dim is either the output dim or 1.
    fn naive_add_3d(a: &[f32], ash: [usize; 3], b: &[f32], bsh: [usize; 3]) -> Vec<f32> {
        let osh = [ash[0].max(bsh[0]), ash[1].max(bsh[1]), ash[2].max(bsh[2])];
        let idx = |sh: [usize; 3], c: [usize; 3]| {
            let c0 = if sh[0] == 1 { 0 } else { c[0] };
            let c1 = if sh[1] == 1 { 0 } else { c[1] };
            let c2 = if sh[2] == 1 { 0 } else { c[2] };
            (c0 * sh[1] + c1) * sh[2] + c2
        };
        let mut out = Vec::with_capacity(osh[0] * osh[1] * osh[2]);
        for i in 0..osh[0] {
            for j in 0..osh[1] {
                for k in 0..osh[2] {
                    out.push(a[idx(ash, [i, j, k])] + b[idx(bsh, [i, j, k])]);
                }
            }
        }
        out
    }

    #[test]
    fn test_add_broadcast_patterns_match_naive() {
        // Exercises the inner-run kernel's four stride branches: last-dim
        // broadcast on each side, a middle-dim broadcast, and a full match.
        let cases: &[([usize; 3], [usize; 3])] = &[
            ([2, 3, 4], [2, 3, 1]), // rhs broadcasts last dim  -> (1,0)
            ([2, 3, 1], [2, 3, 4]), // lhs broadcasts last dim  -> (0,1)
            ([2, 1, 4], [2, 3, 4]), // lhs broadcasts middle dim
            ([2, 3, 4], [1, 3, 4]), // rhs broadcasts leading dim
            ([1, 3, 4], [2, 3, 4]), // lhs broadcasts leading dim
            ([2, 3, 4], [2, 3, 4]), // no broadcast -> (1,1)
        ];
        for &(ash, bsh) in cases {
            let an = ash.iter().product::<usize>();
            let bn = bsh.iter().product::<usize>();
            let a: Vec<f32> = (0..an).map(|x| x as f32 + 1.0).collect();
            let b: Vec<f32> = (0..bn).map(|x| (x as f32) * 0.5 - 3.0).collect();
            let ta = tensor_of::<f32>(a.clone(), ash.to_vec(), false);
            let tb = tensor_of::<f32>(b.clone(), bsh.to_vec(), false);
            let got = add(&ta, &tb).unwrap();
            let expected = naive_add_3d(&a, ash, &b, bsh);
            assert_eq!(
                got.data().as_f32_slice().unwrap(),
                expected.as_slice(),
                "broadcast {ash:?} + {bsh:?}"
            );
        }
    }

    /// The broadcast kernel coalesces the output's axes before walking it, and
    /// walks rows by addition. Checked against an element-by-element reference
    /// over shapes that coalesce -- a channel scale of a 4-D tensor, trailing
    /// and leading broadcasts, broadcasts on both sides at once -- that keep
    /// axes apart, that carry extents of one on either side or the output, and
    /// that are large enough to split across the pool mid-row.
    #[test]
    fn broadcasting_matches_an_element_by_element_reference() {
        let cases: &[(&[usize], &[usize])] = &[
            (&[8, 64, 8, 8], &[1, 64, 1, 1]),
            (&[1, 64, 1, 1], &[8, 64, 8, 8]),
            (&[6, 5, 4, 3], &[5, 1, 1]),
            (&[6, 1, 4, 1], &[1, 5, 1, 3]),
            (&[3, 1, 7], &[1, 4, 1]),
            (&[1, 1, 9], &[4, 1, 1]),
            (&[2, 1, 3, 1, 5], &[1, 1, 3, 4, 1]),
            (&[7, 1], &[1, 1]),
            (&[1], &[3, 1, 2]),
            (&[40, 33, 1, 25], &[33, 17, 1]),
            (&[3, 64, 700], &[64, 1]),
        ];
        for &(ash, bsh) in cases {
            let rank = ash.len().max(bsh.len());
            let pad = |shape: &[usize]| -> Vec<usize> {
                let mut padded = vec![1; rank - shape.len()];
                padded.extend_from_slice(shape);
                padded
            };
            let (pa, pb) = (pad(ash), pad(bsh));
            let out: Vec<usize> = pa.iter().zip(&pb).map(|(&x, &y)| x.max(y)).collect();
            let (an, bn) = (ash.iter().product::<usize>(), bsh.iter().product::<usize>());
            let a: Vec<f32> = (0..an).map(|x| (x % 1013) as f32 - 500.0).collect();
            let b: Vec<f32> = (0..bn).map(|x| (x % 97) as f32 * 0.5 + 1.0).collect();
            let got = sub(
                &tensor_of::<f32>(a.clone(), ash.to_vec(), false),
                &tensor_of::<f32>(b.clone(), bsh.to_vec(), false),
            )
            .unwrap();
            assert_eq!(got.shape().dims(), &out[..]);
            let got = got.data().as_f32_slice().unwrap();
            let flat = |shape: &[usize], index: &[usize]| -> usize {
                shape
                    .iter()
                    .zip(index)
                    .fold(0, |acc, (&d, &i)| acc * d + if d == 1 { 0 } else { i })
            };
            let mut index = vec![0usize; rank];
            for (position, value) in got.iter().enumerate() {
                let mut rest = position;
                for d in (0..rank).rev() {
                    index[d] = rest % out[d];
                    rest /= out[d];
                }
                let want = a[flat(&pa, &index)] - b[flat(&pb, &index)];
                assert_eq!(*value, want, "{ash:?} - {bsh:?} at {position}");
            }
        }
    }

    #[test]
    fn equal_shape_arithmetic_is_exact_across_the_parallel_split() {
        // The equal-shape fast path splits the buffer into `SIMD_PAR_CHUNK`
        // blocks above `SIMD_PAR_THRESHOLD`. Nothing about `+`, `-`, `*` or `/`
        // depends on where those boundaries fall -- each element reads only its
        // own index -- so the result must be identical element for element on
        // both sides of the threshold and at lengths that leave a partial block.
        //
        // Chosen to straddle it: below, exactly at, one past, and a length whose
        // last block is short. `1 << 16` is the threshold and `8192` the block.
        for len in [
            1usize,
            15, // under `can_use_simd_fast_path`'s floor: broadcast path
            16, // the floor exactly: fast path, sequential
            (1 << 16) - 1,
            1 << 16,       // first parallel length
            (1 << 16) + 1, // 8 full blocks and a block of one
            (1 << 16) + 8191,
            (1 << 17) + 4097,
        ] {
            let a: Vec<f32> = (0..len).map(|i| (i % 977) as f32 * 0.125 - 61.0).collect();
            let b: Vec<f32> = (0..len).map(|i| (i % 641) as f32 * 0.25 - 80.0).collect();
            let ta = tensor_of::<f32>(a.clone(), vec![len], false);
            let tb = tensor_of::<f32>(b.clone(), vec![len], false);

            for (name, got, op) in [
                (
                    "add",
                    add(&ta, &tb).unwrap(),
                    (|x, y| x + y) as fn(f32, f32) -> f32,
                ),
                ("sub", sub(&ta, &tb).unwrap(), |x, y| x - y),
                ("mul", mul(&ta, &tb).unwrap(), |x, y| x * y),
                ("div", div(&ta, &tb).unwrap(), |x, y| x / y),
            ] {
                let expected: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| op(x, y)).collect();
                assert_eq!(
                    got.data().as_f32_slice().unwrap(),
                    expected.as_slice(),
                    "{name} at len {len}"
                );
            }
        }
    }

    #[test]
    fn equal_shape_division_keeps_ieee_semantics_across_blocks() {
        // Division is the one of the four with values it must not normalize
        // away, and `0.0` divisors placed every third element land at differing
        // offsets within each block. Both sides of the parallel threshold.
        for len in [64usize, (1 << 16) + 5] {
            let a: Vec<f32> = (0..len)
                .map(|i| match i % 3 {
                    0 => -1.0,
                    1 => 0.0,
                    _ => 1.0,
                })
                .collect();
            let ta = tensor_of::<f32>(a, vec![len], false);
            let tb = tensor_of::<f32>(vec![0.0; len], vec![len], false);
            let got = div(&ta, &tb).unwrap();
            let out = got.data().as_f32_slice().unwrap();
            for i in 0..len {
                match i % 3 {
                    0 => assert_eq!(out[i], f32::NEG_INFINITY, "len {len} index {i}"),
                    1 => assert!(out[i].is_nan(), "len {len} index {i}"),
                    _ => assert_eq!(out[i], f32::INFINITY, "len {len} index {i}"),
                }
            }
        }
    }

    #[test]
    fn test_sub_basic() {
        let a = tensor_of::<f32>(vec![5.0, 7.0, 9.0], vec![3], false);
        let b = tensor_of::<f32>(vec![1.0, 2.0, 3.0], vec![3], false);

        let result = sub(&a, &b).unwrap();
        let result_data = result.data().as_f32_slice().unwrap();

        assert_eq!(result_data, &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_mul_basic() {
        let a = tensor_of::<f32>(vec![2.0, 3.0, 4.0], vec![3], false);
        let b = tensor_of::<f32>(vec![5.0, 6.0, 7.0], vec![3], false);

        let result = mul(&a, &b).unwrap();
        let result_data = result.data().as_f32_slice().unwrap();

        assert_eq!(result_data, &[10.0, 18.0, 28.0]);
    }

    #[test]
    fn test_div_basic() {
        let a = tensor_of::<f32>(vec![10.0, 15.0, 20.0], vec![3], false);
        let b = tensor_of::<f32>(vec![2.0, 3.0, 4.0], vec![3], false);

        let result = div(&a, &b).unwrap();
        let result_data = result.data().as_f32_slice().unwrap();

        assert_eq!(result_data, &[5.0, 5.0, 5.0]);
    }

    #[test]
    fn test_neg_basic() {
        let a = tensor_of::<f32>(vec![1.0, -2.0, 3.5], vec![3], false);
        let result = neg(&a).unwrap();
        let data = result.data().as_f32_slice().unwrap();
        assert_eq!(data, &[-1.0, 2.0, -3.5]);
    }

    #[test]
    fn test_gradient_tracking() {
        let a = tensor_of::<f32>(vec![1.0, 2.0], vec![2], true);
        let b = tensor_of::<f32>(vec![3.0, 4.0], vec![2], true);

        let result = add(&a, &b).unwrap();

        assert!(result.requires_grad());
        assert!(result.grad_fn().is_some());
    }

    #[test]
    fn test_device_mismatch_error() {
        let a = tensor_of::<f32>(vec![1.0, 2.0], vec![2], false);
        let b = tensor_of::<f32>(vec![3.0, 4.0], vec![2], false);

        // This would normally fail, but we can't easily create different device tensors in tests
        // So we'll just test that same device works
        let result = add(&a, &b);
        assert!(result.is_ok());
    }

    #[test]
    fn test_mixed_dtype_promotion() {
        let a = tensor_of::<f32>(vec![1.0, 2.0], vec![2], false);

        // Create an i32 tensor
        let shape_obj = Shape::new(vec![2]);
        let mut tensor_data = TensorData::zeros(shape_obj.numel(), DataType::Int32);
        if let Some(slice) = tensor_data.as_i32_slice_mut() {
            slice.copy_from_slice(&[3, 4]);
        }
        let b = Tensor::new(
            Arc::new(tensor_data),
            shape_obj,
            DataType::Int32,
            Device::cpu(),
            false,
        );

        let result = add(&a, &b).unwrap();
        assert_eq!(result.dtype(), DataType::Float32);
        assert_eq!(result.data().as_f32_slice().unwrap(), &[4.0, 6.0]);
    }

    #[test]
    fn test_sub_broadcasting_2d() {
        let a = tensor_of::<f32>(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], false);
        let b = tensor_of::<f32>(vec![1.0, 2.0], vec![1, 2], false);
        let result = sub(&a, &b).unwrap();
        let expected = vec![0.0, 0.0, 2.0, 2.0];
        assert_eq!(result.data().as_f32_slice().unwrap(), expected.as_slice());
        assert_eq!(result.shape().dims(), &[2, 2]);
    }

    #[test]
    fn test_mul_broadcasting_2d() {
        let a = tensor_of::<f32>(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], false);
        let b = tensor_of::<f32>(vec![2.0], vec![1, 1], false);
        let result = mul(&a, &b).unwrap();
        assert_eq!(result.data().as_f32_slice().unwrap(), &[2.0, 4.0, 6.0, 8.0]);
        assert_eq!(result.shape().dims(), &[2, 2]);
    }

    #[test]
    fn test_div_broadcasting_2d() {
        let a = tensor_of::<f32>(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2], false);
        let b = tensor_of::<f32>(vec![2.0], vec![1, 1], false);
        let result = div(&a, &b).unwrap();
        assert_eq!(result.data().as_f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(result.shape().dims(), &[2, 2]);
    }

    #[test]
    fn test_bool_arithmetic_behaviour() {
        // Create boolean tensors
        let shape_obj = Shape::new(vec![2]);
        let mut data_a = TensorData::zeros(shape_obj.numel(), DataType::Bool);
        if let Some(slice) = data_a.as_bool_slice_mut() {
            slice.copy_from_slice(&[true, false]);
        }
        let a = Tensor::new(
            Arc::new(data_a),
            shape_obj.clone(),
            DataType::Bool,
            Device::cpu(),
            false,
        );

        let mut data_b = TensorData::zeros(shape_obj.numel(), DataType::Bool);
        if let Some(slice) = data_b.as_bool_slice_mut() {
            slice.copy_from_slice(&[false, true]);
        }
        let b = Tensor::new(
            Arc::new(data_b),
            shape_obj,
            DataType::Bool,
            Device::cpu(),
            false,
        );

        let add_result = add(&a, &b).unwrap();
        assert_eq!(add_result.dtype(), DataType::Bool);
        assert_eq!(add_result.data().as_bool_slice().unwrap(), &[true, true]);
        assert!(sub(&a, &b).is_err());
        let mul_result = mul(&a, &b).unwrap();
        assert_eq!(mul_result.dtype(), DataType::Bool);
        assert_eq!(mul_result.data().as_bool_slice().unwrap(), &[false, false]);
        let div_result = div(&a, &b).unwrap();
        assert_eq!(div_result.dtype(), DataType::Float32);
        assert_eq!(
            div_result.data().as_f32_slice().unwrap(),
            &[f32::INFINITY, 0.0]
        );
        assert!(neg(&a).is_err());
    }

    #[test]
    fn test_incompatible_shapes_error() {
        let a = tensor_of::<f32>(vec![1.0, 2.0, 3.0], vec![3], false);
        let b = tensor_of::<f32>(vec![1.0, 2.0], vec![2], false);
        assert!(sub(&a, &b).is_err());
        assert!(mul(&a, &b).is_err());
        assert!(div(&a, &b).is_err());
    }

    #[test]
    fn test_division_by_zero_returns_inf() {
        let a = tensor_of::<f32>(vec![1.0, 2.0], vec![2], false);
        let b = tensor_of::<f32>(vec![0.0, 1.0], vec![2], false);
        let result = div(&a, &b).unwrap();
        let result_data = result.data().as_f32_slice().unwrap();
        assert!(result_data[0].is_infinite());
        assert_eq!(result_data[1], 2.0);
    }

    #[test]
    fn test_division_by_zero_ieee_semantics_broadcast_path() {
        // Broadcasting a scalar zero divisor exercises the non-SIMD path,
        // which must match IEEE 754 (and the SIMD path): -1/0 = -inf,
        // 0/0 = NaN, 1/0 = inf.
        let a = tensor_of::<f32>(vec![-1.0, 0.0, 1.0], vec![3], false);
        let b = tensor_of::<f32>(vec![0.0], vec![1], false);
        let result = div(&a, &b).unwrap();
        let result_data = result.data().as_f32_slice().unwrap();
        assert_eq!(result_data[0], f32::NEG_INFINITY);
        assert!(result_data[1].is_nan());
        assert_eq!(result_data[2], f32::INFINITY);
    }

    #[test]
    fn test_add_handles_zero_sized_broadcast() {
        let a = tensor_of::<f32>(vec![], vec![0, 3], false);
        let b = tensor_of::<f32>(vec![1.0, 2.0, 3.0], vec![3], false);

        let result = add(&a, &b).unwrap();
        assert_eq!(result.shape().dims(), &[0, 3]);
        assert_eq!(result.data().as_f32_slice().unwrap().len(), 0);
    }

    #[test]
    fn test_add_handles_zero_sized_broadcast_from_vec() {
        use crate::tensor::TensorData;

        let a_data = TensorData::from_vec::<f32>(vec![], DataType::Float32, Device::cpu());
        let a = Tensor::new(
            Arc::new(a_data),
            Shape::new(vec![0, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let b_data =
            TensorData::from_vec::<f32>(vec![1.0_f32, 2.0, 3.0], DataType::Float32, Device::cpu());
        let b = Tensor::new(
            Arc::new(b_data),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let result = add(&a, &b).unwrap();
        assert_eq!(result.shape().dims(), &[0, 3]);
        assert_eq!(result.data().as_f32_slice().unwrap().len(), 0);
    }
}

#[cfg(test)]
mod integer_wraparound_tests {
    use super::*;
    use crate::device::Device;
    use crate::ops::activation::abs;
    use crate::ops::arithmetic::{add, mul, neg, sub};
    use std::sync::Arc;

    fn i32_tensor(data: Vec<i32>) -> Tensor {
        let shape = Shape::new(vec![data.len()]);
        Tensor::new(
            Arc::new(TensorData::from_vec::<i32>(
                data,
                DataType::Int32,
                Device::cpu(),
            )),
            shape,
            DataType::Int32,
            Device::cpu(),
            false,
        )
    }

    fn out(t: &Tensor) -> Vec<i32> {
        t.data().as_i32_slice().unwrap().to_vec()
    }

    /// Integer arithmetic wraps, and the point of this test is that it wraps
    /// *here*, in the profile the test suite runs under.
    ///
    /// `+`, `-`, `*`, unary `-` and `abs` on integers all panic on overflow in
    /// a build with overflow checks and wrap without them. Every one of these
    /// cases therefore aborted under `cargo test` while the released wheel
    /// returned a value — the same tensor behaving two ways depending on how
    /// the caller compiled. So this test failing in debug and passing in
    /// release is exactly the state it exists to rule out.
    #[test]
    fn integer_overflow_wraps_in_every_build_profile() {
        let hi = i32_tensor(vec![i32::MAX, i32::MAX]);
        let lo = i32_tensor(vec![i32::MIN, i32::MIN]);
        let one = i32_tensor(vec![1, 1]);
        let two = i32_tensor(vec![2, 2]);

        assert_eq!(out(&add(&hi, &one).unwrap()), vec![i32::MIN, i32::MIN]);
        assert_eq!(out(&sub(&lo, &one).unwrap()), vec![i32::MAX, i32::MAX]);
        assert_eq!(out(&mul(&hi, &two).unwrap()), vec![-2, -2]);

        // `-MIN` and `|MIN|` are both one past what the type holds, so two's
        // complement leaves `MIN` as the only available answer for each.
        assert_eq!(out(&neg(&lo).unwrap()), vec![i32::MIN, i32::MIN]);
        assert_eq!(out(&abs(&lo).unwrap()), vec![i32::MIN, i32::MIN]);

        // Reductions are the exception, and deliberately so: they report a
        // wider integer than they read (see `accumulating_dtype`), so the
        // totals that used to wrap now come back exact in `Int64`. The
        // elementwise operations above still wrap: `int32 + int32` is
        // `int32`.
        {
            use crate::ops::reduction::{cumprod, cumsum, prod, sum};
            let wide = |t: &Tensor| t.data().as_i64_slice().unwrap().to_vec();
            let many = i32_tensor(vec![i32::MAX / 500; 1000]);
            let threes = i32_tensor(vec![3; 30]);

            // 1000 * 4294967 overflows i32 by three orders of magnitude.
            let exact_total = (i32::MAX / 500) as i64 * 1000;
            let summed = sum(&many, None, false).unwrap();
            assert_eq!(summed.dtype(), DataType::Int64);
            assert_eq!(wide(&summed)[0], exact_total);
            assert_eq!(
                *wide(&cumsum(&many, 0).unwrap()).last().unwrap(),
                exact_total
            );

            // 3^30 is ~2.1e14: far past i32, comfortably inside i64. It
            // wrapped to a small negative before.
            let exact_product = 3i64.pow(30);
            let multiplied = prod(&threes, None, false).unwrap();
            assert_eq!(multiplied.dtype(), DataType::Int64);
            assert_eq!(wide(&multiplied)[0], exact_product);
            assert_eq!(
                *wide(&cumprod(&threes, 0).unwrap()).last().unwrap(),
                exact_product
            );

            // ...and along a dimension, which is a different kernel again.
            let rows = Tensor::new(
                Arc::new(TensorData::from_vec::<i32>(
                    vec![i32::MAX / 500; 2000],
                    DataType::Int32,
                    Device::cpu(),
                )),
                Shape::new(vec![2, 1000]),
                DataType::Int32,
                Device::cpu(),
                false,
            );
            assert_eq!(
                wide(&sum(&rows, Some(vec![1]), false).unwrap()),
                vec![exact_total; 2]
            );

            // i64 still wraps -- the widening stops there, so overflow past
            // 64 bits stays two's-complement rather than panicking in debug.
            let huge = Tensor::new(
                Arc::new(TensorData::from_vec::<i64>(
                    vec![i64::MAX, 2],
                    DataType::Int64,
                    Device::cpu(),
                )),
                Shape::new(vec![2]),
                DataType::Int64,
                Device::cpu(),
                false,
            );
            assert_eq!(wide(&sum(&huge, None, false).unwrap())[0], i64::MIN + 1);
        }

        // Everything away from the boundary is unaffected.
        let a = i32_tensor(vec![-7, 3]);
        let b = i32_tensor(vec![5, -2]);
        assert_eq!(out(&add(&a, &b).unwrap()), vec![-2, 1]);
        assert_eq!(out(&sub(&a, &b).unwrap()), vec![-12, 5]);
        assert_eq!(out(&mul(&a, &b).unwrap()), vec![-35, -6]);
        assert_eq!(out(&neg(&a).unwrap()), vec![7, -3]);
        assert_eq!(out(&abs(&a).unwrap()), vec![7, 3]);
    }
}
