// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! Sorting along an axis: every dtype by its elements' order keys, packed with
//! the place each is from.

use super::{core_impl::sliced_axes, runs_impl::Runs};
use crate::{
    autograd::empty_result_of,
    error::{MinitensorError, Result},
    ops::{
        map::{SIMD_PAR_CHUNK, build_vec, par_out_chunks, par_out_chunks2},
        order::{
            Entry, bool_key, fits32, float_key32, float_key64, int_key32, int_key64, pack32,
            pack64, sorts_in_parallel,
        },
        shape_ops::with_gathered_grad,
    },
    tensor::{DataType, Tensor, TensorData, TensorElement},
};
use std::sync::Arc;

/// How the slices to sort lie: `[outer, len, inner]`, `outer` slabs of `len`
/// rows each, a row being the `inner` elements side by side. A slice is a
/// column of a slab, as [`Runs::block`] has it.
type Layout = [usize; 3];

/// Where the sorted elements go, laid out as the ones they are, and the place
/// along its slice that each was at.
type Sorted<'a, T> = (&'a mut [T], &'a mut [i64]);

/// Sort each 1-D slice along a dimension, parallelizing over the outer index.
///
/// The output is partitioned into one disjoint chunk per outer position
/// (`par_chunks_mut`), so the parallel writes never overlap and this stays
/// safe. Each slice packs its elements into [`Entry`] keys, sorts them, and
/// reads the values back out of `input` by the position each key carries (so
/// `indices` becomes the argsort).
///
/// Only worth calling when there are enough slices to fill the thread pool --
/// see [`sort_rows_with_parallel_sort`] for the other case.
fn sort_along_dim_par<T, E, M>(
    input: &[T],
    (values, indices): Sorted<'_, T>,
    [outer, dim_size, inner]: Layout,
    make: M,
) where
    T: Copy + Send + Sync,
    E: Entry,
    M: Fn(usize, T) -> E + Copy + Sync,
{
    let outer_stride = dim_size * inner;
    debug_assert_eq!(values.len(), outer * outer_stride);
    debug_assert_eq!(indices.len(), outer * outer_stride);
    // One outer position a task, but only once there is enough to share
    // (see [`shares_rows`]); below that the whole sort is one task, on the
    // calling thread. Erased at the chunk boundary only: `make` stays a concrete type
    // inside the body, so the packing still monomorphizes against it.
    let chunk = if shares_rows::<E>(values.len()) {
        outer_stride
    } else {
        values.len()
    };
    par_out_chunks2(values, indices, chunk, &|start, vchunk, ichunk| {
        let mut entries: Vec<E> = Vec::with_capacity(dim_size);
        for (row, (vrow, irow)) in vchunk
            .chunks_mut(outer_stride)
            .zip(ichunk.chunks_mut(outer_stride))
            .enumerate()
        {
            let o = start / outer_stride + row;
            for r in 0..inner {
                entries.clear();
                let base = o * outer_stride + r;
                for d in 0..dim_size {
                    entries.push(make(d, input[base + d * inner]));
                }
                entries.sort_unstable();
                for (j, entry) in entries.iter().enumerate() {
                    let position = entry.position();
                    let off = r + j * inner;
                    vrow[off] = input[base + position * inner];
                    irow[off] = position as i64;
                }
            }
        }
    });
}

/// Whether `len` entries sorted as independent slices are worth sharing out.
///
/// Below [`sorts_in_parallel`]'s size, because independent slices have no
/// merge to pay for, but not far below: a pool round trip from Python costs
/// 45-80us on average on four cores and past 150 one time in ten, and a
/// sorted element about ten nanoseconds, so a sort under 64 KiB of entries
/// (8192 float32, 4096 float64) costs less on one core than the split does at
/// its worst. Measured split one row a task, `(4, 8)` took 7-48us for well
/// under one on one core, and `(8, 64)` 11 where one core takes 4.6.
fn shares_rows<E>(len: usize) -> bool {
    const SHARE_ROWS_MIN_BYTES: usize = 64 << 10;
    len.saturating_mul(std::mem::size_of::<E>()) >= SHARE_ROWS_MIN_BYTES
}

/// Pack one slice into sort keys, spread across the pool.
///
/// A two-million-element slice asks for 16MB of keys -- a fresh mapping, at
/// glibc's largest dynamic mmap threshold, whose pages fault in on first
/// write. Filling it on one core paid every one of those faults serially and
/// cost as much as half the sort that follows.
fn packed_entries<T, E, M>(
    input: &[T],
    base: usize,
    inner: usize,
    dim_size: usize,
    make: M,
) -> Vec<E>
where
    T: Copy + Send + Sync,
    E: Entry,
    M: Fn(usize, T) -> E + Copy + Sync,
{
    // SAFETY: `par_out_chunks` hands out a partition of the spare slice, and
    // the body writes every element of the chunk it is given.
    unsafe {
        build_vec(dim_size, |spare| {
            let bytes = std::mem::size_of_val(spare);
            crate::ops::map::par_out_chunks_sized(spare, SIMD_PAR_CHUNK, bytes, &|start, chunk| {
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let d = start + offset;
                    slot.write(make(d, input[base + d * inner]));
                }
            });
        })
    }
}

/// Lay a sorted slice back down the axis, spread across the pool.
///
/// Only when the destination is contiguous, which is the case this exists for:
/// the caller runs when there are fewer slices than threads, and a slice with
/// `inner > 1` is interleaved with its neighbours, so no cut of the output
/// separates the writes. That case is a handful of elements anyway -- `inner`
/// is below the thread count there -- and stays sequential.
fn scatter_entries<T, E>(
    entries: &[E],
    input: &[T],
    (values, indices): Sorted<'_, T>,
    base: usize,
    inner: usize,
) where
    T: Copy + Send + Sync,
    E: Entry,
{
    if inner == 1 {
        let end = base + entries.len();
        par_out_chunks2(
            &mut values[base..end],
            &mut indices[base..end],
            SIMD_PAR_CHUNK,
            &|start, value_chunk, index_chunk| {
                for (offset, (value, index)) in value_chunk
                    .iter_mut()
                    .zip(index_chunk.iter_mut())
                    .enumerate()
                {
                    let position = entries[start + offset].position();
                    *value = input[base + position];
                    *index = position as i64;
                }
            },
        );
        return;
    }
    for (j, entry) in entries.iter().enumerate() {
        let position = entry.position();
        let off = base + j * inner;
        values[off] = input[base + position * inner];
        indices[off] = position as i64;
    }
}

/// The same sort, but parallel *within* each slice rather than across them.
///
/// `sort_along_dim_par` splits the work by outer position, which leaves most
/// of the machine idle when there are fewer slices than threads -- and a 1-D
/// tensor has exactly one, so sorting one ran entirely on a single core. The
/// same 2M elements cost 134 ns each as one slice and 16 ns each as 2048 of
/// them, a 8.3x spread on four cores that was pure scheduling.
fn sort_rows_with_parallel_sort<T, E, M>(
    input: &[T],
    (values, indices): Sorted<'_, T>,
    [outer, dim_size, inner]: Layout,
    make: M,
) where
    T: Copy + Send + Sync,
    E: Entry,
    M: Fn(usize, T) -> E + Copy + Sync,
{
    for o in 0..outer {
        for r in 0..inner {
            let base = o * dim_size * inner + r;
            let mut entries: Vec<E> = packed_entries(input, base, inner, dim_size, make);
            crate::parallel::sort_unstable(&mut entries);
            scatter_entries(&entries, input, (&mut *values, &mut *indices), base, inner);
        }
    }
}

/// The same sort again, for an axis that is not the last one.
///
/// [`sort_along_dim_par`] spreads its work by cutting the output into one
/// contiguous piece per *outer* position, and a sort along the first axis has
/// exactly one of those however large the tensor is -- so `sort(x, 0)` ran on a
/// single core no matter how many were free. The slices are there to be shared
/// out, `inner` of them, but they are interleaved a stride apart and no cut of
/// a contiguous buffer separates them.
///
/// They are contiguous in the *other* layout. Sorting into a scratch ordered
/// slice-by-slice makes each slice one contiguous run, which cuts apart the way
/// the other kernel's outer positions do, and a second pass lays the result back
/// down the axis it came from. That pass is one strided copy against a sort, and
/// it buys the whole pool: 400ms to 117ms on a 2048-by-2048 sorted down its
/// columns.
fn sort_along_dim_transposed<T, E, M>(
    input: &[T],
    (values, indices): Sorted<'_, T>,
    [outer, dim_size, inner]: Layout,
    make: M,
) where
    T: Copy + Send + Sync,
    E: Entry,
    M: Fn(usize, T) -> E + Copy + Sync,
{
    let outer_stride = dim_size * inner;
    // Slice-major: `[outer][inner][dim_size]`, so one slice is one run.
    // Written before it is sorted rather than into a scratch that is then
    // copied: the packing pass is what faults the pages in, and it is parallel.
    //
    // SAFETY: `par_out_chunks` partitions the spare slice into whole runs and
    // each body writes every element of its run.
    let mut packed: Vec<E> = unsafe {
        build_vec(outer * outer_stride, |spare| {
            par_out_chunks(spare, dim_size, &|start, run| {
                let slice = start / dim_size;
                let base = (slice / inner) * outer_stride + slice % inner;
                for (d, slot) in run.iter_mut().enumerate() {
                    slot.write(make(d, input[base + d * inner]));
                }
            });
        })
    };
    par_out_chunks(&mut packed, dim_size, &|_, run| run.sort_unstable());

    // Back down the axis. One output row -- every slice's `j`th element -- is
    // contiguous, which is the cut that makes this pass safe and parallel too.
    par_out_chunks2(values, indices, inner, &|start, vrow, irow| {
        let row = start / inner;
        let o = row / dim_size;
        let base = o * outer_stride + row % dim_size;
        for (r, (value, index)) in vrow.iter_mut().zip(irow.iter_mut()).enumerate() {
            let position = packed[base + r * dim_size].position();
            *value = input[o * outer_stride + r + position * inner];
            *index = position as i64;
        }
    });
}

/// Pick whichever of the three has parallelism to exploit.
///
/// Splitting across slices is cheaper per element when there are enough of
/// them, because each sort stays on one core with no merge step. It only wins
/// when the pool is actually filled, which is what this decides.
fn sort_along_dim<T, E, M>(input: &[T], sorted: Sorted<'_, T>, layout: Layout, make: M)
where
    T: Copy + Send + Sync,
    E: Entry,
    M: Fn(usize, T) -> E + Copy + Sync,
{
    let [outer, dim_size, inner] = layout;
    let slices = outer.saturating_mul(inner);
    let threads = crate::parallel::current_num_threads();
    // `sort_along_dim_par` can only spread its work across `outer` positions,
    // so a tensor with few of them and many slices -- which is every sort along
    // the first axis, where `outer` is one -- leaves the pool idle. Rewriting
    // the axis as the last one costs a strided pass and buys all of it.
    if inner > 1 && outer < threads && shares_rows::<E>(slices.saturating_mul(dim_size)) {
        sort_along_dim_transposed(input, sorted, layout, make);
    } else if slices < threads
        && sorts_in_parallel(dim_size.saturating_mul(std::mem::size_of::<E>()))
    {
        sort_rows_with_parallel_sort(input, sorted, layout, make);
    } else {
        sort_along_dim_par(input, sorted, layout, make);
    }
}

/// Sort a dtype whose key fits in 32 bits.
///
/// The key and the position share one `u64` -- 8 bytes an element where the
/// value-and-index pair this replaced took 16 -- unless the axis is longer than
/// `u32::MAX`, which has nowhere to put the position and takes the wide form
/// instead. `descending` complements the key rather than reversing the
/// comparison, so ties still fall back to the *ascending* position and the
/// answer stays the mirror of the ascending one rather than its reverse.
fn sort_by_key32<T, K>(input: &[T], sorted: Sorted<'_, T>, layout: Layout, descending: bool, key: K)
where
    T: Copy + Send + Sync,
    K: Fn(T) -> u32 + Copy + Sync,
{
    // The complement as an exclusive or with every bit set, or with none, so
    // that both directions are one sort rather than a copy each.
    let flip = if descending { u32::MAX } else { 0 };
    if fits32(layout[1]) {
        let make = move |d: usize, v: T| pack32(key(v) ^ flip, d);
        sort_along_dim(input, sorted, layout, make);
    } else {
        let make = move |d: usize, v: T| pack64(u64::from(key(v) ^ flip), d);
        sort_along_dim(input, sorted, layout, make);
    }
}

/// Sort a dtype whose key fills 64 bits, which leaves only the wide entry.
fn sort_by_key64<T, K>(input: &[T], sorted: Sorted<'_, T>, layout: Layout, descending: bool, key: K)
where
    T: Copy + Send + Sync,
    K: Fn(T) -> u64 + Copy + Sync,
{
    // The complement as an exclusive or, as for [`sort_by_key32`].
    let flip = if descending { u64::MAX } else { 0 };
    let make = move |d: usize, v: T| pack64(key(v) ^ flip, d);
    sort_along_dim(input, sorted, layout, make);
}

/// Sort each slice along `dim`, returning the values and the argsort.
///
/// `stable` is accepted for the shape of the API and changes nothing: this
/// sort is *always* stable. Every element's position goes into its sort key
/// (see [`Entry`]), so no two entries compare equal, there is no tie for an
/// unstable sort to resolve differently, and equal values always come back in
/// the order they went in -- on any number of threads. `stable = false`
/// therefore costs nothing and buys nothing, which is the honest answer to a
/// caller who did not need the guarantee.
pub fn sort(
    tensor: &Tensor,
    dim: Option<isize>,
    descending: bool,
    stable: bool,
) -> Result<(Tensor, Tensor)> {
    // Named in the signature above, and deliberately unread. See the doc
    // comment: the ordering is total, so both settings are the same sort.
    let _ = stable;
    let axes = sliced_axes(Some(vec![dim.unwrap_or(-1)]), tensor.ndim())?;
    let (shape, device) = (tensor.shape(), tensor.device());
    let runs = Runs::over(shape, &axes);
    let layout = (runs.block()).ok_or_else(|| {
        MinitensorError::internal_error("one axis at the most is always a block of a tensor")
    })?;
    // Nothing to order, and no storage to order it in: the kernels chunk by a
    // slab's elements, of which there are none, and no chunk is that short.
    if tensor.numel() == 0 {
        let places = Tensor::from_vec(Vec::<i64>::new(), shape.clone(), device);
        return Ok((empty_result_of(tensor, shape.clone())?, places));
    }

    let mut values = TensorData::zeros_on_device(tensor.numel(), tensor.dtype(), device);
    let mut places = TensorData::zeros_on_device(tensor.numel(), DataType::Int64, device);
    // The key function goes in as a function item rather than through an `if`,
    // which would coerce it to a non-inlinable function pointer and put an
    // indirect call on every element.
    macro_rules! sort_by {
        ($width:ident, $T:ty, $key:expr) => {
            $width(
                tensor.values::<$T>()?,
                (room(&mut values)?, room(&mut places)?),
                layout,
                descending,
                $key,
            )
        };
    }
    match tensor.dtype() {
        DataType::Float32 => sort_by!(sort_by_key32, f32, float_key32),
        DataType::Float64 => sort_by!(sort_by_key64, f64, float_key64),
        DataType::Int32 => sort_by!(sort_by_key32, i32, int_key32),
        DataType::Int64 => sort_by!(sort_by_key64, i64, int_key64),
        DataType::Bool => sort_by!(sort_by_key32, bool, bool_key),
    }

    let made = |data, dtype| Tensor::new(Arc::new(data), shape.clone(), dtype, device, false);
    let (values, places) = (made(values, tensor.dtype()), made(places, DataType::Int64));
    let [_, len, inner] = layout;
    let values = with_gathered_grad(values, tensor, [len, inner], places.values()?)?;
    Ok((values, places))
}

/// The elements of `data`, which are `T`s, to write.
fn room<T: TensorElement>(data: &mut TensorData) -> Result<&mut [T]> {
    (data.as_slice_mut())
        .ok_or_else(|| MinitensorError::internal_error("sorted elements of another dtype"))
}

/// The places along `dim` the elements of `tensor` are taken from to come in
/// order: the second of what [`sort`] gives.
pub fn argsort(
    tensor: &Tensor,
    dim: Option<isize>,
    descending: bool,
    stable: bool,
) -> Result<Tensor> {
    let (_, places) = sort(&tensor.detach(), dim, descending, stable)?;
    Ok(places)
}

#[cfg(test)]
mod sort_key_tests {
    use super::*;

    /// One of the three sort kernels, as the three share a signature.
    type Kernel = fn(&[f32], Sorted<'_, f32>, Layout, fn(usize, f32) -> u64);

    /// The wide entry is only reached by an axis longer than `u32::MAX`, which
    /// no test can allocate -- so drive the kernels with it directly and check
    /// it against the narrow one on the same data.
    #[test]
    fn the_wide_entry_sorts_the_same_as_the_narrow_one() {
        let dim_size = 1000usize;
        let input: Vec<f32> = (0..dim_size)
            .map(|i| ((i * 7919) % 1000) as f32 - 500.0)
            .collect();

        let mut narrow_values = vec![0.0f32; dim_size];
        let mut narrow_indices = vec![0i64; dim_size];
        sort_along_dim(
            &input,
            (&mut narrow_values, &mut narrow_indices),
            [1, dim_size, 1],
            |d: usize, v: f32| ((float_key32(v) as u64) << 32) | d as u64,
        );

        let mut wide_values = vec![0.0f32; dim_size];
        let mut wide_indices = vec![0i64; dim_size];
        sort_along_dim(
            &input,
            (&mut wide_values, &mut wide_indices),
            [1, dim_size, 1],
            |d: usize, v: f32| ((float_key32(v) as u128) << 64) | d as u128,
        );

        assert_eq!(narrow_values, wide_values);
        assert_eq!(narrow_indices, wide_indices);
        assert!(narrow_values.windows(2).all(|w| w[0] <= w[1]));
    }

    /// All three kernels sort the same tensor, and the choice between them is
    /// a scheduling decision that must not change the answer. Driving them
    /// directly is the only way to compare them on one shape.
    #[test]
    fn the_three_kernels_agree() {
        let (outer, inner, dim_size) = (3usize, 5usize, 40usize);
        let outer_stride = dim_size * inner;
        let total = outer * outer_stride;
        let input: Vec<f32> = (0..total)
            .map(|i| (((i * 31) % 97) as f32) - 48.0)
            .collect();
        let make = |d: usize, v: f32| ((float_key32(v) as u64) << 32) | d as u64;

        let run = |kernel: Kernel| {
            let mut values = vec![0.0f32; total];
            let mut indices = vec![0i64; total];
            let layout = [outer, dim_size, inner];
            kernel(&input, (&mut values, &mut indices), layout, make);
            (values, indices)
        };

        let by_slice = run(sort_along_dim_par);
        let by_row = run(sort_rows_with_parallel_sort);
        let transposed = run(sort_along_dim_transposed);
        assert_eq!(by_slice, by_row);
        assert_eq!(by_slice, transposed);

        // And the answer is actually sorted along the axis.
        for o in 0..outer {
            for r in 0..inner {
                let base = o * outer_stride + r;
                for d in 1..dim_size {
                    assert!(by_slice.0[base + d * inner] >= by_slice.0[base + (d - 1) * inner]);
                }
            }
        }
    }
}
