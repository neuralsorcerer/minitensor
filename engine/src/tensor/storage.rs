// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

use crate::{
    device::Device,
    error::{MinitensorError, Result},
    memory::global_allocate,
    memory::global_deallocate,
    tensor::dtype::{DataType, TensorElement},
};
use std::cell::UnsafeCell;

/// Above this many bytes a buffer copy, fill or clear is split across the
/// task pool.
///
/// One core moves about 30 GB/s into pages already faulted in, and four move
/// close to four times that, so the question is only where the split's fixed
/// cost is repaid. That cost depends on whether the pool's workers are awake:
/// a few microseconds when a loop ran within the last hundred, and 60-70 when
/// they have parked and have to be woken. Measured both ways, with a 5us and
/// a 300us gap between calls, median of sixty (us):
///
/// ```text
///             awake                       parked
///    MiB   clear 1/4     copy 1/4      clear 1/4     copy 1/4
///      1    18 / 15      60 / 18        19 / 91      66 / 96
///      2    64 / 28     126 / 38        68 / 105    135 / 122
///      4   136 / 55     264 / 74       145 / 126    313 / 190
///      8   280 / 79     550 / 149      286 / 213    621 / 363
///     16   583 / 158   2437 / 356      642 / 319   2397 / 489
/// ```
///
/// At 4 MiB the split wins either way, which is where this sits. It was
/// 32 MiB against a pool whose every entry cost 25us or more; the 16 MiB row
/// above is a copy that took 2.4ms on one core.
const PARALLEL_COPY_THRESHOLD: usize = 4 << 20;

/// Bytes per task in a split copy or clear: big enough that a task is mostly
/// moving memory, and small enough that four threads share even the smallest
/// split evenly.
const PARALLEL_PIECE: usize = 256 << 10;

/// A heap block this crate allocated, freed with the layout it was allocated
/// with.
///
/// This is what [`TensorBuffer::Owned`] holds instead of a `Vec<u8>`, and the
/// difference is the alignment. `GlobalAlloc::dealloc` must be given the same
/// layout as the matching `alloc`, and a `Vec<u8>` frees with alignment 1. A
/// `Vec<f32>` reinterpreted as bytes -- which [`TensorData::from_vec`] does to
/// avoid a copy -- was allocated with alignment 4, so freeing it through a
/// `Vec<u8>` was undefined behavior that only went unnoticed because glibc's
/// `free` takes no layout. Miri reports it on the first backward pass. The
/// mirror case was a zeroed buffer allocated as `Vec<u8>` and then read as
/// `&[f64]`, which was aligned only because the allocator happens to hand out
/// 16-byte blocks. Recording `align` makes both exact: each block is aligned
/// for its dtype because it was *asked* to be, and is freed as it was made.
struct OwnedBytes {
    ptr: std::ptr::NonNull<u8>,
    /// Bytes in use: `numel * size_of::<T>()`.
    len: usize,
    /// Bytes in the allocation, which a `Vec<T>` handed over may have more of
    /// than it uses. Zero means there is no allocation to free.
    capacity: usize,
    align: usize,
}

// SAFETY: an `OwnedBytes` uniquely owns its block, exactly as a `Vec<u8>` does.
unsafe impl Send for OwnedBytes {}
unsafe impl Sync for OwnedBytes {}

impl OwnedBytes {
    /// The alignment each dtype's elements need.
    #[inline(always)]
    fn align_for(dtype: DataType) -> usize {
        match dtype {
            DataType::Float32 => std::mem::align_of::<f32>(),
            DataType::Float64 => std::mem::align_of::<f64>(),
            DataType::Int32 => std::mem::align_of::<i32>(),
            DataType::Int64 => std::mem::align_of::<i64>(),
            DataType::Bool => std::mem::align_of::<bool>(),
        }
    }

    #[inline(always)]
    fn layout(size: usize, align: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(size, align).expect("tensor size overflow")
    }

    /// No allocation, with a pointer aligned for `align` as the typed
    /// accessors require even of an empty slice.
    #[inline(always)]
    fn empty(align: usize) -> Self {
        Self {
            // SAFETY: `align` is a power of two, so not zero.
            ptr: unsafe {
                std::ptr::NonNull::new_unchecked(std::ptr::without_provenance_mut(align))
            },
            len: 0,
            capacity: 0,
            align,
        }
    }

    /// Take over a `Vec<T>`'s allocation without copying it.
    #[inline(always)]
    fn from_vec<T: Copy>(data: Vec<T>) -> Self {
        let mut data = std::mem::ManuallyDrop::new(data);
        let size = std::mem::size_of::<T>();
        Self {
            // SAFETY: a `Vec`'s pointer is never null.
            ptr: unsafe { std::ptr::NonNull::new_unchecked(data.as_mut_ptr().cast::<u8>()) },
            len: data.len() * size,
            capacity: data.capacity() * size,
            align: std::mem::align_of::<T>(),
        }
    }

    /// Allocate `len` bytes, running `init` over them before they are read.
    ///
    /// # Safety
    /// `init` must write every byte it is given.
    #[inline(always)]
    unsafe fn allocate(
        len: usize,
        align: usize,
        zeroed: bool,
        init: impl FnOnce(&mut [std::mem::MaybeUninit<u8>]),
    ) -> Self {
        if len == 0 {
            return Self::empty(align);
        }
        let layout = Self::layout(len, align);
        // SAFETY: `layout` has a non-zero size.
        let raw = unsafe {
            if zeroed {
                std::alloc::alloc_zeroed(layout)
            } else {
                std::alloc::alloc(layout)
            }
        };
        let Some(ptr) = std::ptr::NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout)
        };
        // SAFETY: `ptr` is a fresh block of `len` bytes that nothing else sees.
        init(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().cast(), len) });
        Self {
            ptr,
            len,
            capacity: len,
            align,
        }
    }

    /// `len` zero bytes.
    ///
    /// A fresh block from the system is zero already, and `alloc_zeroed`
    /// leaves it untouched. A block the allocator has cached is not, and
    /// `alloc_zeroed` clears it on the calling thread -- which, for a large
    /// one, is the slower of the two ways to clear it. So a large request
    /// takes a cached block when there is one and clears it across the pool.
    #[inline(always)]
    fn zeroed(len: usize, align: usize) -> Self {
        if len >= PARALLEL_COPY_THRESHOLD
            && let Some(raw) = crate::memory::take_cached(Self::layout(len, align))
            && let Some(ptr) = std::ptr::NonNull::new(raw)
        {
            // SAFETY: a cached block holds `len` bytes for this layout and is
            // now this one's alone.
            let block = unsafe {
                std::slice::from_raw_parts_mut(
                    ptr.as_ptr().cast::<std::mem::MaybeUninit<u8>>(),
                    len,
                )
            };
            crate::parallel::for_each_chunk_mut(block, PARALLEL_PIECE, &|_, piece| {
                piece.fill(std::mem::MaybeUninit::new(0));
            });
            return Self {
                ptr,
                len,
                capacity: len,
                align,
            };
        }
        // SAFETY: the allocation is already all zeros.
        unsafe { Self::allocate(len, align, true, |_| {}) }
    }

    /// A copy of `src`, split across rayon's workers once it is large enough
    /// to be bound by page faults rather than by bandwidth. See
    /// [`PARALLEL_COPY_THRESHOLD`] for where that point is and why it is
    /// there.
    fn copy_of(src: &[u8], align: usize) -> Self {
        // SAFETY: both arms write the whole destination from `src`, which has
        // its length.
        unsafe {
            Self::allocate(src.len(), align, false, |destination| {
                if src.len() < PARALLEL_COPY_THRESHOLD {
                    destination.write_copy_of_slice(src);
                    return;
                }
                crate::parallel::for_each_chunk_mut(
                    destination,
                    PARALLEL_PIECE,
                    &|start, piece| {
                        piece.write_copy_of_slice(&src[start..start + piece.len()]);
                    },
                );
            })
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `len` bytes from `ptr` are owned and initialized; an empty
        // block's pointer is non-null and aligned.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for OwnedBytes {
    fn drop(&mut self) {
        if self.capacity != 0 {
            // SAFETY: the block was allocated -- by us, or by the `Vec` handed
            // to `from_vec` -- with exactly this size and alignment.
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr(), Self::layout(self.capacity, self.align))
            };
        }
    }
}

/// Tensor data storage.
///
/// Sharing is managed exclusively through `Arc<TensorData>`; the struct itself
/// owns its buffer and frees it on drop.
///
/// The buffer lives in an [`UnsafeCell`] because one mutation path is
/// deliberately allowed through a shared reference: in-place parameter
/// updates, which must stay visible through every `Arc` handle to the
/// parameter (see [`DataMut`]). All other access goes through ordinary
/// `&self`/`&mut self` methods.
pub struct TensorData {
    /// Raw data buffer
    buffer: UnsafeCell<TensorBuffer>,
    /// Memory layout information
    layout: MemoryLayout,
}

impl std::fmt::Debug for TensorData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self.buffer_ref() {
            TensorBuffer::Owned(_) => "owned",
            TensorBuffer::Raw { .. } => "raw",
            TensorBuffer::Foreign { .. } => "foreign",
        };
        f.debug_struct("TensorData")
            .field("buffer", &kind)
            .field("layout", &self.layout)
            .finish()
    }
}

/// Buffer storage for tensor data
enum TensorBuffer {
    /// CPU memory this crate allocated (see [`OwnedBytes`]).
    Owned(OwnedBytes),
    /// Raw pointer buffer (for GPU or custom allocators)
    Raw {
        ptr: *mut u8,
        size: usize,
        device: Device,
    },
    /// CPU memory belonging to something outside this crate -- a NumPy array
    /// handed across the Python boundary, in practice.
    ///
    /// The distinction from [`TensorBuffer::Raw`] is who frees it. `Raw` is
    /// ours and goes back to `global_deallocate`; this is not, and is released
    /// by dropping `owner`. Sharing a foreign buffer through `Raw` would hand
    /// a pointer we did not allocate to an allocator that did not allocate it.
    Foreign {
        ptr: *mut u8,
        size: usize,
        /// Keeps the memory alive; dropping it releases the claim.
        /// Type-erased because the engine must not know what owns the buffer
        /// -- for the Python bindings it is a `Py<PyAny>` holding the array.
        ///
        /// Never read, by design: its whole contribution is its `Drop`, so the
        /// dead-code lint is right about the field and wrong about the field
        /// being pointless.
        #[allow(dead_code)]
        owner: Box<dyn std::any::Any + Send + Sync>,
    },
}

impl std::fmt::Debug for TensorBuffer {
    /// Hand-written because [`TensorBuffer::Foreign`] carries a type-erased
    /// owner and `dyn Any` is not `Debug`. Prints what a reader of a tensor
    /// dump wants -- which kind of buffer, and how big -- rather than bytes.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(vec) => f.debug_struct("Owned").field("bytes", &vec.len()).finish(),
            Self::Raw { size, device, .. } => f
                .debug_struct("Raw")
                .field("bytes", size)
                .field("device", device)
                .finish(),
            Self::Foreign { size, .. } => f.debug_struct("Foreign").field("bytes", size).finish(),
        }
    }
}

/// Memory layout specification
#[derive(Debug, Clone)]
pub struct MemoryLayout {
    /// Data type of elements
    pub dtype: DataType,
    /// Number of elements
    pub numel: usize,
    /// Whether the data is contiguous
    pub is_contiguous: bool,
    /// Device where data is stored
    pub device: Device,
}

/// Generates the typed slice accessors for one dtype:
/// - `$shared(&self)`: shared read view, [`TensorData::as_slice`] for it;
/// - `$exclusive(&mut self)`: exclusive write view;
/// - `$unchecked(&self)`: write view through a shared reference, used only by
///   [`DataMut`] for in-place parameter updates (see its safety contract).
///
/// Empty tensors hand out well-aligned dangling pointers so callers can treat
/// every dtype uniformly. All accessors return `None` for dtype mismatches or
/// non-CPU storage.
macro_rules! typed_slice_accessors {
    ($ty:ty, $variant:ident, $shared:ident, $exclusive:ident, $unchecked:ident) => {
        #[inline(always)]
        pub fn $shared(&self) -> Option<&[$ty]> {
            self.as_slice::<$ty>()
        }

        #[inline(always)]
        pub fn $exclusive(&mut self) -> Option<&mut [$ty]> {
            self.as_slice_mut::<$ty>()
        }

        /// # Safety
        /// See [`TensorData::data_ptr_shared`]: the returned slice must not
        /// overlap the lifetime of any other reference to this tensor's
        /// element data, and access must be externally synchronized.
        // `&self -> &mut` is the point of this accessor: it is the
        // UnsafeCell-backed interior-mutability path for in-place parameter
        // updates, with the aliasing contract stated above.
        #[allow(clippy::mut_from_ref)]
        #[inline(always)]
        pub(crate) unsafe fn $unchecked(&self) -> Option<&mut [$ty]> {
            if self.layout.dtype != DataType::$variant || !self.layout.device.is_cpu() {
                return None;
            }
            let ptr = if self.layout.numel == 0 {
                std::ptr::NonNull::<$ty>::dangling().as_ptr()
            } else {
                unsafe { self.data_ptr_shared() as *mut $ty }
            };
            Some(unsafe { std::slice::from_raw_parts_mut(ptr, self.layout.numel) })
        }
    };
}

impl TensorData {
    /// Shared view of the buffer.
    ///
    /// Sound because nothing ever mutates the `TensorBuffer` value itself
    /// (enum tag, `Vec` header, raw-pointer fields) through a shared
    /// reference — the shared-mutation path in [`DataMut`] only writes the
    /// *element bytes* the buffer points to.
    #[inline(always)]
    fn buffer_ref(&self) -> &TensorBuffer {
        unsafe { &*self.buffer.get() }
    }

    /// Pointer to the element bytes with write provenance, obtained through
    /// the `UnsafeCell` from a shared reference.
    ///
    /// # Safety
    /// Callers must guarantee that writes through the returned pointer do not
    /// overlap the lifetime of any other reference to this tensor's element
    /// data, and that access is externally synchronized (in practice: the
    /// Python GIL serializes optimizer steps, and gradient functions only
    /// read their saved operands before the step runs).
    ///
    /// The GIL leaves one window open. NumPy releases it inside the calls a
    /// provider makes (`ops::provider`), and the float64 ufunc path releases it
    /// to split a call across threads, so an operand NumPy is reading can
    /// overlap a shared write from another Python thread -- an optimizer step
    /// running beside a forward pass, as Hogwild-style training does. NumPy
    /// then reads a mix of old and new element values. It never reads freed
    /// memory: its own handle keeps the buffer
    /// alive, and a shared write never reallocates it. No engine kernel is in
    /// that window; they all run with the GIL held.
    #[inline(always)]
    unsafe fn data_ptr_shared(&self) -> *mut u8 {
        // A transient `&mut TensorBuffer` scoped to this expression is the
        // sanctioned way to derive a writable pointer from an `UnsafeCell`.
        match unsafe { &mut *self.buffer.get() } {
            TensorBuffer::Owned(vec) => vec.as_mut_ptr(),
            TensorBuffer::Raw { ptr, .. } => *ptr,
            TensorBuffer::Foreign { ptr, .. } => *ptr,
        }
    }

    #[inline(always)]
    fn validate_from_vec_type<T: 'static>(dtype: DataType) {
        let type_id = std::any::TypeId::of::<T>();
        let matches = match dtype {
            DataType::Float32 => type_id == std::any::TypeId::of::<f32>(),
            DataType::Float64 => type_id == std::any::TypeId::of::<f64>(),
            DataType::Int32 => type_id == std::any::TypeId::of::<i32>(),
            DataType::Int64 => type_id == std::any::TypeId::of::<i64>(),
            DataType::Bool => type_id == std::any::TypeId::of::<bool>(),
        };

        assert!(matches, "dtype/type mismatch in TensorData::from_vec");
    }

    /// A copy of `src`, split across the pool above [`PARALLEL_COPY_THRESHOLD`]
    /// -- the typed form of [`OwnedBytes::copy_of`], for callers that hold a
    /// slice rather than a tensor. Handing 64MB of float32 from NumPy took
    /// 63ms copied on one core and 25 split.
    pub fn copied_slice<T: Copy + Send + Sync>(src: &[T]) -> Vec<T> {
        if std::mem::size_of_val(src) < PARALLEL_COPY_THRESHOLD {
            return src.to_vec();
        }
        let piece = (PARALLEL_PIECE / std::mem::size_of::<T>().max(1)).max(1);
        // SAFETY: the pieces tile the output and each is written whole from
        // the matching piece of `src`, so all of it is initialized.
        unsafe {
            crate::ops::map::build_vec::<T, _>(src.len(), |spare| {
                crate::parallel::for_each_chunk_mut(spare, piece, &|start, destination| {
                    destination.write_copy_of_slice(&src[start..start + destination.len()]);
                });
            })
        }
    }

    /// Allocate a zeroed CPU buffer aligned for `dtype` -- for
    /// [`Self::zeros_on_device`], and for an operation output obtained through
    /// [`Self::uninitialized_on_device`].
    ///
    /// **This buffer is zero-initialized and callers rely on that.** A kernel
    /// that fetches it as `&mut [f32]`/`&mut [i64]`/… (via `as_*_slice_mut`)
    /// and does not write every element would otherwise expose uninitialized
    /// memory: `&mut T` must point to a *valid* `T`, and a float/integer read
    /// from uninitialized memory is not a valid value even though every bit
    /// pattern is representable. The zeroing makes any un-overwritten element a
    /// defined zero rather than undefined behavior, so this must not be
    /// weakened to a genuinely-uninitialized allocation while any such caller
    /// exists (activation, reduction, and several autograd kernels still take
    /// this path).
    ///
    /// The zero-cost alternative — writing each output element exactly once
    /// through `MaybeUninit`, with no `memset` — is implemented in
    /// [`crate::ops::map`] (`build_vec_with` and the `unary_map` /
    /// `binary_map` / `strided_gather` / `broadcast_binary_map` combinators
    /// built on it) and is what the element-wise arithmetic, `where`,
    /// `tril`/`triu`, and gather kernels now use; those no longer allocate
    /// through here at all. Migrating the remaining zero-then-overwrite kernels
    /// onto that path is an incremental follow-up.
    ///
    /// Measured cost of the `memset` this path still pays (interleaved A/B,
    /// release): ~25–35% on the pure element-wise microbenchmark (bound by
    /// output write traffic), within noise on matmul-dominated training steps.
    #[inline(always)]
    fn owned_zeroed(size_bytes: usize, dtype: DataType) -> TensorBuffer {
        TensorBuffer::Owned(OwnedBytes::zeroed(size_bytes, OwnedBytes::align_for(dtype)))
    }

    #[inline(always)]
    fn fill_with_ones(&mut self) {
        match self.layout.dtype {
            DataType::Float32 => {
                if let Some(slice) = self.as_f32_slice_mut() {
                    Self::fill_slice(slice, 1.0);
                }
            }
            DataType::Float64 => {
                if let Some(slice) = self.as_f64_slice_mut() {
                    Self::fill_slice(slice, 1.0);
                }
            }
            DataType::Int32 => {
                if let Some(slice) = self.as_i32_slice_mut() {
                    Self::fill_slice(slice, 1);
                }
            }
            DataType::Int64 => {
                if let Some(slice) = self.as_i64_slice_mut() {
                    Self::fill_slice(slice, 1);
                }
            }
            DataType::Bool => {
                if let Some(slice) = self.as_bool_slice_mut() {
                    Self::fill_slice(slice, true);
                }
            }
        }
    }

    /// Create new tensor data with zeros on CPU
    #[inline(always)]
    pub fn zeros(numel: usize, dtype: DataType) -> Self {
        Self::zeros_on_device(numel, dtype, Device::cpu())
    }

    /// Create new tensor data with ones on CPU
    #[inline(always)]
    pub fn ones(numel: usize, dtype: DataType) -> Self {
        Self::ones_on_device(numel, dtype, Device::cpu())
    }

    /// A buffer of `numel` copies of `value`, written once and across the pool.
    ///
    /// `vec![value; numel]` writes them on one core. Below
    /// [`PARALLEL_COPY_THRESHOLD`] that is the right thing and this matches it
    /// -- the split has a fixed cost. Above it the stores go to four cores,
    /// and so do the page faults of a fresh mapping, which are per-core work:
    /// 40MB of ones cost 25ms on one core and 8 spread over four.
    pub(crate) fn filled_buffer<T: Copy + Send + Sync>(numel: usize, value: T) -> Vec<T> {
        if numel * std::mem::size_of::<T>() < PARALLEL_COPY_THRESHOLD {
            return vec![value; numel];
        }
        // SAFETY: the chunks tile the buffer and every element of each is
        // written, so all `numel` are initialized.
        unsafe {
            crate::ops::map::build_vec::<T, _>(numel, |spare| {
                crate::ops::map::par_out_chunks(spare, crate::ops::map::PAR_CHUNK, &|_, chunk| {
                    chunk.fill(std::mem::MaybeUninit::new(value))
                });
            })
        }
    }

    /// A buffer whose element `index` is `value(index)`, written across the
    /// pool.
    ///
    /// The sequence constructors -- `arange`, `linspace`, `logspace` -- were
    /// each a zeroed allocation followed by a serial loop, written out once per
    /// dtype: fifteen copies of the same shape, all of them writing a fresh
    /// mapping on one core. `arange` of sixteen million int64 took 114ms that
    /// way. Here the dtype conversion is written once and
    /// the fill is the same parallel one the rest of the module uses.
    ///
    /// `value` is called exactly once per element, with the element's index, so
    /// the partition cannot reach the answer.
    pub fn from_index<F>(numel: usize, dtype: DataType, device: Device, value: F) -> Self
    where
        F: Fn(usize) -> f64 + Sync,
    {
        macro_rules! build {
            ($ty:ty, $convert:expr) => {{
                // SAFETY: the chunks tile the buffer and each writes every one
                // of its elements, so all `numel` are initialized.
                let data: Vec<$ty> = unsafe {
                    crate::ops::map::build_vec::<$ty, _>(numel, |spare| {
                        crate::ops::map::par_out_chunks(
                            spare,
                            crate::ops::map::PAR_CHUNK,
                            &|first, chunk| {
                                for (offset, slot) in chunk.iter_mut().enumerate() {
                                    slot.write($convert(value(first + offset)));
                                }
                            },
                        );
                    })
                };
                Self::from_vec(data, dtype, device)
            }};
        }
        match dtype {
            DataType::Float32 => build!(f32, |v: f64| v as f32),
            DataType::Float64 => build!(f64, |v: f64| v),
            DataType::Int32 => build!(i32, |v: f64| v as i32),
            DataType::Int64 => build!(i64, |v: f64| v as i64),
            DataType::Bool => build!(bool, |v: f64| v != 0.0),
        }
    }

    /// [`Self::from_index`] for values that are integers, computed exactly.
    ///
    /// `from_index` produces each value as an f64, which holds every integer
    /// only up to 2^53; an integer range past that needs its values made as
    /// integers, and filled with the same parallel fill.
    pub fn from_index_i64<F>(numel: usize, dtype: DataType, device: Device, value: F) -> Self
    where
        F: Fn(usize) -> i64 + Sync,
    {
        macro_rules! build {
            ($ty:ty, $convert:expr) => {{
                // SAFETY: the chunks tile the buffer and each writes every one
                // of its elements, so all `numel` are initialized.
                let data: Vec<$ty> = unsafe {
                    crate::ops::map::build_vec::<$ty, _>(numel, |spare| {
                        crate::ops::map::par_out_chunks(
                            spare,
                            crate::ops::map::PAR_CHUNK,
                            &|first, chunk| {
                                for (offset, slot) in chunk.iter_mut().enumerate() {
                                    slot.write($convert(value(first + offset)));
                                }
                            },
                        );
                    })
                };
                Self::from_vec(data, dtype, device)
            }};
        }
        match dtype {
            DataType::Float32 => build!(f32, |v: i64| v as f32),
            DataType::Float64 => build!(f64, |v: i64| v as f64),
            DataType::Int32 => build!(i32, |v: i64| v as i32),
            DataType::Int64 => build!(i64, |v: i64| v),
            DataType::Bool => build!(bool, |v: i64| v != 0),
        }
    }

    /// Create new tensor data with ones on specified device
    #[inline(always)]
    pub fn ones_on_device(numel: usize, dtype: DataType, device: Device) -> Self {
        if device.is_cpu() {
            // Build the filled buffer in one pass instead of zeroing and then
            // overwriting it.
            match dtype {
                DataType::Float32 => {
                    Self::from_vec(Self::filled_buffer(numel, 1.0f32), dtype, device)
                }
                DataType::Float64 => {
                    Self::from_vec(Self::filled_buffer(numel, 1.0f64), dtype, device)
                }
                DataType::Int32 => Self::from_vec(Self::filled_buffer(numel, 1i32), dtype, device),
                DataType::Int64 => Self::from_vec(Self::filled_buffer(numel, 1i64), dtype, device),
                DataType::Bool => Self::from_vec(Self::filled_buffer(numel, true), dtype, device),
            }
        } else {
            // For non-CPU devices, fall back to zero initialization
            // and attempt to fill if the allocation falls back to CPU.
            let mut data = Self::zeros_on_device(numel, dtype, device);
            data.fill_with_ones();
            data
        }
    }

    #[inline(always)]
    fn fill_slice<T: Copy + Send + Sync>(slice: &mut [T], value: T) {
        // The same rule as [`Self::filled_buffer`]: stores into pages already
        // faulted in are one core's work below the copy threshold.
        if std::mem::size_of_val(slice) >= PARALLEL_COPY_THRESHOLD {
            crate::ops::map::par_out_chunks(slice, crate::ops::map::PAR_CHUNK, &|_, chunk| {
                chunk.fill(value)
            });
        } else {
            slice.fill(value);
        }
    }

    /// Whether this machine could hold a buffer of `bytes`, asked without
    /// allocating one.
    ///
    /// Two questions, because neither one is enough by itself.
    ///
    /// `try_reserve` asks the allocator exactly the question the real
    /// allocation will ask, and returns instead of aborting. On Linux and on
    /// Windows that is the whole answer: both decline a request past what they
    /// are willing to back, so there is no invented ceiling and no guess at
    /// free memory.
    ///
    /// It is **not** an answer on an allocator that hands out address space
    /// rather than memory. macOS granted a 4 TB reservation in CI and the
    /// process was then killed by the kernel when the buffer was written --
    /// SIGKILL, which is the outcome this whole mechanism exists to prevent,
    /// arriving by a different route. Seventeen cases in
    /// `tests/test_oversized_allocation.py` failed there while passing on
    /// Linux, which is how this was found.
    ///
    /// So the size is also compared against the memory the machine has. That
    /// is a ceiling rather than a measurement, and it is the loosest one that
    /// is still a guard: every caller is about to *fill* the buffer it asks
    /// for, so a buffer past physical memory is a mistake or a swap storm.
    /// [`Self::total_physical_memory`] returns `None` where the platform will
    /// not say, and then only the probe applies.
    ///
    /// Below a gigabyte neither question is asked and ordinary operations pay
    /// nothing.
    pub fn is_allocatable_size(bytes: usize) -> bool {
        // Below this the allocator cannot plausibly refuse, and asking costs a
        // syscall's worth of work on a path that runs constantly.
        const PROBE_ABOVE_BYTES: usize = 1 << 30;
        if bytes <= PROBE_ABOVE_BYTES {
            return true;
        }

        if let Some(total) = Self::total_physical_memory()
            && bytes > total
        {
            return false;
        }

        let mut probe: Vec<u8> = Vec::new();
        let held = probe.try_reserve_exact(bytes).is_ok();
        drop(probe);
        held
    }

    /// Total physical memory, when the platform will say, in bytes.
    ///
    /// `sysconf` rather than `/proc/meminfo` or a `sysctl` subprocess, because
    /// this sits on the path of every large allocation and must not read a
    /// file or spawn a process. It answers on both Linux and macOS.
    /// `MemoryInfo::detect` in `hardware` looks like it would do instead and
    /// does not: it runs a bandwidth benchmark, and it substitutes 8 GB when
    /// detection fails, which as a *ceiling* would be a fabricated refusal.
    ///
    /// `None` on Windows and anywhere else that declines to answer. That is
    /// not a gap: `try_reserve` is already the right answer on Windows, which
    /// commits what it reserves.
    ///
    /// Read once. It cannot change for a running process in any way that
    /// matters here, and a hot path should not pay a syscall to re-learn it.
    fn total_physical_memory() -> Option<usize> {
        static TOTAL: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *TOTAL.get_or_init(|| {
            #[cfg(unix)]
            {
                // SAFETY: `sysconf` reads a static system parameter. It takes
                // an int, has no preconditions, and reports failure by
                // returning -1 rather than by any effect on the caller.
                let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
                let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
                if pages > 0 && page_size > 0 {
                    return (pages as usize).checked_mul(page_size as usize);
                }
                None
            }
            #[cfg(not(unix))]
            {
                None
            }
        })
    }

    /// Refuse a buffer this machine cannot hold, rather than aborting.
    ///
    /// `Vec`'s allocation calls `handle_alloc_error` when the allocator says
    /// no, and that aborts the process: no exception, nothing to catch, the
    /// interpreter simply gone. Most callers of [`Self::zeros_on_device`] are
    /// working from a size the library already validated, which is why it
    /// returns `Self` and stays infallible. The ones that are not are the
    /// operations whose *output* can dwarf their input -- `cat`, `matmul`,
    /// `kron`, `pad` and the rest -- and they have a `Result` to report
    /// through. This is what they ask first, and
    /// [`Self::is_allocatable_size`] is how it is decided.
    pub fn ensure_allocatable(numel: usize, dtype: DataType) -> Result<()> {
        let bytes = numel.checked_mul(dtype.size_bytes()).ok_or_else(|| {
            MinitensorError::invalid_operation(format!(
                "a result of {numel} {dtype:?} elements is larger than this platform can address"
            ))
        })?;

        if !Self::is_allocatable_size(bytes) {
            // `memory_error`, so that the same condition reaches Python as the
            // same exception whichever way it was reached. The constructors go
            // through `reject_unallocatable` and raise `MemoryError`; this
            // used to raise `ValueError` for a refusal with an identical
            // cause, which is a difference a caller would have to learn rather
            // than reason about.
            return Err(MinitensorError::memory_error(format!(
                "a result of {numel} {dtype:?} elements needs {bytes} bytes, which this \
                 machine cannot hold"
            )));
        }
        Ok(())
    }

    /// [`Self::zeros_on_device`], having first asked whether it can be had.
    pub fn try_zeros_on_device(numel: usize, dtype: DataType, device: Device) -> Result<Self> {
        Self::ensure_allocatable(numel, dtype)?;
        Ok(Self::zeros_on_device(numel, dtype, device))
    }

    /// Create new tensor data with zeros on specified device
    #[inline(always)]
    pub fn zeros_on_device(numel: usize, dtype: DataType, device: Device) -> Self {
        let size_bytes = numel
            .checked_mul(dtype.size_bytes())
            .expect("tensor size overflow");

        let buffer = if device.is_cpu() {
            Self::owned_zeroed(size_bytes, dtype)
        } else {
            // Use custom allocator for GPU
            match global_allocate(size_bytes, device) {
                Ok(ptr) => {
                    // Initialize memory to zero
                    unsafe {
                        std::ptr::write_bytes(ptr, 0, size_bytes);
                    }
                    TensorBuffer::Raw {
                        ptr,
                        size: size_bytes,
                        device,
                    }
                }
                Err(_) => {
                    // Fallback to CPU if GPU allocation fails
                    Self::owned_zeroed(size_bytes, dtype)
                }
            }
        };
        let actual_device = match &buffer {
            TensorBuffer::Owned(_) => Device::cpu(),
            TensorBuffer::Raw { device, .. } => *device,
            // Unreachable: each of these constructors builds the buffer it is
            // matching on and none of them builds a `Foreign`, which only
            // `from_foreign` produces.
            TensorBuffer::Foreign { .. } => Device::cpu(),
        };

        Self {
            buffer: UnsafeCell::new(buffer),
            layout: MemoryLayout {
                dtype,
                numel,
                is_contiguous: true,
                device: actual_device,
            },
        }
    }

    /// Create new tensor data for use as an operation output buffer.
    ///
    /// Historically this handed out genuinely uninitialized memory; CPU
    /// buffers are now zero-initialized via `alloc_zeroed` (see
    /// [`Self::owned_zeroed`]), which keeps the fast allocation path
    /// while making accidental reads defined. The name is kept for API
    /// stability; callers should still treat the contents as unspecified.
    #[inline(always)]
    pub fn uninitialized_on_device(numel: usize, dtype: DataType, device: Device) -> Self {
        let size_bytes = numel
            .checked_mul(dtype.size_bytes())
            .expect("tensor size overflow");

        let buffer = if device.is_cpu() {
            Self::owned_zeroed(size_bytes, dtype)
        } else {
            match global_allocate(size_bytes, device) {
                Ok(ptr) => TensorBuffer::Raw {
                    ptr,
                    size: size_bytes,
                    device,
                },
                Err(_) => {
                    // Fallback to CPU allocation if GPU allocation fails
                    Self::owned_zeroed(size_bytes, dtype)
                }
            }
        };
        let actual_device = match &buffer {
            TensorBuffer::Owned(_) => Device::cpu(),
            TensorBuffer::Raw { device, .. } => *device,
            // Unreachable: each of these constructors builds the buffer it is
            // matching on and none of them builds a `Foreign`, which only
            // `from_foreign` produces.
            TensorBuffer::Foreign { .. } => Device::cpu(),
        };

        Self {
            buffer: UnsafeCell::new(buffer),
            layout: MemoryLayout {
                dtype,
                numel,
                is_contiguous: true,
                device: actual_device,
            },
        }
    }

    /// Create tensor data from a vector of typed values.
    ///
    /// On the CPU the `Vec<T>`'s allocation becomes the tensor's buffer as
    /// is, with no copy; [`OwnedBytes`] records `align_of::<T>()` so it is
    /// freed with the layout it was allocated with. Viewing the elements as
    /// bytes is sound for every supported type, `bool` included: its valid
    /// representations (0x00/0x01) are valid `u8`s, and nothing reads bytes
    /// back as `bool` without the dtype saying they came from one.
    #[inline(always)]
    pub fn from_vec<T: Copy + 'static>(data: Vec<T>, dtype: DataType, device: Device) -> Self {
        let numel = data.len();
        let size_bytes = numel
            .checked_mul(std::mem::size_of::<T>())
            .expect("tensor size overflow");
        assert_eq!(
            std::mem::size_of::<T>(),
            dtype.size_bytes(),
            "dtype size mismatch in TensorData::from_vec"
        );
        Self::validate_from_vec_type::<T>(dtype);

        // Convert typed data to bytes
        let buffer = if device.is_cpu() {
            TensorBuffer::Owned(OwnedBytes::from_vec(data))
        } else {
            // For GPU, allocate and copy
            match global_allocate(size_bytes, device) {
                Ok(ptr) => {
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, ptr, size_bytes);
                    }
                    TensorBuffer::Raw {
                        ptr,
                        size: size_bytes,
                        device,
                    }
                }
                // Fall back to the CPU, where the vector already is.
                Err(_) => TensorBuffer::Owned(OwnedBytes::from_vec(data)),
            }
        };
        let actual_device = match &buffer {
            TensorBuffer::Owned(_) => Device::cpu(),
            TensorBuffer::Raw { device, .. } => *device,
            // Unreachable: each of these constructors builds the buffer it is
            // matching on and none of them builds a `Foreign`, which only
            // `from_foreign` produces.
            TensorBuffer::Foreign { .. } => Device::cpu(),
        };

        Self {
            buffer: UnsafeCell::new(buffer),
            layout: MemoryLayout {
                dtype,
                numel,
                is_contiguous: true,
                device: actual_device,
            },
        }
    }

    /// Create tensor data from a vector of f32 values
    #[inline(always)]
    pub fn from_vec_f32(data: Vec<f32>, device: Device) -> Self {
        Self::from_vec(data, DataType::Float32, device)
    }

    /// Create tensor data from a vector of f64 values
    #[inline(always)]
    pub fn from_vec_f64(data: Vec<f64>, device: Device) -> Self {
        Self::from_vec(data, DataType::Float64, device)
    }

    /// Create tensor data from a vector of i32 values
    #[inline(always)]
    pub fn from_vec_i32(data: Vec<i32>, device: Device) -> Self {
        Self::from_vec(data, DataType::Int32, device)
    }

    /// Create tensor data from a vector of i64 values
    #[inline(always)]
    pub fn from_vec_i64(data: Vec<i64>, device: Device) -> Self {
        Self::from_vec(data, DataType::Int64, device)
    }

    /// Create tensor data from a vector of bool values
    #[inline(always)]
    pub fn from_vec_bool(data: Vec<bool>, device: Device) -> Self {
        Self::from_vec(data, DataType::Bool, device)
    }

    /// Wrap CPU memory this crate does not own.
    ///
    /// The zero-copy import path: a NumPy array (or any other host buffer)
    /// becomes tensor storage without its bytes being copied, and `owner` is
    /// whatever must stay alive for `ptr` to stay valid -- for the Python
    /// bindings, the array object. Dropping the returned `TensorData` drops
    /// `owner`, and nothing reaches `global_deallocate`.
    ///
    /// # Safety
    ///
    /// * `ptr` must point to `size` initialised bytes that are readable *and
    ///   writable* -- in-place tensor operations write through it -- and stay
    ///   valid and un-reallocated for as long as `owner` is alive.
    /// * `size` must be exactly `numel * dtype.size_in_bytes()`, and `ptr`
    ///   aligned for `dtype`'s element type.
    /// * Every element must be a valid value of that type for as long as the
    ///   storage lives, which for `Bool` means every byte is 0 or 1.
    /// * The memory must be C-contiguous: the engine's kernels read tensor
    ///   storage in contiguous logical order.
    /// * Nothing else may write to the buffer while an engine operation reads
    ///   or writes it. The GIL covers Python code, not NumPy's own kernels,
    ///   which release it: a second thread running a NumPy operation on the
    ///   shared array during a tensor operation on it is a data race, as it
    ///   is between two NumPy views used that way.
    #[inline(always)]
    pub unsafe fn from_foreign(
        ptr: *mut u8,
        size: usize,
        dtype: DataType,
        numel: usize,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        debug_assert_eq!(
            size,
            numel * dtype.size_in_bytes(),
            "foreign buffer length disagrees with its element count"
        );
        Self {
            buffer: UnsafeCell::new(TensorBuffer::Foreign { ptr, size, owner }),
            layout: MemoryLayout {
                dtype,
                numel,
                is_contiguous: true,
                device: Device::cpu(),
            },
        }
    }

    /// Get the raw buffer as a slice (CPU only)
    #[inline(always)]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self.buffer_ref() {
            TensorBuffer::Owned(vec) => Some(vec.as_slice()),
            TensorBuffer::Raw { ptr, size, device } => {
                if device.is_cpu() {
                    if *size == 0 {
                        Some(&[])
                    } else {
                        Some(unsafe { std::slice::from_raw_parts(*ptr, *size) })
                    }
                } else {
                    None // GPU memory not directly accessible
                }
            }
            // Always CPU by construction; `from_foreign` takes no device.
            TensorBuffer::Foreign { ptr, size, .. } => Some(if *size == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(*ptr, *size) }
            }),
        }
    }

    /// Get the raw buffer as a mutable slice (CPU only)
    #[inline(always)]
    pub fn as_bytes_mut(&mut self) -> Option<&mut [u8]> {
        match self.buffer.get_mut() {
            TensorBuffer::Owned(vec) => Some(vec.as_mut_slice()),
            TensorBuffer::Raw { ptr, size, device } => {
                if device.is_cpu() {
                    if *size == 0 {
                        Some(&mut [])
                    } else {
                        Some(unsafe { std::slice::from_raw_parts_mut(*ptr, *size) })
                    }
                } else {
                    None // GPU memory not directly accessible
                }
            }
            TensorBuffer::Foreign { ptr, size, .. } => Some(if *size == 0 {
                &mut []
            } else {
                unsafe { std::slice::from_raw_parts_mut(*ptr, *size) }
            }),
        }
    }

    /// Get the raw pointer (for GPU operations)
    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        match self.buffer_ref() {
            TensorBuffer::Owned(vec) => vec.as_ptr(),
            TensorBuffer::Raw { ptr, .. } => *ptr,
            TensorBuffer::Foreign { ptr, .. } => *ptr,
        }
    }

    /// Get the mutable raw pointer (for GPU operations)
    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        match self.buffer.get_mut() {
            TensorBuffer::Owned(vec) => vec.as_mut_ptr(),
            TensorBuffer::Raw { ptr, .. } => *ptr,
            TensorBuffer::Foreign { ptr, .. } => *ptr,
        }
    }

    /// Get the memory layout
    #[inline(always)]
    pub fn layout(&self) -> &MemoryLayout {
        &self.layout
    }

    /// Get the data type
    #[inline(always)]
    pub fn dtype(&self) -> DataType {
        self.layout.dtype
    }

    /// Get the number of elements
    #[inline(always)]
    pub fn numel(&self) -> usize {
        self.layout.numel
    }

    /// Get the number of elements (alias for numel)
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.layout.numel
    }

    /// Check if there are no elements
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.layout.numel == 0
    }

    /// Get the size in bytes
    #[inline(always)]
    pub fn size_bytes(&self) -> usize {
        match self.buffer_ref() {
            TensorBuffer::Owned(vec) => vec.len(),
            TensorBuffer::Raw { size, .. } => *size,
            TensorBuffer::Foreign { size, .. } => *size,
        }
    }

    /// Get the device where data is stored
    #[inline(always)]
    pub fn device(&self) -> Device {
        self.layout.device
    }

    /// Whether the memory belongs to something outside this crate, which sees
    /// what is written into it (see [`TensorData::from_foreign`]).
    pub(crate) fn is_foreign(&self) -> bool {
        matches!(self.buffer_ref(), TensorBuffer::Foreign { .. })
    }

    /// Check if the data is contiguous
    #[inline(always)]
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous
    }

    /// Create a copy of the tensor data
    pub fn clone_data(&self) -> Self {
        let align = OwnedBytes::align_for(self.layout.dtype);
        let new_buffer = match self.buffer_ref() {
            TensorBuffer::Owned(bytes) => {
                TensorBuffer::Owned(OwnedBytes::copy_of(bytes.as_slice(), bytes.align))
            }
            TensorBuffer::Raw { ptr, size, device } => {
                if device.is_cpu() {
                    // Raw CPU pointer: copy into a Vec for safety
                    let bytes = unsafe { std::slice::from_raw_parts(*ptr, *size) };
                    TensorBuffer::Owned(OwnedBytes::copy_of(bytes, align))
                } else {
                    // For GPU, allocate new memory and copy
                    match global_allocate(*size, *device) {
                        Ok(new_ptr) => {
                            unsafe {
                                std::ptr::copy_nonoverlapping(*ptr, new_ptr, *size);
                            }
                            TensorBuffer::Raw {
                                ptr: new_ptr,
                                size: *size,
                                device: *device,
                            }
                        }
                        Err(_) => {
                            // Fallback to a zeroed CPU buffer to avoid
                            // failing the clone outright.
                            Self::owned_zeroed(*size, self.layout.dtype)
                        }
                    }
                }
            }
            // A copy of foreign memory is ours, so it becomes an owned buffer
            // and stops depending on whatever lent it to us. This is what
            // `.contiguous()` and `.clone_data()` give a caller who wants a
            // tensor outliving the array it came from.
            TensorBuffer::Foreign { ptr, size, .. } => {
                let bytes = unsafe { std::slice::from_raw_parts(*ptr, *size) };
                TensorBuffer::Owned(OwnedBytes::copy_of(bytes, align))
            }
        };

        Self {
            buffer: UnsafeCell::new(new_buffer),
            layout: self.layout.clone(),
        }
    }

    /// The elements, where they are of type `T` and in the CPU's memory: a
    /// shared read view, empty and well aligned for a tensor of none.
    #[inline(always)]
    pub(crate) fn as_slice<T: TensorElement>(&self) -> Option<&[T]> {
        if self.layout.dtype != T::DTYPE || !self.layout.device.is_cpu() {
            return None;
        }
        let ptr = if self.layout.numel == 0 {
            std::ptr::NonNull::<T>::dangling().as_ptr()
        } else {
            self.as_ptr() as *const T
        };
        debug_assert!(
            ptr.is_aligned(),
            "tensor storage is not aligned for {}; see OwnedBytes on how the buffer is allocated",
            T::DTYPE
        );
        // SAFETY: the buffer holds `numel` initialized elements of the layout's
        // dtype, which is `T`'s, and nothing writes them while they are lent.
        Some(unsafe { std::slice::from_raw_parts(ptr, self.layout.numel) })
    }

    /// [`TensorData::as_slice`], to write.
    #[inline(always)]
    pub(crate) fn as_slice_mut<T: TensorElement>(&mut self) -> Option<&mut [T]> {
        if self.layout.dtype != T::DTYPE || !self.layout.device.is_cpu() {
            return None;
        }
        let ptr = if self.layout.numel == 0 {
            std::ptr::NonNull::<T>::dangling().as_ptr()
        } else {
            self.as_mut_ptr() as *mut T
        };
        debug_assert!(ptr.is_aligned(), "tensor storage is misaligned");
        // SAFETY: as for `as_slice`, and `&mut self` makes the access exclusive.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, self.layout.numel) })
    }

    typed_slice_accessors!(
        f32,
        Float32,
        as_f32_slice,
        as_f32_slice_mut,
        as_f32_slice_mut_unchecked
    );
    typed_slice_accessors!(
        f64,
        Float64,
        as_f64_slice,
        as_f64_slice_mut,
        as_f64_slice_mut_unchecked
    );
    typed_slice_accessors!(
        i32,
        Int32,
        as_i32_slice,
        as_i32_slice_mut,
        as_i32_slice_mut_unchecked
    );
    typed_slice_accessors!(
        i64,
        Int64,
        as_i64_slice,
        as_i64_slice_mut,
        as_i64_slice_mut_unchecked
    );
    typed_slice_accessors!(
        bool,
        Bool,
        as_bool_slice,
        as_bool_slice_mut,
        as_bool_slice_mut_unchecked
    );
}

/// Mutable access to a tensor's storage, produced by `Tensor::data_mut`.
///
/// The `Unique` variant is ordinary exclusive access (storage uniquely owned,
/// possibly after copy-on-write). The `Shared` variant is the one deliberate
/// exception in the crate: in-place updates of leaf parameters whose storage
/// is shared across `Arc` handles, so the update stays visible through every
/// handle. Its safety contract is
/// documented on [`TensorData::data_ptr_shared`] and upheld by the callers:
/// optimizer steps run GIL-serialized, after backward has finished reading
/// saved operands.
pub enum DataMut<'a> {
    Unique(&'a mut TensorData),
    Shared(&'a TensorData),
}

macro_rules! data_mut_accessor {
    ($name:ident, $unchecked:ident, $ty:ty) => {
        /// Consumes the access token and returns a slice borrowing from the
        /// underlying tensor, so `t.data_mut().as_…_slice_mut()` keeps the
        /// slice alive for the caller's borrow of `t`.
        #[inline(always)]
        pub fn $name(self) -> Option<&'a mut [$ty]> {
            match self {
                DataMut::Unique(data) => data.$name(),
                // SAFETY: contract documented on `DataMut` and
                // `TensorData::data_ptr_shared`.
                DataMut::Shared(data) => unsafe { data.$unchecked() },
            }
        }
    };
}

impl<'a> DataMut<'a> {
    data_mut_accessor!(as_f32_slice_mut, as_f32_slice_mut_unchecked, f32);
    data_mut_accessor!(as_f64_slice_mut, as_f64_slice_mut_unchecked, f64);
    data_mut_accessor!(as_i32_slice_mut, as_i32_slice_mut_unchecked, i32);
    data_mut_accessor!(as_i64_slice_mut, as_i64_slice_mut_unchecked, i64);
    data_mut_accessor!(as_bool_slice_mut, as_bool_slice_mut_unchecked, bool);
}

impl Drop for TensorData {
    fn drop(&mut self) {
        // `TensorData` is shared via `Arc`, so `drop` runs exactly once, when
        // the last reference goes away. Owned buffers free themselves; raw
        // device buffers are returned to the allocator here.
        // `Foreign` needs nothing here: dropping the struct drops its `owner`,
        // which is what releases the borrow.
        if let TensorBuffer::Raw { ptr, size, device } = self.buffer.get_mut() {
            // SAFETY: every `Raw` buffer is built from `global_allocate(size,
            // device)` with these values, and this drop is its only free.
            let _ = unsafe { global_deallocate(*ptr, *size, *device) };
        }
    }
}

unsafe impl Send for TensorData {}
unsafe impl Sync for TensorData {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_zeroed_buffer_clears_a_reused_block() {
        use std::alloc::GlobalAlloc;
        // A size no other test asks for, so the cached block is this test's.
        let len = PARALLEL_COPY_THRESHOLD + 3 * 4096 + 64;
        let layout = OwnedBytes::layout(len, 64);
        let allocator = crate::memory::BlockCachingAllocator;
        // SAFETY: a fresh block of `layout`, dirtied and handed to the cache.
        let dirty = unsafe {
            let block = allocator.alloc(layout);
            assert!(!block.is_null());
            block.write_bytes(0xA5, len);
            allocator.dealloc(block, layout);
            block
        };
        let zeroed = OwnedBytes::zeroed(len, 64);
        assert_eq!(
            zeroed.as_ptr(),
            dirty.cast_const(),
            "the cached block was reused"
        );
        assert!(zeroed.as_slice().iter().all(|&byte| byte == 0));

        let copied = OwnedBytes::copy_of(&vec![7u8; len], 64);
        assert!(copied.as_slice().iter().all(|&byte| byte == 7));
    }

    #[test]
    fn test_tensor_data_creation() {
        let data = TensorData::zeros(10, DataType::Float32);
        assert_eq!(data.numel(), 10);
        assert_eq!(data.dtype(), DataType::Float32);
        assert_eq!(data.size_bytes(), 40); // 10 * 4 bytes
        assert!(data.is_contiguous());
    }

    #[test]
    fn test_typed_slices() {
        let mut data = TensorData::zeros(5, DataType::Float32);

        {
            let slice = data.as_f32_slice().unwrap();
            assert_eq!(slice.len(), 5);
            assert_eq!(slice, &[0.0; 5]);
        }

        {
            let slice_mut = data.as_f32_slice_mut().unwrap();
            slice_mut[0] = 1.0;
            slice_mut[1] = 2.0;
        }

        let slice = data.as_f32_slice().unwrap();
        assert_eq!(slice[0], 1.0);
        assert_eq!(slice[1], 2.0);
    }

    #[test]
    fn test_device_specific_data() {
        let cpu_data = TensorData::zeros_on_device(10, DataType::Float32, Device::cpu());
        assert_eq!(cpu_data.device(), Device::cpu());
        assert!(cpu_data.as_f32_slice().is_some());

        // Test GPU data creation (will fallback to CPU if GPU not available)
        let gpu_data = TensorData::zeros_on_device(10, DataType::Float32, Device::cuda(Some(0)));
        assert_eq!(gpu_data.numel(), 10);
        assert_eq!(gpu_data.dtype(), DataType::Float32);
    }

    #[test]
    fn test_arc_sharing() {
        use std::sync::Arc;

        let data = Arc::new(TensorData::zeros(5, DataType::Float32));
        let shared = Arc::clone(&data);
        assert_eq!(Arc::strong_count(&data), 2);
        drop(shared);
        assert_eq!(Arc::strong_count(&data), 1);
        assert_eq!(data.numel(), 5);
    }

    #[test]
    fn test_ones_creation() {
        let data = TensorData::ones(5, DataType::Float32);
        assert_eq!(data.numel(), 5);
        assert_eq!(data.dtype(), DataType::Float32);

        let slice = data.as_f32_slice().unwrap();
        assert_eq!(slice, &[1.0; 5]);
    }

    #[test]
    fn test_ones_different_types() {
        // Test f64
        let data_f64 = TensorData::ones(3, DataType::Float64);
        let slice_f64 = data_f64.as_f64_slice().unwrap();
        assert_eq!(slice_f64, &[1.0; 3]);

        // Test i32
        let data_i32 = TensorData::ones(3, DataType::Int32);
        let slice_i32 = data_i32.as_i32_slice().unwrap();
        assert_eq!(slice_i32, &[1; 3]);

        // Test bool
        let data_bool = TensorData::ones(3, DataType::Bool);
        let slice_bool = data_bool.as_bool_slice().unwrap();
        assert_eq!(slice_bool, &[true; 3]);
    }

    #[test]
    fn test_zeros_different_types() {
        // Test f64
        let data_f64 = TensorData::zeros(2, DataType::Float64);
        assert_eq!(data_f64.as_f64_slice().unwrap(), &[0.0; 2]);

        // Test i32
        let data_i32 = TensorData::zeros(2, DataType::Int32);
        assert_eq!(data_i32.as_i32_slice().unwrap(), &[0; 2]);

        // Test i64
        let data_i64 = TensorData::zeros(2, DataType::Int64);
        assert_eq!(data_i64.as_i64_slice().unwrap(), &[0; 2]);

        // Test bool
        let data_bool = TensorData::zeros(2, DataType::Bool);
        assert_eq!(data_bool.as_bool_slice().unwrap(), &[false; 2]);
    }

    #[test]
    fn test_from_vec_and_bytes_roundtrip() {
        let values = vec![1.0f32, 2.0, 3.0];
        let data = TensorData::from_vec_f32(values.clone(), Device::cpu());
        assert_eq!(data.numel(), 3);
        assert_eq!(data.dtype(), DataType::Float32);
        assert_eq!(data.as_f32_slice().unwrap(), values.as_slice());
        let bytes = data.as_bytes().unwrap();
        assert_eq!(bytes.len(), 3 * 4);
    }

    #[test]
    fn test_from_vec_various_types() {
        let data_i32 = TensorData::from_vec_i32(vec![1, -2, 3], Device::cpu());
        assert_eq!(data_i32.as_i32_slice().unwrap(), &[1, -2, 3]);

        let data_i64 = TensorData::from_vec_i64(vec![1, -2, 3], Device::cpu());
        assert_eq!(data_i64.as_i64_slice().unwrap(), &[1, -2, 3]);

        let data_bool = TensorData::from_vec_bool(vec![true, false, true], Device::cpu());
        assert_eq!(data_bool.as_bool_slice().unwrap(), &[true, false, true]);
    }

    #[test]
    fn test_uninitialized_bool_cpu_is_valid_false_initialized() {
        let data = TensorData::uninitialized_on_device(4, DataType::Bool, Device::cpu());
        assert_eq!(data.as_bool_slice().unwrap(), &[false; 4]);
    }

    #[test]
    #[should_panic(expected = "dtype size mismatch in TensorData::from_vec")]
    fn test_from_vec_dtype_size_mismatch_panics() {
        let _ = TensorData::from_vec(vec![1_i64, 2_i64], DataType::Int32, Device::cpu());
    }

    #[test]
    #[should_panic(expected = "dtype/type mismatch in TensorData::from_vec")]
    fn test_from_vec_dtype_type_mismatch_panics() {
        let _ = TensorData::from_vec(vec![2_u8, 0_u8], DataType::Bool, Device::cpu());
    }

    #[test]
    fn test_storage_is_aligned_for_every_dtype_and_size() {
        // The typed accessors build slices straight out of the buffer, so the
        // pointer must be aligned for the element type. Both construction paths
        // are covered: the zeroed one (allocated at the dtype's alignment) and
        // `from_vec` (the vector's own allocation).
        //
        // Sizes are chosen to straddle allocator size classes; an odd byte
        // count is what would expose a 1-aligned block.
        for numel in [1usize, 3, 7, 15, 17, 33, 65, 129, 1000, 4097] {
            macro_rules! check {
                ($ty:ty, $variant:ident, $accessor:ident, $from:ident) => {{
                    let zeroed = TensorData::zeros(numel, DataType::$variant);
                    let slice = zeroed.$accessor().expect("dtype matches");
                    assert_eq!(
                        slice.as_ptr().align_offset(std::mem::align_of::<$ty>()),
                        0,
                        concat!("zeros() storage misaligned for ", stringify!($ty))
                    );

                    let typed = TensorData::$from(vec![<$ty>::default(); numel], Device::cpu());
                    let slice = typed.$accessor().expect("dtype matches");
                    assert_eq!(
                        slice.as_ptr().align_offset(std::mem::align_of::<$ty>()),
                        0,
                        concat!("from_vec() storage misaligned for ", stringify!($ty))
                    );
                }};
            }

            check!(f32, Float32, as_f32_slice, from_vec_f32);
            check!(f64, Float64, as_f64_slice, from_vec_f64);
            check!(i32, Int32, as_i32_slice, from_vec_i32);
            check!(i64, Int64, as_i64_slice, from_vec_i64);
            check!(bool, Bool, as_bool_slice, from_vec_bool);
        }
    }

    /// The copy splits across workers once it is past
    /// [`PARALLEL_COPY_THRESHOLD`], and the split is where a chunking mistake
    /// would live: a boundary off by one, or a tail chunk left unwritten. The
    /// buffer here is one element past the threshold, so it takes that branch
    /// with a final chunk that does not divide evenly.
    #[test]
    fn test_a_copy_past_the_parallel_threshold_reproduces_every_byte() {
        let numel = PARALLEL_COPY_THRESHOLD / 4 + 1;
        let values: Vec<f32> = (0..numel).map(|i| i as f32).collect();
        let original = TensorData::from_vec_f32(values.clone(), Device::cpu());

        let mut cloned = original.clone_data();

        assert_eq!(cloned.as_f32_slice().unwrap(), values.as_slice());
        cloned.as_f32_slice_mut().unwrap()[numel - 1] = -1.0;
        assert_eq!(
            original.as_f32_slice().unwrap()[numel - 1],
            (numel - 1) as f32
        );
    }

    #[test]
    fn allocatability_is_measured_in_bytes_rather_than_elements() {
        // The same element count, asked for twice: the refusal names eight
        // times as many bytes for `Float64` as for `Bool`. That is the whole
        // reason `Shape::broadcast_with_dtype` takes a dtype -- a count that
        // fits at one byte per element need not fit at eight.
        //
        // 4 TiB, so that both are refused on every machine rather than only on
        // the ones this happens to run on. Whether some *particular* size fits
        // is the host's answer, not the library's, and hosts disagree wildly:
        // Linux declines a 20 GB reservation that a Windows page file grants,
        // and macOS grants 4 TB outright. A test that picks a size near any of
        // those boundaries is testing the runner. What does not vary is that
        // the byte figure follows the dtype, which is what this pins.
        const NUMEL: usize = 1 << 42;
        let narrow = TensorData::ensure_allocatable(NUMEL, DataType::Bool)
            .unwrap_err()
            .to_string();
        let wide = TensorData::ensure_allocatable(NUMEL, DataType::Float64)
            .unwrap_err()
            .to_string();

        assert!(
            narrow.contains(&format!("needs {NUMEL} bytes")),
            "bool refusal did not name one byte per element: {narrow}"
        );
        assert!(
            wide.contains(&format!("needs {} bytes", NUMEL * 8)),
            "float64 refusal did not name eight bytes per element: {wide}"
        );
    }

    #[test]
    fn physical_memory_is_either_unknown_or_plausible() {
        // A ceiling built from a wrong number is worse than no ceiling: too
        // small and it refuses work that would have run, too large and it is
        // not a guard. `None` is a legitimate answer and means the probe alone
        // applies, so what must not happen is a figure that is neither.
        match TensorData::total_physical_memory() {
            None => {}
            Some(total) => {
                assert!(
                    (64 << 20..=1 << 50).contains(&total),
                    "reported {total} bytes of physical memory, which is not a machine"
                );
            }
        }
    }

    #[test]
    fn test_clone_data_independence() {
        let original = TensorData::ones(3, DataType::Float32);
        let mut cloned = original.clone_data();

        // modify the clone and ensure original remains unchanged
        {
            let slice = cloned.as_f32_slice_mut().unwrap();
            slice[0] = 5.0;
        }

        assert_eq!(original.as_f32_slice().unwrap(), &[1.0; 3]);
        assert_eq!(cloned.as_f32_slice().unwrap()[0], 5.0);
    }
}
