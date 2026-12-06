# Performance Benchmarks

This guide explains how to measure MiniTensor performance, compare it with other
frameworks, and avoid common benchmarking mistakes.

## Benchmark commands

Run the benchmark suite, which covers the operations a training step is
actually made of:

```bash
python examples/benchmark_suite.py
python examples/benchmark_suite.py --json before.json   # then again, after a change
python examples/benchmark_suite.py --compare before.json after.json
```

Or the framework comparison, which times one matmul against PyTorch and
TensorFlow when they are installed:

```bash
python examples/performance_benchmark.py
```

You can also use the Makefile target:

```bash
make benchmark
```

`performance_benchmark.py` skips any comparison framework it cannot import
rather than failing. Note that it skips the MiniTensor half the same way, so
a run that prints only "Skipping" lines is reporting an import problem, not a
result. `benchmark_suite.py` adds the repository root to `sys.path` itself, so
it works when run by path from a source checkout.

## Conversion to and from NumPy

NumPy is already a hard dependency of the extension, and the conversion paths
lean on it rather than reimplementing what it does in C:

- Building a tensor from a Python list or tuple goes through `numpy.asarray`,
  both to infer the dtype and to read the values. Walking the object graph in
  Rust instead cost about 880ns per element against NumPy's ~16ns. Anything
  NumPy cannot type -- ragged nesting, object arrays, strings -- falls back to
  the element-wise walk so its error messages are unchanged.
- `.numpy()` copies the buffer directly when the tensor is contiguous, which it
  almost always is, instead of walking a multi-dimensional index.

Measured on 20k-element sequences and a 100k-element float32 tensor:

| path | before | after |
| --- | --- | --- |
| `as_tensor(flat list)` | 17.6 ms | 0.86 ms |
| `as_tensor(nested list)` | 17.4 ms | 0.92 ms |
| `Tensor(list)` | 17.6 ms | 0.42 ms |
| `.numpy()` | 232 us | 9.5 us |

`.numpy()` is now within noise of a plain `ndarray.copy()` (9.4us), which is
the floor for a copy of that size.

The floor for *not* copying is lower still. `numpy.asarray(tensor)` goes
through the buffer protocol and hands back an array pointing at the tensor's
own buffer, so it costs an array header whatever the size: 9us on a 64MB
tensor against 15ms for `.numpy()`. The array is read-only, because several
tensors can share one buffer and a write into it would change all of them; the
copying spellings stay writeable. See the API reference for the full contract.

Note the dtype rules for sequences remain this library's own, even though
`numpy.asarray` does the reading: a list of Python floats infers `float32`, the
configured default.

## Where the time goes

Measured against NumPy on a 4-core x86-64 container, float32, release build.
Ratios below 1 mean MiniTensor is faster. They are ratios against a moving
target: NumPy's elementwise and transcendental kernels have gained SIMD
implementations over recent releases, so the same MiniTensor build measures
differently against a different NumPy. Re-measure before drawing a conclusion
from any single figure, and prefer the 1M column — at 4K and 64K the per-call
costs below are large enough that run-to-run variance on a shared machine can
swamp the difference being measured.

| op | 4K | 64K | 1M |
| --- | --- | --- | --- |
| `add` / `mul` | 0.85x | 0.62x | 0.81x |
| `relu` | 0.35x | 0.42x | 0.41x |
| `abs`, `sqrt` | 0.86x | 0.99x | 0.51x |
| `sum` | 0.30x | 0.62x | 0.19x |
| `exp` | 1.41x | 0.80x | 0.51x |
| `tanh` | 2.56x | 1.45x | 0.94x |
| `sigmoid` | 0.80x | 0.46x | 0.20x |
| `log` | 2.07x | 0.98x | 0.67x |
| `sin` | 2.09x | 0.91x | 0.61x |

The float32 transcendentals used to be the outlier -- `tanh` was 12-19x slower
than NumPy, because this library called the scalar libm routine per element
while NumPy ships hand-written SIMD kernels. They now have their own block
kernels (`engine/src/ops/simd/transcendental.rs`), compiled once per instruction
set and selected at run time, so at a megabyte and up they are at or ahead of
NumPy.

What remains is a per-call overhead of a few microseconds, which is why the 4K
column is worse than the 1M column for every transcendental and better for
none. At 4096 elements the work is a few microseconds either way, so the
crossing into the Python binding and the output allocation dominate; by 1M they
are noise. Read the 4K column as the cost of calling an op, not the cost of the
op.

The table is float32. In float64 the engine has no wider type to compute in
and round from. Its exponentials, logarithms, hyperbolic functions and their
inverses, `sin`, `cos`, `tan`, `erf`, `erfc`, and the activations made of
them -- `sigmoid`, `logsigmoid`, `silu`, `softplus`, `mish`, `elu`, `selu`,
`tanhshrink` and both forms of GELU -- carry each value as a pair of floats
and round it once, to the float nearest the exact value; the rest of its
transcendentals are scalar calls, `cbrt`, the inverse circular functions,
`atan2` and `pow` the more accurate for staying with the engine. Above 512
elements the exact `remainder` and `fmod` go to NumPy's vectorized ufuncs on
views of the engine's buffers, split across the engine's thread count.
`minitensor._core.dispatch.delegated_ufuncs()` lists them, and
`benchmarks/README.md` has the measurements.

Where a mid-size operation goes parallel is also measured rather than assumed.
Waking the thread pool from Python averaged tens of microseconds on the
container these numbers come from, so folds, reductions and copies stay on
the calling thread below 2 MiB of input and the equal-shape arithmetic below
262,144 elements. None of those cutoffs changes an answer: the work is split
into the same pieces either way.

The pool is the engine's own rather than rayon's global one. It takes its size
from `RAYON_NUM_THREADS` when that is set, and a forked child -- which is what
`multiprocessing` starts by default on Linux before Python 3.14 -- builds a
fresh pool the first time it needs one. A fork copies only the thread that
called it, and on the global pool the child's first large operation waited
forever on workers the fork had not copied.

A loop that another thread's loop finds the task pool busy for runs on
rayon instead, and a loop started inside a task runs on the task's own
thread wherever the enclosing loop runs. On rayon such a loop was a
parallel iterator of its own, and a thread waiting for a part of it that
another had taken ran other tasks of the enclosing loop in the meantime --
one of which, in the float32 convolution's weight gradient, waited on the
value the waiting task was computing, and the operation never returned.

That pool shares the cores with the BLAS NumPy loads, which the dense
products go to, and after each product OpenBLAS keeps its threads
busy-waiting for the next one -- by default for 2^28 cycles, about 130ms,
without yielding. The engine's operations between two products then had
their workers waiting for a scheduler tick behind those threads: an MLP
training step averaged 1.72ms, with a 99th percentile of 13-21ms, against a
median of 1.2ms. Importing minitensor sets `OPENBLAS_THREAD_TIMEOUT=22`
unless it is already set, a 2ms wait, and the same step averages 1.33ms with
a 99th percentile of 3.4ms. OpenBLAS reads the variable once, as it loads, so
this only takes effect when minitensor is imported before NumPy; a script
that imports NumPy first gets the same by setting the variable in its
environment. A shorter wait was faster still for training, but NumPy's own
products a millisecond apart then had to wake the threads each time, which
this one does not. Re-taken on the task pool: a wait of 2^18 cycles cut an
Adam step over a million parameters, run straight after a product, from
1.65ms to 0.75, and put 250-700us on every one of NumPy's own products
half a millisecond apart -- a 256x256 float32 product went from 181us to
431. The 2ms wait stays.

The import order matters much less since the flat loops moved to the task
pool, whose calling thread takes tasks itself rather than waiting on workers
the spinning threads hold off. A three-layer MLP step (128x512 in, 1024
wide, Adam) with NumPy imported first and the default 130ms spin averaged
18.5-20.1ms on rayon, against 10.4-10.7 the other way round; on the task
pool it averages 9.7-10.9 either way, and its 99th percentile fell from
40-42ms to 17-22.

Accuracy did not pay for the speed. `tanh`, `exp`, `exp2`, `expm1`, `sinh`,
`cosh`, `log`, `log2`, `log10`, `log1p`, `asinh`, `acosh`, `atanh`,
`sigmoid`, `silu`, `mish`, `softplus`, `logsigmoid`, `erf`, `erfc` and both
forms of GELU are each the float32 nearest the exact value on **all 2^32
float32 inputs**, on every dispatch path, checked exhaustively: each computes
in float64 and narrows once, and a lane whose float64 lies too near a float32
halfway point for the narrowing to be sure of its side is taken again from
the exact value. `sin`, `cos`, `tan` and `cbrt` are bit-identical to the
float64 routine narrowed once on all of them. The tests are `#[ignore]`d
because a sweep takes minutes:

```bash
cargo test --release -p engine -- --ignored --nocapture transcendental
```

`sort` deserves a note because it is easy to mis-measure: `mt.sort` always
returns values *and* indices, so the comparable NumPy operation is `argsort`
plus a gather, not `np.sort`. Against that it is roughly at parity — 1.1x to
1.4x at 1M depending on the machine and the NumPy build. Against `np.sort`
alone it looks several times slower again (9x here, 25x on an older NumPy), but
that is comparing different work, and the gap moves with whatever SIMD sort the
installed NumPy ships rather than with anything in this library.

## Where a dense product is computed

A single large `float32` product does not run on this library's own kernel.
It is carried as the float64 product of its operands widened, each entry
rounded from that to the float32 nearest its exact dot, and that float64
product runs on the BLAS that `numpy` already brought -- OpenBLAS on the
wheels -- on the buffers the engine allocated, with nothing copied on the
way in or out but the widened operands. Every install has `numpy` in it, every install of `numpy` has a
tuned BLAS in it, and that BLAS is per-architecture assembly selected at load
time from a table of implementations. A portable Rust kernel does not close
that gap.

Measured against NumPy on a 4-core x86-64 container, threads pinned to 4,
release build. Ratios above 1 mean MiniTensor is slower:

| product | dtype | own kernel | delegated |
| --- | --- | --- | --- |
| 256x256 @ 256x256 | float32 | 3.42x | 1.36x |
| 512x512 @ 512x512 | float32 | 2.20x | 1.34x |
| 1024x1024 @ 1024x1024 | float32 | 1.86x | 1.15x |
| 2048x2048 @ 2048x2048 | float32 | 1.75x | 1.12x |
| 512x2048 @ 2048x512 | float32 | 2.05x | 1.06x |
| 1024x1024 @ 1024x1024 | float64 | 1.80x | 1.13x |
| 2048x2048 @ 2048x2048 | float64 | 1.85x | 1.09x |

The float32 rows were measured before a float32 product was rounded once.
Each now costs the float64 product and a pass either side of it -- widening
the operands and taking their rows' and columns' norms, and narrowing each
entry against its bound -- three and a half times the float32 product on a
large matrix, and four to five times on a small one or a stack of them; the
float32 figures for `nn.Linear` below are from before as well.

The float64 rows are of a plain float64 product, which is what a `float32`
product is still carried in. A `float64` product of the library's own is no
longer one: each of its entries is the float64 nearest its exact dot, which
no single product in float64 gives. Its operands are cut in two, so that the
product of their first pieces is exact and the two products that remain are
small enough to bound; the three are taken on the engine's kernel a
cache-sized band of the output at a time, in runs of 64 terms added into a
pair of float64s without error, and the entries the bound leaves open are
taken as their exact dots. It stays on the engine's kernel because the bands
already fill the pool: a band is 128 rows at most, and where the bands are
fewer than the threads each is shared out between them by its columns, so
that the kernel lays each part of the right operand's pieces out once.
Against the plain product it replaced -- NumPy's BLAS above the delegation
threshold, the engine's kernel below it -- on one 4-core container:

| product | plain | rounded once | ratio |
| --- | --- | --- | --- |
| 16x16 @ 16x16 | 0.6us | 3.6us | 6.0x |
| 64x64 @ 64x64 | 8.7us | 54.9us | 6.3x |
| 256x256 @ 256x256 | 0.20ms | 1.13ms | 5.7x |
| 512x512 @ 512x512 | 1.26ms | 6.06ms | 4.8x |
| 1024x1024 @ 1024x1024 | 7.31ms | 41.0ms | 5.6x |
| 512x2048 @ 2048x512 | 4.44ms | 23.6ms | 5.3x |
| 2048x64 @ 64x2048 | 3.37ms | 12.7ms | 3.8x |
| 64x4096 @ 4096x64 | 0.28ms | 2.29ms | 8.3x |
| 64x576 @ 576x1820 | 0.66ms | 5.87ms | 8.9x |
| 32x576 @ 576x1820 | 0.40ms | 3.93ms | 9.9x |
| 8x576 @ 576x1820 | 0.24ms | 1.16ms | 4.8x |
| 4x27 @ 27x16384 | 0.30ms | 0.32ms | 1.1x |
| 64 x (16x16 @ 16x16) | 19us | 79us | 4.2x |
| 8 x (128x128 @ 128x128) | 0.39ms | 1.18ms | 3.0x |
| `dense_layer`, 256 x 768 x 768 with a bias | 1.42ms | 7.10ms | 5.0x |
| a 256x256 matrix by its inverse | 0.21ms | 8.31ms | 40x |
| a 512x512 matrix by its inverse | 1.26ms | 58.6ms | 47x |

Three kernel products make the floor three; the cutting, the pair and the
bound take it to five or six, and an output of a few dozen rows over a long
dot, whose operands are large beside it and are laid out by the kernel for
few rows' work, to eight or ten. A product of at most twelve rows by a right
operand stored row by row is not cut: each of its rows is taken against
every column at once, each entry carried as `dot` carries one, which costs
less than the cutting until there are more rows to share it. The last two
rows are the far end: a product that cancels throughout leaves every entry
open, and each is then its exact dot -- carried in two float64s, in three
where two do not settle it, and summed exactly where three do not. The plain
product's answers there were not near: the entries that should be nothing
came out a fifth of themselves off at the median.

A product with a single row or column -- a matrix times a vector, or a vector
times a matrix -- is not handed over. Each of its entries is a dot product,
which the library rounds once from the exact sum of its products, as `dot`
does; a BLAS `gemv` accumulates in the operands' own precision and does not.
The library's own path for that shape reads the matrix once, as a `gemv`
does, rather than through the blocked kernel, which is worst at it, and runs
the rows, or blocks of the columns, across the pool.

`nn.Linear` goes the same way. Its weight is stored `[out, in]` for a product
that wants `[in, out]`, and it is handed over that way rather than transposed
into a copy first, so the saving the fused forward exists for is kept:

| `rows x in x out` | dtype | own kernel | delegated |
| --- | --- | --- | --- |
| 8 x 256 x 256 | float32 | 136us | 52us |
| 64 x 512 x 512 | float32 | 618us | 350us |
| 16 x 1024 x 1024 | float32 | 888us | 493us |
| 256 x 768 x 768 | float32 | 2259us | 1808us |
| 32 x 4096 x 4096 | float32 | 13241us | 10676us |

Its backward is two more products -- `grad_output @ weight` and
`grad_output^T @ input`, the second handing `grad_output` over transposed
where it lies -- so a forward and backward together go 1667us to 837us at
64x512x512 and 3469us to 2098us at 16x1024x1024.

### What stays on the engine's own kernel

Handing the product over costs three array headers and a call, a little over a
microsecond, and for a whole class of shapes a BLAS has nothing to offer
anyway. Those go to the engine's kernel, which is measurably the right answer
for them:

- **Anything under ~1.3e5 multiply-accumulates.** A 48x48x48 product finishes
  inside the call overhead. Below that the engine's kernel wins outright.
- **A contraction shorter than 32.** Such a product is bound by writing its
  answer rather than by computing it, and there NumPy's `matmul` measured
  1.4-2.9x *slower*: `256x16 @ 16x256` is 44us on the engine's kernel and 83us
  delegated, and the outer product `512x1 @ 1x512` is 148us against 721us.
- **Nothing, as of the batched request.** Batched products used to be on this
  list, on the reasoning that several matrices already fill the thread pool
  with one whole product per worker. Re-measured on a 4-core container that is
  not what happens: without delegation a batch runs at 0.49-0.77x of NumPy,
  not the 0.95-1.5x the reasoning predicted. They are now offered as one
  request -- the whole stack, before the batch axis is split -- which is
  1.2-1.7x faster and brings them to 0.82-0.89x. Offering them one matrix at a
  time would not have worked: at a batch of 256 the per-matrix crossing costs
  more than the whole product.
- **Integers.** Neither library sends an integer product to a BLAS.
- **Anything running inside the engine's own thread pool.** A worker that
  stopped to take the interpreter lock would be waiting on the thread that
  holds it and is waiting on the worker.
- **A build with `--features blas`.** That build linked a BLAS into the engine
  deliberately, and calls it directly.
- **Convolution.** It is im2col plus one large dense product, so the product
  looks like it belongs here. Measured across eight shapes, delegating it gives
  a geometric mean of 0.94x -- a loss. A conv GEMM is not an isolated product:
  the forward lowers and multiplies one cache-sized block at a time and the
  lowering already fills the thread pool, so handing each block to OpenBLAS
  puts a second pool on the same cores and pays a crossing per block. And a
  convolution whose groups have few output channels -- depthwise, or a first
  layer over an image's few channels -- is not lowered at all. The lowering
  only pays when the multiply shares it across many output channels; with one,
  each group was a GEMM with a single row, and a 3x3 depthwise layer over
  `[16, 32, 56, 56]` took 55.9ms forward and backward. It, and both of its
  gradients, now go straight from the input, in 4.8ms. Those figures are of a
  convolution accumulated in float32. A float32 convolution now gives each
  entry of its output and of its gradients as the float32 nearest its exact
  value, which takes the sums in float64 and each entry against a bound: two
  to four times the float32 arithmetic on either path.

  A float64 convolution is rounded once too, and has no wider float to take
  its sums in: its output and its input's gradient are float64 matrix
  products rounded once, of the kernel by the lowered columns, and its
  weight's gradient is a product too long to hold at once, carried from one
  block of positions to the next. All three go through the lowered columns,
  whatever the group's size -- a group of at most twelve output channels a
  row of the product at a time. Against the float64 convolution accumulated
  in float64 that it replaced, forward and then forward and backward, on the
  same container:

  | convolution, float64 | forward | rounded once | | step | rounded once | |
  | --- | --- | --- | --- | --- | --- | --- |
  | 64 -> 64, 3x3, over `[16, 64, 32, 32]` | 12.0ms | 64.6ms | 5.4x | 37.8ms | 186ms | 4.9x |
  | 128 -> 128, 3x3, over `[8, 128, 28, 28]` | 13.2ms | 66.8ms | 5.0x | 67.5ms | 192ms | 2.8x |
  | 256 -> 256, 3x3, over `[8, 256, 16, 16]` | 15.3ms | 70.0ms | 4.6x | 54.5ms | 203ms | 3.7x |
  | 512 -> 512, 3x3, over `[16, 512, 8, 8]` | 28.0ms | 123ms | 4.4x | 120ms | 399ms | 3.3x |
  | 512 -> 512, 3x3, over `[4, 512, 4, 4]` | 2.3ms | 11.1ms | 4.9x | 14.6ms | 36.3ms | 2.5x |
  | 64 -> 64, 3x3, stride 2, over `[16, 64, 32, 32]` | 3.5ms | 16.6ms | 4.7x | 12.5ms | 58.3ms | 4.7x |
  | 256 -> 64, 1x1, over `[16, 256, 14, 14]` | 1.8ms | 5.9ms | 3.2x | 6.1ms | 17.9ms | 2.9x |
  | 3 -> 32, 7x7, stride 2, over `[4, 3, 112, 112]` | 2.6ms | 11.5ms | 4.5x | 7.6ms | 49.0ms | 6.4x |
  | 3 -> 8, 3x3, over `[16, 3, 32, 32]` | 0.27ms | 1.54ms | 5.7x | 0.98ms | 5.05ms | 5.2x |
  | 64 -> 4, 3x3, over `[16, 64, 32, 32]` | 2.9ms | 15.4ms | 5.3x | 8.9ms | 39.3ms | 4.4x |
  | 32 -> 32, 3x3, 8 groups, over `[16, 32, 32, 32]` | 1.3ms | 5.0ms | 3.8x | 4.5ms | 14.3ms | 3.2x |
  | depthwise 3x3, 32 channels, over `[16, 32, 56, 56]` | 1.8ms | 8.1ms | 4.5x | 44.2ms | 41.9ms | 0.9x |

  The plain input gradient added each tap's plane back onto the grid in
  float64, which a depthwise layer spent most of its step on; taken as
  products of the taps that reach each class of positions it has no such
  pass, and that row comes out even.

The boundary is reachable from Python, and is meant for measuring rather than
tuning: `minitensor._core.dispatch.gemm_thresholds()` reports it and
`set_gemm_thresholds(min_flops, min_k)` moves it. Setting both out of reach is
how the same benchmark measures the engine's own kernels on one build --
`python benchmarks/dispatch_bench.py --native` does exactly that, and
`benchmarks/README.md` carries the tables it produced.

Where a product is computed is a performance decision that depends on its shape
and dtype, and it may change. The answer does not: a float32 product's entries
are rounded once from whichever float64 product carried them, and a float64
product's from its own pieces, so each is the float nearest its exact dot on
either path, to the bit. The float64 product underneath a float32 one is not
the same bit for bit on the two paths, and neither is a BLAS's with itself
across shapes -- it dispatches on all three extents and on how each operand is
stored, so reordering the accumulation of `k` is normal -- which is why the
entries are rounded from it rather than read off it.

## Choosing a GEMM backend

Under `--features blas`, matrix multiplication routes to an installed OpenBLAS
inside the engine instead of to `numpy`'s. Without it the engine's own kernel
is `matrixmultiply` -- pure Rust, no system library -- and it is what runs for
everything the section above lists. Which is faster depends on the machine and
the size, so measure rather than assume. On the machine these docs were last
measured on (x86-64, OpenBLAS 0.3 from `libopenblas-dev`), square float32
matmul came out:

| size | matrixmultiply, older | matrixmultiply, now | OpenBLAS, older |
| --- | --- | --- | --- |
| 128 | 49 GFLOP/s | 69 GFLOP/s | 55 GFLOP/s |
| 256 | 101 GFLOP/s | 211 GFLOP/s | 156 GFLOP/s |
| 512 | 150 GFLOP/s | 265 GFLOP/s | 226 GFLOP/s |
| 1024 | 189 GFLOP/s | 365 GFLOP/s | 287 GFLOP/s |

The middle column is current; the outer two are from when this section was
first measured. `matrixmultiply` is no longer built with its own `threading`
feature -- a single product is now divided across rayon by `gemm_f32` itself,
along whichever output axis is longer -- and that moved the pure-Rust path past
the OpenBLAS figures previously recorded here.

Those OpenBLAS numbers were not re-measured, so the honest reading is that the
comparison needs redoing on your machine rather than that one backend now wins.
Run both and see:

```bash
cargo run --release --example gemm_benchmark
cargo run --release --features blas --example gemm_benchmark
```

## Recommended benchmark setup

For stable measurements:

1. Build an optimized extension before timing native operations:

   ```bash
   maturin develop --release
   ```

2. Close unrelated CPU- and GPU-heavy processes.
3. Run each benchmark more than once and compare medians, not a single run.
4. Keep input sizes, dtypes, devices, and warmup behavior identical across
   frameworks.
5. Record hardware, operating system, Python version, Rust version, MiniTensor
   version, and backend feature flags with each result.

## Interpreting results

Performance numbers are only meaningful when the workload matches your use case.
Small tensors can be dominated by Python call overhead and allocation costs,
while large tensors are more likely to show the Rust engine, SIMD, memory layout,
and backend behavior.

When comparing with another library, verify that both implementations use the
same:

- dtype and shape;
- device/backend;
- operation semantics;
- thread count or backend scheduling policy;
- warmup and synchronization points;
- data-transfer policy between host and accelerator memory.

## Wrap inference in `no_grad()`

Any operation on a tensor that requires gradients records a node in the
autograd graph, and each node lives as long as the result it led to can still
be backpropagated. A loop that discards every prediction therefore stays flat,
but it still pays to build every node, and a loop that keeps its predictions
keeps every activation behind each of them:

```python
import minitensor as mt

model = mt.nn.Sequential(
    [mt.nn.DenseLayer(4, 8), mt.nn.ReLU(), mt.nn.DenseLayer(8, 2)]
)
validation_data = [mt.Tensor([[0.1, 0.2, 0.3, 0.4]]) for _ in range(3)]

# Records a graph for every batch; each goes with its prediction.
for batch in validation_data:
    predictions = model(batch)

# Holds every batch's graph, saved activations included, while the list lives.
all_predictions = [model(batch) for batch in validation_data]

# Records nothing.
with mt.no_grad():
    all_predictions = [model(batch) for batch in validation_data]
```

`autograd_graph_size()` reports how many nodes are still reachable:

```python
import minitensor as mt

nodes, gradients = mt.autograd_graph_size()
```

A count that rises across iterations of a loop means results are being kept
along with the histories that produced them; one that returns to the same value
each iteration is not a leak.

`model.eval()` does **not** imply this. It switches dropout and batch norm to
inference behaviour and nothing else, so use both together:

```python
import minitensor as mt

model = mt.nn.Sequential([mt.nn.DenseLayer(4, 2), mt.nn.Dropout(0.5)])
batch = mt.Tensor([[0.1, 0.2, 0.3, 0.4]])

model.eval()
with mt.no_grad():
    predictions = model(batch)
```

Use `no_grad()` for validation loops, metric computation, and any inference
path. If you need gradients again inside such a block, `enable_grad()` re-enables
recording locally.

## Optimization checklist

- Wrap inference and validation loops in `no_grad()`.
- Prefer vectorized tensor operations over Python loops.
- Keep tensors contiguous before expensive operations when possible.
- Reuse tensors and avoid unnecessary conversions to and from NumPy.
- Use GPU backends for workloads large enough to amortize transfer and launch
  overhead.
- Batch many small operations into fewer larger operations when practical.
- Run release builds for performance measurements; debug builds are for
  correctness debugging, not speed.

## Profiling pointers

Start with the highest-level benchmark that reproduces the slowdown. Then narrow
it down to a specific operation, input shape, dtype, and backend. For Rust-side
work, combine targeted Rust tests or examples with standard profilers available
on your platform. For Python-side work, compare the cost of tensor creation,
operation execution, NumPy conversion, and training-loop overhead separately.

## Related files

- [`examples/benchmark_suite.py`](../examples/benchmark_suite.py) — benchmarks
  for the paths a training step spends its time in, with `--json` and
  `--compare` for diffing two builds. Its module docstring covers the
  measurement pitfalls specific to this workload.
- [`examples/performance_benchmark.py`](../examples/performance_benchmark.py) —
  bundled matrix-multiplication benchmark against PyTorch and TensorFlow.
- [`Makefile`](../Makefile) — project convenience targets.
- [Development guide](development.md) — validation and contributor workflow.
