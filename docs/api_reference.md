# MiniTensor API Reference

This document consolidates the public MiniTensor surface area available through
`minitensor` and its submodules, using the Python bindings and the Rust engine
as the source of truth. It is intentionally exhaustive and meant to complement
existing guides such as `custom_operations.md`, `plugin_system.md`, and
`performance.md`.

## 0) Behaviour worth knowing first

A few rules here are easy to assume the other way round. Each is explained in
full where the function is documented; this table is the index, because meeting
them one at a time at runtime is how they cost you an afternoon. The ones that
fail loudly are the cheap ones — it is the two silent rows that matter.

| | Behaviour | Detail |
| --- | --- | --- |
| `zeros_like` and the other `*_like` forms | Inherit the source's `requires_grad`, so `zeros_like(parameter)` is trainable | [§2](#2-tensor-creation-api) — **silent**; pass `requires_grad=False` to opt out |
| A tie in `amax` / `amin` / `nanmedian` | The gradient is divided evenly among the tied elements; `max(dim)`, which reports an index, sends it all to that index | [§4](#4-tensor-instance-methods) — **silent** |
| `kl_div(input, target)` | Both arguments are probabilities, not log-probabilities | [§5](#5-functional-api-minitensorfunctional) — a log-probability is negative, and a negative entry in either argument is refused, so this one announces itself |
| `median` with an even count | The lower of the two middle values, with an index naming it | [§4](#4-tensor-instance-methods) — use `quantile(0.5)` for the interpolated value |
| `chunk` with an uneven split | Refused | [§4](#4-tensor-instance-methods) — use `split` |
| `resize(input, shape)` | A free function returning a new tensor; *repeats* the elements to fill | [§1](#1-top-level-module-minitensor) |
| `xavier_uniform_like` and the other initialisers | Factories returning a new tensor, never in place | [§6](#6-neural-network-module-minitensornn) |
| `.grad` on an interior tensor | Populated after `backward()` | [What `backward()` retains](#what-backward-retains) |
| Negative padding in `functional.pad` | Refused; pad amounts must be non-negative | Crop with slicing instead |

Every row here was checked against a running build rather than read off the
source, and the two marked **silent** are the ones that change results without
raising: a `*_like` tensor that quietly joins the graph, and a tie whose
gradient is shared among the tied elements rather than given to one of them.

## 1) Top-level module (`minitensor`)

### Core exports

MiniTensor’s top-level module re-exports the Rust-backed core API and a handful
of convenience aliases.

| Export | Description |
| --- | --- |
| `Tensor` / `tensor` | Core tensor type (constructor + alias). |
| `Device` / `device` | Device handle type (CPU/GPU). |
| `cpu`, `cuda` | Convenience constructors for CPU/GPU devices. |
| `functional` | Functional API module (stateless ops). |
| `nn` | Neural network modules and losses. |
| `nn.init` | Weight initialization schemes. |
| `optim` | Optimizers. |
| `numpy_compat` | NumPy-style helpers (if built). |
| `plugins` | Plugin registry and utilities (if built). |
| `serialization` | Model serialization utilities (if built). |
| `minitensor.tensor` | Compatibility module containing tensor constructors and dtype helpers. |

### Versioning

- `__version__` reflects the backend version exposed by the Rust core (if
  available) or a default fallback version.
- `__version_tuple__` mirrors the structured version tuple.

### Global configuration & graph controls

| Function | Purpose |
| --- | --- |
| `get_default_dtype()` | Return the global default dtype string. |
| `set_default_dtype(dtype)` | Set the global default dtype. |
| `default_dtype(dtype)` | Context manager for temporary dtype overrides. |
| `manual_seed(seed)` | Seed the RNG used by random ops. |
| `empty_cache()` | Return the large freed blocks the allocator keeps for reuse (at most 256 MiB) to the system. |
| `get_gradient(tensor)` | Access a tensor’s gradient in the global graph. |
| `clear_autograd_graph()` | Clear the global autograd graph, releasing every stored gradient — leaves included, so not for use between the backward passes of one accumulation. Training and backpropagating loops stay bounded without it; see below. |
| `is_autograd_graph_consumed()` | Inspect whether a graph has been consumed. |
| `mark_autograd_graph_consumed()` | Mark the current graph as consumed. |
| `no_grad()` | Context manager: disable gradient recording (results are detached leaves; nothing is saved for backward). Also a decorator: `@mt.no_grad()` runs every call of the function without recording. |
| `enable_grad()` | Context manager or decorator: re-enable gradient recording inside a `no_grad()` block. |
| `is_grad_enabled()` | Query the thread-local gradient recording mode. |
| `set_grad_enabled(enabled)` | Set the gradient recording mode, returning the previous mode. |
| `available_submodules()` | Return availability of optional submodules. |
| `list_public_api()` | Return public API symbol lists by module. |
| `api_summary()` | Return version and API counts by module. |
| `search_api(query, module=None)` | Search available symbols by name. |
| `describe_api(symbol)` | Return a one-line description for a symbol. |
| `help()` | Render a formatted MiniTensor API reference. |
| `broadcast_to(input, shape)` | Broadcast one tensor-like input to an explicit target shape. |
| `broadcast_shapes(*shapes)` | Compute the broadcast result for shape-like inputs without constructing tensors. |
| `broadcast_tensors(*inputs)` | Convert tensor-like inputs and broadcast them to a shared shape, returning materialized contiguous tensors. |
| `can_broadcast(*shapes)` | Return whether shape-like inputs are broadcast-compatible. |
| `atleast_1d(*inputs)` | Convert one or more tensor-like inputs to tensors with at least one dimension. |
| `atleast_2d(*inputs)` | Convert one or more tensor-like inputs to tensors with at least two dimensions. |
| `atleast_3d(*inputs)` | Convert one or more tensor-like inputs to tensors with at least three dimensions. |
| `meshgrid(*inputs, indexing="xy", sparse=False, copy=False)` | Build coordinate grids from scalar or 1-D tensor-like coordinates. |
| `hstack(tensors)` | Join along the second axis, or the first for 1-D inputs. |
| `vstack(tensors)` | Join along the first axis, after promoting 1-D inputs to rows. |
| `dstack(tensors)` | Join along the third axis, after promoting lower-rank inputs to it. |
| `column_stack(tensors)` | Join as columns: 1-D inputs become columns, the rest stack along axis 1. |
| `tile(input, reps)` | Repeat along each axis. Unlike `repeat`, `reps` may be shorter than the rank; the missing leading entries are taken as 1, which is why both spellings exist. |
| `unbind(input, dim=0)` | Every slice along `dim`, with that dimension removed -- the inverse of `stack`, as `split` is the inverse of `cat`. |
| `tensor_split(input, indices_or_sections, dim=0)` | Split into a *count* of balanced parts, or at explicit indices. `split` takes a piece *size* and leaves a short tail: ten by three is `[3, 3, 3, 1]` for `split` and `[4, 3, 3]` here. |
| `fliplr(input)` | Reverse the columns; needs at least two dimensions. |
| `flipud(input)` | Reverse the rows. |
| `rot90(input, k=1, dims=(0, 1))` | Rotate `k` quarter turns in the plane `dims` spans. |
| `outer(input, other)` | The outer product of two flattened tensors. |
| `vdot(input, other)` | The inner product of two flattened tensors, of any matching shape. `dot` insists on 1-D operands; this flattens first. |
| `kron(input, other)` | The Kronecker product: each element of `input` scaling a copy of `other`. Ranks need not match; the shorter is padded with leading 1s. |
| `dist(input, other, p=2.0)` | The `p`-norm of the difference, for any order `norm` takes, of operands that broadcast against each other: the float nearest the exact distance of the exact differences. Each difference is taken exactly rather than rounded before the norm sees it, which put one float64 2-distance in five between rows of a hundred normal values, and nearly half the 1-distances, an ulp or more out. So is each entry of its gradient, `g * sign(d) * (|d| / N) ** (p - 1)` for the exact difference `d` and the exact distance `N` -- where the rounded difference put two entries in five out -- and zero where the operands coincide; an entry that is broadcast has the sum over the places it is put to, taken exactly and rounded once, in its own operand's dtype. An infinite `p` gives the largest magnitude, or for `-inf` the least, and shares its gradient equally between the entries exactly at it; `p=0` counts the differences that are not zero, and a count has no gradient. An integer is taken for the number it is, beside a float too, and the distance of integers is `float32` for `int32` and `float64` for `int64`: `dist([16777217], [16777216])` is 1, where the first of them rounded to `float32` made it 0. |
| `cdist(input, other, p=2.0)` | Every pairwise `p`-distance between the rows of two batches: `(..., n, d)` and `(..., m, d)` give `(..., n, m)`, the axes in front of those broadcast against each other. For any order `norm` takes, each distance is the float nearest the exact one, taken a pair of rows at a time without forming the difference. So is each entry of its gradient, the sum over the other batch's rows of `dist`'s slopes for the exact differences, a row that coincides adding nothing: a pair per row, the sum carried and settled by its bound, and where that cannot say, formed to as many bits as it takes. Rounded term by term, more than half the entries were not the nearest float, and a float64 entry whose terms cancelled could be hundreds of ulps out. A pair with an operand that is not finite gives the formula's terms, each zero, infinite or NaN; an entry where they are all zero is the other rows' exact sum. Integers are taken as `dist` takes them. |
| `histogramdd(input, bins=10, range=None, weight=None, density=False)` | The joint histogram of a `(points, dimensions)` sample, as `(counts, edges)`. `histogram` counts along a line; this counts in a box. `bins` is one count for every dimension, one count each, or the edges themselves; `range` bounds each dimension, as a sequence of pairs or the flat `2 * dimensions` form. The axes are bucketed separately and folded into one flat position, so nothing iterates over cells -- the cost is the samples, not the grid, which is the part that grows exponentially. A point outside any dimension is dropped and each last bin holds its own right edge, as in `histogram`. |
| `histogram2d(x, y, bins=10, range=None, weights=None, density=False)` | The joint histogram of two sequences, as `(counts, x_edges, y_edges)`. `histogramdd` over the pair, with the edges handed back separately rather than as a list. |
| `histogram_bin_edges(input, bins=10, range=None, weights=None)` | The edges `histogram` would use, without counting anything -- for choosing one set of edges and reusing it across several tensors, which is the only way two histograms are comparable. `weights` is accepted and ignored: no edge rule depends on them. |
| `average(input, dim=None, weights=None, keepdim=False, returned=False)` | The mean, or `sum(a * w) / sum(w)` when `weights` is given -- the divisor is the weight total, so weights that do not sum to one still give an average rather than a scaled one. `weights` may have the tensor's shape or be 1-D and as long as the reduced axis. A `bool` tensor is refused without weights, as `mean` refuses it, and averaged as zeros and ones with them. `returned=True` also gives the weight total, which a caller combining averages needs and cannot recover afterwards. A weighted average is the exact `sum(a * w)` over the exact `sum(w)`, rounded once to the float dtype the pair promotes to (float64 for two integer operands): the two totals are carried with their exact errors and their quotient settled by a bound, or taken exactly and divided in whole limbs where the bound cannot say, so a weight total that nearly cancels, or products past the largest float or below the least, still give the nearest value. Formed in floats, each product, both sums and the quotient were rounded on their own, and two integer operands were multiplied in their own dtype, where a product past it wrapped. An int64 operand past 2^53 beside a float one is the exception, read through ordinary float arithmetic. The gradient in `input` is the float nearest each `w g / sum(w)`, `g` the incoming gradient, and a zero weight has a slope of zero; as `g w` rounded and divided by the rounded total, a third of its entries were not the nearest. The gradient in `weights` is the float nearest each `(a - M) g / sum(w)`, `M` the average, taken as `(a sum(w) - sum(a * w)) g / sum(w)^2` from both totals exactly; from the rounded average and total, and rounded twice more, two of its entries in five were not the nearest. A value at the average has a slope of `+0` times `g`. |
| `ptp(input, dim=None, keepdim=False)` | The peak-to-peak span: `amax` less `amin`. |
| `percentile(input, q, dim=None, keepdim=False, interpolation='linear')` | `quantile` with `q` in `[0, 100]` rather than `[0, 1]`. Among `n` elements in order it is at the position `q * (n - 1) / 100`, rounded once, so that a whole percent is where it says: the 29th percentile of 101 values is the 30th of them, where 0.29 of the way through lies just below it. `q` may be a number, a list or a tensor, several of them along a new first axis of the result. |
| `nanpercentile(input, q, dim=None, keepdim=False, interpolation='linear')` | `percentile` ignoring NaN, as `nanquantile` is to `quantile`. |
| `interp(x, xp, fp, left=None, right=None, period=None)` | Piecewise linear interpolation of the samples `(xp, fp)` at `x`, which may be a tensor of any shape. `xp` must increase; each query is placed by binary search, so the cost is `n log m` rather than `n * m`. Outside the range the value is held at the end point, or at `left`/`right` when given -- `left` applies strictly below the first sample, so a query landing *on* it still returns its value, and one sample still has `left` and `right` beside it. `period` wraps both queries and samples onto one period, each by its exact remainder, so the ends join up and a query far from zero lands where it should; `left` and `right` do not apply. Each value is the float64 nearest the exact `(y_lo (x_hi - x) + y_hi (x - x_lo)) / (x_hi - x_lo)`: the slope, the offset, their product and the sum each rounded had put about two values in five an ulp or more out. A query on a sample returns that sample's value, the last of several at one position. A tensor or an array is widened to float64 from its own dtype, and a Python number or list is read at float64. An infinite sample value outweighs a finite neighbour, and a NaN query gives NaN. |
| `digitize(input, bins, right=False)` | Which bin each value falls in, as an index into the edges `bins`: `0` below every edge, `len(bins)` above them all. `right` moves which side of an edge counts as inside it. The edges may increase *or* decrease -- a decreasing sequence is answered by searching the reversed edges and counting back from the total, which is why this is not simply `searchsorted`, whose contract is an increasing sequence. |
| `nancumsum(input, dim=None)` | The running sum along `dim` treating NaN as zero, so a NaN contributes nothing rather than poisoning every total after it. With no `dim` the tensor is flattened first. |
| `nancumprod(input, dim=None)` | The running product along `dim` treating NaN as one. |
| `ediff1d(input, to_end=None, to_begin=None)` | The differences between consecutive elements of the flattened tensor, with optional values joined on at either end -- which is what makes this the one to reach for when the result has to line up with something of the original length. An integer input's differences are taken exactly, in int64, and rounded once to the dtype the ends promote it to. |
| `normalize(input, p=2.0, dim=1, eps=1e-12)` | `input` scaled so each slice along `dim` has unit `p`-norm. `eps` is a floor *under* the norm rather than a term added to it, so a zero vector comes back as zero and every other vector is divided by its own norm -- adding `eps` would shrink all of them. For `p` 1 and 2 each element is the float nearest the exact element over the exact norm, or over `eps` as the result's dtype holds it where the norm is smaller, which side of the floor a slice falls on decided exactly; a slice whose squares or whose sum pass either end of the float range is scaled like any other. The gradient takes the same side: under the floor it is `g / eps`, rounded once, and over the norm `(g - d (x . g) / |x|) / |x|`, `d` the slice's direction for the 2-norm and its signs for the 1-norm, each entry the float nearest its exact value -- `(g_k S - x_k D) / S^(3/2)` for the sum of the squares `S` and the dot `D`, or `(g_k L - sign(x_k) D) / L²` for the sum of the magnitudes `L` -- and an exact zero `+0`: the difference is formed whole beside a pair of floats for `D / S`, and where its bound does not settle the entry, the entry is taken in whole numbers. As tensor operations it was two terms that all but cancel for an incoming gradient almost along `d`, up to 1.7e7 ulps out in float32 and 1.4e8 in float64; formed whole in float64 and rounded, a float64 entry was up to two ulps out and a float32 one was rounded twice. An infinite incoming gradient gives each entry the infinity its terms share, and NaN where their signs disagree or one meets a zero of the slope; a zero slice with no floor has NaN for its gradient, as for its quotients. Any other finite `p` above zero is taken the same way: each element the float nearest the exact element over the exact norm `(Σ |x|^p)^(1/p)` or over `eps`, the floor decided exactly -- divided by the norm as computed, the norm rounded and the quotient rounded again, about a third of the elements came out an ulp off -- and the gradient `(g - d (x . g) / |x|) / |x|` for the norm's own slopes `d = sign(x) (|x| / |x|_p)^(p - 1)`, each entry the float nearest its exact value and an exact zero `+0`. `inf` and `-inf` divide by the largest and the smallest magnitude, and `0` by the count of entries that are not zero -- a `NaN` among them -- however many there are: each exact, each element the float nearest its exact quotient, the floor decided exactly. Their gradient over the norm is `(g - d (x . g) / |x|) / |x|` with `d` the signs of the entries at the largest or smallest magnitude over how many share it, zero at any other -- the tie split evenly, as `norm`'s own gradient splits it -- and for `0`, whose count does not move, `g / |x|`; each entry the float nearest its exact value and an exact zero `+0`. Where an entry or the incoming gradient is infinite, an entry short of the extreme magnitude moves by its own incoming gradient over the norm alone, and one at it by what its terms make as float sums take them. Integers are taken for the numbers they are, however large, over their own norm: `float32` for `int32`, `float64` for `int64`. |
| `pairwise_distance(input, other, p=2.0, eps=1e-6, keepdim=False)` | The `p`-distance between corresponding rows: the diagonal of `cdist`, at `n` distances rather than `n * m`. Operands broadcast. `eps`, as the result's dtype holds it, is added to each difference `input - other`, so that a difference above zero grows by it, one below shrinks, and rows that coincide are `eps * d ** (1 / p)` apart. It is a default, not a requirement: where two rows coincide this library's `norm` answers a zero gradient rather than NaN, so `eps=0.0` gives the true distance safely. For any order `norm` takes, each distance is the float nearest the exact one, `eps` included, and so is each entry of its gradient, `dist`'s slope for the exact shifted difference, summed over the rows and places an entry is broadcast to. For `p=0`, which counts the differences that are not zero, `eps` is what counts two equal entries: `eps=0.0` counts those that differ. Integers are taken as `dist` takes them. |
| `pdist(input, p=2.0)` | The `p`-distance between every pair of rows without the repeats: `n * (n - 1) / 2` values, ordered by row then column -- the strict upper triangle of `cdist(x, x)`. Built from the pairs rather than from that matrix, so it forms half as many differences as it would discard. For any order `norm` takes, each distance is the float nearest the exact one, and each entry of a row's gradient the float nearest its sum over the pairs the row is in -- none of them with itself, so that a row holding an infinity moves only with its distances from the others. Integers are taken as `dist` takes them. |
| `diff(input, n=1, dim=-1, prepend=None, append=None)` | The `n`-th discrete difference along `dim`. `prepend` and `append` are joined on along `dim` first -- a scalar as one slice, a tensor matching every other dimension -- which is how a difference keeps the length of what it was taken from. Integers joined with float32 ends are worked in float64 and rounded to float32 once, so two large integers are not each rounded before their difference is taken. |
| `trapezoid(y, x=None, dx=1.0, dim=-1)` | The trapezoidal integral along `dim`, with uneven spacing when `x` is given: a 1-D `x` is shared by every slice along `dim`, and any other broadcasts against `y` with a position for each sample. Each integral is the float nearest the exact one, from the samples' total with its ends halved times `dx` -- read at the samples' width, as a number beside them is -- or from the positions' products with the samples, carried with their exact errors and taken exactly where a bound cannot say. The heights, widths, products and sum each rounded had put about two integrals in five of random samples an ulp or more out, and products past the largest float no longer overflow an integral that is in range. A NaN or an infinity gives what the intervals' own formula gives. `trapz` is the same function. |
| `cov(input, correction=1, fweights=None, aweights=None)` | The covariance matrix of the *rows*: each row a variable, each column an observation. A 1-D input is one variable, so the result is its scalar variance. `fweights` counts repeated observations; `aweights` weights their reliability and shrinks the effective sample size rather than the count. `correction` is taken from that size, any finite number. Each entry is the float nearest the exact `(W Σ w x y - Σ w x Σ w y) / D`, for weights `w` totalling `W` and the divisor `D` the correction leaves, rounded once -- to float32 for a float32 or int32 input and to float64 otherwise. Integers are taken exactly, int64s past `2^53` apart included, an entry in range is the right one however far out of range its products would be, and a row with a NaN or an infinity gives NaN entries. |
| `corrcoef(input)` | The Pearson correlation matrix of the rows. Each entry is the float nearest the exact `n_xy / sqrt(n_xx n_yy)` of the covariances' numerators, so it lies in `[-1, 1]` with no clamp, the diagonal is exactly one, and a row that never varies, or holds a NaN or an infinity, gives NaN. A correlation does not depend on the scale of a row, and rows whose covariances leave the float range correlate like any other. |
| `append(input, values, dim=None)` | `values` joined onto the end along `dim`, or onto the flattened tensor with no `dim`. Every call copies -- there is no room at the end of a tensor to grow into, which is why this is a poor way to build one up element by element. |
| `insert(input, obj, values, dim=None)` | `values` placed *before* the positions `obj` names, which refer to the original tensor -- so `insert(x, [1, 1], [a, b])` puts both before the element that was at 1, in that order. `obj` may be one position, several, or a slice; `-1` wraps against the axis and the position one past the end is allowed. At one position `values` is a block laid out along the tensor's axes, and as many slices go in as it has along `dim`: `insert(x, 1, [a, b])` is `insert(x, [1, 1], [a, b])`. |
| `delete(input, obj, dim=None)` | `input` without the positions `obj` names: one, several, a slice or a boolean mask. Unlike `insert`, the position one past the end is not a place to delete. |
| `resize(input, shape)` | The elements laid out in `shape`, *repeating* them to fill it -- a free function that returns a new tensor, never an in-place one that zero-fills. An empty input has nothing to repeat and fills with zeros. |
| `block(arrays)` | Assemble a tensor from nested lists of blocks: the innermost list joins along the last axis, the one outside it along the second-to-last, so a list of lists builds a matrix out of its blocks the way it is written on the page. Blocks are promoted to the depth of the nesting first, which lets a row vector sit next to a matrix. |
| `expand_dims(input, dim)` | A length-1 axis at each position in `dim`, which may be several at once. The positions refer to the *result*, so `(0, 2)` puts new axes at 0 and 2 of the answer. |
| `cumulative_sum(input, dim=None, include_initial=False)` | The array API's `cumsum`. `include_initial` prepends the empty sum, so the result is one longer than the axis and `out[i]` is the total of everything *before* `i` -- the exclusive scan `cumsum` cannot give. |
| `permute_dims(input, axes)` / `matrix_transpose(input)` / `unstack(input, dim=0)` / `array_split(...)` / `broadcast_arrays(*inputs)` / `identity(n, ...)` | Second names for `permute`, `transpose(-2, -1)`, `unbind`, `tensor_split`, `broadcast_tensors` and a square `eye`. |
| `geomspace(start, end, steps, ...)` | `steps` values spaced evenly on a *log* scale, from `start` to `end` inclusive. `logspace` takes the exponents; this takes the two ends themselves, which is the form a caller who knows them wants. Neither end may be zero -- a geometric sequence cannot reach it -- and both must share a sign. The ends are written back exactly rather than left to the rounding of `exp(log(...))`. |
| `tri(n, m=None, k=0, ...)` | An `n` by `m` matrix of ones on and below the `k`-th diagonal: the mask `tril` applies, as a tensor to multiply by rather than a rule to select with. |
| `indices(shape, sparse=False)` | The index grids of a tensor of `shape`, one per axis, each of that full shape -- or, with `sparse=True`, each shaped to broadcast into it, which costs `sum(shape)` elements instead of `ndim * prod(shape)`. |
| `ix_(*sequences)` | The same sequences reshaped so that indexing with them together selects an *open mesh* -- every combination of the positions -- where passing them as they came would pair them up element by element. Boolean sequences are turned into the positions they mark first. |
| `fromfunction(function, shape, dtype=None)` | `function` called **once** with the index grids, not once per element: it receives `ndim` tensors and is expected to answer in tensor operations, so building a tensor this way costs one pass rather than `prod(shape)` Python calls. |
| `union1d(input, other)` | The distinct values in either tensor, ascending. Both are flattened first: a set has no shape. |
| `intersect1d(input, other, assume_unique=False, return_indices=False)` | The distinct values in both, ascending -- found by a membership test against the sorted second set, so the cost is `(n + m) log m` rather than the `n * m` of comparing every pair. `return_indices` also gives where each common value first occurs in each input. `assume_unique` is accepted and changes nothing: the search does not care whether either side repeats. |
| `setdiff1d(input, other, assume_unique=False)` | The distinct values in the first and not the second, ascending. |
| `setxor1d(input, other, assume_unique=False)` | The distinct values in exactly one of the two, ascending -- the union less the intersection, so a value in both is in neither answer. |
| `packbits(input, dim=None, bitorder='big')` | Pack groups of eight truth values along `dim` into one integer each. This library has no unsigned byte, so the values come back as **int32** -- byte values in a wider box, and `.numpy().astype(numpy.uint8)` gives the packed bytes themselves. The axis is zero-padded up to a multiple of eight at its end, which is why `unpackbits` is the inverse only when told the original length. `bitorder` decides whether the first element of each group is the high bit or the low one. |
| `unpackbits(input, dim=None, count=None, bitorder='big')` | Expand each element along `dim` into its eight bits. A value outside `0..255` is refused rather than truncated: there is no eight-bit answer for it, and quietly giving the low byte would make the round trip lie. `count` cuts the result to length -- non-negative keeps that many bits and pads with zeros past the end, negative trims that many, which is how the padding `packbits` added is undone. An empty input gives zeros for its padding. |
| `trim_zeros(input, trim='fb', dim=None)` | The tensor cropped to the smallest box that still holds every non-zero, with the rank preserved. Only the ends: a zero between two non-zeros stays, which is the difference between this and a mask. `trim` picks the ends (`'f'`, `'b'`, `'fb'`) and `dim` the axes, defaulting to all of them. |
| `unique_values(input)` / `unique_counts(input)` / `unique_inverse(input)` / `unique_all(input)` | The array API's spellings of `unique`, each answer named rather than positional. The standard leaves `unique_values`' order unspecified; these come back ascending, which is what `unique` already promised. |
| `partition(input, kth, dim=-1)` | Each slice along `dim` rearranged so position `kth` holds what a sort would put there, everything before it no greater and everything after no less. The rest of the order is unspecified, and that is the point: the selection is linear in the slice where a sort is `n log n` -- two million floats take 3ms partitioned against 31 sorted. The selection is NumPy's introselect, run on a zero-copy view of the tensor's buffer, which measured 1.6-5x faster than the engine's own; booleans are refused, as having no order worth selecting in. `kth` may be several positions, each landing where a sort would put it, and may count from the end; `dim=None` partitions the flattened tensor. NaN sorts after every number, as for `sort`. |
| `argpartition(input, kth, dim=-1)` | Where the elements `partition` would produce came from, so `take_along_dim(x, argpartition(x, k), dim)` is a partition of the same data around the same `k`: that position holds what a sort would leave there and the two sides hold the same values. Not the same *arrangement* as `partition` when values repeat -- the order of everything but `k` is unspecified, which is what makes a selection cheaper than a sort, and the two forms take different routes to it. |
| `lexsort(keys, dim=-1)` | The order that sorts by several keys at once, the **last** key primary and earlier keys breaking its ties -- the order that reads correctly when the keys are a table's columns. One stable sort per key, least significant first, so `k` passes settle `k` keys. |
| `take_along_axis(input, indices, axis=-1)` | A second name for `take_along_dim`. |
| `put_along_axis(input, indices, values, axis=-1)` | The write direction of `take_along_axis`: a new tensor with `values` at the positions `indices` names along `axis`. Returns rather than mutates, as every write here does, so the caller keeps the result. A position named twice keeps the last write. |
| `compress(condition, input, dim=None)` | The slices along `dim` that `condition` keeps. `condition` is one flag per position and may be *shorter* than the axis, in which case the positions it does not reach are dropped -- which is why this is not simply a boolean mask. `dim=None` flattens first. |
| `extract(condition, input)` | The elements where `condition` is true, flattened: `masked_select` over the whole tensor whatever its shape. |
| `choose(input, choices)` | Pick from several tensors position by position, `input` saying which. Built as a stack and a gather, so the cost does not grow with how many choices there are. |
| `take(input, index)` | The elements at flat positions `index`, shaped like `index`. Reads the tensor in row-major order whatever its shape; negative positions count from the end. |
| `put(input, index, source, accumulate=False)` | The write direction of `take`: `input` with `source` written at the flat positions `index` names, read row-major over the whole tensor and counting negative positions from the end. `accumulate` adds into the target instead of overwriting, which is also what decides what a repeated position means. |
| `take_along_dim(input, indices, dim=None)` | One element per position, its `dim` coordinate coming from `indices`. With `dim` omitted both are flattened first, which is what makes `take_along_dim(x, x.argsort())` reorder a whole tensor. |
| `index_add(input, dim, index, source, alpha=1.0)` | Add `alpha * source` into the slices `index` names. Repeated indices accumulate, each float destination the value nearest the exact sum of what it held and of `alpha` times each value added to it. |
| `index_copy(input, dim, index, source)` | Write `source` over the slices `index` names. A repeated index leaves whichever write landed last. |
| `index_fill(input, dim, index, value)` | Set the slices `index` names to `value`. |
| `masked_scatter(input, mask, source)` | Fill the positions `mask` selects with the leading elements of a flattened `source`, in order -- a positional write, where `masked_fill` writes one value everywhere. A source of another dtype is refused rather than promoted, so the write cannot change the dtype of the tensor it writes into. |
| `slice_scatter(input, src, dim=0, start=None, end=None, step=1)` | `input` with `src` written into the slice along `dim`, as a new tensor -- the functional form of `x[..., start:end:step, ...] = src`, for when the write has to be an expression or the tensor has to keep its place in the graph. `start`, `end` and `step` are resolved by a Python slice, so negative steps and out-of-range bounds mean what they mean there. The gradient reaches `src` at the positions it landed on and `input` everywhere else. |
| `select_scatter(input, src, dim, index)` | The same write against one position rather than a range, so `src` has one axis fewer -- lined up with what `select(input, dim, index)` returns, where `slice_scatter` lines up with `narrow`. |
| `diagonal_scatter(input, src, offset=0)` | `input` with `src` written onto the diagonal, where `src` has the shape `diagonal(input, offset)` returns. An `offset` that runs off the matrix writes nothing rather than raising, which is what `diagonal` does for it too. |
| `select(input, dim, index)` | One slice along `dim`, with that dimension removed. `narrow` keeps the axis at length one; this is what makes `select(t, 0, i)` the same as `t[i]`. |
| `flatnonzero(input)` | The flat positions of every non-zero element, as a 1-D int64 tensor. |
| `argwhere(input)` | The indices of every non-zero element, one row each -- the same answer `nonzero` gives, as rows rather than a tuple of coordinate arrays. |
| `isin(elements, test_elements, assume_unique=False, invert=False)` | Whether each element appears in `test_elements`. Integers go to NumPy, which counts them in a lookup table where the value range allows and measured 5-9x faster than a sort. Floats sort the test set once and binary-search it, so they cost `(n + m) log m` time and `n + m` memory rather than the `n * m` of comparing everything against everything -- except below 40,000 elements in all, where NumPy's version of the same was faster. |
| `tril_indices(row, col, offset=0)` | The `[2, n]` indices of a matrix's lower triangle. `offset` moves the boundary off the main diagonal. |
| `triu_indices(row, col, offset=0)` | The `[2, n]` indices of a matrix's upper triangle. |
| `diag_indices(n, ndim=2)` | The `[ndim, n]` indices of the main diagonal of an `n`-sided cube -- every row the same range, since the main diagonal is where the coordinates agree. Shaped like `tril_indices` and `triu_indices`, so the three are interchangeable. |
| `unravel_index(indices, shape)` | The coordinates of flat positions `indices` in a tensor of `shape`, one tensor per axis, so indexing with the result reads the elements the positions name. `stack` them on a new leading axis for the `[ndim, n]` layout the index builders use. Positions are checked against the shape, because one out of range names the wrong element rather than failing. |
| `ravel_multi_index(multi_index, dims)` | The flat position of each coordinate, the inverse of `unravel_index`. Takes either one tensor per axis or a single tensor whose *leading* axis is the coordinate -- which is what `tril_indices`, `triu_indices` and `diag_indices` produce, so their output can be handed straight in. |
| `diagflat(input, offset=0)` | A square matrix with the flattened `input` on its `offset` diagonal. `diag` does this for a vector; this does it for any shape. |
| `block_diag(*tensors)` | Arrange the inputs down the diagonal of one larger matrix, zero elsewhere. A 1-D input is a row and a scalar a one-by-one block. |
| `cartesian_prod(*tensors)` | Every combination of one element from each 1-D input, one row each. A single input comes back unchanged. |
| `t(input)` | The transpose of a matrix, and anything of lower rank unchanged. Declines a rank above two rather than guessing which axes were meant -- name them with `transpose`. |
| `tensor.T` | Every axis in reverse order. A matrix is transposed and anything of lower rank comes back unchanged. |
| `tensor.mT` | The last two axes swapped, leaving batch axes alone -- the array API's `.mT`, and the property spelling of `matrix_transpose`. Refuses a tensor with fewer than two axes. |

The three transposes are three different operations and agree only on a
matrix. On a `(2, 3, 4)` tensor, `.T` gives `(4, 3, 2)`, `.mT` gives
`(2, 4, 3)`, and `t()` refuses rather than guess.
| `numel(input)` | How many elements the tensor holds, as a Python int. |
| `mm(input, mat2)` | The product of two matrices. `matmul` also broadcasts batches and promotes vectors; this rejects anything that is not two matrices, which is the point of asking by this name. |
| `mv(input, vec)` | A matrix times a vector. |
| `vecdot(input, other, dim=-1)` | The dot product along one axis, the rest broadcast: `dot` and `vdot` take a pair of vectors, this takes a batch of them. Contracts `dim` rather than the last axis, which is what makes it usable on a channels-first layout without a permute first. Each output is the float nearest the exact sum of its products, whichever axis that runs along and however the operands broadcast. Integers wrap in their own dtype, as `dot`'s do, and booleans are counted, in int64, where both are true. |
| `matvec(input, other)` | `(..., m, n)` times `(..., n)`, giving `(..., m)`. `matmul` treats a trailing vector as a matrix whose last axis went missing and broadcasts the batch differently; this is the reading that is always meant when the operand really is a vector. |
| `vecmat(input, other)` | `(..., m)` times `(..., m, n)`, giving `(..., n)` -- `matvec` from the other side. |
| `inner(input, other)` | The sum-product over the last axis of each operand -- the dot product for two vectors, and every pair of trailing rows contracted above that. |
| `tensordot(input, other, dims=2)` | Contract over the axes `dims` names, as an integer count or a pair of axis lists. Done by moving the contracted axes to the ends, flattening each side into a matrix and calling `matmul` once: a general contraction *is* a matrix product with the axes rearranged, so this inherits the blocked matmul rather than looping over indices. |
| `addmm(input, mat1, mat2, beta=1, alpha=1)` | `beta * input + alpha * (mat1 @ mat2)`, the fused form a linear layer is written in. `baddbmm(...)` is the batched one. For float operands, the matrices of one width, each entry is the float nearest the exact value at the wider float of the three, `input` broadcasting with the product as in a sum -- where composed, the product, each scaling and the sum rounded -- and so is each gradient, in its own operand's dtype: the matrices' scaled products, and the input's sum over the axes it was broadcast along, scaled. A float scale is read at that width, as it is beside a tensor, and an integer as itself. Other dtypes, and a scale that is a tensor asking for a gradient, not finite, or an integer no float64 is, take the composed form. |
| `inverse(input)` | The inverse of each square matrix in the stack -- a second name for `inv`. For `inverse(A) @ b`, ask `solve(lhs, rhs)` instead -- same answer, without forming the inverse, faster and better conditioned. |
| `pinverse(input, rcond=1e-15)` | The Moore-Penrose pseudo-inverse of each matrix in the stack -- a second name for `pinv`, with a fixed threshold of `1e-15` rather than `pinv`'s own `max(m, n) * eps`. The threshold is what makes it a pseudo-inverse rather than a division by nearly zero. |
| `matrix_exp(input)` | The matrix exponential `sum_k A**k / k!` of each square matrix -- the solution operator of `dx/dt = A x`, not `exp` applied elementwise. Scaling and squaring with a Pade approximant, at the degree and halving count Higham's 2005 analysis gives for the input's precision, so float32 takes a shorter route rather than the same one at a worse answer. Every step is a `matmul`, a `solve` or a scalar multiply, so the gradient is the exact derivative of the approximant that was evaluated. A batch shares one scaling, chosen from the largest norm in it. |
| `matrix_norm(input, ord="fro", keepdim=False)` | A norm of each matrix over its last two axes. `"fro"` is the elementwise 2-norm and `"nuc"` the sum of the singular values; `1` and `inf` are the induced norms (largest absolute column and row sum) and `2` the largest singular value, with each negative order the same quantity minimised. The axes are the last two, as for `inverse`, `diagonal` and `svd` -- `permute` first to use others. A condition number in an order other than 2 is `matrix_norm(a, ord) * matrix_norm(inverse(a), ord)`; `cond` is the 2-norm one, which needs no inverse. |
| `tensorsolve(a, b, dims=None)` | Solve `a x = b` where the contraction runs over several axes at once: `a` has the shape of `b` followed by the shape of the answer, and the system is the square one that flattening each half gives. `dims` names axes of `a` to move to the end first. |
| `tensorinv(a, ind=2)` | The inverse of `a` seen as a matrix split at axis `ind` -- axes before it are the rows, axes after are the columns, and the result has them the other way round, which is what makes `tensordot(tensorinv(a), a, ind)` the identity of that shape. |
| `logdet(input)` | The log of the determinant, `-inf` where it is not positive. Taken from `slogdet`, because the determinant of a large matrix leaves float64's range long before its logarithm becomes uninteresting. |
| `renorm(input, p, dim, maxnorm)` | Scale down the sub-tensors along `dim` whose `p`-norm exceeds `maxnorm` to `x * maxnorm / ||x||_p`, leaving the rest bit-for-bit unchanged -- which is what makes it usable as an embedding constraint applied every step. For `p` 1 and 2 a sub-tensor is scaled exactly when its exact norm exceeds `maxnorm` as the result's dtype holds it, each scaled element is the float nearest its exact value, and the gradient follows the same decision: a sub-tensor left as it is passes the incoming gradient on, and a scaled one takes `maxnorm (g - d (x . g) / |x|) / |x|`, each entry the float nearest its exact value as `normalize`'s is, where as tensor operations it was up to 1.8e8 ulps out in float32 and 2.6e8 in float64, and kept in range for any `maxnorm`. An integer input is taken as `normalize`'s is, exactly, and a sub-tensor left as it is comes back as the float nearest each of its integers. Any other `p` above zero does the same with the exact `p`-norm, and the norm's own slopes `sign(x) (|x| / |x|_p)^(p - 1)` in place of `d`; `inf`, `-inf` and `0` with the exact largest magnitude, smallest magnitude and count of entries that are not zero, their gradients as `normalize`'s are. A `NaN` in a sub-tensor makes `NaN` of all of it, but for `0`, whose count takes a `NaN` as an entry that is not zero; nothing is over an infinite `maxnorm`, an infinite sub-tensor included. A negative or `NaN` `maxnorm` is refused. |
| `vander(x, N=None, increasing=False)` | The Vandermonde matrix: each row a geometric series in one entry, each entry the float nearest its exact power, descending by default so `vander(x) @ c` evaluates a polynomial with `c` in the order people write coefficients. |
| `real(input)`, `conj(input)` | The input itself: every dtype here is real. The names exist because generic numeric code asks for them defensively. |
| `imag(input)` | Zero everywhere, as a detached constant -- written as `input * 0` it would answer NaN for an infinite input. |
| `angle(input)` | `0` for a positive element and `pi` for a negative one. Reads the sign *bit*, so `angle(-0.0)` is `pi`; a NaN has no argument and stays NaN. Piecewise constant, so it carries no gradient. |
| `unflatten(input, dim, sizes)` | Split one axis into several -- the inverse of `flatten`. One entry of `sizes` may be `-1`. `reshape` can do the same thing only by restating every other dimension, which is the mistake this exists to stop. |
| `msort(input)` | Sort along the first dimension, values only. |
| `hsplit(input, indices_or_sections)`, `vsplit(...)`, `dsplit(...)` | `tensor_split` along the second, first and third axes. `hsplit` takes the first axis of a 1-D input, which is the only one it has to split horizontally. |
| `kthvalue(input, k, dim=-1, keepdim=False)` | The `k`-th smallest value along `dim` and where it came from. `k` counts from one, so `kthvalue(x, 1)` is the minimum. |
| `combinations(input, r=2, with_replacement=False)` | Every combination of `r` elements of a 1-D input, one row each, in the order `itertools.combinations` gives them. |
| `gradient(input, spacing=1.0, dim=None, edge_order=1)` | The numerical derivative of *data* -- second-order accurate in the interior, `edge_order`-accurate at the ends. `spacing` is a step or a coordinate vector, per axis, and the coordinates need not be evenly spaced. Not the autograd gradient: for that, call `backward`. Each derivative is the float nearest the exact value of its stencil -- the differences, weights, products and sums each rounded had put about one in four of random samples an ulp or more out. A step is read at the samples' width, and coordinates whose gaps are all one exact step are that step, to the last bit; the even stencil inside, `(f[i+1] - f[i-1]) / 2h`, never reads the sample it is centred on, so a NaN there stays where it was put, where an uneven stencil, which weights the centre, spreads it to its neighbours. Its own gradient reaches the samples and the coordinates. |
| `bernoulli(input)` | A 0/1 draw per element, `input` giving each element's probability. A probability outside `[0, 1]`, or NaN, raises. |
| `normal(mean=0.0, std=1.0, size=None)` | A normal draw shifted by `mean` and scaled by `std`. With `size` omitted the shape comes from whichever of the two is a tensor. |
| `multinomial(input, num_samples, replacement=False)` | Draw indices with probability proportional to `input`, a row of weights or a batch of them; they need not sum to one. With replacement it is one `searchsorted` in the cumulative distribution; without, it is the top `k` of `log(w) + Gumbel noise`, which is exactly a weighted sample without replacement in one sort rather than a removal loop. A category of weight zero is never drawn, so without replacement a row can give at most as many draws as it has weights above zero, and asking for more raises. |
| `hann_window(length, periodic=True)`, `hamming_window(length, periodic=True, alpha=0.54, beta=0.46)`, `blackman_window(...)`, `bartlett_window(...)`, `kaiser_window(length, periodic=True, beta=12.0)` | The five classical tapers, as float tensors of `length`. `periodic=True` divides by `length` and is the one to use for a spectrum, since the window then tiles without a seam; `periodic=False` divides by `length - 1` and is symmetric, which is what a filter design wants. A length of one is a single `1.0` and a length of zero is empty, rather than either being a division by zero. Samples `k` and `N - k` are equal exactly, each taken from the whole-number distance to the nearer end; Bartlett's `(N - |2k - N|) / N` is rounded once, and the cosine windows measure their angle from the nearest of the end, the quarter and the middle, so the samples beside a zero end keep their digits, the quarter of a Hann window is `0.5`, and Blackman's ends are `0.0` rather than the `-1.4e-17` its three terms sum to in floats. |
| `correlate(input, other, mode='valid')` | The sliding dot product of two 1-D sequences without reversing either. |
| `convolve(input, other, mode='full')` | The convolution of two 1-D sequences: `correlate` with one of them reversed. `'full'`, `'same'` and `'valid'` are three windows onto one result, and only the overlaps in the window are computed. Each overlap is the float nearest the exact dot of the samples it covers, for both functions -- added in floats, about one overlap in four of random signals came out an ulp or more off -- and the gradient is the exact products'. |

### Shape compatibility helpers

`broadcast_shapes(*shapes)` computes the shape that would result from
broadcasting without creating input tensors. Each argument
may be a non-negative integer-like scalar dimension (including objects with
`__index__`, such as NumPy integer scalars) or an iterable shape such as a
Python tuple/list or `tensor.shape`. Scalar tensor shapes are represented by an
empty iterable, for example `broadcast_shapes((), (2, 3)) == (2, 3)`.

`broadcast_tensors(*inputs)` applies those same compatibility rules to actual
tensor-like inputs. It converts non-`Tensor` inputs with `as_tensor`, computes
the shared target shape once, prepends singleton dimensions when needed, and
expands each input to the target shape, materializing the result with
contiguous storage so every downstream operation behaves identically to a
dense tensor. A length-one axis fits a length of zero as it fits any other,
here, in `expand` and wherever operands broadcast: the result is empty, and the
gradient it sends back is zero. Inputs that already have the target shape are
returned unchanged.

`broadcast_to(input, shape)` is the single-input counterpart for cases where
the target shape is already known. It uses the same validation and expansion
path as `broadcast_tensors`, and returns the original tensor unchanged when no
broadcast is needed.

Validation and edge cases:

- Boolean dimensions are rejected even though Python `bool` is integer-like.
- Negative dimensions raise `ValueError`; non-integer dimensions raise
  `TypeError`. The same holds library-wide for any argument that is a count,
  length or size (`eye(n)`, `chunk(chunks)`, `narrow(..., length)`, pooling
  output sizes, layer widths, `normalized_shape`, scheduler milestones): a
  negative value raises `ValueError: expected a non-negative integer, got -1`,
  and the error carries a note naming the argument.
- Zero-sized dimensions follow the ordinary broadcasting rules: they can broadcast
  with missing dimensions or `1`, but not with another non-one positive size.
- Incompatible shapes raise `ValueError`. Use `can_broadcast(*shapes)` when a
  boolean compatibility check is preferable to exception handling.

Example:

```python
import minitensor as mt

shape = mt.broadcast_shapes((5, 1, 4), (1, 3, 1), (3, 4))
assert shape == (5, 3, 4)
assert mt.broadcast_shapes(mt.zeros(2, 1, 4).shape, (3, 4)) == (2, 3, 4)

row, column, scalar = mt.broadcast_tensors(
    mt.Tensor([[1.0, 2.0, 3.0]]),
    mt.Tensor([[10.0], [20.0]]),
    5.0,
)
assert row.shape == column.shape == scalar.shape == (2, 3)

empty, already_empty = mt.broadcast_tensors(mt.ones(1), mt.ones(0))
assert empty.shape == already_empty.shape == (0,)

column = mt.broadcast_to(mt.Tensor([[1.0], [2.0]]), (2, 3))
assert column.shape == (2, 3)

assert mt.can_broadcast((1, 3), (2, 3))
assert not mt.can_broadcast((2, 3), (4, 3))
```

`meshgrid(*inputs, indexing="xy", sparse=False, copy=False)` constructs coordinate
grids from scalar or one-dimensional tensor-like coordinates. With the default
`indexing="xy"`, the first two output axes are swapped to follow Cartesian
plotting conventions; `indexing="ij"` preserves matrix-indexing order for all
axes. Dense outputs are materialized broadcast grids, while `sparse=True`
returns only reshaped coordinate vectors that can still broadcast together
lazily inside later operations. Set `copy=True` when callers need storage
independent of the returned grid objects. Calling `meshgrid()` with no inputs returns `()`.

Validation and edge cases:

- Each coordinate input must be scalar or one-dimensional after conversion with
  `as_tensor`; higher-rank inputs raise `ValueError`.
- Scalar inputs are promoted to length-one coordinates.
- `indexing` must be either `"xy"` or `"ij"`; invalid strings raise
  `ValueError`, and non-string values raise `TypeError`.
- `sparse` and `copy` must be booleans.
- Empty coordinate vectors are supported. Dense grids involving empty vectors
  follow the same zero-sized broadcast behavior as `broadcast_to`.

Example:

```python
import minitensor as mt

x = mt.Tensor([1.0, 2.0, 3.0])
y = mt.Tensor([10.0, 20.0])

grid_x, grid_y = mt.meshgrid(x, y)
assert grid_x.shape == grid_y.shape == (2, 3)

sparse_x, sparse_y = mt.meshgrid(x, y, indexing="ij", sparse=True)
assert sparse_x.shape == (3, 1)
assert sparse_y.shape == (1, 2)

(singleton,) = mt.meshgrid(5.0, copy=True)
assert singleton.shape == (1,)
```

`atleast_1d(*inputs)`, `atleast_2d(*inputs)`, and `atleast_3d(*inputs)` raise
each input to at least that rank, returning MiniTensor tensors.
Existing `Tensor` inputs are preserved when they already satisfy the requested
rank; lower-rank inputs use lightweight reshape/unsqueeze operations. Supplying
one input returns a single `Tensor`, while supplying multiple inputs returns a
tuple of tensors in the same order.

Shape rules and validation:

- `atleast_1d` reshapes scalar inputs to `(1,)` and leaves rank-1-or-higher
  tensors unchanged.
- `atleast_2d` reshapes scalars to `(1, 1)`, promotes vectors to row tensors of
  shape `(1, N)`, and leaves matrices and higher-rank tensors unchanged.
- `atleast_3d` reshapes scalars to `(1, 1, 1)`, promotes vectors to
  `(1, N, 1)`, appends one trailing singleton dimension to matrices, and leaves
  rank-3-or-higher tensors unchanged.
- Empty vectors and matrices follow the same shape rules, for example
  `atleast_2d(mt.Tensor([])).shape == (1, 0)`.
- Calling any `atleast_*` helper without inputs raises `TypeError`.

Example:

```python
import minitensor as mt

scalar = mt.atleast_1d(3.5)
row = mt.atleast_2d(mt.Tensor([1.0, 2.0, 3.0]))
matrix_3d = mt.atleast_3d(mt.Tensor([[1.0, 2.0], [3.0, 4.0]]))
first, second = mt.atleast_3d(1.0, mt.zeros(0, 2))

assert scalar.shape == (1,)
assert row.shape == (1, 3)
assert matrix_3d.shape == (2, 2, 1)
assert first.shape == (1, 1, 1)
assert second.shape == (0, 2, 1)
```

### Compatibility tensor module

`minitensor.tensor` is a lightweight compatibility module populated by the
Python package. It exposes `Tensor`, the top-level tensor creation helpers,
`get_default_dtype()`, `set_default_dtype()`, `manual_seed()`, and the
`default_dtype(...)` context manager. Prefer top-level imports in new examples,
but keep this module in mind when maintaining older code that imports from
`minitensor.tensor`.

### Custom operations (Python API)

The custom-ops system is exposed at the top level:

- `register_custom_op(name, forward, backward=None, num_inputs=1)`
- `execute_custom_op_py(name, inputs)`
- `is_custom_op_registered_py(name)`
- `list_custom_ops_py()`
- `register_example_custom_ops()`
- `unregister_custom_op_py(name)`

`register_custom_op` is the extension point: an operation the library does not
have becomes one it does, participating in autograd on the same terms as a
built-in one, with no Rust toolchain and no rebuild.

`forward` is called with the input tensors as positional arguments and returns
a tensor. `backward`, when given, is called with `(grad_output, inputs, output)`
-- the incoming gradient, a tuple of the saved inputs, and the saved output --
and returns one gradient per input: a bare tensor when there is one input,
otherwise a sequence, in which `None` means no gradient flows to that input.

Whether you write a `backward` decides which of two things you get, and they
are the only two a caller can sensibly mean:

- **Without one**, the forward is recorded like any other Python function and
  the operation differentiates by composition. Use this when the forward is
  ordinary tensor code and its own derivative is the one you want.
- **With one**, the forward runs with gradient recording *off* and the gradient
  is whatever `backward` says. Use this when the true derivative is not the
  useful one -- a straight-through estimator through a step function, say,
  whose real gradient is zero everywhere -- or when you can write the
  derivative more cheaply or more stably than the chain rule would derive it.

```python
import minitensor as mt


# A straight-through estimator: the true derivative of a step is zero
# everywhere, so the backward hands back the identity instead.
def step(x):
    return (x > 0.0).astype("float64")


mt.register_custom_op("step_through", step, lambda grad, inputs, output: grad)

x = mt.Tensor([-1.0, 0.5, 2.0], dtype="float64", requires_grad=True)
mt.execute_custom_op_py("step_through", [x]).sum().backward()
print(x.grad.tolist())  # [1.0, 1.0, 1.0]

mt.clear_autograd_graph()
mt.unregister_custom_op_py("step_through")
```

A gradient whose shape or dtype does not match its input is refused rather than
accumulated into a buffer it does not fit, a tensor given at two positions takes
the gradients of both, and an exception raised inside either callable is
reported with its own message, so a traceback from your own code is what you
see. An input that did not ask for a gradient does not get one: the backward is
written for the operation and answers for every input, but a frozen input's
answer is discarded, exactly as a built-in operation would discard it.

### `minitensor.autograd.Function`

`register_custom_op` files an operation under a name, which is what you want
when the whole program reaches for it. `Function` is the other case: an
operation belonging to one call site, whose backward needs to remember
something its own forward computed.

```python
import minitensor as mt
from minitensor.autograd import Function


class Clamp(Function):
    @staticmethod
    def forward(ctx, x, low, high):
        ctx.save_for_backward(x)
        ctx.low, ctx.high = low, high
        return x.clip(low, high)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        inside = (x > ctx.low) & (x < ctx.high)
        return grad_output * inside.astype("float64"), None, None


x = mt.Tensor([-2.0, 0.0, 2.0], dtype="float64", requires_grad=True)
Clamp.apply(x, -1.0, 1.0).sum().backward()
print(x.grad.tolist())
```

```text
[0.0, 1.0, 0.0]
```

`apply(*args)` takes tensors and non-tensors alike and hands all of them to
`forward`, after the `ctx`. Only the tensors become graph inputs, so `backward`
may return one gradient per argument -- `None` in the non-tensor positions, the
way it reads at the call site -- or one per tensor argument; both are
unambiguous and both are accepted. There is one output: an operation producing
several is expressible as several operations, and the node this compiles to
carries one tensor.

The two modes are the two `register_custom_op` offers, picked the same way. A
subclass that writes a `backward` gets a forward that runs with recording off
and a gradient that is whatever the backward returns; one that writes only a
`forward` gets a recorded forward that differentiates by composition.

| On `ctx` | |
| --- | --- |
| `save_for_backward(*tensors)` | Keep tensors for the backward. Stored, not copied -- a tensor shares its storage, so this costs a refcount and keeping the buffer alive. |
| `saved_tensors` | What the forward saved, in order. Asking without having saved raises rather than answering an empty tuple, which would look like a saved nothing. |
| `needs_input_grad` | One flag per positional argument of `apply`, `True` where that argument is a tensor wanting a gradient. Use it to skip work whose result is discarded. |
| anything else | A `ctx` takes arbitrary attributes. The bounds of a clamp or the axis of a reduction are as much a part of what a backward needs as the tensors are. |

Each `apply` builds its own node and its own `ctx`, which is what makes the
example above correct when two clamps with different bounds are live at once --
the backward reads the bounds its own forward saw, not whichever call ran last.
Nothing is registered and no name is invented: an operation used once has
nobody to look it up, so a name for it would be a global string chosen to be
unique and a hash lookup on every call to get back what the caller is already
holding.

### Domain kernels (`minitensor.kernels`)

`minitensor.kernels` holds operations a general array library has no reason to
carry and a specialised one cannot do without. Each would otherwise be written
as a chain of eight or twenty tensor calls, where every link allocates a full
intermediate that nothing wants; as one kernel it allocates its answer and
nothing else, and its derivative is a closed form rather than a chain of
recorded nodes.

They come in two kinds, and the difference is a judgement about where the
saving is. `soft_assignment` is an `autograd.Function` in ordinary Python: its
forward is two calls and the whole saving is in the backward, so it is here as
much to be read as to be used -- a worked example of the extension path above,
in the same handful of lines you would write for your own. The finance and
quantum kernels are native, because neither fusion survives being composed in
Python whatever the backward looks like.

#### Clustering

| Function | |
| --- | --- |
| `soft_assignment(points, centroids, temperature=1.0)` | `softmax_k(-||x_n - c_k||^2 / 2T)` -- the responsibility of each centroid for each point, `[n, d]` and `[k, d]` in, `[n, k]` out with every row summing to one. A hard assignment has a derivative of zero almost everywhere and none at all on the boundaries, so a loss computed through one tells an optimizer nothing about where the centroids should move; this is the differentiable stand-in, approaching the hard answer as `temperature` falls and the uniform one as it rises. A non-positive temperature is refused. |

The backward is written against the `[n, k]` responsibilities rather than
composed out of the forward's pieces, which is the point of the kernel: the
composed form keeps the `[n, k, d]` difference tensor alive for the backward
pass -- `d` times the memory of the answer -- where the derivative needs only
the responsibilities and the inputs. The forward avoids the same tensor through
`||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2`, two reductions and a matmul.

```python
import minitensor as mt

points = mt.randn([256, 16], requires_grad=True)
centroids = mt.randn([8, 16], requires_grad=True)

responsibilities = mt.kernels.soft_assignment(points, centroids, temperature=0.5)
# A clustering loss: how far each point is from where its responsibilities put
# it. Both arguments take a gradient, so the centroids are trainable.
loss = ((points - responsibilities.matmul(centroids)) ** 2).sum()
loss.backward()
```

#### Quantitative finance

| Function | |
| --- | --- |
| `black_scholes(spot, strike, rate, vol, time, kind="call")` | The European option price, elementwise. All five arguments are tensors of one shape and dtype; broadcasting is yours to arrange with `expand`, because guessing which of five operands was meant to be the scalar is how a book quietly gets priced against the wrong strike. `kind` is `"call"` or `"put"`. |
| `implied_volatility(price, spot, strike, rate, time, kind="call", tolerance=1e-10, max_iterations=100)` | The volatility reproducing an observed price, by Newton on vega bracketed by a bisection. NaN where no volatility does -- a quote below intrinsic value, or above the spot -- because there is no answer and a clamped bound would look like one. Where *many* do, see the note below. |

This is the one place where automatic differentiation and the domain want the
same object: **the Greeks are the partial derivatives of the price.** After a
backward pass `spot.grad` is delta, `vol.grad` is vega, `rate.grad` is rho, and
`strike.grad` and `time.grad` are the other two. One pass computes `d1`, `d2`
and the discount factor; all five Greeks are read off them, where the composed
form would recompute `d1` in each of five separate gradient chains.

`implied_volatility` carries no gradient and does not need one: by the implicit
function theorem `dsigma/dprice = 1 / vega`, so evaluating `black_scholes` at
the recovered volatility gives it exactly, through a recorded operation.
Differentiating the Newton iteration would differentiate the solver instead.

`tolerance` bounds the **price**, not the volatility, which matters more than it
sounds. The volatility is pinned to about `tolerance / vega`, and where vega
underflows it is not pinned at all: a deep in-the-money call one month out is
worth its intrinsic value to the last bit of a double. At `S=300, K=100, r=0.05,
T=0.1` the volatilities 0.05, 0.1 and 0.2 all price to exactly
`200.49875208073178`, with vega at 0.2 equal to `1.66e-65`, so the first iterate
already meets the tolerance and what comes back is the `0.2` the search starts
from -- a correct inverse, a useless one, and one that does not look useless. No
vega threshold is imposed to catch it, because any threshold also refuses quotes
that are legitimately informative; the same gradient that gives you vega tells
you whether to trust the answer.

At `sigma * sqrt(T) == 0` the formula is `0 * inf`; the limit is the intrinsic
value, which is what comes back. Its derivative is a step, and at exactly
`S == K e^{-rT}` there is none -- a subgradient of zero is returned, the same
convention `relu` uses at the origin.

```python
import minitensor as mt

spot = mt.Tensor([100.0], dtype="float64", requires_grad=True)
strike = mt.Tensor([100.0], dtype="float64")
rate = mt.Tensor([0.05], dtype="float64")
vol = mt.Tensor([0.2], dtype="float64", requires_grad=True)
time = mt.Tensor([1.0], dtype="float64")

price = mt.kernels.black_scholes(spot, strike, rate, vol, time, "call")
price.sum().backward()

print(f"{float(price.item()):.4f}")
print(f"delta {float(spot.grad.item()):.4f}  vega {float(vol.grad.item()):.4f}")
mt.clear_autograd_graph()
```

```text
10.4506
delta 0.6368  vega 37.5240
```

#### Quantum-inspired state vectors

A state over `q` qubits is `2**q` complex amplitudes, held as a real tensor
shaped `(..., 2**q, 2)` with the last axis carrying `(real, imaginary)` --
interleaved, because both halves of an amplitude are always used together.
Leading axes are a batch, so an ensemble evolves in one call.

| Function | |
| --- | --- |
| `apply_gate(state, gate, qubit)` | One single-qubit gate, counting qubits from the low index bit. `gate` is a name -- `"h"`, `"x"`, `"z"` -- or eight reals giving an arbitrary `[[a, b], [c, d]]` as `[a.real, a.imag, b.real, b.imag, c.real, c.imag, d.real, d.imag]`. |
| `probabilities(state)` | `|amplitude|**2` per basis state; `(..., 2**q)` out. |
| `prefix_trace(state, keep)` | Marginal probabilities of the first `keep` qubits in reading order -- the most significant bits of the index, so qubits `q - 1` down to `q - keep` in the numbering `apply_gate` uses; `(..., 2**keep)` out. |
| `expect_z(state, qubit)` | `<Z_q>`: `+1` for certainly `|0>`, `-1` for certainly `|1>`, the probability difference in between. |

Applying a gate touches every amplitude once, in pairs whose indices differ only
in the target bit -- a butterfly, the same access pattern as one radix-2 FFT
stage. There is no elementwise way to say it: the composed form reshapes,
slices, multiplies and concatenates, moving numbers between two halves of one
buffer through several full copies of it.

Gate application is linear, so its derivative is the **adjoint** gate applied to
the incoming gradient -- the same butterfly run with `U†`, saving nothing from
the forward pass. A long circuit therefore costs no tape memory beyond its
states. The gate itself is a constant: a trainable rotation is better
differentiated through its angle than through its four entries.

```python
import minitensor as mt

# |00>, then a Hadamard on qubit 0.
state = mt.Tensor(
    [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype="float64"
)
state = mt.kernels.apply_gate(state, "h", 0)

print([round(p, 4) for p in mt.kernels.probabilities(state).tolist()])
print(round(float(mt.kernels.expect_z(state, 0).item()), 6))
# The prefix is the most significant qubit, qubit 1, which is still |0>.
print([round(p, 4) for p in mt.kernels.prefix_trace(state, 1).tolist()])
```

```text
[0.5, 0.5, 0.0, 0.0]
0.0
[1.0, 0.0]
```

## 2) Tensor creation API

Every creation helper is available as either `mt.<name>(...)` or
`Tensor.<name>(...)`.

Each `*_like` form copies the source tensor's shape, dtype, device *and*
`requires_grad` — so `zeros_like(parameter)` is itself trainable. Pass
`requires_grad=` explicitly to say otherwise:

```python
import minitensor as mt

parameter = mt.zeros(3, requires_grad=True)
print(mt.zeros_like(parameter).requires_grad)                      # True
print(mt.zeros_like(parameter, requires_grad=False).requires_grad)  # False
```

The result is a leaf either way: it is built from the source's *metadata*, not
its values, so nothing flows back to the source through it.

### Random + distribution-based

- `rand`, `rand_like`
- `randn`, `randn_like`
- `truncated_normal`, `truncated_normal_like`
- `uniform`, `uniform_like`
- `randint`, `randint_like` — `randint(low, high, *shape)`, or `randint(high, *shape)`
  for `[0, high)`; the shape may follow as separate ints or as one sequence, so
  `randint(5, (3,))` is `randint(0, 5, (3,))`
- `randperm`

### Initialization schemes

- `xavier_uniform`, `xavier_uniform_like`
- `xavier_normal`, `xavier_normal_like`
- `he_uniform`, `he_uniform_like`
- `he_normal`, `he_normal_like`
- `lecun_uniform`, `lecun_uniform_like`
- `lecun_normal`, `lecun_normal_like`

### Deterministic / structured

- `zeros`, `zeros_like`
- `ones`, `ones_like`
- `empty`, `empty_like`
- `full`, `full_like`
- `eye`
- `arange`
- `linspace`
- `logspace`

`linspace`, `logspace` and `geomspace` with `steps=0` give an empty tensor, as
`arange(1, 0)` does; with no `dtype` they give the default one. Point `i` of a
`linspace` is the exact `(start * (steps - 1 - i) + end * i) / (steps - 1)`
rounded once to the `dtype`: `linspace(0, 1, 11)` holds `0.3`, not the
`0.30000000000000004` that `start + i * step` rounds to, and the points are in
order, symmetric wherever the exact ones are -- the middle of `linspace(-1, 1,
3)` is `0.0` -- and finite between finite ends whose difference overflows. The
two ends are the given ones. `logspace` raises `base` to those points. At an
integer `dtype` each point is the exact one rounded to the nearest integer, a
half away from zero -- `linspace(0, 10, 5, dtype="int64")` is `[0, 3, 5, 8,
10]` -- where `astype` of the float points would truncate them to `[0, 2, 5,
7, 10]`, and an int64 point past 2^53 is the integer itself rather than the
float64 nearest it.

`arange` and `full` are typed by what they are given unless `dtype=` names
one, as the constructors are: `arange(5)` counts in `int64`, and only a float
bound or step gives the default float; `full(shape, 7)` is `int64`,
`full(shape, True)` is `bool` and `full(shape, 0.5)` the default float. At the
default float `arange(2**24 + 1)` could not hold its own last value. The stop
is never part of an `arange`, however the step rounds: `arange(1, 1.3, 0.1)`
is `[1.0, 1.1, 1.2]`, and integer bounds are counted exactly, so
`arange(2**62, 2**62 + 2)` has its two values at any dtype. With a float
bound or step, value `i` is the exact `start + i * step` rounded once to the
dtype -- truncated towards zero at an integer one, as a float converted to an
integer is -- where the product rounded first and then the sum, and a fifth
of the values of an ordinary `arange` were an ulp off; the stop is excluded
against those same values.

### NumPy interop

- `from_numpy(array)` — copies the array's data
- `from_numpy_shared(array)` — shares the array's memory; writes to either side
  are visible through the other
- `as_tensor(data, dtype=None, device=None, requires_grad=None, copy=False)`

#### What dtype a constructor gives

Every constructor types the tensor by the data it is given, unless `dtype=`
names one:

| Data | dtype when `dtype=` is omitted |
| --- | --- |
| a tensor or a NumPy array | its own; an array dtype the engine does not carry widens to the nearest one that holds it exactly (`uint8` and `int16` to `int32`, `uint32` to `int64`, `float16` to `float32`) |
| Python ints | `int64` |
| Python bools | `bool` |
| Python floats, or floats mixed with ints | the default float (`float32` unless changed with `set_default_dtype`) |

`Tensor`, `tensor`, `as_tensor` and `from_numpy` all follow it, so
`Tensor(np.arange(3))` is `int64` and a float64 array keeps every digit
whichever of them it goes through. A tensor handed to `Tensor` or `tensor` is
copied whole -- shape, values, and dtype unless one is named -- into a new tensor
outside the source's autograd graph. Only floating point tensors can require a
gradient, so `Tensor([1, 2, 3], requires_grad=True)` is refused with a message
saying so; write the values as floats or pass `dtype="float32"`.

```python
import numpy as np

import minitensor as mt

mt.manual_seed(0)  # make the random helpers reproducible

# Deterministic / structured
print(mt.zeros(2, 3).shape, mt.ones(2).tolist(), mt.eye(3).shape)
print(mt.arange(0.0, 1.0, 0.25).tolist())
print(mt.linspace(0.0, 1.0, 3).tolist())
print(mt.full((2,), 7.0).tolist())

# Random + initialization schemes (shapes are deterministic; values are not)
print(mt.randn(2, 3).shape, mt.rand(4).shape)
print(mt.xavier_uniform(4, 4).shape, mt.he_normal(3, 3).shape)

# `*_like` variants copy shape/dtype/device from an existing tensor
base = mt.zeros(2, 2)
print(mt.ones_like(base).tolist(), mt.randn_like(base).shape)

# NumPy interop
array = np.array([1.0, 2.0, 3.0], dtype="float32")
print(mt.from_numpy(array).tolist())
print(mt.as_tensor([1, 2, 3], dtype="float32").tolist())
```

```text
Shape([2, 3]) [1.0, 1.0] Shape([3, 3])
[0.0, 0.25, 0.5, 0.75]
[0.0, 0.5, 1.0]
[7.0, 7.0]
Shape([2, 3]) Shape([4])
Shape([4, 4]) Shape([3, 3])
[[1.0, 1.0], [1.0, 1.0]] Shape([2, 2])
[1.0, 2.0, 3.0]
[1.0, 2.0, 3.0]
```

`from_numpy_shared` is the zero-copy import, and the counterpart of
`numpy.asarray(tensor)` going the other way. The tensor holds a reference to
the array, so the buffer outlives it, and the two see each other's writes, those
of in-place operators and of a training step into a running buffer among them:

```python
import numpy as np

import minitensor as mt

array = np.arange(6, dtype=np.float32)
shared = mt.Tensor.from_numpy_shared(array)
copied = mt.Tensor.from_numpy(array)

array[0] = 42.0
print(float(np.asarray(shared)[0]), float(np.asarray(copied)[0]))
```

```text
42.0 0.0
```

That mutual visibility is the point of asking and also the hazard: writing to
the array changes what every tensor derived from it reads, including operands a
backward pass has saved. A write into the tensor spares those, as it does for
any tensor: while another one shares the storage -- a `detach`, or an operand
saved so -- a tensor that asks for no gradient is given storage of its own by
it, and no longer shares the array's. `from_numpy` is the one to reach for
unless you have a reason.

Sharing across threads needs the same care as sharing one NumPy buffer between
threads. NumPy releases the GIL inside its own kernels, so a NumPy operation
writing the array on one thread while a tensor operation reads it on another
is a data race; keep writes to a shared array off threads that are using its
tensors at the same time.

The array must be C-contiguous, in native byte order, aligned, writeable, and
float32, float64, int32 or int64. Anything else raises rather than quietly
copying — a caller who asked to share should find out at the call, not later
through a write that went nowhere. A read-only array is refused because in-place
tensor operations write the memory it shares. A bool array is refused because
NumPy bools may hold any byte (`np.array([2], np.uint8).view(bool)` is an
ordinary array) and the engine's may hold only 0 and 1; `from_numpy` copies it
and reads every non-zero byte as true.

#### The buffer protocol

Tensors also export through the Python buffer protocol, which reaches what does
not speak NumPy — `memoryview`, `numpy.frombuffer`, libraries taking raw
frames. Read-only, for the same reason `__array_interface__` is read-only:

```python
import minitensor as mt

with memoryview(mt.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float64")) as view:
    print(view.shape, view.format, view.readonly)
    print(view.tolist())
```

```text
(2, 2) d True
[[1.0, 2.0], [3.0, 4.0]]
```

## 3) Tensor properties & conversion helpers

Frequently used tensor properties (accessed without parentheses):

- `tensor.shape` -- a `Shape` object that compares equal to the equivalent tuple
- `tensor.dtype` -- dtype name, e.g. `"float32"`
- `tensor.device` -- device name, e.g. `"cpu"`
- `tensor.requires_grad` -- whether autograd tracks this tensor
- `tensor.grad` -- accumulated gradient, or `None`. Assignable: `None` clears
  it, and a tensor of the same shape and dtype replaces it, so a backward pass
  accumulates onto it and an optimizer steps with it
- `tensor.size` -- total number of elements
- `tensor.strides`, `tensor.itemsize`, `tensor.nbytes` -- layout and storage size

Rank and element count are **methods**, so they must be called:

- `tensor.ndim()` -- number of dimensions
- `tensor.numel()` -- number of elements (same value as the `size` property)

```{warning}
`ndim` and `numel` are methods, not properties. Writing `tensor.ndim == 2`
compares a bound method against an integer and is always `False`; use
`tensor.ndim() == 2`.
```

Conversion helpers:

- `tensor.numpy()` → NumPy array (a copy, writeable)
- `numpy.asarray(tensor)` → NumPy array (**no copy**, read-only — see below)
- `tensor.item()` → Python scalar (for 0-d tensors)
- `tensor.tolist()` → Python list
- `tensor.astype(dtype)` → dtype conversion. It is a cast, and narrows as one:
  a float becoming an integer truncates towards zero and saturates at the
  dtype's limits, NaN becoming 0, so `inf` gives the largest int and `3e9`
  as int32 gives `2147483647`; a wider integer becoming a narrower one keeps
  its low bits, so `2**40` as int32 is `0`; and anything becoming `bool` is
  `True` wherever it is non-zero, NaN included. Where a value that does not
  fit should be an error, check the range before casting.
- `float(tensor)` / `int(tensor)` → Python scalar (one-element tensors only;
  `int` truncates, bool converts to 1/0)

### Reading a tensor without copying it

`numpy.asarray(tensor)` comes back pointing at the tensor's own memory. Every
tensor is contiguous and row-major, which is exactly what an array header
describes, so there is nothing to rearrange and nothing to allocate: a 64MB
tensor crosses in microseconds where `.numpy()` takes milliseconds. The array
holds the tensor's *storage* for as long as it lives, not merely the tensor, so
the buffer cannot be freed underneath it even if the tensor later moves to a
different one.

A tensor offers two protocols for this — `__array_interface__` and the buffer
protocol — and NumPy picks the buffer one, so `view.base` is a `memoryview`
whose `.obj` is the tensor. `__array_interface__` is there for libraries that
look for it by name, and its `data` entry is a read-only `memoryview` of the
tensor rather than a bare address, so an array built from it holds the storage
in the same way. Either route, nothing is freed while the array is reachable.

```python
import numpy as np
import minitensor as mt

t = mt.Tensor([[1.0, 2.0], [3.0, 4.0]])
view = np.asarray(t)

print(view.flags.writeable, view.base.obj is t)
print(np.shares_memory(view, np.asarray(t)))
```

```text
False True
True
```

The buffer protocol is what makes the same memory reachable from things that
have never heard of NumPy:

```python
import minitensor as mt

t = mt.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float64")
with memoryview(t) as view:
    print(view.shape, view.format, view.readonly)
    print(view.tolist())
```

```text
(2, 2) d True
[[1.0, 2.0], [3.0, 4.0]]
```

The array is **read-only**, and not as a nicety: several tensors can share one
buffer — `detach`, `reshape`, a no-op `astype` — and each of them is supposed
to have its own values, so a NumPy array writing into that buffer would change
all of them at once. When you want something to write into, ask for a copy:
`numpy.array(tensor)` and `tensor.numpy()` both give one, and both are
writeable. Asking `numpy.asarray` for a different dtype also
copies, because a conversion has to.

An in-place operation on the tensor is the other direction of the same sharing.
A live view holds the buffer, so the tensor never holds it alone while one
exists: an in-place write copies first, and the view keeps the values it was
taken with. The exception is a leaf that requires a gradient — a parameter —
whose in-place updates are written into the shared buffer on purpose so that
every handle to it sees them; a view of a parameter follows its updates.

Values only. Nothing flows back to the tensor through a NumPy array, which is
what `.numpy()` has always meant too.

`astype` between two float dtypes is differentiable: a cast is the identity on
values, so the gradient passes straight through and comes back at whatever
precision the input was held in. That is what lets a parameter be kept in one
precision and used in another:

```python
import minitensor as mt

weights = mt.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float64", requires_grad=True)
batch = mt.Tensor([[1.0], [1.0]], dtype="float32")

weights.astype("float32").matmul(batch).sum().backward()
print(mt.get_gradient(weights).dtype)   # float64 -- the parameter's own precision
```

Mixed-dtype arithmetic back-propagates to both sides as well:
`float32_tensor * float64_tensor` is a float64, and each operand takes a
gradient of its own dtype. The float32's is the float32 nearest its exact value,
rounded once: narrowed from the float64 nearest that value, one lying halfway
between two float32s would lose which side of it the exact value is on. So a
float32 parameter trains against float64 data whatever comes before the two
meet, its uses at either width add up, and an optimizer steps it at its own
precision.

An integer operand takes the float operand's width (`int64 + float32` is
`float32`, not `float64`): widening would double the memory and halve the speed
of any expression that mixes an index tensor into an activation. A Python float
has no width of its own, so beside an integer tensor the integer's decides, the
way it does for `/`: `int64_tensor + 0.5` is `float64`, where float32 would
round every value past 2^24 before the add, and `int32_tensor + 0.5` is the
default float. A list of Python floats follows the same rule. `/` always
produces a float. Between two integers it widens the way every operation with a
real answer does -- `int32 / int32` is `float32` and `int64 / int64` is
`float64`, the width `mean` gives -- so `x.sum() / len(x)` and `x.mean()` agree.
`hypot`, `atan2` and the other binary maths that answer in reals follow `/`.
A `bool` operand promotes to whatever it is paired with.

Whatever width the result takes, an integer operand is not rounded to it
first. `+`, `-`, `*`, `/`, `//`, `%` and `fmod` between an integer and a float,
and `/` between two integers, compute the exact result and round it once to the
result's dtype. Rounding the integer first and the result again was each time
within half an ulp and together not: `16777217 + 16777218.0` in float32 came out
`33554432.0` where the exact sum rounds to `33554436.0`, a third of int32
quotients were an ulp off, and an int64 nanosecond timestamp past 2^53 lost its
last digits to `% 1e9`. A Python int beside a float tensor is read the same
way when the tensor's dtype cannot hold it, so `float32_x + 16777217` adds
`16777217`, as `float32_x == 16777217` compares with it; an int the dtype holds
reads the same either way. A Python float beside a float tensor is still read at
that tensor's width, as below. Int32s, float32s, and int64s within 2^53 are
exact in float64, where the operation's exact error rounds the result to odd and
the one narrowing to float32 is then correct; an int64 past 2^53 is carried in
integer arithmetic.

The unary functions with a real answer -- `exp`, `log`, `sin`, `tanh`, `erf`,
the activations and the special functions among them -- take an int32
argument the same way: widened to float64, where it is exact, and the exact
value rounded to float32 once. The float64 result is the float nearest that
value, so its float32 is the right one except where the float64 lies exactly
halfway between two float32s, and there the exact value's float32 is taken.
Cast instead, a value rounded onto a halfway point from one side went to the
even neighbour: of the seven int32s whose sine or cosine lands on one, three
came out a float32 ulp out.

The gradients of `*` and `/` round once as well. A factor broadcast against the
other gathers, at each of its elements, the dot of the incoming gradient with the
other factor over the positions it was read at; a divisor -- one value at all of
them -- minus that dot with the numerator over its square, `-Σ g x / y^2`, and
elementwise `-g x / y^2`; and a numerator broadcast against the divisor, the sum
of the incoming gradient over it, `Σ g / y`. Each is the float nearest its exact
value -- a sum of quotients, which can lie exactly halfway between two floats,
taken as one fraction over the product of its divisors' odd parts where a bound
cannot say, and so going to the even one. Each term had been rounded and the
terms then added: a broadcast weight's gradient over 64 rows was up to 8.4 ulps
out in float32 and 3.7 in float64, and a divisor's own up to 1.5. The other
operand may be an integer, or a float32 beside a float64 gradient, and is read
exactly: an integer too long for one float of the gradient's width -- an int32
past 2^24 beside float32, an int64 past 2^53 -- as the floats that sum to it,
where it had been rounded and the products then summed rounded.

So do the gradients of `logaddexp`, `logaddexp2`, `hypot`, `xlogy`, `atan2` and
`**` in an operand they broadcast. Each of its elements gathers the incoming
gradient times the op's slope at every position it was read at, and that sum is
the float nearest its exact value: each term a pair of floats within a bound,
the pairs carried and the total rounded once, and where the bound cannot say,
every term taken to more digits until it can, a rational one exactly. `xlogy`'s
in `other`, one value over those positions, is the exact `Σ g input` over it. A
NaN or an infinity among the terms makes the sum the float sum of those. Each
term had been rounded and the terms then added, and a third to a half of the
sums came out an ulp or more off. A float32 operand beside an integer, which the
op reads in float64, has each gradient -- broadcast or not -- rounded once to
float32 from its exact value, where the float64 sum had been narrowed.

Comparisons do not promote. They answer in booleans, so there is no result
width to keep narrow, and an integer against a float is compared exactly: an
int32 `20_000_001` is not equal to `20_000_000.0`, though the two are the same
float32, and an int64 above 2^53 is not equal to the float64 below it. The
operators, the functional forms, `isclose`, `allclose`, `array_equal`, `isin`
and the membership tests behind `intersect1d` and `setdiff1d` all follow this.
A Python number beside an integer tensor is read at full width for a
comparison -- `int32_tensor < 2**40` is `True` rather than refused -- and a
Python int, or a list of them, is the exact integer it names beside a float
tensor too: `float32_tensor == [16_777_217]` is `False` for a float32 holding
`16777216.0`. That holds past int64 as well, where no tensor can hold the int:
`int64_tensor < 2**63` is `True` throughout, and a float64 holding `2.0**64`
is not equal to `2**64 + 1`. A Python float beside a float tensor is read at that tensor's
width, so `x == 0.1` asks about the float nearest `0.1` at the precision `x` is
held in.

The same promotion applies to the operations that *join* values rather than
combine them arithmetically -- `cat`, `stack`, `hstack`, `vstack`, `dstack`,
`column_stack`, `append`, `insert`, `ediff1d`, `union1d`, `setxor1d`,
`convolve` and `correlate` all take their operands to the common dtype, so
joining integers with floats never truncates a value the caller passed. One
exception, for its own reason:

- `intersect1d` and `setdiff1d` keep the *left* operand's dtype, because every
  value they report comes from it. Promoting could lose one (an `int64`
  against a `float32` would land in `float32`), where keeping it cannot. The
  membership test behind them is exact, as every comparison is, so which
  values are reported does not depend on the dtype they are reported in.

`convolve` and `correlate` answer in `float64` for an integer input, each
overlap the float64 nearest its exact sum, which holds every integer input
below 2^53 exactly.

A Python number or list handed to any operation -- an operator, a function
of two or three operands on any side of it (`pow(2, x)`, `atan2([0.1], x)`,
`lerp(x, y, 0.1)`), a join, a search, a membership test, `einsum`, `where`, a
value written with `copy_` -- carries no dtype, so it is typed by what it
stands beside. Beside a tensor or
an array it takes that operand's width by the rules above: `append(float64_x,
0.1)` joins the float64 `0.1`, `insert(int32_x, 1, 7)` stays `int32` as
`int32_x + 7` does, and `searchsorted(float64_x, [0.1])` looks for the float64
`0.1`. Beside several typed operands it takes the width they promote to. On
its own it is typed by what it holds, as `as_tensor` types it -- integers as
`int64`, booleans as `bool`, floats at the default float -- and an array
keeps its own dtype, so `cummax([1, 3, 2])` is `int64` and a `float64` array
stays `float64`. A value the width cannot hold is refused rather than widened:
`int32_x + [2**40]` raises as `int32_x + 2**40` does, since a result's dtype
follows from its operands' dtypes, never from the values in them.

Whether an operation accepts a boolean operand is decided by that promoted
dtype, not by the operands. `-`, `//` and `%` have no boolean result to land
in, so they are rejected when *both* sides are `bool`, and accepted for every mixed pair, where the mask promotes and the operation is
ordinary arithmetic (`counts - mask`). `**` is not among them: every result of
`x ** y` on booleans is itself a boolean (`0 ** 0` is 1), so two booleans give a
boolean. The ordered comparisons `lt`, `le`, `gt`
and `ge` accept booleans with `False < True`, the same ordering `minimum` and
`maximum` apply to them.

`//` and `%` by zero raise for an integer pair and give `inf`/`nan` for a float
one. An integer dtype has no infinity to land in, so there is no answer to give
— answering 0 would be a value the arithmetic does not support. A `bool` divisor is the same rule seen through a mask: `x // mask`
raises exactly when the mask has a `False` in it.

`**` raises integers to integer powers, and the answer is the true power taken
modulo the dtype's width — a chain of wrapping multiplications. A *negative* integer exponent has no integer answer at all and is
refused rather than rounded; cast the base to a float for that. `matmul` and
the products built on it (`mm`, `mv`, `bmm`, `inner`, `tensordot`, `einsum`)
and `solve` make one exception to the promotion rule: two floats of different
widths are refused rather than met at the wider, because a float32 activation
against a float64 weight silently widened is a performance cliff rather than a
convenience, and the error names the cast. An integer or bool operand has no
float width to protect, so it takes the other's dtype as it does in
arithmetic: `arange(6).reshape(2, 3) @ weights` is a float product.

Casting to `int32`, `int64` or `bool` returns a tensor with
`requires_grad=False`. Those dtypes cannot carry a gradient, and reporting
`True` for one would describe a tensor that looks tracked and then contributes
nothing to a backward pass.

Python numeric protocol: tensors support `+`, `-`, `*`, `/`, `//`, `%`, `@`,
`**`, unary `-`/`+`, `abs()`, `~` (bool/int only), the comparison operators,
and the in-place forms (`+=`, `-=`, …), with scalars accepted on either side.
`divmod`, `round(t)` and `round(t, n)` work elementwise.

The in-place forms write into the tensor rather than binding the name to a new
one, so every handle on it sees the change: `y = x; y += 1` updates `x`, and
`for p in model.parameters(): p -= lr * p.grad` updates the model. The write
keeps the tensor's dtype and shape, and a result that would change either is
refused by name -- an int64 tensor cannot hold `x / 2` and `x += row` cannot
turn a row into a matrix -- where `x = x / 2` gives the new tensor it
describes. A leaf that requires a gradient is updated untracked, as any write
into a parameter is, inside `no_grad()` or out of it; a write into a tensor a
pending backward pass still needs is refused, as assignment is.

A one-element tensor also stands in for its value: `float(t)`, `int(t)` (exact
for an integer tensor, truncating for a float one), `bool(t)`, and a format
spec such as `f"{loss:.4f}"`. An integer or bool one is an index, so it can
subscript a list or size a `range`. Iterating walks the first axis, each row
keeping its place in the graph; a 0-d tensor refuses iteration as it refuses
`len`. `t == x` with an `x` that cannot become a tensor -- `None`, a string --
is `False` rather than an error, so a tensor can be searched for in a list.

```python
import minitensor as mt

t = mt.Tensor([[1.5, 2.5], [3.5, 4.5]], requires_grad=True)

print(t.shape, t.dtype, t.device, t.requires_grad)
print(t.ndim(), t.numel(), t.size)          # methods vs property
print(t.shape == (2, 2))                    # Shape compares equal to a tuple
print(t.tolist(), t.astype("float64").dtype)
print(float(t[0][0]), int(mt.Tensor([2.7])))  # int() truncates

doubled = (t * 2 + 1).numpy()               # operators return tensors
print(doubled.tolist())
```

```text
Shape([2, 2]) float32 cpu True
2 4 4
True
[[1.5, 2.5], [3.5, 4.5]] float64
1.5 2
[[4.0, 6.0], [8.0, 10.0]]
```

### Copying and pickling

A tensor pickles as a copy of its values and its `requires_grad` flag, which is
what lets it cross to a worker process and back, and what `copy.copy` and
`copy.deepcopy` use. It comes back as a new leaf on the CPU with the same
values, dtype and shape; what produced it and its `.grad` are not carried,
because both belong to the run they were recorded in.

```python
import copy
import pickle

import minitensor as mt

weight = mt.Tensor([1.0, 2.0], requires_grad=True)
(weight * 3.0).sum().backward()

restored = pickle.loads(pickle.dumps(weight))
print(restored.numpy().tolist(), restored.requires_grad, restored.grad is None)

twin = copy.deepcopy(weight)
twin[0] = 9.0
print(weight.numpy().tolist(), twin.numpy().tolist())
```

```text
[1.0, 2.0] True True
[1.0, 2.0] [9.0, 2.0]
```

`copy.deepcopy(layer)` gives an independent layer of the same class: every
parameter and buffer in storage of its own, so training either one, or
running a training-mode forward through a BatchNorm in either, leaves the
other alone. That is what a frozen target network or a running weight average
kept beside a model needs. A copy made inside `no_grad()` keeps its parameters
trainable.

Layers pickle, and `copy.copy` them, the same way: every keyword a layer's
constructor takes reads back under its own name -- `conv.stride`,
`conv.padding` (`"same"` for a layer built that way), `norm.momentum`,
`gelu.approximate` -- so a layer is rebuilt from the constructor call that
made it and given its state dict, its training mode and whether it was frozen.
A `Sequential` is rebuilt from its children, named as they were. Every copy is
independent, `copy.copy` included: a layer's parameters belong to it, and two
layers cannot share them. `module.save(path)` remains the way to keep only the
weights.

## 4) Tensor instance methods

The following instance methods are exercised by the test suite and are available
on `Tensor` objects (many also have functional/top-level equivalents):

```{note}
The axis argument is spelled `dim`, and keeping it is `keepdim`, everywhere --
`ptp`, `compress`, `delete`, `expand_dims`, `trim_zeros`, `array_split` and the
rest included. One name for one thing; the only exceptions are the names that
say which word they want -- the method
`swapaxes` (against `swapdims`), and the free functions `take_along_axis` and
`put_along_axis`.
Reductions accept a list there as well as an integer, so `dim` stays singular
even when it takes several.
```

A reduction takes as many axes as you give it, with one exception, and the
exception is not a list of op names: **a reduction that reports an index takes
a single axis**, because an index names a position along one axis and there is
no position to report over several. So `max`, `min`, `median`, `mode`,
`argmax`, `argmin` and their NaN-aware forms take one `dim` -- ten in all, and
they say so rather than failing an integer conversion if given more. Every
other reduction takes any number: `sum`, `mean`, `prod`, `var`, `std`, `norm`,
`logsumexp`, `all`, `any`, `count_nonzero`, `amax`, `amin`, `ptp`, `average`,
`quantile`, `percentile`, `nanmedian`, and the NaN-aware forms of each. That
is the whole reason `amax` exists alongside `max`, and why `nanmedian` can do
what `median` cannot.

Several axes are *gathered* and reduced together, not reduced one after
another. The values agree either way; the gradients do not. `amax` over both
axes of `[[3, 3], [3, 1]]` has three tied maxima and gives each a third, where
reducing axis by axis would split within each axis first and hand out a
quarter, a quarter and a half. Naming every axis is the same request as leaving
`dim` out, and a repeated axis is reduced once. An empty list is another
request: it names no axis, and each element is then a slice of its own. `sum`,
`mean`, `prod`, `amax`, `amin` and `logsumexp` give it back, in the dtype they
answer in -- the sum of an int32 is an int64 there too, and its mean a float32
-- `norm` its magnitude, and `var` and `std` what they give for a single value;
`nansum` gives zero for a NaN and `nanprod` one, as for any slice of nothing
else. A negative zero stays one in all but `norm`, `var` and `std`, and
`logsumexp`, whose `log(exp(-0))` is the logarithm of one, `+0`.

A 0-d tensor has no axis to name, so naming one is refused; without a `dim`,
and with an empty list, its one element is the slice. What reads a slice in
order -- `sort`, `argsort`, `topk`, `median`, `nanmedian`, the quantiles and
the percentiles -- gives that slice an axis, which is 0 or -1. `mode` and
`kthvalue` refuse a 0-d tensor.

Two things hold wherever a `dim` appears, and
`tests/test_dim_and_keepdim_invariants.py` sweeps the whole surface for both
rather than leaving them to each op: a negative `dim` names the axis
`dim + ndim` does, and `keepdim=True` differs from `keepdim=False` by exactly
the one axis, so squeezing it out of the first gives the second. The
exceptions are the ops whose `dim` is not an axis of the input at all:
`unsqueeze`, `expand_dims` and `stack` count against the output, which has one
axis more, and `lexsort` counts against one key, which has one fewer. All four
count a negative `dim` from the end of that tensor.

### Shape and layout

- `reshape`, `view`, `transpose`, `permute`
- `movedim`, `moveaxis`, `swapaxes`, `swapdims`
- `squeeze`, `unsqueeze`, `expand`
- `flatten`, `ravel`

`squeeze(dim)` on an axis that is not length 1 returns the tensor unchanged
instead of raising. `dim` may also be a sequence of axes, each dropped if it is
length 1 and kept otherwise, an axis named twice counting once. `squeeze()` with
no argument drops every length-1 axis.

`narrow(dim, start, length)` takes `length` entries from `start`, which counts
back from the end of the axis when negative, as an index does.

### Splitting an axis

- `split(split_size_or_sections, dim=0)` cuts into pieces of `size` each, the last one
  shorter if the axis does not divide evenly, or into explicitly given sizes.
- `chunk(sections, dim)` cuts into `sections` pieces of equal size.
- `split_with_sections(sections, dim)` takes the sizes explicitly. They have
  to sum to the length of the axis: a short list used to return a prefix and
  drop the rest silently.

`chunk` requires the axis length to be a multiple of `sections` and raises
otherwise, rather than shortening the last piece or returning fewer pieces
than asked for; use `split` when the axis may not divide evenly. All three round-trip through `cat` along the same
dimension, including for a zero-length axis, which yields one empty piece.

### Indexing & reordering

- `index_select`, `gather`, `narrow`
- `scatter(dim, index, src)`, `scatter_add(dim, index, src)`
- `scatter_reduce(input, dim, index, src, reduce, include_self=True)`
- `flip`, `roll`

`scatter` and `scatter_add` write into a copy of the tensor at the positions
named by `index`, overwriting and accumulating respectively. `index` and `src`
must have the same shape, and must match the tensor on every axis except `dim` —
the same rule `gather` uses, which makes `scatter_add` its adjoint:
`<gather(x, i), v>` equals `<x, zeros.scatter_add(i, v)>` for every `x` and `v`.

Duplicate indices are the interesting case, and the two behave differently:

- `scatter_add` accumulates every value addressed at a destination, which is
  what makes it the natural spelling for segment sums and embedding-style
  gradient accumulation. A float destination is the value nearest the exact
  sum of what it held and everything addressed to it, rounded once: added one
  at a time, it took a rounding for each value past the first and depended on
  the order they arrived in. So the result does not depend on that order, nor
  on how the work was split across threads.
- `scatter` keeps the last write. The order is defined rather than left to
  scheduling, and the gradient follows it —
  a source element whose value was overwritten receives exactly zero, as does
  an input slot that was written over.

`scatter_add` is not defined for boolean tensors, since bool has no addition.

`scatter_reduce(input, dim, index, src, reduce, include_self=True)` is the
general form the two of them are cases of. `reduce` is `"sum"`, `"prod"`,
`"amax"`, `"amin"` or `"mean"`; `scatter` is replacement and `scatter_add` is
summation, and they keep their own names because those two are what most callers
want.

`include_self` decides whether a destination's existing value takes part in the
reduction. With it off, a written destination starts from the reduction's
identity — zero for a sum, one for a product, an infinity for an extremum —
rather than from what it held, so a sum without it is of what arrived alone and
the destination's own value takes no gradient there. It changes nothing for
replacement, which overwrites either way. A destination *nothing* writes to
keeps its value regardless: it is not seeded, not averaged, and not reduced.

A float `"sum"` or `"mean"` is rounded once at each destination, as
`scatter_add` is: the exact sum of what arrives, with the destination's own
value when it takes part, and for a mean that sum over the count -- where the
sum was rounded at each value and the mean divided it and rounded again. What
is built on them follows: `index_add`, an accumulating `put`, `fold`, and
`embedding_bag`'s `"sum"` and `"mean"`. A destination one value arrives at is
one addition, as it always was, and one that comes to exactly zero is `-0` only
where every value added to it is, as for `sum` and `mean`. Where each value is scaled first --
`index_add`'s `alpha`, read at the tensor's width as a literal beside it is,
and `embedding_bag`'s `per_sample_weights` -- the sum is of the exact
products: each product's rounding is itself a float, and is scattered beside
the rounded product. Rounding each product and then their sum had put a
third of the destinations an ulp or more out.

A float `"prod"` is rounded once at each destination too: the value nearest
the exact product of what arrives, with the destination's own value when it
takes part, as `prod` is. Multiplied in one at a time, it took a rounding for
each value, and a running product that passed either end of the range on the
way stayed there -- `1e200 * 1e200 * 1e-300` came out infinite where the
product is `1e100`. A zero or an infinity among the factors makes a zero or an
infinity signed by the parity of the negative ones, and a `NaN`, or a zero
and an infinity together, `NaN`.

The gradients that are sums of the entries reading one position are rounded
once the same way: `gather`'s, `index_select`'s and so an embedding's where a
row is looked up several times, `repeat_interleave`'s, and that of a value
broadcast into an assignment.

`"mean"` over an integer tensor is refused rather than truncated. Every other
reduction works on integers.

All of them are differentiable. `"amax"`/`"amin"` route each destination's
gradient to the contributor that won it, with a tie going to the first — the
rule `cummax` and `cummin` follow too.

The reductions split on whether they report an index. `max(dim)`, `min(dim)`,
their NaN-aware forms and `median(dim)` send the whole gradient to the element
their index names, so the value, the index and the gradient all identify the
same element. `amax`, `amin` and `nanmedian` report no index and divide a tie's
gradient evenly among the elements that tied — the mean subgradient, each share
the float nearest the gradient over their number. The elements a reduction did
not read take nothing, an infinite gradient included; a `NaN` value was read
from the slice's `NaN`s, which share its gradient, unless the reduction leaves
`NaN` out, when it read nothing and nothing takes a gradient. `mode` is not differentiable at all.
`"mean"` divides by the same count the forward divided by. `"prod"` gives
each contribution the product of every other contribution to its destination,
the destination's own value among them where it takes part: the float nearest
the exact product, as `prod`'s slopes are, with a zero, an infinity or a NaN
among the others making theirs as multiplying them out does. It was the
product of them all over the contribution, which rounded twice, made NaN of an
infinite contribution's slope, and took every slope out of the range with a
product that left it -- two contributions of `1e300` had slopes of infinity
where each is the other.

```python
import minitensor as mt

counts = mt.Tensor([[0.0, 0.0, 0.0]])
index = mt.Tensor([[0, 0, 2]], dtype="int64")
updates = mt.Tensor([[1.0, 2.0, 3.0]])
print(counts.scatter(1, index, updates).tolist())
print(counts.scatter_add(1, index, updates).tolist())
```

```text
[[2.0, 0.0, 3.0]]
[[3.0, 0.0, 3.0]]
```

Assignment (`t[key] = value`) writes in place. Whether another handle on the
same tensor sees the write follows the rule every in-place operation here uses:

- A **live handle on a leaf parameter** — what `layer.parameters()` and the
  `weight`/`bias` getters return — shares the layer's storage, so assigning to
  one updates the layer. This is the same path optimizers use to apply their
  steps.
- An **explicit copy** never aliases. `clone()` deep-copies, `detach()` yields a
  non-gradient tensor, and a reshape or any other view carries a `grad_fn`; all
  three copy on write, so assigning to them leaves the original untouched.

`load_state_dict` remains the tidier way to set a whole module's parameters.

An assignment is recorded for autograd when a gradient has to pass through it.
Into a tensor computed from others, or with a value that requires a gradient,
`t[key] = value` makes `t` a new tensor holding the written values. The
gradient reaching it goes to the value where the value was written -- summed
where one element was broadcast to several positions, and to the last write
where a position was named twice -- and to the old `t` everywhere else, so the
positions the write replaced pass nothing back to what computed them. Anything
computed from `t` before the assignment keeps the old values. `copy_` of a
value that requires a gradient is recorded the same way. A leaf that requires
a gradient is written in place and not recorded, which is how a parameter is
set, and so is any assignment made inside `no_grad()`.

```python
import minitensor as mt

x = mt.Tensor([1.0, 2.0, 3.0], requires_grad=True)
v = mt.Tensor([10.0], requires_grad=True)
y = x * 2
y[1:] = v  # broadcast to both positions, and recorded
(y * y).sum().backward()
print(y.tolist(), x.grad.tolist(), v.grad.tolist())
```

```text
[2.0, 10.0, 10.0] [8.0, 0.0, 0.0] [40.0]
```

`__getitem__` supports basic indexing (ints, slices with positive steps,
`None`/`np.newaxis`, and `...`/Ellipsis) plus these advanced forms:

Whatever the form, a subscript reads into a new tensor: every tensor here owns
contiguous storage, so `t[0]` and `t[1:]` are copies rather than windows onto
`t`. Writing into one changes the copy and leaves `t` as it was -- `t[0][1] = v`
assigns into a temporary that is then discarded. Write through a single
subscript instead, `t[0, 1] = v`, which assigns into `t` itself.

- **Boolean masks** — `t[mask]` where the mask's shape equals `t`'s leading
  `mask.ndim` dimensions selects the trailing blocks: a full-shape mask
  yields a 1-D tensor of elements, a 1-D mask over a matrix yields rows,
  and a 0-d mask adds a leading axis. Masks may be bool tensors, bool
  ndarrays, or (nested) lists of bools, and selection is differentiable.
- **Integer lists** — `t[[2, 0, -1]]` (or a 1-D int ndarray/tensor) selects
  rows along dim 0 with negative-index wrapping.
- **One advanced index anywhere in the subscript** — `t[:, idx]`,
  `t[1:3, idx]`, `t[..., idx]`, `t[i, 1, idx]` and `t[:, mask]` select along
  the axis the index is written on, mixed freely with ints, slices, `None`
  and `...`. The index may be a list, an int ndarray, an int tensor or a bool
  mask; positions wrap negatively against *that* axis, and an index array
  of two dimensions or more puts both of its axes where the one axis was
  (`t[:, [[0, 2], [1, 1]]]` on a `(2, 3, 4)` tensor gives `(2, 2, 2, 4)`).
  A mask of two dimensions or more covers as many axes, starting where it is
  written, and must match their shape: `t[:, m]` with a `(3, 4)` mask over a
  `(2, 3, 4, 5)` tensor gives `(2, m.sum(), 5)`, and `t[m, ...]` is `t[m]`.
  This is `index_select` along that axis and is differentiable, so a repeated
  position accumulates its gradient.

  A bool is not a position. `t[True]`, `t[:, False]` and `t[[1, True]]` are
  refused rather than read as `t[1]`, `t[:, 0]` and `t[[1, 1]]`; a mask is a
  bool tensor, array or list.

  Two advanced indices in one subscript are refused by name: they could mean
  pairing up elementwise — `t[[0, 1], [1, 2]]` as two elements, which is
  [`gather`](#indexing--reordering) — or a 2×2 block. Index one axis at a time
  when the outer product is what was meant.

`__setitem__` takes the same forms. `t[mask] = value` writes `value` -- a
scalar or anything broadcastable to the selection shape `[n_true] + trailing`
-- into the positions the mask selects, and `t[:, idx] = value` and its
relatives write into the positions the advanced index names. The value is
lined up against the whole selection and each position takes its share, so a
value that stops short of the indexed axis is repeated across it and one that
spans it is split; a position named twice keeps the last write.
Writes go through the tensor's storage, so assigning to a parameter reaches
the layer, and a value read from the target (`t[:, [0, 1]] = t[:, [1, 0]]`) is
read before anything is written. Values given as Python scalars or lists are
cast to the tensor's dtype; a tensor of another dtype is refused rather than
promoted, whichever form the subscript takes, and the error says which
conversion to make. Into an integer tensor a Python number has to fit: an int
outside the dtype's range is refused, and so is a float with no integer to
truncate to -- NaN, an infinity, or one out of range -- with the same
`OverflowError` here as from `fill_`, `full`, `full_like`, `new_full` and the
constructors. Any other float truncates.

Assignment through a basic subscript broadcasts the same way, matching the
value against the selection right-aligned: each of the value's dimensions must
equal the selection's or be `1`, and extra leading dimensions of the value must
be `1`. A value whose *shape* does not broadcast is rejected even when it holds
the right number of elements — `t[0] = m` with `m` shaped `(4, 3)` into a
`(3, 4)` selection raises rather than storing `m`'s elements row-major.

A **negative slice step** is rejected — `t[::-1]` raises
rather than reversing. Use `flip`, which reverses every requested axis in one
pass, and follow it with a positive stride if the step was not `-1`:

```python
import minitensor as mt

t = mt.Tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]])

print(t.flip(1).tolist())        # what t[:, ::-1] would give
print(t.flip(1)[:, ::2].tolist())  # what t[:, ::-2] would give
```

The error names the axis and spells out the equivalent call, so the
substitution does not have to be worked out from the rule.

### Distinct values, runs, and the most common one

- `unique(input, return_inverse=False, return_counts=False, return_index=False)`
  — the distinct values, ascending. The input is flattened: this asks which
  values occur, not where. `return_inverse` gives, in the input's shape, the
  position of each element's value in the output, so indexing the output by it
  rebuilds the input. `return_counts` gives how many times each value occurred.
  `return_index` gives where each distinct value *first* occurred in the input —
  the earliest position in its run, since the sort underneath does not keep
  equal values in their original order. With no flags the values come back on
  their own rather than in a one-tuple; with several, the extras always arrive
  in one order (index, inverse, counts) whichever subset was asked for.
- `unique_consecutive(input, return_inverse=False, return_counts=False,
  return_index=False)` — the same, but collapsing only *adjacent* runs and
  sorting nothing, so a value that recurs after something else appears again.
  This is run-length encoding, and it is what `unique` would destroy;
  `return_index` here is where each run started.
- `mode(input, dim=-1, keepdim=False)` — `(values, indices)`: the value
  occurring most often along `dim`, and where it is. A tie goes to the smaller
  value and the index is its *first* position along `dim`. Both are choices — a
  tie has no natural winner and a repeated value has no natural occurrence — so
  both are fixed and tested rather than left to fall out of the sort.

`NaN` needs a rule, and it is worth being explicit because the two obvious
implementations are both wrong in different ways. `NaN` is not
ordered against anything, so a comparison sort over raw floating-point order has
no defined result; and `NaN != NaN`, so a run detector over `==` emits every
`NaN` as its own distinct value. Here one comparison puts `NaN` after every
number and calls it equal to itself, so `unique` answers `[1.0, nan]` for
`[nan, 1.0, nan]`.

Who does the work depends on the dtype and on what is asked for, and was
decided by timing both. Float values, with or without counts, are NumPy's
`unique` on a zero-copy view of the tensor's buffer; anything that needs
positions (`return_index`, `return_inverse`) stays on the engine, which beat
NumPy's stable path by 3-9x, and so do integers, where the engine is 4.6-5.8x
faster. `union1d`, `intersect1d`, `setdiff1d` and `setxor1d` are built from
`unique` either way. Whichever route, the zero and the NaN each stand for the
first member of their group in the input -- `-0.0` and `0.0` are one value, and
NumPy's unstable sort would otherwise leave the sign that is reported to
chance.

None of these is differentiable: `unique` returns a subset of its input and
which subset changes discontinuously as values collide, and `mode` returns a
value that jumps as counts cross.

```python
import minitensor as mt

symbols = mt.Tensor([7.0, 3.0, 7.0, 9.0, 3.0, 7.0])
vocabulary, encoded = mt.unique(symbols, return_inverse=True)
print(vocabulary.numpy())
print(encoded.numpy())

labels = mt.Tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0])
runs, lengths = mt.unique_consecutive(labels, return_counts=True)
print(runs.numpy(), lengths.numpy())
```

```text
[3. 7. 9.]
[1 0 1 2 0 1]
[0. 1. 0.] [3 2 1]
```

### Sorted search, bucketing and histograms

Four operations and one binary search, none of which composes out of the rest of
the library: comparing every value against every boundary is
`O(values × boundaries)` and still leaves the counting to do.

- `searchsorted(sorted_sequence, values, right=False)` — where each value would
  be inserted to keep the sequence sorted, as `int64`. `right` chooses which end
  of a run of equal elements the insertion lands on. A one-dimensional sequence
  is searched by every value; a batched one is matched row for row along its
  last axis. The sequence is *assumed* sorted and never checked, since checking
  costs the linear scan the search exists to avoid. NaN sits where `sort` puts
  it, after every number: a NaN value lands at the first NaN of the sequence,
  or past the last one with `right=True`. The sequence and the values may be of
  different dtypes, and the answer is exact, as every comparison is: `1.5`
  among the integers `[1, 2, 3]` lands at 1, and an int64 past 2^53 among
  float64s lands by its own value rather than the float nearest it.
- `bucketize(input, boundaries, right=False)` — the same call with the arguments
  the other way round, which is the reading that fits when the sequence is a
  fixed set of bucket boundaries.
- `histogram(input, bins=10, range=None, weights=None, density=False)` —
  `(counts, edges)`. `bins` is a count or a one-dimensional tensor of edges. The
  input is flattened; a histogram is a question about a collection of numbers,
  not about their arrangement.
- `histc(input, bins=100, min=0.0, max=0.0)` — counts alone,
  and equal bounds mean "span the data" rather than "an empty range".

A value's bin is the last edge at or below it, decided exactly: an int64 past
2^53 is placed by its own value rather than the float nearest it, and a range
taken from int64 data is widened outward to the floats that enclose it, so
the largest value is never left out. A range whose ends are finite but whose
span is not, such as `(-1e308, 1e308)`, still gives finite, evenly spaced
edges; each edge is the exact one rounded once, as a `linspace` point is.
Equal-width bins are found by arithmetic and checked against the edges,
so their cost does not grow with the number of bins. With `weights`, each
bin is the float nearest the exact total of its weights.

Two conventions worth stating because they are easy to get backwards. Values
outside the outermost edges are **dropped, not clamped** — clamping would pile
everything below the range into the first bin, which is a different answer. And
the last bin is **closed on the right** while every other bin is half-open,
without which the largest value in the data would fall out of its own histogram.

None of these is differentiable, and not for convenience: the result is an index
or a count, an integer that moves in jumps as a value crosses a boundary. There
is no derivative to report, so they return `int64` (or `float64` counts) and
detach.

```python
import minitensor as mt

table = mt.Tensor([0.0, 1.0, 2.0, 3.0])
print(mt.searchsorted(table, mt.Tensor([-1.0, 1.0, 2.5, 9.0])).numpy())
print(mt.searchsorted(table, mt.Tensor([1.0]), right=True).numpy())

counts, edges = mt.histogram(mt.Tensor([0.0, 0.5, 1.0]), bins=2, range=(0.0, 1.0))
print(counts.numpy())          # the last bin is closed on the right
```

```text
[0 1 3 4]
[2]
[1. 2.]
```

### Einstein summation

`einsum(equation, *operands)` is one notation for every product-and-sum over
axes. Name each operand's axes with a letter, name the axes the result keeps,
and every axis you do not keep is summed:

```python
import minitensor as mt

a = mt.ones((3, 3))
b = mt.ones((3, 4))
u, v = mt.ones((3,)), mt.ones((4,))
q, k = mt.ones((2, 5, 7, 4)), mt.ones((2, 5, 9, 4))

print(mt.einsum("ij,jk->ik", a, b).shape)           # a matrix product
print(mt.einsum("ij->ji", b).shape)                 # a transpose
print(mt.einsum("ii->i", a).shape)                  # the diagonal
print(mt.einsum("ii", a).shape)                     # the trace: `i` is not kept
print(mt.einsum("i,j->ij", u, v).shape)             # an outer product
print(mt.einsum("ij,ij->", b, b).shape)             # a Frobenius inner product
print(mt.einsum("...ij,...jk->...ik", a, b).shape)  # batched over leading axes
print(mt.einsum("bhqd,bhkd->bhqk", q, k).shape)     # attention scores
```

```text
Shape([3, 4])
Shape([4, 3])
Shape([3])
Shape([])
Shape([3, 4])
Shape([])
Shape([3, 4])
Shape([2, 5, 7, 9])
```

The last line is why this exists rather than being a convenience: a contraction
over four axes with two of them batched has no other spelling here, only a chain
of permutes and reshapes the caller has to get right.

Omit `->` and the result keeps every subscript used exactly once, ordered by how
the letters sort, so `"ij,jk"` is a matrix product and `"ii"` is a
trace. `...` stands for any number of leading axes and broadcasts across a rank
mismatch, aligned from the right as broadcasting is everywhere else. A subscript
repeated within one operand takes its diagonal; a size-1 axis broadcasts against
a longer one with the same subscript.

Operands are contracted a pair at a time, each pair permuted into
`(batch, left, contracted)` against `(batch, contracted, right)` and handed to
the same matrix multiply as `matmul` — so `"ij,jk->ik"` never builds the
`i × j × k` intermediate the naive reading would, and runs at the speed of the
matrix product it is. Every step is an operation that already carries a
gradient, so `einsum` is differentiable in every operand without a backward pass
of its own.

### Linear algebra & matrix ops

A float32 factorisation -- `solve`, `inv`, `det`, `slogdet`, `cholesky`,
`cholesky_solve`, `lu`, `lu_factor`, `lu_solve`, `solve_triangular`, `qr`,
`eigh`, `eigvalsh`, `svd`, `svdvals`, and everything built on them -- is carried
in float64, where a float32 matrix is exact, and its results rounded to float32
once. Carried in float32 arithmetic an `eigh` residual was twenty to fifty
times float32's own and an SVD's small singular values three orders less
accurate; now each factor is as near the exact one as float32 holds. The
gradient comes back float32.

Of order two to four, `det` is the float nearest the exact determinant, and
each entry of `solve`'s solution and of `inv` is the float nearest its exact
value -- by Cramer's rule a quotient of two determinants -- in float32 as in
float64: a matrix of whole numbers has a whole-number determinant and its
inverse the nearest floats to the exact fractions, where elimination left
`-0.9999999999999998`, and the inverse of a quarter turn and a translation of
order four is exactly the turn's transpose and the translation turned back. A matrix whose exact determinant is zero is singular,
however elimination would have rounded its last pivot: `det` gives zero,
`slogdet` gives sign zero and `-inf`, and `solve` and `inv` refuse it.
`slogdet` takes its sign from that determinant and its logarithm of it, and
`det`'s gradient is the incoming gradient times each cofactor, rounded once. A
matrix holding a value that is not finite is taken by elimination.

A `dot` and `vecdot`, float32 or float64, are the float nearest the exact sum of
the products -- a `vecdot` whichever axis it contracts and however its operands
broadcast -- and so is each entry of a product with a single row or a single
column: a matrix times a vector, a vector times a matrix, and `a @ b` of two
vectors, which is `dot(a, b)` to the bit. The product of two float32s is exact
in float64, so float32 products are added there with a bound on that sum's
rounding, which settles the float32 answer unless the bound reaches a halfway
point between two float32s; then the sum is carried with its additions' exact
errors. A float64 product is split by a fused multiply-add into the float64
nearest it and that rounding's exact error, and both halves are carried that way
from the start; a float64 dot that cancels to within some `2^-44` of its terms,
which that leaves open, carries the errors of those errors as well. Where the
carried bound cannot decide either, the products are summed exactly. Accumulated
in float32, a float32 matrix times a vector was correctly rounded in one entry
of twenty; added in float64 and narrowed, products that cancelled lost what lay
below float64's last bit, and a float64 sum on a float32 halfway point was
rounded twice -- `1 + 2^-24 + 2^-60` came out `1`. A float64 dot added in lanes
was not the float64 nearest the exact one in nine dots of ten of ordinary data,
and `0.1 * 0.1 + 0.2 * 0.2` was rounded three times. Such a product is a set of
dot products and costs what reading the matrix costs in float32; carried
exactly, a float64 one costs two to three times a plain sum of its products. A
float32 `matmul`, `mm`, `bmm` or `@` with more than one row and column gives
each entry as the float32 nearest its exact dot too, batched or broadcast, its
operands read in the layouts they are stored in, and so do a dense layer and the
gradients these products hand back, and `addmm` and `baddbmm`, whose scaled
product and addend are rounded together once. The operands are widened to
float64, where each product of two float32s is exact, and multiplied there -- by
the installed provider, where there is one -- so each entry is off its exact dot
only by the roundings of its sums: under `k · 2^-53` of the product of its row's
and its column's 2-norms for `k` terms, whatever order they were added in. Where
both ends of that bound narrow to one float32, so does the exact entry; where
they do not -- about one entry in two thousand of ordinary data a thousand deep,
more where an entry cancels far below its terms -- the entry is the exact dot of
its row and column. Accumulated in float32, nine entries in ten of such a
product were other than that float. It costs the float64 product and a pass
either side of it: three and a half times the float32 product it replaces on a
large matrix, and four to five times on a small one or a stack of them.

A float64 `matmul`, `mm`, `bmm` or `@` gives each entry as the float64
nearest its exact dot as well, and so do a float64 dense layer, `addmm`,
`baddbmm` and the gradients these hand back. Float64 has no wider float to
multiply in, so each operand is cut in two: a value's first piece is the
whole multiple nearest it of a power of two between `2^-23` and `2^-22` of
the largest magnitude in its row -- for the right operand, in its column --
and its rest is what that leaves, half that power at most. A dot is taken in
runs of at most 64 terms. Within a run the first pieces' products are whole
multiples of one power of two whose sums stay within `2^53` of it, so the
product of the first pieces is exact in whatever order the kernel adds it;
the two that remain, of the rests by the first pieces and of the values by
the rests, are `2^-23` of it in size at most and are each off by some
`2^-47` of their terms' magnitudes. The runs are added into a pair of
float64s without error, and the pair is narrowed against the bound on what
was rounded, some `2^-69` of the product of the row's and the column's
2-norms. Where that leaves one float64, it is
the entry; where it does not -- one entry in a thousand of ordinary data
sixty deep, one in two hundred a thousand deep, and every one that cancels
far below its terms, as those of a matrix by its inverse do -- the entry is
the exact dot of its row and column. Whole numbers, one-hot rows and zeros
have no rests, so their entries are exact as they stand. Accumulated in
float64, as a matrix product conventionally is, one entry in four of a
product of ordinary random matrices thirty deep was the float64 nearest its
exact dot and one in twelve of one a thousand deep, and the entries of a
matrix by its inverse that should be nothing were a fifth of themselves off
at the median. It costs three of the kernel's products and the passes
between them: five to six and a half times the plain float64 product it
replaces on square matrices from 16 to 1024 wide, three to five on a stack
of small ones, a wide output over a short dot or a dense layer, eight to ten
on an output of a few dozen rows or columns over a long dot -- and forty to
fifty where a product cancels throughout and every entry is its exact dot.
A product of at most twelve rows whose right operand is stored row by row
is not cut at all: each row is taken against every column at once, each
entry carried as `dot` carries one, at one to five times the plain product.

`cross(other, dim=None)` of two float tensors takes each component,
`x * y - z * w`, rounded once, in the wider of the two dtypes. Each product
rounded on its own and then subtracted left only rounding noise where the
products nearly cancel -- the cross product of nearly parallel vectors --
and nearly every such component was wrong. A float32 component is the exact
difference of the exact float64 products, rounded to odd at float64's last
bit and narrowed once; a float64 one splits each product by a fused
multiply-add, settles the four parts with a bound, and takes the products
exactly where the bound cannot say. Integer operands multiply and wrap as
integer arithmetic does.

- `matmul`, `dot`, `bmm`
- `solve`, `inv`, `det`, `slogdet`
- `diagonal`, `trace`, `diag`, `diag_embed`
- `triu`, `tril`
- `matrix_power(input, power)` -- by repeated squaring, so a large exponent
  costs `log2(power)` products rather than `power` of them. Zero gives the
  identity; a negative power inverts the *base* before squaring, since
  inverting the result would invert its condition number too.

`diag` goes both ways: a vector in gives a matrix with it on the diagonal, a matrix
in gives its diagonal. `diagonal` and `diag_embed` are the batched forms that
take an axis pair and an offset, and they are each other's inverse -- and each
other's derivative.

#### Factorisations

Each takes a stack of matrices — anything with two or more dimensions — and
factors every matrix in it. All of them are `float32` or `float64` only.

- `cholesky(input, upper=False)` — `A = L @ L.T` for symmetric positive-definite
  `A`, or `A = U.T @ U` with `upper=True`. Reads only the lower triangle, and
  reports which leading minor failed when the matrix is not positive definite.
- `qr(input, mode="reduced")` — `A = Q @ R` with `Q` orthonormal and `R` upper
  triangular. `mode="complete"` returns a square `Q`; that shape is not
  differentiable when there are more rows than columns, because the extra
  columns are an arbitrary completion of the basis. `mode="r"` returns `R`
  alone with an `[m, 0]` `Q` beside it: `R` falls out of the reduction while
  `Q` has to be built back out of the reflectors afterwards, so skipping it is
  about twice as fast. It is not differentiable either, since the gradient of
  `R` is written in terms of the `Q` it does not compute.
- `eigh(input)` — `(w, V)` for a symmetric matrix, with `w` **ascending** and
  `A @ V == V @ diag(w)`. Reads only the lower triangle.
  `eigvalsh(input)` returns the eigenvalues alone and skips accumulating the
  vectors, which is most of the work.
- `svd(input, full_matrices=True)` — `(U, s, Vh)` with
  `A == U @ diag(s) @ Vh` and `s` **descending** and non-negative. With
  `full_matrices=False` the two orthogonal factors are cut to the `min(m, n)`
  columns that carry a singular value, which is the shape that reconstructs `A`.
  `svdvals(input)` returns the singular values alone, and skips building the
  two factors rather than building and discarding them -- the same values to
  the last bit, several times faster (36ms against 189 at 400 by 400), which
  `matrix_rank`, `cond` and `matrix_norm` at orders `2`, `-2` and `"nuc"`
  all inherit.
- `lu_factor(input)` — `(LU, pivots)`: the packed factorisation of a general
  square matrix, with `L` unit lower triangular strictly below the diagonal and
  `U` on and above it. `pivots` is `int64` and **zero-based**: step `i` exchanged
  row `i` with row `pivots[..., i]`. `lu(input)` spells the same thing out as
  `(P, L, U)` with `A == P @ L @ U`, built from the packed form rather than
  computed separately.

The orders differ on purpose: ascending eigenvalues and descending singular
values are the conventional orders, and the ones callers index into.

The `LU` factors come back detached. A pivoted factorisation's derivative is not
implemented here; `solve`, `det`, `slogdet` and `inv` carry theirs and run this
very factorisation, so they are the differentiable way to ask about a general
square matrix.

#### Solving against a factorisation you already have

- `lu_solve(factors, pivots, rhs)` — solve `A X = B` from what `lu_factor` returned,
  without factorising again. That is the reason the packed form is worth
  keeping: several right-hand sides against one matrix cost one factorisation
  and a pair of substitutions each, rather than a full elimination every time.
- `solve_triangular(a, b, upper=False, left=True, unitriangular=False)` — solve
  `A X = B` for triangular `A`, reading **only** the named triangle. Whatever is
  in the other half is ignored rather than checked, which is what lets a packed
  factorisation be passed straight in. `unitriangular=True` additionally ignores
  the diagonal and treats it as ones. `left=False` solves `X A = B` instead,
  which is the same routine on transposes.
- `cholesky_solve(b, factor, upper=False)` — solve `A X = B` given the Cholesky
  factor of `A` rather than `A` itself. Two triangular solves and nothing else,
  written as exactly that composition, which is why it needs no kernel of its
  own and no gradient of its own.

`solve_triangular` is differentiable in both arguments, and `cholesky_solve`
inherits that by composition. The matrix gradient is zero in the triangle that
was never read — the half that did not touch the answer cannot be told to
change.

`b` may be a matrix of right-hand sides, `(..., n, k)`, or a single vector
written without the trailing one, `(..., n)`, and the result matches whichever
was given.

The batch dimensions broadcast, here and in `solve`, as every other batched
operation's do: one system against a stack of right-hand sides, or a stack of
systems against one, with no `expand` written out. A `b` one rank below the
matrices -- or a single 1-D vector -- ending in `n` is read as vectors when its
batch broadcasts; anything else ending in `(n, k)` is read as matrices. The
gradient reaching a broadcast operand is summed back to the shape it was given.

#### What a decomposition is usually for

Four operations are a singular value decomposition read out a particular way,
and none of them is reachable without one. `inv` and `solve` need a square
non-singular matrix and `qr` needs full column rank; these need nothing.

- `pinv(input, rcond=None)` -- the Moore-Penrose pseudo-inverse, the unique
  matrix satisfying the four Penrose conditions. For an invertible square matrix
  it is the inverse; for anything else it inverts the directions that are
  invertible and sends the rest to zero, which is what makes it the
  least-squares answer rather than a failure.
- `lstsq(a, b, rcond=None)` -- the `x` minimising `||a @ x - b||`, and the one of
  smallest norm when there are many. `b` may be a matrix of right-hand sides or
  a single vector, and the result matches; the batches broadcast, and `b` is
  read as vectors or matrices by the same rule as `solve`'s.
- `matrix_rank(input, tol=None)` -- how many singular values are
  distinguishable from zero, as `int64`. The only numerically meaningful rank
  for inexact entries: a matrix one rounding away from rank three has rank
  three, whatever exact arithmetic on its stored digits would say.
- `cond(input)` -- the 2-norm condition number, the largest singular value over
  the smallest. A singular matrix gives infinity rather than an error, because
  that is the true answer and a caller comparing against a threshold should not
  have to catch it.

They share one tolerance rule. A singular value is never exactly zero in
floating point, so each of these has to decide which ones count, and the answer
is `max(m, n) * eps` relative to the largest -- the accuracy the factorisation
itself offers. `rcond` and `tol` override it, `rcond` relatively and `tol`
absolutely.

`pinv` and `lstsq` are differentiable; `matrix_rank` counts and so is an integer,
and `cond` is a ratio of two extreme singular values whose gradient is a
subgradient at best, so both detach rather than hand back something that looks
differentiable and is not.

```python
import minitensor as mt
import numpy as np

rng = np.random.default_rng(0)
a = mt.Tensor(rng.standard_normal((5, 5)))

# One factorisation, then a solve per right-hand side.
packed, pivots = mt.lu_factor(a)
first = mt.lu_solve(packed, pivots, mt.Tensor(rng.standard_normal((5, 2))))
print(first.numpy().shape)

# The factors spelled out, and the claim they make.
p, l, u = mt.lu(a)
print(bool(np.allclose((p @ l @ u).numpy(), a.numpy())))

# Only the named triangle is read, so the packed form goes straight in.
identity = mt.Tensor(np.eye(5))
below = mt.solve_triangular(packed, identity, unitriangular=True)
print(bool(np.allclose(below.numpy(), np.linalg.inv(np.tril(packed.numpy(), -1) + np.eye(5)))))
```

```text
(5, 2)
True
True
```

```python
import minitensor as mt
import numpy as np

a = mt.Tensor(np.random.default_rng(0).standard_normal((9, 4)))
b = mt.Tensor(np.random.default_rng(1).standard_normal((9,)))

print(mt.matrix_rank(a).item())          # 4
print(mt.lstsq(a, b).numpy().shape)      # (4,)
print(mt.pinv(a).numpy().shape)          # (4, 9) -- the transposed shape
```

```text
4
(4,)
(4, 9)
```

Eigenvectors and singular vectors are determined only up to the sign of each
column, and within a repeated value's subspace only up to a rotation. Nothing
here imposes a convention, so compare what the vectors *do* —
`A @ V == V @ diag(w)`, `V.T @ V == I` — rather than comparing them against
another implementation's elementwise.

That freedom is also where the gradients stop existing. Differentiating the
vectors of a matrix with a repeated eigenvalue or singular value gives
infinities, because any rotation inside the shared subspace is as good and there
is no derivative to report; the *values* stay perfectly well defined there.
`svd` additionally divides by the singular values in the terms that reach
outside the column space, so a rank-deficient **rectangular** matrix has no
vector gradient either — a square one never forms those terms.

```python
import minitensor as mt

a = mt.Tensor([[3.0, 1.0], [0.0, 2.0]], dtype="float64")
u, s, vh = a.svd(full_matrices=False)
print(s.numpy())                                # descending
print(a.allclose(u @ mt.diag_embed(s) @ vh))    # back to a

cov = mt.Tensor([[2.0, 1.0], [1.0, 2.0]], dtype="float64")
w, v = cov.eigh()
print(w.numpy())                          # ascending: [1., 3.]
```

```text
[3.25661654 1.84240298]
True
[1. 3.]
```

### Reductions, statistics, and equality

- `sum`, `mean`, `median`, `nanmedian`, `quantile`, `nanquantile`
  (`nanmedian` and `nanquantile` give NaN for a slice of nothing but NaN)
- `std(dim=None, unbiased=True, keepdim=False)`
- `var(dim=None, unbiased=True, keepdim=False)`
- `nansum`, `nanmean`, `nanmax`, `nanmin`, `nanprod`
- `nanvar(dim=None, unbiased=True, keepdim=False)`, `nanstd(...)`
- `nanargmax(dim=None, keepdim=False)`, `nanargmin(...)`
- `logsumexp`
- `norm(p=2, dim=None, keepdim=False)`
- `isclose(other, rtol=1e-5, atol=1e-8, equal_nan=False)`
- `array_equal(other)`
- `allclose(other, rtol=1e-5, atol=1e-8, equal_nan=False)`

A float `dot` is the float nearest the exact sum of the products; see
*Linear algebra & matrix ops*.

A float32 `sum` and `mean`, over every element, one axis or several, are the
float32 nearest the exact sum and the exact mean, where float32 additions had
put offset data tens of ulps out. They are added in float64 with a bound on
that sum's rounding, which settles the float32 answer unless the bound
reaches a halfway point between two float32s; then the float64 path below
decides. Narrowed from a plain float64 sum, a float32 sum whose values
cancelled across a wide range lost what lay below float64's last bit, and
one whose float64 sum fell on a float32 halfway point rounded twice --
`1 + 2^-24 + 2^-60` came out `1`.

A float64 `sum` and `mean` -- over every element, along one axis, or over
several -- are the float64 nearest the exact sum and the exact mean: each lane
carries its additions' exact errors beside its sum, with a bound on what
adding those leaves out, and where the bound cannot place the result against
a halfway point the values are summed exactly. Pairwise float64 additions had
about half the sums of ordinary data off, by tens of ulps where the values
cancel, and the mean divided that and rounded again; over several axes each
axis rounded its partial sums before the next added them, where now each
output's values are summed as one run. The result does not depend on the
order of the additions, a sum whose running total overflows is
still the exact one when that is in range -- `[max, max, -max]` sums to `max`
-- and the `mean` of integers, over any axes, divides their exact sum once: an
int32 one is the float32 nearest it, and an int64 one the float64.

`nansum` and `nanmean` are `sum` and `mean` of the values that are not NaN,
float32 or float64, in every layout: each the float nearest the exact sum of
those values, or their exact mean. A float64 one had added its values
plainly, and of small tensors with a fifth of their entries NaN two thirds
of the sums over every element came out an ulp or more off. They skip the
input's own NaN entries; a NaN made of `inf + -inf` is the answer and stays,
a slice of nothing but NaN sums to zero, and its mean is NaN.

A sum of nothing but negative zeros is `-0`, over any axes and over none, and
so are their mean and the NaN-skipping forms of both, as a running or a
scattered sum of them is. Any other of these that is exactly zero is `+0`; a
mean too small for its dtype keeps its sign, so that the float32
`mean([-1e-45, 0, 0])` is `-0`. Matrix and dot products, weighted averages and
average pools give `+0` for every exact zero.

A `var` and a `std` -- over every element, along one axis or over several,
float32 or float64 -- are the float nearest the exact variance,
`(N Σx² - (Σx)²) / (N (N - ddof))`, where `ddof` is one when `unbiased` and
zero otherwise, and the float nearest its root. A mean rounded once, deviations
rounded again and squares rounded and summed had put nearly half the float64
variances of short ordinary slices an ulp or more out, and a quarter of the
standard deviations. Now the sum is carried with
its exact error, `c`, the float64 nearest the mean it gives, taken as a
centre, and the exact squares about it carried too; the squares about the
exact mean are those less `N (μ - c)²`, which the carried sum measures well
inside the last place. A bound on what that leaves out settles the answer,
and a slice it cannot settle is formed exactly, in whole numbers. A float32
one is first taken plainly in float64, whose bound settles it unless it
reaches a halfway point between two float32s. Columns are read in place, a
band of them side by side. The squares cannot leave the range: the standard
deviation of `[1e200, -1e200]` is `1.4e200` though its variance is past the
largest float64, and that of the float32s `[1e20, -1e20]` is `1.4e20`.
Constant data has a variance of exactly zero; a NaN or an infinity gives NaN,
as does a slice of a single value when `unbiased`, or of none. A variance over
no axes is so zero, or NaN unbiased: each slice is one element. An integer variance is a
float, float32 for int32 and float64 for int64, taken from the exact sums of
the elements and of their squares, so int64s past `2^53` keep the steps
between them, however far apart they lie: `var([2^53, 2^53 + 1, 2^53 + 2])` is
`1`, and `std([-2^63, 2^63 - 2], unbiased=False)` is `2^63 - 1` rounded once.

The gradient of a variance is `2 g (x - mean) / (N - ddof)`, and a standard
deviation's `g (x - mean) / sqrt((N - ddof) Σ (x - mean)²)`; each is the
float nearest its exact value, `2 g (N x - S) / (N (N - ddof))` or the root
of `g² (N x - S)² / (N (N - ddof) (N Q - S²))` with its sign, for `S` and `Q`
the exact sums of the values and their squares. Taken with the mean rounded
to the dtype, `x - mean` was all rounding for data far from zero against its
spread: float32 values about `3e7` two apart had gradients a third off. Then
the deviation from the exact mean was rounded, and times a factor rounded,
rounded again, and a standard deviation's went through the variance's at
`g / (2 s)` for its rounded root: a quarter of the variances' gradients of
short float64 slices, and half the standard deviations', were an ulp or more
out. Each is now taken as a standardized value is -- the mean and the root
carried as pairs with bounds, and a gradient the bound cannot settle formed
in whole numbers -- in the input's dtype directly. A zero takes the sign of
`g (x - mean)` with an exact deviation of `+0`, or of `x` itself where `x`
and the mean are both zero. A slice whose variance is NaN -- a NaN or an
infinity in it, or a single value when `unbiased` -- has NaN for its gradient,
as does a NaN `g`; a slice whose values are all alike has `g · 0`, the
corner's zero slope for a standard deviation; an infinite `g` gives an
infinity of each deviation's sign, NaN at a zero one; and a NaN that
`nanvar` or `nanstd` skips takes zero.

A float32 `mean` is carried in float64 and rounded once, so it is the float32
nearest the exact mean: the mean of a constant tensor is the constant, where
float32 arithmetic had put the mean of offset data tens of ulps out. A float
`mean` that is itself in range is computed in range: the mean of
`[1e308, 1e308]` is `1e308`.

`nanvar` and `nanstd` are `var` and `std` of the values that are not NaN:
each the float nearest the exact variance of those values, or nearest its
root, in every layout. A float32 one had been carried in float64 and rounded
again to float32, and a float64 one was within a few roundings.

#### Running totals that are not sums

`cumsum(input, dim=None)` and `cumprod(input, dim=None)` accumulate with `+`
and `*`. With no `dim` the tensor is flattened first and the result is a line,
which is what `nancumsum` already did. Three more
accumulate with something else:

- `cummax(input, dim=-1)` and `cummin(input, dim=-1)` return
  `(values, indices)`: the running extremum and the position it came from. A tie
  keeps the *earliest* position, and a `NaN` takes over the running extremum and
  holds it -- including its index, so a later `NaN` does not quietly move the
  index while leaving the value alone. The gradient goes to the winning
  positions, and a value that wins several prefixes takes the exact sum of
  theirs, rounded once.
- `logcumsumexp(input, dim=-1)` is the running `log(sum(exp(x)))`.

Every running sum of a float `cumsum` -- `float32` or `float64`, along any
axis -- is the float nearest the exact sum of the values so far, and so is
every entry of `nancumsum`, of `cumulative_sum` and of the gradient of
`cumsum`, which runs the sum the other way. Each lane carries its running sum
with the exact errors of its additions and a bound on what adding those
leaves out; where the bound cannot place a running sum against a halfway
point, the values so far are summed exactly and the lane carries on from that
sum. A `float64` total rounded at every step drifted from the exact one --
every one of two hundred short runs of ordinary data held a wrong prefix --
and a `float32` total carried in `float64` was rounded again on the way back,
so `[1, 2^-24, 2^-60]` ran to `[1, 1, 1]` rather than `[1, 1, 1 + 2^-23]`. A
total that overflows on the way is the exact one again once it is back in
range -- `[max, max, -max]` runs to `[max, inf, max]` -- and since each
running sum is unique, a long run split across the pool gives the same bits
as one scanned whole.

Every product of a float `prod` -- over every element, along an axis or
over several -- and every running product of a float `cumprod`, `float32` or
`float64`, is the float nearest the exact product of the values so far, and
so is every product of `nanprod` and `nancumprod`, which read NaN as one. A
product multiplied out a factor at a time rounded at every factor: more than
half of two hundred `float64` products of a few factors near one were an ulp
or more out, and a running product drifted further at each step. Each is
carried as a pair with the exponent kept apart and a bound on what the
carrying leaves out; where the bound cannot place a product against a
halfway point it is formed exactly. No partial product leaves the range on
the way, so `[1e200, 1e200, 1e-200, 1e-200]` multiplies to
`0.9999999999999999` -- the float nearest the exact product of those four
doubles, where multiplying out gave `1.0` -- and runs to
`[1e200, inf, 1e200, 0.9999999999999999]`, back in range once its product
is. A NaN factor, or a zero beside an infinity, makes NaN; otherwise a zero
makes a zero and an infinity an infinity, each signed by the count of
negative factors.

The gradient of `prod` gives each element the incoming gradient times the
product of the others in its slice, the float nearest the exact product the
same way, the incoming gradient one more factor of it: the whole product
divided by the element, as it was, rounded twice, and where the whole product
left the range took the slopes with it -- `prod([1e300, 1e300])` had slopes
of infinity and `prod([1e-300, 1e-300])` of zero, where each is the other
factor -- and the product of the others rounded and then times the incoming
gradient rounded again, which left a quarter of float32's slopes an ulp off.
`nanprod`'s is the same with each NaN taken as one, and none passed to it.

The gradient of `logsumexp` gives each element the incoming gradient times
the softmax of its slice, the float nearest the exact product: the softmax
rounded and then times the gradient rounded twice, a quarter of float32's
slopes an ulp off. A slice of `-inf` throughout passes nothing, and the
`+inf`s of a slice share it evenly.

The gradient of `cumprod` gives `x[i]` the float nearest the exact
`Σ_{k ≥ i} g[k] · Π_{j ≤ k, j ≠ i} x[j]`, for `g` the gradient of the
running products: the product of the factors before `i` times the sum
`g[i] + x[i + 1] (g[i + 1] + ...)` taken from the end of the run back, each
carried with its exponent apart and a bound on what its roundings came to,
and formed exactly where the bounds cannot place the slope against a halfway
point. It was the running sum of `g · cumprod` divided by `x[i]`, rounded at
every step, and where a running product left the range the slopes went with
it -- `[1e200, 1e200, 1e-200]` under a gradient of `[0, 0, 1]` had slopes of
NaN where the first two are one. A zero, an infinity or a NaN among the
values makes each slope what multiplying out its terms and adding them makes
it: NaN for a NaN term or infinities of both signs, an infinity, or a zero
that is negative only where every term is.

Every prefix of `logcumsumexp`, `float32` or `float64`, is the float nearest
its exact `log(Σ exp(x))`, and over integers that of the integers themselves.
Folding each value into the rounded running value put a rounding into every
step that every later one kept: of a thousand `float64` prefixes of standard
normals 857 were an ulp or more out, and of a hundred thousand some 99. A
prefix is carried instead as its largest value and the sum of the others'
`exp(x - max)` as a pair of floats, each term taken of the exact difference
and the total rescaled when a larger value comes, with a bound on what the
pairs lost. Where that leaves a prefix in doubt -- one whose logarithm cancels
its largest value, as log-probabilities' do, or lands beside a point halfway
between two floats -- it is formed again to as many bits as settle it. The
result is in the input's dtype, or the one an integer widens to.

The gradient of `logcumsumexp` gives `x[i]` the float nearest
`Σ_{k ≥ i} g[k] s_k(i)`, for `g` the output's gradient and `s_k` the softmax
of the prefix to `k` -- the slope `logsumexp` gives each entry of a slice --
summed from the end of the run back in pairs with a bound, and again to more
bits where that leaves one in doubt. A slope whose terms cancel is so as near
as any other: an exact zero is `+0`, and one too small for the dtype a zero of
its own sign. It was `exp(x + log(Σ g exp(-y)))` of the rounded outputs, its
sums run as logarithms, positive and negative `g` apart and subtracted at the
end: `float64` slopes were tens to thousands of ulps out, and where the two
parts cancelled `float32` ones thousands. Each prefix's slopes follow
softmax at the ends: a prefix holding `+inf` shares its slope among its
infinities, one of `-inf` alone passes none, and one holding a NaN passes NaN.

`logcumsumexp` is not `cumsum` of `exp`, and the difference is the reason it
exists. `exp` of a log-probability underflows to zero long before a real
sequence ends, so the naive reading stops accumulating and reports `-inf` for
everything after that point. Four thousand steps at `-800` is `-inf` everywhere
under `cumsum` of `exp`, and `-800 + log(4000)` here. Accumulating in the log
domain keeps every step representable.

```python
import minitensor as mt
import numpy as np

scores = mt.Tensor([3.0, 1.0, 4.0, 1.0, 5.0], dtype="float64")
values, positions = mt.cummax(scores)
print(values.numpy())
print(positions.numpy())

# A distribution's total is one, so the log of its running total ends at zero.
weights = mt.Tensor(np.log(np.full(2000, 1 / 2000)), dtype="float64")
# `abs` only so the printed sign is stable: the total is one up to the
# rounding of log(1/2000), either side of it.
print(abs(round(float(mt.logcumsumexp(weights).numpy()[-1]), 12)))
```

```text
[3. 3. 4. 4. 5.]
[0 0 2 2 4]
0.0
```

#### What dtype a reduction comes back in

The rule turns on whether a reduction *accumulates*.

`sum`, `nansum`, `prod`, `nanprod`, `cumsum` and `cumprod` build a running
total, so the result can leave the range of the input even when the input is
unremarkable.
These widen a narrow integer to `int64`: `bool` and `int32` inputs come back as
`int64`. Floats are unchanged — `float32` sums in `float32` — because
promoting to `float64` would alter every existing result and double the memory
of the most common reduction in the library.

Reductions that *select* keep the input dtype, because they report a value that
was already there: `max`, `min`, `amax`, `amin`, `sort`, `topk` and the
medians. `argmax` and `argmin` return `int64` positions.

`max(dim=...)` and `min(dim=...)` return `(values, indices)`. `amax`/`amin`
return the values alone, and are cheaper for it: the place of an extremum takes
a search of its own once the value is known. Reducing a 2048x1024 `float32`
matrix along its last axis measured 0.09ms for `amax` against 0.14ms for the
pair, so `t.max(dim=1)[0]` — the obvious way to write "row maxima" — costs
about half as much again as it needs to. `nanamax`/`nanamin` are the
NaN-skipping forms; `amax` and `amin` propagate NaN, as `max` and `min` do.

#### The NaN-skipping statistics

`nanmax`, `nanmin`, `nanamax`, `nanamin`, `nanargmax` and `nanargmin` are the
reductions `max`, `min`, `amax`, `amin`, `argmax` and `argmin` are, told to pass
over a NaN. `nansum`, `nanmean`, `nanvar` and `nanstd` are `sum`, `mean`, `var`
and `std` of the values that are not NaN, each rounded once from the exact
answer, and `nanprod` is `prod` with a NaN read as one. Where little or nothing
is left of a slice:

- `nanmax`, `nanmin`, `nanamax` and `nanamin` give NaN for a slice of nothing
  but NaN; along a `dim`, `nanmax` and `nanmin` name position 0 for it.
- `nanprod(input, dim=None, keepdim=False)` — the product with NaN read as the
  multiplicative identity, so an all-NaN slice gives `1`, exactly as a genuinely
  empty one does.
- `nanvar(input, dim=None, unbiased=True, keepdim=False)` and `nanstd(...)` —
  `var` and `std` of the entries that are not NaN, each the float nearest the
  exact answer. `unbiased` divides by the non-NaN count less one, so a slice
  with a single entry left gives `NaN` and one with none gives `NaN` as well;
  an infinity is not skipped, and gives `NaN` as it does in `var`.
- `nanargmax(input, dim=None, keepdim=False)` and `nanargmin(...)` — the index
  of the largest or smallest entry that is not NaN. A slice of nothing but NaN
  raises: every index it could name points at a NaN, so there is no answer to
  give.

Their gradients are those of the same reductions over the entries they keep.
`nanvar`'s is `var`'s, `2 (x - mean) / (N - ddof)` with the mean and count of
those entries, and exactly zero at a NaN it skipped, so no `0 * NaN` reaches
the chain rule.

`nanargmax` and `nanargmin` reduce one dimension at a time, because they
report an index and an index names a position along one axis. `nanvar`,
`nanstd` and `nanmedian` take as many axes as they are given, like the
reductions they are built from.

`mean` over an integer tensor returns a float: `float32` for `int32`,
`float64` for `int64`. On a `bool` tensor `mean`, `var`, `std`, their
NaN-skipping forms, `norm`, `logsumexp`, `logcumsumexp`, `cummax`, `cummin`,
the quantiles and the percentiles raise a `ValueError` — what they should
return for a mask is a design question rather than an obvious one. So does
`average` without weights, where it is `mean`. With weights, it averages a mask
as zeros and ones. `sort`, `topk`, the medians and the extrema take one, `False`
before `True`: what they return is one of its elements.

The element-wise maths follows the same widening, decided by whether the
answer is an integer:

- **A real answer widens.** `sqrt`, `exp`, `log` and the rest of the
  transcendentals, and `erf`, `lgamma`, `digamma`, `logit`, `sigmoid` and the
  other special functions, take an integer argument by widening it to
  `float32` for `int32` and `float64` for `int64` — the width `mean` widens
  to. That is the result's width: the function sees the exact integer,
  evaluated in float64, which holds every int32, and the result is rounded to
  float32 once. Widened to float32 first, an int32 past 2^24 was rounded
  before the function saw it, and for a periodic function that is not an ulp
  but the wrong answer: `sin(16777217)` is `0.106`, and came out
  `sin(16777216)`, `-0.779`. The binary functions with a real answer
  (`hypot`, `atan2`, `logaddexp`, `logaddexp2`, `copysign`, `xlogy`,
  `heaviside`) and `**` with an integer beside a float do the same.
  `nextafter` is the exception: its answer is a neighbour in the result
  dtype's own grid, so an integer is converted to that dtype first.
- **An integer answer keeps its dtype.** `floor`, `ceil`, `trunc` and `round`
  are the identity on an integer, `frac` is zero on one, and `relu`, `abs` and
  `sign` were already integer-valued. `round` with a negative `decimals`
  rounds to a multiple of a power of ten in the integer dtype, halves going to
  the even multiple, as the float path does — so `round([15, 25], -1)` is
  `[20, 20]`. A value within half a step of the dtype's limit wraps, the same
  rule integer `**` follows.
- **A clamp keeps its dtype when its bounds are whole.** `relu6` and
  `hardtanh` answer with a bound or the value itself, so on an integer the
  answer is an integer — as long as the bounds are. `hardtanh(x, -0.5, 0.5)`
  is a half at both ends, so that widens like everything else. Every other
  unit (`silu`, `selu`, `mish`, `softsign`, `logsigmoid`, `hardsigmoid`,
  `hardswish`, `tanhshrink`, `celu`, `softshrink`, `threshold`) is
  real-valued and widens.
- **The statistics widen too.** `var`, `std`, `nanvar`, `nanstd`, `norm`,
  `logsumexp`, `logcumsumexp`, `quantile`, `nanquantile`, `percentile`,
  `nanpercentile`, `cov`, `corrcoef`, `dist`, `cdist`, `pdist`,
  `pairwise_distance`, `normalize`, `renorm`, `trapezoid` and `histogramdd` all
  answer in real numbers, so an integer argument widens rather than being
  refused. A norm, a distance or a log-sum of integers is that of the integers
  themselves, rounded once, and not of the floats nearest them: rows of
  `int64` past `2^53` that differ by one are a distance of one apart.
  `nanmedian` is the exception that proves the rule: an integer holds no NaN,
  so it is `median`, whose answer is one of the input's own values and stays
  an integer.
- **So do the activations that are not clamps.** `softmax`, `log_softmax`,
  `softmin`, `masked_softmax`, `masked_log_softmax`, `softplus`, `gelu`,
  `elu`, `leaky_relu`, `hardshrink` and `glu` take an integer by widening it,
  as `sigmoid` and `selu` already did. The softmax family shares its mass by
  the integers' exact differences, which past `2^53` the floats nearest them
  do not keep.
- **A `*_like` initializer takes its shape from the reference, not its
  dtype.** `rand_like`, `randn_like`, `uniform_like`, `truncated_normal_like`
  and the six fan initializers fall back to the default float dtype for a
  non-float reference. An explicit `dtype=` is a different argument and an
  integer one is refused: `rand` promises samples from `[0, 1)`, `randn` the
  standard normal and `uniform` samples over `[a, b)`, and no integer dtype
  can hold any of them. `randint` is the integer constructor, and it takes
  its bounds.
- **The layer-shaped ops refuse an integer, together.** `conv1d`, the poolings,
  `layer_norm`, `batch_norm`, `rms_norm`, the losses and
  `scaled_dot_product_attention` take model activations, which are float by
  construction; of the norms only `group_norm` and `instance_norm` take
  integers, answered at the width above and read exactly, those past `2^53` as
  the nearest `float64`. `matmul` is not one of them: an integer matrix product
  is exact, and it stays integer. A loss's *targets* are not activations: they
  may be integers, bools or a float of another width, and meet the predictions
  as arithmetic meets them -- `binary_cross_entropy(p, [1, 0])` is computed at
  `p`'s width, and float32 predictions against float64 targets give a float64
  loss whose gradient comes back as float32.
- **A `bool` is refused either way.** It has no width to widen to, and
  answering for a mask here while `mean` declines to would be worse than not
  answering at all.

The widening is what makes an integer total trustworthy. Accumulation is still
two's-complement once it reaches `int64`, so an extreme input can still wrap,
but the everyday case no longer does: summing pixel values in `0..=255` used to
overflow past about 8.4 million elements.

```python
import minitensor as mt

counts = mt.Tensor([[1, 2], [3, 4]], dtype="int32")
print(counts.sum().dtype, counts.sum().item())

big = mt.full((3,), 2_000_000_000, dtype="int32")
print(big.sum().item())                  # exact, not 1705032704

mask = counts.gt(2)                      # a mask counts into int64 too
print(mask.sum().item(), mask.sum().dtype)
```

```text
int64 10
6000000000
2 int64
```

`norm(p=2, dim=None, keepdim=False)` takes the vector p-norm over `dim`, or over
the flattened tensor when `dim` is `None`. It accepts the same dimension forms as
`sum`. Supported orders are any finite `p > 0`, `float("inf")` (largest
magnitude), `float("-inf")` (smallest magnitude), `0` (count of non-zeros), and
the string `"fro"` as an alias for `p=2`. Finite negative orders raise
`ValueError`.

A few behaviours are worth knowing:

- The p-norm has a corner at the origin, so it has no derivative there. `norm`
  reports a gradient of `0` — the subgradient of least magnitude. Building the same quantity out of `(x * x).sum().sqrt()` yields
  `0 / 0 = NaN` instead, which then spreads to everything downstream. `std` of
  a constant slice, `hypot(0, 0)`, `x ** 0` at `x = 0` and `0 ** y` with
  respect to `y` follow the same rule. For an order below one every entry of
  zero is such a corner, steep without bound on either side, and its gradient
  is `0` too, where `0 * inf` made it NaN. So it is for order `float("-inf")`
  where the smallest magnitude is zero, and for every distance of zero; and
  whatever gradient reaches the corner, as the square root of a norm of zero
  hands on an infinite one.
- A NaN entry makes the norm NaN, and its own slope NaN for every order, as
  `sign` of a NaN is. The other entries' slopes are what the order makes
  them: the 1-norm's are their signs still, those of an infinite order zero,
  as the NaN is what the norm was read from, and any other's NaN, taken over
  the norm. It is the same for the distances' differences.
- The 2-norm is the float nearest the exact `sqrt(sum(x ** 2))`, over any
  set of axes. The squares are summed in float64 with a bound -- plainly for
  float32, whose squares are exact there, and carried with each square's
  exact rounding error for float64 -- that settles the root unless it
  reaches a halfway point; then the exact sum of squares is rooted in whole
  numbers. A float64 norm of rounded squares was not the nearest float64 in
  one case of four. No square leaves the range on the way, so the norm stays
  finite and nonzero wherever it is in range: `mt.Tensor([1e20, 1e20]).norm()`
  returns `1.41e20`, where `(x * x).sum().sqrt()` returns `inf`, and a float64
  norm of `1e200`s or `1e-200`s is rounded once too. Since detecting a
  blow-up is the usual reason to take a norm, saturating exactly then would
  defeat the purpose. Another finite order is the float nearest the exact
  `(sum(|x| ** p)) ** (1 / p)` as well, taken as `m (1 + R) ** (1 / p)` for
  `m` the largest magnitude and `R` the sum of the others' `(|x| / m) ** p`,
  so that no term leaves the range either: each term a pair of floats --
  products of pairs for an order of whole and half numbers, an exponential
  of `p (log |x| - log m)` for any other -- and the norm settled by a bound,
  or where the bound cannot say, taken in whole numbers. Formed as tensor
  operations, each step rounded, two float64 norms in five were not the
  nearest float. Its gradient, `g sign(x) (|x| / N) ** (p - 1)`, is the float
  nearest its exact value too, from the same pairs, where it was `powf` of
  the ratio to the rounded norm, rounded at each step. An infinite entry makes
  the norm infinite, its own slope NaN and the others' their limits.
- The norm of integers, for every order, is the float nearest that of the
  integers themselves, `float32` for `int32` and `float64` for `int64`,
  however large they are.
- The 2-norm's gradient is the float nearest the exact `g * x / N`, `N` the
  exact norm of each slice and `g` the incoming gradient, over any set of
  axes. It was `g * x / n` in the dtype, two roundings against the norm `n`
  itself rounded, and two entries in five were not the nearest float. The
  slice's norm is taken again as a pair from its carried squares, each
  entry settled by a bound, and formed in whole numbers where the bound
  cannot say. Across a slice of zeros the gradient is zero, as above.

```python
import minitensor as mt

grid = mt.Tensor([[3.0, 4.0], [5.0, 12.0]])
print(grid.norm().item())
print(grid.norm(1.0, 1).tolist())
print(grid.norm(float("inf"), 1).tolist())

point = mt.Tensor([3.0, 4.0], requires_grad=True)
point.norm().backward()
print(point.grad.tolist())
```

```text
13.928388595581055
[7.0, 17.0]
[4.0, 12.0]
[0.6000000238418579, 0.800000011920929]
```

`std` and `var` accept the same dimension forms as multi-axis reductions such
as `sum` and `mean`: `None` reduces all axes, an integer reduces one axis, and
a sequence such as a tuple/list reduces multiple axes. Negative axes are
normalized, duplicate axes are treated as a single axis, and invalid axes raise
`IndexError`. `keepdim=True` preserves reduced axes with length one; otherwise
those axes are removed after the reduction. `unbiased=True` applies the sample
variance correction (`N / (N - 1)`) over the total number of reduced elements,
and reductions with one or fewer samples return `NaN` rather than emitting a
Python warning.

### Reducing an empty axis

Whether an empty reduction has an answer depends on whether the operation has
an identity element:

| Operation | Reducing a length-zero axis |
| --- | --- |
| `sum`, `nansum` | `0` |
| `prod`, `nanprod` | `1` |
| `mean`, `nanmean`, `std`, `var`, `nanvar`, `nanstd` | `NaN` (0/0) |
| `logsumexp` | `-inf` (`log 0`) |
| `max`, `min`, `amax`, `amin`, `nanmax`, `nanmin`, `nanamax`, `nanamin`, `argmax`, `argmin`, `nanargmax`, `nanargmin` | raises |
| `median`, `quantile`, `nanquantile` | raises |
| `nanmedian` | `NaN`; raises for an integer tensor |
| `sort`, `argsort` | returns the empty input unchanged |

The extrema raise because they have no identity to fall back on. Returning the
fold identity — which is what they used to do — gives `-inf` for floats and
`iinfo.min` for integers, and the integer case is indistinguishable from a
genuine maximum, since `iinfo.min` is a value a real tensor can hold. `argmax`
returned index `0`, which is not a valid index into an axis with no elements.

Only the **reduced** axis has to be non-empty, so an empty batch still flows
through a reduction over some other axis:

```python
import minitensor as mt
import numpy as np

batch = mt.from_numpy(np.empty((0, 3), dtype=np.float32))

values, indices = batch.max(dim=1)   # each row has 3 elements; there are 0 rows
print(tuple(values.shape), tuple(indices.shape))

try:
    batch.max(dim=0)                 # would need 3 values from 0 elements
except ValueError as exc:
    print(exc)
```

```text
(0,) (0,)
Invalid argument: max() does not support empty tensors
```

With an even number of elements, `median` and `nanmedian` return the
**lower** of the two middle values rather than averaging them. That is what
lets `median(dim=...)` report the
index of the element it selected, and the index always names that element:
with `keepdim=True`, `take_along_dim(x, indices, dim)` gives back the values. A
`NaN` anywhere in a
reduced slice makes that slice's median `NaN`, and the index then names the
first `NaN` in the slice rather than a number it did not return. Use
`quantile(0.5)` / `nanquantile(0.5)` when you want the interpolated
definition, or `nanmedian` to skip `NaN` entirely.

A `quantile` reads its ranks off the float64 nearest `q * (n - 1)`, so that
the `0.1` quantile of eleven values sits on the second of them as the decimal
does, and its `"linear"` value between the two ranks is the float nearest the
exact interpolation at that position, where `lower + (upper - lower) * weight`
rounded the gap, the product and the sum. An integer's elements go into it
whole, those past `2^53` too, and it is rounded once: to `float32` for `int32`,
to `float64` for `int64`.

Its gradient gives the upper rank `g * weight` and the lower `g - g * weight`,
a whole position's one rank the whole of `g`, and no other element anything. An
element that several quantiles are read from takes the float nearest the exact
sum of its shares. Elements that are equal have the ranks `sort` gives them, the
first in the tensor the lowest: of `[0.0, -0.0]` the `0` quantile is `0.0`, the
`1` quantile `-0.0`, and each one's gradient goes to the element it read.
Several `q`, a list or a 1-D tensor of them, stand along a new first axis of the
result, before the axes that are left.

`topk(k, dim=None, largest=True, sorted=True)` gives the `k` largest elements of
each slice along `dim`, the last axis unless named, or the `k` smallest with
`largest=False`, as `(values, indices)`. They come in order, equal ones as they
stand in the tensor, and with `sorted=False` in no particular order. `NaN` is
above every number, as it is to `sort`: first of the largest and last of the
smallest. The gradient goes to the elements chosen. A `k` greater than the
slice is refused.

`nanmedian(dim=None, keepdim=False)` is available as a tensor method,
functional helper, and top-level helper. It ignores `NaN` values in floating
point tensors, and returns `NaN` for all-NaN or empty reduced slices without
emitting a Python warning. An integer tensor holds no `NaN`: its median is one
of its own values and keeps its dtype, and an empty slice of it raises. `dim`
accepts one axis, several, or `None` for all of them; use `keepdim=True` to
preserve the reduced axes with length one.

Example:

```python
import minitensor as mt

x = mt.arange(24, dtype="float32").reshape(2, 3, 4)
channel_var = x.var(dim=(1, 2), unbiased=False, keepdim=True)
row_std = x.std(dim=-1, unbiased=False)

assert channel_var.shape == (2, 1, 1)
assert row_std.shape == (2, 3)
```

### Elementwise math & activation

- `softmax`, `log_softmax`. Each probability and log-probability is the
  float nearest its exact value, float32 or float64, along any axis and
  under a mask. A float32 one is taken in float64 -- each term
  `exp(x - max)` of the exact difference, its total with each addition's
  error carried -- and certified by a bound on what float64 lost; a slice
  with one that bound does not certify, and every float64 one, is taken with
  the terms as pairs of floats, and where those do not settle it in whole
  numbers, as the gradients are. Where the largest entry stands 600 or more
  above the rest, its log-probability `-log1p(R)` and the others'
  probabilities lie below float64's ordinary range, and are taken at `2^1000`
  times themselves, the nearest float down to the subnormals; and an
  `x - max` on a halfway point, beside a logarithm too small for a bound to
  tell from zero but never zero, rounds to the side the logarithm moves it.
  Each took the whole numbers, element by element: a confident float32
  batch of `[4096, 1000]` took 64 s. A float64 probability was up to two ulps
  out, a third of them not the nearest, and a log-probability up to two; a
  float32 log-probability whose `x - max` lay on a float32 halfway point
  lost the logarithm below it to float64's rounding, an ulp out for a tenth
  of the entries of logits spread over hundreds. Rounding the difference
  first put its error into the exponent, `|x - max|` ulps of the answer: a
  float64 probability at a spread of 30 was 24 ulps out, and a float32 one
  down a non-last axis 49; and a float32 term rounded before its quotient
  left a quarter of the probabilities an ulp out. `log_softmax` is
  `(x - max) - log1p(rest)` with `rest` the total less the maximum's own
  term, which is exactly one: taking the logarithm of the whole total and
  subtracting `max + log(total)` cancelled the small part of a confident
  prediction away, and the float32 log-probability of the logits
  `[20, 0 x 999]` came out 7% off -- and `cross_entropy` with it, which is
  now the float32 nearest its value too. `logsumexp` is `max + log1p(rest)`
  the same way, so `logsumexp([0, -20])` is `2.06e-9` rather than 0, and it
  is the float nearest its value, float32 and float64 alike. A float32 one
  is formed in float64 and kept where a bound on its error settles its
  rounding; a float64 one, and a float32 one the bound leaves in doubt, from
  every exponential as a pair of floats, as `logaddexp` is, and where those
  leave it in doubt, in whole numbers. Formed in float64, a float64 value
  rounded its logarithm and then its sum with the maximum, and was an ulp
  out for one slice in sixty of spread-out logits; where the total is near
  one -- log-probabilities, whose exponentials total one less what rounding
  them left -- the logarithm is many times smaller than the maximum it is
  added to, and float64 terms put an ulp of that into it: a float64
  `logsumexp` of normalised log-probabilities was hundreds of millions of
  ulps out. A `logsumexp` takes this
  value over one axis or several, with a gradient wanted or not -- composed
  from `sub`, `exp` and `sum` in the input's dtype, the tracked one was
  1e16 ulps out on normalised log-probabilities -- and its gradient is the
  softmax over the reduced axes, taken in float64 and rounded once.
  `log_softmax`'s gradient, `g_c - p_c G` for `G` the slice's sum of `g`,
  and `masked_log_softmax`'s over each slice's unmasked entries, zero at the
  masked ones, is the float nearest its exact value, from the input: `exp`
  of the rounded output turned its rounding into `|log p|` ulps of `p`, some
  thirty at `p = e^-40`; as `g - p S` the class `nll_loss` puts its gradient
  on took a probability near one from one, and a confident, correct row's
  gradient there was all rounding; and formed in float64 and rounded it was
  still up to 31 ulps out in float64. `softmax`'s gradient, and
  `masked_softmax`'s over each slice's unmasked entries, is the float nearest
  its exact value too: `p_c (g_c - D)` for `D = sum_j p_j g_j`, taken from
  the input rather than the rounded output, with `g` less a reference near
  `D` so that what cancels is exact. Both are formed as pairs of floats with
  a bound and, where that does not settle the answer, in whole numbers from
  the exponentials to as many bits as that takes. Where the largest entry
  stands 600 or more above the rest, a gradient below float64's ordinary
  range -- one another entry's `p_c` carries, or the largest's own against
  the others' sum -- is settled at its own power of two, the nearest float
  down to the subnormals; each took the whole numbers, element by element,
  up to 54 ms a row for a thousand entries. From the rounded output,
  and with `g_c - D` cancelling about the slice's mean gradient, softmax's
  was up to 12.6 ulps out in float32 and 182 in float64. Where a gradient is
  an exact zero it is `+0`, or `-0` where each product `J_jc g_j` it sums is
  a `-0` -- `J_jc = p_j ([j = c] - p_c)` for `softmax` and `[j = c] - p_c`
  for `log_softmax`; an infinite incoming gradient gives the infinity those
  products agree on, and NaN where they do not or one is an infinity times a
  zero.
- `abs`, `sqrt`, `exp`, `log`, `pow`, `matmul` -- `abs`'s gradient is
  `g * sign(x)`: zero at a zero, its corner, and NaN at a NaN. `sqrt`'s,
  `g / (2 sqrt(x))`, is the float nearest the exact product, taken of the
  input: as `g / (2 y)` of the rounded root it rounded twice more and was an
  ulp out for a quarter of inputs. It is infinite at a zero, signed by it,
  zero at infinity and NaN below zero.
- `eq`, `ne`, `lt`, `le`, `gt`, `ge` — free-function forms of the comparison
  methods, returning bool tensors
- `floor_divide`, `remainder`, `fmod`
- `add(input, other, alpha=1)`, `sub(...)`, `mul`, `div(input, other, rounding_mode=None)`,
  `neg` — the operators as free functions, and as methods. `a + b` always
  worked; `mt.add(a, b)` and `a.add(b)` are what most code that moves between
  array libraries actually writes. `alpha` scales the second operand, and
  each float element of `input + alpha * other` is the float nearest the
  exact value, `alpha` read at the result's width as a literal beside it is,
  where the product and the sum each rounded; an integer literal the width
  does not hold is read exactly, as the operators read it. `rounding_mode`
  picks `"floor"` or `"trunc"` instead of the exact quotient.
- `square(input)` — `input * input`, one product rounded once.
- A whole exponent gives the float nearest the exact power, `x ** n` for a
  shared exponent, a tensor of them or one base to many, IEEE's answer at a
  zero, an infinite or a NaN base, and a zero or an infinity, signed, past
  either end of the range: `2` is a product and `-1` a division, and any
  other is a power by squaring with a bound on its rounding, formed exactly
  where the bound cannot say. The transcendental power missed it by an ulp
  one time in forty in float64, and `x * x * x` rounds twice. A tensor of
  exponents that are whole in some places and not in others gives each
  element what its own pair gives, and an integer beside a float32 is rounded
  once to float32 rather than first to float64. `vander` is these powers,
  and its gradient each row's sum of `g k x^(k - 1)`, rounded once.
  `0.5` is the square root, except at `-0` and `-inf`, where the power is `+0`
  and `+inf`.
- Any other exponent gives the float nearest the exact power too. It is
  `e^(y log x)` from pairs of floats, settled by a bound that grows with
  `y log x`; where the bound cannot say, the exact power where it is
  rational -- a power of two, or a float's `2^k`-th root to a whole power,
  which may lie halfway between two floats and goes to the even one -- and
  otherwise the power in whole numbers. A zero, an infinite or a NaN operand
  gives IEEE's answer, `1 ** y` and `x ** 0` are one, `-1` to an infinite
  power is one, and a finite negative base to a power that is not whole is
  NaN. The C library's `pow` put a thousandth of float64 powers an ulp out.
  A float32 power is the float32 nearest the exact one, narrowed from
  float64 and taken from the exact power beside a float32 halfway point, an
  integer beside a float32 included. The gradients, `g y x^(y - 1)` in the
  base and `g x^y log x` in the exponent, are each formed with `g` and
  rounded once, the first exactly where `x^(y - 1)` is rational -- `x ** 2`'s
  `2 x g` and `x ** 3`'s `3 x² g` among them, which may lie halfway between
  two floats -- and both in whole numbers where pairs of floats cannot say;
  a float32 gradient is taken in float64 and narrowed once, and from the
  exact product where the float64 lies on a float32 halfway point. An
  operand broadcast -- a single element, or along any axis -- gathers the
  sum of its slopes over the positions it was read at, and that sum is the
  float nearest its exact value too, each rational term taken exactly; each
  slope had been rounded and the slopes then added. The slope in the
  base is zero where the exponent is zero or `x^(y - 1)` is zero. The slope
  in the exponent is zero at a base of one, and where the power is zero at a
  zero, an infinite or a negative base or an infinite exponent; it is NaN at
  a negative base otherwise. A positive finite base's power that underflows
  keeps the slope in its exponent, which `g` may bring back into range.
- `lerp(input, end, weight)` — `input + weight * (end - input)`, the point
  `weight` of the way from `input` to `end`. Each float element is the float
  nearest the exact value: both products are split exactly and the parts
  settled by a bound, or summed exactly where the bound cannot say. So
  `weight = 0` and `weight = 1` give the endpoints exactly, which the formula,
  rounded at the difference, did not where the endpoints lay far apart --
  `lerp(1, 1e-20, 1)` was `0`. The result moves the way `weight` does, and
  ends of opposite sign past half the largest float no longer overflow the
  difference. Integer operands keep the formula's integer result.
- `addcmul(input, tensor1, tensor2, value=1)`, `addcdiv(...)` — `input + value * tensor1 * tensor2`
  and the same with a division, each float element the float nearest the
  exact value where the formula rounded at the product, the scaling and the
  sum. `value` is read at the result's width, as a literal beside it is. The
  quotient is a float even for integer operands, so `addcdiv` is always
  rounded once. An integer beside a float32 is read exactly in float64 and
  rounded once to float32, and an int64 past 2^53, which float64 does not
  hold, as two float64s that add up to it -- in `lerp` too. A tensor `value`
  takes the formula.
- `deg2rad`, `rad2deg` — `input * pi / 180` and `input * 180 / pi`, each
  element the float nearest the exact angle, where a product with the
  rounded constant -- rounded to float32 for a float32 tensor -- rounded
  twice. A float32, int32 or bool input gives float32 and a float64 or
  int64 one float64, an integer taken exactly; the gradient is the constant
  times the incoming one, rounded the same way.
- `float_power(input, exponent)` — the power computed in float64 whatever the
  inputs are, since an integer power overflows silently once the answer leaves
  the dtype's range.
- `logaddexp2(input, other)` — the base-2 `logaddexp`, on its own kernel
  rather than as a rescaled `logaddexp`: scaling by `ln 2` rounds an error
  proportional to the operand into the exponent. Both are the larger operand
  plus `log_b(1 + b^(low - high))`, the difference exact. Where `b^a + b^b`
  is near one that sum cancels to a number many times smaller than its terms
  and kept their error, an ulp of the larger: `logaddexp(-0.7, -0.69)` was
  some 270 ulps out, and near the zero of the result millions. Those are
  formed again with `exp` and `log1p` carried as pairs of floats, about 2^-100
  of the operands, and the sum rounded once. Each value is the float
  nearest the exact one: the power `b^-|a - b|` and its `log1p` carried as
  pairs and the sum settled by a bound, and where the bound cannot say, in
  whole numbers. Equal operands in base two are `a + 1`, rounded once. A
  float64 value of the float64 arithmetic alone was within an ulp or two,
  one in twelve not the nearest. A float32 result is computed in float64,
  and where that cannot settle the float32 rounding, taken the same exact
  way; an integer beside a float32 rounds straight to float32 rather than
  to float64 and again, and so do `atan2`'s, the gradients of all three
  included. `ctc_loss` keeps each sum over paths as pairs and rounds its
  losses once, below, and `logcumsumexp` each whole prefix, above. The
  gradients of `logaddexp` and `logaddexp2` are `g` times each
  operand's share of the sum, `b^a / (b^a + b^b)`, each the float nearest
  its exact value: from `b^-|a - b|`, the difference exact, carried as a
  pair of floats, or in whole numbers where that cannot settle the
  rounding. A
  sigmoid of the rounded difference times `g` left a fifth to a quarter of
  float32's an ulp off. At the infinities the limits hold: an operand at `+inf` takes the
  whole gradient, half of it each when both are, and two at `-inf` take
  none.
- `ldexp(input, other)` — `input * 2**other`. An integer `other`, a Python int
  included, is applied to the exponent: one rounding, and only where the answer
  is subnormal, so `ldexp(2**1000, -1100)` is `2**-100` and `ldexp(0, 5000)` is
  0. A float `input` keeps its dtype and an integer one is read as float64. A
  float `other` may be fractional, which makes it a power rather than an
  exponent: that is the product `input * exp2(other)` in float64, differentiable
  in both operands.
- `frexp(input)` — the mantissa in `[0.5, 1)` and the exponent, as a pair, so
  that `ldexp(*frexp(x))` reproduces `x` *exactly*: the only arithmetic in
  either direction is by powers of two. Zero, infinity and NaN come back as
  themselves with an exponent of zero. C pins that only for zero -- for
  infinity and NaN the exponent is *unspecified*, and platforms disagree
  (glibc says 0, the Microsoft runtime says -1). This answers zero on every
  machine.
- `divmod(input, other)` — the quotient and the remainder together, as Python's
  builtin gives them. Both round toward negative infinity, so
  `q * other + r == input` and the remainder takes the divisor's sign.
- `cbrt(input)` — the real cube root, element-wise. Not `input ** (1 / 3)`,
  which is NaN for every negative value because a fractional power is undefined
  there; the sign is taken out and put back, so every real number has one.
  Each float64 value is the float nearest the exact root -- the float whose
  neighbouring halfway points have cubes either side of the input, compared
  exactly where a bound on a pair of floats does not settle it -- and so is
  each float64 gradient, `g / (3 cbrt(x)²)`. A float32 value is the float32
  nearest the exact root.
- `positive(input)` — a copy, the unary `+`. It exists for the reason
  `negative` does: code that picks an operation by name needs the identity to
  have a name too.
- `fmax(input, other)`, `fmin(...)` — the extrema *ignoring* NaN, where
  `maximum`/`minimum` propagate it. NaN survives only where both operands are
  NaN and there is genuinely nothing to compare. The gradient goes to the
  operand chosen, and the other takes nothing, an infinite gradient included,
  as with `maximum`/`minimum`.
- `isposinf`, `isneginf` — the two halves of `isinf`.
- `isreal` — true everywhere, NaN included: every dtype here is real. The name
  exists because generic numeric code asks, and a missing attribute is a
  worse answer than the correct one.
- `signbit(input)` — whether the sign *bit* is set, which is not `input < 0`:
  negative zero is not less than zero but carries the bit, and telling the two
  zeros apart is the only reason to ask. Reads the bit through `copysign`.
- `sgn` — the same function as `sign` for real numbers, under the name used
  where a complex version would differ.
- Second spellings, one object under two names: `absolute` (`abs`), `subtract`,
  `multiply`, `divide` and `true_divide` (`div`), `negative` (`neg`), `concat`
  (`cat`), `greater` (`gt`), `greater_equal` (`ge`), `less` (`lt`),
  `less_equal` (`le`), `not_equal` (`ne`). Several of these have two names in
  common use, and a caller writes whichever it learned.
- `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`,
  `bitwise_left_shift`, `bitwise_right_shift`, and second names for the last
  three: `invert`, `left_shift`, `right_shift`
- `bitwise_count(input)` — the number of set bits in the *absolute value* of
  each element, as int32; `popcount` is the same object. The absolute value is
  the right thing to count: the popcount of a negative in two's
  complement describes the storage rather than the number, and would answer
  differently for the same value at int32 and int64. The most negative value of
  a width is counted correctly too, where an implementation built on `abs`
  would overflow -- its magnitude is one past what the signed type holds.
- `logical_and`, `logical_or`, `logical_xor`, `logical_not`
- `softsign`, `rsqrt`, `reciprocal`, `sign` — `softsign` is `x / (1 + |x|)`,
  the float nearest the exact quotient, and `±1` at the infinities; its
  gradient `g / (1 + |x|)^2` is the float nearest the exact product, zero at
  the infinities. `rsqrt` is the float nearest `1 / sqrt(x)`, and its
  gradient `-g / (2 x sqrt(x))` the float nearest the exact product, of the
  input -- as `-y^3 g / 2` of the rounded output it rounded four times more
  and was an ulp or so out for most inputs. `sign` of a zero is that zero:
  `sign` is odd, so `sign(-0.0)` is `-0.0`, its bit kept as `copysign` and
  `signbit` read it; of a NaN it is the NaN.
- `leaky_relu(input, negative_slope=0.01)` — the gradient at exactly `0` is
  `negative_slope`, the same side `relu` takes. The slope is the float64
  given, and each product with it, value or gradient, is the float nearest
  the exact one: in float32 the slope was rounded to float32 first, and
  `0.01` against its float32 moved a quarter of the products by an ulp.
- `isnan`, `isinf`, `isfinite`
- `clip`, `clamp`, `clamp_min`, `clamp_max` — `clip` is `clamp` under another
  name. A bound of `clamp` may be a tensor, which bounds each element
  separately: it broadcasts against the input, promotes the dtype as any
  operand does, and receives the gradient wherever it is the value that came
  out. The lower bound is applied first, so where two tensor bounds cross the
  upper one wins; a pair of scalar bounds that cross is refused.
- `round`, `floor`, `ceil`, `trunc`, `frac` — `trunc` rounds towards zero and
  `frac` is what it leaves behind, `x - trunc(x)`, carrying `x`'s sign. `frac`
  is the only differentiable one (its gradient is 1); the rest are step
  functions, so they return a constant. `round` sends halves to the even neighbour
  (`round(0.5) == 0`, `round(2.5) == 2`), as Python's built-in `round`
  does. It takes an optional `decimals` argument, and rounds the value the
  float actually holds: `round(x, d)` is the float nearest `N / 10**d`, for
  `N` the integer nearest the exact `x * 10**d`, again as Python's `round`
  gives it. So `round(2.675, 2)` is `2.67` -- the double written `2.675` is
  2.67499999999999982..., below the half -- where scaling, rounding and
  scaling back in floating point would round the product to exactly 267.5
  first and answer `2.68`.
- `log2`, `log10` — the natural log rescaled; they share `log`'s behaviour at
  `0`, negatives, infinities and NaN
- `erf`, `erfc` — the Gauss error function and its complement. `erfc` uses a
  dedicated routine rather than computing `1 - erf(x)`: past about `x = 6` in
  float64 `erf(x)` rounds to 1 and that subtraction returns exactly zero, which
  is precisely the tail `erfc` exists to give you (`erfc(20) ≈ 5.4e-176`).
  Each value is the float nearest the exact one, in float64 and float32
  alike: below 3 from the series `2/sqrt(pi) x e^-x^2 sum (2x^2)^n / (2n +
  1)!!`, every term positive, and above it from `erfc`'s continued fraction,
  as pairs of floats carried with their bounds, and in whole numbers where a
  bound does not settle the value. Their slope, `+-2/sqrt(pi) exp(-x**2)`,
  has the rounding of `x**2` put back -- the exponential made it `x**2` ulps
  of the slope, some 500 by `x = 23` -- and is rounded once with the incoming
  gradient, so it keeps its digits past `x = 26.6`, where it falls below
  float64's normal range, for as long as their product is a float; in
  float64 that product is the float nearest the exact one.
- `erfinv(input)` — the inverse of `erf` on `[-1, 1]`, infinite at the
  endpoints. Anything outside that interval gives NaN: `erf` never reaches
  there, so nothing inverts to it. Each value is the float nearest its exact
  value, in both dtypes: one Newton step on `erf(y) = |x|` from AS241's
  estimate, its residual a pair -- `erf`'s series, or past `y = 3` `erfc`'s
  fraction against `1 - |x|`, which is exact there -- settled by a bound on
  what the step may lack; where the bound cannot say, the float whose
  neighbouring halfway points have `erf` either side of `|x|`, each compared
  in whole numbers. A float32 value is AS241's estimate narrowed once,
  checked against the float32 halfway points. With the estimate and a
  float64 Newton step a sixth of the float64 values were an ulp out. Its
  slope, `sqrt(pi)/2 exp(y**2)` for `y = erfinv(x)`, times the incoming
  gradient, is the float nearest its exact value too: from the pair `y`,
  squared and exponentiated as a pair, and in whole numbers where that does
  not settle. Formed from a float64 `y`, the exponential multiplied its
  error by `2 y**2`, and half the float64 gradients were out.
- `exp2(input)` — `2 ** x` from a base-2 exponential, not as
  `exp(x * log(2))`: in the input's own width that rounds the exponent before
  using it, which costs the last few bits of every answer and all of them for
  a large `x`. Its slope `2^x ln 2` takes `ln 2` in float64 whatever the
  dtype, and stays finite up to `x = 1024.53`, where it reaches the top of
  float64 though `2^x` passed it at 1024.
- `sinc(input)` — `sin(pi x) / (pi x)`, taken as `1` at zero. The normalized
  convention, so the zeros sit on the non-zero integers. Each value is the
  float nearest its exact value, in both dtypes: the sine is a pair of
  float64s from `x` reduced mod 2 exactly, divided by `pi x` as a pair, a
  float32 value is checked against its halfway points, and a value the bound
  does not settle is taken in whole numbers. With the sine and the quotient
  each rounded, a third of the float64 values were an ulp out. Its slope,
  `(cos(pi x) - sinc(x)) / x`, times the incoming gradient, is the float
  nearest its exact value too, and at zero a zero signed as the slope beside
  it. Its two terms agree by the origin, to `u^2/3` of themselves for
  `u = pi x`, where it is a series in `u^2`, and again near the slope's zeros
  away from it, where `tan(pi x) = pi x`; formed as float64 there the slope
  was up to 7e14 ulps out.
- `lgamma(input)`, `digamma(input)` — `log |gamma(x)|` and its derivative,
  each value the float nearest the exact one, and each gradient, `g
  digamma(x)` and `g trigamma(x)`, the float nearest the exact product.
  `lgamma` is finite where `gamma` overflows: `gamma(200)` is past the top of
  float64 and `lgamma(200)` is 858. It is `+inf` at the poles, the integers
  from zero down, and exactly zero at one and two. At zero, `digamma` is
  `-inf` and `+inf` for `0.0` and `-0.0`, the side the signed zero was
  reached from; at a negative integer its two sides go to opposite
  infinities and nothing names one, so the answer is NaN, as it is at
  `-inf`, where the poles crowd together. `trigamma` is NaN at `-inf` too,
  and `+inf` at each pole, which it rises to from both sides.

  Above zero each is moved up by its recurrence to where Stirling's series,
  or its derivative, has fallen far enough before it turns; left of zero
  each is reflected -- `lgamma(x) = ln pi - ln |x sin(pi x)| - lgamma(-x)`,
  `digamma(x) = digamma(-x) - 1/x - pi cot(pi x)` and `trigamma(x) = pi^2 /
  sin^2(pi x) + 1/x^2 - trigamma(-x)` -- and below `2^-30` in size each is
  its series about zero. The terms are carried in pairs of float64s, about
  106 bits, with a bound measured against their sizes. Where that bound does
  not place the nearest float -- next to the zeros of `lgamma` at one and two
  and between each pair of negative integers, and of `digamma` at `1.4616`
  and left of zero, where the answer can be `1e-16` against terms of size
  one -- the terms are taken again in whole numbers, to as many bits as it
  takes, the series' Bernoulli numbers from the tangent numbers. Through
  float64 formulas a third of `lgamma`'s values and a fifth of `digamma`'s
  were an ulp or more from the nearest float; `lgamma` was 16% low at the
  float nearest its zero at `-2.457` and `digamma` `1.8e15` ulps out next to
  its zero at `-1.573`. A float32 value or gradient is narrowed once from the
  pairs, and taken in whole numbers beside a float32 halfway point.
- `polygamma(order, input)` — the `order`-th derivative of `digamma`, so order
  0 is `digamma` and order 1 is `trigamma`. Every value, and every gradient
  -- the next order times the incoming gradient, with no second formula and
  no finite difference -- is the float nearest the exact one; orders 0 and 1
  take the routes of `digamma` and its gradient.

  `polygamma(n, x)` is `(-1)^(n+1) n! zeta(n+1, x)`, and the two factors sit at
  opposite ends of the range: at order 169 the factorial is `4e304` while the
  zeta at a large argument is far below the smallest double. So `zeta(s, x)
  x^s` is summed instead, `Σ (x / (x + k))^s` from one, every term at most one,
  up to past `2s + 50`, where the Euler-Maclaurin series takes over -- every
  term but its small alternating ones positive -- and `n! x^-s` is kept as a
  pair of floats and a power of two: nothing underflows or overflows before
  the answer does. `polygamma(169, 1)` is `169! zeta(170)`, and
  `polygamma(169, 100)` is `5.2e-36`, an ordinary small number, though
  `100^-170` is not a double at all. The sum is carried in pairs of floats
  with a bound on what they lack, some `(s + 16) 2^-102` of it; where that
  does not place the nearest float, the same sums are taken in whole numbers
  to as many limbs as it takes, where a scaled float64 sum was within a few
  ulps.

  Orders above 1 take non-negative arguments only, and give NaN below zero.
  Reaching a positive argument by the recurrence sums terms that are enormous
  beside the answer and alternate in sign — by order 6 at `x = -100` there is
  nothing left of it — and the reflection formula that avoids that needs the
  `n`-th derivative of the cotangent, whose coefficients overflow well before
  these orders do. Orders 0 and 1 keep the whole line. The order itself must
  be at most 169, which is where the factorial in the derivative stops
  fitting a double.
- `i0(input)`, `i1(input)`, `i0e(input)`, `i1e(input)` — the modified Bessel
  functions of the first kind, orders zero and one, and each scaled by
  `exp(-|x|)`. `i0` and `i1` grow like `exp(x)` and overflow a double a little
  past 713; the things they are wanted for do not. A Kaiser window is a ratio of
  two `i0`s and a von Mises density divides by one, and in both the
  exponentials cancel — the scaled forms are that cancellation done before it
  can overflow rather than after. `i0` differentiates to `i1`, and `i1` to
  `i0 - i1/x`, which is `1/2` at the origin where the quotient is not.

  Each value, and each slope times the incoming gradient, is the float
  nearest its exact value, in both dtypes. Below 45 the power series in
  pairs, every term positive so nothing cancels, times `exp(-|x|)` as a pair
  for the scaled forms; past it the asymptotic series of `sqrt(2 pi |x|)
  exp(-|x|) I(x)`, whose terms past the first are of one sign for both
  orders, in pairs to where they fall under 2^-107, over `sqrt(2 pi |x|)` and
  for `i0` and `i1` times `exp(|x|)` as a pair and a power of two, so that
  they are finite up to 713.99, where they themselves overflow. Each is
  settled by a bound on what its pairs may lack, and where the bound cannot
  say, the same series in whole numbers. The slopes are the series' own
  combinations, term by term: `i1`'s below 45 a series of positive terms,
  and the scaled forms', `sign(x) (i1e - i0e)` and `i0e - i1e/x - sign(x)
  i1e`, there the differences of the pairs, which cancel by as much as
  `2|x|` parts in one -- and about `i1e`'s slope's zero near 1.5451 without
  end, where the whole numbers take over -- and past it the asymptotic
  series' differences, term by term, each of one sign. A float32 value is a
  plainer float64 estimate -- the power series below thirty and a fixed
  sixteen terms of the asymptotic one past it, within some 13 float64 ulps
  -- narrowed once and checked against the float32 halfway points, and a
  float32 slope likewise, from the plain series for `i0` and `i1` and for
  the scaled forms, whose slopes cancel, from the pairs unsettled. The
  power series' float, times a
  float exponential for the scaled forms, and a fixed sixteen terms of the
  asymptotic series past thirty, left a tenth of `i0`'s and `i1`'s float64
  values an ulp out, a quarter of the scaled forms', and a quarter to a half
  of `i0`'s and `i1`'s gradients.
- `erfcx(input)` — `exp(x**2) erfc(x)`. `erfc` underflows to zero a little past
  26 and `exp(x**2)` overflows a little past 26.6, so above there the product is
  `inf * 0` — while the value it reaches for is ordinary: `erfcx(30)` is
  `0.0188` and `erfcx(1e100)` is `5.6e-101`. Every Gaussian tail computation
  that divides one by another needs it, a Mills ratio being the plainest.
  Its derivative is `2 x erfcx(x) - 2/sqrt(pi)`, where the constant is constant
  because `erfc`'s own derivative cancels the scaling exactly.

  Each value, and each slope times the incoming gradient, is the float
  nearest its exact value, in both dtypes. With `E = exp(x**2)` and `T = E
  erf(x)`, `erfcx(x)` is `E - T`, and at `-x` it is `E + T`, where nothing
  cancels. Below 3 the pairs take it so, from the series of `T`, every term
  positive, the bound grown by the cancellation; from 3 to 27.5 it is
  `erfc`'s continued fraction over `sqrt(pi)`; past that the asymptotic
  series, alternating, so that what it leaves out is under the first term it
  leaves out; and below -3 `2E - erfcx(-x)`, `E` as a pair and a power of
  two, so that it is finite up to where it overflows near -26.6. The slope's
  two terms agree to `2 x**2` parts in one, so it is taken where nothing
  cancels: from the fraction, a third chain of one sign beside its two, and
  past it the series without its first term. Each is settled by a bound on
  what its pairs may lack, and where the bound cannot say, in whole numbers
  -- `E - T` as one number, as wide as its cancellation takes, or the
  series' even and odd terms apart. Below -26.6 the slope times a small
  enough gradient is a float again, down to near -38. A float32 value and
  slope are their float64 estimates narrowed once, checked against the
  float32 halfway points. As a float exponential times a float `erfc` below
  eight and a fixed twenty terms of the series past it, a sixth of the
  float64 values were an ulp out, and the slope near half.
- `logit(input, eps=None)` — `log(x / (1 - x))`, the inverse of `sigmoid`.
  With `eps` the input is first pulled into `[eps, 1 - eps]`, which bounds the
  answer for a probability that has rounded to 0 or 1 and flattens the gradient
  there; without it those give infinities and anything outside `[0, 1]` gives
  NaN. Each value is the float nearest the exact logit of the clamped input,
  and each gradient the float nearest `g / (x (1 - x))`, zero where the clamp
  took over: pairs of floats settled by a bound -- through `log1p` of the
  ratio's distance from one between a quarter and three quarters, where the
  ratio is near one -- and whole numbers where the bound cannot say. A float32
  input's float64 value is narrowed once, the exact value's float32 where that
  lies halfway between two. As a quotient and a logarithm, each rounded, a
  quarter of the float64 values were an ulp out. The clamp's bounds are exact:
  past `1 - eps` the value is `logit(1 - eps) = -logit(eps)`, and an input lies
  past it where `1 - x < eps`. With `1 - eps` first rounded to the input's
  width, the logit there moved by its slope, `1 / eps` and more: with
  `eps=1e-6` a float32 answered 13.8023 in place of 13.8155, some 14,000 ulps,
  and a float64 some 4,000.
- `sin`, `cos`, `tan` — each float64 value is the float nearest the exact
  one, and so is each float64 gradient, `g cos(x)`, `-g sin(x)` and
  `g / cos²(x)`. `x` is reduced by `pi / 2` in three floats below 2^30 and
  by `2 / pi` to as many bits as its size takes above, so that even the float
  nearest a multiple of `pi / 2` of all, `6381956970095103 * 2**797`, keeps
  every digit of its remainder; the series are pairs of floats settled by a
  bound, and whole numbers where the bound cannot say. The platform's
  routines they replace put 0.08% to 0.21% of values an ulp out. A float32
  value is the float32 nearest the exact one, and a float32 gradient is
  taken in float64 and narrowed once.
- `asin`, `acos`, `atan` — each float64 value is the float nearest the exact
  one, and so is each float64 gradient, `g / sqrt((1 - x)(1 + x))`, its
  negative, and `g / (1 + x²)`, which stays a float where `x²` would not.
  Each is an angle `atan(t)` for `t` at most one, or `pi / 2` less one,
  with `1 - x` taken exactly, so that `acos` keeps its digits next to one;
  the angle is a pair of floats settled by a bound, and whole numbers where
  the bound cannot say. The C library's routines they replace put 0.05% to
  0.2% of values an ulp out. A float32 value is the float32 nearest the
  exact one, and so is a float32 gradient: taken in float64, narrowed once,
  and from the exact product beside a float32 halfway point.
- `atan2(input, other)` — the angle of `(other, input)` from the positive
  x-axis, in `(-pi, pi]`. Unlike `atan(input / other)` it keeps the quadrant,
  and it answers on the y-axis instead of dividing by zero. Each float64
  angle is the float nearest the exact one, the signed zeros and infinities
  taking IEEE's values, and so is each float64 gradient,
  `g other / (input² + other²)` and `-g input / (input² + other²)`, formed
  with `g` and rounded once. A quotient below the normal floats is the
  angle's own rounding but on the halfway point beneath it, where the angle
  lies just below. A float32 angle is the float32 nearest the exact one,
  and so is a float32 gradient, the float64 one narrowed and, where that
  lies on a float32 halfway point, the exact quotient rounded to float32.
- `sinh`, `cosh`, `asinh`, `acosh`, `atanh`
- `maximum`, `minimum`
- `hypot(input, other)` — `sqrt(input**2 + other**2)` without forming either
  square in the dtype, so it answers for operands whose squares would overflow
  or flush to zero. Each element is the float nearest the exact root. A
  float32 root is taken in float64 from the exact squares and is the answer
  unless it lies within a few float64 ulps of a float32 halfway point. A
  float64 pair is scaled by a power of two, each square split exactly, and
  the root corrected by its residual within a bound. Where either check
  cannot decide -- a root that lies on a halfway point always needs it --
  the exact sum of squares is rooted as a whole number. The platform's float64
  `hypot` put about one root in 170 of ordinary data an ulp out. An integer
  beside a float32 is read exactly in float64 and rounded once to float32, not
  rooted in float64 and rounded again. Each gradient, `g input / hypot` and
  `g other / hypot`, is the float nearest its exact value, as `norm`'s are:
  the partial rounded and then multiplied by `g` left a third of float32's
  an ulp off. At the origin it is `0`, the subgradient `norm` reports at the
  same point.
- `copysign(input, other)` — the magnitude of `input` with the sign of
  `other`. Reads the sign *bit*, so `copysign(1, -0.0)` is `-1`; the gradient
  reaches `input` only, since nothing differentiable depends on `other`.
- `xlogy(input, other)` — `input * log(other)`, taken as `0` wherever `input`
  is zero. That is the limit entropy and cross-entropy need, where the plain
  product gives `0 * -inf = NaN`. A NaN `other` still propagates. Each
  value is the float nearest the exact `input log(other)`, and each
  gradient, `g log(other)` and `g input / other`, the float nearest its
  exact value: the logarithm rounded and the product rounded again left a
  third of float32 values an ulp out. The gradient with respect to `other`
  is `0` wherever `input` is zero, where the value does not move.
- `heaviside(input, other)` — the unit step: `0` below zero, `1` above it, and
  `other` at exactly zero, which is the value no two conventions agree on and
  the reason it takes a second operand. NaN stays NaN, being on neither side.
  The step is flat wherever it is defined, so the gradient reaches `other`
  alone, and only where the input is exactly zero.
- `nextafter(input, other)` — the next representable value after each element
  in the direction of `other`. Steps by one bit pattern, so it crosses zero
  into the smallest subnormal and stops at the largest finite value on its way
  in from infinity. As a real-valued function it differs from the identity by
  one ulp, and that is the gradient it reports.
- `cosine_similarity(input, other, dim=1, eps=1e-8)` — the cosine of the angle
  between them along `dim`. Each norm is floored at `eps` on its own rather
  than their product being floored once, which is what keeps a zero vector
  paired with a long one inside `[-1, 1]`. Each cosine is the float nearest
  the exact dot over the exact norms so floored, `eps` as the dtype holds it:
  a vector with itself is exactly one, two at right angles exactly zero, and
  vectors whose squares or products pass either end of the float range are
  taken like any other. A NaN or an infinity in either vector makes NaN. Its
  gradient in `input` is `(other - (input . other / |input|^2) input) / (A B)`,
  `A` and `B` the floored norms, the difference formed whole -- the part of
  `other` at right angles to `input`, with the multiple carried as a pair of
  floats -- and in `other` the same way round: as `other / (A B) - c input /
  A^2` it was two terms that all but cancel for vectors almost along each
  other, up to 1e9 ulps out. Each entry of the gradient, the incoming
  gradient times that, is the float nearest its exact value: the multiple
  and the difference carried as pairs of floats and settled by a bound;
  where that cannot say, the dot and the sums of squares are formed in whole
  numbers once for the pair of slices, and `(other |input|^2 - (input .
  other) input) / (|input|^2 A B)` taken from three floats of each, its
  products split exactly; and past that in whole numbers, `1 / (A B)` to
  more limbs until both ends of what it may lack round alike. Formed in
  float64 and rounded, half the float64 entries were an ulp off. The incoming gradient over the norms' product is
  never formed on its own, so a large incoming gradient over short vectors,
  or a small one over long ones, keeps the digits of a gradient that is
  inside the range.
- `softplus(input, beta=1.0, threshold=None)` is `log1p(exp(beta * x)) / beta`,
  evaluated as `max(beta * x, 0) + log1p(exp(-|beta * x|))` so that it cannot
  overflow and returns `x` itself where that is the answer. A `threshold` takes
  the linear `x` wherever `beta * x` exceeds it, and its gradient of one;
  without one there is no cut-over, because none is needed. A fixed 20 took
  the tail where float64 still tells the two apart, 2e-9 off just above it.
  `beta` and `threshold` are the float64s given at either width: a float32
  softplus took their float32s, which answered for another `beta` than its
  gradient did -- 390 of 2000 values off with `beta=0.1`.
- `gelu`, `elu`, `selu`, `silu`. `gelu` keeps its digits in the
  negative tail, where it is a small number. Its exact form, `x Phi(x)`, is
  the float nearest the exact value in float64 and float32 alike, and so is
  its float64 gradient, `Phi(x) + x phi(x)` times the incoming gradient:
  below `|x| = 3 sqrt(2)` they are `x / 2 + x^2 R` and `1/2 + x R'` for
  `R = e^(-x^2 / 2) sum x^2n / (2n + 1)!! / sqrt(2 pi)` and `R'` the same
  with one more added to the sum, every term positive, and past it they are
  formed from `erfc`'s continued fraction -- pairs of floats carried with
  their bounds, and whole numbers where a bound does not settle the value.
  As `x * erfc(-x / sqrt(2)) / 2` they were within a few ulps. A float32
  gradient is the float32 nearest the exact product as well; below -15,
  where an incoming gradient past 1e30 brings the slope back into float32's
  range, its `Phi(x) / phi(x)` comes from that ratio's asymptotic series,
  `Phi` itself having passed the end of the float32 kernel's `erfc`. The tanh
  form, `x / (1 + e^-2u)` for `u = sqrt(2/pi) (x + 0.044715 x^3)` with both
  constants exact, is the nearest float the same way, and so is its float64
  gradient, `s + 2x s (1 - s) u'` for `s` that logistic: `e^-2|u|` and `u`
  as pairs of floats, and whole numbers where a bound does not settle the
  value -- as about the slope's zero near -0.7525. With its argument carried
  to twice a double's precision it was within a few ulps. A float32 `elu` or
  `selu` is scaled in float64 before its one narrowing, where scaling an
  `expm1` already rounded to float32 rounded twice.
- Gradients are taken of the input, in float64, with no difference of
  numbers near one in them: `tanh`'s as `4t / (1 + t)^2` and `sigmoid`'s as
  `t / (1 + t)^2` for `t = exp(-2|x|)` and `exp(-|x|)`, and `elu`'s and
  `selu`'s as `alpha e^x`. Written in the rounded output -- `1 - y^2`,
  `y (1 - y)`, `y + alpha` -- they lost their digits once the output
  saturated, and were zero where they are not: `tanh`'s from `|x| = 19` in
  float64 and 9 in float32. So are `expm1`'s (`e^x`, not `expm1(x) + 1`),
  `asin`'s, `acos`'s and `atanh`'s (`(1 - x)(1 + x)` rather than `1 - x^2`,
  millions of ulps out a millionth below one), and `acosh`'s, `asinh`'s and
  `atan`'s, with no `x^2` to overflow past `1e154`. A float64 gradient is
  the float64 nearest the exact product, whatever the incoming gradient's
  size, for each of these, `softplus`, `logsigmoid`, `mish` and
  `tanhshrink`. A float32 one is the float32 nearest the exact product too:
  formed in float64, within a few ulps of it, and narrowed once -- and
  beside a float32 halfway point, where the float64's own error may carry
  it to the other side, taken from the exact product. `tanhshrink`'s
  `tanh(x)^2` near zero is the plainest case: the float64 square is `x^2`
  exactly, a halfway point for every `x = 2^k (1 + m 2^-12)`, and the slope
  lies just below it.
- `silu`'s, `gelu`'s (both forms) and `mish`'s slopes each cross zero a little
  below the origin, as a sum of two terms that cancel there: `s (1 + x s(-x))`
  near -1.2785 for `silu`, `Phi(x) + x phi(x)` near -0.7518 for `gelu`. Formed
  as float64 there a slope was its terms' roundings -- at the inputs nearest
  the zero it had no correct digit, and a few hundredths away it was still
  twenty ulps out -- and a float32 one was now and then an ulp out. Out to
  where the terms make an ulp of themselves more than three of the slope, each
  is now its Taylor series in `x - x0`, with the zero `x0` held to twice
  float64's precision: a float32 slope is the float32 nearest the exact one.
  A float64 slope is the float64 nearest the exact one everywhere, as a pair
  of floats, and in whole numbers about the zero where the pair cannot say.
- `hardshrink(input, lambd=0.5)` — zeroes the band `[-lambd, lambd]` and
  leaves the rest where it is; `softshrink(input, lambd=0.5)` zeroes the same
  band but subtracts `lambd` from the rest, so it stays continuous, each
  difference the float nearest the exact one
- `tanhshrink(input)` — `x - tanh(x)`
- `threshold(input, threshold, value)` — `x` where it exceeds `threshold`,
  the constant `value` elsewhere
- `hardtanh(input, min_val=-1.0, max_val=1.0)`, and `relu6(input)` for the
  `[0, 6]` case that quantized networks use
- Their parameters are the float64s given at either width. A float32 input
  is compared with `lambd`, `threshold` and the bounds themselves, not with
  their float32s, which a parameter like `0.1` rounds up onto the float32
  just past it: that one value was zeroed or replaced, or its gradient
  dropped, where it lies outside the band or past the threshold. `softshrink`
  subtracts the exact `lambd` and rounds once, where its float32 minus the
  float32 `lambd` left 45 of 2000 values an ulp off with `lambd=0.1`.
- `hardsigmoid(input)`, `hardswish(input)` — `sigmoid` and `silu` with the
  exponential replaced by three straight lines, for the same reason:
  `(x + 3) / 6` and `x (x + 3) / 6` between -3 and 3. Each value is the float
  nearest the exact one; `hardsigmoid` taken as `x / 6 + 1/2` cancelled near
  -3, where its answer is small, and lost most of its digits there.
- `mish(input)` — `x * tanh(softplus(x))`
- `celu(input, alpha=1.0)` — `elu` rescaled so its slope is continuous at zero
  for every `alpha`, which `elu`'s is only at `alpha = 1`. Each value is the
  float nearest the exact `alpha (e^(x / alpha) - 1)`, and each gradient the
  float nearest `g e^(x / alpha)`, with `x / alpha` taken exactly for the
  float64 `alpha` given, in float32 as in float64. Rounding the quotient, the
  exponential and the product one at a time left 10 to 126 of 400 values an
  ulp or more off, depending on `alpha`; in float32 `alpha` itself was rounded
  to float32 first.
- `logsigmoid(input)` — `log(sigmoid(x))`, evaluated as `-softplus(-x)`. The
  direct form underflows to `-inf` once `sigmoid(x)` rounds to zero, around
  `x = -104` in float64; this one stays exact and simply returns `x`.
- `softmin(input, dim=None)` — `softmax` of the negated input
- `floor_divide` / `//` — Python floor division (rounds toward negative
  infinity; integer operands stay integral, integer zero divisors raise,
  not differentiable). A float result is the exact floor rounded once: past
  2^24 in float32 and 2^53 in float64 the floats' midpoints are whole
  numbers, and a floor exactly halfway between two floats rounds to even
  where the rounded quotient just above it would round up. Beside a float, an
  integer is divided exactly too, and a zero integer divisor divides as a
  float zero does.
- `remainder` / `%` — Python-style remainder (takes the divisor's sign;
  `a == (a // b) * b + a % b` holds for every dtype; differentiable for
  float dtypes)
- `fmod` — the same remainder taking the *dividend's* sign, which is what C's
  `fmod` and Rust's `%` mean: `fmod(-7, 3)` is `-1` where `remainder(-7, 3)` is
  `2`. They agree whenever the operands share a sign, and are one computation
  with one correction step between them — the quotient rounds towards zero
  instead of towards negative infinity, in the value and in `d/dy` alike.
  Integer operands stay integral for both, and both are differentiable for
  float dtypes: `d/dx` is one, and `d/dy` minus the whole quotient each takes,
  exact -- from the exact remainder `r` as `(x - r) / y`, where the rounded
  division's quotient could round onto the next whole number (`1 / 0.1` is
  `10` in float64, where `fmod(1, 0.1)` takes nine tenths) -- so that each
  entry of a divisor's gradient, over all the positions a broadcast divisor
  reaches, is the float nearest minus the sum of the incoming gradient times
  those quotients. A dividend may be an integer, read exactly however large.
  A zero divisor or an infinite dividend, whose remainder is NaN, gives a NaN
  slope.
- `bitwise_and` / `&`, `bitwise_or` / `|`, `bitwise_xor` / `^`,
  `bitwise_not` / `~` — bit operations on integers, the matching truth table on
  bools; rejected for floats. A bool paired with an integer promotes to that
  integer dtype, as it does for `+`.
- `gcd`, `lcm` — integers only, and always non-negative: a common divisor of
  `-12` and `8` is a common divisor of `12` and `8`, and the positive one is
  what every library reports. `gcd(x, 0)` is the magnitude of `x`, since every
  integer divides zero; `lcm(x, 0)` is `0`, since zero is the least of the
  multiples of zero. `lcm` divides before it multiplies, because the product of
  two operands can leave the dtype even when their multiple does not.
- `bitwise_left_shift` / `<<`, `bitwise_right_shift` / `>>` — integers only
  (two bools have no bits to move). The right shift is arithmetic, so it
  preserves sign and floors. Counts at or past the dtype's width are undefined
  in C; here they give the limit of the operation — `0`,
  or `-1` for a right-shifted negative. Negative counts raise.
- `logical_and`, `logical_or`, `logical_xor`, `logical_not` — the same truth
  tables over *truth values* rather than bits, so they accept every dtype and
  always return bool. Each operand is reduced by `x != 0`, which makes every
  non-zero float true (NaN included) and both signed zeros false.

### Normalization

- `layer_norm(shape, weight=None, bias=None, eps=1e-5)`
- `rms_norm(shape, weight=None, eps=1e-6)` -- root-mean-square normalization
  (no mean subtraction, no bias)

### Comparison methods

Method forms of the comparison operators, all returning a `bool` tensor:
`eq`, `ne`, `lt`, `le`, `gt`, `ge`. Each accepts a tensor or a scalar. The
`*_from_py` variants (`eq_from_py`, `ne_from_py`, `lt_from_py`, `le_from_py`,
`gt_from_py`, `ge_from_py`) take a Python scalar directly and exist so the
operator protocol can dispatch without building a temporary tensor.

### Tensor-like constructors

Create a new tensor that inherits dtype and device from an existing one:

- `new_zeros(shape)`, `new_ones(shape)`, `new_empty(shape)`
- `new_full(shape, fill_value)`
- `new_tensor(data)`

### Autograd + in-place

- `backward()` to trigger gradient computation.
- `fill_(value)` for in-place fills.
- `copy_(source)` copies another tensor's values in place.
- `detach()` returns a view that autograd does not track; `detach_()` detaches
  in place and returns `None`.
- `requires_grad_(requires_grad)` sets gradient tracking and returns the tensor, so it
  chains. Only a float tensor can require a gradient: asking it of an integer
  or bool tensor raises `ValueError`, here and in every constructor that takes
  `requires_grad=True`.
- `grad` holds the accumulated gradient; `has_grad` is a **property** reporting
  whether one is present.

`fill_`, `copy_` and index assignment (`t[i] = v`) refuse to write to a leaf
that a pending backward pass still needs, raising rather than corrupting it. Backward nodes hold their
operands by reference, so overwriting one between the forward and the backward
would change what the backward reads — and the damage lands on the *other*
operand's gradient, as a plausible wrong number rather than an error:

```python
import minitensor as mt

a = mt.Tensor([2.0], requires_grad=True)
b = mt.Tensor([3.0], requires_grad=True)
loss = mt.sum(a * b)

try:
    a.fill_(99.0)             # `a` is an operand of a live backward node
except ValueError as exc:
    print("refused:", "pending backward" in str(exc))

loss.backward()
print(b.grad.tolist())        # d/db of a*b is a, the forward value
```

```text
refused: True
[2.0]
```

The orderings you actually want are all still allowed: writing a parameter
before any forward has consumed it, mutating and *then* building the graph, and
clamping between training steps — `backward()` releases the subgraph it walked,
and `clear_autograd_graph()` releases everything. Non-leaf tensors are unaffected
either way, since they copy on write.

### Layout and conversion extras

- `is_contiguous()` reports whether the storage is contiguous.
- `numpy()` returns a NumPy array that never shares storage; the sharing
  spelling is `numpy.asarray(tensor)`, which is read-only — see
  [Reading a tensor without copying it](#reading-a-tensor-without-copying-it).
- `split_with_sections(sections, dim)` splits into explicitly sized chunks.

```python
import minitensor as mt

t = mt.Tensor([[1.0, 2.0], [3.0, 4.0]])

print(t.exp().tolist()[0][0] > 2.7, t.pow(2.0).tolist())
print(t.lt(3.0).tolist())                    # scalars are accepted
print(t.new_zeros([2]).tolist(), t.new_full([2], 5.0).tolist())
print(t.is_contiguous(), type(t.numpy()).__name__)
print([x.shape for x in t.split_with_sections([1, 1], 0)])

target = mt.Tensor([1.0, 2.0])
target.copy_(mt.Tensor([9.0, 9.0]))
print(target.tolist())

param = mt.Tensor([1.0]).requires_grad_(True)   # chains
print(param.requires_grad, param.has_grad)
(param * 2).sum().backward()
print(param.has_grad, param.detach().requires_grad)
```

```text
True [[1.0, 4.0], [9.0, 16.0]]
[[True, True], [False, False]]
[0.0, 0.0] [5.0, 5.0]
True ndarray
[Shape([1, 2]), Shape([1, 2])]
[9.0, 9.0]
True False
True False
```

## 5) Functional API (`minitensor.functional`)

MiniTensor provides stateless functional variants that mirror `Tensor` methods.

### Forwarders exported at top level

Each of the following names is accessible from:

- `minitensor.<name>`
- `minitensor.functional.<name>`

The list is grouped for reading only; the two spellings are the same object
either way. `test_documented_top_level_names_are_exactly_the_forwarded_ones`
checks it against the exports, so a name here is one the library really has.

```
# Creation and shape
reshape, view, flatten, ravel, transpose, permute, movedim, moveaxis, swapaxes,
swapdims, squeeze, unsqueeze, expand, repeat, repeat_interleave, flip, roll,
pad,

# Matrix products, inverses and rescalings
t, numel, mm, mv, inner, tensordot, tensorsolve, tensorinv, addmm, baddbmm,
inverse, pinverse, matrix_exp, matrix_norm, logdet, renorm, vander, real, conj,
imag, angle,

# Joining, splitting and indexing
cat, stack, split, chunk, index_select, gather, narrow, scatter, scatter_add,
scatter_reduce, masked_fill, masked_select, nonzero, count_nonzero, where,
one_hot,

# Reductions and statistics
sum, prod, mean, std, var, all, any, max, min, amax, amin, argmax, argmin,
median, nanmedian, quantile, nanquantile, nansum, nanmean, nanmax, nanmin,
nanamax, nanamin, nanprod, nanvar, nanstd, nanargmax, nanargmin, logsumexp,
norm, bincount, mode,

# Scans
cumsum, cumprod, cummax, cummin, logcumsumexp,

# Ordering and search
sort, argsort, topk, partition, argpartition, unique, unique_consecutive,
searchsorted, bucketize, histogram, histogram_bin_edges, histc,

# Elementwise arithmetic and rounding
abs, sqrt, exp, log, pow, rsqrt, reciprocal, sign, floor_divide, remainder,
fmod, round, floor, ceil, trunc, frac, clip, clamp, clamp_min, clamp_max,
maximum, minimum, log1p, log2, log10, exp2, expm1, logaddexp, logaddexp2, erf,
erfc, hypot, copysign, xlogy, heaviside, nextafter, fmax, fmin, square,
float_power, ldexp, frexp, lerp, addcmul, addcdiv, deg2rad, rad2deg, signbit,
sgn, cbrt, divmod,

# The operators as free functions, and second spellings of existing names
add, sub, mul, div, neg, absolute, subtract, multiply, divide, true_divide,
negative, positive, concat, greater, greater_equal, less, less_equal,
not_equal,

# Special functions
erfinv, erfcx, sinc, lgamma, digamma, polygamma, logit, i0, i1, i0e, i1e,

# Trigonometry and hyperbolics
sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, asinh, acosh, atanh,

# Comparison, bitwise and logic
eq, ne, lt, le, gt, ge, isclose, allclose, array_equal, cosine_similarity,
isnan, isinf, isfinite, isposinf, isneginf, isreal,
nan_to_num, bitwise_and, bitwise_or, bitwise_xor, bitwise_not, bitwise_count,
bitwise_left_shift, bitwise_right_shift, invert, popcount, left_shift,
right_shift, logical_and, logical_or, logical_xor, logical_not, gcd, lcm,

# Activations and normalization
relu, relu6, leaky_relu, hardtanh, hardshrink, softshrink, tanhshrink,
threshold, sigmoid, hardsigmoid, logsigmoid, softplus, gelu, elu, celu, selu,
silu, hardswish, mish, softsign, tanh, glu, softmax, log_softmax, softmin,
masked_softmax, masked_log_softmax, layer_norm, rms_norm,
scaled_dot_product_attention, rope,

# Linear algebra
matmul, solve, solve_triangular, trace, diagonal, diag, diag_embed, triu, tril,
det, slogdet, inv, pinv, matrix_rank, matrix_power, cond, lstsq, einsum,
cholesky, cholesky_solve, qr, svd, svdvals, eigh, eigvalsh, lu, lu_factor,
lu_solve, vecdot, matvec, vecmat
```

### Finite and NaN predicates

`isnan(input)`, `isinf(input)`, and `isfinite(input)` are available as both
top-level helpers (`minitensor.isnan`, `minitensor.isinf`,
`minitensor.isfinite`) and functional helpers (`minitensor.functional.isnan`,
`minitensor.functional.isinf`, `minitensor.functional.isfinite`). They mirror
the corresponding `Tensor.isnan()`, `Tensor.isinf()`, and `Tensor.isfinite()`
methods and always return a boolean tensor with the same shape and device as the
input.

Behavior and validation:

- Floating-point tensors are classified elementwise using the underlying Rust
  floating-point predicates.
- Integer and boolean tensors cannot contain NaN or infinite values, so
  `isnan` and `isinf` return all-false masks for those dtypes.
- Integer and boolean tensors are always finite, so `isfinite` returns an
  all-true mask for those dtypes.
- Empty tensors preserve their empty shape and return an empty boolean mask.
- Predicate outputs do not require gradients.

When the question is "does this tensor contain *any* NaN?" rather than "which
elements are NaN?", `Tensor.has_nan()` and `Tensor.has_inf()` answer it
directly. They return a Python `bool`, build no intermediate tensor, and stop at
the first non-finite element they find -- which is what makes them worth
reaching for on a large gradient, where `isnan(g).any()` reads all of it
regardless. On a 16M-element tensor the two are within 5% of each other when
there is nothing to find; when a NaN is present near the start, the scan stops
there.

```python
import minitensor as mt
from minitensor import nn

mt.manual_seed(0)
model = nn.DenseLayer(3, 2)
loss = nn.mse_loss(model(mt.randn(4, 3)), mt.randn(4, 2))
loss.backward()

print(loss.has_nan(), loss.has_inf())
print(any(mt.get_gradient(p).has_nan() for p in model.parameters()))
```

```text
False False
False
```

Example:

```python
import minitensor as mt

x = mt.Tensor([float("nan"), float("inf"), -1.5])

assert mt.isnan(x).tolist() == [True, False, False]
assert mt.functional.isinf(x).tolist() == [False, True, False]
assert mt.isfinite(x).tolist() == [False, False, True]
assert mt.isfinite(mt.Tensor([1, 2], dtype="int32")).tolist() == [True, True]
```

### Elementwise extrema

`maximum(input, other)` and `minimum(input, other)` are available as both
top-level helpers (`minitensor.maximum`, `minitensor.minimum`) and functional
helpers (`minitensor.functional.maximum`, `minitensor.functional.minimum`).
They mirror the corresponding `Tensor.maximum(other)` and
`Tensor.minimum(other)` methods.

Behavior and validation:

- Inputs follow the same Python-to-tensor conversion, dtype-promotion, device,
  and broadcasting rules as tensor binary operations.
- Python scalars, Python sequences, NumPy arrays, and MiniTensor tensors are
  accepted for `other`; `input` should be a MiniTensor tensor or tensor wrapper,
  matching the rest of the tensor-centric functional binary helpers.
- Boolean inputs use logical OR for `maximum` and logical AND for `minimum`.
- Floating-point NaNs are propagated when either operand at an element is NaN.
- `+0.0` is above `-0.0`, as IEEE 754-2019 orders them for these two
  operations: `maximum(-0.0, 0.0)` and `maximum(0.0, -0.0)` are both `0.0`,
  and the `minimum` of either pair is `-0.0`, so both are commutative to the
  bit and agree with `fmax`/`fmin` wherever neither operand is NaN. Where the
  two operands tie, the gradient goes to the first. The reductions `max`,
  `min`, `amax` and `amin` instead return the first of their tied elements,
  the one `argmax` and `argmin` name, so a value and its index always agree.
- Incompatible shapes raise the normal MiniTensor shape/broadcasting error.

Example:

```python
import minitensor as mt

x = mt.Tensor([[1.0, -2.0, 3.0], [4.0, 0.5, -6.0]])
y = mt.Tensor([[0.0, 2.0, 2.5]])

assert mt.maximum(x, y).shape == (2, 3)
assert mt.functional.minimum(x, -1.0).tolist() == [
    [-1.0, -2.0, -1.0],
    [-1.0, -1.0, -6.0],
]
```

### Equality helpers

`isclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False)`,
`array_equal(input, other)`, and `allclose(input, other, rtol=1e-5,
atol=1e-8, equal_nan=False)` are available as both top-level helpers and
functional helpers. They accept MiniTensor tensors and tensor-like Python inputs
(such as Python scalars/sequences and NumPy arrays) through the normal
Python-to-tensor conversion path. `isclose` returns an elementwise boolean
tensor, while `array_equal` and `allclose` return Python `bool` values.

Behavior and validation:

- `isclose` broadcasts compatible shapes and returns a boolean tensor mask
  with the broadcasted shape; `allclose` is whether every element of it is,
  broadcast the same way, and raises for shapes that cannot be broadcast.
- `array_equal` requires equal shapes, promotes compatible numeric dtypes, and
  returns a Python `bool` indicating exact element equality after promotion.
- `isclose` and `allclose` decide `abs(a - b) <= atol + rtol * abs(b)` for
  finite unequal values exactly: each operand is the number it holds, whatever
  the pair of dtypes, and the tolerances are the floats given. Two integers
  are measured against the tolerances like anything else -- `100000` is close
  to `100001` -- an int64 past 2^53 is not close to the float64 beside it with
  no tolerance, and float32 operands meet the tolerance asked for rather than
  one narrowed to float32.
- Exact equality is accepted before tolerance checks, so signed zeros and
  matching infinities compare as close. Opposite infinities and finite/non-finite
  mismatches compare as not close.
- NaNs compare as not close unless `equal_nan=True`, in which case paired NaNs
  at the same positions are accepted.
- `rtol` and `atol` must be finite, non-negative numbers.

Example:

```python
import minitensor as mt

mask = mt.isclose([[1.0, 2.0]], [1.0 + 1e-6, 3.0], rtol=1e-5)
assert mask.tolist() == [[True, False]]
assert mt.array_equal([1, 2], mt.tensor([1.0, 2.0], dtype="float32"))
assert mt.allclose([0.0, float("inf")], [-0.0, float("inf")])
assert mt.allclose([float("nan")], [float("nan")], equal_nan=True)
```

### One-hot encoding

`one_hot(input, num_classes=None, dtype="float32")` converts integer or boolean
labels to a one-hot tensor whose final dimension is the class dimension. The
helper is available as both `minitensor.one_hot(...)` and
`minitensor.functional.one_hot(...)`.

Supported label inputs:

- `Tensor` values with `int32`, `int64`, or `bool` dtype.
- Python integer scalars and nested Python integer/bool sequences.
- NumPy integer/bool arrays through the existing Python-to-tensor conversion
  path.

Behavior and validation:

- If `num_classes` is omitted, MiniTensor infers it as `max(label) + 1`; empty
  inputs therefore require an explicit `num_classes`.
- `num_classes` must be non-negative when provided, and every label must be in
  `[0, num_classes)`.
- Negative labels and floating-point label tensors/scalars are rejected.
- `dtype` controls the encoded output dtype and accepts the standard MiniTensor
  dtype strings: `float32`, `float64`, `int32`, `int64`, and `bool`.

Example:

```python
import minitensor as mt

labels = mt.Tensor([[0, 2], [1, 2]], dtype="int64")
encoded = mt.one_hot(labels, dtype="int32")
assert encoded.shape_vec() == [2, 2, 3]
```

### Bin counting

`bincount(input, weights=None, minlength=0)` counts occurrences of non-negative
integer or boolean labels in a 1-D input tensor. The helper is available as both
`minitensor.bincount(...)` and `minitensor.functional.bincount(...)`.

Supported inputs:

- `Tensor` values with `int32`, `int64`, or `bool` dtype on CPU.
- Python integer/bool sequences and NumPy integer/bool arrays through the normal
  Python-to-tensor conversion path.
- Optional `weights` as a MiniTensor/tensor-like CPU tensor with the exact same
  shape as `input` and floating-point dtype (`float32` or `float64`).

Behavior and validation:

- `input` must be exactly 1-D; scalar and multidimensional inputs are rejected.
- Labels must be non-negative. Unweighted output has `int64` dtype.
- With `weights`, output dtype follows the weight dtype and each bin contains
  the sum of weights for positions assigned to that label: the float nearest
  the exact sum, each bin carried with its additions' exact errors and rounded
  once, where plain additions had put about half the bins of ordinary weights
  an ulp or more out. A NaN or an infinity stays in its own bin.
- Output length is `max(max(input) + 1, minlength)`, or `minlength` for empty
  inputs. `minlength` must be non-negative.
- `bincount` is currently CPU-only and rejects non-CPU label or weight tensors.

Example:

```python
import minitensor as mt

labels = mt.Tensor([0, 2, 1, 2, 2], dtype="int64")
assert mt.bincount(labels).tolist() == [1, 1, 3]

weights = mt.Tensor([0.5, 1.0, 2.0, 3.0, -1.0], dtype="float32")
weighted = mt.functional.bincount(labels, weights=weights, minlength=4)
assert weighted.tolist() == [0.5, 2.0, 3.0, 0.0]
```

### Transformer primitives

Stateless building blocks for Transformer-style models. All are assembled from
autograd-tracked operations, so gradients flow through them without any special
handling.

`rms_norm(input, normalized_shape, weight=None, eps=1e-6)` -- root-mean-square
normalization: rescales by the RMS over the trailing `normalized_shape`
dimensions and applies an optional gain. Unlike `layer_norm` there is no mean
subtraction and no bias.

Each output of `layer_norm`, `rms_norm`, `group_norm`, `instance_norm` and
`batch_norm` with batch statistics -- the standardized value, times the weight
and plus the bias where given -- is in either dtype the float nearest its exact
value, rounded once, however nearly the bias cancels the product. So is each
output of `batch_norm` and `instance_norm` under running statistics,
`w (x - mean) / sqrt(var + eps) + b` with the running mean and variance as
given, and each input gradient there, `w g / sqrt(var + eps)`; and each value a
training step leaves in the running buffers, `(1 - m) old + m new` with `new`
the batch's mean, or its variance over `n - 1` -- for `instance_norm` the mean
of each sample's. `batch_norm`, `group_norm` and `instance_norm` take operands
of two widths, each of one value a channel in any shape: the output has the
wider float of the input, the weight and the bias -- and of the running
statistics, where those are what normalizes -- with every one of them read
exactly, each gradient is rounded once to the dtype of what it is for, and each
running buffer is moved in its own dtype, which decides nothing of the output's.
A buffer is written in place, so an array whose memory it shares sees the step;
one of integers, which hold no such average, becomes a float tensor of the
input's width. `layer_norm` and `rms_norm` take parameters of the normalized
shape and of the input's own dtype. A float32 output is taken in float64 with a
bound on its roundings, and where the bound leaves it near a halfway point, as
the float64 ones are. A zero output is signed as the formula signs it: a zero
input keeps its sign, as `x - 0` and `x * r` do, a value equal to a mean that is
not zero gives a positive zero, and `w * y + b` signs a zero product as float
arithmetic does. A missing weight or bias changes nothing, not even the sign of
a zero.

The input's gradient of `layer_norm`, `rms_norm`, `group_norm` and
`instance_norm`, and of `batch_norm` with batch statistics, is in either dtype
the float nearest its exact value: with `y = d r` -- `d` the deviation from the
mean, or the value itself for `rms_norm`, and `r` the inverse root -- and the
upstream gradient times the weight `h`, it is `r (u - r^2 C d)`,
`u = h - mean(h)` (`h` for `rms_norm`) and `C = mean(u d)`, taken from the input
with the statistics found again. An upstream gradient that is the same
everywhere leaves a centred input exactly nothing, as the outputs sum to nothing
whatever it is. The weight's gradient is `Σ g y` -- down each column for
`layer_norm` and `rms_norm`, over each channel for the others -- and the bias
gradient of `batch_norm`, `group_norm` and `instance_norm` each channel's `Σ g`,
the float nearest each sum's exact value; the weight's is exactly nothing, by
the same, where a channel is centred whole and its upstream gradient is one
number. The two forms of the input's gradient agree only in exact arithmetic:
formed from the rounded `y` and `r`, its two terms all but cancel where the
upstream gradient lies near the span of one and `y`, and kept only their
roundings there.

`scaled_dot_product_attention(query, key, value, attn_mask=None, is_causal=False, scale=None)`
-- computes `softmax(Q Kᵀ / sqrt(E) + bias) V` over the key axis. Shapes are
`query (..., L, E)`, `key (..., S, E)`, `value (..., S, Ev)`, returning
`(..., L, Ev)`. Leading batch axes broadcast, so a multi-head layout
`(batch, heads, seq, dim)` works directly. `attn_mask` broadcasts to the scores
`(..., L, S)`: a float mask is added to them (use `-inf` to disallow a position,
or supply a relative-position bias), while a bool mask keeps `True` positions
and disables `False` ones. `is_causal=True` restricts query `i` to keys `j <= i`,
aligned to the bottom right when `L != S`; with an explicit `attn_mask` as well,
a position must pass both -- a padding mask on an autoregressive model. `scale`
overrides the default `1/sqrt(E)`.

#### Which way round is a boolean mask?

The two mask-taking families use **opposite** polarity, so the convention is
worth stating rather than guessing:

| Function | `True` means |
| --- | --- |
| `scaled_dot_product_attention(attn_mask=...)` | **keep** this position |
| `masked_softmax`, `masked_log_softmax`, `masked_fill` | **exclude** this position |

Passing the wrong polarity does not raise — it silently attends to exactly the
positions you meant to hide, so this is worth checking rather than assuming.

A row that ends up with nothing to attend to has no defined softmax (`0/0`).
`masked_softmax` and `scaled_dot_product_attention` return zeros for such a row,
and `masked_log_softmax` returns `-inf`. Zeros propagate quietly, so a
fully-masked row is still a bug worth catching upstream.

A slice whose largest entry is `+inf` takes the limit, in every softmax form:
the infinite entries take all the mass and the rest none, so
`softmax([inf, 1, 2])` is `[1, 0, 0]` and its `log_softmax` is
`[0, -inf, -inf]`. Several equal infinities share the mass evenly, `1/k` each;
a NaN anywhere in the slice still makes all of it NaN. So does a NaN beside
nothing but `-inf`: `softmax([-inf, nan])` is `[nan, nan]`, as its `logsumexp`
is NaN, where it was once taken for a slice of `-inf` and given zeros. A masked
entry takes no part in any of this and stays `0`, or `-inf` in the log form.

```python
import minitensor as mt
import numpy as np

scores = mt.from_numpy(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
keep_first_only = mt.from_numpy(np.array([[False, True, True]]))

# True excludes, so this keeps position 0 alone and it takes all the weight.
print(mt.masked_softmax(scores, keep_first_only, -1).numpy())
```

```text
[[1. 0. 0.]]
```

`rope(x, base=10000.0, offset=0)` -- rotary position embedding. Rotates pairs of
features of an `(..., seq, head_dim)` input by position-dependent angles,
injecting *relative* position information with no learned parameters;
`head_dim` must be even. `offset` shifts the starting position, which is what
incremental (KV-cache) decoding needs, and `base`, positive and finite, sets
the frequency spectrum. The features `j` and `j + head_dim / 2` at position
`p` turn together by `θ = p base^(-2j / head_dim)`: each value is the float
nearest the exact `x_j cos θ - x_(j + d/2) sin θ` or
`x_(j + d/2) cos θ + x_j sin θ`, the angle taken exactly, and each gradient,
the incoming gradient turned back by `θ`, is the float nearest its exact
value too. Built from tables of rounded angles through two rounded products
and a rounded sum, a third to most of the values and gradients were an ulp or
more off, in float32 and float64 alike. A zero pair, or one with a value that
is not finite, takes the formula's IEEE value; positions must stay below
2^53.

`glu(input, dim=-1)` -- gated linear unit. Splits `input` into halves `(a, b)`
along `dim` and returns `a * sigmoid(b)`; `dim` must have even length. This is
the gate underlying GLU-family feed-forward blocks. Each value is the float
nearest the exact `a σ(b)`, and the gradients, `g σ(b)` in `a` and
`g a σ'(b)` in `b`, are each the float nearest the exact product. A rounded
`sigmoid(b)` times `a` rounds twice, and so did each gradient built from the
rounded pieces: about a quarter of the values and of both gradients were an
ulp off, in float32 and float64 alike. An int32 input's float32 result is
the exact integers' value rounded once.

```python
import minitensor as mt
from minitensor import functional as F

# One causal attention head with rotary positions.
q = mt.randn(2, 8, 4, 16)  # (batch, heads, seq, head_dim)
k = mt.randn(2, 8, 4, 16)
v = mt.randn(2, 8, 4, 16)
out = F.scaled_dot_product_attention(F.rope(q), F.rope(k), v, is_causal=True)
```

### Tensor-centric math helpers

The `functional` namespace also exposes:

- `dot`
- `bmm`

### Cross-pollination with `nn`

Lower-case callable symbols from `minitensor.nn` are mirrored into
`minitensor.functional`, so each of the following is reachable as both
`nn.<name>` and `functional.<name>` -- they are the same function object. These
are the stateless counterparts of the layers and losses in section 6, useful
when you already hold the weights and do not want a module.

Every loss hyperparameter below -- a margin, `eps`, `delta`, `beta`, `alpha`,
`gamma` -- has to be finite, and the ones that are sizes have to be at least
zero. A NaN or infinite one is refused, by the function and by the loss layer's
constructor, rather than turning every loss into NaN or infinity. A norm order
`p` may be infinite, which is the max-norm.

| Function | Purpose |
| --- | --- |
| `dense_layer(input, weight, bias=None)` | Fully connected transform `x @ Wᵀ + b`. Each entry is the float nearest its exact value, float32 or float64, the bias added to the exact dot before the one rounding, in whatever shape it broadcasts with the output and of either float dtype -- a float64 one makes the output float64 -- and so is each gradient, the bias's the incoming one summed over the axes it was broadcast along. |
| `conv2d(input, weight, bias=None, stride=None, padding=None, dilation=None, groups=1)` | 2-D convolution. Float32 or Float64 CPU tensors; input, weight and bias must share a dtype. `padding` is zeros per side, or by name: `"valid"` for none, and `"same"` for enough that a stride-1 output keeps the input's height and width. `"same"` needs `dilation * (kernel - 1)` zeros per axis, and an odd total puts its extra zero after the axis; it is refused with any other stride, where no single size is kept. Each entry of the output is the float nearest its exact value -- the sum of its taps' products with the bias added before the one rounding -- and so is each entry of the gradients of the input, the weight and the bias, in float32 and in float64; see the note under this table. |
| `conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)` | 1-D convolution over `[N, C_in, L]` with a `[C_out, C_in, K]` kernel. Same dtype and device support as `conv2d`, which it is built on, the same named paddings, and the same rounding. |
| `conv_transpose2d(input, weight, bias=None, stride=None, padding=None, output_padding=None, dilation=None, groups=1)` | 2-D transposed convolution: each input position scattered across a neighbourhood of the output, which grows the grid where `conv2d` shrinks it -- the map a convolution's input gradient performs, run forwards. `weight` is `[C_in, C_out / groups, kH, kW]`, input channels first. The output is `(H - 1) * stride - 2 * padding + dilation * (kH - 1) + output_padding + 1` high, and as wide by the same rule; `output_padding` picks among the input sizes that convolve to one output size, and must be smaller than `stride`. Float32 or Float64 CPU tensors of one dtype; the output and each gradient are rounded once, as `conv2d`'s are. |
| `conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, dilation=1, groups=1)` | 1-D transposed convolution over `[N, C_in, L]` with a `[C_in, C_out / groups, K]` kernel, built on `conv_transpose2d`. |
| `max_pool1d(input, kernel_size, stride=None, padding=0, return_indices=False)` | 1-D max pooling; `stride` defaults to `kernel_size`. With `return_indices` the result is `(values, indices)`, each index the position along the axis its maximum came from. |
| `max_unpool1d(input, indices, kernel_size, stride=None, padding=0, output_size=None)` | Scatter a pooled signal back to the positions `max_pool1d(..., return_indices=True)` reported, zero elsewhere. |
| `avg_pool1d(input, kernel_size, stride=None, padding=0, count_include_pad=True)` | 1-D average pooling, built on `avg_pool2d` and rounded as it is: each mean, and each entry of its gradient, the float nearest its exact value. |
| `conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)` | 3-D cross-correlation with a `(out, in / groups, kD, kH, kW)` kernel, taking the named paddings `conv2d` does. A 3-D window is a stack of 2-D ones, so this is one `conv2d` of a signal whose channels are the input's at each depth tap -- for each output slice, the slices its windows read -- by the kernel, which is already laid out that way: the arithmetic stays with the `conv2d` kernels, at a copy of the input per depth tap where laying the volume out as columns would take one per tap of the whole window, twenty-seven for a 3x3x3 kernel. Each entry, the bias added, and each entry of each gradient, is the float nearest its exact value, as for `conv2d`, where input, weight and a bias given as a tensor share a dtype; a bias of another dtype is added after, in the wider of the two. |
| `max_unpool2d(input, indices, kernel_size, stride=None, padding=0, output_size=None)` | Scatter a pooled image back to where `max_pool2d` found each maximum, zero elsewhere. A partial inverse in two ways, both deliberate: it cannot restore what pooling discarded -- an unpooling decoder wants the shape and the locations back, not the values -- and it cannot know the input's size, because a seven-wide input and a six-wide one pool to the same three columns. `output_size` is how the caller says which, read the way `kernel_size` and `stride` are: one integer means that size on every spatial axis. |
| `max_pool3d(input, kernel_size, stride=None, padding=0)` | The largest value in each 3-D window; stride defaults to the window. The first of equal largest values in reading order -- by depth, then height, then width -- wins, a NaN in a window is its answer, and the padding never wins. The gradient goes to the cell that won, a cell that won several overlapping windows taking the float nearest the exact sum of their gradients, rounded once, as for `max_pool2d`. |
| `avg_pool3d(input, kernel_size, stride=None, padding=0, count_include_pad=True)` | The mean of each 3-D window; stride defaults to the window. With `count_include_pad` the divisor is the whole window, and without it only the positions really there. Each mean is the float nearest the exact sum of its window over that divisor, rounded once, and so is each entry of its gradient, as for `avg_pool2d`. |
| `batch_norm(input, running_mean=None, running_var=None, weight=None, bias=None, training=True, momentum=0.1, eps=1e-5)` | Batch normalization; updates the running buffers in place when `training=True`, whichever of the two is given and each in its own dtype, one of integers in the input's. `eps` must be finite and non-negative and `momentum` in `[0, 1]`, here and in every normalization layer and function. Batch statistics need more than one value per channel, so a single sample with nothing else per channel raises where it would have normalized to all zeros; evaluation mode with running buffers takes it. |
| `group_norm(input, num_groups, weight=None, bias=None, eps=1e-5)` | Normalize over each group of channels and all of their positions. Between `layer_norm`, which takes every channel together, and `instance_norm`, which takes each alone -- `num_groups` says how finely to divide them and those two are the ends of the range. The statistics never cross the batch, so a sample's result does not depend on which others it was computed with, which is what makes it work at a batch size of one. `weight` and `bias` are per channel, not per group. |
| `instance_norm(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-5)` | Normalize each channel of each sample over its own positions -- `group_norm` with one group per channel, and written as that rather than twice. What it adds is the running buffers: updated from the batch when `use_input_stats`, used instead of it when not. Only a tensor can be updated, in place; a list or an array is read, and what the step would leave in it is not kept. The buffers take the *unbiased* variance while the normalization takes the biased one, as `batch_norm` does, so moving `running_var` takes more than one position a channel. |
| `local_response_norm(input, size, alpha=1e-4, beta=0.75, k=1.0)` | `x / (k + alpha * mean(x**2 over `size` neighbouring channels)) ** beta` -- AlexNet's normalization, where a strong response suppresses the same position in the channels beside it. An even window reaches one further below than above. Built as `avg_pool3d` with the channel axis in the depth slot, so no kernel averages over channels. |
| `dropout(input, p=0.5, training=True)` | Zero each element with probability `p` and divide the rest by `1 - p`, which keeps the mean. A kept value is the float nearest the exact `x / (1 - p)`, and so is its gradient: times `1 / (1 - p)` it rounded that reciprocal and then the product -- and in float32 rounded `1 - p` to float32 first -- and over a quarter of the kept float32 values and over a third of the float64 ones were an ulp out. A dropped value is `x * 0`, NaN for an infinity or a NaN, and its gradient `g * 0`. |
| `dropout2d(input, p)` | Channel-wise dropout: each channel of each sample kept or zeroed whole, a kept value divided by `1 - p` and rounded once as for `dropout`. |
| `dropout1d(input, p=0.5, training=True)` | Zero whole channels of a `(batch, channels, positions)` input -- `dropout2d` for a signal. Adjacent positions in a feature map are correlated, so zeroing scattered elements leaves each recoverable from its neighbours and regularizes little; dropping the channel does not. |
| `dropout3d(input, p=0.5, training=True)` | The same over `(batch, channels, depth, height, width)`. |
| `alpha_dropout(input, p=0.5, training=True)` | Dropout that leaves a self-normalizing network self-normalizing. Ordinary dropout zeroes an element and rescales the rest, keeping the mean and moving the variance -- fine after a rectifier, wrong after `selu`, whose premise is a mean of zero and a variance of one from layer to layer. This drops to `selu`'s own saturation value and applies the affine correction that restores both moments, so a standard normal comes back standard normal at any `p`. |
| `feature_alpha_dropout(input, p=0.5, training=True)` | `alpha_dropout` over whole channels, as `dropout2d` is over `dropout`: the same correction and saturation value, one draw per channel rather than per element. |
| `rrelu(input, lower=0.125, upper=0.333..., training=True)` | A leaky rectifier whose negative slope is drawn uniformly from `[lower, upper]` per element while training, and is the midpoint in evaluation so the network sees the average of what it trained against. Bit-exact on the positive side, and its derivative at the origin is the negative side's, agreeing with `leaky_relu` and `prelu`, each of which it is: the one with the midpoint for its slope, the other with the slopes drawn. An `input` of booleans is refused. |
| `mse_loss(input, target, reduction="mean")` | Mean squared error: the float nearest the exact `Σ (input - target)²` for `"sum"`, or that over the element count for `"mean"`, and for `"none"` each element the float nearest the exact square. Its gradient, `2 d g / n` in `input` for the exact difference `d`, the incoming gradient `g` and the element count `n` of a mean, and its negative in `target`, is the float nearest its exact value; formed from the rounded difference, a rounded `1 / n` and two products, it was up to 1.3 ulps out. |
| `l1_loss(input, target, reduction="mean")` | Mean absolute error: the float nearest the exact sum of the differences' magnitudes for `"sum"`, or that over the element count for `"mean"`; each element for `"none"` is the difference's magnitude, rounded once. Its gradient, the difference's sign -- zero at zero -- times `g / n`, is likewise the float nearest its exact value. |
| `smooth_l1_loss(input, target, reduction="mean", beta=1.0)` | Smooth L1: `0.5 * d**2 / beta` for a difference `d` below `beta`, and `|d| - 0.5 * beta` above. `beta` must be finite and at least zero; at zero -- or at a `beta` the operands' width holds only as a zero -- there is no quadratic region and the loss is `l1_loss` exactly. Each term is the float nearest its exact value for the exact difference, and so are the sum and the mean, `beta` read at the operands' width; taken a rounding at a time, between a fifth and a half of the terms of random operands were an ulp or more out. It costs four to fifteen times the plain arithmetic it replaces. Its gradient, `d / beta` within `beta` and the sign of `d` past it, times `g / n`, is the float nearest its exact value too, the exact difference placed against `beta`; from the rounded difference and quotients it was up to 1.8 ulps out. |
| `huber_loss(input, target, reduction="mean", delta=1.0)` | Huber loss: `0.5 * d**2` for a difference `d` within `delta`, and `delta * (|d| - 0.5 * delta)` past it. Related to the above by `huber(x, d) == d * smooth_l1(x, beta=d)`, so the two agree only at `1.0`. Each term, and the sum and the mean, is the float nearest its exact value, `delta` read at the operands' width, as for `smooth_l1_loss`. Its gradient, `d` within `delta` and `delta` with the sign of `d` past it, times `g / n`, is the float nearest its exact value as well. |
| `log_cosh_loss(input, target, ...)` | Log-cosh loss, `log(cosh(input - target))` of the exact difference `d`, an integer target's included. Each term, and for a sum or a mean the total of the terms over the count, is the float nearest its exact value: below `|d| = 1` a term is `log1p(c)` for `c = cosh(d) - 1`, which is `u^2 / (2 (1 + u))` for `u = expm1(|d|)`, every piece a pair of floats and none of them cancelling where the loss is near `d^2 / 2`; from one up it is `|d| - log 2 + log1p(exp(-2|d|))`. Each is carried with a bound, a float32 one first in plain float64, and taken in whole numbers where the bound does not settle the value. Formed in float64 with each piece's rounding carried to one at the end, and summed rounded, a sixth of the float64 terms were not the nearest float, and a sum in ten in either width. Its gradient, `tanh(d)` times `g / n`, and its negative in `target`, is the float nearest its exact value: `tanh` of the exact difference is carried as a pair of floats within 2^-97 of it, and the product and the quotient with the bound; where the bound does not settle the value, `tanh` is taken to as many bits as it takes, `1 - exp(-2|d|)` as its series up to `|d| = 1/4`, where nothing in it cancels. From the rounded difference, a rounded `1 / n` and two products it was up to 2.3 ulps out. |
| `kl_div(input, target, reduction="mean")` | KL divergence over probabilities (not log-probabilities). `reduction="mean"` is the element-wise mean, as for every other loss here; `"batchmean"` divides by the leading dimension, which is the divisor that makes the result a true KL divergence per sample. Each term `t log(t / p)`, and for a sum, a mean or `batchmean` the total of the terms over the divisor, is the float nearest its exact value. Within a factor of two of each other a term is taken as `(t - p) + p φ(w)` for `w = (t - p) / p` and `φ(w) = (1 + w) log1p(w) - w`: `t - p` is exact and `φ` never negative, so that the terms of a prediction near its target, which all but cancel in a sum, leave what is rounded that much smaller; further apart it is `t log(t / p)` from the ratio as a pair of floats. Each is carried with a bound, a float32 one first in plain float64, and taken in whole numbers where the bound does not settle the value. The terms were rounded three times and their sum was of the rounded terms: for predictions near their targets a third of the float64 terms, and half of the sums and means, were not the nearest float, and a float32 sum of many terms missed in three cases of eight. A mean over no terms is NaN, as for every other loss, where it was zero; a one-dimensional input is one sample to `batchmean`. Its gradient, `-t g / (p n)` in `input` for the incoming gradient `g` and the divisor `n` of the reduction, is the float nearest its exact value, as for `/`; a zero target's term is zero whatever the prediction, and so is its gradient, where against a zero prediction it was NaN. In `target` the gradient is `(1 + log(t / p)) g / n`, the float nearest it: `log(t / p)` is a pair of floats, of the ratio as a pair, within `2^-98 (1 + |log|)` of it, and where the slope is below 2^-20 it is `log1p((e t - p) / p)`, the numerator exact; where the bound does not settle the value, the logarithm is taken to as many bits as it takes. It was `log t - log p + 1`: hundreds of ulps out for ordinary probabilities, and near `p = e t`, where it is zero, every digit. |
| `focal_loss(input, target, alpha=0.25, gamma=2.0, reduction="mean")` | Multi-class focal loss over logits, with class-index targets or a distribution over the classes per sample, which meets the logits at the wider float of the two. `reduction="none"` gives one value per sample. `alpha` scales every class's term alike and must lie in `(0, 1]` -- `1` is no weighting -- and `gamma` must be finite and at least zero. Every value -- a sample's loss, the sum or mean of them, and the gradients in the logits and in the targets times the incoming gradient -- is the float nearest its exact value, ties to even, in float32 and float64 alike, each class's `1 - p` the sum of the other classes' probabilities rather than a probability near one taken from one. As `1 - exp(log_softmax(input))` a confident sample's loss and gradient were all rounding, 1.7e7 ulps out in float32 and 3e13 in float64. |
| `binary_cross_entropy(input, target, reduction="mean", *, weight=None)` | Binary cross entropy over probabilities. A prediction or target outside `[0, 1]` raises, since the loss is meaningless there -- use `binary_cross_entropy_with_logits` for unbounded scores; a NaN still gives a NaN loss. Each logarithm is floored at -100, so a prediction of exactly 0 or 1 gives a finite loss. Each term, `t (-log p) + (1 - t) (-log(1 - p))`, and for a sum or a mean the total of the terms over the count, is the float nearest its exact value: neither part is negative, so nothing cancels; each logarithm is a pair of floats, of `p` or of the exact `1 - p`, so a small prediction against a target of 0 keeps the digits of its small loss; `1 - t` is exact; a float32 term is tried in plain float64 first; and a value the bound does not settle is taken in whole numbers. A part whose weight is zero, as with a hard label, takes no logarithm. Formed in float64 with some five roundings, and summed rounded, a fifth of the float64 terms were not the nearest float, and a mean in ten. The gradient is that forward's own derivative, times the incoming gradient and over the count for a mean: `(p - t) / (p (1 - p))` where neither logarithm is floored, and the other term's alone where one is, `-t / p` or `(1 - t) / (1 - p)` -- the float nearest its exact value, a ratio of whole numbers, where formed in float64 a few roundings at a time it was up to 2.1 ulps out for float64. It had its denominator clamped at `1e-12`, which no derivative of the loss does: a float32 prediction of `1e-15` against a target of 0 had a slope of `0.001` where it is 1, one of exactly 1 against 0.3 a slope of `7e11` where it is -0.3, and through a sigmoid a logit of -40 against a target of 1 had `-4e-6` of its `-1`; it now keeps the logit's gradient until the sigmoid itself underflows. The gradient in the target is `log((1 - p) / p)`, taken near a half as `log1p((1 - 2p) / p)`: a pair of floats, within 2^-96 of it, and the float nearest its product with the incoming gradient over the count, the logarithms taken to as many bits as it takes where the bound does not settle it; it was up to 1.7 ulps out for float64. `weight` scales each element's loss and broadcasts against it, of any dtype and read at the loss's, the wider float of the predictions and the target; the mean still divides by the element count. Each weighted term, and each sum and mean, is the float nearest its exact value too, the weight taken inside the kernel -- a factor of the term's pair, split exactly, and of each product in whole numbers -- where the weight times the rounded term put some three weighted terms in ten out. So is each gradient: in the prediction and the target the weighted term's, `w g` an exact pair, and in the weight, in its own dtype, each value's `term * g` over the count, summed exactly over every term a broadcast weight scales. |
| `binary_cross_entropy_with_logits(input, target, pos_weight=None, reduction="mean", *, weight=None)` | Binary cross entropy over raw logits, with the sigmoid fused in. Prefer this to `sigmoid` followed by `binary_cross_entropy`: it is the same function mathematically but keeps its gradient at logit magnitudes where the two-step form has already lost it. `pos_weight` weights the positive class and the keyword-only `weight` scales each element's whole loss, both of any dtype, read at the loss's -- the wider float of the logits and the targets -- and broadcasting to the logits' shape; a mean still divides by the element count. Each term is `k |x| + c log(1 + exp(-|x|))` -- `k = 1 - t` at a logit that is not negative and `w t` below it, `c = (1 - t) + w t` -- two terms that do not cancel, where `(1 - t) x + c softplus(-x)` lost the small loss of a confident, correct negative to the size of the logit. Each term, and for a sum or a mean the total of the terms over the count, is the float nearest its exact value: `k` and `c` are exact sums of exact products, `log(1 + exp(-|x|))` a pair of floats within 2^-94 of itself, a float32 term is tried first in plain float64 from a vectorized kernel, and a value the bound does not settle is taken in whole numbers -- as where a target outside `[0, 1]` makes the two parts cancel. Formed in float64 and rounded, and summed rounded, a fifth of the float64 terms were not the nearest float, a quarter with a weight. `c` is one where `pos_weight` is, whatever the target; at an infinite logit the term is `k |x|`, and nothing where `k` is. The gradient in the logits is `(1 - t) s(x) - w t s(-x)`, each sigmoid of its own sign, so a confident, correct logit keeps its small gradient (`s(x) - 1` from a rounded `s(x)` was zero there), and in the targets `-x + (w - 1) softplus(-x)`, `-w x` in place of `-x` below zero. Each, times the incoming gradient and over the count for a mean, is the float nearest its exact value: a pair of floats within 2^-97 of the sizes of its terms where a bound settles which that is, and otherwise the quotient in whole numbers, `e^-|x|` and its `log1p` taken to more bits until it does -- as near each slope's zero, a soft label's own logit for the logits', where the two terms all but cancel. Formed in float64 and rounded three times, the logits' was up to 3 ulps out for float64, and at a soft label's logit rounded to float64 up to 459; the targets', formed in the logits' dtype, was up to 37 ulps out with a weight, and at its own zero 1e9 in float32 and 5e18 in float64. An infinite logit's gradients are their limits, `1 - t` or `-w t` and `-x` or `-w x`. With `weight` each weighted term, each sum and mean, and each gradient is the float nearest its exact value too, the weight taken inside the kernel -- a factor of the term's pair, split exactly, and of every product in whole numbers -- where the weight times the rounded terms put some weighted terms in four out: in the logits and the targets the weighted term's slopes, the incoming gradient times the weight an exact pair, and in the weight, in its own dtype, each value's `term * g` over the count, summed exactly over every term a broadcast weight scales. A weight that is not finite gives the formula's term times it. |
| `cross_entropy(input, target, reduction="mean", dim=1, *, weight=None, ignore_index=-100, label_smoothing=0.0)` | Softmax cross entropy over `dim`. A target of the input's shape is a score per class, which meets the logits at the wider float of the two; one without the class axis is a class index per prediction, of any numeric dtype, and one that is negative, past the classes or no whole number is refused, as a boolean is. For class indices, `weight`, of any dtype and read at the loss's, scales each class's contribution and `ignore_index` drops the positions holding it, as in `nll_loss`, logits and all: a weighted mean divides by the total weight kept. `label_smoothing` in `[0, 1]` trains against `1 - label_smoothing` on the target and `label_smoothing / classes` on every class; with `weight` each class's share of that spread is weighted too, and the mean keeps the unsmoothed divisor, so smoothing moves the loss without rescaling it. Against class indices its gradient in the logits, `A p_c - τ_c` for the smoothed targets `τ_c = (1 - ε) w_t [c = t] + (ε / C) w_c` and their sum `A`, times the incoming gradient and over the total weight for a mean, is the float nearest its exact value -- for float32 from plain float64 first, then pairs of floats, then whole numbers. Through `log_softmax`'s values and `nll_loss` half of the gradient's entries were not the nearest. The loss against class indices is taken from the logits themselves too: each row's `Σ_c τ_c (log S - d_c)`, `d_c = z_c - max z` exactly and `S` the sum of the `e^d_c`, `τ` the target's weight or the smoothed targets; for `reduction="none"` each row's, and otherwise their sum, over the total weight kept for a mean, is the float nearest its exact value, from the same tiers, and where a confident row's loss lies below `2^-700` at `2^1000` times itself, so that it stays exact down to the subnormals. From `log_softmax`'s values, each rounded, weighed and summed, a third of the losses were not the nearest. A row certain of its target loses `+0`. A class or a row with no mass adds nothing to the loss, though its probability is zero, where a zero weight times `-log 0` made the loss NaN; a class masked to `-inf` with some of the mass makes the loss infinite and leaves its slope finite. Without smoothing the gradient is formed directly, and with `weight` or `ignore_index` too: each row's slopes times its class's weight and over the weights' total for a mean, the weight, the incoming gradient and the total each an exact factor, and an ignored row's none. The total is exact whatever the weights: thirty powers of ten apart, or so large that their sum passes every float, they leave the mean and its slopes the floats nearest their exact values all the same. Weights that add up to nothing have no mean: the loss is an infinity of the losses' sign, or NaN, and its slopes are NaN. Through `log_softmax`'s values and `nll_loss`, each rounded once, a fifth of the gradient's entries were not the nearest, and that is how the loss is taken still where `weight` itself asks for a gradient. Against class indices it is `e_c / S` for every class but the target's and `-(S - e_t) / S` for the target's, `e_c = exp(z_c - max z)` and `S` their sum, the latter as the sum of the others so that a confident, correct prediction keeps its small gradient; times the incoming gradient and over the batch for a mean, it is the float nearest its exact value, taken from the logits themselves: pairs of floats, and where a bound on them does not settle the answer, the quotients in whole numbers from the exponentials to as many bits as that takes. From `softmax`'s rounded probabilities and a rounded scale it was up to 1.2 ulps out for float32 and 3 for float64, a third to a half of it not the nearest. Against a score per class the gradient in the logits is `T p_c - t_c`, `T` the row's sum of targets and `p = softmax(input)`, and in the targets `-log p_c`; each, times the incoming gradient and over the batch for a mean, is the float nearest its exact value, taken from the logits themselves: for float32 in plain float64 first, then pairs of floats, and where a bound on them does not settle the answer, in whole numbers from the exponentials and their logarithm to as many bits as that takes -- as where a soft target is met and its two terms all but cancel. From `softmax`'s and `log_softmax`'s rounded values the logits' was up to 1960 ulps out for float64 and 1140 for float32, a third to a half of it not the nearest, and where a soft target is met all rounding, 2e18 ulps out for float64 and 9e8 for float32; the targets' up to 2 ulps. A logit of `-inf`, which has no share, has `-t_c` in its logit and `+inf` in its target; a NaN target makes its row's logit gradients NaN, and an infinite one gives their limits. The loss against a score per class is taken from the logits too, each row's `Σ_c t_c (log S - d_c)` as `T log S - Σ_c t_c d_c`, from the same tiers: for `reduction="none"` each row's, and otherwise their sum, over the rows for a mean, is the float nearest its exact value. From `log_softmax`'s values, each rounded, times the targets and summed, a fifth of the rows' losses were not the nearest and a third of the means. A class with no score adds nothing, though its probability is zero; one with a score and no probability makes the loss an infinity of the score's sign, and so does an infinite score, but on the one class with any probability, where it is `inf * 0`, NaN. A NaN score or logit makes it NaN. Under `label_smoothing` a row of scores trains against `τ_c = (1 - ε) t_c + ε / C`, smoothed in the kernel rather than in the scores' dtype: the loss, the slopes in the logits `(A p_c - τ_c) g / n` for `A` the sum of the `τ`, and those in the scores `(1 - ε) (log S - d_c) g / n` are each the float nearest its exact value. Smoothed first, rounded twice, a quarter of the losses, nearly half of the logits' slopes and a third of the scores' were not the nearest. Where a row's largest logit stands 600 or more above the rest, the slopes below float64's ordinary range -- a class's `p_c`, the largest's `-R / S` against the others' sum `R`, and against a score per class `T p_c` for a class without a target and the targets' `log S` at the largest -- are settled at their own power of two, the nearest float down to the subnormals; each took the whole numbers, row by row, 5 ms a row for a thousand classes against class indices and 45 against a score per class. |
| `nll_loss(input, target, weight=None, ignore_index=-100, reduction="mean")` | Negative log-likelihood over *log*-probabilities -- what `log_softmax` produces. Pairing the two gives what `cross_entropy` gives; they are separate so a model that already carries its own log-probabilities does not have them recomputed. A class index may be of any numeric dtype, and one that is negative, past the classes or no whole number is refused, as a boolean is. `weight` scales each class, and with `reduction="mean"` the divisor becomes the total weight rather than the count, which is what makes a weighted mean an average and not a scaled sum. `ignore_index` drops positions from both, left out whole: whatever an ignored position's log-probabilities hold, a NaN or a row masked to `-inf`, nothing of it reaches the loss or its gradient, where weighed by zero it made `0 * inf` NaN of the whole loss; under `reduction="none"` its loss is `+0`. A position whose class `weight` weighs by nothing adds nothing either, though its log-probability is `-inf`, where `0 * inf` made the loss NaN: its slope in `input` is `+0` times the incoming gradient, and in `weight` `+inf`, the slope of `-w p` at `p = -inf`, the loss being infinite for any weight but zero. A NaN log-probability still makes the loss NaN. The sum is the float nearest the exact `sum(-w p)` over the positions kept, `p` the log-probability picked out and `w` its class's weight, and the mean the float nearest that over the exact `sum(w)`; the gradient in `input` is the float nearest `-w g`, over `sum(w)` for the mean, `g` the incoming gradient, and a position left out has a slope of zero. Formed as products, a sum and a quotient each rounded on its own, the mean was not the nearest float for a quarter to a third of batches, a weighted sum or mean for a third to a half, and a weighted mean's gradient for a third of its entries. The gradient in `weight` adds up, for each class, `-p g` for the sum and `(-p - loss) g / sum(w)` for the mean over the positions holding it, each the float nearest its exact value -- the mean's from the exact loss and total. Nothing kept makes a sum of zero and a mean of NaN. |
| `ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=False)` | Connectionist temporal classification. See below -- it takes more explaining than a table row allows. |
| `margin_ranking_loss(input1, input2, target, margin=0.0, reduction="mean")` | `max(0, -target * (input1 - input2) + margin)`. `target` is `+1` where `input1` should rank higher and `-1` where `input2` should, so the loss is zero exactly when the ranking is right by at least `margin`. Each term, and for a sum or a mean the total of the terms over the count, is the float nearest its exact value, `margin` taken as given: whether a term counts is decided by its exact sign, its products are split exactly, and a value the bound does not settle is taken in whole numbers. So is each gradient where the term counts, `-target`, `target` and `input2 - input1` times the incoming gradient over the count, and none elsewhere -- on the margin itself included. Formed from a rounded difference, product and sum, a few terms in a hundred were not the nearest float, and a sum or a mean in ten. |
| `hinge_embedding_loss(input, target, margin=1.0, reduction="mean")` | The distance itself where `target` is `+1`, `max(0, margin - distance)` where it is not. Each term, and for a sum or a mean the total of the terms over the count, is the float nearest its exact value, `margin` taken as given; a sum or a mean of the rounded terms was not, one in ten. The gradient in `input`, the incoming gradient where `target` is `+1` and its negative where `margin` is above the input, over the count for a mean, is the float nearest its exact value. |
| `cosine_embedding_loss(input1, input2, target, margin=0.0, reduction="mean")` | `1 - cos` for a similar pair, `max(0, cos - margin)` for a dissimilar one. Each term, and a sum or a mean of them, is the float nearest its exact value. A similar pair's `1 - cos` for a cosine of a half or more is `(|input1|^2 |input2|^2 - dot^2) / (|input1|^2 |input2|^2 + dot |input1| |input2|)`, the numerator the difference of the carried sums, whole: as one less the rounded cosine it was all rounding for a pair almost along each other -- zero in float32 once the cosine was within `2^-25` of one, and 3e12 ulps out in float64 -- and formed in float64 and rounded, half the float64 terms, and a sum of the rounded terms a third of the time, were an ulp off. Where the pairs cannot say, the dot and the sums of squares are formed in whole numbers once for the pair, and the pairs taken again from them, the numerator exactly; past that the terms are formed in whole numbers, `1 / (A B)` to more limbs until both ends of a level round alike. Whether a dissimilar term counts is decided exactly. Its gradient is the cosine's, as `cosine_similarity` forms it, times the incoming gradient over the count of pairs for a mean, each entry rounded once. |
| `triplet_margin_loss(anchor, positive, negative, margin=1.0, p=2.0, eps=1e-6, swap=False, reduction="mean")` | `max(0, d(a, p) - d(a, n) + margin)`, each distance along the last axis of the differences `x - y + eps`. With `swap`, the negative distance is the smaller of `d(a, n)` and `d(p, n)`, so a triplet whose positive sits closest to the negative still counts as a violation; a tie keeps `d(a, n)`. `eps` is added inside the norm, which is what keeps the gradient of two identical points from being NaN. For `p` of 1, 2 and `inf` each term, and for a sum or a mean the total of the terms over the count, is the float nearest its exact value: each difference is taken exactly, the 1-distance and the largest difference as exact sums of floats and the 2-distance as a pair rooted from the exact squares; whether a term counts, and which distance is the negative one, are decided exactly; a 2-distance gap that a bound does not settle is taken from the roots to more bits, a gap on a halfway point decided by squaring. So is each gradient where the term is above zero exactly, and none elsewhere: the incoming gradient over the count times each distance's slope in the operand, `(x - y + eps) / d` for the 2-distance, the difference's sign for the 1-distance, and for the largest difference its sign shared among the places it is taken at. Formed from the rounded differences, distances, gap and margin, half the terms and a third or more of the gradients' entries were not the nearest float. A row with an operand that is not finite takes the formula's distances, NaN or infinite, and a term or slope of a finite pair beside them stays exact. Another `p` takes its distances as `norm` takes them. |
| `soft_margin_loss(input, target, reduction="mean")` | `log(1 + exp(-target * input))`, the smooth hinge, for a `target` of `+1` or `-1`, and of any other value as the formula has it. Each term, and for a sum or a mean the total of the terms over the count, is the float nearest its exact value: `max(-s, 0) + log1p(e^-|s|)` for `s` the exact product of target and input, the exponential and its `log1p` pairs of floats, so that a margin far either way keeps its digits, and a value the bound does not settle taken in whole numbers. So is each gradient, `-target σ(-s)` in the input and `-input σ(-s)` in the target times the incoming gradient over the count, `σ(-s)` from `e^-|s|` as a pair. As a softplus of the rounded product and through autograd's roundings, a seventh of the float64 terms, a sum or a mean in ten, and two gradients in five were not the nearest float. |
| `poisson_nll_loss(input, target, log_input=True, full=False, eps=1e-8, reduction="mean")` | Negative log-likelihood of a Poisson observation. `log_input` says whether `input` is the log of the rate (the numerically kind form) or the rate itself; `full` adds the Stirling term, which changes no gradient in `input` since it depends only on `target`. A negative `target` is refused: it is not a count. Each term, `exp(x) - t x` or `x - t log(x + eps)` with Stirling's `t log t - t + log(2 π t) / 2` beside it for a count above one where `full` asks for it, and for a sum or a mean the total of the terms over the divisor, is the float nearest its exact value: the exponential and the logarithms are pairs of floats carried with their bounds, `t x` is exact, a float32 term is tried in plain float64 first, and a value the bound does not settle is taken in whole numbers. Formed in float64 within three ulps, Stirling's term from six tensor operations in the operands' dtype and added as one more rounding, and a sum or a mean of the terms so rounded, a fifth to a third of the float64 terms were not the nearest float, over half with `full`, as were half the float32 ones with `full`, and up to seven means in ten. The gradient in `input` is `exp(x) - t` or `1 - t / (x + eps)` -- where the model fits its counts those two numbers all but cancel, and formed from two rounded terms they were 1.7e7 ulps out in float32 and 4e8 in float64 -- and in `target` `-x` or `-log(x + eps)`, with `full` Stirling's `log t + 1 / (2 t)` beside it for a count above one. Each, times the incoming gradient and over the count for a mean, is the float nearest its exact value: the slope a pair of floats carried with its bound -- the exponential and each logarithm a pair, the rate's slope a quotient over its exact divisor, Stirling's reciprocal from its exact remainder -- a float32 one tried first in plain float64, and one the bound does not settle taken in whole numbers; a slope of exactly zero gives a zero signed as the incoming gradient. Formed in float64 within three ulps and then over a rounded divisor, a fifth to a third of the float64 gradients were not the nearest float. |
| `grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False)` | Read `input` at the coordinates in `grid`, differentiably in both. See below. |
| `prelu(input, weight)` | `x` where it is positive and `weight * x` elsewhere, zeros included: a leaky rectifier whose slope is learned. `weight` is one value shared by every channel or one per channel, lined up with dimension 1. The gradient reaches it, which is the entire point of the op: in `weight` it is the sum of `g x` over the elements it scaled, rounded once, and in `x` `g` or `g * weight`. Operands of two dtypes promote as in a product, integers read exactly, and each gradient is in its own operand's dtype; a weight given as a Python number is read at the input's width; an `input` of booleans is refused. |
| `gumbel_softmax(logits, tau=1.0, hard=False, dim=-1, eps=1e-20)` | A differentiable sample from a categorical distribution: Gumbel noise added to the logits, then a softmax at temperature `tau`. As `tau` falls the result approaches a one-hot draw and stays differentiable at every `tau`, which sampling itself is not. With `hard=True` the value is one-hot and the gradient is still the soft one -- the straight-through estimator. |
| `pixel_shuffle(input, upscale_factor)` | Trade `r**2` channels for that much height and width: `(n, c * r * r, h, w)` becomes `(n, c, h * r, w * r)`. The last layer of a super-resolution network -- upsampling by rearrangement costs nothing and invents nothing, where a transposed convolution does both. |
| `pixel_unshuffle(input, downscale_factor)` | The inverse: `(n, c, h * r, w * r)` back to `(n, c * r * r, h, w)`. |
| `embedding(input, weight, padding_idx=None)` | The rows of `weight` that `input` names, one per index, keeping the index's shape and adding the feature axis. `nn.Embedding` with the table owned by the caller -- a frozen one, or one shared between models. `padding_idx` names a row that takes no gradient; the value it holds is returned unchanged. |
| `embedding_bag(input, weight, offsets=None, mode="mean", per_sample_weights=None, include_last_offset=False, padding_idx=None)` | One vector per bag of indices: `embedding` followed by a reduction, with the `(total, dim)` intermediate never named -- which is the whole reason the fused operation exists elsewhere. A two-dimensional `input` is one bag per row; a one-dimensional one needs `offsets` saying where each bag starts, which is what allows the bags to differ, and with `include_last_offset` the final entry is the end rather than a start. `mode` is `"sum"`, `"mean"` or `"max"`, and an empty bag reduces to zero in all three. `per_sample_weights` scales each row before it is summed and is meaningful only for `"sum"`; each bag is then the float nearest the exact sum of the exact products. |
| `channel_shuffle(input, groups)` | Read `(n, g * c, ...)` as `(n, g, c, ...)`, swap the two, flatten back. A grouped convolution never mixes its groups, so stacking two leaves two networks side by side; one shuffle between them makes it one, at the cost of a permutation and no parameters. |
| `lp_pool1d(input, norm_type, kernel_size, stride=None)` | The `p`-norm of each window rather than its mean or its largest -- a norm type of 1 is the sum of magnitudes and a large one approaches the maximum, so this is the family `avg_pool` and `max_pool` are the ends of, with a gradient reaching every element. Each output is `norm` of its window's values: for a norm type of 1 or 2 the float nearest the exact norm, rounded once; `inf` is the largest magnitude; a window of zeros has a gradient of zero, the norm's at its corner. An integer input is read in the float of its width. |
| `lp_pool2d(input, norm_type, kernel_size, stride=None)` | The same over 2-D windows. |
| `affine_grid(theta, size, align_corners=False)` | The sampling grid an affine transform describes, for `grid_sample`. `theta` is `(n, 2, 3)` over an `(n, c, h, w)` output or `(n, 3, 4)` over an `(n, c, d, h, w)` one. Feeding the result to `grid_sample` is a spatial transformer, and the gradient reaches `theta`, which is what lets the transform be learned. `align_corners` must match what `grid_sample` is then given. A coordinate along an axis of `L` samples is `(2i + 1 - L) / L`, or `(2i + 1 - L) / (L - 1)` with the corners aligned; each entry of the grid is the float nearest `theta` applied to those exact coordinates, and each entry of the gradient in `theta` the float nearest its exact sum over the grid. An integer `theta` widens as `normalize`'s does; an infinity times a zero coordinate is `NaN`, as the float product is. |
| `unfold(input, kernel_size, dilation=1, padding=0, stride=1)` | Every sliding block of `input`, one per column: `(n, c, *spatial)` becomes `(n, c * taps, blocks)`. im2col -- what turns a convolution into a single matrix product, so a convolution variant the library does not ship is two lines rather than a kernel. Any number of spatial axes, not only two, so a 3-D convolution is the same product with a rank-three kernel. |
| `fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1)` | Sum the sliding blocks back into one `output_size` plane -- the adjoint of `unfold`, and bit-identical to its gradient, because the backward of a gather is a scatter-add over the positions it read. Overlapping positions are summed, not averaged, each the float nearest the exact sum of the blocks that cover it; fold a tensor of ones and divide to average. |

A float32 convolution -- `conv2d`, `conv1d`, `conv_transpose2d`,
`conv_transpose1d` and the layers built on them -- gives each entry of its
output as the float32 nearest its exact value, the bias added to the exact sum
of its taps' products before the one rounding, and each entry of the gradients
it hands back the same way: the input's, the weight's -- a sum over every
position of every image -- and the bias's. Accumulated in float32, most
entries of each came out other than that float. Every product of two float32s
is exact in float64, so the sums are taken there, through the lowered columns
or straight from the input as before, and are off the exact ones only by the
roundings of their additions, which a bound on the magnitudes of the terms
limits. An entry both ends of whose bound narrow to one float32 is that float;
the rest -- one in some thousands of ordinary data, more where a sum cancels
far below its terms -- are the exact sum of their own products. A sum of whole
numbers or of a few short values, which lands on a halfway point often, and
one that cancels to zero are exact as they stand; a zero is a positive one.
The answer is the same on either path and for any number of threads. It costs
two to four times the float32 arithmetic it replaces.

A float64 convolution gives each entry as the float64 nearest its exact value
in the same places -- the output with its bias, and the gradients of the
input, the weight and the bias -- though float64 has no wider float to take
its sums in. Accumulated in float64, most entries of each came out other than
that float. Each of the three is put instead as what the library already
rounds once. The output is its lowered columns multiplied by the kernel as
float64 matrix products rounded once, one for each group, the bias their
addend: a group of at most twelve output channels a row at a time against
every position at once, each entry carried as `dot` carries one, and a group
of more as the products of its operands cut in two. The input's gradient -- a
transposed convolution's output -- is such products as well: along each axis
the grid's positions fall into as many classes as the stride, each reached by
its own taps of the kernel, and a class is a convolution without a stride of
the incoming gradient by those taps; a position no tap reaches is its bias,
or a zero. The weight's gradient is, for each entry, one dot over every
position of every image -- a product too long to hold at once -- and is taken
a block of positions at a time, each entry's total carried from one block to
the next as `dot` carries one and narrowed once at the end. An entry a bound
leaves open is the exact sum of its own products, a zero is a positive one,
and an infinity or a NaN reaches the entries that read it and no others. It
costs three to six times the float64 arithmetic it replaces going forward,
and from the same to six times over a forward and a backward pass;
`docs/performance.md` has the shapes.

`conv3d` is one two-dimensional convolution of its depth taps set side by
side as channels, so its entries and those of its gradients are rounded once
in the same way, in either width.

A target that is a score -- a probability, a soft label, a per-class
distribution -- receives a gradient whenever it requires one: the regression
losses, `kl_div`, `poisson_nll_loss`, `soft_margin_loss`, both binary cross
entropies, and `cross_entropy` and `focal_loss` given per-class scores all
differentiate it, so a soft label produced by another model trains through the
loss like any other input. Class indices never do, whatever their dtype, and
neither do the `+1`/`-1` labels of `hinge_embedding_loss`, which select a
branch rather than enter one.

An integer target of a regression loss -- `mse_loss`, `l1_loss`, `huber_loss`,
`smooth_l1_loss` and `log_cosh_loss` -- is the integer it is, as it is in
arithmetic: the loss and its gradient are of the exact difference from that
integer, where casting the target to the predictions' dtype first rounded any
past 2^24 for float32 predictions, or 2^53 for float64 ones. `log_cosh_loss`
took the difference rounded to the predictions' dtype, 2^-24 of it for
float32. A Python int, or a list of them, is read the same way.

A loss's `reduction="mean"` -- `cross_entropy`'s against class indices,
`focal_loss`'s, `kl_div`'s mean and `"batchmean"`, and the means of
`poisson_nll_loss`, `log_cosh_loss` and both binary cross entropies -- is the
float nearest the exact mean of its exact terms, not of their rounded values.
A sum rounded and then divided left a fifth to two-fifths of the means not the
nearest, and a float32 count rounded to float32 itself made a mean over
2^24 + 1 terms divide by 2^24.

```python
import minitensor as mt
from minitensor import functional as F
from minitensor import nn

# The nn and functional names are the same object.
print(nn.mse_loss is F.mse_loss)

x = mt.Tensor([[1.0, 2.0], [3.0, 4.0]])
weight = mt.Tensor([[1.0, 0.0], [0.0, 1.0]])
bias = mt.Tensor([0.5, 0.5])
print(F.dense_layer(x, weight, bias).tolist())

predictions = mt.Tensor([[0.2, 0.8]])
targets = mt.Tensor([[0.0, 1.0]])
print(round(float(F.mse_loss(predictions, targets).numpy()), 4))
print(round(float(F.binary_cross_entropy(predictions, targets).numpy()), 4))

logits = mt.Tensor([[2.0, 1.0, 0.1]])
labels = mt.Tensor([[1.0, 0.0, 0.0]])
print(round(float(F.cross_entropy(logits, labels).numpy()), 4))

# A logit of -30 against a target of 1 is a confident, completely wrong
# prediction, so the gradient should be -1 -- the strongest signal the loss
# can give. Taking sigmoid first would round it to zero and lose that.
binary_logit = mt.Tensor([[-30.0]], requires_grad=True)
binary_loss = F.binary_cross_entropy_with_logits(binary_logit, mt.Tensor([[1.0]]))
print(round(float(binary_loss.numpy()), 4))
binary_loss.backward()
print(binary_logit.grad.tolist())
```

```text
True
[[1.5, 2.5], [3.5, 4.5]]
0.04
0.2231
0.417
30.0
[[-1.0]]
```

`unfold` and `fold` are the pair that lets a caller write a convolution the
library does not ship. Every sliding window becomes a column, so the
convolution is one matrix product, and `fold` is the same map run backwards:

```python
import minitensor as mt
from minitensor import functional as F

image = mt.Tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]])
weight = mt.Tensor([[[[1.0, 2.0], [3.0, 4.0]]]])

# One column per window, laid out channel-major then kernel-major.
columns = F.unfold(image, 2)
print(columns.tolist())

built = F.matmul(weight.reshape(1, -1), columns).reshape(1, 1, 2, 2)
print(built.tolist())
print(F.conv2d(image, weight).tolist())

# Overlapping blocks add rather than overwrite, so folding ones counts how many
# blocks read each position -- the divisor that turns a fold into an average.
print(F.fold(mt.Tensor.ones_like(columns), (3, 3), 2).tolist())
```

```text
[[[1.0, 2.0, 4.0, 5.0], [2.0, 3.0, 5.0, 6.0], [4.0, 5.0, 7.0, 8.0], [5.0, 6.0, 8.0, 9.0]]]
[[[[37.0, 47.0], [67.0, 77.0]]]]
[[[[37.0, 47.0], [67.0, 77.0]]]]
[[[[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]]]
```

### Sampling at coordinates

`grid_sample` reads its input at the normalised coordinates in a grid, and
differentiates with respect to *those coordinates* as well as the input. That
is the whole point: it is what makes a spatial transformer, an optical-flow
warp or a deformable convolution trainable, because the network can learn where
to look rather than only what to do with what it found. `interpolate` resamples
onto a regular grid it works out for you; this takes the grid as an argument.
That grid's positions are fractions of whole numbers -- the lower sample an
exact quotient, its weight the remainder over the denominator, kept exactly --
so a weight is right however far along the axis it falls, where one taken from
a rounded position was good to twelve digits a few thousand samples in. Each
output of `interpolate` in `"linear"` and `"bilinear"` modes is then the float
nearest the exact weighted sum of its sources, rounded once, and each entry of
its gradient the float nearest the exact sum of the shares the outputs reading
it send back; formed as interpolations in the element type, an output took a
rounding at each step, and the gradient one for each share. An output on a
sample is that sample, whatever its neighbour holds.

- `input` is `(batch, channels, height, width)` or
  `(batch, channels, depth, height, width)`. `grid` matches its rank and holds
  one coordinate per spatial axis in its last position; the output takes its
  shape from the grid, `(batch, channels, ...grid spatial)`.
- The grid's last axis is in `x, y` order -- and `x, y, z` for a volume -- which
  is the **reverse** of the `H, W` (or `D, H, W`) it indexes. Every framework
  does this and reading it the other way transposes the output silently.
- Coordinates run from `-1` to `1` across the input, whatever its size, so one
  grid works against several resolutions. `align_corners` decides whether those
  two values name the centres of the corner samples or their outer edges.
  Neither is more correct; they differ by half a pixel, and a model trained
  under one reads the wrong place under the other.
- `padding_mode` says what lies outside: `"zeros"` reads nothing there,
  `"border"` holds the edge value, `"reflection"` folds back inside. The last
  two move the coordinate before any neighbour is chosen; `"zeros"` instead
  drops the individual neighbours that fall outside, which is why a coordinate
  half a pixel past the edge still reads half of the edge sample and half of
  nothing.
- `mode="nearest"` takes the single closest sample. Its gradient in the
  coordinate is exactly zero -- rounding is flat between samples -- so a model
  that has to learn *where* to look needs `"bilinear"`.

Folding and clamping are not smooth, and the coordinate gradient says so: one
held against an edge by `"border"` moves the output not at all, and one folded
back by `"reflection"` moves it the other way. Both are invisible in the
forward pass, which is why they are worth stating.

Bicubic sampling is not here, for the same reason `interpolate` stops at
linear: a third resampling rule belongs in both or in neither.

```python
import minitensor as mt
from minitensor import nn

image = mt.Tensor([[[[0.0, 1.0, 2.0, 3.0]]]], dtype="float64")

# x = -1 is sample 0's centre when the corners are aligned; -0.5 is three
# quarters of the way from sample 0 to sample 1.
grid = mt.Tensor([[[[-0.5, 0.0]]]], dtype="float64", requires_grad=True)
read = nn.grid_sample(image, grid, align_corners=True)
print(round(float(read.numpy()[0, 0, 0, 0]), 4))

# The gradient in the coordinate is the local slope of the image, carried
# through the normalisation: one unit per sample, times 3/2 samples per unit
# of coordinate.
read.sum().backward()
print(round(float(grid.grad.numpy()[0, 0, 0, 0]), 4))
```

```text
0.75
1.5
```

### Connectionist temporal classification

`ctc_loss` is for a model whose output is longer than its target and unaligned
with it: speech against a transcript, handwriting against characters. Nothing
says which input step produced which symbol, so the loss is the total
probability of *every* alignment that collapses to the target, where collapsing
merges adjacent equal classes and then deletes the blank. That is exponentially
many paths, summed by a dynamic program over the time axis -- which is why this
is the one loss here that is not an expression over tensors.

- `log_probs` is `(steps, batch, classes)` and is expected to hold log
  probabilities already, the output of a `log_softmax` over the class axis.
  Nothing normalises it here: a caller who has a numerically careful
  log-softmax should not have it undone and redone.
- `targets` is either a padded `(batch, length)` block, read up to each row's
  own target length, or the rows concatenated into a vector -- the second is
  what a caller with wildly uneven targets wants. It may not contain `blank`,
  which stands for emitting nothing and so has no reading inside a target.
- `input_lengths` and `target_lengths` are integer vectors -- `int32` or
  `int64`, one entry per batch element. Steps beyond a sample's input length take no part in its loss and
  receive no gradient.
- `reduction="mean"` divides each loss by its *own* target length before
  averaging, which is what makes the number comparable across batches with
  different targets -- so it is not the mean of what `reduction="none"` returns.
- `zero_infinity=True` replaces the infinite loss of a target too long to fit
  its input, and its gradient, with zero. That is a data problem rather than a
  modelling one, and left alone a single such sample takes the whole batch's
  gradient with it.

A path probability is a product of `steps` numbers below one, so at the few
thousand steps of a real utterance it underflows `float64` many times over; an
implementation that multiplied probabilities would report that every path had
probability zero. Each sum over paths here is kept as a pair of floats times a
power of two of its own, which no product leaves, from each step's
probabilities taken exactly relative to the largest among the classes some
path can hold there; a class no path can hold at a step takes no part. Each
loss, their sum or mean, and each gradient -- the incoming gradient times the
slope, divided by the target length and the batch for a mean -- is the value
of the input's dtype nearest its exact value, ties to even. Where the pairs
cannot settle that, the sums are bounded in whole numbers at more and more
digits until they do; where every such probability is its step's largest,
they are counts of paths, held exactly. A target only one path spells has as
its loss minus the sum of that path's log probabilities, rounded once, and a
step every path crosses on one class gives that class minus the incoming
gradient over the divisor, outright. A slope the bounds still cannot part from a
halfway point at the last level, as only one exactly on it does -- where the
paths split evenly --, is the even value beside it. Classes the target does
not use, and steps past a sample's input length, have a gradient of zero, as
does a sample whose loss is infinite.

A probability `e^-2^34` of its step's largest or less, as where a class is
masked with a huge negative log probability, counts as zero where the paths
through such probabilities lie 1200 bits below the rest. Three cases are left
to a `float64` recursion in the log domain, each step rounding at the size of
its log probabilities: a NaN (which gives NaN) or `+inf` on a class the target
uses, a target where those masked paths may not lie so far below the rest --
every path needs one, say --, and a sample of `2^25` steps or more.

```python
import minitensor as mt
from minitensor import nn

# Six input steps for a three-symbol target, over an alphabet of four
# symbols plus the blank at index 0.
scores = mt.Tensor(
    [[[0.1, 0.9, 0.2, 0.1, 0.0]]] * 6, dtype="float64", requires_grad=True
)
log_probs = mt.log_softmax(scores, -1)
targets = mt.Tensor([[1, 2, 1]], dtype="int64")
inputs = mt.Tensor([6], dtype="int64")
lengths = mt.Tensor([3], dtype="int64")

each = nn.ctc_loss(log_probs, targets, inputs, lengths, reduction="none")
print(round(float(each.numpy()[0]), 4))

# "mean" divides by the target length, so multiplying it back by the three
# symbols recovers the same number for this one-element batch.
averaged = nn.ctc_loss(log_probs, targets, inputs, lengths, reduction="mean")
print(round(float(averaged.numpy()) * 3, 4))

# The gradient with respect to the log probabilities sums to -1 at every
# step. Carried back through the softmax that produced them it sums to
# zero instead, since shifting every score by the same amount changes
# nothing.
each.sum().backward()
gradient = scores.grad.numpy()
print(max(abs(float(gradient[t].sum())) for t in range(6)) < 1e-12)
```

```text
3.8573
3.8573
True
```

## 6) Neural network module (`minitensor.nn`)

### Layers & containers

- `Module` (base class)
- `DenseLayer`
- `Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, device=None, dtype=None)`
- `Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, device=None, dtype=None)`
  -- both take `padding="valid"` or `padding="same"` as `conv2d` does; a layer
  built with `"same"` shows it in its `repr`, and `Conv1d.padding` reads `"same"`
- `MaxPool2d(kernel_size, stride=None, padding=None)`
- `AvgPool2d(kernel_size, stride=None, padding=None, count_include_pad=True)`
- `MaxPool1d(kernel_size, stride=None, padding=0)`
- `AvgPool1d(kernel_size, stride=None, padding=0, count_include_pad=True)`
- `AdaptiveAvgPool2d(output_size=None)`, `AdaptiveMaxPool2d(output_size=None)`
  -- pool `[N, C, H, W]` to `output_size`, one integer for both axes or a
  pair; without one, to a single cell, the global pool
- `AdaptiveAvgPool1d(output_size=None)`, `AdaptiveMaxPool1d(output_size=None)`
  -- the same over `[N, C, L]`, to one integer length
- `BatchNorm1d(num_features, eps=1e-5, momentum=0.1, affine=True, device=None, dtype=None)`
- `BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, device=None, dtype=None)` -- with `affine=False` the layer only normalizes: it has no `weight` or `bias`, and nothing for an optimizer to train
- `LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True, device=None, dtype=None)`
- `RMSNorm(normalized_shape, eps=1e-6, elementwise_affine=True, device=None, dtype=None)`
- `Embedding(num_embeddings, embedding_dim, padding_idx=None, device=None, dtype=None)`
- `LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, bidirectional=False, device=None, dtype=None)`
- `GRU(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, bidirectional=False, device=None, dtype=None)`
- `MultiheadAttention(embed_dim, num_heads, bias=True, is_causal=False, device=None, dtype=None)`
- `Dropout`, `Dropout2d`
- `Sequential` (container of modules). It holds the modules it is given, not
  copies: a change made through the container or through one of its modules
  -- training, `requires_grad_`, `train()`/`eval()`, `load_state_dict`, the
  running statistics a forward pass updates -- is made to both, because there
  is only one. `model = nn.Sequential([backbone, head])` followed by
  `backbone.requires_grad_(False)` freezes the backbone inside `model`.
  A module belongs to at most one `Sequential`, and to it once; a `Sequential`
  cannot hold itself or one it is inside. Each is refused with a `ValueError`.
  Use `copy.deepcopy(module)` for a second, independent module. A module is
  free again once the `Sequential` holding it is gone.
  `model[i]` is the module that was added at position `i` -- the same object,
  so `model[0].requires_grad_(False)` freezes it in `model` -- with negative
  indices counting from the end; `len(model)` and `for part in model` follow
  the same order, and `repr(model)` lists each part under its index.
  `model.append(module)` adds one at the end, named by its position as the
  modules it was built with are, and `model.add_module(name, module)` adds
  one under a name; `model.named_children()` lists `(name, module)` pairs,
  the names its `state_dict` keys start with.

#### Pooling layers

`MaxPool2d` and `AvgPool2d` take `[N, C, H, W]` inputs and reduce each
`kernel_size` window of every channel. `stride` defaults to `kernel_size` --
pooling's convention, and unlike convolution, which defaults to 1 -- so
`MaxPool2d((2, 2))` halves both spatial dimensions. `padding` may not exceed
half the window, since a window lying entirely in the padding has no defined
maximum.

For `AvgPool2d`, `count_include_pad` decides whether padded cells count towards
the divisor. The functional forms are `functional.max_pool2d(input,
kernel_size, stride=None, padding=None, return_indices=False)` and
`functional.avg_pool2d(input, kernel_size, stride=None, padding=None,
count_include_pad=True)`.

Each mean an average pool gives is the float nearest the exact sum of its
window over the divisor, rounded once, for float32 and float64 alike; and each
entry of its gradient is the float nearest the exact sum, over the windows that
read that cell, of each window's gradient over its own divisor. That holds with
a stride, with padding counted or not, for the 1-D forms, and for the adaptive
pools -- `AdaptiveAvgPool2d`, `AdaptiveAvgPool1d` and their functional forms
`adaptive_avg_pool2d(input, output_size)` and `adaptive_avg_pool1d(input,
output_size)` -- whose windows are sized by the ratio of the two extents and so
need not share a divisor. A mean or a gradient whose exact value is zero is a
positive zero. Accumulated in the element type and divided, as they were, a
window's mean took a rounding for each value past the first and one more, and
a cell read by several windows took one for each of their shares.

With `return_indices` the max pooling returns `(values, indices)` rather than
one tensor, each index a flat offset into the unpadded input plane. The kernel
finds that position anyway -- the backward pass has to send the gradient to the
element that won -- so asking for it costs one copy of a vector that already
exists, and only when asked. It is what `max_unpool2d` scatters back into, and
because the padding may not exceed half the window, every index names a real
element. Where windows overlap, one element can win several of them; its
gradient is then the float nearest the exact sum of theirs, rounded once,
where it was added one window at a time in the element type.

```python
import minitensor as mt

features = mt.nn.Sequential(
    [
        mt.nn.Conv2d(1, 8, (3, 3), padding=(1, 1)),
        mt.nn.ReLU(),
        mt.nn.MaxPool2d((2, 2)),
    ]
)
out = features(mt.Tensor([[[[0.0] * 8] * 8]]))
print(out.shape)
```

```text
Shape([1, 8, 4, 4])
```

#### Transformer layers

`LayerNorm` and `RMSNorm` normalize over the trailing `normalized_shape`
dimensions, given as an int or a sequence of ints. `LayerNorm` learns a scale
and a shift; `RMSNorm` learns only a gain, matching its no-mean-subtraction
definition. Setting `elementwise_affine=False` drops the learned parameters
entirely.

`Embedding` maps integer token ids (int32 or int64) to rows of a learned
`[num_embeddings, embedding_dim]` matrix; output shape is the input shape with
`embedding_dim` appended. Ids are range-checked. A token given as `padding_idx`
keeps a fixed zero embedding and receives no gradient.

`MultiheadAttention` takes batch-first `(batch, seq, embed_dim)` input, where
`embed_dim` must be divisible by `num_heads`. That is the other way round from
`LSTM` and `GRU`, which are `(seq, batch, input_size)` unless constructed with
`batch_first`. Feeding this one a sequence-first tensor is not an error -- the
shapes fit, the output comes back the right size, and it is attention over the
wrong axis -- so a stack that mixes the two needs a transpose between them. Calling the layer performs
self-attention; `is_causal=True` makes it autoregressive. For cross-attention
use:

- `forward_qkv(query, key, value, attn_mask=None, is_causal=None)` -- `key` and
  `value` must share a batch size and sequence length, while `query` may have
  its own; the output follows the query's length. `attn_mask` broadcasts to the
  per-head scores `(batch, heads, query_seq, key_seq)`. `is_causal` defaults
  to the layer's own setting, so a layer built causal stays causal here; pass
  it to override.

```python
import minitensor as mt
from minitensor import nn

embed = nn.Embedding(32000, 512)
norm = nn.RMSNorm(512)
attn = nn.MultiheadAttention(512, 8, is_causal=True)

tokens = mt.Tensor([[1, 42, 7]], dtype="int64")
hidden = embed(tokens)
hidden = hidden + attn(norm(hidden))  # pre-norm residual block
```

### Activations

- `ReLU`
- `LeakyReLU`
- `Sigmoid`
- `Tanh`
- `GELU(approximate="tanh")` — the tanh approximation by default, which is what
  the layer is for: half again as quick as the error function. The free `gelu`
  defaults the other way, and the two differ by about `5e-4`, so a model that
  wants those values builds its layers with `approximate="none"`.
- `ELU`
- `Softmax`

### Losses

- `MSELoss`
- `MAELoss`
- `HuberLoss(delta=1.0, reduction="mean")`
- `LogCoshLoss`
- `SmoothL1Loss(reduction="mean", beta=1.0)`
- `CrossEntropyLoss(weight=None, ignore_index=-100, reduction="mean", label_smoothing=0.0)`
- `BCELoss`
- `BCEWithLogitsLoss(reduction="mean", pos_weight=None)`
- `FocalLoss(alpha=0.25, gamma=2.0, reduction="mean")`

The 1-D convolution and pooling operations are implemented by giving the signal
a singleton height and deferring to their 2-D counterparts, so there is one
implementation of the window arithmetic and one backward pass rather than two to
keep in agreement. The reshapes are autograd-aware, so gradients flow normally.
As for the 2-D forms, `stride` defaults to `kernel_size` for pooling but to 1
for convolution — the same value produces different output lengths through the
two, so it is worth being explicit.

`LSTM` and `GRU` take `(seq, batch, input_size)`, or `(batch, seq, input_size)`
when `batch_first=True`. Calling the layer returns just the output sequence;
`forward_with_state(input, hx=None, cx=None)` also returns the final states,
shaped `(num_layers * num_directions, batch, hidden_size)` regardless of
`batch_first` -- two directions for a bidirectional layer, the forward one
first in each layer. Initial states take the same shape:

- `LSTM` returns `(output, (h_n, c_n))` and accepts both `hx` and `cx`, or
  the `(h, c)` pair it returned as `hx` -- so one chunk's final state is the
  next chunk's initial state.
- `GRU` returns `(output, h_n)` and rejects a cell state.

States default to zeros when omitted. Parameters are drawn from
`U(-1/sqrt(hidden_size), 1/sqrt(hidden_size))`, biases included — the convention
for recurrent layers, unlike the zero biases elsewhere in `nn`. Gate blocks are
packed along the first axis of each weight matrix in the order `i, f, g, o` for
LSTM and `r, z, n` for GRU.

The GRU candidate is `tanh(W_in x + r * (W_hn h + b_hn))` — the reset gate scales
the *projected* hidden term, so it also scales `b_hn`. That is not the same
function as `tanh(W_in x + W_hn (r * h) + b_hn)`, and the difference is large
rather than a rounding artefact.

With `bidirectional=True` each layer also runs over the reversed sequence and
the two passes are concatenated along the feature axis, so `output_size` becomes
`2 * hidden_size` and every layer after the first consumes that width. The
reverse pass is realigned onto the input's timeline before being joined, so
position `t` of the output always pairs the two directions' states *for that
timestep*. State tensors gain a row per direction — `(num_layers * directions,
batch, hidden_size)` — ordered layer-0-forward, layer-0-reverse, layer-1-forward
and so on, the same order as the parameter names `*_l{k}` and
`*_l{k}_reverse`.

Every matmul in both layers is built from ordinary autograd-aware operations,
so the backward pass through the unrolled sequence is derived by the existing
graph rather than hand-written. That is the safer choice for a recurrence.

The elementwise part of each step is the exception. Composed, it was thirteen
tensors retained per timestep for the LSTM and twelve for the GRU, and at
`hidden=128, batch=8` the backward's per-step cost grew fourfold between `T=16`
and `T=256` as those intermediates left cache. Each is now a single fused
operation. Forward and backward together, median of five blocks in steady
state:

| T | LSTM | GRU |
| --- | --- | --- |
| 16 | 6.72 → 5.41 ms | 12.06 → 7.43 ms |
| 64 | 40.39 → 36.17 ms | 35.35 → 21.78 ms |
| 256 | 351.98 → 281.48 ms | 332.96 → 247.26 ms |

Resident memory at `T=256` falls from 82 MB to 68 MB for the LSTM and from
72 MB to 50 MB for the GRU.

The forward is bit-for-bit what the composed form produced — the same
vectorized `sigmoid` and `tanh` kernels, in the same operand order, including
the `(1 - z) * n + z * h` form that lets a saturated GRU update gate pass the
previous state through exactly. The gradients are not: their slopes are taken
of each step's logits and cell state, formed again in float64, rather than of
the activations the forward rounded. Those were `i (1 - i)`, `1 - tanh(c)^2`
and the like, differences of numbers near one that lost their digits as a gate
saturated and were zero from a logit of 17 in float32, leaving gradients up to
a million ulps out for ordinary logits. Each gradient is now the float32 nearest
the exact one, and a float64 one within a dozen ulps or so -- where the cell
state cancels to within 2^-50 of its two terms, or a GRU's state before matches
its candidate as closely, within 2^-95 of those terms. The slopes cost some
exponentials an element: at `hidden=128` the backward takes about a quarter
longer than it did with the rounded activations. For them the LSTM keeps each
step's logits, and the GRU both its projections, two more rows of `hidden` a
step than its activations took. Every parameter of eight configurations of
these layers is still value-checked against central differences. The matmuls
that produce the gates are still ordinary operations, so the gradients to the
weights and to the previous hidden state still come from the graph.

Packed (variable-length) sequences are not implemented.

```python
import minitensor as mt
from minitensor import nn

lstm = nn.LSTM(input_size=3, hidden_size=4, num_layers=2)
sequence = mt.zeros(5, 2, 3)
output, (h_n, c_n) = lstm.forward_with_state(sequence)
print(output.shape, h_n.shape, c_n.shape)

gru = nn.GRU(input_size=3, hidden_size=4, batch_first=True)
print(gru(mt.zeros(2, 5, 3)).shape)

# Bidirectional: the feature axis carries both directions.
bi = nn.GRU(input_size=3, hidden_size=4, bidirectional=True)
output, h_n = bi.forward_with_state(mt.zeros(5, 2, 3))
print(output.shape, h_n.shape, bi.output_size)
```

```text
Shape([5, 2, 4]) Shape([2, 2, 4]) Shape([2, 2, 4])
Shape([2, 5, 4])
Shape([5, 2, 8]) Shape([2, 2, 4]) 8
```

### Weight initialization (`minitensor.nn.init`)

The built-in layers initialize their own weights. These are for parameters you
create yourself -- a `plugins.CustomLayer`, or a tensor you drive through the
functional API.

They are **factories**, not in-place initialisers: each takes a shape and returns a new tensor, which is also how every layer in `nn`
builds its parameters. To re-initialize an existing parameter, build a new
tensor and assign it.

Six of the fan-based schemes are also available as top-level tensor
constructors -- `mt.xavier_uniform(shape)`, `mt.he_normal(shape)` and so on,
each with a `_like` variant that takes a reference tensor instead of a shape.
Those are the same schemes drawing from the same code, with **one deliberate
difference**: they default to `requires_grad=False`, because they sit beside
`mt.zeros` and `mt.randn` as ways to make a tensor. The `nn.init` spelling
defaults to `requires_grad=True`, because it exists to make a *parameter*, and
a parameter created without it does not train and says nothing. Both accept the
argument explicitly, so pass it when it matters.

| Function | Distribution |
| --- | --- |
| `zeros(shape)` / `ones(shape)` / `constant(shape, value)` | Fixed value. |
| `uniform(shape, a=0.0, b=1.0)` | Uniform over `[a, b)`. |
| `normal(shape, mean=0.0, std=1.0)` | Normal. |
| `truncated_normal(shape, mean=0.0, std=1.0, lower=None, upper=None)` | Normal confined to `[lower, upper]`, defaulting to two deviations either side. |
| `xavier_uniform(shape)` / `xavier_normal(shape)` | Glorot & Bengio (2010); scale from `fan_in + fan_out`. |
| `he_uniform(shape)` / `he_normal(shape)` | He et al. (2015); scale from `fan_in`. For ReLU networks. |
| `lecun_uniform(shape)` / `lecun_normal(shape)` | LeCun et al. (1998); scale from `fan_in`. |
| `calculate_fan_in_and_fan_out(shape)` | The `(fan_in, fan_out)` the schemes above derive their scale from. |

`kaiming_uniform`/`kaiming_normal` and `glorot_uniform`/`glorot_normal` are the
same functions under the other spelling of each name.

All of them take `dtype="float32"`, `device=None` and `requires_grad=True`.
Everything but `constant` (and its `zeros`/`ones` shorthands) draws from a
continuous distribution and so requires a float dtype.

A weight is stored `[out_features, in_features]`, so `fan_in` is the **trailing**
dimension; a convolution weight `[out_channels, in_channels, kh, kw]` scales
both fans by the receptive field. Reading those the wrong way round is the
usual way a hand-rolled initializer goes wrong, which is what
`calculate_fan_in_and_fan_out` is exposed for:

```python
from minitensor.nn import init

print(init.calculate_fan_in_and_fan_out([512, 256]))
print(init.calculate_fan_in_and_fan_out([32, 3, 5, 5]))

weight = init.he_normal([8, 4])
print(tuple(weight.shape), weight.dtype, weight.requires_grad)
```

```text
(256, 512)
(75, 800)
(8, 4) float32 True
```

### Common utilities

- `layer.parameters()` returns handles for optimizers. Each shares its
  parameter's storage and identity, so a step through it is the layer's step,
  but its `requires_grad` flag is its own: setting it does not freeze the
  layer.
- `layer.train(mode=True)` and `layer.eval()` set the mode and return the
  module; `layer.training` reads it back. A module starts in training mode,
  and setting the mode of a `Sequential` sets it on everything inside.
- `layer.named_parameters()` returns `(name, handle)` pairs in the order
  `parameters()` gives, under the names `state_dict()` uses -- `1.0.bias` for
  the bias of the first layer of a `Sequential`'s second part.
- `layer.buffers()` and `layer.named_buffers()` do the same for the state a
  module keeps and saves but does not train, such as a batch norm's running
  statistics.
- `layer.astype(dtype)` converts every parameter and floating-point buffer to
  `'float32'` or `'float64'` in place and returns the module; each parameter
  keeps its `requires_grad`. The tensors are new ones, so build the optimizer
  after converting. A layer refuses an input whose dtype differs from its
  parameters, and names itself when it does.
- `layer.requires_grad_(False)` freezes the module and returns it;
  `layer.requires_grad_()` unfreezes it. A frozen module records nothing for
  its parameters, a backward pass leaves them without a gradient, and an
  optimizer holding them steps past them -- weight decay included, so an
  optimizer built over the whole model can be kept while part of it is
  frozen, and it trains that part again once unfrozen, even if a checkpoint
  was loaded into it in between. Gradients still flow through a frozen module
  to its input, and its buffers still update in training mode; `eval()` is
  what stops those. A part of a `Sequential` is frozen the same way, before or
  after it was added.
- `layer.zero_grad(set_to_none=False)` clears the gradient of every trainable
  tensor the module owns -- `optimizer.zero_grad()` without an optimizer, for
  zeroing one branch of a model or for a loop that does its own stepping. Both
  spellings clear the same gradients, and both leave `parameter.grad` as
  `None`: the gradient lives in the autograd graph, and clearing it removes it
  rather than leaving a zero tensor behind.

## 7) Optimizers (`minitensor.optim`)

### Built-in optimizers

- `SGD(params, lr, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False)`
- `Adam(params, lr=1e-3, betas=None, beta1=None, beta2=None, eps=1e-8, weight_decay=0.0, amsgrad=False)`
- `AdamW`
- `RMSprop(params, lr, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=False)`
- `NAdam(params, lr=0.002, betas=None, beta1=None, beta2=None, eps=1e-8, weight_decay=0.0, momentum_decay=0.004)` — betas default to `(0.9, 0.999)`
- `Adagrad(params, lr=0.01, lr_decay=0.0, weight_decay=0.0, initial_accumulator_value=0.0, eps=1e-10)`
- `Lion(params, lr=1e-4, betas=None, beta1=None, beta2=None, weight_decay=0.0)`
- `Adadelta(params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0)`
- `Adamax(params, lr=0.002, betas=None, beta1=None, beta2=None, eps=1e-8, weight_decay=0.0)`
- `RAdam(params, lr=0.001, betas=None, beta1=None, beta2=None, eps=1e-8, weight_decay=0.0)`
- `Rprop(params, lr=0.01, etas=(0.5, 1.2), step_sizes=(1e-6, 50.0))`

An optimizer that takes betas takes them as a `betas=(beta1, beta2)` pair or
as `beta1=`/`beta2=`; naming one alone keeps the default for the other, and
giving the pair together with either is refused.

`SGD`'s `dampening` scales the incoming gradient by `1 - dampening` before it
enters the momentum buffer, so the buffer leans further on its history. The
first step is exempt: the buffer is seeded with the gradient itself rather
than being damped from nothing. `nesterov=True` requires
`dampening=0` — the lookahead `grad + momentum * buf` is only the right
extrapolation when `buf` accumulated the undamped gradient.

Each `SGD` step stores, for every element, the float nearest the exact value
of its formula in the values stored before it, rounded once:

```text
buf   = momentum * buf + (1 - dampening) * (grad + weight_decay * param)
param = param - lr * buf                                              (momentum)
param = param - lr * (grad + weight_decay * param + momentum * buf)   (nesterov)
param = param - lr * (grad + weight_decay * param)                    (no momentum)
```

with `buf = grad + weight_decay * param` on the first step and the new `buf`
in the parameter's step. A float32 parameter takes the hyperparameters as the
float64s they were given rather than narrowed to float32 first: `lr=0.01` is
the float64 `0.01`, a hair above 1/100, where the float32 one lies below it.
A `weight_decay` of zero has no term at all, so an infinite parameter stays
infinite rather than meeting `0 * inf`. A step whose exact value is zero is a
negative zero only where every product in its formula, the parentheses
multiplied out, is one; a step that rounds to zero keeps the sign of its
exact value.

Each `Adam` and `AdamW` step does the same, for step `t`:

```text
g'    = grad + weight_decay * param                       (Adam's decay)
m     = beta1 * m + (1 - beta1) * g'
v     = beta2 * v + (1 - beta2) * g' ** 2
param = param - lr * weight_decay * param                 (AdamW's decay)
              - lr * m / (1 - beta1 ** t) / (sqrt(v / (1 - beta2 ** t)) + eps)
```

each line the float nearest its exact value in the values stored before it
-- the new `m` and `v` in the parameter's step, and for `amsgrad=True` the
largest `v` so far -- with the hyperparameters read as the float64s they were
given. The bias corrections are taken as `-expm1(t log beta)`, which keeps
the digits of a `beta ** t` near one, the step as pairs of floats settled by
a bound, and in whole numbers where the bound cannot say: there a total on
or beside the halfway point between two floats is compared with it exactly,
for bias corrections whose `beta ** t` has at most some 65,000 bits -- 1,236
steps of `beta=0.999` -- so that a step exactly halfway goes to the even
float and one that cancels the parameter leaves `+0`. Written out in the
parameter's dtype, every operation rounded, a float32 parameter taking every
hyperparameter at float32 first -- `1 - 0.9` as `0.10000002` -- and AdamW's
decay and step rounded the parameter twice: a fifth of each step's values
were not the nearest float.

`Adagrad`, `Adamax` and `RMSprop` do the same, `g' = grad + weight_decay *
param`:

```text
Adagrad   sum   = sum + g' ** 2
          param = param - lr / (1 + (t - 1) * lr_decay) * g' / (sqrt(sum) + eps)
Adamax    m     = beta1 * m + (1 - beta1) * g'
          u     = max(beta2 * u, abs(g'))         (each side rounded once)
          param = param - lr / (1 - beta1 ** t) * m / (u + eps)
RMSprop   v     = alpha * v + (1 - alpha) * g' ** 2
          c     = alpha * c + (1 - alpha) * g'    (centered)
          buf   = momentum * buf + g' / (sqrt(v - c ** 2) + eps)
          param = param - lr * buf                (with momentum)
          param = param - lr * g' / (sqrt(v - c ** 2) + eps)
```

each line the float nearest its exact value in the values stored before
it, the centered variance's difference taken exactly. Written out in the
dtype, a centered variance that all but cancelled was its own roundings.

`RAdam` does the same as `Adam`, its decay coupled, its step rectified:

```text
rho   = 2 / (1 - beta2) - 1 - 2 * t * beta2 ** t / (1 - beta2 ** t)
param = param - lr * r / (1 - beta1 ** t) * m / (sqrt(v / (1 - beta2 ** t)) + eps)
                                                            (rho above five)
param = param - lr / (1 - beta1 ** t) * m                   (otherwise)
```

for the rectifier `r = sqrt((rho - 4) (rho - 2) rho_inf / ((rho_inf - 4)
(rho_inf - 2) rho))`, `rho_inf = 2 / (1 - beta2) - 1`, each parameter the
float nearest its exact value and whether `rho` passes five decided on its
exact value. Written out in float64, a `beta2 ** t` near one kept none of
the digits that decide it -- for `beta2 = 1 - 2 ** -52` the fourth step's
`rho` came out 7 rather than just under 4, and rectified steps began two
steps early.

`Adadelta` does the same, `g' = grad + weight_decay * param`:

```text
v     = rho * v + (1 - rho) * g' ** 2
param = param - lr * g' * sqrt((u + eps) / (v + eps))
u     = rho * u + (1 - rho) * g' ** 2 * (u + eps) / (v + eps)
```

each line the float nearest its exact value in the values stored before it
-- the new `v` in both later lines, the old `u` -- and a step exactly
halfway between two floats going to the even one.

`NAdam` does the same, `g' = grad + weight_decay * param`, for step `t`:

```text
mu_k    = beta1 * (1 - 0.96 ** (k * momentum_decay) / 2)
product = product * mu_t                     (float64, starting at one)
m       = beta1 * m + (1 - beta1) * g'
v       = beta2 * v + (1 - beta2) * g' ** 2
param   = param - lr * (a * g' + b * m) / (sqrt(v / (1 - beta2 ** t)) + eps)
```

for `a = (1 - mu_t) / (1 - product)` and `b = mu_(t+1) / (1 - product *
mu_(t+1))` in the new `product`: each line the float nearest its exact value
in the values stored before it, `0.96` the float64 nearest it and its powers
taken to as many digits as that needs. A step exactly halfway between two
floats goes to the even one, and one that cancels the parameter leaves
`+0`, where the powers of 0.96 it takes are rational -- `k *
momentum_decay` a whole number up to 1,310 -- or `beta1` is zero, its bias
correction as short as Adam's needs. Written out in the dtype, a float32
parameter took its coefficients at float32 and every operation rounded, and
the running product multiplied in each `mu` already rounded.

Each of these steps takes `g' = grad + weight_decay * param` exactly:
where the decay all but cancels the gradient, rounding `weight_decay *
param` first would leave `g'` nothing but that rounding's error, and where
their product lies below the least float64, nothing at all.

`Lion` and `Rprop` store the nearest floats too. Lion's update direction is
the sign of the exact `beta1 * m + (1 - beta1) * grad`, and its parameter
and momentum are each a short sum of products rounded once; each Rprop step
size is the float nearest the exact product with `eta_plus` or `eta_minus`
as given, clamped to the step bounds as the dtype holds them. Written out in
the dtype, a float32 parameter took each at float32 -- `eta_plus=1.2` as
`1.2000000477` -- and Lion's direction was the sign of a rounded sum.

`NAdam` (Dozat, 2016) is Adam with Nesterov momentum: the step uses the momentum
the *next* iterate will carry rather than the current one, so it begins
decelerating before overshooting rather than after. Its momentum coefficient is
scheduled rather than fixed —
`mu_t = beta1 * (1 - 0.5 * 0.96^(t * momentum_decay))` — starting near
`beta1 / 2` and rising toward `beta1`, which damps the first steps while the
moment estimates are still poor. The running product of every `mu` so far
replaces Adam's `beta1^t` in the bias correction, so it is optimizer state rather
than something recomputed per step.

`Adagrad` accumulates a running *sum* of squared gradients where RMSprop keeps
an exponential moving average. The denominator therefore never shrinks, and each
parameter's effective step `lr / (sqrt(sum) + eps)` decays monotonically — under
a constant gradient, exactly as `1/sqrt(t)`. That is the point of the method: a
coordinate whose gradient is rare accumulates little and keeps moving at close to
the full learning rate, which is what makes it suit sparse features. It is also
why Adagrad stalls on long runs, and why the moving-average methods exist.
`lr_decay` shrinks the rate further as `lr / (1 + (t - 1) * lr_decay)`, and
`initial_accumulator_value` starts the sum above zero to damp the first steps.
Its `eps` default is `1e-10` rather than the `1e-8` used elsewhere, because
it floors a quantity that only grows.

`Lion` (Chen et al., 2023) updates parameters by the *sign* of an interpolated
momentum, so every parameter moves by exactly `lr` regardless of gradient
magnitude, and it stores one momentum buffer per parameter instead of Adam's
two. Because the step size is uniform, a Lion learning rate is typically 3-10x
smaller than the AdamW one, with a correspondingly larger `weight_decay`. Its
beta defaults are `(0.9, 0.99)` -- not Adam's `(0.9, 0.999)`.

`Adadelta` (Zeiler, 2012) is the answer to a dimensional complaint about the
methods above it: a gradient divided by a running magnitude of gradients is a
pure number, so their step is measured in nothing at all and the learning rate
has to carry the parameter's units. Adadelta multiplies by a running magnitude
of its own past *steps* as well, so the answer comes out in the parameter's
units and `lr` defaults to 1 — a multiplier rather than the scale that decides
whether the run converges. Gradients six orders of magnitude apart give steps
within a factor of four of each other. `rho` decays both running averages and
`eps` sits under both square roots, so it is also what seeds the very first
step.

`Adamax` (Kingma & Ba, 2015) is Adam with the second moment measured by a
decaying infinity norm — `u = max(beta2 * u, |g|)` — rather than a mean of
squares. One enormous gradient sets the denominator and then leaves it at
exactly `beta2` per step, where squaring it into an average takes far longer to
forget. There is also no second bias correction: a maximum of a decaying
sequence is not shrunk towards zero by starting at zero the way a mean is.

`RAdam` (Liu et al., 2020) scales Adam's early steps by the variance its
second-moment estimate actually has. In the first few steps that estimate is
built from almost no samples, so its variance is enormous and the steps are
wild — which is what a linear warmup schedule exists to paper over. RAdam
computes the estimate's effective sample count and applies the correction that
variance implies, so the warmup falls out of the method rather than being tuned
into it. Below five effective samples there is no usable estimate at all and it
takes a plain, non-adaptive step.

`Rprop` (Riedmiller & Braun, 1993) reads only the *sign* of the gradient. It
keeps a step size per parameter and moves by exactly that: a step whose
direction agrees with the last grows by `etas[1]`, one that reverses shrinks by
`etas[0]` and is not taken at all, because reversing means the last step went
past a minimum. Gradients twelve orders of magnitude apart but agreeing in sign
take an identical path. That makes it immune to badly scaled gradients and
useless on mini-batches, where a noisy sign flips for reasons that have nothing
to do with the surface — it is a full-batch method.

`Adam`'s `amsgrad=True` keeps the running *maximum* of the second moment
instead of its current value, so the denominator never shrinks and the step
size is monotonically non-increasing per coordinate. It is the fix for Adam's
non-convergence on problems where a rare large gradient would otherwise be
forgotten by the moving average.

### Gradient clipping

In `minitensor.nn`:

- `clip_grad_norm_(parameters, max_norm)` -- scales every gradient in place so
  their combined L2 norm is at most `max_norm`, and returns the norm *before*
  clipping so a training loop can log it. Where the exact norm `N` is above
  `max_norm`, each value `g` becomes the float nearest
  `g * max_norm / (N + 1e-6)`, `1e-6` the float64 nearest it: one rounding,
  from the exact `N` rather than a rounded one, and every value is read
  before any is scaled. Whether to clip is decided on the exact norm too, so a
  norm that rounds to `max_norm` is clipped only where it is above it. An
  infinite value makes the norm infinite, so each finite value becomes a zero
  of its sign and the infinite one NaN; a NaN leaves the norm NaN and every
  value as it is.
- `clip_grad_value_(parameters, clip_value)` -- clamps to
  `[-clip_value, clip_value]`. Pass `min_value=`/`max_value=` instead for an
  asymmetric range.
- `grad_norm(parameters)` -- the same norm, without modifying anything: the
  float64 nearest the exact root of the sum of every value's square, however
  far the squares fall outside the float64 range.
- `count_parameters_with_gradients(parameters)` -- how many currently hold one.

Parameters without a gradient are skipped rather than rejected, so passing
`model.parameters()` before the first `backward()` is a no-op. Only float
gradients participate. `parameters` is any iterable of tensors, or a single
tensor; a tensor listed twice is refused, since its gradient would count twice
toward the norm and be scaled twice.

```python
import minitensor as mt
from minitensor import nn, optim

parameter = mt.zeros((1,), requires_grad=True)
optimizer = optim.SGD([parameter], 1.0)

optimizer.zero_grad(True)
(parameter * mt.full((1,), 1000.0)).sum().backward()
print(round(nn.clip_grad_norm_([parameter], 2.0), 4))
optimizer.step()
print(round(abs(float(parameter.numpy()[0])), 4))
```

```text
1000.0
2.0
```

### Learning-rate schedulers

A scheduler wraps an optimizer, owns the step counter, and writes each step's
rate back to `optimizer.lr`. Constructing one applies the schedule's step-0
value immediately, so `LinearWarmupLR` starts at zero.

- `ConstantLR(optimizer)` -- holds the rate.
- `StepLR(optimizer, step_size, gamma=0.1)` -- `base_lr * gamma ** (t // step_size)`.
- `ExponentialLR(optimizer, gamma)` -- `base_lr * gamma ** t`.
- `CosineAnnealingLR(optimizer, t_max, eta_min=0.0)` -- half cosine from `base_lr` down to `eta_min` over `t_max` steps, then held.
- `LinearWarmupLR(optimizer, warmup_steps)` -- linear ramp from 0 to `base_lr`, then held.
- `PolynomialDecayLR(optimizer, decay_steps, end_lr=0.0, power=1.0)` -- `(base_lr - end_lr) * (1 - t/decay_steps) ** power + end_lr`, then held at `end_lr`.
- `MultiStepLR(optimizer, milestones, gamma=0.1)` -- multiplies by `gamma` once per milestone passed.

Every schedule is relative to the learning rate the optimizer had when the
scheduler was constructed (`scheduler.base_lr`); assigning to `optimizer.lr`
afterwards does not move the schedule. `get_lr(step)` evaluates the schedule at
any step without applying it, and `get_last_lr()` returns what was last written.

Each rate is the float64 nearest its formula's exact value, ties to even:
`base_lr * gamma ** n` from the exact power, the cosine of the exact
`pi * t / t_max` (exact where `t / t_max` is 0, 1/3, 1/2, 2/3 or 1, the steps
where the cosine is rational), `base_lr * t / warmup_steps` as an exact
ratio, and `(1 - t / decay_steps) ** power` from the exact quotient. In plain
float64 each rate was rounded several times: once for each multiplication of
a power, `pi * t / t_max` before its cosine, `t / warmup_steps` before its
product and `1 - t / decay_steps` before its power. So `ExponentialLR` with
`gamma=0.9` gives `0.4782969000000001` at step 7, where seven multiplications
gave one ulp more.

```python
import minitensor as mt
from minitensor import optim

parameter = mt.zeros((2,), requires_grad=True)
optimizer = optim.SGD([parameter], 1.0)
scheduler = optim.StepLR(optimizer, step_size=2, gamma=0.5)

rates = [optimizer.lr]
for _ in range(4):
    scheduler.step()
    rates.append(optimizer.lr)
print(rates)
```

```text
[1.0, 1.0, 0.5, 0.5, 0.25]
```

### Base optimizer API

`Optimizer` is the shared base class; every optimizer above subclasses it, so
`isinstance(opt, optim.Optimizer)` identifies any of them.

All optimizer classes take their parameters as an iterable of tensors, each
once: a parameter listed twice would have its gradient applied twice per
step, so it is refused with a `ValueError` naming both positions.

All optimizer classes share a common interface:

- `step()` -- apply parameter updates and consume the gradients it applied.
  Gradients belonging to parameters this optimizer does not hold are left
  alone, so several optimizers can step off one backward pass.
- `zero_grad(set_to_none: bool = False)` -- clear the gradients of the
  parameters it holds. A parameter without one is left without one, so a
  parameter the next backward pass does not reach is skipped by `step()`
  rather than stepped with a zero gradient.
- `lr` property -- read/write learning rate.
- `step_count` property -- how many steps have been applied.
- `state_dict()` / `load_state_dict(state)` -- snapshot and restore the
  optimizer's own state, its learning rate included: a rate changed by hand
  as training went is where the run is. To resume at a different rate, set
  `lr` after loading.
- `save(path)` / `load(path)` -- the same, through a file.
- The state `state_dict()` returns pickles and copies, so a checkpoint can be
  one file holding the model's state dict, the optimizer's and a scheduler's
  together. It travels as the bytes `save` writes, and corrupt bytes are
  refused as a corrupt file is.

### Checkpointing a training run

Saving the model saves the weights. It does not save the optimizer, and for
every optimizer here except plain SGD that is only half the run: momentum
buffers, squared-gradient averages and the step count all live in the
optimizer. Reconstructing one from scratch restarts Adam's bias correction
from `t = 0`, so the first step after the resume is an outsized one -- on a
small regression it moved the parameters 2.05x as far as the step it was
supposed to be continuing.

Save both, and the resumed run is bit-identical to the uninterrupted one:

```python
import os
import tempfile

import minitensor as mt
from minitensor import nn, optim


def build():
    return nn.Sequential([nn.DenseLayer(4, 8), nn.ReLU(), nn.DenseLayer(8, 2)])


model = build()
optimizer = optim.Adam(model.parameters(), lr=0.01)

inputs, targets = mt.randn(16, 4), mt.randn(16, 2)
for _ in range(10):
    optimizer.zero_grad()
    nn.mse_loss(model(inputs), targets).backward()
    optimizer.step()

with tempfile.TemporaryDirectory() as folder:
    weights = os.path.join(folder, "model.bin")
    state = os.path.join(folder, "optimizer.bin")
    model.save(weights)
    optimizer.save(state)

    # ... later, in a new process ...
    restored = build()
    restored.load_state_dict(type(restored).load_state_from(weights))
    resumed = optim.Adam(restored.parameters(), lr=0.01)
    resumed.load(state)

print(resumed.step_count)
```

```text
10
```

If the run uses a learning-rate scheduler, that has a position too. Every
schedule here is a pure function of `(last_epoch, base_lr)`, so its whole state
is those two numbers, and `scheduler.state_dict()` returns them as a plain
dict -- JSON-serialisable, to go wherever the rest of the checkpoint goes.
`load_state_dict` writes the restored rate to the optimizer immediately, so
the step right after a resume runs at the right rate rather than the next one:

```python
import minitensor as mt
from minitensor import nn, optim

model = nn.DenseLayer(4, 2)
optimizer = optim.Adam(model.parameters(), lr=1.0)
scheduler = optim.StepLR(optimizer, step_size=2, gamma=0.5)
for _ in range(5):
    scheduler.step()

saved = scheduler.state_dict()
print(saved, round(optimizer.lr, 6))

resumed_optimizer = optim.Adam(model.parameters(), lr=1.0)
resumed = optim.StepLR(resumed_optimizer, step_size=2, gamma=0.5)
print(round(resumed_optimizer.lr, 6))      # a fresh schedule starts over
resumed.load_state_dict(saved)
print(round(resumed_optimizer.lr, 6))      # ... and now it does not
```

```text
{'base_lr': 1.0, 'last_epoch': 5} 0.25
1.0
0.25
```

Per-parameter state is matched by **position**, so the optimizer has to be
constructed over the same parameters in the same order as when it was saved.
Loading a state saved by a different algorithm, for a different number of
parameters, or for parameters of another shape or dtype is refused rather than
silently partially applied -- including Adam into AdamW, which share a buffer
layout but not an update rule. Every buffer is checked before any is replaced,
so a refused load leaves the optimizer's own state as it was.

Every optimizer takes an iterable of parameter tensors, which is what
`model.parameters()` returns. A training step is always the same four calls:
zero the gradients, compute the loss, back-propagate, then step.

```python
import minitensor as mt
from minitensor import nn, optim

mt.manual_seed(0)

model = nn.DenseLayer(4, 2)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

inputs = mt.randn(8, 4)
targets = mt.randn(8, 2)

first = None
for _ in range(20):
    optimizer.zero_grad()
    loss = criterion(model(inputs), targets)
    loss.backward()
    optimizer.step()
    if first is None:
        first = float(loss.numpy())

print(len(model.parameters()), optimizer.lr)
print(float(loss.numpy()) < first)   # the loss went down

optimizer.lr = 0.001                 # schedules can write the learning rate
print(optimizer.lr)
```

```text
2 0.01
True
0.001
```

## 8) NumPy compatibility module (`minitensor.numpy_compat`)

### Array creation

- `asarray(data, dtype=None, requires_grad=False)`
- `zeros_like`, `ones_like`, `empty_like`, `full_like`

### Array manipulation

- `concatenate(tensors, axis=0)`, `stack(tensors, axis=0)`, `vstack`, `hstack`
- `split`, `hsplit`, `vsplit`

`concatenate(..., axis=None)` flattens every operand and returns a line, which
is what `axis=None` means to NumPy -- not "the default axis", which is what
`None` means almost everywhere else here. This module exists so NumPy code runs
unchanged, so it follows NumPy where the two disagree.

`vstack`, `hstack`, `hsplit` and `vsplit` are the top-level functions of the
same names, not separate implementations, so they promote a vector the way
NumPy does: `vstack` of two vectors is two rows, `hstack` of two is one longer
one, and `hsplit` cuts a vector along the only axis it has.

### Math & comparisons

- `dot`, `matmul`, `cross`, `where`
- `allclose(a, b, rtol=None, atol=None, equal_nan=False)`, `array_equal(a, b)`

### Statistics

- `mean`, `nanmean`, `std` (also spelled `tensor_std`), `var`, `prod`, `sum`,
  `nansum`
- `max`, `min`, `nanmax`, `nanmin`

`numpy_compat.std(tensor, axis=None, keepdims=None, ddof=None)` and
`numpy_compat.var(tensor, axis=None, keepdims=None, ddof=None)` take one axis,
several, or `None` for all of them, as the others here do. `ddof` is the number
of degrees of freedom taken from the count: the variance divides the summed
squared deviations by `n - ddof`, so `0`, what it is unless given, gives the
population statistic and `1` the unbiased sample one, which `mt.var` and
`mt.std` give unless told otherwise. Any non-negative integer is accepted, and
each result and gradient is the float nearest its exact value whatever it is,
as for `var` and `std`: the standard deviation of `[1e200, -1e200, 0]` at a
`ddof` of 2 is `1.4e200`, though its variance is past the largest float64. A
`ddof` that leaves no degrees of freedom divides by zero: that gives infinity,
and NaN where every value is the same. The slope there is infinite too, of the
deviation's sign, and NaN at a value that is the mean.

```python
from minitensor import numpy_compat as npc

a = npc.asarray([[1.0, 2.0], [3.0, 4.0]])
b = npc.asarray([[5.0, 6.0], [7.0, 8.0]])

print(npc.vstack([a, b]).shape, npc.hstack([a, b]).shape)
print(npc.concatenate([a, b], axis=0).shape)
print(npc.matmul(a, b).tolist())
print(npc.sum(a).tolist(), npc.mean(a).tolist(), npc.max(a).tolist())

# ddof selects population (0) vs unbiased sample (1) statistics
print(npc.var(a, ddof=0).tolist(), round(npc.var(a, ddof=1).tolist(), 4))
print(npc.allclose(a, a), npc.array_equal(a, b))
print(round(npc.std(a, ddof=2).item(), 4))
```

```text
Shape([4, 2]) Shape([2, 4])
Shape([4, 2])
[[19.0, 22.0], [43.0, 50.0]]
10.0 2.5 4.0
1.25 1.6667
True False
1.5811
```

## 9) Serialization (`minitensor.serialization`)

### Core types

- `ModelVersion` -- semantic version for serialized models.
- `ModelMetadata` -- name, description, architecture, shapes, custom metadata.
- `SerializationFormat` -- `json()`, `binary()`, `messagepack()`.
- `SerializedModel` -- metadata + state dict.
- `StateDict` -- tensor parameters/buffers, readable and writable by name.
- `DeploymentModel` -- compact model format for inference.
- `ModelSerializer` -- `save()` / `load()` helpers.

### Convenience functions

- `save_model(model, path, format=None)` -- `model` is a module or a
  `SerializedModel`; a module's state dict is written with its class name as
  the architecture.
- `load_model(path, format=None)` -- a `SerializedModel`, whose `state_dict`
  a module's `load_state_dict` applies.

Any module can write its own weights with `module.save(path, format=...)` and
read a saved file back with `Module.load_state_from(path, format=...)`, which
returns a `StateDict` that `load_state_dict` applies. `format` is `"json"`,
`"binary"` (or `"bin"`) or `"messagepack"` (or `"msgpack"`), and anything else
is refused. Passing `format=None`, everywhere, picks the format from the file
extension, read without regard to case -- `.json`, `.msgpack`, and binary
otherwise -- and on loading a path whose extension names no format is read in
the one its first bytes do.

Parameters and buffers are keyed by name: `weight` / `bias` for the dense,
convolution and normalization layers, `running_mean` / `running_var` for
BatchNorm's buffers, `q_proj` / `k_proj` / `v_proj` / `out_proj` (and their
biases) for attention, and `weight_ih_l{k}` / `weight_hh_l{k}` /
`bias_ih_l{k}` / `bias_hh_l{k}` for the recurrent layers, with `_reverse`
appended for the backward direction of a bidirectional stack. `Sequential`
prefixes each child with its index (`0.weight`, `2.bias`), recursing so a
nested layer keeps its own names: a `Sequential` can hold another, and the
first layer of a block at position 1 saves as `1.0.weight`.

`load_state_dict` requires every one of those names to be present, shaped like
the slot it lands in and of its dtype, and no other names, and raises naming
all the problems at once if not:

```text
load_state_dict: missing from the state dict: 0.bias; not in this module:
3.weight; wrong shape: 1.weight (expected [5], got [3]); wrong dtype: 2.weight
(expected float32, got float64)
```

An entry the module has no slot for is refused rather than skipped, so a
checkpoint of a deeper model does not load into a shallower one by filling the
layers the two share. Parameters and buffers are separate namespaces in a
`StateDict`, and an entry filed under the wrong one says which it belongs to.

`load_state_dict` takes a `StateDict` or any mapping from name to tensor, such
as `dict(state)` or a comprehension over `state.items()`. A mapping does not
say which entries are buffers, so each name is filed where the module keeps it.

A dtype is not converted on the way in, because that would choose the
precision for you: to load a float32 checkpoint into a float64 model, build the
model in float32, or cast the checkpoint's tensors first:

```python
import minitensor as mt
from minitensor import nn

checkpoint = nn.DenseLayer(4, 3).state_dict()
wide = nn.DenseLayer(4, 3, dtype="float64")
wide.load_state_dict(
    {name: tensor.astype("float64") for name, tensor in checkpoint.items()}
)
print(wide.state_dict()["weight"].dtype)
```

```text
float64
```

Nothing is written unless every entry checks out, so a load that raises leaves
the module exactly as it was — a caller that catches the error and falls back
gets the model it had, not one holding half a checkpoint. There is no partial
or non-strict mode; to load a subset deliberately, assign the tensors you want
through the parameter itself.

The values are written into the parameters and buffers the module already
holds, so every handle to them sees the load — including an optimizer's. Build
the optimizer and then restore the checkpoint, or the other way round; both
train the restored model:

```python
import minitensor as mt
from minitensor import nn, optim

checkpoint = nn.DenseLayer(4, 3).state_dict()

model = nn.DenseLayer(4, 3)
optimizer = optim.SGD(model.parameters(), lr=0.1)
model.load_state_dict(checkpoint)  # the optimizer steps the loaded weights

optimizer.zero_grad()
model(mt.ones(2, 4)).sum().backward()
optimizer.step()
print((model.state_dict()["bias"] - checkpoint["bias"]).tolist())
```

```text
[-0.20000000298023224, -0.20000000298023224, -0.20000000298023224]
```

Because it writes in place, a load is refused while a recorded forward pass
still needs the current values for its backward pass: call `backward()` on the
result first, or let the result go. A load onto another device (`device=`)
moves the module there, which gives it new tensors; build the optimizer after
such a load.

A custom `Layer` that does not override `named_parameters` falls back to
positional keys (`param_0`, `param_1`, ...), which still load correctly but
cannot be inspected or reordered.

### Reading and building a `StateDict`

A state dict behaves as a mapping from name to tensor:

- `state[name]` -- the tensor under `name`, checking parameters then buffers.
- `keys()`, `values()`, `items()`, `len()`, `in`, and iteration -- the usual
  mapping views, so `dict(state)`, `{**state}` and
  `for name, tensor in state.items()` all work. Every one of them spans
  parameters and buffers together.
- `get_parameter(name)` / `get_buffer(name)` -- one namespace at a time. The
  two are distinct in the file format, so a name may appear in both.
- `parameter_names()` / `buffer_names()` -- the names on one side only.
- `parameters()` / `buffers()` -- every entry on one side, as a plain dict.
- `add_parameter(name, tensor)` / `add_buffer(name, tensor)` -- record one,
  replacing any already under that name.

Together those let a checkpoint be inspected rather than only replayed --
reading a saved weight, copying one model's weights into another, or assembling
a state dict from tensors you already hold.

Names come back sorted, parameters before buffers, and that order does not
change between runs. It is also the order they are written to a checkpoint in,
which makes a saved file a function of the weights alone: saving one model
twice gives byte-identical output apart from the `created_at` timestamp, so
checkpoints can be compared by digest and diffed without spurious reordering.

```python
import minitensor as mt
from minitensor import nn

mt.manual_seed(0)
model = nn.Sequential([nn.DenseLayer(4, 3), nn.BatchNorm1d(3)])
state = model.state_dict()

print(state["0.weight"].shape)
print(sorted(state.buffers()))

built = mt.serialization.StateDict()
built.add_parameter("weight", mt.zeros(2, 2))
print(len(built), "weight" in built)
```

```text
Shape([3, 4])
['1.running_mean', '1.running_var']
1 True
```

```python
import os
import tempfile

import minitensor as mt
from minitensor import nn

mt.manual_seed(0)
model = nn.DenseLayer(3, 2)
probe = mt.ones(1, 3)
before = model(probe).tolist()

state = model.state_dict()
print(sorted(state.parameter_names()), sorted(state.buffer_names()))

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "model.json")
    model.save(path, format="json")

    restored = nn.Module.load_state_from(path, format="json")
    model.load_state_dict(restored)

print(model(probe).tolist() == before)
```

```text
['bias', 'weight'] []
True
```

## 10) Plugin system (`minitensor.plugins`)

### Versioning and metadata

- `VersionInfo` -- `VersionInfo.parse("1.2.3")`, `VersionInfo.current()`,
  `major` / `minor` / `patch` properties, and `is_compatible_with(other)`.
- `PluginInfo` -- read-only descriptor with `name`, `version`, `author`,
  `description`, `min_minitensor_version` and `max_minitensor_version`
  properties. It is produced by the library rather than constructed directly.

### Python-side plugins

- `PluginBuilder` -- fluent builder. Takes no constructor arguments; chain
  `name`, `version`, `author`, `description` and `min_minitensor_version`, then
  call `build()`, which returns a **`CustomPlugin`** (not a `PluginInfo`).
  A minimum supported version is mandatory -- `build()` raises `ValueError`
  without it.
- `CustomPlugin` -- plugin object exposing an `info` property and the
  `set_initialize_fn` / `set_cleanup_fn` callback hooks, which
  `PluginRegistry.register` and `unregister` call with the registry.
- `PluginRegistry` -- `register(plugin)`, `unregister(name)`, `list_plugins()`,
  `is_registered(name)`, `get_plugin(name)`.
- `CustomLayer` -- define custom layers in Python: `add_parameter(name, tensor)`,
  `get_parameter(name)`, `list_parameters()`, `set_forward(fn)`, `forward(...)`,
  and a `name` property.

```python
import minitensor as mt
from minitensor.plugins import CustomLayer, PluginBuilder, PluginRegistry, VersionInfo

plugin = (
    PluginBuilder()
    .name("demo")
    .version(VersionInfo.parse("0.1.0"))
    .author("me")
    .description("a demo plugin")
    .min_minitensor_version(VersionInfo.parse("0.1.0"))
    .build()
)

info = plugin.info  # a property, not a method
print(info.name, info.author, f"{info.version.major}.{info.version.minor}")

registry = PluginRegistry()
registry.register(plugin)
print(registry.is_registered("demo"))
registry.unregister("demo")
print(registry.list_plugins())

layer = CustomLayer("mylayer")
layer.add_parameter("w", mt.ones(2, 2))
print(layer.name, layer.list_parameters())
```

```text
demo me 0.1
True
[]
mylayer ['w']
```

#### Writing a custom layer that trains

`set_forward` takes a callable receiving a **list** of tensors, not a single
tensor — that is what makes multi-input layers expressible. It may return a
list or a bare tensor. Calling `forward` before `set_forward` raises
`NotImplementedError`.

The layer's forward runs as ordinary Python, so anything built from tensor ops
records onto the autograd graph and its parameters train like any other:

```python
import minitensor as mt
from minitensor.plugins import CustomLayer

scale = CustomLayer("scale")
gain = mt.ones(3, requires_grad=True)
scale.add_parameter("gain", gain)
scale.set_forward(lambda inputs: [inputs[0] * scale.get_parameter("gain")])

x = mt.Tensor([[1.0, 2.0, 3.0]])
optimizer = mt.optim.SGD([gain], lr=0.05)

start = mt.sum(scale.forward([x])[0] ** 2).item()
for _ in range(60):
    optimizer.zero_grad()
    loss = mt.sum(scale.forward([x])[0] ** 2)
    loss.backward()
    reached = gain.grad is not None
    optimizer.step()

print(reached)
print(bool(loss.item() < start / 1000))
```

```text
True
True
```

A layer taking two inputs and returning two outputs is written the same way:

```python
import minitensor as mt
from minitensor.plugins import CustomLayer

pair = CustomLayer("pair")
pair.set_forward(lambda inputs: [inputs[0] + inputs[1], inputs[0] * inputs[1]])

total, product = pair.forward([mt.Tensor([1.0, 2.0]), mt.Tensor([3.0, 4.0])])
print(total.tolist(), product.tolist())
```

```text
[4.0, 6.0] [3.0, 8.0]
```

#### What does not compose

Two limits are worth knowing before designing around containers:

- `CustomLayer` is **not** an `nn.Module`, so it cannot be placed inside
  `nn.Sequential`. Chain it in a plain Python function instead, as above —
  gradients flow across the boundary either way, and an optimizer just needs
  the parameters passed to it explicitly.
- `nn.Module` cannot be subclassed from Python. Custom behaviour goes through
  `CustomLayer` or a compiled plugin.

Composing a custom layer with built-in ones in a Python function works, and one
optimizer trains both sides:

```python
import minitensor as mt
from minitensor import nn
from minitensor.plugins import CustomLayer

mt.manual_seed(0)
dense = nn.DenseLayer(3, 3, dtype="float64")
scale = CustomLayer("scale")
gain = mt.Tensor([2.0, 2.0, 2.0], dtype="float64", requires_grad=True)
scale.add_parameter("gain", gain)
scale.set_forward(lambda inputs: [inputs[0] * scale.get_parameter("gain")])

x = mt.Tensor([[1.0, 1.0, 1.0]], dtype="float64")
optimizer = mt.optim.SGD(list(dense.parameters()) + [gain], lr=0.01)

for _ in range(40):
    optimizer.zero_grad()
    loss = mt.sum(scale.forward([dense(x)])[0] ** 2)
    loss.backward()
    reached = gain.grad is not None
    optimizer.step()

print(reached)
print(bool(loss.item() < 1e-6))
```

```text
True
True
```

### Dynamic loading (if compiled)

These operate on the process-wide registry of natively compiled plugins, which
is empty unless a shared library has been loaded.

- `load_plugin(path)`
- `unload_plugin(name)`
- `list_plugins()`
- `get_plugin_info(name)`
- `is_plugin_loaded(name)`

## 11) Debug utilities (`minitensor._core.debug`)

The compiled extension registers a debug submodule for backend diagnostics. The
high-level Python package does not re-export it as `minitensor.debug`; access it
through the core extension when needed by advanced diagnostics or tests. Debug
APIs are intended for development and troubleshooting rather than stable
end-user workflows.

Available types are `TensorDebugger` (`get_info`, `inspect`, `compare`,
`health_check`), `TensorInfo` (shape, dtype, device, stride, `numel`,
`memory_usage_bytes`, `is_leaf`, `summary`, `detailed`), `MemoryTracker`,
`OperationProfiler` and `Timer`.

```python
import minitensor as mt
from minitensor import _core

debugger = _core.debug.TensorDebugger()
info = debugger.get_info(mt.ones(2, 3))

print(info.shape, info.dtype, info.numel)
print(info.requires_grad, info.is_leaf)
print(debugger.health_check(mt.ones(2, 3)))
```

```text
[2, 3] float32 6
False True
['✅ No issues detected']
```

## 12) Custom operations

MiniTensor supports custom ops in both Rust and Python. The Python surface --
`register_custom_op`, `minitensor.autograd.Function` and `minitensor.kernels` --
is [in section 1](#custom-operations-python-api). Refer to
`docs/custom_operations.md` for:

- The `CustomOp` trait and builder pattern.
- Python registration and execution (`execute_custom_op_py`, etc.).
- Example custom ops (Swish, GELU, power).

### NumPy dtypes and memory layout

The engine carries five dtypes. NumPy arrays of other dtypes are accepted when
the cast is *exact* -- every value round-trips, so the conversion cannot change
a number:

| NumPy dtype | becomes |
| --- | --- |
| `float16` | `float32` |
| `int8`, `int16`, `uint8`, `uint16` | `int32` |
| `uint32` | `int64` |

`uint64` and `longdouble` are refused rather than rounded: values above
`int64`'s maximum, and mantissas wider than `float64`'s, cannot survive the
cast. Choose the cast yourself (`arr.astype('int64')`) so the handling of
values that do not fit is yours.

Memory layout is normalised on the way in, so transposes, Fortran-ordered
arrays, strided slices, negative strides and broadcast views all convert
correctly. An already C-contiguous array is not copied.

### What `backward()` retains

MiniTensor exposes `.grad` on interior (non-leaf) tensors after a backward
pass:

```python
import minitensor as mt

x = mt.ones((4, 4))
w = mt.ones((4, 4), requires_grad=True)
h = mt.matmul(x, w)              # interior tensor
mt.sum(mt.tanh(h)).backward()
print(h.grad is not None)        # an interior tensor keeps its gradient
```

```text
True
```

Keeping that available means the gradient map holds an entry per interior
tensor -- but only for one pass. Each `backward()` releases the interior
gradients the previous one left, so an ordinary training loop is bounded, and
so is a loop that accumulates over several backward passes before stepping:

```python
import minitensor as mt

w = mt.ones((4, 4), requires_grad=True)
optimizer = mt.optim.SGD([w], 1e-3)

for _ in range(3):
    optimizer.zero_grad()
    h = mt.matmul(mt.ones((4, 4)), w)
    mt.sum(h).backward()
    optimizer.step()

# The last pass's interior gradient is still readable; earlier ones are not.
print(mt.get_gradient(h) is not None)
```

```text
True
```

A loop that backpropagates *without* stepping an optimizer — gradient
inspection, a custom optimizer written in Python, accumulating many
micro-batches before one step — does not need to clear anything either. Each
`backward()` releases the interior gradients the previous one left behind, so
what the loop holds is one pass's worth however long it runs. Fifty backward
passes over a five-layer model sit at the same handful of entries as the first
one.

```python
import minitensor as mt

w = mt.ones((4, 4), requires_grad=True)

sizes = []
for _ in range(5):
    h = mt.matmul(mt.ones((4, 4)), w)
    mt.sum(h).backward()
    _ = w.grad                   # inspect it, no optimizer involved
    sizes.append(mt.autograd_graph_size())

print(len(set(sizes)) == 1)
```

```text
True
```

**Do not reach for `clear_autograd_graph()` inside such a loop.** It releases
*every* stored gradient, leaves included, so calling it between the backward
passes of a gradient accumulation discards exactly the running total the
accumulation exists to build — `.grad` comes back `None` and the step that
follows does nothing. It is for tearing down between unrelated pieces of work,
not for use within one.

Note `zero_grad()` is not the same thing either: it clears the gradients of the
parameters it was given, and leaves interior entries alone.

### Run inference inside `no_grad()`

A recorded forward pass holds its intermediates for as long as its result can
still be backpropagated -- which is as long as something holds the result, or
holds a later result computed from it. Discard the output and its history goes
with it, saved activations included, so an inference loop that keeps nothing
stays flat. Keep the outputs, by appending them to a list say, and each keeps
the history that produced it. `model.eval()` changes neither: it switches
Dropout off and freezes BatchNorm's running statistics, which is about what the
layers compute, not about whether the computation is recorded.

`no_grad()` is still the way to run inference. It skips the recording
altogether, which saves building the nodes and keeps a kept result from
holding anything:

```python
import minitensor as mt
from minitensor import nn

mt.manual_seed(0)
model = nn.Sequential([nn.DenseLayer(32, 32), nn.ReLU()])
x = mt.ones((8, 32))

mt.clear_autograd_graph()
for _ in range(10):
    model(x)                       # the output is discarded every time
print(mt.autograd_graph_size()[0])

kept = [model(x) for _ in range(10)]   # each result holds its history
print(mt.autograd_graph_size()[0] > 0)

with mt.no_grad():
    kept = [model(x) for _ in range(10)]
print(mt.autograd_graph_size()[0])
```

```text
0
True
0
```

A training loop needs neither guard: `backward()` releases the subgraph it
walked, so forward-then-backward stays flat on its own.

### The graph is thread-local, and a missing graph raises

Each thread records into its own autograd graph, so concurrent threads do not
interfere: one thread's `clear_autograd_graph()` cannot disturb a graph another
thread is still building, and independent training loops in separate threads
produce correct, independent gradients. `is_grad_enabled()` and the
graph-consumed flag are thread-local for the same reason.

The consequence is that **a graph has to be backpropagated on the thread that
built it**. Building a loss in a worker thread and calling `backward()` on it
from the main thread raises, rather than leaving `.grad` as `None` for an
optimizer to skip:

```python
import threading

import minitensor as mt

state = {}


def build():
    w = mt.ones(3, requires_grad=True)
    state["w"] = w
    state["loss"] = mt.sum(w * 5.0)


worker = threading.Thread(target=build)
worker.start()
worker.join()

try:
    state["loss"].backward()      # a different thread from the one that built it
except RuntimeError as error:
    print("not on this thread" in str(error))
print(state["w"].grad is None)
```

```text
True
True
```

The same error follows a `backward()` whose graph was cleared by
`clear_autograd_graph()` after the forward pass, or released by an earlier
`backward()` without `retain_graph=True`.

### Updating parameters while another thread reads them

Every operation holds the GIL, so two Python threads never run tensor code at
the same moment -- with two exceptions, both work handed to NumPy. A large
`float32` product goes to `numpy.matmul`, as the float64 product of its
operands widened, and the element-wise
functions listed by `minitensor._core.dispatch.delegated_ufuncs()` (the
float64 `remainder` and `fmod`; nothing in float32) go
to NumPy's ufuncs above a few hundred elements; both release the GIL while their loops run.
During that window another thread can run, and if it updates a tensor the
operation is reading -- an optimizer `step()`, `copy_`, `fill_` or an item
assignment on a tensor that requires a gradient, all of which write in place so
every handle sees the update -- the operation reads values that are being
overwritten. The result is whatever mixture of old and new values the timing
gives. Keep parameter updates off threads that are
running forward passes on the same model at the same time.

The window is deliberate. Closing it would mean copying every operand before
the handoff, which the zero-copy design exists to avoid, or taking a lock on
every in-place write, which every optimizer step would pay for a pattern that
is racy by nature.

## 13) Notes on devices & backends

**Execution is CPU-only.** Every kernel in the engine reads host memory, so CPU
is the only device a tensor can live on. `Device.is_available()` reports this,
and every placement argument enforces it:

```python
import minitensor as mt

print(mt.Device("cpu").is_available())
print(mt.Device("cuda").is_available())

try:
    mt.zeros((2, 2), device=mt.Device("cuda"))
except RuntimeError as err:
    print(err)

try:
    mt.ones((2, 2)).to("metal")
except RuntimeError as err:
    print(err)
```

```text
True
False
device 'cuda:0' is not available: minitensor executes on the CPU only, so tensors cannot be placed on cuda. Use device='cpu' (the default).
device 'metal' is not available: minitensor executes on the CPU only, so tensors cannot be placed on metal. Use device='cpu' (the default).
```

The request fails where the device was named rather than producing a tensor
that reports `device=cuda:0` and then fails in every operation applied to it.

### Asking for a tensor that will not fit

A shape whose dimensions multiply past what `usize` can address is refused with
a `ValueError` before anything is allocated — `mt.zeros(2**32, 2**32)`,
`x.expand([2**32, 2**32])` and the rest of the shape arguments all report
`has more elements than this platform can represent`.

A shape that *is* addressable but larger than available memory raises
`MemoryError`, naming the size at a scale that can be read:

```text
np.zeros(12 * 10**9, dtype=np.float32)   # MemoryError, caller continues
mt.zeros(12 * 10**9)                     # MemoryError: tensor of 12000000000
                                         # Float32 elements needs 44.7 GiB,
                                         # which this machine cannot hold
```

The check asks two questions. `try_reserve` puts the real allocation's question
to the allocator and returns rather than aborting, so a size that genuinely
fits is still built and one that does not is refused for this machine rather
than against a fixed number. That alone is the right answer on Linux and on
Windows, and it is not an answer on macOS, whose allocator hands out address
space rather than memory: it grants a 4 TB reservation and the kernel then
kills the process when the buffer is written. So the size is also compared
against the machine's physical memory, which is the loosest ceiling that is
still a guard — every one of these paths is about to fill the buffer it asks
for. Both questions run only above 1 GiB, so ordinary tensors pay nothing.

This covers every size a caller names: the constructors (`zeros`, `ones`,
`empty`, `full`, `rand`, `randn`, `arange`, `linspace`, `logspace`, `eye`,
`randperm`, the fan-in initialisers), the `new_*` family, `expand`, `repeat`,
`repeat_interleave`, `one_hot`'s inferred class count, and the parameters of
every `nn` layer.

A size *implied by an operation* is checked too, where its output shape is
computed: `matmul` and `mm`, the `cat`/`stack`/`vstack`/`hstack` family, `pad`,
`interpolate`, `conv_transpose`, and every broadcasting operation — the last of
which matters most, since `x[:, None] * y[None, :]` turns two megabytes of
input into a trillion elements without either operand looking large.

The broadcast check sits in `Shape::broadcast_with`, where all twenty-nine
broadcasting operations agree on their result shape. Arithmetic, `minimum` /
`maximum` and the binary-float operations pass the dtype the result will be
made of, because the count alone is not the size: 2.5 billion elements is
2.5 GB as `bool` and 20 GB as `float64`, and on a 16 GB machine only the
second is impossible. The remaining callers — the ones whose result is
`bool` regardless, or whose shape is being checked rather than allocated —
leave it at one byte per element, which never refuses a result they could
have had.

One limit worth naming: under `vm.overcommit_memory = 1` the kernel grants
any mapping and enforces nothing until the pages are touched, so `try_reserve`
succeeds and the process is OOM-killed later. No library check can promise
otherwise there; on the default heuristic setting the refusal is real.

`DeviceType` still models CUDA, Metal, and OpenCL, and the `cuda` / `metal` /
`opencl` Cargo features compile `engine::backends` — device contexts,
allocators, and a small standalone kernel set (add, mul, matmul, relu,
sigmoid) per backend. Nothing in `engine::ops` dispatches to any of it, and
`engine::backends::get_backend` has no callers outside its own tests, so
enabling a backend feature does not change what `is_available()` returns or
what any tensor operation does. Treat those modules as groundwork for GPU
execution, not as a GPU execution path.

Feature flags for the `engine` crate:

| Feature | Default | Notes |
| --- | --- | --- |
| `cpu` | yes | CPU execution. |
| `hardware` | yes | `engine::hardware` profiling/detection. |
| `debug` | yes | `engine::debug` inspector/profiler. |
| `cuda` | no | CUDA allocation scaffolding via `cudarc`. |
| `metal` | no | Metal scaffolding. **Apple targets only** — the dependency is declared under `cfg(target_vendor = "apple")`, so on other platforms the feature resolves to nothing rather than failing the build. |
| `opencl` | no | OpenCL scaffolding via `opencl3`. |
| `gpu` | no | `cuda` + `metal` + `opencl`; builds on every platform, contributing whichever of the three that platform can have. |
| `blas` | no | Links GEMM against a system OpenBLAS (`libopenblas-dev` or equivalent) inside the engine. `openblas-src` is pinned to `system`, so the build links the installed library rather than downloading and compiling OpenBLAS itself. The Python extension already reaches a BLAS without it — see below. |
| `dynamic-loading` | no | Runtime plugin loading (`docs/plugin_system.md`). |

### Building the Python extension with BLAS

The feature table above describes the engine crate, but the same names work
when building the Python extension — they are forwarded by the bindings:

```text
sudo apt-get install libopenblas-dev        # or your platform's equivalent
maturin develop --release --features blas
```

**The Python extension does not need it.** A single large `float32` or
`float64` product already runs on the BLAS that `numpy` brought, on the
engine's own buffers with nothing copied, which puts square matmul within
1.1x-1.4x of NumPy. A product with a single row or column stays with the
library, which rounds each of its entries once. `docs/performance.md` has the
measurements and the rules for which products go which way.

What `--features blas` changes is that the engine calls a BLAS *itself*,
without the interpreter in the way, and does so for every product rather than
the ones worth handing over — including inside the thread pool, where the
`numpy` route cannot go. That is worth the system dependency for a Rust program
embedding the engine, and rarely worth it for a Python one.

Without either, GEMM uses `matrixmultiply`: pure Rust, no system library, and
what the delegation rules fall back to.

Neither `hardware` nor `debug` is used by any tensor or autograd execution
path, so a Rust consumer embedding the engine can drop both:
`--no-default-features --features cpu` builds a 30.4 MB rlib against 46.0 MB
for the default set (measured, release profile). The dependency graph is
unchanged at 132 crates either way — both features are pure Rust code, not
extra dependencies, so the saving is compiled volume rather than build inputs.
The Python extension always needs them: `mt._core.debug` and the hardware
introspection API are part of the published surface.

## 14) Documentation maintenance

When public functionality changes, update this reference together with the
focused guide for that area. The runtime helpers `list_public_api()`,
`search_api(...)`, `describe_api(...)`, and `help()` are useful for auditing the
compiled API after rebuilding the extension.

## 15) Where to go next

- [`docs/index.md`](./index.md) -- documentation map and maintenance checklist.
- [`docs/development.md`](./development.md) -- contributor setup, validation, and PR workflow.
- [`docs/custom_operations.md`](./custom_operations.md) -- custom ops and autograd integration.
- [`docs/plugin_system.md`](./plugin_system.md) -- plugin registry and compatibility handling.
- [`docs/performance.md`](./performance.md) -- performance tuning and profiling.
- `examples/` and `examples/notebooks/` -- end-to-end usage patterns.
