# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com).

## [Unreleased]

### Changed

- The `pallas` extra requires JAX 0.12.0 or later.
- `GraphCSR` now rejects an edge list it cannot encode as a contiguous CSR
  (rank, shape, dtype, bounds, receiver order). `Convolution.__call__` applies
  the same checks, plus the order its fused kernels require.

### Fixed

- `import e3j` no longer requires the `pallas` extra: the mosaic-TPU kernels are
  importable on any JAX, and only refuse to run where `jax.experimental.hijax`
  is missing. A base install used to raise at import time.
- `SO3Irrep` and `SO3Space` keep every digit of a degree written as a string,
  so `l >= 10` is no longer truncated to its first digit (`SO3Space("1x12")`
  used to be `1x1`, `dim = 3`, and is now `1x12`, `dim = 25`).
- The Mosaic GPU convolution backward and the `OUTER` tensor product backward
  compile on JAX 0.12, which failed with `TransferPlanDerivationError` on the
  channel-summed `dy` store.
- `GraphCSR` no longer derives adjacency from a malformed edge list: an
  out-of-range endpoint is rejected, or dropped under tracing, instead of being
  clipped onto node 0.
- `DENSE` and `SPARSE` aggregation honour `layout="TRAILING_CHANNELS"` (the
  default layout), which contracted the channel axis instead of the
  coefficients: a `dot_general` error, or a transposed result when there were
  as many channels as coefficients.

### Added

### Removed

## [0.1.3] — 2026-11-03

### Changed

- `e3j_ops` now requires Python 3.12 or later, like `e3j`; cp311 wheels are no
  longer built.
- CUDA tensor product and convolution kernels balance coefficients across warps
  on the host, at trace time, instead of on the device.
- The CUDA convolution now requires a concrete `coef`: a traced one (e.g. a jit
  argument) raises a `TypeError`, like the tensor product and Mosaic kernels.
- `e3j.utils.Config` is frozen and hashable (use `dataclasses.replace`), and
  casts string values, e.g. `Config(tensor_product="DENSE")`.
- `TensorProduct`, `Bigotimes` and `Convolution` given `config=e3j.config()`
  keep a frozen copy instead of following later global changes.
- Coefficients are computed and manipulated with numpy on the host, instead of
  with `jax.numpy` under `jax.ensure_compile_time_eval()`. `TensorProduct.coef`
  and `Bigotimes.coef` are a numpy `e3j.utils.sparse.SparseCOO` (with `.data`,
  `.indices`, `.shape`, `.nnz`, `.todense()`) instead of a JAX `BCOO`. Building
  coefficients is much faster, e.g. 25s down to 0.04s for a 4-ary `Bigotimes`.
- `Permutation.sigma`, `Permutation.sigma_1` and `ScalarMixing.mix_indices` are
  numpy arrays.
- Mosaic TPU convolution: faster forward and backward (set-cover CG scaling,
  double-buffered gathers, edge scalars read in XLA's layout, a scalar-sender
  fast path), e.g. forward 6.86 -> 5.18 ms at 128 channels, `l_max=3`.
- Mosaic TPU tensor product: faster backward, e.g. OUTER 6.61 -> 4.50 ms at 128
  channels, `l_max=3` on TPU v4; `l_max=3` with 256 channels and `l_max=4`
  shapes that overflowed VMEM now fit.

### Fixed

- CUDA convolution backward: a race on the shared `dx` buffer could corrupt `dx`
  on graphs with more than 8192 nodes or wide channels.
- CUDA tensor product: warps without coefficients skipped a block barrier in
  INNER reductions (undefined behaviour).
- CUDA tensor product: INNER reductions, also run by the OUTER backward, gave
  wrong results below 32 channels.
- `Convolution` built its tensor product with the global config instead of its
  own `config`.
- Mosaic TPU tensor product: a batch that is not a multiple of 8 gave wrong
  results on TPU v4 with libtpu >= 0.0.42; the batch is now padded to 8-row
  blocks.

### Added

- `e3j.core.Linear` and `e3j.core.LinearIndexwise`, flax-free compute cores of the
  `e3j.linen` modules, which now only own the weights.
- `e3j.linen.LinearIndexwise` accepts any number of leading batch axes.
- `e3j.config.snapshot(config)`: `config`, or a frozen copy of the global state.
- `e3j.core.SymmetricContraction` and `e3j.linen.SymmetricContraction`, the
  MACE index-wise symmetric contraction, with a `symmetric_contraction` config
  field selecting its implementation.
- `SymmetricContraction.FUSED_MOSAIC_TPU`: one fused Mosaic TPU kernel for the
  powers, the permutation and the index-wise linear, with a backward kernel.
- `SymmetricContraction.FUSED_MOSAIC_GPU`: fused Mosaic GPU kernels for Hopper
  (sm_90) and newer, with fused backward kernels (including a forces-only
  backward) and an unfused fallback for higher derivatives.
- `PowerExpansion` takes a `config` for its tensor products.
- `e3j.utils.sparse.sparse_coo` builds a coalesced `SparseCOO`, and raises on
  out-of-bounds indices.
- `Coef.pack()` returns the packed coefficients as a numpy array.
- CUDA convolution: the backward supports 1, 2, 4, 8 and 16 channels; it used to
  raise `Unimplemented` below 32.

### Removed

- `slice_inputs`, `slice_transform` and `join_outputs` are gone from
  `e3j.linen.Linear` and `e3j.linen.LinearIndexwise`; the equivalent functions
  live on the new `e3j.core` compute cores.
- `e3j.core.LinearIndexwise` now raises `ValueError` when `index.shape` does
  not match the leading batch axes of the features, instead of silently
  using the first axis. Indices of shape `(N, 1)`, which used to broadcast
  against `(N,)` features, now raise too.
- `e3j.utils.sparse.sparse_bcoo` is replaced by `sparse_coo`, and
  `TensorProduct`/`Bigotimes` no longer accept a `BCOO` as `coef`.

## [0.1.2] — 2026-10-05

### Added

- Mosaic GPU convolution kernels, differentiable to any order.
- Mosaic GPU tensor product kernels, differentiable to any order.
- Mosaic TPU fused convolution kernels support `mul > 128`, in both the
  forward and backward passes.

### Fixed

- `PowerExpansion` ignored `l_max` on the final power when no `target_filter`
  was given.
- Mosaic TPU convolution backward returned zero gradients when jitted on TPU v4
  with libtpu >= 0.0.42 (jax-ml/jax#39744).

### Changed

- Python 3.12 is now the minimum supported version.
- `PowerExpansion.filter_layers` and `PowerExpansion.otimes_layers` are now
  cached properties instead of methods: drop the call parentheses.
- Mosaic TPU tensor product: faster `l_max=2` MAP/OUTER paths through a
  dim-leading layout.

## [0.1.1] — 2026-09-24

### Fixed

- Fixed an undefined behaviour occuring with the CUDA tensor product kernel in PowerExpansion,
  when some warps had an empty coefficient range.
- Dropped unnecessary dependencies from the main group (#11).

### Removed

- `GraphCSR.fold_adjacency` and `GraphCSR.fold_permutation`.

### Changed

- Mosaic TPU convolution kernels improvements:
  - skip fully padded edge blocks
  - factor out edge scalars of the coefficient loop in the backward pass.


## [0.1.0] — 2026-08-14

### Added

- Optional `node_mask` argument in `core.Convolution`, bypassing aggregation
  on padding edges to avoid significant overhead in simulations.
- Support for `float64` and `float16` value dtypes in trailing channels CUDA kernels.

### Changed

- Harmonized public API options naming patterns:
  + `UNFUSED` now selects the plain-JAX, CPU compatible implementation while
    `FUSED_CUDA` selects kernels from `e3j_ops` (the former `SPARSE` and `FUSED`
    tensor product options raise an error).
  + `TPMode` has been renamed to `MixingMode`
  + `TPNormalization` has been renamed to `TensorProductNormalization`.
- Various performance improvements on the Pallas MTPU kernels.
- Dropped `int32` *value* dtypes previously used in testing from CUDA binaries.
- The default configuration detects a `JAX_PLATFORMS="cpu"` environment override
  and opts out of all dedicated kernels even if they are available.
- The different evaluation methods of `TensorProduct` are now private and
  prefixed with `_`.

### Fixed

- Sign conventions for `e3j.core.Harmonics`, now reproducing `e3nn.spherical_harmonics`
  numerically and supporting the same normalization arguments (generators differ with
  0.1.0b5 by a sign).
- Tracer leak encountered in the sender-sorted CUDA convolution primitive. The
  `y_parity` signs are now static a numpy array.
- Misalignment of SMEM buffers encountered with relatively larger feature dimensions
  and `N <= 2` vectorization. Buffers are always aligned to 16B now, regardless of
  the vectorization parameter to avoid `CUDA_ERROR_MISALIGNED_ADDRESS` with the
  pipelined copies.
- Methods of `e3j.Array` enforce stricter checks, and prevent `__getitem__` from
  slicing the feature dimension. The `Array.blocks()` method returning irreducible
  sub-arrays (with multiplicity) is fixed.
- `core.Convolution` now parses its `layout` option and no longer fails on string
  on TPU.

## [0.1.0b5] — 2026-07-17

### Fixed

- The `options.Layout` enum constructor only accepted integer codes,
  and now matches case-insensitive strings.
- Support for all layouts and tensor product implementations in `PowerExpansion`.

### Added

- Message-passing `e3j.core.Convolution` exposing the public API for a trilinear
  mixing of node features, edge features (typically harmonic embeddings of edge
  vectors) and edge scalars (typically MLP transforms of RBF-encoded interatomic
  distances), common in many MLIPs.
- CUDA convolution kernels (forward and backward), fusing the trilinear mixing
  with gather/scatter operations to avoid materializing messages. Both kernels
  support sender and receiver sorted graphs. The associated JAX primitive
  is infinitely differentiable and SPMD compatible.
- Pallas Mosaic TPU convolution kernels (forward and backward), fusing the
  trilinear mixing with gather/scatter operations, supporting only sender
  sorted graphs for now, infinitely differentiable and SPMD compatible too.
- Support for mixing mode `MAP` and leading channels in the CUDA tensor product
  kernel.

### Changed

- `PowerExpansion` now prunes intermediate tensor-product paths more accurately
  by parity, avoiding the computation of blocks that cannot contribute to the
  output.
- The default global `config()` picks up platform-specific options on TPU too,
  by looking up installed packages (`libtpu`). This avoids side effects of
  JAX backends initialization.
- The Mosaic TPU tensor product kernel may pack multiple batches in VMEM to
  process more channels at a time, improving runtime by 30% with 32 channels
  and `l_max` 3.

## [0.1.0b4] — 2026-07-06

### Added

- Pallas Mosaic TPU tensor product forward and backward kernels, selectable via
  the new `TensorProduct.FUSED_MOSAIC_TPU` option (trailing channels layout, OUTER
  and MAP modes). These kernels reach about 80% of HBM throughput with 128 channels
  on a TPU v4.

### Changed

- Binaries for `e3j_ops` now built as SASS for compute capabilities 8.0, 8.6, 8.9,
  9.0, 9.0a, 10.0 and as 10.0+ forward compatible PTX, mostly improving support for
  earlier 8.x compute capabilities.

## [0.1.0b3] — 2026-06-10

### Fixed

- Fused tensor product backward (`tensor_product_bwd()`) left gradient rows for
  uncoupled input coordinates uninitialized instead of zero, causing bugs when
  the coefficients do not cover source and target coordinates.
  Those rows are now zeroed explicitly after the kernel if they exist.

### Changed

- Tensor product forward and backward CUDA kernels now share a single
  `CuArray2D.load()` / `.store()` abstraction for global to/from shared memory copies.
  Loads use LDGSTS (asynchronous copy via pipeline primitives) and loop over channels
  when the shared buffer is made smaller than its global counterpart to fit in SMEM.

## [0.1.0b2] — 2026-05-28

### Added

- CUDA kernel for tensor product backward (trailing channels). This kernel loads output
  cotangents only once to compute both input cotangents via two tensor product operations.
- JAX primitive `e3j.ops.tensor_product_bwd()` with AD rules, vmap and sharding support.
  The double backward rule is expressed in terms of one `tensor_product_bwd()` call and
  two `tensor_product()` calls, providing infinite differentiability.

### Changed

- Dropped leftover `unroll` parameters that could be passed from the Python side. They
  are now private to the CUDA side and inferred alongside kernel launch configuration.

## [0.1.0b1] — 2026-05-21

### Added

- Python 3.14 `e3j_ops` build on PyPI.

### Changed

- Scalar mixing now exported as `e3j.core.ScalarMixing`.
- READMEs of `e3j` and `e3j_ops` on PyPI.

## [0.1.0b0] — 2026-05-21

### Fixed

- Tensor product broadcasting behaviour when only one operand has an additional batch axis.
  The bug occurred for instance when computing Hessians with `jax.jacrev`, batched cotangents
  then require broadcast.

### Changed

- The default layout is now `TRAILING_CHANNELS`.
- The default config selects CUDA kernels for tensor product, unless `ModuleNotFoundError` is caught
  when trying to import `e3j_ops` binaries.

## [0.1.0a12] — 2026-05-12

### Fixed

- Tensor product `vmap` behaviour when one operand doesn't have an explicit channel axis.

### Changed

- Construction of Clebsch-Gordan coefficients no longer uses `sparse.BCOO.fromdense()`
  and relies on numpy for most of the sparse concatenation logic to speedup
  the initialization of tensor product modules.

## [0.1.0a11] — 2026-05-12

### Changed

- `TRAILING_CHANNELS` OUTER mode now vectorizes over channels of LHS `x` instead
  of RHS `y`, to match calls where `x` stands for node features and `y` stands
  for harmonic embeddings of edge vectors (better mnemonics).
- O3Space now supports `tuple[MulIrrep]` as input, since `flax.linen` modules
  implicitly cast `e3nn.Irreps` into `tuple[MulIrrep]`. It is not necessary
  to serialize e3nn irreps to strings as flax attributes anymore.
- O3Space and SO3space are now hashable.

## [0.1.0a10] — 2026-04-29

### Fixed

- Relaxed error handling in `e3j_ops` that was too strict and would fail in
  second backward pass. For now only checks channels are 1 or 32-multiple with
  `TRAILING_CHANNELS` layout.

## [0.1.0a9] — 2026-04-28

### Fixed

- Inconsistent alignment with `uint16` indices and `float` values (dropped `uint16`).
- Better error handling in `e3j_ops` with `TRAILING_CHANNELS` layout.

## [0.1.0a8] — 2026-04-25

### Added

- Support for leading / trailing channels layouts on CPU, with `tensor_product="SPARSE"`.
  Note the `tensor_product="FUSED"` option is still not available on CPU until a dedicated
  CPU-only build of `e3j_ops` is provided.

## [0.1.0a7] — 2026-04-25

### Fixed

- Explicit 32, 64 or 128 bit alignment of coefficients on CUDA with `TRAILING_CHANNELS`
  layout (avoids 92 bits).

### Changed

- Tensor product kernel with `TRAILING_CHANNELS` layout can vectorize over 2 or 4 channels
  at a time, reducing the cost of coefficient loads by the same factor.

## [0.1.0a6] — 2026-04-24

### Added

- Trailing and leading channel layout support in `Linear` and `LinearIndexwise`,
  controlled by the `layout` parameter (defaults to `config().layout`).
- Support for padding/skipping zero blocks absent from source/target
  in `LinearIndexwise`, useful e.g. for skip-connections.
- `LinearInitialization` and `LinearIndexwiseInitialization` enum options.
  The `FAN_IN_FCTP` option for LinearIndexwise matches the effective normalization
  of `e3nn.FullyConnectedTensorProduct` with one-hot encoded species.
- Channels parameter on `Linear` for mapping over an explicit I/O channel dimension.
- `ScalarMixing` module for rescaling equivariant features by per-irrep scalars.
- `Coef` dataclass for 3D sparse COO coefficients as a structured heterogeneous-dtype.
  The `coef.pack_jax()` passes a 32-bit aligned opaque `idx_t*` array through the
  FFI boundary which is decoded as `val, (i, j, k)` on the CUDA side, so as to
  avoid allocating memory ourselves for packed coefficients.
- `vmap` support for `tensor_product` via `jax.custom_batching.custom_vmap`,
  batching over x and y by merging the vmap axis with the leading row dimension.
  Batching over coefficients is not supported and raises an `AssertionError`.
- Multi-device sharding for vmapped `tensor_product` via
  `jax.experimental.custom_partitioning`. Coefficients are replicated across
  devices; x, y, and the output follow the caller's sharding.

### Changed

- `Linear` and `LinearIndexwise` accept `kernel_init` and `rescale_gradients`
  instead of `weights_normalization` and `grad_normalization`.
- Initialization scaling is applied downstream in the computation graph
  (when `rescale_gradients=True`) rather than baked into stddev alone.

## [0.1.0a5] — 2026-04-23

### Fixed

- Slow compilation and OOM with `e3j.config.aggregation="SCATTER"`
  (JAX-based, CPU compatible implementation) caused by
  `indices_are_sorted=True` in `jax.lax.scatter_add`, which triggered
  XLA constant-folding of large gather intermediates in the backward pass.
- Integer overflow in `target_matrix` when narrow `uint8` coefficient
  indices are used with `e3j.config.aggregation="DENSE"` or `"SPARSE"`.
  The `np.arange(nnz)` row indices now always use `int32`.
- `O3Array` subclass registration as dataclass to allow returning from
  JIT-compiled functions.

## [0.1.0a4] — 2026-04-21

### Fixed

- Stricter error handling in `O3Irrep` and `SO3Irrep` initialization.
- Return subtype of `xla::Ffi::Error` from CUDA kernels and XLA handlers.
- Overflow in index computation by using `size_t` instead of `int`.
- Device synchronization before freeing coefficient memory with `TRAILING_CHANNELS`.
- Attribute name `space.l_max` in `RBF` and `Linear`.

### Changed

- Replace `switch` with `if constexpr` for compile-time mode dispatch,
  allowing nvcc elimination of unused branches in device code.
- Read from buffered coefficients in SMEM in the CUDA tensor product kernel.
- Query device shared memory limits at runtime instead of hardcoded H100 values.
- Use narrow `uint8` or `uint16` dtypes for coefficient indices when feature sizes allow.

## [0.1.0a3] — 2026-04-03

Initial tag for MLIP v2.
