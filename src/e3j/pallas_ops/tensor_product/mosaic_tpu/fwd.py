# Copyright (c) 2026 InstaDeep Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Forward pass of the tensor product using Pallas Mosaic TPU."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from e3j.pallas_ops.tensor_product.mosaic_tpu.params import (
    FWD_BATCH_BLOCK_SIZE_CANDIDATES,
    MIN_BATCH_BLOCK_SIZE,
    PallasMosaicTPUTensorProductParams,
    PallasMosaicTPUTensorProductParamsFwdConfig,
)
from e3j.pallas_ops.utils.coef import group_coef_by_zi
from e3j.pallas_ops.utils.mosaic_tpu import (
    pad_batch,
    pad_for_tpu,
    select_batch_block_size,
)
from e3j.pallas_ops.utils.named_scope import named_scope
from e3j.utils import options

if TYPE_CHECKING:
    # The class Pallas actually passes for a ref, and only used in annotations:
    # `jax.experimental.hijax` exports it from jax 0.8.3 on, while a base
    # install may be older, so importing it here would make `import e3j` need
    # the `pallas` extra. See `e3j.pallas_ops.require_pallas` for the runtime
    # gate.
    from jax.experimental.hijax import TransformedRef

# Empirical safety factor for the register-spill VMEM cost of each unrolled
# CG contribution in the kernel body; see `_vmem_bytes_per_batch_element`.
_SPILL_BYTES_PER_CONTRIB = 3


class FwdKernel(ABC):
    """Forward tensor-product kernel."""

    @abstractmethod
    def __call__(
        self,
        x: jax.Array,
        y: jax.Array,
        params: PallasMosaicTPUTensorProductParams,
    ) -> jax.Array:
        """Implement your kernel here"""


class _FwdTrailingChannelKernel(FwdKernel):
    """TRAILING_CHANNELS forward tensor product on Mosaic TPU.

    Computes `z[zi] = sum_{(xi, yi, v)} v * y[yi] * x[xi]` per output index
    `zi`, where the Clebsch-Gordan triples `(xi, yi, v)` are grouped by `zi`
    (see `group_coef_by_zi`). The product is elementwise over the trailing
    channel axis; `y` may either broadcast over the channel axis
    (OUTER) or be elementwise on it (MAP) — that difference is the only thing the
    two concrete subclasses change, via the abstract `y_*` / `preload_y` hooks.

    Layout / shapes
    ---------------
    The TRAILING_CHANNELS layout puts the channel axis last, so the natural unit
    of work is a `(channel,)` vector lying along the TPU lane axis.

    - `x`: `(batch, x_dim, channel)`.
    - `y`: subclass-defined — OUTER `(batch, y_dim)`, MAP `(batch, y_dim, channel)`.
    - `z`: `(batch, z_dim, channel)`.

    `x` and `y` are padded with `pad_for_tpu` so `x_dim` / `channel` are tile
    multiples; the extra `channel` columns are sliced off the final result.

    Note: This lead to unused compute for channel != 128. Future work will
    implement channel packing.

    Algorithm
    ----------
    A single `pallas_call` runs over a megacore grid of `tpu_info.num_cores` with
    PARALLEL semantics, with both operands and the output living in HBM. Inside
    each program, `emit_pipeline` walks a grid of `n_batch_blocks` batch tiles of
    `batch_block_size` rows each (`core_axis=0` distributes tiles across cores;
    `batch_block_size` is chosen to fit the double-buffered VMEM working set, see
    `_vmem_bytes_per_batch_element`). emit_pipeline double-buffers the x / y / z
    tiles so the next tile's DMA overlaps the current tile's compute.

    Per pipeline step (body), working in VMEM:
      1. Transpose the x tile `(batch_block, x_dim, channel) -> (x_dim, batch_block, channel)`
         so an `x[xi]` slice is a contiguous `(batch_block, channel)` operand (the
         CG loop indexes `xi` repeatedly; making it the leading axis avoids a
         strided gather on every contribution).
      2. Preload each used `yi` into a `(batch_block, channel)` operand once
         (OUTER broadcasts the per-channel scalar across the channel axis while MAP slices it).
         so a `yi` reused across several `zi` is only materialized one time.
      3. For each `zi`, zero an fp32 `(batch_block, channel)` accumulator, add
         `v * y[yi] * x[xi]` over its contributions, and store into the z tile.

    The z output buffer is itself `(z_dim, batch, channel)` (z_dim leading, matching
    the transposed-x orientation).
    We assume `transpose(1, 0, 2)` back to `(batch, z_dim, channel)`
    is a free bitcast (no data movement) before the `channel` padding is dropped.
    We take advantage of this layout of z in the backward pass see _BwdTrailingChannelKernel.
    """

    _DIM_LEADING = False

    def __call__(
        self,
        x: jax.Array,
        y: jax.Array,
        params: PallasMosaicTPUTensorProductParams,
    ) -> jax.Array:
        config = params.fwd_config or PallasMosaicTPUTensorProductParamsFwdConfig()
        x_origin_shape = x.shape
        dim_leading = (
            self._DIM_LEADING and x.shape[-2] % 8 != 0 and x.shape[-1] % 128 == 0
        )
        assert len(x_origin_shape) == 3, (
            f"x must be (batch, x_dim, channel), got {x.shape}"
        )
        self._validate_y(x, y)
        num_channels = x.shape[-1]
        original_batch = x.shape[0]

        tpu_info = pltpu.get_tpu_info()
        num_kernel = tpu_info.num_cores

        n_batch_packed_in_channel = (
            128 // num_channels if num_channels < 128 and 128 % num_channels == 0 else 1
        )
        packing = (
            not dim_leading
            and n_batch_packed_in_channel >= 4
            and original_batch % n_batch_packed_in_channel == 0
            and (original_batch // n_batch_packed_in_channel) % num_kernel == 0
        )
        self._n_batch_packed_in_channel = n_batch_packed_in_channel if packing else 1
        if packing:
            x = self._pack_x(
                x,
                n_batch_packed_in_channel,
                original_batch // n_batch_packed_in_channel,
            )
            y = self.pack_y(
                y,
                n_batch_packed_in_channel,
                original_batch // n_batch_packed_in_channel,
            )

        if dim_leading:
            x = pad_for_tpu(jnp.transpose(x, (1, 0, 2)))
            y = self._orient_y_dim_leading(y)
            x_dim_padded = x.shape[0]
            channels_padded = x.shape[-1]
            batch_size = x.shape[1]
        else:
            x = pad_for_tpu(x)
            y = pad_for_tpu(y)
            x_dim_padded = x.shape[1]
            channels_padded = x.shape[-1]
            batch_size = x.shape[0]
        z_dim = params.z_space.dim

        cg_by_zi = group_coef_by_zi(params.indices, params.values)
        cg_groups = tuple(
            (zi, tuple((xi, yi, v) for xi, yi, v in cg_by_zi.get(zi, ())))
            for zi in range(z_dim)
        )
        yis = frozenset(yi for _, contribs in cg_groups for _, yi, _ in contribs)
        total_contribs = sum(len(contribs) for _, contribs in cg_groups)

        if dim_leading:
            vmem_bytes = (
                2
                * x.dtype.itemsize
                * ((x_dim_padded + z_dim) * channels_padded + y.size // batch_size)
                + 4 * channels_padded * (len(yis) + 1)
                + _SPILL_BYTES_PER_CONTRIB
                * channels_padded
                * x.dtype.itemsize
                * total_contribs
            )
        else:
            vmem_bytes = self._vmem_bytes_per_batch_element(
                x_dim_padded,
                channels_padded,
                y,
                z_dim,
                len(yis),
                total_contribs,
                x.dtype.itemsize,
            )
        batch_block_size = select_batch_block_size(
            batch_size=batch_size,
            vmem_bytes_per_batch_element=vmem_bytes,
            batch_block_size_candidates=FWD_BATCH_BLOCK_SIZE_CANDIDATES,
            vmem_capacity_bytes=tpu_info.vmem_capacity_bytes,
            num_kernel=num_kernel,
            override=config.batch_block_size,
        )
        n_batch_blocks = batch_size // batch_block_size

        def tp_kernel(x, y, z):
            def body(x_vmem_src, y_vmem_src, z_vmem_src):
                if dim_leading:
                    x_vmem = x_vmem_src[...]
                    pre_y_vmem = self._load_y_dim_leading(
                        y_vmem_src, yis, batch_block_size, channels_padded
                    )
                else:
                    with named_scope("x_vmem transpose"):
                        x_vmem = jax.lax.transpose(x_vmem_src[...], (1, 0, 2))
                    with named_scope("preload_y"):
                        pre_y_vmem = self.preload_y(
                            y_vmem_src,
                            yis,
                            batch_block_size,
                            channels_padded,
                            self._n_batch_packed_in_channel,
                        )
                for zi, contributions in cg_groups:
                    with named_scope(f"zi:{zi}"):
                        with named_scope(f"create acc"):
                            acc = jnp.zeros(
                                (z_vmem_src.shape[1], z_vmem_src.shape[2]), jnp.float32
                            )

                        for xi, yi, v in contributions:
                            with named_scope(f"xi,yi:{xi},{yi}"):
                                with named_scope("load_x"):
                                    x_slice = x_vmem[xi, :, :]
                                with named_scope("acc"):
                                    tmp = v * pre_y_vmem[yi] * x_slice
                                    acc = acc + tmp

                        with named_scope("write to vmem io"):
                            z_vmem_src[zi, :, :] = acc.astype(z_vmem_src.dtype)

            pltpu.emit_pipeline(
                body,
                grid=(n_batch_blocks,),
                in_specs=(
                    [
                        pl.BlockSpec(
                            block_shape=(
                                x_dim_padded,
                                batch_block_size,
                                channels_padded,
                            ),
                            index_map=lambda i: (0, i, 0),
                        ),
                        self._y_blockspec_dim_leading(
                            y, batch_block_size, channels_padded
                        ),
                    ]
                    if dim_leading
                    else [
                        pl.BlockSpec(
                            block_shape=(
                                batch_block_size,
                                x_dim_padded,
                                channels_padded,
                            ),
                            index_map=lambda i: (i, 0, 0),
                        ),
                        pl.BlockSpec(
                            block_shape=self.y_block_shape(
                                y.shape, batch_block_size, channels_padded
                            ),
                            index_map=self.y_index_map,
                        ),
                    ]
                ),
                out_specs=pl.BlockSpec(
                    block_shape=(z_dim, batch_block_size, channels_padded),
                    index_map=lambda i: (0, i, 0),
                ),
                core_axis=0,
                dimension_semantics=(pltpu.GridDimensionSemantics.PARALLEL,),
            )(x, y, z)

        tmp = pl.pallas_call(
            tp_kernel,
            out_shape=jax.ShapeDtypeStruct(
                (z_dim, batch_size, channels_padded), x.dtype
            ),
            in_specs=[pl.BlockSpec(a.shape, memory_space=pltpu.HBM) for a in (x, y)],
            out_specs=pl.BlockSpec(
                (z_dim, batch_size, channels_padded),
                memory_space=pltpu.HBM,
            ),
            grid=(num_kernel,),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=(pltpu.GridDimensionSemantics.PARALLEL,)
            ),
            name="tensor_product_mtpu_trailing_channel",
        )(x, y)

        if self._n_batch_packed_in_channel > 1:
            n_batch_packed_in_channel = self._n_batch_packed_in_channel
            packed_batch_size = tmp.shape[1]
            tmp = tmp.reshape(
                z_dim, packed_batch_size, n_batch_packed_in_channel, num_channels
            ).reshape(
                z_dim, packed_batch_size * n_batch_packed_in_channel, num_channels
            )

        # transpose(1,0,2) is a free bitcast: {2,1,0} on (z_dim,batch,channel)
        # becomes {2,0,1} on (batch,z_dim,channel) — no data movement.
        result = tmp.transpose(1, 0, 2)[:, :, :num_channels]
        if dim_leading:
            result = result[:original_batch]
        return result

    @staticmethod
    def _pack_x(
        x: jax.Array, n_batch_packed_in_channel: int, packed_batch_size: int
    ) -> jax.Array:
        """Fold `n_batch_packed_in_channel` batch rows into the lane axis."""
        x_dim, channels = x.shape[1], x.shape[2]
        x = x.reshape(packed_batch_size, n_batch_packed_in_channel, x_dim, channels)
        x = x.transpose(0, 2, 1, 3)
        return x.reshape(packed_batch_size, x_dim, n_batch_packed_in_channel * channels)

    @abstractmethod
    def pack_y(
        self, y: jax.Array, n_batch_packed_in_channel: int, packed_batch_size: int
    ) -> jax.Array:
        """Fold `n_batch_packed_in_channel` batch rows of `y` to match :meth:`_pack_x`'s lane layout."""

    def _vmem_bytes_per_batch_element(
        self,
        x_dim_padded: int,
        channels_padded: int,
        y_padded: jax.Array,
        z_dim: int,
        num_yis: int,
        total_contribs: int,
        dtype_bytes: int,
    ) -> int:
        """VMEM bytes consumed per batch element (pipeline double-buffered + body intermediates).

        Pipeline buffers are double-buffered by emit_pipeline.
        Body intermediates: transposed x, preloaded y slices, scratch, one accumulator.

        """
        y_elems = math.prod(self.y_block_shape(y_padded.shape, 1, channels_padded))
        pipeline = (
            2
            * dtype_bytes
            * (x_dim_padded * channels_padded + y_elems + z_dim * channels_padded)
        )
        body = 4 * channels_padded * (x_dim_padded + num_yis + 1)
        spill = (
            _SPILL_BYTES_PER_CONTRIB * channels_padded * dtype_bytes * total_contribs
        )
        return pipeline + body + spill

    @abstractmethod
    def _validate_y(self, x: jax.Array, y: jax.Array) -> None:
        """Assert `y` has the rank/shape this mode expects relative to `x`."""

    @abstractmethod
    def y_block_shape(
        self, y_shape: tuple[int, ...], batch_block_size: int, channels: int
    ) -> tuple[int, ...]:
        """Return the per-tile y `BlockSpec` shape for a batch block of `batch_block_size`."""

    @abstractmethod
    def y_index_map(self, i: int) -> tuple[int, ...]:
        """Map batch-tile index `i` to the y block's grid offset."""

    @abstractmethod
    def preload_y(
        self,
        y_vmem: jax.Array,
        yis: frozenset[int],
        batch_block_size: int,
        num_channels_vmem: int,
        n_batch_packed_in_channel: int,
    ) -> dict[int, jax.Array]:
        """Materialize a `yi -> (batch_block_size, num_channels_vmem)` operand for each used y component.

        `n_batch_packed_in_channel`/`real_channels` describe the active lane packing
        (`n_batch_packed_in_channel == 1` when off).
        """

    # The `_dim_leading` hooks: `__call__` reaches them only when its
    # `dim_leading` layout applies, which each subclass opts into via
    # `_DIM_LEADING`.

    @abstractmethod
    def _orient_y_dim_leading(self, y: jax.Array) -> jax.Array:
        """Lay `y` out as `(y_dim, batch[, channel])`, padded for the kernel."""

    @abstractmethod
    def _y_blockspec_dim_leading(
        self, y: jax.Array, batch_block_size: int, channels: int
    ) -> pl.BlockSpec:
        """Per-tile `BlockSpec` for a dim-leading `y`."""

    @abstractmethod
    def _load_y_dim_leading(
        self,
        y_vmem: TransformedRef,
        yis: frozenset[int],
        batch_block_size: int,
        channels: int,
    ) -> dict[int, jax.Array]:
        """Materialize a `yi -> (batch_block_size, channels)` operand per used y."""


class _FwdTrailingChannelOuterKernel(_FwdTrailingChannelKernel):
    """OUTER (y_channel=1): y is (batch, y_dim); broadcasts over x's channel axis."""

    _DIM_LEADING = True

    def _orient_y_dim_leading(self, y: jax.Array) -> jax.Array:
        return pad_for_tpu(y)

    def _y_blockspec_dim_leading(
        self, y: jax.Array, batch_block_size: int, channels: int
    ) -> pl.BlockSpec:
        return pl.BlockSpec(
            block_shape=(batch_block_size, y.shape[1]), index_map=lambda i: (i, 0)
        )

    def _load_y_dim_leading(
        self,
        y_vmem: TransformedRef,
        yis: frozenset[int],
        batch_block_size: int,
        channels: int,
    ) -> dict[int, jax.Array]:
        return {
            yi: jnp.broadcast_to(y_vmem[:, yi][:, None], (batch_block_size, channels))
            for yi in yis
        }

    def _validate_y(self, x: jax.Array, y: jax.Array) -> None:
        assert len(y.shape) == 2, (
            f"OUTER mode (y_channel=1) requires 2D y (batch, y_dim), got y={y.shape}"
        )

    def pack_y(
        self, y: jax.Array, n_batch_packed_in_channel: int, packed_batch_size: int
    ) -> jax.Array:
        """
        OUTER y is `(batch, y_dim)` -> `(packed_batch_size, y_dim, n_batch_packed_in_channel)`
        1 scalar per packed row.
        """
        y_dim = y.shape[1]
        y = y.reshape(packed_batch_size, n_batch_packed_in_channel, y_dim)
        return y.transpose(0, 2, 1)

    def y_block_shape(
        self, y_shape: tuple[int, ...], batch_block_size: int, channels: int
    ) -> tuple[int, ...]:
        if (
            len(y_shape) == 3
        ):  # packed: (packed_batch_size, y_dim, n_batch_packed_in_channel_padded)
            return (batch_block_size, y_shape[1], y_shape[2])
        return (batch_block_size, y_shape[1])

    def y_index_map(self, i: int) -> tuple[int, ...]:
        if self._n_batch_packed_in_channel > 1:  # packed y is 3D
            return (i, 0, 0)
        return (i, 0)

    def preload_y(
        self,
        y_vmem: jax.Array,
        yis: frozenset[int],
        batch_block_size: int,
        num_channels_vmem: int,
        n_batch_packed_in_channel: int,
    ) -> dict[int, jax.Array]:
        real_channels = num_channels_vmem // n_batch_packed_in_channel
        if n_batch_packed_in_channel > 1:

            def _broadcast(yi: int) -> jax.Array:
                seg = y_vmem[
                    :, yi, :n_batch_packed_in_channel
                ]  # (batch_block_size, n_batch_packed_in_channel)
                seg = jnp.broadcast_to(
                    seg[:, :, None],
                    (batch_block_size, n_batch_packed_in_channel, real_channels),
                )
                return seg.reshape(
                    batch_block_size, n_batch_packed_in_channel * real_channels
                )  # (batch_block_size, 128 == channel)

            return {yi: _broadcast(yi) for yi in yis}
        return {
            yi: jnp.broadcast_to(
                y_vmem[:, yi][:, None], (batch_block_size, num_channels_vmem)
            )
            for yi in yis
        }


class _FwdTrailingChannelMapKernel(_FwdTrailingChannelKernel):
    """MAP: y is (batch, y_dim, channel); elementwise over the channel axis."""

    _DIM_LEADING = True

    def _orient_y_dim_leading(self, y: jax.Array) -> jax.Array:
        return pad_for_tpu(jnp.transpose(y, (1, 0, 2)))

    def _y_blockspec_dim_leading(
        self, y: jax.Array, batch_block_size: int, channels: int
    ) -> pl.BlockSpec:
        return pl.BlockSpec(
            block_shape=(y.shape[0], batch_block_size, channels),
            index_map=lambda i: (0, i, 0),
        )

    def _load_y_dim_leading(
        self,
        y_vmem: TransformedRef,
        yis: frozenset[int],
        batch_block_size: int,
        channels: int,
    ) -> dict[int, jax.Array]:
        return {yi: y_vmem[yi, :, :] for yi in yis}

    def _validate_y(self, x: jax.Array, y: jax.Array) -> None:
        assert len(y.shape) == 3 and x.shape[-1] == y.shape[-1], (
            f"MAP mode requires 3D y with matching channel, got x={x.shape} y={y.shape}"
        )

    def pack_y(
        self, y: jax.Array, n_batch_packed_in_channel: int, packed_batch_size: int
    ) -> jax.Array:
        """MAP y is `(batch, y_dim, channel)` -> packed identically to x: `(packed_batch_size, y_dim, 128)`."""
        return self._pack_x(y, n_batch_packed_in_channel, packed_batch_size)

    def y_block_shape(
        self, y_shape: tuple[int, ...], batch_block_size: int, channels: int
    ) -> tuple[int, ...]:
        return (batch_block_size, y_shape[1], channels)

    def y_index_map(self, i: int) -> tuple[int, ...]:
        return (i, 0, 0)

    def preload_y(
        self,
        y_vmem: jax.Array,
        yis: frozenset[int],
        batch_block_size: int,
        num_channels_vmem: int,
        n_batch_packed_in_channel: int,
    ) -> dict[int, jax.Array]:
        y_t = jax.lax.transpose(y_vmem[...], (1, 0, 2))
        return {yi: y_t[yi, :, :] for yi in yis}


def _tensor_product_kernel_mosaic_tpu_fwd(
    x: jax.Array,
    y: jax.Array,
    params: PallasMosaicTPUTensorProductParams,
) -> jax.Array:
    kernels = {
        options.MixingMode.MAP: _FwdTrailingChannelMapKernel,
        options.MixingMode.OUTER: _FwdTrailingChannelOuterKernel,
    }
    if params.layout == options.Layout.TRAILING_CHANNELS and params.mode in kernels:
        multiple = MIN_BATCH_BLOCK_SIZE * pltpu.get_tpu_info().num_cores
        n = x.shape[0]
        x, y = pad_batch((x, y), multiple)
        z = kernels[params.mode]()(x, y, params)
        return z[:n]
    raise NotImplementedError(f"Mosaic TPU TP fwd: unsupported params {params}")
