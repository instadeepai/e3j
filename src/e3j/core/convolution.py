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

import math

import jax.numpy as jnp
import numpy as np
from jax import Array

from e3j import utils
from e3j.core.scalar_mixing import ScalarMixing
from e3j.core.tensor_product import TensorProduct
from e3j.data.graph import GraphCSR
from e3j.ops.coef import Coef4D, resolve_val_dtype
from e3j.ops.convolution import CUDAConvolutionParams, convolution
from e3j.pallas_ops.convolution import (
    PallasMosaicGPUMessagePassingConvolutionParams,
    convolution_mosaic_gpu,
)
from e3j.pallas_ops.convolution.mosaic_tpu import (
    PallasMosaicTPUMessagePassingConvolutionParams,
    convolution_mosaic_tpu,
)
from e3j.spaces import O3Space, O3SpaceLike
from e3j.utils import options
from e3j.utils.cache import cache
from e3j.utils.options import Layout
from e3j.utils.sparse import sparse_coo


class Convolution:
    r"""Equivariant message-passing convolution.

    Computes the aggregated message on receiver nodes given by:

    .. math::

        m_b = \frac 1 N \sum_a (x_a \otimes y_{ab}) \odot s_{ab}

    where the sum runs over neighbors $a$ of the receiver node $b$,
    $\otimes$ denotes a tensor product operation, $\odot$ denotes
    a scalar mixing, and $N$ the average number of neighbors.

    The plain JAX implementation consists of the following operations:

    1. Gather node features by senders,
    2. Compute the tensor product of sender features with edge features
       (typically harmonic embeddings),
    3. Mix tensor product outputs with edge scalars (typically MLP of RBF encodings),
    4. Scatter-add messages on receiver nodes.


    Optionally, the sum of messages is rescaled by `avg_num_neighbors`.

    Note:
        When using the CUDA, Mosaic TPU or Mosaic GPU kernels with `SENDER`
        graph ordering, the following additional assumptions should hold:

        1. **Symmetric graph:** each edge `(a, b)` has its reverse `(b, a)`,
        2. **Graded-symmetric edge features:** $y_{ba} = p . y_{ab}$ per slice,
           where the parity is $p = (-1)^l$ for harmonic polynomials.
        3. **Symmetric scalars:** $s_{ba} = s_{ab}$ (true for distance-based
           radial functions).

    Note:
        `RECEIVER` ordering is not yet implemented for the Mosaic TPU kernel.

    Note:
        The Mosaic GPU kernel takes either ordering. Prefer `RECEIVER` where the
        edge list can be sorted either way: it aggregates each receiver's
        incoming edges directly, so none of the assumptions above apply, and it
        keeps the backward's per-edge gather on the narrow node features rather
        than on the wider output cotangent.
    """

    def __init__(
        self,
        source: tuple[O3SpaceLike, O3SpaceLike],
        target: O3SpaceLike | None = None,
        *,
        graph_ordering: str | options.GraphOrdering,
        layout: str | Layout = Layout.TRAILING_CHANNELS,
        avg_num_neighbors: float | None = None,
        normalization: str | options.TensorProductNormalization = "SQRT_DIM_OUT",
        config: utils.Config | None = None,
    ):
        """
        Initialize a Convolution block from parameters.

        Args:
            source: Representations of the two tensor-product inputs (node and
                edge features). The third source space (mixing scalars) is
                inferred from the former two in the `.source` attribute.
            target: Output representation, inferred by default. Passing a target
                argument enforces a filter on the output irreducible blocks.
            graph_ordering: Edge ordering for the graph, can be `RECEIVER`,
                `SENDER` or `NONE`. When edges are sorted by senders, symmetry
                assumptions on the graph and edge features should hold. Only
                the unfused path supports `NONE` for now; the Mosaic TPU path
                supports only `SENDER`, every other fused path takes either.
            layout: Specifies the channel axis, `TRAILING_CHANNELS` is faster.
            avg_num_neighbors: If given, messages are divided by this factor.
                Must be a positive finite number.
            normalization: Normalization of the tensor product's Clebsch-Gordan
                coefficients, see :class:`e3j.utils.options.TensorProductNormalization`.
            config: Global :class:`e3j.utils.config.Config` (optional) pointing
                to the implementation path. The best available option should be
                automatically selected based on the environment.

        Note:
            Operations inherit the dtype of their operands. On `FUSED_CUDA`, the
            value dtype may be `float16`, `float32` or `float64`: the fused
            convolution is trailing channels only, so it never hits the
            `atomicAdd` float16 restriction.

        Raises:
            ValueError: If `avg_num_neighbors` is not a positive finite number.
        """
        if avg_num_neighbors is not None:
            try:
                valid = math.isfinite(avg_num_neighbors) and avg_num_neighbors > 0
            except TypeError:
                valid = False
            if not valid:
                raise ValueError(
                    "avg_num_neighbors must be a positive finite number or None, "
                    f"got {avg_num_neighbors!r}."
                )
        self.config = utils.config.snapshot(config)
        # Tensor product block
        otimes = TensorProduct(
            (source[0], source[1]),
            target,
            normalization=normalization,
            layout=layout,
            config=self.config,
        )
        # Statically rescale coefficients by num_neighbors to skip
        # the node-wise message rescaling overhead.
        if avg_num_neighbors is not None:
            otimes.coef = sparse_coo(
                values=otimes.values / avg_num_neighbors,
                indices=otimes.indices,
                shape=otimes.coef.shape,
            )

        # Scalar mixing block
        mix = ScalarMixing(otimes.target, layout=Layout.parse(layout))

        # Source (trilinear) and target
        self.source = (*otimes.source, mix.num_irreps * O3Space("0e"))
        self.target = otimes.target

        # Optional rescaling factor
        self.avg_num_neighbors = avg_num_neighbors

        self.layout = Layout.parse(layout)
        self.normalization = otimes.normalization
        self._otimes = otimes
        self._mix = mix

        self.graph_ordering = options.GraphOrdering.parse(graph_ordering)

    @cache
    def coef(self) -> Coef4D:
        """Return packed Coef4D coefficients for the forward pass."""
        mix, otimes = self._mix, self._otimes
        idx = otimes.indices.T
        mix_idx = mix.mix_indices.astype(idx.dtype)
        return Coef4D(
            otimes.values,
            np.stack([idx[0], idx[1], idx[2], mix_idx[idx[0]]], axis=-1),
            val_dtype="float32",
            idx_dtype=idx.dtype,
        )

    def _unfused_eval(
        self,
        node_features: Array,
        edge_features: Array,
        edge_scalars: Array,
        senders: Array,
        receivers: Array,
    ) -> Array:
        """Compute receiver messages with a naive plain-JAX implementation."""
        sender_features = node_features[senders]
        messages = self._otimes(sender_features, edge_features)
        messages = self._mix(edge_scalars, messages)
        receiver_feats = (
            jnp.zeros(
                (node_features.shape[0], *messages.shape[1:]), dtype=messages.dtype
            )
            .at[receivers]
            .add(messages)
        )
        return receiver_feats

    def _fused_eval(
        self,
        node_features: Array,
        edge_features: Array,
        edge_scalars: Array,
        senders: Array,
        receivers: Array,
    ) -> Array:
        """Apply the :func:`e3j.ops.convolution.convolution` primitive.

        This path dispatches to CUDA convolution kernel(s). The backward
        rule calls a dedicated `convolution_bwd()` primitive and kernel,
        while higher order derivatives are implemented in terms of
        `convolution()` and `convolution_bwd()`.

        Note:
            Edges (and edge features) must be sorted by the endpoint selected
            via `graph_ordering`: by receivers (default) or by senders.
        """
        if self.graph_ordering == options.GraphOrdering.NONE:
            raise NotImplementedError(
                "CUDA convolution only supports SENDER and RECEIVER ordering."
            )

        # One kernel dtype for every buffer, coefficients included.
        val_dtype = resolve_val_dtype(
            jnp.result_type(node_features, edge_features, edge_scalars)
        )
        node_features = node_features.astype(val_dtype)
        edge_features = edge_features.astype(val_dtype)
        edge_scalars = edge_scalars.astype(val_dtype)

        coef = self.coef
        coef4D_packed = Coef4D(
            coef.val, coef.idx, val_dtype=val_dtype, idx_dtype=coef.idx_dtype
        ).pack()

        params = CUDAConvolutionParams(
            num_out=self.target.dim,
            num_scalars=self._mix.num_irreps,
        )

        # Per-y-component O3 parity, signing the forward coefficients under SENDER
        # ordering (aggregation over reversed edges). The op keeps it out of the
        # backward pass.
        y_parity = None
        if self.graph_ordering == options.GraphOrdering.SENDER:
            y_space = self._otimes.source[1]
            y_parity = np.concatenate(
                [
                    np.full(m * ir.dim, float(ir.p), dtype=np.float32)
                    for m, ir in y_space
                ]
            )

        return convolution(
            coef4D_packed,
            node_features,
            edge_features,
            edge_scalars,
            senders,
            receivers,
            params,
            self.graph_ordering,
            y_parity,
        )

    def _fused_mosaic_tpu_eval(
        self,
        node_features: Array,
        edge_features: Array,
        edge_scalars: Array,
        senders: Array,
        receivers: Array,
        node_mask: Array | None = None,
    ) -> Array:
        """Mosaic TPU implementation.

        Note:
            Requires a symmetric, sender-sorted edge list. Edge features are assumed
            antisymmetric under sender/receiver swap: the forward aggregates on the
            swapped order, the backward on the natural order.
        """
        if self.layout != Layout.TRAILING_CHANNELS:
            raise NotImplementedError(
                "FUSED_MOSAIC_TPU only supports TRAILING_CHANNELS layout."
            )
        if self.graph_ordering != options.GraphOrdering.SENDER:
            raise NotImplementedError(
                "FUSED_MOSAIC_TPU only supports SENDER ordering for now."
            )

        coef = self._otimes.coef
        params = (
            PallasMosaicTPUMessagePassingConvolutionParams.build_from_sender_sorted(
                indices=coef.indices,
                values=coef.data,
                x_space=O3Space(str(self._otimes.source[0])),
                y_space=O3Space(str(self._otimes.source[1])),
                z_space=O3Space(str(self._otimes.target)),
            )
        )
        return convolution_mosaic_tpu(
            node_features,
            edge_features,
            edge_scalars,
            senders,
            receivers,
            params,
            node_mask is not None,
        )

    def _fused_mosaic_gpu_eval(
        self,
        node_features: Array,
        edge_features: Array,
        edge_scalars: Array,
        senders: Array,
        receivers: Array,
    ) -> Array:
        """Mosaic GPU implementation."""
        if self.layout != Layout.TRAILING_CHANNELS:
            raise NotImplementedError(
                "FUSED_MOSAIC_GPU only supports TRAILING_CHANNELS layout."
            )
        if self.graph_ordering == options.GraphOrdering.NONE:
            raise NotImplementedError(
                "FUSED_MOSAIC_GPU only supports SENDER and RECEIVER ordering."
            )

        coef = self._otimes.coef
        params = PallasMosaicGPUMessagePassingConvolutionParams(
            indices=coef.indices,
            values=coef.data,
            layout=self.layout,
            x_space=self._otimes.source[0],
            y_space=self._otimes.source[1],
            z_space=self._otimes.target,
            graph_ordering=self.graph_ordering,
        )
        return convolution_mosaic_gpu(
            node_features,
            edge_features,
            edge_scalars,
            senders,
            receivers,
            params,
        )

    @property
    def required_ordering(self) -> options.GraphOrdering:
        """Endpoint the edge list must be sorted by, or `NONE` when any order works.

        Only the fused kernels build a CSR from the edge order; `_unfused_eval`
        gathers and scatters, so it accepts any order.
        """
        if self.config.convolution == options.Convolution.UNFUSED:
            return options.GraphOrdering.NONE
        return self.graph_ordering

    def __call__(
        self,
        node_features: Array,
        edge_features: Array,
        edge_scalars: Array,
        senders: Array,
        receivers: Array,
        node_mask: Array | None = None,
    ) -> Array:
        """Return sum of messages on receiver nodes.

        Leading axes should match the number of nodes `n0` or number of edges `n1`
        respectively. Feature dimensions `num_x`, `num_y`, `num_scalars` must match
        the dimensions of the `source` attribute.

        Node features and edge scalars may carry a trailing channel axis of size
        `num_channels`, however edge features are expected to not carry one and are
        broadcast with node features along the channel axis.

        Args:
            node_features: array of shape `(num_nodes, num_x, num_channels)`
            edge_features: array of shape `(num_edges, num_y)`
            edge_scalars: array of shape `(num_edges, num_scalars, num_channels)`
            senders: index vector of length num_edges, in bounds [0, num_nodes)
            receivers: index vector of length num_edges, in bounds [0, num_nodes).
            node_mask: optional boolean vector of length num_nodes, `True` for
                real nodes and `False` for padding nodes, which *must* lie at
                the tail of the graph. Padding edges are also assumed to only
                connect padding nodes. The Mosaic TPU kernels additionally stop
                their edge pipeline after the last real edge, so the saving is
                granular to one edge block.

        Note:
            On the fused convolution kernels the edges must be sorted by the
            endpoint selected via `graph_ordering`. The `SENDER` ordering
            additionally requires the symmetry assumptions documented on the
            class.
        """
        # The fused kernels build their CSR from tracers, so this is the last
        # point where a bad endpoint or edge order is visible.
        GraphCSR.validate_edges(
            node_features.shape[0],
            senders,
            receivers,
            sorted_by=self.required_ordering,
        )

        # Edges touching a padding node are excluded from every path: dropped
        # from the CSR (no kernel work) so padding never inflates the aggregation.
        if node_mask is not None:
            senders, receivers = GraphCSR.mask_edges(senders, receivers, node_mask)

        match self.config.convolution:
            case options.Convolution.UNFUSED:
                return self._unfused_eval(
                    node_features,
                    edge_features,
                    edge_scalars,
                    senders,
                    receivers,
                )
            case options.Convolution.FUSED_CUDA:
                return self._fused_eval(
                    node_features,
                    edge_features,
                    edge_scalars,
                    senders,
                    receivers,
                )
            case options.Convolution.FUSED_MOSAIC_TPU:
                return self._fused_mosaic_tpu_eval(
                    node_features,
                    edge_features,
                    edge_scalars,
                    senders,
                    receivers,
                    node_mask,
                )
            case options.Convolution.FUSED_MOSAIC_GPU:
                return self._fused_mosaic_gpu_eval(
                    node_features,
                    edge_features,
                    edge_scalars,
                    senders,
                    receivers,
                )
            case _:
                raise RuntimeError("Unknow convolution implementation.")
