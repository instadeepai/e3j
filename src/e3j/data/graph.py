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


import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy import int32

from e3j.utils.options import GraphOrdering

DUMMY_INDEX = int32(np.iinfo(int32).max)

#: Index dtype the CUDA FFI handlers declare. Pinned because `jax_enable_x64`,
#: which float64 values require, would default derived buffers to int64.
INDEX_DTYPE = jnp.int32

#: Endpoint a CSR must sort for each `GraphOrdering`.
_GROUPING_ENDPOINT = {
    GraphOrdering.SENDER: "sender",
    GraphOrdering.RECEIVER: "receiver",
}


def is_dummy_index(index: Array) -> Array:
    """Return where a single endpoint carries the `DUMMY_INDEX` sentinel."""
    return index == DUMMY_INDEX


def is_dummy_edge(sender: Array, receiver: Array) -> Array:
    """Return where either endpoint carries the `DUMMY_INDEX` sentinel."""
    return is_dummy_index(sender) | is_dummy_index(receiver)


def _check_endpoint_arrays(
    num_nodes: int | np.integer, sender: Array, receiver: Array
) -> None:
    """Check `num_nodes`, rank, shape and dtype, which are static under tracing."""
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, (int, np.integer)):
        raise TypeError(
            f"`num_nodes` must be an integer, got {type(num_nodes).__name__}."
        )
    if num_nodes < 0:
        raise ValueError(f"`num_nodes` must be non-negative, got {num_nodes}.")
    sender_shape, receiver_shape = jnp.shape(sender), jnp.shape(receiver)
    if sender_shape != receiver_shape:
        raise ValueError(
            "`sender` and `receiver` must have the same shape, got "
            f"{sender_shape} and {receiver_shape}."
        )
    if len(sender_shape) != 1:
        raise ValueError(
            f"`sender` and `receiver` must be 1-D, got shape {sender_shape}."
        )
    for name, endpoint in (("sender", sender), ("receiver", receiver)):
        if not jnp.issubdtype(jnp.result_type(endpoint), jnp.integer):
            raise TypeError(
                f"`{name}` must have an integer dtype, got {jnp.result_type(endpoint)}."
            )


def _check_endpoint_values(
    num_nodes: int | np.integer,
    sender: Array,
    receiver: Array,
    *,
    sorted_by: GraphOrdering,
) -> None:
    """Check the bounds and the grouping order, on concrete arrays only."""
    if isinstance(sender, jax.core.Tracer) or isinstance(receiver, jax.core.Tracer):
        return
    sender_np, receiver_np = np.asarray(sender), np.asarray(receiver)
    dummy = int(DUMMY_INDEX)
    for name, endpoint in (("sender", sender_np), ("receiver", receiver_np)):
        in_bounds = (endpoint == dummy) | ((endpoint >= 0) & (endpoint < num_nodes))
        if not np.all(in_bounds):
            bad = endpoint[~in_bounds]
            raise ValueError(
                f"`{name}` indices must be in [0, {num_nodes}) or `DUMMY_INDEX`, "
                f"got {bad[:4].tolist()}."
            )
    endpoint = _GROUPING_ENDPOINT.get(sorted_by)
    if endpoint is None:
        return
    key = sender_np if endpoint == "sender" else receiver_np
    if key.size > 1:
        # Compare adjacent pairs: `np.diff` on an unsigned key wraps, and casting
        # the whole list to `int64` to avoid that costs a copy.
        if not np.all(key[:-1] <= key[1:]):
            # `GraphCSR.sort` reorders by receiver, so it cannot fix the sender.
            remedy = (
                "use `GraphCSR.sort` for an unsorted edge list"
                if sorted_by is GraphOrdering.RECEIVER
                else f"sort the edge list by `{endpoint}` first"
            )
            raise ValueError(
                f"`{endpoint}` must be sorted in non-decreasing order so the CSR "
                f"ranges stay contiguous; {remedy}."
            )


class GraphCSR:
    """Compressed Sparse Row (CSR) directed-graph adjacency.

    Edges are grouped by receiver so the convolution kernel can reduce
    messages per receiver without atomics.

    The edge list must be 1-D, with `sender` and `receiver` equally shaped and
    holding indices in ``[0, num_nodes)`` or :data:`DUMMY_INDEX`, and sorted by
    receiver; see :meth:`validate_edges` and :meth:`sort`. Values are checked on
    concrete arrays only, since the fused kernels build their adjacency from
    tracers.

    Note:
        Derived buffers (`receiver_ptr` and the permutations returned by `sort`
        and `transpose`) are always :data:`INDEX_DTYPE`, under x32 and x64 alike.
    """

    def __init__(self, num_nodes: int | np.integer, sender: Array, receiver: Array):
        sender, receiver = jnp.asarray(sender), jnp.asarray(receiver)
        _check_endpoint_arrays(num_nodes, sender, receiver)
        _check_endpoint_values(
            num_nodes, sender, receiver, sorted_by=GraphOrdering.RECEIVER
        )
        # `np.int64` and friends are int-like for callers, not for `jnp.bincount`.
        self.num_nodes = int(num_nodes)
        self.sender = sender
        self.receiver = receiver
        # Bucket out-of-range endpoints into a trailing row that is dropped;
        # `jnp.bincount` would otherwise clip negatives onto node 0.
        valid = (receiver >= 0) & (receiver < self.num_nodes)
        grouped = jnp.where(valid, receiver, self.num_nodes)
        self.num_neighbors = jnp.bincount(grouped, length=self.num_nodes + 1)[
            : self.num_nodes
        ]
        self.receiver_ptr = jnp.append(0, jnp.cumsum(self.num_neighbors)).astype(
            INDEX_DTYPE
        )

    @staticmethod
    def validate_edges(
        num_nodes: int,
        sender: Array,
        receiver: Array,
        *,
        sorted_by: str | GraphOrdering = GraphOrdering.RECEIVER,
    ) -> None:
        """Validate an edge list against the CSR contract without building it.

        Args:
            num_nodes: number of nodes, bounds the endpoints.
            sender: sender indices, shape ``(num_edges,)``.
            receiver: receiver indices, shape ``(num_edges,)``.
            sorted_by: endpoint that must be non-decreasing,
                `GraphOrdering.SENDER`, `GraphOrdering.RECEIVER`, or
                `GraphOrdering.NONE` for any order. A member name is accepted.

        Raises:
            TypeError: if `num_nodes` is not an integer or the endpoints do not
                have an integer dtype.
            ValueError: if the endpoints are not 1-D with matching shapes, are
                out of bounds, or are not sorted as requested.
            KeyError: if `sorted_by` is not a `GraphOrdering` or a member name.
        """
        sender, receiver = jnp.asarray(sender), jnp.asarray(receiver)
        _check_endpoint_arrays(num_nodes, sender, receiver)
        _check_endpoint_values(
            num_nodes, sender, receiver, sorted_by=GraphOrdering.parse(sorted_by)
        )

    @classmethod
    def sort(
        cls, num_nodes: int, sender: Array, receiver: Array
    ) -> tuple[Array, "GraphCSR", Array]:
        """Return (sigma, graph', sigma_1) sorting edges by receivers."""
        sender, receiver = jnp.asarray(sender), jnp.asarray(receiver)
        # Check before indexing: `sender[perm]` would clamp a shorter array.
        _check_endpoint_arrays(num_nodes, sender, receiver)
        perm = jnp.argsort(receiver).astype(INDEX_DTYPE)
        graph_sorted = cls(num_nodes, sender[perm], receiver[perm])
        return perm, graph_sorted, jnp.argsort(perm).astype(INDEX_DTYPE)

    def transpose(self) -> tuple[Array, "GraphCSR", Array]:
        """Return (sigma, graph_t, sigma_1) sorting edges by senders instead."""
        return GraphCSR.sort(
            self.num_nodes,
            self.receiver,
            self.sender,
        )

    @staticmethod
    def mask_edges(
        sender: Array, receiver: Array, node_mask: Array
    ) -> tuple[Array, Array]:
        """Mark edges touching a padding node with `DUMMY_INDEX`.

        Padding edges are assumed to only connect trailing nodes and must lie
        at the end of the graph. They are assigned out-of-bounds edges to ensure
        they are skipped by the message aggregation. Trailing padding makes the
        real nodes those below `count_nonzero(node_mask)`.
        """
        num_real_nodes = jnp.count_nonzero(node_mask)
        edge_mask = (sender < num_real_nodes) & (receiver < num_real_nodes)
        return (
            jnp.where(edge_mask, sender, DUMMY_INDEX),
            jnp.where(edge_mask, receiver, DUMMY_INDEX),
        )
