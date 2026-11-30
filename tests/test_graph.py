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
import jax.random as random
import numpy as np
import pytest
from conftest import assert_allclose

import e3j
from e3j.core.convolution import Convolution
from e3j.data.graph import DUMMY_INDEX, GraphCSR
from e3j.ops.convolution import _wrap_global_index
from e3j.utils.options import GraphOrdering

# A small receiver-sorted graph over `num_nodes` nodes, plus `num_dummy`
# padding edges. All dummy endpoints carry `DUMMY_INDEX` so they should be
# excluded from every CSR adjacency.
num_nodes = 4
sender_real = jnp.array([1, 2, 0, 1, 3, 2], dtype=jnp.int32)
receiver_real = jnp.array([0, 1, 1, 2, 2, 3], dtype=jnp.int32)
num_real = sender_real.shape[0]
num_dummy = 3


def _padded_graph():
    """Real edges followed by `num_dummy` `DUMMY_INDEX`-marked padding edges."""
    dummy = jnp.full(num_dummy, DUMMY_INDEX, dtype=jnp.int32)
    sender = jnp.concatenate([sender_real, dummy])
    receiver = jnp.concatenate([receiver_real, dummy])
    return sender, receiver


class TestMaskEdges:
    """`mask_edges` selects the edges a `node_mask` gather would, for the trailing
    padding it documents, and leaves an all-real graph untouched."""

    @pytest.mark.parametrize("real", range(num_nodes + 1))
    def test_matches_the_endpoint_gather(self, real):
        node_mask = jnp.arange(num_nodes) < real
        expected = node_mask[sender_real] & node_mask[receiver_real]
        sender, receiver = GraphCSR.mask_edges(sender_real, receiver_real, node_mask)
        masked = (sender == DUMMY_INDEX) | (receiver == DUMMY_INDEX)
        np.testing.assert_array_equal(masked, ~expected)

    def test_all_real_is_identity(self):
        node_mask = jnp.ones(num_nodes, dtype=bool)
        sender, receiver = GraphCSR.mask_edges(sender_real, receiver_real, node_mask)
        np.testing.assert_array_equal(sender, sender_real)
        np.testing.assert_array_equal(receiver, receiver_real)


class TestWrapGlobalIndex:
    """`_wrap_global_index` reduces indices modulo `num_nodes` but preserves the
    padding sentinel so it stays out of range for `bincount`."""

    def test_preserves_sentinel(self):
        index = jnp.array([0, 3, DUMMY_INDEX], dtype=jnp.int32)
        wrapped = _wrap_global_index(index, num_nodes)
        assert int(wrapped[-1]) == int(DUMMY_INDEX)

    def test_wraps_in_range(self):
        # Global indices from a folded second graph wrap back to local nodes.
        index = jnp.array([num_nodes, num_nodes + 1], dtype=jnp.int32)
        wrapped = _wrap_global_index(index, num_nodes)
        np.testing.assert_array_equal(wrapped, jnp.array([0, 1]))


class TestDummyEdgesCSR:
    """Padding edges marked `DUMMY_INDEX` drop out of the CSR adjacency, leaving
    the real-edge ranges unchanged in both forward and transposed directions."""

    def _reference_ptr(self, receiver):
        return jnp.append(0, jnp.cumsum(jnp.bincount(receiver, length=num_nodes)))

    def test_forward_drops_dummies(self):
        sender, receiver = _padded_graph()
        sender_local = _wrap_global_index(sender, num_nodes)
        receiver_local = _wrap_global_index(receiver, num_nodes)
        ptr = GraphCSR(num_nodes, sender_local, receiver_local).receiver_ptr

        # Ranges match the unpadded graph; the final pointer excludes dummies.
        np.testing.assert_array_equal(ptr, self._reference_ptr(receiver_real))
        assert int(ptr[-1]) == num_real

    def test_transpose_drops_dummies(self):
        sender, receiver = _padded_graph()
        sender_local = _wrap_global_index(sender, num_nodes)
        receiver_local = _wrap_global_index(receiver, num_nodes)
        _, graph_t, _ = GraphCSR(num_nodes, sender_local, receiver_local).transpose()

        # The backward CSR buckets by sender; dummies drop there too.
        np.testing.assert_array_equal(
            graph_t.receiver_ptr, self._reference_ptr(sender_real)
        )
        assert int(graph_t.receiver_ptr[-1]) == num_real

    def test_counting_in_place_keeps_csr_contiguous(self):
        """Folding two graphs interleaves each one's tail dummies with the next
        graph's real edges. The vmap fold reassigns every dummy's grouping
        endpoint (the CSR key: the receiver here) to its graph's last node, so
        the folded key stays non-decreasing and `bincount` yields a contiguous
        CSR without any regroup. The dummies are counted into the last node's
        range, where the kernel guard skips them."""
        num_edges = num_real + num_dummy
        n2 = 2 * num_nodes
        sender, receiver = _padded_graph()  # [ real | dummy ]

        def fold(index, group):
            # Real edges take a per-graph node offset; a dummy's grouping endpoint
            # takes its graph's last node, its guard endpoint keeps the sentinel.
            offset = jnp.array([0, num_nodes], dtype=jnp.int32)[:, None]
            last_node = offset + (num_nodes - 1)
            stacked = jnp.stack([index, index])
            fill = last_node if group else DUMMY_INDEX
            return jnp.where(stacked == DUMMY_INDEX, fill, stacked + offset).reshape(-1)

        sender_local = fold(sender, group=False)
        receiver_local = fold(receiver, group=True)  # RECEIVER forward CSR key

        ptr = GraphCSR(n2, sender_local, receiver_local).receiver_ptr

        # The grouping key is non-decreasing, so the physical edge order matches
        # the CSR ranges (contiguous adjacency).
        assert bool(jnp.all(jnp.diff(receiver_local) >= 0))
        assert bool(jnp.all(jnp.diff(ptr) >= 0))
        # Every folded edge is counted now that dummies land in the last node.
        assert int(ptr[-1]) == 2 * num_edges
        # Dummy guard endpoints stay out of range, so the kernel skips them.
        assert int(jnp.sum(sender_local == DUMMY_INDEX)) == 2 * num_dummy


class TestGraphCSRValidation:
    """`GraphCSR` rejects edge lists that cannot be encoded as a contiguous CSR."""

    def test_mismatched_lengths(self):
        sender = jnp.array([1, 2, 3], dtype=jnp.int32)
        receiver = jnp.array([0, 1], dtype=jnp.int32)
        with pytest.raises(ValueError, match="same shape"):
            GraphCSR(num_nodes, sender, receiver)
        with pytest.raises(ValueError, match="same shape"):
            GraphCSR.sort(num_nodes, sender, receiver)

    def test_mismatched_lengths_shorter_sender(self):
        # `sender[perm]` would otherwise clamp, silently duplicating an edge.
        with pytest.raises(ValueError, match="same shape"):
            GraphCSR.sort(num_nodes, jnp.array([1]), jnp.array([0, 1, 2]))

    @pytest.mark.parametrize(
        "sender, receiver",
        [
            (jnp.array([-1, 1, 2]), jnp.array([0, 1, 2])),
            (jnp.array([0, 1, 2]), jnp.array([0, 1, -1])),
            (jnp.array([0, 1, num_nodes]), jnp.array([0, 1, 2])),
            (jnp.array([0, 1, 2]), jnp.array([0, 1, num_nodes])),
        ],
        ids=["sender_negative", "receiver_negative", "sender_oob", "receiver_oob"],
    )
    def test_endpoints_must_be_in_bounds(self, sender, receiver):
        with pytest.raises(ValueError, match="indices must be in"):
            GraphCSR(num_nodes, sender, receiver)

    def test_receiver_must_be_sorted(self):
        with pytest.raises(ValueError, match="sorted"):
            GraphCSR(num_nodes, jnp.array([0, 1, 2]), jnp.array([2, 0, 1]))

    def test_unsigned_key_is_checked_for_order(self):
        """Comparing adjacent pairs keeps the unsigned-wrap protection: a
        subtraction on a `uint` key would wrap and hide a descending run."""
        with pytest.raises(ValueError, match="sorted"):
            GraphCSR(
                num_nodes,
                jnp.array([0, 1, 2], jnp.uint32),
                jnp.array([2, 0, 1], jnp.uint32),
            )

    def test_dummy_edges_must_be_a_suffix(self):
        # A `DUMMY_INDEX` edge in the middle shifts every following CSR range;
        # the receiver key is then no longer sorted.
        dummy = jnp.full(1, DUMMY_INDEX, dtype=jnp.int32)
        sender = jnp.concatenate([jnp.array([0, 1], jnp.int32), dummy, jnp.array([2])])
        receiver = jnp.concatenate(
            [jnp.array([0, 1], jnp.int32), dummy, jnp.array([2])]
        )
        with pytest.raises(ValueError, match="sorted"):
            GraphCSR(num_nodes, sender, receiver)

    def test_integer_dtype_required(self):
        with pytest.raises(TypeError, match="integer dtype"):
            GraphCSR(
                num_nodes,
                jnp.array([0.0, 1.0]),
                jnp.array([0.0, 1.0]),
            )

    def test_1d_required(self):
        endpoints = jnp.zeros((2, 2), dtype=jnp.int32)
        with pytest.raises(ValueError, match="1-D"):
            GraphCSR(num_nodes, endpoints, endpoints)

    @pytest.mark.parametrize("bad_num_nodes", [-1, 1.5, True])
    def test_num_nodes_must_be_a_non_negative_integer(self, bad_num_nodes):
        with pytest.raises((TypeError, ValueError), match="num_nodes"):
            GraphCSR(bad_num_nodes, jnp.array([0]), jnp.array([0]))

    def test_empty_graph(self):
        graph = GraphCSR(num_nodes, jnp.empty(0, jnp.int32), jnp.empty(0, jnp.int32))
        np.testing.assert_array_equal(graph.receiver_ptr, jnp.zeros(num_nodes + 1))

    def test_jit_keeps_static_checks(self):
        """Shapes are static, so a mismatch is caught even under tracing."""
        with pytest.raises(ValueError, match="same shape"):
            jax.jit(lambda s, r: GraphCSR(num_nodes, s, r).receiver_ptr)(
                jnp.array([0, 1]), jnp.array([0])
            )

    def test_jit_does_not_concretize_values(self):
        """The fused kernels build `GraphCSR` from tracers; validation must not
        force their values to concrete."""
        ptr = jax.jit(lambda s, r: GraphCSR(num_nodes, s, r).receiver_ptr)(
            jnp.array([1, 2, 0]), jnp.array([0, 1, 2])
        )
        np.testing.assert_array_equal(ptr, jnp.array([0, 1, 2, 3, 3]))

    def test_jit_drops_negative_receiver(self):
        """Under tracing a negative receiver is dropped, not clipped onto node 0
        as plain `jnp.bincount` would."""
        counts = jax.jit(lambda s, r: GraphCSR(num_nodes, s, r).num_neighbors)(
            jnp.array([0, 0]), jnp.array([-1, 0])
        )
        np.testing.assert_array_equal(counts, jnp.array([1, 0, 0, 0]))

    def test_validate_edges_sorted_by_sender(self):
        GraphCSR.validate_edges(
            num_nodes,
            jnp.array([0, 1, 2]),
            jnp.array([2, 1, 0]),
            sorted_by=GraphOrdering.SENDER,
        )
        with pytest.raises(ValueError, match="sorted"):
            GraphCSR.validate_edges(
                num_nodes,
                jnp.array([2, 1, 0]),
                jnp.array([0, 1, 2]),
                sorted_by="sender",
            )


class TestConvolutionGraphValidation:
    """The public convolution entry point rejects malformed adjacency eagerly,
    before the fused kernels hide it behind tracers."""

    @pytest.fixture(scope="class")
    def module(self):
        with e3j.config.use(convolution="UNFUSED", tensor_product="UNFUSED"):
            return Convolution(
                ("0e", "0e"),
                None,
                layout="TRAILING_CHANNELS",
                graph_ordering="NONE",
            )

    @pytest.fixture
    def operands(self) -> tuple[jax.Array, jax.Array, jax.Array]:
        return (
            jnp.ones((num_nodes, 1, 1)),
            jnp.ones((3, 1)),
            jnp.ones((3, 1, 1)),
        )

    @staticmethod
    def _build(ordering: str, backend: str) -> Convolution:
        """A `Convolution` capturing `backend` and `ordering` at construction."""
        with e3j.config.use(convolution=backend, tensor_product="UNFUSED"):
            return Convolution(
                ("0e", "0e"),
                None,
                layout="TRAILING_CHANNELS",
                graph_ordering=ordering,
            )

    @pytest.mark.parametrize("ordering", ["RECEIVER", "SENDER", "NONE"])
    def test_unfused_requires_no_order(self, ordering):
        """`_unfused_eval` gathers and scatters, so any edge order computes the
        same adjacency and `graph_ordering` names no contract to enforce."""
        assert self._build(ordering, "UNFUSED").required_ordering is GraphOrdering.NONE

    @pytest.mark.parametrize(
        "backend, ordering, expected",
        [
            ("FUSED_CUDA", "RECEIVER", GraphOrdering.RECEIVER),
            ("FUSED_CUDA", "SENDER", GraphOrdering.SENDER),
            ("FUSED_CUDA", "NONE", GraphOrdering.NONE),
            ("FUSED_MOSAIC_TPU", "RECEIVER", GraphOrdering.RECEIVER),
            ("FUSED_MOSAIC_TPU", "SENDER", GraphOrdering.SENDER),
            ("FUSED_MOSAIC_GPU", "RECEIVER", GraphOrdering.RECEIVER),
            ("FUSED_MOSAIC_GPU", "SENDER", GraphOrdering.SENDER),
        ],
        ids=[
            "cuda_receiver",
            "cuda_sender",
            "cuda_none",
            "tpu_receiver",
            "tpu_sender",
            "gpu_receiver",
            "gpu_sender",
        ],
    )
    def test_fused_requires_the_grouping_key(self, backend, ordering, expected):
        """The fused kernels walk the edges in CSR order, so they require the
        endpoint `graph_ordering` names to be the sorted one."""
        assert self._build(ordering, backend).required_ordering == expected

    def test_unfused_accepts_an_unsorted_graph(self):
        """An unsorted edge list is not an error on the unfused path: the
        scatter-add puts every message on its receiver regardless of order."""
        module = self._build("RECEIVER", "UNFUSED")
        node = jnp.ones((num_nodes, 1, 1))
        edge = jnp.ones((3, 1))
        scalars = jnp.array([1.0, 2.0, 4.0]).reshape(3, 1, 1)
        sender = jnp.array([0, 1, 2], jnp.int32)
        receivers = jnp.array([2, 0, 1], jnp.int32)  # not sorted

        out = module(node, edge, scalars, sender, receivers)

        expected = np.zeros((num_nodes, 1, 1), np.float32)
        for message, receiver in zip((1.0, 2.0, 4.0), np.asarray(receivers)):
            expected[receiver] += message
        np.testing.assert_allclose(np.asarray(out), expected)

    def test_fused_rejects_an_unsorted_graph(
        self, operands: tuple[jax.Array, jax.Array, jax.Array]
    ):
        """Rejected before the kernel, so no FFI handler is needed."""
        module = self._build("RECEIVER", "FUSED_CUDA")
        sender = jnp.array([0, 1, 2], jnp.int32)
        with pytest.raises(ValueError, match="sorted"):
            module(*operands, sender, jnp.array([2, 0, 1], jnp.int32))

    def test_rejects_2d_endpoints(self, module, operands):
        """A 2-D edge array is rejected with the rank it has, rather than left to
        fail inside the kernels with an operand-rank mismatch."""
        endpoints = jnp.zeros((3, 2), jnp.int32)
        with pytest.raises(ValueError, match="1-D"):
            module(*operands, endpoints, endpoints)

    @pytest.mark.parametrize(
        "sender, receiver",
        [
            (jnp.array([-1, 1, 2]), jnp.array([0, 1, 2])),
            (jnp.array([0, 1, 2]), jnp.array([0, 1, -1])),
            (jnp.array([0, 1, num_nodes]), jnp.array([0, 1, 2])),
            (jnp.array([0, 1, 2]), jnp.array([0, 1, num_nodes])),
        ],
        ids=["sender_negative", "receiver_negative", "sender_oob", "receiver_oob"],
    )
    def test_rejects_invalid_endpoints(self, module, operands, sender, receiver):
        with pytest.raises(ValueError, match="indices must be in"):
            module(*operands, sender, receiver)

    def test_rejects_mismatched_lengths(self, module, operands):
        with pytest.raises(ValueError, match="same shape"):
            module(*operands, jnp.array([0, 1, 2]), jnp.array([0, 1]))

    def test_jit_validates_a_closed_over_graph(self, module, operands):
        """A graph closed over a jitted function is concrete at trace time, so
        the check still fires there; a traced graph argument is skipped."""
        sender = jnp.array([-1, 1, 2])
        receiver = jnp.array([0, 1, 2])
        f = jax.jit(lambda a, b, c: module(a, b, c, sender, receiver))
        with pytest.raises(ValueError, match="indices must be in"):
            f(*operands)


class TestUnfusedConvolutionDummyEdges:
    """The plain-JAX (unfused) path treats `DUMMY_INDEX` edges as no-ops: the
    out-of-bounds gather clamps and the scatter-add drops, so padded output
    matches the unpadded graph regardless of the dummy edge data."""

    @pytest.fixture(scope="class")
    def module(self):
        with e3j.config.use(convolution="UNFUSED", tensor_product="UNFUSED"):
            return Convolution(
                ("2x0e + 1x1o", "1x0e + 1x1o"),
                None,
                layout="TRAILING_CHANNELS",
                graph_ordering="NONE",
            )

    def test_padded_matches_unpadded(self, module):
        num_channels = 4
        node_space, edge_space, scalar_space = module.source
        k = random.split(random.key(0), 5)
        node_features = random.normal(k[0], (num_nodes, node_space.dim, num_channels))
        edge_features = random.normal(k[1], (num_real, edge_space.dim))
        edge_scalars = random.normal(k[2], (num_real, scalar_space.dim, num_channels))
        reference = module(
            node_features, edge_features, edge_scalars, sender_real, receiver_real
        )

        # Pad with dummy edges carrying arbitrary (non-zero) feature data.
        sender, receiver = _padded_graph()
        edge_features_pad = jnp.concatenate(
            [edge_features, random.normal(k[3], (num_dummy, edge_space.dim))]
        )
        edge_scalars_pad = jnp.concatenate(
            [
                edge_scalars,
                random.normal(k[4], (num_dummy, scalar_space.dim, num_channels)),
            ]
        )
        padded = module(
            node_features, edge_features_pad, edge_scalars_pad, sender, receiver
        )
        assert_allclose(reference, padded)
