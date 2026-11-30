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

import functools

import jax.numpy as jnp

from e3j import utils
from e3j.core.filter import Filter
from e3j.core.tensor_product import TensorProduct
from e3j.spaces import O3Space, O3SpaceLike
from e3j.utils.irreps import irrep_range
from e3j.utils.options import Layout, MixingMode


class PowerExpansion:
    """Direct sum of equivariant powers.

    This module computes equivariant powers iteratively using
    :class:`e3j.TensorProduct` at each step, returned in a list
    of arrays.
    """

    def __init__(
        self,
        source: O3SpaceLike,
        exponent: int,
        target_filter: None | O3SpaceLike = None,
        l_max: int | None = None,
        layout: str | Layout = "TRAILING_CHANNELS",
        config: utils.Config | None = None,
    ):
        """Initialize power expansion block.

        Irreducible blocks can be pruned from the output either by
        specifying a `target_filter` argument, or by using a global
        threshold `l_max` on all intermediate products.

        Args:
            source: the input space
            exponent: maximal power in the development, length of output.
            target_filter: irreducible blocks not in this filter will not
                           be computed.
            l_max: any intermediate irreducible block over this degree will
                   be skipped.
            layout: I/O array layout.
            config: tensor product configuration, the global one if None.
        """
        if exponent < 1:
            raise ValueError(f"Expected an exponent of at least 1, got {exponent}.")
        if not isinstance(source, O3Space):
            source = O3Space(source)
        if not isinstance(target_filter, (O3Space, type(None))):
            target_filter = O3Space(target_filter)

        self.source = source
        self.exponent = exponent
        self.target_filter = target_filter
        self.l_max = l_max
        self.layout = Layout.parse(layout)
        # Frozen now since the tensor products are built lazily.
        self.config = utils.config.snapshot(config)

    @property
    def hidden(self) -> tuple[O3Space, ...]:
        """Unfiltered representation of each intermediate power.

        Because the product of `l1` and `l2` can produce `l >= |l1 - l2|`,
        hidden (intermediate) features may very well contain high momenta
        that contribute to one of the lower-degree representations of the
        output filter.

        To exclude hidden representations based on a momentum threshold,
        set the `l_max` attribute. This parameter allows for a trade-off
        between expressivity vs. speed and memory.

        Powers past the last tensor product are empty.
        """
        layers = self.otimes_layers
        hidden = (self.source, *(otimes.target for otimes in layers))
        return hidden + (O3Space([]),) * (self.exponent - len(hidden))

    @property
    def target(self) -> tuple[O3Space, ...]:
        return tuple(layer.target for layer in self.filter_layers)

    def _final_target(self) -> O3Space:
        """Filter applied to the final, full-exponent output."""
        target_filter = self.target_filter
        if isinstance(target_filter, O3Space):
            return target_filter
        l_max = self.source.l_max * self.exponent
        if self.l_max is not None:
            l_max = min(l_max, self.l_max)
        return irrep_range(l_max, True)

    def _reachable_filter(self, power: int) -> O3Space:
        """Irreps at `power` that can still contribute to the final output.

        This method prunes:
        * high-degree blocks that cannot descend to target degrees,
        * low-degree blocks that cannot climb to target degrees,
        * blocks whose parity cannot match a target block.

        We grow the target set *backwards* by `source`, one product at a time,
        tracking both degree **and** parity, and keep the union over every
        remaining product count (a block may feed the output of any later
        power). This prunes, beyond the plain degree upper bound:

        * low-degree blocks that can never climb up to the target, and
        * blocks whose parity can never match a target block.

        The global `l_max` threshold caps the *hidden* blocks reached while
        climbing; the target blocks themselves are always kept.
        """
        target = self._final_target()
        source_irreps = {(ir.l, ir.p) for _, ir in self.source}
        # j = 0: blocks already in the target are output as-is at this power.
        reachable = {(ir.l, ir.p) for _, ir in target}
        frontier = set(reachable)
        for _ in range(self.exponent - power):
            # (l, p) * (s, ps) overlaps a frontier block (L, pL) iff
            # l in [|L - s|, L + s] and p * ps = pL  <=>  p = pL * ps.
            nxt = set()
            for ell, par in frontier:
                for s, ps in source_irreps:
                    p = par * ps
                    for l in range(abs(ell - s), ell + s + 1):
                        nxt.add((l, p))
            if self.l_max is not None:
                nxt = {(l, p) for l, p in nxt if l <= self.l_max}
            frontier = nxt
            reachable |= frontier
        return O3Space([(1, (l, p)) for l, p in sorted(reachable)])

    def get_target_filter(self, power: int) -> O3Space | None:
        """Return filter on irreducible blocks at given step.

        When a `target_filter` is set, the filter keeps exactly the irreps that
        can still reach the final output after the remaining tensor products,
        pruning both low-degree blocks that can never climb to the target and
        blocks of the wrong parity (see :meth:`_reachable_filter`).
        """
        if self.target_filter is not None:
            return self._reachable_filter(power)
        # No target filter: keep everything, optionally capped by `l_max`.
        if power == self.exponent:
            return self._final_target()
        if self.l_max is None:
            return None
        return irrep_range(self.l_max, True)

    @functools.cached_property
    def filter_layers(self) -> list[Filter]:
        """Return list of :class:`e3j.core.Filter` instances.

        Because intermediate powers may span representations outside of the
        `target_irreps` filter, each exponent order carries a `Filter` module
        responsible for filtering the hidden features.
        """
        layout = Layout.parse(self.layout)
        axis_lm = layout.axis_lm
        sources = self.hidden
        # last output, coincides with target_irreps if not None
        target = self.get_target_filter(self.exponent)
        return [Filter(src, target, axis_lm) for src in sources]

    @functools.cached_property
    def otimes_layers(self) -> list[TensorProduct]:
        """Return list of :class:`e3j.core.TensorProduct` instances.

        Stops at the first empty power: all later ones are empty too.
        """
        layers = []
        irrep_nu = self.source
        for nu in range(2, self.exponent + 1):
            # Filter output
            irreps_out = self.get_target_filter(nu)
            if TensorProduct.infer_target((irrep_nu, self.source), irreps_out).dim == 0:
                break
            # Accumulate TP layer
            otimes = TensorProduct(
                (irrep_nu, self.source),
                irreps_out,
                layout=self.layout,
                mode=MixingMode.MAP,
                config=self.config,
            )
            irrep_nu = otimes.target
            layers.append(otimes)

        return layers

    def __call__(self, x: jnp.ndarray) -> list[jnp.ndarray]:
        """Compute list of (filter-projected) equivariant powers [x, x2, ...]."""
        out = [x]
        for otimes in self.otimes_layers:
            x_nu = out[-1]
            x_nu = otimes(x_nu, x)
            out.append(x_nu)
        # Empty powers: filtering any input gives the right batch shape.
        out += [x] * (self.exponent - len(out))
        filters = self.filter_layers
        return [filter_out(x_nu) for x_nu, filter_out in zip(out, filters)]
