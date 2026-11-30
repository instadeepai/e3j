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

from dataclasses import dataclass, field

import numpy as np
from jax import Array

from e3j.spaces import O3Space, O3SpaceLike
from e3j.utils.config import config
from e3j.utils.options import Layout


@dataclass
class ScalarMixing:
    r"""Rescale equivariant features by as many scalars.

    Computes output features $x'$ lying in the same space as input features $x$,

    .. math::

        x'_{nlm} = s_{nl} \cdot x_{nlm},

    where $s$ denotes an array of `num_irreps` scalars, $x$ an array of `num_irreps`
    irreducible features and $n,l,m$ denote channel, degree and spin respectively.

    .. note::

        This is the same operation as `scalars * irreps_array` in
        `e3nn <https://e3nn-jax.readthedocs.io/en/latest/#>`_.
        As a bilinear coupling, it is a particular case of an
        equivariant tensor product with diagonal coefficients.

    Args:
        source: The input space for the equivariant features $x$.
        layout: The channel axis :class:`~e3j.utils.options.Layout`,
            equal to `config().layout` by default.
    """

    source: O3Space
    layout: Layout = field(default_factory=lambda: config().layout)

    # Spelled out rather than generated, so the fields keep their narrow types
    # while the constructor also takes an irreps string or a layout name.
    def __init__(self, source: O3SpaceLike, layout: Layout | str | None = None) -> None:
        self.source = O3Space(source)
        self.layout = config().layout if layout is None else Layout.parse(layout)

    @property
    def num_irreps(self) -> int:
        return sum(m for m, ir in self.source)

    @property
    def mix_indices(self) -> np.ndarray:
        """Return index map from equivariant coordinates to scalars."""
        repeats = []
        for mul, ir in self.source:
            repeats.extend([ir.dim] * mul)
        return np.repeat(np.arange(self.num_irreps), repeats)

    def __call__(self, scalars: Array, features: Array) -> Array:
        """Mix scalars with equivariant features."""
        layout = Layout.parse(self.layout)
        scalar_shape: tuple[int, ...] = ()

        if layout == Layout.TRAILING_CHANNELS:
            axis_k = -1
            scalar_shape = (self.num_irreps, features.shape[axis_k])

        elif layout == Layout.LEADING_CHANNELS:
            axis_k = -2
            scalar_shape = (features.shape[axis_k], self.num_irreps)

        elif layout == Layout.E3NN:
            scalar_shape = (self.num_irreps,)

        if scalars.shape[1:] != scalar_shape:
            scalars = scalars.reshape((-1, *scalar_shape))

        mix_idx = self.mix_indices
        if layout == Layout.LEADING_CHANNELS:
            return scalars[..., mix_idx] * features
        return scalars[:, mix_idx] * features
