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

from typing import Any, TypeAlias, cast

import e3nn_jax as e3nn

from e3j.spaces import O3Space

#: Everything the flax modules read as irreps: `e3nn` takes all of them but a
#: space. (`O3Space` itself takes a string, a space or an `e3nn.Irreps`, but not
#: a single `e3nn.Irrep` nor a `list[str]`, so the normalisation goes via e3nn.)
IrrepsLike: TypeAlias = str | O3Space | e3nn.Irrep | e3nn.Irreps | list[str]


def as_irreps(irreps: IrrepsLike) -> e3nn.Irreps:
    """`e3nn.Irreps` of a string, space, list of irreps, `Irrep` or `Irreps`."""
    if isinstance(irreps, O3Space):
        # e3nn does not know about spaces, but `str(space)` is e3nn syntax.
        return e3nn.Irreps(str(irreps))
    # e3nn types its sequence form as `List[Union[str, Irrep, ...]]`, which a
    # `list[str]` cannot satisfy: `list` is invariant.
    return e3nn.Irreps(cast("Any", irreps))


def irrep_range(l_max: int, pseudotensors: bool = False) -> O3Space:
    """Return direct sum of irreps with angular momentum l <= l_max."""
    irreps = [(1, (l, (-1) ** l)) for l in range(l_max + 1)]
    if pseudotensors:
        irreps += [(1, (l, -((-1) ** l))) for l in range(l_max + 1)]
    return O3Space(irreps)
