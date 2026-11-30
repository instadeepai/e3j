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

"""Fused kernels written in Pallas, for TPU and Mosaic GPU."""

import importlib.util

# The mosaic-TPU kernels target the Pallas ref API of jax >= 0.12, which is what
# the `pallas` extra pins. The base install is free to be older -- `jax >= 0.6.2`
# -- and `e3j.core` imports this package eagerly, so `import e3j` must not need
# the extra. The kernels therefore import on any jax and only check this flag
# when they are called: importing `e3j` works everywhere, selecting a mosaic-TPU
# strategy is what requires the extra.


def _has_hijax() -> bool:
    """Whether the installed jax ships `jax.experimental.hijax`."""
    try:
        return importlib.util.find_spec("jax.experimental.hijax") is not None
    except (ImportError, ValueError):  # blocked, or present but spec-less
        return False


_PALLAS_AVAILABLE = _has_hijax()

_PALLAS_MISSING = (
    "e3j.pallas_ops requires the `pallas` extra (jax >= 0.12) to run its "
    "mosaic-TPU kernels: they target the Pallas ref API from that release. "
    "Importing e3j does not need it; selecting a mosaic-TPU strategy does."
)


def require_pallas() -> None:
    """Raise unless the installed jax can run the mosaic-TPU kernels.

    Called by the mosaic-TPU entry points rather than at import time, so that a
    base install on an older jax can still import `e3j` and use every other
    strategy. The mosaic-GPU kernels do not use this: they gate on their own
    bindings, which `.mosaic_gpu` stubs out where they are missing.
    """
    if not _PALLAS_AVAILABLE:
        raise ImportError(_PALLAS_MISSING)
