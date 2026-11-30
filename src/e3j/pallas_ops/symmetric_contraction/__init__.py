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

"""Fused SymmetricContraction kernels written in Pallas."""

# The Mosaic GPU parameter classes are plain dataclasses, so they are real
# types on every jaxlib build; the kernels themselves are stubbed by
# `.mosaic_gpu` where its bindings are missing.
from e3j.pallas_ops.symmetric_contraction.mosaic_gpu import (
    PallasMosaicGPUSymmetricContractionConfig,
    PallasMosaicGPUSymmetricContractionParams,
    symmetric_contraction_pallas_mosaic_gpu,
)
from e3j.pallas_ops.symmetric_contraction.mosaic_tpu import (
    PallasMosaicTPUSymmetricContractionParams,
    symmetric_contraction_pallas_mosaic_tpu,
)

__all__ = [
    "PallasMosaicGPUSymmetricContractionConfig",
    "PallasMosaicGPUSymmetricContractionParams",
    "PallasMosaicTPUSymmetricContractionParams",
    "symmetric_contraction_pallas_mosaic_gpu",
    "symmetric_contraction_pallas_mosaic_tpu",
]
