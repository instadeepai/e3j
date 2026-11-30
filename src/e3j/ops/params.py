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

"""Kernel parameters, importable without the compiled `e3j_ops` extension.

`e3j.ops.tensor_product` imports `e3j_ops` at module scope, so everything it
defines is unavailable -- and untyped -- on a CPU-only build. The parameter
dataclasses live here instead, so that callers and the `e3j.ops` fallback share
one definition.
"""

from dataclasses import dataclass

from e3j.utils.options import Layout, MixingMode


@dataclass
class CUDATensorProductParams:
    """Parameters of one `e3j.ops.tensor_product` launch.

    Attributes:
        num_out: Output dimension of the contraction.
        mode: Mixing mode of the tensor product.
        layout: Memory layout of the operands and of the output.
    """

    num_out: int
    mode: str | MixingMode = MixingMode.OUTER
    layout: str | Layout = Layout.LEADING_CHANNELS
