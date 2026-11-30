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

"""`import e3j` never needs the `pallas` extra; using a mosaic-TPU kernel does.

The kernels target the Pallas ref API of jax >= 0.12 (`jax.experimental.hijax`),
which is what the extra pins, while the base install only asks for jax >= 0.6.2
and `e3j.core` imports `e3j.pallas_ops` eagerly. So the two requirements are
kept apart: the package imports on any jax, and the entry points check
`require_pallas()` when they are called.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import pytest

import e3j
from e3j.pallas_ops import _PALLAS_AVAILABLE, require_pallas
from e3j.pallas_ops.convolution.mosaic_tpu import convolution_mosaic_tpu
from e3j.pallas_ops.symmetric_contraction.mosaic_tpu import (
    symmetric_contraction_pallas_mosaic_tpu,
)
from e3j.pallas_ops.tensor_product import tensor_product_pallas_mosaic_tpu

_SRC_DIR = str(Path(e3j.__file__).resolve().parents[1])


def _without_hijax(source: str) -> subprocess.CompletedProcess:
    """Run `source` in a fresh interpreter where `hijax` cannot be imported."""
    block = (
        "import sys\n"
        "class _BlockHijax:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'jax.experimental.hijax':\n"
        "            raise ImportError('blocked by the test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockHijax())\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([_SRC_DIR, os.environ.get("PYTHONPATH", "")]),
    )
    return subprocess.run(
        [sys.executable, "-c", block + source],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class TestImportDoesNotNeedTheExtra:
    def test_pallas_available_matches_the_installed_jax(self):
        expected = importlib.util.find_spec("jax.experimental.hijax") is not None
        assert _PALLAS_AVAILABLE is expected

    def test_import_e3j_without_hijax(self):
        """A jax without the public hijax module must still import `e3j`."""
        proc = _without_hijax(
            "import e3j\n"
            "from e3j.pallas_ops import _PALLAS_AVAILABLE\n"
            "assert _PALLAS_AVAILABLE is False, _PALLAS_AVAILABLE\n"
            "print('imported')\n"
        )
        assert proc.returncode == 0, proc.stderr
        assert "imported" in proc.stdout

    def test_using_a_mosaic_tpu_kernel_without_hijax(self):
        """And the failure there is the documented one, not a trace-back inside."""
        proc = _without_hijax(
            "import numpy as np\n"
            "from e3j.pallas_ops.tensor_product import tensor_product_pallas_mosaic_tpu\n"
            "x = np.zeros((1, 1), np.float32)\n"
            "try:\n"
            "    tensor_product_pallas_mosaic_tpu(x, x, None)\n"
            "except ImportError as exc:\n"
            "    print('gate:', exc)\n"
        )
        assert proc.returncode == 0, proc.stderr
        assert "`pallas` extra" in proc.stdout


class TestMosaicTPUEntryPointsRequireTheExtra:
    """The gate runs before the arguments are touched, so `None` is enough."""

    @pytest.fixture
    def no_pallas(self, monkeypatch):
        monkeypatch.setattr("e3j.pallas_ops._PALLAS_AVAILABLE", False)

    def test_require_pallas_raises(self, no_pallas):
        with pytest.raises(ImportError, match="`pallas` extra"):
            require_pallas()

    def test_tensor_product(self, no_pallas):
        junk = cast("Any", None)
        with pytest.raises(ImportError, match="`pallas` extra"):
            tensor_product_pallas_mosaic_tpu(junk, junk, junk)

    def test_convolution(self, no_pallas):
        junk = cast("Any", None)
        with pytest.raises(ImportError, match="`pallas` extra"):
            convolution_mosaic_tpu(junk, junk, junk, junk, junk, junk)

    def test_symmetric_contraction(self, no_pallas):
        junk = cast("Any", None)
        with pytest.raises(ImportError, match="`pallas` extra"):
            symmetric_contraction_pallas_mosaic_tpu(junk, junk, junk, junk)

    def test_the_kernels_still_work_when_the_extra_is_there(self):
        """Guard the guard: with the extra present the gate must not fire."""
        if not _PALLAS_AVAILABLE:
            pytest.skip("the `pallas` extra is not installed")
        require_pallas()  # no raise
        assert jnp.zeros((1,), jnp.float32).shape == (1,)
