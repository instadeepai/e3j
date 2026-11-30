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

"""
Structured dtype arrays used to pack sparse COO coefficients.

While Numpy supports structured dtype such as:

    _Coef = np.dtype([
        ("val", "float32"), ("i", "int32"), ("j", "int32"), ("k", "int32")
    ])

JAX does not, so we have to reinterpret_cast the packed Numpy array as
an opaque `idx_t*` array to pass coefficients through the XLA-FFI call.
"""

from enum import Enum
from typing import Any, ClassVar, Self, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from e3j.utils import next_pow2


class ValDtype(Enum):
    """Scalar value dtypes supported by the e3j_ops binary."""

    F16 = "float16"
    F32 = "float32"
    F64 = "float64"

    # TODO: add support for BF16

    def __str__(self):
        return self.value


class IdxDtype(Enum):
    """Index dtypes supported by the e3j_ops binary."""

    I32 = "int32"
    U8 = "uint8"

    # TODO: reintroduce support for U16

    def __str__(self):
        return self.value


#: Value dtypes the fused CUDA kernels dispatch on, as numpy dtype names.
SUPPORTED_VAL_DTYPES = tuple(dtype.value for dtype in ValDtype)


def numpy_dtype(dtype: ValDtype | IdxDtype | str | np.dtype) -> np.dtype:
    """Numpy dtype of a string, a numpy dtype or an enum member.

    `np.dtype` rejects the enum members themselves, so unwrap their value.
    """
    return np.dtype(dtype.value if isinstance(dtype, Enum) else dtype)


def _dtype_name(dtype: ValDtype | IdxDtype | str | np.dtype) -> str:
    """Numpy dtype name of a string, a numpy dtype or an enum member."""
    return numpy_dtype(dtype).name


def resolve_val_dtype(input_dtype) -> str:
    """Return the value dtype the fused CUDA kernels should run in.

    Operations inherit the dtype of their operands: it drives both the operand
    casts and the coefficient packing, so the kernel reads coefficients at the
    stride the buffers were written at.

    Args:
        input_dtype: Promoted dtype of the operands, e.g. `jnp.result_type(x, y)`.

    Raises:
        TypeError: If `input_dtype` is not in `SUPPORTED_VAL_DTYPES`.
    """
    dtype = np.dtype(input_dtype).name
    if dtype not in SUPPORTED_VAL_DTYPES:
        raise TypeError(
            f"Fused CUDA ops support value dtypes {SUPPORTED_VAL_DTYPES}, "
            f"got {dtype!r}. Cast the operands."
        )
    return dtype


@struct.dataclass
class Coef:
    """Interface between a sparse COO format and a packed representation.

    While Numpy supports structured dtypes, JAX does not.
    This class allows to pass a packed representation of a COO array
    as an opaque `idx_dtype` array.

    Value and index dtypes are independent. A value smaller than one index slot
    (`float16` next to `int32` indices) just leaves the rest of that slot empty.

    Note:
        The base class assumes 3D coefficients for bilinear Clebsch-Gordan
        tensor products by default.
    """

    val: jnp.ndarray | np.ndarray
    idx: jnp.ndarray | np.ndarray

    val_dtype: ValDtype | str | np.dtype = "float32"
    idx_dtype: IdxDtype | str | np.dtype = "int32"

    rank: ClassVar[int] = 3
    index_names: ClassVar[list[str]] = ["i", "j", "k"]

    @property
    def dtype(self) -> np.dtype:
        val_t = ValDtype(_dtype_name(self.val_dtype)).value
        idx_t = IdxDtype(_dtype_name(self.idx_dtype)).value
        return self._numpy_dtype(val_t, idx_t)

    @classmethod
    def _numpy_dtype(cls, val_t: str | np.dtype, idx_t: str | np.dtype) -> np.dtype:
        """Structured dtype matching CUDA `alignas(next_pow2(...))` layout."""
        val_t, idx_t = np.dtype(val_t), np.dtype(idx_t)
        fields = [("val", val_t)] + [(name, idx_t) for name in cls.index_names]
        dt = np.dtype(fields, align=True)
        target = next_pow2(val_t.itemsize + cls.rank * idx_t.itemsize)
        if dt.itemsize < target:
            # numpy types `fields`/`names` as optional and literal-keyed.
            names = dt.names or ()
            fields = cast("dict[str, Any]", dt.fields or {})
            dt = np.dtype(
                {
                    "names": names,
                    "formats": [fields[n][0] for n in names],
                    "offsets": [fields[n][1] for n in names],
                    "itemsize": target,
                }
            )
        return dt

    def __post_init__(self):
        # Normalize and validate dtypes:
        # accepts numpy/JAX dtypes, strings, or enum members.
        val_t = ValDtype(_dtype_name(self.val_dtype)).value
        idx_t = IdxDtype(_dtype_name(self.idx_dtype)).value
        object.__setattr__(self, "val_dtype", val_t)
        object.__setattr__(self, "idx_dtype", idx_t)
        assert self.idx.shape[:-1] == self.val.shape
        assert self.idx.shape[-1] == self.rank

    def to_numpy(self) -> Self:
        return self.__class__(self.val.__array__(), self.idx.__array__())

    def pack_numpy(self) -> np.ndarray:
        # Zeroed allocation keeps the padding bytes deterministic.
        coef_np = np.zeros(self.val.shape[0], dtype=self.dtype)
        coef_np[:] = [(val, *idx) for val, idx in self]
        return coef_np

    def pack(self) -> np.ndarray:
        """Pack as an opaque `idx_dtype` numpy array, to be passed to kernels."""
        coef_np = self.pack_numpy()
        idx_t = np.dtype(IdxDtype(self.idx_dtype).value)
        numel, mod = divmod(self.dtype.itemsize, idx_t.itemsize)
        if mod != 0:
            raise TypeError(
                f"Cannot pack dtype pair: size of {idx_t} ({idx_t.itemsize}B) "
                f"does not divide size of structured dtype ({self.dtype.itemsize}B)."
            )
        # reinterpret_cast<idx_t*>(c)
        return coef_np.view(idx_t).reshape(-1, numel)

    def pack_jax(self) -> jnp.ndarray:
        return jnp.asarray(self.pack())

    def transpose(self, argnums: tuple[int, ...]) -> Self:
        """Transposed COO coefficients with sorted indices and values."""
        # Note: Lexsorting indices *might* reduce bank conflicts.
        val, idx = np.asarray(self.val), np.asarray(self.idx).T
        first = argnums[0]
        sigma = np.argsort(idx[first], kind="stable")
        val_sorted = val[sigma]
        idx_sorted = np.stack([idx[i][sigma] for i in argnums])
        return self.__class__(
            val_sorted, idx_sorted.T, val_dtype=self.val_dtype, idx_dtype=self.idx_dtype
        )

    @classmethod
    def unpack(
        cls,
        data: jax.Array | np.ndarray,
        val_dtype: ValDtype | str | np.dtype,
    ) -> Self:
        """Unpack a packed array into (val, idx) pair.

        Args:
            data: An array of type `idx_dtype` and shape (..., N) where
                `N = sizeof(coef) / sizeof(idx_dtype)`.
            val_dtype: Supported `ValDtype` argument or string of corresponding
                numpy dtype.
        """
        # Unpacking happens at trace time: `data` must be concrete.
        data = np.asarray(data)
        # Packed as idx_t vectors or as structured {'val', 'i', 'j', 'k'} dtype.
        idx_t = data.dtype["i"] if data.dtype.fields is not None else data.dtype
        val_t = (
            val_dtype if isinstance(val_dtype, np.dtype) else np.dtype(f"{val_dtype}")
        )
        coef_t = cls._numpy_dtype(np.dtype(val_t), np.dtype(idx_t))
        numel = coef_t.itemsize // idx_t.itemsize
        # Index slots `val` spans, rounded up: a narrower value still takes one.
        numval = -(-val_t.itemsize // idx_t.itemsize)
        # Reinterpret as idx_t vector for slicing
        data = data.view(dtype=idx_t).reshape(-1, numel)
        # Slice N slots, then keep their first value and drop the padding.
        val_as_idx = data[:, :numval]
        # Keep the width explicit: a `-1` width is ambiguous for an empty table.
        val_as_val = val_as_idx.view(dtype=val_t)
        val = val_as_val.reshape(-1, val_as_val.shape[-1])[:, 0]
        # Retrieve `cls.rank` index columns, skipping any trailing padding.
        idx = data[:, numval : numval + cls.rank]
        return cls(val, idx, val_dtype=val_t, idx_dtype=idx_t)

    def __iter__(self):
        """Yield `val, (i, j, k)` value/3D-index pairs."""
        return zip(self.val, self.idx)


@struct.dataclass
class Coef4D(Coef):
    """Interface between a 4D sparse COO format and a packed representation.

    See :class:`Coef` for more details.
    """

    rank: ClassVar[int] = 4
    index_names: ClassVar[list[str]] = ["i", "j", "k", "l"]
