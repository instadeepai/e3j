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

import importlib.util
import os
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml

from e3j.utils._yaml_config import YamlConfig
from e3j.utils.options import (
    Aggregation,
    Convolution,
    Layout,
    SymmetricContraction,
    TensorProduct,
)

E3J_CONFIG = Path(os.environ.get("E3J_CONFIG") or "e3j.yaml")

# Check if `e3j_ops` is installed for our CUDA binaries
_E3J_OPS_AVAILABLE = importlib.util.find_spec("e3j_ops") is not None

# Check if `jax[tpu]` is installed, without initializing JAX backends.
_TPU_AVAILABLE = importlib.util.find_spec("libtpu") is not None


@dataclass(frozen=True)
class Config(YamlConfig):
    """Global configuration for e3j.

    Controls evaluation strategy, aggregation method, array layout, and
    debug verbosity. Values can be set programmatically or loaded from a
    YAML file (see ``E3J_CONFIG`` environment variable).

    While :class:`Config` objects are frozen dataclasses with additional
    I/O and serialization support, the global mutable state is of type
    :class:`config` (lower case).

    Attributes:
        layout: Default array layout for equivariant features.
            See :class:`~e3j.utils.options.Layout`.
        tensor_product: Evaluation strategy for tensor products.
            See :class:`~e3j.utils.options.TensorProduct`.
        symmetric_contraction: Implementation strategy for the symmetric
            contraction. See :class:`~e3j.utils.options.SymmetricContraction`.
        aggregation: Aggregation method for sparse reduction steps.
            Only used if `tensor_product` option is "UNFUSED".
            See :class:`~e3j.utils.options.Aggregation`.
        convolution: Evaluation strategy for convolution.
            See :class:`~e3j.utils.options.Convolution`.
        debug_level: Verbosity level (0 = silent).

    Example::

        >>> cfg: Config = config.state()
    """

    layout: Layout = Layout.TRAILING_CHANNELS
    tensor_product: TensorProduct = TensorProduct.UNFUSED
    symmetric_contraction: SymmetricContraction = SymmetricContraction.UNFUSED
    aggregation: Aggregation = Aggregation.SCATTER
    convolution: Convolution = Convolution.UNFUSED
    debug_level: int = 0

    # Spelled out rather than generated: the fields hold the enum members,
    # while `__init__` also takes their string names (see `_cast`). A generated
    # `__init__` would inherit the enum-only field annotations.
    def __init__(
        self,
        layout: Layout | str = Layout.TRAILING_CHANNELS,
        tensor_product: TensorProduct | str = TensorProduct.UNFUSED,
        symmetric_contraction: SymmetricContraction
        | str = SymmetricContraction.UNFUSED,
        aggregation: Aggregation | str = Aggregation.SCATTER,
        convolution: Convolution | str = Convolution.UNFUSED,
        debug_level: int | str = 0,
    ):
        object.__setattr__(self, "layout", _cast("layout", layout))
        object.__setattr__(
            self, "tensor_product", _cast("tensor_product", tensor_product)
        )
        object.__setattr__(
            self,
            "symmetric_contraction",
            _cast("symmetric_contraction", symmetric_contraction),
        )
        object.__setattr__(self, "aggregation", _cast("aggregation", aggregation))
        object.__setattr__(self, "convolution", _cast("convolution", convolution))
        object.__setattr__(self, "debug_level", _cast("debug_level", debug_level))


def _cast(key: str, value):
    """Cast ``value`` to the type of field ``key``, e.g. a string to an enum."""
    key_t = Config.fields()[key]
    return value if isinstance(value, key_t) else key_t(value)


# ------ Platform-dependent defaults ------

_CUDA_CONFIG = Config(
    tensor_product=TensorProduct.FUSED_CUDA,
    convolution=Convolution.FUSED_CUDA,
)

_TPU_CONFIG = Config(
    tensor_product=TensorProduct.FUSED_MOSAIC_TPU,
    convolution=Convolution.FUSED_MOSAIC_TPU,
)


# ------ Context manager -------------------


class config(Config):
    """Singleton config class for e3j.

    This class manages a global :class:`Config` instance.
    The global configuration can be read with `e3j.config()`
    and overriden permanently with `e3j.config(**kwargs)`.

    To override with context manager scope, use:

    .. code:: python

        # context manager:
        with e3j.use(**kwargs):
            ...
    """

    # Holds the singleton *instance*, not the class.
    _state: "config | None" = None

    __hash__ = None  # mutable

    _path = E3J_CONFIG if E3J_CONFIG.exists() else None

    def __new__(cls, **kwargs):
        """Get/set the global configuration object."""
        # Initialize global singleton: config() -> config
        if cls._state is None:
            # Set singleton config object from default Config dataclass
            default_config = cls._default_backend_config()
            _state = super().__new__(cls)
            for key in cls.fields():
                setattr(_state, key, getattr(default_config, key))
            cls._state = _state
        # Getter: config(key) -> value
        if not len(kwargs):
            return cls._state
        # Setter: config(key=value)
        for key, value in kwargs.items():
            setattr(cls._state, key, value)
        return cls._state

    def __init__(self, **kwargs):
        # Global state is created and seeded in __new__; nothing to do here.
        pass

    @classmethod
    def _default_backend_config(cls) -> Config:
        """Backend-specific default configuration.

        Detects available JAX backends from the package environment
        using `importlib`, to avoid initializing JAX backends, assuming
        the install is consistent.

        The backend detection logic can be overriden by the `$E3J_BACKEND`
        environment variable.
        """
        # Bypass backend detection with JAX_PLATFORMS='cpu' or $E3J_BACKEND
        backend = os.environ.get("E3J_BACKEND")
        if not backend:
            jax_platforms = os.environ.get("JAX_PLATFORMS") or ""
            if jax_platforms[:3] == "cpu":
                backend = "cpu"
            elif _E3J_OPS_AVAILABLE:
                backend = "gpu"
            elif _TPU_AVAILABLE:
                backend = "tpu"

        if backend == "gpu" and _E3J_OPS_AVAILABLE:
            return _CUDA_CONFIG
        if backend == "tpu" and _TPU_AVAILABLE:
            return _TPU_CONFIG
        return Config()

    @classmethod
    def fields(cls):
        return Config.__annotations__

    # `Config` is a frozen dataclass, so its `__setattr__` is final; this
    # subclass deliberately overrides it to validate keys and cast values.
    def __setattr__(self, key, value):  # pyrefly: ignore[bad-override]
        fields = self.fields()
        if not key in fields:
            raise ValueError(
                f"{key} is not an e3j configuration field. Valid keys are:\n"
                f"{list(fields.keys())}"
            )
        object.__setattr__(self, key, _cast(key, value))

    @classmethod
    @contextmanager
    def use(cls, **kwargs):
        """Override configuration within context scope."""
        _state = cls()
        old = {key: getattr(_state, key) for key in cls.fields()}
        try:
            cls(**kwargs)
            yield cls.state()
        finally:
            cls(**old)

    @classmethod
    def state(cls) -> Config:
        """Return a frozen copy of current state."""
        _state = cls()
        fields = {key: getattr(_state, key) for key in cls.fields()}
        return Config(**fields)

    @classmethod
    def snapshot(cls, config: Config | None = None) -> Config:
        """`config`, or a frozen copy of the global state if None or global."""
        if config is None or isinstance(config, cls):
            return cls.state()
        return config


# ==== Read configuration from file ====

if E3J_CONFIG.exists():
    config.from_yaml(E3J_CONFIG)
