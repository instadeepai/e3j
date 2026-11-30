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

"""Numerical correctness tests for the Pallas Mosaic TPU tensor product."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as testing
import pytest
from jax.core import ShapedArray
from jax.experimental.topologies import get_topology_desc
from jax.sharding import Mesh

from e3j.core.tensor_product import TensorProduct
from e3j.pallas_ops.tensor_product.mosaic_tpu import tensor_product_pallas_mosaic_tpu
from e3j.pallas_ops.tensor_product.mosaic_tpu.params import (
    PallasMosaicTPUTensorProductParams,
    PallasMosaicTPUTensorProductParamsBwdConfig,
    PallasMosaicTPUTensorProductParamsFwdConfig,
)
from e3j.utils import config, options

pytestmark = pytest.mark.mosaic_tpu

RTOL = 1e-4
ATOL = 1e-4

BATCH_SIZES = [256, 1024, 4096]
CHANNELS = [32, 64, 128]

CASES = [
    ("0e + 1o", "0e + 1o", "0e + 1o + 2e"),
    ("2x0e + 1o + 2e", "0e + 2x1o + 2e", "0e + 1o + 2e"),
    ("0e + 1o + 2e + 3o", "0e + 1o + 2e", "0e + 1o + 2e + 3o"),
]
CASE_IDS = [f"{a}__{b}__{c}" for a, b, c in CASES]


def _grid_case(i: int, j: int):
    batch_size, channels = BATCH_SIZES[j], CHANNELS[(i + j) % len(CHANNELS)]
    return pytest.param(
        *CASES[i],
        batch_size,
        channels,
        marks=pytest.mark.slow if batch_size == BATCH_SIZES[-1] else (),
        id=f"{CASE_IDS[i]}-batch{batch_size}-channels{channels}",
    )


NON_SHARD_GRID = [
    _grid_case(i, j) for i in range(len(CASES)) for j in range(len(BATCH_SIZES))
]
DISPATCH_GRID = [_grid_case(1, 1)]


def parametrize_non_shard(func, grid=NON_SHARD_GRID):
    """Parametrize over `grid`."""
    return pytest.mark.parametrize(
        ("in1", "in2", "out", "batch_size", "channels"), grid
    )(func)


def parametrize_dispatch(func):
    """Parametrize over `DISPATCH_GRID`."""
    return parametrize_non_shard(func, DISPATCH_GRID)


def _jit_vjp(fn):
    """Jitted `(x, y, do) -> (dx, dy)` through `fn`."""
    return jax.jit(lambda x, y, do: jax.vjp(fn, x, y)[1](do))


@pytest.fixture(autouse=True)
def _require_tpu():
    """Skip (rather than error) when not running on a TPU backend."""
    if jax.default_backend() != "tpu":
        pytest.skip("pallas_mosaic_tpu tests require a TPU backend")


def _build_params(
    in1: str,
    in2: str,
    out: str | None,
    mode: options.MixingMode = options.MixingMode.OUTER,
):
    """Build TRAILING_CHANNELS kernel params from a validated `TensorProduct`."""
    tp = TensorProduct((in1, in2), out, sort=True)
    params = PallasMosaicTPUTensorProductParams(
        indices=np.asarray(tp.coef.indices),
        values=np.asarray(tp.coef.data),
        layout=options.Layout.TRAILING_CHANNELS,
        mode=mode,
        x_space=tp.source[0],
        y_space=tp.source[1],
        z_space=tp.target,
    )
    return params


def _reference_trailing_outer(x, y, params):
    """TRAILING_CHANNELS OUTER: o[b, oi, k] = Σ coef · x[b, xi, k] · y[b, yi]."""
    indices = jnp.asarray(params.indices)
    values = jnp.asarray(params.values, dtype=x.dtype)
    oi, xi, yi = indices[:, 0], indices[:, 1], indices[:, 2]
    contrib = (
        values[None, :, None] * x[:, xi, :] * y[:, yi, None]
    )  # (batch, nnz, channels)
    out = jnp.zeros((x.shape[0], params.z_space.dim, x.shape[2]), x.dtype)
    return out.at[:, oi, :].add(contrib)


def _reference_trailing_map(x, y, params):
    """TRAILING_CHANNELS MAP: o[b, oi, k] = Σ coef · x[b, xi, k] · y[b, yi, k]."""
    indices = jnp.asarray(params.indices)
    values = jnp.asarray(params.values, dtype=x.dtype)
    oi, xi, yi = indices[:, 0], indices[:, 1], indices[:, 2]
    contrib = (
        values[None, :, None] * x[:, xi, :] * y[:, yi, :]
    )  # (batch, nnz, channels)
    out = jnp.zeros((x.shape[0], params.z_space.dim, x.shape[2]), x.dtype)
    return out.at[:, oi, :].add(contrib)


def _inputs_trailing_outer(params, batch_size: int, channels: int, seed: int = 0):
    """TRAILING_CHANNELS OUTER inputs: x (batch, x_dim, channels), y (batch, y_dim)."""
    kx, ky = jax.random.split(jax.random.key(seed))
    x = jax.random.normal(kx, (batch_size, params.x_space.dim, channels))
    y = jax.random.normal(ky, (batch_size, params.y_space.dim))
    return x, y


def _inputs_trailing_map(params, batch_size: int, channels: int, seed: int = 0):
    """TRAILING_CHANNELS MAP inputs: x (batch, x_dim, channels), y (batch, y_dim, channels)."""
    kx, ky = jax.random.split(jax.random.key(seed))
    x = jax.random.normal(kx, (batch_size, params.x_space.dim, channels))
    y = jax.random.normal(ky, (batch_size, params.y_space.dim, channels))
    return x, y


@parametrize_non_shard
def test_forward_trailing_channel_outer_matches_reference(
    in1, in2, out, batch_size, channels
):
    """TRAILING_CHANNELS OUTER: inputs are (batch, dim, channels) and (batch, dim)."""
    params = _build_params(in1, in2, out)
    x, y = _inputs_trailing_outer(params, batch_size, channels)

    result = jax.jit(lambda x, y: tensor_product_pallas_mosaic_tpu(x, y, params))(x, y)
    expect = _reference_trailing_outer(x, y, params)

    assert result.shape == (batch_size, params.z_space.dim, channels)
    testing.assert_allclose(result, expect, rtol=RTOL, atol=ATOL)


@parametrize_non_shard
def test_backward_trailing_channel_outer_matches_reference(
    in1, in2, out, batch_size, channels
):
    """TRAILING_CHANNELS OUTER backward: dx (batch, x_dim, channels), dy (batch, y_dim)."""
    params = _build_params(in1, in2, out)
    x, y = _inputs_trailing_outer(params, batch_size, channels)

    do = jax.random.normal(
        jax.random.key(1), (batch_size, params.z_space.dim, channels), dtype=x.dtype
    )

    dx, dy = _jit_vjp(lambda x, y: tensor_product_pallas_mosaic_tpu(x, y, params))(
        x, y, do
    )

    # reference is jitted to avoid a compilation bug: (https://github.com/jax-ml/jax/issues/39025)
    _, vjp_ref = jax.vjp(
        jax.jit(lambda x, y: _reference_trailing_outer(x, y, params)), x, y
    )
    dx_ref, dy_ref = vjp_ref(do)

    assert dx.shape == (batch_size, params.x_space.dim, channels)
    assert dy.shape == (batch_size, params.y_space.dim)
    testing.assert_allclose(dx, dx_ref, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, dy_ref, rtol=RTOL, atol=ATOL)


@parametrize_non_shard
def test_forward_trailing_channel_map_matches_reference(
    in1, in2, out, batch_size, channels
):
    """TRAILING_CHANNELS MAP: inputs are (batch, dim, channels) and (batch, dim, channels)."""
    params = _build_params(in1, in2, out, options.MixingMode.MAP)
    x, y = _inputs_trailing_map(params, batch_size, channels)

    result = jax.jit(lambda x, y: tensor_product_pallas_mosaic_tpu(x, y, params))(x, y)
    expect = _reference_trailing_map(x, y, params)

    assert result.shape == (batch_size, params.z_space.dim, channels)
    testing.assert_allclose(result, expect, rtol=RTOL, atol=ATOL)


@parametrize_non_shard
def test_backward_trailing_channel_map_matches_reference(
    in1, in2, out, batch_size, channels
):
    """TRAILING_CHANNELS MAP backward: dx (batch, x_dim, channels), dy (batch, y_dim, channels)."""
    params = _build_params(in1, in2, out, options.MixingMode.MAP)
    x, y = _inputs_trailing_map(params, batch_size, channels)

    do = jax.random.normal(
        jax.random.key(1), (batch_size, params.z_space.dim, channels), dtype=x.dtype
    )

    dx, dy = _jit_vjp(lambda x, y: tensor_product_pallas_mosaic_tpu(x, y, params))(
        x, y, do
    )

    # reference is jitted to avoid a compilation bug: (https://github.com/jax-ml/jax/issues/39025)
    _, vjp_ref = jax.vjp(
        jax.jit(lambda x, y: _reference_trailing_map(x, y, params)), x, y
    )
    dx_ref, dy_ref = vjp_ref(do)

    assert dx.shape == (batch_size, params.x_space.dim, channels)
    assert dy.shape == (batch_size, params.y_space.dim, channels)
    testing.assert_allclose(dx, dx_ref, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, dy_ref, rtol=RTOL, atol=ATOL)


L3 = "0e + 1o + 2e + 3o"


@pytest.mark.parametrize(
    ("out", "mode", "batch_size", "channels"),
    [
        pytest.param(L3, options.MixingMode.OUTER, 4096, 16, id="packed-outer-c16"),
        pytest.param(
            "0e + 1o + 2e", options.MixingMode.MAP, 2304, 256, id="mace-sc-map-c256"
        ),
        pytest.param(L3, options.MixingMode.OUTER, 1024, 160, id="cmem-outer-c160"),
    ],
)
def test_backward_regressions(out, mode, batch_size, channels):
    """Shapes the backward once broke: the first two overflowed VMEM, the last
    reads padded operands XLA stages in v4 CMEM."""
    params = _build_params(L3, L3, out, mode)
    outer = mode == options.MixingMode.OUTER
    inputs = _inputs_trailing_outer if outer else _inputs_trailing_map
    reference = _reference_trailing_outer if outer else _reference_trailing_map
    x, y = inputs(params, batch_size, channels)
    do = jax.random.normal(
        jax.random.key(1), (batch_size, params.z_space.dim, channels), dtype=x.dtype
    )

    dx, dy = _jit_vjp(lambda x, y: tensor_product_pallas_mosaic_tpu(x, y, params))(
        x, y, do
    )

    _, vjp_ref = jax.vjp(jax.jit(lambda x, y: reference(x, y, params)), x, y)
    dx_ref, dy_ref = vjp_ref(do)
    testing.assert_allclose(dx, dx_ref, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, dy_ref, rtol=RTOL, atol=ATOL)


# 1001 is not a multiple of 8, so it is padded on every chip and must be trimmed.
@pytest.mark.parametrize("batch", [1000, 1001])
@pytest.mark.parametrize("mode", [options.MixingMode.OUTER, options.MixingMode.MAP])
def test_unaligned_batch_matches_reference(mode, batch):
    """A batch that is not a multiple of 8 once picked 4-row blocks, which
    libtpu >= 0.0.42 computes wrongly above 128 channels."""
    params = _build_params(L3, L3, L3, mode)
    outer = mode == options.MixingMode.OUTER
    inputs = _inputs_trailing_outer if outer else _inputs_trailing_map
    reference = _reference_trailing_outer if outer else _reference_trailing_map
    x, y = inputs(params, batch, 192)
    do = jax.random.normal(jax.random.key(1), (batch, params.z_space.dim, 192))

    fn = lambda x, y: tensor_product_pallas_mosaic_tpu(x, y, params)  # noqa: E731
    z = jax.jit(fn)(x, y)
    dx, dy = _jit_vjp(fn)(x, y, do)

    z_ref, vjp_ref = jax.vjp(jax.jit(lambda x, y: reference(x, y, params)), x, y)
    dx_ref, dy_ref = vjp_ref(do)
    testing.assert_allclose(z, z_ref, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dx, dx_ref, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, dy_ref, rtol=RTOL, atol=ATOL)


def test_config_rejects_blocks_under_8_rows():
    with pytest.raises(ValueError):
        PallasMosaicTPUTensorProductParamsFwdConfig(batch_block_size=4)
    with pytest.raises(ValueError):
        PallasMosaicTPUTensorProductParamsBwdConfig(batch_block_size=2)


def test_fwd_config_rejects_bwd_only_block_size():
    """A 64-row batch block is backward-only."""
    with pytest.raises(ValueError):
        PallasMosaicTPUTensorProductParamsFwdConfig(batch_block_size=64)
    assert PallasMosaicTPUTensorProductParamsBwdConfig(batch_block_size=64)


# --- TensorProduct class dispatch (MOSAIC_TPU config) ---
#
# These exercise the public `TensorProduct.__call__` path rather than calling
# `tensor_product_pallas_mosaic_tpu` directly: with `tensor_product` set to
# `MOSAIC_TPU` the class must route through `_mtpu_eval`. References are built
# from the same `tp` (via `tp._mtpu_params()`) so coefficients stay consistent.


def _mtpu_tp(in1: str, in2: str, out: str | None, mode: options.MixingMode):
    """Build a TRAILING_CHANNELS `TensorProduct` wired to the Mosaic TPU path."""
    tp = TensorProduct(
        (in1, in2),
        out,
        layout=options.Layout.TRAILING_CHANNELS,
        mode=mode,
        sort=True,
    )
    assert tp.config.tensor_product == options.TensorProduct.FUSED_MOSAIC_TPU, (
        "TensorProduct should dispatch to the Mosaic TPU kernel"
    )
    return tp


@parametrize_dispatch
def test_class_dispatch_trailing_outer_forward(in1, in2, out, batch_size, channels):
    """`TensorProduct(...)(x, y)` with MOSAIC_TPU matches the OUTER reference."""
    with config.use(tensor_product=options.TensorProduct.FUSED_MOSAIC_TPU):
        tp = _mtpu_tp(in1, in2, out, options.MixingMode.OUTER)
        params = tp._mtpu_params()
        x, y = _inputs_trailing_outer(params, batch_size, channels)
        result = jax.jit(tp)(x, y)

    expect = _reference_trailing_outer(x, y, params)
    assert result.shape == (batch_size, params.z_space.dim, channels)
    testing.assert_allclose(result, expect, rtol=RTOL, atol=ATOL)


@parametrize_dispatch
def test_class_dispatch_trailing_outer_backward(in1, in2, out, batch_size, channels):
    """Backward through `TensorProduct.__call__` matches the OUTER reference."""
    with config.use(tensor_product=options.TensorProduct.FUSED_MOSAIC_TPU):
        tp = _mtpu_tp(in1, in2, out, options.MixingMode.OUTER)
        params = tp._mtpu_params()
        x, y = _inputs_trailing_outer(params, batch_size, channels)
        do = jax.random.normal(
            jax.random.key(1), (batch_size, params.z_space.dim, channels), dtype=x.dtype
        )
        dx, dy = _jit_vjp(tp)(x, y, do)

    # reference is jitted to avoid a compilation bug: (https://github.com/jax-ml/jax/issues/39025)
    _, vjp_ref = jax.vjp(
        jax.jit(lambda x, y: _reference_trailing_outer(x, y, params)), x, y
    )
    dx_ref, dy_ref = vjp_ref(do)

    assert dx.shape == (batch_size, params.x_space.dim, channels)
    assert dy.shape == (batch_size, params.y_space.dim)
    testing.assert_allclose(dx, dx_ref, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, dy_ref, rtol=RTOL, atol=ATOL)


@parametrize_dispatch
def test_class_dispatch_trailing_map_forward(in1, in2, out, batch_size, channels):
    """`TensorProduct(...)(x, y)` with MOSAIC_TPU matches the MAP reference."""
    with config.use(tensor_product=options.TensorProduct.FUSED_MOSAIC_TPU):
        tp = _mtpu_tp(in1, in2, out, options.MixingMode.MAP)
        params = tp._mtpu_params()
        x, y = _inputs_trailing_map(params, batch_size, channels)
        result = jax.jit(tp)(x, y)

    expect = _reference_trailing_map(x, y, params)
    assert result.shape == (batch_size, params.z_space.dim, channels)
    testing.assert_allclose(result, expect, rtol=RTOL, atol=ATOL)


@parametrize_dispatch
def test_class_dispatch_trailing_map_backward(in1, in2, out, batch_size, channels):
    """Backward through `TensorProduct.__call__` matches the MAP reference."""
    with config.use(tensor_product=options.TensorProduct.FUSED_MOSAIC_TPU):
        tp = _mtpu_tp(in1, in2, out, options.MixingMode.MAP)
        params = tp._mtpu_params()
        x, y = _inputs_trailing_map(params, batch_size, channels)
        do = jax.random.normal(
            jax.random.key(1), (batch_size, params.z_space.dim, channels), dtype=x.dtype
        )
        dx, dy = _jit_vjp(tp)(x, y, do)

    # reference is jitted to avoid a compilation bug: (https://github.com/jax-ml/jax/issues/39025)
    _, vjp_ref = jax.vjp(
        jax.jit(lambda x, y: _reference_trailing_map(x, y, params)), x, y
    )
    dx_ref, dy_ref = vjp_ref(do)

    assert dx.shape == (batch_size, params.x_space.dim, channels)
    assert dy.shape == (batch_size, params.y_space.dim, channels)
    testing.assert_allclose(dx, dx_ref, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, dy_ref, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("in1", "in2", "out"), CASES, ids=CASE_IDS)
def test_vmap_matches_loop(in1, in2, out, batch: int = 128, channels: int = 128):
    """jax.vmap over the fused TP matches a per-item loop in both value and
    gradient Exercises the data-parallel custom_vmap
    rule (no mesh -> identity shard_map)."""
    v = 4
    kx, ky = jax.random.split(jax.random.key(0))

    params = _build_params(in1, in2, out)
    xs = jax.random.normal(kx, (v, batch, params.x_space.dim, channels))
    ys = jax.random.normal(ky, (v, batch, params.y_space.dim))

    def tp(x, y):
        return tensor_product_pallas_mosaic_tpu(x, y, params)

    out_vmap = jax.jit(jax.vmap(tp))(xs, ys)
    expected = jnp.stack([tp(xs[i], ys[i]) for i in range(v)])
    testing.assert_allclose(out_vmap, expected, rtol=RTOL, atol=ATOL)

    loss = lambda x, y: jnp.sum(jax.vmap(tp)(x, y))  # noqa: E731
    dx, dy = jax.jit(jax.grad(loss, argnums=(0, 1)))(xs, ys)
    grads = [
        jax.grad(lambda x, y: jnp.sum(tp(x, y)), argnums=(0, 1))(xs[i], ys[i])
        for i in range(v)
    ]
    exp_dx = jnp.stack([g[0] for g in grads])
    exp_dy = jnp.stack([g[1] for g in grads])
    testing.assert_allclose(dx, exp_dx, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, exp_dy, rtol=RTOL, atol=ATOL)


@pytest.mark.multi_devices
@pytest.mark.parametrize(("in1", "in2", "out"), CASES, ids=CASE_IDS)
def test_vmap_execute_multi_devices_channel_packing(
    in1, in2, out, batch: int = 128, channels: int = 32
):
    """Real sharded execution across `jax.devices()` matches a per-item loop.

    `channels=32` makes `k = 128 // channels == 4`, clearing both fwd's and bwd's
    `k >= 4` channel-packing gate (`channels=64` would give `k=2` and stay
    unpacked), so this exercises the packed lane layout through the
    data-parallel `custom_vmap` -> `shard_map` rule for real, rather than the
    device-free compile-only checks below.
    """
    v = jax.device_count()
    mesh = Mesh(np.asarray(jax.devices()), ("batch",))
    kx, ky = jax.random.split(jax.random.key(0))

    params = _build_params(in1, in2, out)
    xs = jax.random.normal(kx, (v, batch, params.x_space.dim, channels))
    ys = jax.random.normal(ky, (v, batch, params.y_space.dim))

    def tp(x, y):
        return tensor_product_pallas_mosaic_tpu(x, y, params)

    with jax.sharding.set_mesh(mesh):
        out_vmap = jax.jit(jax.vmap(tp))(xs, ys)
    expected = jnp.stack([tp(xs[i], ys[i]) for i in range(v)])
    testing.assert_allclose(out_vmap, expected, rtol=RTOL, atol=ATOL)

    loss = lambda x, y: jnp.sum(jax.vmap(tp)(x, y))  # noqa: E731
    with jax.sharding.set_mesh(mesh):
        dx, dy = jax.jit(jax.grad(loss, argnums=(0, 1)))(xs, ys)
    grads = [
        jax.grad(lambda x, y: jnp.sum(tp(x, y)), argnums=(0, 1))(xs[i], ys[i])
        for i in range(v)
    ]
    exp_dx = jnp.stack([g[0] for g in grads])
    exp_dy = jnp.stack([g[1] for g in grads])
    testing.assert_allclose(dx, exp_dx, rtol=RTOL, atol=ATOL)
    testing.assert_allclose(dy, exp_dy, rtol=RTOL, atol=ATOL)


def _num_partitions(compiled) -> int:
    match = re.search(r"num_partitions=(\d+)", compiled.as_text())
    assert match is not None, "num_partitions missing from compiled HLO"
    return int(match.group(1))


def _x_operand(batch, channels, dim_leading) -> str:
    if dim_leading:
        return r"f32\[\d+,%d,%d\]" % (batch, channels)  # (x_dim, batch, channels)
    return r"f32\[%d,\d+,%d\]" % (batch, channels)  # (batch, x_dim, channels)


def _assert_input_sharded(compiled, batch, channels, dim_leading=False) -> None:
    x_operand = _x_operand(batch, channels, dim_leading)
    pattern = (
        r'custom_call_target="tpu_custom_call", operand_layout_constraints=\{'
        + x_operand
    )
    hlo = compiled.as_text()
    assert re.search(pattern, hlo), (
        f"expected a sharded tpu_custom_call matching {pattern!r}\n\n{hlo}"
    )


def _assert_grad_sharded(compiled, batch, channels, dim_leading=False) -> None:
    dx = _x_operand(batch, channels, dim_leading)
    pattern = r"= \(" + dx + r'.+?custom_call_target="tpu_custom_call"'
    hlo = compiled.as_text()
    assert re.search(pattern, hlo), (
        f"expected a sharded backward tpu_custom_call matching {pattern!r}\n\n{hlo}"
    )


def _virtual_tpu_mesh(axis: str = "batch") -> Mesh:
    """Build a compile-only `v4-8` mesh, or skip if `libtpu` is absent."""
    try:
        topology = get_topology_desc("v4-8", "tpu")
    except Exception as exc:  # noqa: BLE001 - any failure means no usable topology
        pytest.skip(f"virtual TPU topology unavailable (needs libtpu): {exc!r}")
    return Mesh(np.asarray(topology.devices), (axis,))


def _packed_shard_dims(batch: int, channels: int) -> tuple[int, int]:
    """(batch, channels) as seen by the sharded `tpu_custom_call`, once the fwd/bwd
    `packing` gate folds `k = 128 // channels` batch rows into the lane axis
    (`_FwdTrailingChannelKernel._pack_x` / `_BwdTrailingChannelKernel._pack_rows`).
    Mirrors the gate so callers can assert on either the packed or unpacked shape."""
    k = 128 // channels if channels < 128 and 128 % channels == 0 else 1
    if k < 4:  # below the `k >= 4` gate: packing stays off
        return batch, channels
    return batch // k, channels * k


@pytest.mark.parametrize(
    "channels", [32, 128], ids=["channels32_packed", "channels128_unpacked"]
)
@pytest.mark.parametrize(("in1", "in2", "out"), CASES, ids=CASE_IDS)
def test_vmap_precompiles_device_free(in1, in2, out, channels, batch: int = 128):
    """The dp-vmap forward and backward lower and compile against a virtual
    multi-device topology (no live TPU), sharding the merged batch axis across
    the whole mesh. The compiled HLO is checked to run the Mosaic forward and
    backward kernels on the per-shard batch size, including the packed lane
    layout when `channels=32` clears the channel-packing gate."""
    mesh = _virtual_tpu_mesh()
    v = mesh.size
    params = _build_params(in1, in2, out)
    x_dim, y_dim = params.x_space.dim, params.y_space.dim
    xa = ShapedArray((v, batch, x_dim, channels), jnp.float32)
    ya = ShapedArray((v, batch, y_dim), jnp.float32)

    def tp(x, y):
        return tensor_product_pallas_mosaic_tpu(x, y, params)

    with jax.sharding.set_mesh(mesh):
        fwd = jax.jit(jax.vmap(tp)).lower(xa, ya).compile()
        grad = (
            jax.jit(jax.grad(lambda x, y: jnp.sum(jax.vmap(tp)(x, y)), argnums=(0, 1)))
            .lower(xa, ya)
            .compile()
        )

    assert _num_partitions(fwd) == v
    assert _num_partitions(grad) == v
    shard_batch, shard_channels = _packed_shard_dims(batch, channels)
    # mirrors the OUTER kernels' dim-leading gate
    dim_leading = x_dim % 8 != 0 and channels % 128 == 0
    _assert_input_sharded(fwd, shard_batch, shard_channels, dim_leading)
    _assert_grad_sharded(grad, shard_batch, shard_channels, dim_leading)


def test_vmap_multidevice_indivisible_batch_raises(channels: int = 128):
    in1, in2, out = CASES[0]
    mesh = _virtual_tpu_mesh()
    params = _build_params(in1, in2, out)
    x_dim, y_dim = params.x_space.dim, params.y_space.dim
    # V=1, batch=1 -> merged leading axis of 1, not divisible by the >=2-way mesh.
    xa = ShapedArray((1, 1, x_dim, channels), jnp.float32)
    ya = ShapedArray((1, 1, y_dim), jnp.float32)

    def tp(x, y):
        return tensor_product_pallas_mosaic_tpu(x, y, params)

    with jax.sharding.set_mesh(mesh):
        with pytest.raises(AssertionError, match="not divisible"):
            jax.jit(jax.vmap(tp)).lower(xa, ya)
