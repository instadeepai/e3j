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

import jax
import jax.numpy as jnp
import pytest

from e3j.utils.safe import safe_abs, safe_norm


@pytest.mark.parametrize("eps", [0.0, 1e-4, 1e-2])
def test_safe_abs_forwards_eps(eps):
    out = safe_abs(jnp.array(0.0), eps=eps)
    expected = jnp.sqrt(jnp.array(eps))
    assert float(jnp.abs(out - expected)) < 1e-6


@pytest.mark.parametrize("order", [1, 2, 3])
def test_safe_norm_static_order_and_eps(order):
    x = jnp.array([[3.0, -4.0, 0.0], [1.0, 2.0, -2.0]])
    out = safe_norm(x, order=order, eps=0.0, axis=-1)
    expected = jnp.linalg.norm(x, ord=order, axis=-1)
    assert float(jnp.max(jnp.abs(out - expected))) < 1e-5

    # Also verify under outer jax.jit and jax.grad with positive eps at zero.
    grad_fn = jax.jit(
        jax.grad(lambda v: jnp.sum(safe_norm(v, order=order, eps=1e-6, axis=-1)))
    )
    g = grad_fn(jnp.zeros((2, 3)))
    assert bool(jnp.all(jnp.isfinite(g)))
