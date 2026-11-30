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

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import assert_allclose

from e3j.core.harmonics import Harmonics
from e3j.core.polynomials import Monomial, Polynomial


def _quadratic_polynomial(coords) -> Polynomial:
    exp = np.array([[2, 0, 0], [0, 1, 1]])
    return Polynomial(Monomial(exp, coords=coords), np.eye(2))


@pytest.mark.parametrize("coords", [np.eye(3), None], ids=["eye", "none"])
@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3), (0,), (2, 0)])
def test_polynomial_custom_jvp_rank(batch_shape, coords):
    """The custom JVP must support any number of batch axes, and `coords=None`."""
    p = _quadratic_polynomial(coords)
    size = int(np.prod(batch_shape)) * 3
    x = jnp.arange(size, dtype=jnp.float32).reshape((*batch_shape, 3)) / 10
    dx = jnp.arange(size, 2 * size, dtype=jnp.float32).reshape((*batch_shape, 3))

    for f in (p, p.diff):
        _, result = jax.jvp(f, (x,), (dx,))
        # Bypass the custom JVP to obtain the reference tangent.
        naive = functools.partial(Polynomial.__call__, f)
        _, expect = jax.jvp(naive, (x,), (dx,))
        assert_allclose(expect, result)


@pytest.mark.parametrize("batch_shape", [(), (2, 3), (0,)])
def test_polynomial_custom_jvp_second_order(batch_shape):
    """Nested AD through `Harmonics` must agree with the naive polynomial."""
    harmonics = Harmonics(2)
    size = int(np.prod(batch_shape)) * 3
    x = jnp.linspace(0.1, 0.9, size, dtype=jnp.float32).reshape((*batch_shape, 3))
    tangent = jnp.ones_like(x)

    def loss(z):
        return jnp.sum(harmonics(z).real ** 2)

    def naive_loss(z):
        return jnp.sum(Polynomial.__call__(harmonics.polynomial, z).real ** 2)

    assert jax.hessian(loss)(x).shape == (*batch_shape, 3, *batch_shape, 3)
    assert_allclose(jax.hessian(naive_loss)(x), jax.hessian(loss)(x))
    assert_allclose(
        jax.jacrev(jax.grad(naive_loss))(x),
        jax.jacrev(jax.grad(loss))(x),
    )
    assert_allclose(
        jax.jvp(jax.grad(naive_loss), (x,), (tangent,))[1],
        jax.jvp(jax.grad(loss), (x,), (tangent,))[1],
    )
