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

from __future__ import annotations

import functools
from typing import Iterable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from e3j.utils.custom_jvp import CustomJVP

# Static polynomial data (exponents, coefficients, coordinate matrices) is held
# as concrete numpy arrays and manipulated with `np` (numpy) at build time;
# only point-cloud evaluation (fwd/bwd) runs on `jnp` and yields `jax.Array`s.
Array = jax.Array | np.ndarray


def block_diagonal(a: Array, b: Array) -> Array:
    """
    Block diagonal matrix stacking blocks a and b.
    """
    # offdiag blocks
    za = np.zeros((a.shape[0], b.shape[1]))
    zb = np.zeros((b.shape[0], a.shape[1]))
    # fill rows with zeros
    row_a = np.concatenate((a, za), axis=-1)
    row_b = np.concatenate((zb, b), axis=-1)
    # concat rows
    return np.concatenate((row_a, row_b), axis=0)


def block_diag(*blocks: Array) -> Array:
    """
    Block diagonal matrix arbitrary number of blocks
    """
    rows = []
    for i, block in enumerate(blocks):
        ncols_l = sum(b.shape[1] for b in blocks[:i])
        ncols_r = sum(b.shape[1] for b in blocks[i + 1 :])
        nrows = block.shape[0]
        zl, zr = (
            np.zeros((nrows, ncols), dtype=block.dtype) for ncols in (ncols_l, ncols_r)
        )
        row_i = np.concatenate((zl, block, zr), axis=1)
        rows.append(row_i)
    return np.concatenate(rows, axis=0)


class Monomial:
    """
    Batched monomials w.r.t. an optional coordinate basis.

    Given an array `m = m[:n,:d]` of exponents, `M = Monomial(m)` will
    efficiently evaluate n monomials on a d-dimensional point cloud `x`::

        M(x)[:, i] = x[:, 0] ** m[i,0] * ... * x[:, d-1] ** m[i, d-1]

    Optionally, a (possibly complex) coordinate matrix can be used in place
    of the canonical degree-1 generators.

    Note
    ----
    The `Monomial` class is intended to store the collection of monomials
    that need to be evaluated by downstream `Polynomial` instances, i.e.
    before aggregation with a coefficient matrix.

    Keeping these classes distinct (although monomials are one-term polynomials)
    is useful for having distinct product/power implementations.
    """

    def __init__(self, exp: Array, coords: Array | str | None = None):
        """
        Create monomials from exponents array and optional coordinate matrix.

        Parameters
        ----------
            exp (`np.ndarray`):
                exponents array of shape `[n, d]`
            coords (`np.ndarray | None`):
                an optional `[d, d]` matrix of coordinate functions.
        """
        self.exp = exp
        self.coords = coords

    @functools.partial(jax.profiler.annotate_function, name="monomial")
    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Evaluate monomials on a point cloud.

        Parameters
        ----------
            x (`jax.Array`):
                a point cloud of shape `[b, d]`
        Returns
        -------
            mx (`jax.Array`):
                evaluated monomials of shape `[b, n]`
        """
        # evaluate coordinates = generating order-1 monomials
        x = self.eval_coords(x)
        # exponentiate coordinates
        return self.exponentiate_and_multiply(x)

    def eval_coords(self, r: jax.Array) -> jax.Array:
        coords = self.coords
        if isinstance(coords, str):
            if coords != "harmonic":
                raise ValueError(f"Unknown coordinate basis: {coords!r}")
            x, y, z = r[..., 0], r[..., 1], r[..., 2]
            return jnp.stack([x + 1j * y, x - 1j * y, z], axis=-1)
        if coords is None or r is None:
            # Canonical basis: the monomials are already in `r`'s coordinates.
            return r
        return r @ coords

    @jax.profiler.annotate_function
    def exponentiate_and_multiply(self, x: jax.Array) -> jax.Array:
        # expand monomial dimension
        x = jnp.expand_dims(x, -2)
        # exponentiate coordinates
        xm = x**self.exp
        # fold monomials coordinate-wise
        return jnp.prod(xm, axis=-1)

    @classmethod
    def concat(cls, ms: tuple[Monomial, ...]) -> Monomial:
        if not len(ms):
            raise ValueError("Cannot concatenate empty monomial sequence.")
        if any(m.coords is not ms[0].coords for m in ms):
            raise NotImplementedError(
                "Cannot concatenate monomials with different coordinates."
            )
        exp = np.concatenate(tuple(m.exp for m in ms), axis=0)
        return Monomial(exp, ms[0].coords)

    def __or__(self, other: Monomial) -> Monomial:
        """Concatenate two monomial batches."""
        if self.coords is other.coords:
            exp = np.concatenate((self.exp, other.exp), axis=0)
            return Monomial(exp, self.coords)
        raise NotImplementedError("`a.coords` is not `b.coords`")

    def __add__(self, other: Monomial) -> Polynomial:
        """Return a polynomial made of two monomials."""
        if self.coords is other.coords:
            return Polynomial(self | other)
        raise NotImplementedError("`a.coords` is not `b.coords`")

    def __mul__(self, other: Monomial) -> Monomial:
        """Multiply two monomial batches."""
        if self.coords is other.coords:
            if self.exp.shape[0] is other.exp.shape[0]:
                return Monomial(self.exp + other.exp, self.coords)
            else:
                raise NotImplementedError("shapes of `a.exp` and `b.exp` don't match")
        raise NotImplementedError("`a.coords` is not `b.coords`")

    def __pow__(self, k: int) -> Monomial:
        """Integer power of monomials."""
        return Monomial(self.exp * k, self.coords)

    def __repr__(self) -> str:
        out = "Monomial:\n"
        exp = "- exp: " + repr(self.exp).replace("\n", "\n" + " " * 7)
        coords = "- coords: " + repr(self.coords).replace("\n", "\n" + " " * 10)
        return out + exp + "\n" + coords

    def C(self) -> MonomialC:  # noqa: N802
        return MonomialC(self.exp, self.coords)


class Polynomial:
    """
    Batched polynomials, aggregating monomials with a coefficient matrix.

    Given a d-variate `Monomial` instance `M` and a `(k, n)` coefficient matrix `C`,
    evaluating `P = Polynomial(M, C)` on a `(b, d)` point cloud `x` yields
    `batch_size * k` scalars given by::

        P(x)[s, i] = sum(C[i, j] * M(x)[s, j] for j in range(n))

    """

    def __init__(
        self,
        monomials: Monomial,
        coef: Array | None = None,
        shape: tuple | None = None,
    ):
        """
        Create polynomials from array of monomials and coefficient matrix.

        Parameters
        ----------
        monomials : `Monomial`
            an array of `n` monomials
        coef : `np.ndarray | None`
            an optional `(k, n)` matrix of coefficients, defaults to ones.
        shape : `tuple | None`
            an optional leading shape, mostly useful to arrange outputs of
            polynomial differentials. Defaults to `(k,)`.
        """
        self.monomials = monomials
        if coef is None:
            coef = np.ones((1, monomials.exp.shape[0]))
        if coef.ndim > 2:
            shape = coef.shape[:-1]
            coef = coef.reshape((-1, coef.shape[-1]))
        self.coef = coef
        self.coef_t = coef.transpose((-1, -2))
        if shape is None:
            shape = tuple(coef.shape[:-1])
        self.shape = shape

    @classmethod
    def concat(cls, ps: Iterable[Polynomial | Monomial], axis: int = -1) -> Polynomial:
        """
        Concatenate polynomial instances.
        """
        polys = tuple(p if isinstance(p, Polynomial) else Polynomial(p) for p in ps)
        if not len(polys):
            raise ValueError("Cannot concatenate empty polynomial sequence.")
        # stack monomials if necessary
        if any(p.monomials is not polys[0].monomials for p in polys[1:]):
            monomials = Monomial.concat(tuple(p.monomials for p in polys))
        else:
            monomials = polys[0].monomials
        # block diagonal coefficients
        coef = block_diag(*(p.coef for p in polys))
        return Polynomial(monomials, coef)

    @classmethod
    def stack(cls, ps: Iterable[Polynomial], axis: int = -1) -> Polynomial:
        """
        Stack polynomials along a given axis.
        """
        ps = tuple(ps)
        shapes = [p.shape for p in ps]
        if not len(ps):
            raise ValueError("Cannot stack empty polynomial sequence.")
        if any(sh != shapes[0] for sh in shapes[1:]):
            raise ValueError(f"Cannot stack inconsistent shapes {shapes}")
        shape1 = shapes[0]
        shape = (*shape1[:axis], len(ps), *shape1[axis:])
        cat_ps = cls.concat(ps, axis=0)
        coef = cat_ps.coef.reshape((len(ps), *shape1, -1))
        if axis < 0:
            axis = axis + 1 + len(shape1)
        if axis != 0:
            t = (*range(1, axis + 1), 0, *range(axis + 1, len(shape1) + 2))
            coef = np.transpose(coef, t)
        return Polynomial(cat_ps.monomials, coef, shape)

    def coalesce(self, sort=False) -> Polynomial:
        """
        Aggregate coefficients on equal monomials.
        """
        # sort monomials
        m = self.monomials
        exp, inv = np.unique(m.exp, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        monomials = Monomial(exp, m.coords)
        # aggregate coefficients
        m, n = exp.shape[0], self.exp.shape[0]
        agg = np.zeros((n, m), dtype=self.coef.dtype)
        agg[np.arange(n), inv] = 1
        coef = self.coef @ agg
        return Polynomial(monomials, coef, self.shape)

    @functools.cached_property
    def diff(self) -> Polynomial:
        """
        Differential of polynomials.
        """
        m, c = self.exp.T, self.coef
        diffs = []
        # Loop over input dimensions
        for i in range(m.shape[0]):
            mi = m[i : i + 1]
            mask_i = mi[0] > 0
            # d(xi^mi) / dxi = mi . xi^(mi - 1)
            dmi = np.concatenate((m[:i], (mi - 1), m[i + 1 :])).T
            dmi = np.where(mask_i[:, None], dmi, 0)
            dci = mi[0] * c
            Mi = Monomial(dmi, self.coords)
            dPi = Polynomial(Mi, dci, self.shape)
            diffs.append(dPi)
        # Stack the dP / dxi derivatives
        return Polynomial.stack(diffs, axis=-1).coalesce()

    @property
    def exp(self) -> Array:
        return self.monomials.exp

    @property
    def coords(self) -> Array | str | None:
        return self.monomials.coords

    def __or__(self, other: Polynomial | Monomial) -> Polynomial:
        """Stack two batches of polynomials."""
        if isinstance(other, Monomial):
            return self | Polynomial(other)
        if self.monomials is other.monomials:
            coef = np.stack((self.coef, other.coef), axis=0)
            return Polynomial(self.monomials, coef)
        # stack monomials
        monomials = self.monomials | other.monomials
        # block diagonal coefficients
        coef = block_diagonal(self.coef, other.coef)
        return Polynomial(monomials, coef)

    def __add__(self, other: Polynomial) -> Polynomial:
        """Add two batches of polynomials."""
        if self.monomials is other.monomials:
            return Polynomial(self.monomials, self.coef + other.coef)
        monomials = self.monomials | other.monomials
        coef = np.concatenate((self.coef, other.coef), axis=-1)
        return Polynomial(monomials, coef)

    def __sub__(self, other: Polynomial) -> Polynomial:
        """Substract two batches of polynomials."""
        if self.monomials is other.monomials:
            return Polynomial(self.monomials, self.coef - other.coef)
        monomials = self.monomials | other.monomials
        coef = np.concatenate((self.coef, -other.coef), axis=-1)
        return Polynomial(monomials, coef)

    def __mul__(self, other: Polynomial) -> Polynomial:
        """Multiply two polynomials."""
        raise NotImplementedError("unimplemented polynomial product")

    def __rmul__(self, other: float | complex | jax.Array) -> Polynomial:
        """Rescale polynomials"""
        return Polynomial(self.monomials, other * self.coef)

    def aggregate(self, mx: jax.Array) -> jax.Array:
        return mx @ self.coef_t

    @CustomJVP
    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Evaluate polynomials on a point cloud.

        Parameters
        ----------
            x (`jax.Array`):
                a point cloud of shape `[..., d]`
        Returns
        -------
            px (`jax.Array`):
                evaluated polynomials, of shape `[..., k]`
                where `k = p.coef.shape[0]`.
        """
        bshape = x.shape[:-1]
        mx = self.monomials(x)
        px = self.aggregate(mx)
        if len(self.shape) > 1:
            px = px.reshape((*bshape, *self.shape))
        return px

    def _custom_jvp(
        self,
        primals: tuple[jax.Array],
        tangents: tuple[jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        """Custom Jacobian-Vector product: forward-mode A.D."""
        x, dx = primals[0], tangents[0]
        Px = self(x)
        dPx = self.diff(x)
        # broadcast dx with dPx: (*bshape, *shape, 3, 1)
        # - bshape : leading batch dimensions, common to dPx and dx
        # - shape : additional dimensions for e.g. gradient coordinates
        # - 1 : dummy dimension for 3x3 @ 3x1 batch_matmul
        coords = self.coords
        if isinstance(coords, str):
            raise ValueError("Polynomial tangent needs a coordinate matrix.")
        u = dx if coords is None else dx @ coords
        b = x.ndim - 1
        axes = (*range(b, b + len(self.shape) - 1), -1)
        dx_ = jnp.expand_dims(u, axis=axes)
        return Px, (dPx @ dx_).squeeze(-1)

    def __repr__(self) -> str:
        m = self.monomials
        out = "Polynomial:\n"
        out += ("- monomials:\n" + repr(m.exp)).replace("\n", "\n" + " " * 4) + "\n"
        out += ("- coef:\n" + repr(self.coef)).replace("\n", "\n" + " " * 4)
        return out

    def C(self) -> PolynomialC:  # noqa: N802
        return PolynomialC(
            Monomial.C(self.monomials),
            self.coef,
            self.shape,
        )


class MonomialC(Monomial):
    """
    Complex monomials.

    The `MonomialC` class uses a different exponentiation strategy to
    exponentiate *complex* linear forms, e.g. harmonic polynomials of
    minimal/maximal magnetic momentum:

        Ym,±m(x, y, z) = (x ± 1j * y) ** m

    The real and imaginary part of `monomial.coords` are split and concatenated,
    while complex exponentiation in pulled back to polar coordinates using
    `np.arctan2` and `np.linalg.norm`.
    """

    def __init__(self, exp: Array, coords: Optional[Array | str] = None):
        if not isinstance(coords, (np.ndarray, jax.Array)):
            raise ValueError(
                "MonomialC needs a complex coordinate matrix, got "
                f"{type(coords).__name__}."
            )
        self.exp = exp
        self.coords = np.concatenate((coords.real, coords.imag), axis=-1)

    def eval_coords(self, r: jax.Array) -> jax.Array:
        coords = self.coords
        if isinstance(coords, str):
            if coords != "harmonic":
                raise ValueError(f"Unknown coordinate basis: {coords!r}")
            x, y, z = r[..., 0], r[..., 1], r[..., 2]
            o = jnp.zeros_like(z)
            return jnp.stack([x, x, z, y, -y, o], axis=-1)
        if coords is None or r is None:
            return r
        return r @ coords

    @jax.profiler.annotate_function
    def exponentiate_and_multiply(self, x: jax.Array) -> jax.Array:
        """
        Exponentiate coordinates.

        Parameters
        ----------
            x (`jax.Array`):
                point cloud of complex coordinates `[b, 2c]`
        Returns
        -------
            mx (`jax.Array`):
                evaluated monomials of shape `[b, 2n]`
        """
        a, b = x[:, :3], x[:, 3:]
        # complex module
        r = jnp.sqrt(a * a + b * b)
        # r ** m : (..., monomials)
        r = jnp.expand_dims(r, -2)
        rm = jnp.prod(r**self.exp, axis=-1)
        # complex phase
        phi = jnp.arctan2(a, b)
        # phi : (..., monomials)
        phi = jnp.expand_dims(phi, -2)
        mphi = jnp.sum(phi * self.exp, axis=-1)
        # mx : (..., 2 * monomials)
        cosm, sinm = jnp.cos(mphi), jnp.sin(mphi)
        return jnp.concatenate(
            (
                rm * cosm,
                rm * sinm,
            ),
            axis=-1,
        )


class PolynomialC(Polynomial):
    def aggregate(self, mx: jax.Array) -> jax.Array:
        n_real = self.coef_t.shape[0]
        real, imag = mx[:, :n_real], mx[:, n_real:]
        return real @ self.coef_t
        return jnp.concatenate((real @ self.coef_t, imag @ self.coef_t), axis=-1)
