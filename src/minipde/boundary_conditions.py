"""Boundary conditions for one-dimensional finite-volume / finite-difference problems.

The linear systems in MiniPDE are stored as three diagonals with the convention

    A[i, i-1] = lower[i-1],   A[i, i] = diag[i],   A[i, i+1] = upper[i],

so ``lower`` and ``upper`` have length ``n - 1`` and ``diag`` has length ``n``.
The functions below overwrite the boundary row of such a system.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class DirichletBC:
    """Prescribed value ``u = value`` at a boundary node."""

    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite(self.value, "Dirichlet value"))


@dataclass(frozen=True)
class RobinBC:
    """Convective (Robin) condition at the right end ``x = L``.

    The outward diffusive flux equals a transfer coefficient times the
    difference with the ambient value::

        -k(L) u'(L) = h [u(L) - u_inf]

    ``h = 0`` reduces to a homogeneous Neumann (insulated) boundary and
    ``h -> inf`` approaches the Dirichlet condition ``u(L) = u_inf``.
    """

    h: float
    u_inf: float

    def __post_init__(self) -> None:
        h = _finite(self.h, "Robin coefficient h")
        if h < 0.0:
            raise ValueError("Robin coefficient h must be non-negative")
        object.__setattr__(self, "h", h)
        object.__setattr__(self, "u_inf", _finite(self.u_inf, "ambient value u_inf"))

    def flux(self, u_boundary: float) -> float:
        """Outward flux ``h (u_boundary - u_inf)`` leaving the domain."""
        return self.h * (float(u_boundary) - self.u_inf)


def apply_dirichlet_left(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
    bc: DirichletBC,
) -> None:
    """Replace row 0 by the identity equation ``u_0 = bc.value`` (in place)."""
    diag[0] = 1.0
    upper[0] = 0.0
    rhs[0] = bc.value


def apply_robin_right(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
    bc: RobinBC,
    k_west: float,
    dx: float,
    q_last: float,
) -> None:
    """Write the half-cell balance of the last node (in place).

    The control volume ``[x_{N-1} - dx/2, x_{N-1}]`` has width ``dx/2``.
    Its flux balance ``F(L) - F_{N-3/2} = q_{N-1} dx/2`` with
    ``F(L) = h (u_{N-1} - u_inf)`` and ``F_{N-3/2} = -k_w (u_{N-1} - u_{N-2})/dx``
    gives::

        -(k_w/dx) u_{N-2} + (k_w/dx + h) u_{N-1} = q_{N-1} dx/2 + h u_inf
    """
    a = k_west / dx
    lower[-1] = -a
    diag[-1] = a + bc.h
    rhs[-1] = 0.5 * dx * q_last + bc.h * bc.u_inf
