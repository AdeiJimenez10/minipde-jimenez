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
    # rhs[-1] = bc.h * bc.u_inf
    #
    # COMPROBACIÓN DE LOS TESTS (Actividad 1, informe: sección 7, "Comprobaciones realizadas").
    # Qué se hizo: se sustituyó temporalmente la línea 98 (la correcta) por la línea 99 (comentada),
    # que suprime el término 0.5 * dx * q_last, es decir, el término q_{N-1} dx/2 de la
    # ecuación (10) del informe (apartado 2.5, frontera de Robin): el calor generado en la
    # media celda del último nodo.
    # Por qué: para comprobar que los tests detectan un error típico en la frontera de Robin
    # (el enunciado avisa de que un tratamiento incorrecto de Robin degrada el orden).
    # Resultado de `pytest -q`: 4 tests fallidos de 28.
    #   - test_dirichlet_and_robin_rows: el término independiente de la última fila ya no es
    #     q dx/2 + h u_inf.
    #   - test_manufactured_second_order[harmonic] y [arithmetic]: el orden observado cae de 2.00
    #     a ~1.02-1.08, porque omitir q dx/2 introduce un error O(dx) en el flujo de la frontera.
    #   - test_global_balance_and_residual: falta el calor generado en la media celda, de modo que
    #     el balance F(L) - F(0) = sum(w_i q_i) deja de cumplirse y el defecto ya no es de redondeo.
    # Después se restauró la versión correcta con `git restore src/minipde/boundary_conditions.py`
    # y se comprobó que vuelven a pasar los 28 tests.
