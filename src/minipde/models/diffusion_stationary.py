r"""Stationary 1D diffusion with variable conductivity (Actividad 1).

Problem
-------
.. math::

    -\frac{d}{dx}\Big[k(x)\frac{du}{dx}\Big] = q(x), \qquad 0 < x < L,

    u(0) = u_0, \qquad -k(L)\,u'(L) = h\,[u(L) - u_\infty].

Discretisation
--------------
Uniform mesh ``x_i = i dx`` (``i = 0..N-1``, ``dx = L/(N-1)``). Each node owns
a control volume bounded by the mid-points ``x_{i +- 1/2}``; the diffusive flux
``F = -k u'`` is approximated at the mid-points by

    F_{i+1/2} = -k_{i+1/2} (u_{i+1} - u_i) / dx,

with ``k_{i+1/2}`` an harmonic (default) or arithmetic mean of the nodal values.

* interior node: ``F_{i+1/2} - F_{i-1/2} = q_i dx``;
* node 0: Dirichlet row ``u_0 = u0``;
* node N-1: half control volume ``F(L) - F_{N-3/2} = q_{N-1} dx/2`` with the
  Robin flux ``F(L) = h (u_{N-1} - u_inf)``.

The resulting matrix is tridiagonal. Every row (except the Dirichlet one) is a
flux balance, so the scheme is conservative: summing all of them telescopes into
the discrete global balance ``F(L) - F(0) = sum_i w_i q_i`` (trapezoidal rule).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from minipde.boundary_conditions import (
    DirichletBC,
    RobinBC,
    apply_dirichlet_left,
    apply_robin_right,
)
from minipde.linear_solvers import thomas
from minipde.mesh import uniform_grid
from minipde.operators import diffusion_stencil, interface_conductivity
from minipde.verification import trapezoid_weights

ArrayFunction = Callable[[np.ndarray], np.ndarray]

SOLVER_METHODS = ("sparse_direct", "dense_direct", "thomas")


def _evaluate(func: ArrayFunction, x: np.ndarray, name: str) -> np.ndarray:
    """Evaluate a coefficient on the grid, accepting scalar-valued callables."""
    values = np.asarray(func(x), dtype=float)
    if values.ndim == 0:
        values = np.full_like(x, float(values))
    if values.shape != x.shape:
        raise ValueError(f"{name}(x) must return an array with the shape of x")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name}(x) must be finite on the grid")
    return values


@dataclass(frozen=True)
class StationaryDiffusionProblem:
    """Complete description of the continuous problem (no discretisation data).

    Attributes
    ----------
    length
        Length ``L`` of the bar [m].
    conductivity
        Callable ``k(x) > 0`` [W/(m K)].
    source
        Callable volumetric source ``q(x)`` [W/m^3].
    left
        Dirichlet condition at ``x = 0`` (``u0`` in K or degC).
    right
        Robin condition at ``x = L`` (``h`` in W/(m^2 K), ``u_inf`` in K or degC).
    """

    length: float
    conductivity: ArrayFunction
    source: ArrayFunction
    left: DirichletBC
    right: RobinBC

    def __post_init__(self) -> None:
        length = float(self.length)
        if not np.isfinite(length) or length <= 0.0:
            raise ValueError("length must be finite and positive")
        object.__setattr__(self, "length", length)
        if not callable(self.conductivity) or not callable(self.source):
            raise TypeError("conductivity and source must be callables of x")
        if not isinstance(self.left, DirichletBC):
            raise TypeError("left boundary must be a DirichletBC")
        if not isinstance(self.right, RobinBC):
            raise TypeError("right boundary must be a RobinBC")

    def grid(self, n: int) -> np.ndarray:
        """Uniform grid with ``n`` nodes on ``[0, L]``."""
        if isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n < 3:
            raise ValueError("at least three nodes are required")
        return uniform_grid(0.0, self.length, n)


@dataclass
class DiffusionSolution:
    """Discrete solution together with the data needed to verify it."""

    x: np.ndarray
    u: np.ndarray
    matrix: sparse.csr_matrix
    rhs: np.ndarray
    k_faces: np.ndarray
    q_nodes: np.ndarray
    mean: str
    method: str
    elapsed: float

    @property
    def dx(self) -> float:
        return float(self.x[1] - self.x[0])

    @property
    def residual(self) -> float:
        """Euclidean norm of the algebraic residual ``||A u - b||_2``."""
        return float(np.linalg.norm(self.matrix @ self.u - self.rhs))

    @property
    def relative_residual(self) -> float:
        """``||A u - b||_2 / ||b||_2``."""
        den = float(np.linalg.norm(self.rhs))
        return self.residual / (den if den > 0.0 else 1.0)


def assemble_diffusion_1d(
    problem: StationaryDiffusionProblem,
    x: np.ndarray,
    mean: str = "harmonic",
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``A u = b`` for the conservative scheme.

    Returns
    -------
    A, b, k_faces, q_nodes
        Sparse CSR tridiagonal matrix, right-hand side, interface
        conductivities (``n-1``) and nodal source values (``n``).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 3:
        raise ValueError("a 1D grid with at least three nodes is required")
    dx_all = np.diff(x)
    if np.any(dx_all <= 0.0) or not np.allclose(dx_all, dx_all[0], rtol=1e-12, atol=1e-14):
        raise ValueError("a strictly increasing uniform grid is required")
    if not (np.isclose(x[0], 0.0) and np.isclose(x[-1], problem.length)):
        raise ValueError("the grid must span [0, L]")
    dx = float(dx_all[0])

    k_nodes = _evaluate(problem.conductivity, x, "conductivity")
    if np.any(k_nodes <= 0.0):
        raise ValueError("conductivity must be strictly positive on the grid")
    q_nodes = _evaluate(problem.source, x, "source")

    k_faces = interface_conductivity(k_nodes, mean)
    lower, diag, upper = diffusion_stencil(k_faces, dx)
    rhs = q_nodes * dx
    apply_dirichlet_left(lower, diag, upper, rhs, problem.left)
    apply_robin_right(lower, diag, upper, rhs, problem.right, k_faces[-1], dx, q_nodes[-1])

    A = sparse.diags([lower, diag, upper], offsets=[-1, 0, 1], format="csr")
    return A, rhs, k_faces, q_nodes


def _solve(A: sparse.csr_matrix, b: np.ndarray, method: str) -> np.ndarray:
    if method == "sparse_direct":
        return np.asarray(spsolve(A.tocsc(), b), dtype=float)
    if method == "dense_direct":
        return np.linalg.solve(A.toarray(), b)
    if method == "thomas":
        return thomas(A.diagonal(-1), A.diagonal(0), A.diagonal(1), b)
    raise ValueError(f"unknown method '{method}', use one of {SOLVER_METHODS}")


def solve_diffusion_1d(
    problem: StationaryDiffusionProblem,
    n: int,
    mean: str = "harmonic",
    method: str = "sparse_direct",
) -> DiffusionSolution:
    """Assemble and solve the problem on a uniform grid with ``n`` nodes.

    ``method`` selects the linear solver: ``"sparse_direct"`` (SciPy
    ``spsolve``), ``"dense_direct"`` (NumPy LAPACK) or ``"thomas"`` (own
    tridiagonal algorithm from :mod:`minipde.linear_solvers`).
    """
    if method not in SOLVER_METHODS:
        raise ValueError(f"unknown method '{method}', use one of {SOLVER_METHODS}")
    x = problem.grid(n)
    A, b, k_faces, q_nodes = assemble_diffusion_1d(problem, x, mean)
    start = time.perf_counter()
    u = _solve(A, b, method)
    elapsed = time.perf_counter() - start
    return DiffusionSolution(x, u, A, b, k_faces, q_nodes, mean, method, elapsed)


def boundary_fluxes(
    solution: DiffusionSolution, problem: StationaryDiffusionProblem
) -> tuple[float, float]:
    """Discrete diffusive flux ``F = -k u'`` (positive towards +x) at both ends.

    * ``F(0)`` is recovered from the half control volume of node 0:
      ``F(0) = F_{1/2} - q_0 dx/2``. It is the heat entering through ``x = 0``.
    * ``F(L) = h (u_{N-1} - u_inf)`` is the heat leaving through ``x = L``.
    """
    u, dx = solution.u, solution.dx
    f_half = -solution.k_faces[0] * (u[1] - u[0]) / dx
    f_left = f_half - 0.5 * dx * solution.q_nodes[0]
    f_right = problem.right.flux(u[-1])
    return float(f_left), float(f_right)


@dataclass(frozen=True)
class BalanceReport:
    """Global energy balance ``F(L) - F(0) = int_0^L q dx``."""

    flux_left: float
    flux_right: float
    source_integral: float
    defect: float
    relative_defect: float


def global_balance(
    solution: DiffusionSolution,
    problem: StationaryDiffusionProblem,
    source_integral: float | None = None,
) -> BalanceReport:
    """Compute the defect of the global balance.

    By default the source integral is the trapezoidal sum on the grid, which is
    the quantity the conservative scheme balances *exactly*: the defect must be
    of the order of round-off (it equals a weighted sum of the algebraic
    residual). Passing the exact ``source_integral`` instead measures the
    O(dx^2) quadrature error of the scheme.
    """
    f_left, f_right = boundary_fluxes(solution, problem)
    if source_integral is None:
        source_integral = float(np.sum(trapezoid_weights(solution.x) * solution.q_nodes))
    defect = f_right - f_left - float(source_integral)
    scale = max(abs(f_left), abs(f_right), abs(source_integral), np.finfo(float).tiny)
    return BalanceReport(f_left, f_right, float(source_integral), defect, abs(defect) / scale)


@dataclass(frozen=True)
class ManufacturedSolution:
    """Smooth reference solution and the data it induces.

    Given ``u``, ``u'``, ``u''``, ``k`` and ``k'`` the source is
    ``q = -(k u')' = -(k' u' + k u'')`` and, for a Robin coefficient ``h > 0``,
    the ambient value that makes ``u`` satisfy the Robin condition is
    ``u_inf = u(L) + k(L) u'(L) / h``.
    """

    u: ArrayFunction
    du: ArrayFunction
    d2u: ArrayFunction
    k: ArrayFunction
    dk: ArrayFunction

    def source(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return -(self.dk(x) * self.du(x) + self.k(x) * self.d2u(x))

    def flux(self, x: np.ndarray) -> np.ndarray:
        """Exact diffusive flux ``-k u'``."""
        x = np.asarray(x, dtype=float)
        return -self.k(x) * self.du(x)

    def problem(self, length: float, h: float) -> StationaryDiffusionProblem:
        if h <= 0.0:
            raise ValueError("h must be positive to deduce u_inf from the Robin condition")
        end = np.array([0.0, float(length)])
        u0, u_l = self.u(end)
        u_inf = u_l + self.k(end)[1] * self.du(end)[1] / h
        return StationaryDiffusionProblem(
            length=length,
            conductivity=self.k,
            source=self.source,
            left=DirichletBC(float(u0)),
            right=RobinBC(h=h, u_inf=float(u_inf)),
        )
