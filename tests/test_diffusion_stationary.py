"""Tests for the stationary diffusion model with variable conductivity (Actividad 1)."""

import numpy as np
import pytest

from minipde import (
    DirichletBC,
    ManufacturedSolution,
    RobinBC,
    StationaryDiffusionProblem,
    assemble_diffusion_1d,
    boundary_fluxes,
    global_balance,
    interface_conductivity,
    l2_error,
    max_error,
    observed_order,
    solve_diffusion_1d,
)

PI = np.pi


def manufactured() -> ManufacturedSolution:
    """u = 1 + sin(pi x) + x with k = 1 + x^2 on [0, 1] (same case as the example)."""
    return ManufacturedSolution(
        u=lambda x: 1.0 + np.sin(PI * x) + x,
        du=lambda x: PI * np.cos(PI * x) + 1.0,
        d2u=lambda x: -PI**2 * np.sin(PI * x),
        k=lambda x: 1.0 + x**2,
        dk=lambda x: 2.0 * x,
    )


def simple_problem(h=3.0, u_inf=0.5, k=lambda x: 2.0 + x, q=lambda x: 1.0 + 0 * x):
    return StationaryDiffusionProblem(
        length=1.0,
        conductivity=k,
        source=q,
        left=DirichletBC(1.0),
        right=RobinBC(h=h, u_inf=u_inf),
    )


# --------------------------------------------------------------------------- interface means
def test_interface_means():
    k = np.array([1.0, 3.0])
    assert interface_conductivity(k, "harmonic")[0] == pytest.approx(1.5)
    assert interface_conductivity(k, "arithmetic")[0] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        interface_conductivity(k, "geometric")
    with pytest.raises(ValueError):
        interface_conductivity(np.array([1.0, -1.0]))


# --------------------------------------------------------------------------- assembly
def test_assembly_interior_rows():
    """Interior rows: tridiagonal flux balance with harmonic interface conductivity."""
    problem = simple_problem()
    x = problem.grid(6)
    dx = x[1] - x[0]
    A, b, k_faces, q = assemble_diffusion_1d(problem, x)
    dense = A.toarray()

    # strictly tridiagonal
    assert np.allclose(np.triu(dense, 2), 0.0)
    assert np.allclose(np.tril(dense, -2), 0.0)

    k_nodes = 2.0 + x
    expected_faces = 2 * k_nodes[:-1] * k_nodes[1:] / (k_nodes[:-1] + k_nodes[1:])
    assert np.allclose(k_faces, expected_faces)
    for i in range(1, x.size - 1):
        assert dense[i, i - 1] == pytest.approx(-k_faces[i - 1] / dx)
        assert dense[i, i] == pytest.approx((k_faces[i - 1] + k_faces[i]) / dx)
        assert dense[i, i + 1] == pytest.approx(-k_faces[i] / dx)
        assert b[i] == pytest.approx(q[i] * dx)
        # a constant field produces no flux: interior row sums vanish
        assert dense[i].sum() == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------- boundary conditions
def test_dirichlet_and_robin_rows():
    problem = simple_problem(h=3.0, u_inf=0.5)
    x = problem.grid(11)
    dx = x[1] - x[0]
    A, b, k_faces, q = assemble_diffusion_1d(problem, x)
    dense = A.toarray()

    assert dense[0, 0] == 1.0 and np.allclose(dense[0, 1:], 0.0) and b[0] == 1.0
    assert dense[-1, -2] == pytest.approx(-k_faces[-1] / dx)
    assert dense[-1, -1] == pytest.approx(k_faces[-1] / dx + 3.0)
    assert b[-1] == pytest.approx(0.5 * dx * q[-1] + 3.0 * 0.5)

    sol = solve_diffusion_1d(problem, 11)
    assert sol.u[0] == pytest.approx(1.0, abs=1e-14)


def test_robin_limits():
    """h -> inf recovers u(L) = u_inf; h = 0 with q = 0 gives a constant profile."""
    stiff = simple_problem(h=1e12, u_inf=0.25)
    assert solve_diffusion_1d(stiff, 41).u[-1] == pytest.approx(0.25, abs=1e-9)

    insulated = simple_problem(h=0.0, q=lambda x: 0.0 * x)
    assert np.allclose(solve_diffusion_1d(insulated, 41).u, 1.0, atol=1e-12)


def test_linear_profile_is_exact():
    """k constant and q = 0: the exact solution is linear and the scheme reproduces it."""
    k0, h, u0, u_inf, L = 4.0, 10.0, 2.0, -1.0, 2.0
    # u = u0 + s x with -k0 s = h (u0 + s L - u_inf)
    s = -h * (u0 - u_inf) / (k0 + h * L)
    problem = StationaryDiffusionProblem(
        L, lambda x: k0 + 0 * x, lambda x: 0 * x, DirichletBC(u0), RobinBC(h, u_inf)
    )
    sol = solve_diffusion_1d(problem, 7)
    assert np.allclose(sol.u, u0 + s * sol.x, atol=1e-12)


# --------------------------------------------------------------------------- reference case
def test_manufactured_source_is_consistent():
    """q deduced analytically equals -(k u')' evaluated by finite differences."""
    ms = manufactured()
    x = np.linspace(0.1, 0.9, 9)
    eps = 1e-5
    flux = lambda s: -ms.k(s) * ms.du(s)
    numeric = (flux(x + eps) - flux(x - eps)) / (2 * eps)
    assert np.allclose(ms.source(x), numeric, rtol=1e-7, atol=1e-7)

    problem = ms.problem(1.0, 2.0)
    # u satisfies the Robin condition with the deduced u_inf
    lhs = -ms.k(np.array([1.0]))[0] * ms.du(np.array([1.0]))[0]
    rhs = problem.right.h * (ms.u(np.array([1.0]))[0] - problem.right.u_inf)
    assert lhs == pytest.approx(rhs)


@pytest.mark.parametrize("mean", ["harmonic", "arithmetic"])
def test_manufactured_second_order(mean):
    ms = manufactured()
    problem = ms.problem(1.0, 2.0)
    hs, e_inf, e_l2 = [], [], []
    for n in (21, 41, 81, 161):
        sol = solve_diffusion_1d(problem, n, mean=mean)
        exact = ms.u(sol.x)
        hs.append(sol.dx)
        e_inf.append(max_error(sol.u, exact))
        e_l2.append(l2_error(sol.x, sol.u, exact))
    assert e_inf[-1] < 1e-4
    assert np.all(observed_order(hs, e_inf) > 1.9)
    assert np.all(observed_order(hs, e_l2) > 1.9)


# --------------------------------------------------------------------------- balance and solvers
def test_global_balance_and_residual():
    ms = manufactured()
    problem = ms.problem(1.0, 2.0)
    sol = solve_diffusion_1d(problem, 81)
    assert sol.relative_residual < 1e-12

    report = global_balance(sol, problem)
    assert report.relative_defect < 1e-11

    # boundary fluxes converge to the exact ones
    f_left, f_right = boundary_fluxes(sol, problem)
    exact = ms.flux(np.array([0.0, 1.0]))
    assert f_left == pytest.approx(exact[0], abs=1e-3)
    assert f_right == pytest.approx(exact[1], abs=1e-3)


def test_thomas_matches_scipy():
    problem = simple_problem(k=lambda x: 1.0 + 9.0 * x**2, q=lambda x: np.exp(x))
    reference = solve_diffusion_1d(problem, 161, method="sparse_direct").u
    for method in ("thomas", "dense_direct"):
        assert np.allclose(solve_diffusion_1d(problem, 161, method=method).u, reference,
                           rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------- validation
def test_invalid_inputs():
    with pytest.raises(ValueError):
        RobinBC(h=-1.0, u_inf=0.0)
    with pytest.raises(ValueError):
        DirichletBC(np.nan)
    with pytest.raises(ValueError):
        simple_problem().__class__(0.0, lambda x: 1 + 0 * x, lambda x: 0 * x,
                                   DirichletBC(0), RobinBC(1, 0))
    with pytest.raises(ValueError):
        solve_diffusion_1d(simple_problem(k=lambda x: x - 0.5), 21)  # k <= 0
    with pytest.raises(ValueError):
        solve_diffusion_1d(simple_problem(), 2)
    with pytest.raises(ValueError):
        solve_diffusion_1d(simple_problem(), 21, method="cholesky")
    with pytest.raises(ValueError):
        solve_diffusion_1d(simple_problem(), 21, mean="median")
    with pytest.raises(ValueError):
        assemble_diffusion_1d(simple_problem(), np.array([0.0, 0.2, 0.5, 1.0]))
