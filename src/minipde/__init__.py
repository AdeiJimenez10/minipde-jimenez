from minipde.boundary_conditions import DirichletBC, RobinBC
from minipde.linear_solvers import SolverResult, solve_linear_system, thomas
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import (
    BalanceReport,
    DiffusionSolution,
    ManufacturedSolution,
    StationaryDiffusionProblem,
    assemble_diffusion_1d,
    boundary_fluxes,
    global_balance,
    solve_diffusion_1d,
)
from minipde.operators import (
    diffusion_stencil,
    first_derivative,
    interface_conductivity,
    second_derivative,
)
from minipde.poisson import assemble_poisson_1d, residual_norm, solve_poisson_1d
from minipde.verification import (
    l2_error,
    max_error,
    observed_order,
    relative_residual,
    trapezoid_weights,
)

__all__ = [
    "BalanceReport",
    "DiffusionSolution",
    "DirichletBC",
    "ManufacturedSolution",
    "RobinBC",
    "SolverResult",
    "StationaryDiffusionProblem",
    "assemble_diffusion_1d",
    "assemble_poisson_1d",
    "boundary_fluxes",
    "diffusion_stencil",
    "first_derivative",
    "global_balance",
    "interface_conductivity",
    "l2_error",
    "max_error",
    "observed_order",
    "relative_residual",
    "residual_norm",
    "second_derivative",
    "solve_diffusion_1d",
    "solve_linear_system",
    "solve_poisson_1d",
    "thomas",
    "trapezoid_weights",
    "uniform_grid",
]
