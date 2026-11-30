"""Physical models built on top of the MiniPDE building blocks."""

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

__all__ = [
    "BalanceReport",
    "DiffusionSolution",
    "ManufacturedSolution",
    "StationaryDiffusionProblem",
    "assemble_diffusion_1d",
    "boundary_fluxes",
    "global_balance",
    "solve_diffusion_1d",
]
