r"""Fluid source with aperture.

A 2D Cartesian source chamber with one aperture in a plate, solved with
:class:`fluidplasma.spatial.Fluid`.

The plasma is a scaled hydrogen source (electrons and H$_2^+$ at $10^{17}\,\mathrm{m^{-3}}$):
pairs are created uniformly in the source region ($0 < x < 12\,\mathrm{mm}$) and the
electron temperature is held at 3 eV. The walls are grounded and absorbing: the back and
side walls of the source chamber, a plate at $x = 14$ to $16\,\mathrm{mm}$ with one
aperture of width 4 mm, and the downstream walls, which absorb the plasma that crosses
the aperture. The grid is periodic along $y$, so there is one aperture per period. This
is a simplified outflow: the downstream region has no extraction bias, no meniscus model
and no magnetic filter; it shows the source volume, the aperture flux and the wall
balances of the 2D fluid model.

The steady state prints the density and potential ranges, the pair production rate and
the fraction of the H$_2^+$ and electron outflow that crosses the aperture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from globalplasma import ELECTRON, Species
from plasmacoll.constants import ELEMENTARY_CHARGE

from fluidplasma.fluid1d import FluidSpecies
from fluidplasma.spatial import CellGrid, Fluid, FluidState

E = ELEMENTARY_CHARGE

#: Domain dimensions [m].
LENGTH_X, LENGTH_Y = 0.028, 0.012
#: Uniform cell spacing [m].
SPACING = 0.0005
#: Source region and plate [m].
SOURCE_LENGTH = 0.012
GRID_START, GRID_END = 0.014, 0.016
#: Half-width of the single aperture in the plate [m].
HALF_APERTURE = 0.002
#: Pair production rate in the source region [m^-3 s^-1].
SOURCE_RATE = 1.0e24
#: Electron and ion mobilities [m^2 / (V s)].
ELECTRON_MOBILITY, ION_MOBILITY = 2.0e4, 1.0e3
#: Isothermal electron and gas temperatures [eV].
ELECTRON_TEMPERATURE, GAS_TEMPERATURE = 3.0, 0.05


@dataclass(frozen=True)
class ApertureCase:
    """The grid, the fluid model and the masks of one source-with-aperture case."""

    grid: CellGrid
    fluid: Fluid
    plasma: np.ndarray
    source: np.ndarray


def build_case(spacing: float = SPACING) -> ApertureCase:
    """Build the 2D source chamber, its plate with one aperture and its fluid."""
    nx, ny = round(LENGTH_X / spacing), round(LENGTH_Y / spacing)
    if not np.isclose(nx * spacing, LENGTH_X) or not np.isclose(ny * spacing, LENGTH_Y):
        raise ValueError("LENGTH_X and LENGTH_Y must be whole multiples of spacing")
    grid = CellGrid(
        np.linspace(0.0, LENGTH_X, nx + 1),
        np.linspace(0.0, LENGTH_Y, ny + 1),
        boundaries=("dirichlet", "periodic"),
    )
    x, y = grid.xx, grid.yy
    plate = (
        (x >= GRID_START)
        & (x < GRID_END)
        & (np.abs(y - 0.5 * LENGTH_Y) >= HALF_APERTURE)
    )
    plasma = ~plate
    source = plasma & (x < SOURCE_LENGTH)
    ion = Species.atomic("H2+", 2.016, 1)
    fluid = Fluid(
        grid,
        [FluidSpecies(ELECTRON, ELECTRON_MOBILITY), FluidSpecies(ion, ION_MOBILITY)],
        region=plasma,
        electron_temperature=ELECTRON_TEMPERATURE,
        gas_temperature=GAS_TEMPERATURE,
        ions="drift-diffusion",
        sources={
            "e": np.where(source, SOURCE_RATE, 0.0),
            "H2+": np.where(source, SOURCE_RATE, 0.0),
        },
    )
    return ApertureCase(grid=grid, fluid=fluid, plasma=plasma, source=source)


def solve(
    case: ApertureCase, *, dt: float = 1.0e-8, max_steps: int = 300
) -> tuple[FluidState, dict[str, float]]:
    """Solve the steady state and return it with the aperture and balance numbers."""
    guess = case.fluid.pack({"H2+": np.where(case.plasma, 1.0e17, 1.0)}, 3.0, 5.0)
    state = case.fluid.steady_state(guess, dt=dt, max_steps=max_steps)
    ion_name = next(s.name for s in case.fluid.species if s.name != "e")
    walls = case.fluid.wall_faces
    fluxes = case.fluid.wall_fluxes(state)
    x_wall = case.grid.x[walls["cell"] // case.grid.shape[1]]
    area = walls["area"]
    downstream = x_wall > GRID_END
    source_volume = float(np.sum(case.grid.cell_volumes[case.source]))
    production = SOURCE_RATE * source_volume
    aperture = {
        s.name: float(np.sum(fluxes[s.name][downstream] * area[downstream]))
        for s in case.fluid.species
    }
    total = {s.name: float(np.sum(fluxes[s.name] * area)) for s in case.fluid.species}
    balance_error = max(abs(production - total[name]) / production for name in total)
    diagnostics = {
        "source_volume": source_volume,
        "production": production,
        "aperture_ion": aperture[ion_name],
        "aperture_electron": aperture["e"],
        "aperture_fraction_ion": aperture[ion_name] / production,
        "aperture_fraction_electron": aperture["e"] / production,
        "balance_relative_error": balance_error,
    }
    return state, diagnostics


def plot(state: FluidState, case: ApertureCase) -> None:
    """Draw the density, the potential and two density cuts along the source."""
    import matplotlib.pyplot as plt

    x = case.grid.x_edges * 1e3
    y = case.grid.y_edges * 1e3
    ion_name = next(s.name for s in case.fluid.species if s.name != "e")
    density = np.where(case.plasma, state.densities[ion_name], np.nan)
    potential = np.where(case.plasma, state.potential, np.nan)
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 9), constrained_layout=True)
    for ax, values, title in (
        (axes[0], np.log10(density), "log10 density [m$^{-3}$]"),
        (axes[1], potential, "Potential [V]"),
    ):
        image = ax.pcolormesh(x, y, values.T, shading="flat")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title(title, loc="left")
        fig.colorbar(image, ax=ax)
    centre = int(np.argmin(np.abs(case.grid.y - 0.5 * LENGTH_Y)))
    side = int(np.argmin(np.abs(case.grid.y - 0.002)))
    for index, label in ((centre, "through aperture"), (side, "behind plate")):
        axes[2].semilogy(
            case.grid.x * 1e3, state.densities[ion_name][:, index], label=label
        )
    for position in (GRID_START * 1e3, GRID_END * 1e3):
        axes[2].axvline(position, color="0.5", linestyle="--", linewidth=0.8)
    axes[2].set_xlabel("x [mm]")
    axes[2].set_ylabel("H$_2^+$ density [m$^{-3}$]")
    axes[2].set_title("Density along x", loc="left")
    axes[2].legend(frameon=False)


def main() -> None:
    """Build, solve, print the diagnostics and draw the figures."""
    case = build_case()
    state, diagnostics = solve(case)
    print(f"grid: {case.fluid.size} cells, converged: {state.converged}")
    print(f"mean H2+ density: {state.mean(state.densities['H2+']):.3e} m^-3")
    print(f"potential: {state.potential.min():.2f} to {state.potential.max():.2f} V")
    print(
        f"source: {diagnostics['production']:.3e} pairs/(s m) "
        f"in {diagnostics['source_volume'] * 1e6:.2f} cm^2"
    )
    print(
        f"aperture outflow: H2+ {diagnostics['aperture_ion']:.3e} /s "
        f"({100 * diagnostics['aperture_fraction_ion']:.1f} %), "
        f"e {diagnostics['aperture_electron']:.3e} /s "
        f"({100 * diagnostics['aperture_fraction_electron']:.1f} %)"
    )
    print(
        f"particle balance relative error: {diagnostics['balance_relative_error']:.2e}"
    )
    assert state.converged
    assert diagnostics["balance_relative_error"] < 1.0e-9
    assert 0.0 < diagnostics["aperture_fraction_ion"] < 1.0
    plot(state, case)


if __name__ == "__main__":
    main()
