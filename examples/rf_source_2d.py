r"""RF source with aperture.

A BUG-size RF-driven hydrogen ion source in 2D (r–z), from the RF driver through the
expansion region to one aperture in the plasma grid.

The geometry follows the BUG driver of Zielke et al. (PSST 31, 035019, 2022): a driver
of radius 12 cm and length 17 cm opening into an expansion region of radius 19 cm up to
the plasma grid at z = 42 cm. Six coil turns at 1 MHz surround the driver; the driver and
source backplates and the expansion wall are perfect conductors. The plasma grid at
z = 42 to 44 cm has one aperture of radius 5 mm on the axis, opening into a 6 cm
downstream region of radius 5 cm that absorbs the outflow. The 25 kW of RF power absorbed
by the plasma come from :class:`fluidplasma.spatial.InductiveField2D` in r–z, coupled to
:class:`fluidplasma.spatial.Fluid` by :class:`~fluidplasma.spatial.DriverCoupling`.

The plasma is the hydrogen mixture of
:func:`globalplasma.driver.illustrative_hydrogen_driver` (electrons, H+, H2+, H3+ in a
fixed H2 and H background at 0.3 Pa); the cross sections are placeholders, the ions are
drift-diffusion, and there is no magnetic filter or H- yet. The example shows the full
source volume: the RF power balance, the mean density and temperatures, and the share
of the outflow that crosses the aperture. The steady state is obtained first with a
uniform guess heating and then with the inductive field, which takes about 15 s on one
thread.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
from globalplasma import ELECTRON
from globalplasma.driver import illustrative_hydrogen_driver
from plasmacoll.constants import ELEMENTARY_CHARGE
from simgeometry import Circle, Rectangle

from fluidplasma.fluid1d import FluidSpecies
from fluidplasma.spatial import (
    CellGrid,
    Conductor,
    DriverCoupling,
    Fluid,
    FluidState,
    InductiveField2D,
    PlasmaRegion,
    Winding,
    fluid_plasma,
    stretched_edges,
)

E = ELEMENTARY_CHARGE

#: RF frequency and absorbed power [Hz, W].
FREQUENCY = 1.0e6
POWER = 25.0e3
#: Source geometry [m].
DRIVER_RADIUS, DRIVER_END = 0.12, 0.17
EXPANSION_RADIUS, GRID = 0.19, 0.42
APERTURE = 0.005
PLATE = 0.02
DOWNSTREAM_RADIUS, DOWNSTREAM = 0.05, 0.50
#: Coil radius, tube radius and turn positions [m].
COIL_RADIUS, TUBE_RADIUS = 0.128, 0.003
COIL_Z = np.linspace(0.035, 0.10, 6)


def box(r0: float, r1: float, z0: float, z1: float) -> Rectangle:
    """An axis-aligned rectangle in the r–z plane."""
    return Rectangle(((r0 + r1) / 2, (z0 + z1) / 2), (r1 - r0, z1 - z0))


@dataclass(frozen=True)
class SourceCase:
    """The grid, fluid, region, field winding and conductors of the RF source."""

    grid: CellGrid
    fluid: Fluid
    region: PlasmaRegion
    windings: list[Winding]
    conductors: list[Conductor]


def _edges(a: float, b: float, step: float, scale: float) -> np.ndarray:
    """Cell edges from ``a`` to ``b`` with at most ``step * scale`` spacing."""
    count = max(1, round((b - a) / (step * scale)))
    return np.linspace(a, b, count + 1)


def build_case(*, scale: float = 1.0) -> SourceCase:
    """Build the r–z grid, plasma region and fluid of the source.

    ``scale`` coarsens every grid spacing by that factor (for a quick check); the
    geometry and the absorbed power stay the same.
    """
    r_edges = np.concatenate(
        [
            _edges(0.0, 0.02, 0.0025, scale),
            _edges(0.02, EXPANSION_RADIUS, 0.005, scale)[1:],
            stretched_edges(
                EXPANSION_RADIUS,
                0.5,
                EXPANSION_RADIUS,
                EXPANSION_RADIUS + 0.005 * scale,
                0.005 * scale,
                1.15,
            )[1:],
        ]
    )
    z_edges = np.concatenate(
        [
            stretched_edges(-0.3, 0.0, -0.01 * scale, 0.0, 0.01 * scale, 1.15)[:-1],
            _edges(0.0, DRIVER_END, 0.005, scale),
            _edges(DRIVER_END, GRID, 0.01, scale)[1:],
            _edges(GRID, GRID + PLATE, 0.01, scale)[1:],
            _edges(GRID + PLATE, DOWNSTREAM, 0.01, scale)[1:],
            stretched_edges(
                DOWNSTREAM,
                0.6,
                DOWNSTREAM,
                DOWNSTREAM + 0.01 * scale,
                0.01 * scale,
                1.15,
            )[1:],
        ]
    )
    grid = CellGrid(r_edges, z_edges, geometry="cylindrical")
    region = PlasmaRegion(
        [
            box(0.0, DRIVER_RADIUS, 0.0, DRIVER_END),
            box(0.0, EXPANSION_RADIUS, DRIVER_END, GRID),
            box(0.0, APERTURE, GRID, GRID + PLATE),
            box(0.0, DOWNSTREAM_RADIUS, GRID + PLATE, DOWNSTREAM),
        ]
    )
    inside = region.mask(grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the illustrative rates
        driver = illustrative_hydrogen_driver(radius=DRIVER_RADIUS, length=DRIVER_END)
    gas_temperature = driver.model_options["gas_temperature"]
    species = [FluidSpecies(ELECTRON, 1.0)] + [
        FluidSpecies(
            s,
            E
            * driver.ion_mean_free_path
            / (s.mass * np.sqrt(8.0 * E * gas_temperature / (np.pi * s.mass))),
        )
        for s in driver.species
        if s.charge > 0
    ]
    driver_volume = np.pi * DRIVER_RADIUS**2 * DRIVER_END
    in_driver = (
        inside & (grid.xx <= DRIVER_RADIUS + 1.0e-9) & (grid.yy <= DRIVER_END + 1.0e-9)
    )
    fluid = Fluid(
        grid,
        species,
        driver.reactions,
        region=region,
        fixed=driver.fixed,
        gas_temperature=gas_temperature,
        ions="drift-diffusion",
        momentum_transfer=driver.momentum_transfer,
        heating=np.where(in_driver, POWER / driver_volume, 0.0),
    )
    windings = [
        Winding(
            Circle((COIL_RADIUS, z), TUBE_RADIUS * max(1.0, scale)),
            name=f"turn {k}",
        )
        for k, z in enumerate(COIL_Z)
    ]
    conductors = [
        Conductor([box(0.0, 0.125, -0.04, 0.0)], name="driver backplate"),
        Conductor([box(0.125, 0.195, 0.125, DRIVER_END)], name="source backplate"),
        Conductor(
            [box(EXPANSION_RADIUS, 0.195, DRIVER_END, GRID)],
            name="expansion wall",
        ),
    ]
    return SourceCase(
        grid=grid,
        fluid=fluid,
        region=region,
        windings=windings,
        conductors=conductors,
    )


def field(case: SourceCase, profile) -> InductiveField2D:
    """The r–z inductive field of the coil on the fluid's grid."""
    return InductiveField2D(
        grid=case.grid,
        frequency=FREQUENCY,
        windings=case.windings,
        conductors=case.conductors,
        plasma_region=case.region,
        **profile.settings(),
    )


def _initial_guess(case: SourceCase) -> np.ndarray:
    """A smooth starting state: 10^18 m^-3, 5 eV and 25 V."""
    inside = case.region.mask(case.grid)
    x, y = case.grid.xx, case.grid.yy
    shape = np.cos(0.4 * np.pi * x / DRIVER_RADIUS) * np.sin(
        np.pi * (0.9 * np.clip(y / DRIVER_END, 0.0, 1.0) + 0.05)
    )
    shape = np.where(inside, shape / np.mean(shape[inside]), 0.0)
    shares = {"H+": 0.25, "H2+": 0.5, "H3+": 0.25}
    return case.fluid.pack(
        {
            name: share * 1.0e18 * np.maximum(shape, 0.05)
            for name, share in shares.items()
        },
        5.0,
        25.0,
    )


def solve(case: SourceCase) -> tuple[FluidState, dict[str, float], dict[str, float]]:
    """Solve the source with the inductive field and return its diagnostics."""
    fluid = case.fluid
    inside = case.region.mask(case.grid)
    uniform = fluid.steady_state(_initial_guess(case), max_steps=300)
    coupled = DriverCoupling(
        field=lambda profile: field(case, profile),
        plasma=fluid_plasma(
            fluid, lambda profile: field(case, profile), uniform, lorentz=False
        ),
        network_resistance=0.6,
    ).at_absorbed_power(POWER)
    state = coupled.plasma.state
    walls = fluid.wall_faces
    fluxes = fluid.wall_fluxes(state)
    area = walls["area"]
    downstream = (case.grid.yy.ravel()[walls["cell"]] >= GRID + PLATE - 1.0e-9) & (
        case.grid.xx.ravel()[walls["cell"]] <= DOWNSTREAM_RADIUS + 1.0e-9
    )
    aperture = {
        s.name: float(np.sum(fluxes[s.name][downstream] * area[downstream]))
        for s in fluid.species
    }
    total = {s.name: float(np.sum(fluxes[s.name] * area)) for s in fluid.species}
    diagnostics = {
        "mean_electron_density": state.mean(state.electron_density),
        "max_electron_density": float(state.electron_density[inside].max()),
        "mean_electron_temperature": state.mean(state.electron_temperature),
        "max_electron_temperature": float(state.electron_temperature[inside].max()),
        "min_potential": float(state.potential[inside].min()),
        "max_potential": float(state.potential[inside].max()),
        "coil_current": coupled.coil_current,
        "efficiency": coupled.efficiency,
        "converged": bool(coupled.converged and state.converged),
        "field_passes": float(coupled.plasma.passes),
    }
    for name in total:
        diagnostics[f"aperture_{name}"] = aperture[name]
        diagnostics[f"fraction_{name}"] = (
            aperture[name] / total[name] if total[name] > 0.0 else 0.0
        )
    diagnostics["balance_relative_error"] = max(
        abs(value) for value in fluid.balance(state).values()
    ) / max(total.values())
    energy = fluid.energy_balance(state)
    diagnostics["energy_relative_error"] = abs(sum(energy.values())) / energy["heating"]
    return state, diagnostics, energy


def plot(state: FluidState, case: SourceCase) -> None:
    """Draw the electron density, electron temperature and potential in r–z."""
    import matplotlib.pyplot as plt

    inside = case.region.mask(case.grid)
    z = case.grid.y_edges * 100.0
    r = case.grid.x_edges * 100.0
    panels = (
        (state.electron_density, "log10 n$_e$ [m$^{-3}$]", True),
        (state.electron_temperature, "T$_e$ [eV]", False),
        (state.potential, "Potential [V]", False),
    )
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 9), constrained_layout=True)
    for ax, (values, title, logarithmic) in zip(axes, panels, strict=True):
        field_values = np.where(inside, values, np.nan)
        if logarithmic:
            field_values = np.log10(field_values)
        image = ax.pcolormesh(z, r, field_values, shading="flat")
        ax.set_xlim(0.0, DOWNSTREAM * 100.0)
        ax.set_ylim(0.0, 0.25 * 100.0)
        ax.set_ylabel("r [cm]")
        ax.set_title(title, loc="left")
        fig.colorbar(image, ax=ax)
    axes[-1].set_xlabel("z [cm]")
    for ax in axes:
        ax.axvline(DRIVER_END * 100.0, color="0.5", linewidth=0.8, linestyle="--")
        ax.axvline(GRID * 100.0, color="0.5", linewidth=0.8, linestyle="--")


def main() -> None:
    """Build, solve and print the source diagnostics and draw its profiles."""
    start = time.perf_counter()
    case = build_case()
    state, diagnostics, energy = solve(case)
    elapsed = time.perf_counter() - start
    print(f"plasma cells: {case.fluid.size}, converged: {diagnostics['converged']}")
    print(f"time: {elapsed:.1f} s, field passes: {int(diagnostics['field_passes'])}")
    print(
        f"mean n_e: {diagnostics['mean_electron_density']:.3e} m^-3, "
        f"max {diagnostics['max_electron_density']:.3e} m^-3"
    )
    print(
        f"mean T_e: {diagnostics['mean_electron_temperature']:.2f} eV, "
        f"max {diagnostics['max_electron_temperature']:.2f} eV"
    )
    print(
        f"potential: {diagnostics['min_potential']:.2f} to "
        f"{diagnostics['max_potential']:.2f} V"
    )
    print(
        f"coil current: {diagnostics['coil_current']:.0f} A, "
        f"efficiency: {100 * diagnostics['efficiency']:.1f} %"
    )
    print(
        "energy balance [W]: "
        + ", ".join(f"{name} {value:.0f}" for name, value in energy.items())
    )
    for name in ("e", "H+", "H2+", "H3+"):
        print(
            f"aperture {name}: {diagnostics[f'aperture_{name}']:.3e} /s "
            f"({100 * diagnostics[f'fraction_{name}']:.1f} %)"
        )
    print(
        "relative errors: balance "
        f"{diagnostics['balance_relative_error']:.2e}, energy "
        f"{diagnostics['energy_relative_error']:.2e}"
    )
    assert diagnostics["converged"]
    assert diagnostics["balance_relative_error"] < 1.0e-9
    assert diagnostics["energy_relative_error"] < 1.0e-6
    plot(state, case)


if __name__ == "__main__":
    main()
