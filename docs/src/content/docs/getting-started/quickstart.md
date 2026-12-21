---
title: Quickstart
description: A 1D discharge and a 2D driver plasma with fluidplasma.
---

First, ensure that `fluidplasma` is [installed](/fluidplasma/getting-started/installation/).
The executed form of this quickstart is the [Minimal setup](/fluidplasma/tutorials/setup/) notebook.

## A 1D discharge

The reactions, species and global models are [globalplasma](https://max-models.github.io/globalplasma/)'s;
fluidplasma builds on them. The same reaction in a slab between two grounded walls:

```python
from plasmacoll import CrossSection
from plasmacoll.constants import ELECTRON_MASS

from globalplasma import ELECTRON, Reaction, Species

argon_ion = Species.atomic("Ar+", 39.948, 1)
ionization = Reaction.from_cross_section(
    ("e", "Ar"),
    ("e", "e", "Ar+"),
    CrossSection.constant(2.0e-20, threshold=15.76),
    ELECTRON_MASS,
    electron_energy_loss=15.76,  # eV
)
```

Sustained by uniform heating:

```python
import numpy as np

from fluidplasma import Fluid1D, FluidSpecies

model = Fluid1D(
    species=[
        FluidSpecies(ELECTRON, mobility=1.0e3),
        FluidSpecies(argon_ion, mobility=10.0),
    ],
    reactions=[ionization],
    length=0.05,
    cells=200,
    fixed={"Ar": 1.0e21},
    heating=2.0e4,  # W/m^3
)
guess = 1.0e15 * np.sin(np.pi * model.x / 0.05) + 1.0e12
state = model.steady_state(model.pack({"e": guess, "Ar+": guess}, 3.0, 0.0))
print(state.densities["e"].max(), model.energy_balance(state))
```

`FluidSpecies(argon_ion, mobility=10.0, momentum=True)` gives the ions their momentum
equation instead of drift-diffusion (the friction on the gas from the mobility), so they
accelerate through a presheath to the Bohm speed and on through the sheath; with a large
mobility the ions are collisionless.

Boundaries are set per species and end, and can be changed between steps:
`model.set_boundary("left", "e", Boundary.flux(1e16))`; `Boundary.outflow(speed)` lets
the flux out follow the density there, as a coupled PIC region hands it back (`Boundary.outflow(speed, energy_factor)`
also gives the energy each electron takes with it, in `T_e`). Resolve the Debye length with the
cells: with an unresolved sheath Newton's method cannot take long implicit steps.

## A 2D driver plasma

`Fluid` is the driver plasma on the cells of the inductive field's grid: electrons, ions
with inertia, the electron energy and a quasi-neutral potential with sheath walls. Here
an infinitely long driver (a plasma column in its solenoid, periodic along `z`), heated by
its field at 25 kW absorbed:

```python
import numpy as np
from simgeometry import Rectangle

from fluidplasma.driver import illustrative_hydrogen_driver
from fluidplasma.fluid1d import FluidSpecies
from fluidplasma.spatial import (
    CellGrid,
    DriverCoupling,
    Fluid,
    InductiveField2D,
    Winding,
    fluid_plasma,
)

driver = illustrative_hydrogen_driver()  # placeholder rates: it warns
R, L = driver.radius, driver.length
grid = CellGrid(
    np.r_[np.linspace(0, R, 25), np.linspace(R, 0.2, 12)[1:]],
    [0.0, L],
    geometry="cylindrical",
    boundaries=("neumann", "periodic"),
)
ions = [s for s in driver.species if s.charge > 0]
fluid = Fluid(
    grid,
    [FluidSpecies(driver.species[0], 1.0)] + [FluidSpecies(s, 500.0) for s in ions],
    driver.reactions,
    region=grid.xx < R,
    fixed=driver.fixed,
    gas_temperature=0.08,
    momentum_transfer=driver.momentum_transfer,  # nu of the electrons, also the field's
    ion_mean_free_path=driver.ion_mean_free_path,
)
coil = Winding(Rectangle((driver.coil_radius, L / 2), (0.004, 1.0)), sign=6)


def field(profile):
    return InductiveField2D(
        grid=grid, frequency=1e6, windings=[coil], **profile.settings()
    )


start = fluid.pack({"H+": 5e17, "H2+": 1e18, "H3+": 5e17}, 5.0, 25.0)
state = DriverCoupling(
    field=field,
    plasma=fluid_plasma(fluid, field, start, lorentz=False),
    network_resistance=0.6,
).at_absorbed_power(25e3)
print(state.coil_current, state.efficiency, fluid.energy_balance(state.plasma.state))
```

`lorentz=True` (the default) adds the RF Lorentz force, which pushes the electrons away
from the coil; `ramp` and `relaxation` take a strong force in gradually. At tens of kW in
a driver the force exceeds the plasma pressure at the edge, and the fixed point with it
does not converge yet. `Fluid` runs on a tensor `CellGrid` or on a `PatchGrid` (a
patchwork hierarchy in 1D, 2D or 3D), refined or not: all levels take one implicit step, every leaf face carries one flux (the state
patchwork's refluxing restores), and particles and energy are conserved to round-off across
levels. The full example is
[the BUG driver in r–z](/fluidplasma/full-examples/rf-driver-fluid2d/).
