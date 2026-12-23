# fluidplasma


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/fluidplasma/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/fluidplasma/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/fluidplasma/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/fluidplasma/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/fluidplasma/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/fluidplasma/)
[![codecov](https://codecov.io/gh/max-models/fluidplasma/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/fluidplasma)
[![PyPI](https://img.shields.io/pypi/v/fluidplasma.png)](https://pypi.org/project/fluidplasma/)
[![Python](https://img.shields.io/pypi/pyversions/fluidplasma.png)](https://pypi.org/project/fluidplasma/)

Fluid models of low-temperature plasmas and magnetized plasmas: drift
fluids in 1D to 3D, the spoke and Hall-thruster models, ideal MHD on
adaptive patches, the RF driver’s field and a plasma fluid on it. The
grid-free balance models are in
[globalplasma](https://github.com/max-models/globalplasma), the neutral
gas solver in [gasdynamics](https://github.com/max-models/gasdynamics).

- **1D fluid model** (`Fluid1D`): drift-diffusion of every species with
  Scharfetter-Gummel fluxes, the electron energy equation and Poisson’s
  equation, fully implicit. Ions may carry their momentum equation, so
  they reach the Bohm speed at the sheath edge. Walls, prescribed
  densities or fluxes at either end, changeable between steps, as the
  fluid side of a coupling to a particle code.
- **Drift fluids of a magnetron** (`DriftFluid2D`, `DriftFluid3D`):
  magnetised electrons with the Hall tensor, inertial ions, neutral
  depletion and refill, the electron energy and a semi-implicit Poisson
  solve; the gradient-drift instability and spoke diagnostics (mode
  number, phase velocity against E x B, cathode modulation, potential
  hump), the radial direction and the arch in 3D, metal species with
  self-sputtering.
- **Spoke front** (`IonizationFront1D`): the azimuthal front of an
  ionization zone, with kinetic ions.
- **Hall thruster** (`hall`): the axial 1D model of an SPT-100-like
  thruster and closures of the anomalous transport.
- **Ideal MHD** (`MHD2D`, `MHD3D`): on patchwork hierarchies, with the
  vector potential on the edges in 3D; the standard test problems and a
  convergence order check.
- **The inductive RF field of a driver** (`InductiveField2D`,
  `fluidplasma.spatial`): the magnetoquasistatic vector potential of
  coil windings, perfect conductors and a prescribed plasma in a 2D
  Cartesian cut or in r-z, the absorbed power and the RF power transfer
  efficiency; on a tensor grid stretched toward the far boundary or on
  refined patches. `DriverCoupling` closes the loop with a
  power-dependent plasma.
- **The plasma fluid** (`Fluid`, `fluidplasma.spatial`): a multi-species
  fluid on the field’s cells or on 1D-3D patchwork hierarchies, with
  sheath walls, heated by the field and pushed by its Lorentz force, and
  the driver’s gas (`NeutralFluid2D`, H and H2 as two Navier-Stokes
  fluids).
- **Coupling to the gas** (`GasWindow`, the sputter wind in
  `fluidplasma.sputter_wind`): the neutral gas of gasdynamics advanced
  with a plasma model on windows.
- **The data of the kinetic codes**: rates come from
  [plasmacoll](https://github.com/max-models/plasmacoll)’s cross
  sections averaged over a Maxwellian, so a fluid and a kinetic model of
  the same plasma differ in their physics, not their data.

Documentation: <https://max-models.github.io/fluidplasma/>

## Example

``` python
import numpy as np
from globalplasma import ELECTRON, Species

from fluidplasma import Boundary, Fluid1D, FluidSpecies, PotentialBoundary

argon_ion = Species.atomic("Ar+", 39.948, 1)
te, length, density = 2.0, 0.05, 1.0e15
model = Fluid1D(
    species=[
        FluidSpecies(ELECTRON, mobility=1.0e4),
        FluidSpecies(argon_ion, mobility=1.0e3),
    ],
    reactions=[],
    length=length,
    cells=200,
    electron_temperature=te,
    gas_temperature=0.025,
    boundaries={
        "left": {"e": Boundary.symmetry(), "Ar+": Boundary.symmetry()},
        "right": {"e": Boundary.wall(thermal_share=0.5)},
    },
    potential={"left": PotentialBoundary.field(0.0)},
)
```

## Install

With [uv](https://docs.astral.sh/uv/):

``` bash
make install    # uv sync --extra dev, plus the pre-commit hooks
```

Or with uv, in a Python environment (3.10 or newer):

``` bash
uv sync
```

The `test`, `docs` and `dev` extras install the test runner, the
documentation tooling and the linters:

``` bash
uv sync --extra dev
```

## Profiling

The solves, time steps and runs (`GlobalModel.steady_state` and
`evolve`, `Fluid1D`’s Newton solves, the `step` and `run` of
`GasDynamics` and `DriftFluid2D`, `Neutralizer.solve`, …) carry
[scope-profiler](https://github.com/max-models/scope-profiler) regions
named `fluidplasma.<Class>.<method>`. They are off by default (a region
that is off costs about 0.1 µs per call); an application that profiles
itself turns them on with the opt-in tag `fluidplasma`:

``` python
import scope_profiler as sp

sp.setup(enable_tags=["fluidplasma"])  # or session(enable_tags=...)
```

or, without changing the code, `SCOPE_PROFILER_ENABLE_TAGS=fluidplasma`
or `scope-profiler run --enable-tag fluidplasma script.py`.

## Development

Formatting and linting use [ruff](https://docs.astral.sh/ruff/), type
checking [pyright](https://microsoft.github.io/pyright/), run by
[pre-commit](https://pre-commit.com/) and in CI:

``` bash
make lint     # the pre-commit hooks on every file, and pyright
make test     # pytest with coverage
```

Commit messages follow [Conventional
Commits](https://www.conventionalcommits.org/); see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Build docs

The documentation in `docs/` is an Astro + Starlight site: hand-written
pages, the notebooks in `tutorials/` executed and published as pages,
complete Python scripts in `examples/` published with their plots, and
the API reference generated from the docstrings with
[starlight-pydocs](https://ewels.github.io/starlight-pydocs/). It needs
Node 22 or newer.

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-examples    # run examples/*.py and publish their plots
make docs-dev         # live preview at http://localhost:4321/fluidplasma/
make docs-build       # the static site in docs/dist
```

## Build the README

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/):

``` bash
make readme
```

## Releases

Before merging a release to `main`, update the version in
`pyproject.toml`, `src/fluidplasma/__init__.py` and `CITATION.cff`
(including its release date), and add the release notes to
`CHANGELOG.md`. The push to `main` creates a GitHub release with a
`vX.Y.Z` tag and publishes the package to PyPI with trusted publishing
(OIDC). The one-time PyPI and GitHub configuration is described in the
[publishing
tutorial](https://max-models.github.io/fluidplasma/development/publishing/).
