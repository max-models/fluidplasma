"""`Fluid` on 3D (and 1D) patchwork hierarchies: the 2D and 1D limits, conservation
across levels, ambipolar diffusion against its closed form, refined patches.

The cross sections and mobilities are synthetic (as in ``test_fluid2d.py``).
"""

from __future__ import annotations

import numpy as np
import pytest
from globalplasma import ELECTRON, Reaction, Species
from plasmacoll import CrossSection
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from scipy.optimize import brentq
from scipy.special import erf

from fluidplasma.fluid1d import Fluid1D, FluidSpecies
from fluidplasma.spatial import Fluid, PatchGrid, PlasmaRegion

patchwork = pytest.importorskip("patchwork")

E = ELEMENTARY_CHARGE
H2_ION = Species.atomic("H2+", 2.016, 1)
ARGON_ION = Species.atomic("Ar+", 39.948, 1)
IONIZATION = Reaction.from_cross_section(
    ("e", "Ar"),
    ("e", "e", "Ar+"),
    CrossSection.constant(2e-20, threshold=15.76),
    ELECTRON_MASS,
    electron_energy_loss=15.76,
)
TE, TG, MU_E, MU_I = 4.0, 0.05, 2.0e4, 1.0e3
D_A = MU_I * MU_E * (TE + TG) / (MU_I + MU_E)  # ambipolar diffusion [m^2/s]
SIZE = 0.1


def levels_of(grid: PatchGrid) -> np.ndarray:
    hierarchy = grid.hierarchy
    return np.array([hierarchy.patches[p].level for p in grid.cells.patch])


def argon_fluid(grid, **settings) -> Fluid:
    """Electrons with their energy, argon ions with inertia, ionization of the gas."""
    return Fluid(
        grid,
        [FluidSpecies(ELECTRON, 30.0), FluidSpecies(ARGON_ION, 0.1)],
        [IONIZATION],
        fixed={"Ar": 1e21},
        gas_temperature=0.025,
        **settings,
    )


def bump(*coordinates: np.ndarray) -> np.ndarray:
    """A Gaussian about ``(5, 4, ...)`` mm, 1 mm wide."""
    centre = (0.005, 0.004, 0.0045)
    squared = sum((c - m) ** 2 for c, m in zip(coordinates, centre, strict=False))
    return np.exp(-squared / 1e-5)


# --- the 2D and 1D limits -----------------------------------------------------------


def test_a_state_uniform_along_z_is_the_2d_one() -> None:
    """Refined patches in a cut and the same patches extruded along a periodic ``z``.

    The residual of a state uniform along ``z`` is the cut's to round-off (the faces
    normal to ``z`` carry nothing, and on the faces between levels the correction
    along ``z`` vanishes), and so is a backward Euler step to Newton's tolerance.
    """
    boxes = [[((0.003, 0.007), (0.002, 0.006))], [((0.004, 0.006), (0.003, 0.005))]]
    cut = PatchGrid.refined(((0.0, 0.01), (0.0, 0.008)), (5, 4), boxes, buffer=0)
    box = PatchGrid.refined(
        ((0.0, 0.01), (0.0, 0.008), (0.0, 1.0)),
        (5, 4, 1),
        [[(*b, (0.0, 1.0)) for b in level] for level in boxes],
        boundaries=("dirichlet", "dirichlet", "periodic"),
        buffer=0,
    )
    assert set(levels_of(box)) == set(levels_of(cut)) == {0, 1, 2}
    # every cell of the box is a cell of the cut, extruded (and cut along z)
    counterpart = cut.cells.locate(np.stack([box.x, box.y]))
    assert box.cells.sizes[:, :2] == pytest.approx(cut.cells.sizes[counterpart])
    assert box.size > cut.size

    def fluid(grid: PatchGrid) -> Fluid:
        return argon_fluid(grid, heating=2e4 * bump(grid.x, grid.y))

    def state(model: Fluid, te, phi) -> np.ndarray:
        x, y = model.grid.x, model.grid.y
        velocity = [3e2 * np.sin(4e2 * x), -2e2 * np.cos(5e2 * y), 0.0]
        density = 1e16 * bump(x, y) + 1e14
        return model.pack({"Ar+": density}, te, phi, {"Ar+": velocity[: model.ndim]})

    two, three = fluid(cut), fluid(box)
    vz = three._velocity_columns["Ar+"][2]
    keep = [c for c in range(three._nvar) if c != vz]
    dt = 1e-9
    start2 = state(two, 2.0 + bump(cut.x, cut.y), 10.0 * bump(cut.x, cut.y))
    start3 = state(three, 2.0 + bump(box.x, box.y), 10.0 * bump(box.x, box.y))
    r2 = two._residual(start2, 0.999 * start2, dt).reshape(-1, two._nvar)
    r3 = three._residual(start3, 0.999 * start3, dt).reshape(-1, three._nvar)
    assert r3[:, keep] == pytest.approx(r2[counterpart], rel=1e-9, abs=1e-12)
    assert np.max(np.abs(r3[:, vz])) < 1e-12

    new2, ok2 = two.step(state(two, 3.0, 15.0), dt)
    new3, ok3 = three.step(state(three, 3.0, 15.0), dt)
    assert ok2 and ok3
    after2, after3 = two.state(new2), three.state(new3)
    for name in ("e", "Ar+"):
        assert after3.densities[name] == pytest.approx(
            after2.densities[name][counterpart], rel=1e-8
        )
    assert after3.electron_temperature == pytest.approx(
        after2.electron_temperature[counterpart], rel=1e-8
    )
    assert after3.potential == pytest.approx(after2.potential[counterpart], rel=1e-8)
    assert np.max(np.abs(after3.velocities["Ar+"][2])) < 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("ndim", [1, 3])
def test_a_slab_is_fluid1d(ndim) -> None:
    """Fluid1D's discharge on a 1D hierarchy and on a 3D one uniform in y and z."""
    species = [FluidSpecies(ELECTRON, 1.0e3), FluidSpecies(ARGON_ION, 10.0)]
    settings = {"fixed": {"Ar": 1.0e21}, "gas_temperature": 0.025, "heating": 2.0e4}
    one = Fluid1D(species, [IONIZATION], 0.05, 60, **settings)
    guess = 1e15 * np.sin(np.pi * one.x / 0.05) + 1e12
    reference = one.steady_state(one.pack({"e": guess, "Ar+": guess}, 3.0, 0.0))
    if ndim == 1:
        hierarchy = patchwork.AMRHierarchy((60,), ((0.0, 0.05),))
    else:
        hierarchy = patchwork.AMRHierarchy(
            (60, 1, 1),
            ((0.0, 0.05), (0.0, 1.0), (0.0, 1.0)),
            periodic=(False, True, True),
        )
    slab = Fluid(hierarchy, species, [IONIZATION], potential="poisson", **settings)
    assert slab.ndim == ndim and slab.grid.coordinate_names == ("x", "y", "z")[:ndim]
    state = slab.steady_state(slab.pack({"e": guess, "Ar+": guess}, 3.0, 0.0))
    assert reference.converged and state.converged
    for name in ("e", "Ar+"):
        assert state.densities[name] == pytest.approx(
            reference.densities[name], rel=1e-10
        )
    assert state.electron_temperature == pytest.approx(
        reference.electron_temperature, rel=1e-10
    )
    assert state.potential == pytest.approx(reference.potential, abs=1e-9)
    energy = slab.energy_balance(state)
    assert energy["heating"] == pytest.approx(2.0e4 * 0.05)  # W per m^2 of the slab
    assert abs(sum(energy.values())) < 1e-10 * energy["heating"]
    dataset = state.to_dataset()
    assert set(dataset.coords) >= {"x", "species"}


def test_a_refined_1d_slab_conserves_particles_and_energy() -> None:
    """Two levels on a line: a face between levels is a point, the coarse cell's value."""
    grid = PatchGrid.refined(((0.0, 0.01),), (8,), [[((0.003, 0.006),)]])
    assert set(levels_of(grid)) == {0, 1}
    fluid = argon_fluid(grid, heating=1e4, potential="poisson")
    assert fluid._coarse_fine is not None and fluid._coarse_fine[2].shape[1] == 1
    n = 1e14 * bump(grid.x) + 1e12
    start = fluid.pack({"e": n, "Ar+": 1.1 * n}, 3.0, 0.0)
    dt = 1e-9
    new, ok = fluid.step(start, dt)
    assert ok
    before, after = fluid.state(start), fluid.state(new)
    balance = fluid.balance(after)
    for s in fluid.species:
        change = (
            after.total(after.densities[s.name])
            - before.total(before.densities[s.name])
        ) / dt
        gross = abs(change) + abs(balance[s.name]) + 1.0
        assert abs(change - balance[s.name]) < 1e-8 * gross, s.name


# --- conservation on refined 3D patches ---------------------------------------------


def three_levels() -> PatchGrid:
    """A 1 cm cube of 4^3 cells, two levels finer about an off-centre point."""
    return PatchGrid.refined(
        ((0.0, 0.01),) * 3,
        (4, 4, 4),
        [
            [((0.003, 0.007), (0.002, 0.006), (0.003, 0.006))],
            [((0.004, 0.006), (0.003, 0.005), (0.004, 0.005))],
        ],
        buffer=0,
    )


@pytest.mark.parametrize("closure", ["quasineutral", "poisson"])
def test_a_time_step_on_three_levels_conserves_particles_and_energy(closure) -> None:
    """Over a backward Euler step the totals change by the step times the balances."""
    grid = three_levels()
    assert set(levels_of(grid)) == {0, 1, 2}
    shape = bump(grid.x, grid.y, grid.z)
    if closure == "quasineutral":
        fluid = argon_fluid(grid, heating=2e4 * shape)
        velocity = (3e2 * np.sin(4e2 * grid.x), 0.0, -2e2 * np.cos(3e2 * grid.z))
        start = fluid.pack({"Ar+": 1e16 * shape + 1e14}, 3.0, 15.0, {"Ar+": velocity})
    else:
        fluid = argon_fluid(grid, heating=1e4 * shape, potential="poisson")
        n = 1e14 * shape
        start = fluid.pack({"e": n + 1e12, "Ar+": 1.1 * n + 1e12}, 3.0, 0.0)
    assert fluid._coarse_fine is not None and fluid._coarse_fine[2].shape[1] == 5
    dt = 1e-9
    new, ok = fluid.step(start, dt)
    assert ok
    before, after = fluid.state(start), fluid.state(new)
    balance = fluid.balance(after)
    for s in fluid.species:
        change = (
            after.total(after.densities[s.name])
            - before.total(before.densities[s.name])
        ) / dt
        gross = abs(change) + abs(balance[s.name]) + 1.0
        assert abs(change - balance[s.name]) < 1e-8 * gross, s.name
    energy = [
        1.5 * E * st.total(st.electron_density * st.electron_temperature)
        for st in (before, after)
    ]
    terms = fluid.energy_balance(after)
    change = (energy[1] - energy[0]) / dt
    assert abs(change - sum(terms.values())) < 1e-8 * max(
        abs(v) for v in terms.values()
    )


def test_the_faces_between_levels_cancel_to_round_off() -> None:
    """Whatever the state, the interior fluxes cancel in the sum over the cells."""
    grid = three_levels()
    fluid = argon_fluid(grid, heating=1e5)
    rng = np.random.default_rng(1)
    start = fluid.pack(
        {"Ar+": 1e16 * rng.uniform(0.2, 1.0, grid.size)},
        rng.uniform(2.0, 8.0, grid.size),
        rng.uniform(0.0, 30.0, grid.size),
        {"Ar+": tuple(rng.normal(0.0, 3e2, (3, grid.size)))},
    )
    densities, velocities, te, phi = fluid._unpack(start)
    interior, walls, _, momentum = fluid._transport(densities, velocities, te, phi)
    fluxes = {**interior, **{f"v{k}": momentum["Ar+"][0][k] for k in range(3)}}
    outflows = {**walls, **{f"v{k}": momentum["Ar+"][1][k] for k in range(3)}}
    for name, flux in fluxes.items():
        divergence = fluid._divergence(flux, outflows[name])
        total = float(divergence @ fluid.volumes)
        out = float(outflows[name] @ fluid._wall_area)
        gross = float(np.abs(flux) @ fluid._area)
        assert abs(total - out) < 1e-14 * gross, name


def test_a_linear_field_is_interpolated_exactly_along_the_faces() -> None:
    """The coarse value on a face between levels is exact for a linear field."""
    grid = three_levels()
    fluid = argon_fluid(grid)
    linear = 1.0 + 30.0 * grid.x - 50.0 * grid.y + 70.0 * grid.z
    low, high = fluid._sides(linear)
    faces = grid.transport_faces()
    # the middles of the faces: the finer cell's centre moved to the face
    finer = np.where(grid.cells.span[fluid._low] <= grid.cells.span[fluid._high], 0, 1)
    centres = grid.centres[np.where(finer == 0, fluid._low, fluid._high)]
    on_face = centres.copy()
    axis = fluid._axis
    rows = np.arange(axis.size)
    on_face[rows, axis] += np.where(finer == 0, fluid._delta_low, -fluid._delta_high)
    middle = 1.0 + on_face @ np.array([30.0, -50.0, 70.0])
    normal = np.array([30.0, -50.0, 70.0])[axis]
    assert faces.coarse_offset is not None and faces.coarse_offset.shape[1] == 2
    # the values sit on the line through the finer centre, at the cells' distances
    assert low == pytest.approx(middle - normal * fluid._delta_low, rel=1e-12)
    assert high == pytest.approx(middle + normal * fluid._delta_high, rel=1e-12)


# --- ambipolar diffusion in a box ----------------------------------------------------


def ambipolar_error(cells: int) -> float:
    """Ambipolar diffusion in a cube from a source of its fundamental mode.

    With the Bohm flux at the walls, ``-D_a n' = u_B n``, the mode
    ``cos(k x) cos(k y) cos(k z)`` with ``D_a k tan(k L / 2) = u_B`` from the middle is
    a steady state of the source ``S_0`` times it: ``n = S_0 / (3 D_a k^2)`` times the
    mode. First order, since the Bohm flux takes the wall cell's density.
    """
    u_b = np.sqrt(E * TE / H2_ION.mass)
    k = brentq(lambda k: D_A * k * np.tan(0.5 * k * SIZE) - u_b, 1e-6, 3.1 / SIZE)
    hierarchy = patchwork.AMRHierarchy((cells,) * 3, ((0.0, SIZE),) * 3)
    grid = PatchGrid(hierarchy)
    mode = np.prod(np.cos(k * (grid.centres - 0.5 * SIZE)), axis=1)
    source = 1e22 * mode
    fluid = Fluid(
        grid,
        [FluidSpecies(ELECTRON, MU_E), FluidSpecies(H2_ION, MU_I)],
        ions="drift-diffusion",
        electron_temperature=TE,
        gas_temperature=TG,
        sources={"e": source, "H2+": source},
    )
    exact = 1e22 / (3.0 * D_A * k**2) * mode
    state = fluid.steady_state(fluid.pack({"H2+": exact}, TE, 5 * TE))
    assert state.converged
    made = float(source @ fluid.volumes)
    for imbalance in fluid.balance(state).values():
        assert abs(imbalance) < 1e-12 * made
    return float(np.max(np.abs(state.densities["H2+"] / exact - 1.0)))


@pytest.mark.slow
def test_ambipolar_diffusion_in_a_box_converges_to_its_closed_form() -> None:
    """First order: 2.2 % on 8^3 cells, 1.2 % on 16^3."""
    coarse, fine = ambipolar_error(8), ambipolar_error(16)
    assert fine < 1.3e-2
    assert 1.6 < coarse / fine < 2.2


# --- a blob of plasma on refined patches ----------------------------------------------


def cube(base: int, *boxes: float) -> PatchGrid:
    """The cube of side :data:`SIZE`, refined about its middle by half-widths."""
    return PatchGrid.refined(
        ((0.0, SIZE),) * 3,
        (base,) * 3,
        [[((0.5 * SIZE - b, 0.5 * SIZE + b),) * 3] for b in boxes],
    )


def blob(grid: PatchGrid, width: float = 0.01, length: float = 5e-3) -> np.ndarray:
    """A Gaussian source at the middle, lost in the volume over ``length``.

    As ``test_fluid2d_patches.py``'s blob: isothermal electrons and drift-diffusion
    ions lost at ``nu = D_a / length^2``, a floor of 1 % of the peak source; the source
    is the exact mean of the Gaussian over every cell. Returns the steady density.
    """
    centres, sizes = grid.cells.centers, grid.cells.sizes
    mean = np.ones(grid.size)
    scale = np.sqrt(2.0) * width
    for axis in range(3):
        lower = (centres[:, axis] - 0.5 * sizes[:, axis] - 0.5 * SIZE) / scale
        upper = (centres[:, axis] + 0.5 * sizes[:, axis] - 0.5 * SIZE) / scale
        mean *= (
            0.5 * np.sqrt(np.pi) * scale * (erf(upper) - erf(lower)) / sizes[:, axis]
        )
    source = 1e22 * (mean + 1e-2)
    nu, partner = D_A / length**2, 1e20
    losses = [
        Reaction((name, "X"), ("X",), nu / partner, name=f"{name} loss")
        for name in ("e", "H2+")
    ]
    fluid = Fluid(
        grid,
        [FluidSpecies(ELECTRON, MU_E), FluidSpecies(H2_ION, MU_I)],
        losses,
        fixed={"X": partner},
        ions="drift-diffusion",
        electron_temperature=TE,
        gas_temperature=TG,
        sources={"e": source, "H2+": source},
    )
    guess = source / nu
    potential = TE * (5.0 + np.log(guess / guess.max()))  # Boltzmann electrons
    state = fluid.steady_state(
        fluid.pack({"H2+": guess}, TE, potential), dt=3e-11, max_dt=1e-6
    )
    assert state.converged
    made = float(source @ fluid.volumes)
    assert abs(fluid.balance(state)["H2+"]) < 1e-10 * made
    return state.densities["H2+"]


def on_cells(grid: PatchGrid, fine: PatchGrid, values: np.ndarray) -> np.ndarray:
    """The volume mean over the cells of ``grid`` of values on a finer ``fine``."""
    leaf = grid.cells.locate(fine.centres.T)
    volume = np.bincount(leaf, fine.cell_volumes, grid.size)
    return np.bincount(leaf, values * fine.cell_volumes, grid.size) / volume


def near_the_middle(grid: PatchGrid, half_width: float) -> np.ndarray:
    return np.all(np.abs(grid.centres - 0.5 * SIZE) < half_width, axis=1)


@pytest.mark.slow
def test_refined_patches_converge_with_the_uniform_fine_grid() -> None:
    """A smooth blob (width 1 cm, loss length 5 mm in a 10 cm cube).

    On 8^3 cells the peak is 35 % below that of 16^3; one level of patches over the
    blob gives the peak of 16^3 to 1e-4 and its density about the blob to 3e-4 of
    the peak (about 1e-4), with half its cells, where the base alone is off by 1.3 %.
    """
    coarse, fine, refined = cube(8), cube(16), cube(8, 0.025)
    assert set(levels_of(refined)) == {0, 1}
    assert refined.size < 0.5 * fine.size
    reference = blob(fine)
    peak = reference.max()
    density = blob(refined)
    assert density.max() == pytest.approx(peak, rel=1e-4)
    middle = near_the_middle(refined, 0.025)
    assert np.all(levels_of(refined)[middle] == 1)
    difference = np.abs(density - on_cells(refined, fine, reference)) / peak
    assert difference[middle].max() < 3e-4
    coarse_density = blob(coarse)
    assert coarse_density.max() < 0.7 * peak
    coarse_difference = np.abs(coarse_density - on_cells(coarse, fine, reference))
    coarse_middle = coarse_difference[near_the_middle(coarse, 0.025)] / peak
    assert coarse_middle.max() > 20.0 * difference[middle].max()


# --- the grid ---------------------------------------------------------------------


def test_a_region_in_3d_has_walls_on_its_faces() -> None:
    """A plasma cuboid inside a box of cells: its faces to the outside are walls."""
    simgeometry = pytest.importorskip("simgeometry")
    grid = PatchGrid.refined(((0.0, 0.01),) * 3, (6, 6, 6), [])
    region = PlasmaRegion([simgeometry.Cuboid((0.005,) * 3, (0.006, 0.006, 0.004))])
    fluid = argon_fluid(grid, region=region)
    assert fluid.size == 4 * 4 * 2  # cells of 1/6 cm with their centres inside
    walls = fluid.wall_faces
    # every face of the region's surface, none inside it
    a, b, c = 4 * 0.01 / 6, 4 * 0.01 / 6, 2 * 0.01 / 6
    assert walls["area"].sum() == pytest.approx(2 * (a * b + b * c + c * a), rel=1e-12)
    assert set(np.flatnonzero(region.wall_faces(grid))) == set(walls["cell"])


def test_patch_grids_in_3d() -> None:
    edges = np.linspace(0.0, 0.01, 9)
    stretched = np.array([0.0, 0.0025, 0.005, 0.00625, 0.0075, 0.01])
    grid = PatchGrid.from_edges(edges, edges, stretched)
    assert grid.ndim == 3 and grid.coordinate_names == ("x", "y", "z")
    assert np.sum(grid.cell_volumes) == pytest.approx(1e-6)
    assert grid.cells.sizes[:, 0].min() == pytest.approx(0.00125)
    k = grid.locate(0.002, 0.003, 0.004)
    assert np.all(
        np.abs(grid.centres[k] - [0.002, 0.003, 0.004]) <= 0.5 * grid.cells.sizes[k]
    )
    finer = grid.refined_where(grid.x < 0.003)
    assert finer.cells.sizes[finer.locate(0.001, 0.001, 0.001), 0] == pytest.approx(
        0.5 * grid.cells.sizes[grid.locate(0.001, 0.001, 0.001), 0]
    )
    assert set(grid.coordinates()) == {"x", "y", "z"}
    tagged = PatchGrid.refined(
        ((0.0, 1.0),) * 3, (4, 4, 4), lambda x, y, z, level: x + y + z < 1.0, levels=1
    )
    assert tagged.num_levels == 2
    with pytest.raises(ValueError, match="2D"):
        grid.curl(np.zeros(grid.size))
    with pytest.raises(ValueError, match="one to three"):
        PatchGrid.from_edges()
    with pytest.raises(ValueError, match="boundaries"):
        PatchGrid(grid.hierarchy, boundaries=("dirichlet", "dirichlet"))


def test_bad_3d_settings_are_refused() -> None:
    grid = PatchGrid.refined(((0.0, 0.01),) * 3, (2, 2, 2), [])
    with pytest.raises(ValueError, match="3 components"):
        argon_fluid(grid, electron_force=(0.0, 0.0))
    fluid = argon_fluid(grid, electron_force=(1e-20, 0.0, 0.0))
    assert len(fluid.electron_force) == 3
