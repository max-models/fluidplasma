"""Harris sheets in 3D: the 2D limit, oblique modes on patches, the diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("patchwork")

from patchwork import AMRHierarchy  # noqa: E402

from fluidplasma.mhd import MHD2D, harris_sheets, sheet_diagnostics  # noqa: E402
from fluidplasma.mhd3d import (  # noqa: E402
    CONSERVED_3D,
    MHD3D,
    harris_sheets_3d,
    sheet_diagnostics_3d,
)

BOX = ((0.0, 4.0), (0.0, 2.0), (0.0, 4.0))


def box_mesh(shape=(16, 16, 8), bounds=BOX, periodic=(True,) * 3) -> AMRHierarchy:
    return AMRHierarchy(shape, bounds=bounds, periodic=periodic)


@pytest.mark.slow
def test_sheets_uniform_along_z_follow_the_2d_model() -> None:
    options = {"width": 0.1, "perturbation": 0.05}
    solid = box_mesh((32, 32, 4), ((0, 4), (0, 2), (0, 0.5)))
    plane = AMRHierarchy((32, 32), bounds=BOX[:2], periodic=(True, True))
    model = MHD3D(solid, resistivity=4e-3)
    model.set_state(**harris_sheets_3d(solid, **options))
    flat = MHD2D(plane, resistivity=4e-3)
    flat.set_state(**harris_sheets(plane, **options))
    psi = [[sheet_diagnostics_3d(model)["psi"], sheet_diagnostics(flat)["psi"]]]
    while flat.time < 0.2:
        dt = min(model.stable_step(), 0.2 - flat.time)
        model.step(dt)
        flat.step(dt)
        psi.append([sheet_diagnostics_3d(model)["psi"], sheet_diagnostics(flat)["psi"]])
    psi = np.array(psi)
    change = np.max(np.abs(psi[:, 1] - psi[0, 1]))
    assert change > 1e-2 * psi[0, 1]
    assert np.max(np.abs(psi[:, 0] - psi[:, 1])) < 0.01 * change


def oblique_run(shape, levels: int) -> tuple[list[dict], MHD3D, int]:
    """An oblique mode, resonant inside the sheet (``B_x = -1/2`` there), to t = 0.7."""
    mode = (1, 1)
    mesh = box_mesh(shape)
    state = harris_sheets_3d(mesh, width=0.12, perturbation=0.03, modes=[mode])
    model = MHD3D(mesh, resistivity=1e-2, mean_field=(0.0, 0.0, 0.5))
    model.set_state(**state)

    def regrid():
        tags = model.current_tags(2.0, levels=levels)
        model.regrid(tags, buffer=1, max_patch_size=32)

    for _ in range(levels):
        regrid()
        model.set_state(**state)
    energy = model.totals()["energy"]
    history = [sheet_diagnostics_3d(model, [mode])]
    regrids = 0
    while model.time < 0.7:
        if levels and model.steps and model.steps % 10 == 0:
            regrid()
            regrids += 1
        model.step(min(model.stable_step(), 0.7 - model.time))
        if model.steps % 20 == 0 or model.time >= 0.7:
            assert abs(model.totals()["energy"] / energy - 1.0) < 1e-12
            assert model.divergence() < 1e-12
            assert model.composite_divergence() < 1e-12
    history.append(sheet_diagnostics_3d(model, [mode]))
    return history, model, regrids


@pytest.mark.slow
def test_an_oblique_mode_on_patches_follows_the_uniform_mesh() -> None:
    refined, model, regrids = oblique_run((16, 24, 8), 1)
    uniform, _, _ = oblique_run((32, 48, 16), 0)
    coarse, _, _ = oblique_run((16, 24, 8), 0)
    assert model.hierarchy.max_level == 1
    assert regrids >= 2
    assert refined[-1]["leaf_cells"] < 0.75 * uniform[-1]["leaf_cells"]
    start, end = (h["mode_energy"][0] for h in uniform)
    assert abs(end - start) > 0.2 * start
    assert abs(refined[-1]["mode_energy"][0] - end) < 0.1 * end
    # the patches matter: the base mesh alone does not get there
    assert abs(coarse[-1]["mode_energy"][0] - end) > 0.1 * end


def test_a_mode_uniform_along_z_is_the_seed_of_the_2d_sheets() -> None:
    options = {"width": 0.3, "beta": 0.4, "perturbation": 0.05}
    solid = harris_sheets_3d(box_mesh(), **options)
    plane = AMRHierarchy((16, 16), bounds=BOX[:2], periodic=(True, True))
    flat = harris_sheets(plane, **options)
    x, y, z = np.meshgrid(
        np.linspace(0, 4, 9), np.linspace(0, 2, 17), [0.0, 1.3], indexing="ij"
    )
    np.testing.assert_allclose(
        solid["vector_potential"][2](x, y, z),
        flat["vector_potential"](x, y),
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(solid["pressure"](x, y, z), flat["pressure"](x, y))


# the plane of the sheet lies between two cells, or in the middle of one
@pytest.mark.parametrize("ny", [64, 66])
@pytest.mark.parametrize("bounds", [BOX, ((0.1, 3.7), (-0.3, 1.4), (0.2, 1.3))])
def test_the_mode_energy_is_that_of_the_seed(bounds, ny) -> None:
    """``B_y = p kx sin(phase) exp(-(y / 2 w)^2)`` on both sheets, integrated by hand."""
    width, p = 0.1, 0.02
    mesh = box_mesh((32, ny, 16), bounds)
    model = MHD3D(mesh, mean_field=(0.0, 0.0, 0.3))
    model.set_state(
        **harris_sheets_3d(mesh, width=width, perturbation=p, modes=[(2, -1)])
    )
    found = sheet_diagnostics_3d(model, [(2, -1), (-2, 1), (2, 1), (1, 0)])
    lx, _, lz = (hi - lo for lo, hi in bounds)
    kx = 2.0 * np.pi * 2 / lx
    expected = 2 * 0.25 * (p * kx) ** 2 * np.sqrt(2.0 * np.pi) * width * lx * lz
    energies = found["mode_energy"]
    assert energies[0] == pytest.approx(expected, rel=0.03)
    assert energies[1] == pytest.approx(energies[0], rel=1e-12)
    assert max(energies[2:]) < 1e-20
    by = model.dataset()["magnetic_field_y"].values
    on_plane = by[:, [15, 16] if ny == 64 else [16]].mean(axis=1)
    flux = 0.5 * lx * np.mean(np.abs(on_plane))
    assert found["psi"] == pytest.approx(flux, rel=1e-12)
    # the mean over x and z of |sin| is 2 / pi, on the sheet's plane
    assert found["psi"] == pytest.approx(0.5 * lx * p * kx * 2 / np.pi, rel=0.04)


def test_the_diagnostics_on_patches_are_those_of_the_uniform_mesh() -> None:
    options = {"width": 0.12, "perturbation": 0.03, "modes": [(1, 1)]}
    mesh = box_mesh((16, 24, 8))
    mesh.add_patch(1, ((0, 32), (4, 20), (0, 16)))
    fine = box_mesh((32, 48, 16))
    results, leaves = [], []
    for hierarchy in (mesh, fine):
        model = MHD3D(hierarchy, mean_field=(0.0, 0.0, 0.5))
        model.set_state(**harris_sheets_3d(hierarchy, **options))
        results.append(sheet_diagnostics_3d(model, [(1, 1)]))
        leaves.append(model.leaf_values())
    # psi and the largest current are on the refined sheet
    assert results[0]["psi"] == pytest.approx(results[1]["psi"], rel=1e-12)
    assert results[0]["max_current"] == pytest.approx(
        results[1]["max_current"], rel=1e-12
    )
    # Ampere: the current of the plain sheet is 1 / width
    assert results[1]["max_current"] == pytest.approx(1.0 / 0.12, rel=0.1)
    refined = leaves[0]["level"] == 1
    assert refined.sum() == 32 * 16 * 16
    # the same values at the same points
    table = {
        point: value
        for *point, value in zip(
            *(leaves[1][k] for k in ("x", "y", "z", "magnetic_field_y")), strict=True
        )
        for point in [tuple(np.round(point, 9))]
    }
    points = zip(*(np.round(leaves[0][k][refined], 9) for k in "xyz"), strict=True)
    np.testing.assert_allclose(
        leaves[0]["magnetic_field_y"][refined],
        [table[tuple(point)] for point in points],
        atol=1e-13,
    )


@pytest.mark.parametrize("bounds", [BOX, ((0.1, 3.7), (-0.3, 1.4), (0.2, 1.3))])
@pytest.mark.parametrize("guide", [0.0, 0.7])
def test_the_sheets_are_periodic_and_in_balance(bounds, guide) -> None:
    mesh = box_mesh((16, 32, 8), bounds)
    model = MHD3D(mesh, mean_field=(0.0, 0.0, guide), resistivity=1e-3)
    beta = 0.3
    model.set_state(**harris_sheets_3d(mesh, width=0.12, beta=beta, perturbation=0.0))
    data = model.dataset()
    total = data.pressure + 0.5 * data.magnetic_field_x**2
    # B_x in a cell is the mean over it: second order in dy / width
    np.testing.assert_allclose(total.values, 0.5 * (1.0 + beta), atol=0.05)
    np.testing.assert_allclose(data.magnetic_field_z.values, guide, atol=1e-14)
    model.set_state(
        **harris_sheets_3d(mesh, width=0.12, perturbation=0.02, modes=[(1, 1), (2, -1)])
    )
    az = mesh.patches[0].field(model.potential[2]).local
    assert np.array_equal(az[0], az[-1])
    assert np.array_equal(az[:, 0], az[:, -1])
    start = model.totals()
    for _ in range(10):
        model.step()
    end = model.totals()
    for name in CONSERVED_3D:
        assert abs(end[name] - start[name]) < 1e-13 * start["energy"]


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_one_layer_of_cells_along_a_periodic_axis_is_refused(axis) -> None:
    """The halo is two cells wide and wraps once: refined patches would lose mass."""
    shape = tuple(1 if a == axis else 8 for a in range(3))
    with pytest.raises(ValueError, match=f"at least 2 base cells.*{'xyz'[axis]}"):
        MHD3D(box_mesh(shape))
    # an outflow axis has no such limit
    MHD3D(box_mesh(shape, periodic=tuple(a != axis for a in range(3))))


@pytest.mark.parametrize("levels", [0, 1])
def test_two_layers_of_cells_along_z_run_and_conserve(levels) -> None:
    mesh = box_mesh((16, 16, 2), ((0, 4), (0, 2), (0, 0.5)))
    model = MHD3D(mesh, mean_field=(0.0, 0.0, 0.5), resistivity=1e-3)
    state = harris_sheets_3d(mesh, width=0.12, perturbation=0.05)
    model.set_state(**state)
    if levels:
        model.regrid(model.current_tags(1.0, levels=1), buffer=1)
        model.set_state(**state)
    assert model.hierarchy.max_level == levels
    start = model.totals()
    for _ in range(10):
        model.step()
    end = model.totals()
    for name in CONSERVED_3D:
        assert abs(end[name] - start[name]) < 1e-13 * start["energy"]
    assert model.composite_divergence() < 1e-12


@pytest.mark.parametrize(
    ("shape", "mode", "message"),
    [
        ((16, 16, 1), (1, 1), "two cells per wavelength"),
        ((16, 16, 2), (1, -1), "two cells per wavelength"),
        ((16, 16, 8), (8, 0), "two cells per wavelength"),
        ((16, 16, 8), (1, 4), "two cells per wavelength"),
        ((16, 16, 8), (0, 1), "two integers"),
        ((16, 16, 8), (1, 0.5), "two integers"),
        ((16, 16, 8), (1.5, 0), "two integers"),
    ],
)
def test_modes_the_box_cannot_hold_are_refused(shape, mode, message) -> None:
    with pytest.raises(ValueError, match=message):
        harris_sheets_3d(box_mesh(shape), width=0.1, modes=[(1, 0), mode])


@pytest.mark.parametrize("mode", [(17, 1), (8, 1), (1, 9), (1, 4), (1.5, 1), (0, 1)])
def test_the_diagnostics_refuse_modes_the_finest_level_aliases(mode) -> None:
    mesh = box_mesh((16, 16, 8))
    model = MHD3D(mesh)
    model.set_state(**harris_sheets_3d(mesh, width=0.2, modes=[(1, 1)]))
    with pytest.raises(ValueError, match="two integers|two cells per wavelength"):
        sheet_diagnostics_3d(model, [(1, 1), mode])
    # a refined level resolves what the base level does not
    mesh.add_patch(1, ((0, 32), (4, 12), (0, 16)))
    fine = MHD3D(mesh, prefix="fine_")
    fine.set_state(**harris_sheets_3d(mesh, width=0.2, modes=[(1, 1)]))
    assert sheet_diagnostics_3d(fine, [(15, 7)])["mode_energy"][0] < 1e-6


@pytest.mark.parametrize("dimensions", [2, 3])
def test_the_potential_is_periodic_to_the_last_bit_in_any_box(dimensions) -> None:
    """The last node rounds to either side of the upper bound, by box and cell count."""
    rng = np.random.default_rng(1)
    cases = [((-0.6, 2.5), (-1.8, 0.0), 36, 12), ((0.0, 1.0), (0.0, 1.8), 8, 12)]
    cases.append(((1e6, 1e6 + 0.7), (-3e5, -3e5 + 0.3), 24, 20))
    for _ in range(60):
        (x0, y0), (lx, ly) = rng.uniform(-3, 3, 2).round(1), rng.uniform(0.3, 4, 2)
        nx, ny = (int(n) for n in rng.integers(4, 40, 2))
        cases.append(((x0, x0 + lx.round(1)), (y0, y0 + ly.round(1)), nx, ny))
    rounded = 0
    for x_box, y_box, nx, ny in cases:
        length = y_box[1] - y_box[0]
        options = {"width": 0.06 * length, "perturbation": 0.02}
        if dimensions == 3:
            mesh = box_mesh((nx, ny, 4), (x_box, y_box, (0.0, 1.0)))
            model = MHD3D(mesh)
            model.set_state(**harris_sheets_3d(mesh, modes=[(1, 1)], **options))
            name = model.potential[2]
        else:
            mesh = AMRHierarchy((nx, ny), (x_box, y_box), periodic=(True, True))
            model = MHD2D(mesh)
            model.set_state(**harris_sheets(mesh, noise=0.01, **options))
            name = model.potential
        az = mesh.patches[0].field(name).local
        assert np.array_equal(az[0], az[-1]) and np.array_equal(az[:, 0], az[:, -1])
        last = y_box[0] + ny * (length / ny)
        rounded += np.mod(last - y_box[0], length) != 0.0
    assert rounded >= 3  # some of the boxes are of the kind that needs care


def test_the_leaf_values_are_the_fields_of_a_uniform_level() -> None:
    """Every variable in its place, and ``|J|`` against the curl of the field."""
    mesh = box_mesh((16, 12, 8))
    model = MHD3D(mesh, mean_field=(0.0, 0.0, 0.5))
    state = harris_sheets_3d(
        mesh, width=0.3, perturbation=0.05, modes=[(1, 1), (2, 0), (1, -2)]
    )
    k = np.pi / 2
    state["density"] = lambda x, y, z: 1.0 + 0.1 * np.sin(k * x)
    state["velocity"] = (
        lambda x, y, z: 0.1 * np.cos(k * z),
        lambda x, y, z: 0.2 * np.cos(k * x),
        lambda x, y, z: 0.3 * np.sin(k * z),
    )
    model.set_state(**state)
    leaf, data = model.leaf_values(), model.dataset()
    order = np.lexsort((leaf["z"], leaf["y"], leaf["x"]))
    fields = [data[f"magnetic_field_{a}"].values for a in "xyz"]
    for name in ("density", "pressure", *(f"velocity_{a}" for a in "xyz")):
        np.testing.assert_allclose(
            leaf[name][order], data[name].values.ravel(), rtol=0, atol=1e-13
        )
    for a, field in zip("xyz", fields, strict=True):
        np.testing.assert_allclose(
            leaf[f"magnetic_field_{a}"][order], field.ravel(), rtol=0, atol=1e-13
        )

    def slope(field, axis):
        step = mesh.spacing(0)[axis]
        return (np.roll(field, -1, axis) - np.roll(field, 1, axis)) / (2 * step)

    current = np.sqrt(
        sum(
            (
                slope(fields[(c + 2) % 3], (c + 1) % 3)
                - slope(fields[(c + 1) % 3], (c + 2) % 3)
            )
            ** 2
            for c in range(3)
        )
    )
    np.testing.assert_allclose(leaf["current"][order], current.ravel(), atol=1e-12)
    found = sheet_diagnostics_3d(model)
    assert found["max_current"] == pytest.approx(current.max(), rel=1e-12)
    # the flux differs from plane to plane: the mean over z
    on_plane = fields[1][:, [2, 3]].mean(axis=1)
    planes = 0.5 * 4.0 * np.mean(np.abs(on_plane), axis=0)
    assert np.ptp(planes) > 0.01 * planes.mean()
    assert found["psi"] == pytest.approx(planes.mean(), rel=1e-12)


def test_the_largest_modes_the_base_level_resolves_are_accepted() -> None:
    harris_sheets_3d(box_mesh((16, 16, 8)), width=0.1, modes=[(7, 3), (-7, -3)])


@pytest.mark.parametrize("width", [0.0, -0.1, np.nan, np.inf])
def test_the_sheets_need_a_positive_width(width) -> None:
    with pytest.raises(ValueError, match="width"):
        harris_sheets_3d(box_mesh(), width=width)


def test_the_sheets_need_a_periodic_3d_box() -> None:
    with pytest.raises(ValueError, match="3D hierarchy"):
        harris_sheets_3d(AMRHierarchy((8, 8), periodic=(True, True)), width=0.1)
    for axis in range(3):
        periodic = tuple(a != axis for a in range(3))
        with pytest.raises(ValueError, match="periodic along all"):
            harris_sheets_3d(box_mesh(periodic=periodic), width=0.1)
