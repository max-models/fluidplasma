"""MHD2D on refined and regridded patches, and with resistivity."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("patchwork")

from patchwork import AMRHierarchy  # noqa: E402

from fluidplasma.mhd import CONSERVED, MHD2D  # noqa: E402

AMPLITUDE = 0.1
K = 2.0 * np.pi


def alfven_along_x(n: int, levels: int) -> MHD2D:
    """A circularly polarised Alfvén wave along ``x`` on ``n x 4`` cells; ``v_A = 1``."""
    mesh = AMRHierarchy((n, 4), ((0.0, 1.0), (0.0, 4.0 / n)), periodic=(True, True))
    for level in range(1, levels + 1):
        r = 2**level
        mesh.add_patch(level, ((n * r // 4, 3 * n * r // 4), (0, 4 * r)))
    model = MHD2D(mesh, mean_field=(1.0, 0.0), limiter="none")
    model.set_state(
        1.0,
        (
            0.0,
            lambda x, y: -AMPLITUDE * np.sin(K * x),
            lambda x, y: -AMPLITUDE * np.cos(K * x),
        ),
        0.1,
        vector_potential=lambda x, y: AMPLITUDE * np.cos(K * x) / K,
        bz=lambda x, y: AMPLITUDE * np.cos(K * x),
    )
    return model


def alfven_error(n: int, levels: int) -> float:
    model = alfven_along_x(n, levels)
    model.run(0.5)
    leaf = model.leaf_values()
    exact = AMPLITUDE * np.sin(K * (leaf["x"] - 0.5))
    return float(np.mean(np.abs(leaf["magnetic_field_y"] - exact)))


def test_the_alfven_wave_converges_at_second_order_across_a_refined_patch() -> None:
    errors = np.array([alfven_error(n, 1) for n in (16, 32)])
    assert np.log2(errors[0] / errors[1]) > 1.85
    # the patch makes the wave more accurate, not less
    assert errors[1] < alfven_error(32, 0)


def orszag_tang(n: int, **options) -> MHD2D:
    mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), periodic=(True, True))
    model = MHD2D(mesh, **options)
    model.set_state(
        25.0 / (36.0 * np.pi),
        (lambda x, y: -np.sin(K * y), lambda x, y: np.sin(K * x), 0.0),
        5.0 / (12.0 * np.pi),
        vector_potential=lambda x, y: (
            (np.cos(2 * K * x) / (2 * K) + np.cos(K * y) / K) / np.sqrt(4 * np.pi)
        ),
        bz=lambda x, y: 0.1 * np.cos(K * x),
    )
    return model


def test_regrids_conserve_and_keep_the_field_divergence_free() -> None:
    model = orszag_tang(16, resistivity=1e-3)
    start = model.totals()
    for _ in range(3):
        before = model.totals()
        model.regrid(model.current_tags(0.1, levels=2), max_patch_size=16)
        after = model.totals()
        for name in CONSERVED:
            assert abs(after[name] - before[name]) < 1e-14
        assert model.composite_divergence() < 1e-12
        for _ in range(4):
            model.step()
    assert model.hierarchy.max_level == 2
    end = model.totals()
    for name in CONSERVED:
        assert abs(end[name] - start[name]) < 1e-13
    assert model.divergence() < 1e-12
    assert model.composite_divergence() < 1e-12
    leaf = model.leaf_values()
    assert np.all(leaf["pressure"] > 0) and np.all(leaf["density"] > 0)
    assert np.unique(leaf["level"]).max() == 2


def test_the_leaf_values_are_those_of_a_uniform_level() -> None:
    model = orszag_tang(16)
    leaf = model.leaf_values()
    data = model.dataset()
    order = np.lexsort((leaf["y"], leaf["x"]))
    np.testing.assert_allclose(
        leaf["density"][order], data["density"].values.ravel(), rtol=1e-14
    )
    np.testing.assert_allclose(
        leaf["magnetic_field_y"][order],
        data["magnetic_field_y"].values.ravel(),
        rtol=1e-14,
        atol=1e-15,
    )


@pytest.mark.parametrize("levels", [0, 1])
def test_resistivity_damps_the_field_at_the_diffusion_rate(levels) -> None:
    n, eta, amp = 16, 0.02, 1e-3
    mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), periodic=(True, True))
    if levels:
        mesh.add_patch(1, ((n // 2, 3 * n // 2), (n // 2, 3 * n // 2)))
    model = MHD2D(mesh, resistivity=eta, limiter="none")
    model.set_state(
        1.0,
        (0.0, 0.0, 0.0),
        1.0,
        vector_potential=lambda x, y: amp * np.cos(K * x) / K,
        bz=lambda x, y: amp * np.cos(K * y),
    )
    start = model.totals()
    model.run(0.25)
    leaf = model.leaf_values()
    decay = np.exp(-eta * K * K * model.time)
    by = np.mean(np.abs(leaf["magnetic_field_y"] - amp * np.sin(K * leaf["x"]) * decay))
    bz = np.mean(np.abs(leaf["magnetic_field_z"] - amp * np.cos(K * leaf["y"]) * decay))
    # second order on one level and, with the quadratic halos of the potential, on
    # the refined mesh too (bilinear halos: 4.3e-3, first order at the edge)
    assert by < (3.6e-3 if levels else 3e-3) * amp * decay
    assert bz < 4e-3 * amp * decay
    # Ohmic heating stays in the energy
    assert abs(model.totals()["energy"] - start["energy"]) < 1e-12


def test_the_step_keeps_within_the_diffusion_limit() -> None:
    mesh = AMRHierarchy((16, 16), ((0.0, 1.0), (0.0, 1.0)), periodic=(True, True))
    model = MHD2D(mesh, resistivity=1.0)
    model.set_state(1.0, (0.0, 0.0, 0.0), 1e-3)
    dx = 1.0 / 16
    assert model.stable_step() == pytest.approx(model.cfl * 0.5 / (2.0 / dx**2))


def test_a_negative_resistivity_is_refused() -> None:
    mesh = AMRHierarchy((8, 8), periodic=(True, True))
    with pytest.raises(ValueError, match="resistivity"):
        MHD2D(mesh, resistivity=-1.0)


def test_reconnection_on_patches_follows_the_uniform_mesh() -> None:
    from fluidplasma.mhd import harris_sheets, sheet_diagnostics

    def run(shape, levels):
        mesh = AMRHierarchy(shape, bounds=((0, 4), (0, 2)), periodic=(True, True))
        state = harris_sheets(mesh, width=0.1, perturbation=0.05)
        model = MHD2D(mesh, resistivity=4e-3)
        model.set_state(**state)
        for _ in range(levels):
            model.regrid(model.current_tags(0.5, levels=levels), buffer=1)
            model.set_state(**state)
        first = sheet_diagnostics(model)
        while model.time < 0.2:
            if levels and model.steps % 5 == 0:
                model.regrid(model.current_tags(0.5, levels=levels), buffer=1)
            model.step(min(model.stable_step(), 0.2 - model.time))
        return first, sheet_diagnostics(model), model

    first, refined, model = run((32, 16), 1)
    start, uniform, _ = run((64, 32), 0)
    assert model.hierarchy.max_level == 1
    assert refined["leaf_cells"] < 0.75 * uniform["leaf_cells"]
    # one X-point and one island per sheet from the longest mode
    assert (first["o_points"], first["x_points"]) == (1, 1)
    assert abs(first["psi"] - start["psi"]) < 1e-3 * start["psi"]
    # the flux changes (the perturbed sheet relaxes, then tears), alike on both meshes
    change = abs(uniform["psi"] - start["psi"])
    assert change > 1e-2 * start["psi"]
    assert abs(refined["psi"] - uniform["psi"]) < 0.05 * change


@pytest.mark.parametrize("levels", [0, 1])
def test_wide_harris_sheets_conserve_across_the_periodic_faces(levels) -> None:
    """The sheets' tails reach the edge of the box: the potential must still be periodic."""
    from fluidplasma.mhd import harris_sheets

    mesh = AMRHierarchy((32, 16), bounds=((0, 4), (0, 2)), periodic=(True, True))
    state = harris_sheets(mesh, width=0.12, perturbation=0.05, noise=0.01)
    x = np.linspace(0.0, 4.0, 33)
    potential = state["vector_potential"]
    y = np.linspace(0.0, 2.0, 17)
    assert np.array_equal(potential(x, 0.0 * x), potential(x, 0.0 * x + 2.0))
    assert np.array_equal(potential(0.0 * y, y), potential(0.0 * y + 4.0, y))
    # and it is smooth there: the field on both sides of the face is the same
    step = np.array([1e-4])
    above = potential(step, step) - potential(step, 0.0 * step)
    below = potential(step, 0.0 * step) - potential(step, 2.0 - step)
    assert above == pytest.approx(below, rel=1e-3)
    model = MHD2D(mesh, resistivity=1e-3)
    model.set_state(**state)
    if levels:
        model.regrid(model.current_tags(0.1, levels=levels), buffer=1)
        assert model.hierarchy.max_level == levels
        model.set_state(**state)
    start = model.totals()
    for _ in range(20):
        model.step()
    end = model.totals()
    for name in CONSERVED:
        assert abs(end[name] - start[name]) < 1e-13 * start["energy"]


@pytest.mark.parametrize(
    "bounds", [((0.1, 3.7), (-0.3, 1.4)), ((0.0, 1.0), (0.0, 1.0 / 3.0))]
)
def test_harris_sheets_conserve_in_a_box_of_any_place_and_size(bounds) -> None:
    from fluidplasma.mhd import harris_sheets

    mesh = AMRHierarchy((32, 16), bounds=bounds, periodic=(True, True))
    height = bounds[1][1] - bounds[1][0]
    model = MHD2D(mesh, resistivity=1e-4)
    model.set_state(
        **harris_sheets(
            mesh, width=0.06 * height, perturbation=0.02 * height, noise=0.01 * height
        )
    )
    potential = mesh.patches[0].field(model.potential).local
    assert np.array_equal(potential[0], potential[-1])
    assert np.array_equal(potential[:, 0], potential[:, -1])
    start = model.totals()
    for _ in range(20):
        model.step()
    end = model.totals()
    for name in CONSERVED:
        assert abs(end[name] - start[name]) < 1e-13 * start["energy"]


@pytest.mark.parametrize("width", [0.03, 0.12, 0.3, 1.0, 4.0])
def test_harris_sheets_of_any_width_are_periodic_and_in_balance(width) -> None:
    from fluidplasma.mhd import harris_sheets

    mesh = AMRHierarchy((32, 16), bounds=((0, 4), (0, 2)), periodic=(True, True))
    beta, h = 0.2, 1e-5

    def slope(function, y):  # inside the box, not across its edge
        x = np.full_like(y, 0.7)
        return (function(x, y + h) - function(x, y - h)) / (2 * h)

    # no jump across the periodic face, with the seed too: the second difference of a
    # smooth potential is h^2 times its curvature
    seeded = harris_sheets(mesh, width=width, beta=beta, perturbation=0.05, noise=0.01)
    potential = seeded["vector_potential"]
    x = np.linspace(0.0, 4.0, 9)
    second = (
        potential(x, 0.0 * x + h)
        - 2.0 * potential(x, 0.0 * x)
        + potential(x, 0.0 * x + 2.0 - h)
    )
    curvature = 1.0 / width + 0.1 / width**2
    assert np.max(np.abs(second)) < h**2 * curvature + 1e-14
    # p + B_x^2 / 2 = (1 + beta) / 2 without it, B_x from the potential
    plain = harris_sheets(mesh, width=width, beta=beta, perturbation=0.0)
    y = np.linspace(0.01, 1.99, 199)
    bx = slope(plain["vector_potential"], y)
    total = plain["pressure"](0.0 * y, y) + 0.5 * bx**2
    np.testing.assert_allclose(total, 0.5 * (1 + beta), atol=1e-6)


@pytest.mark.parametrize("width", [0.0, -0.1, np.nan, np.inf])
def test_a_harris_sheet_needs_a_positive_width(width) -> None:
    from fluidplasma.mhd import harris_sheets

    mesh = AMRHierarchy((8, 8), periodic=(True, True))
    with pytest.raises(ValueError, match="width"):
        harris_sheets(mesh, width=width)


def test_a_very_thin_harris_sheet_is_finite() -> None:
    from fluidplasma.mhd import harris_sheets

    mesh = AMRHierarchy((32, 16), bounds=((0, 4), (0, 2)), periodic=(True, True))
    state = harris_sheets(mesh, width=0.002)  # cosh(y / width) overflows
    y = np.linspace(0.0, 2.0, 9)
    assert np.all(np.isfinite(state["vector_potential"](0.0 * y, y)))
    # the balance at beta = 0.2: 0.6 in the sheets, 0.1 away from them
    np.testing.assert_allclose(
        state["pressure"](0.0 * y, y)[[0, 2, 4, 6]], [0.1, 0.6, 0.1, 0.6], atol=1e-12
    )


@pytest.mark.slow
def test_several_plasmoids_on_patches_follow_the_uniform_mesh() -> None:
    """Above the plasmoid threshold (S = 2e4): islands that move, across many regrids."""
    from fluidplasma.mhd import harris_sheets, sheet_diagnostics

    def run(shape, levels):
        mesh = AMRHierarchy(shape, bounds=((0, 4), (0, 2)), periodic=(True, True))
        state = harris_sheets(mesh, width=0.06, perturbation=0.02, noise=0.02)
        model = MHD2D(mesh, resistivity=2e-4)
        model.set_state(**state)

        def regrid():
            tags = model.current_tags(0.08, levels=levels)
            model.regrid(tags, buffer=2, max_patch_size=32)

        for _ in range(levels):
            regrid()
            model.set_state(**state)
        energy = model.totals()["energy"]
        history = [sheet_diagnostics(model)]
        for output in np.arange(1, 5) * 0.25:
            while model.time < output * (1 - 1e-12):
                if levels and model.steps % 10 == 0:
                    regrid()
                model.step(min(model.stable_step(), output - model.time))
            history.append(sheet_diagnostics(model))
            assert abs(model.totals()["energy"] / energy - 1.0) < 1e-13
            assert model.divergence() < 1e-12
            assert model.composite_divergence() < 1e-12
        return history, model

    refined, model = run((32, 16), 2)
    uniform, _ = run((128, 64), 0)
    assert model.hierarchy.max_level == 2
    assert refined[-1]["leaf_cells"] < 0.75 * uniform[-1]["leaf_cells"]
    psi = np.array([[h["psi"] for h in run] for run in (refined, uniform)])
    islands = np.array([[h["o_points"] for h in run] for run in (refined, uniform)])
    assert islands[1].min() >= 3
    assert np.max(np.abs(islands[0] - islands[1])) <= 1
    change = np.max(np.abs(psi[1] - psi[1, 0]))
    assert change > 0.1 * psi[1, 0]
    assert np.max(np.abs(psi[0] - psi[1])) < 0.05 * change


def _refined_decay_error(n: int) -> float:
    eta, amp = 0.02, 1e-3
    mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), periodic=(True, True))
    mesh.add_patch(1, ((n // 2, 3 * n // 2), (n // 2, 3 * n // 2)))
    model = MHD2D(mesh, resistivity=eta, limiter="none")
    model.set_state(
        1.0,
        (0.0, 0.0, 0.0),
        1.0,
        vector_potential=lambda x, y: amp * np.cos(K * x) / K,
    )
    model.run(0.25)
    leaf = model.leaf_values()
    decay = np.exp(-eta * K * K * model.time)
    exact = amp * np.sin(K * leaf["x"]) * decay
    return float(np.mean(np.abs(leaf["magnetic_field_y"] - exact)) / (amp * decay))


@pytest.mark.slow
def test_resistive_decay_converges_at_second_order_across_a_coarse_fine_edge() -> None:
    """The quadratic halos of the potential keep the current at the edge accurate."""
    coarse, fine = _refined_decay_error(16), _refined_decay_error(32)
    assert np.log2(coarse / fine) > 1.8
