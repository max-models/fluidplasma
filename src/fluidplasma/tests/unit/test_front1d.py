"""IonizationFront1D: the ion transport, the electrons, Poisson and the front tracker."""

import numpy as np
import pytest
import xarray as xr

from fluidplasma.driftfluid2d import EPSILON_0
from fluidplasma.front1d import IonizationFront1D, advect

E = 1.602176634e-19


def test_advect_periodic_conserves_and_shifts():
    """A periodic step conserves the content to round-off; a whole cell shift is exact."""
    rng = np.random.default_rng(1)
    f = rng.random((50, 3))
    speed = np.array([[1.0, -0.5, 0.25]])
    new, out = advect(f, speed, 0.4, 1.0, 0)
    assert np.allclose(new.sum(axis=0), f.sum(axis=0), rtol=1e-14)
    assert not out.any()
    shifted, _ = advect(f, np.array([[1.0, -1.0, 0.0]]), 1.0, 1.0, 0)
    assert np.allclose(shifted[:, 0], np.roll(f[:, 0], 1))
    assert np.allclose(shifted[:, 1], np.roll(f[:, 1], -1))
    assert np.allclose(shifted[:, 2], f[:, 2])


def test_advect_outflow_counts_what_leaves():
    """Along a bounded axis nothing enters, and what leaves is reported."""
    f = np.zeros((4, 20))
    f[:, -3:] = 1.0
    f[1, :3] = 2.0
    speed = np.array([[1.0], [-1.0], [0.5], [0.0]])
    new, out = advect(f, speed, 0.8, 1.0, 1, periodic=False)
    assert out.shape == (2, 4)
    assert np.allclose(new.sum(axis=1) + out.sum(axis=0), f.sum(axis=1), rtol=1e-14)
    assert out[1, 0] > 0.0 and out[0, 1] > 0.0 and not out[:, 3].any()
    assert np.all(new >= -1e-15)


def test_advect_rejects_a_large_courant_number():
    with pytest.raises(ValueError, match="Courant"):
        advect(np.ones((4, 1)), np.ones((1, 1)), 1.5, 1.0, 0)


def test_advect_is_second_order():
    """The unlimited scheme on a smooth wave (the method card's problem)."""
    errors = []
    for n in (32, 64, 128):
        h = 1.0 / n
        x = (np.arange(n) + 0.5) * h
        f = (1.0 + 0.5 * np.sin(2 * np.pi * x))[:, None]
        steps = round(0.5 / (0.25 * h))
        for _ in range(steps):
            f, _ = advect(f, np.ones((1, 1)), 0.25 * h, h, 0, limiter="none")
        exact = 1.0 + 0.5 * np.sin(2 * np.pi * (x - steps * 0.25 * h))
        errors.append(np.mean(np.abs(f[:, 0] - exact)))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(np.abs(orders - 2.0) < 0.2)


def test_uniform_plasma_stays_uniform():
    """A uniform plasma at rest is a steady state: no field, the density held."""
    model = IonizationFront1D.uniform(0.02, 64, velocity_cells=40)
    model.set_state(1e15)
    for _ in range(20):
        model.step()
    state = model.state()
    density = state.ion_density
    assert np.max(np.abs(state.potential)) < 1e-12
    assert np.ptp(density) / density.mean() < 1e-12
    assert density.mean() == pytest.approx(1e15, rel=1e-10)
    assert np.allclose(state.electron_density, density, rtol=1e-12)
    # the bulk ionization balances the axial loss
    assert model.bulk_ionization + state.ionization_frequency.mean() > 0
    assert (state.ionization_frequency * state.electron_density).sum() == pytest.approx(
        density.sum() / model.axial_loss_time, rel=1e-10
    )


@pytest.mark.parametrize("exchange", [0.0, 3e7])
def test_electron_jacobian_matches_finite_differences(exchange):
    """The Newton Jacobian is the derivative of the electrons: the loan, the ionization
    and the anode exchange included."""
    model = IonizationFront1D.uniform(
        0.04, 40, velocity_cells=20, anode_exchange=exchange
    )
    model.set_state(lambda y: 1e15 * (1 + 1.5 * np.exp(-(((y - 0.02) / 0.004) ** 2))))
    phi, total = model.phi, model.f.sum()
    assert phi.max() > 10.0  # a hump with loaned electrons
    electrons = model.electrons(phi, total)
    jacobian = model.electron_jacobian(electrons)
    start = int(electrons["start"])
    numeric = np.zeros_like(jacobian)
    for k in range(phi.size):
        d = np.zeros(phi.size)
        d[k] = 1e-5
        numeric[:, k] = (
            model.electrons(phi + d, total)["density"]
            - model.electrons(phi - d, total)["density"]
        ) / 2e-5
    keep = np.arange(phi.size) != start
    error = np.abs(jacobian - numeric)[:, keep].max() / np.abs(numeric).max()
    assert error < 1e-6


def test_poisson_holds_and_electrons_neutralize():
    """After a solve the discrete Poisson equation holds and the charge sums to zero."""
    model = IonizationFront1D.uniform(0.04, 80, velocity_cells=20)
    model.set_state(lambda y: 1e15 * (1 + np.exp(-(((y - 0.02) / 0.004) ** 2))))
    state = model.state()
    h = model.h
    phi = state.potential
    laplace = (np.roll(phi, -1) - 2 * phi + np.roll(phi, 1)) / h**2
    charge = E * (state.ion_density - state.electron_density)
    assert np.max(np.abs(-EPSILON_0 * laplace - charge)) < 1e-6 * np.max(np.abs(charge))
    assert abs(charge.sum()) < 1e-12 * E * state.ion_density.sum()
    assert phi.min() == 0.0


def test_linear_response_is_the_flux_closure():
    """A small ion wave without ionization: phi_k = e dn_k / (eps0 k^2 + e n0 / V_L).

    With no ionization the electron flux is uniform, so ``n_e = A / (1 - phi / V_L)``,
    whose linear part is the ``e n0 / V_L`` shielding of the flux relation.
    """
    n, length, n0, amplitude = 128, 0.04, 1e15, 1e-4
    layer = 100.0
    model = IonizationFront1D.uniform(
        length,
        n,
        velocity_cells=20,
        layer_voltage=layer,
        ionization_rate=lambda t: 0.0 * np.asarray(t),
    )
    k = 2 * np.pi * 3 / length
    model.set_state(lambda y: n0 * (1 + amplitude * np.cos(k * y)))
    phi = model.phi - model.phi.mean()
    k2 = (2 * np.sin(0.5 * k * model.h) / model.h) ** 2
    expected = E * n0 * amplitude / (EPSILON_0 * k2 + E * n0 / layer)
    measured = 2 * np.mean(phi * np.cos(k * model.y))
    assert measured == pytest.approx(expected, rel=1e-3)


def test_front_position_tracks_a_moving_maximum():
    """The tracker unwraps across the period and resolves sub-cell motion."""
    y = (np.arange(200) + 0.5) * 1e-3
    times = np.linspace(0.0, 1e-5, 11)
    speed = -9e3  # 9 cm in 10 us, across the seam of the 0.2 m period
    rows = []
    for t in times:
        centre = (0.15 + speed * t) % 0.2
        distance = (y - centre + 0.1) % 0.2 - 0.1
        rows.append(60 * np.exp(-((distance / 0.005) ** 2)))
    dataset = xr.Dataset(
        {"potential": (("time", "y"), np.array(rows))},
        coords={"time": times, "y": y},
    )
    position = IonizationFront1D.front_position(dataset)
    assert np.polyfit(times, position.values, 1)[0] == pytest.approx(speed, rel=1e-3)


def test_rejects_a_bounded_or_refined_domain():
    from patchwork import AMRHierarchy

    with pytest.raises(ValueError, match="periodic"):
        IonizationFront1D(AMRHierarchy((16,), ((0.0, 1.0),)))


def test_front_position_harmonic_follows_the_fundamental():
    """The crest of the fundamental moves with a travelling wave, harmonics aside."""
    y = (np.arange(100) + 0.5) * 1e-3
    times = np.linspace(0.0, 4e-6, 9)
    speed = -5e3
    rows = [
        np.cos(2 * np.pi * (y - 0.03 - speed * t) / 0.1)
        + 0.3 * np.cos(4 * np.pi * (y - 0.03 - speed * t) / 0.1)
        for t in times
    ]
    dataset = xr.Dataset(
        {"potential": (("time", "y"), np.array(rows))},
        coords={"time": times, "y": y},
    )
    position = IonizationFront1D.front_position(dataset, harmonic=True)
    assert position.values[0] == pytest.approx(0.03, rel=1e-9)
    assert np.polyfit(times, position.values, 1)[0] == pytest.approx(speed, rel=1e-9)


def test_run_records_and_holds_the_ion_content():
    """A short run of a seeded hump: the records, the held content, a retrograde start."""
    model = IonizationFront1D.uniform(0.04, 80, velocity_cells=60)
    model.set_state(lambda y: 1e15 * (1 + 1.5 * np.exp(-(((y - 0.02) / 0.004) ** 2))))
    content = model.f.sum()
    dataset = model.run(1e-6, every=2.5e-7)
    assert dataset.sizes == {"time": 5, "y": 80}
    assert np.allclose(np.diff(dataset.time.values), 2.5e-7, rtol=1e-9)
    assert dataset.attrs["layer_voltage"] == model.layer_voltage
    assert set(dataset.data_vars) >= {"potential", "ion_density", "electron_energy"}
    assert model.f.sum() == pytest.approx(content, rel=0.05)
    position = IonizationFront1D.front_position(dataset, harmonic=True)
    assert position.values[-1] < position.values[0]  # against E x B, toward -y
    assert model.newton_iterations > 0


def test_without_held_density_the_bulk_ionization_is_off():
    model = IonizationFront1D.uniform(0.02, 32, velocity_cells=20, hold_density=False)
    model.set_state(1e15)
    model.step()
    assert model.bulk_ionization == 0.0
    assert model.ionization_scale == 1.0


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"limiter": "superbee-ish"}, "limiter"),
        ({"cfl": 1.5}, "cfl"),
        ({"min_drift_fraction": 0.0}, "min_drift_fraction"),
        ({"velocity_cells": 2}, "velocity cells"),
        ({"anode_exchange": -1.0}, "anode_exchange"),
        ({"hump_height": 0.0}, "hump_height"),
        ({"rigid_hump": 60.0, "hump_height": 60.0}, "no hump_height"),
        ({"rigid_hump": 60.0, "hump_edge": 0.0}, "hump_edge"),
        ({"rigid_hump": 60.0, "hump_tracking": "gas"}, "hump_tracking"),
        ({"rigid_hump": 60.0, "hump_width": 0.019}, "fit in the period"),
    ],
)
def test_rejects_bad_options(options, error):
    with pytest.raises(ValueError, match=error):
        IonizationFront1D.uniform(0.02, 32, **options)


def test_rejects_a_bad_grid_or_density():
    with pytest.raises(ValueError, match="at least 8 cells"):
        IonizationFront1D.uniform(0.02, 4)
    model = IonizationFront1D.uniform(0.02, 32, velocity_cells=20)
    with pytest.raises(ValueError, match="not negative"):
        model.set_state(-1.0)


def test_newton_reports_non_convergence():
    model = IonizationFront1D.uniform(0.04, 40, velocity_cells=20)
    model.set_state(lambda y: 1e15 * (1 + 1.5 * np.exp(-(((y - 0.02) / 0.004) ** 2))))
    model.phi[:] = 0.0
    model._factorization = None
    with pytest.raises(RuntimeError, match="did not converge"):
        model.solve_potential(max_iterations=1)


def test_ion_acoustic_speed_of_the_closure():
    """Without ionization the closure is an electron fluid at the temperature ``V_L``:
    a standing wave oscillates at ``omega / k = sqrt(e V_L / M / (1 + k^2 lambda^2))``,
    ``lambda^2 = eps0 V_L / (e n0)``."""
    length, layer, n0 = 0.08, 100.0, 1e15
    model = IonizationFront1D.uniform(
        length,
        32,
        layer_voltage=layer,
        axial_loss_time=1e-3,
        ionization_rate=lambda t: 0.0 * np.asarray(t),
        velocity_cells=60,
    )
    k = 2 * np.pi / length
    model.set_state(lambda y: n0 * (1 + 1e-2 * np.cos(k * y)))
    dataset = model.run(7e-6, every=5e-8)
    amplitude = (dataset.ion_density.values * np.cos(k * dataset.y.values)).sum(axis=1)
    b = amplitude - amplitude.mean()
    t = dataset.time.values
    i = np.where(np.diff(np.sign(b)) != 0)[0]
    zeros = t[i] - b[i] * (t[i + 1] - t[i]) / (b[i + 1] - b[i])
    k2 = (2 * np.sin(0.5 * k * model.h) / model.h) ** 2
    speed = np.sqrt(
        E * layer / model.ion_mass / (1 + k2 * EPSILON_0 * layer / (E * n0))
    )
    assert zeros.size >= 3
    assert np.pi / np.mean(np.diff(zeros)) / k == pytest.approx(speed, rel=0.01)


@pytest.mark.slow
def test_anode_exchange_pins_the_hump_height():
    """The controller drives ``Delta phi`` to the target through ``nu_a``."""
    model = IonizationFront1D.uniform(
        0.04, 64, velocity_cells=60, hump_height=40.0, anode_exchange=3e7
    )
    model.set_state(lambda y: 1e15 * (1 + 1.5 * np.exp(-(((y - 0.02) / 0.004) ** 2))))
    model.run(15e-6, every=5e-6)
    assert model.phi.max() == pytest.approx(40.0, rel=0.05)
    assert model.anode_exchange > 0.0
    hot = IonizationFront1D.uniform(0.02, 32, velocity_cells=20, hump_height=40.0)
    assert hot.anode_exchange == pytest.approx(1.0 / hot.axial_loss_time)


def test_anode_exchange_cools_the_electrons():
    """The exchange relaxes the loaned energy toward ``W_b``."""
    energies = []
    for exchange in (0.0, 1e8):
        model = IonizationFront1D.uniform(
            0.04, 40, velocity_cells=20, anode_exchange=exchange
        )
        model.set_state(
            lambda y: 1e15 * (1 + 1.5 * np.exp(-(((y - 0.02) / 0.004) ** 2)))
        )
        energies.append(model.state().electron_energy.max())
    assert energies[1] < energies[0] - 5.0


def test_rigid_hump_potential():
    """The plateau: ``Delta phi`` at the centre, zero far off, wrapped across the period."""
    model = IonizationFront1D.uniform(0.08, 400, velocity_cells=20, rigid_hump=60.0)
    phi = model.rigid_potential(0.04)
    assert phi.max() == pytest.approx(60.0, rel=1e-3)
    assert phi.min() < 1e-6
    half = model.y[np.abs(phi - 30.0) < 3.0]  # the half-height points, w apart
    assert half.max() - half.min() == pytest.approx(0.01, abs=2 * model.h)
    assert np.allclose(model.rigid_potential(0.0), np.roll(phi, 200))
    with pytest.raises(ValueError, match="no rigid hump"):
        IonizationFront1D.uniform(0.02, 32).rigid_potential(0.01)


def test_rigid_hump_moves_by_its_production():
    """``"production"``: the speed is the production's offset over the hump per ``tau_x``."""
    model = IonizationFront1D.uniform(
        0.08, 200, velocity_cells=40, rigid_hump=60.0, anode_exchange=7.2e7
    )
    model.set_state(1e15, hump_position=0.04)
    dataset = model.run(1e-6, every=2.5e-7)
    assert model.newton_iterations == 0  # no Poisson
    assert np.isclose(model.phi.max(), 60.0, rtol=1e-3)
    position = dataset.hump_position.values
    speed = np.diff(position) / np.diff(dataset.time.values)
    el = model._electrons_cache
    xi = model._offsets(model.hump_position)
    weight = el["density"] * el["ionization"] * model.phi
    offset = (weight * xi).sum() / weight.sum()
    assert offset < 0.0  # on the edge the electrons enter
    # one step: the hump relaxes toward the centroid by 1 - exp(-dt / tau_x)
    before = model.hump_position
    dt = model.step()
    relax = 1.0 - np.exp(-dt / model.axial_loss_time)
    assert model.hump_position - before == pytest.approx(relax * offset, rel=1e-12)
    # the run: steady from the start at the offset per tau_x (the grid moves it by %)
    assert speed[-1] == pytest.approx(offset / model.axial_loss_time, rel=0.05)
    assert np.allclose(speed, speed[-1], rtol=0.02)


def test_rigid_hump_moves_with_its_ions():
    """``"ions"``: no ionization, ions offset to ``+y``: the hump follows them there."""
    options = {
        "velocity_cells": 20,
        "rigid_hump": 60.0,
        "hump_tracking": "ions",
        "ionization_rate": lambda temperature: 0.0 * temperature,
        "hold_density": False,
    }
    model = IonizationFront1D.uniform(0.08, 200, **options)
    model.set_state(
        lambda y: 1e15 * (1 + np.exp(-(((y - 0.042) / 0.003) ** 2))),
        hump_position=0.04,
    )
    model.step(1e-9)
    assert 0.0405 < model.hump_position < 0.0425
    still = IonizationFront1D.uniform(0.08, 200, **options)
    still.set_state(1e15, hump_position=0.04)
    still._move_hump(1e-9)  # a flat density has no centroid: the hump stays
    assert still.hump_position == 0.04
    still.run(2e-7)  # the ions roll off both slopes alike
    assert still.hump_position == pytest.approx(0.04, abs=1e-6 * still.h)  # stays


def test_without_rigid_hump_the_position_is_not_recorded():
    model = IonizationFront1D.uniform(0.02, 32, velocity_cells=20)
    model.set_state(1e15)
    assert np.isnan(model.run(1e-8).hump_position.values).all()
