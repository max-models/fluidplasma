"""Tests of the drift fluid coupled to the gas dynamics."""

import numpy as np
import pytest
from gasdynamics import ARGON_MASS, Boundary, GasDynamics

from fluidplasma import DriftFluid2D
from fluidplasma.driftfluid2d import exponential_field
from fluidplasma.gas_coupling import GasCoupledDriftFluid, GasWindow

BOLTZMANN = 1.380649e-23
GAP, PERIOD, PRESSURE = 0.02, 0.08, 0.6


def plasma(nx=12, ny=4, **options):
    """A coarse version of Boeuf's DC magnetron plane."""
    return DriftFluid2D(
        length_x=GAP,
        length_y=PERIOD,
        nx=nx,
        ny=ny,
        voltage=260.0,
        magnetic_field=exponential_field(0.12, 0.3 * GAP),
        gas_density=PRESSURE / (BOLTZMANN * 300.0),
        electron_temperature=None,
        cathode_current_density=0.03,
        **options,
    )


def gas(nx=12, ny=None, right=None, **options):
    """Argon at the plasma's pressure, a wall at the target (1D, or 2D with ``ny``)."""
    model = GasDynamics.uniform(
        GAP,
        nx,
        cells_y=ny,
        width=options.pop("width", PERIOD),
        boundaries={
            "x_lower": Boundary.wall(300.0),
            "x_upper": right or Boundary.wall(300.0),
        },
        **options,
    )
    model.set_uniform(PRESSURE, 300.0)
    return model


def _outflow_left():
    model = GasDynamics.uniform(
        GAP,
        12,
        boundaries={"x_lower": Boundary.outflow(), "x_upper": Boundary.outflow()},
    )
    model.set_uniform(PRESSURE, 300.0)
    return model


def test_grids_must_match():
    with pytest.raises(ValueError, match="length_x and nx"):
        GasCoupledDriftFluid(plasma(), gas(nx=10), window=1e-7)
    with pytest.raises(ValueError, match="plasma's ny"):
        GasCoupledDriftFluid(plasma(ny=4), gas(ny=3), window=1e-7)
    with pytest.raises(ValueError, match="length_y"):
        GasCoupledDriftFluid(plasma(ny=4), gas(ny=4, width=0.5 * PERIOD), window=1e-7)
    with pytest.raises(ValueError, match="uniform 1D or 2D"):
        model = gas()
        model.hierarchy.add_patch(1, ((0, 4),))
        GasCoupledDriftFluid(plasma(), model, window=1e-7)
    with pytest.raises(ValueError, match="window"):
        GasCoupledDriftFluid(plasma(), gas(), window=0.0)
    with pytest.raises(ValueError, match="wall at the target"):
        GasCoupledDriftFluid(plasma(), _outflow_left(), window=1e-7)


def test_refill_handed_to_the_gas_model():
    model = plasma(refill_rate=2e4)
    GasCoupledDriftFluid(model, gas(), window=1e-7)
    assert model.refill_rate == 0.0


@pytest.mark.slow
def test_the_gas_loses_what_the_plasma_ionizes():
    """Closed gas, no return: the argon lost is the ionization recorded, to rounding."""
    coupled = GasCoupledDriftFluid(plasma(), gas(), window=5e-8, return_ions=False)
    before = coupled.gas.totals()["gas"] / ARGON_MASS
    state = coupled.plasma.initial_state(1.0e16, electron_temperature=5.0)
    state, _ = coupled.run(state, 1.5e-7)
    after = coupled.gas.totals()["gas"] / ARGON_MASS
    ionized = np.sum(coupled.record.ionized)
    assert ionized > 0.0
    assert before - after == pytest.approx(ionized, rel=1e-9)
    assert len(coupled.record.time) == 3
    assert np.allclose(state.gas_density, coupled.gas_number())


def test_returned_ions_go_back_into_the_gas():
    """With the return the gas loses the ionization less what the target sends back."""
    coupled = GasCoupledDriftFluid(plasma(), gas(), window=5e-8, ion_exchange=True)
    before = coupled.gas.totals()["gas"] / ARGON_MASS
    state = coupled.plasma.initial_state(1.0e16, electron_temperature=5.0)
    coupled.run(state, 1.0e-7)
    after = coupled.gas.totals()["gas"] / ARGON_MASS
    record = coupled.record.as_arrays()
    assert record["returned"].sum() > 0.0
    assert before - after == pytest.approx(
        record["ionized"].sum() - record["returned"].sum(), rel=1e-6
    )


def test_two_dimensional_gas():
    coupled = GasCoupledDriftFluid(plasma(ny=4), gas(ny=4), window=5e-8)
    state = coupled.plasma.initial_state(1.0e16, electron_temperature=5.0)
    state, gas_state = coupled.run(state, 5e-8)
    assert gas_state.gas_number.shape == (12, 4)
    assert np.allclose(state.gas_density, gas_state.gas_number)
    assert gas_state.gas_number.min() < PRESSURE / (BOLTZMANN * 300.0)


# -- the gas side of a window coupling, alone ----------------------------------------


def test_gas_window_checks_its_inputs():
    with pytest.raises(ValueError, match="uniform 1D or 2D"):
        model = gas()
        model.hierarchy.add_patch(1, ((0, 4),))
        GasWindow(model)
    with pytest.raises(ValueError, match="not a face"):
        GasWindow(gas(), target="y_lower")
    with pytest.raises(ValueError, match="ion_friction_rate"):
        GasWindow(gas(), ion_friction_rate=-1.0)
    window = GasWindow(gas())
    with pytest.raises(ValueError, match="window > 0"):
        window.advance(0.0)
    with pytest.raises(ValueError, match="does not fit the gas grid"):
        window.advance(1e-7, sinks={"gas": np.ones(5)})
    with pytest.raises(KeyError, match="'gas' and 'metal'"):
        window.number_density("argon")
    with pytest.raises(ValueError, match="a wall"):
        GasWindow(_outflow_left()).advance(1e-7, target_flux={"gas": 1e20})
    with pytest.raises(ValueError, match="target face"):
        GasWindow(gas(ny=4)).advance(1e-7, target_flux={"gas": np.ones(3)})


def test_gas_window_removes_the_sink_and_adds_the_target_flux():
    """A closed box: the atoms change by the target flux less the sink, to rounding."""
    window = GasWindow(gas(diffusion=0.3))
    before = {species: window.atoms(species) for species in ("gas", "metal")}
    sink = np.linspace(0.0, 2e21, 12)
    returned, sputtered, length = 3e19, 1e19, 4e-7
    for _ in range(3):
        window.advance(
            length / 3,
            sinks={"gas": sink},
            target_flux={"gas": returned, "metal": sputtered},
        )
    removed = sink.sum() * GAP / 12 * length
    assert before["gas"] - window.atoms("gas") == pytest.approx(
        removed - returned * length, rel=1e-9
    )
    assert window.atoms("metal") - before["metal"] == pytest.approx(
        sputtered * length, rel=1e-9
    )
    assert window.number_density("metal").max() > 0.0
    assert window.temperature().shape == (12,)


def test_a_two_dimensional_sink_is_averaged_for_a_one_dimensional_gas():
    window = GasWindow(gas(), ion_friction_rate=1e-15)
    sink = np.zeros((12, 4))
    sink[:, 0] = 4e21
    before = window.atoms()
    velocity = np.full((12, 4), 1e3)
    window.advance(
        1e-7,
        sinks={"gas": sink},
        target_flux={"gas": np.zeros(4)},
        ion_density=np.full((12, 4), 1e16),
        ion_velocity=(velocity, 0.0 * velocity),
    )
    assert before - window.atoms() == pytest.approx(1e21 * GAP * 1e-7, rel=1e-9)
    assert len(window.gas.exchange) == 1
    # the friction pushes the gas along the ions
    assert window.gas.state().u.mean() > 0.0
    # the next window without ions drops the exchange
    window.advance(1e-7)
    assert window.gas.exchange == []


def test_a_uniform_gas_without_a_plasma_stays_uniform():
    window = GasWindow(gas(ny=4))
    for _ in range(3):
        window.advance(1e-7, sinks={"gas": np.zeros((12, 4))})
    number = window.number_density()
    assert number.shape == (12, 4)
    assert np.ptp(number) <= 1e-12 * number.mean()


@pytest.mark.parametrize("ny", [None, 4])
def test_a_gas_window_on_the_gpu_matches_the_host(ny):
    pytest.importorskip("cupy")
    host = GasWindow(gas(ny=ny, diffusion=0.3), ion_friction_rate=1e-15)
    device = GasWindow(
        gas(ny=ny, diffusion=0.3, backend="cupy"), ion_friction_rate=1e-15
    )
    sink = np.linspace(0.0, 2e21, 12)
    if ny is not None:
        sink = np.broadcast_to(sink[:, None], (12, ny)).copy()
    velocity = np.full((12, ny or 1), 1e3)
    density = np.full((12, ny or 1), 1e16)
    for _ in range(2):
        reference = host.advance(
            1.5e-7,
            sinks={"gas": sink},
            target_flux={"gas": 3e19, "metal": 1e19},
            ion_density=density,
            ion_velocity=(velocity, 0.0 * velocity),
        )
        result = device.advance(
            1.5e-7,
            sinks={"gas": sink},
            target_flux={"gas": 3e19, "metal": 1e19},
            ion_density=density,
            ion_velocity=(velocity, 0.0 * velocity),
        )
    for name in ("gas_number", "metal_number", "temperature", "u"):
        expected = getattr(reference, name)
        obtained = getattr(result, name)
        assert isinstance(obtained, np.ndarray)
        np.testing.assert_allclose(
            obtained,
            expected,
            rtol=1e-12,
            atol=1e-12 * np.max(np.abs(expected)),
        )
    np.testing.assert_allclose(
        device.number_density(),
        host.number_density(),
        rtol=1e-12,
        atol=1e-12 * np.max(np.abs(host.number_density())),
    )
