"""Boeuf's 1D DC magnetron as a fluid: a steady state, its sheath and Boeuf's numbers.

The fluid with classical transport and Lieberman and Lichtenberg's rates is no PIC with
SIGLO's cross sections: against the paper's numbers it is checked to a factor of 2 to 3
only (the values it gets are in the comments).
"""

from __future__ import annotations

import numpy as np
import pytest
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE

from fluidplasma.fluid1d import HallParameter
from fluidplasma.magnetron1d import BOEUF, ExponentialField, Magnetron1D

CELLS = 100


@pytest.fixture(scope="module")
def classical():
    """The steady state with classical transport, as in the paper."""
    return Magnetron1D(cells=CELLS).steady_state()


@pytest.mark.slow
def test_the_discharge_reaches_a_steady_state_with_a_uniform_current(
    classical,
) -> None:
    assert bool(classical.converged)
    current = classical.current_density.values
    assert np.ptp(current) < 1e-9 * current.mean()
    assert float(classical.multiplication) == pytest.approx(
        current[-1] / 0.03, rel=1e-12
    )
    # the cathode emits the net current, all of it electrons
    electrons = ELEMENTARY_CHARGE * classical.electron_flux.values[0]
    assert electrons == pytest.approx(0.03, rel=1e-12)
    # the field and the units
    assert classical.magnetic_field.values[0] == pytest.approx(0.12)
    assert classical.magnetic_field.attrs["units"] == "T"
    assert classical.electron_density.attrs["units"] == "m^-3"
    assert np.all(classical.anomalous_collision_frequency.values == 0.0)


def test_a_cathode_sheath_of_a_few_millimetres(classical) -> None:
    x = classical.x.values
    ne = classical.electron_density.values
    ni = classical.ion_density.values
    phi = classical.potential.values
    # positive space charge at the cathode, quasineutral at the density peak
    assert ni[0] > 1.5 * ne[0]  # 0.86e15 against 0.48e15 (Boeuf 1.36 and 0.55)
    peak = np.argmax(ne)
    assert abs(ni[peak] / ne[peak] - 1.0) < 0.1
    # the field at the cathode a few times that of the bulk; as in Boeuf, the bulk of
    # the magnetized plasma takes most of the voltage, the sheath about a third
    drop = np.interp(0.002, x, phi) + 260.0  # 61 V (Boeuf's figure 2: about 70 V)
    assert drop / 0.002 > 2.0 * 260.0 / 0.02
    assert 0.15 < drop / 260.0 < 0.5
    efield = classical.electric_field.values
    assert efield[0] < 2.5 * np.interp(0.01, classical.x_face.values, efield) < 0.0


def test_the_numbers_are_those_of_boeuf_to_a_factor_of_a_few(classical) -> None:
    # 4.1 A/m^2 against 5.1
    current = float(classical.anode_current_density)
    assert 0.5 < current / BOEUF["anode_current_density"] < 2.0
    # 1.50e15 at 10.3 mm against 2.45e15 at 10-11 mm
    ne = classical.electron_density
    peak = int(np.argmax(ne.values))
    assert 0.5 < float(ne[peak]) / BOEUF["peak_density"] < 2.0
    assert float(ne.x[peak]) == pytest.approx(BOEUF["peak_position"], abs=2e-3)
    probe = {"x": BOEUF["probe_position"]}
    # 9.7 eV against 11.4
    te = float(classical.electron_temperature.interp(probe))
    assert te == pytest.approx(BOEUF["electron_temperature"], rel=0.3)
    # 0.38e15 against 0.8e15
    density = float(ne.interp(probe))
    assert 1 / 3 < density / BOEUF["electron_density"] < 3.0
    # -2.0e3 V/m against -2.2e3
    efield = float(classical.electric_field.interp(x_face=BOEUF["probe_position"]))
    assert efield == pytest.approx(BOEUF["electric_field"], rel=0.3)


@pytest.mark.slow
def test_a_hall_parameter_closure_from_a_warm_start(classical) -> None:
    case = Magnetron1D(cells=CELLS, anomalous=HallParameter(((0.0, 200.0),)))
    state = case.steady_state(classical)
    assert bool(state.converged)
    omega = ELEMENTARY_CHARGE * state.magnetic_field / ELECTRON_MASS
    assert state.anomalous_collision_frequency.values == pytest.approx(
        omega.values / 200.0
    )
    # more collisions: the mobility of the magnetized electrons grows
    assert np.all(state.electron_mobility.values > classical.electron_mobility.values)
    current = state.current_density.values
    assert np.ptp(current) < 1e-9 * current.mean()


def test_settings_and_their_units() -> None:
    case = Magnetron1D(gap="2 cm", voltage="260 V", pressure="0.6 Pa")
    assert case.gap == pytest.approx(0.02)
    assert case.gas_density == pytest.approx(0.6 / (1.380649e-23 * 300.0))
    assert case.magnetic_field == ExponentialField(0.12, 0.006)
    assert case.magnetic_field(np.array([0.006])) == pytest.approx(0.12 / np.e)
    with pytest.raises(ValueError, match="> 0"):
        Magnetron1D(pressure=0.0)
