"""Magnetized electrons in the 1D fluid: the cross-field mobility and its fluxes.

The rates and transport coefficients are synthetic.
"""

from __future__ import annotations

import numpy as np
import pytest
from globalplasma import ELECTRON, Reaction, Species
from plasmacoll import CrossSection
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from scipy.integrate import quad

from fluidplasma.fluid1d import (
    Boundary,
    CrossFieldTransport,
    Fluid1D,
    FluidSpecies,
    HallParameter,
    PotentialBoundary,
    TransportContext,
)

ION = Species.atomic("Ar+", 39.948, 1)
E = ELEMENTARY_CHARGE
TG = 0.025


def cross_field_mobility(nu: float, field: float) -> float:
    """``(e / (m_e nu)) / (1 + (omega_ce / nu)^2)``."""
    hall = E * field / (ELECTRON_MASS * nu)
    return E / (ELECTRON_MASS * nu) / (1.0 + hall * hall)


def discharge(momentum: bool = True, **settings) -> Fluid1D:
    """The self-sustained discharge of the fluid tests."""
    ionization = Reaction.from_cross_section(
        ("e", "Ar"),
        ("e", "e", "Ar+"),
        CrossSection.constant(2e-20, threshold=15.76),
        ELECTRON_MASS,
        electron_energy_loss=15.76,
    )
    return Fluid1D(
        [FluidSpecies(ELECTRON, 1.0e3), FluidSpecies(ION, 10.0, momentum=momentum)],
        [ionization],
        0.05,
        40,
        fixed={"Ar": 1.0e21},
        gas_temperature=TG,
        heating=2.0e4,
        **settings,
    )


@pytest.mark.slow
def test_without_a_field_the_transport_is_the_electrons_own() -> None:
    plain = discharge()
    magnetized = discharge(cross_field=CrossFieldTransport())
    rng = np.random.default_rng(1)
    guess = 1e15 * np.sin(np.pi * plain.x / 0.05) + 1e12
    unknowns = plain.pack(
        {"e": guess * (1.0 + 0.1 * rng.random(40)), "Ar+": guess},
        3.0 + rng.random(40),
        rng.random(40),
        {"Ar+": 1e18 * rng.standard_normal(41)},
    )
    assert magnetized._residual(unknowns, unknowns, 1e-8) == pytest.approx(
        plain._residual(unknowns, unknowns, 1e-8), rel=1e-12, abs=1e-12
    )
    state = plain.state(unknowns)
    assert magnetized.transport(state)["mobility"] == pytest.approx(
        plain.transport(state)["mobility"], rel=1e-14
    )
    assert magnetized.transport(state)["diffusion"] == pytest.approx(
        plain.transport(state)["diffusion"], rel=1e-14
    )
    assert set(plain.transport(state)) == {"mobility", "diffusion"}
    # the same steady state, to the Newton tolerance
    plain = discharge(momentum=False)
    magnetized = discharge(momentum=False, cross_field=CrossFieldTransport())
    start = plain.pack({"e": guess, "Ar+": guess}, 3.0, 0.0)
    one = plain.steady_state(start)
    two = magnetized.steady_state(start)
    assert one.converged and two.converged
    assert two.densities["e"] == pytest.approx(one.densities["e"], rel=1e-8)
    assert two.electron_temperature == pytest.approx(one.electron_temperature, rel=1e-8)


def test_the_cross_field_coefficients_on_the_faces() -> None:
    rate = 1.0e-13  # m^3/s
    gas = 2.0e20
    elastic = Reaction(("e", "Ar"), ("e", "Ar"), rate, elastic_mass=6.6e-26)
    closure = HallParameter(((0.01, 50.0), (0.0, 100.0)))
    model = Fluid1D(
        [FluidSpecies(ELECTRON, 1.0), FluidSpecies(ION, 10.0)],
        [elastic],
        0.01,
        10,
        fixed={"Ar": gas},
        electron_temperature=4.0,
        cross_field=CrossFieldTransport(0.02, [elastic], closure),
    )
    state = model.state(model.pack({"e": 1e15, "Ar+": 1e15}, 4.0, 0.0))
    transport = model.transport(state)
    nu_m = rate * gas
    omega = E * 0.02 / ELECTRON_MASS
    beta = 100.0 - 5000.0 * model.faces
    nu = nu_m + omega / beta
    assert closure.points == ((0.0, 100.0), (0.01, 50.0))
    assert transport["magnetic_field"] == pytest.approx(0.02)
    assert transport["collision_frequency"] == pytest.approx(nu_m)
    assert transport["anomalous_collision_frequency"] == pytest.approx(omega / beta)
    assert transport["hall_parameter"] == pytest.approx(omega / nu)
    expected = [cross_field_mobility(v, 0.02) for v in nu]
    assert transport["mobility"] == pytest.approx(expected, rel=1e-12)
    assert transport["diffusion"] == pytest.approx(4.0 * np.array(expected))
    # beyond the points beta is constant
    context = TransportContext(
        np.array([-1.0, 1.0]), np.full(2, 0.02), np.full(2, 4.0), np.full(2, nu_m)
    )
    assert closure(context) == pytest.approx(omega / np.array([100.0, 50.0]))


def drift_diffusion(cells: int, field: CrossFieldTransport) -> tuple[float, float]:
    """The steady electron flux between held densities, and its exact value.

    Trace electrons in a uniform field ``E`` (their space charge negligible) with
    ``mu(x)``: ``Gamma = T (n_0 - n_L exp(E L / T)) / int_0^L exp(E x / T) / mu dx``.
    """
    length, te, volts, mobility = 0.02, 2.0, 1.0, 5.0
    left, right = 2.0e3, 1.0e3
    model = Fluid1D(
        [FluidSpecies(ELECTRON, mobility)],
        [],
        length,
        cells,
        electron_temperature=te,
        boundaries={
            "left": {"e": Boundary.density(left)},
            "right": {"e": Boundary.density(right)},
        },
        potential={
            "left": PotentialBoundary.potential(0.0),
            "right": PotentialBoundary.potential(volts),
        },
        cross_field=field,
    )
    start = model.pack({"e": np.linspace(left, right, cells)}, te, 0.0)
    state = model.steady_state(start, dt=1.0e-6)
    assert state.converged
    efield = -volts / length
    nu_m = E / (ELECTRON_MASS * mobility)

    def mu(x: float) -> float:
        b = float(field.field_at(np.array([x]))[0])
        nu = nu_m + E * b / (ELECTRON_MASS * 100.0)  # the Hall parameter 100
        return cross_field_mobility(nu, b)

    integral, _ = quad(
        lambda x: np.exp(efield * x / te) / mu(x), 0.0, length, epsabs=0, epsrel=1e-12
    )
    exact = te * (left - right * np.exp(efield * length / te)) / integral
    flux = state.fluxes["e"]
    assert np.ptp(flux) < 1e-9 * abs(flux.mean())  # uniform at the steady state
    return float(flux.mean()), exact


def test_the_cross_field_flux_is_the_exact_drift_diffusion_flux() -> None:
    field = CrossFieldTransport(
        lambda x: 0.01 * np.exp(-x / 0.006),
        anomalous=HallParameter(((0.0, 100.0),)),
    )
    errors = []
    for cells in (50, 100):
        flux, exact = drift_diffusion(cells, field)
        errors.append(abs(flux / exact - 1.0))
    # the face mobility of a varying field: second order
    assert errors[1] < 1e-6
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)


def test_bad_cross_field_settings_are_refused() -> None:
    elastic = Reaction(("e", "Ar"), ("e", "Ar"), 1e-13)
    with pytest.raises(ValueError, match="one target"):
        CrossFieldTransport(0.01, [Reaction(("Ar+", "Ar"), ("Ar+", "Ar"), 1e-15)])
    with pytest.raises(ValueError, match="Einstein"):
        Fluid1D(
            [FluidSpecies(ELECTRON, 1.0, diffusion=1.0)],
            [],
            0.01,
            10,
            cross_field=CrossFieldTransport(0.01),
        )
    with pytest.raises(ValueError, match="fixed species"):
        Fluid1D(
            [FluidSpecies(ELECTRON, 1.0)],
            [],
            0.01,
            10,
            cross_field=CrossFieldTransport(0.01, [elastic]),
        )
    with pytest.raises(ValueError, match="at least one point"):
        HallParameter(())
    with pytest.raises(ValueError, match="> 0"):
        HallParameter(((0.0, 0.0),))
