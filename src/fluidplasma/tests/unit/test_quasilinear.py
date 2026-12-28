"""The quasilinear ECDI transport: the single-mode force, the scalings, the closures."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fluidplasma.dispersion import XENON_MASS, CyclotronDispersion, DriftPlasma
from fluidplasma.dispersion.cyclotron import ELECTRON_MASS, EPSILON_0, E
from fluidplasma.hall import ElectronContext
from fluidplasma.quasilinear import (
    FixedLevel,
    IonTrapping,
    MixingLength,
    QuasilinearClosure,
    QuasilinearTransport,
    anomalous_profile,
    mode_force,
)

# a band-3 grid around the fastest ECDI mode of the thruster case, cheap to solve
BAND = np.arange(3.10, 3.25, 0.01)


def _thruster(**overrides) -> DriftPlasma:
    """Xenon, B = 20 mT, V_d = E / B = 1e6 m/s, n = 1e17 m^-3, T_e = 10 eV, cold ions."""
    base = dict(
        density=1e17,
        electron_temperature=10.0,
        ion_mass=XENON_MASS,
        b_field=0.02,
        drift_velocity=1e6,
    )
    return DriftPlasma(**{**base, **overrides})


def _mode(plasma: DriftPlasma) -> tuple[tuple[float, float, float], complex]:
    ky = 1.2 * plasma.omega_ce / plasma.drift_velocity
    return (0.0, ky, 0.0), CyclotronDispersion(plasma).fastest(ky)


def test_single_mode_force_against_a_hand_computation() -> None:
    plasma = _thruster()
    k, omega = _mode(plasma)
    ky = k[1]
    phi = 0.5  # V
    force = mode_force(plasma, k, omega, phi)
    # 1. the wave sampled over a wavelength: delta n = (eps0 k^2 / e) chi_e phi (Poisson,
    # positive for Boltzmann electrons), delta E_y = -d(delta phi)/dy
    chi_e = (
        CyclotronDispersion(plasma).electron_term(omega, ky)
        / (ky * plasma.debye_length) ** 2
    )
    y = np.linspace(0.0, 2 * np.pi / ky, 4096, endpoint=False)
    dphi = np.real(phi * np.exp(1j * ky * y))
    dn = np.real(EPSILON_0 * ky**2 / E * chi_e * phi * np.exp(1j * ky * y))
    de_y = -(np.roll(dphi, -1) - np.roll(dphi, 1)) / (2 * (y[1] - y[0]))  # periodic
    assert np.mean(dn * de_y) == pytest.approx(force, rel=1e-5)
    # 2. momentum conservation: the electrons lose what the cold ions gain,
    # Im chi_i = 2 omega_pi^2 omega_r gamma / |omega|^4
    im_chi_i = 2 * plasma.omega_pi**2 * omega.real * omega.imag / abs(omega) ** 4
    ions = 0.5 * EPSILON_0 * ky**3 / E * phi**2 * im_chi_i
    assert force == pytest.approx(ions, rel=1e-6)
    # a drag: the force -e <dn dE_y> opposes the drift, the flux goes toward the anode
    assert omega.real > 0 and force > 0


def test_collision_frequency_scales_with_the_amplitude_squared() -> None:
    plasma = _thruster()
    base = QuasilinearTransport(FixedLevel(0.05), harmonics=BAND).evaluate(plasma)
    double = QuasilinearTransport(FixedLevel(0.1), harmonics=BAND).evaluate(plasma)
    assert base["potential"] == pytest.approx(0.5)
    assert double["collision_frequency"] == pytest.approx(
        4 * base["collision_frequency"], rel=1e-9
    )
    # Ohm's law form: Gamma_x = n nu V_d / omega_ce = <dn dE_y> / B
    assert base["electron_flux"] == pytest.approx(
        plasma.density
        * base["collision_frequency"]
        * plasma.drift_velocity
        / plasma.omega_ce,
        rel=1e-9,
    )
    assert base["bohm_coefficient"] == pytest.approx(
        base["collision_frequency"] / plasma.omega_ce
    )
    # every rule: |delta phi| ~ C, so nu ~ C^2 (below the cap)
    for rule in (IonTrapping, MixingLength):
        one = QuasilinearTransport(rule(0.2), harmonics=BAND).collision_frequency(
            plasma
        )
        two = QuasilinearTransport(rule(0.4), harmonics=BAND).collision_frequency(
            plasma
        )
        assert one > 0 and two == pytest.approx(4 * one, rel=1e-9)
    # the cap e |delta phi| / T_e <= max_potential
    capped = QuasilinearTransport(
        FixedLevel(5.0), harmonics=BAND, max_potential=1.0
    ).evaluate(plasma)
    assert capped["potential"] == pytest.approx(plasma.electron_temperature)


def test_saturation_rules_by_hand() -> None:
    plasma = _thruster(ion_flow=(0.0, 1e3))
    k, omega = (100.0, 2000.0, 30.0), 3e7 + 2e7j
    k2 = sum(c * c for c in k)
    assert MixingLength(2.0).potential(plasma, k, omega) == pytest.approx(
        2.0 * 2e7 * 0.02 / (100.0**2 + 2000.0**2)
    )
    doppler = 3e7 - 2000.0 * 1e3
    assert IonTrapping(0.5).potential(plasma, k, omega) == pytest.approx(
        0.5 * XENON_MASS * doppler**2 / (2 * E * k2)
    )
    assert FixedLevel(0.1).potential(plasma, k, omega) == pytest.approx(1.0)


def test_stable_plasma_has_no_anomalous_transport() -> None:
    model = QuasilinearTransport(harmonics=BAND)
    still = model.evaluate(_thruster(drift_velocity=0.0))
    assert still["collision_frequency"] == 0.0 and np.isnan(still["ky"])
    # a weak drift on this grid: ky V_d / omega_ce is set by the grid, but k lambda_De > 3
    # drops every cell, so nothing grows
    slow = model.evaluate(_thruster(drift_velocity=1e3))
    assert slow["collision_frequency"] == 0.0
    # the mirror image V_d -> -V_d gives the same friction
    plus = model.evaluate(_thruster())
    minus = model.evaluate(_thruster(drift_velocity=-1e6))
    assert minus["collision_frequency"] == pytest.approx(plus["collision_frequency"])
    with pytest.raises(ValueError, match="weighting"):
        QuasilinearTransport(weighting="sum")


@pytest.mark.slow
def test_hall_thruster_ion_trapping_level() -> None:
    # the fastest ECDI mode (band 3) with Lafleur's ion trapping, C = 1: nu_ano / omega_ce
    # ~ 0.3, about 5 times Bohm's 1/16 and 30 times the ~1/100 of thruster channels (with
    # the default grid; the growth-weighted average is ~0.06); C ~ 0.2 brings it to 1/100
    plasma = _thruster()
    fastest = QuasilinearTransport(IonTrapping(), harmonics=BAND).evaluate(plasma)
    assert 3.15 < fastest["ky"] * plasma.drift_velocity / plasma.omega_ce < 3.2
    assert 0.1 < fastest["bohm_coefficient"] < 1.0
    assert 0.5 < fastest["potential"] / plasma.electron_temperature < 1.0
    growth = QuasilinearTransport(
        IonTrapping(), harmonics=BAND, weighting="growth"
    ).evaluate(plasma)
    assert 0.0 < growth["bohm_coefficient"] < fastest["bohm_coefficient"]
    modes = QuasilinearTransport(harmonics=BAND, kz_ratio=(0.0, 0.05)).modes(plasma)
    assert modes["growth_rate"].dims == ("kz_ratio", "ky")
    assert modes["collision_frequency"].attrs["units"] == "1/s"
    # the ECDI growth falls with k_z (toward the ion-acoustic limit)
    assert np.nanmax(modes["growth_rate"].values[1]) < np.nanmax(
        modes["growth_rate"].values[0]
    )


def test_profiles_and_hall_closure() -> None:
    model = QuasilinearTransport(FixedLevel(0.1), harmonics=BAND)
    b = np.array([0.02, 0.02, 0.015])
    profile = xr.Dataset(
        {
            "density": ("x", [1e17, 1e17, 5e16]),
            "b_field": ("x", b),
            "electron_temperature": ("x", [10.0, 10.0, 20.0]),
            "e_field": ("x", [-2e4, 0.0, 3e4]),
            "ion_flow": ("x", [0.0, 0.0, -1e4]),
        },
        coords={"x": ("x", [0.0, 0.01, 0.02])},
    )
    data = anomalous_profile(profile, model)
    nu = data["collision_frequency"].values
    assert data["collision_frequency"].attrs["units"] == "1/s"
    assert nu[0] == pytest.approx(model.collision_frequency(_thruster()))
    assert nu[1] == 0.0 and nu[2] > 0.0
    assert data["x"].values == pytest.approx([0.0, 0.01, 0.02])
    # the default model, on a point without drift, and a profile without coordinates
    alone = anomalous_profile(profile.isel(x=[1]).drop_vars("x"))
    assert alone["collision_frequency"].values == pytest.approx([0.0])
    assert "x" not in alone.coords

    context = ElectronContext(
        z=np.array([0.0, 0.01, 0.02, 0.03]),
        magnetic_field=np.array([0.02, 0.02, 0.0, 0.02]),
        density=np.array([1e17, 1e17, 1e17, 0.0]),
        electron_temperature=np.full(4, 10.0),
        ion_velocity=np.zeros(4),
        neutral_density=np.full(4, 1e19),
        channel_length=0.025,
    )
    closure = QuasilinearClosure(model, e_field=lambda z: np.where(z < 0.005, 2e4, 0.0))
    values = closure(context)
    assert values[0] == pytest.approx(nu[0])
    assert values[1:] == pytest.approx([0.0, 0.0, 0.0])
    floored = QuasilinearClosure(model, e_field=lambda z: 0.0 * z, floor=1 / 160)(
        context
    )
    wce = E * 0.02 / ELECTRON_MASS
    assert floored == pytest.approx([wce / 160, wce / 160, 0.0, 0.0])
