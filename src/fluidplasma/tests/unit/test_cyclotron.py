"""The ECDI/MTSI dispersion relation: Bernstein waves, its limits, the Hall-thruster case."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.polynomial import polynomial
from scipy.optimize import brentq
from scipy.special import ive

from fluidplasma.dispersion import (
    XENON_MASS,
    CyclotronDispersion,
    DriftPlasma,
    plasma_dispersion_function,
)
from fluidplasma.dispersion.cyclotron import (
    ELECTRON_MASS,
    EPSILON_0,
    E,
    harmonic_count,
    one_plus_zeta_z,
)


def _thruster(**overrides) -> DriftPlasma:
    """Xenon, B = 20 mT, E = 2e4 V/m (V_d = 1e6 m/s), n = 1e17 m^-3, T_e = 10 eV, cold ions."""
    base = dict(
        density=1e17,
        electron_temperature=10.0,
        ion_mass=XENON_MASS,
        b_field=0.02,
        drift_velocity=1e6,
    )
    return DriftPlasma(**{**base, **overrides})


def test_state_and_frequencies() -> None:
    p = _thruster()
    assert DriftPlasma.from_fields(
        e_field=-2e4, b_field=0.02, density=1e17, electron_temperature=10.0
    ).drift_velocity == pytest.approx(1e6)
    assert p.omega_ce == pytest.approx(3.5176e9, rel=1e-4)
    assert p.omega_pi == pytest.approx(3.647e7, rel=1e-3)
    assert p.debye_length == pytest.approx(7.434e-5, rel=1e-3)
    assert p.larmor_radius == pytest.approx(3.770e-4, rel=1e-3)
    ratio = p.omega_pe / p.omega_ce
    assert p.lower_hybrid_frequency == pytest.approx(p.omega_pi / np.sqrt(1 + ratio**2))
    assert DriftPlasma(
        density="1e17 m^-3",
        b_field="20 mT",
        electron_temperature="10 eV",
        drift_velocity="1000 km/s",
    ).b_field == pytest.approx(0.02)
    with pytest.raises(ValueError, match="density"):
        DriftPlasma(density=0.0, b_field=0.02, electron_temperature=1, drift_velocity=0)
    with pytest.raises(ValueError, match="temperature"):
        DriftPlasma(
            density=1e17, b_field=0.02, electron_temperature=0, drift_velocity=0
        )


def test_harmonic_truncation_and_stable_one_plus_zeta_z() -> None:
    for b in (0.0, 0.01, 1.0, 30.0, 400.0):
        n = harmonic_count(b, omega_shift=5.0)
        assert ive(n, b) * 6.0 < 1e-14
        assert n > b**0.5  # past the bulk of Gamma_n
        assert abs(1.0 - ive(np.arange(-n, n + 1), b).sum()) < 1e-12
    # 1 + zeta Z: continuous at the switch to the series, and -1/(2 zeta^2) far out
    inside = one_plus_zeta_z(30.0 - 1e-9 + 0.5j)
    outside = one_plus_zeta_z(30.0 + 1e-9 + 0.5j)
    assert abs(inside - outside) < 1e-9 * abs(inside)
    assert one_plus_zeta_z(1e6) == pytest.approx(-0.5e-12, rel=1e-9)
    zeta = np.array([0.3 + 0.1j, 2.0 - 1.0j])
    assert one_plus_zeta_z(zeta) == pytest.approx(
        1 + zeta * plasma_dispersion_function(zeta)
    )


def test_bernstein_waves_between_harmonics_tend_to_harmonics_and_upper_hybrid() -> None:
    # (a) V_d = 0, immobile ions, k_z = 0: omega_pe = 2.5 omega_ce puts omega_UH = 2.69
    # omega_ce in the band (2, 3); the roots of the other bands tend to the harmonic below
    # the upper-hybrid frequency's band edge (2 omega_ce) and to n omega_ce above it
    b_field = 0.02
    wce = E * b_field / ELECTRON_MASS
    density = (2.5 * wce) ** 2 * EPSILON_0 * ELECTRON_MASS / E**2
    plasma = DriftPlasma(
        density=density, b_field=b_field, electron_temperature=10.0, drift_velocity=0.0
    )
    relation = CyclotronDispersion(plasma, immobile_ions=True)
    upper_hybrid = np.sqrt(1 + 2.5**2)
    limits = {1: 2.0, 2: upper_hybrid, 3: 3.0, 4: 4.0}
    error = {}
    for k_rho in (0.3, 0.1):
        k = k_rho / plasma.larmor_radius
        for band, limit in limits.items():
            # the residual is real on the real axis: bracket the root in the band
            x = brentq(
                lambda x, k=k: relation.residual(x * wce, k).real,
                band + 1e-7,
                band + 1 - 1e-7,
            )
            assert band < x < band + 1
            root = relation.solve(x * wce, k)
            assert root.real / wce == pytest.approx(x, rel=1e-9)
            assert abs(root.imag) < 1e-12 * wce
            error[k_rho, band] = abs(x - limit)
    for band in limits:
        assert error[0.1, band] < error[0.3, band]
    assert error[0.1, 1] < 0.02 and error[0.1, 2] < 0.02
    assert error[0.1, 3] < 1e-3 and error[0.1, 4] < 1e-4


def test_small_kz_agrees_with_the_kz_zero_form() -> None:
    # (b) the Z-function form tends to the k_z = 0 Bernstein sum, the error ~ k_z^2
    plasma = _thruster()
    relation = CyclotronDispersion(plasma)
    ky = 1.2 * plasma.omega_ce / plasma.drift_velocity
    omega = relation.fastest(ky)
    assert omega.imag > 0.3 * plasma.omega_pi
    errors = []
    for kz in (0.1, 1.0):
        root = relation.solve(omega, ky, kz)
        errors.append(abs(root - omega) / abs(omega))
    assert errors[0] < 1e-7 and errors[1] < 1e-5
    assert errors[1] / errors[0] == pytest.approx(100.0, rel=0.05)
    # and at a point off the root, the two susceptibilities agree
    w = 0.3 * plasma.omega_pi * (1 + 1j)
    assert relation.electron_term(w, ky, 1e-2) == pytest.approx(
        relation.electron_term(w, ky, 0.0), rel=1e-8
    )


def _cold_mtsi(plasma: DriftPlasma, ky: float, kz: float) -> complex:
    """The unstable root of the cold-fluid MTSI quartic (with omega' << omega_ce)."""
    k2 = ky**2 + kz**2
    a = ky * plasma.drift_velocity
    stiff = 1 + (plasma.omega_pe / plasma.omega_ce) ** 2 * ky**2 / k2
    parallel = plasma.omega_pe**2 * kz**2 / k2
    shifted2 = polynomial.polymul([-a, 1.0], [-a, 1.0])  # (omega - k_y V_d)^2
    poly = polynomial.polysub(
        stiff * polynomial.polymul([0.0, 0.0, 1.0], shifted2), [0.0, 0.0, parallel]
    )
    poly = polynomial.polysub(poly, plasma.omega_pi**2 * shifted2)
    roots = np.roots(poly[::-1])
    return complex(roots[np.argmax(roots.imag)])


@pytest.mark.parametrize("kz", [0.05, 0.1, 0.2])
def test_cold_electron_limit_is_the_fluid_mtsi(kz: float) -> None:
    # (c) T_e = 0.01 eV: k rho_e ~ 1e-4, |zeta_0| ~ 1e4; omega' / omega_ce ~ 1e-2
    plasma = _thruster(electron_temperature=0.01)
    relation = CyclotronDispersion(plasma)
    ky = 20.0
    cold = _cold_mtsi(plasma, ky, kz)
    assert cold.imag > 0.05 * plasma.omega_pi
    found = relation.fastest(ky, kz)  # by the grid search, not from the cold root
    assert found == pytest.approx(cold, rel=2e-4)


@pytest.mark.parametrize("drift", [2e5, 1e6])
def test_large_kz_is_the_drift_driven_ion_acoustic_instability(drift: float) -> None:
    # (d) k_z v_te / omega_ce = 2.5: the cyclotron resonances overlap and the electrons
    # respond as an unmagnetised drifting Maxwellian (an independent relation, exact here
    # up to the residual magnetisation); and Lafleur, Baalrud & Chabert's (2016) limit
    # omega_r = k c_s / sqrt(1 + k^2 lambda^2),
    # gamma = sqrt(pi m_e / (8 M)) k_y V_d / (1 + k^2 lambda^2)^(3/2), for |zeta_e| << 1
    plasma = _thruster(drift_velocity=drift)
    relation = CyclotronDispersion(plasma)
    lam = plasma.debye_length
    ky = kz = 0.5 / lam
    k = np.hypot(ky, kz)
    assert kz * plasma.thermal_speed / plasma.omega_ce > 2.5
    omega_r = k * plasma.sound_speed / np.sqrt(1 + (k * lam) ** 2)
    gamma = (
        np.sqrt(np.pi * ELECTRON_MASS / (8 * XENON_MASS))
        * ky
        * drift
        / (1 + (k * lam) ** 2) ** 1.5
    )
    root = relation.solve(omega_r + 1j * gamma, ky, kz)

    def unmagnetised(omega: complex) -> complex:
        zeta = (omega - ky * drift) / (np.sqrt(2) * k * plasma.thermal_speed)
        return (
            (k * lam) ** 2
            + one_plus_zeta_z(zeta)
            - (k * plasma.sound_speed) ** 2 / omega**2
        )

    ref = omega_r + 1j * gamma
    for _ in range(50):
        h = 1e-6 * abs(ref)
        ref -= unmagnetised(ref) / (
            (unmagnetised(ref + h) - unmagnetised(ref - h)) / (2 * h)
        )
    assert root.real == pytest.approx(ref.real, rel=1e-3)
    assert root.imag == pytest.approx(ref.imag, rel=1e-2)
    assert root.real == pytest.approx(omega_r, rel=0.05)
    assert root.imag == pytest.approx(gamma, rel=0.1)


@pytest.mark.slow
def test_hall_thruster_ecdi_grows_near_the_cyclotron_resonances() -> None:
    # (e) the fastest modes sit just above k_y V_d = n omega_ce, growth of order omega_pi
    plasma = _thruster()
    relation = CyclotronDispersion(plasma)
    k1 = plasma.omega_ce / plasma.drift_velocity
    ky = np.linspace(0.5, 3.5, 151) * k1
    data = relation.spectrum(ky)
    assert data["growth_rate"].attrs["units"] == "1/s"
    growth = data["growth_rate"].values[0]
    unstable = ky[np.isfinite(growth)] / k1
    # three bands, each from the resonance up to ~1.3, 2.25, 3.2 resonances
    for n in (1, 2, 3):
        band = unstable[(unstable > n - 0.5) & (unstable < n + 0.5)]
        assert band.min() == pytest.approx(n, abs=0.03)
        assert 0.15 < band.max() - n < 0.35
    best_ky, best_kz, omega = relation.fastest_mode(ky)
    assert best_kz == 0.0
    assert 3.1 < best_ky / k1 < 3.25
    assert 1.2 < omega.imag / plasma.omega_pi < 2.0
    assert omega.imag >= data.attrs["fastest_growth_rate"]
    # the first band alone
    first = relation.fastest_mode(np.linspace(0.9, 1.4, 51) * k1)
    assert 1.25 < first[0] / k1 < 1.3
    assert 1.0 < first[2].imag / plasma.omega_pi < 1.5


def test_scan_follows_the_branch_and_spectrum_shapes() -> None:
    plasma = _thruster()
    relation = CyclotronDispersion(plasma)
    k1 = plasma.omega_ce / plasma.drift_velocity
    ky = np.linspace(1.05, 1.25, 9) * k1
    scan = relation.scan(ky)
    assert scan["growth_rate"].dims == ("ky",)
    assert scan["frequency"].attrs["units"] == "rad/s"
    growth = scan["growth_rate"].values
    assert np.all(np.diff(growth) > 0)  # growth rises toward the band edge
    spectrum = relation.spectrum(ky)
    assert spectrum["growth_rate"].values[0] == pytest.approx(growth, rel=1e-8)
    # a (kz, ky) scan from a guess: each row starts from the first root of the previous
    two = relation.scan(
        ky[:3],
        kz=np.array([0.0, 50.0]),
        guess=scan.frequency.values[0] + 1j * growth[0],
    )
    assert two["growth_rate"].dims == ("kz", "ky")
    assert np.isfinite(two["growth_rate"].values).all()
    assert two["growth_rate"].values[0] == pytest.approx(growth[:3], rel=1e-8)
    # nothing grows without a drift: an empty spectrum
    still = CyclotronDispersion(_thruster(drift_velocity=0.0))
    empty = still.spectrum(ky[:3])
    assert not np.isfinite(empty["growth_rate"].values).any()
    assert "fastest_ky" not in empty.attrs
    assert np.isnan(still.fastest_mode(ky[:3])[0])
    assert np.isnan(still.solve(np.nan, ky[0]))


def test_warm_and_drifting_ions() -> None:
    plasma = _thruster()
    k1 = plasma.omega_ce / plasma.drift_velocity
    ky = 1.2 * k1
    cold = CyclotronDispersion(plasma).fastest(ky)
    # warm ions (T_i = 0.1 eV, k lambda_Di ~ 0.03 v_ti / c_s): close to the cold root
    warm_plasma = _thruster(ion_temperature=0.1)
    warm = CyclotronDispersion(warm_plasma).solve(cold, ky)
    assert warm == pytest.approx(cold, rel=0.05)
    # the ion term tends to the cold one for T_i -> 0
    w = cold
    tiny = CyclotronDispersion(_thruster(ion_temperature=1e-6))
    assert tiny.ion_term(w, ky) == pytest.approx(
        CyclotronDispersion(plasma).ion_term(w, ky), rel=1e-6
    )
    # Galilean invariance: a common flow v_y of both species shifts omega by k_y v_y
    vy = 3e4
    moving = CyclotronDispersion(
        _thruster(drift_velocity=plasma.drift_velocity + vy, ion_flow=(0.0, vy))
    )
    assert moving.solve(cold + ky * vy, ky) == pytest.approx(cold + ky * vy, rel=1e-9)
    # an axial ion beam (along x) at k_x != 0 is a different plasma: it changes the root
    kx = 0.3 * k1
    beam = CyclotronDispersion(_thruster(ion_flow=(2e4, 0.0))).fastest(ky, kx=kx)
    rest = CyclotronDispersion(plasma).fastest(ky, kx=kx)
    assert beam.imag > 0 and rest.imag > 0
    assert abs(beam - rest - kx * 2e4) > 1e-3 * abs(rest)
