"""A 1D azimuthal model of an ionization front (a spoke) in a magnetron discharge.

The coordinate ``y`` runs along the racetrack, periodic over its length ``L``; the
electrons drift along ``+y`` at the E x B speed ``v_E`` of the radial field. What happens
across the electron layer (the radial direction ``x``) is lumped. Three parts:

- **Ions, kinetic.** Unmagnetised and collisionless in ``y``, born at rest (a Maxwellian
  at the gas temperature) wherever the electrons ionize, accelerated by the azimuthal
  field and lost to the target on the axial time ``tau_x``:

      df/dt + v df/dy + (e E / M) df/dv = S(y) M(v) - f / tau_x,      E = -dphi/dy.

  A cold fluid cannot carry them: the ions born on the slopes of a potential hump roll
  off at up to ``sqrt(2 e dphi / M)`` (17 km/s for 60 V in argon) and cross the ions at
  rest ahead of the front.
- **Electrons, quasi-static and lumped.** They cross the structure in ``L / v_E``
  (0.2 us), fast against the ions, so they are in steady state along ``y`` at every ion
  step. A potential hump raises the plasma's potential towards the anode's and lowers
  the drop across the layer from ``V_L`` to ``V_L - (phi - phi_b)``, ``phi_b`` the
  minimum of ``phi`` (the potential between the fronts); the E x B flux across the layer
  falls in proportion, so the electrons slow down and pile up inside the hump:

      v_e = v_E max(1 - (phi - phi_b) / V_L, u_min),
      d(n_e v_e)/dy = (nu_iz + nu_b - 1/tau_x - lambda) n_e,

  with the axial loss ``1/tau_x`` of the plasma, the excess flux leaving radially (the
  potential bridge). ``lambda`` makes the flux periodic and is no physical rate: the
  amplitude of ``n_e`` comes from the global charge neutrality of the periodic domain,
  ``int n_e = int n_i``. The electrons' mean energy follows the stream: the bulk value
  ``W_b`` between the fronts, raised by the share ``f`` of the potential they climb (the
  *loan* of the hump), lowered by ``E_c`` per ionization, and returned on the far slope:

      v_e dW/dy = f v_e dphi/dy - nu_iz E_c - nu_a (W - W_b),       W >= W_b,

  marched once around the ring from the potential minimum. ``nu_a`` (`anode_exchange`)
  is the current bridge: hot electrons leave for the anode and bulk electrons take their
  place, the density unchanged; with a ``hump_height`` target it is adjusted from step
  to step until the hump has that height. The ionization frequency is
  ``nu_iz = N_g k_iz(T = 2 W / 3)`` with the Maxwellian argon fit of
  `globalplasma.magnetron.argon_ionization` (or a given ``ionization_rate``). With
  ``hold_density`` the total production equals the total axial loss, as in a discharge
  at fixed current: a uniform ``nu_b`` (the bulk ionization the current sustains) makes
  up a shortfall, and a factor ``kappa < 1`` on the impact ionization caps an excess
  (the power the discharge can give the loaned electrons is limited). Without it a hump
  whose loaned electrons outproduce the axial loss grows without bound.
- **Poisson** on the periodic domain, ``-eps0 d^2phi/dy^2 = e (n_i - n_e[phi])``, solved
  by Newton's method at every step (`electron_jacobian`: the electrons' response
  through ``v_e`` and through their energy, local and along the stream, and the global
  neutrality; the Laplacian from `patchwork.CellOperator`'s face couplings).
  No dielectric time-step limit.
- **Or a rigid hump** (``rigid_hump``): the potential prescribed, a plateau of height
  ``Delta phi`` and width ``w`` with tanh edges of width ``d``, held by the current and
  not by the ions under it (no Poisson), and moved by the ionization. Two rules for its
  position ``y_h``: ``"production"`` relaxes it on ``tau_x`` to the centroid of the
  electron-impact production under the hump, ``dy_h/dt = (y_S - y_h) / tau_x``;
  ``"ions"`` puts it where the ion density under the hump (above its minimum) is
  centred, a root found at every step, so the hump moves with the plasma it holds.
  "Under the hump" weights by its profile ``phi / Delta phi``.

The front's speed and direction are outputs (the rigid hump's too): a seeded hump relaxes to a front that moves
against the electrons (retrograde, ``-y``) or with them, and `front_position` tracks it.
The model is the time-dependent form of the front model of the spoke theory: the
lumped electron closure is the flux relation ``n_h / n_0 = V_L / (V_L - dphi)``. Its
linear response is that of an electron fluid at the temperature ``V_L``, so the ions
carry sound at ``c_s = sqrt(e V_L / M)``, and a front whose potential follows the ion
density runs near that speed.

Discretisation: the ion distribution on a uniform velocity grid ``[-v_max, v_max]``
(``velocity_cells`` bins) times the leaf cells of a uniform periodic 1D patchwork
hierarchy; finite volumes in both directions, the one-step MUSCL scheme (upwind face
value with the limited slope and the time-centred correction ``(1 - |c|)/2``: second
order in space and time, Fromm's scheme without the limiter), Strang splitting
``y(dt/2) v(dt) y(dt/2)`` with the field of the start of the step, then the loss and the
births. Ions that leave the velocity grid are lost and counted (`lost_velocity`).

Not in the model: the radial structure (``V_L`` and ``v_E`` are inputs), the electron
inertia and gyration, ion collisions with the gas (``tau_x`` lumps every ion loss), the
gas depletion, the sputtered metal. **Placeholders**: ``V_L``, ``f``, ``E_c`` and
``W_b`` are of the right order for Boeuf's DC case (Boeuf, *Plasma Sources Sci.
Technol.* 2023), not fitted; the ionization of the loaned electrons uses a Maxwellian
rate at ``2W/3``.

All energies and potentials in eV and V, densities in m^-3, times in s, lengths in m.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from gasdynamics import LIMITERS
from methodcard import ConvergenceProblem, method
from plasma_params.units import to_unit
from plasmacoll.constants import (
    ATOMIC_MASS,
    BOLTZMANN,
    ELEMENTARY_CHARGE,
)
from plasmacoll.datasets import variable
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import root_scalar
from scipy.special import erf
from scope_profiler import profile

from fluidplasma._profiling import _PROFILE_TAGS
from fluidplasma.driftfluid2d import EPSILON_0 as VACUUM_PERMITTIVITY

if TYPE_CHECKING:
    from patchwork import AMRHierarchy

__all__ = ["FrontState", "IonizationFront1D", "advect"]

ARGON_ION_MASS = 39.948 * ATOMIC_MASS


def advect(
    f: np.ndarray,
    speed: np.ndarray,
    dt: float,
    h: float,
    axis: int,
    *,
    periodic: bool = True,
    limiter: str = "vanleer",
) -> tuple[np.ndarray, np.ndarray]:
    """One conservative step of ``df/dt + d(c f)/ds = 0`` along ``axis`` of ``f``.

    ``speed`` is the advection speed, constant along ``axis`` and broadcast against
    ``f`` (one value per row or per column). The face value is the upwind cell's,
    plus half its limited slope times ``1 - |c|`` (``c = speed dt / h``, at most 1),
    so the scheme is second order in space and time on smooth profiles. A periodic
    axis wraps; otherwise nothing enters at the ends and what leaves is returned.

    Returns:
        The new ``f`` and the content that left through the lower and upper end along
        ``axis`` in the step (shape ``(2,)`` plus the other axes in order), zero on a
        periodic axis.
    """
    f = np.moveaxis(f, axis, 0)
    c = np.broadcast_to(np.moveaxis(np.asarray(speed * dt / h), axis, 0), f.shape)
    if np.max(np.abs(c)) > 1.0 + 1e-12:
        raise ValueError("the Courant number of the advection exceeds 1")
    if periodic:
        padded = np.concatenate([f[-2:], f, f[:2]])
        cp = np.concatenate([c[-2:], c, c[:2]])
    else:
        zero = np.zeros((2,) + f.shape[1:])
        padded = np.concatenate([zero, f, zero])
        cp = np.concatenate([c[:1], c[:1], c, c[-1:], c[-1:]])
    slope = LIMITERS[limiter](padded[1:-1] - padded[:-2], padded[2:] - padded[1:-1])
    # faces between padded cells j and j + 1, for j = 1 .. n + 1 (n + 1 faces)
    left, right = padded[1:-2], padded[2:-1]
    s_left, s_right = slope[:-1], slope[1:]
    cf = cp[2:-1]
    flux = np.where(
        cf >= 0.0,
        cf * (left + 0.5 * (1.0 - cf) * s_left),
        cf * (right - 0.5 * (1.0 + cf) * s_right),
    )
    new = f - (flux[1:] - flux[:-1])
    out = np.zeros((2,) + f.shape[1:])
    if not periodic:
        out[0] = np.maximum(-flux[0], 0.0)
        out[1] = np.maximum(flux[-1], 0.0)
    return np.moveaxis(new, 0, axis), out


def _advection_problem() -> ConvergenceProblem:
    """A smooth profile advected half round a periodic box, unlimited, at Courant 0.25.

    (After a whole period at Courant 0.5 the scheme's phase error cancels and the
    observed order is 3.)
    """

    def error(h: float) -> float:
        n = round(1.0 / h)
        x = (np.arange(n) + 0.5) * h
        f = (1.0 + 0.5 * np.sin(2.0 * np.pi * x))[:, None]
        dt = 0.25 * h
        steps = round(0.5 / dt)
        for _ in range(steps):
            f, _ = advect(f, np.ones((1, 1)), dt, h, 0, limiter="none")
        exact = 1.0 + 0.5 * np.sin(2.0 * np.pi * (x - steps * dt))
        return float(np.mean(np.abs(f[:, 0] - exact)))

    return ConvergenceProblem(error, steps=[1 / 32, 1 / 64, 1 / 128])


@dataclass
class FrontState:
    """The fields of an `IonizationFront1D` at one time (SI, potentials in V, energies in eV).

    Attributes:
        time: The time.
        y: The cell centres along the racetrack.
        potential: ``phi``, zero at its minimum.
        ion_density: ``n_i``, the integral of the distribution over velocity.
        electron_density: ``n_e``.
        ion_flux: ``n_i <v>``, the ions' flux along ``y`` in the lab frame.
        electron_energy: The electrons' mean energy ``W``.
        ionization_frequency: ``nu_iz + nu_b``, per electron.
        electron_speed: ``v_e``.
        hump_position: The rigid hump's centre, unwrapped across the period (NaN without
            a rigid hump).
    """

    time: float
    y: np.ndarray
    potential: np.ndarray
    ion_density: np.ndarray
    electron_density: np.ndarray
    ion_flux: np.ndarray
    electron_energy: np.ndarray
    ionization_frequency: np.ndarray
    electron_speed: np.ndarray
    hump_position: float = float("nan")


@method(
    equations={
        "ions": r"\partial_t f + v\,\partial_y f + \frac{eE}{M}\partial_v f = S(y)\,\mathcal M(v) - \frac{f}{\tau_x}, \qquad E = -\partial_y\varphi",
        "electron_speed": r"v_e = v_E \max\!\Big(1 - \frac{\varphi - \varphi_b}{V_L},\ u_{\min}\Big), \qquad \varphi_b = \min_y \varphi",
        "electron_flux": r"\partial_y(n_e v_e) = (\nu_{iz} + \nu_b - \tau_x^{-1} - \lambda)\,n_e, \qquad \int n_e\,dy = \int n_i\,dy",
        "electron_energy": r"v_e\,\partial_y W = f\,v_e\,\partial_y\varphi - \nu_{iz}E_c - \nu_a(W - W_b), \qquad W \ge W_b, \qquad \nu_{iz} = \kappa N_g k_{iz}(2W/3)",
        "poisson": r"-\varepsilon_0\,\partial_y^2\varphi = e\,(n_i - n_e[\varphi])",
        "newton": r"\Big(-\varepsilon_0\partial_y^2 + e\,\frac{\partial n_e}{\partial\varphi}\Big)\,\delta\varphi = -R(\varphi), \qquad \delta\varphi(\arg\min\varphi) = 0",
    },
    order=2,
    assumptions=(
        r"1D along the racetrack, periodic; the radial direction lumped into the layer voltage $V_L$ and the drift $v_E$",
        r"electrons in steady state along $y$ at every ion step ($L/v_E \ll$ the ion times); their density amplitude from global neutrality",
        r"ions collisionless in $y$, on a uniform velocity grid, finite volumes with the one-step MUSCL scheme, Strang splitting; the order is that of the advection of a smooth profile",
        r"births and the axial loss after the transport, with the field of the start of the step (first order in the coupling)",
    ),
    references=(
        "[Boeuf, Plasma Sources Sci. Technol. 32, 045001 (2023)](https://doi.org/10.1088/1361-6595/acc16c)",
        "van Leer, J. Comput. Phys. 32, 101 (1979)",
    ),
    problem=_advection_problem,
)
class IonizationFront1D:
    """Kinetic ions, lumped E x B electrons and Poisson along the racetrack; see the module.

    Args:
        hierarchy: A uniform, unrefined, periodic 1D patchwork hierarchy along ``y``
            (`uniform` builds one).
        pressure: The gas pressure in Pa.
        gas_temperature: The gas temperature in K (the ions are born at it).
        drift_speed: ``v_E``, the electrons' E x B speed along ``+y`` between the
            fronts, in m/s.
        layer_voltage: ``V_L``, the drop across the electron layer between the fronts.
        bulk_energy: ``W_b``, the electrons' mean energy between the fronts, in eV.
        loan_fraction: ``f``, the share of the potential the electrons gain climbing a
            hump.
        energy_cost: ``E_c``, the energy an electron loses per ionization (excitation
            included), in eV.
        axial_loss_time: ``tau_x``, the time on which ions (and the plasma) are lost
            to the target.
        ion_mass: The ion mass in kg (argon).
        ionization_rate: ``k_iz(T_e)`` in m^3/s of the temperature in eV; the argon fit
            of `globalplasma.magnetron.argon_ionization` by default.
        hold_density: Keep the total production equal to the total axial loss (a
            discharge at fixed current): by a uniform bulk ionization ``nu_b`` when the
            electron impact falls short, by the factor ``kappa < 1`` on it when it
            exceeds the loss (the power the discharge can give). Updated after every
            step.
        min_drift_fraction: ``u_min``, the floor of ``v_e / v_E``.
        anode_exchange: ``nu_a`` in 1/s: the current bridge. Hot electrons leave for
            the anode and bulk electrons take their place, so along the stream the
            mean energy relaxes to ``W_b`` at this rate (the density unchanged).
        hump_height: A target ``Delta phi`` in V. When given, ``nu_a`` is adjusted after
            every step, ``d ln nu_a / dt = (Delta phi - target) / (target tau_x)``,
            starting from ``anode_exchange`` (or ``1 / tau_x``): the hump height pinned
            by the current the bridge carries (``nu_a`` its multiplier).
        rigid_hump: A prescribed hump of this height ``Delta phi`` in V instead of
            Poisson (see the module), centred where `set_state` puts it.
        hump_width: ``w``, the rigid hump's width at half height, in m.
        hump_edge: ``d``, the width of its tanh edges, in m.
        hump_tracking: How the rigid hump moves: ``"production"`` or ``"ions"`` (see
            the module).
        max_speed: ``v_max`` of the ion velocity grid, in m/s; by default 1.25 times
            the speed an ion gains through ``layer_voltage``.
        velocity_cells: The number of bins of the velocity grid.
        limiter: The slope limiter (`gasdynamics.limiters.LIMITERS`).
        cfl: The Courant number in ``y`` and ``v``.
    """

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        pressure: float = 0.6,
        gas_temperature: float = 300.0,
        drift_speed: float = 3.85e5,
        layer_voltage: float = 100.0,
        bulk_energy: float = 11.0,
        loan_fraction: float = 0.42,
        energy_cost: float = 30.0,
        axial_loss_time: float = 0.8e-6,
        ion_mass: float = ARGON_ION_MASS,
        ionization_rate: Callable[[np.ndarray], Any] | None = None,
        hold_density: bool = True,
        min_drift_fraction: float = 0.05,
        anode_exchange: float = 0.0,
        hump_height: float | None = None,
        rigid_hump: float | None = None,
        hump_width: float = 0.01,
        hump_edge: float = 0.002,
        hump_tracking: str = "production",
        max_speed: float | None = None,
        velocity_cells: int = 240,
        limiter: str = "vanleer",
        cfl: float = 0.8,
    ) -> None:
        """Set up the grids and the Poisson operator; the plasma is empty until `set_state`."""
        from patchwork import CellOperator, CompositeCells

        if hierarchy.ndim != 1 or not hierarchy.periodic[0]:
            raise ValueError("the hierarchy must be 1D and periodic")
        if hierarchy.graded or len(hierarchy.patches) != 1:
            raise NotImplementedError("a uniform, unrefined hierarchy of one patch")
        if limiter not in LIMITERS:
            raise ValueError(f"limiter is one of {sorted(LIMITERS)}")
        if not 0.0 < cfl <= 1.0 or not 0.0 < min_drift_fraction < 1.0:
            raise ValueError("0 < cfl <= 1 and 0 < min_drift_fraction < 1")
        if velocity_cells < 4:
            raise ValueError("at least 4 velocity cells")
        if anode_exchange < 0.0 or (hump_height is not None and hump_height <= 0.0):
            raise ValueError("anode_exchange >= 0 and hump_height > 0")
        if rigid_hump is not None:
            if hump_height is not None:
                raise ValueError("a rigid hump has its height: no hump_height")
            if rigid_hump <= 0.0 or hump_width <= 0.0 or hump_edge <= 0.0:
                raise ValueError("rigid_hump, hump_width and hump_edge > 0")
            if hump_tracking not in ("production", "ions"):
                raise ValueError('hump_tracking is "production" or "ions"')
        self.hierarchy = hierarchy
        self.cells = CompositeCells(hierarchy)
        self.y = np.asarray(self.cells.centers)[:, 0]
        order = np.argsort(self.y)
        if not np.array_equal(order, np.arange(self.y.size)):
            raise NotImplementedError("the leaf cells must be in order along y")
        self.h = float(self.cells.sizes[0, 0])
        self.length = self.h * self.y.size
        self.rigid_hump = None if rigid_hump is None else float(rigid_hump)
        self.hump_width = to_unit(hump_width, "m", "hump_width")
        self.hump_edge = to_unit(hump_edge, "m", "hump_edge")
        self.hump_tracking = hump_tracking
        if self.rigid_hump is not None and self.hump_width + 4.0 * self.hump_edge > (
            self.length
        ):
            raise ValueError("the rigid hump (w + 4 d) must fit in the period")
        #: The rigid hump's centre, unwrapped across the period.
        self.hump_position = 0.5 * self.length
        self.pressure = to_unit(pressure, "Pa", "pressure")
        self.gas_temperature = to_unit(gas_temperature, "K", "gas_temperature")
        self.drift_speed = to_unit(drift_speed, "m / s", "drift_speed")
        self.layer_voltage = to_unit(layer_voltage, "V", "layer_voltage")
        self.bulk_energy = float(bulk_energy)
        self.loan_fraction = float(loan_fraction)
        self.energy_cost = float(energy_cost)
        self.axial_loss_time = to_unit(axial_loss_time, "s", "axial_loss_time")
        self.ion_mass = to_unit(ion_mass, "kg", "ion_mass")
        if ionization_rate is None:
            from globalplasma.magnetron import argon_ionization

            ionization_rate = argon_ionization
        self.ionization_rate: Callable[[np.ndarray], Any] = ionization_rate
        self.hold_density = bool(hold_density)
        self.min_drift_fraction = float(min_drift_fraction)
        self.limiter = limiter
        self.cfl = float(cfl)
        self.hump_height = None if hump_height is None else float(hump_height)
        if self.hump_height is not None and anode_exchange == 0.0:
            anode_exchange = 1.0 / self.axial_loss_time
        #: ``nu_a``: the rate of the anode exchange (`hump_height` adjusts it).
        self.anode_exchange = float(anode_exchange)
        self.gas_density = self.pressure / (BOLTZMANN * self.gas_temperature)
        # nu_iz(W) tabulated from W_b up to W_b + f V_L + 50 eV (linear between entries;
        # held at the last entry beyond)
        self._nu_table_start = self.bulk_energy
        self._nu_table_step = 0.05
        energies = self.bulk_energy + self._nu_table_step * np.arange(
            int((self.loan_fraction * self.layer_voltage + 50.0) / 0.05) + 2
        )
        self._nu_table = self.gas_density * np.asarray(
            self.ionization_rate(2.0 * energies / 3.0), dtype=float
        )
        # the velocity grid and the birth distribution (a Maxwellian, integrated per bin)
        # by default a quarter above the speed an ion gains falling through the layer
        top = (
            1.25
            * np.sqrt(
                2.0
                * ELEMENTARY_CHARGE
                * max(self.layer_voltage, self.rigid_hump or 0.0)
                / self.ion_mass
            )
            if max_speed is None
            else to_unit(max_speed, "m / s", "max_speed")
        )
        edges = np.linspace(-top, top, velocity_cells + 1)
        self.v = 0.5 * (edges[1:] + edges[:-1])
        self.dv = float(edges[1] - edges[0])
        sigma = np.sqrt(BOLTZMANN * self.gas_temperature / self.ion_mass)
        cdf = 0.5 * (1.0 + erf(edges / (np.sqrt(2.0) * sigma)))
        self.birth = np.diff(cdf) / (cdf[-1] - cdf[0])
        # -eps0 d^2/dy^2 on the leaf cells, per unit volume (patchwork's face couplings)
        operator = CellOperator(
            hierarchy,
            diffusion=VACUUM_PERMITTIVITY,
            reaction=0.0,
            faces={},
            coarse_fine="symmetric",
            factorize=False,
        )
        self._laplace = operator.stiffness.toarray() / self.cells.volumes[:, None]
        self.f = np.zeros((self.y.size, self.v.size))
        self.phi = np.zeros(self.y.size)
        self.bulk_ionization = 0.0
        #: ``kappa``: the factor on the electron-impact ionization (`hold_density`).
        self.ionization_scale = 1.0
        self.time = 0.0
        self.steps = 0
        #: The ions (per m^2 of the y-span: integrated over y) that left the velocity grid.
        self.lost_velocity = 0.0
        self.newton_iterations = 0
        self._electrons_cache: dict[str, np.ndarray] = {}
        #: The factorized Newton Jacobian, kept from step to step (a chord method):
        #: ``(index of the potential minimum, free cells, LU)``.
        self._factorization: tuple[int, np.ndarray, Any] | None = None

    @classmethod
    def uniform(cls, length: float = 0.08, cells: int = 400, **options: Any):
        """A model on ``cells`` uniform periodic cells over ``length`` (Boeuf's 8 cm)."""
        from patchwork import AMRHierarchy

        length = to_unit(length, "m", "length")
        if length <= 0.0 or cells < 8:
            raise ValueError("a positive length and at least 8 cells")
        hierarchy = AMRHierarchy((cells,), ((0.0, length),), periodic=(True,))
        return cls(hierarchy, **options)

    # -- the electrons ----------------------------------------------------------------

    def electrons(self, phi: np.ndarray, ion_total: float) -> dict[str, np.ndarray]:
        """The quasi-static electrons on the potential ``phi``.

        ``ion_total`` is ``sum(n_i)`` over the cells, which ``n_e`` matches. Returns the
        density, speed, mean energy, ionization frequency (``nu_iz``, without ``nu_b``)
        and the local response ``dn_e/dphi`` of the density.
        """
        n = phi.size
        psi = phi - phi.min()
        u = 1.0 - psi / self.layer_voltage
        floor = u <= self.min_drift_fraction
        v_e = self.drift_speed * np.where(floor, self.min_drift_fraction, u)
        start = int(np.argmin(phi))
        energy = np.empty(n)
        nu = np.empty(n)
        w = self.bulk_energy
        table, w0, dw = self._nu_table, self._nu_table_start, self._nu_table_step
        scale = self.ionization_scale
        last = table.size - 2
        loss = self.energy_cost * self.h / v_e
        relax = np.exp(-self.anode_exchange * self.h / v_e)  # the anode exchange
        climb = self.loan_fraction * (np.roll(phi, -1) - phi)
        slope = np.empty(n)
        clamped = np.zeros(n, dtype=bool)  # the energy entering the cell was clamped
        clamped[start] = True
        for step in range(n):
            i = (start + step) % n
            energy[i] = w
            x = (w - w0) / dw
            k = min(int(x), last)
            nu_i = scale * (table[k] + (x - k) * (table[k + 1] - table[k]))
            nu[i] = nu_i
            slope[i] = scale * (table[k + 1] - table[k]) / dw
            w = self.bulk_energy + (w - self.bulk_energy) * relax[i]
            w = w + climb[i] - nu_i * loss[i]
            if w < self.bulk_energy:
                w = self.bulk_energy
                clamped[(i + 1) % n] = True
        growth = (nu + self.bulk_ionization - 1.0 / self.axial_loss_time) / v_e
        lam = growth.sum() / (1.0 / v_e).sum()
        rate = (growth - lam / v_e) * self.h
        # the flux at the cell centres, marched from the potential minimum
        rolled = np.roll(rate, -start)
        log_flux = np.concatenate(([0.0], np.cumsum(0.5 * (rolled[1:] + rolled[:-1]))))
        log_flux = np.roll(log_flux - log_flux.max(), start)
        shape = np.exp(log_flux) / v_e
        density = shape * ion_total / shape.sum()
        return {
            "density": density,
            "speed": v_e,
            "energy": energy,
            "ionization": nu,
            "slowing": np.where(floor, 0.0, 1.0 / (self.layer_voltage * u)),
            "nu_slope": slope,
            "clamped": clamped,
            "loss": loss,
            "relax": relax,
            "excess": nu + self.bulk_ionization - 1.0 / self.axial_loss_time - lam,
            "start": np.array(start),
        }

    def electron_jacobian(self, el: dict[str, np.ndarray]) -> np.ndarray:
        """``dn_e/dphi`` (dense) of the electrons ``el``.

        Through ``v_e``: the local pile-up ``n_e / v_e``, the flux marched along the
        stream (``exp(int (nu - lambda) / v_e)``) and ``lambda``; through the
        ionization: the energy marched along the stream (the loan and the losses; the
        bulk ionization ``nu_b`` and the choice of the potential minimum held); then the global
        neutrality (the amplitude) and the reference ``phi_b`` (the column of the
        potential minimum takes minus the sum of the others: ``n_e`` depends on
        ``phi - phi_b`` only).
        """
        n = self.y.size
        h = self.h
        q = 1.0 / el["speed"]
        s = el["slowing"]
        excess = el["excess"]
        start = int(el["start"])
        order = (start + np.arange(n)) % n

        def march(x: np.ndarray) -> np.ndarray:
            """The trapezoid sum of ``x`` (rows by cell) along the stream from ``start``."""
            ordered = x[order]
            cumulative = np.zeros_like(ordered)
            cumulative[1:] = np.cumsum(0.5 * (ordered[1:] + ordered[:-1]), axis=0)
            result = np.empty_like(cumulative)
            result[order] = cumulative
            return result

        # the ionization through the energy, marched along the stream:
        # W_j = W_b + (W_i - W_b) e^{-r_i} + f (phi_j - phi_i) - nu(W_i) E_c h / v_i,
        # r_i = nu_a h / v_i, held at W_b where clamped
        loss, nu, slope = el["loss"], el["ionization"], el["nu_slope"]
        relax = el["relax"]
        # d(W_i - W_b) e^{-r_i} / d phi_i through v_i: -(W_i - W_b) e^{-r_i} r_i s_i
        exchange = (el["energy"] - self.bulk_energy) * relax * (-np.log(relax)) * s
        d_energy = np.zeros((n, n))
        row = np.zeros(n)
        f = self.loan_fraction
        for m in range(n - 1):
            i, j = order[m], order[m + 1]
            d_energy[i] = row
            if el["clamped"][j]:
                row = np.zeros(n)
            else:
                row = row * (relax[i] - loss[i] * slope[i])
                row[j] += f
                row[i] -= f + loss[i] * nu[i] * s[i] + exchange[i]
        d_energy[order[-1]] = row
        d_nu = slope[:, None] * d_energy
        # d lambda / d phi_k: through v_e and through nu
        dlam = (q * s * excess + q @ d_nu) / q.sum()
        dlog = march(np.diag(excess * h * q * s) + (h * q)[:, None] * d_nu) - np.outer(
            march(h * q), dlam
        )
        dlog[np.arange(n), np.arange(n)] += s  # n_e = flux / v_e
        density = el["density"]
        dn = density[:, None] * (dlog - (density @ dlog)[None, :] / density.sum())
        dn[:, start] -= dn.sum(axis=1)
        return dn

    @profile("fluidplasma.IonizationFront1D.poisson", tags=_PROFILE_TAGS)
    def solve_potential(
        self, *, tol: float = 1.0e-6, max_iterations: int = 60, max_change: float = 5.0
    ) -> int:
        """Poisson with the electrons of the potential, by Newton's method; the iterations.

        Converged when the largest change of ``phi`` is below ``tol`` V. A change is
        capped at ``max_change`` V. Leaves ``phi`` zero at its minimum. The factorized
        Jacobian is kept from step to step and renewed when an iteration shrinks the
        change by less than a factor 0.3 or the potential minimum moves.
        """
        e = ELEMENTARY_CHARGE
        n_i = self.f.sum(axis=1)
        total = float(n_i.sum())
        phi = self.phi
        iterations = 0
        biggest = np.inf
        fresh = False
        while biggest >= tol:
            if iterations == max_iterations:
                raise RuntimeError(
                    f"Poisson did not converge in {max_iterations} Newton iterations "
                    f"(last change {biggest:.2e} V)"
                )
            iterations += 1
            el = self.electrons(phi, total)
            residual = self._laplace @ phi - e * (n_i - el["density"])
            start = int(el["start"])
            if self._factorization is None or self._factorization[0] != start:
                # phi is defined up to a constant: hold the minimum, drop its row
                jacobian = self._laplace + e * self.electron_jacobian(el)
                keep = np.arange(phi.size) != start
                self._factorization = (
                    start,
                    keep,
                    lu_factor(jacobian[np.ix_(keep, keep)]),
                )
                fresh = True
            _, keep, lu = self._factorization
            change = np.zeros(phi.size)
            change[keep] = lu_solve(lu, -residual[keep])
            previous, biggest = biggest, float(np.max(np.abs(change)))
            if not fresh and biggest > 0.3 * previous:
                self._factorization = None  # converging slowly: a new Jacobian
            fresh = False
            if biggest > max_change:
                change *= max_change / biggest
            phi = phi + change
            phi = phi - phi.min()
        self.phi = phi
        self._electrons_cache = self.electrons(phi, total)
        self.newton_iterations += iterations
        return iterations

    def _offsets(self, position: float) -> np.ndarray:
        """``y - position`` folded into ``[-L/2, L/2)``."""
        return (self.y - position + 0.5 * self.length) % self.length - 0.5 * self.length

    def rigid_potential(self, position: float) -> np.ndarray:
        """The rigid hump centred at ``position``: ``Delta phi`` at the centre, zero far off."""
        if self.rigid_hump is None:
            raise ValueError("the model has no rigid hump")
        xi = self._offsets(position)
        w, d = self.hump_width, self.hump_edge
        profile = 0.5 * (np.tanh((xi + 0.5 * w) / d) - np.tanh((xi - 0.5 * w) / d))
        return self.rigid_hump * profile / np.tanh(0.5 * w / d)

    def _update_potential(self) -> None:
        """Poisson, or the rigid hump at its position and the electrons on it."""
        if self.rigid_hump is None:
            self.solve_potential()
            return
        phi = self.rigid_potential(self.hump_position)
        self.phi = phi - phi.min()
        self._electrons_cache = self.electrons(self.phi, float(self.f.sum()))

    def _hump_centroid(self, weight: np.ndarray, position: float) -> float:
        """The centroid of ``weight`` under the hump at ``position``, from its centre."""
        xi = self._offsets(position)
        under = weight * self.rigid_potential(position)
        return float((under * xi).sum() / under.sum())

    def _move_hump(self, dt: float) -> None:
        """Advance the rigid hump's position by the ionization (``hump_tracking``)."""
        position = self.hump_position
        if self.hump_tracking == "production":
            el = self._electrons_cache
            centroid = self._hump_centroid(el["density"] * el["ionization"], position)
            self.hump_position += (1.0 - np.exp(-dt / self.axial_loss_time)) * centroid
            return
        # "ions": the position where the ions under the hump are centred (a root, not an
        # iteration: moving to the centroid every step runs away)
        n_i = self.f.sum(axis=1)
        excess = n_i - n_i.min()
        if excess.sum() <= 1.0e-9 * n_i.sum():
            return  # a flat density has no centroid
        reach = 0.5 * self.hump_width
        low, high = position - reach, position + reach
        if self._hump_centroid(excess, low) * self._hump_centroid(excess, high) < 0.0:
            self.hump_position = float(
                root_scalar(
                    lambda p: self._hump_centroid(excess, p),
                    bracket=(low, high),
                    method="brentq",
                    xtol=1e-6 * self.h,
                ).root
            )

    def _update_bulk_ionization(self) -> None:
        """``nu_b`` and ``kappa`` that make the total production the total axial loss."""
        if not self.hold_density:
            return
        el = self._electrons_cache
        n_e = el["density"]
        impact = float((n_e * el["ionization"]).sum()) / self.ionization_scale
        lost = float(self.f.sum()) / self.axial_loss_time
        if impact >= lost:
            self.ionization_scale, self.bulk_ionization = lost / impact, 0.0
        else:
            self.ionization_scale = 1.0
            self.bulk_ionization = (lost - impact) / float(n_e.sum())

    # -- the state --------------------------------------------------------------------

    def set_state(
        self,
        density: float | np.ndarray | Callable[[np.ndarray], Any],
        *,
        hump_position: float | None = None,
    ):
        """Ions at rest (born at the gas temperature) of ``density(y)``, and their potential.

        ``hump_position`` centres the rigid hump (the middle of the period by default).
        """
        if hump_position is not None:
            self.hump_position = to_unit(hump_position, "m", "hump_position")
        values = density(self.y) if callable(density) else density
        n_i = np.broadcast_to(np.asarray(values, dtype=float), self.y.shape)
        if np.any(n_i < 0.0):
            raise ValueError("a density is not negative")
        self.f = n_i[:, None] * self.birth[None, :]
        self.phi = np.zeros(self.y.size)
        self._update_potential()
        self._update_bulk_ionization()

    def state(self) -> FrontState:
        """The fields now."""
        el = self._electrons_cache
        return FrontState(
            time=self.time,
            y=self.y.copy(),
            potential=self.phi.copy(),
            ion_density=self.f.sum(axis=1),
            electron_density=el["density"].copy(),
            ion_flux=self.f @ self.v,
            electron_energy=el["energy"].copy(),
            ionization_frequency=el["ionization"] + self.bulk_ionization,
            electron_speed=el["speed"].copy(),
            hump_position=(
                float("nan") if self.rigid_hump is None else self.hump_position
            ),
        )

    # -- time stepping ----------------------------------------------------------------

    def field(self) -> np.ndarray:
        """The azimuthal field ``E = -dphi/dy`` at the cell centres (centred difference)."""
        return -(np.roll(self.phi, -1) - np.roll(self.phi, 1)) / (2.0 * self.h)

    def time_step(self) -> float:
        """The largest stable step: ``cfl`` times the crossing of a cell and of a bin."""
        acceleration = ELEMENTARY_CHARGE * np.max(np.abs(self.field())) / self.ion_mass
        limits = [self.h / np.max(np.abs(self.v)), 0.2 * self.axial_loss_time]
        if acceleration > 0.0:
            limits.append(self.dv / acceleration)
        return self.cfl * min(limits)

    @profile("fluidplasma.IonizationFront1D.step", tags=_PROFILE_TAGS)
    def step(self, dt: float | None = None) -> float:
        """Advance by ``dt`` (the stable step by default); returns the step taken."""
        if dt is None:
            dt = self.time_step()
        el = self._electrons_cache
        source = el["density"] * (el["ionization"] + self.bulk_ionization)
        acceleration = ELEMENTARY_CHARGE * self.field() / self.ion_mass
        f = self.f
        f, _ = advect(f, self.v[None, :], 0.5 * dt, self.h, 0, limiter=self.limiter)
        f, out = advect(
            f,
            acceleration[:, None],
            dt,
            self.dv,
            1,
            periodic=False,
            limiter=self.limiter,
        )
        self.lost_velocity += float(out.sum()) * self.h
        f, _ = advect(f, self.v[None, :], 0.5 * dt, self.h, 0, limiter=self.limiter)
        # the loss and the births over the step, exact for a constant source
        decay = np.exp(-dt / self.axial_loss_time)
        born = self.axial_loss_time * (1.0 - decay) * source
        f = f * decay + born[:, None] * self.birth[None, :]
        self.f = np.maximum(f, 0.0)
        self.time += dt
        self.steps += 1
        if self.rigid_hump is not None:
            self._move_hump(dt)
        self._update_potential()
        self._update_bulk_ionization()
        if self.hump_height is not None:
            miss = (float(self.phi.max()) - self.hump_height) / self.hump_height
            self.anode_exchange *= np.exp(miss * dt / self.axial_loss_time)
        return dt

    @profile("fluidplasma.IonizationFront1D.run", tags=_PROFILE_TAGS)
    def run(self, duration: float, *, every: float | None = None) -> xr.Dataset:
        """Advance by ``duration``, recording the fields every ``every`` (50 records)."""
        end = self.time + duration
        every = duration / 50 if every is None else every
        records = [self.state()]
        next_record = self.time + every
        while self.time < end - 1e-15 * end:
            dt = min(self.time_step(), end - self.time, next_record - self.time)
            self.step(dt)
            if self.time >= next_record - 1e-12 * every or self.time >= end:
                records.append(self.state())
                next_record += every
        return self.to_dataset(records)

    # -- results ----------------------------------------------------------------------

    def to_dataset(self, records: list[FrontState]) -> xr.Dataset:
        """Recorded states as a dataset over ``time`` and ``y``."""
        stack = {
            name: np.array([getattr(r, name) for r in records])
            for name in (
                "potential",
                "ion_density",
                "electron_density",
                "ion_flux",
                "electron_energy",
                "ionization_frequency",
                "electron_speed",
            )
        }
        dims = ("time", "y")
        return xr.Dataset(
            {
                "potential": variable(dims, stack["potential"], "potential", "V"),
                "ion_density": variable(
                    dims, stack["ion_density"], "ion density", "m^-3"
                ),
                "electron_density": variable(
                    dims, stack["electron_density"], "electron density", "m^-3"
                ),
                "ion_flux": variable(dims, stack["ion_flux"], "ion flux", "m^-2 s^-1"),
                "electron_energy": variable(
                    dims, stack["electron_energy"], "electron mean energy", "eV"
                ),
                "ionization_frequency": variable(
                    dims, stack["ionization_frequency"], "ionization frequency", "s^-1"
                ),
                "electron_speed": variable(
                    dims, stack["electron_speed"], "electron drift speed", "m/s"
                ),
                "hump_position": variable(
                    "time",
                    [r.hump_position for r in records],
                    "rigid hump centre",
                    "m",
                ),
            },
            coords={
                "time": variable("time", [r.time for r in records], "time", "s"),
                "y": variable("y", self.y, "azimuthal position", "m"),
            },
            attrs={
                "layer_voltage": self.layer_voltage,
                "drift_speed": self.drift_speed,
                "axial_loss_time": self.axial_loss_time,
                "pressure": self.pressure,
            },
        )

    @staticmethod
    def front_position(dataset: xr.Dataset, *, harmonic: bool = False) -> xr.DataArray:
        """The position of the potential maximum over time, unwrapped across the period.

        Sub-cell by a parabola through the maximum and its neighbours. A new maximum that
        forms ahead of the old one makes this position jump; with ``harmonic`` it is the
        crest of the fundamental (the phase of the first Fourier mode of the potential),
        which moves continuously and is the phase of a wave that fills the period.
        """
        phi = dataset["potential"].values
        y = dataset["y"].values
        h = float(y[1] - y[0])
        length = h * y.size
        if harmonic:
            mode = (phi * np.exp(-2j * np.pi * y / length)).sum(axis=1)
            position = -np.unwrap(np.angle(mode)) * length / (2.0 * np.pi)
            return xr.DataArray(
                position,
                coords={"time": dataset["time"]},
                dims="time",
                attrs={"long_name": "crest of the fundamental", "units": "m"},
            )
        j = np.argmax(phi, axis=1)
        rows = np.arange(phi.shape[0])
        a, b, c = phi[rows, j - 1], phi[rows, j], phi[rows, (j + 1) % y.size]
        curvature = a - 2.0 * b + c
        offset = np.where(
            curvature < 0.0,
            0.5 * (a - c) / np.where(curvature < 0, curvature, 1.0),
            0.0,
        )
        position = (
            np.unwrap(2.0 * np.pi * (y[j] + offset * h) / length)
            * length
            / (2.0 * np.pi)
        )
        return xr.DataArray(
            position,
            coords={"time": dataset["time"]},
            dims="time",
            attrs={"long_name": "front position", "units": "m"},
        )
