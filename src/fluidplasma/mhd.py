r"""MHD in two dimensions on a patchwork hierarchy.

`MHD2D` solves the equations of ideal magnetohydrodynamics in a plane ``(x, y)``
with all three components of the velocity and the magnetic field (2.5D), in
Heaviside–Lorentz units with :math:`\mu_0 = 1` (the field in units of
:math:`\sqrt{\mu_0}`):

.. math::

    \partial_t\rho + \nabla\cdot(\rho\mathbf u) = 0, \qquad
    \partial_t(\rho\mathbf u) + \nabla\cdot\big(\rho\mathbf u\mathbf u
        + p_T - \mathbf B\mathbf B\big) = 0,

    \partial_t E + \nabla\cdot\big((E + p_T)\mathbf u
        - (\mathbf u\cdot\mathbf B)\mathbf B\big) = 0, \qquad
    \partial_t\mathbf B = \nabla\times(\mathbf u\times\mathbf B),

with :math:`p_T = p + |\mathbf B|^2/2` and
:math:`E = p/(\gamma - 1) + \rho|\mathbf u|^2/2 + |\mathbf B|^2/2`. With a uniform
resistivity :math:`\eta` (a magnetic diffusivity in these units) the electric field
gains :math:`\eta\mathbf J`, :math:`\mathbf J = \nabla\times\mathbf B`, and the energy flux
:math:`\eta\,\mathbf J\times\mathbf B` (the Ohmic heating stays in the energy); the
Lundquist number of a layer of length :math:`L` is :math:`S = L v_A/\eta`.

Two further optional terms:

- *Braginskii (anisotropic) heat conduction*: the energy flux gains :math:`\mathbf q =
  -\kappa_\parallel\,\mathbf b(\mathbf b\cdot\nabla T) - \kappa_\perp\nabla T` with
  :math:`\mathbf b = \mathbf B/|\mathbf B|` and :math:`T = p/\rho`, uniform
  conductivities; the gradient across a face in the parallel term is the
  monotonized-central average of its four neighbours (Sharma and Hammett 2007),
  which keeps the temperature from overshooting where the field is oblique to the
  grid;
- *gravity*: a uniform acceleration :math:`\mathbf g`, with the sources
  :math:`\rho\mathbf g` of the momentum and :math:`\rho\mathbf u\cdot\mathbf g` of the
  energy. They are not well balanced: a hydrostatic atmosphere keeps spurious
  velocities that fall at first order with the cell size (about 6e-4 at a density
  jump of two, 32 cells across the Rayleigh–Taylor box, `MHD2D.rayleigh_taylor`).

**The mesh is patchwork's.** The model owns no grid: it allocates its fields on
an `patchwork.AMRHierarchy` and uses the hierarchy's halo exchange, flux register
and restriction. A uniform grid is a hierarchy of one level; refined patches
are patches of finer levels, fixed or regridded on the current density
(`MHD2D.current_tags`, `MHD2D.regrid`); all levels take the same time step.

**The magnetic field.** The density, the momentum, the energy and :math:`B_z`
are cell-centered conserved fields. The in-plane field is the curl of a vector
potential :math:`A_z` on the nodes, plus a uniform mean field
:math:`\mathbf B_0`:

.. math::

    B_x = B_{0x} + \partial_y A_z, \qquad B_y = B_{0y} - \partial_x A_z,

taken as the flux through every cell face (the difference of :math:`A_z` at the
face's two nodes). This is the face (Raviart–Thomas) value of the field as the
rotated gradient of a nodal (Q1) potential, the 2D form of constrained transport:
the discrete divergence of every cell is zero to round-off whatever :math:`A_z`
is, and :math:`A_z` advances with the electric field at the nodes,
:math:`\partial_t A_z = -E_z`. On a refined hierarchy the nodes a coarse and a fine
patch share carry the fine value (`patchwork.AMRHierarchy.restrict`), so the flux
through a coarse face equals the sum of the fine fluxes through it, and the
divergence of the composite mesh is zero to round-off as well. The fine halos of
:math:`A_z` are interpolated quadratically from the level below (the conserved fields'
bilinearly), so the current at a coarse–fine edge stays second order. :math:`\mathbf B_0`
lets a periodic domain carry a net flux, which a periodic :math:`A_z` cannot.

**Numerics.** MUSCL reconstruction of the primitive variables (the slope limiters
of `gasdynamics.limiters`), the HLLD Riemann solver (Miyoshi and Kusano 2005) with the
face-normal field taken from :math:`A_z`, the electric field at the nodes by the
upwind "CT-contact" average of the face fluxes (Gardiner and Stone 2005), Heun's
method (SSP-RK2), and refluxing (`patchwork.FluxRegister`) at coarse–fine faces.
Where a reconstructed density or pressure is not positive the face falls back to
first order. The primitive variables, the reconstruction, the Riemann solver, the
CT-contact average, the resistive and conductive face terms and the stable step run as
compiled kernels over whole blocks (``fluidplasma.kernels``: Pyccel through cunumpy, their
NumPy versions where Pyccel is missing), on work arrays kept per patch. The resistive and conductive terms are explicit
(``J_z`` at the nodes from the face fields, ``J_x``, ``J_y`` at the faces from ``B_z``),
and the step keeps within the diffusion limit of the finest cells.

**Boundaries.** Periodic axes are those the hierarchy declares periodic. The faces
of each other axis are outflow (zero-gradient) boundaries or perfectly conducting,
reflecting walls (``boundaries={"y": "wall"}``): the halo mirrors the cells with the
normal velocity reversed, :math:`A_z` is odd about its wall value so the normal field
stays zero, the electric field along the wall is zero, and nothing but the pressure
crosses it.

patchwork is an optional dependency of fluidplasma (the ``spatial`` extra): install it to
use this module.

**Regridding.** `MHD2D.regrid` moves the conserved fields (their integrals kept) and
interpolates :math:`A_z` bilinearly onto new patches, so the field stays
divergence-free; a state can be set again on the new patches (`set_state`), e.g. to
resolve an initial current sheet the base level cannot.

**On the GPU.** ``MHD2D(..., backend="cupy")`` puts the per-patch work buffers and the
kernels on the device (cunumpy's dispatch) while the hierarchy's fields stay NumPy, since
patchwork exchanges their halos, refluxes and restricts them in NumPy: each patch is copied
in and its fluxes out per stage. Two or three times faster per step on large patches
(512x512), no faster on small ones, where the kernels are a tenth of the step.

**Not yet.** Viscosity, the r–z metric and graded axes (slab and cylinder geometry only
in the sense of a Cartesian plane; no toroidal geometry); MPI is parallel over patches (the fields of a patch are not split between
ranks): place the patches with ``placement="morton"`` or ``"balanced"``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import xarray as xr
from gasdynamics import LIMITER_CODES, LIMITERS
from methodcard import ConvergenceProblem, method
from plasmacoll.datasets import variable
from scope_profiler import profile

from fluidplasma._profiling import _PROFILE_TAGS
from fluidplasma.kernels.ct_contact import kernel as ct_contact
from fluidplasma.kernels.mhd_conductive import kernel as mhd_conductive
from fluidplasma.kernels.mhd_primitive import kernel as mhd_primitive
from fluidplasma.kernels.mhd_rate import kernel as mhd_rate
from fluidplasma.kernels.mhd_resistive import kernel as mhd_resistive
from fluidplasma.kernels.mhd_sweep import kernel as mhd_sweep

if TYPE_CHECKING:
    from patchwork import AMRHierarchy, Patch

__all__ = ["CONSERVED", "MHD2D", "harris_sheets", "hlld_flux", "sheet_diagnostics"]

#: Halo width of every field: two cells for the MUSCL stencil of a face.
HALO = 2
#: The cell-centered conserved fields, in this order.
CONSERVED = ("density", "momentum_x", "momentum_y", "momentum_z", "energy", "bz")
#: The boundary kinds of a non-periodic axis.
BOUNDARIES = ("outflow", "wall")
#: The rows of the x- and y-sweep fluxes (``mhd_sweep``) of each conserved field.
_FLUX_ROWS = ((0, 1, 2, 3, 4, 6), (0, 2, 1, 3, 4, 6))
#: The flux rows zeroed at a wall: all but the normal momentum and normal-field rows.
_WALL_ROWS = [0, 2, 3, 4, 6]
#: Relative size below which the HLLD star-state denominator counts as zero.
_DEGENERATE = 1.0e-12
#: The jump of a potential across a periodic box, over its range, that `set_state` removes.
_PERIODIC_JUMP = 1.0e-10

Value = float | np.ndarray | Callable[..., Any]


# The Riemann solver --------------------------------------------------------------#
def _fast_speed(rho, p, bn, bt1, bt2, gamma):
    """The fast magnetosonic speed along the normal."""
    a2 = gamma * p / rho
    b2 = (bn**2 + bt1**2 + bt2**2) / rho
    root = np.sqrt(np.maximum((a2 + b2) ** 2 - 4.0 * a2 * bn**2 / rho, 0.0))
    return np.sqrt(0.5 * (a2 + b2 + root))


def _conserved(state, bn, gamma):
    """Conserved variables (rho, m_n, m_t1, m_t2, E, B_t1, B_t2) of a normal state."""
    rho, vn, vt1, vt2, p, bt1, bt2 = state
    energy = (
        p / (gamma - 1.0)
        + 0.5 * rho * (vn**2 + vt1**2 + vt2**2)
        + 0.5 * (bn**2 + bt1**2 + bt2**2)
    )
    return np.stack((rho, rho * vn, rho * vt1, rho * vt2, energy, bt1, bt2))


def _flux(state, cons, bn):
    """The flux along the normal of a state and its conserved variables."""
    rho, vn, vt1, vt2, p, bt1, bt2 = state
    pt = p + 0.5 * (bn**2 + bt1**2 + bt2**2)
    vb = vn * bn + vt1 * bt1 + vt2 * bt2
    return np.stack(
        (
            rho * vn,
            rho * vn**2 + pt - bn**2,
            rho * vn * vt1 - bn * bt1,
            rho * vn * vt2 - bn * bt2,
            (cons[4] + pt) * vn - bn * vb,
            bt1 * vn - bn * vt1,
            bt2 * vn - bn * vt2,
        )
    )


@method(
    equations={
        "speeds": r"S_L = \min(u_L, u_R) - \max(c_{fL}, c_{fR}), \quad S_R = \max(u_L, u_R) + \max(c_{fL}, c_{fR}), \quad S_L^* = S_M - \frac{|B_n|}{\sqrt{\rho_L^*}}, \quad S_R^* = S_M + \frac{|B_n|}{\sqrt{\rho_R^*}}",
        "contact": r"S_M = \frac{(S_R - u_R)\rho_R u_R - (S_L - u_L)\rho_L u_L - p_{TR} + p_{TL}}{(S_R - u_R)\rho_R - (S_L - u_L)\rho_L}",
        "star": r"\rho^*_K = \rho_K\frac{S_K - u_K}{S_K - S_M}, \quad \mathbf v^*_{tK} = \mathbf v_{tK} - B_n\mathbf B_{tK}\frac{S_M - u_K}{\rho_K(S_K - u_K)(S_K - S_M) - B_n^2}, \quad \mathbf B^*_{tK} = \mathbf B_{tK}\frac{\rho_K(S_K - u_K)^2 - B_n^2}{\rho_K(S_K - u_K)(S_K - S_M) - B_n^2}",
        "double_star": r"\mathbf v^{**}_t = \frac{\sqrt{\rho_L^*}\mathbf v^*_{tL} + \sqrt{\rho_R^*}\mathbf v^*_{tR} + (\mathbf B^*_{tR} - \mathbf B^*_{tL})\operatorname{sgn}B_n}{\sqrt{\rho_L^*} + \sqrt{\rho_R^*}}",
    },
    assumptions=(
        "ideal MHD, a gamma-law gas; the normal field is one value on both sides of the face",
        "where the star denominator vanishes (B_t = 0 and B_n^2 = rho (S - u)(S - S_M)) the tangential velocity and field keep their values",
    ),
    references=(
        "[Miyoshi and Kusano, J. Comput. Phys. 208, 315 (2005)](https://doi.org/10.1016/j.jcp.2005.02.017)",
    ),
)
def hlld_flux(
    left: np.ndarray, right: np.ndarray, bn: np.ndarray, gamma: float
) -> np.ndarray:
    """The HLLD flux through faces between two states.

    Args:
        left: The state left of each face, ``(7, ...)``: density, normal velocity,
            the two tangential velocities, pressure and the two tangential field
            components.
        right: The state right of each face, the same way.
        bn: The normal field at each face, ``(...)``.
        gamma: The adiabatic index.

    Returns:
        The flux of (density, normal momentum, the two tangential momenta, energy,
        the two tangential field components), ``(7, ...)``.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    bn = np.asarray(bn, dtype=float)
    ul, ur = _conserved(left, bn, gamma), _conserved(right, bn, gamma)
    fl, fr = _flux(left, ul, bn), _flux(right, ur, bn)
    rl, vl, pl = left[0], left[1], left[4]
    rr, vr, pr = right[0], right[1], right[4]
    ptl = pl + 0.5 * (bn**2 + left[5] ** 2 + left[6] ** 2)
    ptr = pr + 0.5 * (bn**2 + right[5] ** 2 + right[6] ** 2)
    cf = np.maximum(
        _fast_speed(rl, pl, bn, left[5], left[6], gamma),
        _fast_speed(rr, pr, bn, right[5], right[6], gamma),
    )
    sl = np.minimum(vl, vr) - cf
    sr = np.maximum(vl, vr) + cf
    dl, dr = (sl - vl) * rl, (sr - vr) * rr
    sm = (dr * vr - dl * vl - ptr + ptl) / (dr - dl)
    pts = (dr * ptl - dl * ptr + dl * dr * (vr - vl)) / (dr - dl)

    def star(state, cons, s, d, pt):
        vn = state[1]
        rho_s = d / (s - sm)
        den = d * (s - sm) - bn**2
        degenerate = np.abs(den) < _DEGENERATE * (pt + bn**2)
        safe = np.where(degenerate, 1.0, den)
        vt = np.where(
            degenerate, state[2:4], state[2:4] - bn * state[5:7] * (sm - vn) / safe
        )
        bt = np.where(
            degenerate, state[5:7], state[5:7] * (d * (s - vn) - bn**2) / safe
        )
        vb = vn * bn + state[2] * state[5] + state[3] * state[6]
        vb_s = sm * bn + vt[0] * bt[0] + vt[1] * bt[1]
        energy = ((s - vn) * cons[4] - pt * vn + pts * sm + bn * (vb - vb_s)) / (s - sm)
        return (
            np.stack(
                (rho_s, rho_s * sm, rho_s * vt[0], rho_s * vt[1], energy, bt[0], bt[1])
            ),
            vt,
            bt,
        )

    usl, vtl, btl = star(left, ul, sl, dl, ptl)
    usr, vtr, btr = star(right, ur, sr, dr, ptr)
    sql, sqr = np.sqrt(usl[0]), np.sqrt(usr[0])
    sign = np.sign(bn)
    vt2 = (sql * vtl + sqr * vtr + (btr - btl) * sign) / (sql + sqr)
    bt2 = (sql * btr + sqr * btl + sql * sqr * (vtr - vtl) * sign) / (sql + sqr)
    vb2 = sm * bn + vt2[0] * bt2[0] + vt2[1] * bt2[1]

    def double_star(us, vt, bt, sq, side):
        vb_s = sm * bn + vt[0] * bt[0] + vt[1] * bt[1]
        energy = us[4] + side * sq * (vb_s - vb2) * sign
        return np.stack(
            (us[0], us[0] * sm, us[0] * vt2[0], us[0] * vt2[1], energy, bt2[0], bt2[1])
        )

    uddl = double_star(usl, vtl, btl, sql, -1.0)
    uddr = double_star(usr, vtr, btr, sqr, 1.0)
    ssl = sm - np.abs(bn) / sql
    ssr = sm + np.abs(bn) / sqr
    fsl = fl + sl * (usl - ul)
    fsr = fr + sr * (usr - ur)
    return np.select(
        [sl >= 0.0, ssl >= 0.0, sm >= 0.0, ssr >= 0.0, sr >= 0.0],
        [fl, fsl, fsl + ssl * (uddl - usl), fsr + ssr * (uddr - usr), fsr],
        fr,
    )


# Convergence problem -------------------------------------------------------------#
def _alfven_problem() -> ConvergenceProblem:
    """The oblique circularly polarized Alfvén wave after one period (Tóth 2000)."""

    def error(h: float) -> float:
        cells = round(1.0 / h)
        model, exact = MHD2D.alfven_wave(cells, limiter="none")
        model.run(model.period)
        by = model.dataset()["magnetic_field_y"].values
        return float(np.mean(np.abs(by - exact["magnetic_field_y"].values)))

    return ConvergenceProblem(error, steps=[1 / 8, 1 / 16, 1 / 32])


# Helpers -------------------------------------------------------------------------#
def _host(array):
    """``array`` as a NumPy array, wherever it lives."""
    if isinstance(array, np.ndarray):
        return array
    return np.asarray(xp.get_array_module(array).asnumpy(array))


def _outflow_cells(array: np.ndarray, axis: int, lower: bool, upper: bool) -> None:
    """Zero-gradient halo cells at the domain's faces along ``axis``."""
    h = HALO
    moved = np.moveaxis(array, axis, 0)
    if lower:
        moved[:h] = moved[h]
    if upper:
        moved[-h:] = moved[-h - 1]


def _outflow_nodes(array: np.ndarray, axis: int, lower: bool, upper: bool) -> None:
    """Halo nodes of ``A_z`` extrapolated linearly at the domain's faces along ``axis``.

    The field component that the gradient along ``axis`` gives (the tangential
    field of the boundary face) then continues unchanged into the halo.
    """
    h = HALO
    moved = np.moveaxis(array, axis, 0)
    if lower:
        edge, inner = moved[h].copy(), moved[h + 1].copy()
        for k in range(1, h + 1):
            moved[h - k] = edge + k * (edge - inner)
    if upper:
        edge, inner = moved[-h - 1].copy(), moved[-h - 2].copy()
        for k in range(1, h + 1):
            moved[-h - 1 + k] = edge + k * (edge - inner)


def _wall_cells(
    array: np.ndarray, axis: int, lower: bool, upper: bool, sign: float = 1.0
) -> None:
    """Mirrored halo cells at walls along ``axis``; ``sign`` -1 for the normal momentum."""
    h = HALO
    moved = np.moveaxis(array, axis, 0)
    if lower:
        for k in range(h):
            moved[h - 1 - k] = sign * moved[h + k]
    if upper:
        n = moved.shape[0]
        for k in range(h):
            moved[n - h + k] = sign * moved[n - h - 1 - k]


def _wall_nodes(array: np.ndarray, axis: int, lower: bool, upper: bool) -> None:
    """Halo nodes of ``A_z`` odd about the wall nodes: zero normal field, even tangential."""
    h = HALO
    moved = np.moveaxis(array, axis, 0)
    if lower:
        wall = moved[h].copy()
        for k in range(1, h + 1):
            moved[h - k] = 2.0 * wall - moved[h + k]
    if upper:
        n = moved.shape[0]
        wall = moved[n - h - 1].copy()
        for k in range(1, h + 1):
            moved[n - h - 1 + k] = 2.0 * wall - moved[n - h - 1 - k]


def _face_blocks(
    hierarchy: AMRHierarchy, patch: Patch, points: tuple[bool, ...], axis: int
) -> list[tuple[tuple, tuple]]:
    """Where ``patch`` touches the two sides of ``axis``.

    For each side: the index into the patch's own array and that into `_periodic_faces`.
    """
    lower, upper = patch.box[axis]
    result = []
    for side, touches in (
        (0, lower == 0),
        (-1, upper == hierarchy.level_shape(patch.level)[axis]),
    ):
        if touches:
            own: list = [slice(None)] * hierarchy.ndim
            there: list = [
                slice(lo, hi + on_nodes)
                for (lo, hi), on_nodes in zip(patch.box, points, strict=True)
            ]
            own[axis] = there[axis] = side
            result.append((tuple(own), tuple(there)))
    return result


def _periodic_faces(
    hierarchy: AMRHierarchy,
    values: list[np.ndarray],
    points: tuple[bool, ...],
    axis: int,
) -> dict[int, np.ndarray]:
    """The values on the two sides of ``axis`` by level, on every rank (collective).

    Each array covers the whole face, with two entries along ``axis`` (the lower and the
    upper side), and is NaN where the level has no patch.
    """
    rank = hierarchy.comm.Get_rank()
    pieces = [
        (patch.level, there, v[own])
        for patch, v in zip(hierarchy.local_patches, values, strict=True)
        if patch.ranks[0] == rank
        for own, there in _face_blocks(hierarchy, patch, points, axis)
    ]
    faces: dict[int, np.ndarray] = {}
    for part in hierarchy.comm.allgather(pieces):
        for level, there, piece in part:
            if level not in faces:
                cells = hierarchy.level_shape(level)
                shape = [
                    n + on_nodes for n, on_nodes in zip(cells, points, strict=True)
                ]
                shape[axis] = 2
                faces[level] = np.full(shape, np.nan)
            faces[level][there] = piece
    return faces


def _match_periodic_sides(
    hierarchy: AMRHierarchy,
    potentials: Mapping[str, list[np.ndarray]],
    nodal: Mapping[str, tuple[bool, ...]],
) -> None:
    """Give the nodes on both sides of every periodic axis one value, in place (collective).

    ``potentials`` holds, by component, the values on each of the rank's patches
    (``hierarchy.local_patches``), and ``nodal`` the axes along which the component's
    points are nodes: only there do the two sides of the box hold copies of the same
    points. The upper side takes the values of the lower one, level by level where both
    sides have a patch; at the corners all copies of a node take the same value. With
    copies that differ, the fluxes through the periodic face would differ and the run
    would lose mass, momentum and energy.

    Raises a ``ValueError``, the same on every rank, for values that are not finite and
    for a jump above `_PERIODIC_JUMP` of the range (the largest of the components) that is
    not rounding either.
    """
    comm = hierarchy.comm
    value_range = magnitude = 0.0
    for name, values in potentials.items():
        limits = [(float(np.min(v)), float(np.max(v))) for v in values]
        low, high = np.array(
            [pair for part in comm.allgather(limits) for pair in part]
        ).T
        if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
            raise ValueError(
                f"the vector potential {name} has values that are not finite"
            )
        value_range = max(value_range, float(high.max() - low.min()))
        magnitude = max(magnitude, float(high.max()), float(-low.min()))
    # the values of a constant or of a large offset carry the rounding of |A|, not of the range
    allowed = max(_PERIODIC_JUMP * value_range, 16.0 * np.finfo(float).eps * magnitude)
    faces = {
        (name, axis): _periodic_faces(hierarchy, values, nodal[name], axis)
        for name, values in potentials.items()
        for axis in range(hierarchy.ndim)
        if hierarchy.periodic[axis] and nodal[name][axis]
    }
    for (name, axis), levels in faces.items():
        jump = 0.0
        for sides in levels.values():
            difference = np.abs(np.take(sides, 1, axis) - np.take(sides, 0, axis))
            jump = max(
                jump, float(np.max(difference[np.isfinite(difference)], initial=0))
            )
        if jump > allowed:
            raise ValueError(
                f"the vector potential {name} is not periodic along {'xyz'[axis]}: it "
                f"jumps by {jump:.3g} between the two sides of the box (its range is "
                f"{value_range:.3g}); give a uniform field as mean_field, not as a "
                "potential"
            )
    for (name, axis), levels in faces.items():
        for sides in levels.values():
            # The copies of a node on an edge of the box, up to one per corner, are on the
            # faces of several axes: each face holds all of them and gives them one value,
            # whichever of the corners have a patch.
            for other in range(hierarchy.ndim):
                if hierarchy.periodic[other] and nodal[name][other]:
                    copies = np.moveaxis(sides, other, 0)  # a view
                    copies[0] = np.where(np.isfinite(copies[0]), copies[0], copies[-1])
                    copies[-1] = copies[0]
        for patch, values in zip(
            hierarchy.local_patches, potentials[name], strict=True
        ):
            for own, there in _face_blocks(hierarchy, patch, nodal[name], axis):
                values[own] = levels[patch.level][there]


# The model -----------------------------------------------------------------------#
@method(
    equations={
        "mass": r"\partial_t\rho + \nabla\cdot(\rho\mathbf u) = 0",
        "momentum": r"\partial_t(\rho\mathbf u) + \nabla\cdot\big(\rho\mathbf u\mathbf u + p_T\mathbf I - \mathbf B\mathbf B\big) = 0, \qquad p_T = p + \tfrac12|\mathbf B|^2",
        "energy": r"\partial_t E + \nabla\cdot\big((E + p_T)\mathbf u - (\mathbf u\cdot\mathbf B)\mathbf B\big) = 0, \qquad E = \frac{p}{\gamma - 1} + \tfrac12\rho|\mathbf u|^2 + \tfrac12|\mathbf B|^2",
        "field": r"B_x = B_{0x} + \partial_y A_z, \quad B_y = B_{0y} - \partial_x A_z, \quad \partial_t A_z = -E_z = u_x B_y - u_y B_x - \eta J_z, \quad \partial_t B_z + \nabla\cdot(B_z\mathbf u - u_z\mathbf B) = \eta\nabla^2 B_z",
        "resistive": r"\mathbf E \mathrel{+}= \eta\mathbf J, \quad \mathbf J = \nabla\times\mathbf B, \quad \text{energy flux} \mathrel{+}= \eta\,\mathbf J\times\mathbf B",
        "conduction": r"\mathbf q = -\kappa_\parallel\mathbf b(\mathbf b\cdot\nabla T) - \kappa_\perp\nabla T, \quad T = p/\rho, \quad \partial_y T|_{x\text{-face}} = \mathrm{MC}\big(\mathrm{MC}(\delta^+_{i-1}, \delta^-_{i-1}), \mathrm{MC}(\delta^+_i, \delta^-_i)\big)",
        "gravity": r"\partial_t(\rho\mathbf u) \mathrel{+}= \rho\mathbf g, \qquad \partial_t E \mathrel{+}= \rho\mathbf u\cdot\mathbf g",
        "walls": r"\text{mirrored halo}, \ u_n \to -u_n, \quad A_z(w - k) = 2A_z(w) - A_z(w + k), \quad E_z|_w = 0",
        "ct_contact": r"E_z = \tfrac14\big(\textstyle\sum_\text{faces} E_z^f\big) + \tfrac14\big(\textstyle\sum_\text{4 half-faces} (E_z^f - E_z^c)_\text{upwind}\big)",
    },
    order=2,
    assumptions=(
        r"MHD in the plane with three velocity and field components; Heaviside–Lorentz units ($\mu_0 = 1$); uniform resistivity $\eta$, explicit",
        r"in-plane field from a nodal $A_z$: zero discrete divergence per cell and on the composite mesh, to round-off",
        r"MUSCL on the primitives, HLLD, CT-contact electric field, Heun (SSP-RK2) at CFL 0.4; refluxing at coarse–fine faces",
        r"Cartesian, uniform levels, one time step for all levels; periodic, outflow or conducting-wall faces; regridding interpolates $A_z$ bilinearly",
        r"uniform $\kappa_\parallel$, $\kappa_\perp$ and $\mathbf g$; Sharma–Hammett limited transverse gradients; gravity not well balanced",
        r"the order is that of a smooth Alfvén wave with the unlimited reconstruction",
    ),
    references=(
        "[Gardiner and Stone, J. Comput. Phys. 205, 509 (2005)](https://doi.org/10.1016/j.jcp.2004.11.016)",
        "[Tóth, J. Comput. Phys. 161, 605 (2000)](https://doi.org/10.1006/jcph.2000.6519)",
        "[Sharma and Hammett, J. Comput. Phys. 227, 123 (2007)](https://doi.org/10.1016/j.jcp.2007.07.026)",
    ),
    components=(hlld_flux,),
    problem=_alfven_problem,
)
class MHD2D:
    """MHD (2.5D) on the patches of a patchwork hierarchy; see the module docstring.

    Args:
        hierarchy: The 2D Cartesian hierarchy the fields live on. Its periodic axes
            are periodic; the faces of the others follow ``boundaries``.
        gamma: The adiabatic index.
        mean_field: The uniform in-plane field ``(B0x, B0y)`` added to the curl of
            ``A_z``.
        resistivity: The uniform resistivity ``eta`` (a magnetic diffusivity); 0 for
            ideal MHD.
        limiter: The slope limiter of the reconstruction (`gasdynamics.limiters`):
            ``"minmod"``, ``"vanleer"`` (default), ``"mc"`` or ``"none"``.
        cfl: The Courant number.
        conduction: The heat conductivities ``(kappa_parallel, kappa_perp)`` along
            and across the field, in units of energy flux per gradient of ``T = p /
            rho``.
        gravity: The uniform acceleration ``(g_x, g_y)``.
        boundaries: The kind of the faces of each non-periodic axis, ``{"x": ...,
            "y": ...}``: ``"outflow"`` (the default) or ``"wall"``.
        prefix: The prefix of the names of the fields the model allocates on the
            hierarchy (``prefix + "density"``, ..., ``prefix + "az"``).
        backend: The backend of the work buffers and the kernels, ``"numpy"`` or
            ``"cupy"``; by default the active ``cunumpy`` backend. The fields
            themselves stay on the host: patchwork exchanges their halos,
            refluxes and restricts them in NumPy, so a GPU run keeps the
            hierarchy in NumPy and moves the per-patch work to the device.
    """

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        gamma: float = 5.0 / 3.0,
        mean_field: tuple[float, float] = (0.0, 0.0),
        resistivity: float = 0.0,
        limiter: str = "vanleer",
        cfl: float = 0.4,
        conduction: tuple[float, float] = (0.0, 0.0),
        gravity: tuple[float, float] = (0.0, 0.0),
        boundaries: dict[str, str] | None = None,
        prefix: str = "mhd_",
        backend: str | None = None,
    ) -> None:
        """Allocate the fields on ``hierarchy``; set the state with `set_state`."""
        if hierarchy.ndim != 2:
            raise ValueError("MHD2D needs a 2D hierarchy")
        if hierarchy.cylindrical or hierarchy.graded:
            raise NotImplementedError(
                "MHD2D is Cartesian on uniform levels: no r–z metric, no graded axes"
            )
        if limiter not in LIMITERS:
            raise ValueError(f"limiter is one of {sorted(LIMITERS)}")
        if not 0.0 < cfl <= 1.0:
            raise ValueError("cfl must be in (0, 1]")
        if gamma <= 1.0:
            raise ValueError("gamma must be larger than 1")
        if not resistivity >= 0.0:
            raise ValueError("resistivity must be non-negative")
        if not min(conduction) >= 0.0:
            raise ValueError("the conductivities must be non-negative")
        kinds = {"x": "outflow", "y": "outflow"}
        for axis_name, kind in (boundaries or {}).items():
            if axis_name not in kinds or kind not in BOUNDARIES:
                raise ValueError(
                    f"boundaries maps 'x' or 'y' to one of {BOUNDARIES}, "
                    f"got {axis_name!r}: {kind!r}"
                )
            axis = "xy".index(axis_name)
            if hierarchy.periodic[axis]:
                raise ValueError(f"the hierarchy is periodic along {axis_name}")
            if kind == "wall" and mean_field[axis] != 0.0:
                raise ValueError(
                    f"a wall normal to {axis_name} needs a zero mean field along it"
                )
            kinds[axis_name] = kind
        self.hierarchy = hierarchy
        self.gamma = float(gamma)
        self.mean_field = (float(mean_field[0]), float(mean_field[1]))
        self.resistivity = float(resistivity)
        self.limiter = limiter
        self.cfl = float(cfl)
        self.conduction = (float(conduction[0]), float(conduction[1]))
        self.gravity = (float(gravity[0]), float(gravity[1]))
        self.walls = tuple(kinds[name] == "wall" for name in "xy")
        self.backend = xp.get_backend() if backend is None else backend
        if self.backend not in ("numpy", "cupy"):
            raise ValueError(f"backend is 'numpy' or 'cupy', got {backend!r}")
        self.names = {name: prefix + name for name in CONSERVED}
        self.potential = prefix + "az"
        # the hierarchy's fields are NumPy: patchwork exchanges halos, refluxes and
        # restricts on the host, while the work buffers and the kernels run on the
        # active backend (cunumpy's xp)
        with xp.use_backend("numpy"):
            for name in CONSERVED:
                hierarchy.allocate_field(
                    self.names[name], halo=HALO, split=None, conservative=True
                )
            hierarchy.allocate_field(
                self.potential, halo=HALO, split=None, centering="node"
            )
            from patchwork import FluxRegister

            self.register = FluxRegister(hierarchy)
        self.periodic = tuple(hierarchy.periodic)
        self._work: dict[tuple, dict[str, Any]] = {}
        self.time = 0.0
        self.steps = 0
        #: The period of the wave `alfven_wave` sets up (NaN otherwise).
        self.period = float("nan")
        self._ready = False

    # Construction of common cases ---------------------------------------------#
    @classmethod
    def alfven_wave(
        cls, cells: int, *, amplitude: float = 0.1, **options: Any
    ) -> tuple[MHD2D, xr.Dataset]:
        """The oblique circularly polarized Alfvén wave (Tóth 2000), and its exact state.

        A periodic box of ``2 cells x cells`` cells over ``[0, 2] x [0, 1]``; the
        wave travels at the angle ``atan(2)`` to ``x`` with wavelength ``2 /
        sqrt(5)``, density 1, pressure 0.1 and a parallel field of 1, so the
        Alfvén speed is 1. The exact solution after a whole number of periods
        (`period`) is the initial state, which the second item returns.
        """
        from patchwork import AMRHierarchy

        hierarchy = AMRHierarchy(
            (2 * cells, cells), ((0.0, 2.0), (0.0, 1.0)), periodic=(True, True)
        )
        angle = np.arctan2(2.0, 1.0)
        kx, ky = np.cos(angle), np.sin(angle)
        wavelength = 2.0 / np.sqrt(5.0)
        k = 2.0 * np.pi / wavelength

        def phase(x, y):
            return k * (kx * x + ky * y)

        def perp(x, y):  # the in-plane perpendicular field and velocity amplitude
            return amplitude * np.sin(phase(x, y))

        def velocity(x, y):
            b_perp = perp(x, y)
            bz = amplitude * np.cos(phase(x, y))
            # a wave travelling along +k: v_perp = -B_perp / sqrt(rho)
            return (b_perp * ky, -b_perp * kx, -bz)

        model = cls(hierarchy, mean_field=(kx, ky), **options)
        model.set_state(
            1.0,
            velocity,
            0.1,
            vector_potential=lambda x, y: amplitude / k * np.cos(phase(x, y)),
            bz=lambda x, y: amplitude * np.cos(phase(x, y)),
        )
        model.period = float(wavelength)
        exact = model.dataset()
        return model, exact

    @classmethod
    def orszag_tang(cls, cells: int, **options: Any) -> MHD2D:
        """The Orszag–Tang vortex on the periodic unit square, ``cells`` per side.

        Density ``25 / (36 pi)``, pressure ``5 / (12 pi)``, velocity
        ``(-sin 2 pi y, sin 2 pi x)``, field ``(-sin 2 pi y, sin 4 pi x) / sqrt(4 pi)``
        (Gardiner and Stone 2005), ``gamma = 5/3``.
        """
        from patchwork import AMRHierarchy

        hierarchy = AMRHierarchy(
            (cells, cells), ((0.0, 1.0), (0.0, 1.0)), periodic=(True, True)
        )
        model = cls(hierarchy, **options)
        b0 = 1.0 / np.sqrt(4.0 * np.pi)
        model.set_state(
            25.0 / (36.0 * np.pi),
            lambda x, y: (-np.sin(2 * np.pi * y), np.sin(2 * np.pi * x), 0.0 * x),
            5.0 / (12.0 * np.pi),
            vector_potential=lambda x, y: (
                b0
                * (
                    np.cos(4 * np.pi * x) / (4 * np.pi)
                    + np.cos(2 * np.pi * y) / (2 * np.pi)
                )
            ),
        )
        return model

    @classmethod
    def rotor(cls, cells: int, **options: Any) -> MHD2D:
        """The MHD rotor (Balsara and Spicer 1999) on the unit square, ``cells`` per side.

        A dense disc (density 10, radius 0.1, tapered to 1 at radius 0.115) spins at
        speed 2 at its edge in gas of density 1, pressure 1, in a uniform field
        ``5 / sqrt(4 pi)`` along ``x``; ``gamma = 1.4``, outflow faces. Torsional
        Alfvén waves carry its angular momentum away and squeeze it into an oval;
        the reference time is 0.15.
        """
        from patchwork import AMRHierarchy

        hierarchy = AMRHierarchy((cells, cells), ((0.0, 1.0), (0.0, 1.0)))
        options = {"gamma": 1.4, **options}
        model = cls(hierarchy, mean_field=(5.0 / np.sqrt(4.0 * np.pi), 0.0), **options)
        r0, r1, speed = 0.1, 0.115, 2.0

        def taper(x, y):
            r = np.hypot(x - 0.5, y - 0.5)
            return r, np.clip((r1 - r) / (r1 - r0), 0.0, 1.0)

        def density(x, y):
            r, f = taper(x, y)
            return np.where(r <= r0, 10.0, 1.0 + 9.0 * f)

        def velocity(x, y):
            r, f = taper(x, y)
            omega = np.where(r <= r0, speed / r0, f * speed / np.maximum(r, r0))
            return (-omega * (y - 0.5), omega * (x - 0.5), 0.0 * x)

        model.set_state(density, velocity, 1.0)
        return model

    @classmethod
    def blast_wave(cls, cells: int, **options: Any) -> MHD2D:
        """The magnetized blast wave, ``cells x 1.5 cells`` cells (Gardiner and Stone 2005).

        Pressure 10 inside radius 0.1 and 0.1 outside, density 1, in a periodic box
        ``[-0.5, 0.5] x [-0.75, 0.75]`` with a uniform field of 1 at 45 degrees;
        ``gamma = 5/3``. The low plasma beta outside (0.2) makes the blast expand
        along the field; the reference time is 0.2. The limiter is ``"minmod"`` by
        default: with van Leer slopes at CFL 0.4 the pressure, the small difference of
        the total energy and the magnetic energy there, turns negative early on.
        """
        from patchwork import AMRHierarchy

        hierarchy = AMRHierarchy(
            (cells, (3 * cells) // 2),
            ((-0.5, 0.5), (-0.75, 0.75)),
            periodic=(True, True),
        )
        field = 1.0 / np.sqrt(2.0)
        options = {"limiter": "minmod", **options}
        model = cls(hierarchy, mean_field=(field, field), **options)
        model.set_state(
            1.0,
            (0.0, 0.0, 0.0),
            lambda x, y: np.where(np.hypot(x, y) < 0.1, 10.0, 0.1),
        )
        return model

    @classmethod
    def rayleigh_taylor(
        cls,
        cells: int,
        *,
        field: float = 0.0,
        amplitude: float = 0.01,
        **options: Any,
    ) -> MHD2D:
        """The single-mode Rayleigh–Taylor instability, ``cells x 3 cells`` cells.

        Heavy gas (density 2) on light (density 1) over ``[-0.25, 0.25] x [-0.75,
        0.75]``, periodic in ``x``, walls in ``y``, gravity ``-0.1`` along ``y``,
        hydrostatic pressure ``2.5 - 0.1 rho y``, ``gamma = 1.4``, a velocity
        perturbation ``v_y = amplitude (1 + cos 4 pi x)(1 + cos 3 pi y) / 4`` and a
        uniform field ``field`` along ``x`` (the setup of Stone and Gardiner, *ApJS*
        178, 137, 2008). A field along the interface stabilises the modes with
        ``k B^2 > (rho_h - rho_l) g`` roughly.
        """
        from patchwork import AMRHierarchy

        hierarchy = AMRHierarchy(
            (cells, 3 * cells),
            ((-0.25, 0.25), (-0.75, 0.75)),
            periodic=(True, False),
        )
        options = {"gamma": 1.4, **options}
        model = cls(
            hierarchy,
            mean_field=(field, 0.0),
            gravity=(0.0, -0.1),
            boundaries={"y": "wall"},
            **options,
        )

        def density(x, y):
            return np.where(y > 0.0, 2.0, 1.0)

        def velocity(x, y):
            vy = amplitude * (1 + np.cos(4 * np.pi * x)) * (1 + np.cos(3 * np.pi * y))
            return (0.0 * x, vy / 4.0, 0.0 * x)

        model.set_state(density, velocity, lambda x, y: 2.5 - 0.1 * density(x, y) * y)
        return model

    # State ------------------------------------------------------------------#
    @staticmethod
    def _evaluate(value: Value, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if callable(value):
            return np.broadcast_to(np.asarray(value(x, y), dtype=float), x.shape)
        return np.broadcast_to(np.asarray(value, dtype=float), x.shape)

    def _cell_field(
        self, patch: Patch, az: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cell-centered in-plane field of a patch from its nodal ``A_z`` (no halo)."""
        dx, dy = self.hierarchy.spacing(patch.level)
        bxf = (az[:, 1:] - az[:, :-1]) / dy + self.mean_field[0]
        byf = -(az[1:, :] - az[:-1, :]) / dx + self.mean_field[1]
        return 0.5 * (bxf[:-1] + bxf[1:]), 0.5 * (byf[:, :-1] + byf[:, 1:])

    def set_state(
        self,
        density: Value,
        velocity: Value | tuple[Value, Value, Value],
        pressure: Value,
        *,
        vector_potential: Value = 0.0,
        bz: Value = 0.0,
    ) -> None:
        """Set the state on every patch.

        Each argument is a number, an array of the patch's shape (only for a
        hierarchy of one patch) or a function of the cell-centre coordinates
        ``(x, y)`` (of the node coordinates for ``vector_potential``).
        ``velocity`` is a function returning the three components, or a tuple of
        three values. The in-plane field is ``mean_field`` plus the curl of
        ``vector_potential``; ``bz`` is the out-of-plane field.

        Along a periodic axis the potential must be periodic too: a jump between the two
        sides of the box above 1e-10 of its range is a ``ValueError`` (give a uniform
        field as ``mean_field``), which leaves the state as it was; a smaller one is removed.
        """
        hierarchy = self.hierarchy
        gamma = self.gamma
        potentials = [
            np.array(
                self._evaluate(
                    vector_potential,
                    *patch.local_node_coordinates(hierarchy, self.potential),
                )
            )
            for patch in hierarchy.local_patches
        ]
        _match_periodic_sides(hierarchy, {"A_z": potentials}, {"A_z": (True, True)})
        for patch, az in zip(hierarchy.local_patches, potentials, strict=True):
            x, y = patch.local_cell_centers(hierarchy, self.names["density"])
            rho = self._evaluate(density, x, y)
            if callable(velocity):
                u, v, w = (np.broadcast_to(c, x.shape) for c in velocity(x, y))
            elif isinstance(velocity, tuple | list) and len(velocity) == 3:
                u, v, w = (self._evaluate(c, x, y) for c in velocity)
            else:
                raise ValueError("velocity is a function or three values")
            p = self._evaluate(pressure, x, y)
            if np.any(rho <= 0.0) or np.any(p <= 0.0):
                raise ValueError("the density and the pressure must be positive")
            # the state is built on the host (a user's function takes NumPy
            # coordinates) and lands on the backend of the fields here
            patch.field(self.potential).local[...] = az
            bx, by = self._cell_field(patch, az)
            bzv = self._evaluate(bz, x, y)
            values = {
                "density": rho,
                "momentum_x": rho * u,
                "momentum_y": rho * v,
                "momentum_z": rho * w,
                "energy": p / (gamma - 1.0)
                + 0.5 * rho * (u**2 + v**2 + w**2)
                + 0.5 * (bx**2 + by**2 + bzv**2),
                "bz": bzv,
            }
            for name, value in values.items():
                patch.field(self.names[name]).local[...] = value
        with xp.use_backend("numpy"):
            for name in self.names.values():
                hierarchy.restrict(name)
            hierarchy.restrict(self.potential)
        self.time = 0.0
        self.steps = 0
        self._ready = True

    def _check_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("set the state first (set_state)")

    # Halos and boundaries ---------------------------------------------------#
    @profile("fluidplasma.mhd_halos", tags=_PROFILE_TAGS)
    def _fill_halos(self) -> None:
        """Halos from the hierarchy, then the outflow faces and walls of the domain."""
        hierarchy = self.hierarchy
        with xp.use_backend("numpy"):
            for name in self.names.values():
                hierarchy.exchange_halos(name)
            hierarchy.exchange_halos(self.potential, interpolation="quadratic")
        for patch in hierarchy.local_patches:
            shape = hierarchy.level_shape(patch.level)
            for axis in range(2):
                if self.periodic[axis]:
                    continue
                lower = patch.box[axis][0] == 0
                upper = patch.box[axis][1] == shape[axis]
                if not (lower or upper):
                    continue
                potential = patch.field(self.potential).local_with_halos
                if not self.walls[axis]:
                    for name in self.names.values():
                        _outflow_cells(
                            patch.field(name).local_with_halos, axis, lower, upper
                        )
                    _outflow_nodes(potential, axis, lower, upper)
                    continue
                normal = ("momentum_x", "momentum_y")[axis]
                for key, name in self.names.items():
                    _wall_cells(
                        patch.field(name).local_with_halos,
                        axis,
                        lower,
                        upper,
                        -1.0 if key == normal else 1.0,
                    )
                _wall_nodes(potential, axis, lower, upper)

    # Primitive variables -----------------------------------------------------#
    def _buffers(self, patch: Patch) -> dict[str, Any]:
        """The work arrays of a patch, kept from step to step (cleared by `regrid`)."""
        key = (patch.level, tuple(patch.box))
        work = self._work.get(key)
        if work is None:
            nx, ny = patch.shape
            cells = (nx + 2 * HALO, ny + 2 * HALO)
            with xp.use_backend(self.backend):
                work = {
                    "prim": xp.empty((8, *cells)),
                    "bxf": xp.empty((cells[0] + 1, cells[1])),
                    "byf": xp.empty((cells[0], cells[1] + 1)),
                    "ecc": xp.empty(cells),
                    "fx": xp.empty((7, cells[0] - 3, cells[1])),
                    "fy": xp.empty((7, cells[0], cells[1] - 3)),
                    "ez": xp.empty((nx + 1, ny + 1)),
                    "bad": xp.zeros(1, dtype=xp.int64),
                    "start": {},
                }
            self._work[key] = work
        return work

    def _primitive(
        self, patch: Patch
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Primitive variables of a patch with its halo, the face fields and the bad cells.

        The arrays are the patch's work arrays (`_buffers`), overwritten by the next
        call; the count is that of the cells whose density or pressure is not
        positive or whose variables are not finite.
        """
        dx, dy = self.hierarchy.spacing(patch.level)
        work = self._buffers(patch)
        work["bad"][0] = 0
        with xp.use_backend(self.backend):
            mhd_primitive(
                *(
                    xp.asarray(patch.field(self.names[name]).local_with_halos)
                    for name in CONSERVED
                ),
                xp.asarray(patch.field(self.potential).local_with_halos),
                dx,
                dy,
                *self.mean_field,
                self.gamma,
                work["prim"],
                work["bxf"],
                work["byf"],
                work["ecc"],
                work["bad"],
            )
        return work["prim"], work["bxf"], work["byf"], int(work["bad"][0])

    # The right-hand side -------------------------------------------------------#
    def _current(self, bxf: np.ndarray, byf: np.ndarray, level: int) -> np.ndarray:
        """``J_z`` at the inner nodes of a haloed block: node ``(I, J)`` at ``[I - 1, J - 1]``."""
        dx, dy = self.hierarchy.spacing(level)
        return (byf[1:, 1:-1] - byf[:-1, 1:-1]) / dx - (
            bxf[1:-1, 1:] - bxf[1:-1, :-1]
        ) / dy

    def _wall_sides(self, patch: Patch) -> tuple[tuple[bool, bool], ...]:
        """Whether the lower and upper faces of the patch along each axis are walls."""
        shape = self.hierarchy.level_shape(patch.level)
        return tuple(
            (
                self.walls[axis] and patch.box[axis][0] == 0,
                self.walls[axis] and patch.box[axis][1] == shape[axis],
            )
            for axis in range(2)
        )

    @profile("fluidplasma.mhd_fluxes", tags=_PROFILE_TAGS)
    def _patch_fluxes(self, patch: Patch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The face fluxes of a patch's haloed block and the electric field at its nodes.

        ``fx`` and ``fy`` as the ``mhd_sweep`` kernel gives them (block x-face ``k`` at
        ``fx[:, k]``, block y-face ``k`` at ``fy[:, :, k]``), with the resistive and
        conductive parts and the walls; the patch's work arrays (`_buffers`).
        """
        prim, bxf, byf, bad = self._primitive(patch)
        if bad:
            raise FloatingPointError(
                f"non-positive density or pressure on the level-{patch.level} patch "
                f"{patch.box} at t = {self.time}"
            )
        work = self._buffers(patch)
        fx, fy, ez = work["fx"], work["fy"], work["ez"]
        code = LIMITER_CODES.index(self.limiter)
        # x-sweep (normal x, tangential (y, z)): x-faces 2 .. X - 2, all rows; fx[:, k]
        # at x-face k + 2 of the haloed block, i.e. block face k + 2 - h
        mhd_sweep(prim, bxf, 0, code, self.gamma, fx)
        # y-sweep (normal y, tangential (x, z)): all columns, y-faces 2 .. Y - 2
        mhd_sweep(prim, byf, 1, code, self.gamma, fy)
        # the x-flux of B_y is -E_z, the y-flux of B_x is +E_z
        ct_contact(fx[5], fy[5], fx[0], fy[0], work["ecc"], ez)
        dx, dy = self.hierarchy.spacing(patch.level)
        if max(self.conduction) > 0.0:
            mhd_conductive(prim, bxf, byf, dx, dy, *self.conduction, fx, fy)
        if self.resistivity:
            mhd_resistive(prim, bxf, byf, dx, dy, self.resistivity, fx, fy, ez)
        # nothing but the pressure crosses a wall, and E_z along it is zero
        (left, right), (bottom, top) = self._wall_sides(patch)
        if left:
            ez[0, :] = 0.0
            fx[_WALL_ROWS, 0, :] = 0.0
        if right:
            ez[-1, :] = 0.0
            fx[_WALL_ROWS, -1, :] = 0.0
        if bottom:
            ez[:, 0] = 0.0
            fy[_WALL_ROWS, :, 0] = 0.0
        if top:
            ez[:, -1] = 0.0
            fy[_WALL_ROWS, :, -1] = 0.0
        # the flux register, the potential update and the diagnostics are host code
        return _host(fx), _host(fy), _host(ez)

    def _advance(self, dt: float, scale: float) -> None:
        """One forward-Euler stage of every patch, recorded with ``scale``."""
        hierarchy = self.hierarchy
        self._fill_halos()
        fluxes = {
            id(patch): self._patch_fluxes(patch) for patch in hierarchy.local_patches
        }
        gx, gy = self.gravity
        sources = {}
        if gx or gy:
            for patch in hierarchy.local_patches:
                rho = patch.field(self.names["density"]).local.copy()
                mx = patch.field(self.names["momentum_x"]).local
                my = patch.field(self.names["momentum_y"]).local
                sources[id(patch)] = (rho * gx, rho * gy, (mx * gx + my * gy).copy())
        h = HALO

        def block_fluxes(patch: Patch, x_row: int, y_row: int):
            nx, ny = patch.shape
            fx, fy, _ = fluxes[id(patch)]
            return fx[x_row, :, h : h + ny], fy[y_row, h : h + nx, :]

        with xp.use_backend("numpy"):
            for name, x_row, y_row in zip(CONSERVED, *_FLUX_ROWS, strict=True):
                self.register.update(
                    self.names[name],
                    lambda patch, x_row=x_row, y_row=y_row: block_fluxes(
                        patch, x_row, y_row
                    ),
                    dt,
                    scale=scale,
                )
        for patch in hierarchy.local_patches:
            potential = patch.field(self.potential).local
            potential -= dt * fluxes[id(patch)][2]
            if gx or gy:
                force_x, force_y, work = sources[id(patch)]
                patch.field(self.names["momentum_x"]).local[...] += dt * force_x
                patch.field(self.names["momentum_y"]).local[...] += dt * force_y
                patch.field(self.names["energy"]).local[...] += dt * work

    # Time stepping -------------------------------------------------------------#
    @profile("fluidplasma.mhd_stable_step", tags=_PROFILE_TAGS)
    def stable_step(self) -> float:
        """The largest stable step: ``cfl`` times the fast-wave crossing time of a cell.

        With resistivity or conduction, also ``cfl`` times the explicit diffusion
        limit ``1 / (2 D (dx^-2 + dy^-2))`` of the finest cells, ``D`` the largest of
        ``eta`` and ``(gamma - 1) kappa / rho``.
        """
        self._check_ready()
        hierarchy = self.hierarchy
        smallest = np.inf
        for patch in hierarchy.local_patches:
            dx, dy = hierarchy.spacing(patch.level)
            # the largest rate and the smallest density of the patch; the identities
            # of the atomic maxima and minima the CUDA version accumulates into
            with xp.use_backend(self.backend):
                out = xp.array([0.0, xp.inf])
                mhd_rate(
                    *(
                        xp.asarray(patch.field(self.names[name]).local_with_halos)
                        for name in CONSERVED
                    ),
                    xp.asarray(patch.field(self.potential).local_with_halos),
                    HALO,
                    dx,
                    dy,
                    *self.mean_field,
                    self.gamma,
                    out,
                )
            smallest = min(smallest, 1.0 / float(out[0]))
            diffusivity = max(
                self.resistivity,
                (self.gamma - 1.0) * max(self.conduction) / float(out[1]),
            )
            if diffusivity > 0.0:
                smallest = min(smallest, 0.5 / (diffusivity * (dx**-2 + dy**-2)))
        from maybempi import MPI

        return self.cfl * float(hierarchy.comm.allreduce(smallest, op=MPI.MIN))

    @profile("fluidplasma.mhd_step", tags=_PROFILE_TAGS)
    def step(self, dt: float | None = None) -> float:
        """Advance by one step of Heun's method (SSP-RK2); return the step taken."""
        self._check_ready()
        if dt is None:
            dt = self.stable_step()
        hierarchy = self.hierarchy
        names = [*self.names.values(), self.potential]
        for patch in hierarchy.local_patches:
            start = self._buffers(patch)["start"]
            for name in names:
                array = patch.field(name).local
                if name not in start:
                    start[name] = np.empty_like(array)
                np.copyto(start[name], array)
        self._advance(dt, 0.5 * dt)
        with xp.use_backend("numpy"):
            hierarchy.restrict(self.potential)
        self._advance(dt, 0.5 * dt)
        for patch in hierarchy.local_patches:
            start = self._buffers(patch)["start"]
            for name in names:
                array = patch.field(name).local
                array += start[name]
                array *= 0.5
        with xp.use_backend("numpy"):
            for name in self.names.values():
                self.register.reflux(name)
            hierarchy.restrict(self.potential)
        self.time += dt
        self.steps += 1
        return dt

    @profile("fluidplasma.mhd_run", tags=_PROFILE_TAGS)
    def run(self, duration: float, *, max_steps: int = 1_000_000) -> int:
        """Advance by ``duration`` (the last step shortened to land on it); return the steps."""
        self._check_ready()
        if not np.isfinite(duration) or duration < 0.0:
            raise ValueError("duration must be a finite, non-negative time")
        end = self.time + duration
        taken = 0
        while self.time < end * (1.0 - 1e-14) and taken < max_steps:
            dt = min(self.stable_step(), end - self.time)
            self.step(dt)
            taken += 1
        return taken

    # Refinement ----------------------------------------------------------------#
    def current_tags(self, threshold: float, levels: int) -> dict[int, np.ndarray]:
        """Tag the cells where ``|J_z|`` times the cell size exceeds ``threshold``.

        That is the change of the in-plane field across a cell. Levels ``0 .. levels -
        1`` that exist are tagged (so at most ``levels`` refined levels, one more per
        regrid), from the patches this rank holds; the result is for `regrid`.
        """
        self._check_ready()
        hierarchy = self.hierarchy
        self._fill_halos()
        h = HALO
        tags = {
            level: np.zeros(hierarchy.level_shape(level), dtype=bool)
            for level in range(min(levels, hierarchy.max_level + 1))
        }
        for patch in hierarchy.local_patches:
            if patch.level not in tags:
                continue
            nx, ny = patch.shape
            dx, dy = hierarchy.spacing(patch.level)
            _, bxf, byf, _ = self._primitive(patch)
            module = xp.get_array_module(bxf)
            jz = module.abs(self._current(bxf, byf, patch.level))
            # cell (C, R) has the nodes C, C + 1 and R, R + 1: jz index minus one
            cell = 0.25 * sum(
                jz[h - 1 + a : h - 1 + a + nx, h - 1 + b : h - 1 + b + ny]
                for a in (0, 1)
                for b in (0, 1)
            )
            (i0, i1), (j0, j1) = patch.box
            tags[patch.level][i0:i1, j0:j1] |= _host(cell) * max(dx, dy) > threshold
        return tags

    def regrid(self, tags: dict[int, Any], **options: Any) -> None:
        """Regrid on ``tags`` (`patchwork.AMRHierarchy.regrid`, which takes ``options``).

        The conserved fields keep their integrals, ``A_z`` is interpolated (the field
        stays divergence-free); the flux register is rebuilt for the new hierarchy.
        """
        self._check_ready()
        from patchwork import FluxRegister

        with xp.use_backend("numpy"):
            hierarchy = self.hierarchy.regrid(tags, **options)
            hierarchy.restrict(self.potential)
            self.hierarchy = hierarchy
            self._work = {}
            self.register = FluxRegister(hierarchy)

    # Diagnostics ---------------------------------------------------------------#
    def leaf_values(self) -> dict[str, np.ndarray]:
        """The primitive variables on the leaf cells of the hierarchy (collective).

        One value per leaf cell, in the order of `patchwork.CompositeCells`: ``x``,
        ``y`` (the centres), ``level``, the variables of `dataset` and ``current_z``
        (the mean of the corners).
        """
        self._check_ready()
        from patchwork import CompositeCells

        hierarchy = self.hierarchy
        cells = CompositeCells(hierarchy)
        h = HALO
        names = (
            "density",
            "velocity_x",
            "velocity_y",
            "velocity_z",
            "pressure",
            "magnetic_field_x",
            "magnetic_field_y",
            "magnetic_field_z",
            "current_z",
        )
        result = {name: np.empty(cells.num_cells) for name in names}
        self._fill_halos()
        for number, patch in enumerate(hierarchy.patches):
            mine = cells.patch == number
            values = None
            if patch.is_local:
                nx, ny = patch.shape
                prim, bxf, byf, _ = self._primitive(patch)
                jz = self._current(bxf, byf, patch.level)
                corner = 0.25 * sum(
                    jz[h - 1 + a : h - 1 + a + nx, h - 1 + b : h - 1 + b + ny]
                    for a in (0, 1)
                    for b in (0, 1)
                )
                block = (slice(h, h + nx), slice(h, h + ny))
                module = xp.get_array_module(prim)
                values = _host(module.stack([*(q[block] for q in prim), corner]))
            # the patch's ranks hold it whole (split=None): share it from its first
            values = hierarchy.comm.bcast(values, root=patch.ranks[0])
            origin = np.array([lo for lo, _ in patch.box])
            index = tuple((cells.index[mine] - origin).T)
            for name, value in zip(names, values, strict=True):
                result[name][mine] = value[index]
        levels = np.array([patch.level for patch in hierarchy.patches])
        return {
            "x": cells.centers[:, 0],
            "y": cells.centers[:, 1],
            "level": levels[cells.patch],
            **result,
        }

    # Diagnostics, per level ------------------------------------------------------#
    def divergence(self) -> float:
        """The largest ``|div B|`` times the cell size over the leaf cells of all patches.

        The net flux out of each cell over its perimeter: zero to round-off by
        construction, on each patch and (`composite_divergence`) across patches.
        """
        self._check_ready()
        largest = 0.0
        for patch in self.hierarchy.local_patches:
            dx, dy = self.hierarchy.spacing(patch.level)
            az = patch.field(self.potential).local
            bxf = (az[:, 1:] - az[:, :-1]) / dy + self.mean_field[0]
            byf = -(az[1:, :] - az[:-1, :]) / dx + self.mean_field[1]
            div = (bxf[1:] - bxf[:-1]) / dx + (byf[:, 1:] - byf[:, :-1]) / dy
            largest = max(largest, float(np.max(np.abs(div))) * min(dx, dy))
        from maybempi import MPI

        return float(self.hierarchy.comm.allreduce(largest, op=MPI.MAX))

    def composite_divergence(self) -> float:
        """The largest net magnetic flux out of a coarse leaf cell next to a finer patch.

        The flux through a coarse face is the difference of ``A_z`` at its two
        nodes; the fine faces over it add up to the difference at the same
        nodes, which the fine patch shares (restricted). Returned relative to
        the largest face flux: zero to round-off.
        """
        self._check_ready()
        hierarchy = self.hierarchy
        ratio = hierarchy.refinement_ratio
        worst, scale = 0.0, 0.0
        for fine in hierarchy.patches:
            if fine.level == 0:
                continue
            coarse_patches = hierarchy.patches_at_level(fine.level - 1)
            with xp.use_backend("numpy"):
                fine_az = hierarchy.gather(fine, self.potential)
            scale = max(scale, float(np.max(np.abs(np.diff(fine_az, axis=0)))))
            scale = max(scale, float(np.max(np.abs(np.diff(fine_az, axis=1)))))
            for coarse in coarse_patches:
                with xp.use_backend("numpy"):
                    coarse_az = hierarchy.gather(coarse, self.potential)
                # the coarse nodes on the fine patch's boundary
                (fx0, fx1), (fy0, fy1) = fine.box
                for i in range(fx0 // ratio, fx1 // ratio + 1):
                    for j in range(fy0 // ratio, fy1 // ratio + 1):
                        on_edge = i in (fx0 // ratio, fx1 // ratio) or j in (
                            fy0 // ratio,
                            fy1 // ratio,
                        )
                        ci, cj = i - coarse.box[0][0], j - coarse.box[1][0]
                        if not on_edge or not (
                            0 <= ci < coarse_az.shape[0]
                            and 0 <= cj < coarse_az.shape[1]
                        ):
                            continue
                        fi, fj = i * ratio - fx0, j * ratio - fy0
                        worst = max(worst, abs(coarse_az[ci, cj] - fine_az[fi, fj]))
        return worst / scale if scale else 0.0

    def totals(self) -> dict[str, float]:
        """Integrals of the conserved fields over the domain, from the finest cells."""
        self._check_ready()
        with xp.use_backend("numpy"):
            return {
                name: self.hierarchy.integral(self.names[name]) for name in CONSERVED
            }

    def dataset(self, level: int = 0) -> xr.Dataset:
        """The primitive variables of ``level`` as a dataset over its cell centres.

        The patches of the level are gathered into one array of the level's
        shape, NaN where the level has no patch. Collective.
        """
        self._check_ready()
        hierarchy = self.hierarchy
        nx, ny = hierarchy.level_shape(level)
        dx, dy = hierarchy.spacing(level)
        x = hierarchy.lower_bound[0] + (np.arange(nx) + 0.5) * dx
        y = hierarchy.lower_bound[1] + (np.arange(ny) + 0.5) * dy
        fields = {name: np.full((nx, ny), np.nan) for name in (*CONSERVED, "bx", "by")}
        with xp.use_backend("numpy"):
            for patch in hierarchy.patches_at_level(level):
                (i0, i1), (j0, j1) = patch.box
                for name in CONSERVED:
                    fields[name][i0:i1, j0:j1] = hierarchy.gather(
                        patch, self.names[name]
                    )
                az = hierarchy.gather(patch, self.potential)
                bx, by = self._cell_field(patch, az)
                fields["bx"][i0:i1, j0:j1] = bx
                fields["by"][i0:i1, j0:j1] = by
        rho = fields["density"]
        u = fields["momentum_x"] / rho
        v = fields["momentum_y"] / rho
        w = fields["momentum_z"] / rho
        b2 = fields["bx"] ** 2 + fields["by"] ** 2 + fields["bz"] ** 2
        p = (self.gamma - 1.0) * (
            fields["energy"] - 0.5 * rho * (u**2 + v**2 + w**2) - 0.5 * b2
        )
        dims = ("x", "y")
        data = {
            "density": variable(dims, rho, r"$\rho$"),
            "velocity_x": variable(dims, u, r"$u_x$"),
            "velocity_y": variable(dims, v, r"$u_y$"),
            "velocity_z": variable(dims, w, r"$u_z$"),
            "pressure": variable(dims, p, r"$p$"),
            "magnetic_field_x": variable(dims, fields["bx"], r"$B_x$"),
            "magnetic_field_y": variable(dims, fields["by"], r"$B_y$"),
            "magnetic_field_z": variable(dims, fields["bz"], r"$B_z$"),
            "magnetic_pressure": variable(dims, 0.5 * b2, r"$|\mathbf{B}|^2/2$"),
        }
        coords = {
            "x": variable("x", x, r"$x$"),
            "y": variable("y", y, r"$y$"),
        }
        return xr.Dataset(
            data,
            coords=coords,
            attrs={"time": self.time, "level": level, "gamma": self.gamma},
        )


# Reconnection: two Harris sheets in a periodic box ----------------------------------#


def _wrapped(x, bounds: tuple[float, float]):
    """``x`` in the periodic box ``bounds``, every copy of its seam at the lower bound exactly.

    The last node of a mesh can round to either side of the upper bound, so what lies within
    rounding of the seam is put on it: a function of the result has the same value to the last
    bit on both sides of the box.
    """
    lower, upper = bounds
    length = upper - lower
    distance = np.mod(x - lower, length)
    rounding = 8.0 * np.finfo(float).eps * max(abs(lower), abs(upper))
    seam = np.minimum(distance, length - distance) <= rounding
    return lower + np.where(seam, 0.0, distance)


class _HarrisProfile:
    """Two Harris sheets across a periodic ``y``: what `harris_sheets` and its 3D form share.

    The sheets are at a quarter and three quarters of ``bounds``, with their images in the
    neighbouring boxes. ``y`` must lie in the box.
    """

    def __init__(self, bounds: tuple[float, float], width: float, beta: float) -> None:
        if not 0.0 < width < np.inf:
            raise ValueError(f"width must be positive and finite, got {width}")
        self.lower, self.width, self.beta = bounds[0], width, beta
        ly = bounds[1] - bounds[0]
        self.centres = (self.lower + 0.25 * ly, self.lower + 0.75 * ly)
        # With the images of the sheets the potential is periodic: a jump between the nodes
        # of the two sides of the box makes the fluxes through the periodic face differ, and
        # the run then loses mass and energy.
        # Their tails fall as exp(-2 d / width): enough of them for round-off at any width.
        count = 1 + int(np.ceil(20.0 * width / ly))
        self.images = ly * np.arange(-count, count + 1)

    def potential(self, y):
        """``A_z`` of the sheets: ``B_x = dA_z/dy`` has zero mean over y, so it is periodic."""

        def log_cosh(u):
            return np.logaddexp(u, -u) - np.log(2.0)

        first, second = self.centres
        a = -(y - self.lower)
        for shift in self.images:
            a = a + self.width * (
                log_cosh((y - first - shift) / self.width)
                - log_cosh((y - second - shift) / self.width)
            )
        return a

    def seed(self, y, sheet: int):
        """The Gaussian across ``sheet`` (0 or 1) that localizes a perturbation on it."""
        centre = self.centres[sheet]
        return sum(
            np.exp(-(((y - centre - shift) / (2.0 * self.width)) ** 2))
            for shift in self.images
        )

    def pressure(self, y):
        """The pressure of the balance ``p + B_x^2 / 2 = (1 + beta) / 2``."""
        first, second = self.centres
        bx = -1.0 + sum(
            np.tanh((y - first - shift) / self.width)
            - np.tanh((y - second - shift) / self.width)
            for shift in self.images
        )
        return 0.5 * (1.0 + self.beta) - 0.5 * bx * bx


def harris_sheets(
    hierarchy: AMRHierarchy,
    *,
    width: float,
    beta: float = 0.2,
    perturbation: float = 1e-3,
    noise: float = 0.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Two Harris current sheets at ``y = Ly / 4`` and ``3 Ly / 4`` of a periodic box.

    Returns the arguments of `MHD2D.set_state` (functions of ``x, y``; pass them as
    ``model.set_state(**state)``), so a model can
    take them again on a regridded hierarchy, whose patches then resolve the sheets
    instead of interpolating them from the base level.

    ``B_x = tanh((y - y1) / w) - tanh((y - y2) / w) - 1`` (unit field, ``|B_x| = 1`` far
    from the sheets, the sheets of opposite current) with the images of the sheets in the
    neighbouring boxes, so that the potential is periodic, uniform density 1 and the pressure
    of the balance ``p + B_x^2 / 2 = (1 + beta) / 2``, so the Alfvén speed is 1 and the
    Lundquist number of a sheet of the box's length is ``S = Lx / eta``. The sheets are
    perturbed by ``perturbation`` times the box's longest mode in the potential (one
    X-point per sheet) and, with ``noise``, by random modes up to a tenth of the length
    (a seed for plasmoids).
    """
    (x0, x1), (y0, y1) = hierarchy.bounds
    lx = x1 - x0
    rng = np.random.default_rng(seed)
    modes = np.arange(2, 11)
    phases = rng.uniform(0.0, 2.0 * np.pi, (2, modes.size))
    amplitudes = noise * rng.standard_normal((2, modes.size)) / modes

    sheets = _HarrisProfile((y0, y1), width, beta)

    def potential(x, y):
        x, y = _wrapped(x, (x0, x1)), _wrapped(y, (y0, y1))
        a = sheets.potential(y)
        for sheet, sign in enumerate((1.0, -1.0)):
            wave = perturbation * np.cos(2.0 * np.pi * (x - x0) / lx)
            for mode, phase, amp in zip(
                modes, phases[sheet], amplitudes[sheet], strict=True
            ):
                wave = wave + amp * np.cos(2.0 * np.pi * mode * (x - x0) / lx + phase)
            a = a + sign * wave * sheets.seed(y, sheet)
        return a

    def pressure(x, y):
        return sheets.pressure(y)

    return {
        "density": 1.0,
        "velocity": (0.0, 0.0, 0.0),
        "pressure": pressure,
        "vector_potential": potential,
    }


def sheet_diagnostics(
    model: MHD2D, leaf: Mapping[str, np.ndarray] | None = None
) -> dict:
    """The reconnected flux and the plasmoids of the lower sheet of `harris_sheets`.

    Along the line ``y = Ly / 4``: the reconnected flux ``psi = (1/2) int |B_y| dx`` (per
    unit length out of the plane), the number of O-points (where ``B_y`` changes sign
    from positive to negative along ``x``: field lines close around them) and of
    X-points, and the largest ``|J_z|`` in the box. ``leaf``: the `MHD2D.leaf_values`
    already computed.
    """
    mesh = model.hierarchy
    leaf = model.leaf_values() if leaf is None else leaf
    (x0, x1), (y0, y1) = mesh.bounds
    line = y0 + 0.25 * (y1 - y0)
    finest = mesh.spacing(mesh.max_level)[0]
    from patchwork import CompositeCells

    cells = CompositeCells(mesh)
    x = x0 + (np.arange(round((x1 - x0) / finest)) + 0.5) * finest
    # the cells on both sides of the line, averaged
    below = cells.locate(np.array([x, np.full_like(x, line - 1e-9)]))
    above = cells.locate(np.array([x, np.full_like(x, line + 1e-9)]))
    by = 0.5 * (leaf["magnetic_field_y"][below] + leaf["magnetic_field_y"][above])
    psi = 0.5 * float(np.sum(np.abs(by)) * finest)
    sign = np.sign(by)
    turns = sign * np.roll(sign, -1) < 0
    # with B_x growing across the sheet (B_x = dA/dy), A has a maximum at an O-point:
    # B_y = -dA/dx turns from positive to negative there
    o_points = int(np.sum(turns & (sign > 0)))
    x_points = int(np.sum(turns & (sign < 0)))
    return {
        "time": model.time,
        "psi": psi,
        "o_points": o_points,
        "x_points": x_points,
        "max_current": float(np.max(np.abs(leaf["current_z"]))),
        "leaf_cells": int(leaf["density"].size),
    }
