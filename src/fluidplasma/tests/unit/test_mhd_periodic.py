"""`set_state` of the MHD models refuses a potential that is not periodic, and removes rounding."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("patchwork")

from patchwork import AMRHierarchy  # noqa: E402

from fluidplasma.mhd import CONSERVED, MHD2D  # noqa: E402
from fluidplasma.mhd3d import CONSERVED_3D, MHD3D  # noqa: E402

K = 2.0 * np.pi
#: A jump that is removed: between a half and one of the 1e-10 of the range of `wave`.
SMALL = 0.5e-10


def box(ndim: int, periodic=None, patch=None, cells: int | None = None):
    cells = cells or (16 if ndim == 2 else 8)
    mesh = AMRHierarchy(
        (cells,) * ndim, ((0.0, 1.0),) * ndim, periodic=periodic or (True,) * ndim
    )
    if patch is not None:
        mesh.add_patch(1, patch)
    return mesh


def wave(*at) -> np.ndarray:
    """A periodic potential of range 0.7 to 1, no symmetry between the axes."""
    return 0.5 * np.prod([np.cos(K * x + 0.3 * i) for i, x in enumerate(at)], axis=0)


def stepped(jump: float, axis: int):
    """`wave` with a jump between the two sides of ``axis``."""
    return lambda *at: wave(*at) + jump * (at[axis] > 1.0 - 1e-12)


def set_state(model, potential, component: int = 2) -> None:
    if isinstance(model, MHD3D):
        potentials = [0.0, 0.0, 0.0]
        potentials[component] = potential
        potential = tuple(potentials)
    model.set_state(1.0, (0.3, 0.2, 0.1), 10.0, vector_potential=potential)


def drift(model, steps: int) -> float:
    """The largest change of a conserved total, over the energy."""
    names = CONSERVED if isinstance(model, MHD2D) else CONSERVED_3D
    start = model.totals()
    for _ in range(steps):
        model.step()
    end = model.totals()
    return max(abs(end[name] - start[name]) for name in names) / start["energy"]


def copies(model, name: str, axis: int):
    """The potential on both sides of ``axis`` on the base level."""
    values = model.hierarchy.patches_at_level(0)[0].field(name).local
    return np.take(values, 0, axis=axis), np.take(values, -1, axis=axis)


#: The model, the component of the potential and an axis whose face it lies in.
CASES = [
    (MHD2D, 2, 0),
    (MHD2D, 2, 1),
    (MHD3D, 0, 1),
    (MHD3D, 0, 2),
    (MHD3D, 1, 0),
    (MHD3D, 1, 2),
    (MHD3D, 2, 0),
    (MHD3D, 2, 1),
]


@pytest.mark.parametrize(("kind", "component", "axis"), CASES)
def test_a_jump_across_a_periodic_axis_is_refused(kind, component, axis) -> None:
    model = kind(box(2 if kind is MHD2D else 3))
    message = (
        rf"A_{'xyz'[component]} is not periodic along {'xyz'[axis]}.*jumps by 0\.25"
    )
    with pytest.raises(ValueError, match=message + ".*mean_field"):
        set_state(model, stepped(0.25, axis), component)
    with pytest.raises(ValueError, match="is not periodic"):
        set_state(model, stepped(1.2e-10, axis), component)
    set_state(model, stepped(SMALL, axis), component)


@pytest.mark.parametrize(("kind", "component", "axis"), CASES)
@pytest.mark.parametrize("jump", [1e-16, SMALL])
def test_a_small_jump_is_removed_and_the_run_conserves(
    kind, component, axis, jump
) -> None:
    model = kind(box(2 if kind is MHD2D else 3))
    set_state(model, stepped(jump, axis), component)
    name = model.potential if kind is MHD2D else model.potential[component]
    lower, upper = (side.copy() for side in copies(model, name, axis))
    np.testing.assert_array_equal(upper, lower)
    set_state(model, wave, component)
    np.testing.assert_array_equal(lower, copies(model, name, axis)[0])
    set_state(model, stepped(jump, axis), component)
    # without the correction the 2D runs lose 2e-14
    assert drift(model, 10) < 1e-15


def test_a_uniform_field_as_a_potential_is_refused() -> None:
    model = MHD2D(box(2))
    with pytest.raises(ValueError, match="not periodic along y.*mean_field"):
        set_state(model, lambda x, y: 0.5 * y)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_component_along_the_axis_is_not_checked(axis) -> None:
    # A_a along a has no points on the faces normal to a, and does not enter the flux
    # through them
    model = MHD3D(box(3))
    set_state(model, lambda *at: at[axis], axis)


@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
@pytest.mark.parametrize("open_axis", [None, 0, 1, 2])
def test_the_stored_potential_is_the_one_given(kind, open_axis) -> None:
    # along the open axis the potential is not periodic, and its two ends must stay different
    ndim = 2 if kind is MHD2D else 3
    if open_axis == ndim:
        pytest.skip("no such axis in 2D")
    model = kind(box(ndim, periodic=tuple(a != open_axis for a in range(ndim))))

    def potential(*at):
        return wave(*at) + (0.0 if open_axis is None else 0.5 * at[open_axis])

    if ndim == 2:
        names, given = [model.potential], potential
    else:
        names, given = model.potential, (potential,) * 3
    model.set_state(1.0, (0.0, 0.0, 0.0), 10.0, vector_potential=given)
    patch = model.hierarchy.patches[0]
    for name in names:
        expected = potential(*patch.local_coordinates(model.hierarchy, name))
        np.testing.assert_allclose(
            patch.field(name).local, expected, rtol=0, atol=1e-14
        )


@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
def test_other_axes_are_not_checked(kind) -> None:
    ndim = 2 if kind is MHD2D else 3
    model = kind(box(ndim, periodic=(True,) + (False,) * (ndim - 1)))
    set_state(model, lambda *at: 0.5 * at[1])
    with pytest.raises(ValueError, match="not periodic along x"):
        set_state(model, lambda *at: 0.5 * at[0])


@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
@pytest.mark.parametrize(
    "potential",
    [
        0.0,
        3.0,
        lambda *at: 0.1 * np.sin(9.0 * at[0]) ** 2 + 0.1 * np.cos(9.0 * at[0]) ** 2,
        lambda *at: 1e7 + wave(*at) + 4e-9 * (at[0] > 1.0 - 1e-12),
    ],
    ids=["zero", "constant", "constant up to rounding", "large offset"],
)
def test_rounding_is_no_jump(kind, potential) -> None:
    model = kind(box(2 if kind is MHD2D else 3))
    set_state(model, potential)
    name = model.potential if kind is MHD2D else model.potential[2]
    lower, upper = copies(model, name, 0)
    np.testing.assert_array_equal(upper, lower)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
def test_the_rounding_of_a_large_offset_is_16_epsilons(kind, sign) -> None:
    offset = sign * 2.0**23
    model = kind(box(2 if kind is MHD2D else 3))

    def potential(epsilons):
        jump = epsilons * np.finfo(float).eps * 2.0**23
        return lambda *at: offset + jump * (at[0] > 1.0 - 1e-12)

    set_state(model, potential(14))
    with pytest.raises(ValueError, match="not periodic along x"):
        set_state(model, potential(20))


def test_a_component_that_is_only_rounding_is_accepted() -> None:
    model = MHD3D(box(3))
    noise = lambda x, y, z: 1e-17 * (x + y)  # noqa: E731
    model.set_state(1.0, (0.0, 0.0, 0.0), 1.0, vector_potential=(noise, 0.0, wave))


def test_a_mode_the_grid_does_not_hold_is_refused() -> None:
    # sin(4 pi x) is zero at every node of 4 cells: the values are only rounding
    model = MHD2D(box(2, cells=4))
    with pytest.raises(ValueError, match="not periodic along x"):
        set_state(model, lambda x, y: np.sin(2 * K * x))


def test_float32_values() -> None:
    model = MHD2D(box(2))
    set_state(model, lambda x, y: wave(x, y).astype(np.float32))
    assert model.hierarchy.patches[0].field(model.potential).local.dtype == np.float64
    with pytest.raises(ValueError, match="not periodic along x"):
        set_state(model, lambda x, y: stepped(1e-7, 0)(x, y).astype(np.float32))


@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_potential_that_is_not_finite_is_refused(kind, value) -> None:
    ndim = 2 if kind is MHD2D else 3
    for periodic in (True, False):
        model = kind(box(ndim, periodic=(periodic,) * ndim))
        with pytest.raises(ValueError, match="A_z has values that are not finite"):
            set_state(model, lambda *at: np.where(at[0] > 0.5, value, 0.0))


def _linear(kind):
    return (lambda x, y: y) if kind is MHD2D else (0.0, 0.0, lambda x, y, z: y)


@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
def test_a_refused_potential_leaves_the_state(kind) -> None:
    model = kind(box(2 if kind is MHD2D else 3))
    set_state(model, wave)
    model.step()
    patch = model.hierarchy.patches[0]
    before = {name: patch.field(name).local.copy() for name in patch.field_names}
    time = model.time
    with pytest.raises(ValueError, match="not periodic"):
        model.set_state(2.0, (0.0, 0.0, 0.0), 3.0, vector_potential=_linear(kind))
    for name, values in before.items():
        np.testing.assert_array_equal(patch.field(name).local, values)
    assert model.time == time
    model.step()


def test_the_array_of_the_user_is_not_changed() -> None:
    model = MHD2D(box(2))
    nodes = np.linspace(0.0, 1.0, 17)
    potential = stepped(SMALL, 0)(*np.meshgrid(nodes, nodes, indexing="ij"))
    kept = potential.copy()
    set_state(model, potential)
    np.testing.assert_array_equal(potential, kept)


@pytest.mark.parametrize("side", ["lower", "upper", "both"])
@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
def test_finer_patches_at_the_periodic_faces_conserve(kind, side) -> None:
    ndim = 2 if kind is MHD2D else 3
    mesh = box(ndim, cells=8)
    # on both sides the patches overlap only in part
    if side != "upper":
        mesh.add_patch(1, ((0, 4), *((4, 12),) * (ndim - 1)))
    if side != "lower":
        mesh.add_patch(1, ((12, 16), (6, 14), *((4, 12),) * (ndim - 2)))
    model = kind(mesh)
    set_state(model, stepped(SMALL, 0))
    name = model.potential if kind is MHD2D else model.potential[2]
    lower, upper = copies(model, name, 0)
    np.testing.assert_array_equal(upper, lower)
    if side == "both":
        first, second = (p.field(name).local for p in mesh.patches_at_level(1))
        # the nodes 6 to 12 of the face are on both patches
        np.testing.assert_array_equal(second[-1, :7], first[0, 2:9])
    assert model.composite_divergence() < 1e-13
    assert drift(model, 5) < 1e-14
    with pytest.raises(ValueError, match="not periodic along x"):
        set_state(model, stepped(0.01, 0))


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("missing", [None, (0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("kind", [MHD2D, MHD3D])
def test_all_copies_of_a_corner_are_equal(kind, missing, axis) -> None:
    ndim = 2 if kind is MHD2D else 3
    mesh = box(ndim, cells=8)
    corners = [c for c in np.ndindex(2, 2) if c != missing]
    for corner in corners:
        sides = tuple(((0, 4), (12, 16))[c] for c in corner)
        mesh.add_patch(1, sides + ((4, 12),) * (ndim - 2))
    model = kind(mesh)
    set_state(model, stepped(SMALL, axis))
    name = model.potential if kind is MHD2D else model.potential[2]
    copies = [
        patch.field(name).local[tuple(0 if lo == 0 else -1 for lo, _ in patch.box[:2])]
        for patch in mesh.patches_at_level(1)
    ]
    assert len(copies) == len(corners)
    for copy in copies[1:]:
        np.testing.assert_array_equal(copy, copies[0])
    assert model.composite_divergence() < 1e-14
    assert drift(model, 5) < 1e-14


@pytest.mark.skipif(
    shutil.which("mpirun") is None or find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
def test_the_two_sides_on_different_ranks() -> None:
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    job = Path(__file__).with_name("_mpi_mhd_periodic_job.py")
    result = subprocess.run(
        [shutil.which("mpirun"), "-n", "2", "--oversubscribe", sys.executable, job],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]
