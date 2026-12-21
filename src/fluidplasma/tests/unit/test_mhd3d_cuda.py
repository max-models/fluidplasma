"""MHD3D with its work buffers and kernels on the GPU.

The hierarchy's fields stay NumPy (patchwork exchanges, refluxes and restricts them
on the host); the per-patch buffers, the sweep and CT-contact kernels and the
stable-step reduction run on the device. Skipped without CuPy.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from patchwork import AMRHierarchy

pytest.importorskip("cupy")
import cupy as cp  # noqa: E402

from fluidplasma.mhd import MHD2D  # noqa: E402
from fluidplasma.mhd3d import CONSERVED_3D, MHD3D  # noqa: E402


def test_a_3d_orszag_tang_on_the_gpu_matches_host_and_2d():
    host = MHD3D.orszag_tang(16, layers=2)
    device = MHD3D.orszag_tang(16, layers=2, backend="cupy")
    plane = MHD2D.orszag_tang(16)
    assert device.stable_step() == pytest.approx(host.stable_step(), rel=1e-12)
    for _ in range(10):
        dt = plane.stable_step()
        plane.step(dt)
        host.step(dt)
        device.step(dt)
    reference, result, sheet = host.dataset(), device.dataset(), plane.dataset()
    for name in reference.data_vars:
        np.testing.assert_allclose(
            result[name].values, reference[name].values, rtol=0, atol=1e-11
        )
    for name in ("density", "pressure", "velocity_x", "magnetic_field_y"):
        np.testing.assert_allclose(
            result[name].values,
            np.repeat(sheet[name].values[:, :, None], 2, axis=2),
            rtol=0,
            atol=1e-11,
        )
    assert device.divergence() < 1e-14


def test_the_buffers_are_on_the_device_and_the_fields_on_the_host():
    model = MHD3D.orszag_tang(8, layers=2, backend="cupy")
    model.step()
    patch = model.hierarchy.local_patches[0]
    work = model._buffers(patch)
    assert isinstance(work["prim"], cp.ndarray)
    assert isinstance(work["faces"][0], cp.ndarray)
    assert isinstance(work["sweeps"][0], cp.ndarray)
    assert isinstance(work["edges"][0], cp.ndarray)
    assert isinstance(patch.field(model.names["density"]).local, np.ndarray)


def _case(backend: str | None) -> MHD3D:
    """A one-cell-thick box with resistive, gravity and outflow physics."""
    mesh = AMRHierarchy(
        (6, 5, 1), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), periodic=(True, True, False)
    )
    model = MHD3D(mesh, resistivity=1e-2, gravity=(0.0, 0.0, -2.0), backend=backend)
    model.set_state(
        1.2,
        lambda x, y, z: (0.1 + 0.0 * x, -0.2 + 0.0 * x, 0.3 + 0.0 * x),
        lambda x, y, z: 1.0 + 0.1 * np.cos(2.0 * np.pi * x),
        vector_potential=(
            0.0,
            lambda x, y, z: 0.01 * np.sin(2.0 * np.pi * y),
            lambda x, y, z: 0.01 * np.cos(2.0 * np.pi * x),
        ),
    )
    return model


def test_one_cell_along_an_axis_resistivity_gravity_and_outflow():
    host, device = _case(None), _case("cupy")
    for _ in range(3):
        dt = host.step()
        assert device.step(dt) == dt
    reference, result = host.dataset(), device.dataset()
    for name in reference.data_vars:
        np.testing.assert_allclose(
            result[name].values, reference[name].values, rtol=0, atol=1e-12
        )
    assert device.divergence() < 1e-14


def _refined(backend: str | None) -> MHD3D:
    template, _ = MHD3D.alfven_wave(8)
    mesh = AMRHierarchy(
        (16, 8, 8), ((0.0, 2.0), (0.0, 1.0), (0.0, 1.0)), periodic=(True,) * 3
    )
    mesh.add_patch(1, ((8, 20), (4, 12), (2, 10)))
    model = MHD3D(mesh, mean_field=template.mean_field, backend=backend)
    wavevector = 2 * np.pi * np.array([0.5, 1.0, 1.0])
    k = np.linalg.norm(wavevector)
    n = wavevector / k
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    def perpendicular(x, y, z):
        phase = wavevector[0] * x + wavevector[1] * y + wavevector[2] * z
        return [0.1 * (np.sin(phase) * e1[i] + np.cos(phase) * e2[i]) for i in range(3)]

    def potential(i):
        return lambda x, y, z: perpendicular(x, y, z)[i] / k

    model.set_state(
        1.0,
        lambda x, y, z: [-b for b in perpendicular(x, y, z)],
        0.1,
        vector_potential=(potential(0), potential(1), potential(2)),
    )
    return model


def test_a_refined_alfven_wave_on_the_gpu_keeps_div_b_zero():
    host, device = _refined(None), _refined("cupy")
    for _ in range(3):
        dt = host.step()
        assert device.step(dt) == dt
    reference, result = host.dataset(), device.dataset()
    for name in reference.data_vars:
        np.testing.assert_allclose(
            result[name].values, reference[name].values, rtol=0, atol=1e-12
        )
    assert device.divergence() < 1e-14
    assert device.composite_divergence() < 1e-14
    for name in CONSERVED_3D:
        assert device.totals()[name] == pytest.approx(
            host.totals()[name], rel=1e-12, abs=1e-12
        )


def test_regridding_on_the_gpu_keeps_div_b_zero():
    model = _refined("cupy")
    model.regrid(model.current_tags(0.1, levels=1), max_patch_size=8)
    assert model.hierarchy.max_level == 1
    assert model.divergence() < 1e-14
    assert model.composite_divergence() < 1e-14
    model.run(0.05)
    assert model.composite_divergence() < 1e-14


def test_an_unknown_backend_is_refused():
    mesh = AMRHierarchy((4, 4, 4), ((0.0, 1.0),) * 3, periodic=(True,) * 3)
    with pytest.raises(ValueError, match="backend is 'numpy' or 'cupy'"):
        MHD3D(mesh, backend="metal")


def test_the_default_backend_is_the_active_one():
    assert xp.get_backend() == "numpy"
    model = MHD3D.orszag_tang(4, layers=2)
    assert model.backend == "numpy"


def test_the_active_cupy_backend_runs_the_default_and_explicit_backends():
    with xp.use_backend("cupy"):
        model = MHD3D.orszag_tang(8, layers=2)
        assert model.backend == "cupy"
        patch = model.hierarchy.local_patches[0]
        assert isinstance(patch.field(model.names["density"]).local, np.ndarray)
        dt = model.stable_step()
        model.step(dt)
        assert isinstance(model._buffers(patch)["prim"], cp.ndarray)
        assert model.divergence() < 1e-14
        reference = MHD3D.orszag_tang(8, layers=2, backend="numpy")
        assert reference.backend == "numpy"
        reference.step(dt)
        for name in ("density", "pressure", "magnetic_field_y"):
            np.testing.assert_allclose(
                model.dataset()[name].values,
                reference.dataset()[name].values,
                rtol=0,
                atol=1e-12,
            )


def test_stable_step_matches_the_uniform_fast_speed_rate():
    mean = (0.3, -0.2, 0.5)
    velocity = (0.1, -0.2, 0.3)
    rho, pressure, gamma, cfl = 1.2, 0.7, 5.0 / 3.0, 0.3
    spacing = (1.0 / 4.0, 2.0 / 5.0, 3.0 / 6.0)
    a2 = gamma * pressure / rho
    b2 = sum(b**2 for b in mean) / rho
    rate = 0.0
    for a in range(3):
        root = np.sqrt(max((a2 + b2) ** 2 - 4.0 * a2 * mean[a] ** 2 / rho, 0.0))
        fast = np.sqrt(0.5 * (a2 + b2 + root))
        rate += (abs(velocity[a]) + fast) / spacing[a]
    expected = cfl / rate
    for backend in (None, "cupy"):
        mesh = AMRHierarchy(
            (4, 5, 6), ((0.0, 1.0), (0.0, 2.0), (0.0, 3.0)), periodic=(True,) * 3
        )
        model = MHD3D(mesh, mean_field=mean, cfl=cfl, backend=backend)
        model.set_state(rho, velocity, pressure)
        assert model.stable_step() == pytest.approx(expected, rel=1e-12)
