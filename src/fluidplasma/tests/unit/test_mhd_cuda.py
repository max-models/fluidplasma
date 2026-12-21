"""MHD2D with its work buffers and kernels on the GPU.

The hierarchy's fields stay NumPy (patchwork exchanges, refluxes and restricts them
on the host); the per-patch buffers, the seven kernels and the stable-step reduction
run on the device. Skipped without CuPy.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

pytest.importorskip("cupy")
import cupy as cp  # noqa: E402

from fluidplasma.mhd import MHD2D  # noqa: E402


def test_orszag_tang_on_the_gpu_matches_the_host():
    host = MHD2D.orszag_tang(32)
    device = MHD2D.orszag_tang(32, backend="cupy")
    for _ in range(3):
        host.step()
        device.step()
    reference, result = host.dataset(), device.dataset()
    for name in reference.data_vars:
        np.testing.assert_allclose(
            np.asarray(result[name].values),
            np.asarray(reference[name].values),
            rtol=0,
            atol=1e-12,
        )


def test_the_buffers_are_on_the_device_and_the_fields_on_the_host():
    model = MHD2D.orszag_tang(16, backend="cupy")
    model.step()
    patch = model.hierarchy.local_patches[0]
    work = model._buffers(patch)
    assert isinstance(work["prim"], cp.ndarray)
    assert isinstance(work["fx"], cp.ndarray)
    assert isinstance(patch.field(model.names["density"]).local, np.ndarray)


def test_resistive_and_conductive_runs_stay_on_the_device():
    host = MHD2D.orszag_tang(16, resistivity=1e-3, conduction=(1e-2, 1e-3))
    device = MHD2D.orszag_tang(
        16, backend="cupy", resistivity=1e-3, conduction=(1e-2, 1e-3)
    )
    for _ in range(2):
        assert host.step() == pytest.approx(device.step())
    reference, result = host.dataset(), device.dataset()
    for name in reference.data_vars:
        np.testing.assert_allclose(
            np.asarray(result[name].values),
            np.asarray(reference[name].values),
            rtol=0,
            atol=1e-12,
        )


def test_an_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="backend is 'numpy' or 'cupy'"):
        MHD2D.orszag_tang(8, backend="metal")


def test_the_default_backend_is_the_active_one():
    model = MHD2D.orszag_tang(8)
    assert model.backend == xp.get_backend()
