"""The two sides of a periodic box on two ranks: the same errors and the same values.

Run under ``mpirun -n 2``. Prints ``MPI_JOB_OK``.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI
from patchwork import AMRHierarchy

from fluidplasma.mhd import CONSERVED, MHD2D
from fluidplasma.mhd3d import CONSERVED_3D, MHD3D

WORLD = MPI.COMM_WORLD


def job(kind, names) -> None:
    ndim = 2 if kind is MHD2D else 3
    rest = ((0, 8),) * (ndim - 1)
    mesh = AMRHierarchy(
        (8,) * ndim,
        ((0.0, 1.0),) * ndim,
        periodic=(True,) * ndim,
        base_boxes=[((0, 4), *rest), ((4, 8), *rest)],
        base_ranks=[0, 1],
        comm=WORLD,
    )
    assert len(mesh.local_patches) == 1
    model = kind(mesh)

    def set_state(jump) -> None:
        def potential(*at):
            wave = 0.5 * np.cos(2 * np.pi * at[0]) * np.cos(2 * np.pi * at[1])
            return wave + jump * (at[0] > 1.0 - 1e-12)

        model.set_state(
            1.0,
            (0.3, 0.2, 0.1),
            1.0,
            vector_potential=potential if ndim == 2 else (0.0, 0.0, potential),
        )

    # NaN is on the rank of the upper side only
    for jump, words in ((0.25, "not periodic along x"), (np.nan, "not finite")):
        message = ""
        try:
            set_state(np.nan_to_num(jump) if WORLD.Get_rank() == 0 else jump)
        except ValueError as error:
            message = str(error)
        messages = WORLD.allgather(message)
        assert words in messages[0], messages
        assert messages[0] == messages[1], messages

    set_state(0.5e-10)
    name = model.potential if ndim == 2 else model.potential[2]
    lower, upper = (mesh.gather(patch, name) for patch in mesh.patches)
    np.testing.assert_array_equal(upper[-1], lower[0])
    start = model.totals()
    for _ in range(5):
        model.step()
    end = model.totals()
    drift = max(abs(end[key] - start[key]) for key in names) / start["energy"]
    assert drift < 1e-13, drift


if __name__ == "__main__":
    job(MHD2D, CONSERVED)
    job(MHD3D, CONSERVED_3D)
    done = WORLD.allgather(True)
    if WORLD.Get_rank() == 0 and len(done) == 2:
        print("MPI_JOB_OK")
