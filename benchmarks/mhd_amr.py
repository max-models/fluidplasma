"""Profile a step of MHD2D on three levels, and a regrid, on many ranks.

The Orszag-Tang vortex on a periodic ``n x n`` base, refined on the current density to
``--levels`` refined levels. The levels are built and one step is taken first, so the
compiled kernels are loaded; the profile then holds three phases, each a scope-profiler
region of its own, with the regions of fluidplasma, patchwork and cunumpy inside:

- ``mhd_amr.steps``: ``--steps`` steps of a fixed size (Heun, HLLD, constrained transport
  of the potential on the nodes, refluxing);
- ``mhd_amr.regrid``: the tags of the current state and one regrid;
- ``mhd_amr.first_step``: the step after it, which builds the halo schedules again.

    mpiexec -n 4 python benchmarks/mhd_amr.py --profile-out prof.h5
    scope-profiler inspect prof.h5 --sort total --top 15

Rank 0 prints one JSON line with the mesh, and writes it into ``run_metadata.json`` beside
the profile. ``profiling/mhd_amr.toml`` runs the script over rank counts with
``scope-profiler jobs``, for the Profiling section of the docs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scope_profiler as sp
from maybempi import MPI
from patchwork import AMRHierarchy, CompositeCells

from fluidplasma import MHD2D

TAGS = ["fluidplasma", "patchwork", "cunumpy"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=128, help="base cells per side")
    parser.add_argument("--levels", type=int, default=2, help="refined levels")
    parser.add_argument("--steps", type=int, default=5, help="steps before the regrid")
    parser.add_argument(
        "--current",
        type=float,
        default=2.0,
        help="refine the base where |J_z| (at most 5.3) exceeds this, each level above it "
        "where it exceeds twice the value of the level below",
    )
    parser.add_argument("--max-patch", type=int, default=32, help="cells per side")
    parser.add_argument("--placement", default="balanced", help="patches on the ranks")
    parser.add_argument("--profile-out", default="profiling_data.h5")
    args = parser.parse_args(argv)
    if min(args.n, args.steps, args.max_patch) < 1 or args.levels < 0:
        parser.error("--n, --steps and --max-patch must be positive, --levels not < 0")
    return args


def set_vortex(model: MHD2D) -> None:
    """The Orszag-Tang state (`MHD2D.orszag_tang`) on the model's hierarchy."""
    k = 2.0 * np.pi
    b0 = 1.0 / np.sqrt(4.0 * np.pi)
    model.set_state(
        25.0 / (36.0 * np.pi),
        (lambda x, y: -np.sin(k * y), lambda x, y: np.sin(k * x), 0.0),
        5.0 / (12.0 * np.pi),
        vector_potential=lambda x, y: (
            b0 * (np.cos(2 * k * x) / (2 * k) + np.cos(k * y) / k)
        ),
    )


def regrid(model: MHD2D, args: argparse.Namespace) -> None:
    """Refine on the current of the present state."""
    # the tags compare |J_z| times the cell size: divided by the base cells, the refined
    # region is the same on any grid
    model.regrid(
        model.current_tags(args.current / args.n, levels=args.levels),
        max_patch_size=args.max_patch,
    )


def build(args: argparse.Namespace) -> MHD2D:
    """The vortex on its refined levels, set afresh on each of them."""
    # the base in tiles, as the fine levels are: one patch of it would sit on one rank
    edges = [*range(0, args.n, args.max_patch), args.n]
    tiles = list(zip(edges[:-1], edges[1:], strict=True))
    model = MHD2D(
        AMRHierarchy(
            (args.n, args.n),
            bounds=((0.0, 1.0), (0.0, 1.0)),
            periodic=(True, True),
            comm=MPI.COMM_WORLD,
            base_boxes=[(x, y) for x in tiles for y in tiles],
            placement=args.placement,
        ),
        resistivity=1e-4,
    )
    set_vortex(model)
    for _ in range(args.levels):
        regrid(model, args)
        set_vortex(model)
    if model.hierarchy.max_level != args.levels:
        raise SystemExit(
            f"the mesh has {model.hierarchy.max_level} refined levels, not {args.levels}: "
            "lower --current"
        )
    return model


def main(argv: Sequence[str] | None = None) -> None:
    """Build the case, profile the steps and the regrid, and describe the run."""
    args = parse_args(argv)
    comm = MPI.COMM_WORLD
    model = build(args)
    dt = model.stable_step()
    model.step(dt)  # loads the compiled kernels and builds the halo schedules
    hierarchy = model.hierarchy
    summary = {
        "n_cell": args.n,
        "levels": hierarchy.max_level + 1,
        "patches": len(hierarchy.patches),
        "leaf_cells": int(CompositeCells(hierarchy).num_cells),
        "steps": args.steps,
        "placement": args.placement,
    }
    comm.Barrier()
    with sp.session(file_path=args.profile_out, enable_tags=TAGS, verbose=False):
        with sp.region("mhd_amr.steps"):
            for _ in range(args.steps):
                model.step(dt)
            comm.Barrier()
        with sp.region("mhd_amr.regrid"):
            regrid(model, args)
            comm.Barrier()
        with sp.region("mhd_amr.first_step"):
            model.step(model.stable_step())
            comm.Barrier()
    if comm.Get_rank() == 0:
        line = json.dumps(summary)
        print(line)
        Path(args.profile_out).with_name("run_metadata.json").write_text(line + "\n")


if __name__ == "__main__":
    main()
