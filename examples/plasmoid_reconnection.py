r"""Plasmoids on refined patches.

Two Harris current sheets in a periodic box reconnect through resistivity (`MHD2D`,
`harris_sheets`, the state set again on the patches after each of the first regrids); the patches follow the current density and are regridded every few
steps. The same case runs on the uniform mesh of the finest level, and the script compares
the two: the reconnected flux ``psi(t)`` of the lower sheet, its O-points (plasmoids), the
drift of the energy, div B, the leaf cells and the wall time per step and per cell.

The defaults are a quick look (a minute): a thick sheet at a Lundquist number of 2000, which
tears into one island. ``--plasmoids`` (a few minutes) is above the plasmoid threshold of
about 10^4: ``S = 2e4`` and a thin sheet whose noise seeds several islands, which move and
merge. Long plasmoid chains: ``--production``, ``S = 4e4``, three refined levels, noise to seed the plasmoids, to
``t = 60`` (hours; run it yourself, under ``mpirun`` with ``--placement morton``).

``--three-d`` (under a minute) is the same comparison in 3D (`MHD3D`, `harris_sheets_3d`): a
guide field of a half and an oblique mode, which tears the sheet off its centre, where the
wave vector is perpendicular to the field. The script then prints the energy of that mode in
``B_y`` in place of the O-points.

To profile a run::

    scope-profiler run --enable-tag fluidplasma --enable-tag patchwork -o prof.h5 \
        examples/plasmoid_reconnection.py --no-uniform
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
from maybempi import MPI
from patchwork import AMRHierarchy, CompositeCells, plot_patches

from fluidplasma.mhd import MHD2D, harris_sheets, sheet_diagnostics
from fluidplasma.mhd3d import MHD3D, harris_sheets_3d, sheet_diagnostics_3d

QUICK = {
    "base": (64, 32),
    "levels": 2,
    "width": 0.08,
    "eta": 2e-3,
    "perturbation": 0.05,
    "noise": 0.0,
    "t_end": 0.6,
    "every": 0.05,
    "threshold": 0.08,
}
PLASMOIDS = {
    "base": (64, 32),
    "levels": 2,
    "width": 0.03,
    "eta": 2e-4,
    "perturbation": 1e-2,
    "noise": 1e-2,
    "t_end": 2.0,
    "every": 0.25,
    "threshold": 0.08,
}
PRODUCTION = {
    "base": (256, 128),
    "levels": 3,
    "width": 0.02,
    "eta": 1e-4,
    "perturbation": 1e-3,
    "noise": 1e-4,
    "t_end": 60.0,
    "every": 0.5,
    "threshold": 0.08,
}
THREE_D = {
    "base": (16, 24, 8),
    "levels": 1,
    "width": 0.12,
    "eta": 1e-2,
    "perturbation": 0.03,
    "mode": (1, 1),
    "guide": 0.5,
    "t_end": 0.7,
    "every": 0.1,
    "threshold": 2.0,
}
BOX = ((0.0, 4.0), (0.0, 2.0), (0.0, 4.0))


def sheets(case: dict, mesh: AMRHierarchy) -> tuple[MHD2D | MHD3D, dict]:
    """The model of ``case`` on ``mesh`` and the arguments of its `set_state`."""
    options = {"width": case["width"], "perturbation": case["perturbation"]}
    if mesh.ndim == 2:
        model = MHD2D(mesh, resistivity=case["eta"])
        return model, harris_sheets(mesh, noise=case["noise"], **options)
    guide = (0.0, 0.0, case["guide"])
    model = MHD3D(mesh, resistivity=case["eta"], mean_field=guide)
    return model, harris_sheets_3d(mesh, modes=[case["mode"]], **options)


def diagnostics(model: MHD2D | MHD3D, case: dict) -> dict:
    """The diagnostics of the sheets with the energy and the two measures of div B."""
    if isinstance(model, MHD3D):
        sheet = sheet_diagnostics_3d(model, [case["mode"]])
        sheet["mode_energy"] = sheet["mode_energy"][0]
    else:
        sheet = sheet_diagnostics(model)
    return {
        **sheet,
        "energy": model.totals()["energy"],
        "divergence": max(model.divergence(), model.composite_divergence()),
    }


def run(case: dict, *, refined: bool, args: argparse.Namespace) -> dict:
    """One run of ``case``: refined patches, or the uniform mesh of the finest level."""
    base = case["base"]
    levels = case["levels"]
    shape = base if refined else tuple(n * 2**levels for n in base)
    mesh = AMRHierarchy(
        shape,
        bounds=BOX[: len(base)],
        periodic=(True,) * len(base),
        comm=MPI.COMM_WORLD,
        placement=args.placement,
    )
    model, state = sheets(case, mesh)
    model.set_state(**state)

    def regrid() -> None:
        tags = model.current_tags(case["threshold"], levels=levels)
        model.regrid(tags, buffer=2, max_patch_size=args.max_patch)

    if refined:
        for _ in range(levels):  # one level more per regrid, the sheets set on it
            regrid()
            model.set_state(**state)
    history = [diagnostics(model, case)]
    wall, steps, cell_steps = 0.0, 0, 0
    cells = history[0]["leaf_cells"]
    next_output = min(case["every"], case["t_end"])
    while model.time < case["t_end"] * (1 - 1e-12):
        start = time.perf_counter()
        regrids = refined and steps % args.regrid_every == 0 and steps > 0
        if regrids:
            regrid()
        dt = min(model.stable_step(), next_output - model.time)
        model.step(dt)
        wall += time.perf_counter() - start
        steps += 1
        if regrids:
            cells = CompositeCells(model.hierarchy).num_cells
        cell_steps += cells
        if model.time >= next_output * (1 - 1e-12):
            history.append(diagnostics(model, case))
            next_output = min(next_output + case["every"], case["t_end"])
    return {
        "model": model,
        "history": history,
        "steps": steps,
        "wall_per_step": wall / max(steps, 1),
        "wall_per_cell": wall / max(cell_steps, 1),
        "patches": len(model.hierarchy.patches),
    }


def plot_current(model: MHD2D | MHD3D) -> None:
    """The current on the leaf cells: |J_z| with the patch outlines, in 3D |J| at mid z."""
    leaf = model.leaf_values()
    mesh = model.hierarchy
    solid = mesh.ndim == 3
    current = np.abs(leaf["current" if solid else "current_z"])
    current = current[CompositeCells(mesh).owner]  # on the lattice of the finest level
    if solid:
        current = current[:, :, current.shape[2] // 2]
    x, y = (
        lo + (np.arange(n) + 0.5) * (hi - lo) / n
        for n, (lo, hi) in zip(current.shape, mesh.bounds, strict=False)
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    image = ax.pcolormesh(x, y, current.T, cmap="magma", shading="auto")
    if not solid:
        plot_patches(mesh, show_grid=False, ax=ax)
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
    fig.colorbar(image, ax=ax, label=r"$|\mathbf{J}|$" if solid else r"$|J_z|$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")
    ax.set_title(
        f"t = {model.time:.2f}: {len(mesh.patches)} patches on levels 0-{mesh.max_level}"
    )


def plot_flux(results: dict) -> None:
    """The reconnected flux of every run against time."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, result in results.items():
        history = result["history"]
        ax.plot(
            [h["time"] for h in history],
            [h["psi"] for h in history],
            label=f"{name} ({result['leaf_cells']} cells)",
        )
    ax.set_xlabel(r"$t\ (L / v_A)$")
    ax.set_ylabel(r"reconnected flux $\psi$")
    ax.legend()


def compare(refined: list[dict], uniform: list[dict]) -> None:
    """Print the runs at each output (psi, the O-points or the mode) and their distance."""
    solid = "mode_energy" in uniform[0]
    key, name, form = (
        ("mode_energy", "mode", "11.4e") if solid else ("o_points", "O", "11d")
    )
    print(
        f"\n{'t':>6s} {'psi ref.':>9s} {'psi uni.':>9s} "
        f"{name + ' ref.':>11s} {name + ' uni.':>11s}"
    )
    pairs = list(zip(refined, uniform, strict=True))
    for a, b in pairs:
        print(
            f"{a['time']:6.2f} {a['psi']:9.5f} {b['psi']:9.5f} "
            f"{a[key]:{form}} {b[key]:{form}}"
        )
    change = max(abs(b["psi"] - uniform[0]["psi"]) for b in uniform)
    flux = max(abs(a["psi"] - b["psi"]) for a, b in pairs)
    other = max(
        abs(a[key] - b[key]) / (max(b[key], 1e-300) if solid else 1) for a, b in pairs
    )
    print(
        f"psi: refined - uniform at most {flux:.2e}, "
        f"{100 * flux / max(change, 1e-300):.1f} % of the uniform run's change {change:.2e}; "
        + (
            f"energy of the mode in B_y: at most {100 * other:.1f} % apart"
            if solid
            else f"O-points: at most {other:.0f} apart"
        )
    )


def main() -> None:
    """Run the case refined and uniform, print the comparison, plot."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--plasmoids", action="store_true", help="several islands at S = 2e4 (minutes)"
    )
    size.add_argument(
        "--three-d", action="store_true", help="an oblique mode in 3D (under a minute)"
    )
    size.add_argument("--production", action="store_true", help="S = 4e4 (hours)")
    parser.add_argument(
        "--no-uniform", action="store_true", help="skip the uniform run"
    )
    parser.add_argument("--t-end", type=float, help="override the case's end time")
    parser.add_argument(
        "--threshold", type=float, help="|J| dx to refine, in place of the case's"
    )
    parser.add_argument("--regrid-every", type=int, default=10)
    parser.add_argument("--max-patch", type=int, default=32)
    parser.add_argument("--placement", default="morton")
    parser.add_argument("--output", help="write the histories and costs to this JSON")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    case = dict(
        PRODUCTION
        if args.production
        else PLASMOIDS
        if args.plasmoids
        else THREE_D
        if args.three_d
        else QUICK
    )
    for name in ("t_end", "threshold"):
        if getattr(args, name) is not None:
            case[name] = getattr(args, name)

    results = {"refined": run(case, refined=True, args=args)}
    if not args.no_uniform:
        results["uniform"] = run(case, refined=False, args=args)
    for result in results.values():
        result["leaf_cells"] = result["history"][-1]["leaf_cells"]

    rank = MPI.COMM_WORLD.Get_rank()
    if rank == 0:
        last_column = "mode" if args.three_d else "O-points"
        print(
            f"{'run':10s} {'cells':>8s} {'patches':>8s} {'steps':>6s} "
            f"{'ms/step':>8s} {'us/cell':>8s} {'psi':>9s} {last_column:>8s} "
            f"{'energy':>8s} {'div B':>8s}"
        )
        for name, result in results.items():
            last = result["history"][-1]
            shown = (
                f"{last['mode_energy']:8.1e}"
                if args.three_d
                else f"{last['o_points']:8d}"
            )
            energy = np.array([h["energy"] for h in result["history"]])
            drift = np.max(np.abs(energy / energy[0] - 1.0))
            divergence = max(h["divergence"] for h in result["history"])
            print(
                f"{name:10s} {result['leaf_cells']:8d} {result['patches']:8d} "
                f"{result['steps']:6d} {1e3 * result['wall_per_step']:8.1f} "
                f"{1e6 * result['wall_per_cell']:8.2f} "
                f"{last['psi']:9.5f} {shown} "
                f"{drift:8.1e} {divergence:8.1e}"
            )
        if "uniform" in results:
            compare(results["refined"]["history"], results["uniform"]["history"])
    if args.output and rank == 0:
        summary = {
            name: {k: v for k, v in result.items() if k != "model"}
            for name, result in results.items()
        }
        with open(args.output, "w") as handle:
            json.dump({"case": case, "runs": summary}, handle, indent=1)
    if not args.no_plot:
        plot_current(results["refined"]["model"])
        plot_flux(results)
        if rank == 0:
            plt.show()


if __name__ == "__main__":
    main()
