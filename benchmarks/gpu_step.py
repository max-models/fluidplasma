"""End-to-end GPU step times for Orszag–Tang and the gas window, against the host.

The benchmark times whole steps (including halo exchange, the flux register, the
copy at the host boundary and, for the gas, the implicit diffusion when enabled),
not the kernels alone. It runs the same model on the host (``backend="numpy"``)
and on the device (``backend="cupy"``), takes the best of ``repeats`` runs and
compares the final states. The model's fields stay on the host (patchwork
exchanges, refluxes and restricts them in NumPy); the per-patch work buffers and
kernels run on the device.

Run ``python benchmarks/gpu_step.py`` (with CuPy and a GPU); it writes
``benchmarks/gpu_step.json`` and prints one row per case. ``--steps`` and
``--repeats`` adjust the work.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from gasdynamics import Boundary, GasDynamics

from fluidplasma import MHD2D, MHD3D, GasWindow

HERE = Path(__file__).resolve().parent


def _best(
    factory: Callable[[], Any],
    advance: Callable[[Any], Any],
    steps: int,
    repeats: int,
) -> tuple[float, Any]:
    """Best seconds per advance over fresh models, and the final model."""
    warmup = factory()
    advance(warmup)
    best = float("inf")
    final = None
    for _ in range(repeats):
        model = factory()
        start = time.perf_counter()
        for _ in range(steps):
            advance(model)
        best = min(best, (time.perf_counter() - start) / steps)
        final = model
    return best, final


def _state_difference(expected: Any, obtained: Any, names: tuple[str, ...]) -> float:
    """The largest relative difference of the named state fields."""
    worst = 0.0
    for name in names:
        a = np.asarray(getattr(expected, name))
        b = np.asarray(getattr(obtained, name))
        scale = max(1.0, float(np.max(np.abs(a))))
        worst = max(worst, float(np.max(np.abs(a - b))) / scale)
    return worst


def _dataset_difference(expected: Any, obtained: Any) -> float:
    """The largest relative difference of the dataset variables."""
    worst = 0.0
    for name in expected.data_vars:
        a = np.asarray(expected[name].values)
        b = np.asarray(obtained[name].values)
        scale = max(1.0, float(np.max(np.abs(a))))
        worst = max(worst, float(np.max(np.abs(a - b))) / scale)
    return worst


def _gas_window(
    backend: str | None, diffusion: bool, cells: int, cells_y: int
) -> GasWindow:
    gas = GasDynamics.uniform(
        0.05,
        cells,
        cells_y=cells_y,
        width=0.05,
        boundaries={
            "x_lower": Boundary.wall(300.0, metal_flux=1e20, metal_energy=5.0),
            "x_upper": Boundary.outflow(),
        },
        diffusion=2e-2 if diffusion else None,
        thermal_conductivity=0.02 if diffusion else 0.0,
        backend=backend,
    )
    gas.set_uniform(1.0, 300.0)
    return GasWindow(gas)


def main() -> None:
    """Time every case and write the JSON results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    import cupy as cp

    rows: list[dict[str, Any]] = []

    def record(
        name: str,
        grid: str,
        host_seconds: float,
        device_seconds: float,
        difference: float,
        extra: dict[str, Any] | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "case": name,
            "grid": grid,
            "steps": args.steps,
            "repeats": args.repeats,
            "host_ms_per_step": 1e3 * host_seconds,
            "device_ms_per_step": 1e3 * device_seconds,
            "speedup": host_seconds / device_seconds,
            "max_relative_difference": difference,
        }
        if extra:
            row.update(extra)
        rows.append(row)
        print(
            f"{name:28s} {grid:12s} host {1e3 * host_seconds:8.2f} ms/step "
            f"device {1e3 * device_seconds:8.2f} ms/step "
            f"speedup {host_seconds / device_seconds:5.2f}x "
            f"diff {difference:.2e}",
            flush=True,
        )

    # Orszag–Tang in 2D and in 3D (uniform along z).
    for cells in (256, 512):
        host = MHD2D.orszag_tang(cells)
        dt = host.stable_step()
        steps = args.steps if cells == 256 else max(1, args.steps - 1)

        def advance(model: Any, dt: float = dt) -> None:
            model.step(dt)

        host_s, host_model = _best(
            lambda cells=cells: MHD2D.orszag_tang(cells),
            advance,
            steps,
            args.repeats,
        )
        device_s, device_model = _best(
            lambda cells=cells: MHD2D.orszag_tang(cells, backend="cupy"),
            advance,
            steps,
            args.repeats,
        )
        difference = _dataset_difference(host_model.dataset(), device_model.dataset())
        record(
            "MHD2D Orszag–Tang",
            f"{cells}x{cells}",
            host_s,
            device_s,
            difference,
            {"steps": steps},
        )

    for cells, layers in ((48, 8), (64, 4)):
        host = MHD3D.orszag_tang(cells, layers=layers)
        dt = host.stable_step()

        def advance(model: Any, dt: float = dt) -> None:
            model.step(dt)

        host_s, host_model = _best(
            lambda cells=cells, layers=layers: MHD3D.orszag_tang(cells, layers=layers),
            advance,
            args.steps,
            args.repeats,
        )
        device_s, device_model = _best(
            lambda cells=cells, layers=layers: MHD3D.orszag_tang(
                cells, layers=layers, backend="cupy"
            ),
            advance,
            args.steps,
            args.repeats,
        )
        difference = _dataset_difference(host_model.dataset(), device_model.dataset())
        record(
            "MHD3D Orszag–Tang",
            f"{cells}x{cells}x{layers}",
            host_s,
            device_s,
            difference,
        )

    # The gas window: 2D 256 x 128 with and without diffusion, advanced over
    # the same window on both backends.
    for diffusion in (False, True):
        reference = _gas_window(None, diffusion, 256, 128)
        window = 5.0 * reference.gas.stable_step()
        state_names = (
            "gas_number",
            "metal_number",
            "temperature",
            "u",
            "v",
            "pressure",
        )

        def advance(model: GasWindow, window: float = window) -> Any:
            return model.advance(
                window,
                sinks={"gas": 1e20},
                target_flux={"gas": 1e19},
            )

        host_s, host_model = _best(
            lambda diffusion=diffusion: _gas_window(None, diffusion, 256, 128),
            advance,
            args.steps,
            args.repeats,
        )
        device_s, device_model = _best(
            lambda diffusion=diffusion: _gas_window("cupy", diffusion, 256, 128),
            advance,
            args.steps,
            args.repeats,
        )
        difference = _state_difference(
            host_model.gas.state(), device_model.gas.state(), state_names
        )
        record(
            f"GasWindow diffusion={diffusion}",
            "256x128",
            host_s,
            device_s,
            difference,
            {
                "gas_steps_per_advance": host_model.gas.steps / args.steps,
                "device_gas_steps_per_advance": device_model.gas.steps / args.steps,
            },
        )

    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu = (
        props["name"].decode()
        if isinstance(props["name"], bytes)
        else str(props["name"])
    )
    row_header = {
        "date": datetime.date.today().isoformat(),
        "machine": platform.processor() or platform.machine(),
        "gpu": gpu,
        "cuda": cp.cuda.runtime.runtimeGetVersion(),
        "numpy": np.__version__,
        "cupy": cp.__version__,
        "steps": args.steps,
        "repeats": args.repeats,
    }
    path = HERE / "gpu_step.json"
    path.write_text(json.dumps({"meta": row_header, "results": rows}, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
