"""The options of ``examples/plasmoid_reconnection.py`` on small meshes."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("patchwork")
pytest.importorskip("matplotlib")

EXAMPLE = Path(__file__).parents[4] / "examples" / "plasmoid_reconnection.py"
MPIRUN = shutil.which("mpirun")

pytestmark = pytest.mark.skipif(not EXAMPLE.is_file(), reason="needs the checkout")

# the example with its quick and its 3D case on coarser meshes
SMALL = f"""
import runpy, sys
sys.argv = ["plasmoid_reconnection.py", *sys.argv[1:]]
module = runpy.run_path({str(EXAMPLE)!r})
module["QUICK"].update(base=(32, 16), levels=1, width=0.12)
module["THREE_D"].update(base=(16, 16, 8), width=0.15, t_end=0.15, every=0.05)
module["main"]()
"""


def run_example(output: Path, *options: str, ranks: int = 0) -> tuple[str, dict]:
    """Its printed text and the runs of its JSON file."""
    env = {**os.environ, "MPLBACKEND": "Agg"}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    launcher = [MPIRUN, "-n", str(ranks), "--oversubscribe"] if ranks else []
    result = subprocess.run(
        [
            *launcher,
            sys.executable,
            "-c",
            SMALL,
            "--no-plot",
            "--output",
            str(output),
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout, json.loads(output.read_text())["runs"]


def test_the_runs_end_at_t_end_and_are_compared_at_equal_times(tmp_path) -> None:
    text, runs = run_example(tmp_path / "runs.json", "--t-end", "0.12")
    times = {
        name: [output["time"] for output in result["history"]]
        for name, result in runs.items()
    }
    # an output every 0.05, and the end although it is not a multiple of that
    assert times["refined"] == pytest.approx([0.0, 0.05, 0.1, 0.12], abs=1e-14)
    assert times["uniform"] == pytest.approx(times["refined"], abs=1e-14)
    assert "psi: refined - uniform at most" in text
    for result in runs.values():
        energy = [output["energy"] for output in result["history"]]
        assert max(abs(e / energy[0] - 1.0) for e in energy) < 1e-13
        assert max(output["divergence"] for output in result["history"]) < 1e-12


def test_without_the_uniform_run_nothing_is_compared(tmp_path) -> None:
    text, runs = run_example(tmp_path / "runs.json", "--no-uniform", "--t-end", "0.05")
    assert list(runs) == ["refined"]
    assert "refined - uniform" not in text
    assert "energy" in text and "div B" in text


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
def test_two_ranks_print_once_and_give_what_one_gives(tmp_path) -> None:
    options = ("--no-uniform", "--t-end", "0.1")
    _, one = run_example(tmp_path / "one.json", *options)
    text, two = run_example(tmp_path / "two.json", *options, ranks=2)
    assert text.count("O-points") == 1
    for a, b in zip(one["refined"]["history"], two["refined"]["history"], strict=True):
        assert a["psi"] == pytest.approx(b["psi"], abs=1e-10)
        assert a["o_points"] == b["o_points"]


def test_the_3d_case_compares_the_mode_and_prints_the_costs(tmp_path) -> None:
    text, runs = run_example(tmp_path / "runs.json", "--three-d")
    header, *rows = text.splitlines()[:3]
    assert "ms/step" in header and "us/cell" in header
    assert [row.split()[0] for row in rows] == ["refined", "uniform"]
    for row, result in zip(rows, runs.values(), strict=True):
        assert int(row.split()[1]) == result["leaf_cells"]
        assert float(row.split()[4]) > 0 and float(row.split()[5]) > 0
        energy = [output["energy"] for output in result["history"]]
        assert max(abs(e / energy[0] - 1.0) for e in energy) < 1e-12
        assert max(output["divergence"] for output in result["history"]) < 1e-12
    assert "energy of the mode in B_y: at most" in text
    assert runs["refined"]["patches"] > 1
    assert runs["refined"]["leaf_cells"] < runs["uniform"]["leaf_cells"]


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
def test_the_3d_case_on_two_ranks_gives_what_one_gives(tmp_path) -> None:
    options = ("--three-d", "--no-uniform", "--max-patch", "8", "--regrid-every", "4")
    _, one = run_example(tmp_path / "one.json", *options)
    text, two = run_example(tmp_path / "two.json", *options, ranks=2)
    assert text.count("ms/step") == 1
    assert one["refined"]["steps"] > 8  # two regrids
    assert one["refined"]["patches"] == two["refined"]["patches"] > 2
    for a, b in zip(one["refined"]["history"], two["refined"]["history"], strict=True):
        assert a["leaf_cells"] == b["leaf_cells"]
        for name in ("time", "psi", "mode_energy", "max_current", "energy"):
            assert a[name] == pytest.approx(b[name], rel=1e-10, abs=0.0)
