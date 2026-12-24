"""The profiling case of the docs (benchmarks/mhd_amr.py) on a small grid."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import scope_profiler as sp

ROOT = Path(__file__).parents[4]
SCRIPT = ROOT / "benchmarks" / "mhd_amr.py"
CASE = ROOT / "profiling" / "mhd_amr.toml"
SMALL = ["--n", "32", "--max-patch", "16", "--steps", "2"]

pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file() or importlib.util.find_spec("patchwork") is None,
    reason="needs a checkout and patchwork",
)
needs_mpi = pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)


def run(command: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    environ = {**os.environ, "OMP_NUM_THREADS": "1"}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        environ.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        env=environ,
        cwd=cwd,
    )


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=needs_mpi)])
def test_the_case_records_three_levels_and_the_regions(tmp_path, ranks) -> None:
    profile = tmp_path / "profiling_data.h5"
    launcher = ["mpirun", "-n", str(ranks), "--oversubscribe"] if ranks > 1 else []
    result = run(
        [*launcher, sys.executable, str(SCRIPT), *SMALL, "--profile-out", str(profile)]
    )
    assert result.returncode == 0, result.stderr[-2000:]

    mesh = json.loads((tmp_path / "run_metadata.json").read_text())
    assert mesh["levels"] == 3
    # refined in a part of the domain only
    assert 32**2 < mesh["leaf_cells"] < (4 * 32) ** 2

    table = sp.load(profile).to_dataframe()
    calls = table.groupby("name")["num_calls"].sum()
    assert calls["fluidplasma.mhd_step"] == 3 * ranks  # two steps, one after the regrid
    assert calls["patchwork.mesh.regrid"] == ranks
    assert calls["cunumpy.kernel.mhd_sweep"] > 0
    for phase in ("steps", "regrid", "first_step"):
        assert calls[f"mhd_amr.{phase}"] == ranks


def test_a_mesh_without_the_levels_is_an_error(tmp_path) -> None:
    profile = tmp_path / "profiling_data.h5"
    result = run(
        [sys.executable, str(SCRIPT), *SMALL, "--current", "6"]
        + ["--profile-out", str(profile)]
    )
    assert result.returncode != 0
    assert "0 refined levels, not 2" in result.stderr
    assert not profile.exists()


def test_the_job_file_makes_a_run_per_rank_count(tmp_path) -> None:
    command = [sys.executable, "-m", "scope_profiler", "jobs", "run", str(CASE)]
    result = run([*command, "--scheduler", "dry-run"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    scripts = sorted(tmp_path.rglob("job_*.sh"))
    assert len(scripts) == 7
    assert all("mhd_amr.py --profile-out" in path.read_text() for path in scripts)
