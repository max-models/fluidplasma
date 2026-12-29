"""The BUG-size RF source with one aperture of ``examples/rf_source_2d.py``."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[4] / "examples" / "rf_source_2d.py"

pytestmark = pytest.mark.skipif(not EXAMPLE.is_file(), reason="needs the checkout")


def test_the_rf_source_case_converges_with_its_field() -> None:
    module = runpy.run_path(str(EXAMPLE))
    case = module["build_case"](scale=1.5)
    state, diagnostics, energy = module["solve"](case)
    assert diagnostics["converged"]
    assert state.converged
    assert diagnostics["balance_relative_error"] < 1.0e-9
    assert diagnostics["energy_relative_error"] < 1.0e-6
    assert diagnostics["fraction_e"] > 0.0
    assert diagnostics["fraction_H+"] > 0.0
    assert sum(energy.values()) == pytest.approx(0.0, abs=1.0e-3 * energy["heating"])
