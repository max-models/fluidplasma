"""The source chamber with one aperture of ``examples/source_aperture_2d.py``."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[4] / "examples" / "source_aperture_2d.py"

pytestmark = pytest.mark.skipif(not EXAMPLE.is_file(), reason="needs the checkout")


def test_the_source_aperture_case_converges_and_balances() -> None:
    module = runpy.run_path(str(EXAMPLE))
    case = module["build_case"](spacing=0.001)
    state, diagnostics = module["solve"](case)
    assert state.converged
    assert diagnostics["balance_relative_error"] < 1.0e-9
    assert diagnostics["aperture_fraction_ion"] > 0.0
    assert diagnostics["aperture_fraction_electron"] > 0.0
    ion = state.densities["H2+"]
    assert state.mean(ion) == pytest.approx(
        state.mean(state.electron_density), rel=1.0e-12
    )
    assert state.potential.max() > 0.0
