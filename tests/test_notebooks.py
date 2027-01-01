"""Validate and execute all code cells of repository Jupyter notebooks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import nbformat
import pytest

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.mark.parametrize(
    "notebook_name",
    [
        "01_ode_solvers_and_convergence.ipynb",
        "02_stiff_chemical_and_bioprocess_models.ipynb",
    ],
)
def test_notebook_valid_and_executes_cleanly(notebook_name: str):
    nb_path = NB_DIR / notebook_name
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    namespace: dict = {}
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 3
    for idx, cell in enumerate(code_cells):
        try:
            exec(compile(cell.source, f"{notebook_name}:cell_{idx}", "exec"), namespace)
        except Exception as exc:
            raise AssertionError(f"Execution failed in {notebook_name} cell {idx}: {exc}") from exc
