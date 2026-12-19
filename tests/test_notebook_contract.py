"""Structural contract for the Kaggle submission notebook.

The notebook is not executed in CI (it needs Kaggle mounts and GPUs), but its
format, section contract and wiring can be checked cheaply.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_st1_submission.ipynb"


def _notebook() -> nbformat.NotebookNode:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    return nb


def test_notebook_is_valid_nbformat():
    nb = _notebook()
    assert nb.nbformat == 4
    assert nb.cells


def test_notebook_has_the_eleven_required_sections():
    nb = _notebook()
    headings = []
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        match = re.match(r"## (\d+)\. ", cell.source)
        if match:
            headings.append(int(match.group(1)))
    assert headings == list(range(1, 12))


def test_every_code_cell_compiles():
    nb = _notebook()
    for index, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook-cell-{index}", "exec")


def test_notebook_uses_mounted_snapshot_discovery_not_a_clone():
    text = "\n".join(cell.source for cell in _notebook().cells)
    assert "git clone" not in text
    assert "REPO_URL" not in text
    assert "BRANCH =" not in text
    assert "kio.discover_repo_dirs" in text
    assert "kio.discover_repo_zips" in text
    assert "kio.stage_source" in text


def test_notebook_has_explicit_selection_restart_and_status_contract():
    text = "\n".join(cell.source for cell in _notebook().cells)
    for token in (
        "SOURCE_SNAPSHOT",
        "DATA_ROOT_OVERRIDE",
        "PARTICIPANT_DIR_OVERRIDE",
        "RUN_DIR_OVERRIDE",
        "--resume",
        "--fit-final",
        "--from-tsv",
        "strict_metrics",
        "final_fit",
        "official_leaderboard_objective",
        "Official leaderboard objective: UNVERIFIED",
        "frame_from_participant",
        "verify_artifact_hashes",
        "--no-deps",
        'STATUS["source_snapshot"] = "PASS"',
        '"UNVERIFIED"',
        "NOT RUN",
    ):
        assert token in text, token


def test_notebook_wires_the_real_cli_scripts():
    text = "\n".join(cell.source for cell in _notebook().cells)
    for script in (
        "scripts/01_audit_data.py",
        "scripts/02_build_dataset.py",
        "scripts/04_predict.py",
        "scripts/06_make_submission.py",
        "scripts/08_nested_eval.py",
    ):
        assert script in text, script
    assert '"pip", "install"' in text


def test_notebook_readme_documents_mounted_snapshot():
    text = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
    assert "source snapshot" in text
    assert "clones the implementation" not in text
