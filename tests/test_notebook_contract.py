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
BRANCH = "opencode-kaggle-submision-pipeline"
REPO_URL = "https://github.com/KarimNabil00/SemEval_Framing_in_Text.git"


def _notebook() -> nbformat.NotebookNode:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    return nb


def _text() -> str:
    return "\n".join(cell.source for cell in _notebook().cells)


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


def test_notebook_clones_the_exact_github_branch():
    text = _text()
    assert REPO_URL in text
    assert f'BRANCH = "{BRANCH}"' in text
    assert '"clone"' in text
    assert '"--branch"' in text
    assert '"--single-branch"' in text
    assert '"checkout"' in text
    assert '"rev-parse"' in text
    assert "SOURCE_COMMIT" in text
    assert "checkout_reused" in text
    # The mounted-snapshot path is gone; there is no silent fallback.
    for stale in (
        "SOURCE_SNAPSHOT",
        "stage_source",
        "discover_repo_dirs",
        "discover_repo_zips",
        "origin/main",
    ):
        assert stale not in text, stale


def test_notebook_has_explicit_selection_restart_and_status_contract():
    text = _text()
    for token in (
        "REPO_URL",
        "BRANCH",
        "CLONE_DIR",
        "DATA_ROOT_OVERRIDE",
        "PARTICIPANT_DIR_OVERRIDE",
        "RUN_DIR_OVERRIDE",
        "--resume",
        "--fit-final",
        "--from-tsv",
        "strict_metrics",
        "final_fit",
        "official_leaderboard_objective",
        'STATUS["source_checkout"] = "PASS"',
        '"UNVERIFIED"',
        "NOT RUN",
    ):
        assert token in text, token


def test_notebook_wires_the_real_cli_scripts():
    text = _text()
    for script in (
        "scripts/01_audit_data.py",
        "scripts/02_build_dataset.py",
        "scripts/04_predict.py",
        "scripts/06_make_submission.py",
        "scripts/08_nested_eval.py",
    ):
        assert script in text, script
    assert '"pip", "install"' in text


def test_notebook_discovers_attached_input_without_downloading():
    text = _text()
    assert 'INPUT_ROOT = Path("/kaggle/input")' in text
    assert "kio.discover_train_releases" in text
    assert "kio.discover_participant_releases" in text
    assert "kio.find_single" in text
    assert "kio.require_repo_root" in text
    assert '"--sources",' in text
    assert "sources_list = [\"train\"]" in text
    assert "download" not in text.lower() or "nothing is\ndownloaded" in text.lower()


def test_notebook_keeps_writes_under_kaggle_working():
    text = _text()
    assert 'CLONE_DIR = Path("/kaggle/working/SemEval_Framing_in_Text")' in text
    assert 'WORKDIR = Path("/kaggle/working/st1")' in text
    assert "export_root = Path(\"/kaggle/working/st1_export\")" in text


def test_notebook_has_no_local_paths_or_credentials():
    text = _text()
    for token in (
        "C:\\\\",
        "D:\\\\",
        "/Users/",
        "/home/",
        "kaggle.json",
        "KAGGLE_KEY",
        "KAGGLE_USERNAME",
        "ghp_",
        "github_pat_",
    ):
        assert token not in text, token


def test_notebook_readme_documents_the_github_branch():
    text = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
    assert BRANCH in text
    assert "clone" in text.lower()
    assert "mounted source snapshot" not in text.lower()
