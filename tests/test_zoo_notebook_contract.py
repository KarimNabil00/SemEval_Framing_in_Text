"""Structural and security contract for the Model Zoo + ensemble notebook.

The notebook is not executed end-to-end in CI (it needs Kaggle secrets, mounts
and GPUs), but its format, section contract, CLI wiring, resume fingerprint
checks and credential-handling helpers can be checked cheaply without network
access or real credentials.
"""

from __future__ import annotations

import os
import re
import sys
import types
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "model_zoo_ensemble_experiment.ipynb"
BRANCH = "exp-ensemble-model-zoo"
REPO_URL = "https://github.com/KarimNabil00/SemEval_Framing_in_Text.git"


def _notebook() -> nbformat.NotebookNode:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    return nb


def _text() -> str:
    return "\n".join(cell.source for cell in _notebook().cells)


def _code_text() -> str:
    return "\n".join(
        cell.source for cell in _notebook().cells if cell.cell_type == "code"
    )


def test_notebook_is_valid_nbformat_and_has_no_stored_outputs():
    nb = _notebook()
    assert nb.nbformat == 4
    assert nb.cells
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert cell.outputs == []
            assert cell.execution_count is None


def test_notebook_has_the_fourteen_required_sections():
    nb = _notebook()
    headings: dict[int, str] = {}
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        match = re.match(r"## (\d+)\. (.+)", cell.source)
        if match:
            headings[int(match.group(1))] = match.group(2).strip()
    assert sorted(headings) == list(range(1, 15))
    headings_text = " ".join(headings.values()).lower()
    for required in (
        "overview",
        "environment",
        "authentication",
        "checkout",
        "discovery",
        "audit",
        "configuration",
        "resume fingerprint",
        "model zoo execution",
        "individual model evaluation",
        "alignment",
        "ensemble selection",
        "ensemble evaluation",
        "final report",
        "packaging",
        "export",
    ):
        assert required in headings_text, required


def test_every_code_cell_compiles():
    nb = _notebook()
    for index, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"model-zoo-notebook-cell-{index}", "exec")


def test_notebook_clones_the_exact_experiment_branch_without_fallback():
    text = _text()
    assert REPO_URL in text
    assert f'BRANCH = "{BRANCH}"' in text
    assert "EXPERIMENT_CONFIG = \"configs/experiment/model_zoo_ensemble.yaml\"" in text
    for token in (
        '"clone"',
        '"--branch"',
        '"--single-branch"',
        '"checkout"',
        '"merge"',
        '"--ff-only"',
        '"rev-parse"',
        "SOURCE_COMMIT",
        "REMOTE_COMMIT",
        "checkout_reused",
        "active_branch",
        "origin/{BRANCH}",
    ):
        assert token in text, token
    for stale in (
        "origin/main",
        "SOURCE_SNAPSHOT",
        "stage_source",
        "discover_repo_dirs",
        "discover_repo_zips",
        "git reset --hard",
        "git push --force",
    ):
        assert stale not in text, stale


def test_notebook_uses_kaggle_secrets_api_and_cleans_up_auth_helper():
    text = _text()
    code = _code_text()
    assert 'SECRET_NAME = "GITHUB_TOKEN"' in text
    assert "from kaggle_secrets import UserSecretsClient" in code
    assert "UserSecretsClient().get_secret(SECRET_NAME)" in code
    assert "GIT_ASKPASS" in code
    assert "GIT_ASKPASS_REQUIRE" in code
    assert "GIT_TERMINAL_PROMPT" in code
    assert "ST1_GITHUB_TOKEN" in code
    assert "credential.helper=" in code
    assert "shutil.rmtree(auth_dir, ignore_errors=True)" in code
    assert "finally:" in code
    assert 'env.pop("ST1_GITHUB_TOKEN", None)' in code
    assert "redact_secrets" in code
    assert "redact_command" in code
    assert "leftover_auth_dirs" in code
    # No credential is embedded in a URL, command line, notebook or artifact.
    assert "x-access-token@" not in text
    assert "https://x-access-token" not in text
    assert "REPO_URL +" not in text


def test_notebook_has_no_local_paths_or_credential_literals():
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
        "glpat-",
    ):
        assert token not in text, token


def test_notebook_writes_under_kaggle_working_only():
    text = _text()
    assert 'INPUT_ROOT = Path("/kaggle/input")' in text
    assert 'WORKDIR = Path("/kaggle/working/st1_zoo")' in text
    assert 'CLONE_DIR = Path("/kaggle/working/SemEval_Framing_in_Text")' in text
    assert 'EXPORT_ROOT = Path("/kaggle/working/st1_zoo_export")' in text
    assert 'RUNS_ROOT = WORKDIR / "runs"' in text
    assert 'AUDIT_ROOT = WORKDIR / "audit_runs"' in text
    assert "never modified" in text


def test_notebook_validates_fingerprints_before_resume():
    text = _text()
    for token in (
        "CURRENT_CONFIG_FINGERPRINT",
        "SOURCE_FINGERPRINT",
        "experiment_config.json",
        "state.json",
        "config_fingerprint",
        "source_fingerprint",
        "RUN_DIR_OVERRIDE",
        '"--resume"',
        "refusing to resume",
        "multiple run directories match",
        "different configuration fingerprint",
        "verify_run_manifest",
        '"--list-config"',
        '"--dry-run"',
        "assert dry_snapshot.get(\"config_fingerprint\") == CURRENT_CONFIG_FINGERPRINT",
    ):
        assert token in text, token


def test_notebook_wires_real_cli_scripts_and_options():
    text = _text()
    for script in (
        "scripts/01_audit_data.py",
        "scripts/02_build_dataset.py",
        "scripts/09_zoo_ensemble.py",
    ):
        assert script in text, script
    for token in (
        '"--experiment"',
        '"--data"',
        '"--runs-root"',
        '"--run"',
        '"--resume"',
        '"--dry-run"',
        '"--profile"',
        '"--seed-index"',
        '"--candidate"',
        "--list-config",
        '"pip", "install"',
        "CANDIDATES = [",
        '"e2_xlmr_para"',
        '"e3_xlmr_title"',
        '"e6_roberta_ctx"',
        '"e7_deberta_v3_base"',
        '"e8_roberta_large"',
        '"e9_electra_base"',
    ):
        assert token in text, token


def test_notebook_keeps_honest_scope_and_official_objective_unverified():
    text = _text()
    for token in (
        "UNVERIFIED",
        "official_leaderboard_objective",
        "outer-validation",
        "Honest scope",
        "Implemented",
        "synthetically tested",
        "Official evaluation",
        "no improvement",
        "statistical significance",
        'STATUS["official_leaderboard_objective"] = "UNVERIFIED"',
        "STATUS[\"artifact_packaging\"] = \"PASS\"",
    ):
        assert token in text, token
    assert "official leaderboard score" not in text.lower()


def _auth_cell_source() -> str:
    nb = _notebook()
    matches = [
        cell.source
        for cell in nb.cells
        if cell.cell_type == "code" and "def _load_github_token():" in cell.source
    ]
    assert len(matches) == 1
    return matches[0]


def _fake_secrets_module(behavior):
    calls: list[str] = []

    class FakeUserSecretsClient:
        def get_secret(self, name: str) -> str:
            calls.append(name)
            if isinstance(behavior, BaseException):
                raise behavior
            return behavior

    module = types.SimpleNamespace(UserSecretsClient=FakeUserSecretsClient)
    return module, calls


def _exec_auth_cell(monkeypatch, tmp_path: Path, behavior):
    module, calls = _fake_secrets_module(behavior)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", module)
    namespace: dict = {
        "__name__": "notebook_auth_cell_test",
        "Path": Path,
        "WORKDIR": tmp_path,
        "SECRET_NAME": "GITHUB_TOKEN",
        "STATUS": {},
    }
    exec(compile(_auth_cell_source(), "notebook-auth-cell", "exec"), namespace)
    return namespace, calls


def test_auth_cell_retrieves_secret_and_removes_temp_helper(monkeypatch, tmp_path):
    token = "test-only-token-value-1234567890"
    namespace, calls = _exec_auth_cell(monkeypatch, tmp_path, token)
    assert calls == ["GITHUB_TOKEN"]
    assert namespace["STATUS"]["github_secret"] == "PASS"

    with namespace["github_auth_env"]() as auth_env:
        assert calls == ["GITHUB_TOKEN", "GITHUB_TOKEN"]
        assert auth_env["ST1_GITHUB_TOKEN"] == token
        assert auth_env["GIT_ASKPASS"]
        assert auth_env["GIT_ASKPASS_REQUIRE"] == "force"
        assert auth_env["GIT_TERMINAL_PROMPT"] == "0"
        assert "ST1_GITHUB_TOKEN" not in os.environ
        askpass_path = Path(auth_env["GIT_ASKPASS"])
        assert askpass_path.is_file()
        assert tmp_path in askpass_path.parents
        askpass_text = askpass_path.read_text(encoding="utf-8")
        assert token not in askpass_text
        assert "ST1_GITHUB_TOKEN" in askpass_text
        assert "#!/bin/sh" in askpass_text
        helper_dir = askpass_path.parent

    assert not helper_dir.exists()
    assert not askpass_path.exists()
    assert "ST1_GITHUB_TOKEN" not in auth_env
    assert "ST1_GITHUB_TOKEN" not in os.environ
    assert list(tmp_path.glob("git-auth-*")) == []


def test_auth_cell_fails_clearly_when_secret_is_empty(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="empty"):
        _exec_auth_cell(monkeypatch, tmp_path, "   ")


def test_auth_cell_fails_clearly_when_secret_cannot_be_retrieved(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="Could not retrieve Kaggle Secret"):
        _exec_auth_cell(monkeypatch, tmp_path, RuntimeError("secret unavailable"))


def test_auth_cell_fails_clearly_when_kaggle_secrets_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    namespace: dict = {
        "__name__": "notebook_auth_cell_test",
        "Path": Path,
        "WORKDIR": tmp_path,
        "SECRET_NAME": "GITHUB_TOKEN",
        "STATUS": {},
    }
    source = _auth_cell_source()
    # Execute only the helper definition; the top-level availability probe fails closed.
    prefix = source.split("_available_token = _load_github_token()")[0]
    exec(compile(prefix, "notebook-auth-cell-prefix", "exec"), namespace)
    with pytest.raises(SystemExit, match="Kaggle Secrets API is unavailable"):
        namespace["_load_github_token"]()


def _cell_with(token: str) -> str:
    matches = [cell.source for cell in _notebook().cells if token in cell.source]
    assert len(matches) == 1, token
    return matches[0]


def test_notebook_verifies_baseline_ancestry_and_records_provenance():
    text = _text()
    checkout = _cell_with('"merge-base", "--is-ancestor", BASELINE_COMMIT, "HEAD"')
    for token in (
        'BASELINE_COMMIT = "a593959e351fb19eb0e18e268b1ce2e77a0cf5ae"',
        "BASELINE_IS_ANCESTOR",
        "BASELINE_ANCESTRY",
    ):
        assert token in checkout or token in text, token
    assert "git merge-base --is-ancestor" in checkout
    assert "is unavailable in the checkout" in checkout
    assert "is not an ancestor of HEAD" in checkout
    assert "returncode == 0" in checkout
    assert "returncode == 1" in checkout
    assert "refusing to run divergent history" in checkout
    provenance = _cell_with('"schema_version": "st1.zoo.notebook_provenance.v1"')
    for token in (
        '"baseline_commit": BASELINE_COMMIT',
        '"baseline_is_ancestor": BASELINE_IS_ANCESTOR',
        '"baseline_ancestry": BASELINE_ANCESTRY',
    ):
        assert token in provenance, token


def test_notebook_preflights_writable_paths_before_any_side_effect():
    setup = _cell_with("INPUT_ROOT = Path")
    assert "def _preflight_writable_output" in setup
    assert "must stay inside /kaggle/working" in setup
    assert "must not point into /kaggle/input" in setup
    for token in (
        'label="CLONE_DIR"',
        'label="WORKDIR"',
        'label="EXPORT_ROOT"',
        'label="RUNS_ROOT"',
        'label="AUDIT_ROOT"',
        'label="NOTEBOOK_DIR"',
        'label="CHECK_DIR"',
        'label="DATA_PROCESSED"',
        'label="RUN_DIR_OVERRIDE"',
    ):
        assert token in setup, token
    assert setup.index('_preflight_writable_output(CLONE_DIR') < setup.index(
        "directory.mkdir"
    )


def test_notebook_validates_and_resolves_writable_output_paths():
    code = _code_text()
    assert "from st1.zoo.paths import ensure_writable_output" in code
    for token in (
        'ensure_writable_output(CLONE_DIR, label="checkout directory")',
        'ensure_writable_output(WORKDIR, label="WORKDIR")',
        'ensure_writable_output(EXPORT_ROOT, label="EXPORT_ROOT")',
        'ensure_writable_output(RUNS_ROOT, label="RUNS_ROOT")',
        'ensure_writable_output(AUDIT_ROOT, label="AUDIT_ROOT")',
        'ensure_writable_output(NOTEBOOK_DIR, label="NOTEBOOK_DIR")',
        'ensure_writable_output(CHECK_DIR, label="CHECK_DIR")',
        'ensure_writable_output(DATA_PROCESSED, label="DATA_PROCESSED")',
        'label="RUN_DIR_OVERRIDE"',
        'label="audit run directory"',
        'label="new run directory"',
        'label="resumable run directory"',
    ):
        assert token in code, token
    # Read-only mounted input overrides are never passed through the writable
    # output validator.
    assert "ensure_writable_output(DATA_ROOT_OVERRIDE" not in code
    assert "ensure_writable_output(INPUT_ROOT" not in code


def test_notebook_inspects_data_audit_fail_closed_and_keeps_cluster_audit_separate():
    code = _code_text()
    audit_cell = _cell_with("inspect_data_audit(read_json(data_audit_path))")
    for token in (
        "STATUS_WITH_DOCUMENTED_OFFSET_DEFECTS",
        'assert data_audit_result["status"] == STATUS_WITH_DOCUMENTED_OFFSET_DEFECTS',
        'CHECK_DIR / "data_audit_check.json"',
        "documented_offset_defects",
        "document_cluster_audit",
        "data_audit_result[\"documented_offset_defects\"]",
    ):
        assert token in audit_cell, token
    assert 'STATUS["dataset_build"] = "PASS"' in code
    assert 'STATUS["data_audit"]' not in code
    assert 'STATUS["dataset_build"] = "PASS_WITH_DOCUMENTED_OFFSET_DEFECTS"' not in code
    assert 'audit_payload = read_json(audit_run_dir / "cluster_audit.json")' in code


def test_notebook_ruff_cleanup_tokens_are_present():
    nb = _notebook()
    code_cells = [cell.source for cell in nb.cells if cell.cell_type == "code"]
    shutil_cells = [source for source in code_cells if "import shutil" in source]
    assert len(shutil_cells) == 1
    assert "import shutil" not in _cell_with("def run(command")
    run_cell = _cell_with("def run(command")
    assert "capture_output=True" in run_cell
    assert "stdout=subprocess.PIPE" not in run_cell
    assert "stderr=subprocess.PIPE" not in run_cell
    zip_cell = _cell_with("for row_id, labels in zip(")
    assert "strict=True" in zip_cell


def test_notebook_and_docs_document_calibration_limits_and_pre_run_expectations():
    text = _text()
    for token in (
        "Inner-OOF thresholds and weight search",
        "fallback_threshold",
        "fallback_low_support",
        "fallback_undefined",
        "References-only checkpoints and reproducibility limits",
        "120 fits",
        "Expected run count",
        "low_memory_gpu",
        "T4 16 GB",
        "smoke-test procedure",
        "Resume expectations",
        "packaging_status",
        "zip_sha256",
    ):
        assert token in text, token
    docs = (ROOT / "docs" / "zoo_ensemble_experiment.md").read_text(encoding="utf-8")
    for token in (
        "Inner-OOF threshold calibration",
        "fallback_threshold = 0.5",
        "fallback_low_support",
        "fallback_undefined",
        "120 fits",
        "references_only",
        "low_memory_gpu",
        "Pre-run expectations",
        "RuntimeCompatibilityError",
        "PASS_WITH_DOCUMENTED_OFFSET_DEFECTS",
        "immutable_hf_commit",
        "google.protobuf",
        "unlisted extra files",
    ):
        assert token in docs, token
