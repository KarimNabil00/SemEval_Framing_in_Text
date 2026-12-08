from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from st1.constants import LABELS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "08_nested_eval.py"


def _cli():
    name = "st1_nested_eval_cli"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_parquet(path: Path, n_docs: int = 12, rows_per_doc: int = 3) -> Path:
    rows = []
    for document in range(n_docs):
        for paragraph in range(rows_per_doc):
            index = document * rows_per_doc + paragraph
            labels = [] if index % 9 == 8 else [LABELS[index % len(LABELS)]]
            text = f"document {document} paragraph {paragraph} marker {index}"
            start = paragraph * 100
            rows.append(
                {
                    "doc_id": f"doc_{document:02d}",
                    "para_idx": paragraph,
                    "start": start,
                    "end": start + 50,
                    "text": text,
                    "title": f"Title {document}",
                    "labels": labels,
                    "n_labels": len(labels),
                    "source": "train",
                    "split": "train",
                    "is_labeled": True,
                    "offset_ok": True,
                    "text_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest()[:16],
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def cli():
    return _cli()


def test_parser_requires_a_candidate(monkeypatch, cli):
    monkeypatch.setattr(sys, "argv", ["08_nested_eval.py"])
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2


def test_exp_and_candidate_are_mutually_exclusive(monkeypatch, cli):
    monkeypatch.setattr(
        sys,
        "argv",
        ["08_nested_eval.py", "--exp", "e2_xlmr_para", "--candidate", "e6_roberta_ctx"],
    )
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2


def test_dry_run_and_fit_final_are_mutually_exclusive(monkeypatch, cli):
    monkeypatch.setattr(
        sys,
        "argv",
        ["08_nested_eval.py", "--exp", "e2_xlmr_para", "--dry-run", "--fit-final"],
    )
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2


def test_resume_without_a_matching_run_returns_config_exit(monkeypatch, cli):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "08_nested_eval.py",
            "--exp",
            "e2_xlmr_para",
            "--resume",
            "--tag",
            "no-such-run-suffix",
        ],
    )
    assert cli.main() == cli.EXIT_CONFIG


def test_missing_dataset_returns_config_exit(monkeypatch, tmp_path, cli):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "08_nested_eval.py",
            "--exp",
            "e2_xlmr_para",
            "--data",
            str(tmp_path / "missing.parquet"),
        ],
    )
    assert cli.main() == cli.EXIT_CONFIG


def test_unknown_experiment_returns_config_exit(monkeypatch, tmp_path, cli):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "08_nested_eval.py",
            "--exp",
            "this_experiment_does_not_exist",
            "--data",
            str(tmp_path / "unused.parquet"),
        ],
    )
    assert cli.main() == cli.EXIT_CONFIG


def test_dry_run_creates_a_split_manifest_without_training(monkeypatch, tmp_path, cli):
    data = synthetic_parquet(tmp_path / "train.parquet")
    run_dir = tmp_path / "dry_run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "08_nested_eval.py",
            "--exp",
            "e2_xlmr_para",
            "--data",
            str(data),
            "--run",
            str(run_dir),
            "--outer-folds",
            "3",
            "--inner-folds",
            "2",
            "--dry-run",
        ],
    )
    assert cli.main() == cli.EXIT_OK

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "dry_run"
    assert manifest["outer_folds"] == 3
    assert manifest["inner_folds"] == 2
    assert manifest["candidates"] == ["e2_xlmr_para"]
    assert (run_dir / "split_manifest.parquet").exists()
    assert not (run_dir / "outer").exists()
    assert not (run_dir / "st1_meta.json").exists()


def test_strict_metric_failure_marks_manifest_failed(monkeypatch, tmp_path, cli):
    data = synthetic_parquet(tmp_path / "train.parquet")
    run_dir = tmp_path / "strict_run"

    def fake_run(*args, **kwargs):
        target = Path(kwargs["run_dir"])
        target.mkdir(parents=True, exist_ok=True)
        (target / "manifest.json").write_text(
            json.dumps({"status": "pending_strict_metrics"}), encoding="utf-8"
        )
        return SimpleNamespace(
            run_dir=target,
            outer_metrics={},
            outer_predictions_path=target / "predictions.parquet",
        )

    def fail(*args, **kwargs):
        raise RuntimeError("scorer exploded")

    monkeypatch.setattr(cli, "run_nested_cv", fake_run)
    monkeypatch.setattr(cli, "_strict_metric_check", fail)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "08_nested_eval.py",
            "--exp",
            "e2_xlmr_para",
            "--data",
            str(data),
            "--run",
            str(run_dir),
            "--strict-metrics",
        ],
    )
    assert cli.main() == cli.EXIT_RUNTIME
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed_strict_metrics"
    assert manifest["strict_validation"]["passed"] is False
    assert "scorer exploded" in manifest["strict_validation"]["error"]


def test_existing_run_requires_resume_or_force(monkeypatch, tmp_path, cli):
    data = synthetic_parquet(tmp_path / "train.parquet")
    run_dir = tmp_path / "occupied"
    run_dir.mkdir()
    (run_dir / "keep.txt").write_text("old run", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "08_nested_eval.py",
            "--exp",
            "e2_xlmr_para",
            "--data",
            str(data),
            "--run",
            str(run_dir),
            "--dry-run",
        ],
    )
    assert cli.main() == cli.EXIT_CONFIG
    assert (run_dir / "keep.txt").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "08_nested_eval.py",
            "--exp",
            "e2_xlmr_para",
            "--data",
            str(data),
            "--run",
            str(run_dir),
            "--force",
            "--dry-run",
            "--outer-folds",
            "3",
            "--inner-folds",
            "2",
        ],
    )
    assert cli.main() == cli.EXIT_OK
    assert (run_dir / "manifest.json").exists()
    backups = list(tmp_path.glob("occupied.bak-*"))
    assert len(backups) == 1
    assert (backups[0] / "keep.txt").exists()
