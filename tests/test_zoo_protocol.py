"""Synthetic end-to-end tests for the leakage-safe Model Zoo + ensemble protocol.

These tests never download pretrained weights or use competition data. A
deterministic fake trainer exercises orchestration, freezing order, failure
capture, artifact persistence, resume validation and the inner-only leakage
guarantee.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import st1.zoo.protocol as protocol_module
from st1.constants import LABELS
from st1.data.build import label_matrix
from st1.ensemble.alignment import validate_prediction_frame_for_ensemble
from st1.ensemble.selection import verify_frozen_decision
from st1.eval.calibration import load_threshold_artifact
from st1.eval.reporting import evaluate_predictions
from st1.train.artifacts import (
    ArtifactMismatchError,
    load_json,
    verify_artifact_hashes,
)
from st1.train.nested import InnerTrainingOutput, ModelHandle
from st1.zoo.artifacts import (
    RuntimeCompatibilityError,
    create_unique_run_dir,
    verify_run_manifest,
)
from st1.zoo.config import load_experiment_config
from st1.zoo.protocol import ZooProtocolError, run_zoo_ensemble


def synthetic_frame(
    n_docs: int = 12,
    rows_per_doc: int = 3,
    *,
    labels_override: dict[int, list[str]] | None = None,
) -> pd.DataFrame:
    import hashlib

    rows = []
    for document in range(n_docs):
        for paragraph in range(rows_per_doc):
            index = document * rows_per_doc + paragraph
            labels: list[str] = [] if index % 9 == 8 else [LABELS[index % len(LABELS)]]
            if index % 4 == 0:
                labels.append(LABELS[(index + 5) % len(LABELS)])
            if labels_override and index in labels_override:
                labels = list(labels_override[index])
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
    return pd.DataFrame(rows)


def _write_candidate_config(path: Path, model_id: str) -> Path:
    path.write_text(
        "\n".join(
            [
                "model:",
                "  type: encoder",
                f"  name: {model_id}",
                "context:",
                "  mode: paragraph",
                "  window: 1",
                "data:",
                "  max_length: 32",
                "train:",
                "  epochs: 4",
                "  min_epochs: 2",
                "  batch_size: 2",
                "  grad_accum: 1",
                "  lr: 2.0e-5",
                "  head_lr: 1.0e-3",
                "  early_stopping_patience: 2",
                "  fp16: false",
                "  mixed_precision: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _write_experiment_config(
    tmp_path: Path,
    *,
    name: str = "zoo_synth",
    candidate_ids: tuple[str, ...] = ("fake_a", "fake_b", "fake_c"),
    split_stratify: bool = True,
) -> Path:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    candidate_entries = []
    for candidate_id in candidate_ids:
        candidate_file = _write_candidate_config(
            cfg_dir / f"{candidate_id}.yaml", f"fake/{candidate_id}"
        )
        candidate_entries.append(
            f"  - id: {candidate_id}\n    config: {candidate_file.as_posix()}"
        )
    body = f"""
experiment: {name}
seed: 42
nested:
  outer_folds: 3
  inner_folds: 2
  seeds: [42]
  cluster_documents: true
  require_audit_pass: true
  allow_audit_violations: false
  split_stratify: {str(split_stratify).lower()}
  outer_n_restarts: 3
  inner_n_restarts: 3
  audit_max_hash_document_frequency: 2
  audit_max_cluster_size: 10
  calibration:
    grid: [0.05, 0.2, 0.5]
    min_positives: 2
    fallback_threshold: 0.5
    objective: micro_f1
    max_passes: 2
  fixed_epoch:
    aggregation: median
    minimum: 1
  bootstrap:
    n_resamples: 100
    confidence: 0.95
    unit: cluster
    seed: 42
candidates:
{chr(10).join(candidate_entries)}
resources:
  profiles:
    cpu:
      when:
        cuda: false
      candidate_overrides: {{}}
ensemble:
  selection_metric: micro_f1
  tiebreak: [macro_f1, fewer_models, id]
  min_models: 2
  max_models: 3
  include_all_pairs: true
  include_all_triples: true
  allow_larger_subsets: false
  max_subset_size: 3
  max_combinations: 32
  weight_search:
    enabled: true
    step: 0.5
    max_candidates_per_subset: 16
    normalize: true
    min_weight: 0.0
    max_weight: 1.0
    sum_tolerance: 1.0e-6
  thresholds:
    grid: [0.05, 0.2, 0.5]
    min_positives: 2
    fallback_threshold: 0.5
    objective: micro_f1
    passes: 1
artifacts:
  save_checkpoints: false
  checkpoint_policy: references_only
  write_markdown_report: true
  package_zip: true
"""
    path = cfg_dir / f"{name}.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def _experiment(tmp_path: Path, *, split_stratify: bool = True, name: str = "zoo_synth"):
    path = _write_experiment_config(tmp_path, name=name, split_stratify=split_stratify)
    # Synthetic models are not canonical HF repositories and have no pinned
    # commit hashes; opt out of model/revision/package preflight for fixtures.
    return load_experiment_config(
        path, runtime={"cuda": False}, validate_models=False
    )


def _noise(row_id: str, candidate: str, label_index: int) -> float:
    return (zlib.crc32(f"{candidate}:{row_id}:{label_index}".encode()) % 1000) / 999.0


class FakeTrainer:
    """Deterministic offline trainer; records calls and never downloads."""

    def __init__(self) -> None:
        self.train_inner_calls = 0
        self.fit_fixed_calls = 0
        self.inner_candidate_calls: list[str] = []
        self.fixed_candidate_calls: list[str] = []

    def is_epoch_based(self, candidate) -> bool:
        return True

    def _priors(self, df: pd.DataFrame) -> np.ndarray:
        priors = label_matrix(df).to_numpy(dtype=float).mean(axis=0)
        return np.clip(priors, 0.01, 0.99)

    def _predict(
        self, df: pd.DataFrame, priors: np.ndarray, candidate_name: str, amplitude: float = 0.2
    ) -> np.ndarray:
        noise = np.asarray(
            [
                [_noise(str(row_id), candidate_name, index) for index in range(len(LABELS))]
                for row_id in df["row_id"].tolist()
            ],
            dtype=float,
        )
        return np.clip(priors[None, :] + amplitude * (noise - 0.5), 0.001, 0.999)

    def train_inner(self, candidate, train_df, val_df, output_dir):
        self.train_inner_calls += 1
        self.inner_candidate_calls.append(candidate.name)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return InnerTrainingOutput(
            probabilities=self._predict(
                val_df, self._priors(train_df), candidate.name
            ),
            best_epoch=2,
            history=({"epoch": 1, "val_ap": None},),
            ap_metric=None,
        )

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        self.fit_fixed_calls += 1
        self.fixed_candidate_calls.append(candidate.name)
        model_dir = Path(output_dir) / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        np.save(model_dir / "priors.npy", self._priors(train_df))
        (model_dir / "candidate.txt").write_text(candidate.name, encoding="utf-8")
        (Path(output_dir) / "fit_history.json").write_text(
            json.dumps(
                {"epochs": int(epochs), "history": [{"epoch": e} for e in range(1, int(epochs) + 1)]},
                indent=2,
            ),
            encoding="utf-8",
        )
        return ModelHandle(path=model_dir, kind="fake", candidate=candidate)

    def predict_proba(self, handle: ModelHandle, df: pd.DataFrame) -> np.ndarray:
        priors = np.load(handle.path / "priors.npy")
        candidate_name = (handle.path / "candidate.txt").read_text(encoding="utf-8")
        return self._predict(df, priors, candidate_name)


class OrderCheckingTrainer(FakeTrainer):
    """Asserts that inner training precedes freeze and outer fits follow it."""

    @staticmethod
    def _fold_dir(output_dir: Path) -> Path:
        for parent in Path(output_dir).parents:
            if parent.parent.name == "outer":
                return parent
        raise AssertionError(f"could not locate outer fold directory from {output_dir}")

    def train_inner(self, candidate, train_df, val_df, output_dir):
        fold_dir = self._fold_dir(Path(output_dir))
        assert not (fold_dir / "decision.json").exists(), (
            "ensemble decision must not exist while inner folds are still training"
        )
        return super().train_inner(candidate, train_df, val_df, output_dir)

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        fold_dir = self._fold_dir(Path(output_dir))
        decision_path = fold_dir / "decision.json"
        assert decision_path.is_file(), "outer fitting started before decision freeze"
        decision = load_json(decision_path)
        assert decision.get("frozen") is True
        verify_frozen_decision(decision)
        assert (fold_dir / "ensemble" / "ensemble_outer.parquet").exists() is False
        return super().fit_fixed(candidate, train_df, epochs, output_dir)


class GoldCheckingTrainer(FakeTrainer):
    """Outer prediction must never receive gold-derived columns."""

    def predict_proba(self, handle, df):
        forbidden = {"labels", "n_labels", "is_labeled"}
        leaked = forbidden & set(df.columns)
        assert not leaked, f"gold columns reached outer predictor: {sorted(leaked)}"
        return super().predict_proba(handle, df)


class FailingInnerTrainer(FakeTrainer):
    def __init__(self, failing_candidate: str) -> None:
        super().__init__()
        self.failing_candidate = failing_candidate

    def train_inner(self, candidate, train_df, val_df, output_dir):
        if candidate.name == self.failing_candidate:
            self.train_inner_calls += 1
            raise RuntimeError(f"simulated tokenizer load failure for {candidate.name}")
        return super().train_inner(candidate, train_df, val_df, output_dir)


class FailingSelectedOuterTrainer(FakeTrainer):
    """Fails on the first selected model's outer fit inside the target outer fold."""

    def __init__(self, failing_fold_name: str = "outer_00") -> None:
        super().__init__()
        self.failing_fold_name = failing_fold_name

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        fold_dir = self._fold_dir(output_dir)
        if fold_dir.name == self.failing_fold_name:
            decision = load_json(fold_dir / "decision.json")
            if candidate.name == decision["models"][0]:
                self.fit_fixed_calls += 1
                raise RuntimeError(
                    f"simulated outer fit failure for selected model in {self.failing_fold_name}"
                )
        return super().fit_fixed(candidate, train_df, epochs, output_dir)

    @staticmethod
    def _fold_dir(output_dir: Path) -> Path:
        for parent in Path(output_dir).parents:
            if parent.parent.name == "outer":
                return parent
        raise AssertionError("fold dir not found")


def _run(tmp_path: Path, *, name: str = "run", trainer=None, experiment=None, resume: bool = False, frame=None):
    frame = synthetic_frame() if frame is None else frame
    experiment = _experiment(tmp_path, split_stratify=True) if experiment is None else experiment
    trainer = trainer or FakeTrainer()
    result = run_zoo_ensemble(
        frame,
        experiment,
        run_dir=tmp_path / name,
        trainer=trainer,
        resume=resume,
        data_path="synthetic-test",
    )
    return result, trainer, experiment


def test_synthetic_end_to_end_produces_all_required_artifacts(tmp_path):
    result, trainer, experiment = _run(tmp_path, trainer=OrderCheckingTrainer())
    run_dir = result.run_dir
    assert trainer.train_inner_calls == 3 * 3 * 2
    assert trainer.fit_fixed_calls == 3 * 3
    summary = load_json(run_dir / "run_summary.json")
    assert summary["status"] == "complete"
    assert summary["config_fingerprint"] == experiment.config_fingerprint
    assert summary["protocol"]["outer_labels_used_for_selection"] is False
    assert summary["protocol"]["official_leaderboard_objective"] == "UNVERIFIED"
    assert summary["candidates_trained_all_folds"] == [
        "fake_a",
        "fake_b",
        "fake_c",
    ]
    assert summary["candidates_failed"] == []
    assert summary["headline_metrics"]["n_examples"] == len(synthetic_frame())
    state = load_json(run_dir / "state.json")
    assert state["status"] == "complete"
    assert state["completed_outer"] == ["outer_00", "outer_01", "outer_02"]

    required_root = [
        "experiment_config.json",
        "environment.json",
        "model_results.csv",
        "per_label_metrics.csv",
        "ensemble_results.csv",
        "fold_metrics.json",
        "run_summary.json",
        "ensemble_weights.json",
        "ensemble_thresholds.json",
        "ensemble_oof.parquet",
        "model_histories.json",
        "report.md",
        "manifest.json",
        "checksums.sha256",
        "artifacts.zip",
        "packaging.json",
        "split_manifest.parquet",
        "cluster_audit.json",
        "dataset_manifest.json",
        "state.json",
    ]
    for relative in required_root:
        assert (run_dir / relative).is_file(), relative
    environment = load_json(run_dir / "environment.json")
    assert environment["git_sha"]
    assert environment["config_fingerprint"] == experiment.config_fingerprint
    assert environment["label_order"] == list(LABELS)
    environment_text = json.dumps(environment).lower()
    for secret_marker in ("ghp_", "github_pat_", "github_token", "authorization"):
        assert secret_marker not in environment_text

    for outer_index in range(3):
        fold_dir = run_dir / "outer" / f"outer_{outer_index:02d}"
        decision = load_json(fold_dir / "decision.json")
        verify_frozen_decision(decision)
        assert decision["outer_fold"] == outer_index
        assert decision["calibrated_on"] == "inner_oof"
        assert decision["threshold_artifact"]["calibrated_on"] == "inner_oof"
        assert decision["models"] == sorted(decision["models"])
        assert len(decision["models"]) in (2, 3)
        assert abs(sum(decision["weights"].values()) - 1.0) < 1e-6
        assert len(decision["thresholds"]) == len(LABELS)
        wrapped = load_json(fold_dir / "ensemble" / "ensemble_thresholds.json")
        assert wrapped["threshold_artifact"]["calibrated_on"] == "inner_oof"
        weights_file = load_json(fold_dir / "ensemble" / "ensemble_weights.json")
        assert weights_file["decision_hash"] == decision["decision_hash"]
        assert weights_file["frozen_before_outer_predictions"] is True

        ensemble_frame = pd.read_parquet(fold_dir / "ensemble" / "ensemble_outer.parquet")
        validate_prediction_frame_for_ensemble(
            ensemble_frame, labels=LABELS, require_label_order_column=True
        )
        assert "labels" not in ensemble_frame.columns
        assert (ensemble_frame["stage"] == "outer_ensemble_prediction").all()
        assert ensemble_frame["row_id"].is_unique
        assert (fold_dir / "validation_truth.parquet").is_file()
        assert (fold_dir / "inner_truth.parquet").is_file()
        assert (fold_dir / "fold_meta.json").is_file()
        assert (fold_dir / "fold_metrics.json").is_file()
        assert (fold_dir / "per_label_metrics.csv").is_file()
        assert (fold_dir / "ensemble" / "diagnostics.json").is_file()

        for candidate in ("fake_a", "fake_b", "fake_c"):
            cdir = fold_dir / "candidates" / candidate
            for relative in (
                "candidate_config.json",
                "inner_oof.parquet",
                "inner_gold.parquet",
                "thresholds.json",
                "inner_history.json",
                "inner_folds.json",
                "inner_metrics.json",
                "model_reference.json",
                "outer_prediction.parquet",
                "outer_metrics.json",
                "outer_fit/fit_history.json",
            ):
                assert (cdir / relative).is_file(), f"{cdir}/{relative}"
            artifact = load_threshold_artifact(cdir / "thresholds.json")
            assert artifact.calibrated_on == "inner_oof"
            assert artifact.labels == tuple(LABELS)
            inner_frame = pd.read_parquet(cdir / "inner_oof.parquet")
            validate_prediction_frame_for_ensemble(inner_frame, labels=LABELS)
            assert "labels" not in inner_frame.columns
            outer_frame = pd.read_parquet(cdir / "outer_prediction.parquet")
            validate_prediction_frame_for_ensemble(outer_frame, labels=LABELS)
            assert "labels" not in outer_frame.columns

    ensemble_oof = pd.read_parquet(run_dir / "ensemble_oof.parquet")
    validate_prediction_frame_for_ensemble(ensemble_oof, labels=LABELS)
    assert len(ensemble_oof) == len(synthetic_frame())
    assert ensemble_oof["row_id"].is_unique
    from st1.data.identity import add_row_identity

    frame = synthetic_frame().copy()
    frame["doc_id"] = frame["doc_id"].astype(str)

    canonical = add_row_identity(frame)
    assert ensemble_oof["row_id"].tolist() == canonical["row_id"].tolist()
    gold_lookup = dict(zip(canonical["row_id"], canonical["labels"], strict=True))
    gold = [gold_lookup[row_id] for row_id in ensemble_oof["row_id"].astype(str)]
    encoded = [list(row) for row in ensemble_oof["predicted_labels"]]
    recomputed = evaluate_predictions(gold, encoded)
    fold_metrics = load_json(run_dir / "fold_metrics.json")
    overall = fold_metrics["overall"]["ensemble"]
    assert overall["micro_f1"] == pytest.approx(recomputed.micro_f1)
    assert overall["macro_f1"] == pytest.approx(recomputed.macro_f1)
    assert overall["n_examples"] == len(canonical)
    assert overall["threshold_calibrated_on"] == "inner_oof_per_fold"

    ensemble_csv = pd.read_csv(run_dir / "ensemble_results.csv")
    assert set(ensemble_csv["scope"]) == {"outer_fold", "aggregate"}
    assert len(ensemble_csv.loc[ensemble_csv["scope"] == "outer_fold"]) == 3
    model_csv = pd.read_csv(run_dir / "model_results.csv")
    aggregate_models = model_csv.loc[model_csv["scope"] == "aggregate"]
    assert set(aggregate_models["candidate"]) == {"fake_a", "fake_b", "fake_c"}
    assert (aggregate_models["status"] == "trained").all()
    per_label = pd.read_csv(run_dir / "per_label_metrics.csv")
    assert {"stage", "outer_fold", "entity", "label", "f1"} <= set(per_label.columns)
    assert {"inner_oof_model", "outer_model", "outer_ensemble", "outer_model_aggregate", "outer_ensemble_aggregate"} <= set(per_label["stage"])

    # Recompute one candidate's aggregate outer metric from its persisted predictions.
    candidate_oof = pd.read_parquet(run_dir / "outer_predictions" / "fake_a_outer.parquet")
    candidate_gold = [gold_lookup[row_id] for row_id in candidate_oof["row_id"].astype(str)]
    candidate_report = evaluate_predictions(
        candidate_gold, [list(row) for row in candidate_oof["predicted_labels"]]
    )
    row = aggregate_models.loc[aggregate_models["candidate"] == "fake_a"].iloc[0]
    assert float(row["outer_micro_f1"]) == pytest.approx(candidate_report.micro_f1)
    assert float(row["outer_macro_f1"]) == pytest.approx(candidate_report.macro_f1)

    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "Implemented" in report
    assert "synthetically tested" in report
    assert "Official evaluation" in report and "NOT RUN" in report
    assert "UNVERIFIED" in report

    manifest = verify_run_manifest(run_dir)
    verify_artifact_hashes(manifest, run_dir)
    assert manifest["status"] == "complete"
    assert manifest["config_fingerprint"] == experiment.config_fingerprint
    checksum_lines = [
        line.split(None, 1)
        for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert checksum_lines
    import hashlib
    import zipfile

    packaging = load_json(run_dir / "packaging.json")
    with zipfile.ZipFile(run_dir / "artifacts.zip") as archive:
        names = set(archive.namelist())
        assert "manifest.json" in names
        assert "checksums.sha256" in names
        assert "run_summary.json" in names
        assert "outer/outer_00/decision.json" in names
    digest = hashlib.sha256((run_dir / "artifacts.zip").read_bytes()).hexdigest()
    assert packaging["zip_sha256"] == digest
    assert packaging["status"] == "PACKAGED"
    assert summary["packaging_status"] == "PACKAGED"
    assert summary["packaging"]["zip_sha256"] == digest
    assert state["packaging_status"] == "PACKAGED"
    assert state["artifacts_zip_sha256"] == digest
    assert manifest["packaging_status"] == "PACKAGED"
    assert manifest["packaging"]["zip_sha256"] == digest
    manifest_paths = {entry["path"] for entry in manifest["artifacts"]}
    assert {"artifacts.zip", "packaging.json", "run_summary.json", "state.json"} <= manifest_paths
    checksum_paths = {line.split(None, 1)[1] for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines() if line.strip()}
    assert {"manifest.json", "artifacts.zip", "packaging.json", "run_summary.json", "state.json"} <= checksum_paths

    # The archive contains a coherent pre-packaging snapshot whose manifest
    # and checksums agree with the archived bytes (the archive hash itself is
    # deliberately external).
    with zipfile.ZipFile(run_dir / "artifacts.zip") as archive:
        archived_manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        archived_checksums = {}
        for line in archive.read("checksums.sha256").decode("utf-8").splitlines():
            if line.strip():
                checksum, relative = line.split(None, 1)
                archived_checksums[relative] = checksum
        assert archived_manifest["packaging_status"] == "pending"
        assert "artifacts.zip" not in archived_manifest["artifacts"][0]["path"]
        archived_listed = {entry["path"] for entry in archived_manifest["artifacts"]}
        assert set(archived_checksums) == archived_listed | {"manifest.json"}
        for relative, checksum in archived_checksums.items():
            assert hashlib.sha256(archive.read(relative)).hexdigest() == checksum

    unexpected = run_dir / "unlisted_extra.txt"
    unexpected.write_text("not in manifest\n", encoding="utf-8")
    with pytest.raises(ArtifactMismatchError, match="unexpected file is not listed"):
        verify_run_manifest(run_dir)
    unexpected.unlink()
    verify_run_manifest(run_dir)


def test_protocol_cannot_succeed_when_final_packaging_verification_fails(
    tmp_path, monkeypatch
):
    def fail_final_packaging(run_dir, manifest):
        raise ArtifactMismatchError("injected final packaging defect")

    monkeypatch.setattr(protocol_module, "verify_final_packaging", fail_final_packaging)
    with pytest.raises(
        ArtifactMismatchError,
        match="final packaging verification failed.*injected final packaging defect",
    ):
        _run(tmp_path, name="final_verify_failure")

    run_dir = tmp_path / "final_verify_failure"
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "checksums.sha256").is_file()
    assert (run_dir / "packaging.json").is_file()
    assert (run_dir / "artifacts.zip").is_file()


def test_resume_reuses_validated_folds_and_rejects_config_changes(tmp_path):
    first_result, first_trainer, experiment = _run(tmp_path, name="resumable")
    run_dir = first_result.run_dir
    first_decisions = {
        index: load_json(run_dir / "outer" / f"outer_{index:02d}" / "decision.json")[
            "decision_hash"
        ]
        for index in range(3)
    }
    summary_before = load_json(run_dir / "run_summary.json")

    resume_trainer = FakeTrainer()
    resumed = run_zoo_ensemble(
        synthetic_frame(),
        experiment,
        run_dir=run_dir,
        trainer=resume_trainer,
        resume=True,
        data_path="synthetic-test",
    )
    assert resume_trainer.train_inner_calls == 0
    assert resume_trainer.fit_fixed_calls == 0
    assert resumed.summary["status"] == "complete"
    summary_after = load_json(run_dir / "run_summary.json")
    assert summary_after["fold_ensemble_metrics"] == summary_before["fold_ensemble_metrics"]
    verify_run_manifest(run_dir)
    for index in range(3):
        assert (
            load_json(run_dir / "outer" / f"outer_{index:02d}" / "decision.json")[
                "decision_hash"
            ]
            == first_decisions[index]
        )

    # Resume without the flag on an existing run must fail closed.
    with pytest.raises(ArtifactMismatchError):
        run_zoo_ensemble(
            synthetic_frame(),
            experiment,
            run_dir=run_dir,
            trainer=FakeTrainer(),
            resume=False,
        )

    # Tampering with a fold artifact invalidates only that fold.
    target = run_dir / "outer" / "outer_01" / "decision.json"
    payload = load_json(target)
    payload["models"] = list(reversed(payload["models"]))
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    repair_trainer = FakeTrainer()
    repaired = run_zoo_ensemble(
        synthetic_frame(),
        experiment,
        run_dir=run_dir,
        trainer=repair_trainer,
        resume=True,
        data_path="synthetic-test",
    )
    assert repair_trainer.train_inner_calls == 3 * 2
    assert repair_trainer.fit_fixed_calls == 3
    assert repaired.summary["status"] == "complete"
    verify_run_manifest(run_dir)
    # Untampered folds kept their original decisions.
    for index in (0, 2):
        assert (
            load_json(run_dir / "outer" / f"outer_{index:02d}" / "decision.json")[
                "decision_hash"
            ]
            == first_decisions[index]
        )

    # Changing the configuration fingerprint must block resume.
    changed_dir = tmp_path / "changed_config"
    changed_dir.mkdir()
    changed_path = _write_experiment_config(changed_dir, name="zoo_synth")
    text = changed_path.read_text(encoding="utf-8").replace("max_combinations: 32", "max_combinations: 64")
    changed_path.write_text(text, encoding="utf-8")
    changed_experiment = load_experiment_config(
        changed_path, runtime={"cuda": False}, validate_models=False
    )
    assert changed_experiment.config_fingerprint != experiment.config_fingerprint
    with pytest.raises(ArtifactMismatchError):
        run_zoo_ensemble(
            synthetic_frame(),
            changed_experiment,
            run_dir=run_dir,
            trainer=FakeTrainer(),
            resume=True,
        )


def test_outer_validation_labels_cannot_change_inner_selection_decisions(tmp_path):
    experiment = _experiment(tmp_path, split_stratify=False)
    run_a = tmp_path / "run_a"
    result_a = run_zoo_ensemble(
        synthetic_frame(),
        experiment,
        run_dir=run_a,
        trainer=FakeTrainer(),
        data_path="synthetic-test",
    )
    splits = pd.read_parquet(run_a / "split_manifest.parquet")
    outer_val = splits.loc[
        (splits["outer_fold"] == 0) & (splits["outer_role"] == "outer_val")
    ]
    from st1.data.identity import add_row_identity

    canonical = add_row_identity(synthetic_frame())
    index_lookup = {
        row_id: int(index)
        for index, row_id in enumerate(canonical["row_id"].astype(str).tolist())
    }
    override = {}
    for position, row_id in enumerate(outer_val["row_id"].astype(str).tolist()):
        index = index_lookup[row_id]
        if position % 2 == 0:
            override[index] = [LABELS[(index + 3) % len(LABELS)]]
        else:
            override[index] = []
    changed_frame = synthetic_frame(labels_override=override)
    assert changed_frame["labels"].tolist() != synthetic_frame()["labels"].tolist()

    run_b = tmp_path / "run_b"
    result_b = run_zoo_ensemble(
        changed_frame,
        experiment,
        run_dir=run_b,
        trainer=FakeTrainer(),
        data_path="synthetic-test",
    )
    decision_a = load_json(run_a / "outer" / "outer_00" / "decision.json")
    decision_b = load_json(run_b / "outer" / "outer_00" / "decision.json")
    assert decision_a["decision_hash"] == decision_b["decision_hash"]
    assert decision_a == decision_b
    for candidate in ("fake_a", "fake_b", "fake_c"):
        frame_a = pd.read_parquet(
            run_a / "outer" / "outer_00" / "candidates" / candidate / "inner_oof.parquet"
        )
        frame_b = pd.read_parquet(
            run_b / "outer" / "outer_00" / "candidates" / candidate / "inner_oof.parquet"
        )
        for label in LABELS:
            assert np.allclose(frame_a[f"prob_{label}"], frame_b[f"prob_{label}"])
    ens_a = pd.read_parquet(run_a / "outer" / "outer_00" / "ensemble" / "ensemble_outer.parquet")
    ens_b = pd.read_parquet(run_b / "outer" / "outer_00" / "ensemble" / "ensemble_outer.parquet")
    for label in LABELS:
        assert np.allclose(ens_a[f"prob_{label}"], ens_b[f"prob_{label}"])
    # Outer gold did change, so outer-fold metrics need not agree.
    metrics_a = load_json(run_a / "outer" / "outer_00" / "fold_metrics.json")
    metrics_b = load_json(run_b / "outer" / "outer_00" / "fold_metrics.json")
    assert metrics_a["decision"]["decision_hash"] == metrics_b["decision"]["decision_hash"]
    assert result_a.summary["protocol"]["outer_labels_used_for_selection"] is False
    assert result_b.summary["protocol"]["outer_labels_used_for_selection"] is False


def test_failed_candidate_is_recorded_and_never_reported_as_trained(tmp_path):
    trainer = FailingInnerTrainer("fake_b")
    result, trainer, _ = _run(tmp_path, name="candidate_fail", trainer=trainer)
    run_dir = result.run_dir
    summary = load_json(run_dir / "run_summary.json")
    assert summary["status"] == "complete_with_candidate_failures"
    assert summary["candidates_failed"] == ["fake_b"]
    assert summary["candidates_trained_all_folds"] == ["fake_a", "fake_c"]
    assert summary["candidates_failed_any_fold"] == ["fake_b"]
    assert len(summary["candidate_failures"]) == 3
    for failure in summary["candidate_failures"]:
        assert failure["candidate"] == "fake_b"
        assert failure["stage"] == "inner_training"
        assert failure["error_type"] == "RuntimeError"
        assert "simulated tokenizer load failure" in failure["error"]
    model_csv = pd.read_csv(run_dir / "model_results.csv")
    failed_rows = model_csv.loc[model_csv["candidate"] == "fake_b"]
    assert not failed_rows.empty
    assert (failed_rows["status"] == "failed").all()
    assert failed_rows["outer_micro_f1"].isna().all()
    assert failed_rows["inner_micro_f1"].isna().all()
    assert (failed_rows["error_type"] == "RuntimeError").all()
    for index in range(3):
        fold_dir = run_dir / "outer" / f"outer_{index:02d}"
        failure = load_json(fold_dir / "candidates" / "fake_b" / "failure.json")
        assert failure["candidate"] == "fake_b"
        assert failure["stage"] == "inner_training"
        decision = load_json(fold_dir / "decision.json")
        assert "fake_b" not in decision["models"]
        assert set(decision["models"]) <= {"fake_a", "fake_c"}
        assert len(decision["models"]) == 2
        assert not (fold_dir / "candidates" / "fake_b" / "outer_prediction.parquet").exists()
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "fake_b" in report
    assert "simulated tokenizer load failure" in report
    verify_run_manifest(run_dir)


def test_selected_candidate_outer_failure_fails_fold_and_records_error(tmp_path):
    trainer = FailingSelectedOuterTrainer()
    with pytest.raises(ZooProtocolError, match="frozen ensemble selected"):
        _run(tmp_path, name="outer_fail", trainer=trainer)
    run_dir = tmp_path / "outer_fail"
    state = load_json(run_dir / "state.json")
    assert state["status"] == "failed"
    assert state["completed_outer"] == []
    fold_dir = run_dir / "outer" / "outer_00"
    fold_error = load_json(fold_dir / "fold_error.json")
    assert fold_error["stage"] in (
        "outer_selected_candidate_failure",
        "ensemble_selection",
    )
    assert fold_error["error_type"] == "ZooProtocolError" or "simulated outer fit failure" in fold_error["error"]
    assert (fold_dir / "decision.json").is_file()


def test_outer_predictor_never_receives_gold_columns(tmp_path):
    result, trainer, _ = _run(tmp_path, name="no_gold", trainer=GoldCheckingTrainer())
    assert result.summary["status"] == "complete"
    assert trainer.fit_fixed_calls == 3 * 3


def test_create_unique_run_dir_never_overwrites(tmp_path):
    first = create_unique_run_dir(tmp_path / "runs")
    second = create_unique_run_dir(tmp_path / "runs")
    assert first != second
    named = create_unique_run_dir(tmp_path / "runs", run_id="zoo-explicit")
    assert named.name == "zoo-explicit"
    with pytest.raises(FileExistsError):
        create_unique_run_dir(tmp_path / "runs", run_id="zoo-explicit")
    with pytest.raises(ValueError):
        create_unique_run_dir(tmp_path / "runs", run_id="../escape")


def test_runtime_change_blocks_resume_and_preserves_artifacts(tmp_path, monkeypatch):
    result, _, experiment = _run(tmp_path, name="runtime_resume")
    run_dir = result.run_dir
    verify_run_manifest(run_dir)
    original_environment = (run_dir / "environment.json").read_bytes()
    snapshot = {
        path.relative_to(run_dir).as_posix(): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
    recorded_runtime = load_json(run_dir / "environment.json")["runtime"]

    from st1.zoo.artifacts import RUNTIME_COMPATIBILITY_FIELDS

    changed_values = {
        "python_version": "0.0.0-changed",
        "torch_version": "0.0.0-changed",
        "cuda_version": "0.0-changed",
        "cuda": not bool(recorded_runtime.get("cuda")),
        "gpu_names": ["Changed GPU"],
        "gpu_memory_gb_per_device": [999.0],
        "transformers_version": "0.0.0-changed",
    }
    assert set(changed_values) == set(RUNTIME_COMPATIBILITY_FIELDS)

    for field, changed in changed_values.items():
        changed_runtime = {**recorded_runtime, field: changed}
        monkeypatch.setattr(
            protocol_module, "detect_runtime", lambda value=changed_runtime: dict(value)
        )
        trainer = FakeTrainer()
        with pytest.raises(RuntimeCompatibilityError) as excinfo:
            run_zoo_ensemble(
                synthetic_frame(),
                experiment,
                run_dir=run_dir,
                trainer=trainer,
                resume=True,
                data_path="synthetic-test",
            )
        message = str(excinfo.value)
        assert f"{field} changed" in message, field
        assert "preserved" in message
        assert trainer.train_inner_calls == 0
        assert trainer.fit_fixed_calls == 0
        assert (run_dir / "environment.json").read_bytes() == original_environment
        current_snapshot = {
            path.relative_to(run_dir).as_posix(): path.read_bytes()
            for path in sorted(run_dir.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        }
        assert current_snapshot == snapshot, field

    # A runtime change must never silently start a fresh run at the same path.
    changed_runtime = {**recorded_runtime, "torch_version": "0.0.0-changed"}
    monkeypatch.setattr(
        protocol_module, "detect_runtime", lambda: dict(changed_runtime)
    )
    with pytest.raises(ArtifactMismatchError):
        run_zoo_ensemble(
            synthetic_frame(),
            experiment,
            run_dir=run_dir,
            trainer=FakeTrainer(),
            resume=False,
            data_path="synthetic-test",
        )

    # Restoring the original runtime allows a validated resume without retraining.
    monkeypatch.setattr(protocol_module, "detect_runtime", lambda: dict(recorded_runtime))
    resume_trainer = FakeTrainer()
    resumed = run_zoo_ensemble(
        synthetic_frame(),
        experiment,
        run_dir=run_dir,
        trainer=resume_trainer,
        resume=True,
        data_path="synthetic-test",
    )
    assert resume_trainer.train_inner_calls == 0
    assert resume_trainer.fit_fixed_calls == 0
    assert resumed.summary["status"] == "complete"
    verify_run_manifest(run_dir)


def test_interrupted_run_resumes_completed_folds_and_regenerates_incomplete_fold(tmp_path):
    failing_trainer = FailingSelectedOuterTrainer(failing_fold_name="outer_01")
    with pytest.raises(ZooProtocolError, match="outer fold 1"):
        _run(tmp_path, name="interrupted", trainer=failing_trainer)
    run_dir = tmp_path / "interrupted"

    state = load_json(run_dir / "state.json")
    assert state["status"] == "failed"
    assert state["completed_outer"] == ["outer_00"]
    assert state["last_error"]["type"] == "ZooProtocolError"
    assert "outer_01" in state["last_error"]["message"]
    decision_zero = load_json(run_dir / "outer" / "outer_00" / "decision.json")[
        "decision_hash"
    ]
    # The interrupted fold froze a decision but saved no resumable checkpoint:
    # references-only mode means an interrupted fit restarts from scratch.
    assert (run_dir / "outer" / "outer_01" / "decision.json").is_file()
    assert failing_trainer.train_inner_calls == 3 * 2 * 2
    assert failing_trainer.fit_fixed_calls == 3 + 1

    resume_trainer = FakeTrainer()
    resumed = run_zoo_ensemble(
        synthetic_frame(),
        _experiment(tmp_path),
        run_dir=run_dir,
        trainer=resume_trainer,
        resume=True,
        data_path="synthetic-test",
    )
    assert resumed.summary["status"] == "complete"
    # Fold 0 was validated and reused; only folds 1 and 2 were retrained.
    assert resume_trainer.train_inner_calls == 2 * 3 * 2
    assert resume_trainer.fit_fixed_calls == 2 * 3
    state_after = load_json(run_dir / "state.json")
    assert state_after["status"] == "complete"
    assert state_after["completed_outer"] == ["outer_00", "outer_01", "outer_02"]
    assert state_after["last_error"] is None
    assert (
        load_json(run_dir / "outer" / "outer_00" / "decision.json")["decision_hash"]
        == decision_zero
    )
    assert not (run_dir / "outer" / "outer_01" / "candidates" / "fake_a" / "failure.json").exists()
    verify_run_manifest(run_dir)
