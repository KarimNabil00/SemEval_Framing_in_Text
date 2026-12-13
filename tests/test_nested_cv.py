from __future__ import annotations

import copy
import hashlib
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st1.constants import LABELS
from st1.data.build import label_matrix
from st1.eval.calibration import load_threshold_artifact
from st1.eval.reporting import evaluate_predictions
from st1.train.artifacts import (
    ArtifactMismatchError,
    load_json,
    sha256_file,
    verify_artifact_hashes,
    write_json_atomic,
)
from st1.train.nested import (
    NESTED_SOURCE_FILES,
    CandidateSpec,
    InnerTrainingOutput,
    ModelHandle,
    NestedAuditError,
    nested_source_fingerprint,
    record_validation_result,
    run_nested_cv,
    validate_prediction_frame,
)


def synthetic_frame(n_docs: int = 12, rows_per_doc: int = 3) -> pd.DataFrame:
    rows = []
    for document in range(n_docs):
        for paragraph in range(rows_per_doc):
            index = document * rows_per_doc + paragraph
            labels: list[str] = [] if index % 9 == 8 else [LABELS[index % len(LABELS)]]
            if index % 4 == 0:
                labels.append(LABELS[(index + 5) % len(LABELS)])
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


def base_cfg() -> dict:
    return {
        "nested": {
            "outer_folds": 3,
            "inner_folds": 2,
            "seeds": [42],
            "cluster_documents": True,
            "split_stratify": True,
            "outer_n_restarts": 3,
            "inner_n_restarts": 3,
            "audit_max_hash_document_frequency": 2,
            "audit_max_cluster_size": 10,
            "calibration": {"grid": [0.05, 0.2, 0.5], "min_positives": 2},
            "bootstrap": {"n_resamples": 100},
        }
    }


def _noise(row_id: str, label_index: int) -> float:
    return (zlib.crc32(f"{row_id}:{label_index}".encode()) % 1000) / 999.0


class FakeTrainer:
    """Deterministic trainer used only to exercise orchestration paths."""

    def __init__(self) -> None:
        self.train_inner_calls = 0
        self.fit_fixed_calls = 0

    def is_epoch_based(self, candidate: CandidateSpec) -> bool:
        return True

    def _priors(self, df: pd.DataFrame) -> np.ndarray:
        priors = label_matrix(df).to_numpy(dtype=float).mean(axis=0)
        return np.clip(priors, 0.01, 0.99)

    def _predict(self, df: pd.DataFrame, priors: np.ndarray) -> np.ndarray:
        noise = np.asarray(
            [
                [_noise(str(row_id), index) for index in range(len(LABELS))]
                for row_id in df["row_id"].tolist()
            ],
            dtype=float,
        )
        return np.clip(priors[None, :] + 0.2 * (noise - 0.5), 0.001, 0.999)

    def train_inner(self, candidate, train_df, val_df, output_dir):
        self.train_inner_calls += 1
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return InnerTrainingOutput(
            probabilities=self._predict(val_df, self._priors(train_df)),
            best_epoch=3,
            history=({"epoch": 1, "val_ap": None},),
            ap_metric=None,
        )

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        self.fit_fixed_calls += 1
        model_dir = Path(output_dir) / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        np.save(model_dir / "priors.npy", self._priors(train_df))
        return ModelHandle(path=model_dir, kind="fake", candidate=candidate)

    def predict_proba(self, handle: ModelHandle, df: pd.DataFrame) -> np.ndarray:
        priors = np.load(handle.path / "priors.npy")
        return self._predict(df, priors)


class InterruptingTrainer(FakeTrainer):
    """Fails on a chosen outer ``fit_fixed`` call to simulate an interruption."""

    def __init__(self, fail_on_fit_fixed: int = 2) -> None:
        super().__init__()
        self.fail_on_fit_fixed = fail_on_fit_fixed

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        self.fit_fixed_calls += 1
        if self.fit_fixed_calls == self.fail_on_fit_fixed:
            raise RuntimeError("simulated interruption")
        # FakeTrainer.fit_fixed increments the counter again; keep this override
        # self-contained so the failure index is exact.
        model_dir = Path(output_dir) / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        np.save(model_dir / "priors.npy", self._priors(train_df))
        return ModelHandle(path=model_dir, kind="fake", candidate=candidate)


def _candidates() -> list[CandidateSpec]:
    return [CandidateSpec(name="fake_candidate", config={"fake": True})]


def _run(tmp_path: Path, name: str, *, cfg: dict | None = None, **kwargs):
    trainer = kwargs.pop("trainer", None) or FakeTrainer()
    return run_nested_cv(
        synthetic_frame(),
        cfg or base_cfg(),
        run_dir=tmp_path / name,
        candidates=_candidates(),
        trainer=trainer,
        **kwargs,
    )


def test_dry_run_writes_only_audit_and_split_artifacts(tmp_path):
    result = _run(tmp_path, "dry", dry_run=True)
    assert result.dry_run is True
    manifest = load_json(result.manifest_path)
    assert manifest["status"] == "dry_run"
    assert manifest["cluster_audit"]["passed"] is True
    assert manifest["split_manifest_sha256"]
    assert (result.run_dir / "split_manifest.parquet").exists()
    assert not (result.run_dir / "outer").exists()
    state = load_json(result.run_dir / "state.json")
    assert state["completed_outer"] == []
    verify_artifact_hashes(manifest, result.run_dir)


def test_full_nested_run_freezes_outer_predictions_and_provenance(tmp_path):
    frame = synthetic_frame()
    trainer = FakeTrainer()
    result = _run(tmp_path, "full", trainer=trainer)

    assert trainer.train_inner_calls == 3 * 2
    assert trainer.fit_fixed_calls == 3
    predictions = pd.read_parquet(result.outer_predictions_path)
    assert len(predictions) == len(frame)
    assert predictions["row_id"].is_unique
    assert (predictions["stage"] == "outer_prediction").all()
    assert "labels" not in predictions.columns
    assert "n_labels" not in predictions.columns
    validate_prediction_frame(predictions, expected_stage="outer_prediction")

    metrics = load_json(result.run_dir / "nested_metrics.json")
    assert metrics["stage"] == "outer_nested"
    assert len(metrics["per_fold"]) == 3
    gold_by_id = dict(
        zip(
            _row_ids(frame),
            frame["labels"].tolist(),
            strict=True,
        )
    )
    recomputed = evaluate_predictions(
        [gold_by_id[row_id] for row_id in predictions["row_id"]],
        predictions["predicted_labels"].tolist(),
    )
    assert metrics["micro_f1"] == pytest.approx(recomputed.micro_f1)
    assert metrics["macro_f1"] == pytest.approx(recomputed.macro_f1)

    artifact = load_threshold_artifact(result.run_dir / "thresholds.json")
    assert artifact.calibrated_on == "inner_oof"
    assert artifact.labels == tuple(LABELS)
    assert len(artifact.thresholds) == len(LABELS)
    assert (result.run_dir / "per_label_outer.csv").exists()
    assert (result.run_dir / "threshold_stability.csv").exists()

    # Nested evaluation must never auto-fit a deployment model.
    assert not (result.run_dir / "st1_meta.json").exists()
    assert not (result.run_dir / "model").exists()
    assert not (result.run_dir / "model.joblib").exists()

    state = load_json(result.run_dir / "state.json")
    assert state["completed_outer"] == ["outer_00", "outer_01", "outer_02"]
    manifest = load_json(result.manifest_path)
    assert manifest["status"] == "complete"
    assert manifest["dataset"]["n_rows"] == len(frame)
    verify_artifact_hashes(manifest, result.run_dir)


def test_inner_oof_never_contains_its_own_outer_validation_rows(tmp_path):
    result = _run(tmp_path, "leakage")
    split_manifest = pd.read_parquet(result.run_dir / "split_manifest.parquet")
    inner_oof = pd.read_parquet(result.run_dir / "oof" / "inner_oof.parquet")

    for outer_fold in range(3):
        fold = split_manifest[split_manifest["outer_fold"] == outer_fold]
        outer_val = set(fold.loc[fold["split_role"] == "outer_val", "row_id"])
        outer_train = set(fold.loc[fold["split_role"] == "outer_train", "row_id"])
        inner_ids = set(
            inner_oof.loc[inner_oof["outer_fold"] == outer_fold, "row_id"]
        )
        assert inner_ids.isdisjoint(outer_val)
        assert inner_ids == outer_train


def test_resume_reuses_completed_outer_folds(tmp_path):
    first = _run(tmp_path, "resume")
    trainer = FakeTrainer()
    second = _run(tmp_path, "resume", resume=True, trainer=trainer)
    assert trainer.train_inner_calls == 0
    assert trainer.fit_fixed_calls == 0
    assert second.outer_metrics["micro_f1"] == pytest.approx(
        first.outer_metrics["micro_f1"]
    )
    assert second.outer_metrics["macro_f1"] == pytest.approx(
        first.outer_metrics["macro_f1"]
    )


def test_resume_rejects_changed_configuration(tmp_path):
    _run(tmp_path, "mismatch")
    changed = copy.deepcopy(base_cfg())
    changed["nested"]["bootstrap"]["seed"] = 7
    with pytest.raises(ArtifactMismatchError, match="config_hash"):
        _run(tmp_path, "mismatch", cfg=changed, resume=True)


def test_fit_final_is_explicit_and_writes_inference_metadata(tmp_path):
    result = _run(tmp_path, "final", fit_final=True)
    metadata = load_json(result.run_dir / "st1_meta.json")
    assert metadata["candidate"] == "fake_candidate"
    assert metadata["fixed_epochs"] == 3
    assert metadata["calibration"] == "median_outer"
    assert (result.run_dir / "model" / "priors.npy").exists()
    artifact = load_threshold_artifact(result.run_dir / "thresholds.json")
    assert artifact.calibrated_on == "inner_oof"
    manifest = load_json(result.manifest_path)
    assert manifest["final_fit"]["candidate"] == "fake_candidate"
    verify_artifact_hashes(manifest, result.run_dir)


def test_deployment_cv_calibration_is_explicitly_labelled(tmp_path):
    cfg = base_cfg()
    cfg["nested"]["final_fit"] = {"enabled": True, "calibration": "deployment_cv"}
    result = _run(tmp_path, "deployment", cfg=cfg, fit_final=True)
    artifact = load_threshold_artifact(result.run_dir / "thresholds.json")
    assert artifact.calibrated_on == "deployment_cv"
    assert artifact.run_id == result.run_dir.name


def test_manifest_detects_tampered_artifacts(tmp_path):
    result = _run(tmp_path, "tamper", dry_run=True)
    manifest = load_json(result.manifest_path)
    verify_artifact_hashes(manifest, result.run_dir)
    (result.run_dir / "candidates.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactMismatchError, match="hash mismatch"):
        verify_artifact_hashes(manifest, result.run_dir)


def test_audit_violation_blocks_or_requires_an_explicit_override(tmp_path):
    frame = synthetic_frame()
    shared = "sharedhash000000"
    for row_index in (0, 3, 6):
        frame.loc[row_index, "text_sha1"] = shared

    with pytest.raises(NestedAuditError):
        run_nested_cv(
            frame,
            base_cfg(),
            run_dir=tmp_path / "blocked",
            candidates=_candidates(),
            trainer=FakeTrainer(),
            dry_run=True,
        )

    result = run_nested_cv(
        frame,
        base_cfg(),
        run_dir=tmp_path / "allowed",
        candidates=_candidates(),
        trainer=FakeTrainer(),
        dry_run=True,
        allow_audit_violations=True,
    )
    manifest = load_json(result.manifest_path)
    assert manifest["cluster_audit"]["passed"] is False
    assert manifest["cluster_audit"]["violations"]


def test_prediction_artifact_validation_rejects_forbidden_content(tmp_path):
    result = _run(tmp_path, "validate")
    predictions = pd.read_parquet(result.outer_predictions_path)

    with_gold = predictions.copy()
    with_gold["labels"] = [[] for _ in range(len(with_gold))]
    with pytest.raises(ValueError, match="gold label columns"):
        validate_prediction_frame(with_gold)

    duplicated = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate row_id"):
        validate_prediction_frame(duplicated)

    wrong_stage = predictions.copy()
    wrong_stage["stage"] = "inner_oof"
    with pytest.raises(ValueError, match="stage"):
        validate_prediction_frame(wrong_stage, expected_stage="outer_prediction")

    invalid = predictions.copy()
    invalid.loc[0, f"prob_{LABELS[0]}"] = 1.5
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_prediction_frame(invalid)


def test_resume_reconstructs_inner_oof_from_completed_folds(tmp_path):
    with pytest.raises(RuntimeError, match="simulated interruption"):
        _run(tmp_path, "resume_inner", trainer=InterruptingTrainer())
    state = load_json(tmp_path / "resume_inner" / "state.json")
    assert state["completed_outer"] == ["outer_00"]

    second = _run(tmp_path, "resume_inner", resume=True, trainer=FakeTrainer())
    inner = pd.read_parquet(second.run_dir / "oof" / "inner_oof.parquet")
    splits = pd.read_parquet(second.run_dir / "split_manifest.parquet")
    expected_total = 0
    for fold in range(3):
        expected = set(
            splits.loc[
                (splits["outer_fold"] == fold)
                & (splits["split_role"] == "outer_train"),
                "row_id",
            ]
        )
        subset = inner.loc[
            (inner["outer_fold"] == fold) & (inner["candidate"] == "fake_candidate")
        ]
        assert set(subset["row_id"]) == expected
        assert not subset["row_id"].duplicated().any()
        expected_total += len(expected)
    assert len(inner) == expected_total


def test_source_fingerprint_is_deterministic_and_changes(tmp_path):
    root = tmp_path / "repo"
    for relative in NESTED_SOURCE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"initial {relative}\n", encoding="utf-8")
    first = nested_source_fingerprint(root)
    assert nested_source_fingerprint(root) == first
    target = root / NESTED_SOURCE_FILES[0]
    target.write_text("changed source\n", encoding="utf-8")
    assert nested_source_fingerprint(root) != first


def test_resume_rejects_changed_source_fingerprint(tmp_path):
    result = _run(tmp_path, "source_mismatch")
    state_path = result.run_dir / "state.json"
    state = load_json(state_path)
    state["source_fingerprint"] = "0" * 64
    write_json_atomic(state_path, state)
    with pytest.raises(ArtifactMismatchError, match="source_fingerprint"):
        _run(tmp_path, "source_mismatch", resume=True)


def test_outer_prediction_hash_is_frozen_before_metrics(tmp_path, monkeypatch):
    import st1.train.nested as nested_module

    captured: dict[str, str] = {}
    original = nested_module.evaluate_predictions
    prediction_path = tmp_path / "hash_freeze" / "outer" / "outer_00" / "predictions.parquet"

    def capture(gold, predicted):
        captured.setdefault("outer_00", sha256_file(prediction_path))
        return original(gold, predicted)

    monkeypatch.setattr(nested_module, "evaluate_predictions", capture)
    result = _run(tmp_path, "hash_freeze")
    state = load_json(result.run_dir / "state.json")
    assert (
        state["artifacts"]["outer/outer_00/predictions.parquet"]
        == captured["outer_00"]
    )


def test_outer_prediction_tamper_before_completion_fails(tmp_path, monkeypatch):
    import st1.train.nested as nested_module

    original = nested_module.evaluate_predictions
    prediction_path = (
        tmp_path / "tamper_prediction" / "outer" / "outer_00" / "predictions.parquet"
    )
    calls = {"count": 0}

    def tamper(gold, predicted):
        calls["count"] += 1
        if calls["count"] == 1:
            frame = pd.read_parquet(prediction_path)
            frame.loc[0, f"prob_{LABELS[0]}"] = 0.123456
            frame.to_parquet(prediction_path, index=False)
        return original(gold, predicted)

    monkeypatch.setattr(nested_module, "evaluate_predictions", tamper)
    with pytest.raises(ArtifactMismatchError, match="predictions changed"):
        _run(tmp_path, "tamper_prediction")


def test_outer_label_mutation_does_not_change_inner_decisions(tmp_path):
    cfg = base_cfg()
    cfg["nested"]["split_stratify"] = False
    first = run_nested_cv(
        synthetic_frame(),
        cfg,
        run_dir=tmp_path / "mutation_before",
        candidates=_candidates(),
        trainer=FakeTrainer(),
    )
    first_splits = pd.read_parquet(first.run_dir / "split_manifest.parquet")
    outer_val = first_splits.loc[
        (first_splits["outer_fold"] == 0)
        & (first_splits["split_role"] == "outer_val"),
        "row_id",
    ]
    val_ids = set(outer_val)

    mutated = synthetic_frame()
    row_ids = _row_ids(mutated)
    positions = [index for index, row_id in enumerate(row_ids) if row_id in val_ids]
    for index in positions:
        mutated.at[index, "labels"] = [LABELS[0], LABELS[1]]
    mutated["n_labels"] = mutated["labels"].map(len)

    second = run_nested_cv(
        mutated,
        cfg,
        run_dir=tmp_path / "mutation_after",
        candidates=_candidates(),
        trainer=FakeTrainer(),
    )
    second_splits = pd.read_parquet(second.run_dir / "split_manifest.parquet")
    assert list(
        second_splits.loc[
            (second_splits["outer_fold"] == 0)
            & (second_splits["split_role"] == "outer_val"),
            "row_id",
        ]
    ) == list(outer_val)

    first_fold = first.run_dir / "outer" / "outer_00"
    second_fold = second.run_dir / "outer" / "outer_00"
    assert load_json(first_fold / "thresholds.json")["thresholds"] == load_json(
        second_fold / "thresholds.json"
    )["thresholds"]
    assert load_json(first_fold / "fixed_epoch.json") == load_json(
        second_fold / "fixed_epoch.json"
    )
    first_selection = load_json(first_fold / "selected_candidate.json")
    second_selection = load_json(second_fold / "selected_candidate.json")
    assert first_selection["selected_candidate"] == second_selection["selected_candidate"]
    assert first_selection["fixed_epochs"] == second_selection["fixed_epochs"]

    first_inner = (
        first.run_dir / "inner" / "outer_00" / "candidate_fake_candidate" / "thresholds.json"
    )
    second_inner = (
        second.run_dir / "inner" / "outer_00" / "candidate_fake_candidate" / "thresholds.json"
    )
    assert load_json(first_inner)["thresholds"] == load_json(second_inner)["thresholds"]

    first_predictions = pd.read_parquet(first_fold / "predictions.parquet")
    second_predictions = pd.read_parquet(second_fold / "predictions.parquet")
    columns = ["row_id", *[f"prob_{label}" for label in LABELS], "predicted_labels"]
    pd.testing.assert_frame_equal(
        first_predictions[columns], second_predictions[columns]
    )


_REQUIRED_FOLD_ARTIFACTS = (
    "outer/outer_00/predictions.parquet",
    "outer/outer_00/thresholds.json",
    "outer/outer_00/metrics.json",
    "outer/outer_00/selected_candidate.json",
    "outer/outer_00/fixed_epoch.json",
    "inner/outer_00/candidate_fake_candidate/inner_oof.parquet",
    "inner/outer_00/candidate_fake_candidate/thresholds.json",
    "inner/outer_00/candidate_fake_candidate/training_history.json",
    "inner/outer_00/candidate_fake_candidate/inner_folds.json",
    "inner/outer_00/candidate_fake_candidate/metrics.json",
)


@pytest.mark.parametrize("relative", _REQUIRED_FOLD_ARTIFACTS)
def test_completed_fold_is_not_reused_when_a_required_artifact_is_missing(
    tmp_path, relative
):
    result = _run(tmp_path, "artifact_check")
    target = result.run_dir / relative
    assert target.exists()
    target.unlink()

    trainer = FakeTrainer()
    second = _run(tmp_path, "artifact_check", resume=True, trainer=trainer)
    assert trainer.train_inner_calls >= 2
    assert trainer.fit_fixed_calls >= 1
    assert load_json(second.manifest_path)["status"] == "complete"


def test_completed_fold_is_not_reused_when_an_artifact_is_corrupt(tmp_path):
    result = _run(tmp_path, "artifact_corrupt")
    (result.run_dir / "outer" / "outer_00" / "thresholds.json").write_text(
        "{}", encoding="utf-8"
    )

    trainer = FakeTrainer()
    second = _run(tmp_path, "artifact_corrupt", resume=True, trainer=trainer)
    assert trainer.train_inner_calls >= 2
    assert trainer.fit_fixed_calls >= 1
    assert load_json(second.manifest_path)["status"] == "complete"


def test_stale_optional_artifacts_are_not_registered(tmp_path):
    result = _run(tmp_path, "stale")
    stale = [
        result.run_dir / "strict_metrics" / "stale.tsv",
        result.run_dir / "deployment_cv" / "stale.bin",
        result.run_dir / "logs" / "stale.log",
    ]
    for path in stale:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stale\n", encoding="utf-8")

    second = _run(tmp_path, "stale", resume=True)
    manifest = load_json(second.manifest_path)
    registered = {entry["path"] for entry in manifest["artifacts"]}
    assert not any("stale" in path for path in registered)
    verify_artifact_hashes(manifest, second.run_dir)


def test_strict_metric_failure_downgrades_manifest(tmp_path):
    result = _run(tmp_path, "strict_status", strict_metrics_pending=True)
    manifest = load_json(result.manifest_path)
    assert manifest["status"] == "pending_strict_metrics"

    record_validation_result(
        result.run_dir,
        strict_metrics_requested=True,
        passed=False,
        error="RuntimeError: scorer failed",
        scorer="scorer.py",
        official_parity="UNVERIFIED",
    )
    manifest = load_json(result.manifest_path)
    assert manifest["status"] == "failed_strict_metrics"
    assert manifest["strict_validation"]["passed"] is False
    assert "scorer failed" in manifest["strict_validation"]["error"]
    assert manifest["strict_validation"]["official_parity"] == "UNVERIFIED"
    state = load_json(result.run_dir / "state.json")
    assert state["strict_validation"]["passed"] is False


def test_artifacts_do_not_claim_an_official_leaderboard_objective(tmp_path):
    result = _run(tmp_path, "objective_metadata")
    for path in (
        result.run_dir / "thresholds.json",
        result.run_dir / "outer" / "outer_00" / "thresholds.json",
        result.run_dir
        / "inner"
        / "outer_00"
        / "candidate_fake_candidate"
        / "thresholds.json",
    ):
        payload = load_json(path)
        assert payload["local_selection_objective"] == "micro_f1"
        assert payload["official_leaderboard_objective"] == "UNVERIFIED"
        assert "official_objective" not in payload

    metrics = load_json(result.run_dir / "nested_metrics.json")
    assert metrics["calibration_objective_scope"] == "local_selection_metric"
    assert metrics["official_leaderboard_objective"] == "UNVERIFIED"
    assert "calibration_objective_is_official" not in metrics


def _row_ids(frame: pd.DataFrame) -> list[str]:
    from st1.data.identity import add_row_identity

    return add_row_identity(frame.reset_index(drop=True))["row_id"].tolist()
