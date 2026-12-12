"""``--fit-final`` must emit a directory that inference can actually load.

The nested protocol's run-level ``config.json`` records the base config, not the
selected candidate. These tests pin the extra ``inference_config.json`` and the
model/threshold metadata that make ``Predictor`` and ``04_predict.py`` agree
with the encoder that was trained.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st1.constants import LABELS
from st1.eval.calibration import (
    THRESHOLD_SCHEMA_VERSION,
    ThresholdArtifact,
    load_threshold_artifact,
    write_threshold_artifact,
)
from st1.infer.predict import Predictor
from st1.train.artifacts import (
    load_json,
    sha256_file,
    sha256_json,
    sha256_path,
    verify_artifact_hashes,
)
from st1.train.nested import (
    CandidateSpec,
    InnerTrainingOutput,
    ModelHandle,
    _candidate_consistent_epochs,
    _final_calibration_sources,
    _select_final_candidate,
    fit_final_model,
    load_nested_settings,
    prepare_nested_data,
    run_nested_cv,
)

CANDIDATE_CONFIG = {
    "experiment": "final_fake",
    "model": {"type": "encoder", "name": "synthetic"},
    "context": {"mode": "title_neighbours", "window": 1},
    "data": {"max_length": 384},
}


def synthetic_frame(n_docs: int = 12, rows_per_doc: int = 3) -> pd.DataFrame:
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


class FinalFitTrainer:
    """Writes a real ``model/`` directory layout without touching torch."""

    def is_epoch_based(self, candidate: CandidateSpec) -> bool:
        return True

    def _probabilities(self, n_rows: int) -> np.ndarray:
        probabilities = np.full((n_rows, len(LABELS)), 0.1, dtype=float)
        probabilities[:, 0] = 0.6
        return probabilities

    def train_inner(self, candidate, train_df, val_df, output_dir):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return InnerTrainingOutput(
            probabilities=self._probabilities(len(val_df)),
            best_epoch=3,
            history=({"epoch": 1, "val_ap": None},),
            ap_metric=None,
        )

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        output_dir = Path(output_dir)
        model_dir = output_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        max_length = int(candidate.config.get("data", {}).get("max_length", 256))
        (model_dir / "st1_meta.json").write_text(
            json.dumps({"max_length": max_length, "epochs": int(epochs)}),
            encoding="utf-8",
        )
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        return ModelHandle(path=model_dir, kind="encoder", candidate=candidate)

    def predict_proba(self, handle, df):
        return self._probabilities(len(df))


def _run(tmp_path: Path, *, fit_final: bool):
    return run_nested_cv(
        synthetic_frame(),
        base_cfg(),
        run_dir=tmp_path / ("final" if fit_final else "plain"),
        candidates=[CandidateSpec(name="final_fake", config=CANDIDATE_CONFIG)],
        trainer=FinalFitTrainer(),
        fit_final=fit_final,
    )


def test_fit_final_writes_inference_config_and_loadable_layout(tmp_path):
    result = _run(tmp_path, fit_final=True)
    run_dir = result.run_dir

    # The base protocol config and the selected candidate config are distinct.
    run_config = load_json(run_dir / "config.json")
    inference_config = load_json(run_dir / "inference_config.json")
    assert "data" not in run_config
    assert inference_config == CANDIDATE_CONFIG

    metadata = load_json(run_dir / "st1_meta.json")
    assert metadata["candidate"] == "final_fake"
    assert metadata["model_artifact"] == "model"
    assert metadata["inference_config"] == "inference_config.json"
    assert metadata["context_mode"] == "title_neighbours"
    assert metadata["max_length"] == 384

    model_meta = load_json(run_dir / "model" / "st1_meta.json")
    assert model_meta["max_length"] == metadata["max_length"] == 384
    assert model_meta["epochs"] == metadata["fixed_epochs"]

    artifact = load_threshold_artifact(
        run_dir / "thresholds.json", require_calibrated=True
    )
    assert artifact.calibrated_on == "inner_oof"
    assert artifact.schema_version == "st1.thresholds.v1"
    assert artifact.candidate == "final_fake"
    assert artifact.source_folds == (0, 1, 2)
    assert artifact.source_artifact_hashes
    # Thresholds are re-derived from the deployed candidate's outer-fold
    # artifacts (grid + fallback), never copied from another candidate.
    assert set(artifact.thresholds) <= {0.05, 0.2, 0.5}
    assert artifact.labels == tuple(LABELS)
    assert metadata["threshold_calibrated_on"] == "inner_oof"
    assert metadata["calibration_source_folds"] == [0, 1, 2]
    assert sha256_json(artifact.to_json()) == metadata["threshold_artifact_id"]

    predictor = Predictor.load(inference_config, run_dir)
    assert predictor.kind == "encoder"
    assert predictor.max_length == 384


def test_fit_final_manifest_covers_inference_artifacts(tmp_path):
    result = _run(tmp_path, fit_final=True)
    manifest = load_json(result.manifest_path)
    assert manifest["final_fit"]["candidate"] == "final_fake"
    paths = {entry["path"] for entry in manifest["artifacts"]}
    assert "inference_config.json" in paths
    assert "st1_meta.json" in paths
    assert "thresholds.json" in paths
    assert "git_sha.txt" in paths
    assert any(path.startswith("model/") for path in paths)
    assert (result.run_dir / "git_sha.txt").read_text(encoding="utf-8").strip()
    verify_artifact_hashes(manifest, result.run_dir)


def test_without_fit_final_there_is_no_inference_config(tmp_path):
    result = _run(tmp_path, fit_final=False)
    assert not (result.run_dir / "inference_config.json").exists()
    assert not (result.run_dir / "model").exists()
    manifest = load_json(result.manifest_path)
    assert "final_fit" not in manifest


def test_strict_loader_still_rejects_legacy_artifact(tmp_path):
    run_dir = tmp_path / "legacy"
    run_dir.mkdir()
    (run_dir / "thresholds.json").write_text(json.dumps([0.5] * len(LABELS)))
    with pytest.raises(ValueError, match="legacy"):
        load_threshold_artifact(run_dir / "thresholds.json", require_calibrated=True)


def _threshold_artifact(
    value: float,
    *,
    calibrated_on: str = "inner_oof",
    candidate: str | None = None,
) -> ThresholdArtifact:
    return ThresholdArtifact(
        schema_version=THRESHOLD_SCHEMA_VERSION,
        labels=tuple(LABELS),
        thresholds=tuple([value] * len(LABELS)),
        fallback_threshold=0.5,
        objective="micro_f1",
        min_positives=2,
        calibrated_on=calibrated_on,
        support={label: 3 for label in LABELS},
        status={label: "tuned" for label in LABELS},
        calibration_score=0.5,
        n_rows=10,
        run_id="run",
        source_artifact_hashes={"inner_oof.parquet": "abc"},
        candidate=candidate,
    )


def test_median_outer_uses_only_the_deployed_candidate(tmp_path):
    artifacts = [
        _threshold_artifact(0.1),
        _threshold_artifact(0.5),
        _threshold_artifact(0.9),
    ]
    names = ["candidate_a", "candidate_b", "candidate_a"]
    for index in (0, 2):
        path = tmp_path / "outer" / f"outer_{index:02d}" / "thresholds.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    sources, folds, hashes = _final_calibration_sources(
        artifacts, names, "candidate_a", tmp_path
    )
    assert folds == (0, 2)
    assert [artifact.thresholds[0] for artifact in sources] == [0.1, 0.9]
    assert set(hashes) == {
        "outer/outer_00/thresholds.json",
        "outer/outer_02/thresholds.json",
    }
    assert all(len(value) == 64 for value in hashes.values())


def test_median_outer_requires_every_source_threshold_file(tmp_path):
    artifacts = [_threshold_artifact(0.1), _threshold_artifact(0.2)]
    (tmp_path / "outer" / "outer_00").mkdir(parents=True)
    (tmp_path / "outer" / "outer_00" / "thresholds.json").write_text(
        "{}", encoding="utf-8"
    )
    # outer_01 is intentionally missing.
    with pytest.raises(FileNotFoundError, match="outer fold 1"):
        _final_calibration_sources(
            artifacts, ["candidate_a", "candidate_a"], "candidate_a", tmp_path
        )


def test_median_outer_refuses_to_mix_candidates_with_too_few_folds(tmp_path):
    artifacts = [_threshold_artifact(0.1), _threshold_artifact(0.5)]
    names = ["candidate_a", "candidate_b"]
    with pytest.raises(ValueError, match="Refusing to mix thresholds across candidates"):
        _final_calibration_sources(artifacts, names, "candidate_a", tmp_path)


def test_median_outer_requires_inner_oof_provenance(tmp_path):
    artifacts = [_threshold_artifact(0.1), _threshold_artifact(0.2, calibrated_on="deployment_cv")]
    with pytest.raises(ValueError, match="inner_oof provenance"):
        _final_calibration_sources(artifacts, ["candidate_a"] * 2, "candidate_a", tmp_path)


def test_median_outer_rejects_artifact_with_conflicting_candidate(tmp_path):
    artifacts = [
        _threshold_artifact(0.1, candidate="candidate_a"),
        _threshold_artifact(0.2, candidate="candidate_b"),
    ]
    with pytest.raises(ValueError, match="records candidate"):
        _final_calibration_sources(artifacts, ["candidate_a"] * 2, "candidate_a", tmp_path)


def test_deployment_cv_uses_the_active_seed(tmp_path, monkeypatch):
    import st1.train.nested as nested_module

    cfg = base_cfg()
    cfg["nested"]["seeds"] = [11, 22]
    cfg["nested"]["final_fit"] = {"enabled": True, "calibration": "deployment_cv"}
    seen_seeds: list[int] = []
    real_build = nested_module.build_outer_splits

    def spy(nested, settings, *, seed):
        seen_seeds.append(int(seed))
        return real_build(nested, settings, seed=seed)

    monkeypatch.setattr(nested_module, "build_outer_splits", spy)
    result = run_nested_cv(
        synthetic_frame(),
        cfg,
        run_dir=tmp_path / "active_seed",
        candidates=[CandidateSpec(name="final_fake", config=CANDIDATE_CONFIG)],
        trainer=FinalFitTrainer(),
        fit_final=True,
        seed_index=1,
    )
    assert 22 in seen_seeds
    assert 11 not in seen_seeds
    metadata = load_json(result.run_dir / "st1_meta.json")
    assert metadata["seed"] == 22


# ---------------------------------------------------------------------------
# H1: candidate-consistent final epochs
# ---------------------------------------------------------------------------


def test_final_epochs_only_use_folds_that_selected_the_deployed_candidate():
    names = ["a", "a", "b", "b", "b"]
    epochs = [2, 4, 11, 13, 15]
    assert _select_final_candidate(names) == "b"
    assert _candidate_consistent_epochs(names, epochs, "b") == 13
    # Even when asked directly about candidate A, only A's folds contribute.
    assert _candidate_consistent_epochs(names, epochs, "a") == 3


def test_final_epochs_require_enough_candidate_specific_folds():
    with pytest.raises(ValueError, match="eligible outer fold"):
        _candidate_consistent_epochs(
            ["a", "b", "b"], [2, 11, 13], "a"
        )


def test_final_epochs_reject_invalid_values():
    for bad in ([2, 0], [2, -1], [2, True], [2, 2.5], [2, None]):
        with pytest.raises(ValueError, match="invalid fixed_epochs"):
            _candidate_consistent_epochs(["a", "a"], bad, "a")
    with pytest.raises(ValueError, match="one value per outer fold"):
        _candidate_consistent_epochs(["a", "a"], [2], "a")


def test_final_candidate_tie_break_is_alphabetical_and_deterministic():
    assert _select_final_candidate(["b", "a", "b", "a"]) == "a"
    assert _select_final_candidate(["a", "b", "a", "b"]) == "a"
    with pytest.raises(ValueError, match="no outer selection"):
        _select_final_candidate([])


class RecordingFinalTrainer(FinalFitTrainer):
    def __init__(self) -> None:
        self.epochs_requested: list[int] = []

    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        self.epochs_requested.append(int(epochs))
        return super().fit_fixed(candidate, train_df, epochs, output_dir)


def _heterogeneous_setup(tmp_path: Path, *, calibration: str = "median_outer"):
    names = ["a", "a", "b", "b", "b"]
    epochs = [2, 4, 11, 13, 15]
    artifacts = [_threshold_artifact(0.1 + index / 100) for index in range(5)]
    run_dir = tmp_path / f"heterogeneous_{calibration}"
    run_dir.mkdir()
    for index, artifact in enumerate(artifacts):
        write_threshold_artifact(
            run_dir / "outer" / f"outer_{index:02d}" / "thresholds.json", artifact
        )
    cfg = base_cfg()
    cfg["nested"]["final_fit"] = {"enabled": True, "calibration": calibration}
    settings = load_nested_settings(cfg)
    nested = prepare_nested_data(synthetic_frame(), cfg, settings=settings)
    config_a = dict(CANDIDATE_CONFIG, experiment="a")
    config_b = dict(CANDIDATE_CONFIG, experiment="b")
    candidates = [
        CandidateSpec(name="a", config=config_a),
        CandidateSpec(name="b", config=config_b),
    ]
    return nested, settings, candidates, artifacts, names, epochs, run_dir


def test_fit_final_uses_only_deployed_candidate_epochs(tmp_path):
    nested, settings, candidates, artifacts, names, epochs, run_dir = (
        _heterogeneous_setup(tmp_path, calibration="median_outer")
    )
    trainer = RecordingFinalTrainer()
    metadata = fit_final_model(
        nested,
        settings,
        candidates,
        artifacts,
        names,
        epochs,
        trainer,
        run_dir,
        seed=42,
    )
    assert metadata["candidate"] == "b"
    assert metadata["fixed_epochs"] == 13
    assert metadata["epoch_source_folds"] == [2, 3, 4]
    assert trainer.epochs_requested == [13]


def _assert_no_final_artifacts(run_dir: Path) -> None:
    for name in ("model", "model.joblib", "inference_config.json", "st1_meta.json"):
        assert not (run_dir / name).exists(), name
    assert not (run_dir / ".final_fit.staging").exists()


def test_insufficient_deployed_candidate_folds_fail_before_training(tmp_path):
    nested, settings, candidates, artifacts, names, epochs, run_dir = (
        _heterogeneous_setup(tmp_path, calibration="median_outer")
    )
    trainer = RecordingFinalTrainer()
    with pytest.raises(ValueError, match="eligible outer fold"):
        fit_final_model(
            nested,
            settings,
            candidates,
            artifacts,
            ["a", "b", "c"],
            [2, 11, 15],
            trainer,
            run_dir,
            seed=42,
        )
    assert trainer.epochs_requested == []
    _assert_no_final_artifacts(run_dir)


def test_missing_calibration_source_fails_before_training(tmp_path):
    nested, settings, candidates, artifacts, names, epochs, run_dir = (
        _heterogeneous_setup(tmp_path, calibration="median_outer")
    )
    (run_dir / "outer" / "outer_03" / "thresholds.json").unlink()
    trainer = RecordingFinalTrainer()
    with pytest.raises(FileNotFoundError, match="outer fold 3"):
        fit_final_model(
            nested,
            settings,
            candidates,
            artifacts,
            names,
            epochs,
            trainer,
            run_dir,
            seed=42,
        )
    assert trainer.epochs_requested == []
    _assert_no_final_artifacts(run_dir)


def test_deployment_cv_uses_candidate_consistent_epochs(tmp_path):
    nested, settings, candidates, artifacts, names, epochs, run_dir = (
        _heterogeneous_setup(tmp_path, calibration="deployment_cv")
    )
    trainer = RecordingFinalTrainer()
    metadata = fit_final_model(
        nested,
        settings,
        candidates,
        artifacts,
        names,
        epochs,
        trainer,
        run_dir,
        seed=42,
    )
    assert metadata["candidate"] == "b"
    assert metadata["fixed_epochs"] == 13
    assert trainer.epochs_requested
    assert set(trainer.epochs_requested) == {13}


# ---------------------------------------------------------------------------
# H5/M2: final-artifact lifecycle
# ---------------------------------------------------------------------------


class FailingFinalFitTrainer(FinalFitTrainer):
    def fit_fixed(self, candidate, train_df, epochs, output_dir):
        if Path(output_dir).name == ".final_fit.staging":
            raise RuntimeError("synthetic final-fit failure")
        return super().fit_fixed(candidate, train_df, epochs, output_dir)


def test_resume_without_fit_final_removes_stale_final_artifacts(tmp_path):
    first = _run(tmp_path, fit_final=True)
    run_dir = first.run_dir
    assert (run_dir / "model").is_dir()
    assert (run_dir / "inference_config.json").exists()
    assert (run_dir / "st1_meta.json").exists()

    result = run_nested_cv(
        synthetic_frame(),
        base_cfg(),
        run_dir=run_dir,
        candidates=[CandidateSpec(name="final_fake", config=CANDIDATE_CONFIG)],
        trainer=FinalFitTrainer(),
        fit_final=False,
        resume=True,
    )
    for name in ("model", "model.joblib", "inference_config.json", "st1_meta.json"):
        assert not (run_dir / name).exists(), name
    state = load_json(run_dir / "state.json")
    assert state["final_fit"]["status"] == "not_requested"
    manifest = load_json(result.manifest_path)
    assert "final_fit" not in manifest
    assert manifest["final_fit_status"]["status"] == "not_requested"


def test_final_fit_failure_leaves_no_completed_artifacts(tmp_path):
    with pytest.raises(RuntimeError, match="synthetic final-fit failure"):
        run_nested_cv(
            synthetic_frame(),
            base_cfg(),
            run_dir=tmp_path / "final_failure",
            candidates=[CandidateSpec(name="final_fake", config=CANDIDATE_CONFIG)],
            trainer=FailingFinalFitTrainer(),
            fit_final=True,
        )
    run_dir = tmp_path / "final_failure"
    for name in ("model", "model.joblib", "inference_config.json", "st1_meta.json"):
        assert not (run_dir / name).exists(), name
    state = load_json(run_dir / "state.json")
    assert state["final_fit"]["status"] == "failed"
    manifest = load_json(run_dir / "manifest.json")
    assert manifest["status"] == "failed"
    assert "synthetic final-fit failure" in manifest["failure"]


def test_directory_hash_uses_posix_relative_paths(tmp_path):
    root = tmp_path / "model"
    (root / "nested").mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "nested" / "weights.bin").write_bytes(b"weights")

    expected = hashlib.sha256()
    for child in sorted(root.rglob("*")):
        if child.is_file():
            expected.update(child.relative_to(root).as_posix().encode("utf-8"))
            expected.update(b"\0")
            expected.update(bytes.fromhex(sha256_file(child)))
    assert sha256_path(root) == expected.hexdigest()
