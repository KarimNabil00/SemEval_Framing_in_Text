from __future__ import annotations

import json
from pathlib import Path

import pytest

from st1.constants import LABELS
from st1.eval.calibration import (
    THRESHOLD_SCHEMA_VERSION,
    ThresholdArtifact,
    write_threshold_artifact,
)
from st1.infer.predict import (
    IncompatibleModelArtifactError,
    IncompatibleThresholdArtifactError,
    MissingThresholdArtifactError,
    Predictor,
    load_threshold_artifact,
    load_thresholds,
)


def _artifact() -> ThresholdArtifact:
    return ThresholdArtifact(
        schema_version=THRESHOLD_SCHEMA_VERSION,
        labels=tuple(LABELS),
        thresholds=tuple(0.3 for _ in LABELS),
        fallback_threshold=0.5,
        objective="micro_f1",
        min_positives=10,
        calibrated_on="inner_oof",
        support={label: 12 for label in LABELS},
        status={label: "tuned" for label in LABELS},
        calibration_score=0.5,
        n_rows=100,
        run_id="run_001",
        source_artifact_hashes={"split_manifest.parquet": "abc"},
    )


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_missing_artifact_never_defaults_to_half(tmp_path):
    with pytest.raises(MissingThresholdArtifactError, match="allow-default-thresholds"):
        load_threshold_artifact(tmp_path)


def test_new_schema_round_trip(tmp_path):
    write_threshold_artifact(tmp_path / "thresholds.json", _artifact())
    artifact = load_threshold_artifact(tmp_path, require_calibrated=True)
    assert artifact.calibrated_on == "inner_oof"
    assert artifact.run_id == "run_001"
    assert artifact.labels == tuple(LABELS)
    assert artifact.thresholds == tuple(0.3 for _ in LABELS)


def test_legacy_lists_load_permissively_but_fail_strict_mode(tmp_path):
    _write_json(tmp_path / "thresholds.json", [0.5] * len(LABELS))
    artifact = load_threshold_artifact(tmp_path)
    assert artifact.calibrated_on == "legacy"

    with pytest.raises(IncompatibleThresholdArtifactError, match="legacy"):
        load_threshold_artifact(tmp_path, require_calibrated=True)


def test_wrong_label_order_is_incompatible(tmp_path):
    payload = _artifact().to_json()
    payload["labels"] = list(reversed(LABELS))
    _write_json(tmp_path / "thresholds.json", payload)
    with pytest.raises(IncompatibleThresholdArtifactError, match="labels"):
        load_threshold_artifact(tmp_path)


def test_unsupported_schema_is_incompatible(tmp_path):
    payload = _artifact().to_json()
    payload["schema_version"] = "st1.thresholds.v0"
    _write_json(tmp_path / "thresholds.json", payload)
    with pytest.raises(IncompatibleThresholdArtifactError, match="schema"):
        load_threshold_artifact(tmp_path)


def test_out_of_range_thresholds_are_rejected(tmp_path):
    payload = _artifact().to_json()
    payload["thresholds"][0] = 1.5
    _write_json(tmp_path / "thresholds.json", payload)
    with pytest.raises(IncompatibleThresholdArtifactError):
        load_threshold_artifact(tmp_path)


def test_legacy_loader_keeps_historical_fallback(tmp_path):
    assert load_thresholds(tmp_path) == [0.5] * len(LABELS)

    _write_json(tmp_path / "thresholds.json", {"thresholds": [0.2] * len(LABELS)})
    assert load_thresholds(tmp_path) == [0.2] * len(LABELS)


def test_missing_model_is_reported_clearly(tmp_path):
    with pytest.raises(IncompatibleModelArtifactError, match="model.joblib or model/"):
        Predictor.load({}, tmp_path)
