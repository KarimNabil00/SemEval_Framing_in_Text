from __future__ import annotations

import json

import numpy as np
import pytest

from st1.constants import LABELS
from st1.eval.calibration import (
    THRESHOLD_SCHEMA_VERSION,
    ThresholdArtifact,
    calibrate_thresholds,
    load_threshold_artifact,
    median_threshold_artifact,
    objective_value,
    write_threshold_artifact,
)


def _support_gold() -> list[list[str]]:
    """20 rows: label 0 in 12, label 1 in 3, no other label anywhere."""
    gold: list[list[str]] = []
    for index in range(20):
        labels: list[str] = []
        if index < 12:
            labels.append(LABELS[0])
        if index < 3:
            labels.append(LABELS[1])
        gold.append(labels)
    return gold


def _uniform_probabilities(value: float = 0.5) -> np.ndarray:
    return np.full((20, len(LABELS)), value, dtype=float)


def test_support_below_minimum_falls_back_with_explicit_status():
    calibration = calibrate_thresholds(
        _support_gold(),
        _uniform_probabilities(),
        grid=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        min_positives=10,
    )
    assert calibration.support[LABELS[0]] == 12
    assert calibration.support[LABELS[1]] == 3
    assert calibration.support[LABELS[2]] == 0
    assert calibration.status[LABELS[0]] == "tuned"
    assert calibration.status[LABELS[1]] == "fallback_low_support"
    assert calibration.status[LABELS[2]] == "fallback_undefined"
    assert calibration.thresholds[1] == pytest.approx(0.5)
    assert calibration.thresholds[2] == pytest.approx(0.5)
    assert calibration.calibrated_on == "inner_oof"


def test_min_positives_zero_tunes_any_supported_label():
    calibration = calibrate_thresholds(
        _support_gold(),
        _uniform_probabilities(),
        grid=[0.1, 0.5],
        min_positives=0,
    )
    assert calibration.status[LABELS[0]] == "tuned"
    assert calibration.status[LABELS[1]] == "tuned"
    assert calibration.status[LABELS[2]] == "fallback_undefined"


def test_coordinate_ascent_moves_a_separable_threshold():
    probabilities = np.full((20, len(LABELS)), 0.05, dtype=float)
    probabilities[:12, 0] = 0.9
    gold = [[LABELS[0]] if index < 12 else [] for index in range(20)]
    calibration = calibrate_thresholds(
        gold,
        probabilities,
        grid=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        fallback_threshold=0.95,
        min_positives=10,
    )
    assert calibration.thresholds[0] == pytest.approx(0.8)
    assert calibration.score == pytest.approx(1.0)
    assert calibration.n_rows == 20


def test_calibration_does_not_mutate_inputs():
    probabilities = _uniform_probabilities()
    before = probabilities.copy()
    gold = _support_gold()
    calibrate_thresholds(gold, probabilities, grid=[0.2, 0.5])
    np.testing.assert_array_equal(probabilities, before)
    assert gold == _support_gold()


def test_objective_value_uses_official_binarisation():
    gold = [["Economic"], []]
    probabilities = np.zeros((2, len(LABELS)), dtype=float)
    probabilities[0, 3] = 0.9
    assert objective_value("micro_f1", gold, probabilities, [0.5] * len(LABELS)) == pytest.approx(1.0)
    assert objective_value("macro_f1", gold, probabilities, [0.5] * len(LABELS)) == pytest.approx(1.0)
    assert objective_value("blend", gold, probabilities, [0.5] * len(LABELS)) == pytest.approx(1.0)


def test_objective_value_rejects_unknown_objective():
    with pytest.raises(ValueError, match="unknown objective"):
        objective_value("accuracy", [["Economic"]], np.ones((1, len(LABELS))), [0.5] * len(LABELS))


def test_calibration_validates_labels_and_probabilities():
    gold = _support_gold()
    with pytest.raises(ValueError, match="canonical LABELS"):
        calibrate_thresholds(gold, _uniform_probabilities(), grid=[0.5], labels=LABELS[:-1])
    with pytest.raises(ValueError, match="Expected"):
        calibrate_thresholds(gold, np.ones((20, 3)), grid=[0.5])
    with pytest.raises(ValueError, match="at least one row"):
        calibrate_thresholds([], np.zeros((0, len(LABELS))), grid=[0.5])
    invalid = _uniform_probabilities()
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_thresholds(gold, invalid, grid=[0.5])
    invalid = _uniform_probabilities()
    invalid[0, 0] = 1.2
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibrate_thresholds(gold, invalid, grid=[0.5])
    with pytest.raises(ValueError, match="rows"):
        calibrate_thresholds(gold[:-1], _uniform_probabilities(), grid=[0.5])


def test_calibration_validates_grid_and_options():
    gold = _support_gold()
    probabilities = _uniform_probabilities()
    with pytest.raises(ValueError, match="grid must not be empty"):
        calibrate_thresholds(gold, probabilities, grid=[])
    with pytest.raises(ValueError, match="0 < threshold <= 1"):
        calibrate_thresholds(gold, probabilities, grid=[0.0])
    with pytest.raises(ValueError, match="unknown calibration source"):
        calibrate_thresholds(gold, probabilities, grid=[0.5], calibrated_on="outer_val")
    with pytest.raises(ValueError, match="min_positives"):
        calibrate_thresholds(gold, probabilities, grid=[0.5], min_positives=True)
    with pytest.raises(ValueError, match="max_passes"):
        calibrate_thresholds(gold, probabilities, grid=[0.5], max_passes=0)


def _artifact(thresholds: tuple[float, ...] | None = None) -> ThresholdArtifact:
    values = thresholds or tuple(0.5 for _ in LABELS)
    return ThresholdArtifact(
        schema_version=THRESHOLD_SCHEMA_VERSION,
        labels=tuple(LABELS),
        thresholds=values,
        fallback_threshold=0.5,
        objective="micro_f1",
        min_positives=10,
        calibrated_on="inner_oof",
        support={label: 5 for label in LABELS},
        status={label: "fallback_low_support" for label in LABELS},
        calibration_score=0.5,
        n_rows=20,
        run_id="run",
        source_artifact_hashes={"inner_oof.parquet": "abc"},
    )


def test_artifact_round_trips_through_json(tmp_path):
    original = _artifact(tuple([0.1] * 7 + [0.9] * 7))
    path = write_threshold_artifact(tmp_path / "thresholds.json", original)
    assert path.exists()

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["thresholds"] == list(original.thresholds)
    assert payload["local_selection_objective"] == "micro_f1"
    assert payload["official_leaderboard_objective"] == "UNVERIFIED"
    assert "official_objective" not in payload
    loaded = load_threshold_artifact(path)
    assert loaded == original
    assert load_threshold_artifact(path, require_calibrated=True) == original


def test_require_calibrated_rejects_legacy_lists(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps([0.5] * len(LABELS)), encoding="utf-8")
    legacy = load_threshold_artifact(path)
    assert legacy.calibrated_on == "legacy"
    assert legacy.objective == "legacy"
    with pytest.raises(ValueError, match="legacy"):
        load_threshold_artifact(path, require_calibrated=True)


def test_load_rejects_missing_and_malformed_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_threshold_artifact(tmp_path / "missing.json")

    bad = _artifact().to_json()
    bad["schema_version"] = "st1.thresholds.v0"
    with pytest.raises(ValueError, match="schema version"):
        ThresholdArtifact.from_json(bad)

    bad = _artifact().to_json()
    bad["labels"] = list(reversed(bad["labels"]))
    with pytest.raises(ValueError, match="canonical LABELS"):
        ThresholdArtifact.from_json(bad)

    bad = _artifact().to_json()
    bad["thresholds"] = [0.5] * (len(LABELS) - 1)
    with pytest.raises(ValueError, match="expected 14 thresholds"):
        ThresholdArtifact.from_json(bad)

    bad = _artifact().to_json()
    bad["thresholds"] = [0.0] * len(LABELS)
    with pytest.raises(ValueError, match="0 < threshold <= 1"):
        ThresholdArtifact.from_json(bad)

    bad = _artifact().to_json()
    bad["objective"] = "accuracy"
    with pytest.raises(ValueError, match="objective"):
        ThresholdArtifact.from_json(bad)

    bad = _artifact().to_json()
    bad["status"] = {LABELS[0]: "optimised"}
    with pytest.raises(ValueError, match="status"):
        ThresholdArtifact.from_json(bad)


def test_median_artifact_is_elementwise_median():
    first = _artifact(tuple([0.2] * len(LABELS)))
    second = _artifact(tuple([0.4] * len(LABELS)))
    merged = median_threshold_artifact([first, second], run_id="merged")
    assert merged.thresholds == pytest.approx(tuple([0.3] * len(LABELS)))
    assert merged.calibrated_on == "inner_oof"
    assert merged.run_id == "merged"


def test_median_artifact_requires_artifacts():
    with pytest.raises(ValueError, match="at least one"):
        median_threshold_artifact([])
