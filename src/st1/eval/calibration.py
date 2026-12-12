"""Support-aware threshold calibration with explicit provenance.

Calibration is only ever permitted on inner out-of-fold predictions. Nothing in
this module accepts outer-validation labels: the caller must pass the inner OOF
gold lists and probabilities explicitly, and the returned artifact records the
calibration source.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from st1.constants import LABELS
from st1.eval.metrics import labels_from_probabilities, micro_macro
from st1.train.artifacts import write_json_atomic

THRESHOLD_SCHEMA_VERSION = "st1.thresholds.v1"
_OBJECTIVES = ("micro_f1", "macro_f1", "blend")
_CALIBRATED_ON = ("inner_oof", "deployment_cv", "legacy")
_STATUSES = ("tuned", "fallback_low_support", "fallback_undefined")


def _validate_probabilities(probabilities, n_labels: int) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or values.shape[1] != n_labels:
        raise ValueError(f"Expected (n, {n_labels}) probabilities, got {values.shape}")
    if values.shape[0] == 0:
        raise ValueError("probabilities must contain at least one row")
    if not np.isfinite(values).all():
        raise ValueError("probabilities contain non-finite values")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return values


def _validate_grid(grid: Sequence[float]) -> tuple[float, ...]:
    if grid is None:
        raise ValueError("threshold grid is required")
    values = tuple(float(value) for value in grid)
    if not values:
        raise ValueError("threshold grid must not be empty")
    for value in values:
        if not np.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"threshold must satisfy 0 < threshold <= 1, got {value}")
    return values


def objective_value(
    objective: str,
    gold: Sequence[Sequence[str]],
    probabilities: np.ndarray,
    thresholds: Sequence[float],
) -> float:
    if objective not in _OBJECTIVES:
        raise ValueError(f"unknown objective: {objective!r}")
    pred = labels_from_probabilities(probabilities, thresholds)
    scores = micro_macro(gold, pred)
    if objective == "micro_f1":
        return float(scores["micro_f1"])
    if objective == "macro_f1":
        return float(scores["macro_f1"])
    return float(0.5 * scores["micro_f1"] + 0.5 * scores["macro_f1"])


@dataclass(frozen=True)
class ThresholdCalibration:
    labels: tuple[str, ...]
    thresholds: tuple[float, ...]
    fallback_threshold: float
    objective: str
    min_positives: int
    support: dict[str, int]
    status: dict[str, str]
    calibrated_on: str
    n_rows: int
    score: float

    def to_artifact(self, *, run_id: str | None = None,
                    source_artifact_hashes: dict[str, str] | None = None,
                    candidate: str | None = None,
                    source_folds: Sequence[int] | None = None) -> ThresholdArtifact:
        return ThresholdArtifact(
            schema_version=THRESHOLD_SCHEMA_VERSION,
            labels=self.labels,
            thresholds=self.thresholds,
            fallback_threshold=self.fallback_threshold,
            objective=self.objective,
            min_positives=self.min_positives,
            calibrated_on=self.calibrated_on,
            support=dict(self.support),
            status=dict(self.status),
            calibration_score=float(self.score),
            n_rows=int(self.n_rows),
            run_id=run_id,
            source_artifact_hashes=dict(source_artifact_hashes or {}),
            candidate=candidate,
            source_folds=tuple(int(index) for index in (source_folds or ())),
        )


def calibrate_thresholds(
    gold: Sequence[Sequence[str]],
    probabilities: np.ndarray,
    *,
    grid: Sequence[float],
    fallback_threshold: float = 0.5,
    min_positives: int = 10,
    objective: str = "micro_f1",
    max_passes: int = 2,
    labels: Sequence[str] = LABELS,
    calibrated_on: str = "inner_oof",
) -> ThresholdCalibration:
    """Coordinate ascent on an inner-OOF-only objective.

    Labels with support below ``min_positives`` keep the fallback threshold and
    receive an explicit status. Supports of zero are always reported as
    ``fallback_undefined``. Inputs are never mutated.
    """
    label_tuple = tuple(labels)
    if label_tuple != tuple(LABELS):
        raise ValueError("labels must exactly match the canonical LABELS order")
    if objective not in _OBJECTIVES:
        raise ValueError(f"unknown objective: {objective!r}")
    if calibrated_on not in _CALIBRATED_ON:
        raise ValueError(f"unknown calibration source: {calibrated_on!r}")
    if isinstance(min_positives, bool) or not isinstance(min_positives, int) or min_positives < 0:
        raise ValueError("min_positives must be an integer >= 0")
    if isinstance(max_passes, bool) or not isinstance(max_passes, int) or max_passes < 1:
        raise ValueError("max_passes must be an integer >= 1")
    fallback = float(fallback_threshold)
    if not np.isfinite(fallback) or not 0.0 < fallback <= 1.0:
        raise ValueError("fallback_threshold must satisfy 0 < threshold <= 1")

    values = _validate_probabilities(probabilities, len(label_tuple))
    if len(gold) != values.shape[0]:
        raise ValueError(f"gold has {len(gold)} rows but probabilities has {values.shape[0]}")

    grid_values = _validate_grid(grid)

    support = {
        label: int(sum(1 for row in gold if label in row)) for label in label_tuple
    }

    thresholds = np.full(len(label_tuple), fallback, dtype=float)
    status: dict[str, str] = {}
    for label in label_tuple:
        if support[label] == 0:
            status[label] = "fallback_undefined"
        elif support[label] < max(min_positives, 1):
            status[label] = "fallback_low_support"
        else:
            status[label] = "tuned"

    current_score = objective_value(objective, gold, values, thresholds)

    for _ in range(max_passes):
        changed = False
        for index, label in enumerate(label_tuple):
            if status[label] != "tuned":
                continue
            basis = float(thresholds[index])
            candidates: list[tuple[float, float]] = []
            for candidate in grid_values:
                trial = thresholds.copy()
                trial[index] = candidate
                candidates.append((candidate, objective_value(objective, gold, values, trial)))
            best_score = max(score for _, score in candidates)
            if best_score > current_score + 1e-9:
                tied = [candidate for candidate, score in candidates if score >= best_score - 1e-9]
                chosen = min(tied, key=lambda value: (abs(value - fallback), value))
                if abs(chosen - basis) > 1e-12:
                    thresholds[index] = chosen
                    current_score = best_score
                    changed = True
        if not changed:
            break

    return ThresholdCalibration(
        labels=label_tuple,
        thresholds=tuple(float(value) for value in thresholds),
        fallback_threshold=fallback,
        objective=objective,
        min_positives=int(min_positives),
        support=support,
        status=status,
        calibrated_on=calibrated_on,
        n_rows=int(values.shape[0]),
        score=float(current_score),
    )


@dataclass(frozen=True)
class ThresholdArtifact:
    schema_version: str
    labels: tuple[str, ...]
    thresholds: tuple[float, ...]
    fallback_threshold: float
    objective: str
    min_positives: int
    calibrated_on: str
    support: dict[str, int]
    status: dict[str, str]
    calibration_score: float
    n_rows: int
    run_id: str | None = None
    source_artifact_hashes: dict[str, str] = field(default_factory=dict)
    # Deployment-only provenance. Kept optional so per-fold artifacts written by
    # the frozen nested protocol keep their existing bytes and hashes.
    candidate: str | None = None
    source_folds: tuple[int, ...] = ()

    def to_json(self) -> dict:
        payload = {
            "schema_version": self.schema_version,
            # Legacy loaders read the bare list under "thresholds".
            "thresholds": [float(value) for value in self.thresholds],
            "labels": list(self.labels),
            "fallback_threshold": float(self.fallback_threshold),
            "objective": self.objective,
            # ``micro_f1``/``macro_f1`` are local selection metrics here. The
            # official leaderboard ranking rule is not verified in this repo.
            "local_selection_objective": self.objective,
            "official_leaderboard_objective": "UNVERIFIED",
            "min_positives": int(self.min_positives),
            "calibrated_on": self.calibrated_on,
            "support": {key: int(value) for key, value in self.support.items()},
            "status": dict(self.status),
            "calibration_score": float(self.calibration_score),
            "n_rows": int(self.n_rows),
            "run_id": self.run_id,
            "source_artifact_hashes": dict(self.source_artifact_hashes),
        }
        if self.candidate is not None:
            payload["candidate"] = self.candidate
        if self.source_folds:
            payload["source_folds"] = [int(index) for index in self.source_folds]
        return payload

    @classmethod
    def from_json(cls, payload: dict) -> ThresholdArtifact:
        if not isinstance(payload, dict):
            raise ValueError("threshold artifact must be a JSON object")
        schema_version = payload.get("schema_version")
        if schema_version != THRESHOLD_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported threshold schema version: {schema_version!r}"
            )
        labels = tuple(payload.get("labels", ()))
        if labels != tuple(LABELS):
            raise ValueError("threshold artifact labels do not match the canonical LABELS order")
        raw_thresholds = payload.get("thresholds")
        if not isinstance(raw_thresholds, (list, tuple)) or len(raw_thresholds) != len(labels):
            raise ValueError(
                f"expected {len(labels)} thresholds, got {raw_thresholds!r}"
            )
        thresholds = tuple(float(value) for value in raw_thresholds)
        for value in thresholds:
            if not np.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"threshold must satisfy 0 < threshold <= 1, got {value}")
        fallback = float(payload.get("fallback_threshold", 0.5))
        if not np.isfinite(fallback) or not 0.0 < fallback <= 1.0:
            raise ValueError("fallback_threshold must satisfy 0 < threshold <= 1")
        calibrated_on = payload.get("calibrated_on", "legacy")
        if calibrated_on not in _CALIBRATED_ON:
            raise ValueError(f"unknown calibration source: {calibrated_on!r}")
        status = dict(payload.get("status", {}))
        for value in status.values():
            if value not in _STATUSES:
                raise ValueError(f"unknown threshold status: {value!r}")
        objective = str(payload.get("objective", "micro_f1"))
        if objective not in (*_OBJECTIVES, "legacy"):
            raise ValueError(f"unknown threshold objective: {objective!r}")
        return cls(
            schema_version=schema_version,
            labels=labels,
            thresholds=thresholds,
            fallback_threshold=fallback,
            objective=objective,
            min_positives=int(payload.get("min_positives", 0)),
            calibrated_on=calibrated_on,
            support={key: int(value) for key, value in payload.get("support", {}).items()},
            status=status,
            calibration_score=float(payload.get("calibration_score", 0.0)),
            n_rows=int(payload.get("n_rows", 0)),
            run_id=payload.get("run_id"),
            source_artifact_hashes=dict(payload.get("source_artifact_hashes", {})),
            candidate=payload.get("candidate"),
            source_folds=tuple(int(index) for index in (payload.get("source_folds") or ())),
        )


def _merge_status(statuses: Sequence[str], support: int) -> str:
    """Conservative status for a label after merging several artifacts."""
    if support <= 0:
        return "fallback_undefined"
    if all(status == "tuned" for status in statuses):
        return "tuned"
    return "fallback_low_support"


def median_threshold_artifact(
    artifacts: Sequence[ThresholdArtifact],
    *,
    run_id: str | None = None,
    source_artifact_hashes: dict[str, str] | None = None,
    candidate: str | None = None,
    source_folds: Sequence[int] | None = None,
) -> ThresholdArtifact:
    """Element-wise median of artifacts from one calibration provenance.

    All inputs must share the same calibration source and fixed settings.
    Mixing sources (for example inner OOF and deployment CV) is refused, so the
    merged artifact can never claim a provenance its inputs do not have.
    """
    if not artifacts:
        raise ValueError("at least one threshold artifact is required")
    for artifact in artifacts:
        if artifact.labels != tuple(LABELS):
            raise ValueError("all threshold artifacts must use the canonical LABELS order")

    sources = {artifact.calibrated_on for artifact in artifacts}
    if len(sources) != 1:
        raise ValueError(
            "cannot median artifacts from different calibration sources: "
            f"{sorted(sources)}"
        )
    calibrated_on = sources.pop()

    for field_name in ("fallback_threshold", "objective", "min_positives"):
        values = {getattr(artifact, field_name) for artifact in artifacts}
        if len(values) != 1:
            raise ValueError(
                f"cannot median artifacts with different {field_name}: {sorted(values)}"
            )

    matrix = np.asarray([artifact.thresholds for artifact in artifacts], dtype=float)
    medians = np.median(matrix, axis=0)

    support = {
        label: int(sum(artifact.support.get(label, 0) for artifact in artifacts))
        for label in LABELS
    }
    status = {
        label: _merge_status(
            [artifact.status.get(label, "fallback_undefined") for artifact in artifacts],
            support[label],
        )
        for label in LABELS
    }

    first = artifacts[0]
    return ThresholdArtifact(
        schema_version=THRESHOLD_SCHEMA_VERSION,
        labels=tuple(LABELS),
        thresholds=tuple(float(value) for value in medians),
        fallback_threshold=float(first.fallback_threshold),
        objective=first.objective,
        min_positives=int(first.min_positives),
        calibrated_on=calibrated_on,
        support=support,
        status=status,
        calibration_score=float(np.mean([a.calibration_score for a in artifacts])),
        n_rows=int(sum(a.n_rows for a in artifacts)),
        run_id=run_id,
        source_artifact_hashes=dict(source_artifact_hashes or {}),
        candidate=candidate,
        source_folds=tuple(int(index) for index in (source_folds or ())),
    )


def write_threshold_artifact(path: str | Path, artifact: ThresholdArtifact) -> Path:
    return write_json_atomic(path, artifact.to_json())


def load_threshold_artifact(
    path: str | Path,
    *,
    require_calibrated: bool = False,
) -> ThresholdArtifact:
    """Load and validate a threshold artifact from disk."""
    import json

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(payload, list):
        payload = {"thresholds": payload}
    if not isinstance(payload, dict):
        raise ValueError("threshold artifact must be a JSON object")

    if "schema_version" in payload:
        artifact = ThresholdArtifact.from_json(payload)
    else:
        raw = payload.get("thresholds", payload.get("values"))
        if not isinstance(raw, (list, tuple)) or len(raw) != len(LABELS):
            raise ValueError(
                f"expected {len(LABELS)} legacy thresholds, got {raw!r}"
            )
        thresholds = tuple(float(value) for value in raw)
        for value in thresholds:
            if not np.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"threshold must satisfy 0 < threshold <= 1, got {value}")
        artifact = ThresholdArtifact(
            schema_version=THRESHOLD_SCHEMA_VERSION,
            labels=tuple(LABELS),
            thresholds=thresholds,
            fallback_threshold=0.5,
            objective="legacy",
            min_positives=0,
            calibrated_on="legacy",
            support={label: 0 for label in LABELS},
            status={label: "fallback_low_support" for label in LABELS},
            calibration_score=0.0,
            n_rows=0,
            run_id=None,
            source_artifact_hashes={},
        )

    if require_calibrated and artifact.calibrated_on == "legacy":
        raise ValueError(
            "threshold artifact is a legacy list without calibration provenance; "
            "re-run nested evaluation to produce a calibrated artifact"
        )
    return artifact
