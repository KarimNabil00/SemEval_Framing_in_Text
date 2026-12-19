"""Per-candidate inner training and outer fit/prediction stages."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from st1.constants import LABELS
from st1.ensemble.alignment import validate_probability_matrix
from st1.eval.calibration import calibrate_thresholds, write_threshold_artifact
from st1.eval.metrics import labels_from_probabilities
from st1.eval.reporting import evaluate_predictions
from st1.train.artifacts import (
    sha256_file,
    sha256_json,
    sha256_path,
    write_json_atomic,
    write_parquet_atomic,
)
from st1.zoo.records import prediction_frame, truth_frame


class CandidateStageError(RuntimeError):
    """Structured failure for a single candidate inside one outer fold."""

    def __init__(
        self,
        candidate_id: str,
        stage: str,
        exc: BaseException,
        *,
        inner_fold: int | None = None,
    ) -> None:
        self.candidate_id = str(candidate_id)
        self.stage = str(stage)
        self.inner_fold = inner_fold
        self.error_type = type(exc).__name__
        self.error_message = str(exc)
        self.message = f"{self.error_type}: {self.error_message}"
        location = f"inner fold {inner_fold}, " if inner_fold is not None else ""
        super().__init__(
            f"candidate {candidate_id!r} failed during {stage} ({location}{self.message})"
        )


def failure_record(
    error: CandidateStageError, *, outer_fold: int, config_fingerprint: str, candidate: str
) -> dict[str, Any]:
    return {
        "schema_version": "st1.zoo.candidate_failure.v1",
        "candidate": str(candidate),
        "outer_fold": int(outer_fold),
        "stage": str(error.stage),
        "inner_fold": error.inner_fold,
        "error_type": error.error_type,
        "error": error.error_message,
        "message": error.message,
        "config_fingerprint": str(config_fingerprint),
    }


def write_failure(candidate_dir: str | Path, payload: dict[str, Any]) -> Path:
    return write_json_atomic(Path(candidate_dir) / "failure.json", payload)


def candidate_config_snapshot(
    experiment,
    candidate,
    *,
    outer_fold: int,
    seed: int,
) -> dict[str, Any]:
    training = experiment.training_config(candidate.name)
    return {
        "schema_version": "st1.zoo.candidate_config.v1",
        "candidate": candidate.name,
        "outer_fold": int(outer_fold),
        "seed": int(seed),
        "config_fingerprint": experiment.config_fingerprint,
        "label_order": list(LABELS),
        "training_config": training,
        "resolved_config": experiment.candidate_config(candidate.name),
    }


def train_candidate_inner(
    nested,
    outer,
    inner_splits,
    candidate,
    settings,
    trainer,
    candidate_dir: str | Path,
    *,
    experiment,
    outer_index: int,
    seed: int,
    run_id: str,
) -> dict[str, Any]:
    """Train every inner fold and assemble inner-OOF for one candidate."""
    candidate_dir = Path(candidate_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    training = experiment.training_config(candidate.name)
    write_json_atomic(
        candidate_dir / "candidate_config.json",
        candidate_config_snapshot(
            experiment, candidate, outer_fold=outer_index, seed=seed
        ),
    )

    outer_train_df = nested.frame.iloc[outer.train_idx].reset_index(drop=True)
    n_rows = len(outer_train_df)
    oof = np.zeros((n_rows, len(LABELS)), dtype=float)
    seen = np.zeros(n_rows, dtype=bool)
    inner_assignment = np.full(n_rows, -1, dtype=np.int64)
    best_epochs: list[int] = []
    histories: list[dict[str, Any]] = []
    fold_durations: list[float] = []

    start_total = time.perf_counter()
    for fold_index, split in enumerate(inner_splits):
        fold_dir = candidate_dir / "inner_folds" / f"inner_{fold_index:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_df = outer_train_df.iloc[split.train_idx].reset_index(drop=True)
        val_df = outer_train_df.iloc[split.val_idx].reset_index(drop=True)
        started = time.perf_counter()
        try:
            output = trainer.train_inner(candidate, train_df, val_df, fold_dir)
            probabilities = validate_probability_matrix(
                output.probabilities,
                n_labels=len(LABELS),
                n_rows=len(split.val_idx),
                context=f"candidate {candidate.name!r} inner fold {fold_index}",
            )
            best_epoch = int(output.best_epoch)
            if best_epoch < 1:
                raise ValueError(f"best_epoch must be >= 1, got {best_epoch}")
        except Exception as exc:  # noqa: BLE001 - exact failure reason is recorded
            raise CandidateStageError(
                candidate.name, "inner_training", exc, inner_fold=fold_index
            ) from exc
        elapsed = time.perf_counter() - started
        fold_durations.append(float(elapsed))
        oof[split.val_idx] = probabilities
        seen[split.val_idx] = True
        inner_assignment[split.val_idx] = fold_index
        best_epochs.append(best_epoch)
        histories.append(
            {
                "inner_fold": int(fold_index),
                "best_epoch": best_epoch,
                "ap_metric": output.ap_metric,
                "history": list(output.history),
                "train_row_ids": list(split.train_row_ids),
                "val_row_ids": list(split.val_row_ids),
                "duration_seconds": float(elapsed),
            }
        )
        write_json_atomic(
            fold_dir / "inner_record.json",
            {
                "schema_version": "st1.zoo.inner_fold_record.v1",
                "outer_fold": int(outer_index),
                "inner_fold": int(fold_index),
                "candidate": candidate.name,
                "seed": int(seed),
                "config_fingerprint": experiment.config_fingerprint,
                "best_epoch": best_epoch,
                "ap_metric": output.ap_metric,
                "history": list(output.history),
                "train_row_ids": list(split.train_row_ids),
                "val_row_ids": list(split.val_row_ids),
                "threshold_free_checkpoint_policy": experiment.artifacts_cfg[
                    "checkpoint_policy"
                ],
                "training_config": training,
                "label_order": list(LABELS),
                "duration_seconds": float(elapsed),
            },
        )

    if not seen.all():  # pragma: no cover - defensive
        raise RuntimeError("inner OOF did not cover every outer-training row")

    gold = outer_train_df["labels"].tolist()
    calibration = calibrate_thresholds(
        gold,
        oof,
        grid=settings.calibration_grid,
        fallback_threshold=settings.calibration_fallback_threshold,
        min_positives=settings.calibration_min_positives,
        objective=settings.calibration_objective,
        max_passes=settings.calibration_max_passes,
        labels=LABELS,
        calibrated_on="inner_oof",
    )
    predicted_inner = labels_from_probabilities(oof, calibration.thresholds, LABELS)
    report_inner = evaluate_predictions(gold, predicted_inner)
    placeholder_artifact = calibration.to_artifact(candidate=candidate.name)
    placeholder_id = sha256_json(placeholder_artifact.to_json())

    inner_frame = prediction_frame(
        nested,
        positions=outer.train_idx,
        probabilities=oof,
        thresholds=calibration.thresholds,
        candidate=candidate.name,
        outer_fold=outer_index,
        seed=seed,
        stage="inner_oof",
        inner_fold=inner_assignment,
        threshold_artifact_id=placeholder_id,
    )
    write_parquet_atomic(inner_frame, candidate_dir / "inner_oof.parquet")
    write_parquet_atomic(
        truth_frame(nested, positions=outer.train_idx),
        candidate_dir / "inner_gold.parquet",
    )
    inner_oof_hash = sha256_file(candidate_dir / "inner_oof.parquet")
    threshold_artifact = calibration.to_artifact(
        run_id=str(run_id),
        source_artifact_hashes={"inner_oof.parquet": inner_oof_hash},
        candidate=candidate.name,
    )
    write_threshold_artifact(candidate_dir / "thresholds.json", threshold_artifact)
    threshold_artifact_id = sha256_json(threshold_artifact.to_json())
    write_json_atomic(
        candidate_dir / "inner_history.json",
        {
            "schema_version": "st1.zoo.inner_history.v1",
            "outer_fold": int(outer_index),
            "candidate": candidate.name,
            "seed": int(seed),
            "folds": histories,
        },
    )
    write_json_atomic(
        candidate_dir / "inner_folds.json",
        {
            "schema_version": "st1.zoo.inner_folds.v1",
            "outer_fold": int(outer_index),
            "candidate": candidate.name,
            "folds": [
                {
                    "inner_fold": int(index),
                    "best_epoch": int(best_epochs[index]),
                    "train_row_ids": list(split.train_row_ids),
                    "val_row_ids": list(split.val_row_ids),
                }
                for index, split in enumerate(inner_splits)
            ],
        },
    )
    write_json_atomic(
        candidate_dir / "inner_metrics.json",
        {
            "stage": "inner_selection",
            "outer_fold": int(outer_index),
            "candidate": candidate.name,
            "adaptive_epochs": True,
            "threshold_calibrated_on": "inner_oof",
            "threshold_artifact_id": threshold_artifact_id,
            "calibration_score": float(calibration.score),
            "threshold_status": dict(calibration.status),
            "per_label": report_inner.per_label.to_dict(orient="records"),
            **report_inner.to_dict(),
        },
    )

    if trainer.is_epoch_based(candidate):
        epochs = [epoch for epoch in best_epochs if epoch >= 1]
        fixed_epochs = max(
            int(settings.fixed_epoch_minimum),
            int(round(statistics.median(epochs))),
        )
    else:
        fixed_epochs = 1

    return {
        "candidate": candidate.name,
        "probabilities": oof,
        "gold": gold,
        "inner_fold_assignment": inner_assignment,
        "predicted_inner": predicted_inner,
        "calibration": calibration,
        "threshold_artifact": threshold_artifact.to_json(),
        "threshold_artifact_id": threshold_artifact_id,
        "inner_oof_sha256": inner_oof_hash,
        "inner_metrics": report_inner.to_dict(),
        "inner_per_label": report_inner.per_label.to_dict(orient="records"),
        "best_epochs": best_epochs,
        "histories": histories,
        "fixed_epochs": int(fixed_epochs),
        "duration_seconds": float(time.perf_counter() - start_total),
        "fold_durations_seconds": fold_durations,
        "threshold_status": dict(calibration.status),
        "threshold_support": dict(calibration.support),
    }


def fit_and_predict_outer(
    nested,
    outer,
    candidate,
    trainer,
    *,
    epochs: int,
    candidate_dir: str | Path,
    experiment,
    outer_index: int,
    seed: int,
    thresholds,
    threshold_artifact_id: str,
) -> dict[str, Any]:
    """Fit the fixed-epoch outer model and predict outer validation rows."""
    candidate_dir = Path(candidate_dir)
    outer_fit_dir = candidate_dir / "outer_fit"
    outer_fit_dir.mkdir(parents=True, exist_ok=True)
    outer_train_df = nested.frame.iloc[outer.train_idx].reset_index(drop=True)
    outer_val_positions = np.asarray(outer.val_idx, dtype=np.int64)
    outer_val_df = nested.frame.iloc[outer_val_positions].reset_index(drop=True)

    started = time.perf_counter()
    try:
        handle = trainer.fit_fixed(candidate, outer_train_df, int(epochs), outer_fit_dir)
    except Exception as exc:  # noqa: BLE001
        raise CandidateStageError(candidate.name, "outer_fit", exc) from exc
    fit_seconds = time.perf_counter() - started

    # Outer-validation gold must never reach the trainer/predictor. Context
    # building only needs feature columns; drop every gold-derived column.
    gold_columns = [
        column
        for column in outer_val_df.columns
        if column in {"labels", "n_labels", "is_labeled"}
        or str(column).startswith("label_")
    ]
    prediction_input_df = outer_val_df.drop(columns=gold_columns, errors="ignore")

    started = time.perf_counter()
    try:
        probabilities = validate_probability_matrix(
            trainer.predict_proba(handle, prediction_input_df),
            n_labels=len(LABELS),
            n_rows=len(outer_val_positions),
            context=f"candidate {candidate.name!r} outer prediction",
        )
        model_artifact_id = sha256_path(handle.path)
    except Exception as exc:  # noqa: BLE001
        raise CandidateStageError(candidate.name, "outer_predict", exc) from exc
    predict_seconds = time.perf_counter() - started

    model_path = Path(handle.path)
    try:
        model_path_relative = model_path.resolve().relative_to(candidate_dir.resolve()).as_posix()
    except ValueError:
        model_path_relative = model_path.name
    saved_checkpoint = bool(
        getattr(handle, "saved_checkpoint", False)
        or "checkpoint" in str(getattr(handle, "kind", "")).lower()
    )
    model_reference = {
        "schema_version": "st1.zoo.model_reference.v1",
        "candidate": candidate.name,
        "outer_fold": int(outer_index),
        "seed": int(seed),
        "config_fingerprint": experiment.config_fingerprint,
        "training_config": experiment.training_config(candidate.name),
        "fixed_epochs": int(epochs),
        "model_artifact_id": model_artifact_id,
        "model_kind": str(getattr(handle, "kind", "unknown")),
        "saved_checkpoint": saved_checkpoint,
        "checkpoint_policy": experiment.artifacts_cfg["checkpoint_policy"],
        "model_path_relative": model_path_relative,
        "label_order": list(LABELS),
    }
    write_json_atomic(candidate_dir / "model_reference.json", model_reference)

    frame = prediction_frame(
        nested,
        positions=outer_val_positions,
        probabilities=probabilities,
        thresholds=thresholds,
        candidate=candidate.name,
        outer_fold=outer_index,
        seed=seed,
        stage="outer_prediction",
        inner_fold=-1,
        threshold_artifact_id=threshold_artifact_id,
        model_artifact_id=model_artifact_id,
    )
    write_parquet_atomic(frame, candidate_dir / "outer_prediction.parquet")
    return {
        "probabilities": probabilities,
        "frame": frame,
        "predicted_outer": labels_from_probabilities(probabilities, thresholds, LABELS),
        "model_artifact_id": model_artifact_id,
        "model_kind": str(getattr(handle, "kind", "unknown")),
        "model_path_relative": model_path_relative,
        "saved_checkpoint": saved_checkpoint,
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
        "duration_seconds": float(fit_seconds + predict_seconds),
    }


def load_json_if_exists(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "CandidateStageError",
    "candidate_config_snapshot",
    "failure_record",
    "fit_and_predict_outer",
    "load_json_if_exists",
    "train_candidate_inner",
    "write_failure",
]
