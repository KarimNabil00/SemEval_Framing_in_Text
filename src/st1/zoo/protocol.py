"""Leakage-safe Model Zoo (Phase A) + ensemble (Phase B) orchestration."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from st1.constants import LABELS
from st1.ensemble.alignment import (
    align_prediction_frames,
    validate_prediction_frame_for_ensemble,
)
from st1.ensemble.diagnostics import (
    compare_ensemble_to_models,
    diversity_report,
    model_metric_summary,
)
from st1.ensemble.selection import (
    evaluate_frozen_ensemble,
    freeze_decision,
    select_ensemble_decision,
    verify_frozen_decision,
)
from st1.eval.calibration import load_threshold_artifact
from st1.eval.reporting import evaluate_predictions
from st1.train.artifacts import (
    ArtifactMismatchError,
    load_json,
    sha256_file,
    sha256_json,
    write_json_atomic,
    write_parquet_atomic,
)
from st1.train.nested import (
    NestedAuditError,
    _audit_to_dict,
    build_inner_splits,
    build_outer_splits,
    prepare_nested_data,
)
from st1.utils.logging import get_logger
from st1.zoo.artifacts import (
    STATE_SCHEMA_VERSION,
    build_manifest,
    check_runtime_compatibility,
    collect_environment,
    package_artifacts,
    utc_now,
    verify_final_packaging,
    verify_run_manifest,
    write_checksums,
)
from st1.zoo.config import ZooExperiment, detect_runtime, zoo_source_fingerprint
from st1.zoo.records import (
    decision_summary,
    hash_tree,
    normalize_prediction_frame,
    normalize_truth_frame,
    per_label_rows,
    prediction_frame,
    safe_bootstrap,
    safe_name,
    split_hash,
    split_manifest_frame,
    truth_frame,
    verify_file_hashes,
)
from st1.zoo.stages import (
    CandidateStageError,
    failure_record,
    fit_and_predict_outer,
    train_candidate_inner,
    write_failure,
)
from st1.zoo.trainer import ZooTrainer

log = get_logger("st1.zoo.protocol")

FOLD_META_SCHEMA_VERSION = "st1.zoo.fold_meta.v1"
FOLD_ERROR_SCHEMA_VERSION = "st1.zoo.fold_error.v1"


class ZooProtocolError(RuntimeError):
    """Raised when the experiment cannot continue after recording a failure."""


@dataclass
class ZooRunResult:
    run_dir: Path
    manifest_path: Path
    summary_path: Path
    report_path: Path
    summary: dict[str, Any]
    dry_run: bool = False


def _relative(run_dir: Path, path: Path) -> str:
    return str(Path(path).resolve().relative_to(Path(run_dir).resolve())).replace("\\", "/")


def _fold_dir(run_dir: Path, outer_index: int) -> Path:
    return Path(run_dir) / "outer" / f"outer_{outer_index:02d}"


def _candidate_dir(fold_dir: Path, candidate_id: str) -> Path:
    return Path(fold_dir) / "candidates" / safe_name(candidate_id)


def _fold_key(outer_index: int) -> str:
    return f"outer_{outer_index:02d}"


def _base_candidate_record(candidate_id: str) -> dict[str, Any]:
    return {
        "candidate": str(candidate_id),
        "status": "failed",
        "inner_status": "failed",
        "inner_failed_stage": None,
        "failed_stage": None,
        "error_type": None,
        "error": None,
        "inner_fold": None,
        "fixed_epochs": None,
        "best_epochs": None,
        "inner_metrics": None,
        "outer_metrics": None,
        "thresholds": None,
        "threshold_status": None,
        "threshold_support": None,
        "threshold_artifact_id": None,
        "inner_oof_sha256": None,
        "model_artifact_id": None,
        "model_kind": None,
        "model_path_relative": None,
        "saved_checkpoint": False,
        "duration_seconds": {"inner": None, "outer": None},
    }


def _apply_failure(record: dict[str, Any], failure: dict[str, Any]) -> None:
    record.update(
        {
            "status": "failed",
            "failed_stage": failure["stage"],
            "error_type": failure["error_type"],
            "error": failure["error"],
            "inner_fold": failure.get("inner_fold"),
        }
    )
    if failure["stage"] == "inner_training" or record.get("inner_status") != "trained":
        record["inner_status"] = "failed"
        record["inner_failed_stage"] = failure["stage"]


def _load_or_init_state(
    run_dir: Path,
    *,
    run_id: str,
    config_fingerprint: str,
    source_fingerprint: str,
    dataset_hash: str,
    split_hash_value: str,
    candidates_hash: str,
    seed: int,
    run_identity: str,
    resume: bool,
) -> dict[str, Any]:
    state_path = run_dir / "state.json"
    if state_path.exists():
        state = load_json(state_path)
        if not resume:
            raise ArtifactMismatchError(
                f"{state_path} exists; pass --resume or use a new run directory"
            )
        expected = {
            "run_id": run_id,
            "config_fingerprint": config_fingerprint,
            "source_fingerprint": source_fingerprint,
            "dataset_hash": dataset_hash,
            "split_hash": split_hash_value,
            "candidates_hash": candidates_hash,
            "seed": int(seed),
            "run_identity": run_identity,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ArtifactMismatchError(
                    f"cannot resume: {key} changed (expected {value!r}, found {state.get(key)!r})"
                )
        return state
    if resume:
        existing = [path for path in run_dir.iterdir() if path.name != "__pycache__"]
        if existing:
            raise ArtifactMismatchError(
                "cannot resume: state.json is missing from a non-empty run directory"
            )
        log.warning("--resume requested but no state.json exists; starting a new run")
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "run_id": run_id,
        "config_fingerprint": config_fingerprint,
        "source_fingerprint": source_fingerprint,
        "dataset_hash": dataset_hash,
        "split_hash": split_hash_value,
        "candidates_hash": candidates_hash,
        "seed": int(seed),
        "run_identity": run_identity,
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "status": "running",
        "completed_outer": [],
        "fold_meta_sha256": {},
        "last_error": None,
    }


def _write_state(run_dir: Path, state: dict[str, Any]) -> None:
    state["updated_at_utc"] = utc_now()
    write_json_atomic(Path(run_dir) / "state.json", state)


def _expected_train_ids(nested, outer) -> list[str]:
    return nested.frame.iloc[outer.train_idx]["row_id"].astype(str).tolist()


def _expected_val_ids(nested, outer) -> list[str]:
    return nested.frame.iloc[outer.val_idx]["row_id"].astype(str).tolist()


def _validate_scope_frame(
    frame: pd.DataFrame,
    *,
    nested,
    outer,
    outer_index: int,
    seed: int,
    stage: str,
    candidate: str,
    inner_splits=None,
) -> np.ndarray:
    probabilities = validate_prediction_frame_for_ensemble(
        frame,
        labels=LABELS,
        context=f"{candidate!r} {stage} outer={outer_index}",
        require_label_order_column=True,
    )
    expected_ids = (
        _expected_train_ids(nested, outer)
        if stage == "inner_oof"
        else _expected_val_ids(nested, outer)
    )
    actual_ids = frame["row_id"].astype(str).tolist()
    if actual_ids != expected_ids:
        if set(actual_ids) == set(expected_ids):
            raise ValueError(f"{candidate!r} {stage}: sample ID order differs from split")
        raise ValueError(f"{candidate!r} {stage}: sample IDs do not match split")
    if not (frame["outer_fold"] == int(outer_index)).all():
        raise ValueError(f"{candidate!r} {stage}: wrong outer fold")
    if not (frame["seed"] == int(seed)).all():
        raise ValueError(f"{candidate!r} {stage}: wrong seed")
    if not (frame["stage"] == stage).all():
        raise ValueError(f"{candidate!r} {stage}: wrong stage label")
    if not (frame["candidate"].astype(str) == str(candidate)).all():
        raise ValueError(f"{candidate!r} {stage}: wrong candidate label")
    if stage == "inner_oof":
        if frame["inner_fold"].isna().any():
            raise ValueError(f"{candidate!r} inner_oof: missing inner fold assignment")
        observed = {int(value) for value in frame["inner_fold"].dropna().unique()}
        if inner_splits is None or observed != set(range(len(inner_splits))):
            raise ValueError(f"{candidate!r} inner_oof: wrong inner fold set")
        for inner_index, split in enumerate(inner_splits):
            expected = set(outer.train_row_ids[int(pos)] for pos in split.val_idx)
            actual = set(
                frame.loc[frame["inner_fold"] == inner_index, "row_id"].astype(str).tolist()
            )
            if actual != expected:
                raise ValueError(
                    f"{candidate!r} inner_oof: inner fold {inner_index} coverage mismatch"
                )
    else:
        if not frame["inner_fold"].isna().all():
            raise ValueError(f"{candidate!r} {stage}: outer rows must not record inner folds")
    return probabilities


def _write_fold_error(fold_dir: Path, *, outer_fold: int, stage: str, exc: BaseException, config_fingerprint: str) -> None:
    write_json_atomic(
        Path(fold_dir) / "fold_error.json",
        {
            "schema_version": FOLD_ERROR_SCHEMA_VERSION,
            "outer_fold": int(outer_fold),
            "stage": str(stage),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "config_fingerprint": str(config_fingerprint),
            "time_utc": utc_now(),
        },
    )


def _run_fold(
    *,
    run_dir: Path,
    nested,
    outer,
    inner_splits_i,
    outer_index: int,
    seed: int,
    experiment: ZooExperiment,
    trainer,
    run_id: str,
    source_fingerprint: str,
) -> dict[str, Any]:
    fold_dir = _fold_dir(run_dir, outer_index)
    fold_dir.mkdir(parents=True, exist_ok=True)
    (fold_dir / "ensemble").mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(
        truth_frame(nested, positions=outer.train_idx), fold_dir / "inner_truth.parquet"
    )

    candidate_records: dict[str, dict[str, Any]] = {}
    failed: list[dict[str, Any]] = []
    inner_results: dict[str, dict[str, Any]] = {}
    inner_frames: dict[str, pd.DataFrame] = {}
    per_label_all: list[dict[str, Any]] = []
    expected_train_ids = _expected_train_ids(nested, outer)
    expected_val_ids = _expected_val_ids(nested, outer)
    outer_train_df = nested.frame.iloc[outer.train_idx].reset_index(drop=True)
    inner_gold = outer_train_df["labels"].tolist()

    for candidate in experiment.candidates:
        cid = candidate.name
        cdir = _candidate_dir(fold_dir, cid)
        record = _base_candidate_record(cid)
        candidate_records[cid] = record
        try:
            result = train_candidate_inner(
                nested,
                outer,
                inner_splits_i,
                candidate,
                experiment.nested_settings,
                trainer,
                cdir,
                experiment=experiment,
                outer_index=outer_index,
                seed=seed,
                run_id=run_id,
            )
            inner_frame = normalize_prediction_frame(
                pd.read_parquet(cdir / "inner_oof.parquet")
            )
            _validate_scope_frame(
                inner_frame,
                nested=nested,
                outer=outer,
                outer_index=outer_index,
                seed=seed,
                stage="inner_oof",
                candidate=cid,
                inner_splits=inner_splits_i,
            )
        except Exception as exc:  # noqa: BLE001 - record exact reason per candidate
            stage_error = (
                exc
                if isinstance(exc, CandidateStageError)
                else CandidateStageError(cid, "inner_postprocess", exc)
            )
            failure = failure_record(
                stage_error,
                outer_fold=outer_index,
                config_fingerprint=experiment.config_fingerprint,
                candidate=cid,
            )
            write_failure(cdir, failure)
            _apply_failure(record, failure)
            failed.append(failure)
            log.warning("outer %d: %s", outer_index, stage_error)
            continue

        inner_results[cid] = result
        inner_frames[cid] = inner_frame
        record.update(
            {
                "status": "inner_trained",
                "inner_status": "trained",
                "inner_failed_stage": None,
                "failed_stage": None,
                "error_type": None,
                "error": None,
                "inner_fold": None,
                "fixed_epochs": int(result["fixed_epochs"]),
                "best_epochs": list(result["best_epochs"]),
                "inner_metrics": dict(result["inner_metrics"]),
                "thresholds": [float(value) for value in result["calibration"].thresholds],
                "threshold_status": dict(result["threshold_status"]),
                "threshold_support": dict(result["threshold_support"]),
                "threshold_artifact_id": result["threshold_artifact_id"],
                "inner_oof_sha256": result["inner_oof_sha256"],
                "duration_seconds": {
                    "inner": float(result["duration_seconds"]),
                    "outer": None,
                },
            }
        )
        per_label_all.extend(
            per_label_rows(
                result["gold"],
                result["predicted_inner"],
                stage="inner_oof_model",
                entity=cid,
                outer_fold=outer_index,
            )
        )

    if inner_frames:
        align_prediction_frames(
            inner_frames,
            expected_row_ids=expected_train_ids,
            labels=LABELS,
        )
    inner_probs_by_model = {
        cid: inner_results[cid]["probabilities"] for cid in sorted(inner_results)
    }
    try:
        raw_decision = select_ensemble_decision(
            inner_gold,
            inner_probs_by_model,
            settings=experiment.ensemble_settings,
            labels=LABELS,
        )
    except Exception as exc:  # noqa: BLE001 - persist fold error before raising
        _write_fold_error(
            fold_dir,
            outer_fold=outer_index,
            stage="ensemble_selection",
            exc=exc,
            config_fingerprint=experiment.config_fingerprint,
        )
        raise

    inner_fingerprint = sha256_json(
        {
            cid: sha256_file(_candidate_dir(fold_dir, cid) / "inner_oof.parquet")
            for cid in sorted(inner_results)
        }
    )
    frozen = freeze_decision(
        raw_decision,
        outer_fold=outer_index,
        inner_fingerprint=inner_fingerprint,
        config_fingerprint=experiment.config_fingerprint,
    )
    verify_frozen_decision(frozen)
    write_json_atomic(fold_dir / "decision.json", frozen)
    selected_models = [str(model) for model in frozen["models"]]

    outer_frames: dict[str, pd.DataFrame] = {}
    outer_arrays: dict[str, np.ndarray] = {}
    for candidate in experiment.candidates:
        cid = candidate.name
        if cid not in inner_results:
            continue
        cdir = _candidate_dir(fold_dir, cid)
        record = candidate_records[cid]
        result = inner_results[cid]
        try:
            outer_result = fit_and_predict_outer(
                nested,
                outer,
                candidate,
                trainer,
                epochs=int(result["fixed_epochs"]),
                candidate_dir=cdir,
                experiment=experiment,
                outer_index=outer_index,
                seed=seed,
                thresholds=result["calibration"].thresholds,
                threshold_artifact_id=result["threshold_artifact_id"],
            )
            outer_frame = normalize_prediction_frame(
                pd.read_parquet(cdir / "outer_prediction.parquet")
            )
            _validate_scope_frame(
                outer_frame,
                nested=nested,
                outer=outer,
                outer_index=outer_index,
                seed=seed,
                stage="outer_prediction",
                candidate=cid,
            )
        except Exception as exc:  # noqa: BLE001
            stage_error = (
                exc
                if isinstance(exc, CandidateStageError)
                else CandidateStageError(cid, "outer_postprocess", exc)
            )
            failure = failure_record(
                stage_error,
                outer_fold=outer_index,
                config_fingerprint=experiment.config_fingerprint,
                candidate=cid,
            )
            write_failure(cdir, failure)
            _apply_failure(record, failure)
            failed.append(failure)
            log.warning("outer %d: %s", outer_index, stage_error)
            if cid in selected_models:
                _write_fold_error(
                    fold_dir,
                    outer_fold=outer_index,
                    stage="outer_selected_candidate_failure",
                    exc=stage_error,
                    config_fingerprint=experiment.config_fingerprint,
                )
                raise ZooProtocolError(
                    f"outer fold {outer_index}: frozen ensemble selected {cid!r}, "
                    f"which failed during {stage_error.stage}: {stage_error.message}"
                ) from exc
            continue

        outer_frames[cid] = outer_frame
        outer_arrays[cid] = outer_result["probabilities"]
        record.update(
            {
                "status": "trained",
                "failed_stage": None,
                "error_type": None,
                "error": None,
                "inner_fold": None,
                "duration_seconds": {
                    "inner": float(result["duration_seconds"]),
                    "outer": float(outer_result["duration_seconds"]),
                },
                "model_artifact_id": outer_result["model_artifact_id"],
                "model_kind": outer_result["model_kind"],
                "model_path_relative": outer_result["model_path_relative"],
                "saved_checkpoint": bool(outer_result["saved_checkpoint"]),
            }
        )

    missing_selected = [model for model in selected_models if model not in outer_frames]
    if missing_selected:
        error = ZooProtocolError(
            f"outer fold {outer_index}: missing outer predictions for selected models "
            f"{missing_selected}"
        )
        _write_fold_error(
            fold_dir,
            outer_fold=outer_index,
            stage="ensemble_outer_alignment",
            exc=error,
            config_fingerprint=experiment.config_fingerprint,
        )
        raise error

    _, aligned_outer, _ = align_prediction_frames(
        {cid: outer_frames[cid] for cid in selected_models},
        expected_row_ids=expected_val_ids,
        labels=LABELS,
    )
    ensemble_probs, ensemble_predicted = evaluate_frozen_ensemble(
        frozen, aligned_outer, labels=LABELS
    )
    ensemble_frame = prediction_frame(
        nested,
        positions=outer.val_idx,
        probabilities=ensemble_probs,
        thresholds=frozen["thresholds"],
        candidate="ensemble",
        outer_fold=outer_index,
        seed=seed,
        stage="outer_ensemble_prediction",
        inner_fold=-1,
        threshold_artifact_id=sha256_json(frozen["threshold_artifact"]),
        model_artifact_id=str(frozen["decision_hash"]),
    )
    if ensemble_frame["predicted_labels"].tolist() != ensemble_predicted:
        raise ZooProtocolError("ensemble prediction frame disagrees with frozen decision")
    write_parquet_atomic(
        ensemble_frame, fold_dir / "ensemble" / "ensemble_outer.parquet"
    )
    write_json_atomic(
        fold_dir / "ensemble" / "ensemble_weights.json",
        {
            "outer_fold": outer_index,
            "models": selected_models,
            "weights": dict(frozen["weights"]),
            "normalize_weights": bool(frozen.get("normalize_weights", True)),
            "weight_constraints": dict(frozen.get("weight_constraints", {})),
            "decision_hash": frozen["decision_hash"],
            "frozen_before_outer_predictions": True,
        },
    )
    write_json_atomic(
        fold_dir / "ensemble" / "ensemble_thresholds.json",
        {
            "outer_fold": outer_index,
            "labels": list(LABELS),
            "threshold_artifact": dict(frozen["threshold_artifact"]),
            "decision_hash": frozen["decision_hash"],
        },
    )

    # ---- Only now, after every outer prediction artifact is frozen, read gold ----
    write_parquet_atomic(
        truth_frame(nested, positions=outer.val_idx),
        fold_dir / "validation_truth.parquet",
    )
    gold = nested.frame.iloc[outer.val_idx]["labels"].tolist()
    groups = nested.groups[outer.val_idx]
    ensemble_report = evaluate_predictions(gold, ensemble_frame["predicted_labels"].tolist())
    ensemble_bootstrap = safe_bootstrap(
        gold,
        ensemble_frame["predicted_labels"].tolist(),
        groups,
        experiment.nested_settings,
    )
    per_label_all.extend(
        per_label_rows(
            gold,
            ensemble_frame["predicted_labels"].tolist(),
            stage="outer_ensemble",
            entity="ensemble",
            outer_fold=outer_index,
        )
    )

    model_outer_summary: dict[str, dict[str, Any]] = {}
    for cid in sorted(outer_frames):
        cdir = _candidate_dir(fold_dir, cid)
        predicted = outer_frames[cid]["predicted_labels"].tolist()
        report = evaluate_predictions(gold, predicted)
        outer_metrics = {
            "schema_version": "st1.zoo.candidate_outer_metrics.v1",
            "stage": "outer_nested_model",
            "outer_fold": outer_index,
            "candidate": cid,
            "evaluation_context": "outer_validation_inner_calibrated",
            "threshold_calibrated_on": "inner_oof",
            "fixed_epochs": candidate_records[cid]["fixed_epochs"],
            "model_artifact_id": candidate_records[cid]["model_artifact_id"],
            **report.to_dict(),
        }
        write_json_atomic(cdir / "outer_metrics.json", outer_metrics)
        candidate_records[cid]["outer_metrics"] = report.to_dict()
        model_outer_summary[cid] = {
            "micro_f1": float(report.micro_f1),
            "macro_f1": float(report.macro_f1),
            "macro_f1_defined": float(report.macro_f1_defined),
            "n_examples": int(report.n_examples),
        }
        report.per_label.to_csv(cdir / "per_label_outer.csv", index=False)
        per_label_all.extend(
            per_label_rows(
                gold,
                predicted,
                stage="outer_model",
                entity=cid,
                outer_fold=outer_index,
            )
        )

    thresholds_by_model = {
        cid: candidate_records[cid]["thresholds"] for cid in sorted(outer_frames)
    }
    diagnostics = {
        "schema_version": "st1.zoo.diagnostics.v1",
        "outer_fold": outer_index,
        "stage": "outer_validation_diagnostics",
        "diversity": diversity_report(
            {cid: outer_arrays[cid] for cid in sorted(outer_frames)},
            {
                cid: outer_frames[cid]["predicted_labels"].tolist()
                for cid in sorted(outer_frames)
            },
            gold=gold,
            labels=LABELS,
        ),
        "model_metrics": model_metric_summary(
            gold,
            {cid: outer_arrays[cid] for cid in sorted(outer_frames)},
            thresholds_by_model,
            labels=LABELS,
        ),
        "ensemble_vs_models": compare_ensemble_to_models(
            {
                "micro_f1": float(ensemble_report.micro_f1),
                "macro_f1": float(ensemble_report.macro_f1),
            },
            model_outer_summary,
        ),
        "error_overlap": "see diversity.pairwise error_jaccard / both_wrong_count",
        "candidate_failures": failed,
    }
    write_json_atomic(fold_dir / "ensemble" / "diagnostics.json", diagnostics)

    fold_metrics = {
        "schema_version": "st1.zoo.fold_metrics.v1",
        "stage": "outer_nested_ensemble",
        "evaluation_context": "outer_validation_frozen_ensemble",
        "outer_fold": int(outer_index),
        "seed": int(seed),
        "label_order": list(LABELS),
        "inner_valid_candidates": sorted(inner_results),
        "valid_candidates": sorted(outer_frames),
        "failed_candidates": failed,
        "decision": decision_summary(frozen),
        "ensemble": {
            "stage": "outer_nested_ensemble",
            "outer_fold": int(outer_index),
            "threshold_calibrated_on": "inner_oof",
            "decision_hash": frozen["decision_hash"],
            **ensemble_report.to_dict(),
            "bootstrap": ensemble_bootstrap,
        },
        "models": model_outer_summary,
        "diagnostics": diagnostics,
        "candidate_records": candidate_records,
        "overall_ensemble_stage_note": (
            "outer-fold validation metrics use frozen inner-selected decisions; "
            "not an official leaderboard evaluation"
        ),
    }
    write_json_atomic(fold_dir / "fold_metrics.json", fold_metrics)
    pd.DataFrame(per_label_all).to_csv(
        fold_dir / "per_label_metrics.csv", index=False
    )

    fold_meta = {
        "schema_version": FOLD_META_SCHEMA_VERSION,
        "outer_fold": int(outer_index),
        "config_fingerprint": experiment.config_fingerprint,
        "source_fingerprint": source_fingerprint,
        "seed": int(seed),
        "inner_fingerprint": inner_fingerprint,
        "decision_hash": str(frozen["decision_hash"]),
        "inner_valid_candidates": sorted(inner_results),
        "valid_candidates": sorted(outer_frames),
        "failed_candidates": failed,
        "candidate_records": candidate_records,
        "artifact_hashes": hash_tree(fold_dir, exclude={"fold_meta.json"}),
        "completed_at_utc": utc_now(),
    }
    write_json_atomic(fold_dir / "fold_meta.json", fold_meta)

    return {
        "outer_fold": int(outer_index),
        "fold_dir": fold_dir,
        "decision": frozen,
        "inner_fingerprint": inner_fingerprint,
        "candidate_records": candidate_records,
        "failed_candidates": failed,
        "inner_valid_candidates": sorted(inner_results),
        "valid_candidates": sorted(outer_frames),
        "ensemble_frame": ensemble_frame,
        "candidate_outer_frames": outer_frames,
        "fold_metrics": fold_metrics,
        "per_label_rows": per_label_all,
        "fold_meta": fold_meta,
    }


def _load_reusable_fold(
    *,
    run_dir: Path,
    state: dict[str, Any],
    outer_index: int,
    nested,
    outer,
    inner_splits_i,
    experiment: ZooExperiment,
    seed: int,
    source_fingerprint: str,
) -> dict[str, Any] | None:
    key = _fold_key(outer_index)
    fold_dir = _fold_dir(run_dir, outer_index)
    meta_path = fold_dir / "fold_meta.json"
    if key not in state.get("completed_outer", []):
        return None
    if not meta_path.is_file():
        log.warning("outer fold %d cannot be reused: missing fold_meta.json", outer_index)
        return None
    try:
        recorded = state.get("fold_meta_sha256", {}).get(key)
        if recorded != sha256_file(meta_path):
            raise ValueError("fold_meta.json hash does not match state.json")
        meta = load_json(meta_path)
        if meta.get("schema_version") != FOLD_META_SCHEMA_VERSION:
            raise ValueError("unexpected fold_meta schema version")
        expected_meta = {
            "outer_fold": int(outer_index),
            "config_fingerprint": experiment.config_fingerprint,
            "source_fingerprint": source_fingerprint,
            "seed": int(seed),
        }
        for field, expected in expected_meta.items():
            if meta.get(field) != expected:
                raise ValueError(f"fold_meta {field} mismatch")
        recorded_hashes = dict(meta.get("artifact_hashes", {}))
        current_hashes = hash_tree(fold_dir, exclude={"fold_meta.json"})
        if recorded_hashes != current_hashes:
            raise ValueError("fold artifact hashes differ from fold_meta.json")
        verify_file_hashes(fold_dir, recorded_hashes)

        decision = load_json(fold_dir / "decision.json")
        verify_frozen_decision(decision)
        if decision["decision_hash"] != meta.get("decision_hash"):
            raise ValueError("decision hash differs from fold_meta")
        if int(decision.get("outer_fold", -1)) != outer_index:
            raise ValueError("decision records the wrong outer fold")
        if decision.get("config_fingerprint") != experiment.config_fingerprint:
            raise ValueError("decision config fingerprint mismatch")
        inner_valid = [str(cid) for cid in meta.get("inner_valid_candidates", [])]
        valid_outer = [str(cid) for cid in meta.get("valid_candidates", [])]
        recomputed_inner_fingerprint = sha256_json(
            {
                cid: sha256_file(_candidate_dir(fold_dir, cid) / "inner_oof.parquet")
                for cid in sorted(inner_valid)
            }
        )
        if recomputed_inner_fingerprint != meta.get("inner_fingerprint"):
            raise ValueError("inner fingerprint mismatch")
        if decision.get("inner_fingerprint") != meta.get("inner_fingerprint"):
            raise ValueError("decision inner fingerprint mismatch")

        records = meta.get("candidate_records")
        if not isinstance(records, dict):
            raise ValueError("fold_meta candidate_records is malformed")
        expected_cids = {candidate.name for candidate in experiment.candidates}
        if set(records) != expected_cids:
            raise ValueError("fold_meta candidate set does not match experiment config")
        outer_frames: dict[str, pd.DataFrame] = {}
        outer_arrays: dict[str, np.ndarray] = {}
        for candidate in experiment.candidates:
            cid = candidate.name
            cdir = _candidate_dir(fold_dir, cid)
            record = records[cid]
            if record.get("candidate") != cid:
                raise ValueError(f"candidate record mismatch for {cid!r}")
            snapshot = load_json(cdir / "candidate_config.json")
            if snapshot.get("candidate") != cid:
                raise ValueError(f"candidate_config candidate mismatch for {cid!r}")
            if snapshot.get("config_fingerprint") != experiment.config_fingerprint:
                raise ValueError(f"candidate_config fingerprint mismatch for {cid!r}")
            if cid in inner_valid:
                inner_frame = normalize_prediction_frame(
                    pd.read_parquet(cdir / "inner_oof.parquet")
                )
                _validate_scope_frame(
                    inner_frame,
                    nested=nested,
                    outer=outer,
                    outer_index=outer_index,
                    seed=seed,
                    stage="inner_oof",
                    candidate=cid,
                    inner_splits=inner_splits_i,
                )
                if record.get("inner_oof_sha256") != sha256_file(cdir / "inner_oof.parquet"):
                    raise ValueError(f"inner OOF hash mismatch for {cid!r}")
                artifact_payload = load_json(cdir / "thresholds.json")
                artifact = load_threshold_artifact(cdir / "thresholds.json")
                if artifact.calibrated_on != "inner_oof":
                    raise ValueError(f"candidate thresholds not calibrated on inner_oof for {cid!r}")
                if artifact.labels != tuple(LABELS):
                    raise ValueError(f"candidate threshold label order mismatch for {cid!r}")
                if [float(v) for v in artifact.thresholds] != [
                    float(v) for v in (record.get("thresholds") or [])
                ]:
                    raise ValueError(f"candidate threshold record mismatch for {cid!r}")
                if record.get("threshold_artifact_id") != sha256_json(artifact_payload):
                    raise ValueError(f"candidate threshold artifact id mismatch for {cid!r}")
            else:
                if record.get("inner_status") != "failed":
                    raise ValueError(f"candidate {cid!r} absent from inner_valid is not failed")
                failure = load_json(cdir / "failure.json")
                if failure.get("candidate") != cid or int(failure.get("outer_fold", -1)) != outer_index:
                    raise ValueError(f"failure.json mismatch for {cid!r}")
                if failure.get("config_fingerprint") != experiment.config_fingerprint:
                    raise ValueError(f"failure.json fingerprint mismatch for {cid!r}")
                if failure.get("stage") != record.get("failed_stage"):
                    raise ValueError(f"failure stage mismatch for {cid!r}")

            if cid in valid_outer:
                if cid not in inner_valid:
                    raise ValueError(f"outer-trained candidate {cid!r} lacks inner result")
                outer_frame = normalize_prediction_frame(
                    pd.read_parquet(cdir / "outer_prediction.parquet")
                )
                probabilities = _validate_scope_frame(
                    outer_frame,
                    nested=nested,
                    outer=outer,
                    outer_index=outer_index,
                    seed=seed,
                    stage="outer_prediction",
                    candidate=cid,
                )
                reference = load_json(cdir / "model_reference.json")
                if reference.get("candidate") != cid:
                    raise ValueError(f"model_reference candidate mismatch for {cid!r}")
                if reference.get("config_fingerprint") != experiment.config_fingerprint:
                    raise ValueError(f"model_reference fingerprint mismatch for {cid!r}")
                if reference.get("model_artifact_id") != record.get("model_artifact_id"):
                    raise ValueError(f"model artifact id mismatch for {cid!r}")
                outer_frames[cid] = outer_frame
                outer_arrays[cid] = probabilities
            else:
                if record.get("status") != "failed":
                    raise ValueError(f"candidate {cid!r} absent from outer results is not failed")
                failure = load_json(cdir / "failure.json")
                if failure.get("stage") != record.get("failed_stage"):
                    raise ValueError(f"outer failure stage mismatch for {cid!r}")
                if failure.get("config_fingerprint") != experiment.config_fingerprint:
                    raise ValueError(f"outer failure fingerprint mismatch for {cid!r}")

        selected_models = [str(model) for model in decision["models"]]
        if any(model not in outer_frames for model in selected_models):
            raise ValueError("frozen decision selects models without outer predictions")
        expected_val_ids = _expected_val_ids(nested, outer)
        _, aligned, _ = align_prediction_frames(
            {model: outer_frames[model] for model in selected_models},
            expected_row_ids=expected_val_ids,
            labels=LABELS,
        )
        recomputed_probs, recomputed_pred = evaluate_frozen_ensemble(
            decision, aligned, labels=LABELS
        )
        ensemble_frame = normalize_prediction_frame(
            pd.read_parquet(fold_dir / "ensemble" / "ensemble_outer.parquet")
        )
        stored_probs = validate_prediction_frame_for_ensemble(
            ensemble_frame,
            labels=LABELS,
            context="stored ensemble outer prediction",
            require_label_order_column=True,
        )
        if ensemble_frame["row_id"].astype(str).tolist() != expected_val_ids:
            raise ValueError("ensemble prediction row order mismatch")
        if not (ensemble_frame["stage"] == "outer_ensemble_prediction").all():
            raise ValueError("ensemble prediction stage mismatch")
        if not np.allclose(stored_probs, recomputed_probs, atol=1e-9, rtol=0.0):
            raise ValueError("stored ensemble probabilities disagree with frozen decision")
        if ensemble_frame["predicted_labels"].tolist() != recomputed_pred:
            raise ValueError("stored ensemble predictions disagree with frozen decision")

        validation_truth = normalize_truth_frame(
            pd.read_parquet(fold_dir / "validation_truth.parquet")
        )
        expected_val_ids_raw = nested.frame.iloc[outer.val_idx]["row_id"].astype(str).tolist()
        if validation_truth["row_id"].astype(str).tolist() != expected_val_ids_raw:
            raise ValueError("validation truth row order mismatch")
        expected_gold = nested.frame.iloc[outer.val_idx]["labels"].tolist()
        if validation_truth["labels"].tolist() != expected_gold:
            raise ValueError("validation truth labels mismatch")
        inner_truth = normalize_truth_frame(
            pd.read_parquet(fold_dir / "inner_truth.parquet")
        )
        if inner_truth["row_id"].astype(str).tolist() != _expected_train_ids(nested, outer):
            raise ValueError("inner truth row order mismatch")
        if inner_truth["labels"].tolist() != nested.frame.iloc[outer.train_idx]["labels"].tolist():
            raise ValueError("inner truth labels mismatch")

        fold_metrics = load_json(fold_dir / "fold_metrics.json")
        if int(fold_metrics.get("outer_fold", -1)) != outer_index:
            raise ValueError("fold_metrics outer fold mismatch")
        if fold_metrics.get("decision", {}).get("decision_hash") != decision["decision_hash"]:
            raise ValueError("fold_metrics decision hash mismatch")
        per_label_frame = pd.read_csv(fold_dir / "per_label_metrics.csv")
        return {
            "outer_fold": int(outer_index),
            "fold_dir": fold_dir,
            "decision": decision,
            "inner_fingerprint": meta["inner_fingerprint"],
            "candidate_records": records,
            "failed_candidates": list(meta.get("failed_candidates", [])),
            "inner_valid_candidates": sorted(inner_valid),
            "valid_candidates": sorted(outer_frames),
            "ensemble_frame": ensemble_frame,
            "candidate_outer_frames": outer_frames,
            "fold_metrics": fold_metrics,
            "per_label_rows": per_label_frame.to_dict(orient="records"),
            "fold_meta": meta,
        }
    except Exception as exc:  # noqa: BLE001 - validation failure means regenerate
        log.warning("outer fold %d cannot be reused: %s", outer_index, exc)
        return None


def run_zoo_ensemble(
    df: pd.DataFrame,
    experiment: ZooExperiment,
    *,
    run_dir: str | Path,
    trainer=None,
    resume: bool = False,
    dry_run: bool = False,
    data_path: str | None = None,
    allow_audit_violations: bool = False,
    seed_index: int = 0,
) -> ZooRunResult:
    """Run the full leakage-safe Model Zoo + ensemble experiment."""
    settings = experiment.nested_settings
    if not 0 <= int(seed_index) < len(settings.seeds):
        raise ValueError(
            f"seed_index={seed_index} is out of range for nested.seeds={settings.seeds}"
        )
    if allow_audit_violations:
        settings = replace(
            settings,
            allow_audit_violations=True,
            require_audit_pass=False,
            audit_strict=False,
        )
    seed = int(settings.seeds[int(seed_index)])
    run_dir = Path(run_dir)
    if run_dir.exists():
        if not run_dir.is_dir():
            raise FileExistsError(f"run path exists and is not a directory: {run_dir}")
        entries = [path for path in run_dir.iterdir() if path.name != "__pycache__"]
        if (run_dir / "state.json").exists():
            if not resume:
                raise ArtifactMismatchError(
                    f"{run_dir / 'state.json'} exists; pass --resume or use a new run directory"
                )
        elif entries:
            raise ArtifactMismatchError(
                f"run directory is not empty and has no state.json: {run_dir}"
            )
    else:
        run_dir.mkdir(parents=True, exist_ok=False)

    run_id = run_dir.name
    source_fingerprint = zoo_source_fingerprint()
    trainer = trainer or ZooTrainer(
        save_checkpoints=bool(experiment.artifacts_cfg["save_checkpoints"])
    )

    config_path = run_dir / "experiment_config.json"
    if config_path.exists():
        existing_config = load_json(config_path)
        if existing_config.get("config_fingerprint") != experiment.config_fingerprint:
            if existing_config.get("source_fingerprint") not in (None, source_fingerprint):
                raise ArtifactMismatchError(
                    "cannot resume: source_fingerprint changed "
                    f"(expected {existing_config.get('source_fingerprint')!r}, "
                    f"found {source_fingerprint!r})"
                )
            raise ArtifactMismatchError(
                "experiment_config.json fingerprint does not match the current configuration"
            )
        if existing_config.get("run_id") not in (None, run_id):
            raise ArtifactMismatchError("experiment_config.json run_id mismatch")
    else:
        payload = dict(experiment.config_payload)
        payload["run_id"] = run_id
        payload["config_path"] = str(experiment.config_path)
        payload["source_fingerprint"] = source_fingerprint
        write_json_atomic(config_path, payload)

    environment_path = run_dir / "environment.json"
    if environment_path.exists():
        environment = load_json(environment_path)
        if environment.get("config_fingerprint") != experiment.config_fingerprint:
            if environment.get("source_fingerprint") not in (None, source_fingerprint):
                raise ArtifactMismatchError(
                    "cannot resume: source_fingerprint changed "
                    f"(expected {environment.get('source_fingerprint')!r}, "
                    f"found {source_fingerprint!r})"
                )
            raise ArtifactMismatchError("environment.json config fingerprint mismatch")
        if environment.get("run_id") not in (None, run_id):
            raise ArtifactMismatchError("environment.json run_id mismatch")
        check_runtime_compatibility(environment.get("runtime"), detect_runtime())
    else:
        environment = collect_environment(
            run_id=run_id,
            experiment=experiment,
            trainer_kind=type(trainer).__name__,
            source_fingerprint=source_fingerprint,
        )
        write_json_atomic(environment_path, environment)

    try:
        nested = prepare_nested_data(df, experiment.cfg, settings=settings)
    except NestedAuditError as exc:
        write_json_atomic(
            run_dir / "cluster_audit.json", _audit_to_dict(exc.audit)
        )
        raise

    write_json_atomic(
        run_dir / "cluster_audit.json", _audit_to_dict(nested.audit, nested.clusters)
    )
    dataset_manifest = {
        "sha256": nested.dataset_hash,
        "n_rows": int(len(nested.frame)),
        "n_documents": int(nested.frame["doc_id"].nunique()),
        "n_clusters": int(len(pd.unique(nested.groups))),
        "n_rows_input": int(len(df)),
        "path": str(data_path) if data_path else None,
        "label_order": list(LABELS),
    }
    write_json_atomic(run_dir / "dataset_manifest.json", dataset_manifest)

    outer_splits = build_outer_splits(nested, settings, seed=seed)
    inner_splits = [
        build_inner_splits(nested, outer, settings, outer_index=index, seed=seed)
        for index, outer in enumerate(outer_splits)
    ]
    split_frame = split_manifest_frame(
        nested, outer_splits, inner_splits, seed=seed
    )
    write_parquet_atomic(split_frame, run_dir / "split_manifest.parquet")
    split_hash_value = split_hash(split_frame)
    candidates_hash = sha256_json(
        [{"name": candidate.name, "config": candidate.config} for candidate in experiment.candidates]
    )
    run_identity = sha256_json(
        {
            "config_fingerprint": experiment.config_fingerprint,
            "source_fingerprint": source_fingerprint,
            "dataset_hash": nested.dataset_hash,
            "split_hash": split_hash_value,
            "candidates_hash": candidates_hash,
            "seed": int(seed),
        }
    )
    state = _load_or_init_state(
        run_dir,
        run_id=run_id,
        config_fingerprint=experiment.config_fingerprint,
        source_fingerprint=source_fingerprint,
        dataset_hash=nested.dataset_hash,
        split_hash_value=split_hash_value,
        candidates_hash=candidates_hash,
        seed=seed,
        run_identity=run_identity,
        resume=resume,
    )
    state["status"] = "running"
    state["last_error"] = None
    _write_state(run_dir, state)

    if dry_run:
        state["status"] = "dry_run"
        _write_state(run_dir, state)
        manifest = build_manifest(
            run_dir,
            run_id=run_id,
            experiment=experiment,
            source_fingerprint=source_fingerprint,
            dataset=dataset_manifest,
            status="dry_run",
            extra={
                "dry_run": True,
                "nested_protocol": {
                    "outer_folds": len(outer_splits),
                    "inner_folds": settings.inner_folds,
                    "seed": seed,
                },
            },
        )
        manifest_path = run_dir / "manifest.json"
        write_json_atomic(manifest_path, manifest)
        summary = {
            "run_id": run_id,
            "status": "dry_run",
            "config_fingerprint": experiment.config_fingerprint,
            "dataset": dataset_manifest,
            "outer_folds": len(outer_splits),
            "inner_folds": settings.inner_folds,
        }
        return ZooRunResult(
            run_dir=run_dir,
            manifest_path=manifest_path,
            summary_path=run_dir / "run_summary.json",
            report_path=run_dir / "report.md",
            summary=summary,
            dry_run=True,
        )

    fold_records: list[dict[str, Any]] = []
    try:
        for outer_index, outer in enumerate(outer_splits):
            key = _fold_key(outer_index)
            reused = None
            if resume:
                reused = _load_reusable_fold(
                    run_dir=run_dir,
                    state=state,
                    outer_index=outer_index,
                    nested=nested,
                    outer=outer,
                    inner_splits_i=inner_splits[outer_index],
                    experiment=experiment,
                    seed=seed,
                    source_fingerprint=source_fingerprint,
                )
            if reused is not None:
                log.info("outer fold %d: reused completed artifacts", outer_index)
                fold_records.append(reused)
                continue
            if key in state.get("completed_outer", []):
                log.warning(
                    "outer fold %d was marked complete but failed validation; regenerating",
                    outer_index,
                )
            state["completed_outer"] = [
                item for item in state.get("completed_outer", []) if item != key
            ]
            state.get("fold_meta_sha256", {}).pop(key, None)
            fold_dir = _fold_dir(run_dir, outer_index)
            if fold_dir.exists():
                shutil.rmtree(fold_dir)
            _write_state(run_dir, state)

            record = _run_fold(
                run_dir=run_dir,
                nested=nested,
                outer=outer,
                inner_splits_i=inner_splits[outer_index],
                outer_index=outer_index,
                seed=seed,
                experiment=experiment,
                trainer=trainer,
                run_id=run_id,
                source_fingerprint=source_fingerprint,
            )
            state["completed_outer"] = sorted(
                set(state.get("completed_outer", [])) | {key}
            )
            state.setdefault("fold_meta_sha256", {})[key] = sha256_file(
                _fold_dir(run_dir, outer_index) / "fold_meta.json"
            )
            state["last_error"] = None
            _write_state(run_dir, state)
            fold_records.append(record)
    except Exception as exc:  # noqa: BLE001 - record and re-raise
        state["status"] = "failed"
        state["last_error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "time_utc": utc_now(),
        }
        _write_state(run_dir, state)
        raise

    from st1.zoo.aggregate import write_aggregate_artifacts

    summary = write_aggregate_artifacts(
        run_dir=run_dir,
        nested=nested,
        fold_records=fold_records,
        experiment=experiment,
        run_id=run_id,
        seed=seed,
        dataset_manifest=dataset_manifest,
        environment=environment,
        source_fingerprint=source_fingerprint,
    )
    state["status"] = str(summary["status"])
    state["summary_path"] = "run_summary.json"
    state["report_path"] = "report.md"
    state["headline_metrics"] = dict(summary.get("headline_metrics", {}))
    _write_state(run_dir, state)

    manifest_extra = {
        "headline_metrics": dict(summary.get("headline_metrics", {})),
        "candidate_failures": list(summary.get("candidate_failures", [])),
        "summary_path": "run_summary.json",
        "report_path": "report.md",
        "environment_path": "environment.json",
        "split_hash": split_hash_value,
        "candidates_hash": candidates_hash,
        "run_identity": run_identity,
        "revision_policy": experiment.config_payload.get("revision_policy"),
        "packaging_status": "pending",
    }
    manifest = build_manifest(
        run_dir,
        run_id=run_id,
        experiment=experiment,
        source_fingerprint=source_fingerprint,
        dataset=dataset_manifest,
        status=str(summary["status"]),
        extra=manifest_extra,
    )
    manifest_path = run_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    write_checksums(run_dir)
    packaged = package_artifacts(run_dir)
    packaging = {
        "status": "PACKAGED",
        "zip_name": packaged["zip_name"],
        "zip_sha256": packaged["sha256"],
        "n_files": packaged["n_files"],
        "note": (
            "artifacts.zip contains manifest.json, checksums.sha256 and "
            "run_summary.json from the pre-packaging snapshot; the final "
            "run_summary.json on disk and packaging.json record the archive "
            "SHA-256, which is external to the archive itself."
        ),
    }
    write_json_atomic(run_dir / "packaging.json", packaging)
    summary["packaging"] = dict(packaging)
    summary["packaging_status"] = packaging["status"]
    write_json_atomic(run_dir / "run_summary.json", summary)
    state["packaging_status"] = packaging["status"]
    state["artifacts_zip_sha256"] = packaging["zip_sha256"]
    _write_state(run_dir, state)

    # Rebuild manifest/checksums against the final on-disk files.  No file is
    # modified after this final manifest/checksum pass.  The archive hash is
    # never embedded into the archive (that would be self-referential); the
    # archive contains the coherent pre-packaging snapshot instead.
    manifest_extra["packaging_status"] = packaging["status"]
    manifest_extra["packaging"] = dict(packaging)
    manifest = build_manifest(
        run_dir,
        run_id=run_id,
        experiment=experiment,
        source_fingerprint=source_fingerprint,
        dataset=dataset_manifest,
        status=str(summary["status"]),
        extra=manifest_extra,
    )
    write_json_atomic(manifest_path, manifest)
    write_checksums(run_dir)
    try:
        verified_manifest = verify_run_manifest(run_dir)
        verify_final_packaging(run_dir, verified_manifest)
    except Exception as exc:  # noqa: BLE001 - any verification failure must stop success
        raise ArtifactMismatchError(
            f"final packaging verification failed for {run_dir}: {exc}. "
            "Inspect manifest.json, checksums.sha256, packaging.json, "
            "run_summary.json, state.json, and artifacts.zip."
        ) from exc
    return ZooRunResult(
        run_dir=run_dir,
        manifest_path=manifest_path,
        summary_path=run_dir / "run_summary.json",
        report_path=run_dir / "report.md",
        summary=summary,
    )


__all__ = ["ZooProtocolError", "ZooRunResult", "run_zoo_ensemble"]
