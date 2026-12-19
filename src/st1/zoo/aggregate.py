"""Aggregate outer-fold zoo artifacts into the required root outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from st1.constants import LABELS
from st1.eval.reporting import evaluate_predictions
from st1.train.artifacts import (
    load_json,
    sha256_json,
    write_json_atomic,
    write_parquet_atomic,
    write_text_atomic,
)
from st1.zoo.artifacts import utc_now
from st1.zoo.records import (
    aggregate_frames,
    decision_summary,
    per_label_rows,
    safe_bootstrap,
    safe_name,
)
from st1.zoo.report import render_markdown_report


def _bootstrap_fields(bootstrap: dict[str, Any], metric: str) -> tuple[float | None, float | None]:
    payload = bootstrap.get(metric) if isinstance(bootstrap, dict) else None
    if not isinstance(payload, dict) or "lower" not in payload:
        return None, None
    return float(payload["lower"]), float(payload["upper"])


def _model_row(
    *,
    outer_fold: int,
    candidate: str,
    training: dict[str, Any],
    record: dict[str, Any],
    role: str,
) -> dict[str, Any]:
    inner = record.get("inner_metrics") or {}
    outer = record.get("outer_metrics") or {}
    durations = record.get("duration_seconds") or {}
    return {
        "scope": role,
        "outer_fold": int(outer_fold),
        "candidate": candidate,
        "model_id": training.get("model_id"),
        "tokenizer_id": training.get("tokenizer_id"),
        "revision": training.get("revision"),
        "input_format": training.get("input_format"),
        "max_length": training.get("max_length"),
        "status": record.get("status", "failed"),
        "inner_status": record.get("inner_status"),
        "fixed_epochs": record.get("fixed_epochs"),
        "best_epochs": json.dumps(record.get("best_epochs"))
        if record.get("best_epochs") is not None
        else None,
        "inner_micro_f1": inner.get("micro_f1"),
        "inner_macro_f1": inner.get("macro_f1"),
        "outer_micro_f1": outer.get("micro_f1"),
        "outer_macro_f1": outer.get("macro_f1"),
        "outer_macro_f1_defined": outer.get("macro_f1_defined"),
        "outer_n_examples": outer.get("n_examples"),
        "threshold_calibrated_on": "inner_oof" if record.get("thresholds") is not None else None,
        "model_artifact_id": record.get("model_artifact_id"),
        "model_kind": record.get("model_kind"),
        "saved_checkpoint": bool(record.get("saved_checkpoint", False)),
        "failure_stage": record.get("failed_stage"),
        "error_type": record.get("error_type"),
        "error": record.get("error"),
        "inner_seconds": durations.get("inner"),
        "outer_seconds": durations.get("outer"),
    }


def _select_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    return frame[columns]


def write_aggregate_artifacts(
    *,
    run_dir: Path,
    nested,
    fold_records: list[dict[str, Any]],
    experiment,
    run_id: str,
    seed: int,
    dataset_manifest: dict[str, Any],
    environment: dict[str, Any],
    source_fingerprint: str,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    fold_records = sorted(fold_records, key=lambda item: int(item["outer_fold"]))
    fold_count = len(fold_records)
    gold_by_id = dict(
        zip(
            nested.frame["row_id"].astype(str).tolist(),
            nested.frame["labels"].tolist(),
            strict=True,
        )
    )
    cluster_by_id = dict(
        zip(
            nested.frame["row_id"].astype(str).tolist(),
            nested.frame["doc_id"].map(nested.clusters).astype(str).tolist(),
            strict=True,
        )
    )

    model_rows: list[dict[str, Any]] = []
    per_label: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []
    aggregate_models: dict[str, dict[str, Any]] = {}

    outer_predictions_dir = run_dir / "outer_predictions"
    outer_predictions_dir.mkdir(parents=True, exist_ok=True)

    for candidate in experiment.candidates:
        cid = candidate.name
        training = experiment.training_config(cid)
        combined_frames: list[pd.DataFrame] = []
        folds_trained: list[int] = []
        for fold in fold_records:
            outer_fold = int(fold["outer_fold"])
            record = fold["candidate_records"].get(cid) or {
                "candidate": cid,
                "status": "failed",
                "error_type": "MissingRecord",
                "error": "candidate record missing from fold artifacts",
            }
            if record.get("status") == "failed":
                failure = {
                    "candidate": cid,
                    "outer_fold": outer_fold,
                    "stage": record.get("failed_stage"),
                    "error_type": record.get("error_type"),
                    "error": record.get("error"),
                }
                if failure not in all_failures:
                    all_failures.append(failure)
            model_rows.append(
                _model_row(
                    outer_fold=outer_fold,
                    candidate=cid,
                    training=training,
                    record=record,
                    role="outer_fold",
                )
            )
            frame = fold["candidate_outer_frames"].get(cid)
            if frame is not None:
                combined_frames.append(frame)
                folds_trained.append(outer_fold)

        if combined_frames:
            combined = aggregate_frames(combined_frames)
            gold = [gold_by_id[row_id] for row_id in combined["row_id"].astype(str)]
            predicted = combined["predicted_labels"].tolist()
            report = evaluate_predictions(gold, predicted)
            write_parquet_atomic(
                combined, outer_predictions_dir / f"{safe_name(cid)}_outer.parquet"
            )
            per_label.extend(
                per_label_rows(
                    gold,
                    predicted,
                    stage="outer_model_aggregate",
                    entity=cid,
                    outer_fold=-1,
                )
            )
            aggregate_models[cid] = {
                "micro_f1": float(report.micro_f1),
                "macro_f1": float(report.macro_f1),
                "macro_f1_defined": float(report.macro_f1_defined),
                "n_examples": int(report.n_examples),
                "outer_folds_evaluated": sorted(folds_trained),
                "all_folds_evaluated": len(folds_trained) == fold_count,
            }
            aggregate_row = {
                "scope": "aggregate",
                "outer_fold": -1,
                "candidate": cid,
                "model_id": training.get("model_id"),
                "tokenizer_id": training.get("tokenizer_id"),
                "revision": training.get("revision"),
                "input_format": training.get("input_format"),
                "max_length": training.get("max_length"),
                "status": "trained" if len(folds_trained) == fold_count else "trained_partial",
                "inner_status": "trained"
                if len(folds_trained) == fold_count
                else "partial",
                "fixed_epochs": None,
                "best_epochs": None,
                "inner_micro_f1": None,
                "inner_macro_f1": None,
                "outer_micro_f1": float(report.micro_f1),
                "outer_macro_f1": float(report.macro_f1),
                "outer_macro_f1_defined": float(report.macro_f1_defined),
                "outer_n_examples": int(report.n_examples),
                "threshold_calibrated_on": "inner_oof_per_fold",
                "model_artifact_id": None,
                "model_kind": None,
                "saved_checkpoint": False,
                "failure_stage": None,
                "error_type": None,
                "error": None,
                "inner_seconds": None,
                "outer_seconds": None,
                "outer_folds_evaluated": json.dumps(sorted(folds_trained)),
            }
        else:
            candidate_failures = [
                failure for failure in all_failures if failure.get("candidate") == cid
            ]
            if candidate_failures:
                first_failure = candidate_failures[0]
                failure_stage = first_failure.get("stage")
                error_type = first_failure.get("error_type")
                error = first_failure.get("error")
                distinct_reasons = sorted(
                    {
                        f"{item.get('stage')}: {item.get('error_type')}: {item.get('error')}"
                        for item in candidate_failures
                    }
                )
                if len(distinct_reasons) > 1:
                    error = " | ".join(distinct_reasons)
            else:
                failure_stage = "no_completed_fold"
                error_type = "NoCompletedFold"
                error = "candidate produced no outer predictions in any fold"
            aggregate_row = {
                "scope": "aggregate",
                "outer_fold": -1,
                "candidate": cid,
                "model_id": training.get("model_id"),
                "tokenizer_id": training.get("tokenizer_id"),
                "revision": training.get("revision"),
                "input_format": training.get("input_format"),
                "max_length": training.get("max_length"),
                "status": "failed",
                "inner_status": "failed",
                "fixed_epochs": None,
                "best_epochs": None,
                "inner_micro_f1": None,
                "inner_macro_f1": None,
                "outer_micro_f1": None,
                "outer_macro_f1": None,
                "outer_macro_f1_defined": None,
                "outer_n_examples": None,
                "threshold_calibrated_on": None,
                "model_artifact_id": None,
                "model_kind": None,
                "saved_checkpoint": False,
                "failure_stage": failure_stage,
                "error_type": error_type,
                "error": error,
                "inner_seconds": None,
                "outer_seconds": None,
                "outer_folds_evaluated": json.dumps([]),
            }
        model_rows.append(aggregate_row)

    model_columns = [
        "scope",
        "outer_fold",
        "candidate",
        "model_id",
        "tokenizer_id",
        "revision",
        "input_format",
        "max_length",
        "status",
        "inner_status",
        "fixed_epochs",
        "best_epochs",
        "inner_micro_f1",
        "inner_macro_f1",
        "outer_micro_f1",
        "outer_macro_f1",
        "outer_macro_f1_defined",
        "outer_n_examples",
        "threshold_calibrated_on",
        "model_artifact_id",
        "model_kind",
        "saved_checkpoint",
        "failure_stage",
        "error_type",
        "error",
        "inner_seconds",
        "outer_seconds",
        "outer_folds_evaluated",
    ]
    model_results_frame = _select_columns(pd.DataFrame(model_rows), model_columns)
    write_text_atomic(
        run_dir / "model_results.csv", model_results_frame.to_csv(index=False)
    )

    ensemble_rows: list[dict[str, Any]] = []
    ensemble_weights_summary: dict[str, Any] = {}
    ensemble_thresholds_summary: dict[str, Any] = {}
    combined_ensemble_frames: list[pd.DataFrame] = []
    fold_ensemble_rows: list[dict[str, Any]] = []
    fold_metrics_folds: list[dict[str, Any]] = []

    for fold in fold_records:
        outer_fold = int(fold["outer_fold"])
        fold_metrics = fold["fold_metrics"]
        fold_metrics_folds.append(fold_metrics)
        decision = fold["decision"]
        summary = decision_summary(decision)
        ensemble_weights_summary[str(outer_fold)] = {
            "models": summary["models"],
            "weights": summary["weights"],
            "normalize_weights": bool(decision.get("normalize_weights", True)),
            "weight_constraints": dict(decision.get("weight_constraints", {})),
            "decision_hash": summary["decision_hash"],
            "frozen_before_outer_predictions": True,
        }
        ensemble_thresholds_summary[str(outer_fold)] = {
            "labels": list(LABELS),
            "thresholds": summary["thresholds"],
            "threshold_artifact": dict(decision["threshold_artifact"]),
            "decision_hash": summary["decision_hash"],
        }
        ensemble_metrics = fold_metrics["ensemble"]
        bootstrap = ensemble_metrics.get("bootstrap") or {}
        micro_low, micro_high = _bootstrap_fields(bootstrap, "micro_f1")
        macro_low, macro_high = _bootstrap_fields(bootstrap, "macro_f1")
        row = {
            "scope": "outer_fold",
            "outer_fold": outer_fold,
            "selected_models": "+".join(summary["models"]),
            "n_models": len(summary["models"]),
            "weights_json": json.dumps(summary["weights"], sort_keys=True),
            "thresholds_json": json.dumps(summary["thresholds"]),
            "normalize_weights": bool(decision.get("normalize_weights", True)),
            "selection_metric": decision.get("selection_metric"),
            "tiebreak": json.dumps(decision.get("tiebreak", [])),
            "weight_search_score": summary["weight_search_score"],
            "calibration_score": summary["calibration_score"],
            "combination_count": summary["combination_count"],
            "inner_micro_f1": summary["inner_metrics"].get("micro_f1"),
            "inner_macro_f1": summary["inner_metrics"].get("macro_f1"),
            "micro_f1": ensemble_metrics.get("micro_f1"),
            "macro_f1": ensemble_metrics.get("macro_f1"),
            "macro_f1_defined": ensemble_metrics.get("macro_f1_defined"),
            "n_examples": ensemble_metrics.get("n_examples"),
            "micro_f1_ci_lower": micro_low,
            "micro_f1_ci_upper": micro_high,
            "macro_f1_ci_lower": macro_low,
            "macro_f1_ci_upper": macro_high,
            "decision_hash": summary["decision_hash"],
            "threshold_calibrated_on": "inner_oof",
        }
        ensemble_rows.append(row)
        fold_ensemble_rows.append(row)
        combined_ensemble_frames.append(fold["ensemble_frame"])
        per_label.extend(
            [dict(item) for item in fold["per_label_rows"]]
        )

    combined_ensemble = aggregate_frames(combined_ensemble_frames)
    expected_ids = set(gold_by_id)
    actual_ids = set(combined_ensemble["row_id"].astype(str))
    if len(combined_ensemble) != len(nested.frame) or actual_ids != expected_ids:
        raise ValueError(
            "aggregated ensemble outer predictions do not cover the labelled dataset exactly"
        )
    write_parquet_atomic(combined_ensemble, run_dir / "ensemble_oof.parquet")
    gold_combined = [gold_by_id[row_id] for row_id in combined_ensemble["row_id"].astype(str)]
    groups_combined = [
        cluster_by_id[row_id] for row_id in combined_ensemble["row_id"].astype(str)
    ]
    predicted_combined = combined_ensemble["predicted_labels"].tolist()
    overall_report = evaluate_predictions(gold_combined, predicted_combined)
    overall_bootstrap = safe_bootstrap(
        gold_combined, predicted_combined, groups_combined, experiment.nested_settings
    )
    per_label.extend(
        per_label_rows(
            gold_combined,
            predicted_combined,
            stage="outer_ensemble_aggregate",
            entity="ensemble",
            outer_fold=-1,
        )
    )
    micro_low, micro_high = _bootstrap_fields(overall_bootstrap, "micro_f1")
    macro_low, macro_high = _bootstrap_fields(overall_bootstrap, "macro_f1")
    fold_decision_hashes = [str(fold["decision"]["decision_hash"]) for fold in fold_records]
    aggregate_ensemble_row = {
        "scope": "aggregate",
        "outer_fold": -1,
        "selected_models": "per_fold",
        "n_models": None,
        "weights_json": json.dumps(
            {str(fold["outer_fold"]): fold["decision"]["weights"] for fold in fold_records},
            sort_keys=True,
        ),
        "thresholds_json": json.dumps(
            {
                str(fold["outer_fold"]): fold["decision"]["thresholds"]
                for fold in fold_records
            }
        ),
        "normalize_weights": bool(experiment.ensemble_settings.normalize_weights),
        "selection_metric": experiment.ensemble_settings.selection_metric,
        "tiebreak": json.dumps(list(experiment.ensemble_settings.tiebreak)),
        "weight_search_score": None,
        "calibration_score": None,
        "combination_count": None,
        "inner_micro_f1": None,
        "inner_macro_f1": None,
        "micro_f1": float(overall_report.micro_f1),
        "macro_f1": float(overall_report.macro_f1),
        "macro_f1_defined": float(overall_report.macro_f1_defined),
        "n_examples": int(overall_report.n_examples),
        "micro_f1_ci_lower": micro_low,
        "micro_f1_ci_upper": micro_high,
        "macro_f1_ci_lower": macro_low,
        "macro_f1_ci_upper": macro_high,
        "decision_hash": sha256_json(fold_decision_hashes),
        "threshold_calibrated_on": "inner_oof_per_fold",
    }
    ensemble_rows.append(aggregate_ensemble_row)
    ensemble_columns = [
        "scope",
        "outer_fold",
        "selected_models",
        "n_models",
        "weights_json",
        "thresholds_json",
        "normalize_weights",
        "selection_metric",
        "tiebreak",
        "weight_search_score",
        "calibration_score",
        "combination_count",
        "inner_micro_f1",
        "inner_macro_f1",
        "micro_f1",
        "macro_f1",
        "macro_f1_defined",
        "n_examples",
        "micro_f1_ci_lower",
        "micro_f1_ci_upper",
        "macro_f1_ci_lower",
        "macro_f1_ci_upper",
        "decision_hash",
        "threshold_calibrated_on",
    ]
    ensemble_frame_csv = _select_columns(pd.DataFrame(ensemble_rows), ensemble_columns)
    write_text_atomic(
        run_dir / "ensemble_results.csv", ensemble_frame_csv.to_csv(index=False)
    )
    write_json_atomic(
        run_dir / "ensemble_weights.json",
        {
            "schema_version": "st1.zoo.ensemble_weights.v1",
            "run_id": run_id,
            "label_order": list(LABELS),
            "per_fold": ensemble_weights_summary,
            "note": "weights were selected on inner OOF only and frozen before outer predictions",
        },
    )
    write_json_atomic(
        run_dir / "ensemble_thresholds.json",
        {
            "schema_version": "st1.zoo.ensemble_thresholds.v1",
            "run_id": run_id,
            "label_order": list(LABELS),
            "per_fold": ensemble_thresholds_summary,
            "note": "per-label thresholds were calibrated on inner OOF only and frozen before outer predictions",
        },
    )

    per_label_frame = pd.DataFrame(per_label)
    if per_label_frame.empty:
        per_label_frame = pd.DataFrame(
            columns=["stage", "outer_fold", "entity", "label", "support", "precision", "recall", "f1"]
        )
    else:
        per_label_frame = per_label_frame[
            ["stage", "outer_fold", "entity", "label", "support", "precision", "recall", "f1"]
        ].sort_values(["stage", "outer_fold", "entity", "label"]).reset_index(drop=True)
    write_text_atomic(
        run_dir / "per_label_metrics.csv", per_label_frame.to_csv(index=False)
    )

    histories: dict[str, Any] = {}
    for fold in fold_records:
        outer_fold = int(fold["outer_fold"])
        per_candidate: dict[str, Any] = {}
        for cid in fold.get("inner_valid_candidates", []):
            cdir = Path(fold["fold_dir"]) / "candidates" / safe_name(cid)
            inner_history = cdir / "inner_history.json"
            fit_history = cdir / "outer_fit" / "fit_history.json"
            entry: dict[str, Any] = {"inner_history_path": str(inner_history.relative_to(run_dir)).replace("\\", "/")}
            if inner_history.is_file():
                entry["inner_history"] = load_json(inner_history)
            if fit_history.is_file():
                entry["outer_fit_history_path"] = str(fit_history.relative_to(run_dir)).replace("\\", "/")
                entry["outer_fit_history"] = load_json(fit_history)
            per_candidate[cid] = entry
        histories[f"outer_{outer_fold:02d}"] = per_candidate
    write_json_atomic(
        run_dir / "model_histories.json",
        {
            "schema_version": "st1.zoo.model_histories.v1",
            "run_id": run_id,
            "histories": histories,
        },
    )

    fold_metrics_payload = {
        "schema_version": "st1.zoo.fold_metrics.v1",
        "run_id": run_id,
        "config_fingerprint": experiment.config_fingerprint,
        "stage": "outer_nested_ensemble",
        "created_at_utc": utc_now(),
        "seed": seed,
        "label_order": list(LABELS),
        "folds": fold_metrics_folds,
        "overall": {
            "ensemble": {
                "stage": "outer_nested_ensemble",
                "evaluation_context": "outer_validation_frozen_ensemble",
                "threshold_calibrated_on": "inner_oof_per_fold",
                "fold_decision_hashes": fold_decision_hashes,
                **overall_report.to_dict(),
                "bootstrap": overall_bootstrap,
            },
            "models": aggregate_models,
        },
    }
    write_json_atomic(run_dir / "fold_metrics.json", fold_metrics_payload)

    trained_all = [
        cid
        for cid, info in aggregate_models.items()
        if info["all_folds_evaluated"]
    ]
    trained_partial = [
        cid
        for cid, info in aggregate_models.items()
        if not info["all_folds_evaluated"]
    ]
    failed_candidates = [
        cid for cid in (candidate.name for candidate in experiment.candidates)
        if cid not in aggregate_models
    ]
    all_candidates = [candidate.name for candidate in experiment.candidates]
    per_candidate_fold_status = {
        cid: [
            fold["candidate_records"].get(cid, {}).get("status", "failed")
            for fold in fold_records
        ]
        for cid in all_candidates
    }
    failed_any = [
        cid
        for cid in all_candidates
        if any(status != "trained" for status in per_candidate_fold_status[cid])
    ]
    overall_status = "complete" if not all_failures else "complete_with_candidate_failures"

    best_single: dict[str, Any] | None = None
    for cid, info in aggregate_models.items():
        if best_single is None or float(info["micro_f1"]) > float(best_single["micro_f1"]):
            best_single = {"candidate": cid, **info}

    headline_metrics = {
        "ensemble_micro_f1": float(overall_report.micro_f1),
        "ensemble_macro_f1": float(overall_report.macro_f1),
        "ensemble_macro_f1_defined": float(overall_report.macro_f1_defined),
        "n_examples": int(overall_report.n_examples),
        "n_folds": fold_count,
        "n_candidates_configured": len(all_candidates),
        "n_candidates_trained_all_folds": len(trained_all),
        "trained_all_folds": trained_all,
        "trained_partial": trained_partial,
        "failed_candidates": failed_candidates,
        "failed_any_fold": failed_any,
        "best_single_model_outer": best_single,
        "evaluation_context": "outer_nested_ensemble",
        "official_leaderboard_objective": "UNVERIFIED",
    }
    summary = {
        "schema_version": "st1.zoo.run_summary.v1",
        "run_id": run_id,
        "status": overall_status,
        "created_at_utc": utc_now(),
        "git_sha": environment.get("git_sha"),
        "config_fingerprint": experiment.config_fingerprint,
        "source_fingerprint": source_fingerprint,
        "dataset": dataset_manifest,
        "label_order": list(LABELS),
        "protocol": {
            "outer_folds": fold_count,
            "inner_folds": int(experiment.nested_settings.inner_folds),
            "seed": int(seed),
            "cluster_documents": bool(experiment.nested_settings.cluster_documents),
            "candidate_selection_metric": experiment.nested_settings.candidate_selection_metric,
            "calibration": "inner_oof_only",
            "outer_labels_used_for_selection": False,
            "outer_labels_used_for_weights_or_thresholds": False,
            "outer_labels_used_for_early_stopping": False,
            "evaluation_context": "outer_nested_ensemble",
            "official_leaderboard_objective": "UNVERIFIED",
        },
        "candidates_configured": all_candidates,
        "candidates_trained_all_folds": trained_all,
        "candidates_trained_partial": trained_partial,
        "candidates_failed": failed_candidates,
        "candidates_failed_any_fold": failed_any,
        "per_candidate_fold_status": per_candidate_fold_status,
        "trainer_kind": environment.get("trainer_kind"),
        "resource_profile": environment.get("resource_profile"),
        "candidate_failures": all_failures,
        "model_outer_metrics": aggregate_models,
        "ensemble_outer_metrics": {
            **overall_report.to_dict(),
            "bootstrap": overall_bootstrap,
            "threshold_calibrated_on": "inner_oof_per_fold",
            "evaluation_context": "outer_validation_frozen_ensemble",
            "official_leaderboard_objective": "UNVERIFIED",
        },
        "fold_ensemble_metrics": [
            {
                "outer_fold": int(row["outer_fold"]),
                "selected_models": row["selected_models"],
                "weights": json.loads(row["weights_json"]),
                "thresholds": json.loads(row["thresholds_json"]),
                "micro_f1": row["micro_f1"],
                "macro_f1": row["macro_f1"],
                "decision_hash": row["decision_hash"],
            }
            for row in fold_ensemble_rows
        ],
        "headline_metrics": headline_metrics,
        "evaluation_statement": (
            "Metrics are outer-validation estimates from the nested protocol with "
            "ensemble subset/weights/thresholds selected on inner OOF only. They are "
            "not official leaderboard or test-set results. No statistical significance "
            "is claimed without paired analysis."
        ),
        "honesty_notes": [
            "Only candidates with recorded trainer artifacts are counted as trained; "
            "failed candidates are reported with their exact failure reason and no metrics.",
            "Outer-validation labels are read only after the frozen decision and outer "
            "prediction artifacts have been persisted.",
            "Bit-identical transformer weights are not guaranteed across hardware or libraries.",
        ],
    }
    write_json_atomic(run_dir / "run_summary.json", summary)

    report_markdown = render_markdown_report(
        summary=summary,
        model_results=model_results_frame,
        ensemble_results=ensemble_frame_csv,
        fold_metrics=fold_metrics_payload,
        experiment=experiment,
        environment=environment,
    )
    write_text_atomic(run_dir / "report.md", report_markdown)
    return summary


__all__ = ["write_aggregate_artifacts"]
