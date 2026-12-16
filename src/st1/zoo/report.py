"""Markdown report rendering for the Model Zoo + ensemble experiment."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "n/a"
    if number == float("inf") or number == float("-inf"):
        return "n/a"
    return f"{number:.{digits}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in row) + " |")
    return "\n".join(lines) + "\n"


def _aggregate_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty or "scope" not in frame.columns:
        return []
    return frame.loc[frame["scope"] == "aggregate"].to_dict(orient="records")


def render_markdown_report(
    *,
    summary: dict[str, Any],
    model_results: pd.DataFrame,
    ensemble_results: pd.DataFrame,
    fold_metrics: dict[str, Any],
    experiment,
    environment: dict[str, Any],
) -> str:
    trainer_kind = str(environment.get("trainer_kind", "unknown"))
    trained_all = summary.get("candidates_trained_all_folds", [])
    trained_partial = summary.get("candidates_trained_partial", [])
    failed = summary.get("candidates_failed", [])
    failures = summary.get("candidate_failures", [])
    ensemble_metrics = summary.get("ensemble_outer_metrics", {})
    bootstrap = ensemble_metrics.get("bootstrap") or {}
    micro_ci = bootstrap.get("micro_f1") or {}
    macro_ci = bootstrap.get("macro_f1") or {}

    lines: list[str] = []
    lines.append(f"# Model Zoo + Ensemble Experiment Report — `{summary.get('run_id')}`\n")
    lines.append(
        "This report is generated from persisted artifacts of a single executed run. "
        "It does not claim official leaderboard or test-set performance.\n"
    )
    lines.append("## Honest scope\n")
    lines.append(
        "- **Implemented in the repository**: configurable Model Zoo candidates "
        "(`e2_xlmr_para`, `e3_xlmr_title`, `e6_roberta_ctx`, `e7_deberta_v3_base`, "
        "`e8_roberta_large`, `e9_electra_base`), inner-OOF-only ensemble subset/weight/"
        "threshold selection, frozen-decision outer evaluation, alignment validation, "
        "diagnostics, artifact provenance and resume checks.\n"
        "- **Locally tested / synthetically tested**: unit tests, leakage tests and a "
        "synthetic end-to-end run with an offline fake trainer exercise orchestration "
        "without downloading pretrained weights.\n"
        f"- **Actually trained in this run**: trainer kind recorded as `{trainer_kind}`. "
        f"Trained in all outer folds: {', '.join(trained_all) if trained_all else 'none'}; "
        f"trained in a subset of folds: {', '.join(trained_partial) if trained_partial else 'none'}; "
        f"failed / not completed: {', '.join(failed) if failed else 'none'}. "
        "A candidate is only counted as trained when its trainer artifacts were persisted; "
        "failed candidates are never reported as trained.\n"
        "- **Outer-fold evaluated**: the metrics below are outer-validation estimates from "
        "the document-clustered nested protocol (frozen inner-selected decisions).\n"
        "- **Official evaluation**: NOT RUN here. `official_leaderboard_objective = "
        f"{summary.get('protocol', {}).get('official_leaderboard_objective', 'UNVERIFIED')}`. "
        "No improvement or statistical significance is claimed.\n"
    )

    lines.append("## Run identity and protocol\n")
    lines.append(
        _table(
            ["Field", "Value"],
            [
                ["Run ID", summary.get("run_id")],
                ["Status", summary.get("status")],
                ["Config fingerprint", summary.get("config_fingerprint")],
                ["Source fingerprint", summary.get("source_fingerprint")],
                ["Git SHA", summary.get("git_sha")],
                ["Dataset SHA-256", summary.get("dataset", {}).get("sha256")],
                ["Rows / documents / clusters", f"{summary.get('dataset', {}).get('n_rows')} / {summary.get('dataset', {}).get('n_documents')} / {summary.get('dataset', {}).get('n_clusters')}"],
                ["Seed", summary.get("protocol", {}).get("seed")],
                ["Outer x inner folds", f"{summary.get('protocol', {}).get('outer_folds')} x {summary.get('protocol', {}).get('inner_folds')}"],
                ["Resource profile", (summary.get("resource_profile") or {}).get("name")],
                ["Trainer kind", trainer_kind],
                ["Python", environment.get("python_version")],
                ["Torch / CUDA", f"{(environment.get('packages') or {}).get('torch')} / {((environment.get('runtime') or {}).get('cuda_version'))}"],
                ["Platform", environment.get("platform")],
            ],
        )
    )

    lines.append("## Candidate results (aggregate outer validation)\n")
    aggregate_models = _aggregate_rows(model_results)
    rows = []
    for record in aggregate_models:
        rows.append(
            [
                str(record.get("candidate")),
                str(record.get("model_id")),
                str(record.get("input_format")),
                str(record.get("status")),
                _fmt(record.get("outer_micro_f1")),
                _fmt(record.get("outer_macro_f1")),
                _fmt(record.get("outer_macro_f1_defined")),
                str(record.get("outer_folds_evaluated") or ""),
                str(record.get("failure_stage") or ""),
                str(record.get("error") or ""),
            ]
        )
    lines.append(
        _table(
            [
                "Candidate",
                "Model",
                "Input",
                "Status",
                "Micro F1",
                "Macro F1",
                "Macro F1 (defined)",
                "Folds evaluated",
                "Failure stage",
                "Error",
            ],
            rows,
        )
    )
    lines.append(
        "Per-model outer metrics use each candidate's inner-OOF-calibrated per-label "
        "thresholds. Models with partial fold coverage are not directly comparable on "
        "the same rows.\n"
    )

    if failures:
        lines.append("## Candidate failure records\n")
        lines.append(
            _table(
                ["Outer fold", "Candidate", "Stage", "Error type", "Error"],
                [
                    [
                        str(item.get("outer_fold")),
                        str(item.get("candidate")),
                        str(item.get("stage")),
                        str(item.get("error_type")),
                        str(item.get("error")),
                    ]
                    for item in failures
                ],
            )
        )

    lines.append("## Per-fold ensemble decisions (selected on inner OOF, frozen)\n")
    fold_rows = []
    for row in fold_metrics.get("folds", []):
        decision = row.get("decision", {})
        weights = decision.get("weights", {})
        thresholds = decision.get("thresholds", [])
        fold_rows.append(
            [
                str(row.get("outer_fold")),
                "+".join(str(m) for m in decision.get("models", [])),
                json.dumps(weights, sort_keys=True),
                ", ".join(_fmt(value, 2) for value in thresholds),
                _fmt(decision.get("inner_metrics", {}).get("micro_f1")),
                _fmt(row.get("ensemble", {}).get("micro_f1")),
                _fmt(row.get("ensemble", {}).get("macro_f1")),
                str(decision.get("decision_hash", ""))[:16],
            ]
        )
    lines.append(
        _table(
            [
                "Fold",
                "Selected models",
                "Weights",
                "Per-label thresholds",
                "Inner OOF Micro F1",
                "Outer Micro F1",
                "Outer Macro F1",
                "Decision hash (prefix)",
            ],
            fold_rows,
        )
    )
    lines.append(
        "Every fold selected subset, weights and per-label thresholds using inner-OOF "
        "predictions on the outer-training rows only, persisted the frozen decision, and "
        "only then generated/evaluated outer-validation predictions.\n"
    )

    lines.append("## Aggregate outer-nested ensemble estimate\n")
    lines.append(
        _table(
            ["Metric", "Value", "Bootstrap 95% CI"],
            [
                [
                    "Micro F1",
                    _fmt(ensemble_metrics.get("micro_f1")),
                    f"[{_fmt(micro_ci.get('lower'))}, {_fmt(micro_ci.get('upper'))}]",
                ],
                [
                    "Macro F1",
                    _fmt(ensemble_metrics.get("macro_f1")),
                    f"[{_fmt(macro_ci.get('lower'))}, {_fmt(macro_ci.get('upper'))}]",
                ],
                ["Macro F1 (defined labels)", _fmt(ensemble_metrics.get("macro_f1_defined")), "n/a"],
                ["Examples", str(ensemble_metrics.get("n_examples")), "n/a"],
            ],
        )
    )
    lines.append(
        "Bootstrap intervals are cluster-level percentile intervals over the frozen outer "
        "predictions (per-fold decisions kept frozen). They quantify sampling variability "
        "of this estimate only; they are not a significance test against another model.\n"
    )

    lines.append("## Diagnostics summary\n")
    diagnostics_rows = []
    for row in fold_metrics.get("folds", []):
        diagnostics = row.get("diagnostics") or {}
        diversity = diagnostics.get("diversity") or {}
        pairwise = diversity.get("pairwise") or []
        disagreements = [float(item.get("prediction_disagreement_rate", 0.0)) for item in pairwise]
        error_jaccard = [float(item.get("error_jaccard", 0.0)) for item in pairwise if "error_jaccard" in item]
        comparison = diagnostics.get("ensemble_vs_models") or {}
        improved = sum(
            1 for item in comparison.values() if item.get("direction_micro_f1") == "improved"
        )
        degraded = sum(
            1 for item in comparison.values() if item.get("direction_micro_f1") == "degraded"
        )
        diagnostics_rows.append(
            [
                str(row.get("outer_fold")),
                str(len(pairwise)),
                _fmt(sum(disagreements) / len(disagreements) if disagreements else None, 3),
                _fmt(sum(error_jaccard) / len(error_jaccard) if error_jaccard else None, 3),
                f"{improved} improved / {degraded} degraded vs models",
            ]
        )
    lines.append(
        _table(
            ["Fold", "Model pairs", "Mean prediction disagreement", "Mean error Jaccard", "Micro F1 vs models"],
            diagnostics_rows,
        )
    )
    lines.append(
        "Full per-pair diversity, error-overlap and per-label metrics are in "
        "`fold_metrics.json`, `per_label_metrics.csv` and per-fold `diagnostics.json`.\n"
    )

    lines.append("## Artifacts\n")
    lines.append(
        "- Root: `experiment_config.json`, `environment.json`, `model_results.csv`, "
        "`per_label_metrics.csv`, `ensemble_results.csv`, `fold_metrics.json`, "
        "`run_summary.json`, `ensemble_weights.json`, `ensemble_thresholds.json`, "
        "`ensemble_oof.parquet`, `model_histories.json`, `manifest.json`, "
        "`checksums.sha256`, `artifacts.zip`.\n"
        "- Per outer fold: `outer/outer_XX/` with per-candidate config snapshots, inner OOF "
        "predictions/truth, thresholds, histories, model references/checkpoints (when "
        "enabled), outer predictions, frozen `decision.json`, ensemble probabilities/"
        "predictions and diagnostics.\n"
    )
    return "\n".join(lines)


__all__ = ["render_markdown_report"]
