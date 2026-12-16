"""Ensemble diagnostics: per-model metrics, diversity and error overlap."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from st1.constants import LABELS
from st1.ensemble.alignment import validate_label_order, validate_probability_matrix
from st1.eval.metrics import labels_from_probabilities, per_label_table
from st1.eval.reporting import evaluate_predictions


def binary_label_matrix(predicted_labels: Sequence[Sequence[str]]) -> np.ndarray:
    allowed = {label: index for index, label in enumerate(LABELS)}
    matrix = np.zeros((len(predicted_labels), len(LABELS)), dtype=bool)
    for row_index, row_labels in enumerate(predicted_labels):
        for label in row_labels:
            if label not in allowed:
                raise ValueError(f"unknown predicted label: {label!r}")
            matrix[row_index, allowed[label]] = True
    return matrix


def set_jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def diversity_report(
    probabilities_by_model: Mapping[str, np.ndarray],
    predicted_by_model: Mapping[str, Sequence[Sequence[str]]],
    *,
    gold: Sequence[Sequence[str]] | None = None,
    labels: Sequence[str] = LABELS,
) -> dict:
    canonical = validate_label_order(labels)
    models = list(probabilities_by_model)
    if set(predicted_by_model) != set(models):
        raise ValueError("probability and prediction model sets must match")
    matrices = {
        model: validate_probability_matrix(
            probabilities_by_model[model], n_labels=len(canonical), context=f"model {model!r}"
        )
        for model in models
    }
    n_rows = next(iter(matrices.values())).shape[0] if matrices else 0
    for model, matrix in matrices.items():
        if matrix.shape[0] != n_rows:
            raise ValueError(f"model {model!r} has a different number of rows")
        if len(predicted_by_model[model]) != n_rows:
            raise ValueError(f"model {model!r} predictions do not match probability rows")
    binary = {
        model: binary_label_matrix(predicted_by_model[model]) for model in models
    }
    pairwise: list[dict] = []
    for i, left in enumerate(models):
        for right in models[i + 1 :]:
            prediction_disagreement = float(
                np.mean(np.any(binary[left] != binary[right], axis=1))
            )
            mean_jaccard = float(
                np.mean(
                    [
                        set_jaccard(set(predicted_by_model[left][row]), set(predicted_by_model[right][row]))
                        for row in range(n_rows)
                    ]
                )
            )
            probability_mae = float(
                np.mean(np.abs(matrices[left] - matrices[right]))
            )
            entry = {
                "left": left,
                "right": right,
                "prediction_disagreement_rate": prediction_disagreement,
                "mean_label_set_jaccard": mean_jaccard,
                "probability_mean_absolute_difference": probability_mae,
            }
            if gold is not None:
                if len(gold) != n_rows:
                    raise ValueError("gold length does not match prediction rows")
                gold_binary = binary_label_matrix(gold)
                left_wrong = np.any(binary[left] != gold_binary, axis=1)
                right_wrong = np.any(binary[right] != gold_binary, axis=1)
                both_wrong = left_wrong & right_wrong
                union_wrong = left_wrong | right_wrong
                entry["both_wrong_count"] = int(both_wrong.sum())
                entry["union_wrong_count"] = int(union_wrong.sum())
                entry["error_jaccard"] = (
                    float(both_wrong.sum() / union_wrong.sum())
                    if union_wrong.any()
                    else 1.0
                )
            pairwise.append(entry)

    errors: dict[str, dict] = {}
    if gold is not None:
        gold_binary = binary_label_matrix(gold)
        for model in models:
            wrong_rows = np.any(binary[model] != gold_binary, axis=1)
            errors[model] = {
                "wrong_rows": int(wrong_rows.sum()),
                "row_error_rate": float(wrong_rows.mean()) if n_rows else 0.0,
            }
    return {
        "models": models,
        "n_rows": int(n_rows),
        "pairwise": pairwise,
        "model_errors": errors,
    }


def model_metric_summary(
    gold: Sequence[Sequence[str]],
    probabilities_by_model: Mapping[str, np.ndarray],
    thresholds_by_model: Mapping[str, Sequence[float]],
    *,
    labels: Sequence[str] = LABELS,
) -> dict[str, dict]:
    canonical = validate_label_order(labels)
    results: dict[str, dict] = {}
    for model, probabilities in probabilities_by_model.items():
        if model not in thresholds_by_model:
            raise ValueError(f"missing thresholds for model {model!r}")
        matrix = validate_probability_matrix(
            probabilities, n_labels=len(canonical), context=f"model {model!r}"
        )
        predicted = labels_from_probabilities(matrix, thresholds_by_model[model], canonical)
        report = evaluate_predictions(gold, predicted)
        results[model] = {
            "micro_f1": float(report.micro_f1),
            "macro_f1": float(report.macro_f1),
            "macro_f1_defined": float(report.macro_f1_defined),
            "n_examples": int(report.n_examples),
            "support": dict(report.support),
            "per_label": report.per_label.to_dict(orient="records"),
        }
    return results


def compare_ensemble_to_models(
    ensemble_metrics: Mapping[str, float],
    model_metrics: Mapping[str, Mapping[str, float]],
) -> dict:
    comparison: dict[str, dict] = {}
    for model, metrics in model_metrics.items():
        comparison[model] = {}
        for metric in ("micro_f1", "macro_f1"):
            if metric in ensemble_metrics and metric in metrics:
                delta = float(ensemble_metrics[metric] - metrics[metric])
                comparison[model][f"delta_{metric}"] = delta
                comparison[model][f"direction_{metric}"] = (
                    "improved" if delta > 1e-12 else "degraded" if delta < -1e-12 else "tied"
                )
    return comparison


def per_label_records(
    *,
    gold: Sequence[Sequence[str]],
    predicted: Sequence[Sequence[str]],
    model: str,
    stage: str,
    outer_fold: int | None,
) -> list[dict]:
    table = per_label_table(gold, predicted)
    records = []
    for row in table.to_dict(orient="records"):
        records.append(
            {
                "stage": stage,
                "outer_fold": -1 if outer_fold is None else int(outer_fold),
                "model": model,
                "label": str(row["label"]),
                "support": int(row["support"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
            }
        )
    return records


__all__ = [
    "binary_label_matrix",
    "compare_ensemble_to_models",
    "diversity_report",
    "model_metric_summary",
    "per_label_records",
]
