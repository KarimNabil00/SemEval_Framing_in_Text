"""Metrics that reproduce the official Subtask 1 scorer exactly.

The scorer maps an empty prediction list to the synthetic class ``None`` and
computes multi-label micro/macro F1 over the 14 frames plus ``None``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from st1.constants import LABELS, NONE_LABEL


def scoring_labels(frame_lists: Iterable[Sequence[str]]) -> list[list[str]]:
    """Empty -> ["None"], exactly as the official scorer does."""
    return [list(labels) if len(labels) else [NONE_LABEL] for labels in frame_lists]


def build_binarizer() -> MultiLabelBinarizer:
    mlb = MultiLabelBinarizer()
    mlb.fit([list(LABELS) + [NONE_LABEL]])
    return mlb


def micro_macro(gold: Iterable[Sequence[str]], pred: Iterable[Sequence[str]]) -> dict[str, float]:
    gold_scored = scoring_labels(gold)
    pred_scored = scoring_labels(pred)
    mlb = build_binarizer()
    y_gold = mlb.transform(gold_scored)
    y_pred = mlb.transform(pred_scored)
    return {
        "micro_f1": float(f1_score(y_gold, y_pred, average="micro", zero_division=1)),
        "macro_f1": float(f1_score(y_gold, y_pred, average="macro", zero_division=1)),
        "n_examples": len(gold_scored),
    }


def per_label_table(gold: Iterable[Sequence[str]], pred: Iterable[Sequence[str]]) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    gold_scored = scoring_labels(gold)
    pred_scored = scoring_labels(pred)
    mlb = build_binarizer()
    y_gold = mlb.transform(gold_scored)
    y_pred = mlb.transform(pred_scored)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_gold, y_pred, average=None, zero_division=1
    )
    return pd.DataFrame(
        {
            "label": list(mlb.classes_),
            "support": support.astype(int),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    ).sort_values("support", ascending=False)


def labels_from_probabilities(
    probabilities: np.ndarray,
    thresholds: float | Sequence[float],
    labels: Sequence[str] = LABELS,
) -> list[list[str]]:
    """Apply per-label thresholds; rows with no surviving label stay empty."""
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(labels):
        raise ValueError(f"Expected (n, {len(labels)}) probabilities, got {probabilities.shape}")

    if np.isscalar(thresholds):
        threshold_array = np.full(len(labels), float(thresholds))
    else:
        threshold_array = np.asarray(thresholds, dtype=float)
        if threshold_array.shape != (len(labels),):
            raise ValueError(f"Expected {len(labels)} thresholds, got {threshold_array.shape}")

    predictions: list[list[str]] = []
    for row in probabilities:
        predictions.append(
            [label for label, p, t in zip(labels, row, threshold_array, strict=True) if p >= t]
        )
    return predictions


def tune_global_threshold(
    gold: Sequence[Sequence[str]],
    probabilities: np.ndarray,
    grid: Sequence[float],
) -> dict[str, float]:
    best = {"threshold": 0.5, "micro_f1": -1.0}
    for threshold in grid:
        pred = labels_from_probabilities(probabilities, threshold)
        score = micro_macro(gold, pred)["micro_f1"]
        if score > best["micro_f1"]:
            best = {"threshold": float(threshold), "micro_f1": float(score)}
    return best


def tune_per_label_thresholds(
    gold: Sequence[Sequence[str]],
    probabilities: np.ndarray,
    *,
    grid: Sequence[float],
    start_threshold: float,
    min_positives: int = 50,
) -> dict:
    """Coordinate ascent on micro-F1, only for labels with enough support."""
    probabilities = np.asarray(probabilities)
    thresholds = np.full(len(LABELS), float(start_threshold))
    positives = np.array([sum(1 for labels in gold if label in labels) for label in LABELS])

    best_score = micro_macro(gold, labels_from_probabilities(probabilities, thresholds))["micro_f1"]

    for idx in range(len(LABELS)):
        if positives[idx] < min_positives:
            continue
        local_best = thresholds[idx]
        for candidate in grid:
            trial = thresholds.copy()
            trial[idx] = float(candidate)
            score = micro_macro(gold, labels_from_probabilities(probabilities, trial))["micro_f1"]
            if score > best_score + 1e-9:
                best_score = score
                local_best = float(candidate)
        thresholds[idx] = local_best

    return {
        "thresholds": thresholds.tolist(),
        "micro_f1": float(best_score),
        "min_positives": int(min_positives),
        "positives": {
            label: int(count) for label, count in zip(LABELS, positives, strict=True)
        },
    }
