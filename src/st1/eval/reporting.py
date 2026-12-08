"""Reporting helpers: official-compatible metrics plus honest diagnostics.

``micro_f1`` and ``macro_f1`` reproduce the official scorer exactly. Every
additional number is clearly diagnostic and must carry its evaluation context
(``inner_selection``, ``outer_nested``, ``legacy_tuned_oof``...) in the caller's
report.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from st1.constants import LABELS, NONE_LABEL
from st1.eval.calibration import ThresholdArtifact
from st1.eval.metrics import micro_macro, per_label_table


@dataclass(frozen=True)
class MetricReport:
    micro_f1: float
    macro_f1: float
    macro_f1_defined: float
    n_examples: int
    n_labels_defined: int
    support: dict[str, int]
    per_label: pd.DataFrame

    def to_dict(self) -> dict:
        return {
            "micro_f1": float(self.micro_f1),
            "macro_f1": float(self.macro_f1),
            "macro_f1_defined": float(self.macro_f1_defined),
            "n_examples": int(self.n_examples),
            "n_labels_defined": int(self.n_labels_defined),
            "support": {key: int(value) for key, value in self.support.items()},
        }


def evaluate_predictions(
    gold: Sequence[Sequence[str]],
    pred: Sequence[Sequence[str]],
    *,
    include_per_label: bool = True,
) -> MetricReport:
    """Official-compatible micro/macro plus defined-label diagnostics."""
    gold = list(gold)
    pred = list(pred)
    if not gold:
        raise ValueError("gold must contain at least one row")
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} rows but pred has {len(pred)}")

    scores = micro_macro(gold, pred)
    table = per_label_table(gold, pred)

    support = {label: 0 for label in (*LABELS, NONE_LABEL)}
    for row in table.itertuples(index=False):
        support[str(row.label)] = int(row.support)

    defined = table[table["support"] > 0]
    macro_defined = float(defined["f1"].mean()) if len(defined) else 0.0

    return MetricReport(
        micro_f1=float(scores["micro_f1"]),
        macro_f1=float(scores["macro_f1"]),
        macro_f1_defined=macro_defined,
        n_examples=len(gold),
        n_labels_defined=int(len(defined)),
        support=support,
        per_label=table if include_per_label else pd.DataFrame(),
    )


def _group_key(value: object) -> tuple[str, str]:
    return (type(value).__name__, str(value))


def bootstrap_metric_ci(
    gold: Sequence[Sequence[str]],
    pred: Sequence[Sequence[str]],
    groups: Sequence[object],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    metrics: Sequence[str] = ("micro_f1", "macro_f1"),
) -> dict[str, dict[str, float]]:
    """Cluster-level percentile bootstrap.

    Rows of one cluster are always sampled together, respecting the within-article
    correlation that document-grouped evaluation is meant to protect against.
    """
    gold = list(gold)
    pred = list(pred)
    groups = list(groups)
    if not gold:
        raise ValueError("gold must contain at least one row")
    if not (len(gold) == len(pred) == len(groups)):
        raise ValueError("gold, pred and groups must have the same length")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must lie in (0, 1)")

    ordered = sorted(dict.fromkeys(groups), key=_group_key)
    if len(ordered) < 2:
        raise ValueError("bootstrap needs at least two clusters")

    positions = {group: [] for group in ordered}
    for index, group in enumerate(groups):
        positions[group].append(index)
    index_arrays = [np.asarray(positions[group], dtype=np.int64) for group in ordered]

    rng = np.random.default_rng(int(seed))
    samples: dict[str, list[float]] = {metric: [] for metric in metrics}
    for _ in range(n_resamples):
        chosen = rng.integers(0, len(index_arrays), size=len(index_arrays))
        rows = np.concatenate([index_arrays[position] for position in chosen])
        scores = micro_macro([gold[i] for i in rows], [pred[i] for i in rows])
        for metric in metrics:
            samples[metric].append(float(scores[metric]))

    alpha = (1.0 - float(confidence)) / 2.0
    result: dict[str, dict[str, float]] = {}
    for metric in metrics:
        values = np.asarray(samples[metric], dtype=float)
        result[metric] = {
            "lower": float(np.percentile(values, 100 * alpha)),
            "upper": float(np.percentile(values, 100 * (1 - alpha))),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "n_resamples": int(n_resamples),
            "confidence": float(confidence),
        }
    return result


def threshold_stability_table(artifacts: Sequence[ThresholdArtifact]) -> pd.DataFrame:
    """Per-label threshold distribution and status counts across folds."""
    if not artifacts:
        raise ValueError("at least one threshold artifact is required")
    rows = []
    for index, label in enumerate(LABELS):
        values = [artifact.thresholds[index] for artifact in artifacts]
        statuses = [artifact.status.get(label, "unknown") for artifact in artifacts]
        rows.append(
            {
                "label": label,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=0)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "n": len(values),
                "tuned": statuses.count("tuned"),
                "fallback_low_support": statuses.count("fallback_low_support"),
                "fallback_undefined": statuses.count("fallback_undefined"),
            }
        )
    return pd.DataFrame(rows)
