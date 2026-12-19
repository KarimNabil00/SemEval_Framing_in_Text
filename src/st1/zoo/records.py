"""Shared artifact/record building blocks for the zoo experiment."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from st1.constants import LABELS, NUM_LABELS
from st1.ensemble.alignment import validate_probability_matrix
from st1.eval.metrics import labels_from_probabilities, per_label_table
from st1.eval.reporting import bootstrap_metric_ci
from st1.train.artifacts import sha256_file, sha256_text

PREDICTION_SCHEMA_VERSION = "st1.oof.predictions.v1"
LABEL_ORDER_COLUMN = "label_order"

_BASE_PREDICTION_COLUMNS = (
    "schema_version",
    "label_order",
    "row_id",
    "source_index",
    "doc_id",
    "para_idx",
    "start",
    "end",
    "text_sha1",
    "cluster_id",
    "seed",
    "outer_fold",
    "inner_fold",
    "stage",
    "candidate",
)


def safe_name(name: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(name)
    )


def prediction_frame(
    nested,
    *,
    positions: np.ndarray,
    probabilities: np.ndarray,
    thresholds,
    candidate: str,
    outer_fold: int,
    seed: int,
    stage: str,
    inner_fold: np.ndarray | int = -1,
    threshold_artifact_id: str = "",
    model_artifact_id: str = "",
) -> pd.DataFrame:
    """Build a canonical prediction frame (never contains gold labels)."""
    positions = np.asarray(positions, dtype=np.int64)
    probs = validate_probability_matrix(
        probabilities,
        n_labels=NUM_LABELS,
        n_rows=len(positions),
        context=f"{candidate} {stage}",
    )
    source = nested.frame.iloc[positions].reset_index(drop=True)
    if isinstance(inner_fold, (int, np.integer)):
        if int(inner_fold) < 0:
            inner_values = pd.array([pd.NA] * len(positions), dtype="Int64")
        else:
            inner_values = pd.array(
                np.full(len(positions), int(inner_fold), dtype=np.int64), dtype="Int64"
            )
    else:
        values = np.asarray(inner_fold, dtype=np.int64)
        if values.shape != (len(positions),):
            raise ValueError("inner_fold must align with positions")
        if (values < 0).any():
            raise ValueError("inner_fold values must be non-negative")
        inner_values = pd.array(values, dtype="Int64")

    frame = pd.DataFrame(
        {
            "schema_version": PREDICTION_SCHEMA_VERSION,
            "label_order": json.dumps(list(LABELS)),
            "row_id": source["row_id"].to_numpy(),
            "source_index": source["source_index"].to_numpy(),
            "doc_id": source["doc_id"].to_numpy(),
            "para_idx": source["para_idx"].to_numpy(),
            "start": source["start"].to_numpy(),
            "end": source["end"].to_numpy(),
            "text_sha1": source["text_sha1"].to_numpy(),
            "cluster_id": source["doc_id"].map(nested.clusters).to_numpy(),
            "seed": np.full(len(positions), int(seed), dtype=np.int64),
            "outer_fold": np.full(len(positions), int(outer_fold), dtype=np.int64),
            "inner_fold": inner_values,
            "stage": np.full(len(positions), str(stage), dtype=object),
            "candidate": np.full(len(positions), str(candidate), dtype=object),
            "predicted_labels": labels_from_probabilities(probs, thresholds),
            "threshold_artifact_id": np.full(
                len(positions), str(threshold_artifact_id), dtype=object
            ),
            "model_artifact_id": np.full(
                len(positions), str(model_artifact_id), dtype=object
            ),
        }
    )
    columns = list(_BASE_PREDICTION_COLUMNS)
    columns.extend(f"prob_{label}" for label in LABELS)
    columns.extend(
        ["predicted_labels", "threshold_artifact_id", "model_artifact_id"]
    )
    for label in LABELS:
        frame[f"prob_{label}"] = probs[:, LABELS.index(label)]
    return frame[columns]


def truth_frame(nested, *, positions: np.ndarray) -> pd.DataFrame:
    """Separate truth artifact; written only after predictions are frozen."""
    source = nested.frame.iloc[np.asarray(positions, dtype=np.int64)].reset_index(drop=True)
    return pd.DataFrame(
        {
            "row_id": source["row_id"].to_numpy(),
            "source_index": source["source_index"].to_numpy(),
            "doc_id": source["doc_id"].to_numpy(),
            "para_idx": source["para_idx"].to_numpy(),
            "start": source["start"].to_numpy(),
            "end": source["end"].to_numpy(),
            "text_sha1": source["text_sha1"].to_numpy(),
            "cluster_id": source["doc_id"].map(nested.clusters).to_numpy(),
            "labels": source["labels"].tolist(),
            "label_order": [json.dumps(list(LABELS))] * len(source),
        }
    )


def split_manifest_frame(nested, outer_splits, inner_splits, *, seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for outer_index, outer in enumerate(outer_splits):
        inner_val = np.full(len(nested.frame), -1, dtype=np.int64)
        inner_role = np.full(len(nested.frame), "outer_val", dtype=object)
        for inner_index, split in enumerate(inner_splits[outer_index]):
            global_val = outer.train_idx[np.asarray(split.val_idx, dtype=np.int64)]
            global_train = outer.train_idx[np.asarray(split.train_idx, dtype=np.int64)]
            inner_val[global_val] = inner_index
            inner_role[global_val] = "inner_val"
            inner_role[global_train] = "inner_train"
        val_set = set(outer.val_idx.tolist())
        group_values = nested.groups
        for position in range(len(nested.frame)):
            row = nested.frame.iloc[position]
            rows.append(
                {
                    "seed": int(seed),
                    "outer_fold": int(outer_index),
                    "outer_role": (
                        "outer_val" if position in val_set else "outer_train"
                    ),
                    "inner_fold": int(inner_val[position]),
                    "inner_role": str(inner_role[position]),
                    "row_id": str(row["row_id"]),
                    "doc_id": str(row["doc_id"]),
                    "para_idx": int(row["para_idx"]),
                    "cluster_id": str(group_values[position]),
                }
            )
    return pd.DataFrame(rows)


def per_label_rows(
    gold,
    predicted,
    *,
    stage: str,
    entity: str,
    outer_fold: int,
) -> list[dict[str, Any]]:
    table = per_label_table(gold, predicted)
    rows = []
    for record in table.to_dict(orient="records"):
        rows.append(
            {
                "stage": str(stage),
                "outer_fold": int(outer_fold),
                "entity": str(entity),
                "label": str(record["label"]),
                "support": int(record["support"]),
                "precision": float(record["precision"]),
                "recall": float(record["recall"]),
                "f1": float(record["f1"]),
            }
        )
    return rows


def safe_bootstrap(gold, predicted, groups, settings) -> dict:
    try:
        return bootstrap_metric_ci(
            gold,
            predicted,
            groups,
            n_resamples=int(settings.bootstrap_n_resamples),
            confidence=float(settings.bootstrap_confidence),
            seed=int(settings.bootstrap_seed),
        )
    except (ValueError, TypeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def hash_tree(root: str | Path, *, exclude: set[str] | None = None) -> dict[str, str]:
    root = Path(root)
    excluded = set(exclude or ())
    hashes: dict[str, str] = {}
    if not root.exists():
        return hashes
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in excluded or relative.endswith(".tmp"):
            continue
        if "__pycache__" in Path(relative).parts:
            continue
        hashes[relative] = sha256_file(path)
    return hashes


def verify_file_hashes(root: str | Path, expected: Mapping[str, str]) -> None:
    root = Path(root)
    for relative, digest in expected.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing artifact: {relative}")
        actual = sha256_file(path)
        if actual != digest:
            raise ValueError(
                f"artifact hash mismatch for {relative}: expected {digest}, got {actual}"
            )


def split_hash(frame: pd.DataFrame) -> str:
    return sha256_text(frame.to_csv(index=False))


def decision_summary(decision: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "models": list(decision["models"]),
        "weights": dict(decision["weights"]),
        "thresholds": [float(value) for value in decision["thresholds"]],
        "decision_hash": str(decision["decision_hash"]),
        "inner_metrics": dict(decision.get("inner_metrics", {})),
        "weight_search_score": float(decision.get("weight_search_score", 0.0)),
        "calibration_score": float(decision.get("calibration_score", 0.0)),
        "combination_count": int(decision.get("combination_count", 0)),
    }


def threshold_summary(artifact: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "thresholds": [float(value) for value in artifact["thresholds"]],
        "labels": list(artifact["labels"]),
        "calibrated_on": str(artifact["calibrated_on"]),
        "status": dict(artifact.get("status", {})),
        "support": dict(artifact.get("support", {})),
        "objective": str(artifact.get("objective")),
    }


def normalize_list_column(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Convert parquet list/array cells back to plain Python label lists."""
    if column not in frame.columns:
        return frame
    normalized = frame.copy()
    values = []
    for value in normalized[column].tolist():
        if value is None:
            values.append([])
        elif isinstance(value, (str, bytes)):
            raise ValueError(f"column {column!r} must contain label lists, got a scalar")
        else:
            values.append([str(item) for item in list(value)])
    normalized[column] = pd.Series(values, index=normalized.index, dtype=object)
    return normalized


def normalize_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return normalize_list_column(frame, "predicted_labels")


def normalize_truth_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return normalize_list_column(frame, "labels")


def aggregate_frames(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        raise ValueError("no prediction frames to aggregate")
    combined = pd.concat(
        [normalize_prediction_frame(frame) for frame in frames], ignore_index=True
    )
    if combined["row_id"].duplicated().any():
        raise ValueError("aggregated outer predictions contain duplicate row_id values")
    if "source_index" in combined.columns:
        combined = combined.sort_values(
            ["source_index", "row_id"], kind="mergesort"
        ).reset_index(drop=True)
    else:
        combined = combined.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    return combined


__all__ = [
    "LABEL_ORDER_COLUMN",
    "PREDICTION_SCHEMA_VERSION",
    "aggregate_frames",
    "decision_summary",
    "hash_tree",
    "normalize_prediction_frame",
    "normalize_truth_frame",
    "per_label_rows",
    "prediction_frame",
    "safe_bootstrap",
    "safe_name",
    "split_hash",
    "split_manifest_frame",
    "threshold_summary",
    "truth_frame",
    "verify_file_hashes",
]
