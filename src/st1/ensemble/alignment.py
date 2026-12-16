"""Prediction alignment and validation for ensemble construction.

Ensembles are only formed after proving that every contributing prediction
artifact refers to the same rows, in the same order, with the canonical label
ordering and valid probability matrices. Any discrepancy fails closed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from st1.constants import LABELS

ZOO_PREDICTION_SCHEMA_VERSION = "st1.oof.predictions.v1"
LABEL_ORDER_COLUMN = "label_order"


class AlignmentError(ValueError):
    """Raised when prediction artifacts cannot be safely aligned."""


def validate_label_order(labels: Sequence[str], *, canonical: Sequence[str] = LABELS) -> tuple[str, ...]:
    values = tuple(str(label) for label in labels)
    if values != tuple(canonical):
        raise AlignmentError(
            "label order does not match the canonical LABELS order; "
            f"expected {list(canonical)}, got {list(values)}"
        )
    if len(set(values)) != len(values):
        raise AlignmentError("label order contains duplicate labels")
    return values


def validate_probability_matrix(
    values,
    *,
    n_labels: int = len(LABELS),
    n_rows: int | None = None,
    context: str = "probabilities",
) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != int(n_labels):
        raise AlignmentError(
            f"{context}: expected shape (n, {int(n_labels)}), got {array.shape}"
        )
    if array.shape[0] == 0:
        raise AlignmentError(f"{context}: probability matrix has no rows")
    if n_rows is not None and array.shape[0] != int(n_rows):
        raise AlignmentError(
            f"{context}: expected {int(n_rows)} rows, got {array.shape[0]}"
        )
    if not np.isfinite(array).all():
        raise AlignmentError(f"{context}: probabilities contain non-finite values")
    if ((array < 0.0) | (array > 1.0)).any():
        raise AlignmentError(f"{context}: probabilities must lie in [0, 1]")
    return array


def _probability_columns(labels: Sequence[str]) -> list[str]:
    return [f"prob_{label}" for label in labels]


def validate_prediction_frame_for_ensemble(
    frame: pd.DataFrame,
    *,
    labels: Sequence[str] = LABELS,
    context: str = "prediction frame",
    require_label_order_column: bool = False,
) -> np.ndarray:
    """Validate one prediction artifact and return its (n, 14) probabilities."""
    if not isinstance(frame, pd.DataFrame):
        raise AlignmentError(f"{context}: prediction artifact must be a DataFrame")
    canonical = validate_label_order(labels)
    required = ("row_id", "doc_id", "para_idx", *_probability_columns(canonical))
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise AlignmentError(f"{context}: missing column(s): {', '.join(missing)}")
    if "labels" in frame.columns or "n_labels" in frame.columns:
        raise AlignmentError(f"{context}: prediction artifact contains gold label columns")
    if frame.empty:
        raise AlignmentError(f"{context}: prediction artifact is empty")
    if frame["row_id"].isna().any() or frame["doc_id"].isna().any() or frame["para_idx"].isna().any():
        raise AlignmentError(f"{context}: sample identifiers contain missing values")
    row_ids = frame["row_id"].astype(str)
    if row_ids.duplicated().any():
        duplicates = sorted(row_ids[row_ids.duplicated()].unique())[:5]
        raise AlignmentError(f"{context}: duplicate sample IDs: {duplicates}")

    prob_columns = [column for column in frame.columns if str(column).startswith("prob_")]
    expected_prob_columns = _probability_columns(canonical)
    if prob_columns != expected_prob_columns:
        raise AlignmentError(
            f"{context}: probability columns/label order do not match canonical LABELS; "
            f"expected {expected_prob_columns}, got {prob_columns}"
        )
    probabilities = validate_probability_matrix(
        frame[expected_prob_columns].to_numpy(dtype=float),
        n_labels=len(canonical),
        n_rows=len(frame),
        context=context,
    )

    if LABEL_ORDER_COLUMN in frame.columns:
        raw_orders = frame[LABEL_ORDER_COLUMN].tolist()
        for value in raw_orders:
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError as exc:
                    raise AlignmentError(
                        f"{context}: invalid {LABEL_ORDER_COLUMN} JSON"
                    ) from exc
            else:
                parsed = value
            if isinstance(parsed, (list, tuple)):
                validate_label_order(parsed)
            else:
                raise AlignmentError(f"{context}: {LABEL_ORDER_COLUMN} must encode a label list")
    elif require_label_order_column:
        raise AlignmentError(f"{context}: missing required {LABEL_ORDER_COLUMN} column")

    if "predicted_labels" in frame.columns:
        allowed = set(canonical)
        for row_index, row_labels in enumerate(frame["predicted_labels"].tolist()):
            if isinstance(row_labels, str) or row_labels is None:
                raise AlignmentError(
                    f"{context}: predicted_labels row {row_index} must be a list of labels"
                )
            unknown = [label for label in row_labels if label not in allowed]
            if unknown:
                raise AlignmentError(f"{context}: unknown predicted labels {unknown}")
    return probabilities


def align_prediction_frames(
    frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    *,
    model_ids: Sequence[str] | None = None,
    expected_row_ids: Sequence[str] | None = None,
    labels: Sequence[str] = LABELS,
) -> tuple[list[str], dict[str, np.ndarray], pd.DataFrame]:
    """Strictly align prediction frames from several models.

    Returns ``(row_ids, probabilities_by_model, reference_metadata)`` where
    ``reference_metadata`` contains ``doc_id`` and ``para_idx`` for each row.
    Row identifiers must be unique, non-missing and present in the exact same
    order in every frame. Any missing/extra row, duplicate or label-order
    mismatch raises :class:`AlignmentError`.
    """
    canonical = validate_label_order(labels)
    if isinstance(frames, Mapping):
        items = [(str(key), value) for key, value in frames.items()]
    else:
        if model_ids is None:
            items = [(str(index), value) for index, value in enumerate(frames)]
        else:
            if len(model_ids) != len(frames):
                raise AlignmentError("model_ids length does not match number of frames")
            items = [(str(name), value) for name, value in zip(model_ids, frames, strict=True)]
    if not items:
        raise AlignmentError("at least one prediction frame is required")

    reference_ids: list[str] | None = None
    reference_meta: pd.DataFrame | None = None
    probabilities: dict[str, np.ndarray] = {}
    seen_models: set[str] = set()
    for model_id, frame in items:
        if model_id in seen_models:
            raise AlignmentError(f"duplicate model id in alignment input: {model_id!r}")
        seen_models.add(model_id)
        context = f"model {model_id!r}"
        probs = validate_prediction_frame_for_ensemble(
            frame, labels=canonical, context=context
        )
        ids = [str(value) for value in frame["row_id"].tolist()]
        if len(set(ids)) != len(ids):
            raise AlignmentError(f"{context}: duplicate sample IDs")
        meta = frame[["row_id", "doc_id", "para_idx"]].copy()
        meta["row_id"] = ids
        if reference_ids is None:
            reference_ids = ids
            reference_meta = meta.reset_index(drop=True)
            if expected_row_ids is not None:
                expected = [str(value) for value in expected_row_ids]
                if len(set(expected)) != len(expected):
                    raise AlignmentError("expected_row_ids contains duplicate values")
                if set(expected) != set(ids):
                    missing = sorted(set(expected) - set(ids))[:5]
                    extra = sorted(set(ids) - set(expected))[:5]
                    raise AlignmentError(
                        f"{context}: sample IDs do not match expected rows "
                        f"(missing={missing}, extra={extra})"
                    )
                if ids != expected:
                    raise AlignmentError(
                        f"{context}: sample ID order differs from the expected order"
                    )
        else:
            assert reference_meta is not None and reference_ids is not None
            if ids != reference_ids:
                if set(ids) != set(reference_ids):
                    missing = sorted(set(reference_ids) - set(ids))[:5]
                    extra = sorted(set(ids) - set(reference_ids))[:5]
                    raise AlignmentError(
                        f"{context}: sample IDs differ from the reference model "
                        f"(missing={missing}, extra={extra})"
                    )
                raise AlignmentError(
                    f"{context}: sample ID order differs from the reference model"
                )
            left = reference_meta[["doc_id", "para_idx"]].reset_index(drop=True)
            right = meta[["doc_id", "para_idx"]].reset_index(drop=True)
            mismatch = (left["doc_id"].astype(str) != right["doc_id"].astype(str)) | (
                left["para_idx"].astype(str) != right["para_idx"].astype(str)
            )
            if mismatch.any():
                index = int(np.flatnonzero(mismatch.to_numpy())[0])
                raise AlignmentError(
                    f"{context}: doc_id/para_idx disagree with the reference model "
                    f"at row {index} ({reference_ids[index]})"
                )
        probabilities[model_id] = probs

    assert reference_ids is not None and reference_meta is not None
    return reference_ids, probabilities, reference_meta


def aligned_probability_stack(
    frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    *,
    model_ids: Sequence[str] | None = None,
    expected_row_ids: Sequence[str] | None = None,
    labels: Sequence[str] = LABELS,
) -> tuple[list[str], list[str], np.ndarray, pd.DataFrame]:
    """Align frames and return ``(model_ids, row_ids, stack, metadata)``."""
    row_ids, by_model, meta = align_prediction_frames(
        frames,
        model_ids=model_ids,
        expected_row_ids=expected_row_ids,
        labels=labels,
    )
    ordered_models = [str(key) for key in by_model]
    stack = np.stack([by_model[model] for model in ordered_models], axis=0)
    return ordered_models, row_ids, stack, meta
