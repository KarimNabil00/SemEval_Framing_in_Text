"""Stable row identity for OOF and prediction provenance.

Every row that enters cross-validation or inference is tied back to one
canonical source row through a deterministic ``row_id`` plus the positional
``source_index`` of the canonical frame. The identity is derived only from
content that survives reloads and reordering, never from labels.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SCHEMA_VERSION = "st1.oof.identity.v1"

_REQUIRED_SOURCE_COLUMNS = ("doc_id", "start", "end", "text_sha1")
_REQUIRED_IDENTITY_COLUMNS = (
    "row_id",
    "source_index",
    "doc_id",
    "para_idx",
    "start",
    "end",
    "text_sha1",
)


def make_row_id(doc_id: object, start: int, end: int, text_sha1: object) -> str:
    """Deterministic 16-hex-char id from the canonical source-row fields."""
    payload = f"{doc_id}|{int(start)}|{int(end)}|{text_sha1}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _has_missing(series: pd.Series) -> bool:
    return bool(series.isna().any())


def add_row_identity(
    df: pd.DataFrame,
    *,
    source_index_column: str = "source_index",
    row_id_column: str = "row_id",
) -> pd.DataFrame:
    """Return a copy with stable ``row_id`` and positional ``source_index``.

    ``source_index`` is the row position in the input frame (``0..n-1``). The
    canonical dataset loader yields a clean ``RangeIndex``, so this equals the
    original index for every frame produced by ``load_dataset``. The input is
    never mutated.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    missing = [column for column in _REQUIRED_SOURCE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"df is missing required column(s): {', '.join(missing)}")

    for column in _REQUIRED_SOURCE_COLUMNS:
        if _has_missing(df[column]):
            raise ValueError(f"{column} contains missing values")

    out = df.copy(deep=True)
    out[source_index_column] = np.arange(len(out), dtype=np.int64)
    out[row_id_column] = [
        make_row_id(doc_id, start, end, text_sha1)
        for doc_id, start, end, text_sha1 in zip(
            out["doc_id"].tolist(),
            out["start"].tolist(),
            out["end"].tolist(),
            out["text_sha1"].tolist(),
            strict=True,
        )
    ]
    return out


def validate_row_identity(df: pd.DataFrame, *, require_unique: bool = True) -> None:
    """Validate identity columns, nullability and uniqueness."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    missing = [column for column in _REQUIRED_IDENTITY_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"df is missing required column(s): {', '.join(missing)}")

    if _has_missing(df["row_id"]):
        raise ValueError("row_id contains missing values")
    if _has_missing(df["source_index"]):
        raise ValueError("source_index contains missing values")
    if not np.issubdtype(np.asarray(df["source_index"]).dtype, np.integer):
        raise ValueError("source_index must be integer")

    if require_unique:
        if df["row_id"].duplicated().any():
            duplicates = sorted(df.loc[df["row_id"].duplicated(), "row_id"].unique())
            raise ValueError(f"row_id is not unique: {duplicates[:5]}")
        if df["source_index"].duplicated().any():
            raise ValueError("source_index is not unique")
