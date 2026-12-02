"""Validation: offsets, labels, and submission files.

These checks are cheap and catch the failures that silently cost an entire
submission (wrong row count, unknown label, offset drift).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from st1.constants import LABELS, NONE_LABEL
from st1.data.articles import load_article, normalize_ws, slice_span
from st1.data.readers import read_annotations, read_participant


def validate_offsets(df: pd.DataFrame, raw_dir: str | Path) -> dict:
    """Re-slice every row and compare with the stored paragraph text."""
    raw_dir = Path(raw_dir)
    cache: dict[str, str] = {}
    mismatches = []

    for row in df.itertuples(index=False):
        if row.doc_id not in cache:
            cache[row.doc_id] = load_article(raw_dir / row.doc_id)
        sliced = normalize_ws(slice_span(cache[row.doc_id], int(row.start), int(row.end)))
        if sliced != normalize_ws(row.text):
            mismatches.append(
                {
                    "doc_id": row.doc_id,
                    "start": int(row.start),
                    "end": int(row.end),
                    "sliced": sliced[:120],
                    "stored": normalize_ws(row.text)[:120],
                }
            )

    return {
        "checked": int(len(df)),
        "mismatches": len(mismatches),
        "rate": len(mismatches) / len(df) if len(df) else 0.0,
        "examples": mismatches[:20],
    }


def validate_label_vocabulary(df: pd.DataFrame) -> dict:
    allowed = set(LABELS)
    unknown: set[str] = set()
    for labels in df["labels"]:
        unknown.update(label for label in labels if label not in allowed)
    if unknown:
        raise ValueError(f"Unknown labels found: {sorted(unknown)}")
    return {"labels": sorted(allowed), "num_labels": len(allowed)}


def validate_submission(pred_path: str | Path, participant_path: str | Path) -> dict:
    """Mirror the official scorer's structural checks before uploading."""
    predictions = read_annotations(pred_path)
    participant = read_participant(participant_path)

    pred_keys = [(r.doc_id, r.start, r.end) for r in predictions]
    part_keys = [(r.doc_id, r.start, r.end) for r in participant]

    problems = []
    if len(pred_keys) != len(part_keys):
        problems.append(f"row count {len(pred_keys)} != expected {len(part_keys)}")
    if pred_keys != part_keys:
        missing = [key for key in part_keys if key not in set(pred_keys)]
        extra = [key for key in pred_keys if key not in set(part_keys)]
        problems.append(
            f"rows differ from the participant file (missing={len(missing)}, extra={len(extra)}, "
            f"or order changed)"
        )

    allowed = set(LABELS)
    bad_labels = sorted({lbl for r in predictions for lbl in r.labels if lbl not in allowed})
    if bad_labels:
        problems.append(f"invalid labels: {bad_labels}")
    if any(NONE_LABEL in r.labels for r in predictions):
        problems.append("predictions must not contain the string 'None' (leave the field empty)")

    if problems:
        raise AssertionError("Invalid submission:\n  - " + "\n  - ".join(problems))

    frameless = sum(1 for r in predictions if not r.labels)
    return {
        "rows": len(predictions),
        "documents": len({r.doc_id for r in predictions}),
        "frameless": frameless,
        "frameless_rate": frameless / len(predictions) if predictions else 0.0,
    }
