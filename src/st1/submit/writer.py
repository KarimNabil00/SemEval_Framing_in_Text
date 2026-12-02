"""Prediction writer: the only place allowed to produce an official-format file."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from st1.constants import LABELS, NONE_LABEL
from st1.data.readers import ParagraphRecord, read_participant


def write_predictions(
    rows: Sequence[ParagraphRecord],
    labels_per_row: Sequence[Sequence[str]],
    path: str | Path,
) -> Path:
    """Write ``doc_id start end label...`` with LF endings and UTF-8.

    Rows are echoed verbatim from the participant file: same order, same
    integers. Nothing is recomputed here.
    """
    if len(rows) != len(labels_per_row):
        raise ValueError(f"Got {len(rows)} rows but {len(labels_per_row)} label lists")

    allowed = set(LABELS)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row, labels in zip(rows, labels_per_row, strict=True):
            cleaned = []
            for label in labels:
                if label == NONE_LABEL:
                    raise ValueError("Never write 'None' as a label; leave the field empty instead")
                if label not in allowed:
                    raise ValueError(f"Invalid label {label!r}")
                if label not in cleaned:
                    cleaned.append(label)
            handle.write(f"{row.doc_id}\t{row.start}\t{row.end}")
            if cleaned:
                handle.write("\t" + "\t".join(cleaned))
            handle.write("\n")
    return path


def write_from_participant(
    participant_path: str | Path,
    labels_per_row: Sequence[Sequence[str]],
    path: str | Path,
) -> Path:
    rows = read_participant(participant_path)
    return write_predictions(rows, labels_per_row, path)
