"""Readers for every annotation flavour released for Subtask 1.

Two no-framing conventions coexist in the official files:

* ``subtask-1-annotations.txt``              -> empty label field
* ``subtask-1-annotations-with-paragraphs.txt`` -> ``-`` in the label field

Both mean "no framing" and must map to an empty label tuple. The string
``None`` must never appear in a prediction: the scorer adds it internally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from st1.constants import IGNORED_LABELS, LABEL_TO_ID, NONE_TOKEN


@dataclass(frozen=True)
class ParagraphRecord:
    doc_id: str
    start: int
    end: int
    labels: tuple[str, ...] = field(default_factory=tuple)
    text: str | None = None
    line_no: int = 0


def _iter_fields(path: str | Path):
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            yield line_no, [field.strip() for field in line.split("\t")]


def normalize_labels(raw_labels: list[str], *, strict: bool = True) -> tuple[str, ...]:
    """Drop empty fields, ``-`` placeholders and non-task labels like ``Other``."""
    cleaned: list[str] = []
    for label in raw_labels:
        if not label or label == NONE_TOKEN or label in IGNORED_LABELS:
            continue
        if label not in LABEL_TO_ID:
            if strict:
                raise ValueError(f"Unknown framing label: {label!r}")
            continue
        if label not in cleaned:
            cleaned.append(label)
    return tuple(cleaned)


def read_annotations(path: str | Path, *, strict: bool = True) -> list[ParagraphRecord]:
    """Read ``subtask-1-annotations.txt`` (no paragraph text)."""
    records: list[ParagraphRecord] = []
    for line_no, fields in _iter_fields(path):
        if len(fields) < 3 or not all(fields[:3]):
            raise ValueError(f"{path}:{line_no}: expected at least doc_id/start/end, got {fields!r}")
        records.append(
            ParagraphRecord(
                doc_id=fields[0],
                start=int(fields[1]),
                end=int(fields[2]),
                labels=normalize_labels(fields[3:], strict=strict),
                line_no=line_no,
            )
        )
    return records


def read_annotations_with_paragraphs(
    path: str | Path, *, strict: bool = True
) -> list[ParagraphRecord]:
    """Read ``subtask-1-annotations-with-paragraphs.txt``.

    Layout: ``doc_id  start  end  [label ...]  paragraph`` — the paragraph is
    always the LAST column, labels are everything between index 3 and the end.
    """
    records: list[ParagraphRecord] = []
    for line_no, fields in _iter_fields(path):
        if len(fields) < 4 or not all(fields[:3]):
            raise ValueError(
                f"{path}:{line_no}: expected doc_id/start/end/labels/paragraph, got {len(fields)} fields"
            )
        records.append(
            ParagraphRecord(
                doc_id=fields[0],
                start=int(fields[1]),
                end=int(fields[2]),
                labels=normalize_labels(fields[3:-1], strict=strict),
                text=fields[-1],
                line_no=line_no,
            )
        )
    return records


def read_participant(path: str | Path) -> list[ParagraphRecord]:
    """Read the test/dev input file (``doc_id start end``, no labels)."""
    records: list[ParagraphRecord] = []
    for line_no, fields in _iter_fields(path):
        if len(fields) < 3 or not all(fields[:3]):
            raise ValueError(f"{path}:{line_no}: expected doc_id/start/end, got {fields!r}")
        records.append(
            ParagraphRecord(
                doc_id=fields[0],
                start=int(fields[1]),
                end=int(fields[2]),
                line_no=line_no,
            )
        )
    return records


def read_prediction_file(path: str | Path) -> list[ParagraphRecord]:
    """Read a prediction file using the same tolerant rules as the scorer."""
    return read_annotations(path, strict=True)


def group_by_doc(records: list[ParagraphRecord]) -> dict[str, list[ParagraphRecord]]:
    grouped: dict[str, list[ParagraphRecord]] = {}
    for record in records:
        grouped.setdefault(record.doc_id, []).append(record)
    return grouped
