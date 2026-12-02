"""Reading raw articles and slicing paragraph spans.

The single most important rule in this task: character offsets refer to the
original file content, *including* CRLF as two characters. Always read with
``newline=""`` so Python does not silently translate line endings.
"""

from __future__ import annotations

import re
from pathlib import Path

_BLANK_RUN = re.compile(r"(?:\r?\n[ \t]*){2,}")


def load_article(path: str | Path) -> str:
    """Read a UTF-8 article exactly as stored (BOM kept, CRLF preserved).

    The BOM must be kept: a few raw documents start with ``\\ufeff`` and the
    official character offsets were computed against the file *including* it.
    Stripping the BOM shifts every offset in those documents by one.
    """
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return handle.read()


def slice_span(text: str, start: int, end: int) -> str:
    """Slice a span without touching the source string."""
    if start < 0 or end < start or end > len(text):
        raise ValueError(f"Invalid span ({start}, {end}) for text of length {len(text)}")
    return text[start:end]


def normalize_ws(value: str) -> str:
    """Whitespace-normalise for comparisons only; never for offsets."""
    return " ".join(value.split())


def article_title(text: str) -> str:
    """Title is the first row of the article file (empty if absent)."""
    first_line = text.split("\n", 1)[0]
    return first_line.strip()


def iter_paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Blank-line separated paragraph spans, used for coverage audits only."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BLANK_RUN.finditer(text):
        if text[start : match.start()].strip():
            spans.append((start, match.start()))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans
