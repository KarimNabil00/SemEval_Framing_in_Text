"""Paragraph splitting and model-input construction.

build_texts() mirrors src/st1/models/context.py from the research repo so that the
served model sees exactly the same input format as it did in training. Do not change
one without the other.
"""

from __future__ import annotations

import re

SEP = " | "
_BLANK_RUN = re.compile(r"(?:\r?\n[ \t]*){2,}")

_ALIASES = {
    "paragraph": "paragraph", "para": "paragraph",
    "title": "title",
    "neighbours": "neighbours", "neighbors": "neighbours", "ctx": "neighbours",
    "context": "neighbours", "window": "neighbours",
    "title_neighbours": "title_neighbours", "title_neighbors": "title_neighbours",
    "title+neighbours": "title_neighbours", "title_ctx": "title_neighbours",
    "title_context": "title_neighbours",
}


def normalize_ws(value: str) -> str:
    return " ".join(str(value).split())


def split_paragraphs(text: str) -> list[str]:
    """Blank-line separated paragraphs, like the task's own segmentation.

    If the pasted text has no blank lines but has line breaks, each line is a paragraph.
    """
    text = text.replace("\ufeff", "")
    parts = [p.strip() for p in _BLANK_RUN.split(text) if p.strip()]
    if len(parts) == 1 and "\n" in parts[0]:
        parts = [ln.strip() for ln in parts[0].splitlines() if ln.strip()]
    return parts


def canonical_mode(mode: str) -> str:
    key = _ALIASES.get((mode or "paragraph").lower())
    if key is None:
        raise ValueError(f"Unknown context mode {mode!r}; valid: {sorted(_ALIASES)}")
    return key


def build_texts(paragraphs: list[str], title: str = "", mode: str = "paragraph", window: int = 1) -> list[str]:
    key = canonical_mode(mode)
    texts = [normalize_ws(p) for p in paragraphs]
    if key == "paragraph":
        return texts
    use_title = key in ("title", "title_neighbours")
    use_nb = key in ("neighbours", "title_neighbours")
    title = normalize_ws(title) if use_title else ""
    out = []
    for k, t in enumerate(texts):
        parts = [t]
        if title:
            parts.append(title)
        if use_nb:
            parts += texts[max(0, k - window):k]
            parts += texts[k + 1:k + 1 + window]
        out.append(SEP.join(parts))
    return out
