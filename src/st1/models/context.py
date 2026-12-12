"""Build the model input string for every paragraph.

Modes (the D5 ablation ladder):
  paragraph          paragraph only
  title              paragraph | title
  neighbours         paragraph | previous | next          (``ctx`` is an alias)
  title_neighbours   paragraph | title | previous | next
The target paragraph is always FIRST so truncation cuts context, not the target.

Preprocessing contract
----------------------
Training text comes from the authoritative ``*-with-paragraphs.txt`` paragraph
column, which is whitespace-normalised (single spaces, no leading/trailing
whitespace). Participant inference slices the *raw* article, which still holds
CRLF, tabs and repeated spaces. To keep the tokenizer input identical, every
model-input component is passed through :func:`st1.data.articles.normalize_ws`
here. This is deliberately limited to the model input: stored `text`, row
keys and output offsets are never changed.
"""

from __future__ import annotations

import pandas as pd

from st1.data.articles import normalize_ws

SEP = " | "
_ALIASES = {
    "paragraph": "paragraph", "para": "paragraph",
    "title": "title",
    "neighbours": "neighbours", "neighbors": "neighbours", "ctx": "neighbours",
    "context": "neighbours", "window": "neighbours",
    "title_neighbours": "title_neighbours", "title_neighbors": "title_neighbours",
    "title+neighbours": "title_neighbours", "title_ctx": "title_neighbours",
    "title_context": "title_neighbours",
}


def _model_text(value: object) -> str:
    """Whitespace-normalise one model-input component.

    Idempotent for training text (already normalised) and required for raw
    participant slices. Never call this on offsets or the output writer path.
    """
    return normalize_ws(str(value))


def build_texts(df: pd.DataFrame, mode: str = "paragraph", window: int = 1) -> list[str]:
    """One string per row of ``df``, same row order. Needs doc_id, start, text, title."""
    key = _ALIASES.get(str(mode).lower())
    if key is None:
        raise ValueError(f"Unknown context mode {mode!r}; valid: {sorted(_ALIASES)}")

    d = df.reset_index(drop=True)
    texts = [_model_text(value) for value in d["text"].tolist()]
    if key == "paragraph":
        return texts

    use_title = key in ("title", "title_neighbours")
    use_nb = key in ("neighbours", "title_neighbours")
    out = list(texts)
    for _, grp in d.groupby("doc_id", sort=False):
        pos = grp.sort_values("start", kind="stable").index.tolist()
        title = ""
        if use_title and "title" in d.columns:
            title = _model_text(d.at[pos[0], "title"] or "")
        for k, i in enumerate(pos):
            parts = [texts[i]]
            if title:
                parts.append(title)
            if use_nb:
                parts += [texts[j] for j in pos[max(0, k - window):k]]
                parts += [texts[j] for j in pos[k + 1:k + 1 + window]]
            out[i] = SEP.join(parts)
    return out