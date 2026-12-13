"""The model-input text contract must match for training and inference.

Training text is whitespace-normalised; participant text is sliced raw. These
tests pin the boundary: only ``build_texts`` normalises, and only for the
tokenizer input. Stored text and row keys are untouched.
"""

from __future__ import annotations

import pandas as pd

from st1.data.articles import normalize_ws
from st1.models.context import SEP, build_texts


def _frame() -> pd.DataFrame:
    # Raw participant-style slices: CRLF, tabs, repeated spaces and padding.
    return pd.DataFrame(
        {
            "doc_id": ["doc", "doc", "doc"],
            "start": [0, 10, 20],
            "end": [9, 19, 29],
            "text": [
                "  Headline\ttitle  ",
                "First\r\n\r\nparagraph   with   spaces",
                "\tSecond paragraph\t\n",
            ],
            "title": ["  Headline\ttitle  "] * 3,
        }
    )


def test_paragraph_mode_normalises_raw_slices():
    out = build_texts(_frame(), mode="paragraph")
    assert out == [
        "Headline title",
        "First paragraph with spaces",
        "Second paragraph",
    ]


def test_normalisation_is_idempotent_for_training_text():
    frame = _frame()
    frame["text"] = frame["text"].map(normalize_ws)
    once = build_texts(frame, mode="paragraph")
    twice = build_texts(frame.assign(text=once), mode="paragraph")
    assert once == twice


def test_build_texts_does_not_mutate_stored_text():
    frame = _frame()
    before = frame["text"].tolist()
    build_texts(frame, mode="paragraph")
    assert frame["text"].tolist() == before


def test_title_mode_uses_normalised_title():
    out = build_texts(_frame(), mode="title")
    assert out == [
        f"Headline title{SEP}Headline title",
        f"First paragraph with spaces{SEP}Headline title",
        f"Second paragraph{SEP}Headline title",
    ]


def test_title_neighbours_puts_target_first_and_includes_normalised_neighbours():
    out = build_texts(_frame(), mode="title_neighbours", window=1)
    assert out[0] == f"Headline title{SEP}Headline title{SEP}First paragraph with spaces"
    assert out[1] == (
        f"First paragraph with spaces{SEP}Headline title{SEP}Headline title"
        f"{SEP}Second paragraph"
    )
    assert out[2] == (
        f"Second paragraph{SEP}Headline title{SEP}First paragraph with spaces"
    )


def test_unknown_mode_still_raises():
    import pytest

    with pytest.raises(ValueError, match="Unknown context mode"):
        build_texts(_frame(), mode="sentence")


def _unicode_frame(texts: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": ["doc"] * len(texts),
            "start": [index * 100 for index in range(len(texts))],
            "end": [index * 100 + 50 for index in range(len(texts))],
            "text": texts,
            "title": ["عنوان"] * len(texts),
        }
    )


def test_arabic_rtl_with_nbsp_line_separators_and_zero_width():
    texts = [
        "العربية\u00a0نص\u200b",          # NBSP is a separator; ZWSP is preserved
        "سطر\u2028جديد\u2029آخر",          # Unicode line/paragraph separators
        "\ufeffبادئة\u200bداخلية",         # BOM is not whitespace; preserved
    ]
    out = build_texts(_unicode_frame(texts), mode="paragraph")
    assert out == [
        "العربية نص\u200b",
        "سطر جديد آخر",
        "\ufeffبادئة\u200bداخلية",
    ]


def test_mixed_arabic_english_crlf_tabs_and_idempotence():
    raw = "  العربية\r\n\tEnglish\ttext  \u00a0مرة  another \u2028line "
    frame = _unicode_frame([raw])
    once = build_texts(frame, mode="paragraph")
    twice = build_texts(frame.assign(text=once), mode="paragraph")
    assert once == ["العربية English text مرة another line"]
    assert twice == once


def test_unicode_normalisation_does_not_touch_stored_text_or_keys():
    raw = "نص\u00a0عربي\r\n\tEnglish "
    frame = _unicode_frame([raw])
    before_text = frame["text"].tolist()
    before_keys = frame[["doc_id", "start", "end"]].copy()
    build_texts(frame, mode="title_neighbours", window=1)
    assert frame["text"].tolist() == before_text
    pd.testing.assert_frame_equal(frame[["doc_id", "start", "end"]], before_keys)

