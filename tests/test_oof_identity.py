from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from st1.data.identity import add_row_identity, make_row_id, validate_row_identity


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": ["doc_b", "doc_a", "doc_a"],
            "para_idx": [0, 0, 1],
            "start": [10, 0, 20],
            "end": [20, 10, 30],
            "text": ["first", "second", "third"],
            "text_sha1": ["bbbbbbbbbbbbbbbb", "aaaaaaaaaaaaaaaa", "cccccccccccccccc"],
        }
    )


def test_make_row_id_is_deterministic_and_sixteen_hex_chars():
    first = make_row_id("doc_a", 0, 10, "aaaaaaaaaaaaaaaa")
    second = make_row_id("doc_a", 0, 10, "aaaaaaaaaaaaaaaa")
    assert first == second
    assert len(first) == 16
    int(first, 16)


def test_make_row_id_changes_with_every_field():
    base = make_row_id("doc_a", 0, 10, "aaaaaaaaaaaaaaaa")
    assert make_row_id("doc_b", 0, 10, "aaaaaaaaaaaaaaaa") != base
    assert make_row_id("doc_a", 1, 10, "aaaaaaaaaaaaaaaa") != base
    assert make_row_id("doc_a", 0, 11, "aaaaaaaaaaaaaaaa") != base
    assert make_row_id("doc_a", 0, 10, "bbbbbbbbbbbbbbbb") != base


def test_add_row_identity_is_non_mutating_and_positional():
    frame = _frame()
    before = frame.copy(deep=True)
    out = add_row_identity(frame)

    pd.testing.assert_frame_equal(frame, before)
    assert "row_id" not in frame.columns
    assert out["source_index"].tolist() == [0, 1, 2]
    assert out["row_id"].is_unique
    assert out["row_id"].tolist() == [
        make_row_id(row.doc_id, row.start, row.end, row.text_sha1)
        for row in frame.itertuples(index=False)
    ]


def test_add_row_identity_requires_source_columns():
    frame = _frame().drop(columns=["text_sha1"])
    with pytest.raises(ValueError, match="text_sha1"):
        add_row_identity(frame)


def test_add_row_identity_rejects_missing_values():
    frame = _frame()
    frame.loc[1, "start"] = np.nan
    with pytest.raises(ValueError, match="start contains missing values"):
        add_row_identity(frame)


def test_validate_row_identity_accepts_valid_frame():
    out = add_row_identity(_frame())
    validate_row_identity(out)


def test_validate_row_identity_rejects_missing_columns():
    out = add_row_identity(_frame()).drop(columns=["row_id"])
    with pytest.raises(ValueError, match="row_id"):
        validate_row_identity(out)


def test_validate_row_identity_rejects_duplicate_row_ids():
    out = add_row_identity(_frame())
    out.loc[1, "row_id"] = out.loc[0, "row_id"]
    with pytest.raises(ValueError, match="row_id is not unique"):
        validate_row_identity(out)


def test_validate_row_identity_rejects_duplicate_source_index():
    out = add_row_identity(_frame())
    out.loc[1, "source_index"] = out.loc[0, "source_index"]
    with pytest.raises(ValueError, match="source_index is not unique"):
        validate_row_identity(out)


def test_validate_row_identity_requires_integer_source_index():
    out = add_row_identity(_frame())
    out["source_index"] = out["source_index"].astype(str)
    with pytest.raises(ValueError, match="source_index must be integer"):
        validate_row_identity(out)
