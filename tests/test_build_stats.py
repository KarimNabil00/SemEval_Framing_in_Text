from __future__ import annotations

import pandas as pd
import pytest

from st1.data.build import dataset_stats


def _frame(is_labeled=(True, True, False, False)):
    return pd.DataFrame(
        {
            "doc_id": ["a", "a", "b", "b"],
            "text": ["one two", "one two three", "one", "one two three four"],
            "labels": [["Economic"], [], [], []],
            "n_labels": [1, 0, 0, 0],
            "is_labeled": list(is_labeled),
            "text_sha1": ["h0", "h1", "h2", "h2"],
            "offset_ok": [True, False, True, True],
        }
    )


def test_word_stats_use_all_rows_including_unlabelled():
    stats = dataset_stats(_frame())
    words = stats["words_per_paragraph"]

    assert words["mean"] == pytest.approx(2.5)  # (2 + 3 + 1 + 4) / 4
    assert words["p50"] == pytest.approx(2.5)
    assert words["p90"] == pytest.approx(3.7)
    assert words["p99"] == pytest.approx(3.97)
    assert words["max"] == 4


def test_label_stats_use_labelled_rows_only():
    stats = dataset_stats(_frame())

    assert stats["labeled_paragraphs"] == 2
    assert stats["frameless_paragraphs"] == 1
    assert stats["frameless_rate"] == pytest.approx(0.5)
    assert stats["mean_labels_per_paragraph"] == pytest.approx(0.5)
    assert stats["label_counts"]["Economic"] == 1
    assert sum(stats["label_counts"].values()) == 1


def test_empty_labelled_subset_is_handled_safely():
    stats = dataset_stats(_frame(is_labeled=(False, False, False, False)))

    assert stats["labeled_paragraphs"] == 0
    assert stats["frameless_paragraphs"] == 0
    assert stats["frameless_rate"] == 0.0
    assert stats["mean_labels_per_paragraph"] == 0.0
    assert sum(stats["label_counts"].values()) == 0
    assert stats["words_per_paragraph"]["mean"] == pytest.approx(2.5)
    assert stats["words_per_paragraph"]["max"] == 4


def test_fully_labelled_training_statistics_remain_unchanged():
    stats = dataset_stats(_frame(is_labeled=(True, True, True, True)))

    assert stats["words_per_paragraph"]["mean"] == pytest.approx(2.5)
    assert stats["words_per_paragraph"]["p50"] == pytest.approx(2.5)
    assert stats["words_per_paragraph"]["max"] == 4
    assert stats["labeled_paragraphs"] == 4
    assert stats["frameless_paragraphs"] == 3
    assert stats["frameless_rate"] == pytest.approx(0.75)
    assert stats["mean_labels_per_paragraph"] == pytest.approx(0.25)


def test_split_independent_statistics_and_output_schema():
    stats = dataset_stats(_frame())

    assert stats["rows"] == 4
    assert stats["documents"] == 2
    assert stats["paragraphs"] == 4
    assert stats["duplicate_paragraph_texts"] == 1
    assert stats["offset_mismatches"] == 1
    assert stats["paragraphs_per_document"] == {
        "mean": 2.0,
        "median": 2.0,
        "min": 2,
        "max": 2,
    }
    assert set(stats["words_per_paragraph"]) == {"mean", "p50", "p90", "p99", "max"}
    assert isinstance(stats["label_counts"], dict)
