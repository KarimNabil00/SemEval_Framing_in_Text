from __future__ import annotations

from pathlib import Path

from st1.constants import LABEL_TO_ID, LABELS, NUM_LABELS, REPO_ROOT

LABELS_FILE = REPO_ROOT / "configs" / "labels.txt"


def test_fourteen_labels():
    assert NUM_LABELS == 14
    assert len(set(LABELS)) == 14


def test_label_ids_are_a_bijection():
    assert len(LABEL_TO_ID) == 14
    for index, label in enumerate(LABELS):
        assert LABEL_TO_ID[label] == index


def test_labels_file_matches_constants():
    labels = [line.strip() for line in Path(LABELS_FILE).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert labels == list(LABELS)


def test_no_none_in_label_vocabulary():
    assert "None" not in LABELS
    assert "-" not in LABELS
