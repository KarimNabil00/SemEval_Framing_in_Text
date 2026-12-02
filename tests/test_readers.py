from __future__ import annotations

import pytest

from st1.data.readers import (
    normalize_labels,
    read_annotations,
    read_annotations_with_paragraphs,
    read_participant,
)


def _write(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return path


def test_dash_placeholder_means_no_labels():
    assert normalize_labels(["-"]) == ()
    assert normalize_labels(["-", "Political"]) == ("Political",)


def test_empty_field_means_no_labels():
    assert normalize_labels(["", ""]) == ()


def test_other_is_dropped():
    assert normalize_labels(["Other", "Economic"]) == ("Economic",)


def test_duplicate_labels_are_collapsed():
    assert normalize_labels(["Economic", "Economic"]) == ("Economic",)


def test_unknown_label_raises_in_strict_mode():
    with pytest.raises(ValueError, match="Unknown framing label"):
        normalize_labels(["Not_A_Label"])


def test_annotations_reader_handles_empty_labels(tmp_path):
    path = _write(
        tmp_path / "ann.txt",
        "doc.txt\t0\t10\n" "doc.txt\t11\t20\tEconomic\n" "doc.txt\t21\t30\tPolitical\tEconomic\n",
    )
    records = read_annotations(path)
    assert [record.labels for record in records] == [
        (),
        ("Economic",),
        ("Political", "Economic"),
    ]
    assert [(record.start, record.end) for record in records] == [(0, 10), (11, 20), (21, 30)]


def test_with_paragraphs_reader_takes_last_column_as_text(tmp_path):
    path = _write(
        tmp_path / "ann.txt",
        "doc.txt\t0\t10\t-\tFirst paragraph\n"
        "doc.txt\t11\t20\tEconomic\tSecond paragraph\n"
        "doc.txt\t21\t30\tPolitical\tEconomic\tThird paragraph\n",
    )
    records = read_annotations_with_paragraphs(path)
    assert records[0].labels == ()
    assert records[0].text == "First paragraph"
    assert records[1].labels == ("Economic",)
    assert records[2].labels == ("Political", "Economic")
    assert records[2].text == "Third paragraph"


def test_reader_tolerates_bom_crlf_and_trailing_tab(tmp_path):
    path = tmp_path / "ann.txt"
    path.write_bytes(b"\xef\xbb\xbfdoc.txt\t0\t10\tEconomic\t\r\n")
    records = read_annotations_with_paragraphs(path)
    assert records[0].labels == ("Economic",)
    assert records[0].text == ""


def test_participant_reader(tmp_path):
    path = _write(tmp_path / "part.txt", "a.txt\t0\t5\r\nb.txt\t6\t9\n")
    records = read_participant(path)
    assert [(r.doc_id, r.start, r.end) for r in records] == [
        ("a.txt", 0, 5),
        ("b.txt", 6, 9),
    ]
