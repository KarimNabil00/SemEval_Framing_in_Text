from __future__ import annotations

import zipfile

import pytest

from st1.data.readers import read_participant
from st1.data.validate import validate_submission
from st1.submit.package import check_submission_zip, make_submission_zip
from st1.submit.writer import write_predictions, write_from_participant


@pytest.fixture()
def participant(tmp_path):
    path = tmp_path / "participant.txt"
    path.write_text(
        "a.txt\t0\t10\nb.txt\t11\t20\nc.txt\t21\t30\n", encoding="utf-8"
    )
    return path


def test_writer_preserves_order_and_keys(participant, tmp_path):
    out = tmp_path / "pred.tsv"
    write_from_participant(participant, [[], ["Economic"], ["Political", "Economic"]], out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "a.txt\t0\t10",
        "b.txt\t11\t20\tEconomic",
        "c.txt\t21\t30\tPolitical\tEconomic",
    ]


def test_writer_rejects_none(participant, tmp_path):
    with pytest.raises(ValueError, match="Never write 'None'"):
        write_from_participant(participant, [["None"], [], []], tmp_path / "bad.tsv")


def test_writer_rejects_unknown_label(participant, tmp_path):
    with pytest.raises(ValueError, match="Invalid label"):
        write_from_participant(participant, [["Nope"], [], []], tmp_path / "bad.tsv")


def test_writer_rejects_length_mismatch(participant, tmp_path):
    rows = read_participant(participant)
    with pytest.raises(ValueError, match="label lists"):
        write_predictions(rows, [[]], tmp_path / "bad.tsv")


def test_validate_submission_accepts_matching_file(participant, tmp_path):
    out = tmp_path / "pred.tsv"
    write_from_participant(participant, [[], ["Economic"], []], out)
    result = validate_submission(out, participant)
    assert result["rows"] == 3
    assert result["frameless"] == 2


def test_validate_submission_rejects_reordered_rows(participant, tmp_path):
    out = tmp_path / "pred.tsv"
    out.write_text("b.txt\t11\t20\nc.txt\t21\t30\na.txt\t0\t10\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="rows differ"):
        validate_submission(out, participant)


def test_validate_submission_rejects_missing_row(participant, tmp_path):
    out = tmp_path / "pred.tsv"
    out.write_text("a.txt\t0\t10\nb.txt\t11\t20\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        validate_submission(out, participant)


def test_zip_has_single_file_at_root(participant, tmp_path):
    tsv = tmp_path / "pred.tsv"
    write_from_participant(participant, [[], [], []], tsv)
    archive = make_submission_zip(tsv, tmp_path / "sub.zip")
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
    assert names == ["pred.tsv"]
    assert check_submission_zip(archive)["file"] == "pred.tsv"


def test_zip_rejects_nested_path(tmp_path):
    import zipfile as zf

    archive = tmp_path / "bad.zip"
    with zf.ZipFile(archive, "w") as handle:
        handle.writestr("nested/pred.tsv", "a\t0\t1\n")
    with pytest.raises(ValueError, match="zip root"):
        check_submission_zip(archive)
