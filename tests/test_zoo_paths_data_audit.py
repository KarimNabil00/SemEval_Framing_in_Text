"""Regression tests for writable-output path policy and data-audit inspection.

P2: writable outputs must reject absolute escapes, ``..`` segments, the
read-only ``/kaggle/input`` mount and symlink escapes while keeping supported
local absolute/relative workflows working.

P7: the notebook must fail closed unless ``data_audit.json`` matches the
documented released-corpus audit exactly (4 known offset mismatches on 1036
train rows, optionally 0 mismatches on 558 dev rows).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from st1.constants import LABELS
from st1.data.build import dataset_stats
from st1.zoo.data_audit import (
    DOCUMENTED_DEV_CHECKED,
    DOCUMENTED_OFFSET_DEFECTS,
    DOCUMENTED_TRAIN_CHECKED,
    STATUS_WITH_DOCUMENTED_DEFECTS,
    DataAuditError,
    inspect_data_audit,
)
from st1.zoo.paths import ensure_writable_output, validate_run_tag

# ---------------------------------------------------------------------------
# P2 path policy
# ---------------------------------------------------------------------------


def test_valid_local_absolute_and_relative_paths_are_accepted(tmp_path, monkeypatch):
    target = tmp_path / "runs" / "zoo-run"
    assert ensure_writable_output(target, label="--run") == target.resolve()

    repo_cwd = tmp_path / "work"
    repo_cwd.mkdir()
    monkeypatch.chdir(repo_cwd)
    relative = ensure_writable_output("nested/output", label="--run")
    assert relative == (repo_cwd / "nested" / "output").resolve()
    assert relative.is_relative_to(repo_cwd.resolve())


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "../escape",
        "nested/../escape",
        "..",
    ],
)
def test_parent_segments_and_empty_paths_are_rejected(tmp_path, bad_path):
    candidate = bad_path if not bad_path.strip() else tmp_path / bad_path
    with pytest.raises(ValueError):
        ensure_writable_output(candidate)


def test_absolute_escape_outside_kaggle_working_is_rejected(tmp_path):
    working = tmp_path / "working"
    working.mkdir()
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    accepted = ensure_writable_output(
        working / "run",
        label="run",
        on_kaggle=True,
        kaggle_working=working,
        kaggle_input=input_dir,
    )
    assert accepted == (working / "run").resolve()

    with pytest.raises(ValueError, match="must stay inside the writable Kaggle working"):
        ensure_writable_output(
            outside / "run",
            label="run",
            on_kaggle=True,
            kaggle_working=working,
            kaggle_input=input_dir,
        )
    with pytest.raises(ValueError, match="must not point into the read-only /kaggle/input"):
        ensure_writable_output(
            input_dir / "run",
            label="run",
            on_kaggle=True,
            kaggle_working=working,
            kaggle_input=input_dir,
        )


@pytest.mark.parametrize("raw", ["/kaggle/input", "/kaggle/input/run", "/kaggle/input/a/b"])
def test_kaggle_input_tree_is_always_rejected(raw):
    with pytest.raises(ValueError, match="/kaggle/input"):
        ensure_writable_output(raw, label="output")


def test_symlink_escape_from_kaggle_working_is_rejected(tmp_path, monkeypatch):
    working = tmp_path / "working"
    working.mkdir()
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = working / "escape_link"

    real_resolve = Path.resolve

    def fake_resolve(self, strict=False):
        if self == link:
            return outside / "escaped"
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(ValueError, match="must stay inside the writable Kaggle working"):
        ensure_writable_output(
            link,
            label="run",
            on_kaggle=True,
            kaggle_working=working,
            kaggle_input=input_dir,
        )


def test_existing_non_directory_targets_roots_and_home_are_rejected(tmp_path):
    existing_file = tmp_path / "file.txt"
    existing_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        ensure_writable_output(existing_file, label="run")
    # A file target is permitted only when explicitly not required to be a directory.
    assert ensure_writable_output(existing_file, label="file", must_be_dir=False) == existing_file.resolve()

    anchor = Path(Path.cwd().anchor)
    with pytest.raises(ValueError, match="filesystem root"):
        ensure_writable_output(anchor, label="run")
    with pytest.raises(ValueError, match="home directory"):
        ensure_writable_output(Path.home(), label="run")


@pytest.mark.parametrize(
    "tag, valid",
    [
        (None, True),
        ("smoke-1", True),
        ("", False),
        ("   ", False),
        ("..", False),
        (".", False),
        ("a/b", False),
        ("a\\b", False),
        ("../escape", False),
        ("a:b", False),
    ],
)
def test_validate_run_tag(tag, valid):
    if valid:
        assert validate_run_tag(tag) == tag
    else:
        with pytest.raises(ValueError):
            validate_run_tag(tag)


def test_cli_rejects_unsafe_output_overrides_and_accepts_valid_local_path(tmp_path):
    import hashlib

    root = Path(__file__).resolve().parents[1]
    rows = []
    for document in range(12):
        for paragraph in range(3):
            index = document * 3 + paragraph
            labels = [] if index % 9 == 8 else [LABELS[index % len(LABELS)]]
            if index % 4 == 0:
                labels.append(LABELS[(index + 5) % len(LABELS)])
            text = f"document {document} paragraph {paragraph} marker {index}"
            start = paragraph * 100
            rows.append(
                {
                    "doc_id": f"doc_{document:02d}",
                    "para_idx": paragraph,
                    "start": start,
                    "end": start + 50,
                    "text": text,
                    "title": f"Title {document}",
                    "labels": labels,
                    "n_labels": len(labels),
                    "source": "train",
                    "split": "train",
                    "is_labeled": True,
                    "offset_ok": True,
                    "text_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest()[:16],
                }
            )
    frame = pd.DataFrame(rows)
    data_path = tmp_path / "synthetic.parquet"
    frame.to_parquet(data_path)

    def invoke(*extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "09_zoo_ensemble.py"),
                "--experiment",
                "configs/experiment/model_zoo_ensemble.yaml",
                "--candidate",
                "e2_xlmr_para",
                "--data",
                str(data_path),
                *extra,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=180,
        )

    for extra in (
        ("--run", "../escape", "--dry-run"),
        ("--run", str(tmp_path / "a" / ".." / "escape"), "--dry-run"),
        ("--runs-root", "/kaggle/input/runs", "--dry-run"),
        ("--runs-root", str(tmp_path / "a" / ".." / "escape"), "--dry-run"),
        ("--run", str(tmp_path / "valid_but_bad_tag"), "--tag", "../bad", "--dry-run"),
    ):
        result = invoke(*extra)
        assert result.returncode == 3, (extra, result.stdout, result.stderr)
        combined = (result.stdout + result.stderr).lower()
        assert "configuration error" in combined, (extra, combined)
    assert not (root.parent / "escape").exists()

    valid_run = tmp_path / "valid_run"
    result = invoke("--run", str(valid_run), "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (valid_run / "manifest.json").is_file()
    assert (valid_run / "cluster_audit.json").is_file()


# ---------------------------------------------------------------------------
# P7 data audit inspection
# ---------------------------------------------------------------------------


def _example(doc_id: str, start: int, end: int, sliced: str, stored: str) -> dict:
    return {
        "doc_id": doc_id,
        "start": start,
        "end": end,
        "sliced": sliced,
        "stored": stored,
    }


def _documented_examples() -> list[dict]:
    # 120-character previews shaped like the released audit report: the
    # EN_TRAIL_1 preview agrees; the three EN_M_TRAIN_19 previews are shifted
    # by one character (stored[1:] == sliced[:-1]).
    trail = "A" * 120
    shifted = []
    for index in range(3):
        sliced = f"{index}" + "b" * 118 + "Y"
        stored = "Z" + sliced[:-1]
        shifted.append((sliced, stored))
    return [
        _example("EN_TRAIL_1.txt", 2765, 3089, trail, trail),
        *[
            _example("EN_M_TRAIN_19.txt", start, end, sliced, stored)
            for (sliced, stored), (start, end) in zip(
                shifted,
                [(2135, 2643), (2647, 3021), (3025, 3477)],
                strict=True,
            )
        ],
    ]


def _split_stats(checked: int, mismatches: int, examples: list[dict], **overrides) -> dict:
    label_counts = {
        label: (checked if index == 0 else 0)
        for index, label in enumerate(LABELS)
    }
    payload = {
        "rows": checked,
        "documents": 1,
        "paragraphs": checked,
        "labeled_paragraphs": checked,
        "frameless_paragraphs": 0,
        "frameless_rate": 0.0,
        "mean_labels_per_paragraph": 1.0,
        "paragraphs_per_document": {
            "mean": 1.0,
            "median": 1.0,
            "min": 1,
            "max": 1,
        },
        "words_per_paragraph": {
            "mean": 10.0,
            "p50": 10.0,
            "p90": 10.0,
            "p99": 10.0,
            "max": 10,
        },
        "label_counts": label_counts,
        "duplicate_paragraph_texts": 0,
        "offset_mismatches": mismatches,
        "offset_check": {
            "checked": checked,
            "mismatches": mismatches,
            "rate": (mismatches / checked) if checked else 0.0,
            "examples": examples,
        },
    }
    payload.update(overrides)
    return payload


def _known_report(*, include_dev: bool = False) -> dict:
    report = {
        "train": _split_stats(
            DOCUMENTED_TRAIN_CHECKED,
            len(DOCUMENTED_OFFSET_DEFECTS),
            _documented_examples(),
        )
    }
    if include_dev:
        report["dev"] = _split_stats(DOCUMENTED_DEV_CHECKED, 0, [])
    return report


def test_inspect_data_audit_accepts_only_documented_release_shape():
    report = _known_report()
    result = inspect_data_audit(report)
    assert result["status"] == STATUS_WITH_DOCUMENTED_DEFECTS
    assert result["train_checked"] == DOCUMENTED_TRAIN_CHECKED
    assert result["train_mismatches"] == len(DOCUMENTED_OFFSET_DEFECTS)
    assert result["documented_offset_defects"] == [
        {"doc_id": case["doc_id"], "start": case["start"], "end": case["end"]}
        for case in DOCUMENTED_OFFSET_DEFECTS
    ]
    assert report["train"]["offset_mismatches"] == 4

    with_dev = inspect_data_audit(_known_report(include_dev=True))
    assert with_dev["status"] == STATUS_WITH_DOCUMENTED_DEFECTS
    assert with_dev["splits"] == ["dev", "train"]


def test_inspect_data_audit_rejects_unexpected_extra_mismatches():
    examples = _documented_examples()
    extra = _example("EN_OTHER.txt", 1, 10, "c", "xc")
    report = _known_report()
    report["train"] = _split_stats(1036, 5, [*examples, extra])
    with pytest.raises(DataAuditError, match="expected exactly 4 documented"):
        inspect_data_audit(report)

    report = _known_report()
    report["train"]["offset_check"]["examples"] = examples[:3]
    with pytest.raises(DataAuditError, match="example"):
        inspect_data_audit(report)


def test_inspect_data_audit_rejects_changed_mismatch_details():
    report = _known_report()
    changed = report["train"]["offset_check"]["examples"]
    changed[1]["end"] = 2644
    with pytest.raises(DataAuditError, match="mismatch details changed"):
        inspect_data_audit(report)

    report = _known_report()
    report["train"]["offset_check"]["examples"][1]["stored"] = "completely different"
    with pytest.raises(DataAuditError, match="one-character offset shift"):
        inspect_data_audit(report)

    report = _known_report()
    report["train"]["offset_check"]["examples"][0]["stored"] = "B" * 120
    with pytest.raises(DataAuditError, match="EN_TRAIL_1"):
        inspect_data_audit(report)


def test_inspect_data_audit_rejects_missing_fields_and_schema_inconsistency():
    report = _known_report()
    del report["train"]["offset_check"]
    with pytest.raises(DataAuditError, match="missing required field"):
        inspect_data_audit(report)

    report = _known_report()
    del report["train"]["label_counts"]
    with pytest.raises(DataAuditError, match="missing required field"):
        inspect_data_audit(report)

    report = _known_report()
    del report["train"]["offset_check"]["examples"]
    with pytest.raises(DataAuditError, match="offset_check is missing field"):
        inspect_data_audit(report)

    report = _known_report()
    del report["train"]["offset_check"]["examples"][0]["stored"]
    with pytest.raises(DataAuditError, match="examples\\[0\\] is missing field"):
        inspect_data_audit(report)

    report = _known_report()
    report["train"]["offset_check"]["mismatches"] = 3
    with pytest.raises(DataAuditError, match="schema inconsistency"):
        inspect_data_audit(report)

    report = _known_report()
    report["train"]["offset_mismatches"] = 4
    report["train"]["offset_check"]["mismatches"] = 4
    del report["train"]["offset_mismatches"]
    with pytest.raises(DataAuditError, match="missing required field"):
        inspect_data_audit(report)


def test_inspect_data_audit_validates_dev_and_report_structure():
    report = _known_report(include_dev=True)
    report["dev"] = _split_stats(DOCUMENTED_DEV_CHECKED, 1, [
        _example("EN_DEV_1.txt", 1, 10, "abc", "xabc")
    ])
    with pytest.raises(DataAuditError, match="dev offset audit reported unexpected"):
        inspect_data_audit(report)

    report = _known_report(include_dev=True)
    report["dev"] = _split_stats(DOCUMENTED_DEV_CHECKED - 1, 0, [])
    with pytest.raises(DataAuditError, match="expected 558"):
        inspect_data_audit(report)

    report = _known_report()
    report["train"]["offset_check"]["checked"] = 1035
    report["train"]["offset_check"]["rate"] = 4 / 1035
    with pytest.raises(DataAuditError, match="expected 1036"):
        inspect_data_audit(report)

    report = _known_report()
    report["test"] = _split_stats(1, 0, [])
    with pytest.raises(DataAuditError, match="unexpected audit split"):
        inspect_data_audit(report)

    report = {"dev": _split_stats(DOCUMENTED_DEV_CHECKED, 0, [])}
    with pytest.raises(DataAuditError, match="missing the 'train' split"):
        inspect_data_audit(report)

    for bad in ({}, None, [], "not a report", {"train": None}):
        with pytest.raises(DataAuditError):
            inspect_data_audit(bad)


def test_inspect_data_audit_accepts_actual_producer_shaped_stats():
    n_rows = DOCUMENTED_TRAIN_CHECKED
    frame = pd.DataFrame(
        {
            "doc_id": [f"doc_{index}" for index in range(n_rows)],
            "is_labeled": [True] * n_rows,
            "labels": [[LABELS[0]] for _ in range(n_rows)],
            "n_labels": [1] * n_rows,
            "text": ["one two three"] * n_rows,
            "text_sha1": [f"{index:040d}" for index in range(n_rows)],
            "offset_ok": [index >= len(DOCUMENTED_OFFSET_DEFECTS) for index in range(n_rows)],
        }
    )
    stats = dataset_stats(frame)
    assert stats["offset_mismatches"] == len(DOCUMENTED_OFFSET_DEFECTS)
    stats["offset_check"] = {
        "checked": n_rows,
        "mismatches": len(DOCUMENTED_OFFSET_DEFECTS),
        "rate": len(DOCUMENTED_OFFSET_DEFECTS) / n_rows,
        "examples": _documented_examples(),
    }

    result = inspect_data_audit({"train": stats})
    assert result["status"] == STATUS_WITH_DOCUMENTED_DEFECTS
    assert result["train_checked"] == n_rows
    assert result["train_mismatches"] == len(DOCUMENTED_OFFSET_DEFECTS)


def test_inspect_data_audit_rejects_unknown_nested_keys():
    mutators = [
        lambda report: report["train"].__setitem__("extra", 1),
        lambda report: report["train"]["offset_check"].__setitem__("extra", 1),
        lambda report: report["train"]["offset_check"]["examples"][0].__setitem__(
            "extra", 1
        ),
        lambda report: report["train"]["paragraphs_per_document"].__setitem__(
            "p10", 1
        ),
        lambda report: report["train"]["words_per_paragraph"].__setitem__("p10", 1),
    ]
    for mutate in mutators:
        report = _known_report()
        mutate(report)
        with pytest.raises(DataAuditError, match="unknown field"):
            inspect_data_audit(report)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (
            lambda report: report["train"].__setitem__("rows", "1036"),
            "must be an integer",
        ),
        (
            lambda report: report["train"].__setitem__("frameless_rate", "0.0"),
            "must be a number",
        ),
        (
            lambda report: report["train"]["label_counts"].__setitem__(
                LABELS[0], True
            ),
            "must be an integer",
        ),
        (
            lambda report: report["train"]["paragraphs_per_document"].__setitem__(
                "mean", None
            ),
            "must be a number",
        ),
        (
            lambda report: report["train"]["words_per_paragraph"].__setitem__(
                "max", 10.0
            ),
            "must be an integer",
        ),
        (
            lambda report: report["train"]["offset_check"].__setitem__(
                "rate", float("nan")
            ),
            "must be finite",
        ),
    ],
)
def test_inspect_data_audit_rejects_wrong_statistic_types(mutate, match):
    report = _known_report()
    mutate(report)
    with pytest.raises(DataAuditError, match=match):
        inspect_data_audit(report)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (
            lambda report: report["train"].__setitem__("rows", -1),
            "must be >= 0",
        ),
        (
            lambda report: report["train"].__setitem__("frameless_rate", 1.1),
            "must be between",
        ),
        (
            lambda report: report["train"]["label_counts"].__setitem__(
                LABELS[0], DOCUMENTED_TRAIN_CHECKED + 1
            ),
            "must be between",
        ),
        (
            lambda report: report["train"]["paragraphs_per_document"].update(
                {"min": 2, "max": 1}
            ),
            "min <= max",
        ),
        (
            lambda report: report["train"]["words_per_paragraph"].update(
                {"p90": 11.0, "p99": 10.0}
            ),
            "quantiles",
        ),
        (
            lambda report: report["train"]["offset_check"].update(
                {"checked": 1036, "mismatches": 0, "rate": 0.1}
            ),
            "offset_check.rate",
        ),
        (
            lambda report: report["train"]["offset_check"]["examples"][0].update(
                {"end": 2765}
            ),
            "end > start",
        ),
        (
            lambda report: report["train"]["offset_check"]["examples"][0].__setitem__(
                "start", -1
            ),
            "must be >= 0",
        ),
        (
            lambda report: report["train"]["offset_check"]["examples"][0].__setitem__(
                "sliced", "A" * 121
            ),
            "at most 120",
        ),
        (
            lambda report: report["train"]["offset_check"].update(
                {"checked": 0, "mismatches": 4, "rate": 0.0}
            ),
            "must be between",
        ),
        (
            lambda report: report["train"].__setitem__(
                "duplicate_paragraph_texts", DOCUMENTED_TRAIN_CHECKED + 1
            ),
            "must be between",
        ),
    ],
)
def test_inspect_data_audit_rejects_out_of_range_statistics(mutate, match):
    report = _known_report()
    mutate(report)
    with pytest.raises(DataAuditError, match=match):
        inspect_data_audit(report)


def test_inspect_data_audit_rejects_examples_exceeding_mismatch_count():
    report = _known_report()
    report["train"]["offset_check"]["mismatches"] = 0
    report["train"]["offset_check"]["rate"] = 0.0
    report["train"]["offset_mismatches"] = 0
    with pytest.raises(DataAuditError, match="examples has 4 entries for only 0"):
        inspect_data_audit(report)
