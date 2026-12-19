"""Fail-closed interpretation of the released-corpus audit report.

The training release contains four documented offset mismatches.  They are a
known property of the released annotations, not something this project may
repair.  The notebook must still prove that the audit found *exactly* those
cases and nothing else, and that the audit report has the expected schema.

This module deliberately contains no data-repair logic.  It only classifies an
existing ``data_audit.json`` report produced by ``scripts/01_audit_data.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from st1.constants import LABELS

STATUS_WITH_DOCUMENTED_DEFECTS = "PASS_WITH_DOCUMENTED_OFFSET_DEFECTS"

# Exactly the four cases documented in docs/ACTUAL_DATA_AUDIT.md.  Offsets are
# character offsets in the released raw document, not repaired values.
DOCUMENTED_OFFSET_DEFECTS: tuple[dict[str, Any], ...] = (
    {"doc_id": "EN_TRAIL_1.txt", "start": 2765, "end": 3089},
    {"doc_id": "EN_M_TRAIN_19.txt", "start": 2135, "end": 2643},
    {"doc_id": "EN_M_TRAIN_19.txt", "start": 2647, "end": 3021},
    {"doc_id": "EN_M_TRAIN_19.txt", "start": 3025, "end": 3477},
)
DOCUMENTED_TRAIN_CHECKED = 1036
DOCUMENTED_DEV_CHECKED = 558

_ALLOWED_REPORT_KEYS = frozenset({"train", "dev"})
_REQUIRED_SPLIT_STATS = (
    "rows",
    "documents",
    "paragraphs",
    "labeled_paragraphs",
    "frameless_paragraphs",
    "frameless_rate",
    "mean_labels_per_paragraph",
    "paragraphs_per_document",
    "words_per_paragraph",
    "label_counts",
    "duplicate_paragraph_texts",
    "offset_mismatches",
    "offset_check",
)
_ALLOWED_SPLIT_KEYS = frozenset(_REQUIRED_SPLIT_STATS)
_REQUIRED_OFFSET_KEYS = {"checked", "mismatches", "rate", "examples"}
_ALLOWED_OFFSET_KEYS = frozenset(_REQUIRED_OFFSET_KEYS)
_REQUIRED_EXAMPLE_KEYS = {"doc_id", "start", "end", "sliced", "stored"}
_ALLOWED_EXAMPLE_KEYS = frozenset(_REQUIRED_EXAMPLE_KEYS)
_ALLOWED_PARAGRAPH_DOCUMENT_KEYS = ("mean", "median", "min", "max")
_ALLOWED_WORD_KEYS = ("mean", "p50", "p90", "p99", "max")


class DataAuditError(ValueError):
    """Raised when the audit report is inconsistent with the documented release."""


def _require_mapping(value: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DataAuditError(f"{what} must be a JSON object, got {type(value).__name__}")
    return value


def _require_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DataAuditError(f"{what} must be an integer, got {value!r}")
    return value


def _require_int_in_range(
    value: Any,
    what: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    number = _require_int(value, what)
    if number < minimum or (maximum is not None and number > maximum):
        if maximum is None:
            bound = f">= {minimum}"
        else:
            bound = f"between {minimum} and {maximum}"
        raise DataAuditError(f"{what} must be {bound}, got {number}")
    return number


def _require_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataAuditError(f"{what} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise DataAuditError(f"{what} must be finite, got {value!r}")
    return number


def _require_number_in_range(
    value: Any,
    what: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    number = _require_number(value, what)
    if number < minimum or (maximum is not None and number > maximum):
        if maximum is None:
            bound = f">= {minimum}"
        else:
            bound = f"between {minimum} and {maximum}"
        raise DataAuditError(f"{what} must be {bound}, got {number}")
    return number


def _require_exact_mapping_keys(
    value: Any,
    expected: tuple[str, ...],
    what: str,
) -> Mapping[str, Any]:
    mapping = _require_mapping(value, what)
    expected_set = set(expected)
    missing = sorted(expected_set - set(mapping))
    if missing:
        raise DataAuditError(f"{what} is missing required field(s): {missing}")
    unknown = sorted(set(mapping) - expected_set)
    if unknown:
        raise DataAuditError(f"{what} has unknown field(s): {unknown}")
    return mapping


def _validate_words_per_paragraph(value: Any, name: str) -> None:
    what = f"{name}.words_per_paragraph"
    stats = _require_exact_mapping_keys(value, _ALLOWED_WORD_KEYS, what)
    mean = _require_number(stats["mean"], f"{what}.mean")
    p50 = _require_number(stats["p50"], f"{what}.p50")
    p90 = _require_number(stats["p90"], f"{what}.p90")
    p99 = _require_number(stats["p99"], f"{what}.p99")
    maximum = _require_int_in_range(stats["max"], f"{what}.max")
    if not (0.0 <= mean <= maximum):
        raise DataAuditError(
            f"{what}.mean must be between 0 and max={maximum}, got {mean}"
        )
    if not (0.0 <= p50 <= p90 <= p99 <= maximum):
        raise DataAuditError(
            f"{what} quantiles must satisfy 0 <= p50 <= p90 <= p99 <= max={maximum}"
        )


def _validate_paragraphs_per_document(value: Any, name: str) -> None:
    what = f"{name}.paragraphs_per_document"
    stats = _require_exact_mapping_keys(
        value, _ALLOWED_PARAGRAPH_DOCUMENT_KEYS, what
    )
    mean = _require_number(stats["mean"], f"{what}.mean")
    median = _require_number(stats["median"], f"{what}.median")
    minimum = _require_int_in_range(stats["min"], f"{what}.min")
    maximum = _require_int_in_range(stats["max"], f"{what}.max")
    if minimum > maximum:
        raise DataAuditError(
            f"{what} must satisfy min <= max, got min={minimum}, max={maximum}"
        )
    if not (minimum <= median <= maximum):
        raise DataAuditError(
            f"{what}.median must be between min={minimum} and max={maximum}, "
            f"got {median}"
        )
    if not (minimum <= mean <= maximum):
        raise DataAuditError(
            f"{what}.mean must be between min={minimum} and max={maximum}, "
            f"got {mean}"
        )


def _validate_split_schema(name: str, stats: Mapping[str, Any]) -> Mapping[str, Any]:
    missing = [key for key in _REQUIRED_SPLIT_STATS if key not in stats]
    if missing:
        raise DataAuditError(f"audit split {name!r} is missing required field(s): {missing}")
    unknown = sorted(set(stats) - _ALLOWED_SPLIT_KEYS)
    if unknown:
        raise DataAuditError(f"audit split {name!r} has unknown field(s): {unknown}")

    rows = _require_int_in_range(stats["rows"], f"{name}.rows")
    documents = _require_int_in_range(stats["documents"], f"{name}.documents")
    paragraphs = _require_int_in_range(stats["paragraphs"], f"{name}.paragraphs")
    labeled = _require_int_in_range(
        stats["labeled_paragraphs"], f"{name}.labeled_paragraphs", maximum=paragraphs
    )
    frameless = _require_int_in_range(
        stats["frameless_paragraphs"],
        f"{name}.frameless_paragraphs",
        maximum=labeled,
    )
    if rows != paragraphs:
        raise DataAuditError(
            f"audit split {name!r} schema inconsistency: rows={rows} but "
            f"paragraphs={paragraphs}"
        )
    if documents > paragraphs:
        raise DataAuditError(
            f"audit split {name!r} schema inconsistency: documents={documents} "
            f"exceeds paragraphs={paragraphs}"
        )

    frameless_rate = _require_number_in_range(
        stats["frameless_rate"], f"{name}.frameless_rate", maximum=1.0
    )
    expected_frameless_rate = frameless / labeled if labeled else 0.0
    if not math.isclose(
        frameless_rate, expected_frameless_rate, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise DataAuditError(
            f"audit split {name!r} schema inconsistency: frameless_rate="
            f"{frameless_rate!r} does not match frameless_paragraphs/"
            f"labeled_paragraphs={expected_frameless_rate!r}"
        )

    mean_labels = _require_number_in_range(
        stats["mean_labels_per_paragraph"],
        f"{name}.mean_labels_per_paragraph",
        maximum=float(len(LABELS)),
    )
    _validate_paragraphs_per_document(stats["paragraphs_per_document"], name)
    _validate_words_per_paragraph(stats["words_per_paragraph"], name)

    label_counts = _require_mapping(stats["label_counts"], f"{name}.label_counts")
    if set(label_counts) != set(LABELS):
        raise DataAuditError(
            f"audit split {name!r} label_counts keys do not match the canonical label order"
        )
    observed_label_total = 0
    for label in LABELS:
        count = _require_int_in_range(
            label_counts[label],
            f"{name}.label_counts[{label!r}]",
            maximum=labeled,
        )
        observed_label_total += count
    expected_mean_labels = observed_label_total / labeled if labeled else 0.0
    if not math.isclose(
        mean_labels, expected_mean_labels, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise DataAuditError(
            f"audit split {name!r} schema inconsistency: "
            f"mean_labels_per_paragraph={mean_labels!r} does not match "
            f"label_counts total/labeled_paragraphs={expected_mean_labels!r}"
        )

    duplicate_texts = _require_int_in_range(
        stats["duplicate_paragraph_texts"],
        f"{name}.duplicate_paragraph_texts",
        maximum=paragraphs,
    )
    if duplicate_texts and not paragraphs:
        raise DataAuditError(
            f"audit split {name!r} schema inconsistency: duplicate paragraph texts "
            "reported for an empty split"
        )

    _require_int_in_range(stats["offset_mismatches"], f"{name}.offset_mismatches")
    offset_check = _require_mapping(stats["offset_check"], f"{name}.offset_check")
    missing_offset = sorted(_REQUIRED_OFFSET_KEYS - set(offset_check))
    if missing_offset:
        raise DataAuditError(
            f"audit split {name!r} offset_check is missing field(s): {missing_offset}"
        )
    unknown_offset = sorted(set(offset_check) - _ALLOWED_OFFSET_KEYS)
    if unknown_offset:
        raise DataAuditError(
            f"audit split {name!r} offset_check has unknown field(s): {unknown_offset}"
        )
    checked = _require_int_in_range(
        offset_check["checked"], f"{name}.offset_check.checked"
    )
    mismatches = _require_int_in_range(
        offset_check["mismatches"],
        f"{name}.offset_check.mismatches",
        maximum=checked,
    )
    rate = _require_number_in_range(
        offset_check["rate"], f"{name}.offset_check.rate", maximum=1.0
    )
    expected_rate = mismatches / checked if checked else 0.0
    if not math.isclose(rate, expected_rate, rel_tol=1e-9, abs_tol=1e-12):
        raise DataAuditError(
            f"audit split {name!r} schema inconsistency: offset_check.rate="
            f"{rate!r} does not match mismatches/checked={expected_rate!r}"
        )
    if int(stats["offset_mismatches"]) != mismatches:
        raise DataAuditError(
            f"audit split {name!r} schema inconsistency: offset_mismatches="
            f"{stats['offset_mismatches']!r} but offset_check.mismatches={mismatches!r}"
        )
    examples = offset_check["examples"]
    if not isinstance(examples, list):
        raise DataAuditError(f"{name}.offset_check.examples must be a list")
    if len(examples) > mismatches:
        raise DataAuditError(
            f"{name}.offset_check.examples has {len(examples)} entries for only "
            f"{mismatches} mismatch(es)"
        )
    for index, example in enumerate(examples):
        example_what = f"{name}.offset_check.examples[{index}]"
        example = _require_mapping(example, example_what)
        missing_example = sorted(_REQUIRED_EXAMPLE_KEYS - set(example))
        if missing_example:
            raise DataAuditError(
                f"{example_what} is missing field(s): {missing_example}"
            )
        unknown_example = sorted(set(example) - _ALLOWED_EXAMPLE_KEYS)
        if unknown_example:
            raise DataAuditError(
                f"{example_what} has unknown field(s): {unknown_example}"
            )
        if not isinstance(example["doc_id"], str) or not example["doc_id"]:
            raise DataAuditError(
                f"{example_what}.doc_id must be a non-empty string"
            )
        start = _require_int_in_range(example["start"], f"{example_what}.start")
        end = _require_int_in_range(example["end"], f"{example_what}.end")
        if end <= start:
            raise DataAuditError(
                f"{example_what} must satisfy end > start, got start={start}, "
                f"end={end}"
            )
        for field in ("sliced", "stored"):
            text = example[field]
            if not isinstance(text, str) or not text:
                raise DataAuditError(
                    f"{example_what}.{field} must be a non-empty string"
                )
            if len(text) > 120:
                raise DataAuditError(
                    f"{example_what}.{field} must be at most 120 characters, "
                    f"got {len(text)}"
                )
    return offset_check


def _documented_key(case: Mapping[str, Any]) -> tuple[str, int, int]:
    return (str(case["doc_id"]), int(case["start"]), int(case["end"]))


def _validate_example_detail(case: Mapping[str, Any]) -> None:
    """Check the documented defect shape from the persisted previews.

    ``validate_offsets`` stores only the first 120 characters of each string.
    For the three ``EN_M_TRAIN_19`` cases the raw slice starts one character
    late, so the persisted stored preview is the stored text shifted right by
    one relative to the sliced preview:
    ``stored[1:] == sliced[:-1]``.  For ``EN_TRAIL_1`` the raw span ends one
    character early, so the first 120 characters agree exactly.  Un-truncated
    strings (e.g. in synthetic reports) are checked for the same relations.
    """
    doc_id = str(case["doc_id"])
    sliced = str(case["sliced"])
    stored = str(case["stored"])
    if doc_id == "EN_TRAIL_1.txt":
        if len(sliced) == 120 and len(stored) == 120:
            if sliced != stored:
                raise DataAuditError(
                    "documented EN_TRAIL_1 mismatch preview does not match the "
                    "documented trailing-character defect"
                )
        elif not (stored.endswith(")") and stored[:-1] == sliced):
            raise DataAuditError(
                "documented EN_TRAIL_1 mismatch does not show the documented "
                "trailing ')' defect"
            )
    elif len(sliced) == 120 and len(stored) == 120:
        if stored[1:] != sliced[:-1]:
            raise DataAuditError(
                f"documented mismatch preview for {doc_id!r} does not show the "
                "documented one-character offset shift"
            )
    elif stored[1:] != sliced:
        raise DataAuditError(
            f"documented mismatch for {doc_id!r} does not show the documented "
            "one-character offset shift"
        )


def inspect_data_audit(report: Any) -> dict[str, Any]:
    """Validate a ``data_audit.json`` report against the documented release.

    Returns a compact status payload on success.  Raises :class:`DataAuditError`
    on any schema inconsistency, unexpected split, unexpected mismatch count or
    changed mismatch detail.  This function never modifies or repairs data.
    """
    report = _require_mapping(report, "data audit report")
    if not report:
        raise DataAuditError("data audit report is empty")
    unexpected_splits = sorted(set(report) - _ALLOWED_REPORT_KEYS)
    if unexpected_splits:
        raise DataAuditError(f"unexpected audit split(s): {unexpected_splits}")
    if "train" not in report:
        raise DataAuditError("data audit report is missing the 'train' split")

    train = _require_mapping(report["train"], "train")
    train_offsets = _validate_split_schema("train", train)
    if int(train_offsets["checked"]) != DOCUMENTED_TRAIN_CHECKED:
        raise DataAuditError(
            "train offset audit checked "
            f"{train_offsets['checked']} rows, expected {DOCUMENTED_TRAIN_CHECKED}"
        )
    if int(train_offsets["mismatches"]) != len(DOCUMENTED_OFFSET_DEFECTS):
        raise DataAuditError(
            "train offset audit reported "
            f"{train_offsets['mismatches']} mismatch(es), expected exactly "
            f"{len(DOCUMENTED_OFFSET_DEFECTS)} documented case(s)"
        )
    examples = list(train_offsets["examples"])
    if len(examples) != len(DOCUMENTED_OFFSET_DEFECTS):
        raise DataAuditError(
            f"train offset audit returned {len(examples)} example(s), expected "
            f"{len(DOCUMENTED_OFFSET_DEFECTS)}"
        )
    expected = [_documented_key(case) for case in DOCUMENTED_OFFSET_DEFECTS]
    actual = [_documented_key(example) for example in examples]
    if sorted(actual) != sorted(expected):
        raise DataAuditError(
            "train offset audit mismatch details changed: expected "
            f"{sorted(expected)}, found {sorted(actual)}"
        )
    for example in examples:
        _validate_example_detail(example)

    if "dev" in report:
        dev = _require_mapping(report["dev"], "dev")
        dev_offsets = _validate_split_schema("dev", dev)
        if int(dev_offsets["checked"]) != DOCUMENTED_DEV_CHECKED:
            raise DataAuditError(
                "dev offset audit checked "
                f"{dev_offsets['checked']} rows, expected {DOCUMENTED_DEV_CHECKED}"
            )
        if int(dev_offsets["mismatches"]) != 0 or dev_offsets["examples"]:
            raise DataAuditError("dev offset audit reported unexpected mismatch(es)")

    return {
        "status": STATUS_WITH_DOCUMENTED_DEFECTS,
        "splits": sorted(report),
        "train_checked": int(train_offsets["checked"]),
        "train_mismatches": int(train_offsets["mismatches"]),
        "documented_offset_defects": [
            {
                "doc_id": str(example["doc_id"]),
                "start": int(example["start"]),
                "end": int(example["end"]),
            }
            for example in examples
        ],
        "document_cluster_audit": "separate check; see cluster_audit.json",
    }


__all__ = [
    "DOCUMENTED_DEV_CHECKED",
    "DOCUMENTED_OFFSET_DEFECTS",
    "DOCUMENTED_TRAIN_CHECKED",
    "DataAuditError",
    "STATUS_WITH_DOCUMENTED_DEFECTS",
    "inspect_data_audit",
]
