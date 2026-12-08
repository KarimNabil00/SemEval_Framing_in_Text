from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from st1.constants import LABELS
from st1.data.identity import validate_row_identity
from st1.train.nested import (
    NestedAuditError,
    build_inner_splits,
    build_outer_splits,
    load_nested_settings,
    prepare_nested_data,
)
from st1.utils.config import load_config


def synthetic_frame(n_docs: int = 12, rows_per_doc: int = 3) -> pd.DataFrame:
    rows = []
    for document in range(n_docs):
        for paragraph in range(rows_per_doc):
            index = document * rows_per_doc + paragraph
            labels: list[str] = [] if index % 9 == 8 else [LABELS[index % len(LABELS)]]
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
    return pd.DataFrame(rows)


def base_cfg() -> dict:
    return {
        "nested": {
            "outer_folds": 3,
            "inner_folds": 2,
            "seeds": [42],
            "cluster_documents": True,
            "split_stratify": True,
            "outer_n_restarts": 3,
            "inner_n_restarts": 3,
            "audit_max_hash_document_frequency": 2,
            "audit_max_cluster_size": 10,
            "calibration": {"grid": [0.1, 0.3, 0.5], "min_positives": 2},
            "bootstrap": {"n_resamples": 100},
        }
    }


def test_repository_base_config_is_consumed():
    settings = load_nested_settings(load_config(None))
    assert settings.outer_folds == 5
    assert settings.inner_folds == 3
    assert settings.seeds == (42,)
    assert settings.calibration_min_positives == 10
    assert settings.calibration_objective == "micro_f1"
    assert len(settings.calibration_grid) == 16
    assert settings.require_audit_pass is True
    assert settings.allow_audit_violations is False


def test_settings_validation_errors():
    with pytest.raises(ValueError, match="outer_folds"):
        load_nested_settings(_with(outer_folds=1))
    with pytest.raises(ValueError, match="seeds must be unique"):
        load_nested_settings(_with(seeds=[42, 42]))
    with pytest.raises(ValueError, match="cluster_documents"):
        load_nested_settings(_with(cluster_documents=False))
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_nested_settings(_with(require_audit_pass=True, allow_audit_violations=True))
    with pytest.raises(ValueError, match="candidate_selection_metric"):
        load_nested_settings(_with(candidate_selection_metric="accuracy"))
    with pytest.raises(ValueError, match="tiebreak"):
        load_nested_settings(_with(candidate_selection_tiebreak=["accuracy"]))
    with pytest.raises(ValueError, match="aggregation"):
        load_nested_settings(_with(fixed_epoch={"aggregation": "mean"}))
    with pytest.raises(ValueError, match="unit"):
        load_nested_settings(_with(bootstrap={"unit": "document"}))
    with pytest.raises(ValueError, match="n_resamples"):
        load_nested_settings(_with(bootstrap={"n_resamples": 99}))
    with pytest.raises(ValueError, match="confidence"):
        load_nested_settings(_with(bootstrap={"confidence": 1.0}))


def test_calibration_settings_validation_errors():
    with pytest.raises(ValueError, match="objective"):
        load_nested_settings(
            _with(calibration={"grid": [0.1, 0.5], "objective": "accuracy"})
        )
    with pytest.raises(ValueError, match="non-empty"):
        load_nested_settings(_with(calibration={"grid": []}))
    with pytest.raises(ValueError, match="0 < threshold <= 1"):
        load_nested_settings(_with(calibration={"grid": [0.0, 0.5]}))


def _with(**updates) -> dict:
    cfg = base_cfg()
    cfg["nested"].update(updates)
    return cfg


def test_prepare_nested_data_attaches_stable_identity_and_audit():
    frame = synthetic_frame()
    cfg = base_cfg()
    nested = prepare_nested_data(frame, cfg)

    validate_row_identity(nested.frame)
    assert len(nested.groups) == len(nested.frame)
    assert nested.audit.passed is True
    assert nested.audit.n_documents == 12
    assert len(pd.unique(nested.groups)) == 12
    assert nested.dataset_hash == prepare_nested_data(frame, cfg).dataset_hash

    modified = frame.copy(deep=True)
    modified.loc[0, "labels"] = [LABELS[1]]
    changed = prepare_nested_data(modified, cfg)
    assert changed.dataset_hash != nested.dataset_hash


def test_prepare_nested_data_rejects_unknown_labels():
    frame = synthetic_frame()
    frame.loc[0, "labels"] = ["Not_a_real_label"]
    with pytest.raises(ValueError, match="unknown label"):
        prepare_nested_data(frame, base_cfg())


def _duplicate_hash_frame() -> pd.DataFrame:
    frame = synthetic_frame()
    shared = "sharedhash000000"
    for row_index in (0, 3, 6):
        frame.loc[row_index, "text_sha1"] = shared
    return frame


def test_cluster_audit_violation_blocks_nested_data():
    frame = _duplicate_hash_frame()
    with pytest.raises(NestedAuditError) as excinfo:
        prepare_nested_data(frame, base_cfg())
    assert excinfo.value.audit.passed is False
    assert excinfo.value.audit.violations
    assert "cluster audit" in str(excinfo.value)


def test_audit_violation_can_be_explicitly_allowed():
    frame = _duplicate_hash_frame()
    strict = replace(load_nested_settings(base_cfg()), audit_strict=True)
    with pytest.raises(NestedAuditError):
        prepare_nested_data(frame, base_cfg(), settings=strict)

    relaxed = replace(
        load_nested_settings(base_cfg()),
        require_audit_pass=False,
        allow_audit_violations=True,
        audit_strict=False,
    )
    nested = prepare_nested_data(frame, base_cfg(), settings=relaxed)
    assert nested.audit.passed is False


def test_outer_splits_cover_rows_without_cluster_leakage():
    nested = prepare_nested_data(synthetic_frame(), base_cfg())
    settings = load_nested_settings(base_cfg())

    splits = build_outer_splits(nested, settings, seed=42)
    assert len(splits) == settings.outer_folds
    validation = np.concatenate([split.val_idx for split in splits])
    assert sorted(validation.tolist()) == list(range(len(nested.frame)))

    for split in splits:
        assert len(split.train_idx) and len(split.val_idx)
        assert not set(nested.groups[split.train_idx]) & set(
            nested.groups[split.val_idx]
        )
        expected = nested.frame["row_id"].to_numpy()[split.val_idx].tolist()
        assert list(split.val_row_ids) == expected

    repeated = build_outer_splits(nested, settings, seed=42)
    assert [split.val_row_ids for split in repeated] == [
        split.val_row_ids for split in splits
    ]


def test_outer_splits_reject_more_folds_than_clusters():
    nested = prepare_nested_data(synthetic_frame(), base_cfg())
    settings = replace(load_nested_settings(base_cfg()), outer_folds=13)
    with pytest.raises(ValueError, match="exceeds number of clusters"):
        build_outer_splits(nested, settings, seed=42)


def test_inner_splits_are_local_to_the_outer_training_set():
    nested = prepare_nested_data(synthetic_frame(), base_cfg())
    settings = load_nested_settings(base_cfg())
    outer_splits = build_outer_splits(nested, settings, seed=42)

    for outer_index, outer in enumerate(outer_splits):
        inner_splits = build_inner_splits(
            nested, outer, settings, outer_index=outer_index, seed=42
        )
        assert len(inner_splits) == settings.inner_folds
        covered = np.concatenate([split.val_idx for split in inner_splits])
        assert sorted(covered.tolist()) == list(range(len(outer.train_idx)))

        sub_groups = nested.groups[outer.train_idx]
        sub_row_ids = nested.frame["row_id"].to_numpy()[outer.train_idx]
        for split in inner_splits:
            assert not set(sub_groups[split.train_idx]) & set(sub_groups[split.val_idx])
            assert list(split.val_row_ids) == sub_row_ids[split.val_idx].tolist()


def test_require_all_labels_in_every_outer_fold_can_fail():
    frame = synthetic_frame(n_docs=6, rows_per_doc=2)
    frame["labels"] = [[LABELS[0]] for _ in range(len(frame))]
    frame.loc[0, "labels"] = [LABELS[1]]
    nested = prepare_nested_data(frame, base_cfg())
    settings = replace(
        load_nested_settings(base_cfg()),
        require_all_labels_in_every_outer_fold=True,
    )
    with pytest.raises(ValueError, match="zero validation support"):
        build_outer_splits(nested, settings, seed=42)
