from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from st1.data.splits import grouped_multilabel_folds


def _make_rows(
    groups: list[str],
    labels_by_group: dict[str, list[int]],
    *,
    rows_per_group: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    doc_ids = []
    label_rows = []
    for group in groups:
        for _ in range(rows_per_group):
            doc_ids.append(group)
            label_rows.append(labels_by_group[group])
    return (
        np.asarray(doc_ids, dtype=object),
        np.asarray(label_rows, dtype=np.int64),
    )


def _basic_dataset() -> tuple[np.ndarray, np.ndarray]:
    groups = [f"g{i}" for i in range(8)]
    labels = {group: [1, 0] for group in groups}
    return _make_rows(groups, labels)


def test_all_rows_assigned_to_exactly_one_validation_fold():
    doc_ids, matrix = _basic_dataset()

    splits = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=42)
    validation = np.concatenate([val_idx for _, val_idx in splits])

    assert len(validation) == len(doc_ids)
    assert sorted(validation.tolist()) == list(range(len(doc_ids)))


def test_train_and_validation_are_complementary_and_disjoint():
    doc_ids, matrix = _basic_dataset()
    all_rows = np.arange(len(doc_ids))

    splits = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=42)

    for train_idx, val_idx in splits:
        assert len(np.intersect1d(train_idx, val_idx)) == 0
        assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), all_rows)


def test_no_group_leakage():
    doc_ids, matrix = _basic_dataset()

    splits = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=42)

    for train_idx, val_idx in splits:
        assert set(doc_ids[train_idx]).isdisjoint(set(doc_ids[val_idx]))


def test_all_folds_are_non_empty():
    doc_ids, matrix = _basic_dataset()

    splits = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=42)

    assert len(splits) == 4
    for train_idx, val_idx in splits:
        assert len(train_idx) > 0
        assert len(val_idx) > 0


def test_deterministic_for_the_same_seed():
    doc_ids, matrix = _basic_dataset()

    first = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=7)
    second = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=7)

    for (train_a, val_a), (train_b, val_b) in zip(first, second, strict=True):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(val_a, val_b)


def test_explicit_groups_are_respected():
    doc_ids = np.asarray(["d0", "d0", "d1", "d1", "d2", "d2", "d3", "d3"], dtype=object)
    groups = np.asarray(["c0", "c0", "c0", "c0", "c1", "c1", "c1", "c1"], dtype=object)
    matrix = np.ones((8, 1), dtype=np.int64)

    splits = grouped_multilabel_folds(doc_ids, matrix, groups=groups, n_splits=2)

    for train_idx, val_idx in splits:
        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
        present = {"d0", "d1"} & set(doc_ids[val_idx])
        assert present in (set(), {"d0", "d1"})


def test_paragraphs_from_one_document_never_cross_folds_without_groups():
    doc_ids = np.repeat([f"d{i}" for i in range(10)], 3)
    matrix = np.ones((len(doc_ids), 2), dtype=np.int64)

    splits = grouped_multilabel_folds(doc_ids, matrix, n_splits=5, seed=42)

    for train_idx, val_idx in splits:
        assert set(doc_ids[train_idx]).isdisjoint(set(doc_ids[val_idx]))


def test_rare_label_distribution_beats_round_robin():
    groups = [f"g{i}" for i in range(6)]
    rare_groups = {"g0", "g3"}
    labels = {
        group: [1 if group in rare_groups else 0, 1]
        for group in groups
    }
    doc_ids, matrix = _make_rows(groups, labels, rows_per_group=2)

    splits = grouped_multilabel_folds(doc_ids, matrix, n_splits=3, seed=42)
    ours = [int(matrix[val_idx, 0].sum()) for _, val_idx in splits]

    # Simple round-robin over sorted group ids puts g0 and g3 in fold 0.
    baseline = [0, 0, 0]
    for index, group in enumerate(sorted(groups)):
        if group in rare_groups:
            baseline[index % 3] += 2

    assert max(ours) - min(ours) < max(baseline) - min(baseline)


@pytest.mark.parametrize("n_splits", [0, 1, 11])
def test_invalid_n_splits_raises(n_splits):
    doc_ids, matrix = _basic_dataset()

    with pytest.raises(ValueError, match="n_splits"):
        grouped_multilabel_folds(doc_ids, matrix, n_splits=n_splits)


@pytest.mark.parametrize("n_splits", [True, 2.5])
def test_non_integer_n_splits_raises(n_splits):
    doc_ids, matrix = _basic_dataset()

    with pytest.raises(TypeError, match="n_splits"):
        grouped_multilabel_folds(doc_ids, matrix, n_splits=n_splits)


def test_label_matrix_must_be_two_dimensional():
    doc_ids, _ = _basic_dataset()

    with pytest.raises(ValueError, match="2D"):
        grouped_multilabel_folds(doc_ids, np.ones(len(doc_ids)), n_splits=2)


def test_label_matrix_row_count_must_match_doc_ids():
    doc_ids, matrix = _basic_dataset()

    with pytest.raises(ValueError, match="rows"):
        grouped_multilabel_folds(doc_ids, matrix[:-1], n_splits=2)


def test_label_matrix_must_have_at_least_one_column():
    doc_ids, _ = _basic_dataset()

    with pytest.raises(ValueError, match="at least one label column"):
        grouped_multilabel_folds(doc_ids, np.empty((len(doc_ids), 0)), n_splits=2)


def test_label_matrix_must_be_numeric():
    doc_ids, _ = _basic_dataset()

    with pytest.raises(ValueError, match="numeric"):
        grouped_multilabel_folds(
            doc_ids, np.full((len(doc_ids), 1), "x", dtype=object), n_splits=2
        )


def test_label_matrix_must_be_finite_and_non_negative():
    doc_ids, _ = _basic_dataset()

    with pytest.raises(ValueError, match="finite"):
        grouped_multilabel_folds(
            doc_ids, np.full((len(doc_ids), 1), np.nan), n_splits=2
        )
    with pytest.raises(ValueError, match="non-negative"):
        grouped_multilabel_folds(
            doc_ids, np.full((len(doc_ids), 1), -1), n_splits=2
        )


def test_label_matrix_accepts_dataframe_input():
    doc_ids, matrix = _basic_dataset()

    splits = grouped_multilabel_folds(
        doc_ids, pd.DataFrame(matrix, columns=["a", "b"]), n_splits=4
    )

    assert len(splits) == 4


def test_groups_length_must_match_doc_ids():
    doc_ids, matrix = _basic_dataset()

    with pytest.raises(ValueError, match="groups"):
        grouped_multilabel_folds(
            doc_ids, matrix, groups=["c0", "c1"], n_splits=2
        )


def test_missing_group_values_raise():
    doc_ids, matrix = _basic_dataset()
    groups = np.asarray(["c0"] * 4 + [np.nan] + ["c1"] * 3, dtype=object)

    with pytest.raises(ValueError, match="groups"):
        grouped_multilabel_folds(doc_ids, matrix, groups=groups, n_splits=2)


def test_empty_doc_ids_raise():
    with pytest.raises(ValueError, match="doc_ids"):
        grouped_multilabel_folds([], np.empty((0, 1)), n_splits=2)


def test_n_restarts_validation():
    doc_ids, matrix = _basic_dataset()

    with pytest.raises(ValueError, match="n_restarts"):
        grouped_multilabel_folds(doc_ids, matrix, n_splits=2, n_restarts=0)
    with pytest.raises(TypeError, match="n_restarts"):
        grouped_multilabel_folds(doc_ids, matrix, n_splits=2, n_restarts=1.5)


def test_all_zero_label_column_is_handled():
    doc_ids, matrix = _basic_dataset()
    matrix = np.column_stack([matrix, np.zeros(len(doc_ids), dtype=np.int64)])

    splits = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=42)

    assert len(splits) == 4
    validation = np.concatenate([val_idx for _, val_idx in splits])
    assert sorted(validation.tolist()) == list(range(len(doc_ids)))


def test_multiple_restarts_are_deterministic_and_valid():
    doc_ids, matrix = _basic_dataset()

    first = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=11, n_restarts=3)
    second = grouped_multilabel_folds(doc_ids, matrix, n_splits=4, seed=11, n_restarts=3)

    for (train_a, val_a), (train_b, val_b) in zip(first, second, strict=True):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(val_a, val_b)
    for train_idx, val_idx in first:
        assert set(doc_ids[train_idx]).isdisjoint(set(doc_ids[val_idx]))
