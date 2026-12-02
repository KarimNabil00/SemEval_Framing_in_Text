from __future__ import annotations

import numpy as np

from st1.data.splits import group_kfold_indices


def test_folds_partition_all_rows():
    docs = [f"doc{i}" for i in range(10) for _ in range(3)]
    splits = group_kfold_indices(docs, n_splits=5, seed=0)
    seen = np.concatenate([val for _, val in splits])
    assert sorted(seen.tolist()) == list(range(len(docs)))


def test_documents_never_cross_folds():
    docs = [f"doc{i}" for i in range(20) for _ in range(2)]
    splits = group_kfold_indices(docs, n_splits=4, seed=0)
    doc_array = np.array(docs)
    for train_idx, val_idx in splits:
        train_docs = set(doc_array[train_idx])
        val_docs = set(doc_array[val_idx])
        assert not (train_docs & val_docs)


def test_same_seed_is_deterministic():
    docs = [f"doc{i}" for i in range(12) for _ in range(2)]
    first = group_kfold_indices(docs, n_splits=3, seed=7)
    second = group_kfold_indices(docs, n_splits=3, seed=7)
    for (train_a, val_a), (train_b, val_b) in zip(first, second, strict=True):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(val_a, val_b)
