"""Grouped cross-validation.

Splitting by paragraph leaks article context across folds and inflates scores.
Every split in this repo is grouped by ``doc_id``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def group_kfold_indices(
    doc_ids: pd.Series | list[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic document-grouped K-fold.

    Documents are shuffled once and dealt round-robin to folds, so changing the
    seed changes the split while every document stays intact.
    """
    docs = np.array(sorted(set(doc_ids)))
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if n_splits > len(docs):
        raise ValueError(f"n_splits={n_splits} exceeds number of documents ({len(docs)})")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(docs)
    fold_of_doc = {doc: i % n_splits for i, doc in enumerate(shuffled)}

    doc_array = np.asarray(list(doc_ids))
    folds = np.array([fold_of_doc[doc] for doc in doc_array])

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(n_splits):
        val_mask = folds == fold
        splits.append((np.where(~val_mask)[0], np.where(val_mask)[0]))
    return splits
