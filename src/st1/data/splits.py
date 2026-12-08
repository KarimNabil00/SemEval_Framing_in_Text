"""Grouped cross-validation and duplicate-aware document clustering.

Splitting by paragraph leaks article context across folds and inflates scores.
Every split in this repo is grouped by ``doc_id`` or by a duplicate-document
cluster derived from ``doc_id``.
"""

from __future__ import annotations

import itertools
import numbers
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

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


_NEAR_DUPLICATE_MIN_SHARED = 2


def _value_sort_key(value: object) -> tuple[str, str, str]:
    """Stable ordering key that works for mixed hashable group identifiers."""
    return (type(value).__name__, str(value), repr(value))


def _sorted_unique(values) -> list:
    """Deterministically de-duplicate hashable values."""
    return sorted(dict.fromkeys(values), key=_value_sort_key)


def _is_scalar_missing(value: object) -> bool:
    """Return ``True`` only for scalar missing values (not arrays/lists)."""
    if value is None:
        return True
    missing = pd.isna(value)
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _validate_cluster_frame(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    missing = [column for column in ("doc_id", "text_sha1") if column not in df.columns]
    if missing:
        raise ValueError(f"df is missing required column(s): {', '.join(missing)}")

    for column in ("doc_id", "text_sha1"):
        for value in df[column].tolist():
            if _is_scalar_missing(value):
                raise ValueError(f"{column} contains missing values")

    for value in df["doc_id"].tolist():
        if isinstance(value, str) and not value.strip():
            raise ValueError("doc_id contains empty values")
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError("doc_id must contain hashable scalar values") from exc

    for value in df["text_sha1"].tolist():
        if isinstance(value, str) and not value.strip():
            raise ValueError("text_sha1 contains empty values")
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError("text_sha1 must contain hashable scalar values") from exc


def _document_hash_sets(df: pd.DataFrame) -> dict:
    """Map each document to the set of its normalised paragraph hashes.

    Repeated paragraph hashes inside one document collapse to a single set
    member, so duplicates cannot inflate the Jaccard denominator or numerator.
    """
    hash_sets: dict = defaultdict(set)
    for doc_id, text_sha1 in zip(df["doc_id"].tolist(), df["text_sha1"].tolist(), strict=True):
        hash_sets[doc_id].add(str(text_sha1))
    return {doc_id: frozenset(values) for doc_id, values in hash_sets.items()}


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _near_duplicate_pairs(
    document_hashes: dict,
    *,
    jaccard_threshold: float,
    min_shared: int,
) -> list[tuple[object, object]]:
    """Return document pairs that satisfy the near-duplicate rule.

    A pair qualifies only when it shares at least ``min_shared`` hashes and its
    set Jaccard similarity is at least ``jaccard_threshold``.

    This is an informational helper. Under the approved Any-Shared Hash policy,
    any pair returned here already shares at least one hash and is therefore
    already connected by the exact-edge rule. These parameters do not control
    final cluster membership and must not be treated as an independent gate.
    :func:`document_clusters` does not call this helper; it remains available
    for diagnostics and tests only.
    """
    inverted: dict[str, list] = defaultdict(list)
    for doc_id in _sorted_unique(document_hashes):
        for text_sha1 in sorted(document_hashes[doc_id]):
            inverted[text_sha1].append(doc_id)

    shared_counts: dict[tuple, int] = defaultdict(int)
    for docs in inverted.values():
        ordered = _sorted_unique(docs)
        for left, right in itertools.combinations(ordered, 2):
            shared_counts[(left, right)] += 1

    pairs: list[tuple[object, object]] = []
    for (left, right), shared in shared_counts.items():
        if shared < min_shared:
            continue
        if _jaccard(document_hashes[left], document_hashes[right]) >= jaccard_threshold:
            pairs.append((left, right))

    return sorted(pairs, key=lambda pair: (_value_sort_key(pair[0]), _value_sort_key(pair[1])))


class _UnionFind:
    """Deterministic union-find over document identifiers."""

    def __init__(self, items) -> None:
        self._parent = {item: item for item in items}

    def find(self, item):
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            parent = self._parent[item]
            self._parent[item] = root
            item = parent
        return root

    def union(self, left, right) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if _value_sort_key(left_root) <= _value_sort_key(right_root):
            self._parent[right_root] = left_root
        else:
            self._parent[left_root] = right_root


def document_clusters(
    df: pd.DataFrame,
    *,
    jaccard_threshold: float = 0.4,
    min_shared: int = 2,
) -> pd.Series:
    """Cluster documents under the approved Any-Shared Hash policy.

    Contract
    --------
    ``df`` is a paragraph-level frame with at least ``doc_id`` and
    ``text_sha1`` columns. Each row is one paragraph; the paragraph hashes are
    the repository's existing ``text_sha1`` values, produced by
    ``build._text_sha1`` as ``sha1(normalize_ws(text))[:16]``. The function
    does not read labels and does not mutate, filter, reorder, or rewrite rows.

    Effective rule
    --------------
    **Any shared normalised paragraph hash connects two documents.** That is the
    only rule used to build connected components. ``jaccard_threshold`` and
    ``min_shared`` are still validated for backwards compatibility, but this
    function does **not** evaluate the near-duplicate rule: the separate
    informational helper :func:`_near_duplicate_pairs` is available for
    diagnostics and tests only. Neither parameter can add, remove, or alter a
    cluster.

    Edges are merged transitively. The exact rule is deliberately permissive and
    will merge unrelated articles that happen to share boilerplate or syndicated
    paragraphs; use :func:`audit_document_clusters` to make that auditable before
    folds are constructed.

    Returns a ``pd.Series`` named ``cluster_id`` indexed by sorted unique
    document id. Cluster ids are deterministic: ``cluster_000``, ``cluster_001``
    and so on, ordered by each cluster's smallest member document id. Repeated
    paragraph hashes inside one document are collapsed before any comparison.
    """
    if isinstance(jaccard_threshold, bool) or not isinstance(jaccard_threshold, numbers.Real):
        raise TypeError("jaccard_threshold must be a real number")
    threshold = float(jaccard_threshold)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("jaccard_threshold must satisfy 0 < threshold <= 1")

    if isinstance(min_shared, bool) or not isinstance(min_shared, numbers.Integral):
        raise TypeError("min_shared must be an integer")
    if int(min_shared) < _NEAR_DUPLICATE_MIN_SHARED:
        raise ValueError("min_shared must be >= 2 for the near-duplicate rule")

    _validate_cluster_frame(df)
    if df.empty:
        result = pd.Series(dtype="object", name="cluster_id")
        result.index.name = "doc_id"
        return result

    document_hashes = _document_hash_sets(df)
    documents = _sorted_unique(document_hashes)

    union_find = _UnionFind(documents)

    inverted: dict[str, list] = defaultdict(list)
    for doc_id in documents:
        for text_sha1 in document_hashes[doc_id]:
            inverted[text_sha1].append(doc_id)
    for members in inverted.values():
        ordered = _sorted_unique(members)
        for other in ordered[1:]:
            union_find.union(ordered[0], other)

    members_by_root: dict = defaultdict(list)
    for doc_id in documents:
        members_by_root[union_find.find(doc_id)].append(doc_id)

    clusters = sorted(
        members_by_root.values(),
        key=lambda members: _value_sort_key(min(members, key=_value_sort_key)),
    )

    cluster_of: dict = {}
    for index, members in enumerate(clusters):
        cluster_id = f"cluster_{index:03d}"
        for doc_id in members:
            cluster_of[doc_id] = cluster_id

    result = pd.Series(
        {doc_id: cluster_of[doc_id] for doc_id in documents},
        name="cluster_id",
    )
    result.index.name = "doc_id"
    return result


@dataclass(frozen=True)
class SharedHashRecord:
    """A paragraph hash shared by at least two documents."""

    text_sha1: str
    frequency: int
    document_ids: tuple[object, ...]


@dataclass(frozen=True)
class ClusterRecord:
    """A duplicate-document cluster with its size and sorted members."""

    cluster_id: object
    size: int
    document_ids: tuple[object, ...]


@dataclass(frozen=True)
class ClusterAuditResult:
    """Structured, deterministic result of a pre-fold cluster audit.

    ``passed`` is ``True`` only when no configured hash-frequency or
    cluster-size safety limit was violated. It does **not** mean that the corpus
    has no shared hashes, no duplicate relationships, or no duplicate paragraphs;
    inspect :attr:`shared_hashes` for that evidence.
    """

    n_documents: int
    n_clusters: int
    hash_document_frequency: dict[str, int]
    shared_hashes: tuple[SharedHashRecord, ...]
    hash_frequency_distribution: dict[int, int]
    cluster_size_distribution: dict[int, int]
    largest_clusters: tuple[ClusterRecord, ...]
    high_frequency_hashes: tuple[str, ...]
    oversized_clusters: tuple[object, ...]
    passed: bool
    violations: tuple[str, ...]


class DocumentClusterAuditError(RuntimeError):
    """Raised by strict cluster auditing when a safety limit is exceeded."""

    def __init__(self, result: ClusterAuditResult) -> None:
        self.result = result
        detail = "; ".join(result.violations)
        super().__init__(
            f"document cluster audit failed with {len(result.violations)} violation(s): {detail}"
        )


def _validate_positive_int(value: object, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    number = int(value)
    if number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return number


def _coerce_cluster_mapping(clusters, documents: list) -> dict:
    """Validate a supplied document -> cluster mapping without mutating it."""
    if isinstance(clusters, pd.Series):
        if not clusters.index.is_unique:
            raise ValueError("clusters index must contain unique document ids")
        mapping = dict(zip(clusters.index.tolist(), clusters.tolist(), strict=True))
    elif isinstance(clusters, Mapping):
        mapping = dict(clusters)
    else:
        raise TypeError("clusters must be a pandas Series or a mapping")

    document_set = set(documents)
    mapping_set = set(mapping)
    missing = [doc_id for doc_id in documents if doc_id not in mapping_set]
    extra = sorted(mapping_set - document_set, key=_value_sort_key)
    if missing:
        details = ", ".join(str(doc_id) for doc_id in missing)
        raise ValueError(f"clusters is missing document id(s): {details}")
    if extra:
        details = ", ".join(str(doc_id) for doc_id in extra)
        raise ValueError(f"clusters contains unknown document id(s): {details}")

    for doc_id in documents:
        cluster_id = mapping[doc_id]
        if _is_scalar_missing(cluster_id):
            raise ValueError(f"clusters contains a missing cluster id for document {doc_id!r}")
        if isinstance(cluster_id, str) and not cluster_id.strip():
            raise ValueError(f"clusters contains an empty cluster id for document {doc_id!r}")
        try:
            hash(cluster_id)
        except TypeError as exc:
            raise ValueError(
                f"clusters contains an unhashable cluster id for document {doc_id!r}"
            ) from exc

    return mapping


def _validate_cluster_mapping_consistency(docs_by_hash: dict, cluster_of: dict) -> None:
    """Reject supplied mappings that split an Any-Shared Hash component.

    ``docs_by_hash`` holds the already computed document-to-hash relationships.
    Every hash shared by two or more documents must map all of those documents to
    one cluster; otherwise the supplied mapping does not implement the approved
    policy and cannot be trusted as an audit gate input.
    """
    for text_sha1 in sorted(docs_by_hash):
        members = _sorted_unique(docs_by_hash[text_sha1])
        if len(members) < 2:
            continue
        cluster_ids = _sorted_unique(cluster_of[doc_id] for doc_id in members)
        if len(cluster_ids) < 2:
            continue
        details = ", ".join(
            f"{doc_id!r} -> {cluster_of[doc_id]!r}" for doc_id in members
        )
        raise ValueError(
            "supplied clusters are inconsistent with the Any-Shared Hash policy: "
            f"shared hash {text_sha1!r} occurs in {len(members)} documents that span "
            f"{len(cluster_ids)} clusters ({details}); documents sharing a hash must "
            "be assigned to the same cluster"
        )


def audit_document_clusters(
    df: pd.DataFrame,
    clusters: pd.Series | Mapping | None = None,
    *,
    max_hash_document_frequency: int = 2,
    max_cluster_size: int = 10,
    strict: bool = False,
) -> ClusterAuditResult:
    """Audit duplicate-document clusters before fold construction.

    The approved clustering policy is Any-Shared Hash: any normalised paragraph
    hash shared by two documents merges them transitively. That policy is
    intentionally permissive, so this diagnostic reports the evidence needed to
    decide whether the resulting clusters are safe to use.

    Parameters
    ----------
    df:
        Paragraph-level frame with at least ``doc_id`` and ``text_sha1``.
    clusters:
        Optional document -> cluster mapping. When omitted, clusters are
        computed with :func:`document_clusters`. When supplied, the mapping must
        cover every document exactly once, contain only hashable, non-empty
        cluster ids, and respect Any-Shared Hash consistency: all documents that
        share a paragraph hash must be assigned to the same cluster. An
        inconsistent supplied mapping raises ``ValueError`` and is never
        silently repaired or merged.
    max_hash_document_frequency:
        Maximum number of distinct documents a single paragraph hash may
        connect before it is reported. Defaults to ``2``, matching the verified
        current corpus.
    max_cluster_size:
        Maximum number of documents a single cluster may contain before it is
        reported. Defaults to ``10``.
    strict:
        When ``False`` (default), always return the diagnostic result. When
        ``True``, raise :class:`DocumentClusterAuditError` if any limit is
        exceeded; the exception exposes the full result as ``.result``.

    Returns
    -------
    ClusterAuditResult
        Deterministic structure with document/cluster counts, hash frequency
        data, shared-hash records, cluster-size data, violations and ``passed``.
        ``passed=True`` means no configured safety limit was violated; it does
        not mean the corpus has no shared hashes or duplicate relationships.
        Inspect ``shared_hashes`` for duplicate evidence. The input frame and
        supplied mapping are never modified.
    """
    if not isinstance(strict, bool):
        raise TypeError("strict must be a boolean")
    frequency_limit = _validate_positive_int(
        max_hash_document_frequency, name="max_hash_document_frequency", minimum=1
    )
    size_limit = _validate_positive_int(
        max_cluster_size, name="max_cluster_size", minimum=1
    )

    _validate_cluster_frame(df)
    document_hashes = _document_hash_sets(df)
    documents = _sorted_unique(document_hashes)

    if clusters is None:
        cluster_series = document_clusters(df)
        cluster_of = {doc_id: cluster_series[doc_id] for doc_id in documents}
    else:
        cluster_of = _coerce_cluster_mapping(clusters, documents)

    docs_by_hash: dict[str, list] = defaultdict(list)
    for doc_id in documents:
        for text_sha1 in sorted(document_hashes[doc_id]):
            docs_by_hash[text_sha1].append(doc_id)

    if clusters is not None:
        _validate_cluster_mapping_consistency(docs_by_hash, cluster_of)

    hash_document_frequency = {
        text_sha1: len(_sorted_unique(docs_by_hash[text_sha1]))
        for text_sha1 in sorted(docs_by_hash)
    }

    shared_hashes = tuple(
        SharedHashRecord(
            text_sha1=text_sha1,
            frequency=hash_document_frequency[text_sha1],
            document_ids=tuple(_sorted_unique(docs_by_hash[text_sha1])),
        )
        for text_sha1 in sorted(hash_document_frequency)
        if hash_document_frequency[text_sha1] >= 2
    )

    frequency_counts: dict[int, int] = defaultdict(int)
    for frequency in hash_document_frequency.values():
        frequency_counts[frequency] += 1
    hash_frequency_distribution = {
        frequency: frequency_counts[frequency] for frequency in sorted(frequency_counts)
    }

    docs_by_cluster: dict[object, list] = defaultdict(list)
    for doc_id in documents:
        docs_by_cluster[cluster_of[doc_id]].append(doc_id)

    cluster_size_counts: dict[int, int] = defaultdict(int)
    for members in docs_by_cluster.values():
        cluster_size_counts[len(members)] += 1
    cluster_size_distribution = {
        size: cluster_size_counts[size] for size in sorted(cluster_size_counts)
    }

    ordered_clusters = sorted(
        docs_by_cluster.items(),
        key=lambda item: (-len(item[1]), _value_sort_key(item[0])),
    )
    largest_clusters = tuple(
        ClusterRecord(
            cluster_id=cluster_id,
            size=len(members),
            document_ids=tuple(_sorted_unique(members)),
        )
        for cluster_id, members in ordered_clusters
    )

    high_frequency_hashes = tuple(
        sorted(
            (
                text_sha1
                for text_sha1, frequency in hash_document_frequency.items()
                if frequency > frequency_limit
            ),
            key=lambda text_sha1: (-hash_document_frequency[text_sha1], text_sha1),
        )
    )
    oversized_clusters = tuple(
        cluster_id for cluster_id, members in ordered_clusters if len(members) > size_limit
    )

    violations: list[str] = []
    for text_sha1 in high_frequency_hashes:
        frequency = hash_document_frequency[text_sha1]
        members = ", ".join(str(doc_id) for doc_id in _sorted_unique(docs_by_hash[text_sha1]))
        violations.append(
            f"hash {text_sha1!r} appears in {frequency} documents, exceeding "
            f"max_hash_document_frequency={frequency_limit} (documents: {members}). "
            "Inspect for boilerplate or syndicated paragraphs; raise the limit only deliberately."
        )
    for cluster_id in oversized_clusters:
        members = ", ".join(str(doc_id) for doc_id in _sorted_unique(docs_by_cluster[cluster_id]))
        violations.append(
            f"cluster {cluster_id!r} contains {len(docs_by_cluster[cluster_id])} documents, "
            f"exceeding max_cluster_size={size_limit} (documents: {members}). "
            "Inspect the duplicate relationships; raise the limit only deliberately."
        )

    result = ClusterAuditResult(
        n_documents=len(documents),
        n_clusters=len(docs_by_cluster),
        hash_document_frequency=hash_document_frequency,
        shared_hashes=shared_hashes,
        hash_frequency_distribution=hash_frequency_distribution,
        cluster_size_distribution=cluster_size_distribution,
        largest_clusters=largest_clusters,
        high_frequency_hashes=high_frequency_hashes,
        oversized_clusters=oversized_clusters,
        passed=not violations,
        violations=tuple(violations),
    )

    if strict and violations:
        raise DocumentClusterAuditError(result)
    return result


def _as_id_array(values, *, name: str) -> np.ndarray:
    """Validate a one-dimensional sequence of hashable scalar identifiers."""
    array = np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one row")
    for value in array:
        if value is None:
            raise ValueError(f"{name} contains missing values")
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            raise ValueError(f"{name} contains missing values")
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError(f"{name} must contain hashable scalar values") from exc
    return array


def _as_label_matrix(label_matrix, *, n_rows: int) -> np.ndarray:
    if isinstance(label_matrix, pd.DataFrame):
        values = label_matrix.to_numpy()
    else:
        values = np.asarray(label_matrix)
    if values.ndim != 2:
        raise ValueError("label_matrix must be a 2D array with shape (rows, labels)")
    if values.shape[0] != n_rows:
        raise ValueError(
            f"label_matrix has {values.shape[0]} rows but doc_ids has {n_rows}"
        )
    if values.shape[1] == 0:
        raise ValueError("label_matrix must contain at least one label column")
    try:
        numeric = values.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("label_matrix must be numeric") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("label_matrix contains non-finite values")
    if (numeric < 0).any():
        raise ValueError("label_matrix must be non-negative")
    return numeric


def grouped_multilabel_folds(
    doc_ids,
    label_matrix,
    *,
    groups=None,
    n_splits: int = 5,
    seed: int = 42,
    n_restarts: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cluster-aware, multilabel-stratified K-fold over paragraph rows.

    Input contract
    --------------
    ``doc_ids`` is a one-dimensional sequence with one document id per row
    (each row is a paragraph). ``label_matrix`` is a numeric ``(n_rows, n_labels)``
    matrix; any value strictly greater than zero counts as a positive label.
    ``groups`` is optional and, when supplied, contains one hashable group id
    per row. When omitted, ``doc_ids`` is used as the grouping key so paragraphs
    from one document never cross folds. When supplied, all rows in one group
    stay in one fold.

    Returns
    -------
    A list of ``(train_indices, validation_indices)`` numpy arrays. Indices
    refer to input paragraph rows, never document positions. Every row occurs
    in exactly one validation fold, train and validation are complementary,
    no group appears in both sides of a split, and every fold is non-empty.

    Objective
    ---------
    Groups are placed greedily to minimise a documented cost:

    ``sum_l (1 / max(total_l, 1)) * sum_f (count_f,l - total_l / k)^2
      + sum_f (size_f - n_rows / k)^2 / max(n_rows / k, 1)``

    The first term balances per-label positive counts with extra weight on rare
    labels; the second balances fold sizes. Ties break by group id and then by
    fold index. A deterministic move-based local search runs after each greedy
    restart. The best restart is chosen by cost, then by the lexicographic
    fold-assignment vector.
    """
    fold_count = _validate_positive_int(n_splits, name="n_splits", minimum=2)
    restart_count = _validate_positive_int(n_restarts, name="n_restarts", minimum=1)
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError("seed must be an integer")
    seed_value = int(seed)

    doc_array = _as_id_array(doc_ids, name="doc_ids")
    row_count = len(doc_array)
    labels = _as_label_matrix(label_matrix, n_rows=row_count)

    if groups is None:
        group_array = doc_array
    else:
        group_array = _as_id_array(groups, name="groups")
        if len(group_array) != row_count:
            raise ValueError(f"groups has {len(group_array)} rows but doc_ids has {row_count}")

    group_values = _sorted_unique(group_array.tolist())
    if fold_count > len(group_values):
        raise ValueError(
            f"n_splits={fold_count} exceeds number of groups ({len(group_values)})"
        )

    rows_by_group: dict = {group: [] for group in group_values}
    for row_index, group in enumerate(group_array):
        rows_by_group[group].append(row_index)

    positive = labels > 0.0
    label_totals = positive.sum(axis=0).astype(float)
    group_sizes = {group: len(rows) for group, rows in rows_by_group.items()}
    group_counts = {}
    for group, rows in rows_by_group.items():
        row_indices = np.asarray(rows, dtype=np.int64)
        group_counts[group] = positive[row_indices].sum(axis=0).astype(float)

    label_count = labels.shape[1]
    target_counts = label_totals / fold_count
    target_size = row_count / fold_count
    label_weights = 1.0 / np.maximum(label_totals, 1.0)

    def assignment_cost(fold_sizes: np.ndarray, fold_counts: np.ndarray) -> float:
        label_cost = float(
            np.sum(label_weights * np.sum((fold_counts - target_counts) ** 2, axis=0))
        )
        size_cost = float(
            np.sum((fold_sizes - target_size) ** 2) / max(target_size, 1.0)
        )
        return label_cost + size_cost

    def priority(group) -> tuple:
        counts = group_counts[group]
        rarity_weight = float(np.sum(label_weights * counts))
        return (-rarity_weight, -group_sizes[group], _value_sort_key(group))

    def greedy(order) -> dict:
        fold_sizes = np.zeros(fold_count, dtype=float)
        fold_counts = np.zeros((fold_count, label_count), dtype=float)
        assignment: dict = {}
        for step, group in enumerate(order):
            size = group_sizes[group]
            counts = group_counts[group]
            empty_folds = [
                fold for fold in range(fold_count) if fold_sizes[fold] == 0.0
            ]
            remaining = len(order) - step
            candidates = empty_folds if remaining <= len(empty_folds) else range(fold_count)
            best_fold = -1
            best_cost = np.inf
            for fold in candidates:
                candidate_sizes = fold_sizes.copy()
                candidate_sizes[fold] += size
                candidate_counts = fold_counts.copy()
                candidate_counts[fold] += counts
                cost = assignment_cost(candidate_sizes, candidate_counts)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_fold = fold
            assignment[group] = best_fold
            fold_sizes[best_fold] += size
            fold_counts[best_fold] += counts
        return assignment

    def fold_stats(assignment: dict) -> tuple[np.ndarray, np.ndarray]:
        fold_sizes = np.zeros(fold_count, dtype=float)
        fold_counts = np.zeros((fold_count, label_count), dtype=float)
        for group, fold in assignment.items():
            fold_sizes[fold] += group_sizes[group]
            fold_counts[fold] += group_counts[group]
        return fold_sizes, fold_counts

    def local_search(assignment: dict) -> dict:
        assignment = dict(assignment)
        while True:
            fold_sizes, fold_counts = fold_stats(assignment)
            current_cost = assignment_cost(fold_sizes, fold_counts)
            move: tuple | None = None
            for source in range(fold_count):
                movable = sorted(
                    (group for group, fold in assignment.items() if fold == source),
                    key=_value_sort_key,
                )
                for group in movable:
                    if fold_sizes[source] - group_sizes[group] <= 0.0:
                        continue
                    for target in range(fold_count):
                        if target == source:
                            continue
                        candidate_sizes = fold_sizes.copy()
                        candidate_sizes[source] -= group_sizes[group]
                        candidate_sizes[target] += group_sizes[group]
                        candidate_counts = fold_counts.copy()
                        candidate_counts[source] -= group_counts[group]
                        candidate_counts[target] += group_counts[group]
                        cost = assignment_cost(candidate_sizes, candidate_counts)
                        if cost < current_cost - 1e-12:
                            move = (group, target)
                            break
                    if move is not None:
                        break
                if move is not None:
                    break
            if move is None:
                return assignment
            assignment[move[0]] = move[1]

    rng = np.random.default_rng(seed_value)
    priority_order = sorted(group_values, key=priority)
    best_assignment: dict | None = None
    best_key: tuple | None = None

    for restart in range(restart_count):
        if restart == 0:
            order = priority_order
        else:
            order = [
                priority_order[index] for index in rng.permutation(len(priority_order))
            ]
        assignment = local_search(greedy(order))
        fold_sizes, fold_counts = fold_stats(assignment)
        cost = assignment_cost(fold_sizes, fold_counts)
        key = (cost, tuple(assignment[group] for group in group_values))
        if best_key is None or key < best_key:
            best_key = key
            best_assignment = assignment

    if best_assignment is None:  # pragma: no cover - defensive
        raise RuntimeError("internal error: no fold assignment was produced")

    fold_of_row = np.empty(row_count, dtype=np.int64)
    for group, rows in rows_by_group.items():
        fold_of_row[np.asarray(rows, dtype=np.int64)] = best_assignment[group]

    all_indices = np.arange(row_count, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(fold_count):
        val_mask = fold_of_row == fold
        splits.append((all_indices[~val_mask], all_indices[val_mask]))

    if any(len(val_idx) == 0 for _, val_idx in splits):  # pragma: no cover - defensive
        raise RuntimeError("internal error: produced an empty validation fold")
    return splits
