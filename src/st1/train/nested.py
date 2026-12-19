"""Leakage-safe nested cross-validation.

The protocol separates three questions that legacy ``run_cv`` conflates:

1. epoch/candidate selection — inner validation only;
2. threshold calibration — inner OOF only;
3. performance estimation — one frozen outer prediction per row.

Nothing in this module reads outer-validation labels before the outer
prediction artifact has been written and hashed.
"""

from __future__ import annotations

import datetime as _dt
import os
import platform
import shutil
import statistics
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from importlib import metadata
from numbers import Integral
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from st1.constants import LABELS
from st1.data.build import label_matrix
from st1.data.identity import add_row_identity, validate_row_identity
from st1.data.splits import (
    ClusterAuditResult,
    DocumentClusterAuditError,
    audit_document_clusters,
    document_clusters,
    grouped_multilabel_folds,
)
from st1.eval.calibration import (
    ThresholdArtifact,
    ThresholdCalibration,
    calibrate_thresholds,
    median_threshold_artifact,
    write_threshold_artifact,
)
from st1.eval.metrics import labels_from_probabilities, micro_macro
from st1.eval.reporting import (
    bootstrap_metric_ci,
    evaluate_predictions,
    threshold_stability_table,
)
from st1.infer.predict import inference_config_sha256
from st1.models.encoder import resolved_max_length
from st1.train.artifacts import (
    ArtifactMismatchError,
    load_json,
    make_manifest,
    sha256_file,
    sha256_files,
    sha256_json,
    sha256_path,
    sha256_text,
    write_json_atomic,
    write_parquet_atomic,
)
from st1.utils.config import git_sha
from st1.utils.logging import get_logger

log = get_logger("st1.nested")

PREDICTION_SCHEMA_VERSION = "st1.oof.predictions.v1"
STATE_SCHEMA_VERSION = "st1.nested.state.v1"
MANIFEST_SCHEMA_VERSION = "st1.nested.manifest.v1"
GENERATOR_VERSION = "phase4-unified-build"

# Files whose content can change nested-evaluation behaviour. The fingerprint is
# a content hash of this set, not a hand-maintained version string, and does not
# require Git. Generated outputs, caches, datasets and checkpoints are excluded.
NESTED_SOURCE_FILES = (
    "scripts/08_nested_eval.py",
    "src/st1/constants.py",
    "src/st1/data/build.py",
    "src/st1/data/identity.py",
    "src/st1/data/splits.py",
    "src/st1/eval/calibration.py",
    "src/st1/eval/metrics.py",
    "src/st1/eval/reporting.py",
    "src/st1/models/encoder.py",
    "src/st1/train/artifacts.py",
    "src/st1/train/loop.py",
    "src/st1/train/nested.py",
    "src/st1/utils/config.py",
    "configs/base.yaml",
)


def project_root() -> Path:
    """Repository root inferred from this module's location (no Git needed)."""
    return Path(__file__).resolve().parents[3]


def nested_source_fingerprint(root: str | Path | None = None) -> str:
    """Hash the implementation and config files that affect nested evaluation."""
    base = Path(root).resolve() if root is not None else project_root()
    return sha256_files([base / relative for relative in NESTED_SOURCE_FILES], root=base)


_PROB_COLUMNS = tuple(f"prob_{label}" for label in LABELS)
_PREDICTION_COLUMNS = (
    "schema_version",
    "row_id",
    "source_index",
    "doc_id",
    "para_idx",
    "start",
    "end",
    "text_sha1",
    "cluster_id",
    "seed",
    "outer_fold",
    "inner_fold",
    "stage",
    "candidate",
    *_PROB_COLUMNS,
    "predicted_labels",
    "threshold_artifact_id",
    "model_artifact_id",
)

_CALIBRATION_OBJECTIVES = ("micro_f1", "macro_f1", "blend")
_SELECTION_METRICS = ("micro_f1", "macro_f1")
_STATUSES = ("tuned", "fallback_low_support", "fallback_undefined")


class NestedAuditError(RuntimeError):
    """Raised when the pre-fold cluster audit blocks a nested run."""

    def __init__(self, audit: ClusterAuditResult) -> None:
        self.audit = audit
        detail = "; ".join(audit.violations) if audit.violations else "audit did not pass"
        super().__init__(f"cluster audit blocked nested evaluation: {detail}")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NestedSettings:
    outer_folds: int = 5
    inner_folds: int = 3
    seeds: tuple[int, ...] = (42,)
    cluster_documents: bool = True
    cluster_jaccard: float = 0.4
    cluster_min_shared: int = 2
    audit_max_hash_document_frequency: int = 2
    audit_max_cluster_size: int = 10
    audit_strict: bool = False
    require_audit_pass: bool = True
    allow_audit_violations: bool = False
    split_stratify: bool = True
    outer_n_restarts: int = 20
    inner_n_restarts: int = 20
    require_all_labels_in_every_outer_fold: bool = False
    candidate_selection_metric: str = "micro_f1"
    candidate_selection_tiebreak: tuple[str, ...] = ("macro_f1", "name")
    calibration_grid: tuple[float, ...] = (
        0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
    )
    calibration_min_positives: int = 10
    calibration_fallback_threshold: float = 0.5
    calibration_objective: str = "micro_f1"
    calibration_max_passes: int = 2
    fixed_epoch_aggregation: str = "median"
    fixed_epoch_minimum: int = 1
    bootstrap_n_resamples: int = 2000
    bootstrap_confidence: float = 0.95
    bootstrap_unit: str = "cluster"
    bootstrap_seed: int = 42
    final_fit_enabled: bool = False
    final_fit_calibration: str = "median_outer"


def _dig(mapping: Any, *keys: str, default: Any = None) -> Any:
    node = mapping
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _require_bool(value: Any, path: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be a boolean")
    return value


def _require_int(value: Any, path: str, default: int, *, minimum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    if value < minimum:
        raise ValueError(f"{path} must be >= {minimum}")
    return value


def _require_float(
    value: Any,
    path: str,
    default: float,
    *,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = False,
    high_inclusive: bool = False,
) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a real number")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{path} must be finite")
    if low is not None:
        if number < low or (number == low and not low_inclusive):
            raise ValueError(f"{path} is out of range")
    if high is not None:
        if number > high or (number == high and not high_inclusive):
            raise ValueError(f"{path} is out of range")
    return number


def _validate_grid(value: Any, path: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{path} must be a non-empty list of thresholds")
    grid = tuple(float(item) for item in value)
    for threshold in grid:
        if not np.isfinite(threshold) or not 0.0 < threshold <= 1.0:
            raise ValueError(f"{path} values must satisfy 0 < threshold <= 1")
    return grid


def load_nested_settings(cfg: dict) -> NestedSettings:
    """Read and validate the ``nested`` configuration block."""
    node = cfg.get("nested") or {}
    if not isinstance(node, dict):
        raise ValueError("nested must be a mapping")

    calibration = node.get("calibration") or {}
    if not isinstance(calibration, dict):
        raise ValueError("nested.calibration must be a mapping")
    fixed_epoch = node.get("fixed_epoch") or {}
    if not isinstance(fixed_epoch, dict):
        raise ValueError("nested.fixed_epoch must be a mapping")
    bootstrap = node.get("bootstrap") or {}
    if not isinstance(bootstrap, dict):
        raise ValueError("nested.bootstrap must be a mapping")
    final_fit = node.get("final_fit") or {}
    if not isinstance(final_fit, dict):
        raise ValueError("nested.final_fit must be a mapping")

    seeds = node.get("seeds", [42])
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("nested.seeds must be a non-empty list")
    normalized_seeds = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("nested.seeds must contain integers")
        normalized_seeds.append(int(seed))
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("nested.seeds must be unique")

    cluster_documents = _require_bool(
        node.get("cluster_documents"), "nested.cluster_documents", True
    )
    if not cluster_documents:
        raise ValueError(
            "nested.cluster_documents must be true: nested evaluation requires "
            "Phase 3A duplicate-aware clusters"
        )

    require_audit_pass = _require_bool(
        node.get("require_audit_pass"), "nested.require_audit_pass", True
    )
    allow_audit_violations = _require_bool(
        node.get("allow_audit_violations"), "nested.allow_audit_violations", False
    )
    if require_audit_pass and allow_audit_violations:
        raise ValueError(
            "nested.require_audit_pass and nested.allow_audit_violations are mutually exclusive"
        )

    selection_metric = node.get("candidate_selection_metric", "micro_f1")
    if selection_metric not in _SELECTION_METRICS:
        raise ValueError(
            "nested.candidate_selection_metric must be one of "
            f"{_SELECTION_METRICS}, got {selection_metric!r}"
        )

    tiebreak = node.get("candidate_selection_tiebreak", ["macro_f1", "name"])
    if not isinstance(tiebreak, (list, tuple)):
        raise ValueError("nested.candidate_selection_tiebreak must be a list")
    allowed_tiebreak = {"micro_f1", "macro_f1", "name"}
    for item in tiebreak:
        if item not in allowed_tiebreak:
            raise ValueError(
                "nested.candidate_selection_tiebreak values must be among "
                f"{sorted(allowed_tiebreak)}, got {item!r}"
            )
    normalized_tiebreak = tuple(str(item) for item in tiebreak)
    if "name" not in normalized_tiebreak:
        normalized_tiebreak = (*normalized_tiebreak, "name")

    objective = calibration.get("objective", "micro_f1")
    if objective not in _CALIBRATION_OBJECTIVES:
        raise ValueError(
            "nested.calibration.objective must be one of "
            f"{_CALIBRATION_OBJECTIVES}, got {objective!r}"
        )

    grid_value = calibration.get("grid")
    if grid_value is None:
        grid_value = _dig(cfg, "thresholds", "grid")
    grid = _validate_grid(grid_value, "nested.calibration.grid")

    aggregation = fixed_epoch.get("aggregation", "median")
    if aggregation != "median":
        raise ValueError("nested.fixed_epoch.aggregation currently supports only 'median'")

    unit = bootstrap.get("unit", "cluster")
    if unit != "cluster":
        raise ValueError("nested.bootstrap.unit currently supports only 'cluster'")

    final_calibration = final_fit.get("calibration", "median_outer")
    if final_calibration not in ("median_outer", "deployment_cv"):
        raise ValueError(
            "nested.final_fit.calibration must be 'median_outer' or 'deployment_cv'"
        )

    bootstrap_n = _require_int(
        bootstrap.get("n_resamples"), "nested.bootstrap.n_resamples", 2000, minimum=100
    )

    settings = NestedSettings(
        outer_folds=_require_int(node.get("outer_folds"), "nested.outer_folds", 5, minimum=2),
        inner_folds=_require_int(node.get("inner_folds"), "nested.inner_folds", 3, minimum=2),
        seeds=tuple(normalized_seeds),
        cluster_documents=True,
        cluster_jaccard=_require_float(
            node.get("cluster_jaccard"), "nested.cluster_jaccard", 0.4,
            low=0.0, high=1.0, high_inclusive=True,
        ),
        cluster_min_shared=_require_int(
            node.get("cluster_min_shared"), "nested.cluster_min_shared", 2, minimum=2
        ),
        audit_max_hash_document_frequency=_require_int(
            node.get("audit_max_hash_document_frequency"),
            "nested.audit_max_hash_document_frequency",
            2,
            minimum=1,
        ),
        audit_max_cluster_size=_require_int(
            node.get("audit_max_cluster_size"),
            "nested.audit_max_cluster_size",
            10,
            minimum=1,
        ),
        audit_strict=_require_bool(node.get("audit_strict"), "nested.audit_strict", False),
        require_audit_pass=require_audit_pass,
        allow_audit_violations=allow_audit_violations,
        split_stratify=_require_bool(node.get("split_stratify"), "nested.split_stratify", True),
        outer_n_restarts=_require_int(
            node.get("outer_n_restarts"), "nested.outer_n_restarts", 20, minimum=1
        ),
        inner_n_restarts=_require_int(
            node.get("inner_n_restarts"), "nested.inner_n_restarts", 20, minimum=1
        ),
        require_all_labels_in_every_outer_fold=_require_bool(
            node.get("require_all_labels_in_every_outer_fold"),
            "nested.require_all_labels_in_every_outer_fold",
            False,
        ),
        candidate_selection_metric=selection_metric,
        candidate_selection_tiebreak=normalized_tiebreak,
        calibration_grid=grid,
        calibration_min_positives=_require_int(
            calibration.get("min_positives"),
            "nested.calibration.min_positives",
            10,
            minimum=0,
        ),
        calibration_fallback_threshold=_require_float(
            calibration.get("fallback_threshold"),
            "nested.calibration.fallback_threshold",
            0.5,
            low=0.0,
            high=1.0,
            high_inclusive=True,
        ),
        calibration_objective=objective,
        calibration_max_passes=_require_int(
            calibration.get("max_passes"), "nested.calibration.max_passes", 2, minimum=1
        ),
        fixed_epoch_aggregation=aggregation,
        fixed_epoch_minimum=_require_int(
            fixed_epoch.get("minimum"), "nested.fixed_epoch.minimum", 1, minimum=1
        ),
        bootstrap_n_resamples=bootstrap_n,
        bootstrap_confidence=_require_float(
            bootstrap.get("confidence"), "nested.bootstrap.confidence", 0.95,
            low=0.0, high=1.0,
        ),
        bootstrap_unit=unit,
        bootstrap_seed=_require_int(
            bootstrap.get("seed"), "nested.bootstrap.seed", 42, minimum=0
        ),
        final_fit_enabled=_require_bool(
            final_fit.get("enabled"), "nested.final_fit.enabled", False
        ),
        final_fit_calibration=final_calibration,
    )
    return settings


# ---------------------------------------------------------------------------
# Data preparation, clustering and audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NestedData:
    frame: pd.DataFrame
    clusters: pd.Series
    groups: np.ndarray
    label_matrix: np.ndarray
    audit: ClusterAuditResult
    dataset_hash: str
    settings: NestedSettings


def _audit_to_dict(audit: ClusterAuditResult, clusters: pd.Series | None = None) -> dict:
    payload = {
        "n_documents": int(audit.n_documents),
        "n_clusters": int(audit.n_clusters),
        "passed": bool(audit.passed),
        "violations": list(audit.violations),
        "hash_document_frequency": {
            str(key): int(value) for key, value in audit.hash_document_frequency.items()
        },
        "hash_frequency_distribution": {
            str(key): int(value) for key, value in audit.hash_frequency_distribution.items()
        },
        "cluster_size_distribution": {
            str(key): int(value) for key, value in audit.cluster_size_distribution.items()
        },
        "shared_hashes": [
            {
                "text_sha1": record.text_sha1,
                "frequency": int(record.frequency),
                "document_ids": [str(doc) for doc in record.document_ids],
            }
            for record in audit.shared_hashes
        ],
        "high_frequency_hashes": list(audit.high_frequency_hashes),
        "oversized_clusters": [str(cluster) for cluster in audit.oversized_clusters],
        "largest_clusters": [
            {
                "cluster_id": str(record.cluster_id),
                "size": int(record.size),
                "document_ids": [str(doc) for doc in record.document_ids],
            }
            for record in audit.largest_clusters
        ],
    }
    if clusters is not None:
        payload["clusters"] = {
            str(doc_id): str(cluster_id)
            for doc_id, cluster_id in clusters.items()
        }
    return payload


def _dataset_fingerprint_value(value: Any) -> Any:
    """Convert a dataframe cell into a deterministic JSON-compatible value."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple)):
        return [_dataset_fingerprint_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_dataset_fingerprint_value(item) for item in value.tolist()]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def dataset_fingerprint(labeled: pd.DataFrame) -> str:
    """Hash every model-relevant input row, including text, title and labels.

    The previous hash covered only ``row_id``/``text_sha1``/``labels``.  That
    missed the title used by title/neighbour candidates and the paragraph text
    itself.  Hashing every column is deliberately conservative: adding a column
    that could affect preprocessing changes the fingerprint, while stable row
    order and identical inputs produce identical hashes.
    """
    columns = sorted(str(column) for column in labeled.columns)
    rows = []
    for values in labeled[columns].itertuples(index=False, name=None):
        rows.append(
            {
                column: _dataset_fingerprint_value(value)
                for column, value in zip(columns, values, strict=True)
            }
        )
    return sha256_json({"columns": columns, "rows": rows})


def prepare_nested_data(
    df: pd.DataFrame,
    cfg: dict,
    *,
    settings: NestedSettings | None = None,
) -> NestedData:
    """Attach identity, cluster documents and audit before any split."""
    settings = settings or load_nested_settings(cfg)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("cannot prepare nested data from an empty frame")

    canonical = add_row_identity(df.reset_index(drop=True))
    if "is_labeled" in canonical.columns:
        mask = canonical["is_labeled"].astype(bool).to_numpy()
    else:
        mask = np.ones(len(canonical), dtype=bool)
    labeled = canonical.loc[mask].reset_index(drop=True)
    if labeled.empty:
        raise ValueError("no labelled rows available for nested evaluation")
    if "is_labeled" in labeled.columns and not labeled["is_labeled"].astype(bool).all():
        raise ValueError("nested evaluation received unlabelled rows after filtering")
    if "split" in labeled.columns:
        splits = labeled["split"].astype(str).str.lower()
        non_train = sorted(set(splits) - {"train"})
        if non_train:
            raise ValueError(
                "nested evaluation only accepts training-split rows; found "
                f"split values {non_train}"
            )

    validate_row_identity(labeled)

    allowed = set(LABELS)
    for labels in labeled["labels"].tolist():
        unknown = [label for label in labels if label not in allowed]
        if unknown:
            raise ValueError(f"unknown label(s) in dataset: {unknown}")

    matrix = label_matrix(labeled).to_numpy(dtype=np.int64)
    clusters = document_clusters(
        labeled,
        jaccard_threshold=settings.cluster_jaccard,
        min_shared=settings.cluster_min_shared,
    )
    groups = labeled["doc_id"].map(clusters).to_numpy()

    try:
        audit = audit_document_clusters(
            labeled,
            clusters,
            max_hash_document_frequency=settings.audit_max_hash_document_frequency,
            max_cluster_size=settings.audit_max_cluster_size,
            strict=settings.audit_strict,
        )
    except DocumentClusterAuditError as exc:
        raise NestedAuditError(exc.result) from exc

    if not audit.passed and not settings.allow_audit_violations and settings.require_audit_pass:
        raise NestedAuditError(audit)

    dataset_hash = dataset_fingerprint(labeled)

    return NestedData(
        frame=labeled,
        clusters=clusters,
        groups=groups,
        label_matrix=matrix,
        audit=audit,
        dataset_hash=dataset_hash,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_row_ids: tuple[str, ...]
    val_row_ids: tuple[str, ...]


def _validate_partition(
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    groups: np.ndarray,
    n_rows: int,
    *,
    name: str,
) -> None:
    if not splits:
        raise ValueError(f"{name} produced no folds")
    combined = np.concatenate([np.asarray(val, dtype=np.int64) for _, val in splits])
    if len(combined) != n_rows or sorted(combined.tolist()) != list(range(n_rows)):
        raise ValueError(f"{name} folds do not cover every row exactly once")
    all_rows = np.arange(n_rows)
    for fold, (train, val) in enumerate(splits):
        train = np.asarray(train, dtype=np.int64)
        val = np.asarray(val, dtype=np.int64)
        if len(train) == 0 or len(val) == 0:
            raise ValueError(f"{name} fold {fold} is empty")
        if np.intersect1d(train, val).size:
            raise ValueError(f"{name} fold {fold} has overlapping train/validation rows")
        if not np.array_equal(np.sort(np.concatenate([train, val])), all_rows):
            raise ValueError(f"{name} fold {fold} train/validation are not complementary")
        if set(groups[train].tolist()) & set(groups[val].tolist()):
            raise ValueError(f"{name} fold {fold} leaks a cluster across the split")


def build_outer_splits(
    nested: NestedData,
    settings: NestedSettings,
    *,
    seed: int,
) -> list[FoldSplit]:
    n_rows = len(nested.frame)
    n_clusters = len(pd.unique(nested.groups))
    if settings.outer_folds > n_clusters:
        raise ValueError(
            f"nested.outer_folds={settings.outer_folds} exceeds number of clusters ({n_clusters})"
        )

    if settings.split_stratify:
        raw = grouped_multilabel_folds(
            nested.frame["doc_id"].to_numpy(),
            nested.label_matrix,
            groups=nested.groups,
            n_splits=settings.outer_folds,
            seed=seed,
            n_restarts=settings.outer_n_restarts,
        )
    else:
        cluster_ids = sorted(
            pd.unique(nested.groups).tolist(),
            key=lambda value: (type(value).__name__, str(value)),
        )
        rng = np.random.default_rng(int(seed))
        shuffled = [cluster_ids[index] for index in rng.permutation(len(cluster_ids))]
        fold_of = {cluster: index % settings.outer_folds for index, cluster in enumerate(shuffled)}
        fold = np.asarray([fold_of[group] for group in nested.groups], dtype=np.int64)
        raw = [
            (np.where(fold != fold_index)[0], np.where(fold == fold_index)[0])
            for fold_index in range(settings.outer_folds)
        ]

    _validate_partition(raw, nested.groups, n_rows, name="outer split")

    row_ids = nested.frame["row_id"].to_numpy()
    splits = [
        FoldSplit(
            train_idx=np.asarray(train, dtype=np.int64),
            val_idx=np.asarray(val, dtype=np.int64),
            train_row_ids=tuple(row_ids[train].tolist()),
            val_row_ids=tuple(row_ids[val].tolist()),
        )
        for train, val in raw
    ]

    for fold, split in enumerate(splits):
        support = nested.label_matrix[split.val_idx].sum(axis=0)
        if (support == 0).any():
            missing = [LABELS[i] for i in np.where(support == 0)[0]]
            if settings.require_all_labels_in_every_outer_fold:
                raise ValueError(
                    f"outer fold {fold} has zero validation support for {missing}"
                )
            log.warning("outer fold %d has zero validation support for %s", fold, missing)
    return splits


def build_inner_splits(
    nested: NestedData,
    outer: FoldSplit,
    settings: NestedSettings,
    *,
    outer_index: int,
    seed: int,
) -> list[FoldSplit]:
    """Build inner folds inside one outer-training set.

    Returned indices are local positions into ``outer.train_idx``. Mapping back
    to canonical rows is always ``outer.train_idx[local_index]``.
    """
    sub_doc_ids = nested.frame["doc_id"].to_numpy()[outer.train_idx]
    sub_matrix = nested.label_matrix[outer.train_idx]
    sub_groups = nested.groups[outer.train_idx]
    sub_row_ids = nested.frame["row_id"].to_numpy()[outer.train_idx]
    n_rows = len(outer.train_idx)

    n_clusters = len(pd.unique(sub_groups))
    if settings.inner_folds > n_clusters:
        raise ValueError(
            f"nested.inner_folds={settings.inner_folds} exceeds clusters in outer fold "
            f"{outer_index} ({n_clusters})"
        )

    inner_seed = int(seed) + 1000 * outer_index
    if settings.split_stratify:
        raw = grouped_multilabel_folds(
            sub_doc_ids,
            sub_matrix,
            groups=sub_groups,
            n_splits=settings.inner_folds,
            seed=inner_seed,
            n_restarts=settings.inner_n_restarts,
        )
    else:
        cluster_ids = sorted(
            pd.unique(sub_groups).tolist(),
            key=lambda value: (type(value).__name__, str(value)),
        )
        rng = np.random.default_rng(inner_seed)
        shuffled = [cluster_ids[index] for index in rng.permutation(len(cluster_ids))]
        fold_of = {cluster: index % settings.inner_folds for index, cluster in enumerate(shuffled)}
        fold = np.asarray([fold_of[group] for group in sub_groups], dtype=np.int64)
        raw = [
            (np.where(fold != fold_index)[0], np.where(fold == fold_index)[0])
            for fold_index in range(settings.inner_folds)
        ]

    _validate_partition(raw, sub_groups, n_rows, name=f"inner split (outer {outer_index})")
    return [
        FoldSplit(
            train_idx=np.asarray(train, dtype=np.int64),
            val_idx=np.asarray(val, dtype=np.int64),
            train_row_ids=tuple(sub_row_ids[train].tolist()),
            val_row_ids=tuple(sub_row_ids[val].tolist()),
        )
        for train, val in raw
    ]


# ---------------------------------------------------------------------------
# Trainer abstraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    config: dict


@dataclass(frozen=True)
class InnerTrainingOutput:
    probabilities: np.ndarray
    best_epoch: int
    history: tuple[dict, ...] = ()
    ap_metric: float | None = None


@dataclass(frozen=True)
class ModelHandle:
    path: Path
    kind: str
    candidate: CandidateSpec


class Trainer(Protocol):
    def train_inner(self, candidate, train_df, val_df, output_dir) -> InnerTrainingOutput: ...

    def fit_fixed(self, candidate, train_df, epochs, output_dir) -> ModelHandle: ...

    def predict_proba(self, handle, df) -> np.ndarray: ...

    def is_epoch_based(self, candidate) -> bool: ...


class DefaultTrainer:
    """Trainer backed by the repository's real TF-IDF and encoder models."""

    def is_epoch_based(self, candidate: CandidateSpec) -> bool:
        return candidate.config.get("model", {}).get("type") != "tfidf"

    def train_inner(self, candidate, train_df, val_df, output_dir) -> InnerTrainingOutput:
        from st1.models.encoder import train_fold_detailed
        from st1.train.loop import _model_from_config, build_inputs

        cfg = candidate.config
        train_texts = build_inputs(train_df, cfg)
        val_texts = build_inputs(val_df, cfg)
        train_y = label_matrix(train_df).to_numpy(dtype=np.float32)
        val_y = label_matrix(val_df).to_numpy(dtype=np.float32)

        model = _model_from_config(cfg)
        if model is not None:
            model.fit(train_texts, train_y)
            return InnerTrainingOutput(
                probabilities=model.predict_proba(val_texts),
                best_epoch=1,
            )

        result = train_fold_detailed(
            cfg,
            train_texts=train_texts,
            train_labels=train_y,
            val_texts=val_texts,
            val_labels=val_y,
            output_dir=Path(output_dir),
            train_groups=train_df["doc_id"].tolist(),
        )
        if result.validation_probabilities is None:  # pragma: no cover - defensive
            raise RuntimeError("inner training produced no validation probabilities")
        return InnerTrainingOutput(
            probabilities=result.validation_probabilities,
            best_epoch=result.best_epoch,
            history=result.history,
            ap_metric=result.ap_metric,
        )

    def fit_fixed(self, candidate, train_df, epochs, output_dir) -> ModelHandle:
        from st1.models.encoder import fit_fixed_epochs
        from st1.train.loop import _model_from_config, build_inputs

        cfg = candidate.config
        texts = build_inputs(train_df, cfg)
        train_y = label_matrix(train_df).to_numpy(dtype=np.float32)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model = _model_from_config(cfg)
        if model is not None:
            import joblib

            model.fit(texts, train_y)
            path = output_dir / "model.joblib"
            joblib.dump(model, path)
            return ModelHandle(path=path, kind="tfidf", candidate=candidate)

        path = fit_fixed_epochs(
            cfg,
            texts=texts,
            labels=train_y,
            epochs=int(epochs),
            output_dir=output_dir / "model",
            groups=train_df["doc_id"].tolist(),
        )
        return ModelHandle(path=Path(path), kind="encoder", candidate=candidate)

    def predict_proba(self, handle: ModelHandle, df) -> np.ndarray:
        from st1.models.encoder import predict_texts
        from st1.train.loop import build_inputs

        texts = build_inputs(df, handle.candidate.config)
        if handle.kind == "tfidf":
            import joblib

            return joblib.load(handle.path).predict_proba(texts)
        from st1.models.encoder import resolved_max_length

        max_length = resolved_max_length(handle.candidate.config)
        return predict_texts(handle.path, texts, max_length=max_length)


# ---------------------------------------------------------------------------
# Inner candidate evaluation and selection
# ---------------------------------------------------------------------------


@dataclass
class CandidateInnerResult:
    candidate: CandidateSpec
    inner_probabilities: np.ndarray
    inner_gold: list[list[str]]
    fold_best_epochs: tuple[int, ...]
    fold_history: tuple[dict, ...]
    calibration: ThresholdCalibration
    selection_metrics: dict[str, float]
    inner_oof_hash: str | None = None


def _validate_probabilities(values, n_rows: int, context: str) -> np.ndarray:
    probabilities = np.asarray(values, dtype=float)
    if probabilities.shape != (n_rows, len(LABELS)):
        raise ValueError(
            f"{context}: expected probabilities of shape ({n_rows}, {len(LABELS)}), "
            f"got {probabilities.shape}"
        )
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{context}: probabilities contain non-finite values")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError(f"{context}: probabilities must lie in [0, 1]")
    return probabilities


def train_candidate_inner(
    nested: NestedData,
    outer: FoldSplit,
    inner_splits: Sequence[FoldSplit],
    candidate: CandidateSpec,
    settings: NestedSettings,
    trainer: Trainer,
    output_dir: str | Path,
) -> CandidateInnerResult:
    outer_train_df = nested.frame.iloc[outer.train_idx].reset_index(drop=True)
    n_rows = len(outer_train_df)
    oof = np.zeros((n_rows, len(LABELS)), dtype=float)
    seen = np.zeros(n_rows, dtype=bool)
    best_epochs: list[int] = []
    histories: list[dict] = []

    for fold_index, split in enumerate(inner_splits):
        train_df = outer_train_df.iloc[split.train_idx]
        val_df = outer_train_df.iloc[split.val_idx]
        output = trainer.train_inner(
            candidate,
            train_df,
            val_df,
            Path(output_dir) / f"inner_{fold_index:02d}",
        )
        probabilities = _validate_probabilities(
            output.probabilities, len(split.val_idx), f"inner fold {fold_index}"
        )
        oof[split.val_idx] = probabilities
        seen[split.val_idx] = True
        best_epochs.append(int(output.best_epoch))
        histories.append(
            {
                "inner_fold": fold_index,
                "best_epoch": int(output.best_epoch),
                "ap_metric": output.ap_metric,
                "history": list(output.history),
            }
        )

    if not seen.all():  # pragma: no cover - defensive
        raise RuntimeError("inner OOF did not cover every outer-training row")

    gold = outer_train_df["labels"].tolist()
    calibration = calibrate_thresholds(
        gold,
        oof,
        grid=settings.calibration_grid,
        fallback_threshold=settings.calibration_fallback_threshold,
        min_positives=settings.calibration_min_positives,
        objective=settings.calibration_objective,
        max_passes=settings.calibration_max_passes,
    )
    predicted = labels_from_probabilities(oof, calibration.thresholds)
    scores = micro_macro(gold, predicted)
    return CandidateInnerResult(
        candidate=candidate,
        inner_probabilities=oof,
        inner_gold=gold,
        fold_best_epochs=tuple(best_epochs),
        fold_history=tuple(histories),
        calibration=calibration,
        selection_metrics={
            "micro_f1": float(scores["micro_f1"]),
            "macro_f1": float(scores["macro_f1"]),
        },
    )


def _selection_key(result: CandidateInnerResult, settings: NestedSettings) -> tuple:
    def value(name: str):
        if name == "name":
            return result.candidate.name
        if name == "micro_f1":
            return -result.selection_metrics["micro_f1"]
        if name == "macro_f1":
            return -result.selection_metrics["macro_f1"]
        raise ValueError(f"unknown tiebreak key: {name}")

    primary = settings.candidate_selection_metric
    order = [primary]
    order.extend(item for item in settings.candidate_selection_tiebreak if item != primary)
    return tuple(value(item) for item in order)


def select_candidate(
    results: Sequence[CandidateInnerResult], settings: NestedSettings
) -> CandidateInnerResult:
    if not results:
        raise ValueError("at least one candidate is required")
    return sorted(results, key=lambda result: _selection_key(result, settings))[0]


def choose_fixed_epochs(
    selected: CandidateInnerResult,
    settings: NestedSettings,
    trainer: Trainer,
) -> int:
    if not trainer.is_epoch_based(selected.candidate):
        return 1
    epochs = [epoch for epoch in selected.fold_best_epochs if epoch >= 1]
    if not epochs:
        raise ValueError("selected candidate produced no recorded best epoch")
    median = int(round(statistics.median(epochs)))
    return max(settings.fixed_epoch_minimum, median)


# ---------------------------------------------------------------------------
# Prediction artifacts
# ---------------------------------------------------------------------------


def _prediction_frame(
    nested: NestedData,
    *,
    positions: np.ndarray,
    probabilities: np.ndarray,
    thresholds: Sequence[float],
    candidate: str,
    outer_fold: int,
    seed: int,
    stage: str,
    inner_fold: np.ndarray | int = -1,
    threshold_artifact_id: str = "",
    model_artifact_id: str = "",
) -> pd.DataFrame:
    positions = np.asarray(positions, dtype=np.int64)
    probabilities = _validate_probabilities(probabilities, len(positions), stage)
    source = nested.frame.iloc[positions].reset_index(drop=True)
    if isinstance(inner_fold, int):
        if inner_fold < 0:
            inner_values = pd.array([pd.NA] * len(positions), dtype="Int64")
        else:
            inner_values = pd.array(
                np.full(len(positions), inner_fold, dtype=np.int64), dtype="Int64"
            )
    else:
        inner_values = np.asarray(inner_fold, dtype=np.int64)
        if inner_values.shape != (len(positions),):
            raise ValueError("inner_fold must align with positions")
        if (inner_values < 0).any():
            raise ValueError("inner_fold values must be non-negative")
        inner_values = pd.array(inner_values, dtype="Int64")

    frame = pd.DataFrame(
        {
            "schema_version": PREDICTION_SCHEMA_VERSION,
            "row_id": source["row_id"].to_numpy(),
            "source_index": source["source_index"].to_numpy(),
            "doc_id": source["doc_id"].to_numpy(),
            "para_idx": source["para_idx"].to_numpy(),
            "start": source["start"].to_numpy(),
            "end": source["end"].to_numpy(),
            "text_sha1": source["text_sha1"].to_numpy(),
            "cluster_id": source["doc_id"].map(nested.clusters).to_numpy(),
            "seed": np.full(len(positions), int(seed), dtype=np.int64),
            "outer_fold": np.full(len(positions), int(outer_fold), dtype=np.int64),
            "inner_fold": inner_values,
            "stage": np.full(len(positions), stage, dtype=object),
            "candidate": np.full(len(positions), str(candidate), dtype=object),
            "predicted_labels": labels_from_probabilities(probabilities, thresholds),
            "threshold_artifact_id": np.full(len(positions), str(threshold_artifact_id), dtype=object),
            "model_artifact_id": np.full(len(positions), str(model_artifact_id), dtype=object),
        }
    )
    for index, label in enumerate(LABELS):
        frame[f"prob_{label}"] = probabilities[:, index]
    return frame[list(_PREDICTION_COLUMNS)]


def validate_prediction_frame(
    frame: pd.DataFrame,
    *,
    canonical: pd.DataFrame | None = None,
    expected_stage: str | None = None,
) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("prediction artifact must be a DataFrame")
    missing = [column for column in _PREDICTION_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"prediction artifact is missing column(s): {', '.join(missing)}")
    if "labels" in frame.columns or "n_labels" in frame.columns:
        raise ValueError("prediction artifacts must not contain gold label columns")
    if (frame["schema_version"] != PREDICTION_SCHEMA_VERSION).any():
        raise ValueError("prediction artifact has an unexpected schema version")
    if frame["row_id"].duplicated().any():
        raise ValueError("prediction artifact contains duplicate row_id values")
    if expected_stage is not None and (frame["stage"] != expected_stage).any():
        raise ValueError(f"prediction artifact must contain only stage {expected_stage!r}")
    if expected_stage == "inner_oof" and frame["inner_fold"].isna().any():
        raise ValueError("inner OOF predictions must record an inner fold")
    if expected_stage == "outer_prediction" and not frame["inner_fold"].isna().all():
        raise ValueError("outer predictions must not record an inner fold")

    probabilities = frame[list(_PROB_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError("prediction artifact contains non-finite probabilities")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("prediction artifact probabilities must lie in [0, 1]")

    allowed = set(LABELS)
    for labels in frame["predicted_labels"].tolist():
        unknown = [label for label in labels if label not in allowed]
        if unknown:
            raise ValueError(f"prediction artifact contains unknown labels: {unknown}")

    if canonical is not None:
        lookup = {
            row_id: (str(doc_id), int(start), int(end), str(text_sha1))
            for row_id, doc_id, start, end, text_sha1 in zip(
                canonical["row_id"].tolist(),
                canonical["doc_id"].tolist(),
                canonical["start"].tolist(),
                canonical["end"].tolist(),
                canonical["text_sha1"].tolist(),
                strict=True,
            )
        }
        for row in frame.itertuples(index=False):
            expected = lookup.get(row.row_id)
            if expected is None:
                raise ValueError(f"prediction row_id is not in the canonical dataset: {row.row_id}")
            actual = (str(row.doc_id), int(row.start), int(row.end), str(row.text_sha1))
            if actual != expected:
                raise ValueError(f"prediction row {row.row_id} does not match the canonical row")


# ---------------------------------------------------------------------------
# State and manifests
# ---------------------------------------------------------------------------


def _relative(run_dir: Path, path: Path) -> str:
    return str(Path(path).resolve().relative_to(Path(run_dir).resolve())).replace("\\", "/")


def _state_path(run_dir: Path) -> Path:
    return Path(run_dir) / "state.json"


def _load_or_init_state(
    run_dir: Path,
    *,
    config_hash: str,
    dataset_hash: str,
    split_hash: str,
    candidates_hash: str,
    source_fingerprint: str,
    resume: bool,
) -> dict:
    path = _state_path(run_dir)
    if path.exists():
        state = load_json(path)
        if not resume:
            raise ArtifactMismatchError(
                f"{path} exists; pass --resume or use a new run directory"
            )
        for key, expected in (
            ("config_hash", config_hash),
            ("dataset_hash", dataset_hash),
            ("split_hash", split_hash),
            ("candidates_hash", candidates_hash),
            ("source_fingerprint", source_fingerprint),
        ):
            if state.get(key) != expected:
                raise ArtifactMismatchError(
                    f"cannot resume: {key} changed (expected {expected}, found {state.get(key)})"
                )
        return state
    if resume:
        log.warning("--resume requested but no state.json exists; starting a new run")
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "candidates_hash": candidates_hash,
        "source_fingerprint": source_fingerprint,
        "completed": [],
        "completed_outer": [],
        "artifacts": {},
        "last_error": None,
    }


_REQUIRED_OUTER_ARTIFACTS = (
    "predictions.parquet",
    "thresholds.json",
    "metrics.json",
    "selected_candidate.json",
    "fixed_epoch.json",
)
_REQUIRED_INNER_ARTIFACTS = (
    "inner_oof.parquet",
    "thresholds.json",
    "training_history.json",
    "inner_folds.json",
    "metrics.json",
)


def _candidate_dir(run_dir: Path, outer_index: int, candidate: CandidateSpec) -> Path:
    return (
        Path(run_dir)
        / "inner"
        / f"outer_{outer_index:02d}"
        / f"candidate_{_safe_name(candidate.name)}"
    )


def _required_outer_artifact_paths(
    run_dir: Path, outer_index: int, candidates: Sequence[CandidateSpec]
) -> list[Path]:
    fold_dir = Path(run_dir) / "outer" / f"outer_{outer_index:02d}"
    paths = [fold_dir / name for name in _REQUIRED_OUTER_ARTIFACTS]
    for candidate in candidates:
        candidate_dir = _candidate_dir(run_dir, outer_index, candidate)
        paths.extend(candidate_dir / name for name in _REQUIRED_INNER_ARTIFACTS)
    return paths


def _invalidate_outer_fold(
    state: dict,
    run_dir: Path,
    outer_index: int,
    candidates: Sequence[CandidateSpec],
) -> None:
    """Forget a fold whose artifacts failed validation so it is regenerated."""
    key = f"outer_{outer_index:02d}"
    state["completed_outer"] = [item for item in state.get("completed_outer", []) if item != key]
    state["completed"] = [item for item in state.get("completed", []) if item != key]
    prefixes = (
        f"outer/outer_{outer_index:02d}/",
        f"inner/outer_{outer_index:02d}/",
    )
    artifacts = state.get("artifacts", {})
    for relative in list(artifacts):
        if relative.startswith(prefixes):
            del artifacts[relative]


def _validate_inner_oof_scope(
    frame: pd.DataFrame,
    *,
    nested: NestedData,
    outer: FoldSplit,
    inner_splits: Sequence[FoldSplit],
    candidate: CandidateSpec,
    outer_index: int,
    seed: int,
) -> None:
    validate_prediction_frame(
        frame, canonical=nested.frame, expected_stage="inner_oof"
    )
    if frame["row_id"].duplicated().any():
        raise ValueError("inner OOF artifact contains duplicate row_id values")
    expected_ids = set(outer.train_row_ids)
    if set(frame["row_id"].tolist()) != expected_ids:
        raise ValueError(
            "inner OOF artifact does not cover exactly the outer-training rows"
        )
    if not (frame["outer_fold"] == int(outer_index)).all():
        raise ValueError("inner OOF artifact contains the wrong outer fold")
    if not (frame["candidate"] == candidate.name).all():
        raise ValueError("inner OOF artifact contains the wrong candidate")
    if not (frame["seed"] == int(seed)).all():
        raise ValueError("inner OOF artifact contains the wrong seed")
    if frame["inner_fold"].isna().any():
        raise ValueError("inner OOF artifact is missing inner-fold assignments")
    observed_folds = {int(value) for value in frame["inner_fold"].dropna().unique()}
    if observed_folds != set(range(len(inner_splits))):
        raise ValueError("inner OOF artifact does not contain the expected inner folds")
    for inner_index, split in enumerate(inner_splits):
        expected_fold_ids = {
            outer.train_row_ids[int(position)] for position in split.val_idx
        }
        actual_fold_ids = set(
            frame.loc[frame["inner_fold"] == inner_index, "row_id"].tolist()
        )
        if actual_fold_ids != expected_fold_ids:
            raise ValueError(
                f"inner OOF artifact does not cover inner fold {inner_index} exactly"
            )


def _load_and_validate_inner_oof(
    *,
    nested: NestedData,
    outer: FoldSplit,
    inner_splits: Sequence[FoldSplit],
    candidate: CandidateSpec,
    candidate_dir: Path,
    outer_index: int,
    seed: int,
) -> pd.DataFrame:
    path = Path(candidate_dir) / "inner_oof.parquet"
    if not path.exists():
        raise ArtifactMismatchError(
            f"outer fold {outer_index}: missing inner OOF artifact for "
            f"candidate {candidate.name!r}: {path}"
        )
    try:
        frame = pd.read_parquet(path)
        _validate_inner_oof_scope(
            frame,
            nested=nested,
            outer=outer,
            inner_splits=inner_splits,
            candidate=candidate,
            outer_index=outer_index,
            seed=seed,
        )
    except ArtifactMismatchError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as an actionable integrity error
        raise ArtifactMismatchError(
            f"outer fold {outer_index}: invalid inner OOF artifact for "
            f"candidate {candidate.name!r}: {exc}"
        ) from exc
    return frame


def _validate_outer_metadata(
    fold_dir: Path,
    *,
    candidates: Sequence[CandidateSpec],
    outer_index: int,
) -> tuple[dict, dict]:
    selection = load_json(fold_dir / "selected_candidate.json")
    fixed = load_json(fold_dir / "fixed_epoch.json")
    metrics = load_json(fold_dir / "metrics.json")
    selected_name = str(selection["selected_candidate"])
    if selected_name not in {candidate.name for candidate in candidates}:
        raise ValueError(f"selected candidate {selected_name!r} is not in the candidate set")
    selected_epochs = int(selection["fixed_epochs"])
    if selected_epochs < 1:
        raise ValueError("selected fixed_epochs must be >= 1")
    if str(fixed.get("selected_candidate")) != selected_name:
        raise ValueError("fixed_epoch.json disagrees with selected_candidate.json")
    if int(fixed.get("fixed_epochs", -1)) != selected_epochs:
        raise ValueError("fixed_epoch.json records the wrong epoch count")
    if metrics.get("stage") != "outer_nested":
        raise ValueError("outer metrics artifact has the wrong stage")
    if int(metrics.get("outer_fold", -1)) != int(outer_index):
        raise ValueError("outer metrics artifact has the wrong outer fold")
    if str(metrics.get("candidate")) != selected_name:
        raise ValueError("outer metrics artifact has the wrong candidate")
    if int(metrics.get("fixed_epochs", -1)) != selected_epochs:
        raise ValueError("outer metrics artifact has the wrong epoch count")
    return selection, fixed


def _outer_is_complete(
    state: dict,
    outer_index: int,
    fold_dir: Path,
    run_dir: Path,
    *,
    nested: NestedData,
    outer: FoldSplit,
    inner_splits: Sequence[FoldSplit],
    candidates: Sequence[CandidateSpec],
    seed: int,
) -> bool:
    """Check every artifact a completed outer fold must have produced.

    Reuse is allowed only when all files still exist, still match the hashes
    recorded at completion (when present), and pass schema/identity/coverage and
    cross-artifact consistency checks. Any doubt means the fold is re-run.
    """
    key = f"outer_{outer_index:02d}"
    if key not in state.get("completed_outer", []):
        return False
    required = _required_outer_artifact_paths(run_dir, outer_index, candidates)
    for path in required:
        if not path.exists():
            log.warning("outer fold %d cannot be reused: missing %s", outer_index, path)
            return False
        recorded = state.get("artifacts", {}).get(_relative(run_dir, path))
        if recorded is not None and recorded != sha256_file(path):
            log.warning("outer fold %d cannot be reused: hash mismatch for %s", outer_index, path)
            return False

    try:
        predictions = pd.read_parquet(fold_dir / "predictions.parquet")
        validate_prediction_frame(
            predictions, canonical=nested.frame, expected_stage="outer_prediction"
        )
        if predictions["row_id"].duplicated().any():
            raise ValueError("outer predictions contain duplicate rows")
        if set(predictions["row_id"].tolist()) != set(outer.val_row_ids):
            raise ValueError("outer predictions do not cover the outer validation rows exactly")
        if not (predictions["outer_fold"] == int(outer_index)).all():
            raise ValueError("outer predictions record the wrong outer fold")
        if not (predictions["seed"] == int(seed)).all():
            raise ValueError("outer predictions record the wrong seed")

        threshold = ThresholdArtifact.from_json(load_json(fold_dir / "thresholds.json"))
        if threshold.labels != tuple(LABELS):
            raise ValueError("outer threshold artifact has the wrong label order")
        selection, _ = _validate_outer_metadata(
            fold_dir, candidates=candidates, outer_index=outer_index
        )
        selected_name = str(selection["selected_candidate"])
        selected_dir = _candidate_dir(
            run_dir,
            outer_index,
            next(candidate for candidate in candidates if candidate.name == selected_name),
        )
        selected_inner_hash = sha256_file(selected_dir / "inner_oof.parquet")
        if (
            threshold.source_artifact_hashes.get("inner_oof.parquet")
            != selected_inner_hash
        ):
            raise ValueError(
                "outer threshold provenance does not match the selected inner OOF"
            )

        for candidate in candidates:
            candidate_dir = _candidate_dir(run_dir, outer_index, candidate)
            _load_and_validate_inner_oof(
                nested=nested,
                outer=outer,
                inner_splits=inner_splits,
                candidate=candidate,
                candidate_dir=candidate_dir,
                outer_index=outer_index,
                seed=seed,
            )
            history = load_json(candidate_dir / "training_history.json")
            if not isinstance(history.get("history"), list):
                raise ValueError("training_history.json is malformed")
            if len(history["history"]) != len(inner_splits):
                raise ValueError("training_history.json has the wrong number of inner folds")
            inner_folds = load_json(candidate_dir / "inner_folds.json")
            if int(inner_folds.get("outer_fold", -1)) != int(outer_index):
                raise ValueError("inner_folds.json records the wrong outer fold")
            if str(inner_folds.get("candidate")) != candidate.name:
                raise ValueError("inner_folds.json records the wrong candidate")
            if len(inner_folds.get("folds", [])) != len(inner_splits):
                raise ValueError("inner_folds.json has the wrong number of inner folds")
            inner_threshold = ThresholdArtifact.from_json(
                load_json(candidate_dir / "thresholds.json")
            )
            if inner_threshold.labels != tuple(LABELS):
                raise ValueError("inner threshold artifact has the wrong label order")
            inner_metrics = load_json(candidate_dir / "metrics.json")
            if inner_metrics.get("stage") != "inner_selection":
                raise ValueError("inner metrics artifact has the wrong stage")
            if int(inner_metrics.get("outer_fold", -1)) != int(outer_index):
                raise ValueError("inner metrics artifact has the wrong outer fold")
            if str(inner_metrics.get("candidate")) != candidate.name:
                raise ValueError("inner metrics artifact has the wrong candidate")
    except Exception as exc:  # noqa: BLE001 - invalid artifacts mean re-run
        log.warning("outer fold %d cannot be reused: %s", outer_index, exc)
        return False
    return True


def _mark_outer_complete(
    state: dict,
    run_dir: Path,
    outer_index: int,
    fold_dir: Path,
    predictions_path: Path,
    *,
    prediction_hash: str,
    candidates: Sequence[CandidateSpec],
) -> None:
    key = f"outer_{outer_index:02d}"
    if key not in state["completed_outer"]:
        state["completed_outer"].append(key)
    if key not in state["completed"]:
        state["completed"].append(key)
    state["completed_outer"] = sorted(set(state["completed_outer"]))
    state["completed"] = sorted(set(state["completed"]))
    for path in _required_outer_artifact_paths(run_dir, outer_index, candidates):
        if not path.exists():
            raise ArtifactMismatchError(
                f"outer fold {outer_index} is missing required artifact {path}"
            )
        digest = prediction_hash if Path(path) == Path(predictions_path) else sha256_file(path)
        state["artifacts"][_relative(run_dir, path)] = digest


def _files_under(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return [child for child in sorted(path.rglob("*")) if child.is_file()]
    return []


_ROOT_ARTIFACT_NAMES = (
    "config.json",
    "inference_config.json",
    "cluster_audit.json",
    "dataset_manifest.json",
    "split_manifest.parquet",
    "candidates.json",
    "thresholds.json",
    "nested_metrics.json",
    "per_label_outer.csv",
    "threshold_stability.csv",
    "git_sha.txt",
)


def _collect_attempt_artifacts(
    run_dir: Path,
    *,
    outer_indices: Sequence[int],
    candidates: Sequence[CandidateSpec],
    final_metadata: dict | None = None,
    include_deployment_cv: bool = False,
) -> list[Path]:
    """Enumerate only files this attempt produced or validated for reuse.

    The whitelist is layout-based rather than a recursive directory walk, so
    abandoned files in optional output directories (``strict_metrics``,
    ``deployment_cv``, ``logs``) can never enter the final manifest.
    """
    run_dir = Path(run_dir)
    paths: list[Path] = []
    for name in _ROOT_ARTIFACT_NAMES:
        path = run_dir / name
        if path.exists():
            paths.append(path)
    for outer_index in outer_indices:
        fold_dir = run_dir / "outer" / f"outer_{outer_index:02d}"
        for name in (*_REQUIRED_OUTER_ARTIFACTS, "per_label.csv"):
            path = fold_dir / name
            if path.exists():
                paths.append(path)
        for name in ("model", "model.joblib"):
            paths.extend(_files_under(fold_dir / name))
        for candidate in candidates:
            candidate_dir = _candidate_dir(run_dir, outer_index, candidate)
            for name in _REQUIRED_INNER_ARTIFACTS:
                path = candidate_dir / name
                if path.exists():
                    paths.append(path)
            for subdir in sorted(candidate_dir.glob("inner_*")):
                paths.extend(_files_under(subdir))
            paths.extend(_files_under(candidate_dir / "model"))
    for name in ("outer_predictions.parquet", "inner_oof.parquet"):
        path = run_dir / "oof" / name
        if path.exists():
            paths.append(path)
    if final_metadata is not None:
        meta_path = run_dir / "st1_meta.json"
        if meta_path.exists():
            paths.append(meta_path)
        model_artifact = final_metadata.get("model_artifact")
        if model_artifact:
            paths.extend(_files_under(run_dir / str(model_artifact)))
        for name in ("model", "model.joblib"):
            paths.extend(_files_under(run_dir / name))
    if include_deployment_cv:
        paths.extend(_files_under(run_dir / "deployment_cv"))
    # Preserve order while removing duplicates from overlapping model paths.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = Path(path).resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(Path(path))
    return unique


def _register_all_artifacts(
    state: dict, run_dir: Path, paths: Sequence[Path]
) -> None:
    """Record exactly the current attempt's artifacts, verifying reused ones.

    Existing entries under ``outer/`` and ``inner/`` are verified before being
    retained; this is what keeps a frozen prediction digest frozen. All other
    entries are replaced, which prunes artifacts from earlier attempts.
    """
    existing = state.get("artifacts", {})
    registered: dict[str, str] = {}
    for path in paths:
        relative = _relative(run_dir, path)
        digest = sha256_file(path)
        if relative.startswith(("outer/", "inner/")) and relative in existing:
            if existing[relative] != digest:
                raise ArtifactMismatchError(
                    f"artifact {relative} changed after it was recorded "
                    f"(expected {existing[relative]}, got {digest})"
                )
        registered[relative] = digest
    state["artifacts"] = registered


def record_validation_result(
    run_dir: str | Path,
    *,
    strict_metrics_requested: bool,
    passed: bool,
    error: str | None = None,
    scorer: str | None = None,
    official_parity: str = "UNVERIFIED",
) -> dict:
    """Persist the strict/official validation verdict in the run manifest.

    A failed strict check must never leave a manifest that claims the complete
    validated workflow succeeded. The nested estimate itself remains available
    in ``nested_metrics.json``; only the run status is downgraded.
    """
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = load_json(manifest_path)
    verdict = {
        "strict_metrics_requested": bool(strict_metrics_requested),
        "passed": bool(passed),
        "error": error,
        "scorer": scorer,
        "official_parity": official_parity,
        "checked_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }
    manifest["strict_validation"] = verdict
    if not passed:
        manifest["status"] = "failed_strict_metrics"
        manifest["failure"] = error or "strict metric validation failed"
    else:
        manifest["status"] = "complete"
        manifest.pop("failure", None)
    write_json_atomic(manifest_path, manifest)

    state_path = _state_path(run_dir)
    if state_path.exists():
        state = load_json(state_path)
        state["strict_validation"] = verdict
        if not passed:
            state["last_error"] = error or "strict metric validation failed"
        write_json_atomic(state_path, state)
    return manifest


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("numpy", "pandas", "scikit-learn", "pyarrow", "torch", "transformers"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _build_manifest(
    *,
    run_dir: Path,
    cfg: dict,
    nested: NestedData,
    settings: NestedSettings,
    candidates: Sequence[CandidateSpec],
    config_hash: str,
    split_hash: str,
    source_fingerprint: str,
    data_path: str | None,
    state: dict,
    status: str,
    failure: str | None = None,
) -> dict:
    artifacts = [
        {"path": path, "sha256": digest}
        for path, digest in sorted(state.get("artifacts", {}).items())
        if path not in ("manifest.json", "state.json")
    ]
    return make_manifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        generator_version=GENERATOR_VERSION,
        run_id=run_dir.name,
        created_at_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_sha=git_sha(),
        source_fingerprint=source_fingerprint,
        python_version=platform.python_version(),
        package_versions=_package_versions(),
        config=cfg,
        config_hash=config_hash,
        dataset={
            "path": str(data_path) if data_path else None,
            "sha256": nested.dataset_hash,
            "n_rows": int(len(nested.frame)),
            "n_documents": int(nested.frame["doc_id"].nunique()),
        },
        cluster_audit={
            "passed": bool(nested.audit.passed),
            "n_documents": int(nested.audit.n_documents),
            "n_clusters": int(nested.audit.n_clusters),
            "n_shared_hashes": len(nested.audit.shared_hashes),
            "max_hash_frequency": max(nested.audit.hash_document_frequency.values(), default=0),
            "shared_hashes": [
                {
                    "text_sha1": record.text_sha1,
                    "frequency": int(record.frequency),
                    "document_ids": [str(doc) for doc in record.document_ids],
                }
                for record in nested.audit.shared_hashes
            ],
            "violations": list(nested.audit.violations),
        },
        candidates=[candidate.name for candidate in candidates],
        seeds=list(settings.seeds),
        outer_folds=settings.outer_folds,
        inner_folds=settings.inner_folds,
        split_manifest_sha256=split_hash,
        artifacts=artifacts,
        final_fit_status=state.get("final_fit"),
        status=status,
        failure=failure,
    )


def _split_manifest_frame(
    nested: NestedData,
    outer_splits: Sequence[FoldSplit],
    inner_splits: Sequence[Sequence[FoldSplit]],
    seed: int,
) -> pd.DataFrame:
    rows: list[dict] = []

    def add(
        outer_fold: int, indices: np.ndarray, role: str, inner_fold: int | None
    ) -> None:
        for position in indices:
            row = nested.frame.iloc[int(position)]
            rows.append(
                {
                    "row_id": row["row_id"],
                    "source_index": int(row["source_index"]),
                    "doc_id": row["doc_id"],
                    "para_idx": int(row["para_idx"]),
                    "cluster_id": nested.clusters[row["doc_id"]],
                    "seed": int(seed),
                    "outer_fold": int(outer_fold),
                    "inner_fold": inner_fold,
                    "split_role": role,
                }
            )

    for outer_fold, (outer, inner_list) in enumerate(
        zip(outer_splits, inner_splits, strict=True)
    ):
        add(outer_fold, outer.train_idx, "outer_train", None)
        add(outer_fold, outer.val_idx, "outer_val", None)
        for k, inner in enumerate(inner_list):
            add(outer_fold, outer.train_idx[inner.train_idx], "inner_train", k)
            add(outer_fold, outer.train_idx[inner.val_idx], "inner_val", k)

    frame = pd.DataFrame(
        rows,
        columns=[
            "row_id",
            "source_index",
            "doc_id",
            "para_idx",
            "cluster_id",
            "seed",
            "outer_fold",
            "inner_fold",
            "split_role",
        ],
    )
    frame["inner_fold"] = frame["inner_fold"].astype("Int64")
    duplicated = frame.duplicated(
        subset=["row_id", "seed", "outer_fold", "split_role", "inner_fold"]
    )
    if duplicated.any():
        raise ValueError("split manifest contains duplicate row/role assignments")
    return frame


# ---------------------------------------------------------------------------
# Outer metrics and final fit
# ---------------------------------------------------------------------------


def _outer_gold(nested: NestedData, outer: FoldSplit) -> list[list[str]]:
    return nested.frame.iloc[outer.val_idx]["labels"].tolist()


def _deployment_threshold_artifact(
    nested: NestedData,
    candidate: CandidateSpec,
    settings: NestedSettings,
    trainer: Trainer,
    output_root: Path,
    fixed_epochs: int,
    seed: int,
    *,
    run_id: str,
) -> ThresholdArtifact:
    folds = _validate_deployment_cv_sources(nested)
    deployment = replace(settings, outer_folds=folds)
    # The deployment split must follow the seed the run was launched with, not
    # ``settings.seeds[0]``. Multi-seed runs otherwise calibrate on a different
    # partition than the one they report.
    splits = build_outer_splits(nested, deployment, seed=seed)
    oof = np.zeros((len(nested.frame), len(LABELS)), dtype=float)
    source_hashes: dict[str, str] = {}
    for index, split in enumerate(splits):
        handle = trainer.fit_fixed(
            candidate,
            nested.frame.iloc[split.train_idx],
            fixed_epochs,
            output_root / "deployment_cv" / f"fold_{index:02d}",
        )
        source_hashes[f"deployment_cv/fold_{index:02d}/model"] = sha256_path(handle.path)
        probabilities = _validate_probabilities(
            trainer.predict_proba(handle, nested.frame.iloc[split.val_idx]),
            len(split.val_idx),
            f"deployment fold {index}",
        )
        oof[split.val_idx] = probabilities
    calibration = calibrate_thresholds(
        nested.frame["labels"].tolist(),
        oof,
        grid=settings.calibration_grid,
        fallback_threshold=settings.calibration_fallback_threshold,
        min_positives=settings.calibration_min_positives,
        objective=settings.calibration_objective,
        max_passes=settings.calibration_max_passes,
        calibrated_on="deployment_cv",
    )
    return calibration.to_artifact(
        run_id=run_id,
        candidate=candidate.name,
        source_folds=tuple(range(len(splits))),
        source_artifact_hashes=source_hashes,
    )


MIN_FINAL_CALIBRATION_FOLDS = 2


def _final_calibration_sources(
    threshold_artifacts: Sequence[ThresholdArtifact],
    selected_names: Sequence[str],
    final_name: str,
    run_dir: Path,
) -> tuple[list[ThresholdArtifact], tuple[int, ...], dict[str, str]]:
    """Collect per-fold artifacts that genuinely belong to the deployed candidate.

    Thresholds from different candidates must never be averaged: they were
    selected against different inner OOF partitions and model fits. Fold
    selection is by the recorded ``selected_candidate`` for that outer fold.
    """
    if len(threshold_artifacts) != len(selected_names):
        raise ValueError(
            "final-fit calibration needs one threshold artifact per outer fold "
            f"(got {len(threshold_artifacts)} artifacts for {len(selected_names)} selections)"
        )
    eligible: list[tuple[int, ThresholdArtifact]] = []
    for index, (name, artifact) in enumerate(
        zip(selected_names, threshold_artifacts, strict=True)
    ):
        if name != final_name:
            continue
        if artifact.candidate is not None and artifact.candidate != final_name:
            raise ValueError(
                f"outer fold {index} threshold artifact records candidate "
                f"{artifact.candidate!r} but the deployed candidate is {final_name!r}"
            )
        if artifact.calibrated_on != "inner_oof":
            raise ValueError(
                f"outer fold {index} threshold artifact claims calibration source "
                f"{artifact.calibrated_on!r}; final median_outer calibration requires "
                "inner_oof provenance"
            )
        eligible.append((index, artifact))

    if len(eligible) < MIN_FINAL_CALIBRATION_FOLDS:
        counts = Counter(selected_names)
        raise ValueError(
            f"final-fit calibration for candidate {final_name!r} has "
            f"{len(eligible)} eligible outer fold(s); at least "
            f"{MIN_FINAL_CALIBRATION_FOLDS} are required. Refusing to mix "
            f"thresholds across candidates; selection counts: {dict(counts)}"
        )

    source_folds = tuple(index for index, _ in eligible)
    source_hashes: dict[str, str] = {}
    for index in source_folds:
        path = run_dir / "outer" / f"outer_{index:02d}" / "thresholds.json"
        # Provenance is only useful when every claimed source is present. A
        # missing threshold file is an integrity failure, not an omission.
        if not path.is_file():
            raise FileNotFoundError(
                f"final-fit calibration source for outer fold {index} is missing: {path}"
            )
        source_hashes[_relative(run_dir, path)] = sha256_file(path)
    return [artifact for _, artifact in eligible], source_folds, source_hashes


def _select_final_candidate(selected_names: Sequence[str]) -> str:
    """Deployed candidate: modal fold winner, alphabetical tie-break.

    This is the same deterministic policy used before Phase 1.2. It is kept in a
    helper so tests can pin the tie behaviour independently of trainer details.
    """
    if not selected_names:
        raise ValueError("no outer selection records available for the final fit")
    counts = Counter(selected_names)
    return sorted(counts, key=lambda name: (-counts[name], name))[0]


def _candidate_consistent_epochs(
    selected_names: Sequence[str],
    fixed_epochs: Sequence[int],
    final_name: str,
    *,
    minimum: int = MIN_FINAL_CALIBRATION_FOLDS,
) -> int:
    """Aggregate epoch counts only from folds that selected ``final_name``.

    Policy: median of the eligible per-fold ``fixed_epochs`` values, rounded to
    the nearest integer and clamped to at least 1. A candidate that won fewer
    than ``minimum`` folds is not a valid deployment target, and missing,
    non-integer, boolean or non-positive epochs are hard errors. Folds whose
    winner was another candidate never contribute an epoch count.
    """
    if len(selected_names) != len(fixed_epochs):
        raise ValueError(
            "final-fit epochs need one value per outer fold "
            f"(got {len(fixed_epochs)} epochs for {len(selected_names)} selections)"
        )
    candidate_values = [
        value
        for name, value in zip(selected_names, fixed_epochs, strict=True)
        if name == final_name
    ]
    if len(candidate_values) < minimum:
        counts = Counter(selected_names)
        raise ValueError(
            f"final-fit epochs for candidate {final_name!r} have "
            f"{len(candidate_values)} eligible outer fold(s); at least {minimum} are "
            f"required. Refusing to borrow epochs from other candidates; "
            f"selection counts: {dict(counts)}"
        )
    invalid = [
        value
        for value in candidate_values
        if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1
    ]
    if invalid:
        raise ValueError(
            f"candidate {final_name!r} has invalid fixed_epochs values: {invalid!r}"
        )
    eligible = [int(value) for value in candidate_values]
    return max(1, int(round(statistics.median(eligible))))


def _remove_path(path: str | Path) -> None:
    path = Path(path)
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _publish_staged(
    staged: Sequence[tuple[Path, Path]],
    *,
    remove_conflicts: Sequence[Path] = (),
) -> None:
    """Backup-then-replace a group of staged final-fit paths.

    A group of files cannot be replaced as one atomic operation. Each existing
    target is renamed to a unique backup, staged files are moved into place, and
    backups are deleted only after every move succeeds. Any failure removes the
    files published by this attempt and restores the previous set.
    """
    backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for temp, final in staged:
            if not temp.exists():
                raise FileNotFoundError(f"staged final-fit artifact is missing: {temp}")
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                backup = final.with_name(
                    f".{final.name}.bak-{os.getpid()}-{uuid.uuid4().hex}"
                )
                os.replace(final, backup)
                backups.append((backup, final))
            os.replace(temp, final)
            published.append(final)
        for conflict in remove_conflicts:
            conflict = Path(conflict)
            if conflict.exists():
                backup = conflict.with_name(
                    f".{conflict.name}.bak-{os.getpid()}-{uuid.uuid4().hex}"
                )
                os.replace(conflict, backup)
                backups.append((backup, conflict))
    except BaseException:
        for path in reversed(published):
            _remove_path(path)
        for backup, final in reversed(backups):
            if backup.exists():
                os.replace(backup, final)
        raise
    else:
        for backup, _ in backups:
            _remove_path(backup)


def _invalidate_final_artifacts(run_dir: Path, state: dict) -> None:
    """Remove stale final-fit outputs before a resumed attempt.

    Only final-fit artifacts are touched; outer/inner evaluation artifacts and
    unrelated files are left alone. The state artifact registry is pruned at the
    same time so a later manifest cannot claim the removed files.
    """
    run_dir = Path(run_dir)
    targets = (
        run_dir / "model",
        run_dir / "model.joblib",
        run_dir / "inference_config.json",
        run_dir / "st1_meta.json",
        run_dir / "deployment_cv",
        run_dir / ".final_fit.staging",
    )
    for target in targets:
        _remove_path(target)
    prefixes = (
        "model/",
        "model.joblib",
        "inference_config.json",
        "st1_meta.json",
        "deployment_cv/",
    )
    artifacts = state.get("artifacts", {})
    for relative in list(artifacts):
        if relative.startswith(prefixes):
            del artifacts[relative]


def _validate_deployment_cv_sources(nested: NestedData) -> int:
    """Fail before expensive training when deployment CV cannot be built."""
    n_clusters = len(pd.unique(nested.groups))
    folds = 3 if n_clusters >= 3 else 2
    if folds < 2:
        raise ValueError("deployment calibration needs at least two clusters")
    return folds


def fit_final_model(
    nested: NestedData,
    settings: NestedSettings,
    candidates: Sequence[CandidateSpec],
    threshold_artifacts: Sequence[ThresholdArtifact],
    selected_names: Sequence[str],
    fixed_epochs: Sequence[int],
    trainer: Trainer,
    run_dir: str | Path,
    *,
    seed: int,
) -> dict:
    """Fit the deployment model. Never contributes to the nested estimate.

    All candidate/epoch/calibration eligibility checks run before the expensive
    final fit. The model, thresholds, inference config and metadata are written
    into a private staging directory and published together only after they are
    complete, so a failed final fit cannot leave apparently valid partial output.
    """
    run_dir = Path(run_dir)
    final_name = _select_final_candidate(selected_names)
    candidate = next((item for item in candidates if item.name == final_name), None)
    if candidate is None:
        raise ValueError(f"selected candidate {final_name!r} is not in the candidate set")

    if trainer.is_epoch_based(candidate):
        final_epochs = _candidate_consistent_epochs(
            selected_names, fixed_epochs, candidate.name
        )
    else:
        final_epochs = 1

    # Validate every calibration source and compute median_outer thresholds
    # before training. deployment_cv validates its split prerequisites here too.
    deployment_folds: int | None = None
    artifact: ThresholdArtifact | None = None
    if settings.final_fit_calibration == "deployment_cv":
        deployment_folds = _validate_deployment_cv_sources(nested)
    else:
        # ``median_outer`` may only combine thresholds that were produced for
        # the candidate actually deployed. Different candidates own different
        # inner-OOF partitions, so mixing them would misstate provenance.
        sources, source_folds, source_hashes = _final_calibration_sources(
            threshold_artifacts, selected_names, candidate.name, run_dir
        )
        artifact = median_threshold_artifact(
            sources,
            run_id=run_dir.name,
            source_artifact_hashes=source_hashes,
            candidate=candidate.name,
            source_folds=source_folds,
        )

    staging = run_dir / ".final_fit.staging"
    _remove_path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        # ``config.json`` records the base nested protocol, not the selected
        # candidate. Persist the candidate's resolved config separately so that
        # inference uses the same context mode and max_length the encoder was
        # trained with (e.g. title_neighbours / 384 for E6).
        write_json_atomic(staging / "inference_config.json", candidate.config)
        handle = trainer.fit_fixed(candidate, nested.frame, final_epochs, staging)

        if deployment_folds is not None:
            artifact = _deployment_threshold_artifact(
                nested,
                candidate,
                settings,
                trainer,
                staging,
                final_epochs,
                seed,
                run_id=run_dir.name,
            )
        if artifact is None:  # pragma: no cover - defensive
            raise RuntimeError("final calibration produced no threshold artifact")

        write_threshold_artifact(staging / "thresholds.json", artifact)
        metadata = {
            "schema_version": "st1.nested.final.v1",
            "run_id": run_dir.name,
            "candidate": candidate.name,
            "fixed_epochs": int(final_epochs),
            "epoch_source_folds": [
                index
                for index, name in enumerate(selected_names)
                if name == candidate.name
            ],
            "calibration": settings.final_fit_calibration,
            "calibration_source_folds": [int(index) for index in artifact.source_folds],
            "calibration_source_hashes": dict(artifact.source_artifact_hashes),
            "threshold_calibrated_on": artifact.calibrated_on,
            "model_artifact": handle.path.name,
            "model_artifact_id": sha256_path(handle.path),
            "threshold_artifact_id": sha256_json(artifact.to_json()),
            "inference_config": "inference_config.json",
            "inference_config_id": inference_config_sha256(candidate.config),
            "context_mode": candidate.config.get("context", {}).get("mode", "paragraph"),
            "max_length": resolved_max_length(candidate.config),
            "seed": int(seed),
        }
        write_json_atomic(staging / "st1_meta.json", metadata)

        staged = [
            (handle.path, run_dir / handle.path.name),
            (staging / "inference_config.json", run_dir / "inference_config.json"),
            (staging / "thresholds.json", run_dir / "thresholds.json"),
            (staging / "st1_meta.json", run_dir / "st1_meta.json"),
        ]
        conflicts = [
            run_dir / ("model.joblib" if handle.path.name == "model" else "model")
        ]
        if deployment_folds is not None:
            staged.append((staging / "deployment_cv", run_dir / "deployment_cv"))
        else:
            conflicts.append(run_dir / "deployment_cv")
        _publish_staged(staged, remove_conflicts=conflicts)
    finally:
        _remove_path(staging)

    log.info("final inference model: candidate=%s epochs=%d", candidate.name, final_epochs)
    return metadata


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class NestedRunResult:
    run_dir: Path
    audit: ClusterAuditResult
    settings: NestedSettings
    outer_metrics: dict | None = None
    inner_selection: dict | None = None
    threshold_artifact: ThresholdArtifact | None = None
    outer_predictions_path: Path | None = None
    manifest_path: Path | None = None
    dry_run: bool = False


def _safe_name(name: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in name)


def run_nested_cv(
    df: pd.DataFrame,
    cfg: dict,
    *,
    run_dir: str | Path,
    candidates: Sequence[CandidateSpec],
    resume: bool = False,
    fit_final: bool = False,
    dry_run: bool = False,
    trainer: Trainer | None = None,
    seed_index: int = 0,
    data_path: str | None = None,
    allow_audit_violations: bool = False,
    strict_metrics_pending: bool = False,
) -> NestedRunResult:
    """Execute the leakage-safe nested protocol.

    ``strict_metrics_pending`` leaves the manifest in
    ``pending_strict_metrics`` until the CLI records a strict/official verdict,
    so a later scorer failure cannot leave a misleading complete manifest.
    """
    settings = load_nested_settings(cfg)
    if allow_audit_violations:
        settings = replace(
            settings,
            allow_audit_violations=True,
            require_audit_pass=False,
            audit_strict=False,
        )
    if not 0 <= seed_index < len(settings.seeds):
        raise ValueError(
            f"seed_index={seed_index} is out of range for nested.seeds={settings.seeds}"
        )
    if not candidates:
        raise ValueError("at least one candidate is required")

    seed = settings.seeds[seed_index]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_dir / "config.json", cfg)
    (run_dir / "git_sha.txt").write_text(f"{git_sha()}\n", encoding="utf-8")

    try:
        nested = prepare_nested_data(df, cfg, settings=settings)
    except NestedAuditError as exc:
        write_json_atomic(run_dir / "cluster_audit.json", _audit_to_dict(exc.audit))
        raise

    write_json_atomic(run_dir / "cluster_audit.json", _audit_to_dict(nested.audit, nested.clusters))
    write_json_atomic(
        run_dir / "dataset_manifest.json",
        {
            "sha256": nested.dataset_hash,
            "n_rows": int(len(nested.frame)),
            "n_documents": int(nested.frame["doc_id"].nunique()),
            "n_clusters": int(len(pd.unique(nested.groups))),
            "path": str(data_path) if data_path else None,
        },
    )
    write_json_atomic(
        run_dir / "candidates.json",
        {"candidates": [{"name": candidate.name} for candidate in candidates]},
    )

    outer_splits = build_outer_splits(nested, settings, seed=seed)
    inner_splits = [
        build_inner_splits(nested, outer, settings, outer_index=index, seed=seed)
        for index, outer in enumerate(outer_splits)
    ]
    split_path = run_dir / "split_manifest.parquet"
    split_frame = _split_manifest_frame(nested, outer_splits, inner_splits, seed)
    write_parquet_atomic(split_frame, split_path)
    # Hash the canonical split content, never the parquet container bytes, so a
    # resumed run reproduces the same split hash on every write.
    split_hash = sha256_text(split_frame.to_csv(index=False))
    config_hash = sha256_json(cfg)
    candidates_hash = sha256_json(
        [{"name": candidate.name, "config": candidate.config} for candidate in candidates]
    )
    source_fingerprint = nested_source_fingerprint()

    resumed = _state_path(run_dir).exists()
    state = _load_or_init_state(
        run_dir,
        config_hash=config_hash,
        dataset_hash=nested.dataset_hash,
        split_hash=split_hash,
        candidates_hash=candidates_hash,
        source_fingerprint=source_fingerprint,
        resume=resume,
    )
    # A resumed run must never expose final-fit artifacts from an earlier
    # lifecycle. Remove them before any fold is reused so `fit_final=False`
    # cannot silently keep a stale model/metadata, and a new `fit_final=True`
    # starts from a clean staging state. Fresh run directories are untouched.
    if resumed:
        _invalidate_final_artifacts(run_dir, state)
    state["final_fit"] = {"status": "pending" if fit_final else "not_requested"}
    write_json_atomic(_state_path(run_dir), state)

    if dry_run:
        _register_all_artifacts(
            state,
            run_dir,
            _collect_attempt_artifacts(
                run_dir, outer_indices=(), candidates=candidates
            ),
        )
        write_json_atomic(_state_path(run_dir), state)
        manifest = _build_manifest(
            run_dir=run_dir,
            cfg=cfg,
            nested=nested,
            settings=settings,
            candidates=candidates,
            config_hash=config_hash,
            split_hash=split_hash,
            source_fingerprint=source_fingerprint,
            data_path=data_path,
            state=state,
            status="dry_run",
        )
        manifest_path = run_dir / "manifest.json"
        write_json_atomic(manifest_path, manifest)
        log.info(
            "dry run: %d rows, %d clusters, %d outer x %d inner folds",
            len(nested.frame),
            len(pd.unique(nested.groups)),
            settings.outer_folds,
            settings.inner_folds,
        )
        return NestedRunResult(
            run_dir=run_dir,
            audit=nested.audit,
            settings=settings,
            manifest_path=manifest_path,
            dry_run=True,
        )

    trainer = trainer or DefaultTrainer()
    candidates_by_name = {candidate.name: candidate for candidate in candidates}

    outer_records: list[dict] = []
    outer_predictions: list[pd.DataFrame] = []
    inner_oof_frames: list[pd.DataFrame] = []
    threshold_artifacts: list[ThresholdArtifact] = []
    selected_names: list[str] = []
    fixed_epochs_used: list[int] = []

    try:
        for outer_index, outer in enumerate(outer_splits):
            fold_dir = run_dir / "outer" / f"outer_{outer_index:02d}"
            if resume and _outer_is_complete(
                state,
                outer_index,
                fold_dir,
                run_dir,
                nested=nested,
                outer=outer,
                inner_splits=inner_splits[outer_index],
                candidates=candidates,
                seed=seed,
            ):
                prediction = pd.read_parquet(fold_dir / "predictions.parquet")
                artifact = load_json(fold_dir / "thresholds.json")
                metrics = load_json(fold_dir / "metrics.json")
                selection = load_json(fold_dir / "selected_candidate.json")
                # Reconstruct the aggregate inner OOF from every candidate's
                # persisted per-fold artifact; a reused fold must contribute the
                # same rows as a freshly executed one.
                for candidate in candidates:
                    inner_oof_frames.append(
                        _load_and_validate_inner_oof(
                            nested=nested,
                            outer=outer,
                            inner_splits=inner_splits[outer_index],
                            candidate=candidate,
                            candidate_dir=_candidate_dir(run_dir, outer_index, candidate),
                            outer_index=outer_index,
                            seed=seed,
                        )
                    )
                threshold_artifacts.append(ThresholdArtifact.from_json(artifact))
                outer_predictions.append(prediction)
                outer_records.append(metrics)
                selected_names.append(str(selection["selected_candidate"]))
                fixed_epochs_used.append(int(selection["fixed_epochs"]))
                log.info("outer fold %d: reused completed artifacts", outer_index)
                continue

            if resume and f"outer_{outer_index:02d}" in state.get("completed_outer", []):
                log.warning(
                    "outer fold %d was marked complete but its artifacts failed "
                    "validation; regenerating the fold",
                    outer_index,
                )
            _invalidate_outer_fold(state, run_dir, outer_index, candidates)

            outer_train_df = nested.frame.iloc[outer.train_idx].reset_index(drop=True)
            candidate_results: list[CandidateInnerResult] = []
            for candidate in candidates:
                candidate_dir = _candidate_dir(run_dir, outer_index, candidate)
                result = train_candidate_inner(
                    nested,
                    outer,
                    inner_splits[outer_index],
                    candidate,
                    settings,
                    trainer,
                    candidate_dir,
                )
                inner_frame = _prediction_frame(
                    nested,
                    positions=outer.train_idx,
                    probabilities=result.inner_probabilities,
                    thresholds=result.calibration.thresholds,
                    candidate=candidate.name,
                    outer_fold=outer_index,
                    seed=seed,
                    stage="inner_oof",
                    inner_fold=_inner_fold_assignment(result, inner_splits[outer_index]),
                    threshold_artifact_id=sha256_json(result.calibration.to_artifact().to_json()),
                )
                _validate_inner_oof_scope(
                    inner_frame,
                    nested=nested,
                    outer=outer,
                    inner_splits=inner_splits[outer_index],
                    candidate=candidate,
                    outer_index=outer_index,
                    seed=seed,
                )
                inner_path = candidate_dir / "inner_oof.parquet"
                write_parquet_atomic(inner_frame, inner_path)
                validate_prediction_frame(
                    inner_frame, canonical=nested.frame, expected_stage="inner_oof"
                )
                result.inner_oof_hash = sha256_file(inner_path)
                artifact = result.calibration.to_artifact(
                    run_id=run_dir.name,
                    source_artifact_hashes={"inner_oof.parquet": result.inner_oof_hash},
                )
                write_threshold_artifact(candidate_dir / "thresholds.json", artifact)
                write_json_atomic(
                    candidate_dir / "training_history.json",
                    {"history": list(result.fold_history)},
                )
                write_json_atomic(
                    candidate_dir / "inner_folds.json",
                    {
                        "outer_fold": outer_index,
                        "candidate": candidate.name,
                        "folds": [
                            {
                                "inner_fold": inner_index,
                                "best_epoch": int(result.fold_best_epochs[inner_index]),
                                "train_row_ids": list(split.train_row_ids),
                                "val_row_ids": list(split.val_row_ids),
                            }
                            for inner_index, split in enumerate(inner_splits[outer_index])
                        ],
                    },
                )
                write_json_atomic(
                    candidate_dir / "metrics.json",
                    {
                        "stage": "inner_selection",
                        "outer_fold": outer_index,
                        "candidate": candidate.name,
                        **result.selection_metrics,
                        "calibration_score": float(result.calibration.score),
                    },
                )
                inner_oof_frames.append(inner_frame)
                candidate_results.append(result)

            selected = select_candidate(candidate_results, settings)
            fixed_epochs = choose_fixed_epochs(selected, settings, trainer)
            write_json_atomic(
                fold_dir / "fixed_epoch.json",
                {
                    "selected_candidate": selected.candidate.name,
                    "fixed_epochs": int(fixed_epochs),
                    "fold_best_epochs": list(selected.fold_best_epochs),
                    "aggregation": settings.fixed_epoch_aggregation,
                },
            )
            handle = trainer.fit_fixed(
                candidates_by_name[selected.candidate.name],
                outer_train_df,
                fixed_epochs,
                fold_dir,
            )
            probabilities = _validate_probabilities(
                trainer.predict_proba(handle, nested.frame.iloc[outer.val_idx].reset_index(drop=True)),
                len(outer.val_idx),
                f"outer fold {outer_index}",
            )

            threshold_artifact = selected.calibration.to_artifact(
                run_id=run_dir.name,
                source_artifact_hashes={
                    "inner_oof.parquet": selected.inner_oof_hash or ""
                },
            )
            threshold_id = sha256_json(threshold_artifact.to_json())
            model_id = sha256_path(handle.path)
            prediction_frame = _prediction_frame(
                nested,
                positions=outer.val_idx,
                probabilities=probabilities,
                thresholds=selected.calibration.thresholds,
                candidate=selected.candidate.name,
                outer_fold=outer_index,
                seed=seed,
                stage="outer_prediction",
                threshold_artifact_id=threshold_id,
                model_artifact_id=model_id,
            )
            write_threshold_artifact(fold_dir / "thresholds.json", threshold_artifact)
            prediction_path = fold_dir / "predictions.parquet"
            write_parquet_atomic(prediction_frame, prediction_path)
            # Freeze the exact bytes before any outer gold is read. This digest is
            # persisted on completion and never replaced with a later hash.
            frozen_prediction_hash = sha256_file(prediction_path)

            validate_prediction_frame(
                prediction_frame, canonical=nested.frame, expected_stage="outer_prediction"
            )
            gold = _outer_gold(nested, outer)
            predicted = prediction_frame["predicted_labels"].tolist()
            report = evaluate_predictions(gold, predicted)
            bootstrap = bootstrap_metric_ci(
                gold,
                predicted,
                groups=nested.groups[outer.val_idx],
                n_resamples=settings.bootstrap_n_resamples,
                confidence=settings.bootstrap_confidence,
                seed=settings.bootstrap_seed,
            )
            metrics = {
                "stage": "outer_nested",
                "outer_fold": outer_index,
                "candidate": selected.candidate.name,
                "fixed_epochs": int(fixed_epochs),
                **report.to_dict(),
                "bootstrap": bootstrap,
            }
            write_json_atomic(fold_dir / "metrics.json", metrics)
            report.per_label.to_csv(fold_dir / "per_label.csv", index=False)
            write_json_atomic(
                fold_dir / "selected_candidate.json",
                {
                    "selected_candidate": selected.candidate.name,
                    "fixed_epochs": int(fixed_epochs),
                    "fold_best_epochs": list(selected.fold_best_epochs),
                    "candidates": [
                        {"name": result.candidate.name, **result.selection_metrics}
                        for result in candidate_results
                    ],
                },
            )

            current_prediction_hash = sha256_file(prediction_path)
            if current_prediction_hash != frozen_prediction_hash:
                raise ArtifactMismatchError(
                    f"outer fold {outer_index}: predictions changed after the "
                    "frozen hash was captured"
                )

            _mark_outer_complete(
                state,
                run_dir,
                outer_index,
                fold_dir,
                prediction_path,
                prediction_hash=frozen_prediction_hash,
                candidates=candidates,
            )
            write_json_atomic(_state_path(run_dir), state)

            outer_predictions.append(prediction_frame)
            threshold_artifacts.append(threshold_artifact)
            outer_records.append(metrics)
            selected_names.append(selected.candidate.name)
            fixed_epochs_used.append(int(fixed_epochs))
    except Exception as exc:  # noqa: BLE001 - persist failure then re-raise
        state["last_error"] = f"{type(exc).__name__}: {exc}"
        write_json_atomic(_state_path(run_dir), state)
        try:
            failure_manifest = _build_manifest(
                run_dir=run_dir,
                cfg=cfg,
                nested=nested,
                settings=settings,
                candidates=candidates,
                config_hash=config_hash,
                split_hash=split_hash,
                source_fingerprint=source_fingerprint,
                data_path=data_path,
                state=state,
                status="failed",
                failure=state["last_error"],
            )
            write_json_atomic(run_dir / "manifest.json", failure_manifest)
        except Exception:  # noqa: BLE001 - never mask the original failure
            log.exception("could not write the failure manifest")
        raise

    aggregate = pd.concat(outer_predictions, ignore_index=True)
    validate_prediction_frame(
        aggregate, canonical=nested.frame, expected_stage="outer_prediction"
    )
    if aggregate["row_id"].duplicated().any():
        raise RuntimeError("aggregate outer predictions contain duplicate rows")
    expected_ids = set(nested.frame["row_id"])
    missing_ids = expected_ids - set(aggregate["row_id"])
    if missing_ids or len(aggregate) != len(nested.frame):
        raise RuntimeError(
            "aggregate outer predictions do not cover the canonical dataset exactly "
            f"(missing {len(missing_ids)} row(s), got {len(aggregate)} of {len(nested.frame)})"
        )

    gold_by_id = dict(
        zip(nested.frame["row_id"].tolist(), nested.frame["labels"].tolist(), strict=True)
    )
    cluster_by_id = dict(
        zip(nested.frame["row_id"].tolist(), nested.groups.tolist(), strict=True)
    )
    aggregate_gold = [gold_by_id[row_id] for row_id in aggregate["row_id"]]
    aggregate_groups = [cluster_by_id[row_id] for row_id in aggregate["row_id"]]
    aggregate_report = evaluate_predictions(
        aggregate_gold, aggregate["predicted_labels"].tolist()
    )
    aggregate_bootstrap = bootstrap_metric_ci(
        aggregate_gold,
        aggregate["predicted_labels"].tolist(),
        groups=aggregate_groups,
        n_resamples=settings.bootstrap_n_resamples,
        confidence=settings.bootstrap_confidence,
        seed=settings.bootstrap_seed,
    )

    oof_dir = run_dir / "oof"
    write_parquet_atomic(aggregate, oof_dir / "outer_predictions.parquet")
    if not inner_oof_frames:
        raise RuntimeError(
            "no inner OOF frames were assembled; refusing to write an incomplete aggregate"
        )
    inner_oof = pd.concat(inner_oof_frames, ignore_index=True)
    expected_inner_rows = 0
    for outer_index, outer in enumerate(outer_splits):
        expected_ids = set(outer.train_row_ids)
        for candidate in candidates:
            subset = inner_oof.loc[
                (inner_oof["outer_fold"] == outer_index)
                & (inner_oof["candidate"] == candidate.name)
            ]
            if subset["row_id"].duplicated().any():
                raise RuntimeError(
                    f"inner OOF aggregate has duplicate rows for outer fold "
                    f"{outer_index} candidate {candidate.name!r}"
                )
            if set(subset["row_id"].tolist()) != expected_ids:
                raise RuntimeError(
                    f"inner OOF aggregate does not cover outer fold {outer_index} "
                    f"candidate {candidate.name!r} exactly"
                )
            expected_inner_rows += len(expected_ids)
    if len(inner_oof) != expected_inner_rows:
        raise RuntimeError(
            "inner OOF aggregate contains unexpected rows "
            f"(expected {expected_inner_rows}, got {len(inner_oof)})"
        )
    write_parquet_atomic(inner_oof, oof_dir / "inner_oof.parquet")

    top_threshold = median_threshold_artifact(
        threshold_artifacts,
        run_id=run_dir.name,
        source_artifact_hashes={
            f"outer_{index:02d}/thresholds.json": sha256_file(
                run_dir / "outer" / f"outer_{index:02d}" / "thresholds.json"
            )
            for index in range(len(threshold_artifacts))
        },
    )
    write_threshold_artifact(run_dir / "thresholds.json", top_threshold)
    aggregate_report.per_label.to_csv(run_dir / "per_label_outer.csv", index=False)
    stability = threshold_stability_table(threshold_artifacts)
    stability.to_csv(run_dir / "threshold_stability.csv", index=False)

    nested_metrics = {
        "stage": "outer_nested",
        "n_examples": aggregate_report.n_examples,
        "micro_f1": aggregate_report.micro_f1,
        "macro_f1": aggregate_report.macro_f1,
        "macro_f1_defined": aggregate_report.macro_f1_defined,
        "support": aggregate_report.support,
        "bootstrap": aggregate_bootstrap,
        "per_fold": outer_records,
        "threshold_stability": stability.to_dict(orient="records"),
        "audit": {
            "passed": bool(nested.audit.passed),
            "n_documents": int(nested.audit.n_documents),
            "n_clusters": int(nested.audit.n_clusters),
            "n_shared_hashes": len(nested.audit.shared_hashes),
            "max_hash_frequency": max(
                nested.audit.hash_document_frequency.values(), default=0
            ),
            "shared_hashes": [
                {
                    "text_sha1": record.text_sha1,
                    "frequency": int(record.frequency),
                    "document_ids": [str(doc) for doc in record.document_ids],
                }
                for record in nested.audit.shared_hashes
            ],
            "violations": list(nested.audit.violations),
        },
        "calibration_objective": settings.calibration_objective,
        "calibration_objective_scope": "local_selection_metric",
        "candidate_selection_metric": settings.candidate_selection_metric,
        "official_leaderboard_objective": "UNVERIFIED",
        "selected_candidates": selected_names,
        "fixed_epochs": fixed_epochs_used,
    }
    write_json_atomic(run_dir / "nested_metrics.json", nested_metrics)

    state["artifacts"][_relative(run_dir, run_dir / "thresholds.json")] = sha256_file(
        run_dir / "thresholds.json"
    )
    state["artifacts"][_relative(run_dir, oof_dir / "outer_predictions.parquet")] = sha256_file(
        oof_dir / "outer_predictions.parquet"
    )
    state["artifacts"][_relative(run_dir, run_dir / "nested_metrics.json")] = sha256_file(
        run_dir / "nested_metrics.json"
    )
    write_json_atomic(_state_path(run_dir), state)

    inner_selection = {
        "outer": [
            {
                "outer_fold": index,
                "selected_candidate": name,
                "fixed_epochs": int(epochs),
            }
            for index, (name, epochs) in enumerate(
                zip(selected_names, fixed_epochs_used, strict=True)
            )
        ]
    }

    final_metadata = None
    if fit_final:
        try:
            final_metadata = fit_final_model(
                nested,
                settings,
                candidates,
                threshold_artifacts,
                selected_names,
                fixed_epochs_used,
                trainer,
                run_dir,
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001 - persist then re-raise
            state["last_error"] = f"{type(exc).__name__}: {exc}"
            state["final_fit"] = {
                "status": "failed",
                "error": state["last_error"],
            }
            write_json_atomic(_state_path(run_dir), state)
            try:
                failure_manifest = _build_manifest(
                    run_dir=run_dir,
                    cfg=cfg,
                    nested=nested,
                    settings=settings,
                    candidates=candidates,
                    config_hash=config_hash,
                    split_hash=split_hash,
                    source_fingerprint=source_fingerprint,
                    data_path=data_path,
                    state=state,
                    status="failed",
                    failure=state["last_error"],
                )
                write_json_atomic(run_dir / "manifest.json", failure_manifest)
            except Exception:  # noqa: BLE001 - never mask the original failure
                log.exception("could not write the final-fit failure manifest")
            raise
        state["final_fit"] = {
            "status": "complete",
            "candidate": final_metadata["candidate"],
            "model_artifact": final_metadata["model_artifact"],
            "inference_config_id": final_metadata["inference_config_id"],
        }
        write_json_atomic(_state_path(run_dir), state)

    include_deployment_cv = (
        final_metadata is not None
        and settings.final_fit_calibration == "deployment_cv"
    )
    state["last_error"] = None
    _register_all_artifacts(
        state,
        run_dir,
        _collect_attempt_artifacts(
            run_dir,
            outer_indices=range(len(outer_splits)),
            candidates=candidates,
            final_metadata=final_metadata,
            include_deployment_cv=include_deployment_cv,
        ),
    )
    write_json_atomic(_state_path(run_dir), state)

    status = "pending_strict_metrics" if strict_metrics_pending else "complete"
    manifest = _build_manifest(
        run_dir=run_dir,
        cfg=cfg,
        nested=nested,
        settings=settings,
        candidates=candidates,
        config_hash=config_hash,
        split_hash=split_hash,
        source_fingerprint=source_fingerprint,
        data_path=data_path,
        state=state,
        status=status,
    )
    if final_metadata is not None:
        manifest["final_fit"] = final_metadata
    manifest_path = run_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest)

    log.info(
        "nested outer estimate: micro-F1=%.4f macro-F1=%.4f (%d examples)",
        aggregate_report.micro_f1,
        aggregate_report.macro_f1,
        aggregate_report.n_examples,
    )
    return NestedRunResult(
        run_dir=run_dir,
        audit=nested.audit,
        settings=settings,
        outer_metrics=nested_metrics,
        inner_selection=inner_selection,
        threshold_artifact=top_threshold,
        outer_predictions_path=oof_dir / "outer_predictions.parquet",
        manifest_path=manifest_path,
        dry_run=False,
    )


def _inner_fold_assignment(
    result: CandidateInnerResult, inner_splits: Sequence[FoldSplit]
) -> np.ndarray:
    assignment = np.full(len(result.inner_probabilities), -1, dtype=np.int64)
    for fold_index, split in enumerate(inner_splits):
        assignment[split.val_idx] = fold_index
    if (assignment < 0).any():  # pragma: no cover - defensive
        raise RuntimeError("inner fold assignment is incomplete")
    return assignment
