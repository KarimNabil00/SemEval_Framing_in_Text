"""Inner-fold-only ensemble selection, weighting and threshold calibration.

The public selection entry point :func:`select_ensemble_decision` accepts only
inner-OOF probabilities and inner gold labels. It has no outer-validation
arguments by construction, and every returned artifact records that thresholds
were calibrated on ``inner_oof``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

from st1.constants import LABELS
from st1.ensemble.alignment import validate_label_order, validate_probability_matrix
from st1.ensemble.voting import simplex_weight_grid, soft_vote, validate_weights
from st1.eval.calibration import ThresholdArtifact, calibrate_thresholds
from st1.eval.metrics import (
    labels_from_probabilities,
    micro_macro,
    per_label_table,
)
from st1.eval.reporting import evaluate_predictions
from st1.train.artifacts import sha256_json


class EnsembleSelectionError(ValueError):
    """Raised when ensemble settings or inner predictions cannot be used."""


class InsufficientModelsError(EnsembleSelectionError):
    """Raised when fewer valid models exist than the configured minimum."""


_SELECTION_METRICS = ("micro_f1", "macro_f1")
_TIEBREAK_VALUES = {"micro_f1", "macro_f1", "fewer_models", "id"}


@dataclass(frozen=True)
class EnsembleSettings:
    selection_metric: str = "micro_f1"
    tiebreak: tuple[str, ...] = ("macro_f1", "fewer_models", "id")
    min_models: int = 2
    max_models: int = 3
    include_all_pairs: bool = True
    include_all_triples: bool = True
    allow_larger_subsets: bool = False
    max_subset_size: int = 3
    max_combinations: int = 128
    weight_search_enabled: bool = True
    weight_step: float = 0.25
    max_weight_candidates: int = 64
    normalize_weights: bool = True
    min_weight: float = 0.0
    max_weight: float = 1.0
    sum_tolerance: float = 1e-6
    threshold_grid: tuple[float, ...] = (
        0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
    )
    threshold_min_positives: int = 10
    threshold_fallback: float = 0.5
    threshold_objective: str = "micro_f1"
    threshold_passes: int = 2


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
) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a real number")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{path} must be finite")
    if low is not None and number < low:
        raise ValueError(f"{path} must be >= {low}")
    if high is not None and number > high:
        raise ValueError(f"{path} must be <= {high}")
    return number


def _validate_grid(value: Any, path: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{path} must be a non-empty list of thresholds")
    grid = tuple(float(item) for item in value)
    for threshold in grid:
        if not np.isfinite(threshold) or not 0.0 < threshold <= 1.0:
            raise ValueError(f"{path} values must satisfy 0 < threshold <= 1")
    return grid


def load_ensemble_settings(cfg: Mapping[str, Any]) -> EnsembleSettings:
    """Read and validate the ``ensemble`` configuration block."""
    raw = cfg.get("ensemble") or {}
    if not isinstance(raw, Mapping):
        raise ValueError("ensemble must be a mapping")
    weight_raw = raw.get("weight_search") or {}
    if not isinstance(weight_raw, Mapping):
        raise ValueError("ensemble.weight_search must be a mapping")
    threshold_raw = raw.get("thresholds") or {}
    if not isinstance(threshold_raw, Mapping):
        raise ValueError("ensemble.thresholds must be a mapping")

    selection_metric = str(raw.get("selection_metric", "micro_f1"))
    if selection_metric not in _SELECTION_METRICS:
        raise ValueError(
            f"ensemble.selection_metric must be one of {_SELECTION_METRICS}"
        )
    tiebreak_raw = raw.get("tiebreak", ["macro_f1", "fewer_models", "id"])
    if not isinstance(tiebreak_raw, (list, tuple)) or not tiebreak_raw:
        raise ValueError("ensemble.tiebreak must be a non-empty list")
    for item in tiebreak_raw:
        if item not in _TIEBREAK_VALUES:
            raise ValueError(
                f"ensemble.tiebreak values must be among {sorted(_TIEBREAK_VALUES)}"
            )
    tiebreak = tuple(str(item) for item in tiebreak_raw)
    if "id" not in tiebreak:
        tiebreak = (*tiebreak, "id")

    min_models = _require_int(raw.get("min_models"), "ensemble.min_models", 2, minimum=2)
    max_models = _require_int(raw.get("max_models"), "ensemble.max_models", 3, minimum=2)
    if max_models < min_models:
        raise ValueError("ensemble.max_models must be >= ensemble.min_models")
    include_pairs = _require_bool(
        raw.get("include_all_pairs"), "ensemble.include_all_pairs", True
    )
    include_triples = _require_bool(
        raw.get("include_all_triples"), "ensemble.include_all_triples", True
    )
    allow_larger = _require_bool(
        raw.get("allow_larger_subsets"), "ensemble.allow_larger_subsets", False
    )
    max_subset_size = _require_int(
        raw.get("max_subset_size"), "ensemble.max_subset_size", max_models, minimum=2
    )
    if allow_larger and max_subset_size < max_models:
        raise ValueError(
            "ensemble.max_subset_size must be >= ensemble.max_models when "
            "allow_larger_subsets is true"
        )
    max_combinations = _require_int(
        raw.get("max_combinations"), "ensemble.max_combinations", 128, minimum=1
    )

    grid_raw = threshold_raw.get("grid")
    if grid_raw is None:
        grid_raw = (cfg.get("thresholds") or {}).get("grid")
    if grid_raw is None:
        from st1.train.nested import load_nested_settings

        grid_raw = load_nested_settings(dict(cfg)).calibration_grid
    grid = _validate_grid(grid_raw, "ensemble.thresholds.grid")

    objective = str(threshold_raw.get("objective", "micro_f1"))
    if objective not in ("micro_f1", "macro_f1", "blend"):
        raise ValueError("ensemble.thresholds.objective must be micro_f1, macro_f1 or blend")

    return EnsembleSettings(
        selection_metric=selection_metric,
        tiebreak=tiebreak,
        min_models=min_models,
        max_models=max_models,
        include_all_pairs=include_pairs,
        include_all_triples=include_triples,
        allow_larger_subsets=allow_larger,
        max_subset_size=max_subset_size,
        max_combinations=max_combinations,
        weight_search_enabled=_require_bool(
            weight_raw.get("enabled"), "ensemble.weight_search.enabled", True
        ),
        weight_step=_require_float(
            weight_raw.get("step"), "ensemble.weight_search.step", 0.25, low=0.0, high=1.0
        ),
        max_weight_candidates=_require_int(
            weight_raw.get("max_candidates_per_subset"),
            "ensemble.weight_search.max_candidates_per_subset",
            64,
            minimum=1,
        ),
        normalize_weights=_require_bool(
            weight_raw.get("normalize"), "ensemble.weight_search.normalize", True
        ),
        min_weight=_require_float(
            weight_raw.get("min_weight"),
            "ensemble.weight_search.min_weight",
            0.0,
            low=0.0,
        ),
        max_weight=_require_float(
            weight_raw.get("max_weight"),
            "ensemble.weight_search.max_weight",
            1.0,
            low=0.0,
            high=1.0,
        ),
        sum_tolerance=_require_float(
            weight_raw.get("sum_tolerance"),
            "ensemble.weight_search.sum_tolerance",
            1e-6,
            low=0.0,
        ),
        threshold_grid=grid,
        threshold_min_positives=_require_int(
            threshold_raw.get("min_positives"),
            "ensemble.thresholds.min_positives",
            10,
            minimum=0,
        ),
        threshold_fallback=_require_float(
            threshold_raw.get("fallback_threshold"),
            "ensemble.thresholds.fallback_threshold",
            0.5,
            low=0.0,
            high=1.0,
        ),
        threshold_objective=objective,
        threshold_passes=_require_int(
            threshold_raw.get("passes"),
            "ensemble.thresholds.passes",
            2,
            minimum=1,
        ),
    )


def valid_model_subsets(
    model_ids: Sequence[str],
    settings: EnsembleSettings,
) -> list[tuple[str, ...]]:
    """Enumerate every valid pair/triple and configured larger combinations."""
    models = sorted({str(model_id) for model_id in model_ids})
    if len(models) != len(list(model_ids)):
        raise EnsembleSelectionError("model ids must be unique")
    n_models = len(models)
    if n_models < settings.min_models:
        raise InsufficientModelsError(
            f"need at least {settings.min_models} valid models for ensemble selection, "
            f"got {n_models}"
        )
    if settings.include_all_pairs and n_models >= 2 and settings.min_models > 2:
        raise EnsembleSelectionError(
            "ensemble.min_models > 2 excludes all valid pairs; set include_all_pairs=false "
            "explicitly if pairs are intentionally excluded"
        )
    if (
        settings.include_all_triples
        and n_models >= 3
        and (settings.min_models > 3 or (not settings.allow_larger_subsets and settings.max_models < 3))
    ):
        raise EnsembleSelectionError(
            "configured subset range excludes valid triples; adjust min_models/max_models "
            "or include_all_triples"
        )

    if settings.allow_larger_subsets:
        upper = min(n_models, max(settings.max_models, settings.max_subset_size))
    else:
        upper = min(n_models, settings.max_models)
    if upper < settings.min_models:
        raise InsufficientModelsError(
            f"only {n_models} valid models, need at least {settings.min_models}"
        )

    sizes = list(range(settings.min_models, upper + 1))
    if settings.include_all_pairs and n_models >= 2 and 2 not in sizes:
        raise EnsembleSelectionError("valid pairs were unintentionally excluded")
    if settings.include_all_triples and n_models >= 3 and 3 not in sizes:
        raise EnsembleSelectionError("valid triples were unintentionally excluded")

    subsets: list[tuple[str, ...]] = []
    for size in sizes:
        subsets.extend(combinations(models, size))
    if len(subsets) > settings.max_combinations:
        raise EnsembleSelectionError(
            f"subset enumeration produced {len(subsets)} combinations, exceeding "
            f"ensemble.max_combinations={settings.max_combinations}; reduce max_subset_size "
            "or raise the explicit limit"
        )
    return subsets


def _selection_key(combo: dict, settings: EnsembleSettings) -> tuple:
    def value(name: str):
        if name == settings.selection_metric:
            return -float(combo["metrics"][name])
        if name in _SELECTION_METRICS:
            return -float(combo["metrics"].get(name, 0.0))
        if name == "fewer_models":
            return len(combo["models"])
        if name == "id":
            return "+".join(combo["models"])
        raise ValueError(f"unknown tiebreak key: {name}")

    order = [settings.selection_metric]
    order.extend(item for item in settings.tiebreak if item != settings.selection_metric)
    return tuple(value(name) for name in order)


def _validate_inner_inputs(
    inner_gold: Sequence[Sequence[str]],
    inner_probs_by_model: Mapping[str, np.ndarray],
    *,
    labels: Sequence[str],
) -> tuple[list[list[str]], dict[str, np.ndarray], int]:
    canonical = validate_label_order(labels)
    if not isinstance(inner_probs_by_model, Mapping) or not inner_probs_by_model:
        raise EnsembleSelectionError("inner_probs_by_model must be a non-empty mapping")
    gold = [list(row) for row in inner_gold]
    if not gold:
        raise EnsembleSelectionError("inner_gold must contain at least one row")
    allowed = set(canonical)
    for row in gold:
        unknown = [label for label in row if label not in allowed]
        if unknown:
            raise EnsembleSelectionError(f"inner_gold contains unknown label(s): {unknown}")
    n_rows = len(gold)
    matrices: dict[str, np.ndarray] = {}
    for model_id, values in inner_probs_by_model.items():
        matrices[str(model_id)] = validate_probability_matrix(
            values,
            n_labels=len(canonical),
            n_rows=n_rows,
            context=f"inner probabilities for model {model_id!r}",
        )
    return gold, matrices, n_rows


def select_ensemble_decision(
    inner_gold: Sequence[Sequence[str]],
    inner_probs_by_model: Mapping[str, np.ndarray],
    *,
    settings: EnsembleSettings,
    labels: Sequence[str] = LABELS,
) -> dict:
    """Select subset, weights and per-label thresholds from inner data only."""
    canonical = validate_label_order(labels)
    gold, matrices, _ = _validate_inner_inputs(
        inner_gold, inner_probs_by_model, labels=canonical
    )
    subsets = valid_model_subsets(list(matrices), settings)
    combinations_diagnostics: list[dict] = []

    for subset in subsets:
        subset_probs = {model: matrices[model] for model in subset}
        if settings.weight_search_enabled:
            weight_candidates = simplex_weight_grid(
                subset,
                step=settings.weight_step,
                min_weight=settings.min_weight,
                max_weight=settings.max_weight,
                normalize=settings.normalize_weights,
                max_candidates=settings.max_weight_candidates,
            )
        else:
            weight_candidates = [
                validate_weights(
                    None,
                    subset,
                    normalize=settings.normalize_weights,
                    min_weight=settings.min_weight,
                    max_weight=settings.max_weight,
                )
            ]
        if not weight_candidates:
            raise EnsembleSelectionError(
                f"no feasible weight vectors for subset {subset} under configured constraints"
            )

        best_weights: dict[str, float] | None = None
        best_search_score = -float("inf")
        for weights in weight_candidates:
            ensemble_probs = soft_vote(
                subset_probs,
                weights,
                labels=canonical,
                normalize=settings.normalize_weights,
                min_weight=settings.min_weight,
                max_weight=settings.max_weight,
                sum_tolerance=settings.sum_tolerance,
            )
            predicted = labels_from_probabilities(
                ensemble_probs, settings.threshold_fallback
            )
            scores = micro_macro(gold, predicted)
            metric = float(scores[settings.selection_metric])
            tuple_key = tuple(round(weights[model], 12) for model in subset)
            if metric > best_search_score + 1e-12 or (
                abs(metric - best_search_score) <= 1e-12
                and best_weights is not None
                and tuple_key
                < tuple(round(best_weights[model], 12) for model in subset)
            ):
                best_search_score = metric
                best_weights = weights
        if best_weights is None:  # pragma: no cover - defensive
            raise EnsembleSelectionError(f"weight search failed for subset {subset}")

        ensemble_probs = soft_vote(
            subset_probs,
            best_weights,
            labels=canonical,
            normalize=settings.normalize_weights,
            min_weight=settings.min_weight,
            max_weight=settings.max_weight,
            sum_tolerance=settings.sum_tolerance,
        )
        calibration = calibrate_thresholds(
            gold,
            ensemble_probs,
            grid=settings.threshold_grid,
            fallback_threshold=settings.threshold_fallback,
            min_positives=settings.threshold_min_positives,
            objective=settings.threshold_objective,
            max_passes=settings.threshold_passes,
            labels=canonical,
            calibrated_on="inner_oof",
        )
        predicted = labels_from_probabilities(ensemble_probs, calibration.thresholds)
        report = evaluate_predictions(gold, predicted)
        artifact = calibration.to_artifact(candidate="ensemble")
        combinations_diagnostics.append(
            {
                "models": list(subset),
                "weights": {model: float(best_weights[model]) for model in subset},
                "thresholds": [float(value) for value in calibration.thresholds],
                "threshold_artifact": artifact.to_json(),
                "weight_search_score": float(best_search_score),
                "metrics": {
                    "micro_f1": float(report.micro_f1),
                    "macro_f1": float(report.macro_f1),
                    "macro_f1_defined": float(report.macro_f1_defined),
                    "n_examples": int(report.n_examples),
                },
                "calibration_score": float(calibration.score),
                "threshold_status": dict(calibration.status),
            }
        )

    selected = sorted(
        combinations_diagnostics, key=lambda combo: _selection_key(combo, settings)
    )[0]
    payload = {
        "schema_version": "st1.ensemble.decision.v1",
        "labels": list(canonical),
        "models": list(selected["models"]),
        "weights": dict(selected["weights"]),
        "thresholds": [float(value) for value in selected["thresholds"]],
        "threshold_artifact": dict(selected["threshold_artifact"]),
        "selection_metric": settings.selection_metric,
        "tiebreak": list(settings.tiebreak),
        "normalize_weights": settings.normalize_weights,
        "weight_constraints": {
            "min_weight": float(settings.min_weight),
            "max_weight": float(settings.max_weight),
            "sum_tolerance": float(settings.sum_tolerance),
        },
        "inner_metrics": dict(selected["metrics"]),
        "weight_search_score": float(selected["weight_search_score"]),
        "calibration_score": float(selected["calibration_score"]),
        "threshold_status": dict(selected["threshold_status"]),
        "combination_count": len(combinations_diagnostics),
        "combinations": combinations_diagnostics,
        "calibrated_on": "inner_oof",
        "official_leaderboard_objective": "UNVERIFIED",
    }
    return payload


def compute_decision_hash(payload: Mapping[str, Any]) -> str:
    return sha256_json({key: value for key, value in payload.items() if key != "decision_hash"})


def freeze_decision(
    decision: Mapping[str, Any],
    *,
    outer_fold: int,
    inner_fingerprint: str,
    config_fingerprint: str,
) -> dict:
    """Attach provenance and a self-verifying digest before outer evaluation."""
    payload = dict(decision)
    payload.pop("decision_hash", None)
    payload.update(
        {
            "outer_fold": int(outer_fold),
            "inner_fingerprint": str(inner_fingerprint),
            "config_fingerprint": str(config_fingerprint),
            "frozen": True,
        }
    )
    payload["decision_hash"] = compute_decision_hash(payload)
    return payload


def verify_frozen_decision(payload: Mapping[str, Any]) -> None:
    if not isinstance(payload, Mapping):
        raise EnsembleSelectionError("frozen decision must be a mapping")
    if payload.get("frozen") is not True:
        raise EnsembleSelectionError("decision is not marked frozen")
    expected = payload.get("decision_hash")
    actual = compute_decision_hash(payload)
    if expected != actual:
        raise EnsembleSelectionError(
            f"frozen decision hash mismatch: expected {expected}, got {actual}"
        )
    validate_label_order(payload.get("labels", ()))
    models = [str(model) for model in payload.get("models", [])]
    if len(models) < 2 or len(set(models)) != len(models):
        raise EnsembleSelectionError("frozen decision models must be unique with size >= 2")
    weights = payload.get("weights")
    if not isinstance(weights, Mapping):
        raise EnsembleSelectionError("frozen decision weights must be a mapping")
    normalize = bool(payload.get("normalize_weights", True))
    constraints = payload.get("weight_constraints") or {}
    if not isinstance(constraints, Mapping):
        raise EnsembleSelectionError("frozen decision weight_constraints must be a mapping")
    validate_weights(
        weights,
        models,
        normalize=normalize,
        min_weight=float(constraints.get("min_weight", 0.0)),
        max_weight=float(constraints.get("max_weight", 1.0)),
        sum_tolerance=float(constraints.get("sum_tolerance", 1e-6)),
        require_sum_one=not normalize,
    )
    thresholds = payload.get("thresholds")
    if not isinstance(thresholds, (list, tuple)) or len(thresholds) != len(LABELS):
        raise EnsembleSelectionError("frozen decision thresholds are malformed")
    artifact = ThresholdArtifact.from_json(payload.get("threshold_artifact", {}))
    if tuple(artifact.thresholds) != tuple(float(value) for value in thresholds):
        raise EnsembleSelectionError("frozen thresholds disagree with threshold artifact")
    if artifact.calibrated_on != "inner_oof":
        raise EnsembleSelectionError("ensemble thresholds must be calibrated on inner_oof")


def evaluate_frozen_ensemble(
    frozen_decision: Mapping[str, Any],
    outer_probs_by_model: Mapping[str, np.ndarray],
    *,
    labels: Sequence[str] = LABELS,
) -> tuple[np.ndarray, list[list[str]]]:
    """Apply a frozen decision to aligned outer probabilities (no labels used)."""
    verify_frozen_decision(frozen_decision)
    canonical = validate_label_order(labels)
    if list(frozen_decision["labels"]) != list(canonical):
        raise EnsembleSelectionError("decision label order mismatches evaluation labels")
    selected_models = [str(model) for model in frozen_decision["models"]]
    missing = [model for model in selected_models if model not in outer_probs_by_model]
    if missing:
        raise EnsembleSelectionError(f"outer predictions missing selected models: {missing}")
    subset = {model: outer_probs_by_model[model] for model in selected_models}
    n_rows: int | None = None
    for model, values in subset.items():
        matrix = validate_probability_matrix(
            values, n_labels=len(canonical), context=f"outer probabilities for {model!r}"
        )
        if n_rows is None:
            n_rows = matrix.shape[0]
        elif matrix.shape[0] != n_rows:
            raise EnsembleSelectionError(
                f"outer probabilities for {model!r} have {matrix.shape[0]} rows, "
                f"expected {n_rows}"
            )
        subset[model] = matrix
    normalize = bool(frozen_decision.get("normalize_weights", True))
    constraints = frozen_decision.get("weight_constraints") or {}
    weights = validate_weights(
        frozen_decision["weights"],
        selected_models,
        normalize=normalize,
        min_weight=float(constraints.get("min_weight", 0.0)),
        max_weight=float(constraints.get("max_weight", 1.0)),
        sum_tolerance=float(constraints.get("sum_tolerance", 1e-6)),
        require_sum_one=not normalize,
    )
    probabilities = soft_vote(
        subset,
        weights,
        labels=canonical,
        normalize=normalize,
        min_weight=float(constraints.get("min_weight", 0.0)),
        max_weight=float(constraints.get("max_weight", 1.0)),
        sum_tolerance=float(constraints.get("sum_tolerance", 1e-6)),
        require_sum_one=not normalize,
    )
    thresholds = [float(value) for value in frozen_decision["thresholds"]]
    predicted = labels_from_probabilities(probabilities, thresholds)
    return probabilities, predicted


def per_label_table_for_predictions(
    gold: Sequence[Sequence[str]], predicted: Sequence[Sequence[str]]
) -> list[dict]:
    table = per_label_table(gold, predicted)
    return table.to_dict(orient="records")


__all__ = [
    "EnsembleSelectionError",
    "EnsembleSettings",
    "InsufficientModelsError",
    "compute_decision_hash",
    "evaluate_frozen_ensemble",
    "freeze_decision",
    "load_ensemble_settings",
    "per_label_table_for_predictions",
    "select_ensemble_decision",
    "valid_model_subsets",
    "verify_frozen_decision",
]
