"""Soft-voting and constrained weighted soft-voting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real

import numpy as np

from st1.constants import LABELS
from st1.ensemble.alignment import (
    AlignmentError,
    validate_label_order,
    validate_probability_matrix,
)


class WeightError(ValueError):
    """Raised when ensemble weights violate configured constraints."""


def _as_model_list(model_ids: Sequence[str]) -> list[str]:
    models = [str(model_id) for model_id in model_ids]
    if not models:
        raise WeightError("at least one model is required")
    if len(set(models)) != len(models):
        raise WeightError("model ids must be unique")
    return models


def validate_weights(
    weights: Mapping[str, Real] | None,
    model_ids: Sequence[str],
    *,
    normalize: bool = True,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    sum_tolerance: float = 1e-6,
    require_sum_one: bool = False,
) -> dict[str, float]:
    """Validate and optionally normalise model weights.

    Constraints are checked on the supplied weights before normalisation:
    each weight must be a finite real number in ``[min_weight, max_weight]``
    and must be non-negative; the sum must be positive. With
    ``require_sum_one=True`` and ``normalize=False`` the supplied sum must also
    equal one within ``sum_tolerance``.
    """
    models = _as_model_list(model_ids)
    if min_weight < 0 or not np.isfinite(min_weight):
        raise WeightError("min_weight must be finite and >= 0")
    if not np.isfinite(max_weight) or max_weight < min_weight:
        raise WeightError("max_weight must be finite and >= min_weight")
    if sum_tolerance < 0 or not np.isfinite(sum_tolerance):
        raise WeightError("sum_tolerance must be finite and >= 0")

    if weights is None:
        raw = {model: 1.0 / len(models) for model in models}
    else:
        if not isinstance(weights, Mapping):
            raise WeightError("weights must be a mapping from model id to number")
        supplied = {str(key): value for key, value in weights.items()}
        missing = [model for model in models if model not in supplied]
        extra = sorted(set(supplied) - set(models))
        if missing or extra:
            raise WeightError(
                f"weight keys must match the models exactly (missing={missing}, extra={extra})"
            )
        raw = {}
        for model in models:
            value = supplied[model]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise WeightError(f"weight for {model!r} must be a real number")
            number = float(value)
            if not np.isfinite(number):
                raise WeightError(f"weight for {model!r} must be finite")
            if number < 0:
                raise WeightError(f"weight for {model!r} must be non-negative")
            if number < float(min_weight) - 1e-12 or number > float(max_weight) + 1e-12:
                raise WeightError(
                    f"weight for {model!r}={number} violates bounds "
                    f"[{min_weight}, {max_weight}]"
                )
            raw[model] = number

    total = float(sum(raw.values()))
    if not np.isfinite(total) or total <= 0.0:
        raise WeightError("weights must have a positive finite sum")
    if not normalize and require_sum_one and abs(total - 1.0) > sum_tolerance:
        raise WeightError(
            f"weights must sum to 1.0 within {sum_tolerance}, got {total}"
        )
    if normalize:
        return {model: float(raw[model] / total) for model in models}
    return {model: float(raw[model]) for model in models}


def soft_vote(
    probabilities: Mapping[str, np.ndarray],
    weights: Mapping[str, Real] | None = None,
    *,
    labels: Sequence[str] = LABELS,
    normalize: bool = True,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    sum_tolerance: float = 1e-6,
    require_sum_one: bool = False,
) -> np.ndarray:
    """Combine aligned probability matrices by soft voting.

    ``probabilities`` must map each model to a valid ``(n, 14)`` probability
    matrix in canonical label order. Missing/extra weights, non-finite values,
    incompatible dimensions or out-of-range probabilities raise errors.
    """
    canonical = validate_label_order(labels)
    if not isinstance(probabilities, Mapping) or not probabilities:
        raise AlignmentError("probabilities must be a non-empty model mapping")
    model_ids = [str(key) for key in probabilities]
    if len(set(model_ids)) != len(model_ids):
        raise AlignmentError("model ids in probabilities must be unique")
    matrices: dict[str, np.ndarray] = {}
    n_rows: int | None = None
    for model_id in model_ids:
        matrix = validate_probability_matrix(
            probabilities[model_id],
            n_labels=len(canonical),
            context=f"model {model_id!r}",
        )
        if n_rows is None:
            n_rows = matrix.shape[0]
        elif matrix.shape[0] != n_rows:
            raise AlignmentError(
                f"model {model_id!r} has {matrix.shape[0]} rows, expected {n_rows}"
            )
        matrices[model_id] = matrix

    resolved = validate_weights(
        weights,
        model_ids,
        normalize=normalize,
        min_weight=min_weight,
        max_weight=max_weight,
        sum_tolerance=sum_tolerance,
        require_sum_one=require_sum_one,
    )
    combined = np.zeros((int(n_rows), len(canonical)), dtype=float)
    for model_id in model_ids:
        combined += float(resolved[model_id]) * matrices[model_id]
    if normalize:
        combined = np.clip(combined, 0.0, 1.0)
    return combined


def simplex_weight_grid(
    model_ids: Sequence[str],
    *,
    step: float = 0.25,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    normalize: bool = True,
    max_candidates: int = 64,
    require_sum_one: bool = False,
) -> list[dict[str, float]]:
    """Deterministic constrained simplex grid used for inner-fold weight search."""
    models = _as_model_list(model_ids)
    if isinstance(step, bool) or not isinstance(step, Real):
        raise WeightError("step must be a real number")
    step_value = float(step)
    if not np.isfinite(step_value) or step_value <= 0.0 or step_value > 1.0:
        raise WeightError("step must satisfy 0 < step <= 1")
    units = int(round(1.0 / step_value))
    if units < 1 or abs(units * step_value - 1.0) > 1e-9:
        raise WeightError("step must divide 1.0 evenly (for example 0.1 or 0.25)")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise WeightError("max_candidates must be an integer >= 1")

    equal = {model: 1.0 / len(models) for model in models}
    candidates: set[tuple[tuple[str, float], ...]] = set()

    def compositions(total: int, parts: int):
        if parts == 1:
            yield (total,)
            return
        for value in range(total + 1):
            for rest in compositions(total - value, parts - 1):
                yield (value, *rest)

    for composition in compositions(units, len(models)):
        raw = {model: value / units for model, value in zip(models, composition, strict=True)}
        try:
            validated = validate_weights(
                raw,
                models,
                normalize=normalize,
                min_weight=min_weight,
                max_weight=max_weight,
                require_sum_one=False,
            )
        except WeightError:
            continue
        candidates.add(tuple((model, round(validated[model], 12)) for model in models))

    # Always include a feasible equal-weight candidate when it satisfies bounds.
    try:
        validated_equal = validate_weights(
            equal,
            models,
            normalize=normalize,
            min_weight=min_weight,
            max_weight=max_weight,
            require_sum_one=require_sum_one,
        )
    except WeightError:
        validated_equal = None
    if validated_equal is not None:
        candidates.add(
            tuple((model, round(validated_equal[model], 12)) for model in models)
        )

    def priority(entry: tuple[tuple[str, float], ...]) -> tuple:
        values = np.asarray([value for _, value in entry], dtype=float)
        target = 1.0 / len(models) if normalize else 1.0 / len(models)
        distance = float(np.abs(values - target).sum())
        return (round(distance, 12), tuple(round(value, 12) for value in values))

    ordered = sorted(candidates, key=priority)
    if validated_equal is not None:
        equal_key = tuple((model, round(validated_equal[model], 12)) for model in models)
        ordered = [entry for entry in ordered if entry != equal_key][: max_candidates - 1]
        ordered.insert(0, equal_key)
    else:
        ordered = ordered[:max_candidates]
    return [{model: float(value) for model, value in entry} for entry in ordered]


__all__ = [
    "WeightError",
    "simplex_weight_grid",
    "soft_vote",
    "validate_weights",
]
