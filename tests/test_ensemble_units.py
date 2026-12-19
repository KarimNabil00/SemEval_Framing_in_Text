"""Unit tests for leakage-safe alignment, voting, selection and diagnostics.

All fixtures are small synthetic probability matrices. No model weights,
competition data or network access are involved.
"""

from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from st1.constants import LABELS
from st1.ensemble.alignment import (
    AlignmentError,
    align_prediction_frames,
    aligned_probability_stack,
    validate_label_order,
    validate_prediction_frame_for_ensemble,
    validate_probability_matrix,
)
from st1.ensemble.diagnostics import (
    binary_label_matrix,
    compare_ensemble_to_models,
    diversity_report,
    model_metric_summary,
    per_label_records,
    set_jaccard,
)
from st1.ensemble.selection import (
    EnsembleSelectionError,
    EnsembleSettings,
    InsufficientModelsError,
    evaluate_frozen_ensemble,
    freeze_decision,
    load_ensemble_settings,
    select_ensemble_decision,
    valid_model_subsets,
    verify_frozen_decision,
)
from st1.ensemble.voting import (
    WeightError,
    simplex_weight_grid,
    soft_vote,
    validate_weights,
)
from st1.eval.metrics import labels_from_probabilities


def probability_matrix(
    n_rows: int = 6,
    seed: int = 0,
    *,
    low: float = 0.05,
    high: float = 0.95,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, size=(n_rows, len(LABELS)))


def prediction_frame(
    probabilities: np.ndarray,
    *,
    row_ids: list[str] | None = None,
    thresholds: float = 0.5,
    include_label_order: bool = True,
    chain_id: str = "chain",
) -> pd.DataFrame:
    probabilities = np.asarray(probabilities, dtype=float)
    n_rows = probabilities.shape[0]
    if row_ids is None:
        row_ids = [f"row-{index:03d}" for index in range(n_rows)]
    data: dict[str, object] = {
        "row_id": row_ids,
        "doc_id": [f"doc-{row_id}" for row_id in row_ids],
        "para_idx": list(range(n_rows)),
        "predicted_labels": labels_from_probabilities(
            probabilities, np.full(probabilities.shape[1], thresholds), LABELS
        ),
    }
    if include_label_order:
        data["label_order"] = [json.dumps(list(LABELS))] * n_rows
    for index, label in enumerate(LABELS):
        data[f"prob_{label}"] = probabilities[:, index]
    return pd.DataFrame(data)


def gold_labels(n_rows: int = 20, seed: int = 7) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    gold: list[list[str]] = []
    for _ in range(n_rows):
        count = int(rng.integers(0, 4))
        if count == 0:
            gold.append([])
        else:
            indices = sorted(rng.choice(len(LABELS), size=count, replace=False).tolist())
            gold.append([LABELS[index] for index in indices])
    return gold


def inner_probabilities(
    gold: list[list[str]], *, n_models: int = 3, seed: int = 11
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_rows = len(gold)
    result: dict[str, np.ndarray] = {}
    for model_index in range(n_models):
        matrix = rng.uniform(0.05, 0.95, size=(n_rows, len(LABELS)))
        for row_index, labels in enumerate(gold):
            for label in labels:
                col = LABELS.index(label)
                matrix[row_index, col] = min(0.99, matrix[row_index, col] + 0.25)
        # Each model gets a different bias so the ensemble is not trivially tied.
        matrix = np.clip(matrix + 0.02 * model_index, 0.0, 1.0)
        result[f"model_{model_index}"] = matrix
    return result


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def test_validate_label_order_requires_exact_canonical_order():
    assert validate_label_order(LABELS) == tuple(LABELS)
    with pytest.raises(AlignmentError):
        validate_label_order(list(reversed(LABELS)))
    with pytest.raises(AlignmentError):
        validate_label_order([*LABELS, LABELS[0]])


@pytest.mark.parametrize(
    "values",
    [
        np.zeros((0, len(LABELS))),
        np.zeros((4, len(LABELS) - 1)),
        np.ones((4, len(LABELS))) * 1.1,
        np.ones((4, len(LABELS))) * -0.1,
        np.full((4, len(LABELS)), np.nan),
        np.ones((2, 2, 2)),
    ],
)
def test_validate_probability_matrix_rejects_invalid_shapes_and_ranges(values):
    with pytest.raises(AlignmentError):
        validate_probability_matrix(values, n_labels=len(LABELS))


def test_validate_probability_matrix_rejects_row_count_mismatch():
    with pytest.raises(AlignmentError):
        validate_probability_matrix(
            np.full((4, len(LABELS)), 0.5), n_labels=len(LABELS), n_rows=5
        )


def test_prediction_frame_validation_accepts_valid_and_returns_probabilities():
    probs = probability_matrix()
    frame = prediction_frame(probs)
    validated = validate_prediction_frame_for_ensemble(frame, labels=LABELS)
    assert np.allclose(validated, probs)
    with pytest.raises(AlignmentError):
        validate_prediction_frame_for_ensemble(frame, labels=LIST_REVERSED)


LIST_REVERSED = list(reversed(LABELS))


def test_prediction_frame_validation_rejects_missing_columns_gold_and_bad_rows():
    probs = probability_matrix()
    base = prediction_frame(probs)

    missing = base.drop(columns=["para_idx"])
    with pytest.raises(AlignmentError, match="missing column"):
        validate_prediction_frame_for_ensemble(missing, labels=LABELS)

    with_gold = base.copy()
    with_gold["labels"] = [["Political"] for _ in range(len(with_gold))]
    with pytest.raises(AlignmentError, match="gold label"):
        validate_prediction_frame_for_ensemble(with_gold, labels=LABELS)

    duplicate = base.copy()
    duplicate.loc[1, "row_id"] = duplicate.loc[0, "row_id"]
    with pytest.raises(AlignmentError, match="duplicate sample IDs"):
        validate_prediction_frame_for_ensemble(duplicate, labels=LABELS)

    reordered = base.copy()
    reordered.loc[1, "para_idx"] = None
    with pytest.raises(AlignmentError, match="missing values"):
        validate_prediction_frame_for_ensemble(reordered, labels=LABELS)

    wrong_order = prediction_frame(probs)
    columns = list(wrong_order.columns)
    first = columns.index(f"prob_{LABELS[0]}")
    columns[first], columns[first + 1] = columns[first + 1], columns[first]
    with pytest.raises(AlignmentError, match="label order"):
        validate_prediction_frame_for_ensemble(wrong_order[columns], labels=LABELS)

    no_order_column = base.drop(columns=["label_order"])
    validate_prediction_frame_for_ensemble(no_order_column, labels=LABELS)
    with pytest.raises(AlignmentError, match="label_order"):
        validate_prediction_frame_for_ensemble(
            no_order_column, labels=LABELS, require_label_order_column=True
        )

    bad_order = base.copy()
    bad_order["label_order"] = [json.dumps(list(reversed(LABELS)))] * len(bad_order)
    with pytest.raises(AlignmentError):
        validate_prediction_frame_for_ensemble(bad_order, labels=LABELS)

    invalid_json = base.copy()
    invalid_json["label_order"] = ["not-json"] * len(invalid_json)
    with pytest.raises(AlignmentError, match="invalid label_order JSON"):
        validate_prediction_frame_for_ensemble(invalid_json, labels=LABELS)

    bad_pred = base.copy()
    bad_pred["predicted_labels"] = [
        ["Not_A_Label"] for _ in range(len(bad_pred))
    ]
    with pytest.raises(AlignmentError, match="unknown predicted labels"):
        validate_prediction_frame_for_ensemble(bad_pred, labels=LABELS)

    scalar_pred = base.copy()
    scalar_pred["predicted_labels"] = ["Political"] * len(scalar_pred)
    with pytest.raises(AlignmentError, match="must be a list"):
        validate_prediction_frame_for_ensemble(scalar_pred, labels=LABELS)

    empty = base.iloc[0:0].copy()
    with pytest.raises(AlignmentError, match="empty"):
        validate_prediction_frame_for_ensemble(empty, labels=LABELS)


def test_align_prediction_frames_requires_exact_ids_order_and_metadata():
    probs_a = probability_matrix(seed=1)
    probs_b = probability_matrix(seed=2)
    frame_a = prediction_frame(probs_a)
    frame_b = prediction_frame(probs_b)

    row_ids, by_model, meta = align_prediction_frames(
        {"a": frame_a, "b": frame_b},
        expected_row_ids=frame_a["row_id"].tolist(),
        labels=LABELS,
    )
    assert row_ids == frame_a["row_id"].tolist()
    assert set(by_model) == {"a", "b"}
    assert np.allclose(by_model["a"], probs_a)
    assert np.allclose(by_model["b"], probs_b)
    assert meta["doc_id"].tolist() == frame_a["doc_id"].tolist()

    # Sequence form uses supplied model ids and preserves order.
    models, stacked_ids, stack, _ = aligned_probability_stack(
        [frame_a, frame_b],
        model_ids=["first", "second"],
        expected_row_ids=frame_a["row_id"].tolist(),
        labels=LABELS,
    )
    assert models == ["first", "second"]
    assert stacked_ids == frame_a["row_id"].tolist()
    assert stack.shape == (2, len(probs_a), len(LABELS))

    reordered = frame_b.iloc[::-1].reset_index(drop=True)
    with pytest.raises(AlignmentError, match="order differs|do not match"):
        align_prediction_frames({"a": frame_a, "b": reordered})

    missing = frame_b.iloc[:-1].reset_index(drop=True)
    with pytest.raises(AlignmentError, match="sample IDs"):
        align_prediction_frames({"a": frame_a, "b": missing})

    extra_frame = prediction_frame(
        probability_matrix(seed=3), row_ids=frame_a["row_id"].tolist()
    )
    extra_frame.loc[len(extra_frame)] = extra_frame.iloc[0].to_dict()
    extra_frame.loc[len(extra_frame) - 1, "row_id"] = "row-extra"
    with pytest.raises(AlignmentError):
        align_prediction_frames({"a": frame_a, "b": extra_frame})

    wrong_doc = frame_b.copy()
    wrong_doc.loc[2, "para_idx"] = 99
    with pytest.raises(AlignmentError, match="doc_id/para_idx disagree"):
        align_prediction_frames({"a": frame_a, "b": wrong_doc})

    with pytest.raises(AlignmentError, match="expected rows"):
        align_prediction_frames(
            {"a": frame_a}, expected_row_ids=["row-000", "row-999"]
        )

    with pytest.raises(AlignmentError, match="duplicate values"):
        align_prediction_frames(
            {"a": frame_a}, expected_row_ids=["row-000", "row-000"]
        )

    with pytest.raises(AlignmentError, match="length does not match"):
        align_prediction_frames(
            [frame_a, frame_b], model_ids=["only-one"], labels=LABELS
        )

    with pytest.raises(AlignmentError, match="at least one"):
        align_prediction_frames({})


# ---------------------------------------------------------------------------
# Voting and weights
# ---------------------------------------------------------------------------


def test_soft_vote_equal_and_weighted_and_un_normalized():
    first = probability_matrix(seed=1)
    second = probability_matrix(seed=2)
    probs = {"a": first, "b": second}

    equal = soft_vote(probs, labels=LABELS)
    assert np.allclose(equal, (first + second) / 2.0)

    weighted = soft_vote(
        probs,
        {"a": 3.0, "b": 1.0},
        labels=LABELS,
        normalize=True,
        max_weight=4.0,
    )
    assert np.allclose(weighted, 0.75 * first + 0.25 * second)

    normalized_explicit = validate_weights({"a": 0.2, "b": 0.2}, ["a", "b"])
    assert normalized_explicit == {"a": 0.5, "b": 0.5}

    raw = validate_weights(
        {"a": 2.0, "b": 3.0},
        ["a", "b"],
        normalize=False,
        min_weight=0.0,
        max_weight=5.0,
        require_sum_one=False,
    )
    assert raw == {"a": 2.0, "b": 3.0}
    with pytest.raises(WeightError, match="sum to 1.0"):
        validate_weights(
            {"a": 2.0, "b": 3.0},
            ["a", "b"],
            normalize=False,
            min_weight=0.0,
            max_weight=5.0,
            require_sum_one=True,
            sum_tolerance=1e-6,
        )


@pytest.mark.parametrize(
    "weights, model_ids, kwargs, match",
    [
        ({"a": 1.0}, ["a", "b"], {}, "keys must match"),
        ({"a": 1.0, "b": 1.0, "c": 1.0}, ["a", "b"], {}, "keys must match"),
        ({"a": -1.0, "b": 2.0}, ["a", "b"], {}, "non-negative"),
        ({"a": float("nan"), "b": 1.0}, ["a", "b"], {}, "finite"),
        ({"a": True, "b": 1.0}, ["a", "b"], {}, "real number"),
        ({"a": 0.0, "b": 0.0}, ["a", "b"], {}, "positive finite sum"),
        ({"a": 0.9, "b": 0.1}, ["a", "b"], {"max_weight": 0.8}, "violates bounds"),
        (
            {"a": 0.1, "b": 0.6, "c": 0.3},
            ["a", "b", "c"],
            {"min_weight": 0.2},
            "violates bounds",
        ),
        (
            {"a": 1.0, "b": 1.0},
            ["a", "b"],
            {"normalize": False, "require_sum_one": True},
            "sum to 1.0",
        ),
    ],
)
def test_validate_weights_rejects_invalid_weights(weights, model_ids, kwargs, match):
    with pytest.raises(WeightError, match=match):
        validate_weights(weights, model_ids, **kwargs)


@pytest.mark.parametrize(
    "probabilities, weights, match",
    [
        ({}, None, "non-empty"),
        ({"a": np.zeros((4, len(LABELS) - 1))}, None, "shape"),
        ({"a": np.full((4, len(LABELS)), 1.5)}, None, "\\[0, 1\\]"),
        (
            {"a": probability_matrix(4, seed=1), "b": probability_matrix(5, seed=2)},
            None,
            "rows",
        ),
        (
            {"a": probability_matrix(4, seed=1), "b": probability_matrix(4, seed=2)},
            {"a": 1.0},
            "keys must match",
        ),
        ({"a": probability_matrix(0)}, None, "no rows"),
    ],
)
def test_soft_vote_rejects_invalid_probabilities_and_weights(
    probabilities, weights, match
):
    with pytest.raises((AlignmentError, WeightError), match=match):
        soft_vote(probabilities, weights, labels=LABELS)


def test_simplex_weight_grid_is_deterministic_bounded_and_limited():
    models = ["a", "b", "c"]
    grid = simplex_weight_grid(models, step=0.25, max_candidates=64)
    assert grid
    # Equal weights are always first.
    assert all(abs(value - 1 / 3) < 1e-9 for value in grid[0].values())
    assert len(grid) <= 64
    keys = {tuple(sorted(item.items())) for item in grid}
    assert len(keys) == len(grid)
    for candidate in grid:
        assert list(candidate) == models
        assert sum(candidate.values()) == pytest.approx(1.0)
        assert all(0.0 <= value <= 1.0 for value in candidate.values())

    bounded = simplex_weight_grid(
        ["a", "b"], step=0.25, min_weight=0.25, max_weight=0.75, max_candidates=10
    )
    assert bounded
    for candidate in bounded:
        assert 0.25 <= candidate["a"] <= 0.75
        assert 0.25 <= candidate["b"] <= 0.75

    with pytest.raises(WeightError):
        simplex_weight_grid(models, step=0.3)
    with pytest.raises(WeightError):
        simplex_weight_grid([], step=0.25)
    with pytest.raises(WeightError):
        simplex_weight_grid(["a", "a"], step=0.25)
    with pytest.raises(WeightError):
        simplex_weight_grid(models, step=0.25, max_candidates=0)


# ---------------------------------------------------------------------------
# Selection, freezing and evaluation
# ---------------------------------------------------------------------------


def compact_settings(**overrides) -> EnsembleSettings:
    base = dict(
        selection_metric="micro_f1",
        tiebreak=("macro_f1", "fewer_models", "id"),
        min_models=2,
        max_models=3,
        include_all_pairs=True,
        include_all_triples=True,
        allow_larger_subsets=False,
        max_subset_size=3,
        max_combinations=32,
        weight_search_enabled=True,
        weight_step=0.5,
        max_weight_candidates=20,
        normalize_weights=True,
        min_weight=0.0,
        max_weight=1.0,
        sum_tolerance=1e-6,
        threshold_grid=(0.1, 0.3, 0.5, 0.7),
        threshold_min_positives=1,
        threshold_fallback=0.5,
        threshold_objective="micro_f1",
        threshold_passes=1,
    )
    base.update(overrides)
    return EnsembleSettings(**base)


def test_select_ensemble_decision_uses_inner_data_only_and_is_deterministic():
    gold = gold_labels(n_rows=24)
    probs = inner_probabilities(gold, n_models=3)
    settings = compact_settings()

    signature = inspect.signature(select_ensemble_decision)
    assert list(signature.parameters) == [
        "inner_gold",
        "inner_probs_by_model",
        "settings",
        "labels",
    ]
    assert "outer" not in " ".join(signature.parameters).lower()

    first = select_ensemble_decision(gold, probs, settings=settings, labels=LABELS)
    second = select_ensemble_decision(gold, probs, settings=settings, labels=LABELS)
    assert first == second
    assert first["models"] == sorted(first["models"])
    assert 2 <= len(first["models"]) <= 3
    assert set(first["weights"]) == set(first["models"])
    assert sum(first["weights"].values()) == pytest.approx(1.0)
    assert len(first["thresholds"]) == len(LABELS)
    assert first["threshold_artifact"]["calibrated_on"] == "inner_oof"
    assert first["calibrated_on"] == "inner_oof"
    assert first["official_leaderboard_objective"] == "UNVERIFIED"
    assert first["combination_count"] == 4
    assert len(first["combinations"]) == 4
    assert first["labels"] == list(LABELS)
    assert first["normalize_weights"] is True
    assert first["weight_constraints"]["sum_tolerance"] == pytest.approx(1e-6)

    frozen = freeze_decision(
        first,
        outer_fold=2,
        inner_fingerprint="inner-hash",
        config_fingerprint="config-hash",
    )
    verify_frozen_decision(frozen)
    assert frozen["frozen"] is True
    assert frozen["outer_fold"] == 2
    assert frozen["inner_fingerprint"] == "inner-hash"
    assert frozen["config_fingerprint"] == "config-hash"
    assert len(frozen["decision_hash"]) == 64
    # Freezing preserves the inner-selected payload.
    assert frozen["models"] == first["models"]
    assert frozen["weights"] == first["weights"]
    assert frozen["thresholds"] == first["thresholds"]


def test_select_ensemble_decision_supports_unnormalized_weights_and_evaluate_outer():
    gold = gold_labels(n_rows=20)
    probs = inner_probabilities(gold, n_models=3)
    settings = compact_settings(
        normalize_weights=False,
        min_weight=0.0,
        max_weight=1.0,
        threshold_grid=(0.2, 0.5),
    )
    decision = select_ensemble_decision(gold, probs, settings=settings, labels=LABELS)
    assert decision["normalize_weights"] is False
    assert sum(decision["weights"].values()) == pytest.approx(1.0)
    frozen = freeze_decision(
        decision,
        outer_fold=0,
        inner_fingerprint="inner",
        config_fingerprint="config",
    )
    verify_frozen_decision(frozen)

    rng = np.random.default_rng(99)
    outer = {
        model: rng.uniform(0.05, 0.95, size=(5, len(LABELS)))
        for model in decision["models"]
    }
    # Extra models not selected by the frozen decision are ignored.
    outer["ignored_model"] = rng.uniform(0.05, 0.95, size=(5, len(LABELS)))
    probabilities, predicted = evaluate_frozen_ensemble(frozen, outer, labels=LABELS)
    selected = {model: outer[model] for model in frozen["models"]}
    expected = soft_vote(
        selected,
        frozen["weights"],
        labels=LABELS,
        normalize=False,
        min_weight=0.0,
        max_weight=1.0,
        require_sum_one=True,
    )
    assert np.allclose(probabilities, expected)
    assert predicted == labels_from_probabilities(expected, frozen["thresholds"])


def test_tampered_frozen_decision_and_missing_outer_models_fail_closed():
    gold = gold_labels(n_rows=20)
    probs = inner_probabilities(gold, n_models=3)
    settings = compact_settings()
    decision = freeze_decision(
        select_ensemble_decision(gold, probs, settings=settings, labels=LABELS),
        outer_fold=1,
        inner_fingerprint="inner",
        config_fingerprint="config",
    )
    verify_frozen_decision(decision)

    tampered = dict(decision)
    tampered["weights"] = {
        model: 1.0 / len(decision["models"]) for model in decision["models"]
    }
    if tampered["weights"] == decision["weights"]:
        tampered["weights"] = {model: 1.0 for model in decision["models"]}
    with pytest.raises(EnsembleSelectionError, match="hash mismatch|weights"):
        verify_frozen_decision(tampered)

    unfrozen = dict(decision)
    unfrozen["frozen"] = False
    with pytest.raises(EnsembleSelectionError, match="not marked frozen"):
        verify_frozen_decision(unfrozen)

    outer = {
        model: np.full((4, len(LABELS)), 0.5) for model in decision["models"][1:]
    }
    with pytest.raises(EnsembleSelectionError, match="missing selected models"):
        evaluate_frozen_ensemble(decision, outer, labels=LABELS)

    mismatched_rows = {
        model: np.full((4 if index == 0 else 3, len(LABELS)), 0.5)
        for index, model in enumerate(decision["models"])
    }
    with pytest.raises(EnsembleSelectionError, match="rows"):
        evaluate_frozen_ensemble(decision, mismatched_rows, labels=LABELS)

    bad_range = {
        model: np.full((4, len(LABELS)), 1.5) for model in decision["models"]
    }
    with pytest.raises(AlignmentError, match="\\[0, 1\\]"):
        evaluate_frozen_ensemble(decision, bad_range, labels=LABELS)


def test_valid_model_subsets_enumerates_pairs_triples_and_larger_only_when_allowed():
    settings = compact_settings()
    assert valid_model_subsets(["c", "b", "a"], settings) == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
        ("a", "b", "c"),
    ]

    four = compact_settings(max_combinations=16)
    subsets = valid_model_subsets(["d", "c", "b", "a"], four)
    assert len(subsets) == 10
    assert all(len(subset) in (2, 3) for subset in subsets)

    larger = compact_settings(
        max_models=3,
        allow_larger_subsets=True,
        max_subset_size=4,
        max_combinations=32,
    )
    larger_subsets = valid_model_subsets(["d", "c", "b", "a"], larger)
    assert len(larger_subsets) == 11
    assert ("a", "b", "c", "d") in larger_subsets

    with pytest.raises(InsufficientModelsError):
        valid_model_subsets(["only"], settings)
    with pytest.raises(EnsembleSelectionError, match="max_combinations"):
        valid_model_subsets(
            ["a", "b", "c", "d"], compact_settings(max_combinations=3)
        )
    with pytest.raises(EnsembleSelectionError, match="pairs"):
        valid_model_subsets(
            ["a", "b", "c"],
            compact_settings(min_models=3, include_all_pairs=True),
        )


def test_select_ensemble_rejects_bad_inner_inputs_and_infeasible_bounds():
    gold = gold_labels(n_rows=6)
    probs = inner_probabilities(gold, n_models=2)
    settings = compact_settings()

    with pytest.raises(EnsembleSelectionError, match="non-empty mapping"):
        select_ensemble_decision(gold, {}, settings=settings, labels=LABELS)
    with pytest.raises(EnsembleSelectionError, match="unknown label"):
        select_ensemble_decision(
            [["Not_A_Label"], *gold[1:]],
            probs,
            settings=settings,
            labels=LABELS,
        )
    with pytest.raises(AlignmentError, match="shape"):
        select_ensemble_decision(
            gold,
            {"a": np.zeros((len(gold), 3)), "b": probs["model_0"]},
            settings=settings,
            labels=LABELS,
        )
    infeasible = compact_settings(min_weight=0.8, max_weight=1.0, weight_step=0.5)
    with pytest.raises(EnsembleSelectionError, match="no feasible weight"):
        select_ensemble_decision(
            gold, probs, settings=infeasible, labels=LABELS
        )
    with pytest.raises(EnsembleSelectionError, match="need at least"):
        select_ensemble_decision(
            gold,
            {"only": probs["model_0"]},
            settings=compact_settings(min_models=3, max_models=3, include_all_pairs=False),
            labels=LABELS,
        )


def test_load_ensemble_settings_validates_config_fields():
    cfg = {
        "ensemble": {
            "selection_metric": "micro_f1",
            "tiebreak": ["macro_f1"],
            "min_models": 2,
            "max_models": 3,
            "max_combinations": 10,
            "weight_search": {
                "enabled": True,
                "step": 0.25,
                "max_candidates_per_subset": 8,
                "normalize": True,
            },
            "thresholds": {"grid": [0.1, 0.5], "min_positives": 2},
        }
    }
    settings = load_ensemble_settings(cfg)
    assert settings.tiebreak == ("macro_f1", "id")
    assert settings.threshold_grid == (0.1, 0.5)
    assert settings.max_combinations == 10

    bad = json.loads(json.dumps(cfg))
    bad["ensemble"]["selection_metric"] = "accuracy"
    with pytest.raises(ValueError, match="selection_metric"):
        load_ensemble_settings(bad)
    bad = json.loads(json.dumps(cfg))
    bad["ensemble"]["max_models"] = 1
    with pytest.raises(ValueError, match="max_models"):
        load_ensemble_settings(bad)
    bad = json.loads(json.dumps(cfg))
    bad["ensemble"]["thresholds"]["grid"] = [0.0, 0.5]
    with pytest.raises(ValueError, match="threshold"):
        load_ensemble_settings(bad)
    bad = json.loads(json.dumps(cfg))
    bad["ensemble"]["weight_search"]["step"] = -0.1
    with pytest.raises(ValueError, match="step"):
        load_ensemble_settings(bad)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def test_diversity_report_detects_errors_overlap_and_disagreement():
    gold = [["Political"], ["Economic"], []]
    probs = {
        "a": np.asarray(
            [
                [0.9] + [0.1] * (len(LABELS) - 1),
                [0.1] * len(LABELS),
                [0.1] * len(LABELS),
            ]
        ),
        "b": np.asarray(
            [
                [0.8] + [0.2] * (len(LABELS) - 1),
                [0.1] * len(LABELS),
                [0.9] + [0.1] * (len(LABELS) - 1),
            ]
        ),
    }
    predicted = {
        "a": [["Political"], [], []],
        "b": [["Political"], [], ["Political"]],
    }
    report = diversity_report(probs, predicted, gold=gold, labels=LABELS)
    assert report["models"] == ["a", "b"]
    assert report["n_rows"] == 3
    pair = report["pairwise"][0]
    assert pair["prediction_disagreement_rate"] == pytest.approx(1 / 3)
    assert pair["both_wrong_count"] == 1
    assert pair["union_wrong_count"] == 2
    assert pair["error_jaccard"] == pytest.approx(0.5)
    assert report["model_errors"]["a"]["wrong_rows"] == 1
    assert report["model_errors"]["b"]["wrong_rows"] == 2

    with pytest.raises(ValueError, match="model sets must match"):
        diversity_report(probs, {"a": predicted["a"]}, labels=LABELS)
    with pytest.raises(ValueError, match="different number of rows"):
        diversity_report(
            {"a": probs["a"], "b": probs["b"][:2]},
            predicted,
            labels=LABELS,
        )


def test_model_metric_summary_comparison_and_label_helpers():
    gold = [["Political"], ["Economic"]]
    probs = {"a": probability_matrix(2, seed=1), "b": probability_matrix(2, seed=2)}
    thresholds = {model: [0.5] * len(LABELS) for model in probs}
    summary = model_metric_summary(gold, probs, thresholds, labels=LABELS)
    assert set(summary) == {"a", "b"}
    for model_summary in summary.values():
        assert model_summary["n_examples"] == 2
        # per_label_table includes the official scorer's synthetic "None" class.
        assert len(model_summary["per_label"]) == len(LABELS) + 1
        assert set(model_summary["support"]) == set(LABELS) | {"None"}

    with pytest.raises(ValueError, match="missing thresholds"):
        model_metric_summary(gold, probs, {"a": thresholds["a"]}, labels=LABELS)

    comparison = compare_ensemble_to_models(
        {"micro_f1": 0.6, "macro_f1": 0.4},
        {"a": {"micro_f1": 0.5, "macro_f1": 0.4}},
    )
    assert comparison["a"]["delta_micro_f1"] == pytest.approx(0.1)
    assert comparison["a"]["direction_micro_f1"] == "improved"
    assert comparison["a"]["direction_macro_f1"] == "tied"

    assert binary_label_matrix([["Political"], []]).shape == (2, len(LABELS))
    with pytest.raises(ValueError, match="unknown predicted label"):
        binary_label_matrix([["Bogus"]])
    assert set_jaccard(set(), set()) == 1.0
    assert set_jaccard({"a"}, {"b"}) == 0.0
    assert set_jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)

    records = per_label_records(
        gold=gold,
        predicted=[["Political"], []],
        model="m",
        stage="outer",
        outer_fold=None,
    )
    assert len(records) == len(LABELS) + 1
    assert {record["outer_fold"] for record in records} == {-1}
