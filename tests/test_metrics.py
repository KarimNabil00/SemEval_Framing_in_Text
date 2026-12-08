from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from st1.constants import LABELS, NONE_LABEL
from st1.eval.metrics import (
    labels_from_probabilities,
    micro_macro,
    scoring_labels,
    tune_global_threshold,
)


def test_empty_prediction_becomes_none_class():
    assert scoring_labels([[], ["Economic"]]) == [[NONE_LABEL], ["Economic"]]


def test_perfect_predictions_score_one():
    gold = [[], ["Economic"], ["Political", "Economic"]]
    scores = micro_macro(gold, list(gold))
    assert scores["micro_f1"] == pytest.approx(1.0)
    assert scores["macro_f1"] == pytest.approx(1.0)


def test_all_wrong_is_not_perfect():
    gold = [["Economic"], ["Political"]]
    pred = [["Political"], ["Economic"]]
    assert micro_macro(gold, pred)["micro_f1"] < 1.0


def test_matches_sklearn_with_none_class():
    gold = [[], ["Economic"], ["Political"], []]
    pred = [["Economic"], ["Economic"], [], ["Economic"]]
    mlb = MultiLabelBinarizer()
    mlb.fit([list(LABELS) + [NONE_LABEL]])
    y_gold = mlb.transform(scoring_labels(gold))
    y_pred = mlb.transform(scoring_labels(pred))
    expected_micro = f1_score(y_gold, y_pred, average="micro", zero_division=1)
    expected_macro = f1_score(y_gold, y_pred, average="macro", zero_division=1)
    scores = micro_macro(gold, pred)
    assert scores["micro_f1"] == pytest.approx(expected_micro)
    assert scores["macro_f1"] == pytest.approx(expected_macro)


def test_thresholds_select_expected_labels():
    probabilities = np.array([[0.9, 0.1, 0.6] + [0.0] * 11])
    labels = labels_from_probabilities(probabilities, 0.5)
    assert labels == [["Capacity_and_resources", "Cultural_identity"]]


def test_per_label_thresholds_are_respected():
    probabilities = np.zeros((1, 14))
    probabilities[0, 0] = 0.4
    thresholds = [0.3] + [0.5] * 13
    assert labels_from_probabilities(probabilities, thresholds) == [["Capacity_and_resources"]]


def test_global_threshold_tuning_picks_best_grid_point():
    gold = [["Economic"], []]
    probabilities = np.zeros((2, 14))
    probabilities[0, 3] = 0.6
    probabilities[1, 3] = 0.2
    best = tune_global_threshold(gold, probabilities, [0.1, 0.5, 0.9])
    assert best["threshold"] == 0.5
    assert best["micro_f1"] == pytest.approx(1.0)


def test_threshold_comparison_is_inclusive():
    probabilities = np.full((1, 14), 0.5)
    assert labels_from_probabilities(probabilities, 0.5) == [list(LABELS)]


def test_empty_gold_and_prediction_are_perfect():
    scores = micro_macro([[]], [[]])
    assert scores["micro_f1"] == pytest.approx(1.0)
    assert scores["macro_f1"] == pytest.approx(1.0)
