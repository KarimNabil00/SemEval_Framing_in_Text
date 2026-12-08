from __future__ import annotations

import math

import pytest

from st1.constants import LABELS
from st1.eval.calibration import THRESHOLD_SCHEMA_VERSION, ThresholdArtifact
from st1.eval.metrics import micro_macro
from st1.eval.reporting import (
    bootstrap_metric_ci,
    evaluate_predictions,
    threshold_stability_table,
)


def test_report_matches_official_micro_and_macro():
    gold = [[], ["Economic"], ["Political", "Economic"]]
    pred = [["Economic"], ["Economic"], ["Political"]]
    report = evaluate_predictions(gold, pred)
    official = micro_macro(gold, pred)
    assert report.micro_f1 == pytest.approx(official["micro_f1"])
    assert report.macro_f1 == pytest.approx(official["macro_f1"])
    assert report.n_examples == 3
    assert sum(report.support.values()) == 4


def test_macro_f1_defined_excludes_zero_support_labels():
    gold = [["Economic"], ["Economic"]]
    pred = [["Economic"], []]
    report = evaluate_predictions(gold, pred)
    official = micro_macro(gold, pred)
    # Official macro includes the synthetic None class and every unsupported
    # frame with zero_division=1, so it is much higher than the defined-label
    # diagnostic.
    assert report.macro_f1 == pytest.approx(official["macro_f1"])
    assert report.macro_f1_defined < report.macro_f1
    assert 0.0 < report.macro_f1_defined < 1.0
    assert report.n_labels_defined == 1


def test_report_to_dict_is_json_safe():
    report = evaluate_predictions([["Economic"]], [["Economic"]])
    payload = report.to_dict()
    assert payload["micro_f1"] == pytest.approx(1.0)
    assert payload["macro_f1"] == pytest.approx(1.0)
    assert payload["support"]["Economic"] == 1
    for key in ("micro_f1", "macro_f1", "macro_f1_defined", "n_examples", "n_labels_defined"):
        assert isinstance(payload[key], (int, float))


def test_report_can_omit_the_per_label_table():
    report = evaluate_predictions([["Economic"]], [["Economic"]], include_per_label=False)
    assert report.per_label.empty


def test_report_validates_inputs():
    with pytest.raises(ValueError, match="at least one row"):
        evaluate_predictions([], [])
    with pytest.raises(ValueError, match="rows"):
        evaluate_predictions([["Economic"]], [])


def test_cluster_bootstrap_is_deterministic_and_bounded():
    gold = [[LABELS[0]], [LABELS[1]], [], [LABELS[0]]]
    pred = [[LABELS[0]], [], [], [LABELS[0]]]
    groups = ["cluster_a", "cluster_a", "cluster_b", "cluster_b"]
    first = bootstrap_metric_ci(gold, pred, groups, n_resamples=200, seed=7)
    second = bootstrap_metric_ci(gold, pred, groups, n_resamples=200, seed=7)
    assert first == second
    for metric in ("micro_f1", "macro_f1"):
        interval = first[metric]
        assert 0.0 <= interval["lower"] <= interval["upper"] <= 1.0
        assert 0.0 <= interval["mean"] <= 1.0
        assert interval["n_resamples"] == 200
        assert interval["confidence"] == pytest.approx(0.95)


def test_cluster_bootstrap_resamples_whole_clusters():
    gold = [[LABELS[0]], [LABELS[0]], [LABELS[1]], [LABELS[1]]]
    pred = list(gold)
    groups = ["a", "a", "b", "b"]
    interval = bootstrap_metric_ci(gold, pred, groups, n_resamples=100, seed=1)
    assert interval["micro_f1"]["lower"] == pytest.approx(1.0)
    assert interval["micro_f1"]["upper"] == pytest.approx(1.0)


def test_cluster_bootstrap_validates_its_inputs():
    gold = [["Economic"], []]
    pred = [["Economic"], []]
    groups = ["a", "b"]
    with pytest.raises(ValueError, match="at least one row"):
        bootstrap_metric_ci([], [], [], n_resamples=100)
    with pytest.raises(ValueError, match="same length"):
        bootstrap_metric_ci(gold, pred[:-1], groups, n_resamples=100)
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_metric_ci(gold, pred, groups, n_resamples=99)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_metric_ci(gold, pred, groups, confidence=1.0)
    with pytest.raises(ValueError, match="two clusters"):
        bootstrap_metric_ci(gold, pred, ["a", "a"], n_resamples=100)


def _artifact(values: tuple[float, ...], status: str) -> ThresholdArtifact:
    return ThresholdArtifact(
        schema_version=THRESHOLD_SCHEMA_VERSION,
        labels=tuple(LABELS),
        thresholds=values,
        fallback_threshold=0.5,
        objective="micro_f1",
        min_positives=10,
        calibrated_on="inner_oof",
        support={label: 3 for label in LABELS},
        status={label: status for label in LABELS},
        calibration_score=0.5,
        n_rows=10,
    )


def test_threshold_stability_table_summarises_each_label():
    first = _artifact(tuple([0.2] * len(LABELS)), "tuned")
    second = _artifact(tuple([0.4] * len(LABELS)), "fallback_low_support")
    table = threshold_stability_table([first, second])
    assert list(table["label"]) == list(LABELS)
    assert table["mean"].iloc[0] == pytest.approx(0.3)
    assert table["std"].iloc[0] == pytest.approx(0.1)
    assert table["min"].iloc[0] == pytest.approx(0.2)
    assert table["max"].iloc[0] == pytest.approx(0.4)
    assert table["tuned"].iloc[0] == 1
    assert table["fallback_low_support"].iloc[0] == 1
    assert not math.isnan(table["mean"].iloc[-1])


def test_threshold_stability_requires_artifacts():
    with pytest.raises(ValueError, match="at least one"):
        threshold_stability_table([])
