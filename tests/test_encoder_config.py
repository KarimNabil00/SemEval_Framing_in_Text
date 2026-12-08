from __future__ import annotations

import numpy as np
import pytest

from st1.models.encoder import _hp, _validation_scores, compute_pos_weight, fit_fixed_epochs
from st1.utils.config import load_config


def _cfg(**train):
    cfg = {"model": {"name": "dummy-model"}, "train": dict(train)}
    return cfg


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------


def test_early_stopping_patience_takes_precedence_over_legacy_patience():
    hp = _hp(_cfg(early_stopping_patience=2, patience=7))
    assert hp["patience"] == 2


def test_legacy_patience_used_when_canonical_key_missing():
    hp = _hp(_cfg(patience=7))
    assert hp["patience"] == 7


def test_legacy_patience_used_when_canonical_key_is_none():
    hp = _hp(_cfg(early_stopping_patience=None, patience=7))
    assert hp["patience"] == 7


def test_patience_defaults_to_four_when_both_keys_missing():
    hp = _hp(_cfg())
    assert hp["patience"] == 4


def test_patience_defaults_to_four_when_both_keys_are_none():
    hp = _hp(_cfg(early_stopping_patience=None, patience=None))
    assert hp["patience"] == 4


def test_min_epochs_default_remains_four():
    hp = _hp(_cfg())
    assert hp["min_epochs"] == 4


def test_repository_base_config_is_consumed():
    hp = _hp(load_config("e2_xlmr_para"))
    assert hp["patience"] == 2
    assert hp["min_epochs"] == 4
    assert hp["pos_weight"] is True
    assert hp["pos_weight_power"] == pytest.approx(0.5)
    assert hp["pos_weight_max"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Positive weighting: formula and validation
# ---------------------------------------------------------------------------


def _formula_matrix():
    y = np.zeros((100, 5), dtype=np.float32)
    y[:50, 0] = 1   # ratio 1      -> 1.0
    y[:10, 1] = 1   # ratio 9      -> 3.0
    y[:1, 2] = 1    # ratio 99     -> capped at 4.0
    y[:90, 3] = 1   # ratio 1/9    -> clipped to 1.0
    # column 4 has zero positives -> capped at 4.0
    return y


def test_compute_pos_weight_exact_formula_and_both_clips():
    weights = compute_pos_weight(_formula_matrix(), power=0.5, max_weight=4.0)
    np.testing.assert_allclose(weights, [1.0, 3.0, 4.0, 1.0, 4.0], rtol=1e-6)


def test_compute_pos_weight_handles_zero_positive_labels():
    y = np.zeros((10, 2), dtype=np.float32)
    y[:5, 0] = 1
    weights = compute_pos_weight(y, power=0.5, max_weight=4.0)
    assert np.isfinite(weights).all()
    # 0 positives -> ratio = 10 / 1 -> sqrt(10), below the cap.
    assert weights[1] == pytest.approx(np.sqrt(10.0))


def test_compute_pos_weight_returns_float32():
    weights = compute_pos_weight(_formula_matrix())
    assert weights.dtype == np.float32


def test_compute_pos_weight_uses_configured_upper_bound():
    weights = compute_pos_weight(_formula_matrix(), power=0.5, max_weight=2.0)
    assert weights.max() == pytest.approx(2.0)


def test_compute_pos_weight_power_zero_gives_unit_weights():
    weights = compute_pos_weight(_formula_matrix(), power=0.0, max_weight=4.0)
    np.testing.assert_allclose(weights, np.ones(5), rtol=1e-6)


def test_compute_pos_weight_rejects_negative_power():
    with pytest.raises(ValueError, match="pos_weight_power"):
        compute_pos_weight(_formula_matrix(), power=-0.1)


def test_compute_pos_weight_rejects_max_below_one():
    with pytest.raises(ValueError, match="pos_weight_max"):
        compute_pos_weight(_formula_matrix(), max_weight=0.5)


# ---------------------------------------------------------------------------
# Positive weighting: enable/disable resolution
# ---------------------------------------------------------------------------


def test_explicit_false_disables_weighting_even_when_configured():
    hp = _hp(_cfg(pos_weight=False, pos_weight_power=0.5, pos_weight_max=4.0))
    assert hp["pos_weight"] is False


def test_explicit_true_enables_weighting():
    hp = _hp(_cfg(pos_weight=True))
    assert hp["pos_weight"] is True
    assert hp["pos_weight_power"] == pytest.approx(0.5)
    assert hp["pos_weight_max"] == pytest.approx(4.0)


def test_absent_boolean_enables_weighting_when_power_configured():
    hp = _hp(_cfg(pos_weight_power=0.5))
    assert hp["pos_weight"] is True


def test_absent_boolean_enables_weighting_when_max_configured():
    hp = _hp(_cfg(pos_weight_max=4.0))
    assert hp["pos_weight"] is True


def test_absent_boolean_and_no_power_or_max_disables_weighting():
    hp = _hp(_cfg())
    assert hp["pos_weight"] is False


def test_power_and_max_defaults_are_applied():
    hp = _hp(_cfg(pos_weight=True))
    assert hp["pos_weight_power"] == pytest.approx(0.5)
    assert hp["pos_weight_max"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Threshold-free epoch selection
# ---------------------------------------------------------------------------


def test_validation_scores_returns_none_without_positives():
    val_y = np.zeros((3, 4), dtype=np.float32)
    probs = np.full((3, 4), 0.5, dtype=np.float32)
    ap, f1 = _validation_scores(val_y, probs)
    assert ap is None
    assert f1 == pytest.approx(0.0)


def test_validation_scores_reports_finite_average_precision():
    val_y = np.zeros((4, 2), dtype=np.float32)
    val_y[:2, 0] = 1
    probs = np.zeros((4, 2), dtype=np.float32)
    probs[:2, 0] = 0.9
    probs[2:, 1] = 0.1
    ap, f1 = _validation_scores(val_y, probs)
    assert ap is not None
    assert 0.0 <= ap <= 1.0
    assert f1 > 0.9


def test_fit_fixed_epochs_validates_epochs_before_importing_torch(tmp_path):
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="epochs"):
            fit_fixed_epochs(
                {},
                texts=["text"],
                labels=np.zeros((1, 1), dtype=np.float32),
                epochs=invalid,
                output_dir=tmp_path / "model",
            )
