"""Leakage-safe model-zoo ensemble building blocks.

All selection, weighting and threshold calibration helpers in this package
accept inner-fold predictions only. Outer-validation labels are used solely by
the caller's evaluation/diagnostic functions after decisions have been frozen.
"""

from st1.ensemble.alignment import (
    AlignmentError,
    align_prediction_frames,
    aligned_probability_stack,
    validate_label_order,
    validate_prediction_frame_for_ensemble,
    validate_probability_matrix,
)
from st1.ensemble.voting import (
    WeightError,
    simplex_weight_grid,
    soft_vote,
    validate_weights,
)

__all__ = [
    "AlignmentError",
    "WeightError",
    "align_prediction_frames",
    "aligned_probability_stack",
    "simplex_weight_grid",
    "soft_vote",
    "validate_label_order",
    "validate_prediction_frame_for_ensemble",
    "validate_probability_matrix",
    "validate_weights",
]
