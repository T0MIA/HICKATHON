# The present code is developed during a contest called "HI!CKATHON"
# organized at the request of HEC Paris and Institut Polytechnique de Paris,
# in the context of the Hi ! PARIS Center.

"""Target construction (Method 3) for Valence and Arousal."""

from .target_builder import (
    AROUSAL_COL,
    REQUIRED_FEATURES,
    VALENCE_COL,
    Method3CalibrationStats,
    Method3Config,
    Method3TargetBuilder,
    fill_y_test_copy,
    load_required_features,
    validate_submission,
)

__all__ = [
    "AROUSAL_COL",
    "REQUIRED_FEATURES",
    "VALENCE_COL",
    "Method3CalibrationStats",
    "Method3Config",
    "Method3TargetBuilder",
    "fill_y_test_copy",
    "load_required_features",
    "validate_submission",
]
