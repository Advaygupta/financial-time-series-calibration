"""Planned functionality, currently unimplemented. Chronological OOS calibration forecasts only -> intercept and slope, or explicit failure; Block 8."""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import pandas as pd


def fit_recalibrator(calibration_probabilities: pd.Series, calibration_labels: pd.Series) -> tuple[float, float]:
    """Chronological OOS calibration forecasts only -> intercept and slope, or explicit failure; Block 8.

    Planned implementation; independent mathematical verification remains required.
    Preserve date indices and report failures explicitly; no dummy results.
    """
    raise NotImplementedError('Planned functionality not implemented: recalibration')
