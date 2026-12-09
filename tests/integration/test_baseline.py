"""Frozen-bundle baseline integration and exact running-count references."""
import asyncio
import base64
import json
import sys

import numpy as np
import pandas as pd
import pytest

from src.baseline import forecast_historical
from src.targets import build_targets
from src.utils.configuration import project_root

IDS = ("S1", "S2", "S3.1", "S3.2", "S3.3", "S3.6", "S3.8a", "S3.8b")


@pytest.mark.parametrize("dataset_id", IDS)
def test_baseline_exact_running_counts(target_snapshots,dataset_id):
    from tests.independent_verification.test_baseline_mathematics import scalar_reference
    frame=build_targets(target_snapshots[dataset_id][0])
    for df in (frame,frame.iloc[1:]):
        x=df.set_index("origin").log_return
        np.testing.assert_array_equal(forecast_historical(x),scalar_reference(x))


def test_forecasting_has_no_loader_truth_target_or_feature_dependency(target_snapshots, monkeypatch):
    from pathlib import Path
    import src.data
    import src.synthetic
    import src.features
    frame = build_targets(target_snapshots["S3.3"][0])
    x = frame.set_index("origin").log_return.copy()
    expected = forecast_historical(x)
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected loading, truth or feature construction")
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(src.data, "load_prices", forbidden)
    monkeypatch.setattr(src.synthetic, "generate_dataset", forbidden)
    monkeypatch.setattr(src.features, "build_features", forbidden)
    monkeypatch.setattr(src.features, "feature_diagnostics", forbidden)
    pd.testing.assert_series_equal(forecast_historical(x), expected, check_exact=True)
    with pytest.raises(ValueError):
        forecast_historical(frame)
    frame["target_return"] = 999.
    frame["target_binary"] = 0
    pd.testing.assert_series_equal(forecast_historical(frame.set_index("origin").log_return), expected, check_exact=True)
