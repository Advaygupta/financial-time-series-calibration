"""Feature verification and canonical input isolation on frozen bundles."""
import json

import numpy as np
import pandas as pd
import pytest

from src.features import build_features
from src.targets import build_targets
from src.utils.configuration import project_root

IDS = ("S1", "S2", "S3.1", "S3.2", "S3.3", "S3.6", "S3.8a", "S3.8b")


@pytest.mark.parametrize("dataset_id", IDS)
def test_features_scalar_reference_and_short_history(target_snapshots,dataset_id):
    from tests.independent_verification.test_features_mathematics import scalar_reference,RTOL,ATOL
    x=build_targets(target_snapshots[dataset_id][0]).set_index("origin").log_return
    actual=build_features(x); expected=scalar_reference(x)
    np.testing.assert_allclose(actual,expected,rtol=RTOL,atol=ATOL,equal_nan=True)
    np.testing.assert_array_equal(actual.isna(),np.isnan(expected))
    if len(x)<21: assert actual.ewma_volatility.isna().all()


def test_targets_and_truth_cannot_enter_feature_interface(target_snapshots, monkeypatch):
    frame = build_targets(target_snapshots["S3.1"][0])
    returns = frame.set_index("origin").log_return.copy()
    expected = build_features(returns)
    # Loading and synthetic truth are forbidden while constructing features.
    import src.data
    import src.synthetic
    from pathlib import Path
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected loading/oracle access")
    monkeypatch.setattr(src.data, "load_prices", forbidden)
    monkeypatch.setattr(src.synthetic, "generate_dataset", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    pd.testing.assert_frame_equal(build_features(returns), expected, check_exact=True)
    with pytest.raises(ValueError):
        build_features(frame)
    frame["target_return"] = 999.
    frame["target_binary"] = 0
    pd.testing.assert_frame_equal(build_features(frame.set_index("origin").log_return), expected, check_exact=True)
