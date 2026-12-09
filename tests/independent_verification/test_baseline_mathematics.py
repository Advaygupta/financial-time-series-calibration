"""Independent integer running counts; no expanding mean in the reference."""
import math

import numpy as np
import pandas as pd
import pytest

from src.baseline import forecast_historical
from src.features import build_features, feature_diagnostics
from src.targets import build_targets
from tests.unit.test_baseline import history

IDS = ("S1", "S2", "S3.1", "S3.2", "S3.3", "S3.6", "S3.8a", "S3.8b")


def scalar_reference(returns):
    observed = positive = 0
    result = []
    for i, value in enumerate(returns):
        if i == 0 and pd.isna(value):
            result.append(float("nan"))
            continue
        assert math.isfinite(value)
        observed += 1
        if value > 0:
            positive += 1
        result.append(positive / observed)
    return np.array(result, dtype=float)


@pytest.mark.parametrize("dataset_id", IDS)
def test_every_origin_scalar_and_separate_truth_reference(target_snapshots, dataset_id):
    prices, truth = target_snapshots[dataset_id]
    targets = build_targets(prices)
    x = targets.set_index("origin").log_return
    actual = forecast_historical(x)
    np.testing.assert_array_equal(actual, scalar_reference(x))
    # Oracle is date-joined strictly outside canonical forecasting.
    dates = targets.trading_date.iloc[1:].reset_index(drop=True)
    pd.testing.assert_series_equal(dates, truth.realization_date, check_names=False)
    truth_returns = [np.nan] + truth.generated_return.tolist()
    np.testing.assert_array_equal(actual, scalar_reference(truth_returns))
    assert actual.notna().sum() == len(prices)-1
    assert np.isfinite(actual.iloc[-1]) and pd.isna(targets.target_binary.iloc[-1])


def test_s1_population_probability_is_not_realized_frequency(target_snapshots):
    x = build_targets(target_snapshots["S1"][0]).set_index("origin").log_return
    theory = .5 * (1 + math.erf(.05/math.sqrt(2)))
    assert theory == pytest.approx(.5199388058383725, rel=0, abs=2e-16)
    assert (x > 0).sum() == 4462
    assert forecast_historical(x).iloc[-1] == 4462/8607
    assert forecast_historical(x).iloc[-1] != theory


def test_deterministic_pattern_exact_counts(target_snapshots):
    x = build_targets(target_snapshots["S3.1"][0]).set_index("origin").log_return
    assert [(x > 0).sum(), (x < 0).sum(), (x == 0).sum()] == [24, 24, 12]
    assert forecast_historical(x).iloc[-1] == .4


def test_signs_zero_denominator_and_current_origin(target_snapshots):
    x = build_targets(target_snapshots["S3.2"][0]).set_index("origin").log_return
    np.testing.assert_array_equal(forecast_historical(x), [np.nan, 1., .5, 1/3, .25, 2/5, 1/3])


def test_warmup_and_zero_volatility_history_contribute(target_snapshots):
    x = build_targets(target_snapshots["S3.3"][0]).set_index("origin").log_return
    p = forecast_historical(x)
    masks = feature_diagnostics(build_features(x))
    assert (p.iloc[1:26] == 0).all()
    assert masks.zero_volatility.sum() == 6
    assert p.iloc[26] == 1/26  # all 25 zeros count, including warm-up and zero sigma.
    assert p.iloc[26] != forecast_historical(x[masks.feature_eligible]).iloc[0]


def test_shared_history_includes_final_common_origin(target_snapshots):
    a, b = [build_targets(target_snapshots[k][0]) for k in ("S3.8a", "S3.8b")]
    pa, pb = [forecast_historical(t.set_index("origin").log_return) for t in (a, b)]
    pd.testing.assert_series_equal(pa.iloc[:31], pb.iloc[:31], check_exact=True)
    assert a.target_return.iloc[30] != b.target_return.iloc[30]
    assert pa.iloc[30] == pb.iloc[30] == .4
    assert pa.iloc[31] != pb.iloc[31]


@pytest.mark.parametrize("cut", [0, 1, 2, 5, 19, 20, 26, 59])
def test_prefix_append_and_future_perturbation(cut):
    x = history([np.nan]+[.01, -.02, 0., .02, -.01]*12)
    expected = forecast_historical(x)
    pd.testing.assert_series_equal(forecast_historical(x.iloc[:cut]), expected.iloc[:cut], check_exact=True)
    perturbed = x.copy()
    perturbed.iloc[cut:] = .5
    pd.testing.assert_series_equal(forecast_historical(perturbed).iloc[:cut], expected.iloc[:cut], check_exact=True)


def test_continuous_counts_across_simulated_partitions():
    x = history([np.nan]+[0.]*20+[.01]*20+[-.01]*20)
    actual = forecast_historical(x)
    np.testing.assert_array_equal(actual, scalar_reference(x))
    for boundary in (21, 41):
        pd.testing.assert_series_equal(forecast_historical(x.iloc[:boundary+2]), actual.iloc[:boundary+2], check_exact=True)
    assert actual.iloc[21] == 1/21 and actual.iloc[41] == 20/41
    assert forecast_historical(x.iloc[21:]).iloc[0] == 1  # suffix call starts a new history.
