"""Independent scalar/log identities and date joins; truth never enters inputs."""
import math

import numpy as np
import pandas as pd
import pytest

from src.targets import build_targets

IDS = ("S1", "S2", "S3.1", "S3.2", "S3.3", "S3.6", "S3.8a", "S3.8b")
ATOL = 3e-15  # Established Block 1 float64 price-reconstruction tolerance.


@pytest.mark.parametrize("dataset_id", IDS)
def test_scalar_logs_and_date_aligned_ground_truth(target_snapshots, dataset_id):
    prices, truth = target_snapshots[dataset_id]
    actual = build_targets(prices)
    p = prices.adjusted_close.tolist()
    # Difference of scalar logarithms is algebraically equivalent, with a
    # different evaluation path from the vectorized ratio/log implementation.
    reference = [math.log(float(b)) - math.log(float(a)) for a, b in zip(p, p[1:])]
    np.testing.assert_allclose(actual.log_return.iloc[1:], reference, atol=ATOL, rtol=0)
    joined = actual.merge(truth, left_on="trading_date", right_on="realization_date",
                          how="inner", validate="one_to_one")
    assert len(joined) == len(prices)-1
    np.testing.assert_allclose(joined.log_return, joined.generated_return, atol=ATOL, rtol=0)
    assert list(actual) == ["trading_date", "adjusted_close", "log_return", "origin",
                            "target_date", "target_return", "target_binary"]
    assert not set(truth.columns) & set(actual.columns)
    # fsum reduces reference accumulation error; tolerance covers rounded ratios
    # over 8,607 intervals. No percent conversion is used.
    assert abs(math.fsum(actual.log_return.iloc[1:])-math.log(p[-1]/p[0])) <= ATOL
    for start, end in [(0, min(5, len(p)-1)), (len(p)//2, len(p)-1)]:
        assert abs(math.fsum(actual.log_return.iloc[start+1:end+1])
                   - math.log(p[end]/p[start])) <= ATOL


@pytest.mark.parametrize("dataset_id", IDS)
def test_independent_next_session_target_join(target_snapshots, dataset_id):
    prices, truth = target_snapshots[dataset_id]
    actual = build_targets(prices)
    pd.testing.assert_frame_equal(actual[["trading_date", "adjusted_close"]], prices)
    assert not actual[["origin", "target_date"]].duplicated().any()
    assert actual.log_return.isna().tolist() == [True]+[False]*(len(prices)-1)
    assert actual.target_return.isna().tolist() == [False]*(len(prices)-1)+[True]
    assert actual.target_date.isna().tolist() == actual.target_binary.isna().tolist() == actual.target_return.isna().tolist()
    assert str(actual.target_binary.dtype) == "Int64"
    for i in range(len(prices)-1):
        row = actual.iloc[i]
        next_date = prices.trading_date.iloc[i+1]
        expected_truth, = truth.loc[truth.realization_date == next_date, "generated_return"]
        assert row.origin == prices.trading_date.iloc[i]
        assert row.target_date == next_date and row.target_date > row.origin
        assert row.target_return == actual.log_return.iloc[i+1]
        assert abs(row.target_return-expected_truth) <= ATOL
        assert row.target_binary == int(expected_truth > 0)


def test_exact_zero_classification_and_known_pattern_counts(target_snapshots):
    actual = build_targets(target_snapshots["S3.2"][0])
    np.testing.assert_allclose(actual.target_return.iloc[:-1], [.01, -.02, 0., 0., .015, -.01], atol=ATOL, rtol=0)
    assert actual.target_binary.iloc[:-1].tolist() == [1, 0, 0, 0, 1, 0]
    assert actual.log_return.iloc[3] == actual.log_return.iloc[4] == 0.
    pattern = build_targets(target_snapshots["S3.1"][0])
    assert (pattern.target_binary.value_counts().to_dict()) == {0: 36, 1: 24}
    zero_history = build_targets(target_snapshots["S3.3"][0])
    assert (zero_history.log_return.iloc[1:26] == 0).all()
    assert (zero_history.target_binary.iloc[:25] == 0).all()


def test_genuine_extremes_retained_in_decimal_log_units(target_snapshots):
    actual = build_targets(target_snapshots["S3.6"][0])
    expected = [0., .7, -.8, .2, -.3, 1.2, -1.1, 0.]
    np.testing.assert_allclose(actual.log_return.iloc[1:], expected, atol=ATOL, rtol=0)
    assert len(actual) == 9
    assert actual.log_return.max() > 1.19 and actual.log_return.min() < -1.09


def test_future_perturbation_preserves_history_but_can_change_last_shared_target(target_snapshots):
    a = build_targets(target_snapshots["S3.8a"][0])
    b = build_targets(target_snapshots["S3.8b"][0])
    pd.testing.assert_frame_equal(a.iloc[:31][["trading_date", "adjusted_close", "log_return", "origin"]],
                                  b.iloc[:31][["trading_date", "adjusted_close", "log_return", "origin"]])
    pd.testing.assert_frame_equal(a.iloc[:30], b.iloc[:30])
    assert a.target_return.iloc[30] != b.target_return.iloc[30]
    assert a.target_binary.iloc[30] != b.target_binary.iloc[30]
    assert a.target_date.iloc[30] == b.target_date.iloc[30]
