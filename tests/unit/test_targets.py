"""Boundary and defensive contracts for the migrated target builder."""
import warnings

import numpy as np
import pandas as pd
import pytest

from src.data import validate_prices
from src.targets import build_targets


def prices(values=(100., 110.), dates=("2000-01-07", "2000-01-10")):
    return pd.DataFrame({"trading_date": pd.to_datetime(list(dates)),
                         "adjusted_close": list(values)})


@pytest.mark.parametrize("values,label", [((100., 110.), 1), ((100., 90.), 0), ((100., 100.), 0)])
def test_minimum_two_prices_and_boundaries(values, label):
    frame = prices(values)
    out = build_targets(frame)
    assert list(out) == ["trading_date", "adjusted_close", "log_return", "origin",
                         "target_date", "target_return", "target_binary"]
    assert len(out) == 2 and np.isnan(out.log_return.iloc[0])
    assert out.target_binary.iloc[0] == label
    assert str(out.target_binary.dtype) == "Int64"
    assert out.target_date.iloc[0] == frame.trading_date.iloc[1]
    assert out.target_return.iloc[0] == out.log_return.iloc[1]
    assert out.iloc[-1][["target_date", "target_return", "target_binary"]].isna().all()


@pytest.mark.parametrize("index", [pd.Index([12, 4], name="row"),
    pd.Index([7, 7], name="duplicate_row_labels"),
    pd.DatetimeIndex(["1999-02-02", "1999-01-01"], name="unrelated_index")])
def test_no_mutation_and_positional_session_semantics(index):
    frame = prices()
    frame.index = index
    before = frame.copy(deep=True)
    out = build_targets(frame)
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_index_equal(out.index, before.index)
    pd.testing.assert_series_equal(out.origin, before.trading_date, check_names=False)
    assert out.target_date.iloc[0] == before.trading_date.iloc[1]
    out.iloc[0, 1] = 1.
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("mutation", ["empty", "single", "none", "missing_column", "extra_truth",
    "missing_price", "zero", "negative", "inf", "bool", "string", "duplicate", "unordered",
    "missing_date", "timezone", "time"])
def test_existing_validation_rejects_invalid_inputs(mutation):
    frame = prices()
    if mutation == "none": frame = None
    elif mutation == "empty": frame = frame.iloc[:0]
    elif mutation == "single": frame = frame.iloc[:1]
    elif mutation == "missing_column": frame = frame.drop(columns="adjusted_close")
    elif mutation == "extra_truth": frame["generated_return"] = 0.
    elif mutation == "bool": frame["adjusted_close"] = True
    elif mutation == "string": frame["adjusted_close"] = "100"
    elif mutation == "duplicate": frame["trading_date"] = frame.trading_date.iloc[0]
    elif mutation == "unordered": frame = frame.iloc[::-1]
    elif mutation == "missing_date": frame.loc[0, "trading_date"] = pd.NaT
    elif mutation == "timezone": frame["trading_date"] = frame.trading_date.dt.tz_localize("UTC")
    elif mutation == "time": frame["trading_date"] = pd.to_datetime(frame.trading_date.dt.strftime("%Y-%m-%d")+" 01:00:00")
    else: frame.loc[0, "adjusted_close"] = {"missing_price": np.nan, "zero": 0., "negative": -1., "inf": np.inf}[mutation]
    before = frame.copy(deep=True) if frame is not None else None
    with pytest.raises(ValueError): build_targets(frame)
    if before is not None: pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("values", [(1e-308, 1e308), (1e308, 1e-308)])
def test_ratio_overflow_underflow_explicit_failure_without_warning_or_mutation(values):
    frame = prices(values)
    before = frame.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            with pytest.raises(ValueError, match="Non-finite calculated log returns"):
                build_targets(frame)
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_unexpected_nonfinite_calculated_returns_fail(monkeypatch, value):
    import src.targets as targets
    def unexpected(series):
        return pd.Series([np.nan, value], index=series.index)
    monkeypatch.setattr(targets.np, "log", unexpected)
    with pytest.raises(ValueError, match="Non-finite calculated log returns"):
        build_targets(prices())


def test_calendar_gaps_iso_normalization_and_ingestion_responsibility():
    frame = prices((100., 101., 102.), ("2000-01-07", "2000-01-10", "2000-01-18"))
    frame["trading_date"] = frame.trading_date.dt.strftime("%Y-%m-%d")
    out = build_targets(frame)
    assert len(out) == 3
    assert out.target_date.iloc[:2].tolist() == list(pd.to_datetime(["2000-01-10", "2000-01-18"]))
    # The builder does not invent a holiday/missing-history policy.
    with pytest.raises(ValueError, match="calendar"):
        validate_prices(frame, expected_dates=pd.bdate_range("2000-01-07", "2000-01-18"))


def test_finite_large_returns_and_tiny_nonzero_returns_are_not_clipped_or_rounded():
    for values in [(1e-150, 1e150), (1e150, 1e-150), (1., np.nextafter(1., 2.)),
                   (1., np.nextafter(1., 0.))]:
        out = build_targets(prices(values))
        expected = np.log(values[1] / values[0])
        assert out.log_return.iloc[1] == expected
        assert out.target_return.iloc[0] == expected
        assert out.target_binary.iloc[0] == int(expected > 0)
        assert expected != 0
