"""Defensive contracts for the integrated Block 3 implementation."""
import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLUMNS, build_features, feature_diagnostics


def history(values):
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values), name="origin"), dtype=float)


@pytest.mark.parametrize("n", [0, 1, 4, 5, 19, 20, 21, 40])
@pytest.mark.parametrize("leading", [False, True])
def test_observation_boundaries(n, leading):
    x = history(([np.nan] if leading else []) + [0.01] * n)
    original = x.copy(deep=True)
    result = build_features(x)
    assert list(result.columns) == list(FEATURE_COLUMNS)
    assert result.notna().sum().tolist() == [n, max(0, n-4), max(0, n-19), max(0, n-19)]
    pd.testing.assert_index_equal(result.index, x.index, exact=True)
    pd.testing.assert_series_equal(x, original)
    if n >= 20:
        assert result.iloc[19 + leading, 3] == pytest.approx(.01, rel=1e-15)
    result.iloc[:, 0] = 99
    pd.testing.assert_series_equal(x, original)


@pytest.mark.parametrize("values", [[np.nan, np.nan], [0., np.nan], [np.inf], [-np.inf], [np.nan, .01, np.nan]])
def test_invalid_missing_or_infinite_returns(values):
    x = history(values)
    original = x.copy(deep=True)
    with pytest.raises(ValueError, match="finite"):
        build_features(x)
    pd.testing.assert_series_equal(x, original)


@pytest.mark.parametrize("value", [None, [], pd.DataFrame(), pd.Series([True]), pd.Series([1j]), pd.Series(["0.01"])])
def test_invalid_input_type(value):
    with pytest.raises(ValueError, match="numeric"):
        build_features(value)


@pytest.mark.parametrize("index", [
    pd.RangeIndex(2), pd.Index(["2000-01-03", "2000-01-04"]),
    pd.to_datetime(["2000-01-04", "2000-01-03"]),
    pd.to_datetime(["2000-01-03", "2000-01-03"]),
    pd.to_datetime(["2000-01-03", None]),
    pd.date_range("2000-01-03", periods=2, tz="UTC"),
    pd.to_datetime(["2000-01-03 12:00", "2000-01-04 12:00"]),
])
def test_invalid_session_index(index):
    with pytest.raises(ValueError, match="DatetimeIndex"):
        build_features(pd.Series([.01, .02], index=index))


def test_nullable_numeric_and_unusual_valid_sessions():
    x = pd.Series([pd.NA] + [.01]*21, dtype="Float64",
                  index=pd.date_range("2000-01-03", periods=22, freq="3D", name="session"))
    pd.testing.assert_frame_equal(build_features(x), build_features(x.astype(float)))
    assert build_features(x).index.name == "session"


@pytest.mark.parametrize("values", [[1e200]*20, [1e154]*20, [1e-200]*20,
                                     [.01]*20+[1e200], [.01]*20+[1e-200],
                                     [1e-160]*20])
def test_detected_overflow_and_underflow_fail(values):
    with np.errstate(all="raise"), pytest.raises(ValueError, match="Numerical"):
        build_features(history(values))


@pytest.mark.parametrize("bad", [-1., np.inf, -np.inf, np.nan])
def test_invalid_calculated_seed_is_not_warmup(monkeypatch, bad):
    monkeypatch.setattr(np, "mean", lambda *args, **kwargs: bad)
    with pytest.raises(ValueError, match="variance"):
        build_features(history([.01]*20))


def test_invalid_calculated_volatility_is_not_warmup(monkeypatch):
    monkeypatch.setattr(np, "sqrt", lambda values: np.full(len(values), np.nan))
    with pytest.raises(ValueError, match="ewma_volatility"):
        build_features(history([.01]*20))


def test_invalid_calculated_rolling_mean_is_not_warmup(monkeypatch):
    from pandas.core.window.rolling import Rolling
    monkeypatch.setattr(Rolling, "mean", lambda self: pd.Series(np.nan, index=self.obj.index))
    with pytest.raises(ValueError, match="mean_5_days"):
        build_features(history([.01]*5))


def test_zero_history_diagnostics_retain_rows():
    result = build_features(history([np.nan]+[0.]*40))
    original = result.copy(deep=True)
    masks = feature_diagnostics(result)
    assert masks.columns.tolist() == ["zero_volatility", "feature_eligible"]
    assert masks.dtypes.tolist() == [bool, bool]
    assert not masks.iloc[:20].any().any()
    assert masks.zero_volatility.iloc[20:].all()
    assert not masks.feature_eligible.any()
    pd.testing.assert_frame_equal(result, original)
    masks.iloc[:, :] = True
    pd.testing.assert_frame_equal(result, original)


@pytest.mark.parametrize("kind", ["extra", "order", "inf", "negative", "type", "index"])
def test_diagnostics_reject_invalid_frame(kind):
    f = build_features(history([.01]*22))
    if kind == "extra":
        f["target"] = 1
    elif kind == "order":
        f = f.iloc[:, ::-1]
    elif kind == "inf":
        f.iloc[20, 0] = np.inf
    elif kind == "negative":
        f.iloc[20, 3] = -.01
    elif kind == "type":
        f = f.astype(str)
    else:
        f = f.reset_index(drop=True)
    with pytest.raises(ValueError):
        feature_diagnostics(f)
