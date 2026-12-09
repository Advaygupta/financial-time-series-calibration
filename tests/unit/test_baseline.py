"""Defensive Series contract and known small examples for the baseline."""
import numpy as np
import pandas as pd
import pytest

from src.baseline import forecast_historical


def history(values):
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values), name="origin"), dtype=float)


@pytest.mark.parametrize("values,expected", [
    ([], []), ([np.nan], [np.nan]), ([.01], [1.]), ([-.01], [0.]), ([0.], [0.]),
    ([np.nan, .01], [np.nan, 1.]), ([np.nan, -.01], [np.nan, 0.]),
    ([np.nan, 0.], [np.nan, 0.]), ([.01]*4, [1.]*4), ([-.01]*4, [0.]*4),
    ([0.]*4, [0.]*4), ([.01, -.01, .01, -.01], [1., .5, 2/3, .5]),
    ([np.nan, .01, -.01, 0.], [np.nan, 1., .5, 1/3]),
])
def test_known_examples_and_preservation(values, expected):
    x = history(values)
    before = x.copy(deep=True)
    result = forecast_historical(x)
    pd.testing.assert_series_equal(result, pd.Series(expected, index=x.index, dtype=float, name="p_H"), check_exact=True)
    pd.testing.assert_series_equal(x, before, check_exact=True)
    result.iloc[:] = .123
    pd.testing.assert_series_equal(x, before, check_exact=True)


@pytest.mark.parametrize("values", [[np.nan, np.nan], [0., np.nan], [np.inf], [-np.inf], [np.nan, .01, np.nan]])
def test_internal_missing_or_infinite_returns_fail(values):
    x = history(values)
    before = x.copy(deep=True)
    with pytest.raises(ValueError, match="finite"):
        forecast_historical(x)
    pd.testing.assert_series_equal(x, before)


@pytest.mark.parametrize("value", [None, [], pd.DataFrame(), pd.Series([True]), pd.Series([1j]), pd.Series([".01"])])
def test_invalid_numeric_or_container_type(value):
    with pytest.raises(ValueError, match="numeric"):
        forecast_historical(value)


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
        forecast_historical(pd.Series([.01, .02], index=index))


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_nullable_real_numeric_and_gapped_sessions(dtype):
    x = pd.Series([pd.NA, 1, -1, 0], dtype=dtype,
                  index=pd.date_range("2000-01-03", periods=4, freq="3D", name="session"))
    pd.testing.assert_series_equal(forecast_historical(x), forecast_historical(x.astype(float)), check_exact=True)


def test_finite_extremes_and_tiny_signs_without_magnitude_arithmetic():
    x = history([np.finfo(float).max, -np.finfo(float).max,
                 np.nextafter(0., 1.), -np.nextafter(0., 1.), 0.])
    with np.errstate(all="raise"):
        actual = forecast_historical(x)
    np.testing.assert_array_equal(actual, [1., .5, 2/3, .5, 2/5])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -.01, 1.01])
def test_invalid_calculated_probabilities_are_not_repaired(monkeypatch, bad):
    from pandas.core.window.expanding import Expanding
    monkeypatch.setattr(Expanding, "mean", lambda self: pd.Series(bad, index=self.obj.index))
    with pytest.raises(ValueError, match="calculated"):
        forecast_historical(history([.01, -.01]))
