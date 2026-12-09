"""Block 3 rolling means and manual EWMA, with defensive interfaces."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ("latest_return", "mean_5_days", "mean_20_days", "ewma_volatility")


def _validate_session_index(index: pd.Index) -> None:
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is not None
            or index.hasnans or not index.is_unique or not index.is_monotonic_increasing
            or not index.equals(index.normalize())):
        raise ValueError("Unique ascending timezone-free date-only DatetimeIndex required")


def _real_numeric(values: pd.Series) -> bool:
    return (pd.api.types.is_numeric_dtype(values)
            and not pd.api.types.is_bool_dtype(values)
            and not pd.api.types.is_complex_dtype(values))


def build_features(returns: pd.Series) -> pd.DataFrame:
    """Four daily decimal predictors at each origin, preserving all rows/index.

    Supply a real numeric Series indexed by validated session dates, either fully
    observed or with exactly one optional initial missing return. No internal
    missing values, infinities, sorting, filling, clipping or calendar inference.
    Empty/short histories retain unavailable features as NaN. The twentieth valid
    return seeds next-day variance; later rows use the specified manual recursion.
    Compute the whole historical series before partitioning; a suffix alone has
    no state-continuation contract.

    Float64 overflow, detected EWMA underflow and invalid calculations raise
    ValueError without repair. Warm-up NaNs and exact zero variance are retained.
    Empirical missing-history policy and final outcome eligibility are unresolved.
    """
    if not isinstance(returns, pd.Series) or not _real_numeric(returns):
        raise ValueError("A real numeric return Series is required")
    _validate_session_index(returns.index)
    values = returns.to_numpy(dtype=float, na_value=np.nan, copy=True)
    start = int(len(values) > 0 and np.isnan(values[0]))
    if not np.isfinite(values[start:]).all():
        raise ValueError("Returns must be finite after the optional initial NaN")
    series = pd.Series(values, index=returns.index)
    features = pd.DataFrame(index=returns.index)
    seed_position = start + 19
    try:
        with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
            features["latest_return"] = series
            features["mean_5_days"] = series.rolling(window=5).mean()
            features["mean_20_days"] = series.rolling(window=20).mean()
            ewma_variance = np.full(len(values), np.nan)
            if len(values) > seed_position:
                ewma_variance[seed_position] = np.mean(values[start:seed_position + 1]**2)
                for i in range(seed_position + 1, len(values)):
                    ewma_variance[i] = (
                        0.94 * ewma_variance[i - 1] + 0.06 * values[i]**2
                    )
            initialized = ewma_variance[seed_position:]
            if not np.isfinite(initialized).all() or (initialized < 0).any():
                raise ValueError("Negative or non-finite calculated EWMA variance")
            features["ewma_volatility"] = np.sqrt(ewma_variance)
    except FloatingPointError as exc:
        raise ValueError("Numerical overflow, underflow or invalid feature calculation") from exc
    # Pandas' rolling backend need not obey NumPy error settings. Check expected
    # availability explicitly so an unexpected NaN is never treated as warm-up.
    for column, first in zip(FEATURE_COLUMNS, (start, start + 4, seed_position, seed_position)):
        output = features[column].to_numpy()
        if not np.isnan(output[:first]).all() or not np.isfinite(output[first:]).all():
            raise ValueError(f"Unexpected non-finite calculated feature: {column}")
    return features


def feature_diagnostics(features: pd.DataFrame) -> pd.DataFrame:
    """Separate bool masks; never remove zero-volatility or warm-up rows.

    ``feature_eligible`` means four finite predictors and strictly positive
    volatility. It does not assess forecasts or outcomes (Block 7).
    """
    if not isinstance(features, pd.DataFrame) or list(features.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Exactly the four ordered predictor columns are required")
    _validate_session_index(features.index)
    if not all(_real_numeric(features[c]) for c in FEATURE_COLUMNS):
        raise ValueError("Real numeric features required")
    values = features.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or (values[:, 3] < 0).any():
        raise ValueError("Infinite feature or negative volatility")
    return pd.DataFrame({
        "zero_volatility": values[:, 3] == 0,
        "feature_eligible": np.isfinite(values).all(axis=1) & (values[:, 3] > 0),
    }, index=features.index)
