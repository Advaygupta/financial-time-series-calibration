"""Block 4 historical frequency, independently verified before migration."""
from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_historical(realized_returns: pd.Series) -> pd.Series:
    """Return same-index float64 ``p_H`` using all realized returns through origin.

    Real numeric Series and date-only, timezone-free, unique ascending session
    index follow the Block 3 synthetic input contract. Accept empty history and
    one optional initial NaN; reject internal missing returns and infinities.
    Initial unavailable probability remains NaN. Zero returns count in the
    denominator, and raw probabilities 0/1 remain valid. The specified expanding
    mean of strict-positive indicators is preserved without shifting, smoothing,
    clipping, eligibility filtering or partition resets. Compute continuous
    history before slicing partitions; final common eligibility belongs to Block 7.
    """
    if (not isinstance(realized_returns, pd.Series)
            or not pd.api.types.is_numeric_dtype(realized_returns)
            or pd.api.types.is_bool_dtype(realized_returns)
            or pd.api.types.is_complex_dtype(realized_returns)):
        raise ValueError("A real numeric return Series is required")
    index = realized_returns.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is not None
            or index.hasnans or not index.is_unique or not index.is_monotonic_increasing
            or not index.equals(index.normalize())):
        raise ValueError("Unique ascending timezone-free date-only DatetimeIndex required")
    values = realized_returns.to_numpy(dtype=float, na_value=np.nan, copy=True)
    start = int(len(values) > 0 and np.isnan(values[0]))
    if not np.isfinite(values[start:]).all():
        raise ValueError("Returns must be finite after the optional initial NaN")
    returns = pd.Series(values, index=index)
    positive_returns = (returns > 0).astype(float).where(returns.notna())
    historical_probabilities = positive_returns.expanding().mean().rename("p_H")
    available = historical_probabilities.to_numpy()[start:]
    if (not historical_probabilities.iloc[:start].isna().all()
            or not np.isfinite(available).all()
            or (available < 0).any() or (available > 1).any()):
        raise ValueError("Invalid calculated historical probabilities")
    return historical_probabilities
