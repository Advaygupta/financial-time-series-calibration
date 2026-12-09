"""Block 2 returns and targets, independently verified before migration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import validate_prices


def build_targets(prices: pd.DataFrame) -> pd.DataFrame:
    """Preserve price rows/index; align outcomes to the next observed session.

    Inputs follow ``validate_prices``; calendar completeness belongs to ingestion.
    Returns are unscaled natural logarithms. Initial realized return and final
    outcomes remain missing. Ratio/log and shift operations retain their validated indexing;
    non-finite calculated returns fail instead of being repaired or filtered.
    """
    df = validate_prices(prices)
    # Pandas division may not raise under np.errstate; check its result explicitly.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        df["log_return"] = np.log(df["adjusted_close"] / df["adjusted_close"].shift(1))
    if not np.isfinite(df["log_return"].iloc[1:].to_numpy()).all():
        raise ValueError("Non-finite calculated log returns (price ratio overflow/underflow)")

    df["origin"] = df["trading_date"]
    df["target_date"] = df["origin"].shift(-1)
    df["target_return"] = df["log_return"].shift(-1)
    df["target_binary"] = (
        (df["target_return"] > 0).where(df["target_return"].notna()).astype("Int64")
    )
    return df
