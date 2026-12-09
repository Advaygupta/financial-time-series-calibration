"""Notebook execution, ingestion integration and preserved-source equivalence."""
import asyncio
import json
import sys

import pandas as pd
import pytest

from src.targets import build_targets
from src.utils.configuration import project_root

IDS = ("S1", "S2", "S3.1", "S3.2", "S3.3", "S3.6", "S3.8a", "S3.8b")


@pytest.mark.parametrize("dataset_id", IDS)
def test_ingested_target_alignment(target_snapshots,dataset_id):
    import numpy as np
    prices,truth=target_snapshots[dataset_id]; actual=build_targets(prices)
    np.testing.assert_allclose(actual.log_return.iloc[1:],truth.generated_return,rtol=0,atol=3e-15)
    pd.testing.assert_series_equal(actual.target_return.iloc[:-1].reset_index(drop=True),actual.log_return.iloc[1:].reset_index(drop=True),check_names=False,check_exact=True)
    np.testing.assert_array_equal(actual.target_binary.iloc[:-1].astype(int),truth.generated_return.to_numpy()>0)
    assert pd.isna(actual.target_return.iloc[-1]) and pd.isna(actual.target_binary.iloc[-1])
