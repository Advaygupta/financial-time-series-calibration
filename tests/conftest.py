"""Block 2 snapshot fixtures: reuse local Block 1 bundles, never empirical data."""
import json

import pandas as pd
import pytest

from src.data import load_prices, save_synthetic
from src.synthetic import generate_dataset
from src.utils.configuration import project_root
from src.utils.hashing import file_sha256
from src.utils.manifests import read_manifest


TARGET_DATASETS = ("S1", "S2", "S3.1", "S3.2", "S3.3", "S3.6", "S3.8a", "S3.8b")


@pytest.fixture(scope="session")
def target_snapshot_root(tmp_path_factory):
    root = project_root()
    # A clean checkout has no ignored bundles. Reproduce them in pytest's temp
    # directory in that case; never replace a saved or partially present snapshot.
    if not (root / "data/synthetic/block1-v1").exists():
        root = tmp_path_factory.mktemp("block2-snapshots")
        for dataset_id in TARGET_DATASETS:
            save_synthetic(generate_dataset(dataset_id),
                           root / "data/synthetic/block1-v1" / dataset_id,
                           root / "data/manifests" / f"block1-{dataset_id}.json")
    return root


@pytest.fixture(scope="session")
def target_snapshots(target_snapshot_root):
    snapshots = {}
    for dataset_id in TARGET_DATASETS:
        directory = target_snapshot_root / "data/synthetic/block1-v1" / dataset_id
        manifest_path = target_snapshot_root / "data/manifests" / f"block1-{dataset_id}.json"
        manifest = read_manifest(manifest_path)
        prices = load_prices(directory / "prices.csv", dataset_type="synthetic",
                             requested_start=manifest["coverage_start"],
                             requested_end=manifest["coverage_end"], manifest_path=manifest_path)
        # Oracle data is loaded only by verification fixtures, after checking its
        # recorded artifact hash. It is never supplied to build_targets.
        receipt = json.loads((directory / "generation.json").read_text(encoding="utf8"))
        truth_record, = [a for a in receipt["artifacts"] if a["kind"] == "verification_only"]
        assert file_sha256(directory / "truth.csv") == truth_record["sha256"]
        truth = pd.read_csv(directory / "truth.csv", float_precision="round_trip",
                            parse_dates=["realization_date"])
        snapshots[dataset_id] = (prices, truth)
    return snapshots
