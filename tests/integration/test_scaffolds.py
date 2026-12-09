import importlib
import json
import subprocess
import sys
from pathlib import Path
import pytest
from src.data import load_prices
from src.utils.configuration import project_root


def test_portable_notebook_import(tmp_path):
    command = [sys.executable, '-c', 'from src.utils.configuration import load_protocol; assert load_protocol()["instrument"] == "SPY"']
    for cwd in (project_root() / 'notebooks', tmp_path):
        subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)


def test_ingestion_denies_empirical_and_unbound_synthetic_before_io(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Unexpected dataset access')
    monkeypatch.setattr(Path, 'open', forbidden)
    with pytest.raises(PermissionError):
        load_prices('nonexistent.csv', dataset_type='empirical', requested_start='2016-01-01', requested_end='2025-12-31')
    with pytest.raises(ValueError, match='manifest'):
        load_prices('nonexistent.csv', dataset_type='synthetic', requested_start='2016-01-01', requested_end='2025-12-31')


@pytest.mark.parametrize('module,function,args', [
    ('features', 'build_features', [None]),
    ('baseline', 'forecast_historical', [None]),
    ('logistic', 'fit_predict_logistic', [None] * 3),
    ('gaussian', 'fit_predict_gaussian', [None] * 4),
    ('walk_forward', 'run_walk_forward', [None] * 3),
    ('recalibration', 'fit_recalibrator', [None] * 2),
    ('metrics', 'evaluate_forecasts', [None]),
    ('calibration', 'calibration_diagnostics', [None] * 2),
    ('bootstrap', 'paired_moving_block_bootstrap', [None] * 3),
    ('inference', 'summarize_inference', [None] * 2),
])
def test_statistical_scaffolds_fail_explicitly(module, function, args):
    with pytest.raises(ValueError if module in ('features', 'baseline', 'logistic', 'gaussian') else NotImplementedError):
        getattr(importlib.import_module(f'src.{module}'), function)(*args)


def test_notebook_structure_and_future_scaffolds():
    import nbformat
    notebooks=list((project_root()/"notebooks").glob("*.ipynb"))
    assert len(notebooks)==3
    for path in notebooks:
        notebook=nbformat.read(path,as_version=4);nbformat.validate(notebook)
        assert notebook.cells[0].cell_type=="markdown"
        for cell in notebook.cells:
            if cell.cell_type=="code": assert cell.execution_count is None and not cell.outputs


def test_targets_reject_invalid_input_after_block2_integration():
    # Replaces the completed target module's former NotImplementedError case.
    from src.targets import build_targets
    with pytest.raises(ValueError):
        build_targets(None)
