# Calibration and Uncertainty Propagation in Financial Time-Series Prediction

Advay Gupta | Indian Institute of Technology Madras
Supervisor: Prof. Neelesh S. Upadhye

This research investigates positive next-session financial return probabilities,
comparing distribution-based forecasting with direct binary classification and
examining planned calibration and uncertainty analysis. Distributional assumptions
and serial dependence can affect probability quality even when point predictions
appear reasonable. The implementation is preliminary and has not received a claim
of faculty endorsement or empirical validation.

Implemented models are an expanding historical positive-return frequency, L2
logistic regression with four training-standardized predictors, and a conditional
Gaussian model combining an OLS mean with EWMA volatility. The Gaussian probability
is Phi(conditional mean / EWMA standard deviation). The common predictors are the
latest return, 5-day and 20-day means, and EWMA volatility.

## Status

Synthetic generation/ingestion, return/target indexing, features, EWMA and all three
single-window models are implemented and independently numerically verified.
Chronological monthly walk-forward evaluation, recalibration, scoring, calibration
diagnostics and bootstrap inference remain planned. Their modules deliberately
raise NotImplementedError. The January 2009 notebooks are fixed-model synthetic
demonstrations with 22 forecast targets, not completed walk-forward evaluation.

Verification uses deterministic edge fixtures, independent scalar/Decimal formulas,
separate optimization and least-squares references, and future-perturbation tests.
See [methodology](docs/METHODOLOGY.md), [progress](docs/PROGRESS_REPORT.md) and
[verification](docs/VERIFICATION_REPORT.md). Synthetic correctness does not establish
superior calibration or empirical forecasting performance.

## Reproduce

Python 3.12 and uv are required. From a fresh checkout:

```sh
uv sync --frozen --extra dev --extra docs
uv run python scripts/generate_synthetic.py
uv run python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3"
uv run jupyter lab
```

Open notebooks 00, 01 and 02 in order and select this environment's Python 3 kernel.
The generator refuses existing destinations. For a second run, retain the original
bundles or supply fresh `--data-root`, `--manifest-root` and `--inventory` paths;
the demonstrations expect the default generated tree. All generated files stay
ignored. The test fixture can independently regenerate missing synthetic bundles
in temporary storage.

```sh
uv run python -m pytest -q
uv run python -m compileall -q src tests scripts
```

The test suite includes execution of all three output-free notebooks from fresh
kernels. Setup uses the locked dependency versions without changing methodology.

## Structure

| Directory | Purpose |
|---|---|
| src/ | Validated research methods, safeguards and explicitly planned interfaces |
| configs/ | Frozen methodological baseline and synthetic specifications |
| scripts/ | Reproducible synthetic bundle generation |
| notebooks/ | Three clean synthetic demonstrations |
| tests/unit/ | Interfaces, edge cases and numerical contracts |
| tests/independent_verification/ | Separate mathematical references |
| tests/integration/ | Data/model integration, causality and fresh kernels |
| docs/ | Methodology, progress and consolidated verification |
| data/, artifacts/ | Empty tracked placeholders; generated contents ignored |

## Data restrictions and remaining work

No empirical prices, synthetic datasets, truth, manifests, receipts or generated
forecasts are distributed. There is no approved empirical provider or documented
faculty authorization for data access. Empirical ingestion fails closed, including
held-out test data. Workflow controls are not security boundaries. The original
protocol document is excluded because sharing permission has not been established;
the frozen configuration and methodological summary describe the research design.

Next work is monthly expanding-window forecasting with explicit failure handling,
chronological out-of-sample recalibration, paired scoring, calibration diagnostics
and moving-block bootstrap inference. Missing-history policy, remaining numerical
questions and empirical permissions require review before dependent analysis.
