# Consolidated technical verification

## Scope and evidence

The completed implementation was checked using separate numerical references and
automated tests. This is independent numerical verification, not independent human
peer review. Evidence covers synthetic implementations and single-window models;
formal empirical evaluation and complete monthly causality are not implemented.

Synthetic generation checks include deterministic innovations, exact recursions,
seed reproducibility, N returns/N+1 prices, price reconstruction, conditional AR-
GARCH truth, schema/calendar validation, source/configuration hashes, refused
output overwrites and corrupt-byte rejection. Synthetic truth remains separate
from production model interfaces. Empirical reads fail before file access.

Return checks reconstruct log ratios and compare against generated returns,
verify next-session target shifts, zero-event classification and terminal missing
outcomes. Feature references use scalar sums, 50-digit Decimal EWMA and expanded
geometric weights, with deterministic zero/short/extreme histories. Historical
frequency agrees exactly with independent integer running counts, including zero
returns and the final forecast without an observed outcome.

Logistic checks independently verify population standardization, sigmoid
probabilities, L2 objective/gradient and separate optimization. Accepted solver
settings are lbfgs/max_iter=1000/tol=1e-9. The audit gradient threshold is 1e-7.
Some separate trust-exact optimizations returned unsuccessful statuses despite
objective/gradient/parameter agreement; these remain numerical limitations and
are not relabeled as optimizer successes. No automatic retries occur.

Gaussian checks independently reconstruct OLS coefficients, fitted predictions,
residual orthogonality, objectives, raw volatility and normal probabilities. Maximum
independent CDF discrepancy across the six fitting-capable diagnostic bundles was
2.78e-16. S1/S2 centered designs retain rank four and augmented condition numbers
approximately 2.0648 and 2.0375; full-rank predictions agree with NumPy OLS.

## Rank investigation

The locked dense solver's relative 1e-6 singular cutoff can lose directions retained
by NumPy's default cutoff. A mathematically full-rank near-collinear fixture showed
a materially different residual objective. Primary fitting now rejects rank below
four and reports numerical diagnostics. This is a conservative failure policy,
not a claim that minimum-norm deficient OLS is mathematically invalid. No arbitrary
condition threshold, Ridge, feature removal or fallback was added. Retained full-rank
ill-conditioned designs are tested and allowed. S3.1 becomes diagnostic-only;
five frozen datasets remain primary-capable. The short shared-history window is
also diagnostic-only with explicit primary rejection coverage.

## Causality and reproducibility

Training selection uses target availability rather than origin alone. S1/S2 each
use 4,152 training rows and 22 January prediction targets. Future price/outcome and
predictor perturbations preserve earlier features and predictions. Appending
forecast rows does not mutate fitted state. Forecasting requires neither outcomes,
truth nor data loading. Diagnostic-only fitted pairs cannot enter canonical Gaussian
prediction. Full monthly scheduling/failure handling remains outside tested scope.

The internal closure preserved all 32 historical data/truth/manifest/receipt hashes,
original sources, protocol and lockfile. Those restricted histories and generated
files are excluded here. This publication preserves executable source semantics:
comments/docstrings and explicit descriptive messages were revised for presentation;
calculations and safeguards are equivalent. Frozen configurations and dependency
versions are preserved. Tests tied to private archives were adapted to scalar or
direct-library references; historical preservation checks remain internal. Three
fresh-kernel demonstration checks replace repeated historical notebook executions.
Publication and internal suites are reported separately and are not identical.

## Regression

Internal closure: **723 passed in 157.19s**, zero warnings/failures/skips; byte
compilation passed. This includes the prior 712 cases and 11 additional rank-policy
cases. The original 119 Gaussian cases retain mathematical and edge-case coverage.

Publication validation: **717 passed in 115.86s**, zero warnings/failures/skips.
All three demonstrations executed successfully in fresh publication kernels.
Compilation passed. A separate frozen-lock environment was installed and all 16
regenerated synthetic price/truth files matched historical bytes.
The complete 70-file allowlist passed source-equivalence, conversational-reference,
credential, absolute-path, restricted-file and output-free notebook audits.
Four private archive-preservation cases remain internal; five historical notebook
executions were replaced by three clean fresh-kernel checks (net six fewer tests).
All mathematical unit and independent-reference cases are retained; only the
protocol-PDF copy check is replaced by configuration-baseline equality.

## Interpretation limits

Finite synthetic fixtures cannot guarantee robustness on every future window.
Conditional normality and EWMA are assumptions; estimates are plug-in and full
parameter uncertainty is not propagated. Workflow safeguards are not security
boundaries. No empirical provider or faculty access authorization exists. No
empirical predictive superiority, significant comparison or calibration advantage
has been established. Evaluation, recalibration and inference modules are explicit
unimplemented interfaces.
