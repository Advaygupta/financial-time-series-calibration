# Research progress - 9 December 2026

Advay Gupta, Indian Institute of Technology Madras. Supervisor: Prof. Neelesh S.
Upadhye. This is a preliminary technical progress record, not faculty endorsement.
The objective is to compare distribution-derived and direct binary probabilities
and investigate calibration and uncertainty under the finalized chronological design.

Completed: reproducible IID Gaussian and AR-GARCH synthetic generation; manifest-
bound ingestion; aligned log returns and next-session events; four causal features
and EWMA; historical frequency; standardized L2 logistic and OLS/EWMA Gaussian
single-window forecasting. Monthly evaluation and subsequent inference remain planned.

Independent verification uses scalar integer references, high-precision Decimal
EWMA, separate sigmoid/normal-CDF reconstruction, optimization audits, NumPy OLS,
residual conditions and future-perturbation checks. Internal final regression:
723 passed in 157.19s, zero warnings/failures/skips; compilation passed. The separate
publication suite passed 717 tests in 115.86s with zero warnings/failures/skips,
including all three fresh-kernel demonstrations; compilation passed. Details and
publication-specific structural adaptations appear in VERIFICATION_REPORT.md.

The dense OLS investigation found that cutoff 1e-6 can discard mathematically
nonzero near-collinear directions. Primary fits now require centered numerical
rank four, with explicit diagnostic failures and no model substitution. Five frozen
bundles satisfy primary fitting; deficient cases remain diagnostic references.
Full-rank S1/S2 coefficients and forecasts are unchanged. Future empirical windows
may fail this policy; monthly handling remains unimplemented.

S1 has constant theoretical conditional probability 0.5199388058383725. Finite-sample
parameter estimates and predicted probabilities vary. Historical frequencies match
integer counts exactly, while logistic/Gaussian probabilities match independent
reconstruction. S2 has an autoregressive conditional mean and changing GARCH
volatility; fitted EWMA is an estimator, not the true GARCH state.

Previously verified January 2009 S2 diagnostics use only 22 observations:

| Synthetic diagnostic | Correlation with known truth |
|---|---:|
| Logistic probabilities | 0.9665950165 |
| Gaussian probabilities | 0.9841199009 |
| Gaussian conditional means | 0.9841824376 |
| EWMA conditional volatility | 0.9404742522 |

These figures were checked against accepted numerical evidence. They are preliminary
synthetic diagnostics, not calibration comparisons, hypothesis tests or empirical
performance findings. No formal comparative experiment was added for publication.

Limitations include the normal conditional assumption, EWMA approximation, plug-in
estimation and incomplete propagation of parameter uncertainty. Synthetic verification
establishes implementation correctness in tested scope, not predictive superiority.

Next stages are monthly expanding-window evaluation, out-of-sample recalibration,
common-sample scoring/calibration diagnostics and paired moving-block inference.
No empirical provider is approved, no faculty data-access authorization is recorded,
and no held-out empirical data has been accessed. Necessary review and permissions
must precede empirical analysis. No dependent evaluation implementation has begun.
