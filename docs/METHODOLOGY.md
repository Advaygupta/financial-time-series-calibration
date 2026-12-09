# Methodology

## Implemented definitions and information timing

For validated adjusted prices, r_t = log(P_t/P_(t-1)); returns are decimal natural
log units. The event at origin t is Y_(t+1) = 1{r_(t+1) > 0}; zero is non-positive.
The target is the next validated trading session, not the next calendar day.
Initial realized return and terminal outcomes remain missing. Forecasts carry the
origin and target date separately. Predictors use observations through t; training
outcomes must have target dates no later than t. Truth is excluded from model inputs.

The predetermined predictors are r_t, mean(r_(t-4),...,r_t),
mean(r_(t-19),...,r_t), and sigma_(t+1|t). The first EWMA forecast variance is
v_(21|20) = sum_(i=1)^20 r_i^2 / 20. Subsequently,
v_(t+1|t) = 0.94 v_(t|t-1) + 0.06 r_t^2, with sigma = sqrt(v).
This is an uncentered squared-return recursion. It is computed across the full
history without resetting at partitions. Warm-up values remain unavailable;
exact zero volatility is flagged and excluded across models. No floor or fallback
is used. Negative/nonfinite variance and detected arithmetic overflow/underflow fail.

The historical estimator is H_t = sum_(s<=t) 1{r_s>0}/n_t over observed returns,
updated daily. Zero returns count in the denominator. This estimator uses all
available return history and is not restricted to feature-eligible rows.

## Implemented single-window models

For each fitted window, z_j = (x_j-training mean_j)/training population sd_j.
StandardScaler uses ddof=0 and the library's constant-feature handling. Scalers
are fitted only on training predictors. L2 logistic regression gives
p_L = sigmoid(b + z' beta), with C=1, intercept and no class weighting, resampling
or hyperparameter search. Locked numerical settings are lbfgs, max_iter=1000 and
tol=1e-9. The summed negative log likelihood plus ||beta||^2/(2C), with an
unpenalized intercept, describes its objective. Production convergence is required;
a mean-gradient infinity norm threshold 1e-7 is an independent audit criterion.

The Gaussian conditional mean is mu_(t+1|t) = a + z_t' gamma from unweighted OLS
of continuous next-session returns, with an intercept and the same four predictors.
The plug-in conditional law uses Normal(mu, sigma_(t+1|t)^2), so
p_G = Phi(mu_(t+1|t)/sigma_(t+1|t)). Volatility is the original raw EWMA predictor,
not its standardized value or a residual standard deviation. Raw CDF endpoints
are allowed. The model does not propagate parameter-estimation uncertainty.

The locked dense LinearRegression solver uses scipy.linalg.lstsq/gelsd with relative
singular-value cutoff 1e-6. Primary fitting requires rank four of the centered
standardized predictor matrix. Rank loss, including underdetermined designs, raises
GaussianRankError with sample size, rank, singular values and cutoffs. No Ridge,
feature removal, arbitrary condition-number threshold, retry or fallback occurs.
Exact mathematical deficiency and cutoff-induced numerical deficiency are distinct;
ill-conditioning is permitted if numerical rank stays four. Test-only permissive
library fits assess deficient least-squares solutions but cannot enter primary
forecasting. Future windows are not guaranteed to satisfy this rank requirement.

## Planned chronological experiment

The finalized design concerns SPY from its earliest available 1993 trading date
through 2025. Partitions are by target date: initial training 1993-2008,
calibration 2009-2015 and final testing 2016-2025. No empirical access is enabled.
Expanding windows refit monthly before the first target session; predictors update
daily while parameters remain fixed between refits. A common eligible ledger must
align models and document exclusions. Monthly fit-failure handling is not implemented;
failed windows must not be silently skipped or replaced.

Two-parameter unregularized logistic recalibration of log odds is planned for raw
L and G probabilities, using only chronological out-of-sample calibration forecasts.
Recalibrators are frozen during testing. Identifiability, outcome variation,
complete/quasi separation and convergence must be checked; no fallback is specified.
Clipping epsilon 1e-12 applies only where logarithms/log odds require it.

The primary paired estimand is mean log loss(G) minus mean log loss(L), with a
two-sided zero-mean null. Secondary comparisons are G-H, L-H, G-Cal-G and L-Cal-L.
Brier score and ROC AUC are supplementary. Calibration analyses will use five
model-specific quantile bins fixed from calibration forecasts, collapsing duplicate
boundaries, with reliability diagrams and joint intercept/slope diagnostics.
Log-loss improvement alone does not establish better calibration.

Planned paired moving-block bootstrap uses 20,000 replicates, primary length 20
and sensitivity lengths 5,10,60, all overlapping blocks, sampling with replacement
and truncation to the original eligible sample size. All models share sampled
indices. Models, recalibrators and bins are not refitted. Percentile intervals are
95% primary and 98.75% secondary (four-comparison Bonferroni). Calibration-error
intervals are approximate diagnostics; full estimation uncertainty is not covered.

These evaluation and inference procedures are specifications, not implemented
results. Open issues include empirical missing-history policy, recalibration
numerics, common eligibility and provider/faculty permissions. Distributional and
EWMA assumptions, finite-sample estimation and conditional bootstrap limitations
remain material. No empirical or superiority claim follows from synthetic checks.
