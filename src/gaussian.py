"""Verified Block 6 OLS mean, original EWMA scale and Gaussian CDF."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from scipy.stats import norm
from .features import FEATURE_COLUMNS, _real_numeric, _validate_session_index


class GaussianRankError(ValueError):
    """Primary fitting failure with serializable numerical-rank diagnostics."""
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(
            f"Full numerical Gaussian predictor rank required: rank={diagnostics['centered_feature_rank']}, "
            f"required=4, samples={diagnostics['training_observations']}, "
            f"relative_cutoff={diagnostics['dense_relative_singular_cutoff']}"
        )


def _features(frame):
    if not isinstance(frame,pd.DataFrame) or list(frame.columns)!=list(FEATURE_COLUMNS):
        raise ValueError("Exactly the four frozen ordered predictors are required")
    _validate_session_index(frame.index)
    if not all(_real_numeric(frame[c]) for c in FEATURE_COLUMNS):
        raise ValueError("Real numeric predictors required")
    a=frame.to_numpy(dtype=float,na_value=np.nan,copy=True)
    if not np.isfinite(a).all() or np.any(a[:,3]<=0):
        raise ValueError("Eligible features require finite values and positive raw volatility")
    return a


def _state(scaler):
    return tuple(np.array(v,copy=True) for v in (scaler.mean_,scaler.var_,scaler.scale_,scaler.n_samples_seen_))


def _transform(frame,scaler):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',RuntimeWarning)
            a=scaler.transform(frame)
    except (RuntimeWarning,FloatingPointError) as exc:
        raise ValueError("Numerical standardization failure; no fallback") from exc
    if np.shape(a)!=(len(frame),4) or not np.isfinite(a).all():
        raise ValueError("Nonfinite or invalid standardized predictors")
    return a


def _fitted(scaler,model):
    if not isinstance(scaler,StandardScaler) or not isinstance(model,LinearRegression):
        raise ValueError("Canonical fitted StandardScaler/LinearRegression pair required")
    try:
        check_is_fitted(scaler,['mean_','var_','scale_','feature_names_in_','n_features_in_','n_samples_seen_'])
        check_is_fitted(model,['coef_','intercept_','rank_','singular_','n_features_in_'])
    except (NotFittedError,TypeError) as exc:
        raise ValueError("Unfitted Gaussian scaler or model") from exc
    n=getattr(model,'_gaussian_n_training',None)
    if (type(n) is not int or n<1 or scaler.n_features_in_!=4 or model.n_features_in_!=4
            or tuple(scaler.feature_names_in_)!=FEATURE_COLUMNS
            or not scaler.with_mean or not scaler.with_std
            or not model.fit_intercept or model.positive or model.tol!=1e-6
            or np.shape(model.coef_)!=(4,) or np.shape(model.intercept_)!=()
            or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_)):
        raise ValueError("Incompatible Gaussian fitted configuration, dimensions or parameters")
    for a in (scaler.mean_,scaler.var_,scaler.scale_):
        if np.shape(a)!=(4,) or not np.isfinite(a).all(): raise ValueError("Invalid fitted scaler parameters")
    if np.any(scaler.var_<0) or np.any(scaler.scale_<=0): raise ValueError("Invalid fitted variance/scale")
    if (not isinstance(model.rank_,(int,np.integer)) or model.rank_!=4 or n<5
            or np.shape(model.singular_)!=(min(n,4),) or not np.isfinite(model.singular_).all()
            or np.any(model.singular_<0)):
        raise ValueError("Invalid numerical rank or singular values")
    recorded=getattr(model,'_gaussian_scaler_state',None)
    if (recorded is None or len(recorded)!=4
            or not all(np.array_equal(a,b) for a,b in zip(recorded,_state(scaler)))):
        raise ValueError("Scaler does not match this canonical model's training state")


def fit_gaussian(X_train:pd.DataFrame,y_train:pd.Series):
    """Fit the specified StandardScaler -> unweighted LinearRegression sequence.

    Supply observed continuous next-return targets, unscaled, with identical X/y
    indices. Select availability by target date outside the estimator. Any finite
    target signs/constant targets are allowed. Empty training fails. The locked
    dense SVD cutoff is the library default tol=1e-6. Primary fits require all four
    centered predictor directions to have full numerical rank. Deficient fits raise
    GaussianRankError with diagnostics; no Ridge, feature removal, retry or fallback.
    """
    _features(X_train)
    if X_train.empty: raise ValueError("Empty Gaussian training data")
    if (not isinstance(y_train,pd.Series) or not _real_numeric(y_train)
            or not y_train.index.equals(X_train.index) or y_train.isna().any()):
        raise ValueError("Real continuous targets with exactly matching X/y indices required")
    y=y_train.to_numpy(dtype=float,na_value=np.nan)
    if not np.isfinite(y).all(): raise ValueError("Finite continuous training targets required")
    scaler=StandardScaler()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',RuntimeWarning)
            scaler.fit(X_train)
        X_fitted=_transform(X_train,scaler)
        model=LinearRegression(fit_intercept=True)
        with warnings.catch_warnings():
            warnings.simplefilter('error',RuntimeWarning)
            model.fit(X_fitted,y_train)
    except (RuntimeWarning,FloatingPointError,np.linalg.LinAlgError) as exc:
        raise ValueError("Numerical Gaussian fitting failure; no retry or fallback") from exc
    model._gaussian_scaler_state=_state(scaler)
    model._gaussian_n_training=len(X_train)
    model._gaussian_numerics={'solver':'scipy.linalg.lstsq / gelsd',
                             'dense_relative_singular_cutoff':model.tol,
                             'centered_feature_rank':int(model.rank_),
                             'rank_deficient':bool(model.rank_<4),
                             'underdetermined':bool(len(X_train)<5),
                             'rank_policy':'require full centered numerical rank four',
                             'training_observations':len(X_train),
                             'feature_names':list(FEATURE_COLUMNS),
                             'singular_values':model.singular_.tolist(),
                             'absolute_singular_cutoff':float(model.tol*model.singular_[0])}
    if model.rank_<4:
        raise GaussianRankError(dict(model._gaussian_numerics))
    _fitted(scaler,model)
    return scaler,model


def gaussian_components(X_pred:pd.DataFrame,scaler,model)->pd.DataFrame:
    """Same-index mean, raw EWMA standard deviation, ratio and raw p_G diagnostics.

    No outcomes, loading, refitting, clipping, floor or recalibration. Empty valid
    predictors return empty float64 columns after fitted-state checks. Detected
    ratio overflow/inexact underflow fails; finite extreme ratios may legitimately
    yield CDF endpoints 0/1. Constant mean zero yields exactly .5 at positive scale.
    """
    raw=_features(X_pred);_fitted(scaler,model)
    columns=['conditional_mean','ewma_volatility','mean_to_volatility','p_G']
    if X_pred.empty: return pd.DataFrame(index=X_pred.index,columns=columns,dtype='float64')
    transformed=_transform(X_pred,scaler)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',RuntimeWarning)
            mean=np.asarray(model.predict(transformed))
    except (RuntimeWarning,FloatingPointError) as exc:
        raise ValueError("Numerical conditional-mean prediction failure") from exc
    if mean.shape!=(len(X_pred),) or not np.issubdtype(mean.dtype,np.floating) or not np.isfinite(mean).all():
        raise ValueError("Nonfinite or invalid predicted conditional means")
    try:
        with np.errstate(over='raise',under='raise',divide='raise',invalid='raise'):
            ratio=np.divide(mean,raw[:,3])
    except FloatingPointError as exc:
        raise ValueError("Mean/volatility arithmetic overflow, underflow or invalid ratio") from exc
    if not np.isfinite(ratio).all(): raise ValueError("Nonfinite mean/volatility ratio")
    # CDF tail rounding to 0 or 1 is permitted after a valid finite ratio.
    with np.errstate(under='ignore'):
        probability=np.asarray(norm.cdf(ratio))
    if (probability.shape!=(len(X_pred),) or not np.issubdtype(probability.dtype,np.floating)
            or not np.isfinite(probability).all() or np.any(probability<0) or np.any(probability>1)):
        raise ValueError("Invalid Gaussian probabilities")
    return pd.DataFrame(dict(zip(columns,[mean,raw[:,3],ratio,probability])),index=X_pred.index,dtype='float64')


def forecast_gaussian(X_pred:pd.DataFrame,scaler,model)->pd.Series:
    """Return raw same-index float64 p_G using the fitted mean and raw EWMA scale."""
    return gaussian_components(X_pred,scaler,model)['p_G']


def fit_predict_gaussian(training_features:pd.DataFrame,training_returns:pd.Series,
                         forecast_features:pd.DataFrame,volatility:pd.Series)->pd.DataFrame:
    """Scaffold compatibility wrapper; supplied volatility must exactly match raw X.

    Returns gaussian_components. Separate fit/forecast are canonical; the redundant
    scaffold volatility argument cannot override the accepted EWMA predictor.
    """
    _features(forecast_features)
    if (not isinstance(volatility,pd.Series) or not _real_numeric(volatility)
            or not volatility.index.equals(forecast_features.index)
            or not np.array_equal(volatility.to_numpy(dtype=float,na_value=np.nan),
                                  forecast_features.ewma_volatility.to_numpy(dtype=float,na_value=np.nan))):
        raise ValueError("Supplied volatility must equal same-index original EWMA standard deviation")
    scaler,model=fit_gaussian(training_features,training_returns)
    return gaussian_components(forecast_features,scaler,model)
