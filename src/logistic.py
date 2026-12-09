"""Verified Block 5 scaler/logistic fit and raw single-window forecasts."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from .features import FEATURE_COLUMNS, _real_numeric, _validate_session_index


def _features(frame: pd.DataFrame) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame) or list(frame.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Exactly the four frozen predictor columns in order are required")
    _validate_session_index(frame.index)
    if not all(_real_numeric(frame[c]) for c in FEATURE_COLUMNS):
        raise ValueError("Real numeric predictors required; no boolean or complex values")
    values = frame.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("All supplied predictor rows must be finite and feature-eligible")
    if (values[:, 3] <= 0).any():
        raise ValueError("Feature-eligible rows require strictly positive volatility")
    return values


def _transform(frame, scaler):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            values = scaler.transform(frame)
    except (RuntimeWarning, FloatingPointError) as exc:
        raise ValueError("Numerical failure in standardization; no fallback") from exc
    if not np.isfinite(values).all():
        raise ValueError("Non-finite standardized predictors")
    return values


def _state(scaler):
    return tuple(np.array(v, copy=True) for v in
                 (scaler.mean_, scaler.var_, scaler.scale_, scaler.n_samples_seen_))


def _fitted(scaler, model):
    if not isinstance(scaler, StandardScaler) or not isinstance(model, LogisticRegression):
        raise ValueError("Compatible fitted StandardScaler and LogisticRegression required")
    try:
        check_is_fitted(scaler, ["mean_", "var_", "scale_", "n_features_in_", "feature_names_in_", "n_samples_seen_"])
        check_is_fitted(model, ["coef_", "intercept_", "classes_", "n_features_in_", "n_iter_"])
    except (NotFittedError, TypeError) as exc:
        raise ValueError("Unfitted scaler or logistic model") from exc
    if (scaler.n_features_in_ != 4 or model.n_features_in_ != 4
            or tuple(scaler.feature_names_in_) != FEATURE_COLUMNS
            or not scaler.with_mean or not scaler.with_std
            or np.shape(model.coef_) != (1, 4) or np.shape(model.intercept_) != (1,)
            or not np.array_equal(model.classes_, [0, 1])):
        raise ValueError("Incompatible feature dimensions/order, intercept or class labels")
    for v in (scaler.mean_, scaler.var_, scaler.scale_):
        if np.shape(v) != (4,) or not np.isfinite(v).all():
            raise ValueError("Invalid fitted scaler parameters")
    if (np.any(scaler.var_ < 0) or np.any(scaler.scale_ <= 0)
            or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all()):
        raise ValueError("Invalid fitted parameters")
    if (model.C != 1.0 or model.l1_ratio != 0 or not model.fit_intercept
            or model.class_weight is not None or model.solver != "lbfgs"
            or model.max_iter != 1000 or model.tol != 1e-9):
        raise ValueError("Non-protocol or incompatible logistic configuration")
    recorded = getattr(model, "_block5_scaler_state", None)
    if (recorded is None or len(recorded) != 4
            or not all(np.array_equal(a, b) for a, b in zip(recorded, _state(scaler)))):
        raise ValueError("Scaler does not match this canonical model's training state")
    if (np.shape(model.n_iter_) != (1,) or not np.isfinite(model.n_iter_).all()
            or not (0 <= model.n_iter_[0] < model.max_iter)
            or not getattr(model, "_block5_converged", False)):
        raise ValueError("No successful canonical convergence record")


def fit_logistic(X_train: pd.DataFrame, y_train: pd.Series, C=1.0):
    """Fit the specified StandardScaler -> L2 logistic sequence, fixed C=1.

    Caller supplies eligible rows with observed labels, selected chronologically
    by target date outside this estimator. X/y indices must match exactly. Invalid
    input raises ValueError; numerical failure raises ValueError, non-convergence
    RuntimeError. No automatic retries, weighting, tuning or resampling.
    Return the separate fitted scaler/model, exposing all sklearn fit attributes.
    The original C argument is retained only to reject non-protocol values.
    """
    if isinstance(C, (bool, np.bool_)) or not isinstance(C, (int, float, np.integer, np.floating)) or C != 1:
        raise ValueError("Protocol requires fixed C=1")
    _features(X_train)
    if X_train.empty:
        raise ValueError("Empty training data")
    if (not isinstance(y_train, pd.Series) or not _real_numeric(y_train)
            or not y_train.index.equals(X_train.index) or y_train.isna().any()):
        raise ValueError("Finite binary label Series with exactly matching X/y indices required")
    labels = y_train.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Training labels must be 0 or 1")
    if np.unique(labels).size != 2:
        raise ValueError("Both outcome classes are required")
    scaler = StandardScaler()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            scaler.fit(X_train)
    except (RuntimeWarning, FloatingPointError) as exc:
        raise ValueError("Numerical failure fitting scaler; no fallback") from exc
    X_Scaled = _transform(X_train, scaler)
    model = LogisticRegression(l1_ratio=0, C=1.0, fit_intercept=True,
                               solver="lbfgs", max_iter=1000, tol=1e-9,
                               class_weight=None)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            model.fit(X_Scaled, y_train)
    except ConvergenceWarning as exc:
        raise RuntimeError("Logistic fit did not converge; no retry or fallback") from exc
    except (RuntimeWarning, FloatingPointError) as exc:
        raise ValueError("Numerical logistic fitting failure; no fallback") from exc
    if np.any(model.n_iter_ >= model.max_iter):
        raise RuntimeError("Logistic iteration limit reached; no retry or fallback")
    model._block5_scaler_state = _state(scaler)
    model._block5_converged = True
    _fitted(scaler, model)
    return scaler, model


def forecast_logistic(X_pred: pd.DataFrame, scaler, model) -> pd.Series:
    """Same-index float64 raw p_L; no outcomes, clipping, refitting or mutation.

    Empty valid prediction frames return an empty p_L after fitted-state checks.
    Use objects returned together by fit_logistic; incompatible pairs fail.
    Feature rows must already be eligible and chronologically indexed.
    """
    _features(X_pred)
    _fitted(scaler, model)
    if X_pred.empty:
        return pd.Series(index=X_pred.index, dtype="float64", name="p_L")
    X_fitted = _transform(X_pred, scaler)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            probabilities = np.asarray(model.predict_proba(X_fitted))
    except (RuntimeWarning, FloatingPointError) as exc:
        raise ValueError("Numerical probability failure; no fallback") from exc
    if (probabilities.shape != (len(X_pred), 2) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError("Invalid calculated class probabilities")
    return pd.Series(probabilities[:, 1], index=X_pred.index, dtype="float64", name="p_L")


def fit_predict_logistic(training_features: pd.DataFrame, training_labels: pd.Series,
                         forecast_features: pd.DataFrame) -> pd.Series:
    """Compatibility wrapper for the original single-window scaffold interface."""
    scaler, model = fit_logistic(training_features, training_labels)
    return forecast_logistic(forecast_features, scaler, model)
