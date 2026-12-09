"""Audit-only Block 6 references. No production model uses this module."""
import math
import numpy as np

# Selected before independent Gaussian comparisons, for ordinary bounded fixtures.
MEAN_ATOL = 1e-12
COEF_ATOL = 1e-11
PROB_ATOL = 2e-12
SCALE_ATOL = 5e-13
ORTHOGONALITY_RTOL = 1e-12


def cdf_reference(z):
    a=np.asarray(z,dtype=float)
    return np.array([.5*math.erfc(-float(v)/math.sqrt(2)) for v in a.ravel()]).reshape(a.shape)


def augmented_reference(Z,y):
    A=np.column_stack([np.ones(len(Z)),Z])
    theta,residuals,rank,singular=np.linalg.lstsq(A,np.asarray(y,dtype=float),rcond=None)
    return A,theta,int(rank),singular


def truncated_centered_reference(Z,y,cutoff=1e-6):
    # Independent explicit SVD, matching the locked dense estimator's rank convention.
    center=Z.mean(axis=0); yc=np.asarray(y)-np.mean(y); B=Z-center
    U,s,Vt=np.linalg.svd(B,full_matrices=False)
    keep=s>cutoff*s[0] if len(s) and s[0]>0 else np.zeros(len(s),dtype=bool)
    beta=Vt[keep].T@((U[:,keep].T@yc)/s[keep])
    return np.r_[np.mean(y)-center@beta,beta],int(keep.sum()),s


def fit_library_diagnostic(X, y):
    """Test-only library assessment; never returns a canonical forecasting pair."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression
    scaler = StandardScaler().fit(X)
    model = LinearRegression(fit_intercept=True).fit(scaler.transform(X), y)
    return scaler, model


def library_components_diagnostic(frame, scaler, model):
    """Test-only assessment of a library solution, including deficient designs."""
    import pandas as pd
    from scipy.stats import norm
    mean = model.predict(scaler.transform(frame))
    sd = frame.ewma_volatility.to_numpy()
    ratio = mean / sd
    return pd.DataFrame({'conditional_mean': mean, 'ewma_volatility': sd,
                         'mean_to_volatility': ratio, 'p_G': norm.cdf(ratio)}, index=frame.index)
