"""Independent Block 5 audit calculations; never used by production."""
import math
import numpy as np
from scipy.optimize import minimize

# Chosen before numerical comparisons: float64 reconstruction vs optimization.
PROB_ATOL = 1e-12
SCALE_ATOL = 5e-13
GRAD_ATOL = 1e-7
PARAM_ATOL = 2e-5
OPT_PROB_ATOL = 5e-6
OBJECTIVE_ATOL = 1e-11


def scaling_reference(X):
    a = X.to_numpy(dtype=float)
    n = len(a)
    means = np.array([math.fsum(a[:, j]) / n for j in range(4)])
    variances = np.array([math.fsum((float(x)-means[j])**2 for x in a[:, j])/n for j in range(4)])
    eps = np.finfo(float).eps
    constant = variances <= n*eps*variances + (n*means*eps)**2
    scales = np.sqrt(variances)
    scales[constant] = 1.
    return means, variances, scales


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    result = np.empty_like(z)
    nonnegative = z >= 0
    result[nonnegative] = 1 / (1 + np.exp(-z[nonnegative]))
    e = np.exp(z[~nonnegative])
    result[~nonnegative] = e / (1+e)
    return result


def objective_gradient(theta, X, y):
    n = len(y)
    z = theta[0] + X @ theta[1:]
    residual = sigmoid(z)-y
    value = (np.logaddexp(0,z).sum()-y@z + .5*(theta[1:]@theta[1:]))/n
    gradient = np.r_[residual.mean(), (X.T@residual+theta[1:])/n]
    return value, gradient


def hessian(theta, X, y):
    p = sigmoid(theta[0] + X@theta[1:])
    design = np.column_stack([np.ones(len(y)), X])
    result = design.T @ ((p*(1-p))[:,None]*design)/len(y)
    result[1:,1:] += np.eye(4)/len(y)
    return result


def optimize_reference(X, y):
    return minimize(objective_gradient, np.zeros(5), args=(X,y), jac=True,
                    hess=hessian, method='trust-exact', options={'gtol':1e-10,'maxiter':200})
