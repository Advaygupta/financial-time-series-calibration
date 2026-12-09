"""Synthetic generation algorithms for reproducible verification.

The cumulative-sum reconstruction and scalar GARCH state updates are preserved.
Ground truth is verification-only; it is never part of the price input schema.
"""
from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import norm
from .utils.configuration import load_yaml, project_root

VERSION = '1.0'
PRICE_COLUMNS = ['trading_date', 'adjusted_close']
PATTERN = np.array([.01, -.02, .005, 0., .015, -.01, .02, -.005, 0., -.015])


@dataclass
class SyntheticDataset:
    dataset_id: str
    prices: pd.DataFrame
    truth: pd.DataFrame
    specification: dict[str, Any]
    classification: str = 'valid'


def _number(value, name, *, positive=False):
    if isinstance(value, (bool, str)) or not np.isscalar(value):
        raise ValueError(f'{name} must be a finite number')
    try:
        valid = np.isfinite(value) and (not positive or value > 0)
    except TypeError:
        valid = False
    if not valid:
        raise ValueError(f'Invalid {name}')


def _size_seed(n, seed):
    if type(n) is not int or n < 1:
        raise ValueError('At least one generated return required')
    if type(seed) is not int or seed < 0:
        raise ValueError('Nonnegative integer seed required')


def iid_gaussian(n, *, mu=.0005, sigma=.01, seed=42):
    """Normal generation: one default_rng normal draw of length n."""
    _size_seed(n, seed)
    _number(mu, 'mu')
    _number(sigma, 'sigma', positive=True)
    return np.random.default_rng(seed).normal(loc=mu, scale=sigma, size=n)


def ar_garch(n, *, mu=.0005, phi=.10, omega=.000002, alpha=.08,
             beta=.90, seed=43, innovations=None):
    """AR-GARCH recursion; supplied innovations support deterministic audits.

    Previous return=mu, shock=0, variance=omega/(1-alpha-beta). No burn-in.
    """
    _size_seed(n, seed)
    for name, value in dict(mu=mu, phi=phi, omega=omega, alpha=alpha, beta=beta).items():
        _number(value, name)
    if abs(phi) >= 1 or omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        raise ValueError('Require |phi|<1, omega>0, alpha,beta>=0, alpha+beta<1')
    if innovations is not None:
        innovations = np.asarray(innovations, dtype=float)
        if innovations.shape != (n,) or not np.isfinite(innovations).all():
            raise ValueError('One finite standardized innovation per return required')
    prev_return = mu
    prev_variance = omega / (1 - alpha - beta)
    prev_shock = 0
    rng = np.random.default_rng(seed)
    return_list, conditional_mean_list, variance_list, shock_list = [], [], [], []
    for i in range(n):
        curr_variance = omega + alpha * (prev_shock**2) + beta * prev_variance
        curr_std_dev = curr_variance**.5
        curr_cond_mean = mu + phi * (prev_return - mu)
        z = rng.normal(loc=0, scale=1) if innovations is None else innovations[i]
        curr_shock = curr_std_dev * z
        curr_return = curr_cond_mean + curr_shock
        if not np.isfinite([curr_variance, curr_cond_mean, curr_shock, curr_return]).all() or curr_variance <= 0:
            raise ValueError('Nonfinite or nonpositive generated state')
        return_list.append(curr_return)
        conditional_mean_list.append(curr_cond_mean)
        variance_list.append(curr_variance)
        shock_list.append(curr_shock)
        prev_return, prev_variance, prev_shock = curr_return, curr_variance, curr_shock
    truth = pd.DataFrame({'generated_return': return_list,
                          'conditional_mean': conditional_mean_list,
                          'conditional_variance': variance_list,
                          'conditional_std_dev': np.sqrt(variance_list),
                          'shock': shock_list})
    truth['standardized_innovation'] = truth.shock / truth.conditional_std_dev
    truth['true_positive_probability'] = norm.cdf(truth.conditional_mean / truth.conditional_std_dev)
    return truth


def reconstruct_prices(returns, dates, *, initial_price=100.):
    """Cumulative-sum reconstruction; N returns need N+1 price dates."""
    _number(initial_price, 'initial_price', positive=True)
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 1 or not len(returns) or not np.isfinite(returns).all():
        raise ValueError('Nonempty finite one-dimensional returns required')
    if len(dates) != len(returns) + 1:
        raise ValueError('N returns require N+1 dates')
    cum_returns = np.concatenate(([0], np.cumsum(returns)))
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        adj_prices = initial_price * np.exp(cum_returns)
    if not np.isfinite(adj_prices).all() or (adj_prices <= 0).any():
        raise ValueError('Price reconstruction exceeded finite positive representation')
    prices = pd.DataFrame({'trading_date': dates, 'adjusted_close': adj_prices})
    from .data import validate_prices
    validate_prices(prices)
    return prices


def synthetic_settings():
    return load_yaml(project_root() / 'configs/synthetic_data.yaml')


def generate_dataset(dataset_id, specification=None):
    """Generate S1/S2/S3.1/S3.2/S3.3/S3.6/S3.8a/b; invalid cases are separate."""
    import copy
    settings = synthetic_settings()['datasets']
    if dataset_id not in settings:
        raise ValueError('Unknown synthetic dataset identifier')
    spec = copy.deepcopy(specification if specification is not None else settings[dataset_id])
    if not isinstance(spec, dict) or set(spec) != set(settings[dataset_id]):
        raise ValueError('Incomplete or unexpected synthetic specification fields')
    if spec['generator'] != settings[dataset_id]['generator']:
        raise ValueError('Dataset identifier and generator disagree')
    if not isinstance(spec['parameters'], dict) or set(spec['parameters']) != set(settings[dataset_id]['parameters']):
        raise ValueError('Invalid generator parameter fields')
    if spec['generator'] == 'handcrafted' and spec['parameters'] != settings[dataset_id]['parameters']:
        raise ValueError('Fixture identifier and pattern disagree')
    from datetime import date
    start, end = date.fromisoformat(spec['start']), date.fromisoformat(spec['end'])
    if start > end or start.weekday() > 4 or end.weekday() > 4:
        raise ValueError('Ordered synthetic weekday endpoints required')
    _size_seed(1, spec['seed'])
    if spec.get('calendar') != 'synthetic_weekdays':
        raise ValueError('Only declared synthetic weekdays are supported')
    if spec['generator'] in ('iid_gaussian', 'ar_garch'):
        dates = pd.bdate_range(start=spec['start'], end=spec['end'])
        n = len(dates) - 1
        if spec['generator'] == 'iid_gaussian':
            r = iid_gaussian(n, seed=spec['seed'], **spec['parameters'])
            truth = pd.DataFrame({'generated_return': r})
            truth['true_positive_probability'] = norm.cdf(spec['parameters']['mu'] / spec['parameters']['sigma'])
        else:
            truth = ar_garch(n, seed=spec['seed'], **spec['parameters'])
            r = truth.generated_return.to_numpy()
    elif spec['generator'] == 'handcrafted':
        kind = spec['parameters']['kind']
        if kind == 'known_returns':
            r = np.tile(PATTERN, 6)
        elif kind == 'zero_volatility':
            r = np.concatenate(([0]*25, np.tile(PATTERN, 3), PATTERN[:5]))
        elif kind == 'target_signs':
            r = np.array([.01, -.02, 0., 0., .015, -.01])
        elif kind == 'extreme_valid':
            r = np.array([0., .7, -.8, .2, -.3, 1.2, -1.1, 0.])
        elif kind in ('future_a', 'future_b'):
            r = np.concatenate((np.tile(PATTERN, 3), [.03, -.04, .02] if kind == 'future_a' else [-.2, .3, -.1]))
        else:
            raise ValueError('Unknown handcrafted fixture')
        dates = pd.bdate_range(start=spec['start'], periods=len(r)+1)
        if dates[-1].strftime('%Y-%m-%d') != spec['end']:
            raise ValueError('Fixture end date disagrees with specification')
        truth = pd.DataFrame({'generated_return': r})
    else:
        raise ValueError('Unknown generator')
    prices = reconstruct_prices(r, dates, initial_price=spec['initial_price'])
    truth.insert(0, 'realization_date', dates[1:])
    return SyntheticDataset(dataset_id, prices, truth, spec,
                            'edge' if dataset_id == 'S3.6' else 'valid')


def invalid_fixtures():
    """Deliberately invalid frames; never save these as ordinary datasets."""
    base = generate_dataset('S3.2').prices
    frames = {}
    frame = base.copy(); frame.loc[2, 'adjusted_close'] = np.nan
    frames['S3.4-missing-value'] = frame
    frames['S3.4-omitted-date'] = base.drop(index=2).reset_index(drop=True)
    frame = base.copy(); frame.loc[2, 'trading_date'] = frame.loc[1, 'trading_date']
    frames['S3.5-duplicate'] = frame
    frames['S3.5-unordered'] = base.iloc[[0, 2, 1, 3, 4, 5, 6]].reset_index(drop=True)
    for name, value in [('zero', 0.), ('negative', -1.), ('nan', np.nan), ('infinite', np.inf)]:
        frame = base.copy(); frame.loc[2, 'adjusted_close'] = value
        frames[f'S3.7-{name}'] = frame
    return frames
