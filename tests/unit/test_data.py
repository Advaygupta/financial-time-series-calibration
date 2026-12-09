import copy
import numpy as np
import pandas as pd
import pytest
from src.data import validate_prices, csv_bytes, save_synthetic
from src.synthetic import (generate_dataset, invalid_fixtures, reconstruct_prices,
                           iid_gaussian, ar_garch, synthetic_settings)


@pytest.mark.parametrize('dataset_id', list(synthetic_settings()['datasets']))
def test_valid_datasets(dataset_id):
    data = generate_dataset(dataset_id)
    assert list(data.prices) == ['trading_date', 'adjusted_close']
    assert len(data.prices) == len(data.truth)+1
    pd.testing.assert_frame_equal(validate_prices(data.prices), data.prices)
    pd.testing.assert_frame_equal(data.prices, generate_dataset(dataset_id).prices)
    pd.testing.assert_frame_equal(data.truth, generate_dataset(dataset_id).truth)


@pytest.mark.parametrize('name', list(invalid_fixtures()))
def test_invalid_fixtures_rejected_without_repair(name):
    frame = invalid_fixtures()[name]
    before = frame.copy(deep=True)
    expected = generate_dataset('S3.2').prices.trading_date
    with pytest.raises(ValueError):
        validate_prices(frame, expected_dates=expected)
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize('mutation', [
    'empty', 'single', 'missing_column', 'extra_truth', 'wrong_order',
    'bad_date', 'missing_date', 'time', 'timezone', 'numeric_date', 'string_price',
    'boolean_price', 'complex_price', 'zero', 'negative', 'infinity', 'nan',
])
def test_input_validation(mutation):
    frame = generate_dataset('S3.2').prices
    if mutation == 'empty': frame = frame.iloc[:0]
    elif mutation == 'single': frame = frame.iloc[:1]
    elif mutation == 'missing_column': frame = frame.drop(columns='adjusted_close')
    elif mutation == 'extra_truth': frame['generated_return'] = 0.
    elif mutation == 'wrong_order': frame = frame.iloc[:, ::-1]
    elif mutation == 'bad_date': frame['trading_date'] = ['not-a-date']*len(frame)
    elif mutation == 'missing_date': frame.loc[1, 'trading_date'] = pd.NaT
    elif mutation == 'time': frame['trading_date'] = pd.to_datetime(frame.trading_date.dt.strftime('%Y-%m-%d')+' 01:00:00')
    elif mutation == 'timezone': frame['trading_date'] = frame.trading_date.dt.tz_localize('UTC')
    elif mutation == 'numeric_date': frame['trading_date'] = np.arange(len(frame))
    elif mutation == 'string_price': frame['adjusted_close'] = frame.adjusted_close.astype(str)
    elif mutation == 'boolean_price': frame['adjusted_close'] = True
    elif mutation == 'complex_price': frame['adjusted_close'] = 1+2j
    else: frame.loc[1, 'adjusted_close'] = {'zero':0., 'negative':-1., 'infinity':np.inf, 'nan':np.nan}[mutation]
    with pytest.raises(ValueError): validate_prices(frame)


def test_iso_dates_and_explicit_calendar():
    frame = generate_dataset('S3.2').prices
    frame['trading_date'] = frame.trading_date.dt.strftime('%Y-%m-%d')
    assert pd.api.types.is_datetime64_any_dtype(validate_prices(frame).trading_date)
    # No provider calendar is guessed; completeness requires an explicit calendar.
    omitted = frame.drop(index=2)
    validate_prices(omitted)
    with pytest.raises(ValueError, match='calendar'):
        validate_prices(omitted, expected_dates=pd.to_datetime(frame.trading_date))


@pytest.mark.parametrize('kwargs', [dict(n=0), dict(n=True), dict(n=2.5),
    dict(n=2,seed=-1), dict(n=2,seed=True), dict(n=2,mu=np.nan),
    dict(n=2,sigma=0), dict(n=2,sigma=-1), dict(n=2,sigma=np.inf), dict(n=2,mu='1')])
def test_iid_parameters(kwargs):
    with pytest.raises(ValueError): iid_gaussian(**kwargs)


@pytest.mark.parametrize('kwargs', [dict(phi=1), dict(phi=-1), dict(omega=0),
    dict(alpha=-.1), dict(beta=-.1), dict(alpha=.1,beta=.9), dict(mu=np.inf),
    dict(innovations=[0]), dict(innovations=[0,np.nan]), dict(seed=-1)])
def test_garch_parameters(kwargs):
    with pytest.raises(ValueError): ar_garch(2,**kwargs)


@pytest.mark.parametrize('returns,dates,initial', [([], [],100), ([1],pd.bdate_range('2000-01-03',periods=1),100),
    ([np.nan],pd.bdate_range('2000-01-03',periods=2),100),
    ([1],pd.bdate_range('2000-01-03',periods=2),0),
    ([1000],pd.bdate_range('2000-01-03',periods=2),100),
    ([-1000],pd.bdate_range('2000-01-03',periods=2),100)])
def test_reconstruction_invalid(returns, dates, initial):
    with pytest.raises(ValueError): reconstruct_prices(returns, dates, initial_price=initial)


@pytest.mark.parametrize('key,value', [('calendar','exchange'), ('seed',True),
    ('start','1993-01-03'), ('end','1900-01-01'), ('generator','unknown'),
    ('parameters',{}), ('initial_price',-1)])
def test_specification_validation(key,value):
    spec=copy.deepcopy(synthetic_settings()['datasets']['S1']); spec[key]=value
    with pytest.raises(ValueError): generate_dataset('S1',spec)


def test_different_seeds_and_deterministic_serialization():
    a=iid_gaussian(100,seed=42); b=iid_gaussian(100,seed=43)
    assert not np.array_equal(a,b)
    assert not np.array_equal(ar_garch(100,seed=43).generated_return, ar_garch(100,seed=44).generated_return)
    assert csv_bytes(generate_dataset('S1').prices)==csv_bytes(generate_dataset('S1').prices)


def test_invalid_cannot_be_saved(tmp_path):
    data=generate_dataset('S3.2'); data.classification='invalid'
    with pytest.raises(ValueError): save_synthetic(data,tmp_path/'data',tmp_path/'manifest.json')
    assert not (tmp_path/'data').exists()
    data.classification='valid'; data.prices.loc[2,'adjusted_close']*=2
    with pytest.raises(ValueError): save_synthetic(data,tmp_path/'data',tmp_path/'manifest.json')
