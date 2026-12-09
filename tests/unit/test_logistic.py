"""Block 5 defensive contracts; controlled data have no empirical interpretation."""
import copy
import pickle
import warnings
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.features import FEATURE_COLUMNS
from src.logistic import fit_logistic, forecast_logistic, fit_predict_logistic


@pytest.fixture
def sample():
    rng = np.random.default_rng(15)
    X = pd.DataFrame(rng.normal(size=(80,4)), columns=FEATURE_COLUMNS,
                     index=pd.bdate_range('2000-01-03', periods=80, name='origin'))
    X['ewma_volatility'] = np.abs(X.ewma_volatility)+.1
    y = pd.Series(np.tile([0,1],40), index=X.index, dtype='Int64')
    return X,y


@pytest.mark.parametrize('C',[0, -1, 2, .5, np.nan, np.inf, True, '1', None, 1+0j])
def test_nonprotocol_C(sample,C):
    with pytest.raises(ValueError,match='C=1'):
        fit_logistic(*sample,C=C)


@pytest.mark.parametrize('kind',['none','array','empty','missing','extra','order','bool','complex','string','nan','inf','minusinf','zero_vol','negative_vol','range_index','duplicate','unordered','nat','zoned','time'])
def test_invalid_feature_inputs_for_fit_and_prediction(sample,kind):
    X,y=sample; bad=X.copy()
    if kind=='none': bad=None
    elif kind=='array': bad=X.to_numpy()
    elif kind=='empty': bad=X.iloc[:0]
    elif kind=='missing': bad=X.iloc[:,:3]
    elif kind=='extra': bad=X.assign(target_binary=y)
    elif kind=='order': bad=X.iloc[:,::-1]
    elif kind in ('bool','complex','string'):
        bad['latest_return']=bad.latest_return.astype({'bool':bool,'complex':complex,'string':str}[kind])
    elif kind in ('nan','inf','minusinf','zero_vol','negative_vol'):
        col=3 if 'vol' in kind else 0
        bad.iloc[0,col]={'nan':np.nan,'inf':np.inf,'minusinf':-np.inf,'zero_vol':0,'negative_vol':-1}[kind]
    elif kind=='range_index': bad.index=pd.RangeIndex(len(X))
    elif kind=='duplicate': bad.index=pd.DatetimeIndex([X.index[0]]*len(X))
    elif kind=='unordered': bad=bad.iloc[::-1]
    elif kind=='nat': bad.index=pd.DatetimeIndex([pd.NaT]+list(X.index[1:]))
    elif kind=='zoned': bad.index=bad.index.tz_localize('UTC')
    elif kind=='time': bad.index=pd.DatetimeIndex(bad.index.to_numpy(dtype='datetime64[ns]')+np.timedelta64(1,'h'))
    with pytest.raises(ValueError): fit_logistic(bad,y)
    scaler,model=fit_logistic(X,y)
    if kind=='empty':
        result=forecast_logistic(bad,scaler,model)
        assert result.empty and result.dtype==np.float64 and result.name=='p_L'
    else:
        with pytest.raises(ValueError): forecast_logistic(bad,scaler,model)


@pytest.mark.parametrize('kind',['none','array','frame','missing','nan','inf','two','negative','fraction','bool','complex','string','single0','single1','reversed','shifted','length'])
def test_invalid_labels(sample,kind):
    X,y=sample; bad=y.copy()
    if kind=='none': bad=None
    elif kind=='array': bad=y.to_numpy()
    elif kind=='frame': bad=y.to_frame()
    elif kind in ('bool','complex','string'): bad=y.astype({'bool':bool,'complex':complex,'string':str}[kind])
    elif kind=='missing': bad.iloc[0]=pd.NA
    elif kind in ('nan','inf','two','negative','fraction'):
        bad=y.astype(float); bad.iloc[0]={'nan':np.nan,'inf':np.inf,'two':2,'negative':-1,'fraction':.5}[kind]
    elif kind=='single0': bad[:]=0
    elif kind=='single1': bad[:]=1
    elif kind=='reversed': bad=bad.iloc[::-1]
    elif kind=='shifted': bad.index=pd.DatetimeIndex(bad.index.to_numpy(dtype='datetime64[ns]')+np.timedelta64(1,'D'))
    elif kind=='length': bad=bad.iloc[:-1]
    with pytest.raises(ValueError): fit_logistic(X,bad)


def test_output_interface_wrapper_and_input_preservation(sample):
    X,y=sample; before_X=X.copy(deep=True); before_y=y.copy(deep=True); scaler,model=fit_logistic(X,y)
    p=forecast_logistic(X,scaler,model)
    pd.testing.assert_frame_equal(X,before_X,check_exact=True)
    pd.testing.assert_series_equal(y,before_y,check_exact=True)
    assert p.dtype==np.float64 and p.name=='p_L' and p.index.equals(X.index)
    assert p.between(0,1).all() and np.isfinite(p).all()
    pd.testing.assert_series_equal(p,fit_predict_logistic(X,y,X),check_exact=True)
    assert model.coef_.shape==(1,4) and model.intercept_.shape==(1,)
    np.testing.assert_array_equal(model.classes_,[0,1])
    assert tuple(scaler.feature_names_in_)==FEATURE_COLUMNS


def test_forecast_no_refit_or_state_mutation(sample,monkeypatch):
    X,y=sample; scaler,model=fit_logistic(X,y); before=pickle.dumps((scaler,model,X))
    def forbidden(*args,**kwargs): raise AssertionError('Refit')
    monkeypatch.setattr(StandardScaler,'fit',forbidden)
    monkeypatch.setattr(LogisticRegression,'fit',forbidden)
    forecast_logistic(X,scaler,model)
    assert pickle.dumps((scaler,model,X))==before


@pytest.mark.parametrize('kind',['none_scaler','none_model','unfitted_scaler','unfitted_model','other_scaler','feature_order','dimension','classes','slopes','intercept','nan_coef','inf_intercept','nan_mean','negative_var','zero_scale','nonprotocol','n_iter','scaler_mutation','no_convergence'])
def test_incompatible_fitted_state(sample,kind):
    X,y=sample; scaler,model=fit_logistic(X,y)
    if kind=='none_scaler': scaler=None
    elif kind=='none_model': model=None
    elif kind=='unfitted_scaler': scaler=StandardScaler()
    elif kind=='unfitted_model': model=LogisticRegression()
    elif kind=='other_scaler': scaler=fit_logistic(X*2,y)[0]
    elif kind=='feature_order': scaler.feature_names_in_=scaler.feature_names_in_[::-1]
    elif kind=='dimension': model.n_features_in_=3
    elif kind=='classes': model.classes_=np.array([1,0])
    elif kind=='slopes': model.coef_=np.zeros((1,3))
    elif kind=='intercept': model.intercept_=np.zeros(2)
    elif kind=='nan_coef': model.coef_[0,0]=np.nan
    elif kind=='inf_intercept': model.intercept_[0]=np.inf
    elif kind=='nan_mean': scaler.mean_[0]=np.nan
    elif kind=='negative_var': scaler.var_[0]=-1
    elif kind=='zero_scale': scaler.scale_[0]=0
    elif kind=='nonprotocol': model.C=2
    elif kind=='n_iter': model.n_iter_[0]=1000
    elif kind=='scaler_mutation': scaler.mean_[0]+=1
    elif kind=='no_convergence': model._block5_converged=False
    with pytest.raises(ValueError): forecast_logistic(X,scaler,model)


@pytest.mark.parametrize('value',[np.nan,np.inf,-.1,1.1])
def test_invalid_probability_results(sample,monkeypatch,value):
    X,y=sample; scaler,model=fit_logistic(X,y)
    monkeypatch.setattr(model,'predict_proba',lambda a: np.full((len(a),2),value))
    with pytest.raises(ValueError,match='probabilities'): forecast_logistic(X,scaler,model)


@pytest.mark.parametrize('value',[-1000.,1000.])
def test_raw_endpoints_are_valid(sample,value):
    X,y=sample; scaler,model=fit_logistic(X,y)
    model.coef_[:]=0; model.intercept_[:]=value
    p=forecast_logistic(X,scaler,model)
    assert (p==(0 if value<0 else 1)).all()


def test_nonfinite_transform(sample,monkeypatch):
    X,y=sample; scaler,model=fit_logistic(X,y)
    monkeypatch.setattr(scaler,'transform',lambda a: np.full((len(a),4),np.inf))
    with pytest.raises(ValueError,match='standardized'): forecast_logistic(X,scaler,model)


@pytest.mark.parametrize('kind',['warning','limit','nan_parameters'])
def test_failed_fit_no_retry(sample,monkeypatch,kind):
    X,y=sample; original=LogisticRegression.fit; calls=[]
    def faulty(self,*args,**kwargs):
        calls.append(1)
        if kind=='warning': warnings.warn('forced nonconvergence',ConvergenceWarning)
        result=original(self,*args,**kwargs)
        if kind=='limit': self.n_iter_[:]=1000
        if kind=='nan_parameters': self.coef_[:]=np.nan
        return result
    monkeypatch.setattr(LogisticRegression,'fit',faulty)
    with pytest.raises(RuntimeError if kind in ('warning','limit') else ValueError): fit_logistic(X,y)
    assert len(calls)==1


def test_finite_extremes_retained_and_unrepresentable_arithmetic_fails(sample):
    X,y=sample; X.iloc[0,0]=1e100
    scaler,model=fit_logistic(X,y)
    assert scaler.n_samples_seen_==len(X)
    assert np.isfinite(forecast_logistic(X,scaler,model)).all()
    X.iloc[0,0]=1e300
    with pytest.raises(ValueError): fit_logistic(X,y)


def test_nullable_numeric_and_gapped_sessions(sample):
    X,y=sample; X=X.astype('Float64'); X.index=X.index+pd.to_timedelta(np.arange(len(X))*2,unit='D'); y.index=X.index
    scaler,model=fit_logistic(X,y)
    assert forecast_logistic(X,scaler,model).index.equals(X.index)
