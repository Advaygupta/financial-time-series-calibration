"""Defensive single-window Gaussian interfaces and numerical failure boundaries."""
import pickle
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from src.features import FEATURE_COLUMNS
from src.gaussian import fit_gaussian,forecast_gaussian,gaussian_components,fit_predict_gaussian


@pytest.fixture
def sample():
    a=np.random.default_rng(6).normal(size=(60,4))*.01;a[:,3]=abs(a[:,3])+.001
    X=pd.DataFrame(a,columns=FEATURE_COLUMNS,index=pd.bdate_range('2000-01-03',periods=60,name='origin'))
    return X,pd.Series(.0005+.1*a[:,0]+np.random.default_rng(7).normal(0,.01,60),index=X.index)


@pytest.mark.parametrize('kind',['none','array','empty','missing','extra','order','bool','complex','string','nan','inf','minusinf','zero_vol','negative_vol','range','duplicate','reverse','nat','zone','time'])
def test_invalid_features_fit_forecast(sample,kind):
    X,y=sample;bad=X.copy()
    if kind=='none':bad=None
    elif kind=='array':bad=X.to_numpy()
    elif kind=='empty':bad=X.iloc[:0]
    elif kind=='missing':bad=X.iloc[:,:3]
    elif kind=='extra':bad=X.assign(target_return=y)
    elif kind=='order':bad=X.iloc[:,::-1]
    elif kind in ('bool','complex','string'):bad['latest_return']=bad.latest_return.astype({'bool':bool,'complex':complex,'string':str}[kind])
    elif kind in ('nan','inf','minusinf','zero_vol','negative_vol'):bad.iloc[0,3 if 'vol' in kind else 0]={'nan':np.nan,'inf':np.inf,'minusinf':-np.inf,'zero_vol':0,'negative_vol':-1}[kind]
    elif kind=='range':bad.index=pd.RangeIndex(len(X))
    elif kind=='duplicate':bad.index=pd.DatetimeIndex([X.index[0]]*len(X))
    elif kind=='reverse':bad=bad.iloc[::-1]
    elif kind=='nat':bad.index=pd.DatetimeIndex([pd.NaT]+list(X.index[1:]))
    elif kind=='zone':bad.index=bad.index.tz_localize('UTC')
    elif kind=='time':bad.index=pd.DatetimeIndex(bad.index.to_numpy(dtype='datetime64[ns]')+np.timedelta64(1,'h'))
    with pytest.raises(ValueError):fit_gaussian(bad,y)
    s,m=fit_gaussian(X,y)
    if kind=='empty':
        p=forecast_gaussian(bad,s,m);assert p.empty and p.dtype==np.float64 and p.name=='p_G'
        assert gaussian_components(bad,s,m).shape==(0,4)
    else:
        with pytest.raises(ValueError):forecast_gaussian(bad,s,m)


@pytest.mark.parametrize('kind',['none','array','frame','nan','inf','bool','complex','string','reverse','shift','length'])
def test_invalid_continuous_targets(sample,kind):
    X,y=sample;bad=y.copy()
    if kind=='none':bad=None
    elif kind=='array':bad=y.to_numpy()
    elif kind=='frame':bad=y.to_frame()
    elif kind in ('nan','inf'):bad.iloc[0]=np.nan if kind=='nan' else np.inf
    elif kind in ('bool','complex','string'):bad=y.astype({'bool':bool,'complex':complex,'string':str}[kind])
    elif kind=='reverse':bad=bad.iloc[::-1]
    elif kind=='shift':bad.index=pd.DatetimeIndex(bad.index.to_numpy(dtype='datetime64[ns]')+np.timedelta64(1,'D'))
    elif kind=='length':bad=bad.iloc[:-1]
    with pytest.raises(ValueError):fit_gaussian(X,bad)


@pytest.mark.parametrize('target',['positive','negative','constant_positive','constant_negative','zero'])
def test_target_signs_and_constants_are_valid(sample,target):
    X,y=sample
    if target=='positive':y=abs(y)+.001
    elif target=='negative':y=-abs(y)-.001
    else:y[:]=dict(constant_positive=.01,constant_negative=-.01,zero=0)[target]
    s,m=fit_gaussian(X,y);assert np.isfinite(forecast_gaussian(X,s,m)).all()
    if target.startswith('constant') or target=='zero':np.testing.assert_allclose(m.predict(s.transform(X)),y,rtol=0,atol=1e-16)


def test_interface_wrapper_and_preservation(sample):
    X,y=sample;beforeX=X.copy(deep=True);beforey=y.copy(deep=True);s,m=fit_gaussian(X,y)
    result=gaussian_components(X,s,m);p=forecast_gaussian(X,s,m)
    assert p.name=='p_G' and p.dtype==np.float64 and p.index.equals(X.index)
    assert result.columns.tolist()==['conditional_mean','ewma_volatility','mean_to_volatility','p_G']
    np.testing.assert_array_equal(result.ewma_volatility,X.ewma_volatility)
    pd.testing.assert_frame_equal(result,fit_predict_gaussian(X,y,X,X.ewma_volatility),check_exact=True)
    pd.testing.assert_frame_equal(X,beforeX,check_exact=True);pd.testing.assert_series_equal(y,beforey,check_exact=True)
    assert m._gaussian_numerics['dense_relative_singular_cutoff']==1e-6


@pytest.mark.parametrize('kind',['changed','reverse','nan','bool','missing'])
def test_wrapper_refuses_volatility_override(sample,kind):
    X,y=sample;v=X.ewma_volatility.copy()
    if kind=='changed':v*=2
    elif kind=='reverse':v=v.iloc[::-1]
    elif kind=='nan':v.iloc[0]=np.nan
    elif kind=='bool':v=v.astype(bool)
    else:v=None
    with pytest.raises(ValueError):fit_predict_gaussian(X,y,X,v)


@pytest.mark.parametrize('kind',['none','unfitted_scaler','unfitted_model','wrong_pair','order','dimension','coef_shape','intercept_shape','coef_nan','intercept_inf','scale_zero','variance_negative','mean_nan','rank','singular','config'])
def test_invalid_fitted_pairs(sample,kind):
    X,y=sample;s,m=fit_gaussian(X,y)
    if kind=='none':m=None
    elif kind=='unfitted_scaler':s=StandardScaler()
    elif kind=='unfitted_model':m=LinearRegression()
    elif kind=='wrong_pair':s=fit_gaussian(X*2,y)[0]
    elif kind=='order':s.feature_names_in_=s.feature_names_in_[::-1]
    elif kind=='dimension':m.n_features_in_=3
    elif kind=='coef_shape':m.coef_=np.zeros((1,4))
    elif kind=='intercept_shape':m.intercept_=np.zeros(2)
    elif kind=='coef_nan':m.coef_[0]=np.nan
    elif kind=='intercept_inf':m.intercept_=np.inf
    elif kind=='scale_zero':s.scale_[0]=0
    elif kind=='variance_negative':s.var_[0]=-1
    elif kind=='mean_nan':s.mean_[0]=np.nan
    elif kind=='rank':m.rank_=5
    elif kind=='singular':m.singular_[0]=np.nan
    elif kind=='config':m.positive=True
    with pytest.raises(ValueError):forecast_gaussian(X,s,m)


def test_no_prediction_refit_or_fitted_mutation(sample,monkeypatch):
    X,y=sample;s,m=fit_gaussian(X,y);before=pickle.dumps((s,m))
    def forbidden(*args,**kwargs):raise AssertionError('Refit')
    monkeypatch.setattr(StandardScaler,'fit',forbidden);monkeypatch.setattr(LinearRegression,'fit',forbidden)
    forecast_gaussian(X,s,m);assert pickle.dumps((s,m))==before


@pytest.mark.parametrize('mu,sigma,fail',[ (1.,np.nextafter(0.,1.),True),(np.nextafter(0.,1.),1e300,True),(0.,np.nextafter(0.,1.),False),(1.,1e-300,False),(-1.,1e-300,False)])
def test_ratio_arithmetic_vs_valid_cdf_endpoints(sample,mu,sigma,fail):
    X,y=sample;s,m=fit_gaussian(X,y);m.coef_[:]=0;m.intercept_=mu;V=X.iloc[:1].copy();V['ewma_volatility']=sigma
    if fail:
        with pytest.raises(ValueError,match='arithmetic'):forecast_gaussian(V,s,m)
    else:assert forecast_gaussian(V,s,m).iloc[0]==(.5 if mu==0 else (1 if mu>0 else 0))


@pytest.mark.parametrize('kind',['transform','mean_nan','mean_shape','probability_nan','probability_range','probability_shape','fit_nan','fit_failure'])
def test_injected_numerical_failures(sample,monkeypatch,kind):
    import src.gaussian as g
    X,y=sample;s,m=fit_gaussian(X,y)
    if kind=='transform':monkeypatch.setattr(s,'transform',lambda a:np.full((len(a),4),np.inf))
    elif kind=='mean_nan':monkeypatch.setattr(m,'predict',lambda a:np.full(len(a),np.nan))
    elif kind=='mean_shape':monkeypatch.setattr(m,'predict',lambda a:np.zeros((len(a),1)))
    elif kind.startswith('probability'):
        value=np.nan if kind=='probability_nan' else 1.1
        monkeypatch.setattr(g.norm,'cdf',lambda a:np.zeros((len(a),2)) if kind=='probability_shape' else np.full(len(a),value))
    else:
        original=LinearRegression.fit;calls=[]
        def faulty(self,*args,**kwargs):
            calls.append(1)
            if kind=='fit_failure':raise np.linalg.LinAlgError('forced')
            out=original(self,*args,**kwargs);self.coef_[:]=np.nan;return out
        monkeypatch.setattr(LinearRegression,'fit',faulty)
        with pytest.raises(ValueError):fit_gaussian(X,y)
        assert len(calls)==1;return
    with pytest.raises(ValueError):forecast_gaussian(X,s,m)


def test_finite_extremes_and_unrepresentable_scaling(sample):
    X,y=sample;X.iloc[0,0]=1e100;s,m=fit_gaussian(X,y)
    assert s.n_samples_seen_==len(X) and np.isfinite(forecast_gaussian(X,s,m)).all()
    X.iloc[0,0]=1e300
    with pytest.raises(ValueError):fit_gaussian(X,y)


def test_nullable_real_targets_and_features(sample):
    X,y=sample;s,m=fit_gaussian(X.astype('Float64'),y.astype('Float64'))
    assert np.isfinite(forecast_gaussian(X,s,m)).all()
