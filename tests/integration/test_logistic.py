"""Direct library equivalence, single-window chronology, causality and notebook checks."""
import asyncio
import base64
import json
import pickle
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.features import FEATURE_COLUMNS,build_features,feature_diagnostics
from src.logistic import fit_logistic,forecast_logistic
from src.targets import build_targets
from src.utils.configuration import project_root


def frame(prices):
    t=build_targets(prices).set_index('origin'); f=build_features(t.log_return)
    return t,f,feature_diagnostics(f).feature_eligible


def library_functions():
    def fit(X,y):
        s=StandardScaler().fit(X)
        m=LogisticRegression(C=1,fit_intercept=True,solver="lbfgs",max_iter=1000,tol=1e-9).fit(s.transform(X),y)
        return s,m
    def forecast(X,s,m):
        return pd.Series(m.predict_proba(s.transform(X))[:,1],index=X.index)
    return {"fit_logistic":fit,"forecast_logistic":forecast}


@pytest.mark.parametrize('dataset_id',['S1','S2','S3.1','S3.3','S3.8a','S3.8b'])
def test_direct_library_module_equivalence(target_snapshots,dataset_id):
    t,f,e=frame(target_snapshots[dataset_id][0]); train=e & t.target_binary.notna()
    if dataset_id in ('S1','S2'): train &= t.target_date.le('2008-12-31')
    X=f.loc[train]; y=t.loc[train,'target_binary']; V=f.loc[e]
    original=library_functions(); s,m=original['fit_logistic'](X,y); scaler,model=fit_logistic(X,y)
    for attr in ('mean_','var_','scale_'): np.testing.assert_array_equal(getattr(s,attr),getattr(scaler,attr))
    for attr in ('coef_','intercept_','classes_','n_iter_'): np.testing.assert_array_equal(getattr(m,attr),getattr(model,attr))
    pd.testing.assert_series_equal(original['forecast_logistic'](V,s,m).rename('p_L'),forecast_logistic(V,scaler,model),check_exact=True)


@pytest.mark.parametrize('dataset_id',['S1','S2'])
def test_target_date_boundary_and_outcome_availability(target_snapshots,dataset_id):
    t,f,e=frame(target_snapshots[dataset_id][0]); train=e & t.target_date.le('2008-12-31') & t.target_binary.notna()
    pred=e & t.target_date.between('2009-01-01','2009-01-31')
    X=f.loc[train]; y=t.loc[train,'target_binary']; V=f.loc[pred]
    assert len(X)==4152 and len(V)==22 and X.index.equals(y.index)
    assert V.index[0]==pd.Timestamp('2008-12-31')
    assert t.loc[V.index[0],'target_date']==pd.Timestamp('2009-01-01')
    assert V.index[0] not in X.index
    assert t.loc[train,'target_date'].max()<=V.index.min()
    assert t.loc[train,'target_date'].min()==pd.Timestamp('1993-02-02')
    # Removing unknown prediction-period outcomes cannot change forecast inputs.
    s,m=fit_logistic(X,y); expected=forecast_logistic(V,s,m)
    t.loc[pred,'target_binary']=pd.NA; t.loc[pred,'target_return']=np.nan
    pd.testing.assert_series_equal(expected,forecast_logistic(V,s,m),check_exact=True)


def test_shared_history_and_forecast_origin_outcome_causality(target_snapshots):
    ta,fa,ea=frame(target_snapshots['S3.8a'][0]); tb,fb,eb=frame(target_snapshots['S3.8b'][0])
    origin=fa.index[30]
    train_a=ea & ta.target_date.le(origin); train_b=eb & tb.target_date.le(origin)
    Xa,ya=fa.loc[train_a],ta.loc[train_a,'target_binary']; Xb,yb=fb.loc[train_b],tb.loc[train_b,'target_binary']
    assert len(Xa)==10 and ya.nunique()==2
    pd.testing.assert_frame_equal(Xa,Xb); pd.testing.assert_series_equal(ya,yb)
    assert ta.loc[origin,'target_binary']!=tb.loc[origin,'target_binary']
    sa,ma=fit_logistic(Xa,ya); sb,mb=fit_logistic(Xb,yb)
    pd.testing.assert_series_equal(forecast_logistic(fa.loc[[origin]],sa,ma),forecast_logistic(fb.loc[[origin]],sb,mb),check_exact=True)
    np.testing.assert_array_equal(ma.coef_,mb.coef_)


@pytest.mark.parametrize('dataset_id',['S1','S2'])
def test_future_price_outcome_and_predictor_perturbations(target_snapshots,dataset_id):
    prices=target_snapshots[dataset_id][0]; t,f,e=frame(prices)
    origin=pd.Timestamp('2008-12-31'); train=e & t.target_date.le(origin)
    X,y=f.loc[train],t.loc[train,'target_binary']; s,m=fit_logistic(X,y)
    historical=f.loc[[origin]]; expected=forecast_logistic(historical,s,m); state=pickle.dumps((s,m))
    changed=prices.copy(); future=changed.trading_date.gt(origin)
    changed.loc[future,'adjusted_close']*=1.1
    tc,fc,ec=frame(changed); trainc=ec & tc.target_date.le(origin)
    pd.testing.assert_frame_equal(X,fc.loc[trainc]); pd.testing.assert_series_equal(y,tc.loc[trainc,'target_binary'])
    sc,mc=fit_logistic(fc.loc[trainc],tc.loc[trainc,'target_binary'])
    pd.testing.assert_series_equal(expected,forecast_logistic(fc.loc[[origin]],sc,mc),check_exact=True)
    V=f.loc[e & t.target_date.between('2009-01-01','2009-01-31')]
    appended=pd.concat([historical,f.loc[(f.index>origin)&e].iloc[:10]])
    pd.testing.assert_series_equal(expected,forecast_logistic(appended,s,m).loc[expected.index],check_exact=True)
    altered=V.copy(); altered.iloc[1:,0]+=100
    forecast_logistic(altered,s,m)
    assert pickle.dumps((s,m))==state
    pd.testing.assert_series_equal(expected,forecast_logistic(altered,s,m).loc[expected.index],check_exact=True)


def test_no_file_loading_or_truth_required(target_snapshots,monkeypatch):
    from pathlib import Path
    import src.data
    t,f,e=frame(target_snapshots['S3.1'][0]); tr=e & t.target_binary.notna()
    def forbidden(*args,**kwargs): raise AssertionError('Unexpected file or oracle access')
    monkeypatch.setattr(Path,'open',forbidden); monkeypatch.setattr(src.data,'load_prices',forbidden)
    scaler,model=fit_logistic(f.loc[tr],t.loc[tr,'target_binary'])
    assert np.isfinite(forecast_logistic(f.loc[e],scaler,model)).all()
