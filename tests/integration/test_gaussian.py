"""Frozen bundles, original authorship, chronology, causality and plotted alignment."""
import asyncio,base64,json,sys,pickle
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from src.features import FEATURE_COLUMNS
from src.gaussian import fit_gaussian,forecast_gaussian,gaussian_components,GaussianRankError
from src.utils.configuration import project_root
from tests.independent_verification.test_gaussian_mathematics import window
from tests.independent_verification.gaussian_reference import fit_library_diagnostic,library_components_diagnostic


def library_functions():
    def forecast(X,s,m):
        return pd.Series(norm.cdf(m.predict(s.transform(X))/X.ewma_volatility.to_numpy()),index=X.index)
    return {"fit_gaussian":fit_library_diagnostic,"forecast_gaussian":forecast}


@pytest.mark.parametrize('id',['S1','S2','S3.1','S3.3','S3.8a','S3.8b'])
def test_direct_library_module_exact_equivalence(target_snapshots,id):
    t,f,e,tr,pr=window(target_snapshots[id][0]);X=f.loc[tr];y=t.loc[tr,'target_return'];V=f.loc[e]
    ns=library_functions();os,om=ns['fit_gaussian'](X,y)
    if om.rank_<4:
        with pytest.raises(GaussianRankError):fit_gaussian(X,y)
        s,m=fit_library_diagnostic(X,y)
    else:s,m=fit_gaussian(X,y)
    for name in ['mean_','var_','scale_']:np.testing.assert_array_equal(getattr(os,name),getattr(s,name))
    for name in ['coef_','singular_']:np.testing.assert_array_equal(getattr(om,name),getattr(m,name))
    assert om.intercept_==m.intercept_ and om.rank_==m.rank_
    pd.testing.assert_series_equal(ns['forecast_gaussian'](V,os,om).rename('p_G'),(library_components_diagnostic(V,s,m).p_G if om.rank_<4 else forecast_gaussian(V,s,m)),check_exact=True)


@pytest.mark.parametrize('id',['S1','S2'])
def test_target_date_window_and_outcome_free_prediction(target_snapshots,id):
    t,f,e,tr,pr=window(target_snapshots[id][0]);X=f.loc[tr];y=t.loc[tr,'target_return'];V=f.loc[pr]
    assert len(X)==4152 and len(V)==22 and X.index.equals(y.index)
    assert V.index[0]==pd.Timestamp('2008-12-31') and V.index[-1]==pd.Timestamp('2009-01-29')
    assert t.loc[V.index[0],'target_date']==pd.Timestamp('2009-01-01') and V.index[0] not in X.index
    assert t.loc[tr,'target_date'].max()<=V.index[0]
    s,m=fit_gaussian(X,y);expected=gaussian_components(V,s,m)
    t.loc[pr,'target_return']=np.nan;t.loc[pr,'target_binary']=pd.NA
    pd.testing.assert_frame_equal(expected,gaussian_components(V,s,m),check_exact=True)


def test_shared_history_mean_volatility_probability_causality(target_snapshots):
    ta,fa,ea,_,_=window(target_snapshots['S3.8a'][0]);tb,fb,eb,_,_=window(target_snapshots['S3.8b'][0]);origin=fa.index[30]
    tra=ea & ta.target_date.le(origin);trb=eb & tb.target_date.le(origin)
    assert tra.sum()==10 and ta.loc[origin,'target_return']!=tb.loc[origin,'target_return']
    pd.testing.assert_frame_equal(fa.loc[tra],fb.loc[trb]);pd.testing.assert_series_equal(ta.loc[tra,'target_return'],tb.loc[trb,'target_return'])
    for f,t,tr in [(fa,ta,tra),(fb,tb,trb)]:
        with pytest.raises(GaussianRankError):fit_gaussian(f.loc[tr],t.loc[tr,'target_return'])
    sa,ma=fit_library_diagnostic(fa.loc[tra],ta.loc[tra,'target_return']);sb,mb=fit_library_diagnostic(fb.loc[trb],tb.loc[trb,'target_return'])
    pd.testing.assert_frame_equal(library_components_diagnostic(fa.loc[[origin]],sa,ma),library_components_diagnostic(fb.loc[[origin]],sb,mb),check_exact=True)


@pytest.mark.parametrize('id',['S1','S2'])
def test_future_perturbations_and_appended_prediction_rows(target_snapshots,id):
    prices=target_snapshots[id][0];t,f,e,tr,pr=window(prices);origin=pd.Timestamp('2008-12-31')
    s,m=fit_gaussian(f.loc[tr],t.loc[tr,'target_return']);V=f.loc[pr];expected=gaussian_components(V,s,m);state=pickle.dumps((s,m))
    changed=prices.copy();changed.loc[changed.trading_date.gt(origin),'adjusted_close']*=1.1
    tc,fc,ec,trc,prc=window(changed)
    pd.testing.assert_frame_equal(f.loc[tr],fc.loc[trc]);pd.testing.assert_series_equal(t.loc[tr,'target_return'],tc.loc[trc,'target_return'])
    sc,mc=fit_gaussian(fc.loc[trc],tc.loc[trc,'target_return'])
    pd.testing.assert_frame_equal(expected.iloc[:1],gaussian_components(fc.loc[[origin]],sc,mc),rtol=0,atol=2e-15)
    appended=f.loc[(f.index>=origin)&e].iloc[:100]
    pd.testing.assert_frame_equal(expected,gaussian_components(appended,s,m).loc[expected.index],rtol=0,atol=2e-15)
    altered=V.copy();altered.iloc[1:,0]+=.2;altered.iloc[1:,3]*=2
    pd.testing.assert_frame_equal(expected.iloc[:1],gaussian_components(altered,s,m).iloc[:1],rtol=0,atol=2e-15)
    assert pickle.dumps((s,m))==state


def test_no_truth_file_target_or_loader_dependency(target_snapshots,monkeypatch):
    from pathlib import Path
    import src.data
    t,f,e,tr,pr=window(target_snapshots['S3.3'][0]);X=f.loc[tr];y=t.loc[tr,'target_return']
    def forbidden(*args,**kwargs):raise AssertionError('Unexpected file/oracle access')
    monkeypatch.setattr(Path,'open',forbidden);monkeypatch.setattr(src.data,'load_prices',forbidden)
    s,m=fit_gaussian(X,y);assert np.isfinite(forecast_gaussian(f.loc[e],s,m)).all()
