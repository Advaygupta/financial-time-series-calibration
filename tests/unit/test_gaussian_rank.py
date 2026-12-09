"""Accepted primary rank failure policy, distinct from permissive diagnostics."""
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from src.gaussian import fit_gaussian,forecast_gaussian,GaussianRankError
from tests.independent_verification.test_gaussian_mathematics import controlled,window
from tests.independent_verification.gaussian_reference import fit_library_diagnostic


@pytest.mark.parametrize('kind',['constant_predictors','collinear','near_collinear','underdetermined','one_row'])
def test_primary_rejects_rank_loss_with_diagnostics_and_no_retry(kind,monkeypatch):
    X,y=controlled(kind);original=LinearRegression.fit;calls=[]
    def track(self,*args,**kw):
        calls.append((args[0].shape,self.get_params(),kw.copy()))
        return original(self,*args,**kw)
    monkeypatch.setattr(LinearRegression,'fit',track)
    with pytest.raises(GaussianRankError) as failure:fit_gaussian(X,y)
    d=failure.value.diagnostics
    assert d['centered_feature_rank']<4 and d['training_observations']==len(X)
    assert len(d['feature_names'])==4 and len(d['singular_values'])==min(len(X),4)
    assert d['dense_relative_singular_cutoff']==1e-6
    assert d['absolute_singular_cutoff']==1e-6*d['singular_values'][0]
    assert d['underdetermined']==(len(X)<5)
    assert len(calls)==1 and calls[0][0][1]==4
    assert calls[0][1]['positive'] is False and calls[0][2]=={}
    json.dumps(d,allow_nan=False)


@pytest.mark.parametrize('kind',['full_rank','near_constant'])
def test_full_rank_library_solution_is_unchanged(kind):
    X,y=controlled(kind);s,m=fit_gaussian(X,y);ds,dm=fit_library_diagnostic(X,y)
    assert m.rank_==4
    np.testing.assert_array_equal(s.mean_,ds.mean_)
    np.testing.assert_array_equal(m.coef_,dm.coef_)
    assert m.intercept_==dm.intercept_


def test_ill_conditioned_but_full_numerical_rank_not_arbitrarily_rejected():
    X,y=controlled('full_rank');noise=np.random.default_rng(4).normal(size=len(X))
    X.iloc[:,1]=X.iloc[:,0]+1e-4*noise
    s,m=fit_gaussian(X,y)
    assert m.rank_==4 and m.singular_[0]/m.singular_[-1]>1e4
    assert np.isfinite(forecast_gaussian(X,s,m)).all()


def test_diagnostic_objects_cannot_enter_canonical_forecast():
    X,y=controlled('collinear');s,m=fit_library_diagnostic(X,y)
    with pytest.raises(ValueError):forecast_gaussian(X,s,m)


@pytest.mark.parametrize('id',['S1','S2'])
def test_main_synthetic_outputs_exactly_preserved(target_snapshots,id):
    t,f,e,tr,pr=window(target_snapshots[id][0]);X=f.loc[tr];y=t.loc[tr,'target_return']
    s,m=fit_gaussian(X,y);ds,dm=fit_library_diagnostic(X,y)
    np.testing.assert_array_equal(m.coef_,dm.coef_);assert m.intercept_==dm.intercept_
    np.testing.assert_array_equal(m.predict(s.transform(f.loc[pr])),dm.predict(ds.transform(f.loc[pr])))
