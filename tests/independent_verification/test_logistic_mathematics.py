"""Independent population scaling, logistic reconstruction and objective checks."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.optimize._numdiff import approx_derivative
from src.features import FEATURE_COLUMNS, build_features, feature_diagnostics
from src.targets import build_targets
from src.logistic import fit_logistic, forecast_logistic

_spec=importlib.util.spec_from_file_location('logistic_reference',Path(__file__).with_name('logistic_reference.py'))
ref=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ref)


def window(prices):
    t=build_targets(prices).set_index('origin')
    f=build_features(t.log_return); eligible=feature_diagnostics(f).feature_eligible
    train=eligible & t.target_binary.notna()
    if len(f)>100:
        train &= t.target_date.le('2008-12-31')
        pred=eligible & t.target_date.between('2009-01-01','2009-01-31')
    else: pred=eligible
    return f.loc[train],t.loc[train,'target_binary'],f.loc[pred]


@pytest.mark.parametrize('dataset_id',['S1','S2','S3.1','S3.3','S3.8a','S3.8b'])
def test_independent_scaling_scores_probabilities_and_optimization(target_snapshots,dataset_id):
    X,y,V=window(target_snapshots[dataset_id][0]); scaler,model=fit_logistic(X,y)
    means,var,scale=ref.scaling_reference(X)
    np.testing.assert_allclose(scaler.mean_,means,rtol=2e-14,atol=5e-17)
    np.testing.assert_allclose(scaler.var_,var,rtol=2e-14,atol=5e-17)
    np.testing.assert_allclose(scaler.scale_,scale,rtol=2e-14,atol=5e-17)
    theta=np.r_[model.intercept_,model.coef_[0]]
    Z=(X.to_numpy()-means)/scale; yy=y.to_numpy(dtype=float)
    for frame in (X,V):
        independent=(frame.to_numpy()-means)/scale
        np.testing.assert_allclose(scaler.transform(frame),independent,rtol=0,atol=ref.SCALE_ATOL)
        scores=theta[0]+independent@theta[1:]
        np.testing.assert_allclose(model.decision_function(scaler.transform(frame)),scores,rtol=0,atol=ref.PROB_ATOL)
        np.testing.assert_allclose(forecast_logistic(frame,scaler,model),ref.sigmoid(scores),rtol=0,atol=ref.PROB_ATOL)
    ordinary=var>len(X)*np.finfo(float).eps*var+(len(X)*means*np.finfo(float).eps)**2
    np.testing.assert_allclose(Z[:,ordinary].mean(axis=0),0,rtol=0,atol=ref.SCALE_ATOL)
    np.testing.assert_allclose(Z[:,ordinary].var(axis=0),1,rtol=0,atol=ref.SCALE_ATOL)
    objective,gradient=ref.objective_gradient(theta,Z,yy)
    assert np.max(abs(gradient))<ref.GRAD_ATOL
    assert abs(forecast_logistic(X,scaler,model).mean()-yy.mean())<ref.GRAD_ATOL
    optimum=ref.optimize_reference(Z,yy)
    # At float64 objective precision trust-exact may stop without success=True.
    # Require the explicit diagnostics, never substitute its status with success.
    assert np.max(abs(optimum.jac))<ref.GRAD_ATOL, optimum.message
    assert abs(objective-optimum.fun)<ref.OBJECTIVE_ATOL
    np.testing.assert_allclose(theta,optimum.x,rtol=0,atol=ref.PARAM_ATOL)
    Zv=(V.to_numpy()-means)/scale
    np.testing.assert_allclose(ref.sigmoid(theta[0]+Zv@theta[1:]),ref.sigmoid(optimum.x[0]+Zv@optimum.x[1:]),rtol=0,atol=ref.OPT_PROB_ATOL)


@pytest.mark.parametrize('kind',['constant','near_constant','collinear','separable','imbalanced'])
def test_controlled_optimization_and_reproducibility(kind):
    rng=np.random.default_rng(5); a=rng.normal(size=(100,4)); a[:,3]=abs(a[:,3])+.2
    y=np.tile([0.,1.],50)
    if kind=='constant': a[:]=[2.,3.,4.,.1]; y=np.r_[np.ones(25),np.zeros(75)]
    elif kind=='near_constant': a[:,0]=1e10+np.tile([0,1e-5],50)
    elif kind=='collinear': a[:,1]=a[:,0]; a[:,2]=2*a[:,0]
    elif kind=='separable': y=(a[:,0]>0).astype(float)
    elif kind=='imbalanced': y[:]=0; y[0]=1
    X=pd.DataFrame(a,index=pd.bdate_range('2000-01-03',periods=100),columns=FEATURE_COLUMNS); y=pd.Series(y,index=X.index)
    scaler,model=fit_logistic(X,y); second_scaler,second_model=fit_logistic(X,y)
    np.testing.assert_array_equal(model.coef_,second_model.coef_)
    np.testing.assert_array_equal(model.intercept_,second_model.intercept_)
    np.testing.assert_array_equal(model.n_iter_,second_model.n_iter_)
    mu,var,scale=ref.scaling_reference(X); Z=(a-mu)/scale; theta=np.r_[model.intercept_,model.coef_[0]]
    np.testing.assert_allclose(scaler.scale_,scale,rtol=2e-14,atol=5e-17)
    if kind=='near_constant': assert scaler.scale_[0]==1 and scaler.var_[0]>0
    if kind=='constant':
        np.testing.assert_allclose(model.coef_,0,rtol=0,atol=1e-12)
        np.testing.assert_allclose(model.intercept_,np.log(1/3),rtol=0,atol=2e-7)
        np.testing.assert_allclose(forecast_logistic(X,scaler,model),.25,rtol=0,atol=ref.GRAD_ATOL)
    value,g=ref.objective_gradient(theta,Z,y.to_numpy())
    assert np.max(abs(g))<ref.GRAD_ATOL
    independent=ref.optimize_reference(Z,y.to_numpy())
    assert np.max(abs(independent.jac))<ref.GRAD_ATOL
    assert abs(value-independent.fun)<ref.OBJECTIVE_ATOL
    np.testing.assert_allclose(theta,independent.x,rtol=0,atol=ref.PARAM_ATOL)


@pytest.mark.parametrize('theta',[np.zeros(5),np.array([.4,-.2,.7,-.1,.3]),np.array([-2.,1.,-.5,.3,.1])])
def test_analytical_gradient_and_hessian_against_numerical_derivatives(theta):
    X=np.random.default_rng(2).normal(size=(30,4)); y=np.tile([0,1],15)
    numerical=approx_derivative(lambda t:np.array([ref.objective_gradient(t,X,y)[0]]),theta,method='3-point').ravel()
    np.testing.assert_allclose(ref.objective_gradient(theta,X,y)[1],numerical,rtol=0,atol=1e-9)
    h=approx_derivative(lambda t:ref.objective_gradient(t,X,y)[1],theta,method='3-point')
    np.testing.assert_allclose(ref.hessian(theta,X,y),h,rtol=0,atol=1e-9)


def test_unpenalized_intercept_and_hand_example():
    # X*=0, one positive and three zero labels: optimum log odds log(1/3).
    X=np.zeros((4,4)); y=np.array([1.,0,0,0]); theta=np.r_[np.log(1/3),np.zeros(4)]
    value,g=ref.objective_gradient(theta,X,y)
    np.testing.assert_allclose(g,0,rtol=0,atol=1e-16)
    np.testing.assert_allclose(value,-(.25*np.log(.25)+.75*np.log(.75)),rtol=0,atol=1e-15)
    # z = .2 + .4*1 - .1*(-2) + .3*0 + .5*.2 = .9.
    np.testing.assert_allclose(ref.sigmoid(np.array([.9])),.7109495026250039,rtol=0,atol=1e-16)


@pytest.mark.parametrize('dataset_id',['S3.2','S3.6'])
def test_short_frozen_bundles_are_eligibility_failures(target_snapshots,dataset_id):
    X,y,V=window(target_snapshots[dataset_id][0]); assert X.empty and V.empty
    with pytest.raises(ValueError,match='Empty'): fit_logistic(X,y)


def test_frozen_zero_targets_and_zero_volatility_exclusions(target_snapshots):
    t=build_targets(target_snapshots['S3.3'][0]).set_index('origin'); f=build_features(t.log_return); d=feature_diagnostics(f)
    assert (t.loc[t.target_return.eq(0),'target_binary']==0).all()
    assert d.zero_volatility.sum()==6
    assert not d.loc[d.zero_volatility,'feature_eligible'].any()
    assert f.isna().any(axis=1).sum()==20


def test_s1_theoretical_probability_is_reference_only():
    from math import erf,sqrt
    assert abs(.5*(1+erf(.05/sqrt(2)))-.5199388058383725)<2e-16


@pytest.mark.parametrize('dataset_id',['S1','S2'])
@pytest.mark.parametrize('cutoff',['2000-12-31','2015-12-31','2025-12-31'])
def test_additional_single_window_convergence_samples(target_snapshots,dataset_id,cutoff):
    t=build_targets(target_snapshots[dataset_id][0]).set_index('origin')
    f=build_features(t.log_return); e=feature_diagnostics(f).feature_eligible
    train=e & t.target_binary.notna() & t.target_date.le(cutoff)
    X=f.loc[train]; y=t.loc[train,'target_binary']; s,m=fit_logistic(X,y)
    mu,var,scale=ref.scaling_reference(X); Z=(X.to_numpy()-mu)/scale
    theta=np.r_[m.intercept_,m.coef_[0]]
    assert np.max(abs(ref.objective_gradient(theta,Z,y.to_numpy(dtype=float))[1]))<ref.GRAD_ATOL
    assert m.n_iter_[0]<1000 and np.isfinite(theta).all()
    s2,m2=fit_logistic(X,y)
    np.testing.assert_array_equal(m.coef_,m2.coef_)
    np.testing.assert_array_equal(m.intercept_,m2.intercept_)
