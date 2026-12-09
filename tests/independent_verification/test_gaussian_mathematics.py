"""Independent least squares, OLS identities, EWMA usage and Gaussian probabilities."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from src.features import FEATURE_COLUMNS,build_features,feature_diagnostics
from src.targets import build_targets
from src.gaussian import fit_gaussian,forecast_gaussian,gaussian_components,GaussianRankError
from tests.independent_verification.logistic_reference import scaling_reference
from tests.independent_verification.test_features_mathematics import scalar_reference
from tests.independent_verification.gaussian_reference import (augmented_reference,cdf_reference,truncated_centered_reference,MEAN_ATOL,COEF_ATOL,PROB_ATOL,SCALE_ATOL,ORTHOGONALITY_RTOL,fit_library_diagnostic,library_components_diagnostic)


def window(prices,main=True):
    t=build_targets(prices).set_index('origin');f=build_features(t.log_return);e=feature_diagnostics(f).feature_eligible
    tr=e & t.target_return.notna();pr=e.copy()
    if main and len(t)>100:
        tr &= t.target_date.le('2008-12-31');pr &= t.target_date.between('2009-01-01','2009-01-31')
    return t,f,e,tr,pr


@pytest.mark.parametrize('id',['S1','S2','S3.1','S3.3','S3.8a','S3.8b'])
def test_independent_scaling_ols_and_probability_reconstruction(target_snapshots,id):
    t,f,e,tr,pr=window(target_snapshots[id][0]);X=f.loc[tr];y=t.loc[tr,'target_return'];V=f.loc[pr]
    if id=='S3.1':
        with pytest.raises(GaussianRankError):fit_gaussian(X,y)
        s,m=fit_library_diagnostic(X,y)
    else:s,m=fit_gaussian(X,y)
    mu,var,scale=scaling_reference(X)
    for actual,expected in [(s.mean_,mu),(s.var_,var),(s.scale_,scale)]:np.testing.assert_allclose(actual,expected,rtol=2e-14,atol=5e-17)
    Z=(X.to_numpy()-mu)/scale;A,theta,rank,singular=augmented_reference(Z,y)
    actual=np.r_[m.intercept_,m.coef_];res=y.to_numpy()-A@actual;refres=y.to_numpy()-A@theta
    if rank==5:np.testing.assert_allclose(actual,theta,rtol=0,atol=COEF_ATOL)
    np.testing.assert_allclose(A@actual,A@theta,rtol=0,atol=MEAN_ATOL)
    assert abs(res@res-refres@refres)<1e-12*max(1.,y@y)
    assert max(abs(A.T@res))<=ORTHOGONALITY_RTOL*np.linalg.norm(A,2)*np.linalg.norm(y)
    assert abs(res.mean())<MEAN_ATOL and abs(m.intercept_-y.mean())<MEAN_ATOL
    assert abs((A@actual).mean()-y.mean())<MEAN_ATOL
    for frame in (X,V):
        independent=(frame.to_numpy()-mu)/scale
        np.testing.assert_allclose(s.transform(frame),independent,rtol=0,atol=SCALE_ATOL)
        mean=actual[0]+independent@actual[1:];ratio=mean/frame.ewma_volatility.to_numpy()
        components=(library_components_diagnostic(frame,s,m) if id=='S3.1' else gaussian_components(frame,s,m))
        np.testing.assert_allclose(components.conditional_mean,mean,rtol=0,atol=MEAN_ATOL)
        np.testing.assert_allclose(components.mean_to_volatility,ratio,rtol=0,atol=1e-11)
        np.testing.assert_array_equal(components.ewma_volatility,frame.ewma_volatility)
        np.testing.assert_allclose(components.p_G,cdf_reference(ratio),rtol=0,atol=PROB_ATOL)
        np.testing.assert_allclose(components.p_G,norm.sf(0,loc=mean,scale=frame.ewma_volatility),rtol=0,atol=PROB_ATOL)
    ordinary=var>len(X)*np.finfo(float).eps*var+(len(X)*mu*np.finfo(float).eps)**2
    np.testing.assert_allclose(Z[:,ordinary].mean(axis=0),0,rtol=0,atol=SCALE_ATOL)
    np.testing.assert_allclose(Z[:,ordinary].var(axis=0),1,rtol=0,atol=SCALE_ATOL)


@pytest.mark.parametrize('id',['S1','S2','S3.1','S3.3','S3.8a','S3.8b'])
def test_decimal_ewma_denominator_and_origin_alignment(target_snapshots,id):
    t,f,e,tr,pr=window(target_snapshots[id][0]);reference=scalar_reference(t.log_return)
    np.testing.assert_allclose(f.ewma_volatility.to_numpy(),reference[:,3],rtol=2e-14,atol=2e-17,equal_nan=True)
    if id=='S3.1':
        with pytest.raises(GaussianRankError):fit_gaussian(f.loc[tr],t.loc[tr,'target_return'])
        s,m=fit_library_diagnostic(f.loc[tr],t.loc[tr,'target_return']);out=library_components_diagnostic(f.loc[pr],s,m)
    else:
        s,m=fit_gaussian(f.loc[tr],t.loc[tr,'target_return']);out=gaussian_components(f.loc[pr],s,m)
    positions=np.flatnonzero(pr)
    np.testing.assert_allclose(out.ewma_volatility,reference[positions,3],rtol=2e-14,atol=2e-17)
    assert out.index.equals(f.loc[pr].index)
    assert t.loc[out.index,'target_date'].notna().sum() in (len(out),len(out)-1)
    # Raw sd, not variance or standardized volatility, is preserved exactly.
    np.testing.assert_array_equal(out.ewma_volatility,f.loc[pr,'ewma_volatility'])


def controlled(kind):
    a=np.random.default_rng(16).normal(size=(60,4));a[:,3]=abs(a[:,3])+.2;y=.003+.001*a[:,0]-.002*a[:,1]
    if kind=='constant_predictors':a[:]=[1.,2.,3.,.5]
    elif kind=='near_constant':a[:,0]=1e10+np.tile([0,1e-5],30)
    elif kind=='collinear':a[:,1]=a[:,0];a[:,2]=2*a[:,0]
    elif kind=='near_collinear':
        noise=np.random.default_rng(13).normal(size=60);a[:,1]=a[:,0]+1e-8*noise;y=.01*noise
    elif kind=='underdetermined':a=a[:3];y=y[:3]
    elif kind=='one_row':a=a[:1];y=y[:1]
    X=pd.DataFrame(a,index=pd.bdate_range('2000-01-03',periods=len(a)),columns=FEATURE_COLUMNS)
    return X,pd.Series(y,index=X.index)


@pytest.mark.parametrize('kind',['full_rank','constant_predictors','near_constant','collinear','near_collinear','underdetermined','one_row'])
def test_controlled_rank_conventions_and_reproducibility(kind):
    X,y=controlled(kind);s,m=fit_library_diagnostic(X,y);s2,m2=fit_library_diagnostic(X,y)
    if m.rank_<4:
        with pytest.raises(GaussianRankError) as failure:fit_gaussian(X,y)
        assert failure.value.diagnostics["centered_feature_rank"]==m.rank_
    else:
        cs,cm=fit_gaussian(X,y)
        np.testing.assert_array_equal(cm.coef_,m.coef_)
    np.testing.assert_array_equal(m.coef_,m2.coef_);assert m.intercept_==m2.intercept_
    Z=s.transform(X);theta,rank,singular=truncated_centered_reference(Z,y.to_numpy())
    assert rank==m.rank_
    np.testing.assert_allclose(m.singular_,singular,rtol=5e-14,atol=5e-14)
    # Prediction agreement, rather than unique coefficients, is the general claim.
    np.testing.assert_allclose(m.predict(Z),theta[0]+Z@theta[1:],rtol=1e-10,atol=1e-11)
    if kind=='near_constant':assert s.scale_[0]==1 and s.var_[0]>0
    if kind=='constant_predictors':
        np.testing.assert_allclose(m.coef_,0,rtol=0,atol=1e-15);assert abs(m.intercept_-y.mean())<1e-15
    if kind=='near_collinear':
        A,ordinary,ordinary_rank,sv=augmented_reference(Z,y)
        assert ordinary_rank==5 and m.rank_==3
        assert np.linalg.norm(y-m.predict(Z))>1e-3
        assert np.linalg.norm(y-A@ordinary)<1e-8
        # This deliberate difference is a cutoff decision, not a relaxed tolerance.
        assert max(abs(ordinary[1:]-m.coef_))>1e4


def test_hand_known_affine_solution():
    X,_=controlled('full_rank');truth=np.array([.001,-.002,.0003,.004]);y=pd.Series(.003+X.to_numpy()@truth,index=X.index)
    s,m=fit_gaussian(X,y)
    np.testing.assert_allclose(m.coef_,truth*s.scale_,rtol=0,atol=1e-15)
    assert abs(m.intercept_-(.003+s.mean_@truth))<1e-15
    np.testing.assert_allclose(gaussian_components(X,s,m).conditional_mean,y,rtol=0,atol=1e-15)


def test_nonunique_solutions_training_equal_future_can_differ():
    X,y=controlled('collinear');s,m=fit_library_diagnostic(X,y);Z=s.transform(X);A=np.column_stack([np.ones(len(X)),Z])
    theta=np.r_[m.intercept_,m.coef_];alternative=theta+np.array([0.,1.,-1.,0.,0.])
    np.testing.assert_allclose(A@theta,A@alternative,rtol=0,atol=1e-15)
    future=np.array([1.,1.,0.,0.,0.]);assert abs(future@theta-future@alternative)==pytest.approx(1)


@pytest.mark.parametrize('mu,sd,expected',[(0,.01,.5),(.01,.01,.8413447461),(-.01,.01,.1586552539),(.02,.01,.9772498681),(-.02,.01,.0227501319),(.003,.006,.6914624613)])
def test_hand_probability_examples(mu,sd,expected):
    X,y=controlled('full_rank');s,m=fit_gaussian(X,y);m.coef_[:]=0;m.intercept_=float(mu);V=X.iloc[:1].copy();V['ewma_volatility']=sd
    assert forecast_gaussian(V,s,m).iloc[0]==pytest.approx(expected,rel=0,abs=5e-11)
    assert abs(forecast_gaussian(V,s,m).iloc[0]-cdf_reference([mu/sd])[0])<2e-16


def test_probability_symmetry_monotonicity_and_scale_properties():
    X,y=controlled('full_rank');s,m=fit_gaussian(X,y);m.coef_[:]=0
    probs=[]
    for mean in [-.02,-.01,0.,.01,.02]:
        m.intercept_=mean;V=X.iloc[:1].copy();V['ewma_volatility']=.01;probs.append(forecast_gaussian(V,s,m).iloc[0])
    assert np.all(np.diff(probs)>0) and probs[2]==.5
    np.testing.assert_allclose(np.array(probs)+np.array(probs)[::-1],1,rtol=0,atol=2e-16)
    for mean in [-.003,.003]:
        distances=[]
        for sd in [.001,.01,.1]:
            m.intercept_=mean;V['ewma_volatility']=sd;p=forecast_gaussian(V,s,m).iloc[0];distances.append(abs(p-.5))
            m.intercept_=mean*10;V['ewma_volatility']=sd*10
            assert abs(forecast_gaussian(V,s,m).iloc[0]-p)<2e-16
        assert np.all(np.diff(distances)<0)


@pytest.mark.parametrize('id',['S3.2','S3.6'])
def test_short_bundle_expected_eligibility_failure(target_snapshots,id):
    t,f,e,tr,pr=window(target_snapshots[id][0]);assert not e.any()
    with pytest.raises(ValueError,match='Empty'):fit_gaussian(f.loc[tr],t.loc[tr,'target_return'])


def test_near_constant_population_statistics_with_decimal_reference():
    from decimal import Decimal,localcontext
    X,y=controlled('near_constant');scaler,model=fit_gaussian(X,y)
    with localcontext() as context:
        context.prec=60
        values=[Decimal.from_float(float(v)) for v in X.iloc[:,0]]
        mean=sum(values)/Decimal(len(values))
        variance=sum((v-mean)**2 for v in values)/Decimal(len(values))
    # A large-offset numerical-constant column needs a representation-aware check,
    # not the ordinary small-decimal feature's absolute arithmetic allowance.
    mean_error=abs(scaler.mean_[0]-float(mean))
    mean_bound=len(X)*np.finfo(float).eps*abs(float(mean))
    assert mean_error<=mean_bound
    assert abs(scaler.var_[0]-float(variance))<1e-25
    assert scaler.scale_[0]==1
    Z=scaler.transform(X)
    independent=np.array([float(v-Decimal.from_float(float(scaler.mean_[0]))) for v in values])
    np.testing.assert_array_equal(Z[:,0],independent)
    # OLS centers the transformed training matrix internally; its intercept is
    # y.mean() - mean(Z) @ beta, even when finite-precision scaler centering remains.
    assert abs(model.intercept_-(y.mean()-Z.mean(axis=0)@model.coef_))<1e-15
