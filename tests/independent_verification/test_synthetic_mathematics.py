"""Independent reference identities, hand examples and finite-sample diagnostics.

No Block 2 target builder or Block 3 EWMA algorithm is implemented here.
"""
import math
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, chi2, binom, skew, kurtosis
from src.synthetic import generate_dataset, ar_garch, synthetic_settings


@pytest.mark.parametrize('dataset_id', list(synthetic_settings()['datasets']))
def test_independent_sequential_prices_and_alignment(dataset_id):
    data=generate_dataset(dataset_id)
    r=data.truth.generated_return.to_numpy(); p=data.prices.adjusted_close.to_numpy()
    seq=[data.specification['initial_price']]
    for ret in r: seq.append(seq[-1]*math.exp(float(ret)))
    # Accumulation order differs; conservative 1e-12 relative allowance for 8607 steps.
    np.testing.assert_allclose(p,seq,rtol=1e-12,atol=0)
    np.testing.assert_allclose(np.log(p[1:]/p[:-1]),r,rtol=0,atol=3e-15)
    assert p[0]==data.specification['initial_price']
    assert p[-1]==pytest.approx(p[0]*math.exp(math.fsum(r)),rel=1e-12)
    assert np.all(p[1:][r==0]==p[:-1][r==0])
    pd.testing.assert_index_equal(pd.DatetimeIndex(data.truth.realization_date),pd.DatetimeIndex(data.prices.trading_date.iloc[1:]),check_names=False)


def test_garch_hand_calculated_known_innovations():
    # Explicit values calculated before calling generator. No recursive reference loop.
    v=np.array([.000092,.0000848,.000085104,.00008540192])
    m2=.0005
    m3=.0005+.1*math.sqrt(.0000848)
    m4=.0005+.1*(m3-math.sqrt(.000085104)-.0005)
    m=np.array([.0005,m2,m3,m4]); z=np.array([0.,1.,-1.,2.])
    g=ar_garch(4,innovations=z)
    np.testing.assert_allclose(g.conditional_variance,v,rtol=2e-14,atol=0)
    np.testing.assert_allclose(g.conditional_mean,m,rtol=2e-14,atol=0)
    np.testing.assert_allclose(g.shock,np.sqrt(v)*z,rtol=2e-14,atol=0)
    np.testing.assert_allclose(g.generated_return,m+np.sqrt(v)*z,rtol=2e-14,atol=0)
    expected=[.5*(1+math.erf(float(x)/math.sqrt(2))) for x in m/np.sqrt(v)]
    np.testing.assert_allclose(g.true_positive_probability,expected,atol=2e-16,rtol=0)


def test_full_garch_lagged_state_identities():
    g=generate_dataset('S2').truth
    r=g.generated_return.to_numpy(); v=g.conditional_variance.to_numpy(); e=g.shock.to_numpy()
    z=np.random.Generator(np.random.PCG64(43)).standard_normal(len(g))
    np.testing.assert_allclose(v,2e-6+.08*np.r_[0.,e[:-1]]**2+.9*np.r_[.0001,v[:-1]],rtol=2e-14)
    np.testing.assert_allclose(g.conditional_mean,.0005+.1*(np.r_[.0005,r[:-1]]-.0005),rtol=0,atol=1e-18)
    # Python x**0.5 versus np.sqrt can differ by one rounding unit.
    np.testing.assert_allclose(e,z*np.sqrt(v),rtol=4*np.finfo(float).eps,atol=1e-18)
    np.testing.assert_allclose(r,g.conditional_mean+e,rtol=0,atol=1e-18)
    np.testing.assert_allclose(g.standardized_innovation,z,rtol=0,atol=1e-15)
    assert (v>0).all() and np.isfinite(v).all() and np.ptp(v)>0
    probability=[.5*math.erfc(-float(m)/math.sqrt(2*float(var))) for m,var in zip(g.conditional_mean,v)]
    np.testing.assert_allclose(g.true_positive_probability,probability,atol=2e-16,rtol=0)


def check_normal_sample(x, mu, sigma):
    """Diagnostic bounds, not exact population requirements or performance claims.

    6 SE moment/ACF bounds; exact 1-1e-7 chi-square and binomial central bounds.
    Conservative multiple-diagnostic screening under known IID normal generation.
    """
    n=len(x); z=(x-mu)/sigma
    assert abs(z.mean())<6/math.sqrt(n)
    variance_stat=(n-1)*np.var(z,ddof=1)
    assert chi2.ppf(5e-8,n-1)<variance_stat<chi2.ppf(1-5e-8,n-1)
    p=norm.cdf(mu/sigma); positives=(x>0).sum()
    assert binom.ppf(5e-8,n,p)<=positives<=binom.ppf(1-5e-8,n,p)
    assert abs(pd.Series(z).autocorr())<6/math.sqrt(n)
    assert abs(pd.Series(z**2).autocorr())<6/math.sqrt(n)
    assert abs(skew(z,bias=False))<6*math.sqrt(6/n)
    assert abs(kurtosis(z,fisher=True,bias=False))<6*math.sqrt(24/n)


def test_s1_finite_sample_diagnostics():
    check_normal_sample(generate_dataset('S1').truth.generated_return.to_numpy(),.0005,.01)
    assert norm.cdf(.05)==pytest.approx(.5199388058383725,abs=1e-15)


def test_s2_innovation_diagnostics_only():
    # Unconditional AR-GARCH returns are not IID Gaussian. Test the known z_t here.
    check_normal_sample(generate_dataset('S2').truth.standardized_innovation.to_numpy(),0.,1.)


def test_handcrafted_known_reference_quantities():
    d=generate_dataset('S3.1'); r=d.truth.generated_return.to_numpy()
    assert len(r)==60 and len(d.prices)==61
    assert ((r>0).sum(),(r<0).sum(),(r==0).sum())==(24,24,12)
    assert abs(math.fsum(r)/60)<1e-17
    assert np.mean(r>0)==.4
    assert np.mean(r[:5])==pytest.approx(.002,abs=1e-17)
    assert abs(np.mean(r[:20]))<1e-17
    assert np.mean(r[:20]**2)==pytest.approx(.00015,abs=1e-17)
    assert d.prices.adjusted_close.iloc[-1]==pytest.approx(100.,abs=1e-12)


def test_zero_volatility_and_future_fixture_references():
    d=generate_dataset('S3.3'); r=d.truth.generated_return.to_numpy()
    assert len(r)==60 and np.all(r[:25]==0) and r[25]==.01
    assert np.all(d.prices.adjusted_close.iloc[:26]==100.)
    # Known scalar references for the specified future EWMA work; no feature module.
    assert np.mean(r[:20]**2)==0
    assert .06*r[25]**2==pytest.approx(.000006,abs=1e-20)
    assert math.sqrt(.000006)==pytest.approx(.002449489742783178,abs=1e-18)
    a,b=generate_dataset('S3.8a'),generate_dataset('S3.8b')
    pd.testing.assert_frame_equal(a.prices.iloc[:31],b.prices.iloc[:31])
    assert not np.array_equal(a.prices.adjusted_close.iloc[31:],b.prices.adjusted_close.iloc[31:])
    # Block 7 must still test the actual forecasting pipeline's future invariance.


def test_target_fixture_contains_exact_zero_and_both_signs():
    d=generate_dataset('S3.2')
    np.testing.assert_array_equal(d.truth.generated_return,[.01,-.02,0.,0.,.015,-.01])
    p=d.prices.adjusted_close.to_numpy()
    assert p[2]==p[3]==p[4]
