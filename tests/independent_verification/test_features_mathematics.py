"""Independent scalar/Decimal and expanded-weight references; truth is external."""
from decimal import Decimal, localcontext
import math

import numpy as np
import pandas as pd
import pytest

from src.features import build_features, feature_diagnostics
from src.targets import build_targets
from tests.unit.test_features import history

IDS = ("S1", "S2", "S3.1", "S3.2", "S3.3", "S3.6", "S3.8a", "S3.8b")
RTOL = 2e-14  # < 100 float64 eps; EWMA effective memory ~17, plus sqrt/rounding.
ATOL = 2e-17  # absolute cancellation allowance for decimal-scale rolling means.


def scalar_reference(returns):
    """50-digit Decimal EWMA; math.fsum rolling windows; no Pandas rolling/EWM."""
    x = returns.to_numpy(dtype=float)
    out = np.full((len(x), 4), np.nan)
    start = int(len(x) > 0 and math.isnan(x[0]))
    with localcontext() as context:
        context.prec = 50
        v = None
        for i in range(start, len(x)):
            out[i, 0] = x[i]
            for j, w in [(1, 5), (2, 20)]:
                if i-start+1 >= w:
                    out[i, j] = math.fsum(float(a) for a in x[i-w+1:i+1])/w
            if i-start == 19:
                v = sum(Decimal.from_float(float(a))**2 for a in x[start:i+1])/Decimal(20)
            elif v is not None:
                v = Decimal(".94")*v + Decimal(".06")*Decimal.from_float(float(x[i]))**2
            if v is not None:
                out[i, 3] = float(v.sqrt())
    return out


@pytest.mark.parametrize("dataset_id", IDS)
def test_full_history_independent_references(target_snapshots, dataset_id):
    prices, _ = target_snapshots[dataset_id]
    returns = build_targets(prices).set_index("origin").log_return
    actual = build_features(returns)
    expected = scalar_reference(returns)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True)
    np.testing.assert_array_equal(actual.isna(), np.isnan(expected))
    pd.testing.assert_series_equal(actual.latest_return, returns, check_names=False)
    # Independent geometric expansion at the seed, first update and late origins.
    x = returns.to_numpy()
    if len(x) > 20:
        seed = math.fsum(float(a)**2 for a in x[1:21])/20
        for i in sorted({20, 21, len(x)//2, len(x)-1}):
            if i < 20 or i >= len(x):
                continue
            v = .94**(i-20)*seed + .06*math.fsum(.94**(i-k)*float(x[k])**2 for k in range(21, i+1))
            assert actual.iloc[i, 3] == pytest.approx(math.sqrt(v), rel=RTOL, abs=ATOL)


def test_deterministic_pattern_references(target_snapshots):
    f = build_features(build_targets(target_snapshots["S3.1"][0]).set_index("origin").log_return)
    assert f.notna().sum().tolist() == [60, 56, 41, 41]
    assert f.iloc[5, 1] == pytest.approx(.002, abs=3e-15, rel=0)
    assert f.iloc[20, 2] == pytest.approx(0, abs=3e-15, rel=0)
    assert f.iloc[20, 3]**2 == pytest.approx(.00015, abs=1e-17, rel=0)
    assert f.iloc[20, 3] == pytest.approx(.01224744871391589, abs=3e-15, rel=0)


def test_extended_zero_history(target_snapshots):
    x = build_targets(target_snapshots["S3.3"][0]).set_index("origin").log_return
    f = build_features(x)
    masks = feature_diagnostics(f)
    assert (x.iloc[1:26] == 0).all()
    assert f.ewma_volatility.iloc[:20].isna().all()
    assert (f.ewma_volatility.iloc[20:26] == 0).all()
    assert masks.zero_volatility.sum() == 6
    assert not masks.feature_eligible.iloc[:26].any()
    assert masks.feature_eligible.iloc[26:].all()
    assert x.iloc[26] == pytest.approx(.01, abs=3e-15, rel=0)
    assert f.iloc[26, 3]**2 == pytest.approx(.000006, abs=1e-18, rel=0)
    assert f.iloc[26, 3] == pytest.approx(.0024494897427831783, abs=3e-15, rel=0)
    assert len(f) == 61


def test_short_extreme_dataset_is_retained(target_snapshots):
    f = build_features(build_targets(target_snapshots["S3.6"][0]).set_index("origin").log_return)
    np.testing.assert_allclose(f.latest_return.iloc[1:], [0,.7,-.8,.2,-.3,1.2,-1.1,0], atol=3e-15, rtol=0)
    assert f.notna().sum().tolist() == [8, 4, 0, 0]


@pytest.mark.parametrize("shock", [1.2, -1.2, 100., -100.])
def test_shock_after_initialization_and_zero_decay(shock):
    x = history([np.nan]+[.01]*20+[shock, 0.]+[.01]*8)
    f = build_features(x)
    np.testing.assert_allclose(f, scalar_reference(x), rtol=RTOL, atol=ATOL)
    expected = .94*.0001 + .06*shock**2
    assert f.iloc[21, 0] == shock
    assert f.iloc[21, 3]**2 == pytest.approx(expected, rel=1e-15)
    assert f.iloc[22, 3]**2 == pytest.approx(.94*expected, rel=1e-15)


@pytest.mark.parametrize("value", [0., .01, -.01])
def test_constant_uncentered_returns(value):
    f = build_features(history([value]*60))
    np.testing.assert_allclose(f.ewma_volatility.iloc[19:], abs(value), rtol=1e-15, atol=0)


def test_shared_history_includes_final_common_origin(target_snapshots):
    a, b = [build_targets(target_snapshots[k][0]) for k in ("S3.8a", "S3.8b")]
    fa, fb = [build_features(t.set_index("origin").log_return) for t in (a, b)]
    pd.testing.assert_frame_equal(fa.iloc[:31], fb.iloc[:31], check_exact=True)
    assert a.target_return.iloc[30] != b.target_return.iloc[30]
    assert not fa.iloc[31:].equals(fb.iloc[31:])


@pytest.mark.parametrize("cut", [0, 1, 5, 19, 20, 21, 30, 59])
def test_prefix_and_future_perturbation(cut):
    x = history([np.nan]+[.01,-.02,0,.02,-.01]*12)
    f = build_features(x)
    pd.testing.assert_frame_equal(build_features(x.iloc[:cut]), f.iloc[:cut], check_exact=True)
    perturbed = x.copy()
    perturbed.iloc[cut:] = .5
    pd.testing.assert_frame_equal(build_features(perturbed).iloc[:cut], f.iloc[:cut], check_exact=True)


def test_partition_boundaries_do_not_reset_state():
    x = history([np.nan]+[.01]*20+[.3]+[0.]*30+[-.2]+[.01]*30)
    full = build_features(x)
    pieces = [full.iloc[:26], full.iloc[26:52], full.iloc[52:]]
    pd.testing.assert_frame_equal(pd.concat(pieces), full, check_exact=True)
    reference = scalar_reference(x)
    for boundary in (26, 52):
        np.testing.assert_allclose(full.iloc[boundary:boundary+3], reference[boundary:boundary+3], rtol=RTOL, atol=ATOL)
    # Fresh suffix computation is deliberately NOT a state-continuation API.
    assert build_features(x.iloc[26:]).ewma_volatility.iloc[:19].isna().all()
