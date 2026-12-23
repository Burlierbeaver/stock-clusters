import numpy as np
import pandas as pd
import pytest

from stockclusters.cluster import distance, find_groups, remove_market, returns
from stockclusters.portfolio import STRATEGIES, hrp, stats, walk_forward


@pytest.fixture
def prices():
    """Four hidden groups of five, shuffled, plus a market factor."""
    rng = np.random.default_rng(0)
    n = 900
    market = rng.normal(0, 0.01, (n, 1))
    group = np.repeat(rng.normal(0, 0.01, (n, 4)), 5, axis=1)
    r = market + group + rng.normal(0, 0.006, (n, 20))
    cols = [f"{g}{i}" for g in "abcd" for i in range(5)]
    df = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), pd.bdate_range("2020-01-01", periods=n), cols)
    return df[rng.permutation(cols)]


def test_finds_the_hidden_groups(prices):
    labels, order = find_groups(remove_market(returns(prices)).corr())
    assert labels.nunique() == 4
    for g in "abcd":
        assert labels[[c for c in labels.index if c[0] == g]].nunique() == 1
    assert sorted(order) == sorted(prices.columns)


def test_distance_limits():
    d = distance(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    assert d[0, 1] == 1 and d[0, 0] == 0


@pytest.mark.parametrize("rule", STRATEGIES.values())
def test_weights_are_long_only_and_sum_to_one(prices, rule):
    w = rule(prices.pct_change().iloc[1:].cov())
    assert w.sum() == pytest.approx(1)
    assert (w > 0).all()
    assert list(w.index) == list(prices.columns)


def test_hrp_two_assets_is_inverse_variance():
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], ["x", "y"], ["x", "y"])
    assert hrp(cov)["y"] == pytest.approx(0.8)


def test_walk_forward_never_sees_the_future(prices):
    a = walk_forward(prices)
    changed = prices.copy()
    changed.iloc[600:] *= np.random.default_rng(1).uniform(0.5, 2, changed.iloc[600:].shape)
    b = walk_forward(changed)
    pd.testing.assert_frame_equal(a[a.index < prices.index[600]], b[b.index < prices.index[600]])


def test_equal_weight_matches_hand_calculation(prices):
    d = walk_forward(prices, cost_bps=0, strategies={"e": STRATEGIES["equal weight"]})["e"]
    first = prices.iloc[252 : 252 + 22]
    assert (1 + d.iloc[:21]).prod() == pytest.approx((first.iloc[-1] / first.iloc[0]).mean())


def test_gaps_are_rejected(prices):
    prices.iloc[5, 0] = np.nan
    with pytest.raises(ValueError):
        returns(prices)


def test_drawdown():
    s = stats(pd.DataFrame({"x": [0.1, -0.5, 0.2]}))
    assert s.loc["x", "worst drop"] == pytest.approx(-0.5)
