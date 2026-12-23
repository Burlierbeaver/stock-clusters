"""Portfolio weights and a walk-forward comparison."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list

from .cluster import tree


def equal(cov):
    return pd.Series(1 / len(cov), cov.index)


def inverse_variance(cov):
    w = 1 / np.diag(cov)
    return pd.Series(w / w.sum(), cov.index)


def hrp(cov):
    """Hierarchical Risk Parity (Lopez de Prado, 2016).

    Order stocks so similar ones sit together, then split the money down the
    ordered list, giving the calmer half more at every split.
    """
    s = np.sqrt(np.diag(cov))
    corr = pd.DataFrame(cov / np.outer(s, s), cov.index, cov.index)
    order = list(cov.index[leaves_list(tree(corr, "single"))])
    w = pd.Series(1.0, order)

    def variance(names):
        sub = cov.loc[names, names]
        v = inverse_variance(sub)
        return float(v @ sub @ v)

    todo = [order]
    while todo:
        group = todo.pop()
        if len(group) < 2:
            continue
        left, right = group[: len(group) // 2], group[len(group) // 2 :]
        a, b = variance(left), variance(right)
        w[left] *= b / (a + b)
        w[right] *= a / (a + b)
        todo += [left, right]
    return w.reindex(cov.index)


STRATEGIES = {"equal weight": equal, "inverse variance": inverse_variance, "HRP (clusters)": hrp}


def walk_forward(prices, lookback=252, hold=21, cost_bps=5, strategies=STRATEGIES):
    """Daily returns per strategy. Weights use only data before each rebalance."""
    r = prices.pct_change().iloc[1:]
    out = {}
    for name, rule in strategies.items():
        held = pd.Series(0.0, r.columns)
        daily = []
        for t in range(lookback, len(r), hold):
            target = rule(r.iloc[t - lookback : t].cov())
            cost = (target - held).abs().sum() * cost_bps / 1e4
            growth = (1 + r.iloc[t : t + hold]).cumprod().mul(target)  # drifts between rebalances
            value = growth.sum(axis=1)
            day = value / value.shift(fill_value=1.0) - 1
            day.iloc[0] -= cost
            daily.append(day)
            held = growth.iloc[-1] / value.iloc[-1]
        out[name] = pd.concat(daily)
    return pd.DataFrame(out)


def stats(daily):
    curve = (1 + daily).cumprod()
    peak = curve.cummax().clip(lower=1)
    return pd.DataFrame({
        "return/yr": curve.iloc[-1] ** (252 / len(daily)) - 1,
        "volatility": daily.std() * np.sqrt(252),
        "sharpe": daily.mean() / daily.std() * np.sqrt(252),
        "worst drop": (curve / peak - 1).min(),
    })
