import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform


def returns(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.isna().any().any():
        raise ValueError("prices have gaps; drop or fill those tickers first")
    return np.log(prices).diff().iloc[1:]


def distance(corr) -> np.ndarray:
    """0 for stocks that move identically, 1 for exact opposites."""
    d = np.sqrt(np.clip((1 - np.asarray(corr)) / 2, 0, 1))
    np.fill_diagonal(d, 0)
    return (d + d.T) / 2


def tree(corr, method="ward"):
    d = squareform(distance(corr), checks=False)
    return optimal_leaf_ordering(linkage(d, method), d)


def remove_market(r: pd.DataFrame) -> pd.DataFrame:
    """Strip each stock's exposure to the average stock.

    Everything rises and falls with the market. What is left shows the groups.
    """
    m = r.mean(axis=1)
    m = m - m.mean()
    beta = r.mul(m, axis=0).sum() / (m**2).sum()
    return r - r.mean() - np.outer(m, beta)


def silhouette(d, labels):
    scores = []
    for i, own in enumerate(labels):
        same = labels == own
        if same.sum() == 1:
            scores.append(0.0)
            continue
        a = d[i, same].sum() / (same.sum() - 1)
        b = min(d[i, labels == k].mean() for k in set(labels) - {own})
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))


def find_groups(corr: pd.DataFrame, k=None, max_k=12):
    """Return (labels, leaf order). The number of groups is picked by silhouette."""
    z = tree(corr)
    d = distance(corr)
    if k is None:
        k = max(range(2, min(max_k, len(corr) - 1) + 1),
                key=lambda n: silhouette(d, fcluster(z, n, "maxclust")))
    labels = pd.Series(fcluster(z, k, "maxclust"), index=corr.index, name="group")
    return labels, corr.index[leaves_list(z)]
