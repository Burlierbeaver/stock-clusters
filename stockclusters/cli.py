import argparse
from pathlib import Path

import pandas as pd

from .cluster import find_groups, remove_market, returns
from .portfolio import stats, walk_forward


def main(argv=None):
    ap = argparse.ArgumentParser(description="Group stocks that move together.")
    ap.add_argument("--prices", default="data/prices.csv", help="CSV: a date column, then one column per ticker")
    ap.add_argument("--sectors", default="data/sectors.csv", help="only used to name and score the groups")
    ap.add_argument("--groups", type=int, help="force a number of groups")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)

    prices = pd.read_csv(a.prices, index_col=0, parse_dates=True)
    corr = remove_market(returns(prices)).corr()
    labels, order = find_groups(corr, a.groups)
    sector = None
    names = {g: f"group {g}" for g in labels.unique()}
    if a.sectors and Path(a.sectors).exists():
        sector = pd.read_csv(a.sectors, index_col=0)["sector"].reindex(labels.index).fillna("?")
        names = {g: " + ".join(s for s, c in sector[labels == g].value_counts().items() if c > 1)
                 or sector[labels == g].iloc[0] for g in names}
        for name in {n for n in names.values() if list(names.values()).count(n) > 1}:
            for i, g in enumerate([g for g in dict.fromkeys(labels[order]) if names[g] == name], 1):
                names[g] = f"{name} {i}"
    print(f"{len(labels)} stocks, {labels.nunique()} groups found from price moves alone\n")
    for g in dict.fromkeys(labels[order]):
        print(f"  {names[g]:<16} {' '.join(t for t in order if labels[t] == g)}")
    if sector is not None:
        hit = sum((sector[labels == g].value_counts().iloc[0]) for g in names)
        print(f"\n{hit}/{len(labels)} stocks sit in a group led by their own sector")

    daily = walk_forward(prices)
    print(f"\nOut of sample, {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}, 5 bps trading cost")
    print(stats(daily).to_string(float_format="{:.3f}".format))

    from .plot import curves, heatmaps

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    heatmaps(corr, labels, order, names, out / "clusters.png")
    curves(daily, out / "portfolios.png")
    print(f"\nwrote {out}/clusters.png and {out}/portfolios.png")


if __name__ == "__main__":
    main()
