# stock-clusters

Groups stocks that move together using price moves alone, then tests whether those groups help spread risk.

![Correlation matrix before and after grouping](docs/clusters.png)

## Run it

```bash
pip install -e .
stock-clusters
```

Use `--prices yours.csv --sectors ""` for your own data: a date column, then one column per ticker.

## What it finds

From 47 stocks with no sector labels, it finds 7 groups, and **all 47 stocks land with their own sector**. It also splits travel in two without being told: airlines (AAL, DAL, UAL, LUV, ALK) and hotels, cruises and booking (MAR, RCL, CCL, EXPE).

The stocks were picked from six distinct sectors, so this is an easier test than the whole market.

## How it works

1. Remove each stock's link to the average stock. Otherwise everything looks related, because the whole market moves together.
2. Turn correlations into distances and build a tree with Ward linkage.
3. Choose the number of groups with the silhouette score.
4. Build a portfolio with Hierarchical Risk Parity (Lopez de Prado, 2016), which splits money down a tree so that similar stocks share one slice of risk.

## Does it spread risk?

Rebalanced every 21 days from the previous year of data, February 2014 to February 2018, with 0.05% trading costs:

| | Return per year | Volatility | Sharpe | Worst drop |
|---|---|---|---|---|
| Equal weight | 14.5% | 13.8% | 1.05 | -16.1% |
| Inverse variance | 9.2% | 11.7% | 0.82 | -12.7% |
| HRP (clusters) | 9.1% | 11.8% | 0.80 | -12.0% |

![Portfolio growth](docs/portfolios.png)

It did cut risk: lower volatility and a smaller worst drop than equal weight. But it gave up return in a rising market, and it **barely differed from inverse variance**, a much simpler rule that ignores the groups. On this data, the clusters are better for understanding risk than for beating a simple rule.

## Limits

- Four mostly rising years is one market regime.
- Only companies with a full five-year history are included, so failures are missing.
- Prices exclude dividends, which understates returns, most of all for high-dividend stocks.

## Data

Real daily closes, February 2013 to February 2018, from the [plotly/datasets](https://github.com/plotly/datasets) copy of the S&P 500 five-year dataset.

## Tests

`pip install -e ".[dev]" && pytest`

Not investment advice.
