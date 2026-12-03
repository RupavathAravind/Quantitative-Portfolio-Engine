# Quantitative Portfolio Optimization & Stress Testing Engine

Compares seven portfolio allocation methods on 13 US-listed assets with a walk-forward backtest,
stress tests, Monte Carlo and bootstrap simulation, robustness experiments, a SQLite results store
and a Streamlit dashboard.

Research project. Not investment advice.

## 1. Problem

An allocation that looks best on the data used to build it often disappoints afterwards. This project
asks which allocation methods keep working out of sample, in crises and under imperfect estimates.

## 2. Research questions and answers

Run of 2015-01-02 to 2026-08-20; backtest from 2017-02-01. Full tables: [reports/results.md](reports/results.md).

| # | Question | Finding |
|---|---|---|
| 1 | Best risk-adjusted return? | Risk Parity, Sharpe 1.35 (Equal Weight 1.33, SPY 0.87). The gap to Equal Weight is too small to call a winner. |
| 2 | Best in crashes? | Minimum Variance lost least on average over four crisis windows (-8.1%); Black-Litterman lost most (-29.4%). |
| 3 | Does Minimum Variance minimise downside risk? | Lowest volatility (8.9%) and 95% CVaR (1.25%). Risk Parity had a slightly shallower drawdown (-20.4% vs -20.6%). |
| 4 | What if correlations rise? | Equal Weight volatility moves with average correlation (0.81). A correlation shock lifts it from 16.3% to 23.4%. |
| 5 | Sensitivity to estimation error? | Noise in expected returns moves 59% of the Black-Litterman portfolio and 38% of Maximum Sharpe. Risk-only methods ignore it. |
| 6 | Does the simulation method matter? | Four correlated methods agree closely at one year (99% VaR 16.0-16.3%). Block bootstrap shows more 20% drawdowns. Ignoring correlation badly understates risk. |
| 7 | Most robust method? | Risk Parity ranks first across six metrics, and its Sharpe changes by only 0.04 across 1-3 year estimation windows. |

![Walk-forward growth](reports/figures/backtest_growth.png)

## 3. Architecture

```
config/            assets, settings, stress scenarios
data/raw/          committed price snapshot (never modified)
data/processed/    generated prices, returns, results.db (not committed)
src/data/          download, parse, validate
src/preprocessing/ simple, log, cumulative returns
src/analytics/     statistics, correlation, rolling and regime analysis
src/risk/          VaR, CVaR, drawdown, ratios, attribution, automated insights
src/portfolio/     allocation methods and efficient frontier
src/backtesting/   walk-forward engine with transaction costs
src/simulation/    Monte Carlo and bootstrap
src/stress/        historical, shock and covariance stress tests
src/evaluation/    comparison, ranking, robustness experiments
src/database/      SQLite store
src/pipeline.py    runs everything in order
dashboard/         Streamlit app
notebooks/         exploratory data analysis
tests/             pytest suite
```

## 4. Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python main.py                    # full run; writes the database and reports/
streamlit run dashboard/app.py
pytest -q
```

`python main.py --quick` is a faster smoke run that leaves `reports/` untouched. Set the environment
variable `RISK_FREE_RATE` (for example `0.04`) to change the risk-free rate, then run `main.py` again.

## 5. Data pipeline

13 assets (AAPL, MSFT, NVDA, AMZN, JPM, XOM, JNJ, KO, PG, TSLA, SPY, GLD, TLT), 2,925 trading days
each, 38,025 daily records of adjusted OHLCV data from Yahoo Finance via `yfinance`. The loader parses
the raw files, removes duplicate dates and non-positive prices and aligns on common dates. The snapshot
had no missing closes or duplicates. `python -m src.data.download` refreshes it up to today; results
will then differ from those above.

## 6. Methodology

* Simple return `P_t / P_{t-1} - 1`; log return `ln(P_t / P_{t-1})`.
* Annualisation uses 252 days. Sharpe = (mean daily return x 252 - risk-free) / annualised volatility.
  Sortino divides by downside deviation. CAGR is the compounded rate. Calmar = CAGR / |max drawdown|.
* VaR is the loss quantile; CVaR is the average loss at or beyond it (historical and Gaussian).
* Risk contribution of asset i: `w_i (Σw)_i / (w'Σw)`.
* Also computed: correlation and covariance, skewness, excess kurtosis, Jarque-Bera test, beta,
  rolling volatility and correlation, volatility regimes.

## 7. Allocation methods (long only, fully invested)

| Method | Rule |
|---|---|
| Equal Weight | 1/N |
| Inverse Volatility | weight proportional to 1/σ |
| Minimum Variance | minimise `w'Σw` (SLSQP) |
| Maximum Sharpe | maximise `(w'μ - r_f) / sqrt(w'Σw)` |
| Risk Parity | equal risk contribution (convex log-barrier form) |
| Momentum | equal weight in the top 4 by average 3, 6 and 12-month return, positive scores only |
| Black-Litterman | equal-weight equilibrium prior, blended with trailing-return views; utility maximisation |

The Black-Litterman prior uses equal weights because market capitalisations are not in the data, and
its views are simply trailing returns. Read its results as a test of that setup, not of the framework
with real analyst views.

## 8. Backtest

At each month end, weights are estimated from the previous 504 trading days only and apply from the
next day. Holdings drift between rebalances. Costs are 10 bps per unit of turnover. SPY buy-and-hold
is the benchmark. A test changes future data and checks that earlier weights and returns stay identical.

## 9. Stress testing

* **Historical:** 2018 Q4, COVID-19 (2020), 2022 and the 2025 tariff shock, using out-of-sample
  backtest returns. Recovery is counted from the trough, searching beyond the crisis window.
* **Instantaneous shocks:** market, equity, technology, oil, interest-rate, inflation and deflation.
* **Risk model:** volatility doubled, correlations pushed 60% towards 1, and both together.

Shock sizes are assumptions; edit them in `config/scenarios.py`.

## 10. Monte Carlo and bootstrap

10,000 paths at 30, 90 and 252 trading days, seeded and reproducible: correlated Gaussian (Cholesky),
Gaussian without correlation, multivariate Student-t, historical bootstrap and 10-day block bootstrap.
Outputs: probability of losing any amount, over 10% and over 20%; probability of 10/20/30% drawdowns;
95% and 99% VaR and CVaR.

## 11. Robustness

Expected returns perturbed by their standard error and covariance re-estimated from resampled days
(200 trials each); estimation windows of 1, 2 and 3 years; costs of 0, 10, 25 and 50 bps.

## 12. Dashboard and database

Pages: Overview (automated risk insights), Data Explorer, Portfolio Optimizer, Algorithm Comparison,
Backtesting, Stress Testing, Monte Carlo and Robustness. Insights are transparent rules in
`src/risk/insights.py`, not a language model.

`data/processed/results.db` holds `assets`, `prices`, `returns`, `portfolios`, `portfolio_weights`,
`rebalance_weights`, `backtest_results`, `performance`, `stress_results`, `monte_carlo_results` and
`experiment_results`.

## 13. Limitations

* **Hindsight in the asset list.** NVDA, TSLA and other strong performers were chosen knowing they did
  well. This flatters every strategy against SPY; the comparison between strategies is more useful than
  the level of returns.
* One market history, one country, 13 assets. Small Sharpe differences are not statistically tested.
* Simulations assume the future resembles 2015-2026 on average, so loss probabilities are likely optimistic.
* Taxes, market impact, slippage and currency effects are ignored; the risk-free rate defaults to 0.
* The volatility regime view and the Overview page are in-sample descriptions.

## 14. Future work

Point-in-time asset universe, shrinkage covariance, significance tests for Sharpe differences,
regime-switching simulation, turnover limits in the optimizer and scheduled data refresh.
