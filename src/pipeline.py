"""End-to-end run: data -> analysis -> backtest -> simulation -> stress -> database -> report."""

import time

import pandas as pd

from config import settings
from config.assets import ASSETS, BENCHMARK, SECTORS
from src.analytics.statistics import asset_statistics, average_correlation
from src.backtesting.engine import buy_and_hold, run_backtest
from src.data.loader import load_prices, save_processed, validate
from src.database.store import write_tables
from src.evaluation import robustness
from src.evaluation.performance import comparison_table, rank
from src.portfolio.optimizers import STRATEGIES, allocate
from src.preprocessing.returns import annualized_covariance, annualized_mean, log_returns, simple_returns
from src.reporting import write_report
from src.risk import metrics
from src.simulation.monte_carlo import METHODS, path_statistics, simulate
from src.stress.scenarios import covariance_table, historical_stress, shock_table

BENCHMARK_NAME = f"{BENCHMARK} (benchmark)"


def _long(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    out = frame.rename_axis("date").reset_index().melt("date", var_name="ticker", value_name=value)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out


def run(simulations: int = settings.SIMULATIONS, trials: int = settings.ROBUSTNESS_TRIALS,
        db_path=settings.DB_PATH, report_dir=settings.REPORTS_DIR,
        processed_dir=settings.PROCESSED_DIR, log=print) -> dict:
    started = time.time()
    log("1/7 Loading and validating data")
    quality = validate()
    prices = load_prices()
    returns = simple_returns(prices)
    save_processed(prices, processed_dir)
    returns.to_csv(processed_dir / "daily_returns.csv")

    log("2/7 Statistics and full-sample allocations")
    statistics = asset_statistics(returns)
    mu, cov = annualized_mean(returns), annualized_covariance(returns)
    current = {s: allocate(s, returns.tail(settings.LOOKBACK_DAYS)) for s in STRATEGIES}
    in_sample = {s: allocate(s, returns) for s in STRATEGIES}
    portfolios = []
    for basis, allocations in (("latest window", current), ("full sample", in_sample)):
        for name, w in allocations.items():
            expected = float(w @ mu)
            volatility = float((w @ cov @ w) ** 0.5)
            portfolios.append({"strategy": name, "basis": basis, "expected_return": expected,
                               "volatility": volatility, "sharpe": expected / volatility})
    weights_rows = [
        {"strategy": name, "basis": basis, "ticker": ticker, "weight": float(value)}
        for basis, allocations in (("latest window", current), ("full sample", in_sample))
        for name, w in allocations.items()
        for ticker, value in w.items()
    ]

    log("3/7 Walk-forward backtests")
    results = {s: run_backtest(returns, s) for s in STRATEGIES}
    first_day = results[STRATEGIES[0]].returns.index[0]
    benchmark = buy_and_hold(returns.loc[first_day:, BENCHMARK])
    table = comparison_table(results, benchmark, BENCHMARK_NAME)
    ranking = rank(table, exclude=(BENCHMARK_NAME,))
    series = {**{s: r.returns for s, r in results.items()}, BENCHMARK_NAME: benchmark}

    log("4/7 Stress tests")
    historical = pd.concat(
        [historical_stress(v).assign(strategy=k) for k, v in series.items()], ignore_index=True)
    shocks = pd.concat(
        [shock_table(w).assign(strategy=s) for s, w in current.items()], ignore_index=True)
    risk_shocks = pd.concat(
        [covariance_table(w, cov).assign(strategy=s) for s, w in current.items()], ignore_index=True)
    stress_rows = pd.concat([
        historical.assign(kind="historical"),
        shocks.assign(kind="shock"),
        risk_shocks.assign(kind="risk model"),
    ], ignore_index=True)

    log(f"5/7 Monte Carlo ({simulations:,} paths per case)")
    simulation_rows = []
    for strategy in STRATEGIES:
        for method in METHODS:
            wealth = simulate(returns, current[strategy], method,
                              horizon=max(settings.HORIZONS), simulations=simulations)
            for horizon in settings.HORIZONS:  # shorter horizons are prefixes of the paths
                simulation_rows.append({
                    "strategy": strategy, "method": method, "horizon": horizon,
                    "simulations": simulations, **path_statistics(wealth[:, :horizon])})
    monte_carlo = pd.DataFrame(simulation_rows)

    log("6/7 Robustness experiments")
    estimation = robustness.estimation_error(returns.tail(settings.LOOKBACK_DAYS), trials=trials)
    lookbacks = robustness.lookback_sensitivity(returns)
    costs = robustness.cost_sensitivity(results)
    correlation = average_correlation(returns)
    experiments = pd.concat([
        estimation.assign(experiment="estimation error"),
        lookbacks.assign(experiment="lookback"),
        costs.assign(experiment="transaction cost"),
    ], ignore_index=True)

    log("7/7 Writing database and report")
    backtest_rows = pd.concat([
        pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "strategy": name, "net_return": s.to_numpy()})
        for name, s in series.items()
    ], ignore_index=True)
    rebalances = pd.concat([
        _long(r.weights, "weight").assign(strategy=name) for name, r in results.items()
    ], ignore_index=True)
    return_rows = _long(returns, "simple_return").merge(
        _long(log_returns(prices), "log_return"), on=["date", "ticker"])
    write_tables({
        "assets": pd.DataFrame([{"ticker": t, "name": n, "sector": SECTORS[t]} for t, n in ASSETS.items()])
        .merge(statistics.reset_index(), on="ticker").merge(quality, on="ticker"),
        "prices": _long(prices, "close"),
        "returns": return_rows,
        "portfolios": pd.DataFrame(portfolios),
        "portfolio_weights": pd.DataFrame(weights_rows),
        "rebalance_weights": rebalances,
        "backtest_results": backtest_rows,
        "performance": table.join(ranking["average_rank"]).reset_index(),
        "stress_results": stress_rows,
        "monte_carlo_results": monte_carlo,
        "experiment_results": experiments,
    }, db_path)

    outputs = {
        "quality": quality, "statistics": statistics, "returns": returns, "prices": prices,
        "table": table, "ranking": ranking, "series": series, "historical": historical,
        "shocks": shocks, "risk_shocks": risk_shocks, "monte_carlo": monte_carlo,
        "estimation": estimation, "lookbacks": lookbacks, "costs": costs,
        "average_correlation": correlation, "current": current, "in_sample": in_sample,
        "portfolios": pd.DataFrame(portfolios), "benchmark_name": BENCHMARK_NAME,
        "summary_of_portfolio": metrics.summarize(returns @ current["Equal Weight"]),
    }
    write_report(outputs, report_dir)
    log(f"Done in {time.time() - started:.0f}s. Database: {db_path}")
    return outputs
