"""How sensitive each method is to estimation error, lookback length and costs."""

import numpy as np
import pandas as pd

from config import settings
from src.backtesting.engine import run_backtest
from src.portfolio import optimizers as opt
from src.preprocessing.returns import annualized_covariance, annualized_mean
from src.risk import metrics

ESTIMATING_STRATEGIES = (
    "Inverse Volatility", "Minimum Variance", "Maximum Sharpe", "Risk Parity", "Black-Litterman",
)


def _weights(strategy: str, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    if strategy == "Inverse Volatility":
        inverse = 1 / np.sqrt(np.diag(cov))
        return inverse / inverse.sum()
    if strategy == "Minimum Variance":
        return opt.min_variance_weights(cov, settings.MAX_WEIGHT)
    if strategy == "Maximum Sharpe":
        return opt.max_sharpe_weights(mu, cov, settings.MAX_WEIGHT)
    if strategy == "Risk Parity":
        return opt.risk_parity_weights(cov)
    return opt.black_litterman_weights(mu, cov, settings.MAX_WEIGHT)


def estimation_error(returns: pd.DataFrame, trials: int = settings.ROBUSTNESS_TRIALS,
                     seed: int = settings.SEED) -> pd.DataFrame:
    """Perturb the inputs and measure how far weights and Sharpe move.

    * expected returns: add noise equal to the standard error of the sample mean
    * covariance: re-estimate from a bootstrap resample of the days
    Sharpe is always scored with the unperturbed estimates. "Weight change" is the
    share of the portfolio that would have to be traded (0 to 1).
    """
    mu = annualized_mean(returns).to_numpy()
    cov = annualized_covariance(returns).to_numpy()
    standard_error = np.sqrt(np.diag(cov) / (len(returns) / settings.TRADING_DAYS))
    values = returns.to_numpy()
    rows = []
    for error_type in ("expected return", "covariance"):
        rng = np.random.default_rng(seed)  # same shocks for every strategy
        draws = []
        for _ in range(trials):
            if error_type == "expected return":
                draws.append((mu + rng.standard_normal(len(mu)) * standard_error, cov))
            else:
                sample = values[rng.integers(0, len(values), len(values))]
                draws.append((mu, np.cov(sample, rowvar=False) * settings.TRADING_DAYS))
        for strategy in ESTIMATING_STRATEGIES:
            base = _weights(strategy, mu, cov)
            changes, sharpes = [], []
            for noisy_mu, noisy_cov in draws:
                weights = _weights(strategy, noisy_mu, noisy_cov)
                changes.append(0.5 * np.abs(weights - base).sum())
                sharpes.append(weights @ mu / np.sqrt(weights @ cov @ weights))
            rows.append({
                "error_type": error_type,
                "strategy": strategy,
                "weight_change": float(np.mean(changes)),
                "base_sharpe": float(base @ mu / np.sqrt(base @ cov @ base)),
                "mean_sharpe": float(np.mean(sharpes)),
                "sharpe_std": float(np.std(sharpes)),
            })
    return pd.DataFrame(rows)


def lookback_sensitivity(returns: pd.DataFrame, lookbacks=(252, 504, 756)) -> pd.DataFrame:
    """Backtests with different estimation windows over one common test period."""
    longest = max(lookbacks)
    start = returns.index[longest - 1]
    rows = []
    for strategy in opt.STRATEGIES:
        for lookback in lookbacks:
            result = run_backtest(returns, strategy, lookback=lookback, start=start)
            rows.append({
                "strategy": strategy,
                "lookback": lookback,
                "sharpe": metrics.sharpe(result.returns),
                "max_drawdown": metrics.max_drawdown(result.returns),
                "annual_turnover": result.annual_turnover,
            })
    return pd.DataFrame(rows)


def cost_sensitivity(results: dict, costs_bps=(0, 10, 25, 50)) -> pd.DataFrame:
    """Re-price existing backtests at other cost levels (weights do not depend on cost)."""
    rows = []
    for strategy, result in results.items():
        positions = result.gross_returns.index.searchsorted(result.turnover.index, side="right")
        for cost in costs_bps:
            net = result.gross_returns.copy()
            charge = result.turnover.to_numpy() * cost / 10_000
            net.iloc[positions] = (1 - charge) * (1 + net.iloc[positions].to_numpy()) - 1
            rows.append({"strategy": strategy, "cost_bps": cost,
                         "cagr": metrics.cagr(net), "sharpe": metrics.sharpe(net)})
    return pd.DataFrame(rows)
