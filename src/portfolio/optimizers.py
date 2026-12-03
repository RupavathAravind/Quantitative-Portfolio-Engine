"""Long-only allocation methods. Each takes a window of daily returns only,
so the same functions serve both the one-off optimizer and the walk-forward test.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import settings
from src.preprocessing.returns import annualized_covariance, annualized_mean


def _solve(objective, n: int, max_weight: float, extra=()) -> np.ndarray:
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"max_weight={max_weight} is too small for {n} assets")
    start = np.full(n, 1 / n)
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    result = minimize(objective, start, method="SLSQP", bounds=[(0, max_weight)] * n,
                      constraints=constraints, options={"ftol": 1e-12, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    weights = np.clip(result.x, 0, None)
    return weights / weights.sum()


def min_variance_weights(cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    return _solve(lambda w: 100 * w @ cov @ w, len(cov), max_weight)


def max_sharpe_weights(mu: np.ndarray, cov: np.ndarray, max_weight: float = 1.0,
                       risk_free: float = settings.RISK_FREE_RATE) -> np.ndarray:
    if np.all(mu <= risk_free):  # no asset beats cash: Sharpe is not meaningful
        return min_variance_weights(cov, max_weight)
    return _solve(lambda w: -(w @ mu - risk_free) / np.sqrt(w @ cov @ w), len(mu), max_weight)


def risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """Equal risk contribution, via the convex log-barrier formulation."""
    n = len(cov)
    scaled = cov / np.mean(np.diag(cov))

    def objective(y):
        return 0.5 * y @ scaled @ y - np.log(y).sum() / n, scaled @ y - 1 / (n * y)

    start = 1 / np.sqrt(np.diag(scaled))
    result = minimize(objective, start / n, jac=True, method="L-BFGS-B",
                      bounds=[(1e-8, None)] * n, options={"ftol": 1e-15, "gtol": 1e-10})
    return result.x / result.x.sum()


def black_litterman_returns(mu_views: np.ndarray, cov: np.ndarray,
                            tau: float = settings.BL_TAU,
                            risk_aversion: float = settings.BL_RISK_AVERSION) -> np.ndarray:
    """Posterior expected returns.

    Prior: returns implied by an equal-weight portfolio (market caps are not in the
    data). Views: one absolute view per asset equal to its trailing mean return, with
    uncertainty proportional to that asset's variance (He-Litterman).
    """
    prior = risk_aversion * cov @ np.full(len(cov), 1 / len(cov))
    prior_precision = np.linalg.inv(tau * cov)
    view_precision = np.diag(1 / (tau * np.diag(cov)))
    return np.linalg.solve(prior_precision + view_precision,
                           prior_precision @ prior + view_precision @ mu_views)


def black_litterman_weights(mu: np.ndarray, cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    posterior = black_litterman_returns(mu, cov)
    delta = settings.BL_RISK_AVERSION
    return _solve(lambda w: -(w @ posterior - 0.5 * delta * w @ cov @ w), len(mu), max_weight)


def momentum_weights(returns: pd.DataFrame, top_n: int = settings.MOMENTUM_TOP_N) -> np.ndarray:
    """Equal weight in the top assets by average 3/6/12-month total return.

    Only assets with a positive score are held; if none qualifies, hold all equally.
    """
    scores = sum((1 + returns.tail(w)).prod() - 1 for w in settings.MOMENTUM_WINDOWS)
    scores = scores / len(settings.MOMENTUM_WINDOWS)
    chosen = scores[scores > 0].nlargest(top_n).index
    if len(chosen) == 0:
        chosen = returns.columns
    weights = pd.Series(0.0, index=returns.columns)
    weights[chosen] = 1 / len(chosen)
    return weights.to_numpy()


STRATEGIES = (
    "Equal Weight",
    "Inverse Volatility",
    "Minimum Variance",
    "Maximum Sharpe",
    "Risk Parity",
    "Momentum",
    "Black-Litterman",
)


def allocate(strategy: str, returns: pd.DataFrame, max_weight: float = settings.MAX_WEIGHT) -> pd.Series:
    """Weights for `strategy` estimated from `returns` (rows are past days)."""
    n = returns.shape[1]
    if strategy == "Equal Weight":
        weights = np.full(n, 1 / n)
    elif strategy == "Inverse Volatility":
        inverse = 1 / returns.std().to_numpy()
        weights = inverse / inverse.sum()
    elif strategy == "Momentum":
        weights = momentum_weights(returns)
    else:
        mu = annualized_mean(returns).to_numpy()
        cov = annualized_covariance(returns).to_numpy()
        if strategy == "Minimum Variance":
            weights = min_variance_weights(cov, max_weight)
        elif strategy == "Maximum Sharpe":
            weights = max_sharpe_weights(mu, cov, max_weight)
        elif strategy == "Risk Parity":
            weights = risk_parity_weights(cov)
        elif strategy == "Black-Litterman":
            weights = black_litterman_weights(mu, cov, max_weight)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    return pd.Series(weights, index=returns.columns, name=strategy)


def efficient_frontier(returns: pd.DataFrame, points: int = 40,
                       max_weight: float = settings.MAX_WEIGHT) -> pd.DataFrame:
    """Upper (efficient) half only: from the minimum-variance return upwards."""
    mu = annualized_mean(returns).to_numpy()
    cov = annualized_covariance(returns).to_numpy()
    low = float(min_variance_weights(cov, max_weight) @ mu)
    high = float(np.sort(mu)[::-1][: int(np.ceil(1 / max_weight))].mean())
    rows = []
    for target in np.linspace(low, high, points):
        constraint = {"type": "eq", "fun": lambda w, t=target: w @ mu - t}
        try:
            w = _solve(lambda w: 100 * w @ cov @ w, len(mu), max_weight, extra=(constraint,))
        except RuntimeError:
            continue  # infeasible target under the weight cap
        volatility = float(np.sqrt(w @ cov @ w))
        rows.append({"return": float(w @ mu), "volatility": volatility})
    return pd.DataFrame(rows)
