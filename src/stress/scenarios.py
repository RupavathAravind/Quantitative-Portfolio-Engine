"""Historical, instantaneous-shock and risk-model stress tests."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from config.scenarios import COVARIANCE_SCENARIOS, HISTORICAL_PERIODS, SHOCK_SCENARIOS
from src.risk import metrics


def historical_stress(returns: pd.Series, periods: dict = HISTORICAL_PERIODS) -> pd.DataFrame:
    """Behaviour of one return series in each crisis window that it fully covers."""
    rows = []
    for name, (start, end) in periods.items():
        window = returns.loc[start:end]
        if window.empty or returns.index[0] > pd.Timestamp(start):
            continue
        rows.append({
            "scenario": name,
            "start": start,
            "end": end,
            "days": len(window),
            "return": float((1 + window).prod() - 1),
            "max_drawdown": metrics.max_drawdown(window),
            "worst_day": float(window.min()),
            "volatility": metrics.annual_volatility(window),
            "recovery_days": metrics.recovery_days(returns, start, end),
        })
    return pd.DataFrame(rows)


def shock_return(weights: pd.Series, shocks: dict[str, float]) -> float:
    """Immediate portfolio loss or gain. Every held asset needs a shock."""
    held = weights[weights.abs() > 1e-12]
    missing = sorted(set(held.index) - set(shocks))
    if missing:
        raise KeyError(f"No shock defined for: {', '.join(missing)}")
    return float(sum(w * shocks[name] for name, w in held.items()))


def shock_table(weights: pd.Series, scenarios: dict = SHOCK_SCENARIOS) -> pd.DataFrame:
    return pd.DataFrame(
        [{"scenario": name, "return": shock_return(weights, shocks)} for name, shocks in scenarios.items()]
    )


def stressed_covariance(cov: pd.DataFrame, vol_multiplier: float, correlation_push: float) -> pd.DataFrame:
    """Scale volatilities and move correlations towards 1. Stays positive semi-definite."""
    volatility = np.sqrt(np.diag(cov))
    correlation = cov.to_numpy() / np.outer(volatility, volatility)
    correlation = (1 - correlation_push) * correlation + correlation_push * np.ones_like(correlation)
    np.fill_diagonal(correlation, 1.0)
    scaled = volatility * vol_multiplier
    return pd.DataFrame(correlation * np.outer(scaled, scaled), index=cov.index, columns=cov.columns)


def covariance_table(weights: pd.Series, annual_cov: pd.DataFrame,
                     scenarios: dict = COVARIANCE_SCENARIOS) -> pd.DataFrame:
    """Portfolio volatility and 1-day 99% Gaussian VaR (zero mean) under each risk shock."""
    w = weights.reindex(annual_cov.index).fillna(0.0).to_numpy()
    rows = []
    for name, spec in scenarios.items():
        cov = stressed_covariance(annual_cov, **spec).to_numpy()
        volatility = float(np.sqrt(w @ cov @ w))
        rows.append({
            "scenario": name,
            "volatility": volatility,
            "var_99_1d": float(-norm.ppf(0.01) * volatility / np.sqrt(252)),
        })
    return pd.DataFrame(rows)
