"""Risk and performance measures for a series of daily simple returns.

VaR and CVaR are reported as positive loss fractions.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from config.settings import RISK_FREE_RATE, TRADING_DAYS


def wealth_index(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown from the running peak; the starting capital counts as a peak."""
    wealth = wealth_index(returns)
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(min(drawdown_series(returns).min(), 0.0))


def cagr(returns: pd.Series) -> float:
    return float((1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1)


def annual_return(returns: pd.Series) -> float:
    return float(returns.mean() * TRADING_DAYS)


def annual_volatility(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    volatility = annual_volatility(returns)
    return (annual_return(returns) - risk_free) / volatility if volatility > 0 else float("nan")


def downside_deviation(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    shortfall = np.minimum(returns - risk_free / TRADING_DAYS, 0)
    return float(np.sqrt(np.mean(shortfall**2)) * np.sqrt(TRADING_DAYS))


def sortino(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    downside = downside_deviation(returns, risk_free)
    return (annual_return(returns) - risk_free) / downside if downside > 0 else float("nan")


def calmar(returns: pd.Series) -> float:
    drawdown = max_drawdown(returns)
    return cagr(returns) / abs(drawdown) if drawdown < 0 else float("nan")


def historical_var(returns, level: float = 0.95) -> float:
    return float(-np.quantile(np.asarray(returns), 1 - level))


def historical_cvar(returns, level: float = 0.95) -> float:
    values = np.asarray(returns)
    return float(-values[values <= -historical_var(values, level)].mean())


def parametric_var(returns: pd.Series, level: float = 0.95) -> float:
    return float(-(returns.mean() + norm.ppf(1 - level) * returns.std()))


def parametric_cvar(returns: pd.Series, level: float = 0.95) -> float:
    alpha = 1 - level
    return float(-(returns.mean() - returns.std() * norm.pdf(norm.ppf(alpha)) / alpha))


def recovery_days(returns: pd.Series, start: str, end: str) -> float:
    """Trading days from the window's trough back to its prior peak.

    The search continues beyond the end of the window. NaN means not yet recovered.
    """
    wealth = wealth_index(returns)
    before = wealth.loc[: pd.Timestamp(start) - pd.Timedelta(days=1)]
    entry = before.iloc[-1] if len(before) else 1.0
    window = wealth.loc[start:end]
    peaks = window.cummax().clip(lower=entry)
    trough = (window / peaks - 1).idxmin()
    after = wealth.loc[trough:]
    recovered = after[after >= peaks.loc[trough]]
    return float(after.index.get_loc(recovered.index[0])) if len(recovered) else float("nan")


def summarize(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> dict[str, float]:
    return {
        "annual_return": annual_return(returns),
        "cagr": cagr(returns),
        "volatility": annual_volatility(returns),
        "sharpe": sharpe(returns, risk_free),
        "sortino": sortino(returns, risk_free),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar(returns),
        "var_95": historical_var(returns, 0.95),
        "cvar_95": historical_cvar(returns, 0.95),
        "var_99": historical_var(returns, 0.99),
        "cvar_99": historical_cvar(returns, 0.99),
    }
