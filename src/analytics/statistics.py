"""Exploratory statistics: per-asset moments, correlation, rolling and regime views."""

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera

from config.settings import TRADING_DAYS
from src.risk import metrics


def asset_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, series in returns.items():
        rows[name] = {
            "mean_daily_return": series.mean(),
            "daily_volatility": series.std(),
            "skewness": series.skew(),
            "excess_kurtosis": series.kurtosis(),
            "jarque_bera_pvalue": float(jarque_bera(series).pvalue),
            **metrics.summarize(series),
        }
    return pd.DataFrame(rows).T.rename_axis("ticker")


def average_correlation(returns: pd.DataFrame, window: int = 60) -> pd.Series:
    """Mean pairwise rolling correlation across all assets."""
    n = returns.shape[1]
    rolling = returns.rolling(window).corr().dropna()
    totals = rolling.groupby(level=0).sum().sum(axis=1)
    return (totals - n) / (n * (n - 1))


def rolling_volatility(returns: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    return returns.rolling(window).std().dropna() * np.sqrt(TRADING_DAYS)


def volatility_regimes(portfolio: pd.Series, window: int = 60) -> pd.DataFrame:
    """Performance by Low/Normal/High volatility tercile (descriptive, full sample)."""
    volatility = portfolio.rolling(window).std().dropna() * np.sqrt(TRADING_DAYS)
    labels = pd.qcut(volatility, 3, labels=["Low", "Normal", "High"])
    aligned = portfolio.loc[volatility.index]
    rows = []
    for regime in ["Low", "Normal", "High"]:
        values = aligned[labels == regime]
        rows.append({
            "regime": regime,
            "days": len(values),
            "annual_return": metrics.annual_return(values),
            "volatility": metrics.annual_volatility(values),
            "sharpe": metrics.sharpe(values),
        })
    return pd.DataFrame(rows)
