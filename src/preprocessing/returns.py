"""Return calculations."""

import numpy as np
import pandas as pd

from config.settings import TRADING_DAYS


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).iloc[1:]


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).iloc[1:]


def cumulative_returns(returns: pd.DataFrame) -> pd.DataFrame:
    return (1 + returns).cumprod() - 1


def annualized_mean(returns: pd.DataFrame) -> pd.Series:
    return returns.mean() * TRADING_DAYS


def annualized_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.cov() * TRADING_DAYS
