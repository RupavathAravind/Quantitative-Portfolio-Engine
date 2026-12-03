"""Portfolio volatility and each asset's contribution to it."""

import numpy as np
import pandas as pd


def portfolio_volatility(weights: np.ndarray, covariance: np.ndarray) -> float:
    return float(np.sqrt(max(weights @ covariance @ weights, 0.0)))


def risk_contributions(weights: pd.Series, covariance: pd.DataFrame) -> pd.Series:
    """Share of portfolio volatility from each asset (sums to 1)."""
    w = weights.to_numpy(float)
    cov = covariance.loc[weights.index, weights.index].to_numpy()
    variance = w @ cov @ w
    return pd.Series(w * (cov @ w) / variance, index=weights.index)
