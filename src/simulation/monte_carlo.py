"""Monte Carlo and bootstrap simulation of portfolio paths (daily rebalanced)."""

import numpy as np
import pandas as pd

from config import settings

METHODS = {
    "gaussian": "Correlated Gaussian (Cholesky)",
    "independent": "Gaussian, correlations ignored",
    "student_t": "Correlated Student-t (fat tails)",
    "bootstrap": "Historical bootstrap",
    "block_bootstrap": "Block bootstrap",
}

_CHUNK = 1000  # paths per batch, to bound memory


def _cholesky(cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:  # nearly singular: add a tiny ridge
        return np.linalg.cholesky(cov + np.eye(len(cov)) * 1e-12)


def _draw(rng, method, history, mean, factor, paths, horizon, block_size, df):
    """Asset or portfolio returns for one batch."""
    n_obs, n_assets = history.shape
    if method == "bootstrap":
        return history[rng.integers(0, n_obs, (paths, horizon))]
    if method == "block_bootstrap":
        blocks = int(np.ceil(horizon / block_size))
        starts = rng.integers(0, n_obs - block_size + 1, (paths, blocks))
        index = (starts[..., None] + np.arange(block_size)).reshape(paths, -1)[:, :horizon]
        return history[index]
    shocks = rng.standard_normal((paths, horizon, n_assets)) @ factor.T
    if method == "student_t":
        # one chi-square per day gives joint fat tails; rescaled to keep the covariance
        chi = rng.chisquare(df, (paths, horizon, 1))
        shocks = shocks * np.sqrt((df - 2) / chi)
    return mean + shocks


def simulate(
    returns: pd.DataFrame,
    weights: pd.Series,
    method: str = "gaussian",
    horizon: int = 252,
    simulations: int = settings.SIMULATIONS,
    seed: int = settings.SEED,
    block_size: int = settings.BLOCK_SIZE,
    df: int = settings.STUDENT_T_DF,
) -> np.ndarray:
    """Return an array (simulations, horizon) of wealth, starting from 1."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    history = returns.to_numpy()
    w = weights.reindex(returns.columns).fillna(0.0).to_numpy()
    mean = history.mean(axis=0)
    cov = np.cov(history, rowvar=False).reshape(len(w), len(w))
    if method == "independent":
        cov = np.diag(np.diag(cov))
    factor = _cholesky(cov)

    rng = np.random.default_rng(seed)
    wealth = np.empty((simulations, horizon))
    for start in range(0, simulations, _CHUNK):
        paths = min(_CHUNK, simulations - start)
        daily = _draw(rng, method, history, mean, factor, paths, horizon, block_size, df)
        wealth[start : start + paths] = np.cumprod(1 + daily @ w, axis=1)
    return wealth


def path_statistics(wealth: np.ndarray) -> dict[str, float]:
    """Loss probabilities and tail risk over the simulated horizon."""
    final = wealth[:, -1] - 1
    peaks = np.maximum(np.maximum.accumulate(wealth, axis=1), 1.0)
    drawdown = (wealth / peaks - 1).min(axis=1)
    out = {
        "mean_return": final.mean(),
        "median_return": np.median(final),
        "percentile_5": np.percentile(final, 5),
        "percentile_95": np.percentile(final, 95),
        "prob_loss": np.mean(final < 0),
        "prob_loss_10": np.mean(final < -0.10),
        "prob_loss_20": np.mean(final < -0.20),
        "median_max_drawdown": np.median(drawdown),
        "prob_drawdown_10": np.mean(drawdown <= -0.10),
        "prob_drawdown_20": np.mean(drawdown <= -0.20),
        "prob_drawdown_30": np.mean(drawdown <= -0.30),
    }
    for level, label in ((0.95, "95"), (0.99, "99")):
        threshold = np.quantile(final, 1 - level)
        out[f"var_{label}"] = -threshold
        out[f"cvar_{label}"] = -final[final <= threshold].mean()
    return {key: float(value) for key, value in out.items()}
