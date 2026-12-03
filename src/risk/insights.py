"""Rule-based plain-language risk insights for any long-only portfolio."""

import pandas as pd

from config.assets import BENCHMARK
from config.settings import TRADING_DAYS
from src.preprocessing.returns import annualized_covariance
from src.risk import metrics
from src.risk.attribution import risk_contributions


def risk_profile(returns: pd.DataFrame, weights: pd.Series) -> dict:
    """Numbers the insights are based on (portfolio rebalanced daily to `weights`)."""
    weights = weights.reindex(returns.columns).fillna(0.0)
    portfolio = returns @ weights
    contributions = risk_contributions(weights, annualized_covariance(returns))
    rolling = portfolio.rolling(60).std().dropna() * TRADING_DAYS**0.5
    benchmark = returns[BENCHMARK] if BENCHMARK in returns else None
    return {
        "portfolio": portfolio,
        "contributions": contributions.sort_values(ascending=False),
        "current_volatility": float(rolling.iloc[-1]),
        "volatility_percentile": float((rolling <= rolling.iloc[-1]).mean()),
        "current_drawdown": float(metrics.drawdown_series(portfolio).iloc[-1]),
        "beta": float(portfolio.cov(benchmark) / benchmark.var()) if benchmark is not None else None,
        **metrics.summarize(portfolio),
    }


def insights(profile: dict) -> list[tuple[str, str]]:
    """Return (severity, message) pairs; severity is 'high', 'watch' or 'info'."""
    found: list[tuple[str, str]] = []
    percentile = profile["volatility_percentile"]
    level = "high" if percentile >= 0.8 else "watch" if percentile >= 0.67 else "info"
    found.append((level, (
        f"60-day volatility is {profile['current_volatility']:.1%}, higher than "
        f"{percentile:.0%} of past readings.")))

    drawdown = profile["current_drawdown"]
    level = "high" if drawdown <= -0.20 else "watch" if drawdown <= -0.10 else "info"
    found.append((level, (
        f"The portfolio is {abs(drawdown):.1%} below its peak; the worst fall in the "
        f"sample was {abs(profile['max_drawdown']):.1%}.")))

    contributions = profile["contributions"]
    top = contributions.index[0]
    level = "high" if contributions.iloc[0] >= 0.35 else "watch" if contributions.iloc[0] >= 0.15 else "info"
    found.append((level, (
        f"{top} is the largest source of risk ({contributions.iloc[0]:.0%} of volatility); "
        f"the top five holdings account for {contributions.head(5).sum():.0%}.")))

    ratio = profile["cvar_99"] / profile["var_99"]
    level = "watch" if ratio >= 1.35 else "info"
    found.append((level, (
        f"On the worst 1% of days the average loss is {profile['cvar_99']:.2%}, "
        f"{ratio:.2f} times the 99% VaR of {profile['var_99']:.2%}.")))

    if profile["beta"] is not None:
        beta = profile["beta"]
        level = "watch" if beta >= 1.2 else "info"
        found.append((level, f"Beta to {BENCHMARK} is {beta:.2f}."))

    hedges = [name for name, value in contributions.items() if value < 0]
    if hedges:
        found.append(("info", f"{', '.join(hedges)} reduced total risk in this sample (negative contribution)."))
    return found
