"""Write reports/results.md and figures from computed results (no hand-typed numbers)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import settings


def _markdown(frame: pd.DataFrame, formats: dict[str, str]) -> str:
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "---|" * len(frame.columns)
    lines = [header, divider]
    for _, row in frame.iterrows():
        cells = []
        for column, value in row.items():
            spec = formats.get(column)
            if isinstance(value, float) and np.isnan(value):
                cells.append("-")
            else:
                cells.append(format(value, spec) if spec else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _figures(out: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    def save(name):
        plt.tight_layout()
        plt.savefig(directory / name, dpi=110)
        plt.close()

    plt.figure(figsize=(10, 5))
    for name, series in out["series"].items():
        plt.plot((1 + series).cumprod(), label=name, linewidth=1,
                 linestyle="--" if name == out["benchmark_name"] else "-")
    plt.yscale("log")
    plt.title("Walk-forward growth of 1 unit, net of costs (log scale)")
    plt.legend(fontsize=8)
    save("backtest_growth.png")

    correlation = out["returns"].corr()
    plt.figure(figsize=(8, 7))
    plt.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(correlation)), correlation.columns, rotation=90)
    plt.yticks(range(len(correlation)), correlation.columns)
    for i in range(len(correlation)):
        for j in range(len(correlation)):
            plt.text(j, i, f"{correlation.iat[i, j]:.2f}", ha="center", va="center", fontsize=6)
    plt.title("Daily return correlation")
    save("correlation.png")

    prices = out["prices"]
    plt.figure(figsize=(10, 5))
    for ticker in prices:
        plt.plot(prices[ticker] / prices[ticker].iloc[0], label=ticker, linewidth=0.9)
    plt.yscale("log")
    plt.title("Normalised adjusted prices (log scale)")
    plt.legend(ncol=4, fontsize=7)
    save("normalised_prices.png")


def research_answers(out: dict) -> list[tuple[str, str]]:
    table, ranking = out["table"].drop(index=out["benchmark_name"]), out["ranking"]
    benchmark = out["table"].loc[out["benchmark_name"]]
    historical = out["historical"]
    strategies = historical[historical.strategy != out["benchmark_name"]]
    crisis = strategies.groupby("strategy")["return"].mean().sort_values(ascending=False)
    worst_dd = strategies.groupby("strategy")["max_drawdown"].min()

    best = table["sharpe"].idxmax()
    q1 = (f"{best} had the highest out-of-sample Sharpe ratio ({table.at[best, 'sharpe']:.2f}); "
          f"{out['benchmark_name']} scored {benchmark['sharpe']:.2f}.")
    q2 = (f"{crisis.index[0]} lost least on average across the crisis windows ({crisis.iloc[0]:.1%}); "
          f"{crisis.index[-1]} lost most ({crisis.iloc[-1]:.1%}). Its worst crisis drawdown was "
          f"{worst_dd[crisis.index[0]]:.1%}.")

    lowest_vol = table["volatility"].idxmin()
    lowest_cvar = table["cvar_95"].idxmin()
    mv = table.loc["Minimum Variance"]
    q3 = (f"Minimum Variance: volatility {mv['volatility']:.1%}, 95% CVaR {mv['cvar_95']:.2%}, "
          f"maximum drawdown {mv['max_drawdown']:.1%}. Lowest volatility: {lowest_vol}; "
          f"lowest CVaR: {lowest_cvar}; shallowest drawdown: {table['max_drawdown'].idxmax()}.")

    correlation = out["average_correlation"]
    equal = out["series"]["Equal Weight"]
    volatility = equal.rolling(60).std() * np.sqrt(252)
    joined = pd.concat([correlation, volatility], axis=1, join="inner").dropna()
    shock = out["risk_shocks"].query("strategy == 'Equal Weight'").set_index("scenario")
    q4 = (f"Across rolling 60-day windows, average pairwise correlation and Equal Weight volatility "
          f"have a correlation of {joined.corr().iat[0, 1]:.2f}. Pushing correlations 60% of the way "
          f"to 1 raises Equal Weight volatility from {shock.at['Baseline', 'volatility']:.1%} to "
          f"{shock.at['Correlation Shock', 'volatility']:.1%}.")

    estimation = out["estimation"].set_index(["error_type", "strategy"])
    by_return = estimation.loc["expected return"]["weight_change"].sort_values()
    by_cov = estimation.loc["covariance"]["weight_change"].sort_values()
    q5 = (f"Noise in expected returns moves {by_return.index[-1]} most "
          f"({by_return.iloc[-1]:.0%} of the portfolio traded on average) and does not affect "
          f"methods that ignore expected returns. Covariance resampling moves {by_cov.index[-1]} most "
          f"({by_cov.iloc[-1]:.0%}) and {by_cov.index[0]} least ({by_cov.iloc[0]:.0%}).")

    year = out["monte_carlo"].query("strategy == 'Equal Weight' and horizon == 252").set_index("method")
    kept = year.drop(index="independent")  # the four methods that keep cross-asset correlation
    q6 = (f"Among the four methods that keep correlations, one-year Equal Weight 99% VaR is "
          f"{kept['var_99'].min():.1%} to {kept['var_99'].max():.1%} and loss probability "
          f"{kept['prob_loss'].min():.1%} to {kept['prob_loss'].max():.1%}, so they broadly agree at one "
          f"year. Block bootstrap gives the highest 20% drawdown probability "
          f"({year.at['block_bootstrap', 'prob_drawdown_20']:.1%} vs "
          f"{year.at['gaussian', 'prob_drawdown_20']:.1%} Gaussian). Ignoring correlations changes the "
          f"picture completely: loss probability falls to {year.at['independent', 'prob_loss']:.1%} from "
          f"{year.at['gaussian', 'prob_loss']:.1%}, which badly understates risk.")

    spread = out["lookbacks"].groupby("strategy")["sharpe"].agg(lambda s: s.max() - s.min())
    estimating = spread.drop(["Equal Weight", "Momentum"])  # neither uses the lookback window
    q7 = (f"By average rank over six metrics, {ranking.index[0]} comes first. Its Sharpe ratio varies by "
          f"{spread[ranking.index[0]]:.2f} across 1, 2 and 3-year lookbacks; the least lookback-sensitive "
          f"method that estimates anything is {estimating.idxmin()} ({estimating.min():.2f}).")

    return [
        ("Which method gives the best risk-adjusted return?", q1),
        ("Which method holds up best in crashes?", q2),
        ("Does minimum variance actually minimise downside risk?", q3),
        ("What happens when correlations rise?", q4),
        ("How sensitive are the optimizers to estimation error?", q5),
        ("Does the simulation method change the risk estimate?", q6),
        ("Which method is most robust?", q7),
    ]


def write_report(out: dict, directory: Path = settings.REPORTS_DIR) -> None:
    _figures(out, directory / "figures")
    quality = out["quality"]
    table = out["table"].reset_index()
    first = out["series"]["Equal Weight"].index
    percent = ".2%"
    parts = [
        "# Results",
        "",
        "Generated by `python main.py`. Do not edit by hand.",
        "",
        f"- Data: {len(quality)} assets, {quality.rows.min():,} to {quality.rows.max():,} trading days "
        f"each ({quality.rows.sum():,} daily price records), {quality.start.min()} to {quality.end.max()}",
        f"- Missing closes: {quality.missing_close.sum()}; duplicate dates: {quality.duplicate_dates.sum()}",
        f"- Out-of-sample backtest: {first[0].date()} to {first[-1].date()}, monthly rebalancing, "
        f"{settings.LOOKBACK_DAYS}-day estimation window, {settings.TRANSACTION_COST_BPS:g} bps costs",
        f"- Risk-free rate: {settings.RISK_FREE_RATE:.1%}",
        "",
        "## Algorithm comparison (out of sample)",
        "",
        _markdown(
            table[["strategy", "cagr", "volatility", "sharpe", "sortino", "max_drawdown",
                   "calmar", "var_95", "cvar_95", "annual_turnover"]],
            {"cagr": percent, "volatility": percent, "sharpe": ".2f", "sortino": ".2f",
             "max_drawdown": percent, "calmar": ".2f", "var_95": percent, "cvar_95": percent,
             "annual_turnover": ".2f"}),
        "",
        "## Ranking (1 is best; equal-weighted heuristic)",
        "",
        _markdown(out["ranking"].reset_index(), {c: ".1f" for c in out["ranking"].columns}),
        "",
        "## Research questions",
        "",
    ]
    for i, (question, answer) in enumerate(research_answers(out), 1):
        parts += [f"**RQ{i}. {question}**", "", answer, ""]

    historical = out["historical"]
    pivot = historical.pivot(index="strategy", columns="scenario", values="return").reset_index()
    recovery = historical.pivot(index="strategy", columns="scenario", values="recovery_days").reset_index()
    parts += [
        "## Historical stress: return in each window", "",
        _markdown(pivot, {c: percent for c in pivot.columns[1:]}), "",
        "## Historical stress: trading days from trough to recovery", "",
        _markdown(recovery, {c: ".0f" for c in recovery.columns[1:]}), "",
    ]
    shocks = out["shocks"].pivot(index="scenario", columns="strategy", values="return").reset_index()
    parts += [
        "## Instantaneous shock scenarios (latest weights)", "",
        _markdown(shocks, {c: ".1%" for c in shocks.columns[1:]}), "",
    ]
    year = out["monte_carlo"].query("strategy == 'Equal Weight'")
    parts += [
        f"## Monte Carlo and bootstrap, Equal Weight ({year.simulations.iloc[0]:,} paths)", "",
        _markdown(
            year[["method", "horizon", "prob_loss", "prob_loss_10", "prob_drawdown_20",
                  "var_95", "cvar_95", "var_99", "cvar_99"]],
            {c: percent for c in ["prob_loss", "prob_loss_10", "prob_drawdown_20",
                                  "var_95", "cvar_95", "var_99", "cvar_99"]}),
        "",
        "## Estimation-error sensitivity", "",
        _markdown(out["estimation"], {"weight_change": ".1%", "base_sharpe": ".3f",
                                      "mean_sharpe": ".3f", "sharpe_std": ".3f"}),
        "",
        "## Transaction-cost sensitivity (Sharpe)", "",
    ]
    costs = out["costs"].pivot(index="strategy", columns="cost_bps", values="sharpe").reset_index()
    costs.columns = ["strategy"] + [f"{c} bps" for c in costs.columns[1:]]
    parts += [_markdown(costs, {c: ".3f" for c in costs.columns[1:]}), ""]
    assets = out["statistics"].reset_index()
    parts += [
        "## Asset statistics (full sample)", "",
        _markdown(
            assets[["ticker", "cagr", "volatility", "sharpe", "max_drawdown", "skewness",
                    "excess_kurtosis"]],
            {"cagr": percent, "volatility": percent, "sharpe": ".2f", "max_drawdown": percent,
             "skewness": ".2f", "excess_kurtosis": ".2f"}),
        "",
    ]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.md").write_text("\n".join(parts), encoding="utf-8")
