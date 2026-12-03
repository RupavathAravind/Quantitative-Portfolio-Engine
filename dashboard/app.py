"""Interactive analytics dashboard. Run: streamlit run dashboard/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from config.assets import ASSETS, BENCHMARK
from config.scenarios import SHOCK_SCENARIOS
from dashboard import data
from src.analytics.statistics import asset_statistics, average_correlation, rolling_volatility, volatility_regimes
from src.backtesting.engine import run_backtest
from src.portfolio.optimizers import STRATEGIES, allocate, efficient_frontier
from src.preprocessing.returns import annualized_covariance, annualized_mean
from src.risk import metrics
from src.risk.insights import insights, risk_profile
from src.simulation.monte_carlo import METHODS, path_statistics, simulate
from src.stress.scenarios import covariance_table, historical_stress, shock_return, shock_table

PERCENT_COLUMNS = {
    "annual_return", "cagr", "volatility", "max_drawdown", "var_95", "cvar_95", "var_99", "cvar_99",
    "return", "worst_day", "weight", "var_99_1d", "prob_loss", "prob_loss_10", "prob_loss_20",
    "prob_drawdown_10", "prob_drawdown_20", "prob_drawdown_30", "mean_return", "median_return",
    "weight_change", "annual_cost_drag", "mean_daily_return", "daily_volatility",
    "percentile_5", "percentile_95", "median_max_drawdown",
}


def show(frame: pd.DataFrame, index: bool = False) -> None:
    """Display a table with percentages and two-decimal ratios."""
    formatted = frame.copy()
    for column in formatted.columns:
        if column == "recovery_days":
            formatted[column] = formatted[column].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}")
        elif column in PERCENT_COLUMNS:
            formatted[column] = formatted[column].map(lambda v: "-" if pd.isna(v) else f"{v:.2%}")
        elif formatted[column].dtype.kind == "f":
            formatted[column] = formatted[column].map(lambda v: "-" if pd.isna(v) else f"{v:,.2f}")
    st.dataframe(formatted, hide_index=not index)


def show_insights(profile: dict) -> None:
    st.subheader("Automated risk insights")
    boxes = {"high": st.error, "watch": st.warning, "info": st.info}
    for severity, message in insights(profile):
        boxes[severity](message)


def headline(summary: dict) -> None:
    items = [("CAGR", "cagr", ".1%"), ("Volatility", "volatility", ".1%"), ("Sharpe", "sharpe", ".2f"),
             ("Max drawdown", "max_drawdown", ".1%"), ("95% CVaR (1 day)", "cvar_95", ".2%")]
    for column, (label, key, spec) in zip(st.columns(len(items)), items, strict=True):
        column.metric(label, format(summary[key], spec))


def pick_strategy() -> tuple[str, pd.Series]:
    strategy = st.sidebar.selectbox("Portfolio (latest weights)", STRATEGIES)
    return strategy, data.latest_weights(strategy)


def weight_chart(weights: pd.Series, contributions: pd.Series) -> None:
    frame = pd.DataFrame({"weight": weights, "share of risk": contributions}).fillna(0)
    frame = frame[(frame.abs() > 1e-4).any(axis=1)]
    st.plotly_chart(px.bar(frame, barmode="group", title="Capital weight vs share of risk"))


# --------------------------------------------------------------------------- pages
def overview() -> None:
    returns = data.asset_returns()
    strategy, weights = pick_strategy()
    profile = risk_profile(returns, weights)
    st.caption(
        f"{len(ASSETS)} assets, {len(returns) + 1:,} trading days each, "
        f"{returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y}. Metrics below apply today's "
        "weights to the full history (in-sample). See Backtesting for out-of-sample results.")
    headline(profile)
    show_insights(profile)
    weight_chart(weights, profile["contributions"])
    growth = pd.DataFrame({strategy: (1 + profile["portfolio"]).cumprod(),
                           BENCHMARK: (1 + returns[BENCHMARK]).cumprod()})
    st.plotly_chart(px.line(growth, title="Growth of 1 unit (in-sample)", log_y=True))


def explorer() -> None:
    prices, returns = data.asset_prices(), data.asset_returns()
    chosen = st.multiselect("Assets", list(ASSETS), default=["AAPL", "JPM", "SPY", "GLD", "TLT"])
    first, last = returns.index[0].date(), returns.index[-1].date()
    start, end = st.slider("Date range", min_value=first, max_value=last, value=(first, last))
    if len(chosen) < 2:
        st.warning("Choose at least two assets.")
        return
    window = returns.loc[str(start) : str(end), chosen]
    if len(window) < 90:
        st.warning("Choose a longer date range (at least 90 trading days).")
        return
    selected = prices.loc[window.index, chosen]
    st.plotly_chart(px.line(selected / selected.iloc[0], title="Normalised price", log_y=True))
    show(asset_statistics(window).reset_index())
    left, right = st.columns(2)
    left.plotly_chart(px.imshow(window.corr(), text_auto=".2f", zmin=-1, zmax=1,
                                color_continuous_scale="RdBu_r", title="Correlation"))
    right.plotly_chart(px.imshow(annualized_covariance(window), text_auto=".3f",
                                 title="Annualised covariance"))
    one = st.selectbox("Return distribution for", chosen)
    st.plotly_chart(px.histogram(window, x=one, nbins=100, title=f"{one} daily returns"))
    st.plotly_chart(px.line(rolling_volatility(window), title="30-day rolling volatility"))
    st.plotly_chart(px.line(average_correlation(window).to_frame("average correlation"),
                            title="Average pairwise correlation (60-day)"))
    st.subheader("Volatility regimes (equal weight of selected assets)")
    show(volatility_regimes(window.mean(axis=1)))
    with st.expander("Data quality report"):
        show(data.table("assets")[["ticker", "name", "start", "end", "rows", "missing_close",
                                   "duplicate_dates", "non_positive_prices"]])


def optimizer() -> None:
    returns = data.asset_returns()
    chosen = st.multiselect("Assets", list(ASSETS), default=list(ASSETS))
    method = st.selectbox("Method", (*STRATEGIES, "Custom"), index=3)
    window = st.slider("Estimation window (trading days)", 252, len(returns), settings.LOOKBACK_DAYS)
    cap = st.slider("Maximum weight per asset (optimizer methods)", 0.10, 1.0, 1.0, 0.05)
    if len(chosen) < 2:
        st.warning("Choose at least two assets.")
        return
    if cap * len(chosen) < 1:
        st.warning("The cap is too low for this many assets. Raise it or add assets.")
        return
    sample = returns[chosen].tail(window)
    if method == "Custom":
        st.write("Enter relative weights; they are scaled to sum to 100%.")
        columns = st.columns(4)
        raw = pd.Series({
            ticker: columns[i % 4].number_input(ticker, 0.0, 100.0, 1.0, key=f"w_{ticker}")
            for i, ticker in enumerate(chosen)})
        if raw.sum() <= 0:
            st.warning("At least one weight must be positive.")
            return
        weights = raw / raw.sum()
    else:
        weights = allocate(method, sample, cap)
    profile = risk_profile(sample, weights)
    headline(profile)
    weight_chart(weights, profile["contributions"])
    show(weights.rename("weight").rename_axis("ticker").reset_index())
    st.download_button("Download weights (CSV)", weights.rename("weight").to_csv(),
                       file_name="weights.csv", mime="text/csv")

    frontier = efficient_frontier(sample, max_weight=cap)
    mu, cov = annualized_mean(sample), annualized_covariance(sample)
    figure = px.line(frontier, x="volatility", y="return", title="Efficient frontier (in-sample)")
    figure.add_scatter(x=np.sqrt(np.diag(cov)), y=mu, mode="markers+text", text=list(chosen),
                       textposition="top center", name="Assets")
    figure.add_scatter(x=[float(np.sqrt(weights @ cov @ weights))], y=[float(weights @ mu)],
                       mode="markers", marker={"size": 16, "symbol": "star"}, name=method)
    st.plotly_chart(figure)
    show_insights(profile)


def comparison() -> None:
    performance = data.table("performance")
    st.caption("Walk-forward, out of sample, net of transaction costs.")
    show(performance.drop(columns=["years"]))
    metric = st.selectbox("Chart metric", ["sharpe", "sortino", "cagr", "volatility", "max_drawdown",
                                           "calmar", "cvar_95", "annual_turnover"])
    st.plotly_chart(px.bar(performance.sort_values(metric), x="strategy", y=metric))
    st.plotly_chart(px.scatter(performance, x="volatility", y="cagr", text="strategy",
                               title="Return against risk"))
    best = performance.dropna(subset=["average_rank"]).sort_values("average_rank").iloc[0]
    st.info(f"Best average rank across six metrics: {best['strategy']} "
            f"(Sharpe {best['sharpe']:.2f}, max drawdown {best['max_drawdown']:.1%}). "
            "The ranking weights every metric equally; change the priorities and the order can change.")


def backtesting() -> None:
    series = data.wide("backtest_results", "strategy", "net_return")
    chosen = st.multiselect("Strategies", list(series.columns),
                            default=["Risk Parity", "Equal Weight", f"{BENCHMARK} (benchmark)"])
    if chosen:
        growth = (1 + series[chosen]).cumprod()
        st.plotly_chart(px.line(growth, title="Growth of 1 unit, net of costs", log_y=True))
        drawdowns = pd.DataFrame({name: metrics.drawdown_series(series[name]) for name in chosen})
        st.plotly_chart(px.line(drawdowns, title="Drawdown"))
    strategy = st.selectbox("Weights over time for", STRATEGIES, index=4)
    history = data.table("rebalance_weights").query("strategy == @strategy")
    st.plotly_chart(px.area(history, x="date", y="weight", color="ticker"))

    st.subheader("Run your own backtest")
    lookback = st.slider("Estimation window (days)", 252, 1260, settings.LOOKBACK_DAYS, 63)
    cost = st.slider("Transaction cost (basis points)", 0, 100, int(settings.TRANSACTION_COST_BPS))
    frequency = st.selectbox("Rebalance", ["Monthly", "Quarterly", "Yearly"])
    if st.button("Run backtest"):
        result = run_backtest(data.asset_returns(), strategy, lookback=lookback, cost_bps=cost,
                              frequency={"Monthly": "ME", "Quarterly": "QE", "Yearly": "YE"}[frequency])
        headline(metrics.summarize(result.returns))
        st.write(f"Test starts {result.returns.index[0]:%d %b %Y}; "
                 f"turnover {result.annual_turnover:.2f} per year.")
        st.plotly_chart(px.line((1 + result.returns).cumprod().to_frame(), title=f"{strategy}: growth"))


def stress() -> None:
    returns = data.asset_returns()
    stored = data.table("stress_results")
    st.subheader("Historical crises (out-of-sample backtest returns)")
    historical = stored.query("kind == 'historical'")
    st.plotly_chart(px.bar(historical, x="scenario", y="return", color="strategy", barmode="group"))
    show(historical[["strategy", "scenario", "return", "max_drawdown", "worst_day", "recovery_days"]])
    st.caption("recovery_days: trading days from the trough back to the earlier peak; '-' = not yet.")

    strategy, weights = pick_strategy()
    st.subheader(f"Replay today's {strategy} weights through each crisis")
    show(historical_stress(returns @ weights))
    st.caption("Uses weights chosen with later data, so treat this as exposure, not performance.")

    st.subheader("Instantaneous shock scenarios")
    shocks = shock_table(weights)
    st.plotly_chart(px.bar(shocks.sort_values("return"), x="scenario", y="return"))
    worst = shocks.loc[shocks["return"].idxmin()]
    st.warning(f"Worst shock for {strategy}: {worst['scenario']} ({worst['return']:.1%}).")

    st.subheader("Build your own shock")
    base = st.selectbox("Start from", list(SHOCK_SCENARIOS))
    custom = {}
    columns = st.columns(4)
    for i, ticker in enumerate(ASSETS):
        custom[ticker] = columns[i % 4].slider(
            ticker, -80, 80, round(SHOCK_SCENARIOS[base][ticker] * 100), key=f"s_{base}_{ticker}") / 100
    st.metric("Portfolio impact", f"{shock_return(weights, custom):.2%}")

    st.subheader("Volatility and correlation shocks")
    show(covariance_table(weights, annualized_covariance(returns)))


@st.cache_data(show_spinner="Simulating...")
def run_simulation(strategy: str, method: str, horizon: int, simulations: int, seed: int):
    wealth = simulate(data.asset_returns(), data.latest_weights(strategy), method,
                      horizon=horizon, simulations=simulations, seed=seed)
    bands = np.percentile(wealth, [5, 25, 50, 75, 95], axis=0).T
    return path_statistics(wealth), wealth[:, -1] - 1, bands


def monte_carlo() -> None:
    strategy, _ = pick_strategy()
    method = st.selectbox("Method", list(METHODS), format_func=METHODS.get)
    horizon = st.select_slider("Horizon (trading days)", options=[30, 90, 252, 504], value=252)
    simulations = st.select_slider("Simulations", options=[1000, 5000, 10000, 20000], value=10000)
    seed = st.number_input("Random seed", 0, 1_000_000, settings.SEED)
    result, final, bands = run_simulation(strategy, method, horizon, simulations, int(seed))

    items = [("Probability of loss", "prob_loss"), ("Loss > 10%", "prob_loss_10"),
             ("95% VaR", "var_95"), ("95% CVaR", "cvar_95"), ("99% CVaR", "cvar_99")]
    for column, (label, key) in zip(st.columns(len(items)), items, strict=True):
        column.metric(label, f"{result[key]:.2%}")
    st.info(
        f"Over {horizon} trading days, {result['prob_loss']:.1%} of paths end below the start and "
        f"{result['prob_drawdown_20']:.1%} suffer a fall of 20% or more at some point. "
        f"The worst 5% of paths lose {result['cvar_95']:.1%} on average "
        "(a negative loss means a gain).")
    figure = px.histogram(x=final, nbins=80, title="Final return distribution")
    figure.add_vline(x=-result["var_95"], line_dash="dash", annotation_text="95% VaR")
    st.plotly_chart(figure)
    fan = pd.DataFrame(bands, columns=["5%", "25%", "median", "75%", "95%"])
    st.plotly_chart(px.line(fan, title="Wealth percentiles by day"))

    st.subheader("All methods side by side (stored results)")
    stored = data.table("monte_carlo_results").query("strategy == @strategy")
    show(stored[["method", "horizon", "prob_loss", "prob_loss_10", "prob_drawdown_20",
                 "var_95", "cvar_95", "var_99", "cvar_99"]])
    st.caption("Simulations assume the future resembles 2015-2026 on average, a strong period for "
               "this asset list. Read the loss probabilities with that in mind.")


def robustness() -> None:
    experiments = data.table("experiment_results")
    st.subheader("Estimation error")
    error = experiments.query("experiment == 'estimation error'")
    st.plotly_chart(px.bar(error, x="strategy", y="weight_change", color="error_type", barmode="group",
                           title="Average share of portfolio that moves when inputs are perturbed"))
    show(error[["error_type", "strategy", "weight_change", "base_sharpe", "mean_sharpe", "sharpe_std"]])
    st.subheader("Estimation window length")
    lookback = experiments.query("experiment == 'lookback'")
    st.plotly_chart(px.line(lookback, x="lookback", y="sharpe", color="strategy", markers=True))
    show(lookback[["strategy", "lookback", "sharpe", "max_drawdown", "annual_turnover"]])
    st.subheader("Transaction costs")
    cost = experiments.query("experiment == 'transaction cost'")
    st.plotly_chart(px.line(cost, x="cost_bps", y="sharpe", color="strategy", markers=True))


PAGES = {
    "Overview": overview,
    "Data Explorer": explorer,
    "Portfolio Optimizer": optimizer,
    "Algorithm Comparison": comparison,
    "Backtesting": backtesting,
    "Stress Testing": stress,
    "Monte Carlo": monte_carlo,
    "Robustness": robustness,
}


def main() -> None:
    st.set_page_config(page_title="Quantitative Portfolio Engine", layout="wide")
    data.ensure_database()
    page = st.sidebar.radio("Page", list(PAGES))
    st.title(page)
    PAGES[page]()
    st.sidebar.caption("Research project. Not investment advice.")


main()
