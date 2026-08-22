import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os

from scipy.optimize import minimize


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Quantitative Portfolio Risk Engine",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# CONFIGURATION
# ============================================================

PROCESSED_DIR = "data/processed"


# ============================================================
# FILE PATHS
# ============================================================

RISK_SUMMARY_PATH = os.path.join(
    PROCESSED_DIR,
    "risk_summary.csv"
)

WEALTH_PATH = os.path.join(
    PROCESSED_DIR,
    "portfolio_wealth_index.csv"
)

RISK_DECISION_PATH = os.path.join(
    PROCESSED_DIR,
    "risk_decision.csv"
)

DRAWDOWN_PATH = os.path.join(
    PROCESSED_DIR,
    "portfolio_drawdown.csv"
)

RISK_CONTRIBUTION_PATH = os.path.join(
    PROCESSED_DIR,
    "risk_contribution.csv"
)

PORTFOLIO_STRATEGY_COMPARISON_PATH = os.path.join(
    PROCESSED_DIR,
    "portfolio_strategy_comparison.csv"
)

PORTFOLIO_STRATEGY_WEIGHTS_PATH = os.path.join(
    PROCESSED_DIR,
    "portfolio_strategy_weights.csv"
)

ROLLING_RISK_PATH = os.path.join(
    PROCESSED_DIR,
    "rolling_risk_metrics.csv"
)

EFFICIENT_FRONTIER_PATH = os.path.join(
    PROCESSED_DIR,
    "efficient_frontier.csv"
)

ASSET_STATS_PATH = os.path.join(
    PROCESSED_DIR,
    "asset_statistics.csv"
)

COVARIANCE_PATH = os.path.join(
    PROCESSED_DIR,
    "annualized_covariance_matrix.csv"
)

CORRELATION_PATH = os.path.join(
    PROCESSED_DIR,
    "correlation_matrix.csv"
)

RISK_CONTRIBUTION_PATH = os.path.join(
    PROCESSED_DIR,
    "risk_contribution.csv"
)

VAR_CVAR_PATH = os.path.join(
    PROCESSED_DIR,
    "var_cvar_comparison.csv"
)

MONTE_CARLO_PATH = os.path.join(
    PROCESSED_DIR,
    "monte_carlo_metrics.csv"
)

BOOTSTRAP_PATH = os.path.join(
    PROCESSED_DIR,
    "bootstrap_monte_carlo_summary.csv"
)

BLOCK_BOOTSTRAP_PATH = os.path.join(
    PROCESSED_DIR,
    "block_bootstrap_summary.csv"
)

STRESS_COMPARISON_PATH = os.path.join(
    PROCESSED_DIR,
    "stress_scenario_comparison.csv"
)

HISTORICAL_STRESS_PATH = os.path.join(
    PROCESSED_DIR,
    "historical_stress_results.csv"
)

STRESS_ASSET_PATH = os.path.join(
    PROCESSED_DIR,
    "stress_asset_analysis.csv"
)

REGIME_STATS_PATH = os.path.join(
    PROCESSED_DIR,
    "volatility_regime_statistics.csv"
)

REGIME_DATA_PATH = os.path.join(
    PROCESSED_DIR,
    "volatility_regimes.csv"
)

MONTE_CARLO_FINAL_VALUES_PATH = os.path.join(
    PROCESSED_DIR,
    "monte_carlo_final_values.csv"
)

MONTE_CARLO_METRICS_PATH = os.path.join(
    PROCESSED_DIR,
    "monte_carlo_metrics.csv"
)

MONTE_CARLO_DRAWDOWN_PATH = os.path.join(
    PROCESSED_DIR,
    "monte_carlo_drawdown_summary.csv"
)

SIMULATION_RISK_COMPARISON_PATH = os.path.join(
    PROCESSED_DIR,
    "simulation_risk_comparison.csv"
)

SIMULATION_DRAWDOWN_COMPARISON_PATH = os.path.join(
    PROCESSED_DIR,
    "simulation_drawdown_comparison.csv"
)


# ============================================================
# LOAD FUNCTIONS
# ============================================================

@st.cache_data
def load_csv(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"{path} not found."
        )

    return pd.read_csv(path)


@st.cache_data
def load_date_csv(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"{path} not found."
        )

    data = pd.read_csv(
        path,
        parse_dates=["Date"]
    )

    return data.sort_values("Date")


# ============================================================
# LOAD MAIN DATA
# ============================================================

risk = load_csv(
    RISK_SUMMARY_PATH
).iloc[0]

wealth = load_date_csv(
    WEALTH_PATH
)

drawdown = load_date_csv(
    DRAWDOWN_PATH
)

rolling_risk = load_date_csv(
    ROLLING_RISK_PATH
)

risk_contribution = load_csv(
    RISK_CONTRIBUTION_PATH
)

efficient_frontier = load_csv(
    EFFICIENT_FRONTIER_PATH
)

asset_stats = load_csv(
    ASSET_STATS_PATH
)

covariance = load_csv(
    COVARIANCE_PATH
)

risk_decision = load_csv(
    RISK_DECISION_PATH
)

correlation = load_csv(
    CORRELATION_PATH
)

risk_contribution = load_csv(
    RISK_CONTRIBUTION_PATH
)

var_cvar = load_csv(
    VAR_CVAR_PATH
)

stress_comparison = load_csv(
    STRESS_COMPARISON_PATH
)

historical_stress = load_csv(
    HISTORICAL_STRESS_PATH
)

portfolio_strategy_comparison = load_csv(
    PORTFOLIO_STRATEGY_COMPARISON_PATH
)

portfolio_strategy_weights = load_csv(
    PORTFOLIO_STRATEGY_WEIGHTS_PATH
)

stress_asset = load_csv(
    STRESS_ASSET_PATH
)

regime_stats = load_csv(
    REGIME_STATS_PATH
)

regime_data = load_csv(
    REGIME_DATA_PATH
)

monte_carlo_final_values = load_csv(
    MONTE_CARLO_FINAL_VALUES_PATH
)

monte_carlo_metrics = load_csv(
    MONTE_CARLO_METRICS_PATH
).iloc[0]

monte_carlo_drawdown = load_csv(
    MONTE_CARLO_DRAWDOWN_PATH
).iloc[0]

simulation_risk_comparison = load_csv(
    SIMULATION_RISK_COMPARISON_PATH
)

simulation_drawdown_comparison = load_csv(
    SIMULATION_DRAWDOWN_COMPARISON_PATH
)

# ============================================================
# PREPARE COVARIANCE MATRIX
# ============================================================

if "Unnamed: 0" in covariance.columns:

    covariance = covariance.set_index(
        "Unnamed: 0"
    )


assets = covariance.index.tolist()


covariance_matrix = (
    covariance
    .loc[
        assets,
        assets
    ]
    .values
)


# ============================================================
# PREPARE CORRELATION MATRIX
# ============================================================

if "Unnamed: 0" in correlation.columns:

    correlation = correlation.set_index(
        "Unnamed: 0"
    )


correlation.index = (
    correlation.index
    .astype(str)
    .str.strip()
)

correlation.columns = (
    correlation.columns
    .astype(str)
    .str.strip()
)


# ============================================================
# PREPARE ASSET STATISTICS
# ============================================================

asset_stats = pd.read_csv(
    ASSET_STATS_PATH
)


possible_asset_columns = [
    "asset",
    "Asset",
    "ticker",
    "Ticker",
    "symbol",
    "Symbol"
]


asset_column = None


for column in possible_asset_columns:

    if column in asset_stats.columns:

        asset_column = column
        break


if asset_column is None:

    asset_column = asset_stats.columns[0]


asset_stats = asset_stats.set_index(
    asset_column
)


asset_stats.index = (
    asset_stats.index
    .astype(str)
    .str.strip()
    .str.upper()
)


assets = [
    str(asset)
    .strip()
    .upper()
    for asset in assets
]


possible_return_columns = [

    "annualized_return",

    "expected_annual_return",

    "annual_return",

    "mean_annual_return",

    "expected_return"

]


return_column = None


for column in possible_return_columns:

    if column in asset_stats.columns:

        return_column = column
        break


if return_column is None:

    raise KeyError(
        "Could not find annualized return "
        "column in asset_statistics.csv."
    )


missing_assets = [

    asset
    for asset in assets
    if asset not in asset_stats.index

]


if missing_assets:

    raise KeyError(
        f"Assets missing from statistics: "
        f"{missing_assets}"
    )


expected_returns = (
    asset_stats
    .loc[
        assets,
        return_column
    ]
    .astype(float)
    .values
)


# ============================================================
# PORTFOLIO FUNCTIONS
# ============================================================

number_of_assets = len(
    assets
)


def portfolio_return(weights):

    return np.dot(
        weights,
        expected_returns
    )


def portfolio_volatility(weights):

    return np.sqrt(
        np.dot(
            weights,
            np.dot(
                covariance_matrix,
                weights
            )
        )
    )


def portfolio_sharpe(weights):

    volatility = (
        portfolio_volatility(
            weights
        )
    )

    if volatility == 0:

        return 0

    return (
        portfolio_return(weights)
        / volatility
    )


# ============================================================
# EQUAL WEIGHT
# ============================================================

equal_weights = (
    np.ones(number_of_assets)
    / number_of_assets
)


# ============================================================
# INVERSE VOLATILITY
# ============================================================

asset_volatilities = np.sqrt(
    np.diag(
        covariance_matrix
    )
)


inverse_volatility_weights = (
    1 / asset_volatilities
)

inverse_volatility_weights = (
    inverse_volatility_weights
    / inverse_volatility_weights.sum()
)


# ============================================================
# OPTIMIZATION
# ============================================================

constraints = [

    {
        "type": "eq",

        "fun":
            lambda weights:
            np.sum(weights) - 1
    }

]


bounds = [
    (0, 1)
    for _ in assets
]


def objective_variance(weights):

    return (
        portfolio_volatility(weights)
        ** 2
    )


minimum_variance_result = minimize(

    objective_variance,

    equal_weights,

    method="SLSQP",

    bounds=bounds,

    constraints=constraints
)


minimum_variance_weights = (
    minimum_variance_result.x
)


def negative_sharpe(weights):

    return -portfolio_sharpe(
        weights
    )


maximum_sharpe_result = minimize(

    negative_sharpe,

    equal_weights,

    method="SLSQP",

    bounds=bounds,

    constraints=constraints
)


maximum_sharpe_weights = (
    maximum_sharpe_result.x
)


# ============================================================
# STRATEGIES
# ============================================================

strategies = {

    "Equal Weight":
        equal_weights,

    "Inverse Volatility":
        inverse_volatility_weights,

    "Minimum Variance":
        minimum_variance_weights,

    "Maximum Sharpe":
        maximum_sharpe_weights

}


strategy_rows = []


for name, weights in strategies.items():

    strategy_rows.append(

        {
            "Portfolio":
                name,

            "Expected Return":
                portfolio_return(
                    weights
                ),

            "Volatility":
                portfolio_volatility(
                    weights
                ),

            "Sharpe":
                portfolio_sharpe(
                    weights
                )
        }
    )


strategy_df = pd.DataFrame(
    strategy_rows
)


# ============================================================
# HEADER
# ============================================================

st.title(
    "📊 Quantitative Portfolio Risk & Stress Testing Engine"
)

st.markdown(
    """
    ### Quantitative Portfolio Risk Analytics

    Portfolio optimization, market risk,
    tail-risk analysis and historical stress testing.
    """
)

st.divider()


# ============================================================
# PERFORMANCE KPI
# ============================================================

st.subheader(
    "📈 Portfolio Performance"
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Annualized Return",
        f"{risk['annualized_return']:.2%}"
    )


with col2:

    st.metric(
        "Annualized Volatility",
        f"{risk['annualized_volatility']:.2%}"
    )


with col3:

    st.metric(
        "Sharpe Ratio",
        f"{risk['sharpe_ratio']:.2f}"
    )


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Sortino Ratio",
        f"{risk['sortino_ratio']:.2f}"
    )


with col2:

    st.metric(
        "Calmar Ratio",
        f"{risk['calmar_ratio']:.2f}"
    )


with col3:

    st.metric(
        "Maximum Drawdown",
        f"{risk['maximum_drawdown']:.2%}"
    )


st.divider()


# ============================================================
# STRESS TESTING
# ============================================================

st.header(
    "💥 Stress Testing"
)


st.markdown(
    """
    Stress testing measures how the portfolio behaves
    under severe historical and hypothetical market shocks.
    """
)


# ============================================================
# WORST / BEST SCENARIOS
# ============================================================

worst_row = (
    stress_comparison
    .sort_values(
        "portfolio_return"
    )
    .iloc[0]
)


best_row = (
    stress_comparison
    .sort_values(
        "portfolio_return",
        ascending=False
    )
    .iloc[0]
)


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "Worst Scenario",
        worst_row["scenario"],
        f"{worst_row['portfolio_return']:.2%}"
    )


with col2:

    st.metric(
        "Best Scenario",
        best_row["scenario"],
        f"{best_row['portfolio_return']:.2%}"
    )


# ============================================================
# SCENARIO COMPARISON CHART
# ============================================================

st.subheader(
    "📊 Scenario Return Comparison"
)


stress_chart = (
    stress_comparison
    .sort_values(
        "portfolio_return"
    )
)


fig_stress = go.Figure()


fig_stress.add_trace(

    go.Bar(

        x=stress_chart[
            "scenario"
        ],

        y=stress_chart[
            "portfolio_return"
        ],

        name="Portfolio Return",

        text=[
            f"{value:.1%}"
            for value in stress_chart[
                "portfolio_return"
            ]
        ],

        textposition="outside"
    )
)


fig_stress.add_hline(
    y=0,
    line_dash="dash"
)


fig_stress.update_layout(

    title=
        "Portfolio Performance Under Stress Scenarios",

    xaxis_title="Scenario",

    yaxis_title="Portfolio Return",

    yaxis_tickformat=".0%",

    height=550
)


st.plotly_chart(
    fig_stress,
    use_container_width=True
)


# ============================================================
# SCENARIO SELECTOR
# ============================================================

st.subheader(
    "🔎 Detailed Scenario Analysis"
)


scenario_names = (
    historical_stress[
        "scenario"
    ]
    .tolist()
)


selected_scenario = st.selectbox(

    "Select historical scenario",

    scenario_names
)


selected_historical = (

    historical_stress[
        historical_stress[
            "scenario"
        ]
        == selected_scenario
    ]
    .iloc[0]

)


# ============================================================
# SCENARIO METRICS
# ============================================================

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(

        "Portfolio Return",

        f"{selected_historical['portfolio_return']:.2%}"

    )


with col2:

    st.metric(

        "Worst Daily Return",

        f"{selected_historical['worst_daily_return']:.2%}"

    )


with col3:

    st.metric(

        "Annualized Volatility",

        f"{selected_historical['annualized_volatility']:.2%}"

    )


with col4:

    st.metric(

        "Maximum Drawdown",

        f"{selected_historical['maximum_drawdown']:.2%}"

    )


col1, col2, col3 = st.columns(3)


with col1:

    st.write(
        "**Period**"
    )

    st.write(
        f"{selected_historical['start_date']}"
        f" → "
        f"{selected_historical['end_date']}"
    )


with col2:

    st.write(
        "**Trading Days**"
    )

    st.write(
        int(
            selected_historical[
                "trading_days"
            ]
        )
    )


with col3:

    st.write(
        "**Recovery Days**"
    )

    recovery_value = selected_historical["recovery_days"]

    if pd.isna(recovery_value):
        st.write("Not recovered")
    else:
        st.write(f"{int(recovery_value)} trading days")


# ============================================================
# ASSET LEVEL STRESS ANALYSIS
# ============================================================

st.subheader(
    "🏦 Asset-Level Stress Analysis"
)


scenario_assets = (

    stress_asset[
        stress_asset[
            "scenario"
        ]
        == selected_scenario
    ]
    .sort_values(
        "cumulative_return"
    )

)


fig_asset_stress = go.Figure()


fig_asset_stress.add_trace(

    go.Bar(

        x=scenario_assets[
            "asset"
        ],

        y=scenario_assets[
            "cumulative_return"
        ],

        name="Cumulative Return",

        text=[
            f"{value:.1%}"
            for value in scenario_assets[
                "cumulative_return"
            ]
        ],

        textposition="outside"
    )
)


fig_asset_stress.add_hline(
    y=0,
    line_dash="dash"
)


fig_asset_stress.update_layout(

    title=
        f"Asset Performance — "
        f"{selected_scenario}",

    xaxis_title="Asset",

    yaxis_title="Cumulative Return",

    yaxis_tickformat=".0%",

    height=550
)


st.plotly_chart(
    fig_asset_stress,
    use_container_width=True
)


# ============================================================
# ASSET STRESS TABLE
# ============================================================

asset_stress_table = (
    scenario_assets[
        [
            "asset",
            "cumulative_return",
            "worst_daily_return",
            "annualized_volatility",
            "negative_return_frequency"
        ]
    ]
    .copy()
)


for column in [

    "cumulative_return",

    "worst_daily_return",

    "negative_return_frequency"

]:

    asset_stress_table[column] = (

        asset_stress_table[column]

        .map(
            lambda x:
            f"{x:.2%}"
        )

    )


asset_stress_table[
    "annualized_volatility"
] = (

    asset_stress_table[
        "annualized_volatility"
    ]

    .map(
        lambda x:
        f"{x:.2%}"
    )

)


st.dataframe(
    asset_stress_table,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# VOLATILITY REGIME
# ============================================================

st.header(
    "🌡️ Volatility Regime Analysis"
)


st.markdown(
    """
    The portfolio is divided into Low, Normal and High
    volatility regimes using rolling volatility thresholds.
    """
)


# ============================================================
# REGIME PERFORMANCE TABLE
# ============================================================

regime_display = (
    regime_stats.copy()
)


for column in [

    "percentage_time",

    "mean_daily_return",

    "annualized_return",

    "annualized_volatility",

    "maximum_drawdown"

]:

    regime_display[column] = (

        regime_display[column]

        .map(
            lambda x:
            f"{x:.2%}"
        )

    )


regime_display[
    "sharpe_ratio"
] = (

    regime_display[
        "sharpe_ratio"
    ]

    .map(
        lambda x:
        f"{x:.2f}"
    )

)


st.dataframe(
    regime_display,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# REGIME RETURN CHART
# ============================================================

fig_regime = go.Figure()


fig_regime.add_trace(

    go.Bar(

        x=regime_stats[
            "regime"
        ],

        y=regime_stats[
            "annualized_return"
        ],

        name="Annualized Return"
    )
)


fig_regime.update_layout(

    title=
        "Annualized Return by Volatility Regime",

    xaxis_title="Volatility Regime",

    yaxis_title=
        "Annualized Return",

    yaxis_tickformat=".0%",

    height=450
)


st.plotly_chart(
    fig_regime,
    use_container_width=True
)


# ============================================================
# REGIME VOLATILITY
# ============================================================

fig_regime_vol = go.Figure()


fig_regime_vol.add_trace(

    go.Bar(

        x=regime_stats[
            "regime"
        ],

        y=regime_stats[
            "annualized_volatility"
        ],

        name="Annualized Volatility"
    )
)


fig_regime_vol.update_layout(

    title=
        "Volatility by Market Regime",

    xaxis_title="Volatility Regime",

    yaxis_title=
        "Annualized Volatility",

    yaxis_tickformat=".0%",

    height=450
)


st.plotly_chart(
    fig_regime_vol,
    use_container_width=True
)


# ============================================================
# CURRENT REGIME
# ============================================================

latest_regime = regime_data.iloc[-1]


st.subheader(
    "🔎 Current Market Regime"
)


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "Worst Historical Scenario",
        worst_row["scenario"],
        f"{worst_row['portfolio_return']:.2%}"
    )


with col2:

    st.metric(
        "Strongest Historical Recovery",
        best_row["scenario"],
        f"{best_row['portfolio_return']:.2%}"
    )


# ============================================================
# MONTE CARLO SIMULATION
# ============================================================

st.divider()

st.header(
    "🎲 Monte Carlo Simulation"
)

st.markdown(
    """
    Monte Carlo simulation generates thousands of possible
    one-year portfolio outcomes using the portfolio's
    historical return distribution.
    """
)


# ============================================================
# SIMULATION SUMMARY
# ============================================================

st.subheader(
    "📊 Simulation Summary"
)


simulation_count = len(
    monte_carlo_final_values
)


initial_portfolio_value = 100000


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Simulations",
        f"{simulation_count:,}"
    )


with col2:

    st.metric(
        "Mean Return",
        f"{monte_carlo_metrics['mean_return']:.2%}"
    )


with col3:

    st.metric(
        "Median Return",
        f"{monte_carlo_metrics['median']:.2%}"
    )


with col4:

    st.metric(
        "Return Std Dev",
        f"{monte_carlo_metrics['standard_deviation']:.2%}"
    )


# ============================================================
# RETURN DISTRIBUTION
# ============================================================

st.subheader(
    "📈 Simulated Annual Return Distribution"
)


fig_mc_return = go.Figure()


fig_mc_return.add_trace(

    go.Histogram(

        x=monte_carlo_final_values[
            "final_return"
        ],

        nbinsx=60,

        name="Simulated Returns",

        opacity=0.75
    )

)


# Mean return line

fig_mc_return.add_vline(

    x=monte_carlo_metrics[
        "mean_return"
    ],

    line_dash="dash",

    annotation_text="Mean",

    annotation_position="top"
)


# Median return line

fig_mc_return.add_vline(

    x=monte_carlo_metrics[
        "median"
    ],

    line_dash="dot",

    annotation_text="Median",

    annotation_position="top"
)


# Zero return line

fig_mc_return.add_vline(

    x=0,

    line_dash="dash",

    annotation_text="Break-even",

    annotation_position="bottom"
)


fig_mc_return.update_layout(

    title=
        "Distribution of Simulated 1-Year Portfolio Returns",

    xaxis_title=
        "Annual Portfolio Return",

    yaxis_title=
        "Number of Simulations",

    xaxis_tickformat=".0%",

    height=500,

    bargap=0.05
)


st.plotly_chart(

    fig_mc_return,

    use_container_width=True
)


# ============================================================
# RETURN PERCENTILES
# ============================================================

st.subheader(
    "📌 Simulation Percentiles"
)


col1, col2, col3, col4, col5 = st.columns(5)


with col1:

    st.metric(
        "5th Percentile",
        f"{monte_carlo_metrics['5th_percentile']:.2%}"
    )


with col2:

    st.metric(
        "25th Percentile",
        f"{monte_carlo_metrics['25th_percentile']:.2%}"
    )


with col3:

    st.metric(
        "Median",
        f"{monte_carlo_metrics['median']:.2%}"
    )


with col4:

    st.metric(
        "75th Percentile",
        f"{monte_carlo_metrics['75th_percentile']:.2%}"
    )


with col5:

    st.metric(
        "95th Percentile",
        f"{monte_carlo_metrics['95th_percentile']:.2%}"
    )


# ============================================================
# PROBABILITY OF LOSS
# ============================================================

st.subheader(
    "⚠️ Probability of Loss"
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(

        "Probability of Loss",

        f"{monte_carlo_metrics['probability_of_loss']:.2%}"

    )


with col2:

    st.metric(

        "Loss > 10%",

        f"{monte_carlo_metrics['probability_loss_gt_10pct']:.2%}"

    )


with col3:

    st.metric(

        "Loss > 20%",

        f"{monte_carlo_metrics['probability_loss_gt_20pct']:.2%}"

    )


# ============================================================
# FINAL PORTFOLIO VALUE DISTRIBUTION
# ============================================================

st.subheader(
    "💰 Simulated Final Portfolio Value"
)


fig_mc_value = go.Figure()


fig_mc_value.add_trace(

    go.Histogram(

        x=monte_carlo_final_values[
            "final_portfolio_value"
        ],

        nbinsx=60,

        name="Final Portfolio Value",

        opacity=0.75
    )

)


fig_mc_value.add_vline(

    x=initial_portfolio_value,

    line_dash="dash",

    annotation_text="Initial Value",

    annotation_position="top"
)


fig_mc_value.update_layout(

    title=
        "Distribution of Simulated Final Portfolio Values",

    xaxis_title=
        "Final Portfolio Value ($)",

    yaxis_title=
        "Number of Simulations",

    xaxis_tickprefix="$",

    height=500,

    bargap=0.05
)


st.plotly_chart(

    fig_mc_value,

    use_container_width=True
)


# ============================================================
# FINAL VALUE STATISTICS
# ============================================================

final_values = (
    monte_carlo_final_values[
        "final_portfolio_value"
    ]
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(

        "Initial Value",

        f"${initial_portfolio_value:,.0f}"

    )


with col2:

    st.metric(

        "Mean Final Value",

        f"${final_values.mean():,.0f}"

    )


with col3:

    st.metric(

        "5th Percentile Value",

        f"${final_values.quantile(0.05):,.0f}"

    )


with col4:

    st.metric(

        "95th Percentile Value",

        f"${final_values.quantile(0.95):,.0f}"

    )


# ============================================================
# MONTE CARLO TAIL RISK
# ============================================================

st.subheader(
    "⚠️ Monte Carlo Tail Risk"
)

st.markdown(
    """
    Value at Risk (VaR) estimates the loss threshold
    exceeded only in the worst percentage of simulated
    outcomes. Conditional VaR (CVaR) measures the average
    loss beyond that threshold.
    """
)


# ============================================================
# VAR / CVAR METRICS
# ============================================================

col1, col2 = st.columns(2)


with col1:

    st.markdown(
        "### 95% Confidence"
    )

    var95 = (
        monte_carlo_metrics[
            "monte_carlo_var_95"
        ]
    )

    cvar95 = (
        monte_carlo_metrics[
            "monte_carlo_cvar_95"
        ]
    )

    st.metric(
        "Monte Carlo VaR 95%",
        f"{var95:.2%}"
    )

    st.metric(
        "Monte Carlo CVaR 95%",
        f"{cvar95:.2%}"
    )


with col2:

    st.markdown(
        "### 99% Confidence"
    )

    var99 = (
        monte_carlo_metrics[
            "monte_carlo_var_99"
        ]
    )

    cvar99 = (
        monte_carlo_metrics[
            "monte_carlo_cvar_99"
        ]
    )

    st.metric(
        "Monte Carlo VaR 99%",
        f"{var99:.2%}"
    )

    st.metric(
        "Monte Carlo CVaR 99%",
        f"{cvar99:.2%}"
    )


# ============================================================
# LOSS DISTRIBUTION
# ============================================================

st.subheader(
    "📉 Simulated Loss Distribution"
)


loss_returns = (
    monte_carlo_final_values[
        monte_carlo_final_values[
            "final_return"
        ] < 0
    ]["final_return"]
)


fig_loss = go.Figure()


fig_loss.add_trace(

    go.Histogram(

        x=loss_returns,

        nbinsx=40,

        name="Loss Outcomes",

        opacity=0.8
    )

)


fig_loss.add_vline(

    x=-var95,

    line_dash="dash",

    annotation_text="VaR 95%",

    annotation_position="top"
)


fig_loss.add_vline(

    x=-cvar95,

    line_dash="dot",

    annotation_text="CVaR 95%",

    annotation_position="top"
)


fig_loss.update_layout(

    title=
        "Distribution of Simulated Loss Outcomes",

    xaxis_title=
        "Portfolio Return",

    yaxis_title=
        "Number of Simulations",

    xaxis_tickformat=".0%",

    height=450
)


st.plotly_chart(

    fig_loss,

    use_container_width=True
)


# ============================================================
# MONTE CARLO DRAWDOWN
# ============================================================

st.header(
    "📉 Monte Carlo Drawdown Analysis"
)


st.markdown(
    """
    Drawdown analysis estimates the probability and severity
    of portfolio declines from previous simulated peaks.
    """
)


# ============================================================
# DRAWDOWN SUMMARY
# ============================================================

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(

        "Mean Maximum Drawdown",

        f"{monte_carlo_drawdown['mean_maximum_drawdown']:.2%}"

    )


with col2:

    st.metric(

        "Median Maximum Drawdown",

        f"{monte_carlo_drawdown['median_maximum_drawdown']:.2%}"

    )


with col3:

    st.metric(

        "5th Percentile",

        f"{monte_carlo_drawdown['drawdown_5th_percentile']:.2%}"

    )


with col4:

    st.metric(

        "95th Percentile",

        f"{monte_carlo_drawdown['drawdown_95th_percentile']:.2%}"

    )


# ============================================================
# DRAWDOWN PROBABILITIES
# ============================================================

st.subheader(
    "⚠️ Probability of Large Drawdowns"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(

        "Drawdown > 10%",

        f"{monte_carlo_drawdown['probability_drawdown_gt_10pct']:.2%}"

    )


with col2:

    st.metric(

        "Drawdown > 20%",

        f"{monte_carlo_drawdown['probability_drawdown_gt_20pct']:.2%}"

    )


with col3:

    st.metric(

        "Drawdown > 30%",

        f"{monte_carlo_drawdown['probability_drawdown_gt_30pct']:.2%}"

    )


with col4:

    st.metric(

        "Drawdown > 40%",

        f"{monte_carlo_drawdown['probability_drawdown_gt_40pct']:.2%}"

    )


# ============================================================
# HISTORICAL VS MONTE CARLO DRAWDOWN
# ============================================================

st.subheader(
    "🔬 Historical vs Monte Carlo Drawdown"
)


historical_max_drawdown = float(
    risk[
        "maximum_drawdown"
    ]
)


monte_carlo_5th_drawdown = float(
    monte_carlo_drawdown[
        "drawdown_5th_percentile"
    ]
)


monte_carlo_1st_drawdown = (
    monte_carlo_5th_drawdown
)


# Try to use validation file if available

validation_path = os.path.join(
    PROCESSED_DIR,
    "monte_carlo_validation.csv"
)


if os.path.exists(validation_path):

    validation_data = load_csv(
        validation_path
    )

    if (
        "monte_carlo_1st_percentile_drawdown"
        in validation_data.columns
    ):

        monte_carlo_1st_drawdown = (
            float(
                validation_data[
                    "monte_carlo_1st_percentile_drawdown"
                ].iloc[0]
            )
        )


drawdown_comparison = pd.DataFrame(

    {

        "Metric": [

            "Historical Maximum Drawdown",

            "Monte Carlo 5th Percentile",

            "Monte Carlo 1st Percentile"

        ],

        "Drawdown": [

            historical_max_drawdown,

            monte_carlo_5th_drawdown,

            monte_carlo_1st_drawdown

        ]

    }

)


fig_dd_compare = go.Figure()


fig_dd_compare.add_trace(

    go.Bar(

        x=drawdown_comparison[
            "Metric"
        ],

        y=drawdown_comparison[
            "Drawdown"
        ],

        text=[

            f"{value:.2%}"

            for value
            in drawdown_comparison[
                "Drawdown"
            ]

        ],

        textposition="outside",

        name="Drawdown"

    )

)


fig_dd_compare.update_layout(

    title=
        "Historical vs Simulated Maximum Drawdown",

    xaxis_title="Metric",

    yaxis_title="Drawdown",

    yaxis_tickformat=".0%",

    height=450

)


st.plotly_chart(

    fig_dd_compare,

    use_container_width=True

)


# ============================================================
# RISK INTERPRETATION
# ============================================================

st.subheader(
    "🧠 Monte Carlo Risk Interpretation"
)


if historical_max_drawdown < monte_carlo_5th_drawdown:

    st.warning(

        f"""
        **Historical drawdown was more severe than the
        Monte Carlo 5th percentile.**

        Historical maximum drawdown:
        **{historical_max_drawdown:.2%}**

        Monte Carlo 5th percentile:
        **{monte_carlo_5th_drawdown:.2%}**

        This indicates that the historical portfolio experienced
        a drawdown more severe than most outcomes generated by
        the Gaussian simulation model.
        """

    )

else:

    st.info(

        f"""
        The historical maximum drawdown of
        **{historical_max_drawdown:.2%}**
        falls within the simulated drawdown distribution.
        """

    )




# ============================================================
# ROLLING RISK ANALYSIS
# ============================================================

st.header(
    "📉 Rolling Risk Analysis"
)

st.markdown(
    """
    Rolling risk metrics show how portfolio risk-adjusted
    performance and volatility evolve through time using a
    60-trading-day rolling window.
    """
)


# ============================================================
# PREPARE DATA
# ============================================================

rolling_risk = rolling_risk.copy()

rolling_risk["Date"] = pd.to_datetime(
    rolling_risk["Date"]
)

rolling_risk = (
    rolling_risk
    .sort_values("Date")
    .dropna()
)


# ============================================================
# LATEST METRICS
# ============================================================

latest_rolling = (
    rolling_risk.iloc[-1]
)


latest_volatility = (
    latest_rolling[
        "rolling_volatility"
    ]
)

latest_sharpe = (
    latest_rolling[
        "rolling_sharpe"
    ]
)

latest_drawdown = (
    latest_rolling[
        "rolling_drawdown"
    ]
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Current Rolling Volatility",
        f"{latest_volatility:.2%}"
    )


with col2:

    st.metric(
        "Current Rolling Sharpe",
        f"{latest_sharpe:.2f}"
    )


with col3:

    st.metric(
        "Current Rolling Drawdown",
        f"{latest_drawdown:.2%}"
    )


# ============================================================
# ROLLING VOLATILITY
# ============================================================

st.subheader(
    "📊 Rolling Volatility"
)


fig_rolling_volatility = go.Figure()


fig_rolling_volatility.add_trace(

    go.Scatter(

        x=rolling_risk["Date"],

        y=rolling_risk[
            "rolling_volatility"
        ],

        mode="lines",

        name="Rolling Volatility"

    )

)


fig_rolling_volatility.update_layout(

    title=
        "60-Day Rolling Annualized Volatility",

    xaxis_title=
        "Date",

    yaxis_title=
        "Annualized Volatility",

    yaxis_tickformat=".0%",

    height=450

)


st.plotly_chart(
    fig_rolling_volatility,
    use_container_width=True
)


# ============================================================
# ROLLING SHARPE
# ============================================================

st.subheader(
    "📈 Rolling Sharpe Ratio"
)


fig_rolling_sharpe = go.Figure()


fig_rolling_sharpe.add_trace(

    go.Scatter(

        x=rolling_risk["Date"],

        y=rolling_risk[
            "rolling_sharpe"
        ],

        mode="lines",

        name="Rolling Sharpe"

    )

)


fig_rolling_sharpe.add_hline(

    y=0,

    line_dash="dash",

    annotation_text="Zero Sharpe"

)


fig_rolling_sharpe.update_layout(

    title=
        "60-Day Rolling Sharpe Ratio",

    xaxis_title=
        "Date",

    yaxis_title=
        "Sharpe Ratio",

    height=450

)


st.plotly_chart(
    fig_rolling_sharpe,
    use_container_width=True
)


# ============================================================
# ROLLING DRAWDOWN
# ============================================================

st.subheader(
    "📉 Rolling Drawdown"
)


fig_rolling_drawdown = go.Figure()


fig_rolling_drawdown.add_trace(

    go.Scatter(

        x=rolling_risk["Date"],

        y=rolling_risk[
            "rolling_drawdown"
        ],

        mode="lines",

        name="Rolling Drawdown"

    )

)


fig_rolling_drawdown.update_layout(

    title=
        "60-Day Rolling Drawdown",

    xaxis_title=
        "Date",

    yaxis_title=
        "Drawdown",

    yaxis_tickformat=".0%",

    height=450

)


st.plotly_chart(
    fig_rolling_drawdown,
    use_container_width=True
)


# ============================================================
# HISTORICAL RISK RANGE
# ============================================================

st.subheader(
    "📊 Historical Rolling Risk Range"
)


max_volatility = (
    rolling_risk[
        "rolling_volatility"
    ].max()
)

min_volatility = (
    rolling_risk[
        "rolling_volatility"
    ].min()
)

max_sharpe = (
    rolling_risk[
        "rolling_sharpe"
    ].max()
)

min_sharpe = (
    rolling_risk[
        "rolling_sharpe"
    ].min()
)

max_drawdown = (
    rolling_risk[
        "rolling_drawdown"
    ].min()
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Minimum Rolling Volatility",
        f"{min_volatility:.2%}"
    )

    st.metric(
        "Maximum Rolling Volatility",
        f"{max_volatility:.2%}"
    )


with col2:

    st.metric(
        "Minimum Rolling Sharpe",
        f"{min_sharpe:.2f}"
    )

    st.metric(
        "Maximum Rolling Sharpe",
        f"{max_sharpe:.2f}"
    )


with col3:

    st.metric(
        "Worst Rolling Drawdown",
        f"{max_drawdown:.2%}"
    )


# ============================================================
# CURRENT RISK INTERPRETATION
# ============================================================

st.subheader(
    "🧠 Rolling Risk Interpretation"
)


if latest_volatility >= 0.1511:

    current_risk_state = "High"

elif latest_volatility <= 0.1056:

    current_risk_state = "Low"

else:

    current_risk_state = "Normal"


st.info(

    f"""
    The current 60-day rolling volatility is
    **{latest_volatility:.2%}**, placing the portfolio in a
    **{current_risk_state} volatility environment**.

    The current rolling Sharpe ratio is
    **{latest_sharpe:.2f}**, indicating the portfolio's recent
    risk-adjusted performance.

    The current rolling drawdown is
    **{latest_drawdown:.2%}**.

    Historically, rolling annualized volatility has ranged from
    **{min_volatility:.2%}** to **{max_volatility:.2%}**.
    """
)

# ============================================================
# PORTFOLIO RISK DECISION ENGINE
# ============================================================

st.header(
    "🧠 Portfolio Risk Decision Engine"
)

st.markdown(
    """
    The risk decision engine combines volatility, drawdown,
    Monte Carlo tail risk, market exposure and portfolio
    concentration into a unified quantitative risk assessment.
    """
)


# ============================================================
# LOAD CURRENT DECISION
# ============================================================

decision = risk_decision.iloc[0]


overall_status = decision[
    "overall_risk_status"
]

risk_score = int(
    decision["risk_score"]
)

volatility_status = decision[
    "volatility_status"
]

current_volatility = float(
    decision["current_volatility"]
)

drawdown_status = decision[
    "drawdown_status"
]

current_drawdown = float(
    decision["current_drawdown"]
)

tail_risk_status = decision[
    "tail_risk_status"
]

market_exposure_status = decision[
    "market_exposure_status"
]

concentration_status = decision[
    "concentration_status"
]

beta = float(
    decision["beta"]
)

top_risk_asset = decision[
    "top_risk_asset"
]

top_risk_contribution = float(
    decision["top_risk_contribution"]
)

top_5_risk_contribution = float(
    decision["top_5_risk_contribution"]
)

monte_carlo_var_99 = float(
    decision["monte_carlo_var_99"]
)

monte_carlo_cvar_99 = float(
    decision["monte_carlo_cvar_99"]
)

probability_dd_20 = float(
    decision[
        "probability_drawdown_gt_20pct"
    ]
)

risk_flags = str(
    decision["risk_flags"]
)

recommendation = str(
    decision["recommendation"]
)


# ============================================================
# OVERALL STATUS
# ============================================================

st.subheader(
    "🚦 Overall Portfolio Risk"
)


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "Overall Risk Status",
        overall_status
    )


with col2:

    st.metric(
        "Risk Score",
        risk_score
    )


# ============================================================
# RISK COMPONENTS
# ============================================================

st.subheader(
    "📊 Risk Component Assessment"
)


col1, col2, col3, col4, col5 = st.columns(5)


with col1:

    st.metric(
        "Volatility",
        volatility_status
    )


with col2:

    st.metric(
        "Drawdown",
        drawdown_status
    )


with col3:

    st.metric(
        "Tail Risk",
        tail_risk_status
    )


with col4:

    st.metric(
        "Market Exposure",
        market_exposure_status
    )


with col5:

    st.metric(
        "Concentration",
        concentration_status
    )


# ============================================================
# KEY RISK METRICS
# ============================================================

st.subheader(
    "📌 Key Risk Indicators"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Rolling Volatility",
        f"{current_volatility:.2%}"
    )


with col2:

    st.metric(
        "Current Drawdown",
        f"{current_drawdown:.2%}"
    )


with col3:

    st.metric(
        "Monte Carlo CVaR 99%",
        f"{monte_carlo_cvar_99:.2%}"
    )


with col4:

    st.metric(
        "Probability DD >20%",
        f"{probability_dd_20:.2%}"
    )


# ============================================================
# RISK CONCENTRATION
# ============================================================

st.subheader(
    "⚠️ Risk Concentration"
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Highest Risk Contributor",
        top_risk_asset
    )


with col2:

    st.metric(
        "Top Asset Contribution",
        f"{top_risk_contribution:.2%}"
    )


with col3:

    st.metric(
        "Top 5 Contribution",
        f"{top_5_risk_contribution:.2%}"
    )


# ============================================================
# MARKET EXPOSURE
# ============================================================

st.subheader(
    "🏦 Market Exposure"
)


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "Portfolio Beta",
        f"{beta:.4f}"
    )


with col2:

    st.metric(
        "Market Exposure",
        market_exposure_status
    )


# ============================================================
# RISK FLAGS
# ============================================================

st.subheader(
    "🚨 Active Risk Flags"
)


for flag in risk_flags.split(" | "):

    st.warning(
        flag
    )


# ============================================================
# RECOMMENDATION
# ============================================================

st.subheader(
    "💡 Quantitative Risk Recommendation"
)


if overall_status == "HIGH RISK":

    st.error(
        recommendation
    )

elif overall_status == "ELEVATED RISK":

    st.warning(
        recommendation
    )

else:

    st.success(
        recommendation
    )


# ============================================================
# TAIL RISK DETAIL
# ============================================================

st.subheader(
    "📉 Tail Risk Detail"
)


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "Monte Carlo VaR 99%",
        f"{monte_carlo_var_99:.2%}"
    )


with col2:

    st.metric(
        "Monte Carlo CVaR 99%",
        f"{monte_carlo_cvar_99:.2%}"
    )


st.caption(
    """
    VaR estimates the loss threshold at the selected confidence
    level, while CVaR measures the average loss beyond that
    threshold. Higher CVaR indicates greater extreme-tail risk.
    """
)


# ============================================================
# SIMULATION MODEL COMPARISON
# ============================================================

st.header(
    "🔬 Simulation Model Comparison"
)

st.markdown(
    """
    Three simulation approaches are compared to evaluate how
    distributional assumptions and historical dependence affect
    portfolio tail-risk estimates.
    """
)


# ============================================================
# VaR / CVaR COMPARISON
# ============================================================

st.subheader(
    "📊 VaR / CVaR Comparison"
)


risk_comparison = simulation_risk_comparison.copy()


# Display table

display_risk_comparison = risk_comparison.copy()

for column in [
    "mean_return",
    "var_95",
    "cvar_95",
    "var_99",
    "cvar_99"
]:

    if column in display_risk_comparison.columns:

        display_risk_comparison[
            column
        ] = display_risk_comparison[
            column
        ].map(
            lambda x: f"{x:.2%}"
        )


st.dataframe(
    display_risk_comparison,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 95% VaR COMPARISON
# ============================================================

fig_var95 = go.Figure()


fig_var95.add_trace(

    go.Bar(

        x=risk_comparison["model"],

        y=risk_comparison["var_95"],

        text=[
            f"{value:.2%}"
            for value
            in risk_comparison["var_95"]
        ],

        textposition="outside",

        name="VaR 95%"

    )

)


fig_var95.update_layout(

    title="95% VaR by Simulation Model",

    xaxis_title="Simulation Model",

    yaxis_title="VaR",

    yaxis_tickformat=".0%",

    height=450

)


st.plotly_chart(
    fig_var95,
    use_container_width=True
)


# ============================================================
# 95% CVAR COMPARISON
# ============================================================

fig_cvar95 = go.Figure()


fig_cvar95.add_trace(

    go.Bar(

        x=risk_comparison["model"],

        y=risk_comparison["cvar_95"],

        text=[
            f"{value:.2%}"
            for value
            in risk_comparison["cvar_95"]
        ],

        textposition="outside",

        name="CVaR 95%"

    )

)


fig_cvar95.update_layout(

    title="95% CVaR by Simulation Model",

    xaxis_title="Simulation Model",

    yaxis_title="CVaR",

    yaxis_tickformat=".0%",

    height=450

)


st.plotly_chart(
    fig_cvar95,
    use_container_width=True
)


# ============================================================
# 99% TAIL RISK COMPARISON
# ============================================================

st.subheader(
    "🚨 Extreme Tail Risk"
)


fig_tail = go.Figure()


fig_tail.add_trace(

    go.Bar(

        x=risk_comparison["model"],

        y=risk_comparison["var_99"],

        name="VaR 99%"

    )

)


fig_tail.add_trace(

    go.Bar(

        x=risk_comparison["model"],

        y=risk_comparison["cvar_99"],

        name="CVaR 99%"

    )

)


fig_tail.update_layout(

    title="99% VaR vs CVaR",

    xaxis_title="Simulation Model",

    yaxis_title="Tail Loss",

    yaxis_tickformat=".0%",

    barmode="group",

    height=450

)


st.plotly_chart(
    fig_tail,
    use_container_width=True
)


# ============================================================
# DRAWDOWN COMPARISON
# ============================================================

st.subheader(
    "📉 Drawdown Comparison"
)


drawdown_comparison_data = (
    simulation_drawdown_comparison.copy()
)


display_drawdown = (
    drawdown_comparison_data.copy()
)


for column in [
    "mean_max_drawdown",
    "median_max_drawdown",
    "probability_dd_10",
    "probability_dd_20",
    "probability_dd_30"
]:

    if column in display_drawdown.columns:

        display_drawdown[
            column
        ] = display_drawdown[
            column
        ].map(
            lambda x: f"{x:.2%}"
        )


st.dataframe(
    display_drawdown,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# DRAWdown SEVERITY
# ============================================================

fig_dd = go.Figure()


fig_dd.add_trace(

    go.Bar(

        x=drawdown_comparison_data[
            "model"
        ],

        y=drawdown_comparison_data[
            "mean_max_drawdown"
        ],

        name="Mean Maximum Drawdown"

    )

)


fig_dd.add_trace(

    go.Bar(

        x=drawdown_comparison_data[
            "model"
        ],

        y=drawdown_comparison_data[
            "median_max_drawdown"
        ],

        name="Median Maximum Drawdown"

    )

)


fig_dd.update_layout(

    title=
        "Mean vs Median Maximum Drawdown",

    xaxis_title="Simulation Model",

    yaxis_title="Drawdown",

    yaxis_tickformat=".0%",

    barmode="group",

    height=450

)


st.plotly_chart(
    fig_dd,
    use_container_width=True
)


# ============================================================
# LARGE DRAWDOWN PROBABILITY
# ============================================================

fig_dd_probability = go.Figure()


fig_dd_probability.add_trace(

    go.Bar(

        x=drawdown_comparison_data[
            "model"
        ],

        y=drawdown_comparison_data[
            "probability_dd_10"
        ],

        name="DD > 10%"

    )

)


fig_dd_probability.add_trace(

    go.Bar(

        x=drawdown_comparison_data[
            "model"
        ],

        y=drawdown_comparison_data[
            "probability_dd_20"
        ],

        name="DD > 20%"

    )

)


fig_dd_probability.add_trace(

    go.Bar(

        x=drawdown_comparison_data[
            "model"
        ],

        y=drawdown_comparison_data[
            "probability_dd_30"
        ],

        name="DD > 30%"

    )

)


fig_dd_probability.update_layout(

    title=
        "Probability of Large Drawdowns",

    xaxis_title="Simulation Model",

    yaxis_title="Probability",

    yaxis_tickformat=".0%",

    barmode="group",

    height=500

)


st.plotly_chart(
    fig_dd_probability,
    use_container_width=True
)


# ============================================================
# MODEL INTERPRETATION
# ============================================================

st.subheader(
    "🧠 Model Interpretation"
)


block_bootstrap_row = (
    risk_comparison[
        risk_comparison["model"]
        == "Block Bootstrap"
    ]
)


gaussian_row = (
    risk_comparison[
        risk_comparison["model"]
        == "Gaussian Monte Carlo"
    ]
)


if not block_bootstrap_row.empty:

    block_cvar99 = float(
        block_bootstrap_row[
            "cvar_99"
        ].iloc[0]
    )

    gaussian_cvar99 = float(
        gaussian_row[
            "cvar_99"
        ].iloc[0]
    )

    if block_cvar99 > gaussian_cvar99:

        st.info(

            f"""
            **Block Bootstrap produces a higher 99% CVaR
            than Gaussian Monte Carlo.**

            Block Bootstrap CVaR 99%:
            **{block_cvar99:.2%}**

            Gaussian Monte Carlo CVaR 99%:
            **{gaussian_cvar99:.2%}**

            This suggests that preserving historical
            multi-day return dependence can reveal more
            severe extreme-tail losses than an independent
            Gaussian model.
            """

        )


st.markdown(
    """
    **Methodology**

    - **Gaussian Monte Carlo:** assumes returns follow a
      normal distribution and are independently sampled.
    - **Historical Bootstrap:** resamples individual
      historical daily returns with replacement.
    - **Block Bootstrap:** resamples consecutive blocks of
      historical returns, preserving short-term temporal
      dependence and volatility clustering.
    """
)


# ============================================================
# PORTFOLIO RISK ATTRIBUTION
# ============================================================

st.header(
    "🧮 Portfolio Risk Attribution"
)

st.markdown(
    """
    Risk contribution decomposes total portfolio volatility
    into the amount of risk attributable to each individual
    asset.
    """
)


# ============================================================
# PORTFOLIO VOLATILITY
# ============================================================

portfolio_volatility = (
    risk_contribution[
        "component_contribution"
    ].sum()
)

st.metric(
    "Portfolio Volatility",
    f"{portfolio_volatility:.2%}"
)


# ============================================================
# RISK CONTRIBUTION TABLE
# ============================================================

st.subheader(
    "📊 Risk Contribution by Asset"
)

display_risk = risk_contribution.copy()

display_risk = display_risk.sort_values(
    "risk_contribution",
    ascending=False
)


display_risk["weight"] = (
    display_risk["weight"]
    .map(lambda x: f"{x:.2%}")
)

display_risk["marginal_contribution"] = (
    display_risk["marginal_contribution"]
    .map(lambda x: f"{x:.4f}")
)

display_risk["component_contribution"] = (
    display_risk["component_contribution"]
    .map(lambda x: f"{x:.4f}")
)

display_risk["risk_contribution"] = (
    display_risk["risk_contribution"]
    .map(lambda x: f"{x:.2%}")
)


st.dataframe(
    display_risk,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# RISK CONTRIBUTION CHART
# ============================================================

st.subheader(
    "📈 Percentage Contribution to Portfolio Risk"
)

risk_chart_data = (
    risk_contribution
    .sort_values(
        "risk_contribution",
        ascending=True
    )
)


fig_risk_contribution = go.Figure()


fig_risk_contribution.add_trace(

    go.Bar(

        x=risk_chart_data[
            "risk_contribution"
        ],

        y=risk_chart_data[
            "asset"
        ],

        orientation="h",

        text=[
            f"{value:.1%}"
            for value
            in risk_chart_data[
                "risk_contribution"
            ]
        ],

        textposition="outside",

        name="Risk Contribution"

    )

)


fig_risk_contribution.update_layout(

    title=
        "Each Asset's Contribution to Total Portfolio Risk",

    xaxis_title=
        "Risk Contribution",

    yaxis_title=
        "Asset",

    xaxis_tickformat=".0%",

    height=600

)


st.plotly_chart(
    fig_risk_contribution,
    use_container_width=True
)


# ============================================================
# RISK CONCENTRATION
# ============================================================

st.subheader(
    "⚠️ Risk Concentration"
)


top_risk_assets = (
    risk_contribution
    .sort_values(
        "risk_contribution",
        ascending=False
    )
    .head(5)
)


top_5_risk = (
    top_risk_assets[
        "risk_contribution"
    ].sum()
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Highest Risk Contributor",
        top_risk_assets.iloc[0]["asset"]
    )


with col2:

    st.metric(
        "Top Asset Contribution",
        f"{top_risk_assets.iloc[0]['risk_contribution']:.2%}"
    )


with col3:

    st.metric(
        "Top 5 Risk Contribution",
        f"{top_5_risk:.2%}"
    )


# ============================================================
# RISK INTERPRETATION
# ============================================================

st.subheader(
    "🧠 Risk Attribution Interpretation"
)


highest_risk_asset = (
    top_risk_assets.iloc[0]["asset"]
)

highest_risk_contribution = (
    top_risk_assets.iloc[0][
        "risk_contribution"
    ]
)


lowest_risk_asset = (
    risk_contribution
    .sort_values(
        "risk_contribution"
    )
    .iloc[0]["asset"]
)

lowest_risk_contribution = (
    risk_contribution
    .sort_values(
        "risk_contribution"
    )
    .iloc[0]["risk_contribution"]
)


st.info(
    f"""
    **{highest_risk_asset}** is the largest contributor to
    portfolio risk, accounting for approximately
    **{highest_risk_contribution:.2%}** of total portfolio
    volatility.

    In contrast, **{lowest_risk_asset}** has a risk contribution
    of **{lowest_risk_contribution:.2%}**.

    This demonstrates that equal portfolio weights do not imply
    equal risk contributions. Assets with higher volatility
    and stronger covariance with the rest of the portfolio can
    contribute disproportionately to total portfolio risk.
    """
)

# ============================================================
# PORTFOLIO STRATEGY COMPARISON
# ============================================================

st.header(
    "📊 Portfolio Strategy Comparison"
)

st.markdown(
    """
    Different portfolio construction methods produce different
    risk-return profiles. This section compares equal weighting,
    inverse-volatility weighting, minimum-variance optimization,
    and maximum-Sharpe optimization.
    """
)


# ============================================================
# STRATEGY COMPARISON TABLE
# ============================================================

st.subheader(
    "📈 Risk-Return Comparison"
)

strategy_display = (
    portfolio_strategy_comparison
    .copy()
)


strategy_display["Expected Return"] = (
    strategy_display["Expected Return"]
    .map(lambda x: f"{x:.2%}")
)

strategy_display["Volatility"] = (
    strategy_display["Volatility"]
    .map(lambda x: f"{x:.2%}")
)

strategy_display["Sharpe"] = (
    strategy_display["Sharpe"]
    .map(lambda x: f"{x:.2f}")
)


st.dataframe(
    strategy_display,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# STRATEGY METRICS
# ============================================================

best_sharpe_row = (
    portfolio_strategy_comparison
    .loc[
        portfolio_strategy_comparison[
            "Sharpe"
        ].idxmax()
    ]
)

lowest_volatility_row = (
    portfolio_strategy_comparison
    .loc[
        portfolio_strategy_comparison[
            "Volatility"
        ].idxmin()
    ]
)

highest_return_row = (
    portfolio_strategy_comparison
    .loc[
        portfolio_strategy_comparison[
            "Expected Return"
        ].idxmax()
    ]
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Highest Expected Return",
        highest_return_row["Portfolio"]
    )

    st.caption(
        f"{highest_return_row['Expected Return']:.2%}"
    )


with col2:

    st.metric(
        "Lowest Volatility",
        lowest_volatility_row["Portfolio"]
    )

    st.caption(
        f"{lowest_volatility_row['Volatility']:.2%}"
    )


with col3:

    st.metric(
        "Highest Sharpe Ratio",
        best_sharpe_row["Portfolio"]
    )

    st.caption(
        f"{best_sharpe_row['Sharpe']:.2f}"
    )


# ============================================================
# RETURN VS VOLATILITY
# ============================================================

st.subheader(
    "⚖️ Return vs Volatility"
)


fig_strategy = go.Figure()


fig_strategy.add_trace(

    go.Scatter(

        x=portfolio_strategy_comparison[
            "Volatility"
        ],

        y=portfolio_strategy_comparison[
            "Expected Return"
        ],

        mode="markers+text",

        text=portfolio_strategy_comparison[
            "Portfolio"
        ],

        textposition="top center",

        marker=dict(
            size=14
        ),

        name="Portfolio Strategies"

    )

)


fig_strategy.update_layout(

    title=
        "Portfolio Strategy Risk-Return Profile",

    xaxis_title=
        "Annualized Volatility",

    yaxis_title=
        "Expected Annual Return",

    xaxis_tickformat=".0%",

    yaxis_tickformat=".0%",

    height=500

)


st.plotly_chart(
    fig_strategy,
    use_container_width=True
)


# ============================================================
# SHARPE RATIO COMPARISON
# ============================================================

st.subheader(
    "📊 Sharpe Ratio Comparison"
)


sharpe_chart_data = (
    portfolio_strategy_comparison
    .sort_values(
        "Sharpe",
        ascending=True
    )
)


fig_sharpe = go.Figure()


fig_sharpe.add_trace(

    go.Bar(

        x=sharpe_chart_data[
            "Sharpe"
        ],

        y=sharpe_chart_data[
            "Portfolio"
        ],

        orientation="h",

        text=[
            f"{value:.2f}"
            for value
            in sharpe_chart_data[
                "Sharpe"
            ]
        ],

        textposition="outside",

        name="Sharpe Ratio"

    )

)


fig_sharpe.update_layout(

    title=
        "Risk-Adjusted Performance",

    xaxis_title=
        "Sharpe Ratio",

    yaxis_title=
        "Portfolio Strategy",

    height=400

)


st.plotly_chart(
    fig_sharpe,
    use_container_width=True
)


# ============================================================
# STRATEGY WEIGHTS
# ============================================================

st.subheader(
    "⚖️ Portfolio Weights by Strategy"
)


selected_strategy = st.selectbox(

    "Select portfolio strategy",

    portfolio_strategy_weights[
        "Portfolio"
    ].unique()

)


selected_weights = (
    portfolio_strategy_weights[
        portfolio_strategy_weights[
            "Portfolio"
        ] == selected_strategy
    ]
    .sort_values(
        "Weight",
        ascending=False
    )
)


fig_weights = go.Figure()


fig_weights.add_trace(

    go.Bar(

        x=selected_weights[
            "Asset"
        ],

        y=selected_weights[
            "Weight"
        ],

        text=[
            f"{value:.1%}"
            for value
            in selected_weights[
                "Weight"
            ]
        ],

        textposition="outside",

        name=selected_strategy

    )

)


fig_weights.update_layout(

    title=
        f"{selected_strategy} Portfolio Weights",

    xaxis_title=
        "Asset",

    yaxis_title=
        "Portfolio Weight",

    yaxis_tickformat=".0%",

    height=500

)


st.plotly_chart(
    fig_weights,
    use_container_width=True
)


# ============================================================
# STRATEGY INTERPRETATION
# ============================================================

st.subheader(
    "🧠 Strategy Interpretation"
)


st.info(

    f"""
    **Maximum Sharpe** provides the strongest historical
    risk-adjusted performance with a Sharpe ratio of
    **{best_sharpe_row['Sharpe']:.2f}**.

    **Minimum Variance** produces the lowest portfolio volatility
    at **{lowest_volatility_row['Volatility']:.2%}**, but its
    expected return is substantially lower.

    **Equal Weight** provides a simple diversified benchmark
    without requiring optimization.

    This comparison demonstrates the fundamental portfolio
    optimization trade-off between **return, volatility,
    diversification, and risk-adjusted performance**.
    """

)

# ============================================================
# EFFICIENT FRONTIER
# ============================================================

st.header(
    "📈 Efficient Frontier"
)

st.markdown(
    """
    The efficient frontier represents portfolios that provide
    the highest expected return for each level of portfolio risk.
    It illustrates the fundamental risk-return trade-off in
    portfolio optimization.
    """
)


# ============================================================
# FRONTIER CHART
# ============================================================

fig_frontier = go.Figure()


# Efficient frontier curve
fig_frontier.add_trace(

    go.Scatter(

        x=efficient_frontier[
            "volatility"
        ],

        y=efficient_frontier[
            "return"
        ],

        mode="lines",

        name="Efficient Frontier",

        line=dict(
            width=3
        )

    )

)


# ============================================================
# OVERLAY OPTIMIZED PORTFOLIOS
# ============================================================

strategy_colors = {
    "Equal Weight": "blue",
    "Inverse Volatility": "green",
    "Minimum Variance": "red",
    "Maximum Sharpe": "orange"
}


for _, row in portfolio_strategy_comparison.iterrows():

    portfolio_name = row["Portfolio"]

    fig_frontier.add_trace(

        go.Scatter(

            x=[row["Volatility"]],

            y=[row["Expected Return"]],

            mode="markers+text",

            name=portfolio_name,

            text=[portfolio_name],

            textposition="top center",

            marker=dict(
                size=13,
                color=strategy_colors.get(
                    portfolio_name,
                    "black"
                )
            )

        )

    )


# ============================================================
# MAXIMUM SHARPE POINT
# ============================================================

max_sharpe_row = (
    portfolio_strategy_comparison.loc[
        portfolio_strategy_comparison[
            "Sharpe"
        ].idxmax()
    ]
)


fig_frontier.add_trace(

    go.Scatter(

        x=[
            max_sharpe_row[
                "Volatility"
            ]
        ],

        y=[
            max_sharpe_row[
                "Expected Return"
            ]
        ],

        mode="markers",

        name="Maximum Sharpe",

        marker=dict(
            size=20,
            symbol="star"
        )

    )

)


# ============================================================
# CHART LAYOUT
# ============================================================

fig_frontier.update_layout(

    title=
        "Portfolio Efficient Frontier",

    xaxis_title=
        "Annualized Volatility",

    yaxis_title=
        "Expected Annual Return",

    xaxis_tickformat=".0%",

    yaxis_tickformat=".0%",

    height=600,

    hovermode="closest"

)


st.plotly_chart(
    fig_frontier,
    use_container_width=True
)


# ============================================================
# FRONTIER STATISTICS
# ============================================================

st.subheader(
    "📊 Frontier Statistics"
)


frontier_min_volatility = (
    efficient_frontier[
        "volatility"
    ].min()
)

frontier_max_return = (
    efficient_frontier[
        "return"
    ].max()
)

frontier_max_sharpe = (
    efficient_frontier[
        "sharpe"
    ].max()
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Minimum Frontier Volatility",
        f"{frontier_min_volatility:.2%}"
    )


with col2:

    st.metric(
        "Maximum Frontier Return",
        f"{frontier_max_return:.2%}"
    )


with col3:

    st.metric(
        "Maximum Frontier Sharpe",
        f"{frontier_max_sharpe:.2f}"
    )


# ============================================================
# FRONTIER INTERPRETATION
# ============================================================

st.subheader(
    "🧠 Efficient Frontier Interpretation"
)


st.info(

    f"""
    The efficient frontier demonstrates how expected return
    increases as investors accept additional portfolio risk.

    The optimized **Maximum Sharpe** portfolio achieves a
    historical expected return of
    **{max_sharpe_row['Expected Return']:.2%}**
    with volatility of
    **{max_sharpe_row['Volatility']:.2%}**.

    Its Sharpe ratio of
    **{max_sharpe_row['Sharpe']:.2f}**
    represents the strongest risk-adjusted performance among
    the tested portfolio strategies.

    Portfolios below the efficient frontier are inefficient
    because another portfolio can provide a higher expected
    return for the same level of risk.
    """

)


# ============================================================
# HISTORICAL PERFORMANCE
# ============================================================

st.divider()

st.header(
    "📈 Historical Portfolio Performance"
)


# ============================================================
# WEALTH
# ============================================================

fig_wealth = go.Figure()


fig_wealth.add_trace(

    go.Scatter(

        x=wealth["Date"],

        y=wealth[
            "wealth_index"
        ],

        mode="lines",

        name="Portfolio Wealth"
    )
)


fig_wealth.update_layout(

    xaxis_title="Date",

    yaxis_title=
        "Portfolio Wealth",

    hovermode="x unified",

    height=450
)


st.plotly_chart(
    fig_wealth,
    use_container_width=True
)


# ============================================================
# DRAWDOWN
# ============================================================

fig_drawdown = go.Figure()


fig_drawdown.add_trace(

    go.Scatter(

        x=drawdown["Date"],

        y=drawdown[
            "drawdown"
        ],

        mode="lines",

        name="Drawdown",

        fill="tozeroy"
    )
)


fig_drawdown.update_layout(

    xaxis_title="Date",

    yaxis_title="Drawdown",

    yaxis_tickformat=".0%",

    hovermode="x unified",

    height=400
)


st.plotly_chart(
    fig_drawdown,
    use_container_width=True
)



# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Quantitative Portfolio Risk & Stress Testing Engine"
)