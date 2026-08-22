import pandas as pd
import numpy as np
import os


# ============================================================
# CONFIGURATION
# ============================================================

PROCESSED_DIR = "data/processed"


# ============================================================
# LOAD CSV
# ============================================================

def load_csv(filename):

    file_path = os.path.join(
        PROCESSED_DIR,
        filename
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    data = pd.read_csv(file_path)

    if data.empty:

        raise ValueError(
            f"{file_path} is empty."
        )

    return data


# ============================================================
# FIND COLUMN
# ============================================================

def find_column(
    data,
    possible_names,
    description
):

    # Exact match first

    for name in possible_names:

        if name in data.columns:

            return name


    # Normalized match

    normalized_columns = {

        column.lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", ""):
        column

        for column in data.columns
    }


    for name in possible_names:

        normalized_name = (
            name.lower()
            .replace("_", "")
            .replace("-", "")
            .replace(" ", "")
        )

        if normalized_name in normalized_columns:

            return normalized_columns[
                normalized_name
            ]


    raise KeyError(
        f"Could not find {description}.\n"
        f"Available columns: "
        f"{list(data.columns)}"
    )


# ============================================================
# GET VALUE
# ============================================================

def get_value(
    data,
    possible_names,
    description
):

    column = find_column(
        data,
        possible_names,
        description
    )

    return data.iloc[0][column]


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n===== UNIFIED PORTFOLIO RISK SUMMARY ====="
    )


    # ========================================================
    # LOAD FILES
    # ========================================================

    portfolio_stats = load_csv(
        "downside_risk_metrics.csv"
    )

    market_exposure = load_csv(
        "market_exposure_metrics.csv"
    )

    distribution = load_csv(
        "distribution_statistics.csv"
    )

    risk_contribution = load_csv(
        "risk_contribution.csv"
    )

    historical_stress = load_csv(
        "historical_stress_results.csv"
    )

    hypothetical_stress = load_csv(
        "hypothetical_stress_results.csv"
    )

    monte_carlo = load_csv(
        "monte_carlo_metrics.csv"
    )

    monte_carlo_drawdown = load_csv(
        "monte_carlo_drawdown_summary.csv"
    )

    bootstrap = load_csv(
        "bootstrap_monte_carlo_summary.csv"
    )

    block_bootstrap = load_csv(
        "block_bootstrap_summary.csv"
    )

    simulation_comparison = load_csv(
        "simulation_risk_comparison.csv"
    )

    regime_stats = load_csv(
        "volatility_regime_statistics.csv"
    )

    stress_asset = load_csv(
        "stress_asset_analysis.csv"
    )

    rolling_data = load_csv(
        "volatility_regimes.csv"
    )


    # ========================================================
    # PORTFOLIO PERFORMANCE
    # ========================================================

    portfolio_return = get_value(
        portfolio_stats,
        [
            "annualized_return"
        ],
        "annualized return"
    )

    portfolio_volatility = get_value(
        portfolio_stats,
        [
            "annualized_volatility"
        ],
        "annualized volatility"
    )

    sharpe_ratio = get_value(
        portfolio_stats,
        [
            "sharpe_ratio"
        ],
        "Sharpe ratio"
    )

    sortino_ratio = get_value(
        portfolio_stats,
        [
            "sortino_ratio"
        ],
        "Sortino ratio"
    )

    calmar_ratio = get_value(
        portfolio_stats,
        [
            "calmar_ratio"
        ],
        "Calmar ratio"
    )

    maximum_drawdown = get_value(
        portfolio_stats,
        [
            "maximum_drawdown"
        ],
        "maximum drawdown"
    )

    downside_deviation = get_value(
        portfolio_stats,
        [
            "downside_deviation"
        ],
        "downside deviation"
    )


    # ========================================================
    # MARKET EXPOSURE
    # ========================================================

    beta = get_value(
        market_exposure,
        [
            "beta"
        ],
        "beta"
    )

    alpha = get_value(
        market_exposure,
        [
            "alpha"
        ],
        "alpha"
    )

    market_correlation = get_value(
        market_exposure,
        [
            "market_correlation",
            "correlation"
        ],
        "market correlation"
    )

    r_squared = get_value(
        market_exposure,
        [
            "r_squared",
            "r2"
        ],
        "R-squared"
    )


    # ========================================================
    # DISTRIBUTION
    # ========================================================

    skewness = get_value(
        distribution,
        [
            "skewness"
        ],
        "skewness"
    )

    kurtosis = get_value(
        distribution,
        [
            "excess_kurtosis",
            "kurtosis"
        ],
        "excess kurtosis"
    )

    jarque_bera_pvalue = get_value(
        distribution,
        [
            "jarque_bera_p_value",
            "jarque_bera_pvalue",
            "jarque_bera_pvalue",
            "jb_p_value",
            "p_value"
        ],
        "Jarque-Bera p-value"
    )


    # ========================================================
    # HISTORICAL / PARAMETRIC VaR
    # ========================================================

    risk_engine = load_csv(
        "var_cvar_comparison.csv"
    )


    historical_95 = (
        risk_engine[
            np.isclose(
                risk_engine[
                    "confidence_level"
                ],
                0.95
            )
        ]
        .iloc[0]
    )


    historical_99 = (
        risk_engine[
            np.isclose(
                risk_engine[
                    "confidence_level"
                ],
                0.99
            )
        ]
        .iloc[0]
    )


    historical_var_95 = (
        historical_95[
            "historical_var"
        ]
    )

    historical_cvar_95 = (
        historical_95[
            "historical_cvar"
        ]
    )

    historical_var_99 = (
        historical_99[
            "historical_var"
        ]
    )

    historical_cvar_99 = (
        historical_99[
            "historical_cvar"
        ]
    )


    parametric_var_95 = (
        historical_95[
            "parametric_var"
        ]
    )

    parametric_cvar_95 = (
        historical_95[
            "parametric_cvar"
        ]
    )

    parametric_var_99 = (
        historical_99[
            "parametric_var"
        ]
    )

    parametric_cvar_99 = (
        historical_99[
            "parametric_cvar"
        ]
    )


    # ========================================================
    # GAUSSIAN MONTE CARLO
    # ========================================================

    mc = monte_carlo.iloc[0]


    monte_carlo_var_95 = get_value(
        monte_carlo,
        [
            "monte_carlo_var_95"
        ],
        "Monte Carlo VaR 95%"
    )

    monte_carlo_cvar_95 = get_value(
        monte_carlo,
        [
            "monte_carlo_cvar_95"
        ],
        "Monte Carlo CVaR 95%"
    )

    monte_carlo_var_99 = get_value(
        monte_carlo,
        [
            "monte_carlo_var_99"
        ],
        "Monte Carlo VaR 99%"
    )

    monte_carlo_cvar_99 = get_value(
        monte_carlo,
        [
            "monte_carlo_cvar_99"
        ],
        "Monte Carlo CVaR 99%"
    )

    monte_carlo_loss_probability = get_value(
        monte_carlo,
        [
            "probability_of_loss",
            "probability_loss",
            "loss_probability"
        ],
        "Monte Carlo loss probability"
    )


    # ========================================================
    # MONTE CARLO DRAWDOWN
    # ========================================================

    mc_dd = monte_carlo_drawdown.iloc[0]


    mc_probability_dd_10 = get_value(
        monte_carlo_drawdown,
        [
            "probability_drawdown_gt_10pct",
            "probability_drawdown_10"
        ],
        "Monte Carlo 10% drawdown probability"
    )

    mc_probability_dd_20 = get_value(
        monte_carlo_drawdown,
        [
            "probability_drawdown_gt_20pct",
            "probability_drawdown_20"
        ],
        "Monte Carlo 20% drawdown probability"
    )

    mc_probability_dd_30 = get_value(
        monte_carlo_drawdown,
        [
            "probability_drawdown_gt_30pct",
            "probability_drawdown_30"
        ],
        "Monte Carlo 30% drawdown probability"
    )


    # ========================================================
    # BOOTSTRAP
    # ========================================================

    bootstrap_var_95 = get_value(
        bootstrap,
        [
            "var_95"
        ],
        "Bootstrap VaR 95%"
    )

    bootstrap_cvar_95 = get_value(
        bootstrap,
        [
            "cvar_95"
        ],
        "Bootstrap CVaR 95%"
    )

    bootstrap_var_99 = get_value(
        bootstrap,
        [
            "var_99"
        ],
        "Bootstrap VaR 99%"
    )

    bootstrap_cvar_99 = get_value(
        bootstrap,
        [
            "cvar_99"
        ],
        "Bootstrap CVaR 99%"
    )


    # ========================================================
    # BLOCK BOOTSTRAP
    # ========================================================

    block_var_95 = get_value(
        block_bootstrap,
        [
            "var_95"
        ],
        "Block Bootstrap VaR 95%"
    )

    block_cvar_95 = get_value(
        block_bootstrap,
        [
            "cvar_95"
        ],
        "Block Bootstrap CVaR 95%"
    )

    block_var_99 = get_value(
        block_bootstrap,
        [
            "var_99"
        ],
        "Block Bootstrap VaR 99%"
    )

    block_cvar_99 = get_value(
        block_bootstrap,
        [
            "cvar_99"
        ],
        "Block Bootstrap CVaR 99%"
    )


    # ========================================================
    # WORST HISTORICAL STRESS
    # ========================================================

    worst_historical = (
        historical_stress
        .sort_values(
            "portfolio_return"
        )
        .iloc[0]
    )


    worst_historical_scenario = (
        worst_historical[
            "scenario"
        ]
    )

    worst_historical_return = (
        worst_historical[
            "portfolio_return"
        ]
    )


    # ========================================================
    # WORST HYPOTHETICAL STRESS
    # ========================================================

    worst_hypothetical = (
        hypothetical_stress
        .sort_values(
            "portfolio_return"
        )
        .iloc[0]
    )


    worst_hypothetical_scenario = (
        worst_hypothetical[
            "scenario"
        ]
    )

    worst_hypothetical_return = (
        worst_hypothetical[
            "portfolio_return"
        ]
    )


    # ========================================================
    # CURRENT VOLATILITY REGIME
    # ========================================================

    latest_regime = (
        rolling_data[
            "volatility_regime"
        ].iloc[-1]
    )

    latest_rolling_volatility = (
        rolling_data[
            "rolling_volatility"
        ].iloc[-1]
    )


    # ========================================================
    # REGIME STATISTICS
    # ========================================================

    high_regime = (
        regime_stats[
            regime_stats[
                "regime"
            ] == "High"
        ]
        .iloc[0]
    )


    low_regime = (
        regime_stats[
            regime_stats[
                "regime"
            ] == "Low"
        ]
        .iloc[0]
    )


    high_regime_volatility = (
        high_regime[
            "annualized_volatility"
        ]
    )

    high_regime_drawdown = (
        high_regime[
            "maximum_drawdown"
        ]
    )

    low_regime_volatility = (
        low_regime[
            "annualized_volatility"
        ]
    )


    # ========================================================
    # TOP RISK CONTRIBUTORS
    # ========================================================

    top_risk_contributors = (
        risk_contribution
        .sort_values(
            "risk_contribution",
            ascending=False
        )
        .head(5)
    )


    top_risk_assets = (
        ", ".join(
            top_risk_contributors[
                "asset"
            ].tolist()
        )
    )


    # ========================================================
    # COVID DEFENSIVE ASSETS
    # ========================================================

    covid = stress_asset[
        stress_asset[
            "scenario"
        ]
        == "COVID-19 Market Crash"
    ]


    covid_defensive = (
        covid
        .sort_values(
            "cumulative_return",
            ascending=False
        )
        .head(3)
    )


    covid_defensive_assets = (
        ", ".join(
            covid_defensive[
                "asset"
            ].tolist()
        )
    )


    # ========================================================
    # SIMULATION RISK RANGE
    # ========================================================

    simulation_var_95_min = (
        simulation_comparison[
            "var_95"
        ].min()
    )

    simulation_var_95_max = (
        simulation_comparison[
            "var_95"
        ].max()
    )

    simulation_cvar_95_min = (
        simulation_comparison[
            "cvar_95"
        ].min()
    )

    simulation_cvar_95_max = (
        simulation_comparison[
            "cvar_95"
        ].max()
    )


    # ========================================================
    # BUILD UNIFIED SUMMARY
    # ========================================================

    summary = pd.DataFrame(
        [
            {

                # ==========================================
                # PERFORMANCE
                # ==========================================

                "annualized_return":
                    portfolio_return,

                "annualized_volatility":
                    portfolio_volatility,

                "sharpe_ratio":
                    sharpe_ratio,

                "sortino_ratio":
                    sortino_ratio,

                "calmar_ratio":
                    calmar_ratio,

                "downside_deviation":
                    downside_deviation,

                "maximum_drawdown":
                    maximum_drawdown,


                # ==========================================
                # MARKET EXPOSURE
                # ==========================================

                "beta":
                    beta,

                "alpha":
                    alpha,

                "market_correlation":
                    market_correlation,

                "r_squared":
                    r_squared,


                # ==========================================
                # DISTRIBUTION
                # ==========================================

                "skewness":
                    skewness,

                "excess_kurtosis":
                    kurtosis,

                "jarque_bera_pvalue":
                    jarque_bera_pvalue,


                # ==========================================
                # HISTORICAL RISK
                # ==========================================

                "historical_var_95":
                    historical_var_95,

                "historical_cvar_95":
                    historical_cvar_95,

                "historical_var_99":
                    historical_var_99,

                "historical_cvar_99":
                    historical_cvar_99,


                # ==========================================
                # PARAMETRIC RISK
                # ==========================================

                "parametric_var_95":
                    parametric_var_95,

                "parametric_cvar_95":
                    parametric_cvar_95,

                "parametric_var_99":
                    parametric_var_99,

                "parametric_cvar_99":
                    parametric_cvar_99,


                # ==========================================
                # GAUSSIAN MONTE CARLO
                # ==========================================

                "monte_carlo_var_95":
                    monte_carlo_var_95,

                "monte_carlo_cvar_95":
                    monte_carlo_cvar_95,

                "monte_carlo_var_99":
                    monte_carlo_var_99,

                "monte_carlo_cvar_99":
                    monte_carlo_cvar_99,

                "monte_carlo_probability_loss":
                    monte_carlo_loss_probability,


                # ==========================================
                # MONTE CARLO DRAWDOWN
                # ==========================================

                "mc_probability_dd_10":
                    mc_probability_dd_10,

                "mc_probability_dd_20":
                    mc_probability_dd_20,

                "mc_probability_dd_30":
                    mc_probability_dd_30,


                # ==========================================
                # HISTORICAL BOOTSTRAP
                # ==========================================

                "bootstrap_var_95":
                    bootstrap_var_95,

                "bootstrap_cvar_95":
                    bootstrap_cvar_95,

                "bootstrap_var_99":
                    bootstrap_var_99,

                "bootstrap_cvar_99":
                    bootstrap_cvar_99,


                # ==========================================
                # BLOCK BOOTSTRAP
                # ==========================================

                "block_bootstrap_var_95":
                    block_var_95,

                "block_bootstrap_cvar_95":
                    block_cvar_95,

                "block_bootstrap_var_99":
                    block_var_99,

                "block_bootstrap_cvar_99":
                    block_cvar_99,


                # ==========================================
                # SIMULATION RANGE
                # ==========================================

                "simulation_var_95_min":
                    simulation_var_95_min,

                "simulation_var_95_max":
                    simulation_var_95_max,

                "simulation_cvar_95_min":
                    simulation_cvar_95_min,

                "simulation_cvar_95_max":
                    simulation_cvar_95_max,


                # ==========================================
                # STRESS TESTING
                # ==========================================

                "worst_historical_scenario":
                    worst_historical_scenario,

                "worst_historical_return":
                    worst_historical_return,

                "worst_hypothetical_scenario":
                    worst_hypothetical_scenario,

                "worst_hypothetical_return":
                    worst_hypothetical_return,


                # ==========================================
                # VOLATILITY REGIME
                # ==========================================

                "current_volatility_regime":
                    latest_regime,

                "current_rolling_volatility":
                    latest_rolling_volatility,

                "low_regime_volatility":
                    low_regime_volatility,

                "high_regime_volatility":
                    high_regime_volatility,

                "high_regime_drawdown":
                    high_regime_drawdown,


                # ==========================================
                # RISK CONTRIBUTORS
                # ==========================================

                "top_risk_contributors":
                    top_risk_assets,

                "covid_defensive_assets":
                    covid_defensive_assets
            }
        ]
    )


    # ========================================================
    # SAVE
    # ========================================================

    output_file = os.path.join(
        PROCESSED_DIR,
        "risk_summary.csv"
    )


    summary.to_csv(
        output_file,
        index=False
    )


    # ========================================================
    # PRINT
    # ========================================================

    print(
        "\n===== PORTFOLIO SUMMARY ====="
    )

    print(
        f"\nAnnualized Return: "
        f"{portfolio_return:.4f}"
    )

    print(
        f"Annualized Volatility: "
        f"{portfolio_volatility:.4f}"
    )

    print(
        f"Sharpe Ratio: "
        f"{sharpe_ratio:.4f}"
    )

    print(
        f"Sortino Ratio: "
        f"{sortino_ratio:.4f}"
    )

    print(
        f"Calmar Ratio: "
        f"{calmar_ratio:.4f}"
    )

    print(
        f"Maximum Drawdown: "
        f"{maximum_drawdown:.4f}"
    )


    print(
        "\n===== MARKET EXPOSURE ====="
    )

    print(
        f"Beta: "
        f"{beta:.4f}"
    )

    print(
        f"Alpha: "
        f"{alpha:.4f}"
    )

    print(
        f"R-Squared: "
        f"{r_squared:.4f}"
    )


    print(
        "\n===== DISTRIBUTION ====="
    )

    print(
        f"Skewness: "
        f"{skewness:.4f}"
    )

    print(
        f"Excess Kurtosis: "
        f"{kurtosis:.4f}"
    )

    print(
        f"Jarque-Bera P-Value: "
        f"{jarque_bera_pvalue:.6f}"
    )


    print(
        "\n===== TAIL RISK ====="
    )

    print(
        f"Historical VaR 95%: "
        f"{historical_var_95:.4f}"
    )

    print(
        f"Historical CVaR 95%: "
        f"{historical_cvar_95:.4f}"
    )

    print(
        f"Parametric VaR 95%: "
        f"{parametric_var_95:.4f}"
    )

    print(
        f"Parametric CVaR 95%: "
        f"{parametric_cvar_95:.4f}"
    )

    print(
        f"Monte Carlo VaR 95%: "
        f"{monte_carlo_var_95:.4f}"
    )

    print(
        f"Monte Carlo CVaR 95%: "
        f"{monte_carlo_cvar_95:.4f}"
    )


    print(
        "\n===== SIMULATION RANGE ====="
    )

    print(
        f"95% VaR Range: "
        f"{simulation_var_95_min:.4f}"
        f" - "
        f"{simulation_var_95_max:.4f}"
    )

    print(
        f"95% CVaR Range: "
        f"{simulation_cvar_95_min:.4f}"
        f" - "
        f"{simulation_cvar_95_max:.4f}"
    )


    print(
        "\n===== STRESS TESTING ====="
    )

    print(
        f"Worst Historical Scenario: "
        f"{worst_historical_scenario}"
    )

    print(
        f"Return: "
        f"{worst_historical_return:.4f}"
    )

    print(
        f"Worst Hypothetical Scenario: "
        f"{worst_hypothetical_scenario}"
    )

    print(
        f"Return: "
        f"{worst_hypothetical_return:.4f}"
    )


    print(
        "\n===== CURRENT VOLATILITY REGIME ====="
    )

    print(
        f"Regime: "
        f"{latest_regime}"
    )

    print(
        f"Rolling Volatility: "
        f"{latest_rolling_volatility:.4f}"
    )


    print(
        "\n===== TOP RISK CONTRIBUTORS ====="
    )

    print(
        top_risk_assets
    )


    print(
        "\n===== COVID DEFENSIVE ASSETS ====="
    )

    print(
        covid_defensive_assets
    )


    print(
        "\nUnified risk summary saved to:"
    )

    print(
        output_file
    )