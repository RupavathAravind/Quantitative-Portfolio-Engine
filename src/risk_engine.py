import os

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


# ============================================================
# LOAD RETURNS
# ============================================================

def load_returns():

    file_path = "data/processed/daily_returns.csv"

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"{file_path} not found."
        )

    returns = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return returns


# ============================================================
# PORTFOLIO WEIGHTS
# ============================================================

def create_equal_weights(number_of_assets):

    weights = (
        np.ones(number_of_assets)
        / number_of_assets
    )

    return weights


# ============================================================
# PORTFOLIO RETURNS
# ============================================================

def calculate_portfolio_returns(
    returns,
    weights
):

    portfolio_returns = returns.dot(
        weights
    )

    return portfolio_returns


# ============================================================
# ANNUALIZED VOLATILITY
# ============================================================

def calculate_annualized_volatility(
    portfolio_returns
):

    daily_volatility = (
        portfolio_returns.std()
    )

    annualized_volatility = (
        daily_volatility
        * np.sqrt(TRADING_DAYS)
    )

    return annualized_volatility


# ============================================================
# DRAWDOWN ANALYSIS
# ============================================================

def calculate_drawdown_metrics(
    portfolio_returns
):

    # Convert returns into cumulative wealth
    wealth_index = (
        1 + portfolio_returns
    ).cumprod()

    # Running maximum
    running_peak = (
        wealth_index.cummax()
    )

    # Drawdown from previous peak
    drawdown = (
        wealth_index - running_peak
    ) / running_peak

    # Maximum drawdown
    maximum_drawdown = (
        drawdown.min()
    )

    # Date of maximum drawdown
    maximum_drawdown_date = (
        drawdown.idxmin()
    )

    # Peak before maximum drawdown
    peak_date = (
        wealth_index.loc[
            :maximum_drawdown_date
        ].idxmax()
    )

    return (
        wealth_index,
        drawdown,
        maximum_drawdown,
        peak_date,
        maximum_drawdown_date
    )


# ============================================================
# HISTORICAL VaR
# ============================================================

def calculate_historical_var(
    portfolio_returns,
    confidence_level
):

    alpha = 1 - confidence_level

    var = -np.percentile(
        portfolio_returns,
        alpha * 100
    )

    return var


# ============================================================
# HISTORICAL CVaR
# ============================================================

def calculate_historical_cvar(
    portfolio_returns,
    confidence_level
):

    var = calculate_historical_var(
        portfolio_returns,
        confidence_level
    )

    losses = portfolio_returns[
        portfolio_returns <= -var
    ]

    cvar = -losses.mean()

    return cvar


# ============================================================
# PARAMETRIC VaR
# ============================================================

def calculate_parametric_var(
    portfolio_returns,
    confidence_level
):

    mean_return = (
        portfolio_returns.mean()
    )

    standard_deviation = (
        portfolio_returns.std()
    )

    alpha = 1 - confidence_level

    z_score = norm.ppf(alpha)

    var = -(
        mean_return
        + z_score * standard_deviation
    )

    return var


# ============================================================
# PARAMETRIC CVaR
# ============================================================

def calculate_parametric_cvar(
    portfolio_returns,
    confidence_level
):

    mean_return = (
        portfolio_returns.mean()
    )

    standard_deviation = (
        portfolio_returns.std()
    )

    alpha = 1 - confidence_level

    z_score = norm.ppf(alpha)

    pdf_value = norm.pdf(
        z_score
    )

    cvar = -(
        mean_return
        - standard_deviation
        * pdf_value
        / alpha
    )

    return cvar


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # LOAD DATA
    # ========================================================

    returns = load_returns()

    assets = list(
        returns.columns
    )


    # ========================================================
    # CREATE EQUAL-WEIGHT PORTFOLIO
    # ========================================================

    weights = create_equal_weights(
        len(assets)
    )


    # ========================================================
    # CALCULATE PORTFOLIO RETURNS
    # ========================================================

    portfolio_returns = (
        calculate_portfolio_returns(
            returns,
            weights
        )
    )


    # ========================================================
    # CALCULATE VOLATILITY
    # ========================================================

    annualized_volatility = (
        calculate_annualized_volatility(
            portfolio_returns
        )
    )


    # ========================================================
    # CALCULATE DRAWDOWN
    # ========================================================

    (
        wealth_index,
        drawdown,
        maximum_drawdown,
        peak_date,
        maximum_drawdown_date
    ) = calculate_drawdown_metrics(
        portfolio_returns
    )


    # ========================================================
    # PRINT DRAWDOWN RESULTS
    # ========================================================

    print(
        "\n===== DRAWDOWN ANALYSIS ====="
    )

    print(
        f"\nMaximum Drawdown: "
        f"{maximum_drawdown:.4f}"
    )

    print(
        f"Peak Date: "
        f"{peak_date.date()}"
    )

    print(
        f"Trough Date: "
        f"{maximum_drawdown_date.date()}"
    )

    print(
        f"Portfolio Value at Peak: "
        f"{wealth_index.loc[peak_date]:.4f}"
    )

    print(
        f"Portfolio Value at Trough: "
        f"{wealth_index.loc[maximum_drawdown_date]:.4f}"
    )


    # ========================================================
    # VaR / CVaR COMPARISON
    # ========================================================

    confidence_levels = [
        0.95,
        0.99
    ]

    print(
        "\n===== VaR / CVaR COMPARISON ====="
    )

    risk_results = []


    # ========================================================
    # CALCULATE VaR AND CVaR
    # ========================================================

    for confidence_level in confidence_levels:

        historical_var = (
            calculate_historical_var(
                portfolio_returns,
                confidence_level
            )
        )

        historical_cvar = (
            calculate_historical_cvar(
                portfolio_returns,
                confidence_level
            )
        )

        parametric_var = (
            calculate_parametric_var(
                portfolio_returns,
                confidence_level
            )
        )

        parametric_cvar = (
            calculate_parametric_cvar(
                portfolio_returns,
                confidence_level
            )
        )


        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print(
            f"\nConfidence Level: "
            f"{confidence_level:.0%}"
        )

        print(
            f"Historical VaR: "
            f"{historical_var:.4f}"
        )

        print(
            f"Historical CVaR: "
            f"{historical_cvar:.4f}"
        )

        print(
            f"Parametric VaR: "
            f"{parametric_var:.4f}"
        )

        print(
            f"Parametric CVaR: "
            f"{parametric_cvar:.4f}"
        )


        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        risk_results.append(
            {
                "confidence_level":
                    confidence_level,

                "historical_var":
                    historical_var,

                "historical_cvar":
                    historical_cvar,

                "parametric_var":
                    parametric_var,

                "parametric_cvar":
                    parametric_cvar
            }
        )


    # ========================================================
    # CREATE PROCESSED DATA DIRECTORY
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    # ========================================================
    # SAVE PORTFOLIO RETURN SERIES
    # ========================================================

    portfolio_returns.to_csv(
        "data/processed/"
        "equal_weight_portfolio_returns.csv",
        header=["portfolio_return"]
    )


    # ========================================================
    # SAVE DRAWDOWN SERIES
    # ========================================================

    drawdown.to_csv(
        "data/processed/"
        "portfolio_drawdown.csv",
        header=["drawdown"]
    )


    # ========================================================
    # SAVE WEALTH INDEX
    # ========================================================

    wealth_index.to_csv(
        "data/processed/"
        "portfolio_wealth_index.csv",
        header=["wealth_index"]
    )


    # ========================================================
    # SAVE VaR / CVaR RESULTS
    # ========================================================

    risk_results_df = pd.DataFrame(
        risk_results
    )

    risk_results_df.to_csv(
        "data/processed/"
        "var_cvar_comparison.csv",
        index=False
    )


    # ========================================================
    # PORTFOLIO SUMMARY
    # ========================================================

    print(
        "\n===== PORTFOLIO RISK ENGINE ====="
    )

    print(
        "\nPortfolio weights:"
    )

    for asset, weight in zip(
        assets,
        weights,
        strict=False
    ):

        print(
            f"{asset}: {weight:.4f}"
        )


    print(
        "\nPortfolio Return Series:"
    )

    print(
        portfolio_returns.head()
    )


    print(
        "\nNumber of observations:"
    )

    print(
        len(portfolio_returns)
    )


    print(
        "\nAnnualized Portfolio Volatility:"
    )

    print(
        f"{annualized_volatility:.4f}"
    )


    print(
        "\nRisk analysis saved successfully."
    )