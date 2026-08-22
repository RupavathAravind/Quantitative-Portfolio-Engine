import pandas as pd
import numpy as np
import os


TRADING_DAYS = 252


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    returns = pd.read_csv(
        "data/processed/daily_returns.csv",
        index_col=0,
        parse_dates=True
    )

    covariance = pd.read_csv(
        "data/processed/annualized_covariance_matrix.csv",
        index_col=0
    )

    return returns, covariance


# ============================================================
# EQUAL WEIGHTS
# ============================================================

def create_equal_weights(
    number_of_assets
):

    return (
        np.ones(number_of_assets)
        / number_of_assets
    )


# ============================================================
# RISK CONTRIBUTION
# ============================================================

def calculate_risk_contribution(
    weights,
    covariance_matrix,
    assets
):

    # Portfolio variance
    portfolio_variance = (
        weights.T
        @ covariance_matrix
        @ weights
    )

    # Portfolio volatility
    portfolio_volatility = np.sqrt(
        portfolio_variance
    )

    # Marginal contribution to risk
    marginal_contribution = (
        covariance_matrix @ weights
    ) / portfolio_volatility

    # Component contribution
    component_contribution = (
        weights
        * marginal_contribution
    )

    # Percentage contribution
    percentage_contribution = (
        component_contribution
        / portfolio_volatility
    )

    results = pd.DataFrame(
        {
            "asset": assets,

            "weight":
                weights,

            "marginal_contribution":
                marginal_contribution,

            "component_contribution":
                component_contribution,

            "risk_contribution":
                percentage_contribution
        }
    )

    results = results.sort_values(
        "risk_contribution",
        ascending=False
    )

    return (
        portfolio_volatility,
        results
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    returns, covariance = load_data()

    assets = list(
        returns.columns
    )

    covariance_matrix = (
        covariance.loc[
            assets,
            assets
        ].values
    )

    weights = create_equal_weights(
        len(assets)
    )

    (
        portfolio_volatility,
        risk_results
    ) = calculate_risk_contribution(
        weights,
        covariance_matrix,
        assets
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== PORTFOLIO RISK CONTRIBUTION ====="
    )

    print(
        f"\nPortfolio Volatility: "
        f"{portfolio_volatility:.4f}"
    )

    print(
        "\nRisk Contribution by Asset:"
    )

    print(
        risk_results.round(4).to_string(
            index=False
        )
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    total_risk_contribution = (
        risk_results[
            "risk_contribution"
        ].sum()
    )

    print(
        "\nTotal Risk Contribution:"
    )

    print(
        f"{total_risk_contribution:.4f}"
    )

    print(
        "\nTotal Risk Contribution (%):"
    )

    print(
        f"{total_risk_contribution * 100:.2f}%"
    )


    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    risk_results.to_csv(
        "data/processed/"
        "risk_contribution.csv",
        index=False
    )

    print(
        "\nRisk contribution saved to:"
    )

    print(
        "data/processed/"
        "risk_contribution.csv"
    )