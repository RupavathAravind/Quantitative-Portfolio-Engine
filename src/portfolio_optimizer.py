import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252

PROCESSED_DIR = "data/processed"

RETURNS_FILE = os.path.join(
    PROCESSED_DIR,
    "daily_returns.csv"
)

STATISTICS_FILE = os.path.join(
    PROCESSED_DIR,
    "asset_statistics.csv"
)

COVARIANCE_FILE = os.path.join(
    PROCESSED_DIR,
    "annualized_covariance_matrix.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    returns = pd.read_csv(
        RETURNS_FILE,
        index_col=0,
        parse_dates=True
    )

    statistics = pd.read_csv(
        STATISTICS_FILE,
        index_col=0
    )

    covariance = pd.read_csv(
        COVARIANCE_FILE,
        index_col=0
    )

    return (
        returns,
        statistics,
        covariance
    )


# ============================================================
# PORTFOLIO RETURN
# ============================================================

def portfolio_return(
    weights,
    expected_returns
):

    return np.dot(
        weights,
        expected_returns
    )


# ============================================================
# PORTFOLIO VOLATILITY
# ============================================================

def portfolio_volatility(
    weights,
    covariance_matrix
):

    variance = np.dot(
        weights.T,
        np.dot(
            covariance_matrix,
            weights
        )
    )

    return np.sqrt(
        variance
    )


# ============================================================
# SHARPE RATIO
# ============================================================

def portfolio_sharpe(
    weights,
    expected_returns,
    covariance_matrix
):

    expected_return = portfolio_return(
        weights,
        expected_returns
    )

    volatility = portfolio_volatility(
        weights,
        covariance_matrix
    )

    if volatility == 0:

        return 0

    return (
        expected_return
        / volatility
    )


# ============================================================
# EQUAL WEIGHT
# ============================================================

def equal_weight_portfolio(
    number_of_assets
):

    return (
        np.ones(number_of_assets)
        / number_of_assets
    )


# ============================================================
# INVERSE VOLATILITY
# ============================================================

def inverse_volatility_portfolio(
    volatilities
):

    inverse_volatility = (
        1 / volatilities
    )

    weights = (
        inverse_volatility
        / inverse_volatility.sum()
    )

    return weights


# ============================================================
# MINIMUM VARIANCE
# ============================================================

def minimum_variance_portfolio(
    expected_returns,
    covariance_matrix
):

    number_of_assets = (
        len(expected_returns)
    )

    initial_weights = (
        np.ones(number_of_assets)
        / number_of_assets
    )

    constraints = [

        {
            "type": "eq",
            "fun": lambda weights:
                np.sum(weights) - 1
        }

    ]

    bounds = [
        (0, 1)
        for _ in range(number_of_assets)
    ]

    result = minimize(

        lambda weights:
            portfolio_volatility(
                weights,
                covariance_matrix
            ),

        initial_weights,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints

    )

    if not result.success:

        raise RuntimeError(
            "Minimum variance optimization failed."
        )

    return result.x


# ============================================================
# MAXIMUM SHARPE
# ============================================================

def maximum_sharpe_portfolio(
    expected_returns,
    covariance_matrix
):

    number_of_assets = (
        len(expected_returns)
    )

    initial_weights = (
        np.ones(number_of_assets)
        / number_of_assets
    )

    constraints = [

        {
            "type": "eq",
            "fun": lambda weights:
                np.sum(weights) - 1
        }

    ]

    bounds = [
        (0, 1)
        for _ in range(number_of_assets)
    ]

    result = minimize(

        lambda weights:
            -portfolio_sharpe(
                weights,
                expected_returns,
                covariance_matrix
            ),

        initial_weights,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints

    )

    if not result.success:

        raise RuntimeError(
            "Maximum Sharpe optimization failed."
        )

    return result.x


# ============================================================
# CALCULATE PORTFOLIO METRICS
# ============================================================

def calculate_metrics(
    weights,
    expected_returns,
    covariance_matrix
):

    expected_return = (
        portfolio_return(
            weights,
            expected_returns
        )
    )

    volatility = (
        portfolio_volatility(
            weights,
            covariance_matrix
        )
    )

    sharpe = (
        expected_return
        / volatility
        if volatility != 0
        else 0
    )

    return (
        expected_return,
        volatility,
        sharpe
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    os.makedirs(
        PROCESSED_DIR,
        exist_ok=True
    )

    (
        returns,
        statistics,
        covariance
    ) = load_data()

    assets = list(
        returns.columns
    )

    expected_returns = (
        statistics[
            "annualized_return"
        ]
        .reindex(assets)
        .values
    )

    volatilities = (
        statistics[
            "annualized_volatility"
        ]
        .reindex(assets)
        .values
    )

    covariance_matrix = (
        covariance
        .reindex(
            index=assets,
            columns=assets
        )
        .values
    )

    # ========================================================
    # CREATE PORTFOLIOS
    # ========================================================

    equal_weights = (
        equal_weight_portfolio(
            len(assets)
        )
    )

    inverse_weights = (
        inverse_volatility_portfolio(
            volatilities
        )
    )

    minimum_variance_weights = (
        minimum_variance_portfolio(
            expected_returns,
            covariance_matrix
        )
    )

    maximum_sharpe_weights = (
        maximum_sharpe_portfolio(
            expected_returns,
            covariance_matrix
        )
    )

    portfolios = {

        "Equal Weight":
            equal_weights,

        "Inverse Volatility":
            inverse_weights,

        "Minimum Variance":
            minimum_variance_weights,

        "Maximum Sharpe":
            maximum_sharpe_weights

    }

    # ========================================================
    # PORTFOLIO COMPARISON
    # ========================================================

    comparison_results = []

    for name, weights in portfolios.items():

        (
            expected_return,
            volatility,
            sharpe
        ) = calculate_metrics(

            weights,

            expected_returns,

            covariance_matrix

        )

        comparison_results.append(

            {

                "Portfolio":
                    name,

                "Expected Return":
                    expected_return,

                "Volatility":
                    volatility,

                "Sharpe":
                    sharpe

            }

        )

    comparison_df = pd.DataFrame(
        comparison_results
    )

    # ========================================================
    # WEIGHTS TABLE
    # ========================================================

    weights_data = []

    for portfolio_name, weights in portfolios.items():

        for asset, weight in zip(
            assets,
            weights,
            strict=False
        ):

            weights_data.append(

                {

                    "Portfolio":
                        portfolio_name,

                    "Asset":
                        asset,

                    "Weight":
                        weight

                }

            )

    weights_df = pd.DataFrame(
        weights_data
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== PORTFOLIO STRATEGY COMPARISON ====="
    )

    print(
        comparison_df.to_string(
            index=False
        )
    )

    print(
        "\n===== PORTFOLIO WEIGHTS ====="
    )

    for portfolio_name, weights in portfolios.items():

        print(
            f"\n{portfolio_name}"
        )

        for asset, weight in zip(
            assets,
            weights,
            strict=False
        ):

            print(
                f"{asset}: {weight:.4f}"
            )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    comparison_df.to_csv(

        os.path.join(
            PROCESSED_DIR,
            "portfolio_strategy_comparison.csv"
        ),

        index=False

    )

    weights_df.to_csv(

        os.path.join(
            PROCESSED_DIR,
            "portfolio_strategy_weights.csv"
        ),

        index=False

    )

    print(
        "\nPortfolio strategy comparison saved to:"
    )

    print(
        "data/processed/"
        "portfolio_strategy_comparison.csv"
    )

    print(
        "\nPortfolio strategy weights saved to:"
    )

    print(
        "data/processed/"
        "portfolio_strategy_weights.csv"
    )