import pandas as pd
import numpy as np
import os


TRADING_DAYS = 252

MARKET_ASSET = "SPY"

RISK_FREE_RATE = 0.0


# ============================================================
# LOAD RETURNS
# ============================================================

def load_returns():

    file_path = (
        "data/processed/"
        "daily_returns.csv"
    )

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
# CREATE EQUAL WEIGHTS
# ============================================================

def create_equal_weights(
    number_of_assets
):

    return (
        np.ones(number_of_assets)
        / number_of_assets
    )


# ============================================================
# PORTFOLIO RETURNS
# ============================================================

def calculate_portfolio_returns(
    returns,
    weights
):

    return returns.dot(
        weights
    )


# ============================================================
# BETA
# ============================================================

def calculate_beta(
    portfolio_returns,
    market_returns
):

    covariance = np.cov(
        portfolio_returns,
        market_returns,
        ddof=1
    )[0, 1]

    market_variance = (
        market_returns.var()
    )

    beta = (
        covariance
        / market_variance
    )

    return beta


# ============================================================
# R-SQUARED
# ============================================================

def calculate_r_squared(
    portfolio_returns,
    market_returns,
    beta
):

    covariance = np.cov(
        portfolio_returns,
        market_returns,
        ddof=1
    )[0, 1]

    portfolio_std = (
        portfolio_returns.std()
    )

    market_std = (
        market_returns.std()
    )

    correlation = (
        covariance
        / (
            portfolio_std
            * market_std
        )
    )

    r_squared = (
        correlation ** 2
    )

    return r_squared


# ============================================================
# ANNUALIZED RETURN
# ============================================================

def calculate_annualized_return(
    returns
):

    cumulative_return = (
        (1 + returns).prod()
        - 1
    )

    years = (
        len(returns)
        / TRADING_DAYS
    )

    annualized_return = (
        (1 + cumulative_return)
        ** (1 / years)
        - 1
    )

    return annualized_return


# ============================================================
# JENSEN'S ALPHA
# ============================================================

def calculate_alpha(
    portfolio_returns,
    market_returns,
    beta
):

    portfolio_annual_return = (
        calculate_annualized_return(
            portfolio_returns
        )
    )

    market_annual_return = (
        calculate_annualized_return(
            market_returns
        )
    )

    alpha = (

        portfolio_annual_return

        - (

            RISK_FREE_RATE

            + beta
            * (
                market_annual_return
                - RISK_FREE_RATE
            )
        )
    )

    return alpha


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n===== MARKET EXPOSURE ANALYSIS ====="
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    returns = load_returns()


    # ========================================================
    # PORTFOLIO
    # ========================================================

    assets = list(
        returns.columns
    )

    weights = create_equal_weights(
        len(assets)
    )

    portfolio_returns = (
        calculate_portfolio_returns(
            returns,
            weights
        )
    )


    # ========================================================
    # MARKET
    # ========================================================

    if MARKET_ASSET not in returns.columns:

        raise ValueError(
            f"{MARKET_ASSET} not found "
            "in return data."
        )

    market_returns = (
        returns[
            MARKET_ASSET
        ]
    )


    # ========================================================
    # ALIGN DATA
    # ========================================================

    combined = pd.concat(
        [
            portfolio_returns,
            market_returns
        ],
        axis=1
    )

    combined.columns = [
        "portfolio",
        "market"
    ]

    combined = (
        combined
        .dropna()
    )


    portfolio_returns = (
        combined["portfolio"]
    )

    market_returns = (
        combined["market"]
    )


    # ========================================================
    # BETA
    # ========================================================

    beta = calculate_beta(
        portfolio_returns,
        market_returns
    )


    # ========================================================
    # R-SQUARED
    # ========================================================

    r_squared = calculate_r_squared(
        portfolio_returns,
        market_returns,
        beta
    )


    # ========================================================
    # ALPHA
    # ========================================================

    alpha = calculate_alpha(
        portfolio_returns,
        market_returns,
        beta
    )


    # ========================================================
    # MARKET RETURN
    # ========================================================

    market_annual_return = (
        calculate_annualized_return(
            market_returns
        )
    )


    # ========================================================
    # PORTFOLIO RETURN
    # ========================================================

    portfolio_annual_return = (
        calculate_annualized_return(
            portfolio_returns
        )
    )


    # ========================================================
    # CORRELATION
    # ========================================================

    correlation = (
        portfolio_returns
        .corr(
            market_returns
        )
    )


    # ========================================================
    # PRINT
    # ========================================================

    print(
        f"\nMarket Proxy: "
        f"{MARKET_ASSET}"
    )

    print(
        f"\nPortfolio Annualized Return: "
        f"{portfolio_annual_return:.4f}"
    )

    print(
        f"Market Annualized Return: "
        f"{market_annual_return:.4f}"
    )

    print(
        f"\nBeta: "
        f"{beta:.4f}"
    )

    print(
        f"Alpha: "
        f"{alpha:.4f}"
    )

    print(
        f"Correlation with Market: "
        f"{correlation:.4f}"
    )

    print(
        f"R-Squared: "
        f"{r_squared:.4f}"
    )


    # ========================================================
    # INTERPRETATION
    # ========================================================

    print(
        "\n===== EXPOSURE INTERPRETATION ====="
    )

    if beta > 1:

        print(
            "Portfolio is more sensitive "
            "to market movements."
        )

    elif beta < 1:

        print(
            "Portfolio is less sensitive "
            "to market movements."
        )

    else:

        print(
            "Portfolio has approximately "
            "market-level sensitivity."
        )


    print(
        "\nMarket movement explains "
        f"approximately "
        f"{r_squared:.2%} "
        "of portfolio return variation."
    )


    # ========================================================
    # SAVE
    # ========================================================

    results = pd.DataFrame(
        [
            {

                "market_proxy":
                    MARKET_ASSET,

                "portfolio_annual_return":
                    portfolio_annual_return,

                "market_annual_return":
                    market_annual_return,

                "beta":
                    beta,

                "alpha":
                    alpha,

                "market_correlation":
                    correlation,

                "r_squared":
                    r_squared
            }
        ]
    )


    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    results.to_csv(
        "data/processed/"
        "market_exposure_metrics.csv",
        index=False
    )


    print(
        "\nMarket exposure metrics saved to:"
    )

    print(
        "data/processed/"
        "market_exposure_metrics.csv"
    )