
import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_FREE_RATE = 0.0


def load_data():

    returns = pd.read_csv(
        "data/processed/daily_returns.csv",
        index_col=0,
        parse_dates=True
    )

    statistics = pd.read_csv(
        "data/processed/asset_statistics.csv",
        index_col=0
    )

    covariance = pd.read_csv(
        "data/processed/annualized_covariance_matrix.csv",
        index_col=0
    )

    return returns, statistics, covariance


def calculate_portfolio_return(
    weights,
    mean_returns
):

    portfolio_return = np.dot(
        weights,
        mean_returns
    )

    return portfolio_return


def calculate_portfolio_volatility(
    weights,
    covariance_matrix
):

    portfolio_variance = np.dot(
        weights.T,
        np.dot(
            covariance_matrix,
            weights
        )
    )

    portfolio_volatility = np.sqrt(
        portfolio_variance
    )

    return portfolio_volatility


def calculate_sharpe_ratio(
    portfolio_return,
    portfolio_volatility,
    risk_free_rate=RISK_FREE_RATE
):

    sharpe_ratio = (
        portfolio_return - risk_free_rate
    ) / portfolio_volatility

    return sharpe_ratio


def create_equal_weight_portfolio(
    assets
):

    number_of_assets = len(assets)

    weights = np.ones(
        number_of_assets
    ) / number_of_assets

    return weights


if __name__ == "__main__":

    returns, statistics, covariance = load_data()

    assets = list(returns.columns)

    covariance_matrix = covariance.loc[
        assets,
        assets
    ].values

    mean_returns = (
        returns.mean().loc[assets].values
        * TRADING_DAYS
    )

    # Equal-weight portfolio
    weights = create_equal_weight_portfolio(
        assets
    )

    portfolio_return = calculate_portfolio_return(
        weights,
        mean_returns
    )

    portfolio_volatility = calculate_portfolio_volatility(
        weights,
        covariance_matrix
    )

    portfolio_sharpe = calculate_sharpe_ratio(
        portfolio_return,
        portfolio_volatility
    )

    print("\n===== PORTFOLIO ANALYSIS =====")

    print("\nAssets:")
    print(assets)

    print("\nWeights:")

    for asset, weight in zip(
        assets,
        weights,
        strict=False
    ):

        print(
            f"{asset}: {weight:.4f}"
        )

    print(
        f"\nExpected Annual Return: "
        f"{portfolio_return:.4f}"
    )

    print(
        f"Expected Annual Volatility: "
        f"{portfolio_volatility:.4f}"
    )

    print(
        f"Sharpe Ratio: "
        f"{portfolio_sharpe:.4f}"
    )