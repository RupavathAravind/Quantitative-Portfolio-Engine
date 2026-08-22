import pandas as pd
import numpy as np
import os


TRADING_DAYS = 252
RISK_FREE_RATE = 0.0


def load_returns():

    file_path = "data/processed/daily_returns.csv"

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"{file_path} not found. Run return_engine first."
        )

    returns = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return returns


def calculate_statistics(returns):

    statistics = pd.DataFrame(index=returns.columns)

    # Basic statistics
    statistics["mean_daily_return"] = returns.mean()

    statistics["median_daily_return"] = returns.median()

    statistics["daily_volatility"] = returns.std()

    statistics["daily_variance"] = returns.var()

    statistics["minimum_return"] = returns.min()

    statistics["maximum_return"] = returns.max()

    # Distribution statistics
    statistics["skewness"] = returns.skew()

    statistics["kurtosis"] = returns.kurtosis()

    # Annualized statistics
    statistics["annualized_return"] = (
        statistics["mean_daily_return"] * TRADING_DAYS
    )

    statistics["annualized_volatility"] = (
        statistics["daily_volatility"] * np.sqrt(TRADING_DAYS)
    )

    # Sharpe ratio
    statistics["sharpe_ratio"] = (
        statistics["annualized_return"] - RISK_FREE_RATE
    ) / statistics["annualized_volatility"]

    return statistics


if __name__ == "__main__":

    returns = load_returns()

    statistics = calculate_statistics(returns)

    print("\n===== QUANTITATIVE ASSET STATISTICS =====")

    print(
        statistics.round(4)
    )

    os.makedirs("data/processed", exist_ok=True)

    statistics.to_csv(
        "data/processed/asset_statistics.csv"
    )

    print(
        "\nStatistics saved to:"
        " data/processed/asset_statistics.csv"
    )