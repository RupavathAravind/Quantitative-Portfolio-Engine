import pandas as pd
import numpy as np
import os


TRADING_DAYS = 252


def load_returns():

    file_path = "data/processed/daily_returns.csv"

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"{file_path} not found. "
            "Run return_engine first."
        )

    returns = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return returns


def calculate_correlation_matrix(returns):

    correlation_matrix = returns.corr()

    return correlation_matrix


def calculate_covariance_matrix(returns):

    # Daily covariance
    daily_covariance = returns.cov()

    # Annualized covariance
    annualized_covariance = daily_covariance * TRADING_DAYS

    return daily_covariance, annualized_covariance


if __name__ == "__main__":

    returns = load_returns()

    correlation_matrix = calculate_correlation_matrix(
        returns
    )

    daily_covariance, annualized_covariance = (
        calculate_covariance_matrix(returns)
    )

    print("\n===== CORRELATION MATRIX =====")

    print(
        correlation_matrix.round(3)
    )

    print("\n===== DAILY COVARIANCE MATRIX =====")

    print(
        daily_covariance.round(6)
    )

    print("\n===== ANNUALIZED COVARIANCE MATRIX =====")

    print(
        annualized_covariance.round(6)
    )

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    correlation_matrix.to_csv(
        "data/processed/correlation_matrix.csv"
    )

    daily_covariance.to_csv(
        "data/processed/daily_covariance_matrix.csv"
    )

    annualized_covariance.to_csv(
        "data/processed/annualized_covariance_matrix.csv"
    )

    print(
        "\nCorrelation and covariance matrices saved."
    )