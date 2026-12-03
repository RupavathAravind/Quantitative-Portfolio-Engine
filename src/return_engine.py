import os

import numpy as np
import pandas as pd

from config.assets import ASSETS


def load_price_data():

    prices = {}

    for ticker in ASSETS:

        file_path = f"data/raw/{ticker}.csv"

        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found")
            continue

        # Read CSV without automatically parsing the problematic header
        data = pd.read_csv(file_path)

        # yfinance CSV contains:
        # Price, Ticker, Date
        # We only need actual data rows.

        if "Price" in data.columns:
            data = data.rename(columns={data.columns[0]: "Date"})

        # Convert Date column
        data["Date"] = pd.to_datetime(
            data["Date"],
            format="%Y-%m-%d",
            errors="coerce"
        )

        # Remove invalid rows such as Ticker/Date metadata
        data = data.dropna(subset=["Date"])

        # Find the Close column
        close_column = None

        for column in data.columns:

            if str(column).lower() == "close":
                close_column = column
                break

        if close_column is None:
            print(f"Warning: Close price not found for {ticker}")
            continue

        # Convert prices to numeric
        data[close_column] = pd.to_numeric(
            data[close_column],
            errors="coerce"
        )

        # Remove invalid prices
        data = data.dropna(subset=[close_column])

        # Store price series
        prices[ticker] = data.set_index("Date")[close_column]

    # Combine all assets
    prices = pd.DataFrame(prices)

    # Sort chronologically
    prices = prices.sort_index()

    return prices


def calculate_daily_returns(prices):

    returns = prices.pct_change(fill_method=None)

    return returns


def calculate_log_returns(prices):

    log_returns = np.log(
        prices / prices.shift(1)
    )

    return log_returns


if __name__ == "__main__":

    os.makedirs("data/processed", exist_ok=True)

    # Load prices
    prices = load_price_data()

    print("\nPrice Data:")
    print(prices.head())

    print("\nPrice Data Shape:")
    print(prices.shape)

    print("\nData Types:")
    print(prices.dtypes)

    # Calculate returns
    daily_returns = calculate_daily_returns(prices)
    log_returns = calculate_log_returns(prices)

    # Remove first NaN row
    daily_returns = daily_returns.dropna()
    log_returns = log_returns.dropna()

    # Save datasets
    prices.to_csv(
        "data/processed/price_matrix.csv"
    )

    daily_returns.to_csv(
        "data/processed/daily_returns.csv"
    )

    log_returns.to_csv(
        "data/processed/log_returns.csv"
    )

    print("\nDaily Returns:")
    print(daily_returns.head())

    print("\nLog Returns:")
    print(log_returns.head())

    print("\nProcessed data saved successfully.")

    print("\nDaily Returns Shape:")
    print(daily_returns.shape)

    print("\nLog Returns Shape:")
    print(log_returns.shape)