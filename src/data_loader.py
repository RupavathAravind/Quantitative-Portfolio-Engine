import yfinance as yf
import pandas as pd
import os

from config.assets import ASSETS


START_DATE = "2015-01-01"
END_DATE = "2026-08-21"


def download_market_data():

    os.makedirs("data/raw", exist_ok=True)

    for ticker in ASSETS:

        print(f"Downloading {ticker}...")

        data = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            print(f"Warning: No data received for {ticker}")
            continue

        file_path = f"data/raw/{ticker}.csv"

        data.to_csv(file_path)

        print(f"Saved {ticker} -> {file_path}")


if __name__ == "__main__":
    download_market_data()