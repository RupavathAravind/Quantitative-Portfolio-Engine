"""Load raw price CSVs, validate them and build the clean price matrix."""

from pathlib import Path

import pandas as pd

from config.assets import ASSETS
from config.settings import PROCESSED_DIR, RAW_DIR


def read_raw(path: Path) -> pd.DataFrame:
    """Read a yfinance CSV (three header lines) or a flat Date,... CSV.

    Raw files are never modified.
    """
    frame = pd.read_csv(path)
    frame = frame.rename(columns={frame.columns[0]: "Date"})
    frame["Date"] = pd.to_datetime(frame["Date"], format="%Y-%m-%d", errors="coerce")
    frame = frame.dropna(subset=["Date"])  # drops the Ticker/Date header rows
    for column in frame.columns.drop("Date"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.set_index("Date")


def validate(raw_dir: Path = RAW_DIR, tickers=tuple(ASSETS)) -> pd.DataFrame:
    """One row of data-quality facts per asset."""
    rows = []
    for ticker in tickers:
        frame = read_raw(raw_dir / f"{ticker}.csv")
        close = frame["Close"]
        rows.append({
            "ticker": ticker,
            "start": frame.index.min().date().isoformat(),
            "end": frame.index.max().date().isoformat(),
            "rows": len(frame),
            "missing_close": int(close.isna().sum()),
            "duplicate_dates": int(frame.index.duplicated().sum()),
            "non_positive_prices": int((close <= 0).sum()),
        })
    return pd.DataFrame(rows)


def load_prices(raw_dir: Path = RAW_DIR, tickers=tuple(ASSETS)) -> pd.DataFrame:
    """Aligned adjusted close prices: sorted, de-duplicated, common dates only."""
    series = {}
    for ticker in tickers:
        path = raw_dir / f"{ticker}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m src.data.download")
        close = read_raw(path)["Close"]
        close = close[~close.index.duplicated(keep="last")]
        series[ticker] = close.where(close > 0)
    prices = pd.DataFrame(series).sort_index()
    return prices.dropna()


def save_processed(prices: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out_dir / "prices.csv")
