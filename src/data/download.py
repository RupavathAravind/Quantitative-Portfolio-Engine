"""Download fresh adjusted prices with yfinance (optional; a snapshot is committed).

Usage: python -m src.data.download [--end YYYY-MM-DD]
"""

import argparse

from config.assets import ASSETS
from config.settings import RAW_DIR, START_DATE


def download(end: str | None = None) -> None:
    import yfinance as yf  # imported here so the engine runs without it

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for ticker in ASSETS:
        data = yf.download(ticker, start=START_DATE, end=end, auto_adjust=True, progress=False)
        if data.empty:
            failed.append(ticker)  # keep the previous file rather than overwrite it
            continue
        data.to_csv(RAW_DIR / f"{ticker}.csv")
        print(f"saved {ticker}: {len(data)} rows")
    if failed:
        raise SystemExit(f"No data received for: {', '.join(failed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default=None, help="exclusive end date; default is today")
    download(parser.parse_args().end)
