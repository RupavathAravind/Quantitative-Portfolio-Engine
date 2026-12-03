"""Cached access to the SQLite results database used by the dashboard."""

import pandas as pd
import streamlit as st

from config import settings
from src.database.store import query


@st.cache_resource(show_spinner="Building the results database (first run only)...")
def ensure_database() -> bool:
    if not settings.DB_PATH.exists():
        from src.pipeline import run

        run(log=lambda message: None)
    return True


@st.cache_data
def table(name: str) -> pd.DataFrame:
    from src.database.store import TABLES

    if name not in TABLES:  # table names cannot be bound as SQL parameters
        raise ValueError(f"Unknown table: {name}")
    return query(f"SELECT * FROM {name}")


@st.cache_data
def wide(name: str, columns: str, values: str) -> pd.DataFrame:
    frame = table(name).pivot(index="date", columns=columns, values=values)
    frame.index = pd.to_datetime(frame.index)
    return frame


def asset_returns() -> pd.DataFrame:
    from config.assets import ASSETS

    return wide("returns", "ticker", "simple_return")[list(ASSETS)]


def asset_prices() -> pd.DataFrame:
    from config.assets import ASSETS

    return wide("prices", "ticker", "close")[list(ASSETS)]


def latest_weights(strategy: str) -> pd.Series:
    frame = query(
        "SELECT ticker, weight FROM portfolio_weights WHERE strategy = ? AND basis = 'latest window'",
        (strategy,))
    return frame.set_index("ticker")["weight"]
