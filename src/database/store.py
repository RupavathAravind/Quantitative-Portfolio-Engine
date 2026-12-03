"""SQLite results database (standard library only)."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from config.settings import DB_PATH

TABLES = (
    "assets", "prices", "returns", "portfolios", "portfolio_weights", "rebalance_weights",
    "backtest_results", "performance", "stress_results", "monte_carlo_results",
    "experiment_results",
)


def write_tables(tables: dict[str, pd.DataFrame], path: Path = DB_PATH) -> None:
    """Build the database in a temporary file, then swap it in atomically."""
    unknown = set(tables) - set(TABLES)
    if unknown:
        raise ValueError(f"Unknown tables: {sorted(unknown)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    with closing(sqlite3.connect(temporary)) as connection:
        for name, frame in tables.items():
            frame.to_sql(name, connection, index=False)
        connection.execute("CREATE INDEX ix_prices ON prices (ticker, date)")
        connection.execute("CREATE INDEX ix_backtest ON backtest_results (strategy, date)")
        connection.commit()
    temporary.replace(path)


def query(sql: str, params: tuple = (), path: Path = DB_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python main.py")
    with closing(sqlite3.connect(path)) as connection:
        return pd.read_sql_query(sql, connection, params=params)
