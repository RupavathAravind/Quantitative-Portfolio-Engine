"""Central settings. Change values here instead of editing the engine."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DB_PATH = PROCESSED_DIR / "results.db"
REPORTS_DIR = ROOT / "reports"

START_DATE = "2015-01-01"
TRADING_DAYS = 252
RISK_FREE_RATE = float(os.getenv("RISK_FREE_RATE", "0.0"))  # annual, e.g. 0.04
SEED = 42

# Walk-forward backtest
LOOKBACK_DAYS = 504  # about two years of history for each estimate
REBALANCE = "ME"  # month end
TRANSACTION_COST_BPS = 10.0  # per unit of turnover
MAX_WEIGHT = 1.0  # long-only cap per asset
MOMENTUM_WINDOWS = (63, 126, 252)  # 3, 6 and 12 months
MOMENTUM_TOP_N = 4

# Black-Litterman
BL_TAU = 0.05
BL_RISK_AVERSION = 2.5

# Monte Carlo
SIMULATIONS = 10_000
HORIZONS = (30, 90, 252)  # trading days
BLOCK_SIZE = 10
STUDENT_T_DF = 5

# Robustness
ROBUSTNESS_TRIALS = 200
