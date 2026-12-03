"""Walk-forward backtest with drifting weights and transaction costs.

On each month-end the weights are estimated from the previous `lookback` days only
and take effect on the next trading day, so no future data is used.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import settings
from src.portfolio.optimizers import allocate


@dataclass
class BacktestResult:
    returns: pd.Series  # daily, net of costs
    gross_returns: pd.Series
    turnover: pd.Series  # per rebalance date; sum of absolute weight changes
    weights: pd.DataFrame  # target weights per rebalance date

    @property
    def annual_turnover(self) -> float:
        """Average yearly turnover, excluding the initial purchase."""
        years = len(self.returns) / settings.TRADING_DAYS
        return float(self.turnover.iloc[1:].sum() / years)


def rebalance_dates(index: pd.DatetimeIndex, lookback: int, frequency: str) -> list[pd.Timestamp]:
    """Last trading day of each period, once `lookback` days of history exist."""
    period_ends = pd.Series(index, index=index).resample(frequency).last().dropna()
    return [d for d in period_ends if index.get_loc(d) + 1 >= lookback and d != index[-1]]


def run_backtest(
    returns: pd.DataFrame,
    strategy: str,
    lookback: int = settings.LOOKBACK_DAYS,
    cost_bps: float = settings.TRANSACTION_COST_BPS,
    frequency: str = settings.REBALANCE,
    max_weight: float = settings.MAX_WEIGHT,
    start: pd.Timestamp | None = None,
) -> BacktestResult:
    dates = rebalance_dates(returns.index, lookback, frequency)
    if start is not None:
        dates = [d for d in dates if d >= start]
    if not dates:
        raise ValueError("Not enough history for this lookback")

    values = returns.to_numpy()
    positions = [returns.index.get_loc(d) for d in dates]
    gross, net, days = [], [], []
    turnover, targets = [], []
    holdings = np.zeros(returns.shape[1])  # start in cash

    for i, position in enumerate(positions):
        window = returns.iloc[position - lookback + 1 : position + 1]
        target = allocate(strategy, window, max_weight).to_numpy()
        traded = float(np.abs(target - holdings).sum())
        turnover.append(traded)
        targets.append(target)

        holdings = target
        end = positions[i + 1] if i + 1 < len(positions) else len(returns) - 1
        for t in range(position + 1, end + 1):
            day_return = float(holdings @ values[t])
            cost = traded * cost_bps / 10_000 if t == position + 1 else 0.0
            gross.append(day_return)
            net.append((1 - cost) * (1 + day_return) - 1)
            days.append(returns.index[t])
            holdings = holdings * (1 + values[t]) / (1 + day_return)  # drift

    index = pd.DatetimeIndex(days)
    return BacktestResult(
        returns=pd.Series(net, index=index, name=strategy),
        gross_returns=pd.Series(gross, index=index, name=strategy),
        turnover=pd.Series(turnover, index=pd.DatetimeIndex(dates), name=strategy),
        weights=pd.DataFrame(targets, index=pd.DatetimeIndex(dates), columns=returns.columns),
    )


def buy_and_hold(returns: pd.Series, cost_bps: float = settings.TRANSACTION_COST_BPS) -> pd.Series:
    """Benchmark: buy once, pay one cost, never trade again."""
    net = returns.copy()
    net.iloc[0] = (1 - cost_bps / 10_000) * (1 + net.iloc[0]) - 1
    return net
