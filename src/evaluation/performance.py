"""Algorithm comparison table and a transparent ranking."""

import pandas as pd

from src.backtesting.engine import BacktestResult
from src.risk import metrics

# metric -> True when a larger value is better
RANKING_METRICS = {
    "sharpe": True,
    "sortino": True,
    "calmar": True,
    "max_drawdown": True,  # drawdowns are negative: closer to zero is larger
    "cvar_95": False,
    "annual_turnover": False,
}


def comparison_table(results: dict[str, BacktestResult], benchmark: pd.Series,
                     benchmark_name: str) -> pd.DataFrame:
    rows = {}
    for name, result in results.items():
        years = len(result.returns) / 252
        rows[name] = {
            **metrics.summarize(result.returns),
            "annual_turnover": result.annual_turnover,
            "annual_cost_drag": metrics.cagr(result.gross_returns) - metrics.cagr(result.returns),
            "total_growth": float((1 + result.returns).prod()),
            "years": years,
        }
    rows[benchmark_name] = {
        **metrics.summarize(benchmark),
        "annual_turnover": 0.0,
        "annual_cost_drag": 0.0,
        "total_growth": float((1 + benchmark).prod()),
        "years": len(benchmark) / 252,
    }
    return pd.DataFrame(rows).T.rename_axis("strategy")


def rank(table: pd.DataFrame, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """Average rank across RANKING_METRICS (1 is best). A heuristic with equal weights."""
    candidates = table.drop(index=[e for e in exclude if e in table.index])
    ranks = pd.DataFrame({
        metric: candidates[metric].rank(ascending=not higher_is_better)
        for metric, higher_is_better in RANKING_METRICS.items()
    })
    ranks["average_rank"] = ranks.mean(axis=1)
    return ranks.sort_values("average_rank")
