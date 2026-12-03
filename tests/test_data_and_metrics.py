import numpy as np
import pandas as pd
import pytest

from src.data.loader import validate
from src.preprocessing.returns import cumulative_returns, log_returns, simple_returns
from src.risk import metrics


def test_dataset_covers_13_assets_with_clean_data():
    report = validate()
    assert len(report) == 13
    assert (report.rows >= 2900).all()
    assert report[["missing_close", "duplicate_dates", "non_positive_prices"]].to_numpy().sum() == 0


def test_returns_by_hand():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]})
    assert simple_returns(prices)["A"].tolist() == pytest.approx([0.10, -0.10])
    assert log_returns(prices)["A"].tolist() == pytest.approx([np.log(1.1), np.log(0.9)])
    assert cumulative_returns(simple_returns(prices))["A"].iloc[-1] == pytest.approx(-0.01)


def test_var_and_cvar_by_hand():
    values = pd.Series(np.arange(-50, 50) / 1000)  # -5.0% ... +4.9%
    assert metrics.historical_var(values, 0.95) == pytest.approx(0.04505)
    assert metrics.historical_cvar(values, 0.95) == pytest.approx(0.048)
    assert metrics.historical_cvar(values, 0.99) >= metrics.historical_var(values, 0.99)


def test_drawdown_counts_a_loss_on_the_first_day():
    values = pd.Series([-0.20, 0.10], index=pd.bdate_range("2024-01-01", periods=2))
    assert metrics.max_drawdown(values) == pytest.approx(-0.20)


def test_recovery_is_searched_beyond_the_window():
    values = pd.Series([0.0, -0.10, 0.0, 0.05, 0.07], index=pd.bdate_range("2024-01-01", periods=5))
    # window ends on day 3, recovery happens on day 5: three days after the trough
    assert metrics.recovery_days(values, "2024-01-02", "2024-01-03") == 3
    assert np.isnan(metrics.recovery_days(values.iloc[:3], "2024-01-02", "2024-01-03"))


def test_matches_the_figures_from_the_first_version(returns):
    """Regression check against numbers produced by the original scripts."""
    equal = returns.mean(axis=1)
    assert metrics.cagr(equal) == pytest.approx(0.2264127, abs=1e-6)
    assert metrics.annual_volatility(equal) == pytest.approx(0.1626138, abs=1e-6)
    assert metrics.historical_var(equal, 0.95) == pytest.approx(0.0149484, abs=1e-6)
    assert metrics.historical_cvar(equal, 0.95) == pytest.approx(0.0241598, abs=1e-6)
    covid = equal.loc["2020-02-19":"2020-03-23"]
    assert (1 + covid).prod() - 1 == pytest.approx(-0.2685233, abs=1e-6)
    assert metrics.recovery_days(equal, "2020-02-19", "2020-03-23") == 52
