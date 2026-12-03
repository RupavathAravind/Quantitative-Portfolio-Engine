import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import run_backtest
from src.evaluation.robustness import cost_sensitivity
from src.portfolio.optimizers import STRATEGIES, allocate, efficient_frontier
from src.preprocessing.returns import annualized_covariance, annualized_mean
from src.risk.attribution import risk_contributions


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_weights_are_long_only_and_sum_to_one(returns, strategy):
    weights = allocate(strategy, returns.tail(504))
    assert weights.sum() == pytest.approx(1.0)
    assert (weights >= -1e-9).all()


def test_covariance_is_symmetric_positive_definite(returns):
    cov = annualized_covariance(returns).to_numpy()
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_risk_parity_equalises_risk(returns):
    window = returns.tail(504)
    shares = risk_contributions(allocate("Risk Parity", window), annualized_covariance(window))
    assert shares.to_numpy() == pytest.approx(np.full(13, 1 / 13), abs=1e-4)


def test_optimizers_beat_random_portfolios(returns):
    window = returns.tail(504)
    mu, cov = annualized_mean(window).to_numpy(), annualized_covariance(window).to_numpy()
    random = np.random.default_rng(1).dirichlet(np.ones(13), 3000)
    volatility = np.sqrt(np.einsum("ij,jk,ik->i", random, cov, random))
    low = allocate("Minimum Variance", window).to_numpy()
    best = allocate("Maximum Sharpe", window).to_numpy()
    assert np.sqrt(low @ cov @ low) <= volatility.min()
    assert best @ mu / np.sqrt(best @ cov @ best) >= (random @ mu / volatility).max()


def test_full_sample_matches_first_version(returns):
    mu, cov = annualized_mean(returns), annualized_covariance(returns)
    best = allocate("Maximum Sharpe", returns)
    assert best @ mu / np.sqrt(best @ cov @ best) == pytest.approx(1.6388, abs=1e-3)
    low = allocate("Minimum Variance", returns)
    assert np.sqrt(low @ cov @ low) == pytest.approx(0.08765, abs=1e-4)


def test_weight_cap_is_respected(returns):
    for strategy in ("Maximum Sharpe", "Minimum Variance", "Black-Litterman"):
        assert allocate(strategy, returns.tail(504), max_weight=0.2).max() <= 0.2 + 1e-8
    with pytest.raises(ValueError):
        allocate("Maximum Sharpe", returns.tail(504), max_weight=0.01)


def test_efficient_frontier_rises_with_risk(returns):
    frontier = efficient_frontier(returns, points=15)
    assert frontier["return"].is_monotonic_increasing
    assert (frontier.volatility.diff().dropna() > -1e-6).all()


@pytest.mark.parametrize("strategy", ["Maximum Sharpe", "Momentum", "Risk Parity"])
def test_backtest_has_no_look_ahead(synthetic, strategy):
    cut = 600
    changed = synthetic.copy()
    changed.iloc[cut:] = -changed.iloc[cut:] * 3
    before = run_backtest(synthetic, strategy, lookback=252)
    after = run_backtest(changed, strategy, lookback=252)
    day = synthetic.index[cut]
    pd.testing.assert_frame_equal(before.weights[before.weights.index < day],
                                  after.weights[after.weights.index < day])
    pd.testing.assert_series_equal(before.returns[before.returns.index < day],
                                   after.returns[after.returns.index < day])
    assert before.returns.index[0] > before.weights.index[0]


def test_transaction_costs_are_charged(synthetic):
    free = run_backtest(synthetic, "Momentum", lookback=252, cost_bps=0)
    costly = run_backtest(synthetic, "Momentum", lookback=252, cost_bps=50)
    pd.testing.assert_series_equal(free.returns, free.gross_returns)
    first = (1 - 1.0 * 0.005) * (1 + costly.gross_returns.iloc[0]) - 1  # buying in: turnover 1
    assert costly.returns.iloc[0] == pytest.approx(first)
    assert (1 + costly.returns).prod() < (1 + free.returns).prod()


def test_cost_sensitivity_matches_a_real_rerun(synthetic):
    base = run_backtest(synthetic, "Momentum", lookback=252, cost_bps=10)
    rerun = run_backtest(synthetic, "Momentum", lookback=252, cost_bps=25)
    repriced = cost_sensitivity({"Momentum": base}, costs_bps=(25,))
    assert repriced.cagr.iloc[0] == pytest.approx(
        (1 + rerun.returns).prod() ** (252 / len(rerun.returns)) - 1)


def test_weights_drift_between_rebalances():
    index = pd.bdate_range("2024-01-01", periods=45)
    returns = pd.DataFrame({"A": 0.01, "B": 0.0}, index=index)
    result = run_backtest(returns, "Equal Weight", lookback=5, cost_bps=0)
    assert result.returns.iloc[0] == pytest.approx(0.005)
    assert result.returns.iloc[1] > 0.005  # the winner now has more than half
    assert result.turnover.iloc[1] > 0  # and is trimmed at the next rebalance
