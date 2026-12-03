import numpy as np
import pandas as pd
import pytest

from config.scenarios import SHOCK_SCENARIOS
from src.database.store import TABLES, query, write_tables
from src.risk.insights import insights, risk_profile
from src.simulation.monte_carlo import METHODS, path_statistics, simulate
from src.stress.scenarios import covariance_table, shock_return, stressed_covariance


def equal(frame):
    return pd.Series(1 / frame.shape[1], index=frame.columns)


@pytest.mark.parametrize("method", METHODS)
def test_simulation_is_reproducible_and_consistent(synthetic, method):
    first = simulate(synthetic, equal(synthetic), method, horizon=30, simulations=1500, seed=7)
    again = simulate(synthetic, equal(synthetic), method, horizon=30, simulations=1500, seed=7)
    other = simulate(synthetic, equal(synthetic), method, horizon=30, simulations=1500, seed=8)
    assert first.shape == (1500, 30)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    result = path_statistics(first)
    assert result["prob_loss"] >= result["prob_loss_10"] >= result["prob_loss_20"]
    assert result["cvar_95"] >= result["var_95"]
    assert result["var_99"] >= result["var_95"]


def test_gaussian_simulation_matches_theory(synthetic):
    weights = equal(synthetic)
    one_day = simulate(synthetic, weights, "gaussian", horizon=1, simulations=100_000)[:, 0] - 1
    portfolio = synthetic @ weights
    assert one_day.mean() == pytest.approx(portfolio.mean(), abs=1e-4)
    assert one_day.std() == pytest.approx(portfolio.std(), rel=0.02)


def test_ignoring_correlation_understates_risk(returns):
    weights = equal(returns)
    kwargs = {"horizon": 60, "simulations": 4000}
    together = path_statistics(simulate(returns, weights, "gaussian", **kwargs))
    apart = path_statistics(simulate(returns, weights, "independent", **kwargs))
    assert together["var_99"] > apart["var_99"]


def test_shock_scenarios_cover_every_asset(returns):
    for shocks in SHOCK_SCENARIOS.values():
        assert set(shocks) == set(returns.columns)
    assert shock_return(pd.Series({"AAPL": 0.5, "GLD": 0.5}),
                        SHOCK_SCENARIOS["Market Crash"]) == pytest.approx(-0.075)
    with pytest.raises(KeyError):
        shock_return(pd.Series({"ZZZ": 1.0}), SHOCK_SCENARIOS["Market Crash"])


def test_stressed_covariance_stays_valid_and_raises_risk(returns):
    cov = returns.cov() * 252
    stressed = stressed_covariance(cov, 2.0, 0.6)
    assert np.linalg.eigvalsh(stressed.to_numpy()).min() > 0
    table = covariance_table(equal(returns), cov).set_index("scenario")
    assert table.at["Volatility Shock (2x)", "volatility"] == pytest.approx(
        2 * table.at["Baseline", "volatility"])
    assert table.at["Correlation Shock", "volatility"] > table.at["Baseline", "volatility"]


def test_insights_describe_the_portfolio(returns):
    messages = insights(risk_profile(returns, equal(returns)))
    assert len(messages) >= 5
    assert any("TSLA is the largest source of risk" in text for _, text in messages)
    assert all(severity in {"high", "watch", "info"} for severity, _ in messages)


def test_database_round_trip(tmp_path):
    path = tmp_path / "results.db"
    write_tables({
        "prices": pd.DataFrame({"ticker": ["A"], "date": ["2024-01-02"], "close": [1.0]}),
        "backtest_results": pd.DataFrame({"strategy": ["x"], "date": ["2024-01-02"], "net_return": [0.0]}),
    }, path)
    assert query("SELECT close FROM prices WHERE ticker = ?", ("A",), path).close.iloc[0] == 1.0
    with pytest.raises(ValueError):
        write_tables({"unknown": pd.DataFrame()}, path)


def test_pipeline_fills_every_table(tmp_path):
    from src.pipeline import run

    path = tmp_path / "results.db"
    run(simulations=200, trials=3, db_path=path, report_dir=tmp_path / "reports",
        processed_dir=tmp_path / "processed", log=lambda message: None)
    for name in TABLES:
        assert query(f"SELECT COUNT(*) AS n FROM {name}", path=path).n.iloc[0] > 0, name
    assert (tmp_path / "reports" / "results.md").exists()
