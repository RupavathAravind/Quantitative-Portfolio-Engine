"""Runs every dashboard page headlessly. Skipped if streamlit or plotly is missing."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
PAGES = ["Overview", "Data Explorer", "Portfolio Optimizer", "Algorithm Comparison",
         "Backtesting", "Stress Testing", "Monte Carlo", "Robustness"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page):
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, [e.value for e in app.exception]


def test_custom_backtest_button():
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.sidebar.radio[0].set_value("Backtesting").run()
    app.button[0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.metric) >= 5
