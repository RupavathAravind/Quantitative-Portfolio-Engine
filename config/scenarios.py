"""Stress scenarios. Add or edit entries here; no engine changes are needed."""

HISTORICAL_PERIODS = {
    "2018 Q4 Market Selloff": ("2018-10-01", "2018-12-31"),
    "COVID-19 Market Crash": ("2020-02-19", "2020-03-23"),
    "2022 Market Drawdown": ("2022-01-03", "2022-10-31"),
    "2025 Tariff Shock": ("2025-02-19", "2025-04-08"),
}

# Instantaneous one-off asset shocks (assumptions, not forecasts).
_ASSETS = ["AAPL", "MSFT", "NVDA", "AMZN", "JPM", "XOM", "JNJ",
           "KO", "PG", "TSLA", "SPY", "GLD", "TLT"]


def _shock(*values: float) -> dict[str, float]:
    return dict(zip(_ASSETS, values, strict=True))


SHOCK_SCENARIOS = {
    #                      AAPL   MSFT   NVDA   AMZN   JPM    XOM    JNJ    KO     PG     TSLA   SPY    GLD    TLT
    "Market Crash": _shock(-.20,  -.20,  -.30,  -.22,  -.25,  -.18,  -.12,  -.12,  -.12,  -.35,  -.20,  .05,   .08),
    "Severe Equity Crash": _shock(-.20, -.25, -.35, -.25, -.30, -.20, -.10, -.10, -.10, -.40, -.25, .10, .05),
    "Technology Crash": _shock(-.25, -.30, -.50, -.30, -.05, .00, .05, .05, .05, -.45, -.15, .05, .10),
    "Oil Price Shock": _shock(-.06, -.06, -.08, -.10, -.08, .20,  -.02, -.04, -.04, -.08, -.07, .08, -.05),
    "Interest Rate Shock": _shock(-.10, -.10, -.15, -.12, .03, -.02, -.04, -.05, -.05, -.18, -.08, -.07, -.18),
    "Inflation Shock": _shock(-.15, -.15, -.20, -.20, .05, .20, -.05, -.05, -.05, -.25, -.10, .15, -.20),
    "Deflation Shock": _shock(-.10, -.10, -.15, -.10, -.25, -.30, .00, .00, .00, -.20, -.15, -.05, .20),
}

# Risk-model shocks: multiply volatility, and/or push every correlation
# towards 1 by this fraction of the remaining distance.
COVARIANCE_SCENARIOS = {
    "Baseline": {"vol_multiplier": 1.0, "correlation_push": 0.0},
    "Volatility Shock (2x)": {"vol_multiplier": 2.0, "correlation_push": 0.0},
    "Correlation Shock": {"vol_multiplier": 1.0, "correlation_push": 0.6},
    "Combined Crisis": {"vol_multiplier": 2.0, "correlation_push": 0.6},
}
