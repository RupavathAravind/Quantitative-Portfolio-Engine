import os
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROCESSED_DIR = os.path.join(
    "data",
    "processed"
)

RISK_SUMMARY_PATH = os.path.join(
    PROCESSED_DIR,
    "risk_summary.csv"
)

ROLLING_RISK_PATH = os.path.join(
    PROCESSED_DIR,
    "rolling_risk_metrics.csv"
)

RISK_CONTRIBUTION_PATH = os.path.join(
    PROCESSED_DIR,
    "risk_contribution.csv"
)

MARKET_EXPOSURE_PATH = os.path.join(
    PROCESSED_DIR,
    "market_exposure_metrics.csv"
)

VOLATILITY_REGIME_PATH = os.path.join(
    PROCESSED_DIR,
    "volatility_regime_statistics.csv"
)

MONTE_CARLO_METRICS_PATH = os.path.join(
    PROCESSED_DIR,
    "monte_carlo_metrics.csv"
)

MONTE_CARLO_DRAWDOWN_PATH = os.path.join(
    PROCESSED_DIR,
    "monte_carlo_drawdown_summary.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_csv(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


risk_summary = load_csv(
    RISK_SUMMARY_PATH
)

rolling_risk = load_csv(
    ROLLING_RISK_PATH
)

risk_contribution = load_csv(
    RISK_CONTRIBUTION_PATH
)

market_exposure = load_csv(
    MARKET_EXPOSURE_PATH
)

volatility_regime = load_csv(
    VOLATILITY_REGIME_PATH
)

monte_carlo = load_csv(
    MONTE_CARLO_METRICS_PATH
)

monte_carlo_drawdown = load_csv(
    MONTE_CARLO_DRAWDOWN_PATH
)


# ============================================================
# HELPER
# ============================================================

def get_value(
    dataframe,
    column
):

    if column not in dataframe.columns:

        raise KeyError(
            f"Column '{column}' not found.\n"
            f"Available columns: "
            f"{dataframe.columns.tolist()}"
        )

    return float(
        dataframe.iloc[0][column]
    )


# ============================================================
# PORTFOLIO METRICS
# ============================================================

annualized_volatility = get_value(
    risk_summary,
    "annualized_volatility"
)

maximum_drawdown = get_value(
    risk_summary,
    "maximum_drawdown"
)

sharpe_ratio = get_value(
    risk_summary,
    "sharpe_ratio"
)

sortino_ratio = get_value(
    risk_summary,
    "sortino_ratio"
)


# ============================================================
# CURRENT ROLLING METRICS
# ============================================================

rolling_risk = rolling_risk.copy()

rolling_risk["Date"] = pd.to_datetime(
    rolling_risk["Date"]
)

rolling_risk = (
    rolling_risk
    .sort_values("Date")
    .dropna()
)

latest = rolling_risk.iloc[-1]

current_volatility = float(
    latest["rolling_volatility"]
)

current_sharpe = float(
    latest["rolling_sharpe"]
)

current_drawdown = float(
    latest["rolling_drawdown"]
)


# ============================================================
# VOLATILITY REGIME
# ============================================================

low_threshold = 0.1056
high_threshold = 0.1511


if current_volatility >= high_threshold:

    volatility_status = "HIGH"

elif current_volatility <= low_threshold:

    volatility_status = "LOW"

else:

    volatility_status = "NORMAL"


# ============================================================
# DRAWDOWN STATUS
# ============================================================

if current_drawdown <= -0.20:

    drawdown_status = "SEVERE"

elif current_drawdown <= -0.10:

    drawdown_status = "ELEVATED"

else:

    drawdown_status = "LOW"


# ============================================================
# TAIL RISK
# ============================================================

monte_carlo_var_99 = get_value(
    monte_carlo,
    "monte_carlo_var_99"
)

monte_carlo_cvar_99 = get_value(
    monte_carlo,
    "monte_carlo_cvar_99"
)

probability_loss = get_value(
    monte_carlo,
    "probability_of_loss"
)


if monte_carlo_cvar_99 >= 0.20:

    tail_risk_status = "EXTREME"

elif monte_carlo_cvar_99 >= 0.15:

    tail_risk_status = "ELEVATED"

else:

    tail_risk_status = "NORMAL"


# ============================================================
# DRAWDOWN PROBABILITY
# ============================================================

probability_dd_20 = get_value(
    monte_carlo_drawdown,
    "probability_drawdown_gt_20pct"
)


if probability_dd_20 >= 0.10:

    simulated_drawdown_status = "HIGH"

elif probability_dd_20 >= 0.05:

    simulated_drawdown_status = "ELEVATED"

else:

    simulated_drawdown_status = "NORMAL"


# ============================================================
# MARKET EXPOSURE
# ============================================================

beta = get_value(
    market_exposure,
    "beta"
)

r_squared = get_value(
    market_exposure,
    "r_squared"
)


if beta >= 1.20:

    market_exposure_status = "HIGH"

elif beta >= 0.80:

    market_exposure_status = "MODERATE"

else:

    market_exposure_status = "LOW"


# ============================================================
# RISK CONCENTRATION
# ============================================================

risk_contribution = (
    risk_contribution
    .sort_values(
        "risk_contribution",
        ascending=False
    )
)

top_risk_asset = (
    risk_contribution.iloc[0]["asset"]
)

top_risk_contribution = float(
    risk_contribution.iloc[0][
        "risk_contribution"
    ]
)

top_5_risk_contribution = float(
    risk_contribution.head(5)[
        "risk_contribution"
    ].sum()
)


if top_5_risk_contribution >= 0.70:

    concentration_status = "HIGH"

elif top_5_risk_contribution >= 0.60:

    concentration_status = "ELEVATED"

else:

    concentration_status = "NORMAL"


# ============================================================
# RISK SCORE
# ============================================================

risk_score = 0


if volatility_status == "HIGH":

    risk_score += 2

elif volatility_status == "NORMAL":

    risk_score += 1


if drawdown_status == "SEVERE":

    risk_score += 3

elif drawdown_status == "ELEVATED":

    risk_score += 2


if tail_risk_status == "EXTREME":

    risk_score += 3

elif tail_risk_status == "ELEVATED":

    risk_score += 2


if simulated_drawdown_status == "HIGH":

    risk_score += 2

elif simulated_drawdown_status == "ELEVATED":

    risk_score += 1


if market_exposure_status == "HIGH":

    risk_score += 2

elif market_exposure_status == "MODERATE":

    risk_score += 1


if concentration_status == "HIGH":

    risk_score += 2

elif concentration_status == "ELEVATED":

    risk_score += 1


# ============================================================
# OVERALL RISK STATUS
# ============================================================

if risk_score >= 10:

    overall_status = "HIGH RISK"

elif risk_score >= 6:

    overall_status = "ELEVATED RISK"

else:

    overall_status = "NORMAL"


# ============================================================
# RISK FLAGS
# ============================================================

risk_flags = []


if volatility_status == "HIGH":

    risk_flags.append(
        "High rolling volatility"
    )


if drawdown_status in [
    "ELEVATED",
    "SEVERE"
]:

    risk_flags.append(
        f"{drawdown_status.title()} rolling drawdown"
    )


if tail_risk_status in [
    "ELEVATED",
    "EXTREME"
]:

    risk_flags.append(
        f"{tail_risk_status.title()} Monte Carlo tail risk"
    )


if simulated_drawdown_status in [
    "ELEVATED",
    "HIGH"
]:

    risk_flags.append(
        "Elevated probability of >20% simulated drawdown"
    )


if concentration_status in [
    "ELEVATED",
    "HIGH"
]:

    risk_flags.append(
        "High portfolio risk concentration"
    )


if market_exposure_status == "HIGH":

    risk_flags.append(
        "High market sensitivity"
    )


if not risk_flags:

    risk_flags.append(
        "No major risk threshold breached"
    )


# ============================================================
# RECOMMENDATION
# ============================================================

if overall_status == "HIGH RISK":

    recommendation = (
        "Review portfolio exposure and consider "
        "reducing concentrated or high-volatility positions."
    )

elif overall_status == "ELEVATED RISK":

    recommendation = (
        "Monitor portfolio closely. Review tail-risk "
        "exposure, drawdown risk and concentration."
    )

else:

    recommendation = (
        "Portfolio risk is currently within the defined "
        "monitoring thresholds."
    )


# ============================================================
# OUTPUT
# ============================================================

results = {

    "overall_risk_status":
        overall_status,

    "risk_score":
        risk_score,

    "volatility_status":
        volatility_status,

    "current_volatility":
        current_volatility,

    "drawdown_status":
        drawdown_status,

    "current_drawdown":
        current_drawdown,

    "tail_risk_status":
        tail_risk_status,

    "monte_carlo_var_99":
        monte_carlo_var_99,

    "monte_carlo_cvar_99":
        monte_carlo_cvar_99,

    "probability_of_loss":
        probability_loss,

    "simulated_drawdown_status":
        simulated_drawdown_status,

    "probability_drawdown_gt_20pct":
        probability_dd_20,

    "market_exposure_status":
        market_exposure_status,

    "beta":
        beta,

    "r_squared":
        r_squared,

    "concentration_status":
        concentration_status,

    "top_risk_asset":
        top_risk_asset,

    "top_risk_contribution":
        top_risk_contribution,

    "top_5_risk_contribution":
        top_5_risk_contribution,

    "risk_flags":
        " | ".join(risk_flags),

    "recommendation":
        recommendation
}


# ============================================================
# SAVE
# ============================================================

output = pd.DataFrame(
    [results]
)

output_path = os.path.join(
    PROCESSED_DIR,
    "risk_decision.csv"
)

output.to_csv(
    output_path,
    index=False
)


# ============================================================
# TERMINAL OUTPUT
# ============================================================

print()
print(
    "===== PORTFOLIO RISK DECISION ENGINE ====="
)

print()

print(
    f"Overall Risk Status: "
    f"{overall_status}"
)

print(
    f"Risk Score: "
    f"{risk_score}"
)

print()

print(
    f"Volatility Status: "
    f"{volatility_status}"
)

print(
    f"Current Volatility: "
    f"{current_volatility:.2%}"
)

print()

print(
    f"Drawdown Status: "
    f"{drawdown_status}"
)

print(
    f"Current Drawdown: "
    f"{current_drawdown:.2%}"
)

print()

print(
    f"Tail Risk Status: "
    f"{tail_risk_status}"
)

print(
    f"Monte Carlo VaR 99%: "
    f"{monte_carlo_var_99:.2%}"
)

print(
    f"Monte Carlo CVaR 99%: "
    f"{monte_carlo_cvar_99:.2%}"
)

print()

print(
    f"Market Exposure: "
    f"{market_exposure_status}"
)

print(
    f"Beta: "
    f"{beta:.4f}"
)

print()

print(
    f"Risk Concentration: "
    f"{concentration_status}"
)

print(
    f"Top Risk Contributor: "
    f"{top_risk_asset}"
)

print(
    f"Top 5 Risk Contribution: "
    f"{top_5_risk_contribution:.2%}"
)

print()

print("===== RISK FLAGS =====")

for flag in risk_flags:

    print(
        f"- {flag}"
    )

print()

print(
    "===== RECOMMENDATION ====="
)

print(
    recommendation
)

print()

print(
    f"Risk decision saved to:\n"
    f"{output_path}"
)