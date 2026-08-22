import pandas as pd
import numpy as np
import os


# ============================================================
# CONFIGURATION
# ============================================================

TRADING_DAYS = 252


# ============================================================
# LOAD PORTFOLIO RETURNS
# ============================================================

def load_portfolio_returns():

    file_path = (
        "data/processed/"
        "equal_weight_portfolio_returns.csv"
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    returns = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return returns[
        "portfolio_return"
    ]


# ============================================================
# HISTORICAL ROLLING 1-YEAR RETURNS
# ============================================================

def calculate_rolling_returns(
    returns,
    window=252
):

    rolling_returns = (
        (1 + returns)
        .rolling(window)
        .apply(
            np.prod,
            raw=True
        )
        - 1
    )

    return rolling_returns.dropna()


# ============================================================
# HISTORICAL VaR
# ============================================================

def calculate_var(
    returns,
    confidence_level
):

    alpha = (
        1 - confidence_level
    )

    return -np.percentile(
        returns,
        alpha * 100
    )


# ============================================================
# HISTORICAL CVaR
# ============================================================

def calculate_cvar(
    returns,
    confidence_level
):

    var = calculate_var(
        returns,
        confidence_level
    )

    losses = returns[
        returns <= -var
    ]

    return -losses.mean()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    returns = load_portfolio_returns()

    rolling_returns = (
        calculate_rolling_returns(
            returns
        )
    )


    print(
        "\n===== 1-YEAR HISTORICAL RISK ====="
    )

    print(
        f"\nNumber of 1-year observations: "
        f"{len(rolling_returns)}"
    )


    # ========================================================
    # HISTORICAL 1-YEAR VaR / CVaR
    # ========================================================

    historical_var_95 = (
        calculate_var(
            rolling_returns,
            0.95
        )
    )

    historical_cvar_95 = (
        calculate_cvar(
            rolling_returns,
            0.95
        )
    )

    historical_var_99 = (
        calculate_var(
            rolling_returns,
            0.99
        )
    )

    historical_cvar_99 = (
        calculate_cvar(
            rolling_returns,
            0.99
        )
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        f"\nHistorical 1-Year VaR 95%: "
        f"{historical_var_95:.4f}"
    )

    print(
        f"Historical 1-Year CVaR 95%: "
        f"{historical_cvar_95:.4f}"
    )

    print(
        f"\nHistorical 1-Year VaR 99%: "
        f"{historical_var_99:.4f}"
    )

    print(
        f"Historical 1-Year CVaR 99%: "
        f"{historical_cvar_99:.4f}"
    )


    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    rolling_returns.to_csv(
        "data/processed/"
        "historical_1year_returns.csv",
        header=[
            "one_year_return"
        ]
    )


    results = pd.DataFrame(
        [
            {
                "confidence_level":
                    0.95,

                "historical_var":
                    historical_var_95,

                "historical_cvar":
                    historical_cvar_95
            },

            {
                "confidence_level":
                    0.99,

                "historical_var":
                    historical_var_99,

                "historical_cvar":
                    historical_cvar_99
            }
        ]
    )

    results.to_csv(
        "data/processed/"
        "historical_1year_risk.csv",
        index=False
    )


    print(
        "\n1-year historical risk saved."
    )