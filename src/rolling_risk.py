import pandas as pd
import numpy as np
import os


TRADING_DAYS = 252

WINDOW = 60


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

    data = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return data[
        "portfolio_return"
    ]


# ============================================================
# ROLLING VOLATILITY
# ============================================================

def calculate_rolling_volatility(
    returns,
    window
):

    rolling_std = (
        returns
        .rolling(window)
        .std()
    )

    rolling_volatility = (
        rolling_std
        * np.sqrt(TRADING_DAYS)
    )

    return rolling_volatility


# ============================================================
# ROLLING SHARPE
# ============================================================

def calculate_rolling_sharpe(
    returns,
    window
):

    rolling_mean = (
        returns
        .rolling(window)
        .mean()
    )

    rolling_std = (
        returns
        .rolling(window)
        .std()
    )

    rolling_sharpe = (

        rolling_mean
        / rolling_std
        * np.sqrt(TRADING_DAYS)
    )

    return rolling_sharpe


# ============================================================
# ROLLING DRAWDOWN
# ============================================================

def calculate_rolling_drawdown(
    returns,
    window
):

    wealth = (
        1 + returns
    ).cumprod()

    rolling_peak = (
        wealth
        .rolling(
            window,
            min_periods=1
        )
        .max()
    )

    rolling_drawdown = (
        wealth
        - rolling_peak
    ) / rolling_peak

    return rolling_drawdown


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n===== ROLLING RISK ANALYSIS ====="
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    returns = (
        load_portfolio_returns()
    )


    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    rolling_volatility = (
        calculate_rolling_volatility(
            returns,
            WINDOW
        )
    )

    rolling_sharpe = (
        calculate_rolling_sharpe(
            returns,
            WINDOW
        )
    )

    rolling_drawdown = (
        calculate_rolling_drawdown(
            returns,
            WINDOW
        )
    )


    # ========================================================
    # COMBINE
    # ========================================================

    rolling_metrics = pd.DataFrame(

        {
            "portfolio_return":
                returns,

            "rolling_volatility":
                rolling_volatility,

            "rolling_sharpe":
                rolling_sharpe,

            "rolling_drawdown":
                rolling_drawdown
        }
    )


    # ========================================================
    # REMOVE INITIAL NaN
    # ========================================================

    rolling_metrics = (
        rolling_metrics
        .dropna()
    )


    # ========================================================
    # PRINT
    # ========================================================

    print(
        f"\nRolling Window: "
        f"{WINDOW} trading days"
    )

    print(
        f"\nObservations: "
        f"{len(rolling_metrics)}"
    )


    print(
        "\nLatest Rolling Metrics:"
    )

    print(
        rolling_metrics
        .tail(5)
        .to_string()
    )


    print(
        "\nMaximum Rolling Volatility:"
    )

    print(
        f"{rolling_metrics['rolling_volatility'].max():.4f}"
    )


    print(
        "\nMinimum Rolling Volatility:"
    )

    print(
        f"{rolling_metrics['rolling_volatility'].min():.4f}"
    )


    print(
        "\nMaximum Rolling Sharpe:"
    )

    print(
        f"{rolling_metrics['rolling_sharpe'].max():.4f}"
    )


    print(
        "\nMinimum Rolling Sharpe:"
    )

    print(
        f"{rolling_metrics['rolling_sharpe'].min():.4f}"
    )


    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    rolling_metrics.to_csv(
        "data/processed/"
        "rolling_risk_metrics.csv"
    )


    print(
        "\nRolling risk metrics saved to:"
    )

    print(
        "data/processed/"
        "rolling_risk_metrics.csv"
    )
    