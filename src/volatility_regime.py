import os

import numpy as np
import pandas as pd

TRADING_DAYS = 252

WINDOW = 60


# ============================================================
# LOAD ROLLING RISK DATA
# ============================================================

def load_rolling_risk():

    file_path = (
        "data/processed/"
        "rolling_risk_metrics.csv"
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

    return data


# ============================================================
# CLASSIFY VOLATILITY REGIMES
# ============================================================

def classify_regimes(
    volatility
):

    low_threshold = (
        volatility.quantile(0.33)
    )

    high_threshold = (
        volatility.quantile(0.67)
    )

    regimes = pd.Series(
        index=volatility.index,
        dtype="object"
    )

    regimes[
        volatility <= low_threshold
    ] = "Low"

    regimes[
        (
            volatility > low_threshold
        )
        &
        (
            volatility <= high_threshold
        )
    ] = "Normal"

    regimes[
        volatility > high_threshold
    ] = "High"

    return (
        regimes,
        low_threshold,
        high_threshold
    )


# ============================================================
# CALCULATE REGIME STATISTICS
# ============================================================

def calculate_regime_statistics(
    data
):

    results = []

    for regime in [
        "Low",
        "Normal",
        "High"
    ]:

        regime_data = (
            data[
                data["volatility_regime"]
                == regime
            ]
        )

        returns = (
            regime_data[
                "portfolio_return"
            ]
        )

        observation_count = (
            len(regime_data)
        )

        percentage_time = (
            observation_count
            / len(data)
        )


        # ----------------------------------------------------
        # Average daily return
        # ----------------------------------------------------

        mean_daily_return = (
            returns.mean()
        )


        # ----------------------------------------------------
        # Annualized return
        # ----------------------------------------------------

        annualized_return = (
            mean_daily_return
            * TRADING_DAYS
        )


        # ----------------------------------------------------
        # Annualized volatility
        # ----------------------------------------------------

        annualized_volatility = (
            returns.std()
            * np.sqrt(TRADING_DAYS)
        )


        # ----------------------------------------------------
        # Sharpe ratio
        # ----------------------------------------------------

        if annualized_volatility != 0:

            sharpe_ratio = (
                annualized_return
                / annualized_volatility
            )

        else:

            sharpe_ratio = np.nan


        # ----------------------------------------------------
        # Regime drawdown
        # ----------------------------------------------------

        wealth = (
            1 + returns
        ).cumprod()

        running_peak = (
            wealth.cummax()
        )

        drawdown = (
            wealth
            - running_peak
        ) / running_peak

        maximum_drawdown = (
            drawdown.min()
        )


        results.append(
            {

                "regime":
                    regime,

                "observations":
                    observation_count,

                "percentage_time":
                    percentage_time,

                "mean_daily_return":
                    mean_daily_return,

                "annualized_return":
                    annualized_return,

                "annualized_volatility":
                    annualized_volatility,

                "sharpe_ratio":
                    sharpe_ratio,

                "maximum_drawdown":
                    maximum_drawdown
            }
        )


    return pd.DataFrame(
        results
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n===== VOLATILITY REGIME ANALYSIS ====="
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    data = load_rolling_risk()


    # ========================================================
    # CLASSIFY REGIMES
    # ========================================================

    (
        regimes,
        low_threshold,
        high_threshold
    ) = classify_regimes(
        data["rolling_volatility"]
    )


    data[
        "volatility_regime"
    ] = regimes


    # ========================================================
    # PRINT THRESHOLDS
    # ========================================================

    print(
        f"\nRolling Window: "
        f"{WINDOW} trading days"
    )

    print(
        f"\nLow Volatility Threshold: "
        f"{low_threshold:.4f}"
    )

    print(
        f"High Volatility Threshold: "
        f"{high_threshold:.4f}"
    )


    # ========================================================
    # REGIME COUNTS
    # ========================================================

    print(
        "\n===== REGIME DISTRIBUTION ====="
    )

    regime_counts = (
        data[
            "volatility_regime"
        ]
        .value_counts()
        .reindex(
            [
                "Low",
                "Normal",
                "High"
            ]
        )
    )

    print(
        regime_counts
    )


    # ========================================================
    # REGIME STATISTICS
    # ========================================================

    statistics = (
        calculate_regime_statistics(
            data
        )
    )


    print(
        "\n===== REGIME PERFORMANCE ====="
    )

    print(
        statistics.to_string(
            index=False
        )
    )


    # ========================================================
    # CURRENT REGIME
    # ========================================================

    latest_regime = (
        data[
            "volatility_regime"
        ].iloc[-1]
    )

    latest_volatility = (
        data[
            "rolling_volatility"
        ].iloc[-1]
    )


    print(
        "\n===== CURRENT REGIME ====="
    )

    print(
        f"Current Volatility: "
        f"{latest_volatility:.4f}"
    )

    print(
        f"Current Regime: "
        f"{latest_regime}"
    )


    # ========================================================
    # SAVE REGIME DATA
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    data.to_csv(
        "data/processed/"
        "volatility_regimes.csv"
    )


    statistics.to_csv(
        "data/processed/"
        "volatility_regime_statistics.csv",
        index=False
    )


    print(
        "\nVolatility regime data saved to:"
    )

    print(
        "data/processed/"
        "volatility_regimes.csv"
    )

    print(
        "\nVolatility regime statistics saved to:"
    )

    print(
        "data/processed/"
        "volatility_regime_statistics.csv"
    )