import os

import numpy as np
import pandas as pd

# ============================================================
# LOAD HISTORICAL DATA
# ============================================================

def load_historical_drawdown():

    file_path = (
        "data/processed/"
        "portfolio_drawdown.csv"
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    drawdown = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return drawdown["drawdown"]


# ============================================================
# LOAD MONTE CARLO DRAWDOWNS
# ============================================================

def load_monte_carlo_drawdowns():

    file_path = (
        "data/processed/"
        "monte_carlo_drawdowns.csv"
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    data = pd.read_csv(
        file_path
    )

    return data[
        "maximum_drawdown"
    ]


# ============================================================
# CALCULATE HISTORICAL MAXIMUM DRAWDOWN
# ============================================================

def calculate_historical_maximum_drawdown(
    drawdown
):

    return drawdown.min()


# ============================================================
# CALCULATE MONTE CARLO PERCENTILE
# ============================================================

def calculate_percentile(
    drawdowns,
    percentile
):

    return np.percentile(
        drawdowns,
        percentile
    )


# ============================================================
# CALCULATE PROBABILITY
# ============================================================

def calculate_drawdown_probability(
    drawdowns,
    threshold
):

    return np.mean(
        drawdowns <= threshold
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    historical_drawdown = (
        load_historical_drawdown()
    )

    monte_carlo_drawdowns = (
        load_monte_carlo_drawdowns()
    )


    # ========================================================
    # HISTORICAL MAXIMUM DRAWDOWN
    # ========================================================

    historical_max_drawdown = (
        calculate_historical_maximum_drawdown(
            historical_drawdown
        )
    )


    # ========================================================
    # MONTE CARLO PERCENTILES
    # ========================================================

    mc_5th = calculate_percentile(
        monte_carlo_drawdowns,
        5
    )

    mc_1st = calculate_percentile(
        monte_carlo_drawdowns,
        1
    )


    # ========================================================
    # PROBABILITY OF REACHING HISTORICAL DRAWDOWN
    # ========================================================

    probability_historical_drawdown = (
        calculate_drawdown_probability(
            monte_carlo_drawdowns,
            historical_max_drawdown
        )
    )


    # ========================================================
    # PROBABILITY THRESHOLDS
    # ========================================================

    probability_10 = (
        calculate_drawdown_probability(
            monte_carlo_drawdowns,
            -0.10
        )
    )

    probability_20 = (
        calculate_drawdown_probability(
            monte_carlo_drawdowns,
            -0.20
        )
    )

    probability_30 = (
        calculate_drawdown_probability(
            monte_carlo_drawdowns,
            -0.30
        )
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== MONTE CARLO VS HISTORICAL VALIDATION ====="
    )

    print(
        f"\nHistorical Maximum Drawdown: "
        f"{historical_max_drawdown:.4f}"
    )

    print(
        f"\nMonte Carlo 5th Percentile Drawdown: "
        f"{mc_5th:.4f}"
    )

    print(
        f"Monte Carlo 1st Percentile Drawdown: "
        f"{mc_1st:.4f}"
    )

    print(
        "\nProbability of experiencing "
        "historical-level drawdown:"
    )

    print(
        f"{probability_historical_drawdown:.4%}"
    )

    print(
        "\nProbability Drawdown >= 10%:"
    )

    print(
        f"{probability_10:.4%}"
    )

    print(
        "\nProbability Drawdown >= 20%:"
    )

    print(
        f"{probability_20:.4%}"
    )

    print(
        "\nProbability Drawdown >= 30%:"
    )

    print(
        f"{probability_30:.4%}"
    )


    # ========================================================
    # MODEL INTERPRETATION
    # ========================================================

    print(
        "\n===== MODEL INTERPRETATION ====="
    )

    if (
        historical_max_drawdown
        < mc_5th
    ):

        print(
            "Historical maximum drawdown "
            "is more severe than the "
            "Monte Carlo 5th percentile."
        )

    else:

        print(
            "Historical maximum drawdown "
            "falls within the Monte Carlo "
            "5th percentile range."
        )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    validation_results = pd.DataFrame(
        [
            {
                "historical_max_drawdown":
                    historical_max_drawdown,

                "monte_carlo_5th_percentile":
                    mc_5th,

                "monte_carlo_1st_percentile":
                    mc_1st,

                "probability_historical_drawdown":
                    probability_historical_drawdown,

                "probability_drawdown_10pct":
                    probability_10,

                "probability_drawdown_20pct":
                    probability_20,

                "probability_drawdown_30pct":
                    probability_30
            }
        ]
    )

    validation_results.to_csv(
        "data/processed/"
        "monte_carlo_validation.csv",
        index=False
    )


    print(
        "\nMonte Carlo validation saved to:"
    )

    print(
        "data/processed/"
        "monte_carlo_validation.csv"
    )