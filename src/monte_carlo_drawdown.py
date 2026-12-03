import os

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

TRADING_DAYS = 252

SIMULATIONS = 10000

INITIAL_PORTFOLIO_VALUE = 100000

RANDOM_SEED = 42


# ============================================================
# LOAD RETURNS
# ============================================================

def load_returns():

    file_path = (
        "data/processed/"
        "daily_returns.csv"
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

    return returns


# ============================================================
# EQUAL WEIGHTS
# ============================================================

def create_equal_weights(
    number_of_assets
):

    return (
        np.ones(number_of_assets)
        / number_of_assets
    )


# ============================================================
# SIMULATE PORTFOLIO PATHS
# ============================================================

def simulate_portfolio_paths(
    returns,
    weights,
    simulations,
    trading_days,
    initial_value,
    seed
):

    np.random.seed(seed)

    mean_returns = (
        returns.mean().values
    )

    covariance_matrix = (
        returns.cov().values
    )

    simulated_returns = (
        np.random.multivariate_normal(
            mean_returns,
            covariance_matrix,
            size=(
                simulations,
                trading_days
            )
        )
    )

    portfolio_returns = np.einsum(
        "std,d->st",
        simulated_returns,
        weights
    )

    portfolio_paths = (
        initial_value
        * np.cumprod(
            1 + portfolio_returns,
            axis=1
        )
    )

    return portfolio_paths


# ============================================================
# CALCULATE MAXIMUM DRAWDOWN
# ============================================================

def calculate_max_drawdowns(
    portfolio_paths
):

    running_peaks = np.maximum.accumulate(
        portfolio_paths,
        axis=1
    )

    drawdowns = (
        portfolio_paths
        - running_peaks
    ) / running_peaks

    maximum_drawdowns = (
        drawdowns.min(
            axis=1
        )
    )

    return maximum_drawdowns


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # LOAD DATA
    # ========================================================

    returns = load_returns()

    assets = list(
        returns.columns
    )


    # ========================================================
    # WEIGHTS
    # ========================================================

    weights = create_equal_weights(
        len(assets)
    )


    # ========================================================
    # SIMULATE
    # ========================================================

    print(
        "\n===== MONTE CARLO DRAWDOWN SIMULATION ====="
    )

    print(
        f"\nSimulations: "
        f"{SIMULATIONS:,}"
    )

    print(
        f"Trading Days: "
        f"{TRADING_DAYS}"
    )


    portfolio_paths = (
        simulate_portfolio_paths(

            returns,

            weights,

            SIMULATIONS,

            TRADING_DAYS,

            INITIAL_PORTFOLIO_VALUE,

            RANDOM_SEED
        )
    )


    # ========================================================
    # MAXIMUM DRAWDOWNS
    # ========================================================

    maximum_drawdowns = (
        calculate_max_drawdowns(
            portfolio_paths
        )
    )


    # ========================================================
    # DRAWdown STATISTICS
    # ========================================================

    mean_drawdown = (
        maximum_drawdowns.mean()
    )

    median_drawdown = (
        np.median(
            maximum_drawdowns
        )
    )

    percentile_5 = (
        np.percentile(
            maximum_drawdowns,
            5
        )
    )

    percentile_25 = (
        np.percentile(
            maximum_drawdowns,
            25
        )
    )

    percentile_75 = (
        np.percentile(
            maximum_drawdowns,
            75
        )
    )

    percentile_95 = (
        np.percentile(
            maximum_drawdowns,
            95
        )
    )


    # ========================================================
    # PROBABILITIES
    # ========================================================

    probability_drawdown_10 = (
        np.mean(
            maximum_drawdowns
            <= -0.10
        )
    )

    probability_drawdown_20 = (
        np.mean(
            maximum_drawdowns
            <= -0.20
        )
    )

    probability_drawdown_30 = (
        np.mean(
            maximum_drawdowns
            <= -0.30
        )
    )

    probability_drawdown_40 = (
        np.mean(
            maximum_drawdowns
            <= -0.40
        )
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== DRAWDOWN RESULTS ====="
    )

    print(
        f"\nMean Maximum Drawdown: "
        f"{mean_drawdown:.4f}"
    )

    print(
        f"Median Maximum Drawdown: "
        f"{median_drawdown:.4f}"
    )

    print(
        f"5th Percentile: "
        f"{percentile_5:.4f}"
    )

    print(
        f"25th Percentile: "
        f"{percentile_25:.4f}"
    )

    print(
        f"75th Percentile: "
        f"{percentile_75:.4f}"
    )

    print(
        f"95th Percentile: "
        f"{percentile_95:.4f}"
    )

    print(
        f"\nProbability Drawdown > 10%: "
        f"{probability_drawdown_10:.4%}"
    )

    print(
        f"Probability Drawdown > 20%: "
        f"{probability_drawdown_20:.4%}"
    )

    print(
        f"Probability Drawdown > 30%: "
        f"{probability_drawdown_30:.4%}"
    )

    print(
        f"Probability Drawdown > 40%: "
        f"{probability_drawdown_40:.4%}"
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    drawdown_results = pd.DataFrame(
        {
            "maximum_drawdown":
                maximum_drawdowns
        }
    )

    drawdown_results.to_csv(
        "data/processed/"
        "monte_carlo_drawdowns.csv",
        index=False
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    summary = pd.DataFrame(
        [
            {
                "mean_maximum_drawdown":
                    mean_drawdown,

                "median_maximum_drawdown":
                    median_drawdown,

                "drawdown_5th_percentile":
                    percentile_5,

                "drawdown_25th_percentile":
                    percentile_25,

                "drawdown_75th_percentile":
                    percentile_75,

                "drawdown_95th_percentile":
                    percentile_95,

                "probability_drawdown_gt_10pct":
                    probability_drawdown_10,

                "probability_drawdown_gt_20pct":
                    probability_drawdown_20,

                "probability_drawdown_gt_30pct":
                    probability_drawdown_30,

                "probability_drawdown_gt_40pct":
                    probability_drawdown_40
            }
        ]
    )

    summary.to_csv(
        "data/processed/"
        "monte_carlo_drawdown_summary.csv",
        index=False
    )


    print(
        "\nMonte Carlo drawdown results saved."
    )