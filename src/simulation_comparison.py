import os

import pandas as pd

# ============================================================
# LOAD SUMMARY FILE
# ============================================================

def load_summary(file_path):

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    data = pd.read_csv(
        file_path
    )

    if data.empty:

        raise ValueError(
            f"{file_path} is empty."
        )

    return data.iloc[0]


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n===== SIMULATION MODEL COMPARISON ====="
    )


    # ========================================================
    # LOAD RETURN / VaR METRICS
    # ========================================================

    gaussian = load_summary(
        "data/processed/"
        "monte_carlo_metrics.csv"
    )

    bootstrap = load_summary(
        "data/processed/"
        "bootstrap_monte_carlo_summary.csv"
    )

    block_bootstrap = load_summary(
        "data/processed/"
        "block_bootstrap_summary.csv"
    )


    # ========================================================
    # LOAD DRAWDOWN METRICS
    # ========================================================

    gaussian_drawdown = load_summary(
        "data/processed/"
        "monte_carlo_drawdown_summary.csv"
    )


    bootstrap_drawdown = bootstrap

    block_bootstrap_drawdown = (
        block_bootstrap
    )


    # ========================================================
    # RETURN / VaR COMPARISON
    # ========================================================

    comparison = pd.DataFrame(

        [
            {
                "model":
                    "Gaussian Monte Carlo",

                "mean_return":
                    gaussian[
                        "mean_return"
                    ],

                "var_95":
                    gaussian[
                        "monte_carlo_var_95"
                    ],

                "cvar_95":
                    gaussian[
                        "monte_carlo_cvar_95"
                    ],

                "var_99":
                    gaussian[
                        "monte_carlo_var_99"
                    ],

                "cvar_99":
                    gaussian[
                        "monte_carlo_cvar_99"
                    ]
            },

            {
                "model":
                    "Historical Bootstrap",

                "mean_return":
                    bootstrap[
                        "mean_return"
                    ],

                "var_95":
                    bootstrap[
                        "var_95"
                    ],

                "cvar_95":
                    bootstrap[
                        "cvar_95"
                    ],

                "var_99":
                    bootstrap[
                        "var_99"
                    ],

                "cvar_99":
                    bootstrap[
                        "cvar_99"
                    ]
            },

            {
                "model":
                    "Block Bootstrap",

                "mean_return":
                    block_bootstrap[
                        "mean_return"
                    ],

                "var_95":
                    block_bootstrap[
                        "var_95"
                    ],

                "cvar_95":
                    block_bootstrap[
                        "cvar_95"
                    ],

                "var_99":
                    block_bootstrap[
                        "var_99"
                    ],

                "cvar_99":
                    block_bootstrap[
                        "cvar_99"
                    ]
            }
        ]
    )


    # ========================================================
    # DRAWDOWN COMPARISON
    # ========================================================

    drawdown_comparison = pd.DataFrame(

        [
            {
                "model":
                    "Gaussian Monte Carlo",

                "mean_max_drawdown":
                    gaussian_drawdown[
                        "mean_maximum_drawdown"
                    ],

                "median_max_drawdown":
                    gaussian_drawdown[
                        "median_maximum_drawdown"
                    ],

                "probability_dd_10":
                    gaussian_drawdown[
                        "probability_drawdown_gt_10pct"
                    ],

                "probability_dd_20":
                    gaussian_drawdown[
                        "probability_drawdown_gt_20pct"
                    ],

                "probability_dd_30":
                    gaussian_drawdown[
                        "probability_drawdown_gt_30pct"
                    ]
            },

            {
                "model":
                    "Historical Bootstrap",

                "mean_max_drawdown":
                    bootstrap_drawdown[
                        "mean_maximum_drawdown"
                    ],

                "median_max_drawdown":
                    bootstrap_drawdown[
                        "median_maximum_drawdown"
                    ],

                "probability_dd_10":
                    bootstrap_drawdown[
                        "probability_drawdown_gt_10pct"
                    ],

                "probability_dd_20":
                    bootstrap_drawdown[
                        "probability_drawdown_gt_20pct"
                    ],

                "probability_dd_30":
                    bootstrap_drawdown[
                        "probability_drawdown_gt_30pct"
                    ]
            },

            {
                "model":
                    "Block Bootstrap",

                "mean_max_drawdown":
                    block_bootstrap_drawdown[
                        "mean_maximum_drawdown"
                    ],

                "median_max_drawdown":
                    block_bootstrap_drawdown[
                        "median_maximum_drawdown"
                    ],

                "probability_dd_10":
                    block_bootstrap_drawdown[
                        "probability_drawdown_gt_10pct"
                    ],

                "probability_dd_20":
                    block_bootstrap_drawdown[
                        "probability_drawdown_gt_20pct"
                    ],

                "probability_dd_30":
                    block_bootstrap_drawdown[
                        "probability_drawdown_gt_30pct"
                    ]
            }
        ]
    )


    # ========================================================
    # PRINT VaR COMPARISON
    # ========================================================

    print(
        "\n===== VaR / CVaR COMPARISON ====="
    )

    print(
        comparison.to_string(
            index=False
        )
    )


    # ========================================================
    # PRINT DRAWDOWN COMPARISON
    # ========================================================

    print(
        "\n===== DRAWDOWN COMPARISON ====="
    )

    print(
        drawdown_comparison.to_string(
            index=False
        )
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    comparison.to_csv(
        "data/processed/"
        "simulation_risk_comparison.csv",
        index=False
    )


    drawdown_comparison.to_csv(
        "data/processed/"
        "simulation_drawdown_comparison.csv",
        index=False
    )


    print(
        "\nSimulation comparison saved successfully."
    )