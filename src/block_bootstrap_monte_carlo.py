import os

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

TRADING_DAYS = 252

SIMULATIONS = 10000

BLOCK_SIZE = 10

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
# BLOCK BOOTSTRAP
# ============================================================

def generate_block_indices(
    number_of_observations,
    trading_days,
    block_size
):

    number_of_blocks = int(
        np.ceil(
            trading_days
            / block_size
        )
    )

    blocks = []

    max_start = (
        number_of_observations
        - block_size
    )

    for _ in range(
        number_of_blocks
    ):

        start = np.random.randint(
            0,
            max_start + 1
        )

        block = np.arange(
            start,
            start + block_size
        )

        blocks.extend(
            block
        )

    return np.array(
        blocks[:trading_days]
    )


# ============================================================
# SIMULATE BLOCK BOOTSTRAP
# ============================================================

def simulate_block_bootstrap(

    returns,

    weights,

    simulations,

    trading_days,

    block_size,

    initial_value,

    seed
):

    np.random.seed(seed)

    historical_returns = (
        returns.values
    )

    number_of_observations = (
        historical_returns.shape[0]
    )


    all_portfolio_paths = []

    all_portfolio_returns = []


    for _simulation in range(
        simulations
    ):

        indices = (
            generate_block_indices(

                number_of_observations,

                trading_days,

                block_size
            )
        )


        sampled_returns = (
            historical_returns[
                indices
            ]
        )


        portfolio_returns = (
            sampled_returns
            @ weights
        )


        portfolio_path = (

            initial_value

            * np.cumprod(
                1 + portfolio_returns
            )
        )


        all_portfolio_returns.append(
            portfolio_returns
        )

        all_portfolio_paths.append(
            portfolio_path
        )


    portfolio_paths = np.array(
        all_portfolio_paths
    )

    portfolio_returns = np.array(
        all_portfolio_returns
    )


    return (
        portfolio_paths,
        portfolio_returns
    )


# ============================================================
# MAXIMUM DRAWDOWN
# ============================================================

def calculate_max_drawdowns(
    portfolio_paths
):

    running_peaks = (
        np.maximum.accumulate(
            portfolio_paths,
            axis=1
        )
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
# FINAL RETURNS
# ============================================================

def calculate_final_returns(
    portfolio_paths,
    initial_value
):

    final_values = (
        portfolio_paths[:, -1]
    )

    final_returns = (
        final_values
        / initial_value
        - 1
    )

    return final_returns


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


    weights = create_equal_weights(
        len(assets)
    )


    # ========================================================
    # PRINT CONFIGURATION
    # ========================================================

    print(
        "\n===== BLOCK BOOTSTRAP MONTE CARLO ====="
    )

    print(
        f"\nSimulations: "
        f"{SIMULATIONS:,}"
    )

    print(
        f"Trading Days: "
        f"{TRADING_DAYS}"
    )

    print(
        f"Block Size: "
        f"{BLOCK_SIZE} trading days"
    )

    print(
        f"Historical Observations: "
        f"{len(returns)}"
    )


    # ========================================================
    # SIMULATE
    # ========================================================

    (
        portfolio_paths,
        portfolio_returns
    ) = simulate_block_bootstrap(

        returns,

        weights,

        SIMULATIONS,

        TRADING_DAYS,

        BLOCK_SIZE,

        INITIAL_PORTFOLIO_VALUE,

        RANDOM_SEED
    )


    # ========================================================
    # FINAL RETURNS
    # ========================================================

    final_returns = (
        calculate_final_returns(

            portfolio_paths,

            INITIAL_PORTFOLIO_VALUE
        )
    )


    # ========================================================
    # MAXIMUM DRAWDOWN
    # ========================================================

    maximum_drawdowns = (
        calculate_max_drawdowns(
            portfolio_paths
        )
    )


    # ========================================================
    # RETURN METRICS
    # ========================================================

    mean_return = (
        final_returns.mean()
    )

    median_return = (
        np.median(
            final_returns
        )
    )

    return_5 = (
        np.percentile(
            final_returns,
            5
        )
    )

    return_1 = (
        np.percentile(
            final_returns,
            1
        )
    )


    probability_loss = (
        np.mean(
            final_returns < 0
        )
    )

    probability_loss_10 = (
        np.mean(
            final_returns < -0.10
        )
    )

    probability_loss_20 = (
        np.mean(
            final_returns < -0.20
        )
    )


    # ========================================================
    # VaR / CVaR
    # ========================================================

    var_95 = -np.percentile(
        final_returns,
        5
    )

    var_99 = -np.percentile(
        final_returns,
        1
    )


    losses_95 = final_returns[
        final_returns <= -var_95
    ]

    losses_99 = final_returns[
        final_returns <= -var_99
    ]


    cvar_95 = (
        -losses_95.mean()
    )

    cvar_99 = (
        -losses_99.mean()
    )


    # ========================================================
    # DRAWDOWN METRICS
    # ========================================================

    mean_drawdown = (
        maximum_drawdowns.mean()
    )

    median_drawdown = (
        np.median(
            maximum_drawdowns
        )
    )

    drawdown_5 = (
        np.percentile(
            maximum_drawdowns,
            5
        )
    )

    drawdown_1 = (
        np.percentile(
            maximum_drawdowns,
            1
        )
    )


    probability_dd_10 = (
        np.mean(
            maximum_drawdowns <= -0.10
        )
    )

    probability_dd_20 = (
        np.mean(
            maximum_drawdowns <= -0.20
        )
    )

    probability_dd_30 = (
        np.mean(
            maximum_drawdowns <= -0.30
        )
    )


    historical_covid_drawdown = (
        -0.2792
    )

    probability_covid = (
        np.mean(
            maximum_drawdowns
            <= historical_covid_drawdown
        )
    )


    # ========================================================
    # PRINT RETURNS
    # ========================================================

    print(
        "\n===== BLOCK BOOTSTRAP RETURNS ====="
    )

    print(
        f"\nMean Return: "
        f"{mean_return:.4f}"
    )

    print(
        f"Median Return: "
        f"{median_return:.4f}"
    )

    print(
        f"5th Percentile: "
        f"{return_5:.4f}"
    )

    print(
        f"1st Percentile: "
        f"{return_1:.4f}"
    )

    print(
        f"\nProbability of Loss: "
        f"{probability_loss:.4%}"
    )

    print(
        f"Probability Loss > 10%: "
        f"{probability_loss_10:.4%}"
    )

    print(
        f"Probability Loss > 20%: "
        f"{probability_loss_20:.4%}"
    )


    # ========================================================
    # PRINT VaR
    # ========================================================

    print(
        "\n===== BLOCK BOOTSTRAP VaR / CVaR ====="
    )

    print(
        f"\nVaR 95%: "
        f"{var_95:.4f}"
    )

    print(
        f"CVaR 95%: "
        f"{cvar_95:.4f}"
    )

    print(
        f"\nVaR 99%: "
        f"{var_99:.4f}"
    )

    print(
        f"CVaR 99%: "
        f"{cvar_99:.4f}"
    )


    # ========================================================
    # PRINT DRAWDOWN
    # ========================================================

    print(
        "\n===== BLOCK BOOTSTRAP DRAWDOWN ====="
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
        f"5th Percentile Drawdown: "
        f"{drawdown_5:.4f}"
    )

    print(
        f"1st Percentile Drawdown: "
        f"{drawdown_1:.4f}"
    )

    print(
        f"\nProbability Drawdown > 10%: "
        f"{probability_dd_10:.4%}"
    )

    print(
        f"Probability Drawdown > 20%: "
        f"{probability_dd_20:.4%}"
    )

    print(
        f"Probability Drawdown > 30%: "
        f"{probability_dd_30:.4%}"
    )

    print(
        "\nProbability of Historical "
        "COVID-Level Drawdown:"
    )

    print(
        f"{probability_covid:.4%}"
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    pd.DataFrame(
        {
            "final_return":
                final_returns
        }
    ).to_csv(
        "data/processed/"
        "block_bootstrap_returns.csv",
        index=False
    )


    pd.DataFrame(
        {
            "maximum_drawdown":
                maximum_drawdowns
        }
    ).to_csv(
        "data/processed/"
        "block_bootstrap_drawdowns.csv",
        index=False
    )


    summary = pd.DataFrame(
        [
            {

                "mean_return":
                    mean_return,

                "median_return":
                    median_return,

                "return_5th_percentile":
                    return_5,

                "return_1st_percentile":
                    return_1,

                "probability_loss":
                    probability_loss,

                "probability_loss_gt_10pct":
                    probability_loss_10,

                "probability_loss_gt_20pct":
                    probability_loss_20,

                "var_95":
                    var_95,

                "cvar_95":
                    cvar_95,

                "var_99":
                    var_99,

                "cvar_99":
                    cvar_99,

                "mean_maximum_drawdown":
                    mean_drawdown,

                "median_maximum_drawdown":
                    median_drawdown,

                "drawdown_5th_percentile":
                    drawdown_5,

                "drawdown_1st_percentile":
                    drawdown_1,

                "probability_drawdown_gt_10pct":
                    probability_dd_10,

                "probability_drawdown_gt_20pct":
                    probability_dd_20,

                "probability_drawdown_gt_30pct":
                    probability_dd_30,

                "probability_covid_drawdown":
                    probability_covid
            }
        ]
    )


    summary.to_csv(
        "data/processed/"
        "block_bootstrap_summary.csv",
        index=False
    )


    print(
        "\nBlock bootstrap results saved successfully."
    )