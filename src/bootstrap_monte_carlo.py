import pandas as pd
import numpy as np
import os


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
# BOOTSTRAP SIMULATION
# ============================================================

def simulate_bootstrap(
    returns,
    weights,
    simulations,
    trading_days,
    initial_value,
    seed
):

    np.random.seed(seed)

    # --------------------------------------------------------
    # Convert historical asset returns into numpy array
    # --------------------------------------------------------

    historical_returns = (
        returns.values
    )

    number_of_observations = (
        historical_returns.shape[0]
    )


    # --------------------------------------------------------
    # Randomly select historical days
    # --------------------------------------------------------

    sampled_indices = np.random.randint(

        0,

        number_of_observations,

        size=(
            simulations,
            trading_days
        )
    )


    # --------------------------------------------------------
    # Select historical return vectors
    # --------------------------------------------------------

    simulated_asset_returns = (
        historical_returns[
            sampled_indices
        ]
    )


    # --------------------------------------------------------
    # Convert asset returns to portfolio returns
    # --------------------------------------------------------

    portfolio_returns = np.einsum(

        "std,d->st",

        simulated_asset_returns,

        weights
    )


    # --------------------------------------------------------
    # Generate portfolio paths
    # --------------------------------------------------------

    portfolio_paths = (

        initial_value

        * np.cumprod(

            1 + portfolio_returns,

            axis=1
        )
    )


    return (
        portfolio_paths,
        portfolio_returns
    )


# ============================================================
# CALCULATE MAXIMUM DRAWDOWNS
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
# CALCULATE FINAL RETURNS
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


    # ========================================================
    # WEIGHTS
    # ========================================================

    weights = create_equal_weights(
        len(assets)
    )


    # ========================================================
    # RUN BOOTSTRAP
    # ========================================================

    print(
        "\n===== HISTORICAL BOOTSTRAP MONTE CARLO ====="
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
        f"Historical Observations: "
        f"{len(returns)}"
    )


    (
        portfolio_paths,
        portfolio_returns
    ) = simulate_bootstrap(

        returns,

        weights,

        SIMULATIONS,

        TRADING_DAYS,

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
    # RETURN DISTRIBUTION
    # ========================================================

    mean_return = (
        final_returns.mean()
    )

    median_return = (
        np.median(
            final_returns
        )
    )

    percentile_5 = (
        np.percentile(
            final_returns,
            5
        )
    )

    percentile_25 = (
        np.percentile(
            final_returns,
            25
        )
    )

    percentile_75 = (
        np.percentile(
            final_returns,
            75
        )
    )

    percentile_95 = (
        np.percentile(
            final_returns,
            95
        )
    )


    # ========================================================
    # LOSS PROBABILITIES
    # ========================================================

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
    # VaR
    # ========================================================

    var_95 = -np.percentile(
        final_returns,
        5
    )

    var_99 = -np.percentile(
        final_returns,
        1
    )


    # ========================================================
    # CVaR
    # ========================================================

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
    # DRAWDOWN DISTRIBUTION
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


    # ========================================================
    # DRAWDOWN PROBABILITIES
    # ========================================================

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


    # ========================================================
    # HISTORICAL MAXIMUM DRAWDOWN
    # ========================================================

    historical_max_drawdown = (
        -0.2792
    )

    probability_historical_dd = (
        np.mean(
            maximum_drawdowns
            <= historical_max_drawdown
        )
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== BOOTSTRAP RETURN RESULTS ====="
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
        f"5th Percentile Return: "
        f"{percentile_5:.4f}"
    )

    print(
        f"25th Percentile Return: "
        f"{percentile_25:.4f}"
    )

    print(
        f"75th Percentile Return: "
        f"{percentile_75:.4f}"
    )

    print(
        f"95th Percentile Return: "
        f"{percentile_95:.4f}"
    )


    print(
        "\nProbability of Loss:"
    )

    print(
        f"{probability_loss:.4%}"
    )

    print(
        "\nProbability Loss > 10%:"
    )

    print(
        f"{probability_loss_10:.4%}"
    )

    print(
        "\nProbability Loss > 20%:"
    )

    print(
        f"{probability_loss_20:.4%}"
    )


    print(
        "\n===== BOOTSTRAP VaR / CVaR ====="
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


    print(
        "\n===== BOOTSTRAP DRAWDOWN RESULTS ====="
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
        "\nProbability Drawdown > 10%:"
    )

    print(
        f"{probability_dd_10:.4%}"
    )

    print(
        "\nProbability Drawdown > 20%:"
    )

    print(
        f"{probability_dd_20:.4%}"
    )

    print(
        "\nProbability Drawdown > 30%:"
    )

    print(
        f"{probability_dd_30:.4%}"
    )


    print(
        "\nProbability of Historical "
        "COVID-Level Drawdown:"
    )

    print(
        f"{probability_historical_dd:.4%}"
    )


    # ========================================================
    # SAVE RETURNS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    final_returns_df = pd.DataFrame(
        {
            "final_return":
                final_returns
        }
    )

    final_returns_df.to_csv(
        "data/processed/"
        "bootstrap_monte_carlo_returns.csv",
        index=False
    )


    # ========================================================
    # SAVE DRAWDOWNS
    # ========================================================

    drawdown_df = pd.DataFrame(
        {
            "maximum_drawdown":
                maximum_drawdowns
        }
    )

    drawdown_df.to_csv(
        "data/processed/"
        "bootstrap_monte_carlo_drawdowns.csv",
        index=False
    )


    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary = pd.DataFrame(
        [
            {

                "mean_return":
                    mean_return,

                "median_return":
                    median_return,

                "return_5th_percentile":
                    percentile_5,

                "return_25th_percentile":
                    percentile_25,

                "return_75th_percentile":
                    percentile_75,

                "return_95th_percentile":
                    percentile_95,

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

                "probability_historical_covid_drawdown":
                    probability_historical_dd
            }
        ]
    )


    summary.to_csv(
        "data/processed/"
        "bootstrap_monte_carlo_summary.csv",
        index=False
    )


    print(
        "\nBootstrap Monte Carlo results saved successfully."
    )