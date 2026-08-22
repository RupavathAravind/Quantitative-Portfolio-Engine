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
# CREATE EQUAL WEIGHTS
# ============================================================

def create_equal_weights(
    number_of_assets
):

    return (
        np.ones(number_of_assets)
        / number_of_assets
    )


# ============================================================
# MONTE CARLO SIMULATION
# ============================================================

def simulate_portfolio(
    returns,
    weights,
    simulations=10000,
    trading_days=252,
    initial_value=100000,
    seed=42
):

    np.random.seed(seed)

    # --------------------------------------------------------
    # Estimate daily parameters
    # --------------------------------------------------------

    mean_returns = (
        returns.mean().values
    )

    covariance_matrix = (
        returns.cov().values
    )


    # --------------------------------------------------------
    # Generate correlated daily returns
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Convert asset returns to portfolio returns
    # --------------------------------------------------------

    portfolio_returns = np.einsum(
        "std,d->st",
        simulated_returns,
        weights
    )


    # --------------------------------------------------------
    # Calculate portfolio paths
    # --------------------------------------------------------

    portfolio_paths = (
        initial_value
        * np.cumprod(
            1 + portfolio_returns,
            axis=1
        )
    )


    # --------------------------------------------------------
    # Final portfolio values
    # --------------------------------------------------------

    final_values = (
        portfolio_paths[:, -1]
    )


    return (
        portfolio_paths,
        portfolio_returns,
        final_values
    )


# ============================================================
# CALCULATE MONTE CARLO METRICS
# ============================================================

def calculate_simulation_metrics(
    final_values,
    initial_value
):

    final_returns = (
        final_values
        / initial_value
        - 1
    )


    # --------------------------------------------------------
    # Percentile outcomes
    # --------------------------------------------------------

    percentile_5 = np.percentile(
        final_returns,
        5
    )

    percentile_25 = np.percentile(
        final_returns,
        25
    )

    percentile_50 = np.percentile(
        final_returns,
        50
    )

    percentile_75 = np.percentile(
        final_returns,
        75
    )

    percentile_95 = np.percentile(
        final_returns,
        95
    )


    # --------------------------------------------------------
    # Probability of loss
    # --------------------------------------------------------

    probability_loss = np.mean(
        final_returns < 0
    )

    probability_loss_10 = np.mean(
        final_returns < -0.10
    )

    probability_loss_20 = np.mean(
        final_returns < -0.20
    )


    # --------------------------------------------------------
    # Monte Carlo VaR
    # --------------------------------------------------------

    monte_carlo_var_95 = -np.percentile(
        final_returns,
        5
    )

    monte_carlo_var_99 = -np.percentile(
        final_returns,
        1
    )


    # --------------------------------------------------------
    # Monte Carlo CVaR
    # --------------------------------------------------------

    losses_95 = final_returns[
        final_returns
        <= -monte_carlo_var_95
    ]

    losses_99 = final_returns[
        final_returns
        <= -monte_carlo_var_99
    ]


    monte_carlo_cvar_95 = (
        -losses_95.mean()
    )

    monte_carlo_cvar_99 = (
        -losses_99.mean()
    )


    return {

        "mean_return":
            final_returns.mean(),

        "standard_deviation":
            final_returns.std(),

        "5th_percentile":
            percentile_5,

        "25th_percentile":
            percentile_25,

        "median":
            percentile_50,

        "75th_percentile":
            percentile_75,

        "95th_percentile":
            percentile_95,

        "probability_of_loss":
            probability_loss,

        "probability_loss_gt_10pct":
            probability_loss_10,

        "probability_loss_gt_20pct":
            probability_loss_20,

        "monte_carlo_var_95":
            monte_carlo_var_95,

        "monte_carlo_var_99":
            monte_carlo_var_99,

        "monte_carlo_cvar_95":
            monte_carlo_cvar_95,

        "monte_carlo_cvar_99":
            monte_carlo_cvar_99
    }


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
    # PORTFOLIO WEIGHTS
    # ========================================================

    weights = create_equal_weights(
        len(assets)
    )


    # ========================================================
    # RUN SIMULATION
    # ========================================================

    print(
        "\n===== MONTE CARLO SIMULATION ====="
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
        f"Initial Portfolio Value: "
        f"${INITIAL_PORTFOLIO_VALUE:,.2f}"
    )


    (
        portfolio_paths,
        portfolio_returns,
        final_values
    ) = simulate_portfolio(

        returns,

        weights,

        simulations=SIMULATIONS,

        trading_days=TRADING_DAYS,

        initial_value=INITIAL_PORTFOLIO_VALUE,

        seed=RANDOM_SEED
    )


    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    metrics = (
        calculate_simulation_metrics(

            final_values,

            INITIAL_PORTFOLIO_VALUE
        )
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== MONTE CARLO RESULTS ====="
    )

    print(
        f"\nMean Annual Return: "
        f"{metrics['mean_return']:.4f}"
    )

    print(
        f"Annual Return Std Dev: "
        f"{metrics['standard_deviation']:.4f}"
    )

    print(
        f"\n5th Percentile Return: "
        f"{metrics['5th_percentile']:.4f}"
    )

    print(
        f"25th Percentile Return: "
        f"{metrics['25th_percentile']:.4f}"
    )

    print(
        f"Median Return: "
        f"{metrics['median']:.4f}"
    )

    print(
        f"75th Percentile Return: "
        f"{metrics['75th_percentile']:.4f}"
    )

    print(
        f"95th Percentile Return: "
        f"{metrics['95th_percentile']:.4f}"
    )

    print(
        f"\nProbability of Loss: "
        f"{metrics['probability_of_loss']:.4%}"
    )

    print(
        f"Probability of Loss > 10%: "
        f"{metrics['probability_loss_gt_10pct']:.4%}"
    )

    print(
        f"Probability of Loss > 20%: "
        f"{metrics['probability_loss_gt_20pct']:.4%}"
    )

    print(
        f"\nMonte Carlo VaR 95%: "
        f"{metrics['monte_carlo_var_95']:.4f}"
    )

    print(
        f"Monte Carlo VaR 99%: "
        f"{metrics['monte_carlo_var_99']:.4f}"
    )

    print(
        f"Monte Carlo CVaR 95%: "
        f"{metrics['monte_carlo_cvar_95']:.4f}"
    )

    print(
        f"Monte Carlo CVaR 99%: "
        f"{metrics['monte_carlo_cvar_99']:.4f}"
    )


    # ========================================================
    # SAVE FINAL VALUES
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    final_values_df = pd.DataFrame(
        {
            "final_portfolio_value":
                final_values,

            "final_return":
                final_values
                / INITIAL_PORTFOLIO_VALUE
                - 1
        }
    )

    final_values_df.to_csv(
        "data/processed/"
        "monte_carlo_final_values.csv",
        index=False
    )


    # ========================================================
    # SAVE METRICS
    # ========================================================

    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_df.to_csv(
        "data/processed/"
        "monte_carlo_metrics.csv",
        index=False
    )


    print(
        "\nMonte Carlo results saved successfully."
    )