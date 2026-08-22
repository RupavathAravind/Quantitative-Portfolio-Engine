import pandas as pd
import numpy as np
import os


TRADING_DAYS = 252


# ============================================================
# LOAD ASSET RETURNS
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

    return pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )


# ============================================================
# STRESS SCENARIOS
# ============================================================

SCENARIOS = {

    "COVID-19 Market Crash":
    (
        "2020-02-19",
        "2020-03-23"
    ),

    "2018 Q4 Market Selloff":
    (
        "2018-10-01",
        "2018-12-31"
    ),

    "2022 Market Drawdown":
    (
        "2022-01-03",
        "2022-10-31"
    ),

    "2020 Market Recovery":
    (
        "2020-03-24",
        "2020-08-31"
    )
}


# ============================================================
# CALCULATE SCENARIO METRICS
# ============================================================

def calculate_scenario_metrics(
    returns,
    start_date,
    end_date
):

    scenario_returns = (
        returns.loc[
            start_date:end_date
        ]
    )

    results = []


    for asset in returns.columns:

        asset_returns = (
            scenario_returns[
                asset
            ]
        )


        # ----------------------------------------------------
        # Cumulative return
        # ----------------------------------------------------

        cumulative_return = (
            (1 + asset_returns).prod()
            - 1
        )


        # ----------------------------------------------------
        # Worst daily return
        # ----------------------------------------------------

        worst_daily_return = (
            asset_returns.min()
        )


        # ----------------------------------------------------
        # Best daily return
        # ----------------------------------------------------

        best_daily_return = (
            asset_returns.max()
        )


        # ----------------------------------------------------
        # Annualized volatility
        # ----------------------------------------------------

        annualized_volatility = (
            asset_returns.std()
            * np.sqrt(TRADING_DAYS)
        )


        # ----------------------------------------------------
        # Negative return frequency
        # ----------------------------------------------------

        negative_frequency = (
            np.mean(
                asset_returns < 0
            )
        )


        results.append(
            {

                "asset":
                    asset,

                "cumulative_return":
                    cumulative_return,

                "worst_daily_return":
                    worst_daily_return,

                "best_daily_return":
                    best_daily_return,

                "annualized_volatility":
                    annualized_volatility,

                "negative_return_frequency":
                    negative_frequency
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
        "\n===== STRESS ASSET ANALYSIS ====="
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    returns = load_returns()


    all_results = []


    # ========================================================
    # ANALYZE EACH SCENARIO
    # ========================================================

    for scenario_name, (
        start_date,
        end_date
    ) in SCENARIOS.items():


        print(
            f"\n===== {scenario_name} ====="
        )

        print(
            f"Period: "
            f"{start_date} "
            f"to "
            f"{end_date}"
        )


        scenario_results = (
            calculate_scenario_metrics(
                returns,
                start_date,
                end_date
            )
        )


        scenario_results[
            "scenario"
        ] = scenario_name


        # ----------------------------------------------------
        # Sort by cumulative return
        # ----------------------------------------------------

        scenario_results = (
            scenario_results
            .sort_values(
                "cumulative_return",
                ascending=False
            )
        )


        print(
            scenario_results[
                [
                    "asset",
                    "cumulative_return",
                    "worst_daily_return",
                    "annualized_volatility"
                ]
            ]
            .to_string(
                index=False
            )
        )


        all_results.append(
            scenario_results
        )


    # ========================================================
    # COMBINE
    # ========================================================

    final_results = pd.concat(
        all_results,
        ignore_index=True
    )


    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    final_results.to_csv(
        "data/processed/"
        "stress_asset_analysis.csv",
        index=False
    )


    print(
        "\nStress asset analysis saved to:"
    )

    print(
        "data/processed/"
        "stress_asset_analysis.csv"
    )