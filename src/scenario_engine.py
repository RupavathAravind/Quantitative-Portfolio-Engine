import os

import numpy as np
import pandas as pd

# ============================================================
# CREATE EQUAL WEIGHTS
# ============================================================

def create_equal_weights(
    assets
):

    number_of_assets = len(assets)

    weights = (
        np.ones(number_of_assets)
        / number_of_assets
    )

    return pd.Series(
        weights,
        index=assets
    )


# ============================================================
# CALCULATE PORTFOLIO SCENARIO RETURN
# ============================================================

def calculate_scenario_return(
    scenario_returns,
    weights
):

    portfolio_return = (
        scenario_returns * weights
    ).sum()

    return portfolio_return


# ============================================================
# RUN SCENARIO
# ============================================================

def run_scenario(
    scenario_name,
    scenario_returns,
    weights
):

    portfolio_return = (
        calculate_scenario_return(
            scenario_returns,
            weights
        )
    )

    return {
        "scenario":
            scenario_name,

        "portfolio_return":
            portfolio_return
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # ASSETS
    # ========================================================

    assets = [
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "JPM",
        "XOM",
        "JNJ",
        "KO",
        "PG",
        "TSLA",
        "SPY",
        "GLD",
        "TLT"
    ]


    # ========================================================
    # PORTFOLIO WEIGHTS
    # ========================================================

    weights = create_equal_weights(
        assets
    )


    # ========================================================
    # HYPOTHETICAL SCENARIOS
    # ========================================================

    scenarios = {

        "Severe Equity Crash": {

            "AAPL": -0.20,
            "MSFT": -0.25,
            "NVDA": -0.35,
            "AMZN": -0.25,
            "JPM": -0.30,
            "XOM": -0.20,
            "JNJ": -0.10,
            "KO": -0.10,
            "PG": -0.10,
            "TSLA": -0.40,
            "SPY": -0.25,
            "GLD": 0.10,
            "TLT": 0.05
        },

        "Technology Crash": {

            "AAPL": -0.25,
            "MSFT": -0.30,
            "NVDA": -0.50,
            "AMZN": -0.30,
            "JPM": -0.05,
            "XOM": 0.00,
            "JNJ": 0.05,
            "KO": 0.05,
            "PG": 0.05,
            "TSLA": -0.45,
            "SPY": -0.15,
            "GLD": 0.05,
            "TLT": 0.10
        },

        "Inflation Shock": {

            "AAPL": -0.15,
            "MSFT": -0.15,
            "NVDA": -0.20,
            "AMZN": -0.20,
            "JPM": 0.05,
            "XOM": 0.20,
            "JNJ": -0.05,
            "KO": -0.05,
            "PG": -0.05,
            "TSLA": -0.25,
            "SPY": -0.10,
            "GLD": 0.15,
            "TLT": -0.20
        },

        "Deflation Shock": {

            "AAPL": -0.10,
            "MSFT": -0.10,
            "NVDA": -0.15,
            "AMZN": -0.10,
            "JPM": -0.25,
            "XOM": -0.30,
            "JNJ": 0.00,
            "KO": 0.00,
            "PG": 0.00,
            "TSLA": -0.20,
            "SPY": -0.15,
            "GLD": -0.05,
            "TLT": 0.20
        }
    }


    # ========================================================
    # RUN SCENARIOS
    # ========================================================

    results = []

    print(
        "\n===== HYPOTHETICAL STRESS TESTING ====="
    )


    for scenario_name, scenario in scenarios.items():

        scenario_returns = pd.Series(
            scenario
        )

        portfolio_return = (
            calculate_scenario_return(
                scenario_returns,
                weights
            )
        )

        results.append(
            {
                "scenario":
                    scenario_name,

                "portfolio_return":
                    portfolio_return
            }
        )

        print(
            f"\nScenario: "
            f"{scenario_name}"
        )

        print(
            f"Portfolio Return: "
            f"{portfolio_return:.4f}"
        )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    scenario_results = pd.DataFrame(
        results
    )

    scenario_results.to_csv(
        "data/processed/"
        "hypothetical_stress_results.csv",
        index=False
    )


    print(
        "\nHypothetical stress results saved to:"
    )

    print(
        "data/processed/"
        "hypothetical_stress_results.csv"
    )