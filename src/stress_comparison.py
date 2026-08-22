import pandas as pd
import os


# ============================================================
# LOAD STRESS RESULTS
# ============================================================

def load_historical_results():

    file_path = (
        "data/processed/"
        "historical_stress_results.csv"
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    data = pd.read_csv(
        file_path
    )

    return data


def load_hypothetical_results():

    file_path = (
        "data/processed/"
        "hypothetical_stress_results.csv"
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    data = pd.read_csv(
        file_path
    )

    return data


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    historical = (
        load_historical_results()
    )

    hypothetical = (
        load_hypothetical_results()
    )


    # ========================================================
    # SELECT REQUIRED COLUMNS
    # ========================================================

    historical = historical[
        [
            "scenario",
            "portfolio_return"
        ]
    ].copy()

    hypothetical = hypothetical[
        [
            "scenario",
            "portfolio_return"
        ]
    ].copy()


    # ========================================================
    # ADD SCENARIO TYPE
    # ========================================================

    historical[
        "type"
    ] = "Historical"

    hypothetical[
        "type"
    ] = "Hypothetical"


    # ========================================================
    # COMBINE
    # ========================================================

    comparison = pd.concat(
        [
            historical,
            hypothetical
        ],
        ignore_index=True
    )


    # ========================================================
    # SORT BY PORTFOLIO RETURN
    # ========================================================

    comparison = comparison.sort_values(
        "portfolio_return"
    ).reset_index(
        drop=True
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== STRESS SCENARIO COMPARISON ====="
    )

    print(
        comparison.to_string(
            index=False
        )
    )


    # ========================================================
    # WORST SCENARIO
    # ========================================================

    worst_scenario = (
        comparison.iloc[0]
    )

    print(
        "\n===== WORST SCENARIO ====="
    )

    print(
        f"Scenario: "
        f"{worst_scenario['scenario']}"
    )

    print(
        f"Type: "
        f"{worst_scenario['type']}"
    )

    print(
        f"Portfolio Return: "
        f"{worst_scenario['portfolio_return']:.4f}"
    )


    # ========================================================
    # BEST SCENARIO
    # ========================================================

    best_scenario = (
        comparison.iloc[-1]
    )

    print(
        "\n===== BEST SCENARIO ====="
    )

    print(
        f"Scenario: "
        f"{best_scenario['scenario']}"
    )

    print(
        f"Type: "
        f"{best_scenario['type']}"
    )

    print(
        f"Portfolio Return: "
        f"{best_scenario['portfolio_return']:.4f}"
    )


    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    comparison.to_csv(
        "data/processed/"
        "stress_scenario_comparison.csv",
        index=False
    )


    print(
        "\nStress comparison saved to:"
    )

    print(
        "data/processed/"
        "stress_scenario_comparison.csv"
    )