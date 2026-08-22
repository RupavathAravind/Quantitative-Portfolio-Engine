import pandas as pd
import numpy as np
import os


TRADING_DAYS = 252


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

    weights = (
        np.ones(number_of_assets)
        / number_of_assets
    )

    return weights


# ============================================================
# CALCULATE MAXIMUM DRAWDOWN
# ============================================================

def calculate_max_drawdown(
    portfolio_returns
):

    wealth_index = (
        1 + portfolio_returns
    ).cumprod()

    running_peak = (
        wealth_index.cummax()
    )

    drawdown = (
        wealth_index - running_peak
    ) / running_peak

    maximum_drawdown = (
        drawdown.min()
    )

    return maximum_drawdown


# ============================================================
# CALCULATE RECOVERY PERIOD
# ============================================================

def calculate_recovery_days(
    portfolio_returns
):

    wealth_index = (
        1 + portfolio_returns
    ).cumprod()

    running_peak = (
        wealth_index.cummax()
    )

    drawdown = (
        wealth_index - running_peak
    ) / running_peak

    trough_date = drawdown.idxmin()

    trough_value = (
        wealth_index.loc[trough_date]
    )

    # Look only AFTER the trough
    recovery_data = (
        wealth_index.loc[
            trough_date:
        ].iloc[1:]
    )

    # Find the first point that reaches
    # the pre-trough peak
    pre_trough_peak = (
        running_peak.loc[trough_date]
    )

    recovery_points = recovery_data[
        recovery_data >= pre_trough_peak
    ]

    if recovery_points.empty:

        return np.nan

    recovery_date = (
        recovery_points.index[0]
    )

    recovery_days = (
        recovery_data.index
        .get_loc(recovery_date)
        + 1
    )

    return recovery_days


# ============================================================
# RUN HISTORICAL SCENARIO
# ============================================================

def run_scenario(
    returns,
    weights,
    scenario_name,
    start_date,
    end_date
):

    scenario_returns = returns.loc[
        start_date:end_date
    ]

    if scenario_returns.empty:

        raise ValueError(
            f"No data found for "
            f"{scenario_name}"
        )


    # --------------------------------------------------------
    # PORTFOLIO RETURNS
    # --------------------------------------------------------

    portfolio_returns = (
        scenario_returns.dot(
            weights
        )
    )


    # --------------------------------------------------------
    # CUMULATIVE RETURN
    # --------------------------------------------------------

    cumulative_return = (
        (1 + portfolio_returns).prod()
        - 1
    )


    # --------------------------------------------------------
    # WORST DAILY RETURN
    # --------------------------------------------------------

    worst_daily_return = (
        portfolio_returns.min()
    )


    # --------------------------------------------------------
    # BEST DAILY RETURN
    # --------------------------------------------------------

    best_daily_return = (
        portfolio_returns.max()
    )


    # --------------------------------------------------------
    # SCENARIO VOLATILITY
    # --------------------------------------------------------

    daily_volatility = (
        portfolio_returns.std()
    )

    annualized_volatility = (
        daily_volatility
        * np.sqrt(TRADING_DAYS)
    )


    # --------------------------------------------------------
    # MAXIMUM DRAWDOWN
    # --------------------------------------------------------

    maximum_drawdown = (
        calculate_max_drawdown(
            portfolio_returns
        )
    )


    # --------------------------------------------------------
    # RECOVERY PERIOD
    # --------------------------------------------------------

    recovery_days = (
        calculate_recovery_days(
            portfolio_returns
        )
    )


    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    return {

        "scenario":
            scenario_name,

        "start_date":
            start_date,

        "end_date":
            end_date,

        "trading_days":
            len(scenario_returns),

        "portfolio_return":
            cumulative_return,

        "worst_daily_return":
            worst_daily_return,

        "best_daily_return":
            best_daily_return,

        "annualized_volatility":
            annualized_volatility,

        "maximum_drawdown":
            maximum_drawdown,

        "recovery_days":
            recovery_days
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    returns = load_returns()

    assets = list(
        returns.columns
    )

    weights = create_equal_weights(
        len(assets)
    )


    # ========================================================
    # HISTORICAL SCENARIOS
    # ========================================================

    scenarios = [

        {
            "name":
                "COVID-19 Market Crash",

            "start":
                "2020-02-19",

            "end":
                "2020-03-23"
        },

        {
            "name":
                "2018 Q4 Market Selloff",

            "start":
                "2018-10-01",

            "end":
                "2018-12-31"
        },

        {
            "name":
                "2022 Market Drawdown",

            "start":
                "2022-01-03",

            "end":
                "2022-10-31"
        },

        {
            "name":
                "2020 Market Recovery",

            "start":
                "2020-03-24",

            "end":
                "2020-08-31"
        }

    ]


    # ========================================================
    # RUN SCENARIOS
    # ========================================================

    results = []

    print(
        "\n===== HISTORICAL STRESS TESTING ====="
    )


    for scenario in scenarios:

        result = run_scenario(

            returns,

            weights,

            scenario["name"],

            scenario["start"],

            scenario["end"]
        )

        results.append(
            result
        )


        # ----------------------------------------------------
        # PRINT
        # ----------------------------------------------------

        print(
            f"\nScenario: "
            f"{result['scenario']}"
        )

        print(
            f"Period: "
            f"{result['start_date']} "
            f"to "
            f"{result['end_date']}"
        )

        print(
            f"Trading Days: "
            f"{result['trading_days']}"
        )

        print(
            f"Portfolio Return: "
            f"{result['portfolio_return']:.4f}"
        )

        print(
            f"Worst Daily Return: "
            f"{result['worst_daily_return']:.4f}"
        )

        print(
            f"Best Daily Return: "
            f"{result['best_daily_return']:.4f}"
        )

        print(
            f"Annualized Volatility: "
            f"{result['annualized_volatility']:.4f}"
        )

        print(
            f"Maximum Drawdown: "
            f"{result['maximum_drawdown']:.4f}"
        )

        if pd.isna(
            result["recovery_days"]
        ):

            print(
                "Recovery Days: "
                "Not recovered"
            )

        else:

            print(
                f"Recovery Days: "
                f"{int(result['recovery_days'])}"
            )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    stress_results = pd.DataFrame(
        results
    )

    stress_results.to_csv(
        "data/processed/"
        "historical_stress_results.csv",
        index=False
    )


    print(
        "\nHistorical stress results saved to:"
    )

    print(
        "data/processed/"
        "historical_stress_results.csv"
    )