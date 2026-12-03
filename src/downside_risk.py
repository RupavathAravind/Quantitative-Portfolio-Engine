import os

import numpy as np
import pandas as pd

TRADING_DAYS = 252

TARGET_RETURN = 0.0


# ============================================================
# LOAD PORTFOLIO RETURNS
# ============================================================

def load_portfolio_returns():

    file_path = (
        "data/processed/"
        "equal_weight_portfolio_returns.csv"
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found."
        )

    data = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return data[
        "portfolio_return"
    ]


# ============================================================
# ANNUALIZED RETURN
# ============================================================

def calculate_annualized_return(
    returns
):

    cumulative_return = (
        (1 + returns).prod()
        - 1
    )

    number_of_years = (
        len(returns)
        / TRADING_DAYS
    )

    annualized_return = (
        (1 + cumulative_return)
        ** (1 / number_of_years)
        - 1
    )

    return annualized_return


# ============================================================
# DOWNSIDE DEVIATION
# ============================================================

def calculate_downside_deviation(
    returns,
    target=TARGET_RETURN
):

    downside_returns = np.minimum(
        returns - target,
        0
    )

    downside_deviation = (
        np.sqrt(
            np.mean(
                downside_returns ** 2
            )
        )
        * np.sqrt(TRADING_DAYS)
    )

    return downside_deviation

# ============================================================
# SORTINO RATIO
# ============================================================

def calculate_sortino_ratio(
    annualized_return,
    downside_deviation
):

    if downside_deviation == 0:

        return np.nan

    sortino_ratio = (
        annualized_return
        / downside_deviation
    )

    return sortino_ratio


# ============================================================
# MAXIMUM DRAWDOWN
# ============================================================

def calculate_maximum_drawdown(
    returns
):

    wealth_index = (
        (1 + returns)
        .cumprod()
    )

    running_peak = (
        wealth_index
        .cummax()
    )

    drawdown = (
        wealth_index
        - running_peak
    ) / running_peak

    maximum_drawdown = (
        drawdown.min()
    )

    return maximum_drawdown


# ============================================================
# CALMAR RATIO
# ============================================================

def calculate_calmar_ratio(
    annualized_return,
    maximum_drawdown
):

    if maximum_drawdown == 0:

        return np.nan

    calmar_ratio = (
        annualized_return
        / abs(maximum_drawdown)
    )

    return calmar_ratio


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n===== DOWNSIDE RISK ANALYSIS ====="
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    returns = (
        load_portfolio_returns()
    )


    # ========================================================
    # ANNUALIZED RETURN
    # ========================================================

    annualized_return = (
        calculate_annualized_return(
            returns
        )
    )


    # ========================================================
    # DOWNSIDE DEVIATION
    # ========================================================

    downside_deviation = (
        calculate_downside_deviation(
            returns
        )
    )


    # ========================================================
    # SORTINO
    # ========================================================

    sortino_ratio = (
        calculate_sortino_ratio(
            annualized_return,
            downside_deviation
        )
    )


    # ========================================================
    # MAXIMUM DRAWDOWN
    # ========================================================

    maximum_drawdown = (
        calculate_maximum_drawdown(
            returns
        )
    )


    # ========================================================
    # CALMAR
    # ========================================================

    calmar_ratio = (
        calculate_calmar_ratio(
            annualized_return,
            maximum_drawdown
        )
    )


    # ========================================================
    # STANDARD DEVIATION
    # ========================================================

    annualized_volatility = (
        returns.std()
        * np.sqrt(TRADING_DAYS)
    )


    # ========================================================
    # SHARPE
    # ========================================================

    sharpe_ratio = (
        annualized_return
        / annualized_volatility
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== PORTFOLIO PERFORMANCE ====="
    )

    print(
        f"\nAnnualized Return: "
        f"{annualized_return:.4f}"
    )

    print(
        f"Annualized Volatility: "
        f"{annualized_volatility:.4f}"
    )

    print(
        f"Maximum Drawdown: "
        f"{maximum_drawdown:.4f}"
    )


    print(
        "\n===== DOWNSIDE RISK ====="
    )

    print(
        f"\nDownside Deviation: "
        f"{downside_deviation:.4f}"
    )


    print(
        "\n===== RISK-ADJUSTED PERFORMANCE ====="
    )

    print(
        f"\nSharpe Ratio: "
        f"{sharpe_ratio:.4f}"
    )

    print(
        f"Sortino Ratio: "
        f"{sortino_ratio:.4f}"
    )

    print(
        f"Calmar Ratio: "
        f"{calmar_ratio:.4f}"
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = pd.DataFrame(
        [
            {

                "annualized_return":
                    annualized_return,

                "annualized_volatility":
                    annualized_volatility,

                "downside_deviation":
                    downside_deviation,

                "maximum_drawdown":
                    maximum_drawdown,

                "sharpe_ratio":
                    sharpe_ratio,

                "sortino_ratio":
                    sortino_ratio,

                "calmar_ratio":
                    calmar_ratio
            }
        ]
    )


    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    results.to_csv(
        "data/processed/"
        "downside_risk_metrics.csv",
        index=False
    )


    print(
        "\nDownside risk metrics saved to:"
    )

    print(
        "data/processed/"
        "downside_risk_metrics.csv"
    )