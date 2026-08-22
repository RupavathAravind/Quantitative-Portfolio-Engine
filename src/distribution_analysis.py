import pandas as pd
import numpy as np
import os

from scipy.stats import (
    skew,
    kurtosis,
    jarque_bera
)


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

    returns = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    returns = returns[
        "portfolio_return"
    ]

    return returns


# ============================================================
# CALCULATE DISTRIBUTION STATISTICS
# ============================================================

def calculate_distribution_statistics(
    returns
):

    mean_return = returns.mean()

    standard_deviation = returns.std()

    skewness = skew(
        returns,
        bias=False
    )

    excess_kurtosis = kurtosis(
        returns,
        fisher=True,
        bias=False
    )

    jb_statistic, jb_pvalue = (
        jarque_bera(returns)
    )

    statistics = {

        "mean": mean_return,

        "standard_deviation":
            standard_deviation,

        "skewness":
            skewness,

        "excess_kurtosis":
            excess_kurtosis,

        "jarque_bera_statistic":
            jb_statistic,

        "jarque_bera_pvalue":
            jb_pvalue
    }

    return statistics


# ============================================================
# INTERPRET NORMALITY TEST
# ============================================================

def interpret_normality(
    p_value,
    significance_level=0.05
):

    if p_value < significance_level:

        return (
            "Reject normality assumption"
        )

    else:

        return (
            "Fail to reject normality assumption"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    returns = load_portfolio_returns()

    statistics = (
        calculate_distribution_statistics(
            returns
        )
    )

    normality_result = (
        interpret_normality(
            statistics[
                "jarque_bera_pvalue"
            ]
        )
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n===== PORTFOLIO RETURN DISTRIBUTION ====="
    )

    print(
        f"\nMean: "
        f"{statistics['mean']:.6f}"
    )

    print(
        f"Standard Deviation: "
        f"{statistics['standard_deviation']:.6f}"
    )

    print(
        f"Skewness: "
        f"{statistics['skewness']:.6f}"
    )

    print(
        f"Excess Kurtosis: "
        f"{statistics['excess_kurtosis']:.6f}"
    )

    print(
        f"Jarque-Bera Statistic: "
        f"{statistics['jarque_bera_statistic']:.6f}"
    )

    print(
        f"Jarque-Bera P-Value: "
        f"{statistics['jarque_bera_pvalue']:.6f}"
    )

    print(
        f"\nNormality Test Result:"
    )

    print(
        normality_result
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    statistics_df = pd.DataFrame(
        [statistics]
    )

    statistics_df[
        "normality_result"
    ] = normality_result

    statistics_df.to_csv(
        "data/processed/"
        "distribution_statistics.csv",
        index=False
    )

    print(
        "\nDistribution statistics saved to:"
    )

    print(
        "data/processed/"
        "distribution_statistics.csv"
    )