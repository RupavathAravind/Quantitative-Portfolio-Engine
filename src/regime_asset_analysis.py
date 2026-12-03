import os

import numpy as np
import pandas as pd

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
# LOAD VOLATILITY REGIMES
# ============================================================

def load_regimes():

    file_path = (
        "data/processed/"
        "volatility_regimes.csv"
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
        "volatility_regime"
    ]


# ============================================================
# ANALYZE ASSET BY REGIME
# ============================================================

def analyze_asset_regimes(
    returns,
    regimes
):

    combined = returns.copy()

    combined[
        "volatility_regime"
    ] = regimes

    results = []


    for asset in returns.columns:

        for regime in [
            "Low",
            "Normal",
            "High"
        ]:

            regime_returns = (
                combined.loc[
                    combined[
                        "volatility_regime"
                    ] == regime,
                    asset
                ]
            )


            # ------------------------------------------------
            # Mean daily return
            # ------------------------------------------------

            mean_return = (
                regime_returns.mean()
            )


            # ------------------------------------------------
            # Annualized return
            # ------------------------------------------------

            annualized_return = (
                mean_return
                * TRADING_DAYS
            )


            # ------------------------------------------------
            # Annualized volatility
            # ------------------------------------------------

            annualized_volatility = (
                regime_returns.std()
                * np.sqrt(
                    TRADING_DAYS
                )
            )


            # ------------------------------------------------
            # Negative return frequency
            # ------------------------------------------------

            negative_return_frequency = (
                np.mean(
                    regime_returns < 0
                )
            )


            results.append(
                {

                    "asset":
                        asset,

                    "regime":
                        regime,

                    "observations":
                        len(
                            regime_returns
                        ),

                    "mean_daily_return":
                        mean_return,

                    "annualized_return":
                        annualized_return,

                    "annualized_volatility":
                        annualized_volatility,

                    "negative_return_frequency":
                        negative_return_frequency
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
        "\n===== ASSET REGIME ANALYSIS ====="
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    returns = load_returns()

    regimes = load_regimes()


    # ========================================================
    # ALIGN DATA
    # ========================================================

    combined = pd.concat(
        [
            returns,
            regimes
        ],
        axis=1
    )

    combined = (
        combined
        .dropna()
    )

    returns = combined[
        returns.columns
    ]

    regimes = combined[
        "volatility_regime"
    ]


    # ========================================================
    # ANALYZE
    # ========================================================

    results = (
        analyze_asset_regimes(
            returns,
            regimes
        )
    )


    # ========================================================
    # PRINT
    # ========================================================

    print(
        "\n===== ASSET PERFORMANCE BY REGIME ====="
    )

    print(
        results.to_string(
            index=False
        )
    )


    # ========================================================
    # HIGH-VOLATILITY PERFORMANCE
    # ========================================================

    high_volatility = (
        results[
            results[
                "regime"
            ] == "High"
        ]
        .sort_values(
            "annualized_return",
            ascending=False
        )
    )


    print(
        "\n===== HIGH-VOLATILITY REGIME ====="
    )

    print(
        high_volatility[
            [
                "asset",
                "annualized_return",
                "annualized_volatility",
                "negative_return_frequency"
            ]
        ]
        .to_string(
            index=False
        )
    )


    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True
    )


    results.to_csv(
        "data/processed/"
        "asset_regime_analysis.csv",
        index=False
    )


    print(
        "\nAsset regime analysis saved to:"
    )

    print(
        "data/processed/"
        "asset_regime_analysis.csv"
    )