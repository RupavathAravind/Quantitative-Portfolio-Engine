import pandas as pd
import numpy as np

from scipy.optimize import minimize


TRADING_DAYS = 252
RISK_FREE_RATE = 0.0


def load_data():

    returns = pd.read_csv(
        "data/processed/daily_returns.csv",
        index_col=0,
        parse_dates=True
    )

    covariance = pd.read_csv(
        "data/processed/annualized_covariance_matrix.csv",
        index_col=0
    )

    return returns, covariance


def portfolio_return(
    weights,
    mean_returns
):

    return np.dot(
        weights,
        mean_returns
    )


def portfolio_volatility(
    weights,
    covariance_matrix
):

    variance = np.dot(
        weights.T,
        np.dot(
            covariance_matrix,
            weights
        )
    )

    return np.sqrt(variance)


def optimize_for_target_return(
    target_return,
    mean_returns,
    covariance_matrix
):

    number_of_assets = len(mean_returns)

    initial_weights = (
        np.ones(number_of_assets)
        / number_of_assets
    )

    constraints = [

        {
            "type": "eq",
            "fun": lambda weights:
                np.sum(weights) - 1
        },

        {
            "type": "eq",
            "fun": lambda weights:
                portfolio_return(
                    weights,
                    mean_returns
                ) - target_return
        }

    ]

    bounds = tuple(
        (0, 1)
        for _ in range(number_of_assets)
    )

    result = minimize(

        lambda weights:
            portfolio_volatility(
                weights,
                covariance_matrix
            ),

        initial_weights,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints
    )

    return result


if __name__ == "__main__":

    returns, covariance = load_data()

    assets = list(returns.columns)

    covariance_matrix = covariance.loc[
        assets,
        assets
    ].values

    mean_returns = (
        returns.mean()
        .loc[assets]
        .values
        * TRADING_DAYS
    )

    # Find feasible return range
    minimum_possible_return = mean_returns.min()
    maximum_possible_return = mean_returns.max()

    target_returns = np.linspace(
        minimum_possible_return,
        maximum_possible_return,
        50
    )

    frontier = []

    for target in target_returns:

        result = optimize_for_target_return(
            target,
            mean_returns,
            covariance_matrix
        )

        if result.success:

            volatility = portfolio_volatility(
                result.x,
                covariance_matrix
            )

            frontier.append(
                {
                    "return": target,
                    "volatility": volatility,
                    "sharpe": (
                        target / volatility
                    )
                }
            )

    frontier_df = pd.DataFrame(frontier)

    print(
        "\n===== EFFICIENT FRONTIER ====="
    )

    print(
        frontier_df.round(4).to_string(
            index=False
        )
    )

    frontier_df.to_csv(
        "data/processed/efficient_frontier.csv",
        index=False
    )

    print(
        "\nEfficient frontier saved to:"
        " data/processed/efficient_frontier.csv"
    )