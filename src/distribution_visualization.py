import pandas as pd
import numpy as np
import os

import matplotlib.pyplot as plt

from scipy.stats import (
    norm,
    probplot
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

    return returns[
        "portfolio_return"
    ]


# ============================================================
# RETURN DISTRIBUTION
# ============================================================

def create_return_distribution_plot(
    returns
):

    mean = returns.mean()

    std = returns.std()

    x = np.linspace(
        returns.min(),
        returns.max(),
        500
    )

    normal_distribution = norm.pdf(
        x,
        mean,
        std
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.hist(
        returns,
        bins=80,
        density=True,
        alpha=0.6
    )

    plt.plot(
        x,
        normal_distribution,
        linewidth=2
    )

    plt.title(
        "Portfolio Return Distribution"
    )

    plt.xlabel(
        "Daily Return"
    )

    plt.ylabel(
        "Density"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "data/processed/"
        "portfolio_return_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# Q-Q PLOT
# ============================================================

def create_qq_plot(
    returns
):

    plt.figure(
        figsize=(8, 8)
    )

    probplot(
        returns,
        dist="norm",
        plot=plt
    )

    plt.title(
        "Q-Q Plot of Portfolio Returns"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "data/processed/"
        "portfolio_return_qq_plot.png",
        dpi=300
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    returns = load_portfolio_returns()

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    create_return_distribution_plot(
        returns
    )

    create_qq_plot(
        returns
    )

    print(
        "\n===== DISTRIBUTION VISUALIZATION ====="
    )

    print(
        "\nReturn distribution plot saved to:"
    )

    print(
        "data/processed/"
        "portfolio_return_distribution.png"
    )

    print(
        "\nQ-Q plot saved to:"
    )

    print(
        "data/processed/"
        "portfolio_return_qq_plot.png"
    )