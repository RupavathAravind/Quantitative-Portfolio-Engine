import pandas as pd
import numpy as np


def validate_returns():

    returns = pd.read_csv(
        "data/processed/daily_returns.csv",
        index_col=0,
        parse_dates=True
    )

    print("\n===== RETURN DATA VALIDATION =====")

    print("\nShape:")
    print(returns.shape)

    print("\nMissing Values:")
    print(returns.isnull().sum())

    print("\nInfinite Values:")
    print(np.isinf(returns).sum())

    print("\nDuplicate Dates:")
    print(returns.index.duplicated().sum())

    print("\nNegative Returns:")
    print((returns < 0).sum())

    print("\nPositive Returns:")
    print((returns > 0).sum())

    print("\nZero Returns:")
    print((returns == 0).sum())

    print("\nSummary:")
    print(returns.describe())


if __name__ == "__main__":
    validate_returns()