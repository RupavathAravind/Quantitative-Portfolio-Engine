import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_prices
from src.preprocessing.returns import simple_returns


@pytest.fixture(scope="session")
def prices():
    return load_prices()


@pytest.fixture(scope="session")
def returns(prices):
    return simple_returns(prices)


@pytest.fixture
def synthetic():
    """Four assets, 800 days, reproducible."""
    rng = np.random.default_rng(0)
    values = rng.multivariate_normal(
        [0.0005, 0.0003, 0.0001, 0.0002],
        np.diag([0.02, 0.01, 0.005, 0.012]) ** 2, 800)
    return pd.DataFrame(values, columns=list("ABCD"), index=pd.bdate_range("2020-01-01", periods=800))
