import pandas as pd

ticker = "AAPL"

data = pd.read_csv(
    f"data/raw/{ticker}.csv",
    index_col=0,
    parse_dates=True
)

print("\nFirst 5 rows:")
print(data.head())

print("\nLast 5 rows:")
print(data.tail())

print("\nShape:")
print(data.shape)

print("\nColumns:")
print(data.columns)

print("\nMissing values:")
print(data.isnull().sum())

print("\nData types:")
print(data.dtypes)