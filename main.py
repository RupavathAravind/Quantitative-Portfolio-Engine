import numpy as np
import pandas as pd

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)

data = pd.DataFrame({
    "Asset": ["AAPL", "MSFT", "NVDA"],
    "Weight": [0.33, 0.33, 0.34]
})

print(data)