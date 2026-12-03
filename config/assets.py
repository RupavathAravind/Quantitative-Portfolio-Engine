"""Asset universe: ticker -> name, sector, and the benchmark ticker."""

ASSETS = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "JPM": "JPMorgan Chase",
    "XOM": "Exxon Mobil",
    "JNJ": "Johnson & Johnson",
    "KO": "Coca-Cola",
    "PG": "Procter & Gamble",
    "TSLA": "Tesla",
    "SPY": "S&P 500 ETF",
    "GLD": "Gold ETF",
    "TLT": "20+ Year Treasury Bond ETF",
}

SECTORS = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "AMZN": "Consumer",
    "JPM": "Financials",
    "XOM": "Energy",
    "JNJ": "Healthcare",
    "KO": "Consumer staples",
    "PG": "Consumer staples",
    "TSLA": "Consumer",
    "SPY": "Equity index",
    "GLD": "Gold",
    "TLT": "Government bonds",
}

BENCHMARK = "SPY"
