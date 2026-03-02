import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# STEP 1 - Download Market Data
# ----------------------------

tickers = ["AAPL","MSFT","GOOG","SPY"]

data = yf.download(
    tickers,
    start="2018-01-01",
    end="2025-01-01"
)

prices = data['Close']

prices.to_csv("data/prices.csv")

print("\nPrices Saved\n")


# ----------------------------
# STEP 2 - Compute Returns
# ----------------------------

returns = prices.pct_change().dropna()

returns.to_csv("data/returns.csv")

print("\nReturns Saved\n")


# ----------------------------
# STEP 3 - Compute Log Returns
# ----------------------------

log_returns = np.log(prices / prices.shift(1)).dropna()

log_returns.to_csv("data/log_returns.csv")

print("\nLog Returns Saved\n")


# ----------------------------
# STEP 4 - Volatility
# ----------------------------

volatility = returns.std()

print("\nDaily Volatility\n")
print(volatility)


# ----------------------------
# STEP 5 - Rolling Volatility
# ----------------------------

rolling_vol = returns.rolling(30).std()

rolling_vol.plot(figsize=(10,5))

plt.title("30-Day Rolling Volatility")

plt.show()


# ----------------------------
# STEP 6 - Drawdown
# ----------------------------

spy_returns = returns['SPY']

cum_returns = (1 + spy_returns).cumprod()

peak = cum_returns.cummax()

drawdown = (cum_returns - peak) / peak

drawdown.plot(figsize=(10,5))

plt.title("SPY Drawdown")

plt.show()


# ----------------------------
# STEP 7 - Correlation Matrix
# ----------------------------

corr = returns.corr()

plt.figure(figsize=(6,5))

sns.heatmap(corr, annot=True)

plt.title("Correlation Matrix")

plt.show()


# ----------------------------
# STEP 8 - Return Distribution
# ----------------------------

returns['SPY'].hist(bins=100)

plt.title("SPY Return Distribution")

plt.show()