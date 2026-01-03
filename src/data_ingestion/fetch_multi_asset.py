import yfinance as yf
import pandas as pd
import os

TICKERS = [
    "AAPL","MSFT","AMZN","GOOGL","META",
    "NVDA","TSLA","JPM","BAC","XOM",
    "JNJ","UNH","PG","KO","PEP"
]

START = "2015-01-01"
END = None
OUT_DIR = "data/raw"

os.makedirs(OUT_DIR, exist_ok=True)

for ticker in TICKERS:
    print(f"Downloading {ticker}")
    df = yf.download(ticker, start=START, end=END)
    df.reset_index(inplace=True)
    df["Ticker"] = ticker
    df.to_csv(f"{OUT_DIR}/{ticker}.csv", index=False)
