import yfinance as yf
import pandas as pd
from datetime import datetime

def fetch_stock_data(symbol, start_date, end_date):
    data = yf.download(symbol, start=start_date, end=end_date)
    data.reset_index(inplace=True)
    return data

if __name__ == "__main__":
    SYMBOL = "AAPL"
    START_DATE = "2015-01-01"
    END_DATE = datetime.today().strftime("%Y-%m-%d")

    df = fetch_stock_data(SYMBOL, START_DATE, END_DATE)
    df.to_csv(f"data/raw/{SYMBOL}.csv", index=False)

    print(df.head())
    print(df.info())
