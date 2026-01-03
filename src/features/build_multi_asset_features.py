import os
import glob
import pandas as pd
import numpy as np

RAW_DATA_DIR = "data/raw"
OUTPUT_PATH = "data/processed/multi_asset_features.csv"

def load_all_assets(raw_dir):
    all_files = glob.glob(os.path.join(raw_dir, "*.csv"))
    dfs = []

    for file in all_files:
        ticker = os.path.basename(file).replace(".csv", "")
        df = pd.read_csv(file)

        # Standardize column names
        df.columns = [c.strip().capitalize() for c in df.columns]

        # Required columns check
        required = {"Date", "Open", "High", "Low", "Close"}
        if not required.issubset(df.columns):
            print(f"Skipping {ticker}: missing columns")
            continue

        df["Ticker"] = ticker
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        # Force numeric types (critical fix)
        for col in ["Open", "High", "Low", "Close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["Date", "Close"])
        df = df.sort_values("Date")

        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def build_features(df):
    df = df.copy()

    # Returns
    df["return_1d"] = df.groupby("Ticker")["Close"].pct_change()
    df["return_5d"] = df.groupby("Ticker")["Close"].pct_change(5)

    # Volatility
    df["volatility_20d"] = (
        df.groupby("Ticker")["return_1d"]
        .rolling(20)
        .std()
        .reset_index(level=0, drop=True)
    )

    # Moving average
    df["ma_20"] = (
        df.groupby("Ticker")["Close"]
        .rolling(20)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Trend (normalized distance from MA)
    df["trend"] = (df["Close"] - df["ma_20"]) / df["ma_20"]

    return df


def build_target(df):
    df = df.copy()

    # 5-day forward return
    df["future_return_5d"] = (
        df.groupby("Ticker")["Close"].shift(-5) / df["Close"] - 1
    )

    # Binary classification target
    df["target"] = (df["future_return_5d"] > 0).astype(int)

    return df


def main():
    print("Loading raw stock data...")
    df = load_all_assets(RAW_DATA_DIR)

    print("Building features...")
    df = build_features(df)

    print("Building target...")
    df = build_target(df)

    # Drop rows with NaNs caused by rolling windows / shifting
    df = df.dropna().reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature build complete.")
    print(df.head())
    print("\nRows:", len(df))
    print("Tickers:", df["Ticker"].nunique())


if __name__ == "__main__":
    main()
