import pandas as pd

INPUT_PATH = "data/processed/AAPL_clean.csv"
OUTPUT_PATH = "data/processed/AAPL_features.csv"

def build_features(df):
    df = df.copy()

    # Daily return
    df["return_1d"] = df["Close"].pct_change()

    # Rolling returns
    df["return_5d"] = df["Close"].pct_change(5)
    df["return_10d"] = df["Close"].pct_change(10)

    # Rolling volatility (risk)
    df["volatility_5d"] = df["return_1d"].rolling(window=5).std()
    df["volatility_10d"] = df["return_1d"].rolling(window=10).std()

    # Volume change
    df["volume_change"] = df["Volume"].pct_change()

    # Drop rows with NaNs caused by rolling windows
    df = df.dropna().reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df_features = build_features(df)
    df_features.to_csv(OUTPUT_PATH, index=False)

    print(df_features.head())
    print(df_features.info())
