import pandas as pd

INPUT_PATH = "data/processed/AAPL_clean.csv"
OUTPUT_PATH = "data/processed/AAPL_regime_features.csv"

def build_regime_features(df):
    df = df.copy()

    # Daily returns
    df["return_1d"] = df["Close"].pct_change()

    # Long-term volatility (market regime)
    df["volatility_30d"] = df["return_1d"].rolling(30).std()

    # Trend strength (normalized distance from moving average)
    df["ma_30"] = df["Close"].rolling(30).mean()
    df["trend_strength"] = (df["Close"] - df["ma_30"]) / df["ma_30"]

    # Relative position in recent range
    rolling_low = df["Low"].rolling(30).min()
    rolling_high = df["High"].rolling(30).max()
    df["range_position"] = (df["Close"] - rolling_low) / (rolling_high - rolling_low)

    df = df.dropna().reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df_regime = build_regime_features(df)
    df_regime.to_csv(OUTPUT_PATH, index=False)

    print(df_regime.head())
    print(df_regime.info())
