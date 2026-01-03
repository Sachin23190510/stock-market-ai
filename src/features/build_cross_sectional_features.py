import pandas as pd
import numpy as np

INPUT_PATH = "data/processed/multi_asset_features.csv"
OUTPUT_PATH = "data/processed/cross_sectional_features.csv"

TOP_QUANTILE = 0.7   # top 30%

def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])

    # Sort for safety
    df = df.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    # -------------------------------------------------
    # 1. Future 5-day return (per ticker)
    # -------------------------------------------------
    df["future_return_5d"] = (
        df.groupby("Ticker")["Close"].shift(-5) / df["Close"] - 1
    )

    # Drop last 5 days per ticker
    df = df.dropna(subset=["future_return_5d"])

    # -------------------------------------------------
    # 2. Cross-sectional ranks per day
    # -------------------------------------------------
    group = df.groupby("Date")

    df["cs_rank_return_1d"] = group["return_1d"].rank(pct=True)
    df["cs_rank_return_5d"] = group["return_5d"].rank(pct=True)
    df["cs_rank_trend"] = group["trend"].rank(pct=True)

    # -------------------------------------------------
    # 3. Z-score normalization (cross-sectional)
    # -------------------------------------------------
    df["z_return_1d"] = group["return_1d"].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-6)
    )

    df["z_volatility_20d"] = group["volatility_20d"].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-6)
    )

    # -------------------------------------------------
    # 4. Target: top 30% future performers
    # -------------------------------------------------
    df["target"] = (
        df.groupby("Date")["future_return_5d"]
        .rank(pct=True)
        .apply(lambda x: 1 if x >= TOP_QUANTILE else 0)
    )

    # -------------------------------------------------
    # 5. Final clean
    # -------------------------------------------------
    feature_cols = [
        "Date", "Ticker",
        "cs_rank_return_1d",
        "cs_rank_return_5d",
        "cs_rank_trend",
        "z_return_1d",
        "z_volatility_20d",
        "future_return_5d",
        "target"
    ]

    df = df[feature_cols]

    df.to_csv(OUTPUT_PATH, index=False)

    print("Cross-sectional dataset created")
    print("Rows:", len(df))
    print("\nTarget distribution:")
    print(df["target"].value_counts(normalize=True))

if __name__ == "__main__":
    main()
