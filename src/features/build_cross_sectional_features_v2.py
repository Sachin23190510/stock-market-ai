# src/features/build_cross_sectional_features_v2.py

import pandas as pd
import os

# Paths
RAW_DATA = "data/processed/multi_asset_features.csv"
OUTPUT_DATA = "data/processed/cross_sectional_features_v2.csv"

# Load multi-asset features
df = pd.read_csv(RAW_DATA, parse_dates=["Date"])

# Ensure numeric columns are floats
numeric_cols = ["return_1d", "return_5d", "trend", "volatility_20d", "Volume"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows with NaNs in numeric columns
df.dropna(subset=numeric_cols, inplace=True)

# Cross-sectional ranking per date
df["cs_rank_return_1d"] = df.groupby("Date")["return_1d"].rank(pct=True)
df["cs_rank_return_5d"] = df.groupby("Date")["return_5d"].rank(pct=True)
df["cs_rank_trend"] = df.groupby("Date")["trend"].rank(pct=True)
df["cs_rank_volatility"] = df.groupby("Date")["volatility_20d"].rank(pct=True)

# Combined momentum score
df["cs_momentum_score"] = df[["cs_rank_return_1d", "cs_rank_return_5d", "cs_rank_trend"]].mean(axis=1)

# Final cross-sectional rank per date
df["cs_final_rank"] = df.groupby("Date")["cs_momentum_score"].rank(pct=True)

# Keep only necessary columns for model training
columns_to_keep = [
    "Date", "Ticker", "target",
    "cs_rank_return_1d", "cs_rank_return_5d", "cs_rank_trend",
    "cs_rank_volatility", "cs_momentum_score", "cs_final_rank"
]
df_cs = df[columns_to_keep].copy()

# Save processed cross-sectional dataset
os.makedirs(os.path.dirname(OUTPUT_DATA), exist_ok=True)
df_cs.to_csv(OUTPUT_DATA, index=False)

print("Cross-sectional V2 dataset created")
print("Rows:", len(df_cs))
print("\nTarget distribution:")
print(df_cs["target"].value_counts(normalize=True))
