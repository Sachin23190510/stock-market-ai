import pandas as pd

FEATURE_PATH = "data/processed/AAPL_regime_clustered.csv"
TARGET_PATH = "data/processed/AAPL_targets.csv"
OUTPUT_PATH = "data/processed/AAPL_regime_model_data.csv"

if __name__ == "__main__":
    df_feat = pd.read_csv(FEATURE_PATH, parse_dates=["Date"])
    df_target = pd.read_csv(TARGET_PATH, parse_dates=["Date"])

    df = pd.merge(df_feat, df_target[["Date", "target"]], on="Date", how="inner")

    df.to_csv(OUTPUT_PATH, index=False)

    print(df.head())
    print("\nTarget distribution per regime:")
    print(df.groupby("regime_id")["target"].value_counts(normalize=True))
