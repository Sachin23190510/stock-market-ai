import pandas as pd

INPUT_PATH = "data/processed/AAPL_features.csv"
OUTPUT_PATH = "data/processed/AAPL_targets.csv"

HORIZON = 5  # days ahead

if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])

    # Future return
    df["future_return"] = df["Close"].shift(-HORIZON) / df["Close"] - 1

    # Binary target
    df["target"] = (df["future_return"] > 0).astype(int)

    df = df.dropna().reset_index(drop=True)

    df[["Date", "future_return", "target"]].to_csv(
        OUTPUT_PATH, index=False
    )

    print(df[["Date", "future_return", "target"]].head())
    print("\nTarget distribution:")
    print(df["target"].value_counts())
