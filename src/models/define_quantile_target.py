import pandas as pd

INPUT_PATH = "data/processed/AAPL_regime_features.csv"
OUTPUT_PATH = "data/processed/AAPL_quantile_model_data.csv"

HORIZON = 5
QUANTILE = 0.7  # top 30%

def create_quantile_target(df, horizon, quantile):
    df = df.copy()

    df["future_return"] = (
        df["Close"].pct_change(periods=horizon)
        .shift(-horizon)
    )

    threshold = df["future_return"].quantile(quantile)

    df["target"] = (df["future_return"] > threshold).astype(int)

    df = df.dropna().reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df_q = create_quantile_target(df, HORIZON, QUANTILE)

    print(df_q["target"].value_counts())
    df_q.to_csv(OUTPUT_PATH, index=False)
