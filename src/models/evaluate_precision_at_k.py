import pandas as pd
import joblib

# =========================
# Config
# =========================
DATA_PATH = "data/processed/cross_sectional_features_v2.csv"
MODEL_PATH = "models/cross_sectional_gbm.pkl"

FEATURES = [
    "cs_rank_return_1d",
    "cs_rank_return_5d",
    "cs_rank_trend",
    "cs_rank_volatility",
    "cs_momentum_score",
    "cs_final_rank",
]

TARGET = "target"
TOP_K = 3

# =========================
# Precision@K
# =========================
def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date")

    model = joblib.load(MODEL_PATH)

    split_date = df["Date"].quantile(0.8)
    test = df[df["Date"] > split_date].copy()

    test["prob"] = model.predict_proba(test[FEATURES])[:, 1]

    daily_precision = []

    for date, group in test.groupby("Date"):
        top_k = group.sort_values("prob", ascending=False).head(TOP_K)
        precision = top_k[TARGET].mean()
        daily_precision.append(precision)

    precision_at_k = sum(daily_precision) / len(daily_precision)

    print(f"\nPrecision@{TOP_K}: {precision_at_k:.2%}")

if __name__ == "__main__":
    main()
