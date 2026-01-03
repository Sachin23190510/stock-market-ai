import pandas as pd
import numpy as np
import joblib

DATA_PATH = "data/processed/cross_sectional_features_v2.csv"
MODEL_PATH = "models/cross_sectional_gbm.pkl"

FEATURES = [
    "cs_rank_return_1d",
    "cs_rank_return_5d",
    "cs_rank_return_20d",
    "cs_rank_trend",
    "z_return_1d",
    "z_return_5d",
    "z_volatility_20d",
    "intraday_range",
    "volume_z",
]

TOP_K = 3
HOLD_DAYS = 5
TRANSACTION_COST = 0.001  # 10 bps per trade

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    model = joblib.load(MODEL_PATH)

    split_date = df["Date"].quantile(0.8)
    test = df[df["Date"] > split_date].copy()

    test["prob"] = model.predict_proba(test[FEATURES])[:, 1]

    portfolio_returns = []

    dates = sorted(test["Date"].unique())

    for i in range(len(dates) - HOLD_DAYS):
        today = dates[i]
        future = dates[i + HOLD_DAYS]

        today_df = test[test["Date"] == today]
        future_df = test[test["Date"] == future]

        picks = today_df.sort_values("prob", ascending=False).head(TOP_K)

        merged = picks.merge(
            future_df[["Ticker", "Close"]],
            on="Ticker",
            suffixes=("_entry", "_exit")
        )

        if len(merged) == 0:
            continue

        returns = merged["Close_exit"] / merged["Close_entry"] - 1
        avg_return = returns.mean() - TRANSACTION_COST

        portfolio_returns.append({
            "Date": future,
            "return": avg_return
        })

    pf = pd.DataFrame(portfolio_returns).set_index("Date")

    # Performance metrics
    cumulative = (1 + pf["return"]).cumprod()
    total_return = cumulative.iloc[-1] - 1
    cagr = cumulative.iloc[-1] ** (252 / len(cumulative)) - 1
    sharpe = pf["return"].mean() / pf["return"].std() * np.sqrt(252)
    max_dd = (cumulative / cumulative.cummax() - 1).min()

    print("\n========== Portfolio Performance ==========")
    print(f"Total Return: {total_return:.2%}")
    print(f"CAGR: {cagr:.2%}")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_dd:.2%}")
    print("===========================================\n")

if __name__ == "__main__":
    main()
