import pandas as pd
import numpy as np

PRED_PATH = "data/processed/regime2_predictions.csv"
THRESHOLD = 0.55
COST = 0.001  # 0.1% per trade

if __name__ == "__main__":
    df = pd.read_csv(PRED_PATH, parse_dates=["Date"])

    # Trade signal
    df["signal"] = (df["prob_up"] >= THRESHOLD).astype(int)

    # Realized return (5-day horizon)
    df["return"] = df["future_return"] if "future_return" in df.columns else df["target"] * 0

    # Strategy return
    df["strategy_return"] = df["signal"] * (df["return"] - COST)

    trades = df[df["signal"] == 1]

    print("Trades:", len(trades))

    if len(trades) == 0:
        print("No trades. Strategy inactive.")
        exit()

    win_rate = (trades["return"] > 0).mean()
    avg_return = trades["return"].mean()

    cum_return = (1 + trades["strategy_return"]).prod() - 1

    print(f"Win rate: {win_rate:.2%}")
    print(f"Avg return per trade: {avg_return:.4f}")
    print(f"Cumulative return: {cum_return:.2%}")
