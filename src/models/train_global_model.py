import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

DATA_PATH = "data/processed/multi_asset_features.csv"
MODEL_PATH = "models/global_rf_model.pkl"

FEATURES = [
    "return_1d",
    "return_5d",
    "volatility_20d",
    "trend"
]

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values(["Date", "Ticker"])

    X = df[FEATURES]
    y = df["target"]

    # Time-based split (80% train, 20% test)
    split_date = df["Date"].quantile(0.8)

    train_idx = df["Date"] <= split_date
    test_idx = df["Date"] > split_date

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=50,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > 0.5).astype(int)

    print("\nROC-AUC:", roc_auc_score(y_test, probs))
    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
