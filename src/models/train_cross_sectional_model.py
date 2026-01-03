import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# =========================
# Config
# =========================
DATA_PATH = "data/processed/cross_sectional_features_v2.csv"
MODEL_PATH = "models/cross_sectional_gbm_joblib.joblib"

FEATURES = [
    "cs_rank_return_1d",
    "cs_rank_return_5d",
    "cs_rank_trend",
    "cs_rank_volatility",
    "cs_momentum_score",
    "cs_final_rank",
]

TARGET = "target"

Path("models").mkdir(exist_ok=True)

# =========================
# Train
# =========================
def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date")

    split_date = df["Date"].quantile(0.8)

    train = df[df["Date"] <= split_date]
    test = df[df["Date"] > split_date]

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print(f"Training samples: {len(train)}")
    print(f"Testing samples: {len(test)}")

    model = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)

    print(f"\nROC-AUC: {auc:.4f}")

    # Save model + schema (critical for deployment)
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "target": TARGET,
        },
        MODEL_PATH,
        compress=3
    )

    print(f"\nModel saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
