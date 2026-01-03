import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

DATA_PATH = "data/processed/AAPL_regime_model_data.csv"

FEATURES = [
    "return_1d",
    "volatility_30d",
    "trend_strength",
    "range_position",
    "Volume"
]

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])

    for regime in sorted(df["regime_id"].unique()):
        print("\n" + "=" * 60)
        print(f"Training model for Regime {regime}")
        print("=" * 60)

        df_r = df[df["regime_id"] == regime]

        if len(df_r) < 200:
            print("Skipping regime due to insufficient data.")
            continue

        X = df_r[FEATURES]
        y = df_r["target"]

        # Time-based split
        split_idx = int(len(df_r) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42
        )

        model.fit(X_train, y_train)

        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)

        print(f"ROC-AUC (Regime {regime}): {auc:.4f}")
        print(classification_report(y_test, model.predict(X_test)))
