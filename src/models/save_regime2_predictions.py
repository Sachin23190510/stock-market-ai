import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "data/processed/AAPL_regime_model_data.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "regime2_model.pkl")
PRED_PATH = "data/processed/regime2_predictions.csv"

FEATURES = [
    "return_1d",
    "volatility_30d",
    "trend_strength",
    "range_position",
    "Volume"
]

if __name__ == "__main__":
    # Ensure model directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df[df["regime_id"] == 2].reset_index(drop=True)

    split = int(len(df) * 0.8)

    X_train = df.loc[:split-1, FEATURES]
    y_train = df.loc[:split-1, "target"]

    X_test = df.loc[split:, FEATURES]
    y_test = df.loc[split:, "target"]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    df_test = df.loc[split:].copy()
    df_test["prob_up"] = model.predict_proba(X_test)[:, 1]

    joblib.dump(model, MODEL_PATH)
    df_test.to_csv(PRED_PATH, index=False)

    print("Saved model to:", MODEL_PATH)
    print("Saved predictions to:", PRED_PATH)
    print(df_test[["Date", "prob_up", "target"]].head())
