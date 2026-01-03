import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

DATA_PATH = "data/processed/AAPL_quantile_model_data.csv"

FEATURES = [
    "return_1d",
    "volatility_30d",
    "trend_strength",
    "range_position"
]

def train_model(df):
    X = df[FEATURES]
    y = df["target"]

    split = int(len(df) * 0.8)

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    print("ROC-AUC:", auc)
    print(classification_report(y_test, (y_prob > 0.5).astype(int)))

    return model


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    train_model(df)
