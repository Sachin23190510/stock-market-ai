import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

DATA_PATH = "data/processed/AAPL_model_data.csv"

FEATURES = [
    "return_1d",
    "return_5d",
    "return_10d",
    "volatility_5d",
    "volatility_10d",
    "volume_change"
]

def train_rf(df):
    X = df[FEATURES]
    y = df["target"]

    split_index = int(len(df) * 0.8)

    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nROC-AUC:", roc_auc_score(y_test, y_prob))

    return model


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    train_rf(df)
