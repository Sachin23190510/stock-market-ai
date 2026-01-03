import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

df = pd.read_csv("data/processed/multi_asset_features.csv", parse_dates=["Date"])

FEATURES = [
    "return_1d",
    "return_5d",
    "volatility_20d",
    "ma_20",
    "trend"
]

X = df[FEATURES]
y = df["target"]

split_date = df["Date"].quantile(0.8)
train_idx = df["Date"] <= split_date

X_train, X_test = X[train_idx], X[~train_idx]
y_train, y_test = y[train_idx], y[~train_idx]

model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

print(classification_report(y_test, preds))
print("ROC AUC:", roc_auc_score(y_test, probs))

joblib.dump(model, "models/multi_asset_gbm.pkl")
