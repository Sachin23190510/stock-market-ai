# run_all.py
import os
import pandas as pd
import joblib
from subprocess import run

# -----------------------------
# Step 0: Define paths
# -----------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
FEATURE_DIR = os.path.join(PROJECT_ROOT, "src", "features")
MODEL_SRC_DIR = os.path.join(PROJECT_ROOT, "src", "models")
BACKTEST_DIR = os.path.join(PROJECT_ROOT, "src", "backtest")

# -----------------------------
# Step 1: Build Features
# -----------------------------
print("\n===== Generating Multi-Asset Features =====")
run(["python", os.path.join(FEATURE_DIR, "build_multi_asset_features.py")])

print("\n===== Generating Cross-Sectional V2 Features =====")
run(["python", os.path.join(FEATURE_DIR, "build_cross_sectional_features_v2.py")])

# -----------------------------
# Step 2: Train Models
# -----------------------------
print("\n===== Training Global Model =====")
run(["python", os.path.join(MODEL_SRC_DIR, "train_global_model.py")])

print("\n===== Training Cross-Sectional V2 Model =====")
run(["python", os.path.join(MODEL_SRC_DIR, "train_cross_sectional_model.py")])

# -----------------------------
# Step 3: Evaluate Precision@K
# -----------------------------
print("\n===== Evaluating Precision@K =====")
run(["python", os.path.join(MODEL_SRC_DIR, "evaluate_precision_at_k.py")])

# -----------------------------
# Step 4: Run Backtest
# -----------------------------
print("\n===== Running Fixed Cross-Sectional V2 Backtest =====")
run(["python", os.path.join(BACKTEST_DIR, "backtest_cross_sectional_fixed.py")])

# -----------------------------
# Step 5: Show Top-K Predictions
# -----------------------------
print("\n===== Top-K Predictions for Latest Date =====")
cs_v2_path = os.path.join(DATA_DIR, "cross_sectional_features_v2.csv")
model_path = os.path.join(MODEL_DIR, "cross_sectional_gbm.pkl")

df = pd.read_csv(cs_v2_path, parse_dates=["Date"])
model = joblib.load(model_path)

FEATURES = [
    "cs_rank_return_1d",
    "cs_rank_return_5d",
    "cs_rank_trend",
    "cs_rank_volatility",
    "cs_momentum_score",
    "cs_final_rank"
]

latest = df[df['Date'] == df['Date'].max()]
latest["prob"] = model.predict_proba(latest[FEATURES])[:, 1]

top_k = latest.sort_values("prob", ascending=False).head(5)
print(top_k[["Ticker","prob"]])
