import pandas as pd
import joblib
import numpy as np

# ------------------------------
# CONFIG
# ------------------------------
FEATURES = [
    'cs_rank_return_1d',
    'cs_rank_return_5d',
    'cs_rank_trend',
    'cs_rank_volatility',
    'cs_momentum_score',
    'cs_final_rank'
]

MODEL_PATH = 'models/cross_sectional_gbm.pkl'
DATA_PATH = 'data/processed/cross_sectional_features_v2.csv'
TOP_K = 3  # Number of top stocks per day

# ------------------------------
# LOAD MODEL AND DATA
# ------------------------------
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH, parse_dates=['Date'])

df = df.sort_values(['Date', 'Ticker']).reset_index(drop=True)

# ------------------------------
# BACKTEST
# ------------------------------
portfolio_returns = []

for date, group in df.groupby('Date'):
    # Predict probability for each stock
    group['prob'] = model.predict_proba(group[FEATURES])[:, 1]

    # Select top K stocks
    top_k = group.nlargest(TOP_K, 'prob')

    # Use target as proxy return if future_return_5d is missing
    if 'future_return_5d' in top_k.columns:
        daily_ret = top_k['future_return_5d'].mean()
    else:
        # Use target=1 as +1% and target=0 as 0% (arbitrary, just for ranking backtest)
        daily_ret = top_k['target'].mean() * 0.01

    portfolio_returns.append(daily_ret)

# ------------------------------
# PERFORMANCE METRICS
# ------------------------------
portfolio_returns = pd.Series(portfolio_returns).fillna(0)

cumulative_return = (1 + portfolio_returns).prod() - 1
cagr = (1 + cumulative_return) ** (252 / len(portfolio_returns)) - 1
sharpe = portfolio_returns.mean() / portfolio_returns.std() * np.sqrt(252)
max_drawdown = (1 - (1 + portfolio_returns).cumprod() / (1 + portfolio_returns).cumprod().cummax()).max()

# ------------------------------
# OUTPUT
# ------------------------------
print("\n========== FIXED V2 Portfolio Performance ========== ")
print(f"Total Return: {cumulative_return*100:.2f}%")
print(f"CAGR: {cagr*100:.2f}%")
print(f"Sharpe Ratio: {sharpe:.2f}")
print(f"Max Drawdown: {max_drawdown*100:.2f}%")
print("=====================================================")
