import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

INPUT_PATH = "data/processed/AAPL_regime_features.csv"
OUTPUT_PATH = "data/processed/AAPL_regime_clustered.csv"
N_CLUSTERS = 3  # Low, Medium, High volatility regimes

def cluster_regimes(df):
    df = df.copy()

    features = ["volatility_30d", "trend_strength", "range_position"]

    # Scale features for clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    # KMeans clustering
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=50)
    df["regime_id"] = kmeans.fit_predict(X_scaled)

    return df

if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df_clustered = cluster_regimes(df)
    df_clustered.to_csv(OUTPUT_PATH, index=False)

    print(df_clustered[["Date", "volatility_30d", "trend_strength", "range_position", "regime_id"]].head())
    print(df_clustered["regime_id"].value_counts())
