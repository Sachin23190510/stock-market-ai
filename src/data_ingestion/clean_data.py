import pandas as pd

RAW_PATH = "data/raw/AAPL.csv"
PROCESSED_PATH = "data/processed/AAPL_clean.csv"

def clean_stock_data(path):
    df = pd.read_csv(path, header=[0, 1])

    # Flatten multi-index columns
    df.columns = [
        col[0] if col[0] != "Date" else "Date"
        for col in df.columns
    ]

    # Convert Date to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort by Date
    df = df.sort_values("Date")

    # Check for missing values
    if df.isnull().sum().any():
        raise ValueError("Missing values detected in data")

    return df


if __name__ == "__main__":
    df_clean = clean_stock_data(RAW_PATH)
    df_clean.to_csv(PROCESSED_PATH, index=False)

    print(df_clean.head())
    print(df_clean.info())
