import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = os.getenv("RAW_PATH", "data/raw/loanapproval.csv")
OUT_PATH = os.getenv("OUT_PATH", "data/processed/loan_processed.csv")

TARGET_COL = os.getenv("TARGET_COL", "loan_approved")
DROP_COLS = ["applicant_id"]

def main():
    df = pd.read_csv(RAW_PATH)

    df = df.drop_duplicates()

    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found. Columns: {list(df.columns)}")
    
    #if df[TARGET_COL].dtype == "object":
    #    df[TARGET_COL] = df[TARGET_COL].map({"Y": 1, "N": 0}).fillna(df[TARGET_COL])

    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()


    X[num_cols] = X[num_cols].apply(lambda s: s.fillna(s.median()))
    for c in cat_cols:
        mode = X[c].mode(dropna=True)
        fill_val = mode.iloc[0] if len(mode) else "Unknown"
        X[c] = X[c].fillna(fill_val)
    

    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)


    processed = X_encoded.copy()
    processed[TARGET_COL] = y.values

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    processed.to_csv(OUT_PATH, index=False)
    print(f"Saved preprocessed dataset to: {OUT_PATH}")
    print(f"Shape: {processed.shape}")

if __name__ == "__main__":
    main()