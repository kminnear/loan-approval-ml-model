import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

DATA_PATH = os.getenv("DATA_PATH", "data/processed/loan_processed.csv")
TARGET_COL = os.getenv("TARGET_COL", "loan_approved")
MODEL_OUT = os.getenv("MODEL_OUT", "models/tuned_logreg.joblib")

def main():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipe = Pipeline(steps=[
        ("Scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ])

#B5--------------------------------------------------------------------------------------------------------

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 )
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
    print("Cross-Validation:")
    print("\n")
    print(f"F1 Scores: {cv_f1}")
    print(f"Mean F1: {cv_f1.mean():.4f}")
    print(f"Std F1: {cv_f1.std():.4f}")
    print("\n")